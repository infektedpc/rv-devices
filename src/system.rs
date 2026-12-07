//! System-mode runner: bare-metal ELF boot + Linux kernel boot.
//!
//! [`SystemEmulator`] owns a [`SystemCpu`] (`Cpu` over
//! [`Sv39Memory`](rv_core::Sv39Memory) over [`SystemBus`]) and
//! drives it the way a machine would:
//!
//! * `load_elf` — bare-metal ELF: PT_LOAD segments to their physical
//!   addresses, BSS zeroed, CPU reset to M-mode, PC = entry, SP =
//!   top of RAM. No delegation (reset leaves medeleg/mideleg 0).
//! * `load_linux_kernel` — a Linux kernel, ELF (vmlinux) or flat
//!   Image (magic `RSC\x05` at 0x38, loaded at 0x80200000), plus an
//!   optional initrd placed just below the DTB; the DTB (see
//!   [`crate::dtb`]) sits 1 MiB below the top of RAM. OpenSBI-style
//!   handoff: a0 = hartid 0, a1 = DTB address, delegation applied
//!   (`apply_handoff_delegation`), S-mode entry.
//! * The run loop pumps the devices each step (CLINT tick + MIP
//!   bits, virtio-input delivery), intercepts ECALL-S/U as SBI
//!   calls (see [`crate::sbi`]), halts on the proven core's EBREAK
//!   convention (a0 = 0xdead, exit code in a1), and emulates the
//!   minimal M-mode firmware a kernel needs: a machine timer
//!   interrupt taken with no M handler installed (mtvec=0) is
//!   forwarded to STIP and returned from with MRET, so the kernel's
//!   delegated STI handler runs. MTIP is suppressed after a forward
//!   until the guest programs a new mtimecmp, or the M-trap would
//!   retake forever and STI would never run.
//!
//! A trap or interrupt taken to address 0 (no handler installed) is
//! a guest failure, not a hang: the run stops with `Failed`.

use std::fmt;
use std::sync::mpsc::Receiver;

use rv_core::{
    Cpu, CsrFile, MemoryBus, PrivilegeMode, StepOutcome, Sv39Memory, TrapKind, CSR_MISA, MIP_MEIP,
    MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP,
};

use crate::bus::SystemBus;
use crate::sbi::SystemCpu;
use crate::{DTB_OFFSET_FROM_TOP, RAM_BASE, RAM_SIZE_DEFAULT};

/// Where a flat kernel Image loads (RAM_BASE + 0x200000).
pub const KERNEL_FLAT_LOAD: u64 = RAM_BASE + 0x200_000;

/// misa for a reset CPU: MXL=2 (64-bit) | A | C | D | F | I | M | S | U
/// (same bits [`Cpu::new`] writes).
const MISA_RESET: u64 = (2u64 << 62)
    | (1 << 0)
    | (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 12)
    | (1 << 18)
    | (1 << 20);

/// One loaded PT_LOAD segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub paddr: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub mem_size: u64,
}

/// What a load produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadInfo {
    pub entry: u64,
    pub segments: Vec<Segment>,
}

/// A load failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    BadElf(&'static str),
    SegmentOutOfRam,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::BadElf(msg) => write!(f, "bad ELF: {msg}"),
            LoadError::SegmentOutOfRam => write!(f, "segment outside RAM"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Minimal ELF64 LE RISC-V program-header parser: entry + PT_LOAD
/// segments (physical addresses). A standalone copy of the shape
/// `rv-linux-user`'s loader parses — this crate cannot depend on
/// `rv-linux-user` (it depends on `rv-devices`).
fn parse_elf(data: &[u8]) -> Result<(u64, Vec<Segment>), LoadError> {
    if data.len() < 64 {
        return Err(LoadError::BadElf("file too short to be an ELF"));
    }
    if &data[0..4] != b"\x7fELF" {
        return Err(LoadError::BadElf("bad magic"));
    }
    if data[4] != 2 {
        return Err(LoadError::BadElf("not a 64-bit ELF"));
    }
    if data[5] != 1 {
        return Err(LoadError::BadElf("not little-endian"));
    }
    let u16at = |off: usize| u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
    let u64at = |off: usize| u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
    if u16at(18) != 243 {
        return Err(LoadError::BadElf("not a RISC-V ELF"));
    }
    let entry = u64at(24);
    let phoff = u64at(32) as usize;
    let phentsize = u16at(54) as usize;
    let phnum = u16at(56) as usize;
    if phentsize < 56 {
        return Err(LoadError::BadElf("program header entry too small"));
    }
    if phoff.checked_add(phentsize * phnum).is_none() || phoff + phentsize * phnum > data.len() {
        return Err(LoadError::BadElf("truncated program headers"));
    }
    let mut segments = Vec::new();
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if p_type != 1 {
            continue; // PT_LOAD only
        }
        let p_offset = u64at(off + 8);
        let p_paddr = u64at(off + 24);
        let p_filesz = u64at(off + 32);
        let p_memsz = u64at(off + 40);
        if p_offset.checked_add(p_filesz).is_none() || p_offset + p_filesz > data.len() as u64 {
            return Err(LoadError::BadElf("segment data outside file"));
        }
        segments.push(Segment {
            paddr: p_paddr,
            file_offset: p_offset,
            file_size: p_filesz,
            mem_size: p_memsz,
        });
    }
    Ok((entry, segments))
}

/// A flat RISC-V kernel Image has its header magic `RSC\x05` at
/// offset 0x38 (right after the two branch instructions, text
/// offset, image size and flags).
fn is_flat_image(data: &[u8]) -> bool {
    data.len() > 0x3c && &data[0x38..0x3c] == b"RSC\x05"
}

/// Outcome of a system run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemOutcome {
    /// The guest halted (EBREAK with a0 = 0xdead): the value is a1,
    /// the guest exit code.
    Halted(i64),
    /// The step budget ran out.
    MaxSteps,
    /// The guest did something the machine cannot serve (trap to an
    /// uninstalled handler, ECALL from M-mode, ...). The message
    /// names the failure.
    Failed(String),
}

/// Result of [`SystemEmulator::run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemRunResult {
    pub outcome: SystemOutcome,
    pub steps: u64,
}

/// Options for [`SystemEmulator::run`].
#[derive(Debug, Clone, Copy)]
pub struct SystemRunOptions {
    pub max_steps: u64,
    pub trace: bool,
}

impl Default for SystemRunOptions {
    fn default() -> Self {
        Self {
            max_steps: 10_000_000,
            trace: false,
        }
    }
}

pub struct SystemEmulator {
    pub cpu: SystemCpu,
    pub ram_size: u64,
    /// Address of the DTB built for a Linux boot, if any.
    pub dtb_addr: Option<u64>,
    /// Host-stdin bytes queued by the CLI's reader thread (see
    /// `set_stdin_receiver`): drained into the UART once per run
    /// step. `None` when nothing feeds stdin (headless runs, the
    /// GUI) — the prompt still comes up, it just never gets typed
    /// input.
    stdin_rx: Option<Receiver<u8>>,
    /// The mtimecmp value whose timer firing was already forwarded
    /// to STIP: MTIP stays suppressed until the guest programs a
    /// different mtimecmp (see [`SystemEmulator::pump`]).
    mtip_forwarded_mtimecmp: Option<u64>,
}

impl SystemEmulator {
    pub fn new(ram_size: u64) -> Self {
        let bus = SystemBus::new(ram_size);
        let cpu = Cpu::new(Sv39Memory::new(bus));
        Self {
            cpu,
            ram_size,
            dtb_addr: None,
            stdin_rx: None,
            mtip_forwarded_mtimecmp: None,
        }
    }

    pub fn with_default_ram() -> Self {
        Self::new(RAM_SIZE_DEFAULT)
    }

    /// Load a bare-metal ELF: segments to their physical addresses,
    /// BSS zeroed, CPU reset to M-mode, PC = entry, SP = top of RAM.
    /// No delegation: reset leaves medeleg/mideleg at 0.
    pub fn load_elf(&mut self, data: &[u8]) -> Result<LoadInfo, LoadError> {
        let (entry, segments) = parse_elf(data)?;
        if segments.is_empty() {
            return Err(LoadError::BadElf("no PT_LOAD segments"));
        }
        for seg in &segments {
            if seg.file_size > 0 {
                let off = seg.file_offset as usize;
                let len = seg.file_size as usize;
                let bytes = &data[off..off + len];
                if !self.cpu.bus.inner().write_ram(seg.paddr, bytes) {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
            if seg.mem_size > seg.file_size {
                let bss_addr = seg.paddr + seg.file_size;
                if !self
                    .cpu
                    .bus
                    .inner()
                    .zero_ram(bss_addr, seg.mem_size - seg.file_size)
                {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
        }
        self.reset_cpu(entry);
        Ok(LoadInfo { entry, segments })
    }

    /// Load a flat binary at `addr` and jump to it.
    pub fn load_binary(&mut self, data: &[u8], addr: u64) -> bool {
        if !self.cpu.bus.inner().write_ram(addr, data) {
            return false;
        }
        self.reset_cpu(addr);
        true
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&mut self, image: Vec<u8>) {
        self.cpu.bus.inner().load_disk(image);
    }

    /// Load a Linux kernel plus an optional initrd, build a DTB, and
    /// set up the boot registers (a0 = hartid 0, a1 = DTB address).
    /// `bootargs` is the kernel command line.
    ///
    /// The kernel may be an ELF (vmlinux) or a flat RISC-V Image
    /// binary (Debian's riscv64 kernels ship as PE/EFI-stubbed
    /// Images — the Image header magic `RSC\x05` at offset 0x38 is
    /// detected and the file is loaded flat at 0x80200000). Either
    /// way the kernel is entered in S-mode, as if handed off by SBI
    /// firmware (OpenSBI): a bare-metal ELF loaded with `load_elf`
    /// starts in M-mode instead.
    pub fn load_linux_kernel(
        &mut self,
        kernel: &[u8],
        initrd: Option<&[u8]>,
        bootargs: &str,
    ) -> Result<LoadInfo, LoadError> {
        let info = match self.load_elf(kernel) {
            Ok(info) => info,
            Err(_) if is_flat_image(kernel) => {
                // Flat Image: load at 0x80200000 (RAM_BASE + 0x200000).
                let addr = KERNEL_FLAT_LOAD;
                if !self.cpu.bus.inner().write_ram(addr, kernel) {
                    return Err(LoadError::SegmentOutOfRam);
                }
                self.reset_cpu(addr);
                LoadInfo {
                    entry: addr,
                    segments: vec![Segment {
                        paddr: addr,
                        file_offset: 0,
                        file_size: kernel.len() as u64,
                        mem_size: kernel.len() as u64,
                    }],
                }
            }
            Err(e) => return Err(e),
        };
        // Initrd goes just below the DTB.
        let dtb_addr = RAM_BASE + self.ram_size - DTB_OFFSET_FROM_TOP;
        let mut initrd_range = None;
        if let Some(initrd) = initrd {
            let start = dtb_addr
                .checked_sub(initrd.len() as u64)
                .ok_or(LoadError::SegmentOutOfRam)?;
            if !self.cpu.bus.inner().write_ram(start, initrd) {
                return Err(LoadError::SegmentOutOfRam);
            }
            initrd_range = Some((start, start + initrd.len() as u64));
        }
        let dtb = crate::dtb::build_dtb(self.ram_size, bootargs, initrd_range);
        if !self.cpu.bus.inner().write_ram(dtb_addr, &dtb) {
            return Err(LoadError::SegmentOutOfRam);
        }
        self.cpu.set_reg(10, 0); // a0 = hartid
        self.cpu.set_reg(11, dtb_addr); // a1 = DTB
                                        // Firmware handoff: the kernel runs in S-mode, not M-mode.
                                        // Like OpenSBI, delegate to S the exceptions S-mode can handle
                                        // and the supervisor interrupts.
        self.cpu.csrs.apply_handoff_delegation();
        self.cpu.privilege = PrivilegeMode::Supervisor;
        self.dtb_addr = Some(dtb_addr);
        Ok(info)
    }

    fn reset_cpu(&mut self, entry: u64) {
        self.cpu.regs = [0; 32];
        self.cpu.fregs = [0; 32];
        self.cpu.pc = entry;
        self.cpu.privilege = PrivilegeMode::Machine;
        self.cpu.reservation = None;
        self.cpu.csrs = CsrFile::new();
        self.cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
        self.cpu.cycles = 0;
        self.cpu.instret = 0;
        self.cpu.halted = false;
        self.cpu.wfi = false;
        self.cpu.set_reg(2, RAM_BASE + self.ram_size - 16);
        self.mtip_forwarded_mtimecmp = None;
        self.dtb_addr = None;
    }

    /// Feed a byte to the guest UART (keyboard / terminal input).
    pub fn push_input(&mut self, b: u8) {
        self.cpu.bus.inner().push_input(b);
    }

    /// Wire host stdin into the guest UART: bytes the sender's
    /// thread reads from host stdin are drained into the UART
    /// once per run step (see [`SystemEmulator::pump`]). The
    /// reader thread lives in the caller (the CLI spawns one that
    /// blocks on stdin and forwards bytes over the channel); the
    /// emulation loop itself never blocks on stdin. Drop the
    /// sender (or just never send) and the guest runs headless
    /// exactly as before.
    pub fn set_stdin_receiver(&mut self, rx: Receiver<u8>) {
        self.stdin_rx = Some(rx);
    }

    /// Mirror the guest UART output to host stdout (the CLI enables
    /// this for `--system` / `--kernel` runs).
    pub fn set_uart_echo(&mut self, echo: bool) {
        self.cpu.bus.inner().uart.echo_stdout = echo;
    }

    /// Bytes the guest has written to the UART so far (also the SBI
    /// console output).
    pub fn uart_output(&mut self) -> &[u8] {
        &self.cpu.bus.inner().uart.output
    }

    /// Advance the CLINT one core cycle and push the device pending
    /// bits into MIP. Called once per run step (and once per WFI
    /// wake check). MTIP is suppressed while the guest's current
    /// mtimecmp is the one already forwarded to STIP; STIP itself
    /// is level-driven from the timer, so it clears when the guest
    /// programs a new (future) timer via SBI TIME set_timer.
    /// SEIP comes straight from the PLIC's S context — a kernel
    /// enables S-context sources, and there is no M firmware to set
    /// M-context enables — while MEIP comes from the M context.
    fn pump(&mut self) {
        let (mtip, msip, meip, seip, stip) = {
            let bus = self.cpu.bus.inner();
            bus.clint.tick(1);
            let pending = bus.clint.timer_pending();
            let mtip = pending && self.mtip_forwarded_mtimecmp != Some(bus.clint.mtimecmp);
            (
                mtip,
                bus.clint.msip != 0,
                bus.plic.irq_pending(0),
                bus.plic.irq_pending(1),
                pending,
            )
        };
        self.cpu.set_interrupt_pending(MIP_MTIP, mtip);
        self.cpu.set_interrupt_pending(MIP_MSIP, msip);
        self.cpu.set_interrupt_pending(MIP_MEIP, meip);
        self.cpu.set_interrupt_pending(MIP_SEIP, seip);
        self.cpu.set_interrupt_pending(MIP_STIP, stip);
        self.cpu.bus.inner().pump_input();
        // Host stdin forwarding: drain whatever the CLI's reader
        // thread has queued into the UART (raising its PLIC IRQ,
        // as `push_input` does). `try_recv` never blocks, so a
        // quiet stdin costs one empty channel poll per step.
        if let Some(rx) = &self.stdin_rx {
            while let Ok(b) = rx.try_recv() {
                self.cpu.bus.inner().push_input(b);
            }
        }
    }

    /// The minimal M-mode firmware for a machine interrupt taken
    /// with no M handler installed (pc == 0 after the take): forward
    /// it to the S-level pending bit and MRET back to the interrupted
    /// code. Returns false for an interrupt this firmware cannot
    /// forward (the run then fails rather than spinning on it).
    fn forward_machine_interrupt(&mut self, cause: u64) -> bool {
        match cause {
            7 => {
                // Machine timer: remember which mtimecmp this firing
                // belongs to, so the pump does not re-assert MTIP
                // until the guest programs a new timer.
                let mtimecmp = self.cpu.bus.inner().clint.mtimecmp;
                self.mtip_forwarded_mtimecmp = Some(mtimecmp);
                self.cpu.set_interrupt_pending(MIP_MTIP, false);
                self.cpu.set_interrupt_pending(MIP_STIP, true);
            }
            11 => {
                // Machine external: forward to the S-level bit.
                self.cpu.set_interrupt_pending(MIP_SEIP, true);
            }
            3 => {
                // Machine software: forward to the S-level bit.
                self.cpu.set_interrupt_pending(MIP_SSIP, true);
            }
            _ => return false,
        }
        self.cpu.mret();
        true
    }

    /// Run until the guest halts, the step budget runs out, or the
    /// guest fails (trap to an uninstalled handler, ECALL from
    /// M-mode, ...).
    pub fn run(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let mut steps = 0u64;
        while steps < opts.max_steps {
            if opts.trace {
                self.trace_pc();
            }
            self.pump();
            match self.cpu.step() {
                StepOutcome::Ran => {}
                StepOutcome::Trapped(trap) => {
                    // The trap was already taken to the handler. If
                    // there is no handler (pc == 0: *tvec unset),
                    // the guest is lost — fail loudly, don't spin.
                    if self.cpu.pc == 0 {
                        return SystemRunResult {
                            outcome: SystemOutcome::Failed(format!(
                                "trap {:?} (tval {:#x}) taken to address 0 — no handler installed",
                                trap.kind, trap.tval
                            )),
                            steps: steps + 1,
                        };
                    }
                }
                StepOutcome::Ecall(kind) => {
                    // Only an ECALL that actually trapped to
                    // M-mode is an SBI call for this runner. A
                    // delegated ECALL — ECALL-U with medeleg bit
                    // 8 set, as Linux/RustOS set it — was already
                    // delivered to the S-mode handler at stvec by
                    // take_trap, and the kernel owns it: it is a
                    // syscall, not SBI. Handling it as SBI used
                    // to swallow the syscall (handle_sbi answered
                    // NOT_SUPPORTED for the syscall number) and
                    // return_from_ecall then jumped to the stale
                    // MEPC+4 — the kernel's last SBI return
                    // address — in U-mode, faulting the next
                    // fetch. So: M-mode after the step means
                    // firmware call; S-mode means delegated to
                    // the kernel — just keep running.
                    if self.cpu.privilege == PrivilegeMode::Machine {
                        match kind {
                            TrapKind::EcallS | TrapKind::EcallU => {
                                if crate::sbi::handle_sbi(&mut self.cpu) {
                                    // The ECALL was taken as a trap (mepc =
                                    // the ECALL, MPP = the caller). Advance
                                    // past it and return to the caller.
                                    self.cpu.return_from_ecall();
                                } else {
                                    return SystemRunResult {
                                        outcome: SystemOutcome::Failed(
                                            "SBI call not handled".to_string(),
                                        ),
                                        steps: steps + 1,
                                    };
                                }
                            }
                            _ => {
                                return SystemRunResult {
                                    outcome: SystemOutcome::Failed(
                                        "ECALL from M-mode with no firmware".to_string(),
                                    ),
                                    steps: steps + 1,
                                };
                            }
                        }
                    }
                }
                StepOutcome::Ebreak => {
                    // The proven core's halt convention: a0 = 0xdead,
                    // exit code in a1.
                    if self.cpu.reg(10) == 0xdead {
                        return SystemRunResult {
                            outcome: SystemOutcome::Halted(self.cpu.reg(11) as i64),
                            steps: steps + 1,
                        };
                    }
                    return SystemRunResult {
                        outcome: SystemOutcome::Failed(
                            "EBREAK (not the 0xdead halt convention)".to_string(),
                        ),
                        steps: steps + 1,
                    };
                }
                StepOutcome::Interrupt(cause) => {
                    // The interrupt was already taken to *tvec. When
                    // there is no M-mode handler (pc == 0), emulate
                    // the minimal M-mode firmware (forward + MRET);
                    // otherwise the guest's own handler runs — keep
                    // stepping.
                    if self.cpu.pc == 0 && !self.forward_machine_interrupt(cause) {
                        return SystemRunResult {
                            outcome: SystemOutcome::Failed(format!(
                                "machine interrupt {cause} with no handler installed"
                            )),
                            steps: steps + 1,
                        };
                    }
                }
                StepOutcome::Waiting => {
                    // No instruction executed: advance time so a
                    // timer can wake the CPU (10,000 cycles = 10,000
                    // mtime ticks per waiting step — the CLINT ticks
                    // 1:1 with cycles, so `time` == `mtime`). The
                    // cycle counter advances by the same amount:
                    // `time` is the cycle count, and if only `mtime`
                    // jumped, `mtime` would run ahead of `time` and
                    // every SBI re-arm (deadline = `time` + 100k)
                    // would land behind `mtime` — the tick would
                    // fire immediately, forever, and the scheduler
                    // would preempt every task every couple of
                    // steps (TOTAL_TICKS hit 193,907 in a 400M-step
                    // boot that way, and init starved).
                    self.cpu.bus.inner().clint.tick(10_000);
                    self.cpu.cycles = self.cpu.cycles.wrapping_add(10_000);
                }
                StepOutcome::Halted => {
                    return SystemRunResult {
                        outcome: SystemOutcome::Halted(0),
                        steps,
                    };
                }
            }
            steps += 1;
        }
        SystemRunResult {
            outcome: SystemOutcome::MaxSteps,
            steps,
        }
    }

    /// Trace one instruction (pc + decoded form) to stderr, in the
    /// user-mode runner's format.
    fn trace_pc(&mut self) {
        let pc = self.cpu.pc;
        match self.cpu.bus.fetch_u16(pc) {
            Ok(half) if half & 0x3 != 0x3 => {
                // Compressed instruction: expand, then decode.
                match rv_core::decode::expand_compressed(half) {
                    Some(expanded) => eprintln!(
                        "trace pc={pc:#x} raw={half:#06x} {:?}",
                        rv_core::decode(expanded)
                    ),
                    None => {
                        eprintln!("trace pc={pc:#x} raw={half:#06x} Illegal")
                    }
                }
            }
            Ok(half) => match self.cpu.bus.fetch_u16(pc.wrapping_add(2)) {
                Ok(hi) => {
                    let raw = half as u32 | ((hi as u32) << 16);
                    eprintln!(
                        "trace pc={pc:#x} raw={raw:#010x} {:?}",
                        rv_core::decode(raw)
                    );
                }
                Err(_) => eprintln!("trace pc={pc:#x} <unmapped>"),
            },
            Err(_) => eprintln!("trace pc={pc:#x} <unmapped>"),
        }
    }

    /// Dump all integer registers + pc to stderr (for `--dump-regs`).
    pub fn dump_regs(&self) {
        let names = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6",
        ];
        eprintln!("pc  = {:#018x}", self.cpu.pc);
        for (i, name) in names.iter().enumerate() {
            eprintln!("x{i:<2} {name:<4} = {:#018x}", self.cpu.reg(i));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtb::build_dtb;
    use rv_core::{
        CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MIP, CSR_MSTATUS, MIP_MTIP, MIP_STIP,
        MSTATUS_MPP_SHIFT,
    };

    /// The sample hello ELF from the proven core's workspace. It
    /// prints three lines (UART, SBI putchar, SBI DBCN) and halts
    /// with exit code 0. The path is relative to this crate's
    /// manifest dir in the sibling-clone layout (`../rv-devices`
    /// next to `riscv-emulator-android` under the same parent).
    fn hello_elf_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../riscv-emulator-android/sample/hello/hello.elf")
    }

    #[test]
    fn hello_elf_boots_and_prints_three_lines() {
        let path = hello_elf_path();
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("cannot read hello ELF at {}: {e}", path.display()));
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu.load_elf(&bytes).expect("hello ELF loads");
        assert_eq!(info.entry, RAM_BASE);
        // Bare-metal: no delegation, M-mode entry.
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIDELEG), 0);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Machine);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(
            emu.uart_output(),
            b"hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n"
        );
    }

    #[test]
    fn delegated_ecall_u_reaches_the_s_mode_handler() {
        // Regression: a delegated ECALL-U is a syscall to the
        // S-mode kernel, NOT an SBI call. The runner used to
        // treat every ECALL as SBI: handle_sbi answered
        // NOT_SUPPORTED for the syscall number and
        // return_from_ecall jumped to the stale MEPC+4 in
        // U-mode (RustOS init died on its first getpid with an
        // instruction page fault at the kernel's last SBI
        // return address). Hand-assembled guest (bare mode,
        // satp=0): S-mode installs stvec, drops to U-mode with
        // sepc=ucode; U-mode does one ECALL; the S handler
        // writes 'S' to the UART, advances sepc by 4 and srets;
        // U-mode then halts with exit code 0.
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 0x214];
        // S-mode setup at 0x80200000.
        put(&mut blob, 0x000, 0x0000_0297); // auipc t0, 0
        put(&mut blob, 0x004, 0x1002_8293); // addi t0, t0, 0x100 (handler)
        put(&mut blob, 0x008, 0x1052_9073); // csrw stvec, t0
        put(&mut blob, 0x00c, 0x0000_0297); // auipc t0, 0 (t0 = 0x8020000c)
        put(&mut blob, 0x010, 0x1f42_8293); // addi t0, t0, 0x1f4 (ucode)
        put(&mut blob, 0x014, 0x1412_9073); // csrw sepc, t0
        put(&mut blob, 0x018, 0x0200_0313); // addi t1, x0, 0x20 (SPIE)
        put(&mut blob, 0x01c, 0x1003_1073); // csrw sstatus, t1
        put(&mut blob, 0x020, 0x1020_0073); // sret
                                            // S-mode handler at 0x80200100.
        put(&mut blob, 0x100, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x104, 0x0530_0593); // addi a1, x0, 'S'
        put(&mut blob, 0x108, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x10c, 0x1410_22f3); // csrr t0, sepc
        put(&mut blob, 0x110, 0x0042_8293); // addi t0, t0, 4
        put(&mut blob, 0x114, 0x1412_9073); // csrw sepc, t0
        put(&mut blob, 0x118, 0x1020_0073); // sret
                                            // U-mode code at 0x80200200.
        put(&mut blob, 0x200, 0x0000_0073); // ecall
        put(&mut blob, 0x204, 0x0000_e537); // lui a0, 0xe (a0 = 0xe000)
        put(&mut blob, 0x208, 0xead5_0513); // addi a0, a0, -0x153 (0xdead)
        put(&mut blob, 0x20c, 0x0000_0593); // addi a1, x0, 0
        put(&mut blob, 0x210, 0x0010_0073); // ebreak (halt 0)
        let mut emu = SystemEmulator::with_default_ram();
        assert!(emu.load_binary(&blob, 0x8020_0000));
        emu.cpu.pc = 0x8020_0000;
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Firmware delegates ECALL-U to S-mode, as Linux/RustOS expect.
        emu.cpu.csrs.raw_write(CSR_MEDELEG, 0x100);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"S");
    }

    #[test]
    fn load_linux_kernel_flat_image_layout() {
        // A fake flat Image: magic RSC\x05 at 0x38, 0x1000 bytes.
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let initrd = b"fake-initrd";
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&image, Some(initrd), "console=ttyS0")
            .expect("flat Image loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD);
        // OpenSBI-style handoff: S-mode, delegation, a0/a1.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb109);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIDELEG), 0x222);
        assert_eq!(emu.cpu.reg(10), 0); // a0 = hartid
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        assert_eq!(emu.cpu.reg(11), dtb_addr); // a1 = DTB
        assert_eq!(emu.dtb_addr, Some(dtb_addr));
        // The DTB sits at dtb_addr with the FDT magic bytes
        // (0xd00dfeed, big-endian on the wire).
        let off = (dtb_addr - RAM_BASE) as usize;
        assert_eq!(
            &emu.cpu.bus.inner().ram[off..off + 4],
            &[0xd0, 0x0d, 0xfe, 0xed],
            "DTB magic at the DTB address"
        );
        // The initrd sits just below the DTB.
        let initrd_start = dtb_addr - initrd.len() as u64;
        let off = (initrd_start - RAM_BASE) as usize;
        assert_eq!(&emu.cpu.bus.inner().ram[off..off + initrd.len()], initrd);
    }

    #[test]
    fn load_linux_kernel_elf_kernel_gets_sbi_handoff() {
        // The hello ELF stands in for a vmlinux: it is a valid ELF
        // kernel as far as the loader is concerned.
        let bytes = std::fs::read(hello_elf_path()).expect("hello ELF present");
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&bytes, None, "console=ttyS0")
            .expect("ELF kernel loads");
        assert_eq!(info.entry, RAM_BASE);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb109);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(
            emu.cpu.reg(11),
            RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP
        );
    }

    #[test]
    fn load_elf_rejects_bad_files() {
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(
            emu.load_elf(b"not an elf"),
            Err(LoadError::BadElf("file too short to be an ELF"))
        );
        assert_eq!(
            emu.load_elf(&[0u8; 64]),
            Err(LoadError::BadElf("bad magic"))
        );
        // A flat Image is not an ELF either — but load_linux_kernel
        // accepts it; load_elf must not.
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        assert!(emu.load_elf(&image).is_err());
        assert!(emu.load_linux_kernel(&image, None, "").is_ok());
    }

    #[test]
    fn stdin_receiver_feeds_the_uart() {
        let mut emu = SystemEmulator::with_default_ram();
        let (tx, rx) = std::sync::mpsc::channel::<u8>();
        emu.set_stdin_receiver(rx);
        tx.send(b'k').unwrap();
        tx.send(b'\n').unwrap();
        emu.pump();
        // Both bytes reached the UART FIFO and raised its IRQ.
        assert_eq!(emu.cpu.bus.inner().uart.input.len(), 2);
        assert_ne!(emu.cpu.bus.inner().plic.pending & (1 << 10), 0);
        // A second pump with nothing queued changes nothing.
        emu.pump();
        assert_eq!(emu.cpu.bus.inner().uart.input.len(), 2);
    }

    #[test]
    fn dtb_builds_valid_header() {
        let dtb = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        let magic = u32::from_be_bytes(dtb[0..4].try_into().unwrap());
        assert_eq!(magic, 0xd00dfeed);
        let totalsize = u32::from_be_bytes(dtb[4..8].try_into().unwrap()) as usize;
        assert_eq!(totalsize, dtb.len());
        let version = u32::from_be_bytes(dtb[20..24].try_into().unwrap());
        assert_eq!(version, 17);
        assert!(dtb.len() > 40);
    }

    #[test]
    fn ebreak_dead_halts_with_exit_code() {
        let mut emu = SystemEmulator::with_default_ram();
        // ebreak at RAM_BASE; a0/a1 preset by the test harness.
        emu.cpu
            .bus
            .inner()
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.set_reg(10, 0xdead);
        emu.cpu.set_reg(11, 42);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(42));
    }

    #[test]
    fn ebreak_without_dead_magic_fails() {
        let mut emu = SystemEmulator::with_default_ram();
        emu.cpu
            .bus
            .inner()
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert!(matches!(result.outcome, SystemOutcome::Failed(_)));
    }

    #[test]
    fn trap_to_uninstalled_handler_fails() {
        let mut emu = SystemEmulator::with_default_ram();
        // 0xffffffff is an illegal instruction; mtvec is 0, so the
        // trap has nowhere to go.
        emu.cpu
            .bus
            .inner()
            .write_ram(RAM_BASE, &0xffff_ffffu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert!(
            matches!(result.outcome, SystemOutcome::Failed(_)),
            "got {:?} after {} steps",
            result.outcome,
            result.steps
        );
    }

    /// Craft the post-take_interrupt state by hand (M-mode, pc == 0
    /// because mtvec is unset, MEPC = the interrupted address, MPP =
    /// S) and check the firmware forward.
    fn forward_setup() -> SystemEmulator {
        let mut emu = SystemEmulator::with_default_ram();
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Machine;
        emu.cpu.pc = 0;
        emu.cpu.csrs.raw_write(CSR_MEPC, RAM_BASE + 0x100);
        let mstatus = emu.cpu.csrs.raw(CSR_MSTATUS);
        emu.cpu.csrs.raw_write(
            CSR_MSTATUS,
            (mstatus & !((0b11) << MSTATUS_MPP_SHIFT)) | (1 << MSTATUS_MPP_SHIFT),
        );
        emu
    }

    #[test]
    fn machine_timer_forward_returns_to_supervisor() {
        let mut emu = forward_setup();
        emu.cpu.bus.inner().clint.mtimecmp = 100;
        assert!(emu.forward_machine_interrupt(7));
        // MRET back to the interrupted S-mode code.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE + 0x100);
        // STIP is set for the kernel; MTIP is suppressed for this
        // mtimecmp value.
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        // The pump does not re-assert MTIP for the same mtimecmp...
        emu.cpu.bus.inner().clint.mtime = 200; // timer still pending
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        // ...but a new mtimecmp re-arms it.
        emu.cpu.bus.inner().clint.mtimecmp = 300;
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0); // mtime 200 < 300
        emu.cpu.bus.inner().clint.mtime = 300;
        emu.pump();
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
    }

    #[test]
    fn machine_interrupt_forward_other_causes() {
        let mut emu = forward_setup();
        assert!(emu.forward_machine_interrupt(11)); // MEI -> SEIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SEIP, 0);
        let mut emu = forward_setup();
        assert!(emu.forward_machine_interrupt(3)); // MSI -> SSIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SSIP, 0);
        let mut emu = forward_setup();
        assert!(!emu.forward_machine_interrupt(9)); // SEI: not forwardable
    }

    #[test]
    fn timer_interrupt_reaches_supervisor_through_the_run_loop() {
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.cpu
            .bus
            .inner()
            .write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Enable the machine timer interrupt; the timer is already
        // pending (mtime 0 >= mtimecmp 0).
        emu.cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        emu.cpu.bus.inner().clint.mtimecmp = 0;
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        // No guest timer handler exists (stvec is 0 and STI is not
        // taken without SIE), so the run just spins to the budget —
        // but the forward must have happened: STIP set, MTIP
        // suppressed, still in S-mode at the loop.
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE);
    }
}
