//! System-mode runner: bare-metal ELF boot + Linux kernel boot.
//!
//! [`SystemEmulator`] owns N [`SystemCpu`]s (`Cpu` over
//! [`Sv39Memory`](rv_core::Sv39Memory) over a shared [`SharedBus`])
//! and drives them the way a machine would. Hart 0 is `pub cpu`
//! (the field the GUI and tests have always used); harts 1..N-1
//! live in `extra_cpus`.
//!
//! * `load_elf` — bare-metal ELF: PT_LOAD segments to their physical
//!   addresses, BSS zeroed, CPU reset to M-mode, PC = entry, SP =
//!   top of RAM. No delegation (reset leaves medeleg/mideleg 0).
//!   Only hart 0 is started; the others stay stopped until the
//!   guest starts them with SBI HSM.
//! * `load_linux_kernel` — a Linux kernel, ELF (vmlinux) or flat
//!   Image (magic `RSC\x05` at 0x38, loaded at 0x80200000), plus an
//!   optional initrd placed just below the DTB; the DTB (see
//!   [`crate::dtb`]) sits 1 MiB below the top of RAM and lists all
//!   N harts. OpenSBI-style handoff: a0 = hartid 0, a1 = DTB
//!   address, delegation applied (`apply_handoff_delegation`),
//!   S-mode entry. A real vmlinux stores its PT_LOAD `p_paddr` as
//!   offsets from the start of RAM and `e_entry` as a kernel
//!   virtual address; those are relocated to physical RAM (see
//!   `relocate_linux_kernel_elf`) — a bare-metal ELF already
//!   uses absolute physical addresses and is left alone.
//! * The run loop steps the harts **round-robin, one step per hart
//!   per round, strictly in hart order** — deterministic, no
//!   wall-clock dependence: the same guest and the same input
//!   always produce the same interleaving. Each round ticks the
//!   CLINT once (1 mtime tick per round) and pumps the devices
//!   once. A hart asleep in WFI gets its cycle count resynced to
//!   `mtime` so `time` == `mtime` holds on every hart; if every
//!   running hart is waiting, time advances 10,000 ticks per round
//!   (the old single-hart behaviour).
//! * ECALL-S/U is intercepted as an SBI call (see [`crate::sbi`]),
//!   including HSM hart-start (the runner applies the queued start
//!   before the target hart's next step) and IPI (MSIP per hart).
//!   The run halts on the proven core's EBREAK convention (a0 =
//!   0xdead, exit code in a1), and emulates the minimal M-mode
//!   firmware a kernel needs: a machine timer interrupt taken with
//!   no M handler installed (mtvec=0) is forwarded to STIP and
//!   returned from with MRET, so the kernel's delegated STI handler
//!   runs. MTIP is suppressed after a forward until the guest
//!   programs a new mtimecmp, or the M-trap would retake forever
//!   and STI would never run.
//!
//! A trap or interrupt taken to address 0 (no handler installed) is
//! a guest failure, not a hang: the run stops with `Failed`.

use std::fmt;
use std::sync::mpsc::Receiver;

use rv_core::{
    Cpu, CsrFile, MemoryBus, PrivilegeMode, StepOutcome, Sv39Memory, TrapKind, CSR_MISA, MIP_MEIP,
    MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP,
};

use crate::bus::{HartState, SharedBus, SystemBus};
use crate::plic::Plic;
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

/// RISC-V Linux `PAGE_OFFSET`: the base of the kernel's direct map.
/// A real vmlinux stores every PT_LOAD `p_paddr` as an *offset* from
/// the start of the image (`p_paddr = vaddr - PAGE_OFFSET`) and
/// `e_entry` as a kernel virtual address (`0xffffffff80000000`),
/// not as absolute physical addresses — loading them verbatim writes
/// every segment below RAM_BASE and fails with `SegmentOutOfRam`.
/// (Joel's `readelf -l` on his built vmlinux: p_paddr 0x0, 0xe00000,
/// 0x1000000, 0x1200000, 0x1800000, 0x1a00000 — all below RAM_BASE.)
/// The image loads at `KERNEL_FLAT_LOAD` (RAM_BASE + 0x200000 =
/// 0x80200000): that is where a flat Image loads, where QEMU's
/// `-kernel` puts it, and where the kernel's link-time addresses
/// (e.g. `gp`) are only valid — so the true physical address is
/// `KERNEL_FLAT_LOAD + p_paddr`, and the entry is
/// `KERNEL_FLAT_LOAD + (e_entry - PAGE_OFFSET)`. Relocating by
/// RAM_BASE instead lands the whole image 2 MiB too low and the
/// kernel dies in its first instructions.
const LINUX_PAGE_OFFSET: u64 = 0xffff_ffff_8000_0000;

/// Relocate a Linux-kernel ELF from kernel-virtual offsets to
/// physical RAM addresses. Linux-kernel path ONLY — `load_elf`
/// (bare-metal) never calls this.
///
/// All-or-nothing per ELF: segments are relocated only when *every*
/// PT_LOAD `p_paddr` is below RAM_BASE (the vmlinux shape — a
/// bare-metal kernel like RustOS already uses absolute physical
/// addresses and is left alone). The entry is translated
/// independently whenever it lies in the kernel virtual range
/// (>= `LINUX_PAGE_OFFSET`); an entry that is already a RAM
/// address is left alone. The image base is `KERNEL_FLAT_LOAD`
/// (0x80200000), the same address the flat-Image path uses, so an
/// ELF kernel and a flat Image of the same kernel start at the same
/// address. Returned segments carry the relocated physical
/// addresses and the returned entry is the physical entry point, so
/// `LoadInfo` describes what was actually written and where the CPU
/// starts.
fn relocate_linux_kernel_elf(entry: u64, segments: Vec<Segment>) -> (u64, Vec<Segment>) {
    let relocate = !segments.is_empty() && segments.iter().all(|s| s.paddr < RAM_BASE);
    let segments = if relocate {
        segments
            .into_iter()
            .map(|mut s| {
                s.paddr += KERNEL_FLAT_LOAD;
                s
            })
            .collect()
    } else {
        segments
    };
    let entry = if entry >= LINUX_PAGE_OFFSET {
        KERNEL_FLAT_LOAD + (entry - LINUX_PAGE_OFFSET)
    } else {
        entry
    };
    (entry, segments)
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
    /// Hart 0 — the field the GUI and tests have always used.
    pub cpu: SystemCpu,
    /// Harts 1..N-1, in hart order.
    pub extra_cpus: Vec<SystemCpu>,
    pub ram_size: u64,
    /// Address of the DTB built for a Linux boot, if any.
    pub dtb_addr: Option<u64>,
    /// Host-stdin bytes queued by the CLI's reader thread (see
    /// `set_stdin_receiver`): drained into the UART once per run
    /// step. `None` when nothing feeds stdin (headless runs, the
    /// GUI) — the prompt still comes up, it just never gets typed
    /// input.
    stdin_rx: Option<Receiver<u8>>,
    /// Per hart: the mtimecmp value whose timer firing was already
    /// forwarded to STIP. MTIP stays suppressed until the guest
    /// programs a different mtimecmp (see [`SystemEmulator::pump`]).
    mtip_forwarded_mtimecmp: Vec<Option<u64>>,
}

impl SystemEmulator {
    /// One hart, `ram_size` bytes of RAM.
    pub fn new(ram_size: u64) -> Self {
        Self::with_harts(ram_size, 1)
    }

    /// `harts` CPUs sharing one bus/devices (1..=16; values below 1
    /// clamp to 1). Hart 0 starts; harts 1..N-1 are stopped until
    /// the guest starts them with SBI HSM hart-start.
    pub fn with_harts(ram_size: u64, harts: usize) -> Self {
        let harts = harts.max(1);
        let shared = SharedBus::new(SystemBus::with_harts(ram_size, harts));
        let mut cpu0 = Cpu::new(Sv39Memory::new(shared.clone()));
        cpu0.hart_id = 0;
        let mut extra = Vec::with_capacity(harts - 1);
        for i in 1..harts {
            let mut c = Cpu::new(Sv39Memory::new(shared.clone()));
            c.hart_id = i;
            extra.push(c);
        }
        Self {
            cpu: cpu0,
            extra_cpus: extra,
            ram_size,
            dtb_addr: None,
            stdin_rx: None,
            mtip_forwarded_mtimecmp: vec![None; harts],
        }
    }

    pub fn with_default_ram() -> Self {
        Self::new(RAM_SIZE_DEFAULT)
    }

    pub fn with_default_ram_harts(harts: usize) -> Self {
        Self::with_harts(RAM_SIZE_DEFAULT, harts)
    }

    /// Number of harts in this emulator.
    pub fn hart_count(&self) -> usize {
        1 + self.extra_cpus.len()
    }

    /// Mutable access to hart `hart`'s CPU (0 = `self.cpu`).
    fn cpu_for(&mut self, hart: usize) -> &mut SystemCpu {
        if hart == 0 {
            &mut self.cpu
        } else {
            &mut self.extra_cpus[hart - 1]
        }
    }

    /// Running state of hart `hart` (from the shared bus).
    fn hart_state(&mut self, hart: usize) -> HartState {
        self.cpu
            .bus
            .inner()
            .borrow()
            .hart_states
            .get(hart)
            .copied()
            .unwrap_or(HartState::Stopped)
    }

    /// PCs of all harts, in hart order (for `--dump-regs` and
    /// failure reports).
    pub fn hart_pcs(&self) -> Vec<u64> {
        let mut pcs = vec![self.cpu.pc];
        pcs.extend(self.extra_cpus.iter().map(|c| c.pc));
        pcs
    }

    /// Load a bare-metal ELF: segments to their physical addresses,
    /// BSS zeroed, CPU reset to M-mode, PC = entry, SP = top of RAM.
    /// No delegation: reset leaves medeleg/mideleg at 0. Only hart
    /// 0 is started; the others are reset to stopped.
    pub fn load_elf(&mut self, data: &[u8]) -> Result<LoadInfo, LoadError> {
        let (entry, segments) = parse_elf(data)?;
        if segments.is_empty() {
            return Err(LoadError::BadElf("no PT_LOAD segments"));
        }
        self.write_segments(data, &segments)?;
        self.reset_cpu(entry);
        Ok(LoadInfo { entry, segments })
    }

    /// Write PT_LOAD segments into RAM: file bytes, then BSS zeroing
    /// for `mem_size` past `file_size`. Shared by the bare-metal
    /// and Linux-kernel ELF paths — only the addresses differ (the
    /// kernel path relocates first, see
    /// [`relocate_linux_kernel_elf`]).
    fn write_segments(&mut self, data: &[u8], segments: &[Segment]) -> Result<(), LoadError> {
        for seg in segments {
            if seg.file_size > 0 {
                let off = seg.file_offset as usize;
                let len = seg.file_size as usize;
                let bytes = &data[off..off + len];
                if !self
                    .cpu
                    .bus
                    .inner()
                    .borrow_mut()
                    .write_ram(seg.paddr, bytes)
                {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
            if seg.mem_size > seg.file_size {
                let bss_addr = seg.paddr + seg.file_size;
                if !self
                    .cpu
                    .bus
                    .inner()
                    .borrow_mut()
                    .zero_ram(bss_addr, seg.mem_size - seg.file_size)
                {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
        }
        Ok(())
    }

    /// ELF load for a Linux kernel: like `load_elf`, but a vmlinux's
    /// segments/entry are relocated from kernel-virtual offsets to
    /// physical RAM first (see [`relocate_linux_kernel_elf`]).
    /// Bare-metal kernels already use absolute physical addresses,
    /// so relocation leaves them untouched.
    fn load_kernel_elf(&mut self, data: &[u8]) -> Result<LoadInfo, LoadError> {
        let (entry, segments) = parse_elf(data)?;
        if segments.is_empty() {
            return Err(LoadError::BadElf("no PT_LOAD segments"));
        }
        let (entry, segments) = relocate_linux_kernel_elf(entry, segments);
        self.write_segments(data, &segments)?;
        self.reset_cpu(entry);
        Ok(LoadInfo { entry, segments })
    }

    /// Load a flat binary at `addr` and jump to it.
    pub fn load_binary(&mut self, data: &[u8], addr: u64) -> bool {
        if !self.cpu.bus.inner().borrow_mut().write_ram(addr, data) {
            return false;
        }
        self.reset_cpu(addr);
        true
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&mut self, image: Vec<u8>) {
        self.cpu.bus.inner().borrow_mut().load_disk(image);
    }

    /// Load a Linux kernel plus an optional initrd, build a DTB, and
    /// set up the boot registers (a0 = hartid 0, a1 = DTB address).
    /// `bootargs` is the kernel command line.
    ///
    /// The kernel may be an ELF (vmlinux) or a flat RISC-V Image
    /// binary (Debian's riscv64 kernels ship as PE/EFI-stubbed
    /// Images — the Image header magic `RSC\x05` at offset 0x38 is
    /// detected and the file is loaded flat at 0x80200000). A
    /// vmlinux ELF is relocated from kernel-virtual offsets to
    /// physical RAM (see [`relocate_linux_kernel_elf`]); the image
    /// must end below the DTB/initrd reservation at the top of RAM.
    /// Either way the kernel is entered in S-mode, as if handed off
    /// by SBI firmware (OpenSBI): a bare-metal ELF loaded with
    /// `load_elf` starts in M-mode instead.
    pub fn load_linux_kernel(
        &mut self,
        kernel: &[u8],
        initrd: Option<&[u8]>,
        bootargs: &str,
    ) -> Result<LoadInfo, LoadError> {
        let info = match self.load_kernel_elf(kernel) {
            Ok(info) => info,
            Err(_) if is_flat_image(kernel) => {
                // Flat Image: load at 0x80200000 (RAM_BASE + 0x200000).
                let addr = KERNEL_FLAT_LOAD;
                if !self.cpu.bus.inner().borrow_mut().write_ram(addr, kernel) {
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
        // The DTB (and the initrd, when present) live at the top of
        // RAM; the kernel image must not reach them, or the DTB /
        // initrd write below would silently overwrite kernel bytes.
        // A relocated vmlinux is ~30-40 MiB and ends far below the
        // DTB at 1 MiB below the top of RAM, but check it instead
        // of assuming it.
        let dtb_addr = RAM_BASE + self.ram_size - DTB_OFFSET_FROM_TOP;
        let reserved_start = match &initrd {
            Some(initrd) => dtb_addr
                .checked_sub(initrd.len() as u64)
                .ok_or(LoadError::SegmentOutOfRam)?,
            None => dtb_addr,
        };
        if info
            .segments
            .iter()
            .any(|seg| seg.paddr.saturating_add(seg.mem_size) > reserved_start)
        {
            return Err(LoadError::SegmentOutOfRam);
        }
        // Initrd goes just below the DTB.
        let mut initrd_range = None;
        if let Some(initrd) = initrd {
            let start = reserved_start;
            if !self.cpu.bus.inner().borrow_mut().write_ram(start, initrd) {
                return Err(LoadError::SegmentOutOfRam);
            }
            initrd_range = Some((start, start + initrd.len() as u64));
        }
        let dtb =
            crate::dtb::build_dtb_multi(self.ram_size, bootargs, initrd_range, self.hart_count());
        if !self.cpu.bus.inner().borrow_mut().write_ram(dtb_addr, &dtb) {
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

    /// Reset hart 0 to `entry` (M-mode, fresh CSRs, SP = top of
    /// RAM) and reset every other hart to stopped with fresh state,
    /// so a second load after a run starts clean. Also resets the
    /// bus hart states and clears any queued HSM start requests.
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
        for cpu in &mut self.extra_cpus {
            cpu.regs = [0; 32];
            cpu.fregs = [0; 32];
            cpu.pc = 0;
            cpu.privilege = PrivilegeMode::Machine;
            cpu.reservation = None;
            cpu.csrs = CsrFile::new();
            cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
            cpu.cycles = 0;
            cpu.instret = 0;
            cpu.halted = false;
            cpu.wfi = false;
        }
        let n = self.hart_count();
        {
            let mut bus = self.cpu.bus.inner().borrow_mut();
            for (i, s) in bus.hart_states.iter_mut().enumerate() {
                *s = if i == 0 {
                    HartState::Started
                } else {
                    HartState::Stopped
                };
            }
            for r in bus.hart_start_reqs.iter_mut() {
                *r = None;
            }
        }
        self.mtip_forwarded_mtimecmp = vec![None; n];
        self.dtb_addr = None;
    }

    /// Apply queued SBI HSM hart-start requests: a started hart
    /// enters S-mode at the requested address with a0 = hartid and
    /// a1 = the opaque value the caller passed (the DTB address,
    /// for a kernel boot). Its cycle counter is set to the current
    /// `mtime` so `time` == `mtime` holds from its first step.
    fn apply_hart_start_requests(&mut self) {
        let reqs: Vec<Option<(u64, u64)>> = {
            let mut bus = self.cpu.bus.inner().borrow_mut();
            // Take each request out in place (leaving None): the
            // vec must keep its length, or a later hart_start
            // would index out of bounds. `std::mem::take` on the
            // whole vec would empty it.
            bus.hart_start_reqs.iter_mut().map(|r| r.take()).collect()
        };
        let mtime = self.cpu.bus.inner().borrow().clint.mtime;
        let ram_size = self.ram_size;
        for (hart, req) in reqs.into_iter().enumerate() {
            if let Some((start_addr, opaque)) = req {
                let cpu = self.cpu_for(hart);
                cpu.regs = [0; 32];
                cpu.fregs = [0; 32];
                cpu.pc = start_addr;
                cpu.privilege = PrivilegeMode::Supervisor;
                cpu.reservation = None;
                cpu.csrs = CsrFile::new();
                cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
                cpu.csrs.apply_handoff_delegation();
                cpu.cycles = mtime;
                cpu.instret = 0;
                cpu.halted = false;
                cpu.wfi = false;
                cpu.set_reg(10, hart as u64); // a0 = hartid
                cpu.set_reg(11, opaque); // a1 = opaque (DTB address)
                cpu.set_reg(2, RAM_BASE + ram_size - 16);
            }
        }
    }

    /// Feed a byte to the guest UART (keyboard / terminal input).
    pub fn push_input(&mut self, b: u8) {
        self.cpu.bus.inner().borrow_mut().push_input(b);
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
        self.cpu.bus.inner().borrow_mut().uart.echo_stdout = echo;
    }

    /// Bytes the guest has written to the UART so far (also the SBI
    /// console output). A copy: the UART output lives behind the
    /// shared bus's `RefCell`, so a borrow cannot be handed out.
    pub fn uart_output(&mut self) -> Vec<u8> {
        self.cpu.bus.inner().borrow().uart.output.clone()
    }

    /// Advance the CLINT one core cycle and push the device pending
    /// bits into every hart's MIP. Called once per run round (and
    /// once per WFI wake check). MTIP is suppressed while the
    /// guest's current mtimecmp is the one already forwarded to
    /// STIP on that hart; STIP itself is level-driven from the
    /// timer, so it clears when the guest programs a new (future)
    /// timer via SBI TIME set_timer. SEIP comes straight from the
    /// PLIC's S context for that hart — a kernel enables S-context
    /// sources, and there is no M firmware to set M-context enables
    /// — while MEIP comes from the M context.
    fn pump(&mut self) {
        let states: Vec<(bool, bool, bool, bool, bool)> = {
            let mut bus = self.cpu.bus.inner().borrow_mut();
            bus.clint.tick(1);
            let n = bus.hart_count();
            let mut states = Vec::with_capacity(n);
            for h in 0..n {
                let pending = bus.clint.timer_pending(h);
                let mtip = pending
                    && self.mtip_forwarded_mtimecmp.get(h).copied().flatten()
                        != Some(bus.clint.mtimecmp(h));
                states.push((
                    mtip,
                    bus.clint.msip(h) != 0,
                    bus.plic.irq_pending(Plic::context(h, 0)),
                    bus.plic.irq_pending(Plic::context(h, 1)),
                    pending,
                ));
            }
            states
        };
        for (h, (mtip, msip, meip, seip, stip)) in states.into_iter().enumerate() {
            let cpu = self.cpu_for(h);
            cpu.set_interrupt_pending(MIP_MTIP, mtip);
            cpu.set_interrupt_pending(MIP_MSIP, msip);
            cpu.set_interrupt_pending(MIP_MEIP, meip);
            cpu.set_interrupt_pending(MIP_SEIP, seip);
            cpu.set_interrupt_pending(MIP_STIP, stip);
        }
        self.cpu.bus.inner().borrow_mut().pump_input();
        // Host stdin forwarding: drain whatever the CLI's reader
        // thread has queued into the UART (raising its PLIC IRQ,
        // as `push_input` does). `try_recv` never blocks, so a
        // quiet stdin costs one empty channel poll per step.
        if let Some(rx) = &self.stdin_rx {
            while let Ok(b) = rx.try_recv() {
                self.cpu.bus.inner().borrow_mut().push_input(b);
            }
        }
    }

    /// The minimal M-mode firmware for a machine interrupt taken
    /// with no M handler installed (pc == 0 after the take): forward
    /// it to the S-level pending bit and MRET back to the interrupted
    /// code. Returns false for an interrupt this firmware cannot
    /// forward (the run then fails rather than spinning on it).
    fn forward_machine_interrupt(&mut self, hart: usize, cause: u64) -> bool {
        match cause {
            7 => {
                // Machine timer: remember which mtimecmp this firing
                // belongs to, so the pump does not re-assert MTIP
                // until the guest programs a new timer.
                let mtimecmp = self.cpu.bus.inner().borrow().clint.mtimecmp(hart);
                if hart >= self.mtip_forwarded_mtimecmp.len() {
                    self.mtip_forwarded_mtimecmp.resize(hart + 1, None);
                }
                self.mtip_forwarded_mtimecmp[hart] = Some(mtimecmp);
                let cpu = self.cpu_for(hart);
                cpu.set_interrupt_pending(MIP_MTIP, false);
                cpu.set_interrupt_pending(MIP_STIP, true);
            }
            11 => {
                // Machine external: forward to the S-level bit.
                let cpu = self.cpu_for(hart);
                cpu.set_interrupt_pending(MIP_SEIP, true);
            }
            3 => {
                // Machine software: forward to the S-level bit.
                let cpu = self.cpu_for(hart);
                cpu.set_interrupt_pending(MIP_SSIP, true);
            }
            _ => return false,
        }
        self.cpu_for(hart).mret();
        true
    }

    /// Step hart 0 once (the single-hart entry point; `run` steps
    /// every hart through [`SystemEmulator::step_hart`]).
    pub fn step(&mut self) -> StepOutcome {
        self.step_hart(0)
    }

    /// Step hart `hart` once. A stopped hart does nothing
    /// (`StepOutcome::Waiting`, so the run loop's time-advance
    /// treats it like a sleeper rather than a runner). A hart with
    /// a queued-but-not-yet-applied HSM start request also waits:
    /// `handle_sbi` marks it Started the moment hart_start
    /// returns, but its pc is only initialized by
    /// `apply_hart_start_requests` at the top of the next round —
    /// stepping it in between would fetch at pc 0.
    pub fn step_hart(&mut self, hart: usize) -> StepOutcome {
        if self.hart_state(hart) == HartState::Stopped {
            return StepOutcome::Waiting;
        }
        let pending_start = self
            .cpu
            .bus
            .inner()
            .borrow()
            .hart_start_reqs
            .get(hart)
            .copied()
            .flatten()
            .is_some();
        if pending_start {
            return StepOutcome::Waiting;
        }
        self.cpu_for(hart).step()
    }

    /// Run until the guest halts, the step budget runs out, or the
    /// guest fails (trap to an uninstalled handler, ECALL from
    /// M-mode, ...). The harts step round-robin, one step per hart
    /// per round, in hart order; `steps` counts hart-steps (a round
    /// of 4 harts is 4 steps). A hart asleep in WFI gets its cycle
    /// count resynced to `mtime` before its step, so `time` ==
    /// `mtime` holds on every hart.
    pub fn run(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let mut steps = 0u64;
        let harts = self.hart_count();
        while steps < opts.max_steps {
            self.apply_hart_start_requests();
            self.pump();
            let mut all_waiting = true;
            for hart in 0..harts {
                if self.hart_state(hart) == HartState::Stopped {
                    continue;
                }
                if opts.trace {
                    self.trace_pc_hart(hart);
                }
                // A hart asleep in WFI wakes on a pending interrupt;
                // keep its `time` CSR in step with `mtime` so a
                // deadline computed from `time` does not land in
                // the past the moment it wakes.
                let wfi = self.cpu_for(hart).wfi;
                if wfi {
                    let mtime = self.cpu.bus.inner().borrow().clint.mtime;
                    self.cpu_for(hart).cycles = mtime;
                }
                match self.step_hart(hart) {
                    StepOutcome::Ran => {
                        all_waiting = false;
                    }
                    StepOutcome::Trapped(trap) => {
                        all_waiting = false;
                        // The trap was already taken to the handler. If
                        // there is no handler (pc == 0: *tvec unset),
                        // the guest is lost — fail loudly, don't spin.
                        let pc0 = self.cpu_for(hart).pc == 0;
                        if pc0 {
                            return SystemRunResult {
                                outcome: SystemOutcome::Failed(format!(
                                    "hart {hart}: trap {:?} (tval {:#x}) taken to address 0 — no handler installed",
                                    trap.kind, trap.tval
                                )),
                                steps: steps + 1,
                            };
                        }
                    }
                    StepOutcome::Ecall(kind) => {
                        all_waiting = false;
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
                        if self.cpu_for(hart).privilege == PrivilegeMode::Machine {
                            match kind {
                                TrapKind::EcallS | TrapKind::EcallU => {
                                    let cpu = self.cpu_for(hart);
                                    if crate::sbi::handle_sbi(cpu) {
                                        // The ECALL was taken as a trap (mepc =
                                        // the ECALL, MPP = the caller). Advance
                                        // past it and return to the caller.
                                        cpu.return_from_ecall();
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
                        let cpu = self.cpu_for(hart);
                        if cpu.reg(10) == 0xdead {
                            return SystemRunResult {
                                outcome: SystemOutcome::Halted(cpu.reg(11) as i64),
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
                        all_waiting = false;
                        // The interrupt was already taken to *tvec. When
                        // there is no M-mode handler (pc == 0), emulate
                        // the minimal M-mode firmware (forward + MRET);
                        // otherwise the guest's own handler runs — keep
                        // stepping.
                        let pc0 = self.cpu_for(hart).pc == 0;
                        if pc0 && !self.forward_machine_interrupt(hart, cause) {
                            return SystemRunResult {
                                outcome: SystemOutcome::Failed(format!(
                                    "hart {hart}: machine interrupt {cause} with no handler installed"
                                )),
                                steps: steps + 1,
                            };
                        }
                    }
                    StepOutcome::Waiting => {
                        // No instruction executed: this hart is asleep
                        // in WFI (or stopped). Time advances below
                        // only when every running hart is waiting.
                    }
                    StepOutcome::Halted => {
                        return SystemRunResult {
                            outcome: SystemOutcome::Halted(0),
                            steps,
                        };
                    }
                }
                steps += 1;
                if steps >= opts.max_steps {
                    break;
                }
            }
            if all_waiting {
                // No hart made progress: advance time so a timer can
                // wake a sleeper (10,000 cycles = 10,000 mtime ticks
                // per waiting round — the CLINT ticks 1:1 with
                // cycles, so `time` == `mtime`). Every hart's cycle
                // counter advances by the same amount: `time` is the
                // cycle count, and if only `mtime` jumped, `mtime`
                // would run ahead of `time` and every SBI re-arm
                // (deadline = `time` + 100k) would land behind
                // `mtime` — the tick would fire immediately, forever,
                // and the scheduler would preempt every task every
                // couple of steps (TOTAL_TICKS hit 193,907 in a 400M-step
                // boot that way, and init starved).
                self.cpu.bus.inner().borrow_mut().clint.tick(10_000);
                for h in 0..harts {
                    let cpu = self.cpu_for(h);
                    cpu.cycles = cpu.cycles.wrapping_add(10_000);
                }
            }
        }
        SystemRunResult {
            outcome: SystemOutcome::MaxSteps,
            steps,
        }
    }

    /// Trace one instruction (pc + decoded form) to stderr, in the
    /// user-mode runner's format.
    fn trace_pc_hart(&mut self, hart: usize) {
        let cpu = self.cpu_for(hart);
        let pc = cpu.pc;
        match cpu.bus.fetch_u16(pc) {
            Ok(half) if half & 0x3 != 0x3 => {
                // Compressed instruction: expand, then decode.
                match rv_core::decode::expand_compressed(half) {
                    Some(expanded) => eprintln!(
                        "trace hart={hart} pc={pc:#x} raw={half:#06x} {:?}",
                        rv_core::decode(expanded)
                    ),
                    None => {
                        eprintln!("trace hart={hart} pc={pc:#x} raw={half:#06x} Illegal")
                    }
                }
            }
            Ok(half) => match cpu.bus.fetch_u16(pc.wrapping_add(2)) {
                Ok(hi) => {
                    let raw = half as u32 | ((hi as u32) << 16);
                    eprintln!(
                        "trace hart={hart} pc={pc:#x} raw={raw:#010x} {:?}",
                        rv_core::decode(raw)
                    );
                }
                Err(_) => eprintln!("trace hart={hart} pc={pc:#x} <unmapped>"),
            },
            Err(_) => eprintln!("trace hart={hart} pc={pc:#x} <unmapped>"),
        }
    }

    /// Dump all integer registers + pc to stderr (for `--dump-regs`).
    pub fn dump_regs(&self) {
        self.dump_regs_hart(0);
    }

    /// Dump every hart's registers + pc to stderr.
    pub fn dump_all_regs(&self) {
        for hart in 0..self.hart_count() {
            eprintln!("--- hart {hart} ---");
            self.dump_regs_hart(hart);
        }
    }

    fn dump_regs_hart(&self, hart: usize) {
        let names = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6",
        ];
        let cpu = if hart == 0 {
            &self.cpu
        } else {
            &self.extra_cpus[hart - 1]
        };
        eprintln!("pc  = {:#018x}", cpu.pc);
        for (i, name) in names.iter().enumerate() {
            eprintln!("x{i:<2} {name:<4} = {:#018x}", cpu.reg(i));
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
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIDELEG), 0x222);
        assert_eq!(emu.cpu.reg(10), 0); // a0 = hartid
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        assert_eq!(emu.cpu.reg(11), dtb_addr); // a1 = DTB
        assert_eq!(emu.dtb_addr, Some(dtb_addr));
        // The DTB sits at dtb_addr with the FDT magic bytes
        // (0xd00dfeed, big-endian on the wire).
        let off = (dtb_addr - RAM_BASE) as usize;
        assert_eq!(
            &emu.cpu.bus.inner().borrow().ram[off..off + 4],
            &[0xd0, 0x0d, 0xfe, 0xed],
            "DTB magic at the DTB address"
        );
        // The initrd sits just below the DTB.
        let initrd_start = dtb_addr - initrd.len() as u64;
        let off = (initrd_start - RAM_BASE) as usize;
        assert_eq!(
            &emu.cpu.bus.inner().borrow().ram[off..off + initrd.len()],
            initrd
        );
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
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(
            emu.cpu.reg(11),
            RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP
        );
    }

    /// Build a minimal ELF64-LE RISC-V executable in memory for
    /// loader tests. `segments` are (p_vaddr, p_paddr, file bytes,
    /// mem_size); file bytes are laid out in file order after the
    /// program headers.
    fn make_test_elf(entry: u64, segments: &[(u64, u64, &[u8], u64)]) -> Vec<u8> {
        let phnum = segments.len();
        let phoff = 64u64;
        let mut data_off = phoff + 56 * phnum as u64;
        let mut offsets = Vec::with_capacity(phnum);
        for (_, _, bytes, _) in segments {
            offsets.push(data_off);
            data_off += bytes.len() as u64;
        }
        let mut elf = vec![0u8; data_off as usize];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // 64-bit
        elf[5] = 1; // little-endian
        elf[6] = 1; // ELF version
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[24..32].copy_from_slice(&entry.to_le_bytes());
        elf[32..40].copy_from_slice(&phoff.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());
        for (i, (vaddr, paddr, bytes, memsz)) in segments.iter().enumerate() {
            let off = phoff as usize + i * 56;
            elf[off..off + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
            elf[off + 4..off + 8].copy_from_slice(&5u32.to_le_bytes()); // R+X
            elf[off + 8..off + 16].copy_from_slice(&offsets[i].to_le_bytes());
            elf[off + 16..off + 24].copy_from_slice(&vaddr.to_le_bytes());
            elf[off + 24..off + 32].copy_from_slice(&paddr.to_le_bytes());
            elf[off + 32..off + 40].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            elf[off + 40..off + 48].copy_from_slice(&memsz.to_le_bytes());
            elf[off + 48..off + 56].copy_from_slice(&0x1000u64.to_le_bytes());
            let start = offsets[i] as usize;
            elf[start..start + bytes.len()].copy_from_slice(bytes);
        }
        elf
    }

    #[test]
    fn load_linux_kernel_relocates_vmlinux_offsets() {
        // Joel's real vmlinux (`readelf -l`): every PT_LOAD p_paddr
        // is an offset from the image start (0x0, 0xe00000,
        // 0x1000000, 0x1200000, 0x1800000, 0x1a00000) and e_entry is
        // the kernel virtual address of the image start
        // (0xffffffff80000000). The image base is KERNEL_FLAT_LOAD
        // (0x80200000) — the same address the flat-Image path and
        // QEMU use. Relocating by RAM_BASE instead landed the whole
        // image 2 MiB too low (entry 0x80000000) and the kernel died
        // in its first ~24 instructions.
        let elf = make_test_elf(
            0xffff_ffff_8000_0000,
            &[
                // First segment: real file bytes at the image start,
                // 2 MiB mostly BSS.
                (0xffff_ffff_8000_0000, 0x0, &[0x11; 0x100], 0x200000),
                (0xffff_ffff_80e0_0000, 0xe00000, &[0xAA; 0x1000], 0x1000),
                (0xffff_ffff_8100_0000, 0x1000000, &[0xBB; 0x2000], 0x3000),
                (0xffff_ffff_8120_0000, 0x1200000, &[0xCC; 0x100], 0x100),
            ],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "console=ttyS0")
            .expect("vmlinux-shaped ELF loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD);
        assert_eq!(
            info.segments.iter().map(|s| s.paddr).collect::<Vec<_>>(),
            vec![
                KERNEL_FLAT_LOAD,
                KERNEL_FLAT_LOAD + 0xe00000,
                KERNEL_FLAT_LOAD + 0x1000000,
                KERNEL_FLAT_LOAD + 0x1200000,
            ]
        );
        // File bytes landed at the relocated addresses; BSS zeroed.
        // No collision with the DTB reservation at the top of RAM,
        // and the DTB is really there.
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        assert!(info
            .segments
            .iter()
            .all(|s| s.paddr + s.mem_size <= dtb_addr));
        {
            let borrowed = emu.cpu.bus.inner().borrow();
            let ram = &borrowed.ram;
            // The 2 MiB below the image start stays zero.
            assert!(ram[0..0x200000].iter().all(|&b| b == 0));
            assert_eq!(&ram[0x200000..0x200100], &[0x11; 0x100][..]);
            assert!(ram[0x200100..0x400000].iter().all(|&b| b == 0));
            assert_eq!(&ram[0x1000000..0x1001000], &[0xAA; 0x1000][..]);
            assert_eq!(&ram[0x1200000..0x1202000], &[0xBB; 0x2000][..]);
            assert_eq!(&ram[0x1400000..0x1400100], &[0xCC; 0x100][..]);
            assert!(ram[0x1202000..0x1203000].iter().all(|&b| b == 0));
            assert_eq!(
                &ram[(dtb_addr - RAM_BASE) as usize..(dtb_addr - RAM_BASE) as usize + 4],
                &[0xd0, 0x0d, 0xfe, 0xed]
            );
        }
        // S-mode handoff as usual.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(emu.cpu.reg(11), dtb_addr);
    }

    #[test]
    fn load_linux_kernel_entry_offset_within_image() {
        // The entry translation is an offset from the image start
        // too: an entry 2 MiB into the image starts 2 MiB past
        // KERNEL_FLAT_LOAD, not at RAM_BASE + 2 MiB.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[0x11; 0x10], 0x10)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("mid-image entry loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD + 0x200000);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD + 0x200000);
        assert_eq!(info.segments[0].paddr, KERNEL_FLAT_LOAD);
    }

    #[test]
    fn load_linux_kernel_elf_and_flat_image_agree_on_load_address() {
        // The ELF path and the flat-Image path must start the same
        // kernel at the same address: KERNEL_FLAT_LOAD. Before the
        // fix the ELF path started 2 MiB lower (RAM_BASE), so the
        // same kernel booted flat but died instantly as an ELF.
        let mut image = vec![0u8; 0x1000];
        image[0..0x10].copy_from_slice(&[0x5A; 0x10]);
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let elf = make_test_elf(
            0xffff_ffff_8000_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[0x5A; 0x10], 0x10)],
        );
        let mut flat_emu = SystemEmulator::with_default_ram();
        let flat_info = flat_emu
            .load_linux_kernel(&image, None, "")
            .expect("flat image loads");
        let mut elf_emu = SystemEmulator::with_default_ram();
        let elf_info = elf_emu
            .load_linux_kernel(&elf, None, "")
            .expect("ELF loads");
        assert_eq!(flat_info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(elf_info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(elf_emu.cpu.pc, flat_emu.cpu.pc);
        let flat_ram = flat_emu.cpu.bus.inner().borrow();
        let elf_ram = elf_emu.cpu.bus.inner().borrow();
        assert_eq!(
            &flat_ram.ram[0x200000..0x200010],
            &elf_ram.ram[0x200000..0x200010]
        );
    }

    #[test]
    fn load_linux_kernel_keeps_absolute_addresses() {
        // RustOS-shaped ELF: absolute p_paddr, RAM entry — the
        // relocation must leave it exactly as before.
        let elf = make_test_elf(
            0x8020_0000,
            &[(0x8020_0000, 0x8020_0000, &[0x11; 0x80], 0x100)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("absolute ELF loads");
        assert_eq!(info.entry, 0x8020_0000);
        assert_eq!(emu.cpu.pc, 0x8020_0000);
        assert_eq!(info.segments[0].paddr, 0x8020_0000);
        let borrowed = emu.cpu.bus.inner().borrow();
        assert_eq!(&borrowed.ram[0x200000..0x200080], &[0x11; 0x80][..]);
        assert!(borrowed.ram[0x200080..0x200100].iter().all(|&b| b == 0));
    }

    #[test]
    fn load_linux_kernel_keeps_ram_entry_when_segments_relocate() {
        // Mixed shape: segments are RAM offsets but the entry is
        // already a physical RAM address — the entry is left alone.
        let elf = make_test_elf(
            0x8020_0000,
            &[(0xffff_ffff_80e0_0000, 0xe00000, &[0xAA; 0x10], 0x10)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("mixed-shape ELF loads");
        assert_eq!(info.entry, 0x8020_0000);
        assert_eq!(emu.cpu.pc, 0x8020_0000);
        assert_eq!(info.segments[0].paddr, KERNEL_FLAT_LOAD + 0xe00000);
    }

    #[test]
    fn load_elf_does_not_relocate_vmlinux_offsets() {
        // The relocation is Linux-kernel-path only: bare-metal
        // load_elf still takes p_paddr literally, so a
        // vmlinux-shaped ELF is still refused there.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[], 0x200000)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(emu.load_elf(&elf), Err(LoadError::SegmentOutOfRam));
    }

    #[test]
    fn load_linux_kernel_rejects_image_reaching_the_dtb() {
        // A segment whose memory image runs into the DTB reservation
        // at the top of RAM is refused instead of letting the DTB
        // write clobber it.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(
                0xffff_ffff_8000_0000,
                0x0,
                &[0xAA; 0x10],
                0x8000000, // 128 MiB image
            )],
        );
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(
            emu.load_linux_kernel(&elf, None, ""),
            Err(LoadError::SegmentOutOfRam)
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
        assert_eq!(emu.cpu.bus.inner().borrow().uart.input.len(), 2);
        assert_ne!(emu.cpu.bus.inner().borrow().plic.pending & (1 << 10), 0);
        // A second pump with nothing queued changes nothing.
        emu.pump();
        assert_eq!(emu.cpu.bus.inner().borrow().uart.input.len(), 2);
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
            .borrow_mut()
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
            .borrow_mut()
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
            .borrow_mut()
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
        emu.cpu.bus.inner().borrow_mut().clint.set_mtimecmp(0, 100);
        assert!(emu.forward_machine_interrupt(0, 7));
        // MRET back to the interrupted S-mode code.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE + 0x100);
        // STIP is set for the kernel; MTIP is suppressed for this
        // mtimecmp value.
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        // The pump does not re-assert MTIP for the same mtimecmp...
        emu.cpu.bus.inner().borrow_mut().clint.mtime = 200; // timer still pending
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        // ...but a new mtimecmp re-arms it.
        emu.cpu.bus.inner().borrow_mut().clint.set_mtimecmp(0, 300);
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0); // mtime 200 < 300
        emu.cpu.bus.inner().borrow_mut().clint.mtime = 300;
        emu.pump();
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
    }

    #[test]
    fn machine_interrupt_forward_other_causes() {
        let mut emu = forward_setup();
        assert!(emu.forward_machine_interrupt(0, 11)); // MEI -> SEIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SEIP, 0);
        let mut emu = forward_setup();
        assert!(emu.forward_machine_interrupt(0, 3)); // MSI -> SSIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SSIP, 0);
        let mut emu = forward_setup();
        assert!(!emu.forward_machine_interrupt(0, 9)); // SEI: not forwardable
    }

    #[test]
    fn timer_interrupt_reaches_supervisor_through_the_run_loop() {
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.cpu
            .bus
            .inner()
            .borrow_mut()
            .write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Enable the machine timer interrupt; the timer is already
        // pending (mtime 0 >= mtimecmp 0).
        emu.cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        emu.cpu.bus.inner().borrow_mut().clint.set_mtimecmp(0, 0);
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

    #[test]
    fn smp_four_harts_boot_stopped_and_share_the_bus() {
        let mut emu = SystemEmulator::with_default_ram_harts(4);
        assert_eq!(emu.hart_count(), 4);
        assert_eq!(emu.extra_cpus.len(), 3);
        assert_eq!(emu.cpu.hart_id, 0);
        assert_eq!(emu.extra_cpus[0].hart_id, 1);
        assert_eq!(emu.extra_cpus[2].hart_id, 3);
        // Hart 0 started, the rest stopped.
        assert_eq!(emu.hart_state(0), HartState::Started);
        assert_eq!(emu.hart_state(1), HartState::Stopped);
        assert_eq!(emu.hart_state(3), HartState::Stopped);
        // All harts share one bus: a RAM write through hart 0's
        // view is visible through hart 3's view.
        emu.cpu
            .bus
            .inner()
            .borrow_mut()
            .write_ram(RAM_BASE + 0x100, b"shared");
        assert_eq!(
            emu.extra_cpus[2].bus.inner().borrow().ram[0x100..0x106],
            *b"shared"
        );
        // A stopped hart steps as Waiting and never runs: load a
        // halting ebreak at RAM_BASE and run — hart 0 halts, but
        // the stopped harts never even stepped.
        emu.cpu
            .bus
            .inner()
            .borrow_mut()
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.set_reg(10, 0xdead);
        emu.cpu.set_reg(11, 7);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(7));
        assert_eq!(emu.extra_cpus[0].pc, 0);
        assert_eq!(emu.extra_cpus[0].cycles, 0);
    }

    #[test]
    fn smp_linux_kernel_dtb_lists_all_harts() {
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let mut emu = SystemEmulator::with_default_ram_harts(4);
        emu.load_linux_kernel(&image, None, "console=ttyS0")
            .expect("flat Image loads");
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        let off = (dtb_addr - RAM_BASE) as usize;
        let ram = emu.cpu.bus.inner().borrow();
        let dtb = &ram.ram[off..off + 0x1000];
        // Node names are plain strings in the DTB: cpu@0..cpu@3
        // present, cpu@4 absent.
        for h in 0..4 {
            let name = format!("cpu@{h}\0");
            assert!(
                dtb.windows(name.len()).any(|w| w == name.as_bytes()),
                "DTB lacks {name}"
            );
        }
        assert!(!dtb.windows(6).any(|w| w == b"cpu@4\0"));
        drop(ram);
        // Hart 0 still gets the OpenSBI handoff.
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(emu.cpu.reg(11), dtb_addr);
    }

    #[test]
    fn hsm_start_enters_s_mode_with_a1_opaque() {
        // Hand-assembled two-hart guest. Hart 0 (S-mode, no
        // delegation, so its ECALL traps to the M firmware) calls
        // SBI HSM hart_start(1, 0x80200100, 0x87000000), then
        // writes '0' to the UART and spins. Hart 1's code at
        // 0x80200100 writes '1' to the UART and spins. If HSM
        // works, both bytes appear and hart 1 ends up in S-mode
        // spinning at its own loop.
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 0x110];
        // Hart 0 code at 0x80200000.
        put(&mut blob, 0x000, 0x0048_58b7); // lui a7, 0x485 (SBI_HSM = 0x48534d)
        put(&mut blob, 0x004, 0x34d8_8893); // addi a7, a7, 0x34d
        put(&mut blob, 0x008, 0x0000_0813); // addi a6, x0, 0 (hart_start)
        put(&mut blob, 0x00c, 0x0010_0513); // addi a0, x0, 1 (hartid 1)
                                            // a1 = 0x80200100 via auipc (pc-relative, no LUI sign
                                            // extension: lui 0x80200 would sign-extend bit 31 and
                                            // give 0xFFFFFFFF80200000).
        put(&mut blob, 0x010, 0x0000_0597); // auipc a1, 0 (a1 = 0x80200010)
        put(&mut blob, 0x014, 0x0f05_8593); // addi a1, a1, 0xF0 (0x80200100)
        put(&mut blob, 0x018, 0x8700_0637); // lui a2, 0x87000 (opaque)
        put(&mut blob, 0x01c, 0x0000_0073); // ecall
        put(&mut blob, 0x020, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x024, 0x0300_0593); // addi a1, x0, '0'
        put(&mut blob, 0x028, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x02c, 0x0000_006f); // j .
                                            // Hart 1 code at 0x80200100.
        put(&mut blob, 0x100, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x104, 0x0310_0593); // addi a1, x0, '1'
        put(&mut blob, 0x108, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x10c, 0x0000_006f); // j .
        let mut emu = SystemEmulator::with_default_ram_harts(2);
        assert!(emu.load_binary(&blob, 0x8020_0000));
        emu.cpu.pc = 0x8020_0000;
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        let result = emu.run(SystemRunOptions {
            max_steps: 10_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        let out = emu.uart_output();
        assert!(out.contains(&b'0'), "hart 0 never printed: {out:?}");
        assert!(out.contains(&b'1'), "hart 1 never printed: {out:?}");
        // Hart 1 entered S-mode and is spinning at its own loop.
        assert_eq!(emu.extra_cpus[0].privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.extra_cpus[0].pc, 0x8020_010c);
        assert_eq!(emu.cpu.pc, 0x8020_002c);
        assert_eq!(emu.hart_pcs(), vec![0x8020_002c, 0x8020_010c]);
    }

    /// Linux 7.4.0-rc6's virtio-mmio probe, driven end to end the
    /// way the driver does it (round 8: the kernel panicked with
    /// `VFS: Unable to mount root fs on unknown-block(254,0)` after
    /// `EXT4-fs (vda): unable to read superblock`, error -5).
    ///
    /// Two gaps, both on the Linux path only — RustOS's driver
    /// writes GuestPageSize AFTER its device reset, and polls the
    /// used ring instead of waiting for a PLIC interrupt, so it
    /// never hit either:
    ///
    /// 1. Linux writes GuestPageSize in `virtio_mmio_probe`,
    ///    BEFORE `register_virtio_device` resets the device, and
    ///    never writes it again. A device reset must therefore
    ///    NOT wipe the guest page shift — QEMU's soft reset
    ///    (`virtio_mmio_soft_reset`, the Status=0 path) doesn't
    ///    touch it; only a full system reset does. Wiping it makes
    ///    QueuePFN land at `PFN << 0` instead of the queue block,
    ///    so the device never sees a request and the superblock
    ///    read times out with EIO.
    /// 2. A completed queue must raise the PLIC line for the slot
    ///    (blk = irq 1), or Linux's `vm_interrupt` never runs and
    ///    `virtblk_done` never completes the request — same EIO.
    #[test]
    fn linux_legacy_blk_sequence_reads_superblock_and_raises_irq() {
        // 1 MiB patterned disk with an ext2 magic at the superblock.
        let mut image = vec![0u8; 1024 * 1024];
        for (i, b) in image.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        image[1080] = 0x53;
        image[1081] = 0xef;
        let mut emu = SystemEmulator::with_default_ram();
        emu.load_disk(image.clone());
        let base = crate::VIRTIO_BASE; // slot 0 = blk
        let mut bus = emu.cpu.bus.inner().borrow_mut();
        // Probe registers.
        assert_eq!(bus.read_u32(base).unwrap(), crate::virtio::VIRTIO_MAGIC);
        assert_eq!(bus.read_u32(base + 0x004).unwrap(), 1); // version: legacy
        assert_eq!(bus.read_u32(base + 0x008).unwrap(), 2); // blk
                                                            // Linux mmio probe writes GuestPageSize BEFORE the reset
                                                            // in register_virtio_device.
        bus.write_u32(base + 0x028, 4096).unwrap();
        bus.write_u32(base + 0x070, 0).unwrap(); // reset
        bus.write_u32(base + 0x070, 1).unwrap(); // ACK
        bus.write_u32(base + 0x070, 3).unwrap(); // ACK|DRIVER
                                                 // Feature negotiation, low bank then high bank.
        bus.write_u32(base + 0x014, 0).unwrap();
        let flo = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x014, 1).unwrap();
        let fhi = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x024, 0).unwrap();
        bus.write_u32(base + 0x020, flo).unwrap();
        bus.write_u32(base + 0x024, 1).unwrap();
        bus.write_u32(base + 0x020, fhi).unwrap();
        bus.write_u32(base + 0x070, 11).unwrap(); // ACK|DRIVER|FEATURES_OK
        assert_ne!(
            bus.read_u32(base + 0x070).unwrap() & 8,
            0,
            "FEATURES_OK must stick"
        );
        // Queue setup (vm_setup_vq): sel, num_max, num, align, pfn.
        bus.write_u32(base + 0x030, 0).unwrap();
        assert_eq!(bus.read_u32(base + 0x034).unwrap(), 256);
        let block = RAM_BASE + 0x10000;
        bus.write_u32(base + 0x038, 128).unwrap();
        bus.write_u32(base + 0x03c, 4096).unwrap();
        bus.write_u32(base + 0x040, (block >> 12) as u32).unwrap();
        bus.write_u32(base + 0x070, 15).unwrap(); // DRIVER_OK
                                                  // The QueuePFN must land at the block the driver allocated:
                                                  // PFN << guest_page_shift, with the shift surviving the
                                                  // device reset above.
        assert_eq!(bus.virtio[0].queues[0].desc_addr, block);
        assert_eq!(bus.virtio[0].queues[0].avail_addr, block + 128 * 16);
        assert_eq!(
            bus.virtio[0].queues[0].used_addr,
            block + crate::virtio::legacy_used_offset(128) as u64
        );
        // Capacity via byte-wise config reads, as the legacy vm_get does.
        let mut cap = [0u8; 8];
        for i in 0..8u64 {
            cap[i as usize] = bus.read_u8(base + 0x100 + i).unwrap();
        }
        assert_eq!(u64::from_le_bytes(cap), 2048, "1 MiB = 2048 sectors");
        // A Linux-shaped superblock read: three descriptors
        // [outhdr(16, readable), data(1024, writable),
        //  status(1, writable)] for sector 2 (byte 1024).
        let hdr = RAM_BASE + 0x20000;
        let data = RAM_BASE + 0x21000;
        let status = RAM_BASE + 0x22000;
        let mut desc = [0u8; 48];
        desc[0..8].copy_from_slice(&hdr.to_le_bytes());
        desc[8..12].copy_from_slice(&16u32.to_le_bytes());
        desc[12..14].copy_from_slice(&1u16.to_le_bytes()); // F_NEXT
        desc[14..16].copy_from_slice(&1u16.to_le_bytes());
        desc[16..24].copy_from_slice(&data.to_le_bytes());
        desc[24..28].copy_from_slice(&1024u32.to_le_bytes());
        desc[28..30].copy_from_slice(&3u16.to_le_bytes()); // F_NEXT|F_WRITE
        desc[30..32].copy_from_slice(&2u16.to_le_bytes());
        desc[32..40].copy_from_slice(&status.to_le_bytes());
        desc[40..44].copy_from_slice(&1u32.to_le_bytes());
        desc[44..46].copy_from_slice(&2u16.to_le_bytes()); // F_WRITE
        bus.write_ram(block, &desc);
        let mut avail = [0u8; 6];
        avail[2..4].copy_from_slice(&1u16.to_le_bytes()); // idx = 1
        avail[4..6].copy_from_slice(&0u16.to_le_bytes()); // ring[0] = head 0
        bus.write_ram(block + 128 * 16, &avail);
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&0u32.to_le_bytes()); // READ
        h[8..16].copy_from_slice(&2u64.to_le_bytes()); // sector 2
        bus.write_ram(hdr, &h);
        // QueueNotify drains the queue synchronously.
        bus.write_u32(base + 0x050, 0).unwrap();
        // The data buffer holds the disk bytes, status byte is 0.
        let off = (data - RAM_BASE) as usize;
        assert_eq!(&bus.ram[off..off + 1024], &image[1024..2048]);
        assert_eq!(bus.ram[(status - RAM_BASE) as usize], 0);
        // The used ring has one entry: id 0, len 1024 + 1 (status).
        let used = block + crate::virtio::legacy_used_offset(128) as u64;
        let uoff = (used - RAM_BASE) as usize;
        assert_eq!(
            u16::from_le_bytes([bus.ram[uoff + 2], bus.ram[uoff + 3]]),
            1
        );
        assert_eq!(
            u32::from_le_bytes(bus.ram[uoff + 4..uoff + 8].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bus.ram[uoff + 8..uoff + 12].try_into().unwrap()),
            1025
        );
        // Completion is visible to the guest two ways: the
        // device's InterruptStatus bit, and the PLIC line for
        // the slot (blk = irq 1). Without the PLIC line Linux
        // never runs virtio_blk's completion handler.
        assert_ne!(bus.virtio[0].interrupt_status & 1, 0);
        assert_ne!(
            bus.plic.pending & (1 << 1),
            0,
            "virtio-blk completion must raise PLIC irq 1"
        );
    }

    #[test]
    fn blk_read_with_no_disk_attached_fails_fast_with_ioerr() {
        // Round 9: Linux 7.4.0-rc6 panicked at mount_root with
        // `VFS: Unable to mount root fs on unknown-block(254,0)`
        // ~60ms after the superblock read was issued — far too
        // fast for the 30s block-layer timeout, so the read had
        // COMPLETED with an error, not timed out. The cause was
        // an empty disk image (the GUI had loaded the kernel
        // before the disk was picked, and picking a disk did not
        // reload): a read past the end of the disk completes
        // immediately with status VIRTIO_BLK_S_IOERR (1), the used
        // ring advances, and the PLIC line fires — exactly the
        // signature the guest showed. This locks that in: an
        // empty disk must fail fast, never hang the guest.
        let mut emu = SystemEmulator::with_default_ram();
        // No load_disk call: the device keeps its default empty image.
        let base = crate::VIRTIO_BASE;
        let mut bus = emu.cpu.bus.inner().borrow_mut();
        bus.write_u32(base + 0x028, 4096).unwrap();
        bus.write_u32(base + 0x070, 0).unwrap();
        bus.write_u32(base + 0x070, 1).unwrap();
        bus.write_u32(base + 0x070, 3).unwrap();
        bus.write_u32(base + 0x014, 0).unwrap();
        let flo = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x024, 0).unwrap();
        bus.write_u32(base + 0x020, flo).unwrap();
        bus.write_u32(base + 0x070, 11).unwrap();
        bus.write_u32(base + 0x030, 0).unwrap();
        let block = RAM_BASE + 0x10000;
        bus.write_u32(base + 0x038, 128).unwrap();
        bus.write_u32(base + 0x03c, 4096).unwrap();
        bus.write_u32(base + 0x040, (block >> 12) as u32).unwrap();
        bus.write_u32(base + 0x070, 15).unwrap();
        let hdr = RAM_BASE + 0x20000;
        let data = RAM_BASE + 0x21000;
        let status = RAM_BASE + 0x22000;
        let mut desc = [0u8; 48];
        desc[0..8].copy_from_slice(&hdr.to_le_bytes());
        desc[8..12].copy_from_slice(&16u32.to_le_bytes());
        desc[12..14].copy_from_slice(&1u16.to_le_bytes());
        desc[14..16].copy_from_slice(&1u16.to_le_bytes());
        desc[16..24].copy_from_slice(&data.to_le_bytes());
        desc[24..28].copy_from_slice(&1024u32.to_le_bytes());
        desc[28..30].copy_from_slice(&3u16.to_le_bytes());
        desc[30..32].copy_from_slice(&2u16.to_le_bytes());
        desc[32..40].copy_from_slice(&status.to_le_bytes());
        desc[40..44].copy_from_slice(&1u32.to_le_bytes());
        desc[44..46].copy_from_slice(&2u16.to_le_bytes());
        bus.write_ram(block, &desc);
        let mut avail = [0u8; 6];
        avail[2..4].copy_from_slice(&1u16.to_le_bytes());
        avail[4..6].copy_from_slice(&0u16.to_le_bytes());
        bus.write_ram(block + 128 * 16, &avail);
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&0u32.to_le_bytes());
        h[8..16].copy_from_slice(&2u64.to_le_bytes());
        bus.write_ram(hdr, &h);
        // Data buffer pre-filled so a device write would show; the
        // status byte starts as 0xFF so a device write of 1 is visible.
        bus.write_ram(data, &[0xAA; 1024]);
        bus.write_ram(status, &[0xFF]);
        bus.write_u32(base + 0x050, 0).unwrap();
        // The request completed (used ring advanced) with IOERR,
        // the data buffer untouched, the interrupt raised.
        let used = block + crate::virtio::legacy_used_offset(128) as u64;
        let uoff = (used - RAM_BASE) as usize;
        assert_eq!(
            u16::from_le_bytes([bus.ram[uoff + 2], bus.ram[uoff + 3]]),
            1
        );
        assert_eq!(bus.ram[(status - RAM_BASE) as usize], 1);
        assert_eq!(bus.ram[(data - RAM_BASE) as usize], 0xAA);
        assert_ne!(bus.virtio[0].interrupt_status & 1, 0);
        assert_ne!(bus.plic.pending & (1 << 1), 0);
    }
}
