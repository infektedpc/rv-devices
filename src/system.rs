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
//!
//! Two run modes exist. The sequential mode above steps the harts
//! round-robin on the calling thread; it is the default. The
//! parallel mode (`parallel: true`, set with
//! [`SystemEmulator::set_parallel`]) runs one OS thread per hart,
//! with the shared bus providing the synchronization (lock-free
//! RAM, a mutex-guarded device block, atomic CLINT) — see
//! [`crate::bus::SharedBus`]. Single-threaded stays the default
//! until the threaded path proves itself faster AND correct; both
//! modes must produce the same guest-visible behavior (the thread
//! interleaving itself is nondeterministic — the same guest and
//! input can interleave differently run to run — but the guest
//! may not observe a difference in any single-hart-visible state).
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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rv_core::{
    Cpu, CsrFile, MemoryBus, PrivilegeMode, StepOutcome, Sv39Memory, TrapKind, CSR_MIP, CSR_MISA,
    CSR_MTVEC, MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP,
};

use crate::bus::{HartState, SharedBus};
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

/// State shared between the per-hart threads in parallel mode (and
/// the sequential runner, which uses the same helpers so the two
/// modes cannot drift apart). The shared bus owns the RAM, the
/// devices and the CLINT; this struct owns only the runner-side
/// coordination: the per-hart MTIP-suppression table, the stop
/// flag, the per-hart waiting flags, and the lock that serializes
/// "all harts are waiting" time advances.
pub struct HartShared {
    /// The shared bus (RAM + devices + CLINT + HSM).
    pub bus: SharedBus,
    /// Per hart: the mtimecmp value whose timer firing was already
    /// forwarded to STIP (`u64::MAX` = none forwarded yet — a
    /// genuine mtimecmp of MAX never fires, so the sentinel cannot
    /// collide with a real forward). MTIP stays suppressed until
    /// the guest programs a different mtimecmp (see
    /// [`forward_machine_interrupt`]). Plain atomics, not a mutex:
    /// this table is read on EVERY step (see
    /// [`refresh_interrupts`]), and a lock there would tax the hot
    /// path; each hart only ever touches its own slot, and a reset
    /// rewrites the whole table while no hart runs.
    pub mtip_forwarded_mtimecmp: Vec<AtomicU64>,
    /// Set when a run ends (halt / fault / budget exhausted):
    /// hart threads check it once per step and exit promptly.
    pub stop: AtomicBool,
    /// Per hart: true while the hart is asleep in WFI.
    pub waiting: Vec<AtomicBool>,
    /// Serializes the all-waiting time advance: exactly one thread
    /// advances the time base while every running hart waits, so
    /// the advance is exactly 10,000 per round (as in sequential
    /// mode), not 10,000 per waiting hart.
    pub advance_lock: Mutex<()>,
}

impl HartShared {
    fn new(bus: SharedBus, harts: usize) -> Self {
        let mut waiting = Vec::with_capacity(harts);
        for _ in 0..harts {
            waiting.push(AtomicBool::new(false));
        }
        let mut mtip_forwarded_mtimecmp = Vec::with_capacity(harts);
        for _ in 0..harts {
            mtip_forwarded_mtimecmp.push(AtomicU64::new(u64::MAX));
        }
        Self {
            bus,
            mtip_forwarded_mtimecmp,
            stop: AtomicBool::new(false),
            waiting,
            advance_lock: Mutex::new(()),
        }
    }
}

/// Apply one queued SBI HSM hart-start request to `cpu`: the hart
/// enters S-mode at the requested address with a0 = hartid and
/// a1 = the opaque value the caller passed (the DTB address, for a
/// kernel boot). Its cycle counter is set to the current `mtime`
/// so `time` == `mtime` holds from its first step.
fn apply_start(cpu: &mut SystemCpu, hart: usize, start_addr: u64, opaque: u64, mtime: u64, ram_size: u64) {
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

/// Step one hart once and account the retired instruction to the
/// shared time base (`mtime` is derived from the busiest hart's
/// step count, so the busiest hart sets the machine time — see
/// [`crate::bus::SharedBus`]).
fn step_one(cpu: &mut SystemCpu, bus: &SharedBus) -> StepOutcome {
    let outcome = cpu.step();
    bus.note_step(cpu.hart_id);
    outcome
}

/// Translate a hart's step outcome into a run outcome
/// (`Some` ends the run). Shared by the sequential and parallel
/// runners so the two modes cannot drift apart. The Ecall arm is
/// the SBI dispatch (a delegated ECALL already went to the
/// S-mode handler and is not SBI); the Ebreak arm is the proven
/// core's 0xdead halt convention; the Interrupt arm forwards a
/// machine interrupt taken to address 0 (no M handler installed)
/// to its S-level bit and MRETs, exactly as the old sequential
/// loop did.
fn handle_step_outcome(
    cpu: &mut SystemCpu,
    outcome: StepOutcome,
    hart: usize,
    shared: &HartShared,
) -> Option<SystemOutcome> {
    match outcome {
        StepOutcome::Ran | StepOutcome::Waiting => None,
        StepOutcome::Trapped(trap) => {
            // The trap was already taken to the handler. If there
            // is no handler (pc == 0: *tvec unset), the guest is
            // lost — fail loudly, don't spin.
            if cpu.pc == 0 {
                Some(SystemOutcome::Failed(format!(
                    "hart {hart}: trap {:?} (tval {:#x}) taken to address 0 — no handler installed",
                    trap.kind, trap.tval
                )))
            } else {
                None
            }
        }
        StepOutcome::Ecall(kind) => {
            // Only an ECALL that actually trapped to M-mode is an
            // SBI call for this runner. A delegated ECALL —
            // ECALL-U with medeleg bit 8 set, as Linux/RustOS set
            // it — was already delivered to the S-mode handler at
            // stvec by take_trap, and the kernel owns it: it is a
            // syscall, not SBI. M-mode after the step means
            // firmware call; S-mode means delegated to the kernel
            // — just keep running.
            if cpu.privilege != PrivilegeMode::Machine {
                return None;
            }
            match kind {
                TrapKind::EcallS | TrapKind::EcallU => {
                    if crate::sbi::handle_sbi(cpu) {
                        // The ECALL was taken as a trap (mepc =
                        // the ECALL, MPP = the caller). Advance
                        // past it and return to the caller.
                        cpu.return_from_ecall();
                        None
                    } else {
                        Some(SystemOutcome::Failed("SBI call not handled".to_string()))
                    }
                }
                _ => Some(SystemOutcome::Failed(
                    "ECALL from M-mode with no firmware".to_string(),
                )),
            }
        }
        StepOutcome::Ebreak => {
            // The proven core's halt convention: a0 = 0xdead,
            // exit code in a1.
            if cpu.reg(10) == 0xdead {
                Some(SystemOutcome::Halted(cpu.reg(11) as i64))
            } else {
                Some(SystemOutcome::Failed(
                    "EBREAK (not the 0xdead halt convention)".to_string(),
                ))
            }
        }
        StepOutcome::Interrupt(cause) => {
            // The interrupt was already taken to *tvec. When there
            // is no M-mode handler (pc == 0), emulate the minimal
            // M-mode firmware (forward + MRET); otherwise the
            // guest's own handler runs — keep stepping.
            if cpu.pc == 0 && !forward_taken_machine_interrupt(cpu, shared, cause) {
                Some(SystemOutcome::Failed(format!(
                    "hart {hart}: machine interrupt {cause} with no handler installed"
                )))
            } else {
                None
            }
        }
        StepOutcome::Halted => Some(SystemOutcome::Halted(0)),
    }
}

/// Forward a machine interrupt that the CPU already took to
/// address 0 (no M handler installed) to its S-level pending bit
/// and MRET back to the interrupted code. Returns false for an
/// interrupt this firmware cannot forward (the run then fails
/// rather than spinning on it). The MRET is correct here because
/// a trap WAS taken (mepc/MPP hold the interrupted code); the
/// proactive [`forward_machine_interrupt`] must NOT mret, because
/// no trap was taken there.
fn forward_taken_machine_interrupt(
    cpu: &mut SystemCpu,
    shared: &HartShared,
    cause: u64,
) -> bool {
    let hart = cpu.hart_id;
    match cause {
        7 => {
            // Machine timer: remember which mtimecmp this firing
            // belongs to, so the pump does not re-assert MTIP
            // until the guest programs a new timer.
            let mtimecmp = shared.bus.mtimecmp(hart);
            if let Some(slot) = shared.mtip_forwarded_mtimecmp.get(hart) {
                slot.store(mtimecmp, Ordering::Relaxed);
            }
            cpu.set_interrupt_pending(MIP_MTIP, false);
            cpu.set_interrupt_pending(MIP_STIP, true);
        }
        11 => {
            // Machine external: forward to the S-level bit.
            cpu.set_interrupt_pending(MIP_SEIP, true);
        }
        3 => {
            // Machine software: forward to the S-level bit.
            cpu.set_interrupt_pending(MIP_SSIP, true);
        }
        _ => return false,
    }
    cpu.mret();
    true
}

/// Proactively forward pending machine interrupts to S-mode
/// for a hart sitting in M-mode with mtvec == 0 (no M handler
/// installed): the machine bit is cleared and the S-level bit
/// set, so the CPU never takes the interrupt to address 0 in the
/// first place. No trap was taken here, so there is deliberately
/// NO step and NO mret — the hart simply continues at its current
/// pc with the S-level bit pending, which is exactly the state
/// the post-trap forward leaves it in (see
/// [`forward_taken_machine_interrupt`]).
///
/// MTIP is suppressed after a forward until the guest programs a
/// new mtimecmp, or the M-trap would retake forever and STI would
/// never run. The suppression also lives in
/// [`refresh_interrupts`], so the cleared MTIP is not re-asserted
/// on the next step.
fn forward_machine_interrupt(cpu: &mut SystemCpu, shared: &HartShared) {
    let hart = cpu.hart_id;
    if cpu.privilege != PrivilegeMode::Machine || cpu.csrs.raw(CSR_MTVEC) != 0 {
        return;
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MTIP != 0 {
        let cmp = shared.bus.mtimecmp(hart);
        let forwarded = shared
            .mtip_forwarded_mtimecmp
            .get(hart)
            .map(|a| a.load(Ordering::Relaxed))
            .unwrap_or(u64::MAX);
        if forwarded != cmp {
            cpu.set_interrupt_pending(MIP_MTIP, false);
            cpu.set_interrupt_pending(MIP_STIP, true);
            if let Some(slot) = shared.mtip_forwarded_mtimecmp.get(hart) {
                slot.store(cmp, Ordering::Relaxed);
            }
        }
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MEIP != 0 {
        cpu.set_interrupt_pending(MIP_MEIP, false);
        cpu.set_interrupt_pending(MIP_SEIP, true);
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MSIP != 0 {
        cpu.set_interrupt_pending(MIP_MSIP, false);
        cpu.set_interrupt_pending(MIP_SSIP, true);
    }
}

/// Refresh a hart's pending-interrupt state from the shared bus
/// before its next step: timer (lock-free, from the atomic CLINT)
/// and PLIC (only when the PLIC generation counter moved, so the
/// device mutex is not taken on every step).
fn refresh_interrupts(cpu: &mut SystemCpu, shared: &HartShared, last_plic_gen: &mut u64) {
    let hart = cpu.hart_id;
    let (meip, seip) = if shared.bus.plic_generation() != *last_plic_gen {
        *last_plic_gen = shared.bus.plic_generation();
        shared.bus.plic_irq_pending_both(hart)
    } else {
        let mip = cpu.csrs.raw(CSR_MIP);
        (mip & MIP_MEIP != 0, mip & MIP_SEIP != 0)
    };
    // MTIP is suppressed while the guest's current mtimecmp is
    // the one already forwarded to STIP (see
    // `forward_machine_interrupt`); without this, the cleared
    // MTIP would be re-asserted on every step and an M-mode hart
    // with mtvec == 0 would retake the interrupt forever.
    let forwarded = shared
        .mtip_forwarded_mtimecmp
        .get(hart)
        .map(|a| a.load(Ordering::Relaxed))
        .unwrap_or(u64::MAX);
    let mtip = shared.bus.timer_pending(hart) && forwarded != shared.bus.mtimecmp(hart);
    // STIP is LEVEL-DRIVEN from the timer (like the old pump,
    // which set `stip = timer_pending` every round) — it must
    // NOT depend on the MTIP forward. The RustOS kernel never
    // sets MIE.MTIE (it enables the timer via sie.STIE only), so
    // MTIP is never taken and the forward never runs; without a
    // level-driven STIP the tick never reaches S-mode and the boot
    // hart idles in WFI forever after "scheduler live" (the
    // round-11 boot stall: 2B steps, no prompt, pc in the idle
    // loop). The SBI set_timer handler clears STIP when the guest
    // re-arms, and this re-asserts it only once the new deadline
    // passes — the same contract the old pump had.
    let stip = shared.bus.timer_pending(hart);
    let msip = shared.bus.clint().msip(hart) != 0;
    cpu.set_interrupt_pending(MIP_MTIP, mtip);
    cpu.set_interrupt_pending(MIP_STIP, stip);
    cpu.set_interrupt_pending(MIP_MSIP, msip);
    cpu.set_interrupt_pending(MIP_MEIP, meip);
    cpu.set_interrupt_pending(MIP_SEIP, seip);
}

/// Are all currently-started harts asleep in WFI? Used by a
/// waiting hart to decide whether to advance the time base (the
/// all-waiting advance): with nobody stepping, the clock would
/// otherwise never move and a timer could never wake a sleeper.
fn all_running_waiting(shared: &HartShared) -> bool {
    let n = shared.waiting.len();
    let mut any_started = false;
    for hart in 0..n {
        if shared.bus.hart_state(hart) == HartState::Started {
            any_started = true;
            if !shared.waiting[hart].load(Ordering::Relaxed) {
                return false;
            }
        }
    }
    any_started
}

/// Claim a batch of shared steps for one hart thread: the
/// returned count is at most `remaining` and at most
/// `BATCH_STEPS`, and the shared total advances by exactly the
/// claimed amount, so `--max-instructions` keeps total-step
/// semantics across threads.
fn claim_batch(shared_total: &AtomicU64, remaining: u64) -> u64 {
    const BATCH_STEPS: u64 = 4096;
    let want = remaining.min(BATCH_STEPS);
    loop {
        let cur = shared_total.load(Ordering::Relaxed);
        if cur >= remaining {
            return 0;
        }
        let take = want.min(remaining - cur);
        match shared_total.compare_exchange_weak(
            cur,
            cur + take,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return take,
            Err(_) => continue,
        }
    }
}

/// One hart's loop in parallel mode. `cpu` is this hart's CPU
/// (owned by the thread for the whole chunk); `shared` is the
/// runner coordination; `shared_total`/`budget` are the batched
/// step budget; `result` is the first-wins run-outcome slot.
/// Returns the hart's final state (halted / failed / out of
/// budget / still running when stopped by another hart).
fn hart_thread_loop(
    cpu: &mut SystemCpu,
    shared: &HartShared,
    shared_total: &AtomicU64,
    budget: u64,
    result: &Mutex<Option<SystemOutcome>>,
) {
    let hart = cpu.hart_id;
    let mut last_plic_gen = shared.bus.plic_generation();
    let mut my_budget: u64 = 0;
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        // Apply a queued HSM start for this hart before its
        // next step (a start can arrive while the hart runs).
        if let Some((start_addr, opaque)) = shared.bus.take_hart_start_req(hart) {
            let mtime = shared.bus.mtime();
            let ram_size = shared.bus.ram_size();
            apply_start(cpu, hart, start_addr, opaque, mtime, ram_size);
        }
        if shared.bus.hart_state(hart) != HartState::Started {
            // Not started yet (or stopped by the guest): idle
            // briefly and re-check; the supervisor spawns this
            // hart's thread only once it starts, but a hart can
            // also be stopped again by SBI HSM.
            std::thread::sleep(Duration::from_micros(100));
            continue;
        }
        if my_budget == 0 {
            my_budget = claim_batch(shared_total, budget);
            if my_budget == 0 {
                return;
            }
        }
        refresh_interrupts(cpu, shared, &mut last_plic_gen);
        forward_machine_interrupt(cpu, shared);
        if shared.bus.hart_state(hart) != HartState::Started {
            continue;
        }
        if cpu.wfi {
            shared.waiting[hart].store(true, Ordering::Relaxed);
            // Sleep in 100 us slices and re-check: an interrupt
            // (timer, UART, IPI) or a stop wakes the hart. When
            // every running hart waits, advance the time base so
            // a timer can fire.
            let mut slept = 0u32;
            while cpu.wfi && !shared.stop.load(Ordering::Relaxed) {
                if all_running_waiting(shared) {
                    // Exactly one thread advances the time base
                    // (the lock serializes it); the next loop
                    // iteration re-checks the timer.
                    if let Ok(_guard) = shared.advance_lock.try_lock() {
                        shared.bus.advance_time(10_000);
                    }
                }
                std::thread::sleep(Duration::from_micros(100));
                slept += 1;
                if slept >= 100 {
                    // Re-check interrupts every ~10 ms even
                    // without a wake, so a missed wake cannot
                    // park the hart forever.
                    break;
                }
                refresh_interrupts(cpu, shared, &mut last_plic_gen);
                // Wake promptly: `cpu.wfi` only clears when the CPU
                // steps, so a pending interrupt would otherwise
                // wait out the full ~10 ms sleep. Any mip bit set
                // is a conservative wake — the outer loop steps,
                // and if nothing is actually enabled the CPU
                // re-enters WFI immediately. (Without this, a guest
                // that idles in WFI between virtio completions ran
                // at half speed: every completion waited up to
                // 10 ms for the periodic re-check.)
                if cpu.csrs.raw(CSR_MIP)
                    & (MIP_MTIP | MIP_MSIP | MIP_MEIP | MIP_STIP | MIP_SSIP | MIP_SEIP)
                    != 0
                {
                    break;
                }
            }
            shared.waiting[hart].store(false, Ordering::Relaxed);
            // Keep the hart's cycle count in step with `mtime` so
            // a deadline computed from `time` does not land in the
            // past the moment it wakes (same resync as the
            // sequential loop).
            cpu.cycles = shared.bus.mtime();
            // The WFI wait itself does not retire an
            // instruction; loop around and step (or sleep again).
            continue;
        }
        let outcome = step_one(cpu, &shared.bus);
        my_budget -= 1;
        if let Some(run_outcome) = handle_step_outcome(cpu, outcome, hart, shared) {
            let mut slot = result.lock().unwrap();
            if slot.is_none() {
                *slot = Some(run_outcome);
            }
            shared.stop.store(true, Ordering::Relaxed);
            return;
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
    /// Runner-side coordination shared with the per-hart
    /// threads in parallel mode (MTIP-suppression table, stop
    /// flag, waiting flags, time-advance lock). The shared bus
    /// itself lives inside it (`shared.bus`); the CPUs hold their
    /// own clones of the same `SharedBus`.
    shared: Arc<HartShared>,
    /// Run one OS thread per hart (`run_parallel`) instead of
    /// stepping the harts round-robin on the calling thread.
    /// Default false — single-threaded stays the default until
    /// the threaded path proves itself faster AND correct.
    parallel: bool,
    /// Last PLIC generation the sequential pump saw (see
    /// [`SystemEmulator::pump`]): the PLIC bits are recomputed
    /// from the bus only when the generation moved, so a quiet
    /// PLIC costs no device-mutex lock per round. Starts at
    /// `u64::MAX` so the first pump always recomputes.
    last_plic_gen: u64,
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
        let shared_bus = SharedBus::with_harts(ram_size, harts);
        let shared = Arc::new(HartShared::new(shared_bus.clone(), harts));
        let mut cpu0 = Cpu::new(Sv39Memory::new(shared_bus.clone()));
        cpu0.hart_id = 0;
        let mut extra = Vec::with_capacity(harts - 1);
        for i in 1..harts {
            let mut c = Cpu::new(Sv39Memory::new(shared_bus.clone()));
            c.hart_id = i;
            extra.push(c);
        }
        Self {
            cpu: cpu0,
            extra_cpus: extra,
            ram_size,
            dtb_addr: None,
            shared,
            parallel: false,
            last_plic_gen: u64::MAX,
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
    fn hart_state(&self, hart: usize) -> HartState {
        self.shared.bus.hart_state(hart)
    }

    /// Enable or disable parallel mode: one OS thread per hart
    /// instead of round-robin stepping on the calling thread.
    /// Single-threaded stays the default until the threaded path
    /// proves itself faster AND correct.
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Is parallel mode enabled?
    pub fn is_parallel(&self) -> bool {
        self.parallel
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
                if !self.shared.bus.write_ram(seg.paddr, bytes) {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
            if seg.mem_size > seg.file_size {
                let bss_addr = seg.paddr + seg.file_size;
                if !self.shared.bus.zero_ram(bss_addr, seg.mem_size - seg.file_size) {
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
        if !self.shared.bus.write_ram(addr, data) {
            return false;
        }
        self.reset_cpu(addr);
        true
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&mut self, image: Vec<u8>) {
        self.shared.bus.load_disk(image);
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
                if !self.shared.bus.write_ram(addr, kernel) {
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
            if !self.shared.bus.write_ram(start, initrd) {
                return Err(LoadError::SegmentOutOfRam);
            }
            initrd_range = Some((start, start + initrd.len() as u64));
        }
        let dtb =
            crate::dtb::build_dtb_multi(self.ram_size, bootargs, initrd_range, self.hart_count());
        if !self.shared.bus.write_ram(dtb_addr, &dtb) {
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
        self.shared.bus.reset_hart_states();
        for slot in &self.shared.mtip_forwarded_mtimecmp {
            slot.store(u64::MAX, Ordering::Relaxed);
        }
        self.dtb_addr = None;
    }

    /// Apply queued SBI HSM hart-start requests: a started hart
    /// enters S-mode at the requested address with a0 = hartid and
    /// a1 = the opaque value the caller passed (the DTB address,
    /// for a kernel boot). Its cycle counter is set to the current
    /// `mtime` so `time` == `mtime` holds from its first step.
    fn apply_hart_start_requests(&mut self) {
        let mtime = self.shared.bus.mtime();
        let ram_size = self.ram_size;
        for hart in 0..self.hart_count() {
            if let Some((start_addr, opaque)) = self.shared.bus.take_hart_start_req(hart) {
                let cpu = self.cpu_for(hart);
                apply_start(cpu, hart, start_addr, opaque, mtime, ram_size);
            }
        }
    }

    /// Feed a byte to the guest UART (keyboard / terminal input).
    pub fn push_input(&mut self, b: u8) {
        self.shared.bus.push_input(b);
    }

    /// Wire host stdin into the guest UART: a detached drain
    /// thread owns the receiver and forwards each byte to the
    /// UART as it arrives (raising its PLIC IRQ, as
    /// `push_input` does). The reader thread lives in the caller
    /// (the CLI spawns one that blocks on stdin and forwards
    /// bytes over the channel); the drain thread never blocks
    /// the emulation loop. Drop the sender (or just never send)
    /// and the guest runs headless exactly as before. CLI-only:
    /// the GUI never sets a stdin receiver.
    pub fn set_stdin_receiver(&mut self, rx: Receiver<u8>) {
        let bus = self.shared.bus.clone();
        std::thread::spawn(move || {
            while let Ok(b) = rx.recv() {
                bus.push_input(b);
            }
        });
    }

    /// Mirror the guest UART output to host stdout (the CLI enables
    /// this for `--system` / `--kernel` runs).
    pub fn set_uart_echo(&mut self, echo: bool) {
        self.shared.bus.set_uart_echo(echo);
    }

    /// Bytes the guest has written to the UART so far (also the SBI
    /// console output). A copy: the UART output lives behind the
    /// shared bus's device mutex.
    pub fn uart_output(&mut self) -> Vec<u8> {
        self.shared.bus.uart_output()
    }

    /// Push the device pending bits into every hart's MIP.
    /// Called once per run round (sequential mode). There is no
    /// CLINT tick any more: `mtime` is derived from the busiest
    /// hart's step count (see [`crate::bus::SharedBus`]), and the
    /// UART input queue is drained when an event arrives (see
    /// [`SharedBus::push_input_event`]) or by the stdin drain
    /// thread — never by the run loop. MTIP is suppressed while
    /// the guest's current mtimecmp is the one already forwarded
    /// to STIP on that hart; STIP itself is level-driven from the
    /// timer, so it clears when the guest programs a new (future)
    /// timer via SBI TIME set_timer. SEIP comes straight from the
    /// PLIC's S context for that hart — a kernel enables S-context
    /// sources, and there is no M firmware to set M-context enables
    /// — while MEIP comes from the M context.
    fn pump(&mut self) {
        let shared = self.shared.clone();
        // The PLIC bits are recomputed from the bus only when the
        // generation moved since the last pump, so a quiet PLIC
        // costs no device-mutex lock at all. The cursor must NOT
        // be shared across harts inside one pump: the bits live in
        // each hart's own mip, so when the generation moved every
        // hart gets a fresh sentinel (forcing its own recompute);
        // when it did not move, every hart keeps its own bits.
        // The cursor starts at u64::MAX so the first pump always
        // recomputes.
        let gen = shared.bus.plic_generation();
        let moved = gen != self.last_plic_gen;
        self.last_plic_gen = gen;
        for h in 0..self.hart_count() {
            // A stopped hart does not step, so its mip bits are
            // dead state until it starts (a start resets its
            // CSRs); refreshing it every round is pure overhead —
            // in an smp4 boot where only hart 0 runs, that was
            // three quarters of the pump's work.
            if self.hart_state(h) == HartState::Stopped {
                continue;
            }
            let cpu = self.cpu_for(h);
            let mut cursor = if moved { u64::MAX } else { gen };
            refresh_interrupts(cpu, &shared, &mut cursor);
        }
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
        let bus = self.shared.bus.clone();
        self.step_hart_with_bus(hart, &bus)
    }

    /// Like [`SystemEmulator::step_hart`], but reuses the caller's
    /// bus handle instead of cloning the `Arc` per step — the
    /// sequential run loop calls this once per hart per round, and
    /// an `Arc` clone + drop per retired instruction is measurable
    /// there (it was ~a third of the sequential path's time).
    fn step_hart_with_bus(&mut self, hart: usize, bus: &SharedBus) -> StepOutcome {
        if self.hart_state(hart) == HartState::Stopped {
            return StepOutcome::Waiting;
        }
        if bus.has_pending_start(hart) {
            return StepOutcome::Waiting;
        }
        let cpu = self.cpu_for(hart);
        step_one(cpu, bus)
    }

    /// Run until the guest halts, the step budget runs out, or the
    /// guest fails (trap to an uninstalled handler, ECALL from
    /// M-mode, ...). Dispatches to the sequential or the parallel
    /// runner by the `parallel` flag (see
    /// [`SystemEmulator::set_parallel`]).
    pub fn run(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        if self.parallel {
            self.run_parallel(opts)
        } else {
            self.run_sequential(opts)
        }
    }

    /// Sequential runner: the harts step round-robin, one step per
    /// hart per round, in hart order; `steps` counts hart-steps (a
    /// round of 4 harts is 4 steps, including WFI waits). A hart
    /// asleep in WFI gets its cycle count resynced to `mtime`
    /// before its step, so `time` == `mtime` holds on every hart.
    /// Deterministic: the same guest and the same input always
    /// produce the same interleaving.
    fn run_sequential(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let mut steps = 0u64;
        let harts = self.hart_count();
        // Hoisted out of the loop: cloning either `Arc` per retired
        // instruction cost ~a third of this loop's time.
        let shared = self.shared.clone();
        let bus = shared.bus.clone();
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
                    let mtime = bus.mtime();
                    self.cpu_for(hart).cycles = mtime;
                }
                // Proactively forward machine interrupts for a
                // hart sitting in M-mode with no handler installed,
                // so the step never takes one to address 0.
                {
                    let cpu = self.cpu_for(hart);
                    forward_machine_interrupt(cpu, &shared);
                }
                let outcome = self.step_hart_with_bus(hart, &bus);
                let is_halted = outcome == StepOutcome::Halted;
                let is_waiting = outcome == StepOutcome::Waiting;
                if !is_waiting {
                    all_waiting = false;
                }
                // The outcome handler needs the CPU and the shared
                // state at once; the hoisted `Arc` clone keeps the
                // two borrows disjoint.
                let run_outcome = {
                    let cpu = self.cpu_for(hart);
                    handle_step_outcome(cpu, outcome, hart, &shared)
                };
                if let Some(run_outcome) = run_outcome {
                    // The faulting step counts, except a halted
                    // CPU, which executed nothing.
                    let steps = if is_halted { steps } else { steps + 1 };
                    return SystemRunResult {
                        outcome: run_outcome,
                        steps,
                    };
                }
                steps += 1;
                if steps >= opts.max_steps {
                    break;
                }
            }
            if all_waiting {
                // No hart made progress: advance time so a timer can
                // wake a sleeper (10,000 ticks per waiting round).
                // `time` is derived from the shared clock, so
                // advancing the base moves `time` and `mtime`
                // together — the old code had to bump every hart's
                // cycle counter by the same amount to keep them in
                // step, which the derived clock makes unnecessary.
                bus.advance_time(10_000);
            }
        }
        SystemRunResult {
            outcome: SystemOutcome::MaxSteps,
            steps,
        }
    }

    /// Parallel runner: one OS thread per hart (`thread::scope`,
    /// so no thread outlives the run). A supervisor loop on the
    /// calling thread spawns a thread for each hart as it starts
    /// (hart 0 is started at load; the rest arrive via SBI HSM),
    /// and stops the run when the step budget is exhausted, a
    /// hart halts or fails, or no hart is running any more. `steps`
    /// counts retired instructions across all harts (batched
    /// claims of at most 4096 per hart keep `--max-instructions`
    /// total-step semantics); unlike the sequential runner it does
    /// NOT count WFI waits. The interleaving is nondeterministic
    /// by nature — the same guest and input can interleave
    /// differently run to run — but no single-hart-visible state
    /// may differ from the sequential run.
    fn run_parallel(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let harts = self.hart_count();
        let shared = self.shared.clone();
        shared.stop.store(false, Ordering::Relaxed);
        for w in &shared.waiting {
            w.store(false, Ordering::Relaxed);
        }
        let shared_total = AtomicU64::new(0);
        let result: Mutex<Option<SystemOutcome>> = Mutex::new(None);
        // Split the CPUs into disjoint borrows (hart 0 is
        // `self.cpu`, the rest are `extra_cpus` in hart order) so
        // each thread owns one CPU for the whole run.
        let mut cpus: Vec<Option<&mut SystemCpu>> = Vec::with_capacity(harts);
        cpus.push(Some(&mut self.cpu));
        for c in &mut self.extra_cpus {
            cpus.push(Some(c));
        }
        std::thread::scope(|scope| {
            let mut spawned = vec![false; harts];
            loop {
                // Spawn a thread for each newly-started hart.
                for hart in 0..harts {
                    if !spawned[hart]
                        && shared.bus.hart_state(hart) == HartState::Started
                    {
                        if let Some(cpu) = cpus[hart].take() {
                            spawned[hart] = true;
                            let shared = &shared;
                            let shared_total = &shared_total;
                            let result = &result;
                            let budget = opts.max_steps;
                            scope.spawn(move || {
                                hart_thread_loop(cpu, shared, shared_total, budget, result);
                            });
                        }
                    }
                }
                if shared.stop.load(Ordering::Relaxed) {
                    break;
                }
                if shared_total.load(Ordering::Relaxed) >= opts.max_steps {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                if result.lock().unwrap().is_some() {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                // Nobody left to run: no hart can issue the SBI
                // call that would start another one, so the run
                // ends (as MaxSteps, like the sequential runner
                // spinning to its budget with every hart stopped).
                if !(0..harts).any(|h| shared.bus.hart_state(h) == HartState::Started) {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_micros(500));
            }
            // Scope exit joins every spawned thread. The stop flag
            // is set on every break above, so a thread asleep in
            // WFI or idling on an unstarted hart wakes and returns
            // within ~100 us.
        });
        let steps = shared_total.load(Ordering::Relaxed);
        let outcome = result
            .lock()
            .unwrap()
            .take()
            .unwrap_or(SystemOutcome::MaxSteps);
        SystemRunResult { outcome, steps }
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

    /// Read physical RAM bytes in tests (through the shared bus
    /// snapshot — the old `bus.inner().borrow().ram[..]` indexing
    /// is gone with the RefCell bus).
    fn ram(emu: &SystemEmulator, addr: u64, len: usize) -> Vec<u8> {
        emu.shared.bus.ram_snapshot(addr, len).unwrap()
    }
    use rv_core::{
        CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MIP, CSR_MSTATUS, CSR_SCAUSE, CSR_SIE,
        CSR_STVEC, MIP_MTIP, MIP_STIP, MSTATUS_MPP_SHIFT,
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
        assert_eq!(
            ram(&emu, dtb_addr, 4),
            vec![0xd0, 0x0d, 0xfe, 0xed],
            "DTB magic at the DTB address"
        );
        // The initrd sits just below the DTB.
        let initrd_start = dtb_addr - initrd.len() as u64;
        assert_eq!(
            ram(&emu, initrd_start, initrd.len()),
            initrd.to_vec()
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
            // The 2 MiB below the image start stays zero.
            assert!(ram(&emu, RAM_BASE, 0x200000).iter().all(|&b| b == 0));
            assert_eq!(ram(&emu, RAM_BASE + 0x200000, 0x100), vec![0x11; 0x100]);
            assert!(ram(&emu, RAM_BASE + 0x200100, 0x400000 - 0x200100)
                .iter()
                .all(|&b| b == 0));
            assert_eq!(
                ram(&emu, RAM_BASE + 0x1000000, 0x1000),
                vec![0xAA; 0x1000]
            );
            assert_eq!(
                ram(&emu, RAM_BASE + 0x1200000, 0x2000),
                vec![0xBB; 0x2000]
            );
            assert_eq!(ram(&emu, RAM_BASE + 0x1400000, 0x100), vec![0xCC; 0x100]);
            assert!(ram(&emu, RAM_BASE + 0x1202000, 0x1000)
                .iter()
                .all(|&b| b == 0));
            assert_eq!(
                ram(&emu, dtb_addr, 4),
                vec![0xd0, 0x0d, 0xfe, 0xed]
            );
        }
        // S-mode handoff as usual.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(emu.cpu.reg(11), dtb_addr);
    }

    #[test]
    fn load_linux_kernel_six_segment_layout_haystack_bytes() {
        // Joel's real vmlinux has SIX PT_LOAD segments (p_paddr 0x0,
        // 0xe00000, 0x1000000, 0x1200000, 0x1800000, 0x1a00000). The
        // 2026-12-07 stall put the kernel spinning in __pi_strlen on
        // a string at virtual 0xffffffff81ab9b1e — physical
        // 0x81cb9b1e, which is 0xb9b1e bytes into the sixth segment
        // (addr2line: compat_vdso_end). This pins the loader for that
        // exact address: the sixth segment's file bytes must land
        // there verbatim and its BSS tail must be zero, so a strlen
        // over those bytes sees the ELF's own contents rather than
        // stale or shifted data.
        let mut seg6 = vec![0u8; 0xb9b1e + 64];
        for (i, b) in seg6.iter_mut().enumerate() {
            *b = (i & 0xff) as u8;
        }
        let seg6_len = seg6.len() as u64;
        let elf = make_test_elf(
            0xffff_ffff_8000_0000,
            &[
                (0xffff_ffff_8000_0000, 0x0, &[0x11; 0x100], 0x200000),
                (0xffff_ffff_80e0_0000, 0xe00000, &[0xAA; 0x1000], 0x1000),
                (0xffff_ffff_8100_0000, 0x1000000, &[0xBB; 0x2000], 0x3000),
                (0xffff_ffff_8120_0000, 0x1200000, &[0xCC; 0x100], 0x100),
                (0xffff_ffff_8180_0000, 0x1800000, &[0xDD; 0x100], 0x100),
                (0xffff_ffff_81a0_0000, 0x1a00000, &seg6, seg6_len + 0x1000),
            ],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "console=ttyS0")
            .expect("six-segment vmlinux-shaped ELF loads");
        assert_eq!(
            info.segments.iter().map(|s| s.paddr).collect::<Vec<_>>(),
            vec![
                KERNEL_FLAT_LOAD,
                KERNEL_FLAT_LOAD + 0xe00000,
                KERNEL_FLAT_LOAD + 0x1000000,
                KERNEL_FLAT_LOAD + 0x1200000,
                KERNEL_FLAT_LOAD + 0x1800000,
                KERNEL_FLAT_LOAD + 0x1a00000,
            ]
        );
        {
            // The haystack address: physical 0x81cb9b1e is 0xb9b1e
            // bytes into the sixth segment.
            let hay = ram(&emu, 0x81cb9b1e, 64);
            assert_eq!(hay[0], (0xb9b1e & 0xff) as u8);
            assert_eq!(hay[1], ((0xb9b1e + 1) & 0xff) as u8);
            assert_eq!(hay[63], ((0xb9b1e + 63) & 0xff) as u8);
            // The sixth segment's BSS tail (past file size) is zero.
            let bss = KERNEL_FLAT_LOAD + 0x1a00000 + seg6_len;
            assert!(ram(&emu, bss, 0x1000).iter().all(|&b| b == 0));
        }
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
        assert_eq!(
            ram(&flat_emu, RAM_BASE + 0x200000, 0x10),
            ram(&elf_emu, RAM_BASE + 0x200000, 0x10)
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
        assert_eq!(
            ram(&emu, RAM_BASE + 0x200000, 0x80),
            vec![0x11; 0x80]
        );
        assert!(ram(&emu, RAM_BASE + 0x200080, 0x80)
            .iter()
            .all(|&b| b == 0));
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
        // The drain thread forwards asynchronously: wait (bounded)
        // for both bytes to land in the UART FIFO.
        let start = std::time::Instant::now();
        while emu.shared.bus.uart_input_len() < 2 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "stdin drain thread did not deliver the bytes"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Both bytes reached the UART FIFO and raised its IRQ.
        assert_eq!(emu.shared.bus.uart_input_len(), 2);
        assert_ne!(emu.shared.bus.plic_pending_bits() & (1 << 10), 0);
        // A second pump with nothing queued changes nothing.
        emu.pump();
        assert_eq!(emu.shared.bus.uart_input_len(), 2);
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
        emu.shared.bus.write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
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
        emu.shared.bus.write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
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
        emu.shared.bus.write_ram(RAM_BASE, &0xffff_ffffu32.to_le_bytes());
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
        emu.shared.bus.clint().set_mtimecmp(0, 100);
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            7
        ));
        // MRET back to the interrupted S-mode code.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE + 0x100);
        // STIP is set for the kernel; MTIP is suppressed for this
        // mtimecmp value.
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        // The pump does not re-assert MTIP for the same mtimecmp...
        emu.shared.bus.set_mtime(200); // timer still pending
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        // ...but a new mtimecmp re-arms it.
        emu.shared.bus.clint().set_mtimecmp(0, 300);
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0); // mtime 200 < 300
        emu.shared.bus.set_mtime(300);
        emu.pump();
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
    }

    #[test]
    fn machine_interrupt_forward_other_causes() {
        let mut emu = forward_setup();
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            11
        )); // MEI -> SEIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SEIP, 0);
        let mut emu = forward_setup();
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            3
        )); // MSI -> SSIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SSIP, 0);
        let mut emu = forward_setup();
        assert!(!forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            9
        )); // SEI: not forwardable
    }

    #[test]
    fn timer_interrupt_reaches_supervisor_through_the_run_loop() {
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.shared.bus.write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Enable the machine timer interrupt; the timer is already
        // pending (mtime 0 >= mtimecmp 0).
        emu.cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        emu.shared.bus.clint().set_mtimecmp(0, 0);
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
    fn timer_tick_reaches_supervisor_without_mtie() {
        // Regression test for the round-11 boot stall: the boot
        // hart idled in WFI forever after "scheduler live" (2B
        // steps, no `rustos> ` prompt, pc in the idle loop). Root
        // cause: STIP was only ever set by the MTIP forward, but
        // the RustOS kernel never sets MIE.MTIE — it enables the
        // timer via sie.STIE only — so MTIP is never taken, the
        // forward never runs, and the tick never reaches S-mode.
        // STIP must be level-driven from the timer (as the old
        // pump did), independent of the MTIP forward.
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.shared.bus.write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // The OpenSBI-style handoff delegation (mideleg 0x222):
        // STI is delegated to S, as in the real kernel boot.
        emu.cpu.csrs.apply_handoff_delegation();
        // The kernel's enable: sie.STIE only — MIE.MTIE is NEVER
        // set (mie stays 0), exactly as the real kernel runs.
        // (Use `write`, not `raw_write`: only the aliasing write
        // routes sie.STIE into mie.STIE.)
        emu.cpu.csrs.write(CSR_SIE, MIP_STIP);
        emu.cpu.csrs.raw_write(CSR_MSTATUS, 0x2); // SIE
        emu.shared.bus.clint().set_mtimecmp(0, 0); // timer already pending
        // A plain pump must assert STIP from the timer alone — no
        // MTIP take, no forward.
        emu.pump();
        assert_ne!(
            emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP,
            0,
            "STIP must be level-driven from the timer"
        );
        // And the tick is actually taken: stvec points at a `sret`
        // (0x10200073) at RAM_BASE+0x100, so the hart bounces
        // between the loop and the handler instead of idling.
        emu.shared.bus.write_ram(RAM_BASE + 0x100, &0x1020_0073u32.to_le_bytes());
        emu.cpu.csrs.raw_write(CSR_STVEC, RAM_BASE + 0x100);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        // The hart took the STI: scause holds the supervisor
        // timer interrupt (cause 5, interrupt bit set). (pc alone
        // cannot prove it — the hart bounces between the `j .`
        // loop and the `sret` handler, so it may end on either.)
        assert_eq!(
            emu.cpu.csrs.raw(CSR_SCAUSE),
            5 | (1u64 << 63),
            "the tick never preempted the idle loop"
        );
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
        emu.shared.bus.write_ram(RAM_BASE + 0x100, b"shared");
        assert_eq!(
            ram(&emu, RAM_BASE + 0x100, 6),
            b"shared".to_vec()
        );
        // A stopped hart steps as Waiting and never runs: load a
        // halting ebreak at RAM_BASE and run — hart 0 halts, but
        // the stopped harts never even stepped.
        emu.shared.bus.write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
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
        let dtb = ram(&emu, dtb_addr, 0x1000);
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
        let mut bus = emu.shared.bus.clone();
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
        assert_eq!(
            bus.with_devices(|d| d.virtio[0].queues[0].desc_addr),
            block
        );
        assert_eq!(
            bus.with_devices(|d| d.virtio[0].queues[0].avail_addr),
            block + 128 * 16
        );
        assert_eq!(
            bus.with_devices(|d| d.virtio[0].queues[0].used_addr),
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
        assert_eq!(
            bus.ram_snapshot(data, 1024).unwrap(),
            image[1024..2048].to_vec()
        );
        assert_eq!(bus.ram_snapshot(status, 1).unwrap()[0], 0);
        // The used ring has one entry: id 0, len 1024 + 1 (status).
        let used = block + crate::virtio::legacy_used_offset(128) as u64;
        let used_bytes = bus.ram_snapshot(used, 12).unwrap();
        assert_eq!(u16::from_le_bytes([used_bytes[2], used_bytes[3]]), 1);
        assert_eq!(
            u32::from_le_bytes(used_bytes[4..8].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(used_bytes[8..12].try_into().unwrap()),
            1025
        );
        // Completion is visible to the guest two ways: the
        // device's InterruptStatus bit, and the PLIC line for
        // the slot (blk = irq 1). Without the PLIC line Linux
        // never runs virtio_blk's completion handler.
        assert_ne!(bus.with_devices(|d| d.virtio[0].interrupt_status) & 1, 0);
        assert_ne!(
            bus.plic_pending_bits() & (1 << 1),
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
        let mut bus = emu.shared.bus.clone();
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
        let used_bytes = bus.ram_snapshot(used, 4).unwrap();
        assert_eq!(u16::from_le_bytes([used_bytes[2], used_bytes[3]]), 1);
        assert_eq!(bus.ram_snapshot(status, 1).unwrap()[0], 1);
        assert_eq!(bus.ram_snapshot(data, 1).unwrap()[0], 0xAA);
        assert_ne!(bus.with_devices(|d| d.virtio[0].interrupt_status) & 1, 0);
        assert_ne!(bus.plic_pending_bits() & (1 << 1), 0);
    }
}
