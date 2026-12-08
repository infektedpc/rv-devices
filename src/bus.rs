//! The physical system bus: RAM plus the memory-mapped devices.
//!
//! Machine model (QEMU `virt`-inspired, ported from the proven
//! core's `memory.rs` `Bus`):
//!
//! * RAM:  0x8000_0000 .. 0x8000_0000 + ram_size (default 128 MiB)
//! * UART: 0x1000_0000 (16550-compatible, 8 registers)
//! * CLINT: 0x0200_0000 (MSIP, MTIMECMP, MTIME)
//! * PLIC: 0x0C00_0000 (priorities, pending, enables, threshold/claim)
//! * Framebuffer regs: 0x4000_0000; pixels: 0x4001_0000
//! * Virtio-MMIO slots at 0x1000_1000 + slot*0x1000 (blk, gpu,
//!   input, unused)
//!
//! Unlike [`rv_core::FlatMemory`], this bus is a physical bus: RAM
//! has no page permissions and multi-byte accesses are assembled
//! byte-wise (the proven core's behaviour — the Sv39 layer above
//! enforces alignment and permissions on virtual addresses). An
//! unmapped address faults with an access fault (load/store/fetch
//! kind by access), never reads as 0.
//!
//! Threading (parallel harts): the bus is split by access pattern.
//! RAM is lock-free — one `AtomicU8` per guest byte, so the
//! fetch/load/store hot path (nearly every instruction) never takes
//! a lock. The devices (UART, PLIC, framebuffer registers, virtio
//! registers + disk image) live behind one `Mutex<Devices>`: MMIO
//! is rare relative to RAM, and the device state machines (UART
//! FIFOs, PLIC claim, virtio queues) need multi-field atomicity.
//! The CLINT is all atomics (`mtimecmp`/`msip`) with `mtime`
//! derived from the retired-step counters (see `SharedBus::mtime`).
//! AMO/LR/SC atomicity and reservation invalidation use a second
//! mutex (`atomics`) — taken only by AMO/LR/SC and by stores while
//! a reservation is live, never by plain loads or fetches. The
//! `SharedBus` handle is `Clone` (an `Arc`): each hart thread owns
//! a clone, and all of them address the same inner state.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use rv_core::{amo_apply32, amo_apply64, AmoOp, MemoryBus, Trap, TrapKind};

use crate::clint::Clint;
use crate::fb::Framebuffer;
use crate::plic::Plic;
use crate::uart::{Uart, UART_RBR_THR};
use crate::virtio::{
    process_blk_queue, process_gpu_queue, process_input_queue, VirtioDeviceKind,
    InputEvent, VirtioMmio,
};
use crate::{
    CLINT_BASE, FB_BASE, FB_PIXEL_BASE, FB_PIXEL_END, PLIC_BASE, RAM_BASE, UART_BASE, VIRTIO_BASE,
    VIRTIO_SLOT_SIZE,
};

const UART_END: u64 = UART_BASE + 7;
const CLINT_END: u64 = CLINT_BASE + 0xffff;
const PLIC_END: u64 = PLIC_BASE + 0x3ff_ffff;
const FB_REG_END: u64 = FB_BASE + 0x13;
const VIRTIO_END: u64 = VIRTIO_BASE + 4 * VIRTIO_SLOT_SIZE - 1;

/// No reservation held (sentinel for the per-hart reservation slots).
const NO_RESERVATION: u64 = u64::MAX;
/// No pending HSM start request (sentinel for `hart_start_addr`).
const NO_START_REQUEST: u64 = u64::MAX;

/// A hart's SBI HSM state: whether the system runner steps it.
/// Hart 0 starts `Started`; secondaries start `Stopped` and are
/// started by an SBI HSM `hart_start` call (see [`crate::sbi`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HartState {
    Started,
    Stopped,
}

impl HartState {
    fn as_u8(self) -> u8 {
        match self {
            HartState::Started => 1,
            HartState::Stopped => 0,
        }
    }

    fn from_u8(v: u8) -> Self {
        if v == 1 {
            HartState::Started
        } else {
            HartState::Stopped
        }
    }
}

/// One per-hart step counter, padded to a cache line so harts
/// retiring instructions concurrently never share a line (false
/// sharing would serialize the hottest counter in the system).
#[repr(align(64))]
pub struct PaddedAtomicU64(pub AtomicU64);

/// Lock-free guest RAM: one atomic byte per guest byte.
///
/// Loads, fetches and stores hit this directly with `Relaxed`
/// atomics (plain `mov` on x86-64). Byte-wise multi-byte accesses
/// are NOT atomic as a group — exactly like the old `Vec<u8>` RAM
/// under a single thread, where a concurrent hart could also
/// observe a torn multi-byte value. Guests that need atomicity use
/// AMO/LR/SC, which go through the bus's atomicity lock. Bulk
/// operations (the loader, virtio queue copies) loop per byte.
pub struct Ram {
    data: Box<[AtomicU8]>,
    size: u64,
}

impl Ram {
    pub fn new(size: usize) -> Self {
        // Bulk zeroed allocation: the old per-element
        // `resize_with(|| AtomicU8::new(0))` took ~10 s for a
        // 128 MiB RAM in debug builds (one closure call per byte),
        // which blew every GUI test's 5 s load timeout. `calloc`
        // hands back kernel-zeroed pages, so construction is
        // milliseconds in debug and release alike.
        let data: Box<[AtomicU8]> = if size == 0 {
            Box::new([])
        } else {
            use std::alloc::{alloc_zeroed, Layout};
            let layout = Layout::array::<AtomicU8>(size).expect("RAM size overflow");
            // SAFETY: `alloc_zeroed` returns `size` zeroed bytes
            // (or aborts on OOM); AtomicU8 is a single zero byte
            // in that state, so every slot holds a valid value.
            let ptr = unsafe { alloc_zeroed(layout) as *mut AtomicU8 };
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, size)) }
        };
        Self {
            data,
            size: size as u64,
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// RAM-relative offset for a physical address, or `None`
    /// outside RAM.
    fn offset(&self, addr: u64) -> Option<usize> {
        if addr >= RAM_BASE && addr < RAM_BASE + self.size {
            Some((addr - RAM_BASE) as usize)
        } else {
            None
        }
    }

    fn offset_len(&self, addr: u64, len: usize) -> Option<usize> {
        let off = self.offset(addr)?;
        if off.checked_add(len)? <= self.data.len() {
            Some(off)
        } else {
            None
        }
    }

    pub fn load_u8(&self, addr: u64) -> Option<u8> {
        self.offset(addr)
            .map(|off| self.data[off].load(Ordering::Relaxed))
    }

    pub fn store_u8(&self, addr: u64, value: u8) -> bool {
        match self.offset(addr) {
            Some(off) => {
                self.data[off].store(value, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// Little-endian multi-byte load, any alignment, `None`
    /// outside RAM.
    pub fn read_u16(&self, addr: u64) -> Option<u16> {
        let off = self.offset_len(addr, 2)?;
        Some(u16::from_le_bytes([
            self.data[off].load(Ordering::Relaxed),
            self.data[off + 1].load(Ordering::Relaxed),
        ]))
    }

    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let off = self.offset_len(addr, 4)?;
        let mut b = [0u8; 4];
        for (i, x) in b.iter_mut().enumerate() {
            *x = self.data[off + i].load(Ordering::Relaxed);
        }
        Some(u32::from_le_bytes(b))
    }

    pub fn read_u64(&self, addr: u64) -> Option<u64> {
        let off = self.offset_len(addr, 8)?;
        let mut b = [0u8; 8];
        for (i, x) in b.iter_mut().enumerate() {
            *x = self.data[off + i].load(Ordering::Relaxed);
        }
        Some(u64::from_le_bytes(b))
    }

    pub fn write_u16(&self, addr: u64, value: u16) -> bool {
        let off = match self.offset_len(addr, 2) {
            Some(o) => o,
            None => return false,
        };
        for (i, b) in value.to_le_bytes().iter().enumerate() {
            self.data[off + i].store(*b, Ordering::Relaxed);
        }
        true
    }

    pub fn write_u32(&self, addr: u64, value: u32) -> bool {
        let off = match self.offset_len(addr, 4) {
            Some(o) => o,
            None => return false,
        };
        for (i, b) in value.to_le_bytes().iter().enumerate() {
            self.data[off + i].store(*b, Ordering::Relaxed);
        }
        true
    }

    pub fn write_u64(&self, addr: u64, value: u64) -> bool {
        let off = match self.offset_len(addr, 8) {
            Some(o) => o,
            None => return false,
        };
        for (i, b) in value.to_le_bytes().iter().enumerate() {
            self.data[off + i].store(*b, Ordering::Relaxed);
        }
        true
    }

    /// Copy `len` bytes out of RAM starting at `addr`, or `None`
    /// if any part falls outside RAM.
    pub fn read_slice(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        let off = self.offset_len(addr, len)?;
        let mut out = Vec::with_capacity(len);
        for b in &self.data[off..off + len] {
            out.push(b.load(Ordering::Relaxed));
        }
        Some(out)
    }

    /// Copy `data` into RAM at `addr`; false if any part falls
    /// outside RAM (nothing is written then).
    pub fn write_slice(&self, addr: u64, data: &[u8]) -> bool {
        let off = match self.offset_len(addr, data.len()) {
            Some(o) => o,
            None => return false,
        };
        for (i, b) in data.iter().enumerate() {
            self.data[off + i].store(*b, Ordering::Relaxed);
        }
        true
    }

    /// Fill a RAM range with one byte; false if outside RAM.
    pub fn fill(&self, addr: u64, len: u64, value: u8) -> bool {
        let off = match self.offset_len(addr, len as usize) {
            Some(o) => o,
            None => return false,
        };
        for b in &self.data[off..off + len as usize] {
            b.store(value, Ordering::Relaxed);
        }
        true
    }

    /// A plain snapshot of a RAM range (tests / debugging only —
    /// a concurrent hart may be writing while this copies).
    pub fn snapshot(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        self.read_slice(addr, len)
    }
}

/// The mutex-guarded devices: everything that is not RAM and not
/// the all-atomic CLINT. Held only for one MMIO access at a time
/// (or one virtio queue drain) — never across a CPU step.
pub struct Devices {
    pub uart: Uart,
    pub plic: Plic,
    pub fb: Framebuffer,
    /// Virtio-MMIO slots: 0 = blk, 1 = gpu, 2 = input, 3 = unused.
    pub virtio: Vec<VirtioMmio>,
}

impl Devices {
    fn new(harts: usize) -> Self {
        Self {
            uart: Uart::new(),
            plic: Plic::with_harts(harts),
            fb: Framebuffer::new(),
            virtio: vec![
                VirtioMmio::new(VirtioDeviceKind::Block),
                VirtioMmio::new(VirtioDeviceKind::Gpu),
                VirtioMmio::new(VirtioDeviceKind::Input),
                VirtioMmio::new(VirtioDeviceKind::Unused),
            ],
        }
    }
}

struct BusInner {
    ram: Ram,
    ram_size: u64,
    devices: Mutex<Devices>,
    clint: Clint,
    /// Guards CLINT read-modify-write sequences (byte-wise MMIO
    /// writes merge against a 64-bit read). The CLINT registers
    /// themselves are atomic; this lock only makes the RMW pair
    /// atomic, so two harts writing different bytes of one register
    /// cannot lose each other's byte.
    clint_rmw: Mutex<()>,
    /// Retired-step counter per hart (see `SharedBus::mtime`).
    hart_steps: Vec<PaddedAtomicU64>,
    /// `mtime` re-base: `mtime = max(hart_steps) + mtime_base`
    /// (wrapping). Adjusted by a guest write to the mtime register
    /// and by the all-harts-waiting advance.
    mtime_base: AtomicU64,
    /// SBI HSM state per hart, by hart id.
    hart_states: Vec<AtomicU8>,
    /// Pending SBI HSM `hart_start` requests: start address per
    /// hart (`NO_START_REQUEST` = none), opaque value alongside.
    hart_start_addr: Vec<AtomicU64>,
    hart_start_opaque: Vec<AtomicU64>,
    /// Guards AMO / LR / SC and reservation invalidation. Taken
    /// only on those operations and by stores while a reservation
    /// is live — never by plain loads, fetches, or timer checks.
    atomics: Mutex<()>,
    /// LR/SC reservations, one per hart at most (address, or
    /// `NO_RESERVATION`). A store to a reserved address drops
    /// every entry naming it.
    reservations: Vec<AtomicU64>,
    /// How many reservations are live right now. The store fast
    /// path reads this first: when it is 0, a store needs no lock
    /// and no invalidation scan at all.
    reservations_live: AtomicU64,
    /// Bumped on every PLIC state mutation (pending, enable,
    /// priority, threshold, claim). Hart threads cache the last
    /// value they saw and only recompute their MEIP/SEIP bits when
    /// it changes — so the PLIC costs one atomic load per step,
    /// not a mutex per step.
    plic_generation: AtomicU64,
    /// How many harts this bus models.
    harts: usize,
}

/// A shareable handle to one system bus: N CPUs step against the
/// same bus through clones of this handle (each CPU owns one; the
/// underlying bus is the same `Arc`). All shared state is atomic
/// or mutex-guarded — there is no `RefCell` any more, so any
/// thread may hold a clone and step its hart concurrently.
#[derive(Clone)]
pub struct SharedBus(Arc<BusInner>);

impl SharedBus {
    pub fn new(ram_size: u64) -> Self {
        Self::with_harts(ram_size, 1)
    }

    /// A bus for `harts` harts: per-hart CLINT/PLIC state, hart 0
    /// started and the rest stopped (SBI HSM starts them).
    pub fn with_harts(ram_size: u64, harts: usize) -> Self {
        let harts = harts.max(1);
        let mut hart_states = Vec::with_capacity(harts);
        for h in 0..harts {
            hart_states.push(AtomicU8::new(if h == 0 { 1 } else { 0 }));
        }
        Self(Arc::new(BusInner {
            ram: Ram::new(ram_size as usize),
            ram_size,
            devices: Mutex::new(Devices::new(harts)),
            clint: Clint::with_harts(harts),
            clint_rmw: Mutex::new(()),
            hart_steps: (0..harts)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            mtime_base: AtomicU64::new(0),
            hart_states,
            hart_start_addr: (0..harts).map(|_| AtomicU64::new(NO_START_REQUEST)).collect(),
            hart_start_opaque: (0..harts).map(|_| AtomicU64::new(0)).collect(),
            atomics: Mutex::new(()),
            reservations: (0..harts).map(|_| AtomicU64::new(NO_RESERVATION)).collect(),
            reservations_live: AtomicU64::new(0),
            plic_generation: AtomicU64::new(0),
            harts,
        }))
    }

    /// Number of harts this bus models.
    pub fn hart_count(&self) -> usize {
        self.0.harts
    }

    pub fn ram_range(&self) -> (u64, u64) {
        (RAM_BASE, RAM_BASE + self.0.ram_size)
    }

    fn in_ram(&self, addr: u64) -> bool {
        addr >= RAM_BASE && addr < RAM_BASE + self.0.ram_size
    }

    // -- time -----------------------------------------------------

    /// The shared wall clock (CLINT `mtime`): the retired-step
    /// count of the busiest hart, plus the re-base.
    ///
    /// The old code ticked a stored `mtime` once per round-robin
    /// round — one tick per step of any single hart. The derived
    /// clock keeps that rate (the busiest hart retires one step
    /// per round) in both modes, and `time` reads this same value,
    /// so `time` == `mtime` holds exactly on every hart without
    /// any resync. When only one hart runs, its steps are the
    /// clock; when all harts sleep, the supervisor advances the
    /// base instead (see `advance_time`).
    pub fn mtime(&self) -> u64 {
        let max = self
            .0
            .hart_steps
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);
        max.wrapping_add(self.0.mtime_base.load(Ordering::Relaxed))
    }

    /// Record one retired step for `hart` (called once per
    /// `Cpu::step`, by the stepping thread).
    pub fn note_step(&self, hart: usize) {
        if let Some(c) = self.0.hart_steps.get(hart) {
            c.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Re-base the clock so `mtime()` becomes `value` (a guest
    /// write to the mtime register). The busiest hart's step count
    /// may advance a little between the read and the store, so the
    /// result can be off by a few ticks — guests never write mtime
    /// in practice (Linux/RustOS only read it).
    pub fn set_mtime(&self, value: u64) {
        let max = self
            .0
            .hart_steps
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);
        self.0
            .mtime_base
            .store(value.wrapping_sub(max), Ordering::Relaxed);
    }

    /// Advance the clock by `ticks` without any hart stepping (the
    /// all-harts-waiting case: a timer must be able to wake a
    /// sleeper).
    pub fn advance_time(&self, ticks: u64) {
        self.0.mtime_base.fetch_add(ticks, Ordering::Relaxed);
    }

    /// RAM size in bytes (for the runner: the stack top on a
    /// hart start).
    pub fn ram_size(&self) -> u64 {
        self.0.ram_size
    }

    /// Direct access to the CLINT (its methods take the current
    /// `mtime` as a parameter — callers pass `self.mtime()`).
    pub fn clint(&self) -> &Clint {
        &self.0.clint
    }

    /// MTIMECMP for `hart` (u64::MAX = never fires).
    pub fn mtimecmp(&self, hart: usize) -> u64 {
        self.0.clint.mtimecmp(hart)
    }

    /// Is the timer interrupt pending for `hart` at the current time?
    pub fn timer_pending(&self, hart: usize) -> bool {
        self.0.clint.timer_pending(hart, self.mtime())
    }

    // -- HSM ------------------------------------------------------

    /// A hart's SBI HSM state.
    pub fn hart_state(&self, hart: usize) -> HartState {
        self.0
            .hart_states
            .get(hart)
            .map(|s| HartState::from_u8(s.load(Ordering::Acquire)))
            .unwrap_or(HartState::Stopped)
    }

    fn set_hart_state(&self, hart: usize, state: HartState) {
        if let Some(s) = self.0.hart_states.get(hart) {
            s.store(state.as_u8(), Ordering::Release);
        }
    }

    /// Reset the HSM state (a second load after a run starts
    /// clean): hart 0 Started, the rest Stopped, and any queued
    /// start requests cleared.
    pub fn reset_hart_states(&self) {
        for (i, s) in self.0.hart_states.iter().enumerate() {
            s.store(
                if i == 0 {
                    HartState::Started
                } else {
                    HartState::Stopped
                }
                .as_u8(),
                Ordering::Release,
            );
        }
        for a in self.0.hart_start_addr.iter() {
            a.store(NO_START_REQUEST, Ordering::Release);
        }
    }

    /// Is there a queued-but-not-yet-applied HSM start request for
    /// `hart`? (The runner applies it before the hart's next step.)
    pub fn has_pending_start(&self, hart: usize) -> bool {
        self.0
            .hart_start_addr
            .get(hart)
            .map(|a| a.load(Ordering::Acquire) != NO_START_REQUEST)
            .unwrap_or(false)
    }

    /// Take a pending start request out (leaving none behind).
    pub fn take_hart_start_req(&self, hart: usize) -> Option<(u64, u64)> {
        let addr = self.0.hart_start_addr.get(hart)?;
        let a = addr.swap(NO_START_REQUEST, Ordering::AcqRel);
        if a == NO_START_REQUEST {
            return None;
        }
        let opaque = self
            .0
            .hart_start_opaque
            .get(hart)
            .map(|o| o.load(Ordering::Acquire))
            .unwrap_or(0);
        Some((a, opaque))
    }

    /// Queue an SBI HSM `hart_start` for `hart`: mark it Started
    /// and record (start address, opaque). Fails (returns false)
    /// when the hart does not exist or is already Started — the
    /// caller reports SBI_ERR_ALREADY_STARTED / NOT_SUPPORTED.
    /// The state change and the request write are one atomic step
    /// under the coordination lock, so two harts racing to start
    /// the same target cannot both succeed.
    pub fn queue_hart_start(&self, hart: usize, start_addr: u64, opaque: u64) -> bool {
        if hart >= self.0.harts {
            return false;
        }
        let _g = self.lock_atomics();
        if self.hart_state(hart) == HartState::Started {
            return false;
        }
        self.set_hart_state(hart, HartState::Started);
        if let Some(o) = self.0.hart_start_opaque.get(hart) {
            o.store(opaque, Ordering::Relaxed);
        }
        if let Some(a) = self.0.hart_start_addr.get(hart) {
            // The address store publishes the request (Release):
            // the opaque value is written first, so a reader that
            // sees a non-sentinel address also sees the opaque.
            a.store(start_addr, Ordering::Release);
        }
        true
    }

    /// Stop `hart` (SBI HSM `hart_stop` — the calling hart stops
    /// itself).
    pub fn stop_hart(&self, hart: usize) {
        self.set_hart_state(hart, HartState::Stopped);
    }

    // -- reservations (LR/SC) -------------------------------------

    /// Register `hart`'s LR/SC reservation at `addr` (replacing
    /// any older one it held — a hart holds at most one).
    pub fn register_reservation(&self, hart: usize, addr: u64) {
        if let Some(slot) = self.0.reservations.get(hart) {
            let prev = slot.swap(addr, Ordering::Relaxed);
            if prev == NO_RESERVATION {
                self.0.reservations_live.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Drop `hart`'s reservation, if any.
    pub fn clear_reservation(&self, hart: usize) {
        if let Some(slot) = self.0.reservations.get(hart) {
            let prev = slot.swap(NO_RESERVATION, Ordering::Relaxed);
            if prev != NO_RESERVATION {
                self.0.reservations_live.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Is `hart`'s reservation at `addr` still valid?
    pub fn reservation_valid(&self, hart: usize, addr: u64) -> bool {
        self.0
            .reservations
            .get(hart)
            .map(|s| s.load(Ordering::Relaxed) == addr)
            .unwrap_or(false)
    }

    /// A store to `addr` invalidates every hart's reservation
    /// naming it (exact-address granularity, like the CPU's own
    /// check). Must be called with the atomics lock held. The
    /// compare-exchange only clears a slot that still names
    /// `addr` — a reservation for another address (including one
    /// registered concurrently by a lock-free `register`) is left
    /// alone, and the live count stays exact.
    fn invalidate_reservations_locked(&self, addr: u64) {
        for slot in &self.0.reservations {
            if slot
                .compare_exchange(addr, NO_RESERVATION, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.0.reservations_live.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Invalidate reservations for every byte a store covers
    /// (a 32-bit store clears a reservation on any byte it
    /// touches). Must be called with the atomics lock held.
    fn invalidate_range_locked(&self, addr: u64, len: u64) {
        for i in 0..len {
            self.invalidate_reservations_locked(addr.wrapping_add(i));
        }
    }

    /// The store-side invalidation, with the fast path: when no
    /// reservation is live anywhere, a store pays nothing. When
    /// one is live, the store takes the atomics lock and
    /// invalidates under it. The post-write re-check closes the
    /// window between the first check and the write: a reservation
    /// that registered during the write is still live afterwards
    /// (its SC takes the atomics lock, which needs far longer than
    /// this window), so it is caught and invalidated then.
    fn invalidate_for_store(&self, addr: u64, len: u64) {
        if self.0.reservations_live.load(Ordering::Relaxed) == 0 {
            // No reservation anywhere — but one may have registered
            // during the write itself; re-check before skipping.
            if self.0.reservations_live.load(Ordering::Relaxed) == 0 {
                return;
            }
        }
        let _g = self.lock_atomics();
        self.invalidate_range_locked(addr, len);
    }

    // -- locks ----------------------------------------------------

    fn lock_devices(&self) -> MutexGuard<'_, Devices> {
        self.0.devices.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_atomics(&self) -> MutexGuard<'_, ()> {
        self.0.atomics.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_clint_rmw(&self) -> MutexGuard<'_, ()> {
        self.0.clint_rmw.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run `f` with the devices locked (for the GUI frame snapshot
    /// and tests — the hot path never uses this).
    pub fn with_devices<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut Devices) -> R,
    {
        f(&mut self.lock_devices())
    }

    // -- PLIC -----------------------------------------------------

    /// The generation counter: bumped on every PLIC mutation.
    pub fn plic_generation(&self) -> u64 {
        self.0.plic_generation.load(Ordering::Relaxed)
    }

    fn bump_plic_generation(&self) {
        self.0.plic_generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Set or clear a PLIC pending bit (UART input, virtio
    /// completion). Bumps the generation so hart threads recompute
    /// their interrupt bits.
    pub fn plic_set_pending(&self, source: u32, pending: bool) {
        {
            let mut d = self.lock_devices();
            d.plic.set_pending(source, pending);
        }
        self.bump_plic_generation();
    }

    /// Is any enabled source above threshold pending for `context`?
    /// (No generation bump — a pure read.)
    pub fn plic_irq_pending(&self, context: usize) -> bool {
        self.lock_devices().plic.irq_pending(context)
    }

    /// MEIP/SEIP for `hart` in one lock acquisition.
    pub fn plic_irq_pending_both(&self, hart: usize) -> (bool, bool) {
        let d = self.lock_devices();
        (
            d.plic.irq_pending(Plic::context(hart, 0)),
            d.plic.irq_pending(Plic::context(hart, 1)),
        )
    }

    /// The raw pending bits (tests / status).
    pub fn plic_pending_bits(&self) -> u32 {
        self.lock_devices().plic.pending
    }

    // -- UART -----------------------------------------------------

    /// Feed a byte to the guest UART (keyboard / terminal input).
    /// Raises PLIC IRQ 10 (UART0) while input is waiting.
    pub fn push_input(&self, b: u8) {
        {
            let mut d = self.lock_devices();
            d.uart.push_input(b);
            d.plic.set_pending(10, true);
        }
        self.bump_plic_generation();
    }

    /// Write one byte to the guest UART output (SBI putchar/DBCN).
    pub fn uart_push_output(&self, b: u8) {
        self.lock_devices().uart.push_output(b);
    }

    /// Pop one byte from the guest UART input (SBI getchar/DBCN
    /// read), or `None` when the FIFO is empty. Draining the FIFO
    /// drops the UART IRQ.
    pub fn uart_pop_input(&self) -> Option<u8> {
        let v;
        {
            let mut d = self.lock_devices();
            v = d.uart.input.pop_front();
            if v.is_some() && d.uart.input.is_empty() {
                d.plic.set_pending(10, false);
                drop(d);
                self.bump_plic_generation();
                return v;
            }
        }
        v
    }

    /// Feed a string to the guest UART input (tests).
    pub fn uart_push_input_str(&self, s: &str) {
        for b in s.bytes() {
            self.push_input(b);
        }
    }

    /// Bytes the guest has written to the UART so far (also the SBI
    /// console output). A copy.
    pub fn uart_output(&self) -> Vec<u8> {
        self.lock_devices().uart.output.clone()
    }

    /// How many input bytes are waiting in the UART FIFO.
    pub fn uart_input_len(&self) -> usize {
        self.lock_devices().uart.input.len()
    }

    /// Mirror the guest UART output to host stdout (the CLI enables
    /// this for `--system` / `--kernel` runs).
    pub fn set_uart_echo(&self, echo: bool) {
        self.lock_devices().uart.echo_stdout = echo;
    }

    // -- framebuffer ----------------------------------------------

    /// Framebuffer register read (tests / GUI).
    pub fn fb_read_reg(&self, offset: u64) -> u32 {
        self.lock_devices().fb.read_reg(offset)
    }

    /// One pixel (tests).
    pub fn fb_pixel(&self, x: u32, y: u32) -> u32 {
        self.lock_devices().fb.pixel(x, y)
    }

    /// A snapshot of the framebuffer pixels + dimensions (the GUI
    /// display path — taken between chunks, never on the hot path).
    pub fn framebuffer_snapshot(&self) -> (u32, u32, Vec<u8>) {
        let d = self.lock_devices();
        (d.fb.width, d.fb.height, d.fb.pixels.clone())
    }

    /// The virtio-gpu scanout (slot 1) when one is active: (width,
    /// height, XRGB8888 pixels). `None` when no scanout is set up
    /// yet (the GUI falls back to the memory-mapped framebuffer).
    /// Taken between chunks, never on the hot path.
    pub fn gpu_scanout_snapshot(&self) -> Option<(u32, u32, Vec<u8>)> {
        self.with_devices(|d| {
            let gpu = d.virtio[1].gpu.as_ref()?;
            if gpu.has_scanout && !gpu.scanout_pixels.is_empty() {
                Some((
                    gpu.scanout_width,
                    gpu.scanout_height,
                    gpu.scanout_pixels.clone(),
                ))
            } else {
                None
            }
        })
    }

    // -- virtio / disk --------------------------------------------

    /// Write a whole byte slice into RAM (used by the ELF loader).
    /// Returns false if any part falls outside RAM. (Loader-only:
    /// it does not invalidate LR/SC reservations — no hart is
    /// running while a program loads.)
    pub fn write_ram(&self, addr: u64, data: &[u8]) -> bool {
        self.0.ram.write_slice(addr, data)
    }

    /// Zero a RAM range (BSS). Returns false if outside RAM.
    pub fn zero_ram(&self, addr: u64, len: u64) -> bool {
        self.0.ram.fill(addr, len, 0)
    }

    /// A plain snapshot of a RAM range (tests / debugging only).
    pub fn ram_snapshot(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        self.0.ram.snapshot(addr, len)
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&self, image: Vec<u8>) {
        let mut d = self.lock_devices();
        if let Some(blk) = &mut d.virtio[0].blk {
            blk.set_disk(image);
        }
    }

    /// Feed a virtio-input event to the guest (keyboard / touch).
    /// The event is queued and the input queue is drained
    /// immediately, so a keypress reaches the guest even when no
    /// further notify arrives (the guest already submitted its
    /// input buffers at driver init).
    pub fn push_input_event(&self, ev: InputEvent) {
        {
            let mut d = self.lock_devices();
            if let Some(input) = d.virtio[2].input.as_mut() {
                input.pending.push_back(ev);
            }
            self.process_virtio_locked(&mut d, 2);
        }
    }

    /// Deliver any pending virtio-input events (called when an
    /// event arrives, and on input-slot notify).
    pub fn pump_input(&self) {
        self.process_virtio(2);
    }

    /// Drain a virtio slot's queues after a queue_notify. The
    /// caller must hold the device lock.
    fn process_virtio_locked(&self, devices: &mut Devices, slot: usize) {
        if slot >= devices.virtio.len() {
            return;
        }
        let kind = devices.virtio[slot].kind;
        match kind {
            VirtioDeviceKind::Block => {
                let (ram, virtio) = (&self.0.ram, &mut devices.virtio[slot]);
                process_blk_queue(ram, virtio);
            }
            VirtioDeviceKind::Gpu => {
                let (ram, virtio) = (&self.0.ram, &mut devices.virtio[slot]);
                process_gpu_queue(ram, virtio);
            }
            VirtioDeviceKind::Input => {
                let (ram, virtio) = (&self.0.ram, &mut devices.virtio[slot]);
                process_input_queue(ram, virtio);
            }
            VirtioDeviceKind::Unused => {}
        }
        // A completed queue raises the slot's PLIC line (blk = irq 1,
        // gpu = 2, input = 3, per the DTB) while the device's
        // InterruptStatus is set — level-triggered, like QEMU's
        // virtio-mmio IRQ line. Without it the guest never runs its
        // virtio interrupt handler and a completion sits unnoticed
        // until the block layer times out (Linux 7.4's superblock
        // read EIO, round 8). The PLIC's enable bits gate delivery,
        // so a guest that never enabled the source (RustOS enables
        // only UART irq 10) sees nothing.
        if slot < 3 && devices.virtio[slot].interrupt_status != 0 {
            devices.plic.set_pending(slot as u32 + 1, true);
            self.bump_plic_generation();
        }
    }

    /// Drain a virtio slot's queues after a queue_notify.
    pub fn process_virtio(&self, slot: usize) {
        let mut d = self.lock_devices();
        self.process_virtio_locked(&mut d, slot);
    }
}

impl SharedBus {
    // -- MMIO -----------------------------------------------------

    /// 32-bit MMIO read on already-locked devices. Returns Some if
    /// the address is a 32-bit MMIO register (aligned), None to
    /// fall back to byte-wise access. (The CLINT is not here: its
    /// 64-bit registers are read byte-wise or via `read_u64_mmio`,
    /// as before.)
    fn read_u32_mmio_locked(devices: &mut Devices, addr: u64) -> Option<u32> {
        if !addr.is_multiple_of(4) {
            return None;
        }
        if (FB_BASE..=FB_REG_END).contains(&addr) {
            return Some(devices.fb.read_reg(addr - FB_BASE));
        }
        if (PLIC_BASE..=PLIC_END).contains(&addr) {
            return Some(devices.plic.read(addr - PLIC_BASE));
        }
        if let Some(slot) = SharedBus::virtio_slot_static(addr) {
            if slot < devices.virtio.len() {
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                return Some(devices.virtio[slot].read(off));
            }
        }
        None
    }

    fn virtio_slot_static(addr: u64) -> Option<usize> {
        if (VIRTIO_BASE..VIRTIO_BASE + 4 * VIRTIO_SLOT_SIZE).contains(&addr) {
            Some(((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize)
        } else {
            None
        }
    }

    /// 32-bit MMIO read. A claim-register read mutates PLIC state
    /// (it clears the pending bit), so it bumps the generation.
    fn read_u32_mmio(&self, addr: u64) -> Option<u32> {
        let mut d = self.lock_devices();
        let v = Self::read_u32_mmio_locked(&mut d, addr)?;
        if (PLIC_BASE..=PLIC_END).contains(&addr) && Plic::is_claim_offset(addr - PLIC_BASE) {
            self.bump_plic_generation();
        }
        Some(v)
    }

    /// 32-bit MMIO write on already-locked devices. Returns true
    /// if handled. A QueueNotify write drains the slot's queues.
    fn write_u32_mmio_locked(&self, devices: &mut Devices, addr: u64, value: u32) -> bool {
        if !addr.is_multiple_of(4) {
            return false;
        }
        if (FB_BASE..=FB_REG_END).contains(&addr) {
            devices.fb.write_reg(addr - FB_BASE, value);
            return true;
        }
        if (PLIC_BASE..=PLIC_END).contains(&addr) {
            devices.plic.write(addr - PLIC_BASE, value);
            self.bump_plic_generation();
            return true;
        }
        if let Some(slot) = Self::virtio_slot_static(addr) {
            if slot < devices.virtio.len() {
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                // QueueNotify is 0x050 (the old code watched 0x040,
                // which is QueuePFN in the legacy layout — a legacy
                // guest programming its queues would have spuriously
                // drained them, and a modern guest's notify never
                // fired at all).
                let is_notify = off == 0x050;
                devices.virtio[slot].write(off, value);
                if is_notify {
                    self.process_virtio_locked(devices, slot);
                }
                return true;
            }
        }
        false
    }

    /// 32-bit MMIO write. Returns true if handled.
    fn write_u32_mmio(&self, addr: u64, value: u32) -> bool {
        let mut d = self.lock_devices();
        self.write_u32_mmio_locked(&mut d, addr, value)
    }

    /// 64-bit MMIO read for the CLINT (mtime/mtimecmp are 64-bit).
    /// MSIP sits at 0x0000 + 4*hart, MTIMECMP at 0x4000 + 8*hart.
    fn read_u64_mmio(&self, addr: u64) -> Option<u64> {
        if !addr.is_multiple_of(8) {
            return None;
        }
        if (CLINT_BASE..=CLINT_END).contains(&addr) {
            return Some(self.0.clint.read64(addr - CLINT_BASE, self.mtime()));
        }
        None
    }

    fn write_u64_mmio(&self, addr: u64, value: u64) -> bool {
        if !addr.is_multiple_of(8) {
            return false;
        }
        if (CLINT_BASE..=CLINT_END).contains(&addr) {
            let _g = self.lock_clint_rmw();
            if let Some(new_mtime) = self.0.clint.write(addr - CLINT_BASE, value) {
                self.set_mtime(new_mtime);
            }
            return true;
        }
        false
    }

    fn read_byte(&self, addr: u64) -> Option<u8> {
        if self.in_ram(addr) {
            return self.0.ram.load_u8(addr);
        }
        match addr {
            UART_BASE..=UART_END => {
                let v;
                {
                    let mut d = self.lock_devices();
                    v = d.uart.read(addr - UART_BASE);
                    // RBR read drained the FIFO: drop the UART IRQ.
                    if addr - UART_BASE == UART_RBR_THR && d.uart.input.is_empty() {
                        d.plic.set_pending(10, false);
                        drop(d);
                        self.bump_plic_generation();
                        return Some(v);
                    }
                }
                Some(v)
            }
            CLINT_BASE..=CLINT_END => {
                Some((self.0.clint.read(addr - CLINT_BASE, self.mtime()) & 0xff) as u8)
            }
            PLIC_BASE..=PLIC_END => {
                // Byte reads return the low byte of the word at the
                // offset, as before (drivers use 32-bit accesses;
                // no guest reads PLIC registers by bytes).
                let off = addr - PLIC_BASE;
                let v = (self.lock_devices().plic.read(off) & 0xff) as u8;
                if Plic::is_claim_offset(off) {
                    self.bump_plic_generation();
                }
                Some(v)
            }
            FB_BASE..=FB_REG_END => {
                let reg = self.lock_devices().fb.read_reg((addr - FB_BASE) & !3);
                Some(((reg >> ((addr & 3) * 8)) & 0xff) as u8)
            }
            FB_PIXEL_BASE..=FB_PIXEL_END => {
                let off = (addr - FB_PIXEL_BASE) as usize;
                Some(self.lock_devices().fb.pixels.get(off).copied().unwrap_or(0))
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let slot = ((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize;
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                let mut d = self.lock_devices();
                if slot < d.virtio.len() {
                    let reg = d.virtio[slot].read(off & !3);
                    Some(((reg >> ((off & 3) * 8)) & 0xff) as u8)
                } else {
                    Some(0)
                }
            }
            _ => None,
        }
    }

    fn write_byte(&self, addr: u64, value: u8) -> bool {
        if self.in_ram(addr) {
            if self.0.ram.store_u8(addr, value) {
                self.invalidate_for_store(addr, 1);
                return true;
            }
            return false;
        }
        match addr {
            UART_BASE..=UART_END => {
                self.lock_devices().uart.write(addr - UART_BASE, value);
                true
            }
            CLINT_BASE..=CLINT_END => {
                let _g = self.lock_clint_rmw();
                let off = addr - CLINT_BASE;
                let cur = self.0.clint.read64(off & !7, self.mtime());
                let shift = (off & 7) * 8;
                let mask = !(0xffu64 << shift);
                if let Some(new_mtime) = self
                    .0
                    .clint
                    .write(off & !7, (cur & mask) | ((value as u64) << shift))
                {
                    self.set_mtime(new_mtime);
                }
                true
            }
            PLIC_BASE..=PLIC_END => {
                let off = addr - PLIC_BASE;
                let mut d = self.lock_devices();
                let cur = d.plic.read(off & !3) as u64;
                let shift = (off & 3) * 8;
                let mask = !(0xffu64 << shift);
                d.plic
                    .write(off & !3, ((cur & mask) | ((value as u64) << shift)) as u32);
                drop(d);
                self.bump_plic_generation();
                true
            }
            FB_BASE..=FB_REG_END => {
                let off = addr - FB_BASE;
                let mut d = self.lock_devices();
                let reg = d.fb.read_reg(off & !3);
                let shift = (off & 3) * 8;
                let mask = !(0xffu32 << shift);
                d.fb
                    .write_reg(off & !3, (reg & mask) | ((value as u32) << shift));
                true
            }
            FB_PIXEL_BASE..=FB_PIXEL_END => {
                let off = (addr - FB_PIXEL_BASE) as usize;
                let mut d = self.lock_devices();
                if off < d.fb.pixels.len() {
                    d.fb.pixels[off] = value;
                }
                true
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let slot = ((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize;
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                let mut d = self.lock_devices();
                if slot < d.virtio.len() {
                    let reg = d.virtio[slot].read(off & !3);
                    let shift = (off & 3) * 8;
                    let mask = !(0xffu32 << shift);
                    d.virtio[slot].write(off & !3, (reg & mask) | ((value as u32) << shift));
                }
                true
            }
            _ => false,
        }
    }

    fn read_bytes<const N: usize>(&self, addr: u64) -> Option<[u8; N]> {
        // Fast path: the whole access is inside RAM.
        if addr >= RAM_BASE {
            if let Some(end) = addr.checked_add(N as u64) {
                if end <= RAM_BASE + self.0.ram_size {
                    if let Some(v) = self.0.ram.read_slice(addr, N) {
                        let mut buf = [0u8; N];
                        buf.copy_from_slice(&v);
                        return Some(buf);
                    }
                }
            }
        }
        let mut buf = [0u8; N];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = self.read_byte(addr.wrapping_add(i as u64))?;
        }
        Some(buf)
    }

    fn write_bytes<const N: usize>(&self, addr: u64, bytes: [u8; N]) -> bool {
        // Fast path: the whole access is inside RAM — one bulk
        // write plus one invalidation for the covered range.
        if addr >= RAM_BASE {
            if let Some(end) = addr.checked_add(N as u64) {
                if end <= RAM_BASE + self.0.ram_size {
                    if self.0.ram.write_slice(addr, &bytes) {
                        self.invalidate_for_store(addr, N as u64);
                        return true;
                    }
                }
            }
        }
        for (i, b) in bytes.iter().enumerate() {
            if !self.write_byte(addr.wrapping_add(i as u64), *b) {
                return false;
            }
        }
        true
    }
}

impl MemoryBus for SharedBus {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        self.read_byte(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        if self.in_ram(addr) {
            if let Some(v) = self.0.ram.read_u16(addr) {
                return Ok(v);
            }
        }
        let b = self
            .read_bytes::<2>(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        // MMIO registers are 32-bit: read them as a unit, not byte-wise.
        if self.in_ram(addr) {
            if let Some(v) = self.0.ram.read_u32(addr) {
                return Ok(v);
            }
        }
        if let Some(v) = self.read_u32_mmio(addr) {
            return Ok(v);
        }
        let b = self
            .read_bytes::<4>(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        if self.in_ram(addr) {
            if let Some(v) = self.0.ram.read_u64(addr) {
                return Ok(v);
            }
        }
        if let Some(v) = self.read_u64_mmio(addr) {
            return Ok(v);
        }
        let b = self
            .read_bytes::<8>(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
        Ok(u64::from_le_bytes(b))
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        if self.write_byte(addr, value) {
            Ok(())
        } else {
            Err(Trap::new(TrapKind::StoreAccessFault, addr))
        }
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        if self.write_bytes::<2>(addr, value.to_le_bytes()) {
            Ok(())
        } else {
            Err(Trap::new(TrapKind::StoreAccessFault, addr))
        }
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        if self.write_u32_mmio(addr, value) {
            return Ok(());
        }
        if self.write_bytes::<4>(addr, value.to_le_bytes()) {
            Ok(())
        } else {
            Err(Trap::new(TrapKind::StoreAccessFault, addr))
        }
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        if self.write_u64_mmio(addr, value) {
            return Ok(());
        }
        if self.write_bytes::<8>(addr, value.to_le_bytes()) {
            Ok(())
        } else {
            Err(Trap::new(TrapKind::StoreAccessFault, addr))
        }
    }

    /// A fetch is not a load: an unmapped fetch faults as an
    /// instruction access fault, not a load fault.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.read_u16(addr).map_err(|t| match t.kind {
            TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
            _ => t,
        })
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.read_u32(addr).map_err(|t| match t.kind {
            TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
            _ => t,
        })
    }

    fn register_reservation(&mut self, hart: usize, addr: u64) {
        SharedBus::register_reservation(self, hart, addr);
    }

    fn clear_reservation(&mut self, hart: usize) {
        SharedBus::clear_reservation(self, hart);
    }

    fn reservation_valid(&mut self, hart: usize, addr: u64) -> bool {
        SharedBus::reservation_valid(self, hart, addr)
    }

    /// Atomic read-modify-write. On RAM the whole operation runs
    /// under the atomics lock (read + compute + write +
    /// invalidation, one critical section). On MMIO it goes through
    /// the ordinary device register path — serialized per access
    /// by the device mutex, but not interlocked across harts (no
    /// guest AMOs a device register in practice).
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        if self.in_ram(addr) {
            let _g = self.lock_atomics();
            let (old, new_val) = if size == 4 {
                let old32 = self
                    .0
                    .ram
                    .read_u32(addr)
                    .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
                (rv_core::decode::sext32(old32), amo_apply32(op, old32, operand as u32) as u64)
            } else {
                let old = self
                    .0
                    .ram
                    .read_u64(addr)
                    .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
                (old, amo_apply64(op, old, operand))
            };
            let ok = if size == 4 {
                self.0.ram.write_u32(addr, new_val as u32)
            } else {
                self.0.ram.write_u64(addr, new_val)
            };
            if !ok {
                return Err(Trap::new(TrapKind::StoreAccessFault, addr));
            }
            self.invalidate_range_locked(addr, size);
            return Ok(old);
        }
        // MMIO: fall back to the ordinary register path.
        let (old, new_val) = if size == 4 {
            let old32 = self.read_u32(addr)?;
            (rv_core::decode::sext32(old32), amo_apply32(op, old32, operand as u32) as u64)
        } else {
            let old = self.read_u64(addr)?;
            (old, amo_apply64(op, old, operand))
        };
        if size == 4 {
            self.write_u32(addr, new_val as u32)?;
        } else {
            self.write_u64(addr, new_val)?;
        }
        Ok(old)
    }

    /// Load-reserved: the read and the registration are one
    /// critical section under the atomics lock on RAM, so a
    /// concurrent store cannot land between them.
    fn lr(&mut self, hart: usize, addr: u64, size: u64) -> Result<u64, Trap> {
        if self.in_ram(addr) {
            let _g = self.lock_atomics();
            let value = if size == 4 {
                let v = self
                    .0
                    .ram
                    .read_u32(addr)
                    .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
                rv_core::decode::sext32(v)
            } else {
                self.0
                    .ram
                    .read_u64(addr)
                    .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?
            };
            SharedBus::register_reservation(self, hart, addr);
            return Ok(value);
        }
        let value = if size == 4 {
            rv_core::decode::sext32(self.read_u32(addr)?)
        } else {
            self.read_u64(addr)?
        };
        SharedBus::register_reservation(self, hart, addr);
        Ok(value)
    }

    /// Store-conditional: the validity check and the write are one
    /// critical section under the atomics lock. The reservation is
    /// cleared either way (success or failure), as the spec
    /// requires.
    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        let _g = self.lock_atomics();
        if !SharedBus::reservation_valid(self, hart, addr) {
            SharedBus::clear_reservation(self, hart);
            return Ok(false);
        }
        SharedBus::clear_reservation(self, hart);
        let ok = if self.in_ram(addr) {
            if size == 4 {
                self.0.ram.write_u32(addr, value as u32)
            } else {
                self.0.ram.write_u64(addr, value)
            }
        } else if size == 4 {
            // Same order as the trait write_u32 (MMIO register
            // first, then the byte-wise fallback), via the
            // inherent &self helpers.
            self.write_u32_mmio(addr, value as u32)
                || self.write_bytes::<4>(addr, (value as u32).to_le_bytes())
        } else {
            self.write_u64_mmio(addr, value)
                || self.write_bytes::<8>(addr, value.to_le_bytes())
        };
        if !ok {
            return Err(Trap::new(TrapKind::StoreAccessFault, addr));
        }
        // The SC's own write invalidates every OTHER hart's
        // reservation on this address (this hart's is already gone).
        self.invalidate_range_locked(addr, size);
        Ok(true)
    }

    /// The shared wall clock (CLINT mtime) — `time` reads this, so
    /// `time` == `mtime` exactly on every hart.
    fn shared_time(&self) -> Option<u64> {
        Some(self.mtime())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FB_PIXEL_BASE, PLIC_BASE, RAM_BASE, UART_BASE, VIRTIO_BASE};

    fn bus() -> SharedBus {
        SharedBus::new(128 * 1024 * 1024)
    }

    #[test]
    fn ram_read_write_round_trip() {
        let mut b = bus();
        assert_eq!(
            b.write_u64(RAM_BASE + 0x1000, 0x1122_3344_5566_7788),
            Ok(())
        );
        assert_eq!(b.read_u64(RAM_BASE + 0x1000), Ok(0x1122_3344_5566_7788));
        // Byte-wise access into the same cell.
        assert_eq!(b.read_u8(RAM_BASE + 0x1000), Ok(0x88));
        assert_eq!(b.write_u8(RAM_BASE + 0x1007, 0x99), Ok(()));
        assert_eq!(b.read_u64(RAM_BASE + 0x1000), Ok(0x9922_3344_5566_7788));
        // RAM is flat to the top of the region.
        let top = RAM_BASE + 128 * 1024 * 1024 - 1;
        assert_eq!(b.write_u8(top, 0x5a), Ok(()));
        assert_eq!(b.read_u8(top), Ok(0x5a));
    }

    #[test]
    fn uart_routed_and_irq_drops_when_drained() {
        let mut b = bus();
        assert_eq!(b.write_u8(UART_BASE, b'Z'), Ok(()));
        assert_eq!(b.uart_output(), b"Z");
        // LSR reports THRE; DR appears when input waits.
        assert_eq!(b.read_u8(UART_BASE + 5), Ok(0x60));
        b.push_input(b'k');
        assert_eq!(b.read_u8(UART_BASE + 5), Ok(0x61));
        assert!(b.plic_pending_bits() & (1 << 10) != 0);
        assert_eq!(b.read_u8(UART_BASE), Ok(b'k'));
        // FIFO drained: the UART IRQ drops.
        assert_eq!(b.plic_pending_bits() & (1 << 10), 0);
    }

    #[test]
    fn clint_64bit_and_byte_access() {
        let mut b = bus();
        assert_eq!(b.write_u64(CLINT_BASE + 0x4000, 1234), Ok(()));
        assert_eq!(b.read_u64(CLINT_BASE + 0x4000), Ok(1234));
        assert_eq!(b.read_u32(CLINT_BASE + 0x4000), Ok(1234));
        assert_eq!(b.read_u8(CLINT_BASE + 0x4001), Ok(0x04));
        // Byte write RMWs the 64-bit register.
        assert_eq!(b.write_u8(CLINT_BASE + 0x4000, 0x00), Ok(()));
        assert_eq!(b.read_u64(CLINT_BASE + 0x4000), Ok(1024));
    }

    #[test]
    fn plic_claim_through_the_bus() {
        let mut b = bus();
        // Priority 1 for IRQ 10, enable it in the S context
        // (0x2080 = 0x2000 + 0x80*1, the real PLIC layout).
        assert_eq!(b.write_u32(PLIC_BASE + 10 * 4, 1), Ok(()));
        assert_eq!(b.write_u32(PLIC_BASE + 0x2080, 1 << 10), Ok(()));
        b.push_input(b'x');
        assert_eq!(b.read_u32(PLIC_BASE + 0x201004), Ok(10));
        // Claimed: pending cleared, next claim is 0.
        assert_eq!(b.read_u32(PLIC_BASE + 0x201004), Ok(0));
    }

    #[test]
    fn framebuffer_regs_and_pixels_routed() {
        let mut b = bus();
        assert_eq!(b.write_u32(FB_BASE, 800), Ok(()));
        assert_eq!(b.read_u32(FB_BASE), Ok(800));
        assert_eq!(b.write_u32(FB_PIXEL_BASE, 0x1122_3344), Ok(()));
        assert_eq!(b.read_u32(FB_PIXEL_BASE), Ok(0x1122_3344));
        assert_eq!(b.fb_pixel(0, 0), 0x1122_3344);
    }

    #[test]
    fn virtio_magic_visible_through_the_bus() {
        let mut b = bus();
        assert_eq!(b.read_u32(VIRTIO_BASE), Ok(0x7472_6976));
        assert_eq!(b.read_u32(VIRTIO_BASE + 0x1000 + 0x008), Ok(16)); // gpu id
        assert_eq!(b.read_u32(VIRTIO_BASE + 0x2000 + 0x008), Ok(18)); // input id
        assert_eq!(b.read_u32(VIRTIO_BASE + 0x3000 + 0x008), Ok(0)); // unused
    }

    #[test]
    fn virtio_notify_at_0x050_drains_a_legacy_blk_queue() {
        // End-to-end through the bus's MMIO path: program queue 0
        // the legacy way (QueuePFN), publish a READ, notify at
        // 0x050, and the queue drains synchronously.
        let mut b = bus();
        b.load_disk(vec![0x5a; 512 * 4]);
        let w = |b: &mut SharedBus, off: u64, v: u32| {
            assert_eq!(b.write_u32(VIRTIO_BASE + off, v), Ok(()));
        };
        w(&mut b, 0x030, 0); // QueueSel
        w(&mut b, 0x038, 16); // QueueNum
        w(&mut b, 0x03c, 4096); // QueueAlign
        w(&mut b, 0x028, 4096); // GuestPageSize
        w(&mut b, 0x040, ((RAM_BASE + 0x4000) >> 12) as u32); // QueuePFN
                                                              // Request: header (desc 0) + data (desc 1, writable) +
                                                              // status (desc 2, writable), READ sector 1. Buffers at
                                                              // 0x8000+ so they cannot overlap the queue block at 0x4000.
        let hdr = RAM_BASE + 0x8000;
        let data = hdr + 0x100;
        let status = hdr + 0x300;
        let mut req = [0u8; 16];
        req[8..16].copy_from_slice(&1u64.to_le_bytes()); // sector 1
        assert!(b.write_ram(hdr, &req));
        let desc = |addr: u64, len: u32, flags: u16, next: u16| -> [u8; 16] {
            let mut d = [0u8; 16];
            d[0..8].copy_from_slice(&addr.to_le_bytes());
            d[8..12].copy_from_slice(&len.to_le_bytes());
            d[12..14].copy_from_slice(&flags.to_le_bytes());
            d[14..16].copy_from_slice(&next.to_le_bytes());
            d
        };
        assert!(b.write_ram(RAM_BASE + 0x4000, &desc(hdr, 16, 1, 1)));
        assert!(b.write_ram(RAM_BASE + 0x4010, &desc(data, 512, 3, 2)));
        assert!(b.write_ram(RAM_BASE + 0x4020, &desc(status, 1, 2, 0)));
        // avail ring at 0x4100: flags 0, idx 1, ring[0] = 0.
        assert_eq!(b.write_u16(RAM_BASE + 0x4102, 1), Ok(()));
        assert_eq!(b.write_u16(RAM_BASE + 0x4104, 0), Ok(()));
        // Notify: queue 0 has a new available entry.
        w(&mut b, 0x050, 0);
        // The request completed: status 0, data filled, used idx 1.
        assert_eq!(b.read_u8(status), Ok(0));
        assert_eq!(b.read_u8(data), Ok(0x5a));
        assert_eq!(b.read_u16(RAM_BASE + 0x5002), Ok(1));
    }

    #[test]
    fn unmapped_access_faults_with_the_right_kind() {
        let mut b = bus();
        // Between the CLINT and the PLIC: nothing lives there.
        let hole = 0x0400_0000;
        assert_eq!(
            b.read_u32(hole),
            Err(Trap::new(TrapKind::LoadAccessFault, hole))
        );
        assert_eq!(
            b.write_u32(hole, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, hole))
        );
        assert_eq!(
            b.fetch_u16(hole),
            Err(Trap::new(TrapKind::InstructionAccessFault, hole))
        );
        assert_eq!(
            b.fetch_u32(hole),
            Err(Trap::new(TrapKind::InstructionAccessFault, hole))
        );
        // Past the top of RAM.
        let past = RAM_BASE + 128 * 1024 * 1024;
        assert_eq!(
            b.read_u8(past),
            Err(Trap::new(TrapKind::LoadAccessFault, past))
        );
    }

    #[test]
    fn write_ram_and_zero_ram_bounds() {
        let b = bus();
        assert!(b.write_ram(RAM_BASE + 0x100, b"hello"));
        assert_eq!(b.ram_snapshot(RAM_BASE + 0x100, 5).as_deref(), Some(b"hello".as_slice()));
        assert!(b.zero_ram(RAM_BASE + 0x100, 5));
        assert!(b
            .ram_snapshot(RAM_BASE + 0x100, 5)
            .map(|v| v.iter().all(|&x| x == 0))
            .unwrap_or(false));
        assert!(!b.write_ram(RAM_BASE + 128 * 1024 * 1024 - 2, b"toolong"));
        assert!(!b.zero_ram(RAM_BASE - 1, 4));
    }

    #[test]
    fn cross_hart_store_invalidates_lr_reservations() {
        // LR/SC across harts: a store by ANY hart to the reserved
        // address clears every hart's reservation for it (the
        // RISC-V rule — a reservation is lost when another hart
        // writes the address). A store elsewhere leaves them alone.
        let mut b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 4);
        let addr = RAM_BASE + 0x1000;
        b.register_reservation(0, addr);
        b.register_reservation(2, addr);
        assert!(b.reservation_valid(0, addr));
        assert!(b.reservation_valid(2, addr));
        // A store elsewhere: both reservations survive.
        b.write_u8(RAM_BASE + 0x2000, 1).unwrap();
        assert!(b.reservation_valid(0, addr));
        assert!(b.reservation_valid(2, addr));
        // A store to the reserved address: both are gone.
        b.write_u8(addr, 1).unwrap();
        assert!(!b.reservation_valid(0, addr));
        assert!(!b.reservation_valid(2, addr));
        // A 32-bit store clears a reservation on any byte it covers.
        b.register_reservation(0, addr + 4);
        b.write_u32(addr + 4, 0xdeadbeef).unwrap();
        assert!(!b.reservation_valid(0, addr + 4));
        // Clearing one hart's reservation leaves the other's.
        b.register_reservation(0, addr);
        b.register_reservation(1, addr);
        b.clear_reservation(0);
        assert!(!b.reservation_valid(0, addr));
        assert!(b.reservation_valid(1, addr));
    }

    #[test]
    fn mtime_is_derived_from_retired_steps() {
        // The clock is the busiest hart's step count: no tick call,
        // no stored counter.
        let b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 4);
        assert_eq!(b.mtime(), 0);
        assert_eq!(b.shared_time(), Some(0));
        b.note_step(2);
        b.note_step(2);
        b.note_step(0);
        assert_eq!(b.mtime(), 2);
        assert_eq!(b.shared_time(), Some(2));
        // A guest write to mtime re-bases the clock.
        b.set_mtime(1_000_000);
        assert_eq!(b.mtime(), 1_000_000);
        b.note_step(1);
        assert_eq!(b.mtime(), 1_000_000);
        b.note_step(2);
        assert_eq!(b.mtime(), 1_000_001);
        // The all-waiting advance moves the clock with no steps.
        b.advance_time(10_000);
        assert_eq!(b.mtime(), 1_010_001);
    }

    #[test]
    fn hsm_start_queues_and_takes_a_request() {
        let b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 4);
        assert_eq!(b.hart_state(0), HartState::Started);
        assert_eq!(b.hart_state(1), HartState::Stopped);
        assert!(!b.has_pending_start(1));
        assert!(b.queue_hart_start(1, 0x8020_0000, 0x8700_0000));
        assert_eq!(b.hart_state(1), HartState::Started);
        assert!(b.has_pending_start(1));
        // Starting it again fails.
        assert!(!b.queue_hart_start(1, 0x8020_0000, 0));
        assert_eq!(b.take_hart_start_req(1), Some((0x8020_0000, 0x8700_0000)));
        assert!(!b.has_pending_start(1));
        assert_eq!(b.take_hart_start_req(1), None);
        // Out-of-range hart: no state, no request.
        assert!(!b.queue_hart_start(9, 0x8020_0000, 0));
        assert_eq!(b.hart_state(9), HartState::Stopped);
    }

    #[test]
    fn concurrent_amo_add_is_exact() {
        // Four threads AMOADD the same cell 1000 times each. If the
        // AMO were a plain read + compute + write, increments would
        // be lost; the total must be exactly 4000.
        let mut b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 4);
        let addr = RAM_BASE + 0x1000;
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut bus = b.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..1000 {
                    bus.amo(addr, 8, AmoOp::Add, 1).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(b.read_u64(addr).unwrap(), 4000);
    }

    #[test]
    fn concurrent_lr_sc_makes_progress_and_is_exact() {
        // Four threads increment one cell with the LR/SC retry loop
        // a guest spinlock uses (LR, add 1, SC until it succeeds).
        // Every increment must land exactly once: final value 400.
        // A spurious SC success would corrupt the count; a lost
        // invalidation would too.
        let mut b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 4);
        let addr = RAM_BASE + 0x1000;
        let mut handles = Vec::new();
        for hart in 0..4 {
            let mut bus = b.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    loop {
                        let v = bus.lr(hart, addr, 8).unwrap();
                        if bus.sc(hart, addr, 8, v + 1).unwrap() {
                            break;
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(b.read_u64(addr).unwrap(), 400);
    }

    #[test]
    fn concurrent_plain_stores_do_not_lose_reservations_silently() {
        // While one thread hammers plain stores to a cell, another
        // thread's LR/SC loop on the SAME cell must still make
        // progress and its increments must land exactly once. The
        // plain stores may force SC retries, but they must never
        // let an SC succeed over an intervening store.
        let b = SharedBus::with_harts(crate::RAM_SIZE_DEFAULT, 2);
        let addr = RAM_BASE + 0x1000;
        let mut writer = b.clone();
        let hammer = std::thread::spawn(move || {
            for i in 0..2000u64 {
                writer.write_u64(addr, i).unwrap();
            }
        });
        let mut locker = b.clone();
        let increments = std::thread::spawn(move || {
            let mut done = 0;
            for _ in 0..50 {
                loop {
                    let v = locker.lr(1, addr, 8).unwrap();
                    if locker.sc(1, addr, 8, v + 1).unwrap() {
                        done += 1;
                        break;
                    }
                }
            }
            done
        });
        hammer.join().unwrap();
        assert_eq!(increments.join().unwrap(), 50);
    }
}
