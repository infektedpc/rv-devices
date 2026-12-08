//! Core Local Interruptor (CLINT). One per machine, per-hart
//! MSIP/MTIMECMP, shared MTIME.
//!
//! Ported from the proven core's `memory.rs` (`Clint`): MSIP at
//! 0x0000 + 4*hart, MTIMECMP at 0x4000 + 8*hart, MTIME at 0xBFF8.
//!
//! Threading: the CLINT is all atomics — no lock. `mtime` itself is
//! NOT a stored counter any more: it is derived by the bus from the
//! retired-step counters (see `SharedBus::mtime`), so `time` ==
//! `mtime` holds exactly on every hart without a tick. The bus
//! passes the current `mtime` into the reads and the pending check
//! (`timer_pending`); `mtimecmp` is one `AtomicU64` per hart and
//! `msip` is a single `AtomicU32` bitmask. A write to the `mtime`
//! register returns the value the bus must re-base its clock to
//! (see `Clint::write`).
//!
//! That `time` == `mtime` identity is load-bearing: the guest reads
//! a deadline from `time` and arms it via SBI TIME `set_timer`,
//! which writes `mtimecmp`; if `mtime` ran slower than `time`, every
//! re-arm would push the next tick further out and the timer rate
//! would collapse geometrically until the scheduler never ran.
//! `timer_pending(hart, mtime)` is true while `mtime >=
//! mtimecmp[hart]`; the runner pumps that into each hart's MTIP bit
//! each step. With several harts the runner used to tick the CLINT
//! once per round (one step per hart), so each hart saw one mtime
//! tick per instruction it executed; the derived clock keeps that
//! rate (mtime advances at the busiest hart's step rate) while a
//! hart asleep in WFI no longer needs its cycle count resynced —
//! `time` reads the shared clock directly.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub struct Clint {
    /// MSIP per hart (bit 0 only — a hart's software interrupt).
    msip: AtomicU32,
    /// MTIMECMP per hart (default u64::MAX: never pending).
    mtimecmp: Vec<AtomicU64>,
}

impl Clint {
    pub fn new() -> Self {
        Self::with_harts(1)
    }

    pub fn with_harts(harts: usize) -> Self {
        let harts = harts.max(1);
        Self {
            msip: AtomicU32::new(0),
            mtimecmp: (0..harts).map(|_| AtomicU64::new(u64::MAX)).collect(),
        }
    }

    pub fn hart_count(&self) -> usize {
        self.mtimecmp.len()
    }

    /// MSIP bit for `hart` (0 outside the hart range).
    pub fn msip(&self, hart: usize) -> u32 {
        if hart < self.mtimecmp.len() {
            (self.msip.load(Ordering::Relaxed) >> hart) & 1
        } else {
            0
        }
    }

    pub fn set_msip(&self, hart: usize, pending: bool) {
        if hart < self.mtimecmp.len() {
            if pending {
                self.msip.fetch_or(1 << hart, Ordering::Relaxed);
            } else {
                self.msip.fetch_and(!(1 << hart), Ordering::Relaxed);
            }
        }
    }

    /// MTIMECMP for `hart` (u64::MAX outside the hart range).
    pub fn mtimecmp(&self, hart: usize) -> u64 {
        self.mtimecmp
            .get(hart)
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(u64::MAX)
    }

    pub fn set_mtimecmp(&self, hart: usize, value: u64) {
        if let Some(c) = self.mtimecmp.get(hart) {
            c.store(value, Ordering::Relaxed);
        }
    }

    /// Clear every hart's MSIP bit (test helper).
    pub fn clear_all_msip(&self) {
        self.msip.store(0, Ordering::Relaxed);
    }

    pub fn timer_pending(&self, hart: usize, mtime: u64) -> bool {
        mtime >= self.mtimecmp(hart)
    }

    /// Byte-wise read at `offset`: the byte of the register that
    /// lives there (MSIP registers are 4 bytes apart, MTIMECMP 8,
    /// MTIME 8), so 8/16/32/64-bit loads all work. `mtime` is the
    /// bus's current derived time.
    pub fn read(&self, offset: u64, mtime: u64) -> u64 {
        let n = self.hart_count() as u64;
        if offset < 4 * n {
            let reg = (offset / 4) as usize;
            let byte = (offset % 4) * 8;
            ((self.msip(reg) as u64) >> byte) & 0xff
        } else if (0x4000..0x4000 + 8 * n).contains(&offset) {
            let reg = ((offset - 0x4000) / 8) as usize;
            let byte = ((offset - 0x4000) % 8) * 8;
            (self.mtimecmp(reg) >> byte) & 0xff
        } else if (0xbff8..0xc000).contains(&offset) {
            let byte = (offset - 0xbff8) * 8;
            (mtime >> byte) & 0xff
        } else {
            0
        }
    }

    /// Full 64-bit value of the 8 bytes starting at the aligned
    /// `offset` (for RMW writes).
    pub fn read64(&self, offset: u64, mtime: u64) -> u64 {
        let mut v = 0u64;
        for i in 0..8 {
            v |= self.read(offset + i, mtime) << (i * 8);
        }
        v
    }

    /// Write the 8 bytes starting at the aligned `offset` (the bus
    /// RMWs through [`Clint::read64`] for sub-64-bit writes, and
    /// 64-bit writes arrive whole). Returns the value the bus must
    /// set its clock to when the write targets the `mtime` register
    /// (`Some(new_mtime)`); `None` otherwise (mtimecmp/msip writes
    /// apply immediately). An 8-byte window can cover two MSIP
    /// registers (4 bytes apart) — both are applied.
    pub fn write(&self, offset: u64, value: u64) -> Option<u64> {
        let n = self.hart_count() as u64;
        if offset < 4 * n {
            for i in 0..2 {
                let reg = (offset / 4) as usize + i;
                if (reg as u64) < n {
                    let word = (value >> (i * 32)) as u32;
                    self.set_msip(reg, word & 1 != 0);
                }
            }
            None
        } else if (0x4000..0x4000 + 8 * n).contains(&offset) {
            let reg = ((offset - 0x4000) / 8) as usize;
            if let Some(m) = self.mtimecmp.get(reg) {
                m.store(value, Ordering::Relaxed);
            }
            None
        } else if (0xbff8..0xc000).contains(&offset) {
            // A byte/half/word write to mtime arrives here as a full
            // 64-bit RMW value (the bus merged it against the
            // current derived time), so the written value IS the new
            // mtime. The bus re-bases its clock to it.
            Some(value)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtimecmp_drives_timer_pending() {
        // `time` == `mtime`: the pending check takes the bus's
        // derived mtime, so a deadline armed from `time` fires on
        // schedule instead of late.
        let c = Clint::new();
        // Default mtimecmp is u64::MAX: never pending.
        assert!(!c.timer_pending(0, 0));
        assert!(!c.timer_pending(0, u64::MAX - 1));
        c.set_mtimecmp(0, 3);
        assert!(!c.timer_pending(0, 2));
        assert!(c.timer_pending(0, 3));
        assert!(c.timer_pending(0, 100));
        // Moving mtimecmp into the future clears it.
        c.set_mtimecmp(0, 100);
        assert!(!c.timer_pending(0, 3));
    }

    #[test]
    fn msip_round_trip_and_byte_access() {
        let c = Clint::new();
        c.write(0x0000, 1);
        assert_eq!(c.msip(0), 1);
        // Only bit 0 survives.
        c.write(0x0000, 0xff);
        assert_eq!(c.msip(0), 1);
        // Byte-wise read of mtimecmp: low byte first.
        c.write(0x4000, 0x1122_3344_5566_7788);
        assert_eq!(c.read(0x4000, 0), 0x88);
        assert_eq!(c.read(0x4001, 0), 0x77);
        assert_eq!(c.read(0x4007, 0), 0x11);
        assert_eq!(c.read64(0x4000, 0), 0x1122_3344_5566_7788);
        // An mtime write reports the new time for the bus to apply.
        assert_eq!(c.write(0xbff8, 42), Some(42));
        assert_eq!(c.read(0xbff8, 42), 42);
        assert_eq!(c.read64(0xbff8, 42), 42);
    }

    #[test]
    fn per_hart_msip_and_mtimecmp_are_independent() {
        let c = Clint::with_harts(4);
        assert_eq!(c.hart_count(), 4);
        // Hart 2's timer fires; the others do not.
        c.set_mtimecmp(2, 10);
        assert!(!c.timer_pending(0, 10));
        assert!(!c.timer_pending(1, 10));
        assert!(c.timer_pending(2, 10));
        assert!(!c.timer_pending(3, 10));
        // Hart 1's MSIP does not touch hart 3.
        c.set_msip(1, true);
        assert_eq!(c.msip(1), 1);
        assert_eq!(c.msip(3), 0);
        // MMIO layout: msip[1] at 0x4, mtimecmp[3] at 0x4018.
        c.write(0x0004, 1);
        assert_eq!(c.msip(1), 1);
        c.write(0x4018, 0x1122_3344_5566_7788);
        assert_eq!(c.mtimecmp(3), 0x1122_3344_5566_7788);
        assert_eq!(c.read64(0x4018, 0), 0x1122_3344_5566_7788);
        // Byte-wise read of hart 1's msip.
        assert_eq!(c.read(0x0004, 0), 1);
        assert_eq!(c.read(0x0005, 0), 0);
        // Out-of-range harts read as absent, writes are dropped.
        assert_eq!(c.msip(9), 0);
        assert_eq!(c.mtimecmp(9), u64::MAX);
        assert!(!c.timer_pending(9, 10));
        c.set_msip(9, true);
        c.set_mtimecmp(9, 0);
        assert_eq!(c.msip(9), 0);
    }
}
