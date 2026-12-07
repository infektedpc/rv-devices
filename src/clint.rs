//! Core Local Interruptor (CLINT). One per machine, per-hart
//! MSIP/MTIMECMP, shared MTIME.
//!
//! Ported from the proven core's `memory.rs` (`Clint`): MSIP at
//! 0x0000 + 4*hart, MTIMECMP at 0x4000 + 8*hart, MTIME at 0xBFF8.
//! `mtime` advances one tick per core cycle — 1:1 with the CPU's
//! cycle count, so the `time` CSR (which the CPU reports as its
//! cycle count) and `mtime` are the same counter. That identity is
//! load-bearing: the guest reads a deadline from `time` and arms
//! it via SBI TIME `set_timer`, which writes `mtimecmp`; if
//! `mtime` ran slower than `time` (the proven core's 1 tick per 10
//! cycles), every re-arm would push the next tick 10x further out
//! and the timer rate would collapse geometrically until the
//! scheduler never ran. `timer_pending(hart)` is true while `mtime
//! >= mtimecmp[hart]`; the system bus pumps that into each hart's
//! MTIP bit each step. With several harts the runner ticks the
//! CLINT once per round (one step per hart), so each hart still
//! sees one mtime tick per instruction it executes; a hart asleep
//! in WFI has its cycle count resynced to `mtime` by the runner,
//! so `time` == `mtime` holds on every hart.

#[derive(Default)]
pub struct Clint {
    /// MSIP per hart (bit 0 only — a hart's software interrupt).
    pub msip: Vec<u32>,
    /// MTIMECMP per hart (default u64::MAX: never pending).
    pub mtimecmp: Vec<u64>,
    /// mtime ticks (not cycles). Shared by all harts.
    pub mtime: u64,
}

impl Clint {
    pub fn new() -> Self {
        Self::with_harts(1)
    }

    pub fn with_harts(harts: usize) -> Self {
        let harts = harts.max(1);
        Self {
            msip: vec![0; harts],
            mtimecmp: vec![u64::MAX; harts],
            mtime: 0,
        }
    }

    pub fn hart_count(&self) -> usize {
        self.msip.len()
    }

    /// MSIP bit for `hart` (0 outside the hart range).
    pub fn msip(&self, hart: usize) -> u32 {
        self.msip.get(hart).copied().unwrap_or(0)
    }

    pub fn set_msip(&mut self, hart: usize, pending: bool) {
        if let Some(m) = self.msip.get_mut(hart) {
            *m = pending as u32;
        }
    }

    /// MTIMECMP for `hart` (u64::MAX outside the hart range).
    pub fn mtimecmp(&self, hart: usize) -> u64 {
        self.mtimecmp.get(hart).copied().unwrap_or(u64::MAX)
    }

    pub fn set_mtimecmp(&mut self, hart: usize, value: u64) {
        if let Some(m) = self.mtimecmp.get_mut(hart) {
            *m = value;
        }
    }

    /// Advance the timer by `cycles` core cycles: one mtime tick
    /// per cycle (see the module docs — `time` == `mtime`).
    pub fn tick(&mut self, cycles: u64) {
        self.mtime = self.mtime.wrapping_add(cycles);
    }

    /// Clear every hart's MSIP bit (test helper).
    pub fn clear_all_msip(&mut self) {
        self.msip.fill(0);
    }

    pub fn timer_pending(&self, hart: usize) -> bool {
        self.mtime >= self.mtimecmp(hart)
    }

    /// Byte-wise read at `offset`: the byte of the register that
    /// lives there (MSIP registers are 4 bytes apart, MTIMECMP 8,
    /// MTIME 8), so 8/16/32/64-bit loads all work.
    pub fn read(&self, offset: u64) -> u64 {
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
            (self.mtime >> byte) & 0xff
        } else {
            0
        }
    }

    /// Full 64-bit value of the 8 bytes starting at the aligned
    /// `offset` (for RMW writes).
    pub fn read64(&self, offset: u64) -> u64 {
        let mut v = 0u64;
        for i in 0..8 {
            v |= self.read(offset + i) << (i * 8);
        }
        v
    }

    /// Write the 8 bytes starting at the aligned `offset` (the bus
    /// RMWs through [`Clint::read64`] for sub-64-bit writes).
    pub fn write(&mut self, offset: u64, value: u64) {
        for i in 0..8 {
            self.write_byte(offset + i, (value >> (i * 8)) as u8);
        }
    }

    /// Write one byte at `offset`. MSIP is a 32-bit register whose
    /// only live bit is bit 0, so only its byte 0 takes a value.
    fn write_byte(&mut self, offset: u64, value: u8) {
        let n = self.hart_count() as u64;
        if offset < 4 * n {
            if offset.is_multiple_of(4) {
                if let Some(m) = self.msip.get_mut((offset / 4) as usize) {
                    *m = (value & 1) as u32;
                }
            }
        } else if (0x4000..0x4000 + 8 * n).contains(&offset) {
            let reg = ((offset - 0x4000) / 8) as usize;
            let byte = ((offset - 0x4000) % 8) * 8;
            if let Some(m) = self.mtimecmp.get_mut(reg) {
                let mask = !(0xffu64 << byte);
                *m = (*m & mask) | ((value as u64) << byte);
            }
        } else if (0xbff8..0xc000).contains(&offset) {
            let byte = (offset - 0xbff8) * 8;
            let mask = !(0xffu64 << byte);
            self.mtime = (self.mtime & mask) | ((value as u64) << byte);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtime_advances_one_tick_per_cycle() {
        // `time` == `mtime` (module docs): one tick per cycle, so a
        // deadline read from `time` and armed via `mtimecmp` fires
        // on schedule instead of 10x late.
        let mut c = Clint::new();
        assert_eq!(c.mtime, 0);
        c.tick(9);
        assert_eq!(c.mtime, 9);
        c.tick(1);
        assert_eq!(c.mtime, 10);
        c.tick(25);
        assert_eq!(c.mtime, 35);
    }

    #[test]
    fn mtimecmp_drives_timer_pending() {
        let mut c = Clint::new();
        // Default mtimecmp is u64::MAX: never pending.
        assert!(!c.timer_pending(0));
        c.write(0x4000, 3);
        assert!(!c.timer_pending(0));
        c.tick(3);
        assert!(c.timer_pending(0));
        // Moving mtimecmp into the future clears it.
        c.write(0x4000, 100);
        assert!(!c.timer_pending(0));
    }

    #[test]
    fn msip_round_trip_and_byte_access() {
        let mut c = Clint::new();
        c.write(0x0000, 1);
        assert_eq!(c.msip(0), 1);
        // Only bit 0 survives.
        c.write(0x0000, 0xff);
        assert_eq!(c.msip(0), 1);
        // Byte-wise read of mtimecmp: low byte first.
        c.write(0x4000, 0x1122_3344_5566_7788);
        assert_eq!(c.read(0x4000), 0x88);
        assert_eq!(c.read(0x4001), 0x77);
        assert_eq!(c.read(0x4007), 0x11);
        assert_eq!(c.read64(0x4000), 0x1122_3344_5566_7788);
        // mtime is directly writable (used by tests / firmware).
        c.write(0xbff8, 42);
        assert_eq!(c.mtime, 42);
    }

    #[test]
    fn per_hart_msip_and_mtimecmp_are_independent() {
        let mut c = Clint::with_harts(4);
        assert_eq!(c.hart_count(), 4);
        // Hart 2's timer fires; the others do not.
        c.set_mtimecmp(2, 10);
        c.tick(10);
        assert!(!c.timer_pending(0));
        assert!(!c.timer_pending(1));
        assert!(c.timer_pending(2));
        assert!(!c.timer_pending(3));
        // Hart 1's MSIP does not touch hart 3.
        c.set_msip(1, true);
        assert_eq!(c.msip(1), 1);
        assert_eq!(c.msip(3), 0);
        // MMIO layout: msip[1] at 0x4, mtimecmp[3] at 0x4018.
        c.write(0x0004, 1);
        assert_eq!(c.msip(1), 1);
        c.write(0x4018, 0x1122_3344_5566_7788);
        assert_eq!(c.mtimecmp(3), 0x1122_3344_5566_7788);
        assert_eq!(c.read64(0x4018), 0x1122_3344_5566_7788);
        // Byte-wise read of hart 1's msip.
        assert_eq!(c.read(0x0004), 1);
        assert_eq!(c.read(0x0005), 0);
        // Out-of-range harts read as absent, writes are dropped.
        assert_eq!(c.msip(9), 0);
        assert_eq!(c.mtimecmp(9), u64::MAX);
        assert!(!c.timer_pending(9));
        c.set_msip(9, true);
        c.set_mtimecmp(9, 0);
        assert_eq!(c.msip(9), 0);
    }
}
