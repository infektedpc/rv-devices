//! Core Local Interruptor (CLINT). Single hart.
//!
//! Ported from the proven core's `memory.rs` (`Clint`): MSIP at
//! 0x0000, MTIMECMP at 0x4000, MTIME at 0xBFF8. `mtime` advances
//! with the CPU cycle count: 1 mtime tick per 10 cycles (10 MHz
//! timer, 100 MHz core). `timer_pending` is true while
//! `mtime >= mtimecmp`; the system bus pumps that into the CPU's
//! MTIP bit each step.

#[derive(Default)]
pub struct Clint {
    pub msip: u32,
    pub mtimecmp: u64,
    /// mtime ticks (not cycles).
    pub mtime: u64,
    cycle_accum: u64,
}

impl Clint {
    pub fn new() -> Self {
        Self {
            mtimecmp: u64::MAX,
            ..Default::default()
        }
    }

    /// Advance the timer by `cycles` core cycles (10 MHz timer on a
    /// 100 MHz core: 1 mtime tick per 10 cycles, accumulated so
    /// single cycles are not lost to integer division).
    pub fn tick(&mut self, cycles: u64) {
        self.cycle_accum = self.cycle_accum.wrapping_add(cycles);
        let ticks = self.cycle_accum / 10;
        if ticks > 0 {
            self.cycle_accum %= 10;
            self.mtime = self.mtime.wrapping_add(ticks);
        }
    }

    pub fn timer_pending(&self) -> bool {
        self.mtime >= self.mtimecmp
    }

    pub fn read(&self, offset: u64) -> u64 {
        // Byte-wise access: return the byte at `offset` of the aligned
        // 64-bit register, so 8/16/32/64-bit loads all work.
        let base = offset & !7;
        let v = match base {
            0x0000 => self.msip as u64,
            0x4000 => self.mtimecmp,
            0xbff8 => self.mtime,
            _ => 0,
        };
        let shift = (offset & 7) * 8;
        (v >> shift) & 0xff
    }

    /// Full 64-bit register value at an aligned offset (for RMW writes).
    pub fn read64(&self, offset: u64) -> u64 {
        match offset & !7 {
            0x0000 => self.msip as u64,
            0x4000 => self.mtimecmp,
            0xbff8 => self.mtime,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, value: u64) {
        match offset {
            0x0000 => self.msip = (value & 1) as u32,
            0x4000 => self.mtimecmp = value,
            0xbff8 => self.mtime = value,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtime_advances_one_tick_per_ten_cycles() {
        let mut c = Clint::new();
        assert_eq!(c.mtime, 0);
        c.tick(9);
        assert_eq!(c.mtime, 0);
        c.tick(1);
        assert_eq!(c.mtime, 1);
        c.tick(25);
        assert_eq!(c.mtime, 3); // 25 cycles: 2 ticks + 5 carried
        c.tick(5);
        assert_eq!(c.mtime, 4);
    }

    #[test]
    fn mtimecmp_drives_timer_pending() {
        let mut c = Clint::new();
        // Default mtimecmp is u64::MAX: never pending.
        assert!(!c.timer_pending());
        c.write(0x4000, 3);
        assert!(!c.timer_pending());
        c.tick(30);
        assert!(c.timer_pending());
        // Moving mtimecmp into the future clears it.
        c.write(0x4000, 100);
        assert!(!c.timer_pending());
    }

    #[test]
    fn msip_round_trip_and_byte_access() {
        let mut c = Clint::new();
        c.write(0x0000, 1);
        assert_eq!(c.msip, 1);
        // Only bit 0 survives.
        c.write(0x0000, 0xff);
        assert_eq!(c.msip, 1);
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
}
