//! Minimal Platform-Level Interrupt Controller (PLIC).
//!
//! Ported from the proven core's `memory.rs` (`Plic`). QEMU `virt`
//! IRQ numbering: UART0 = 10, virtio slots = 1..3. Priorities,
//! pending, enables, threshold, claim/complete for the M context 0
//! and S context 1. Sources wired so far: the UART raises IRQ 10
//! while its input FIFO is non-empty (so a Linux guest's 8250
//! driver gets receive interrupts). Virtio IRQs are not yet wired;
//! guests poll the used ring instead.

#[derive(Default)]
pub struct Plic {
    pub priorities: [u32; 32],
    pub pending: u32,
    pub enable: [u32; 2],
    pub threshold: u32,
}

impl Plic {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set or clear a pending bit for an interrupt source (1..31).
    pub fn set_pending(&mut self, source: u32, pending: bool) {
        if (1..32).contains(&source) {
            if pending {
                self.pending |= 1 << source;
            } else {
                self.pending &= !(1 << source);
            }
        }
    }

    /// Is any enabled source above threshold pending for `context`
    /// (0 = M, 1 = S)? Used to raise MEIP/SEIP.
    pub fn irq_pending(&self, context: usize) -> bool {
        let enabled = self.pending & self.enable.get(context).copied().unwrap_or(0);
        if enabled == 0 {
            return false;
        }
        (1..32).any(|src| {
            enabled & (1 << src) != 0
                && self.priorities.get(src as usize).copied().unwrap_or(0) > self.threshold
        })
    }

    /// Claim the lowest-numbered pending, enabled, above-threshold
    /// source for `context`. Claiming clears its pending bit (the
    /// source re-arms itself when new data arrives).
    pub fn claim(&mut self, context: usize) -> u32 {
        let enabled = self.pending & self.enable.get(context).copied().unwrap_or(0);
        for src in 1..32 {
            if enabled & (1 << src) != 0
                && self.priorities.get(src as usize).copied().unwrap_or(0) > self.threshold
            {
                self.pending &= !(1 << src);
                return src;
            }
        }
        0
    }

    pub fn read(&mut self, offset: u64) -> u32 {
        match offset {
            0x0000..=0x007c => {
                let idx = (offset / 4) as usize;
                self.priorities.get(idx).copied().unwrap_or(0)
            }
            0x1000 => self.pending,
            0x2000..=0x2004 => {
                let idx = ((offset - 0x2000) / 4) as usize;
                self.enable.get(idx).copied().unwrap_or(0)
            }
            // M-mode context 0: threshold at 0x200000, claim/complete at 0x200004.
            0x200000 => self.threshold,
            0x200004 => self.claim(0),
            // S-mode context 1.
            0x201000 => self.threshold,
            0x201004 => self.claim(1),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, value: u32) {
        match offset {
            0x0000..=0x007c => {
                let idx = (offset / 4) as usize;
                if idx < self.priorities.len() {
                    self.priorities[idx] = value & 0x7;
                }
            }
            0x2000..=0x2004 => {
                let idx = ((offset - 0x2000) / 4) as usize;
                if idx < self.enable.len() {
                    self.enable[idx] = value;
                }
            }
            0x200000 | 0x201000 => self.threshold = value & 0x7,
            // claim/complete writes are accepted and ignored.
            0x200004 | 0x201004 => {}
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_returns_lowest_enabled_above_threshold() {
        let mut p = Plic::new();
        p.write(0x28, 1); // priority[10] = 1 (UART)
        p.write(0x04, 1); // priority[1] = 1 (virtio blk)
        p.write(0x2000, (1 << 10) | (1 << 1)); // enable M context: 1 + 10
        p.set_pending(10, true);
        p.set_pending(1, true);
        assert!(p.irq_pending(0));
        // Lowest-numbered first: 1, then 10, then 0 (nothing left).
        assert_eq!(p.claim(0), 1);
        assert_eq!(p.claim(0), 10);
        assert_eq!(p.claim(0), 0);
        assert!(!p.irq_pending(0));
    }

    #[test]
    fn threshold_blocks_low_priority_sources() {
        let mut p = Plic::new();
        p.write(0x28, 1); // priority[10] = 1
        p.write(0x2000, 1 << 10);
        p.write(0x200000, 1); // threshold 1: priority must be > 1
        p.set_pending(10, true);
        assert!(!p.irq_pending(0));
        assert_eq!(p.claim(0), 0);
        p.write(0x200000, 0);
        assert!(p.irq_pending(0));
        assert_eq!(p.claim(0), 10);
    }

    #[test]
    fn contexts_are_independent() {
        let mut p = Plic::new();
        p.write(0x28, 1);
        p.write(0x2000, 1 << 10); // M context enable
        p.write(0x2004, 0); // S context enable: nothing
        p.set_pending(10, true);
        assert!(p.irq_pending(0));
        assert!(!p.irq_pending(1));
        assert_eq!(p.claim(1), 0); // S claim sees nothing
        assert_eq!(p.claim(0), 10); // M claim gets it
    }

    #[test]
    fn priority_and_pending_registers_read_back() {
        let mut p = Plic::new();
        p.write(0x28, 5);
        assert_eq!(p.read(0x28), 5);
        // Priorities keep only 3 bits.
        p.write(0x28, 0xff);
        assert_eq!(p.read(0x28), 7);
        p.set_pending(10, true);
        assert_eq!(p.read(0x1000), 1 << 10);
        // Source 0 and 32 are never pending.
        p.set_pending(0, true);
        p.set_pending(32, true);
        assert_eq!(p.read(0x1000), 1 << 10);
    }
}
