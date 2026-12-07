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

use rv_core::{MemoryBus, Trap, TrapKind};

use crate::clint::Clint;
use crate::fb::Framebuffer;
use crate::plic::Plic;
use crate::uart::{Uart, UART_RBR_THR};
use crate::virtio::{
    process_blk_queue, process_gpu_queue, process_input_queue, VirtioDeviceKind, VirtioMmio,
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

pub struct SystemBus {
    pub ram: Vec<u8>,
    pub ram_size: u64,
    pub uart: Uart,
    pub clint: Clint,
    pub plic: Plic,
    pub fb: Framebuffer,
    /// Virtio-MMIO slots: 0 = blk, 1 = gpu, 2 = input, 3 = unused.
    pub virtio: Vec<VirtioMmio>,
}

impl SystemBus {
    pub fn new(ram_size: u64) -> Self {
        Self {
            ram: vec![0; ram_size as usize],
            ram_size,
            uart: Uart::new(),
            clint: Clint::new(),
            plic: Plic::new(),
            fb: Framebuffer::new(),
            virtio: vec![
                VirtioMmio::new(VirtioDeviceKind::Block),
                VirtioMmio::new(VirtioDeviceKind::Gpu),
                VirtioMmio::new(VirtioDeviceKind::Input),
                VirtioMmio::new(VirtioDeviceKind::Unused),
            ],
        }
    }

    pub fn ram_range(&self) -> (u64, u64) {
        (RAM_BASE, RAM_BASE + self.ram_size)
    }

    fn in_ram(&self, addr: u64) -> bool {
        addr >= RAM_BASE && addr < RAM_BASE + self.ram_size
    }

    /// Feed a byte to the guest UART (keyboard / terminal input).
    /// Raises PLIC IRQ 10 (UART0) while input is waiting.
    pub fn push_input(&mut self, b: u8) {
        self.uart.push_input(b);
        self.plic.set_pending(10, true);
    }

    /// Write a whole byte slice into RAM (used by the ELF loader).
    /// Returns false if any part falls outside RAM.
    pub fn write_ram(&mut self, addr: u64, data: &[u8]) -> bool {
        if addr < RAM_BASE || addr.checked_add(data.len() as u64).is_none() {
            return false;
        }
        let end = addr + data.len() as u64;
        if end > RAM_BASE + self.ram_size {
            return false;
        }
        let start = (addr - RAM_BASE) as usize;
        self.ram[start..start + data.len()].copy_from_slice(data);
        true
    }

    /// Zero a RAM range (BSS). Returns false if outside RAM.
    pub fn zero_ram(&mut self, addr: u64, len: u64) -> bool {
        if addr < RAM_BASE || addr.checked_add(len).is_none() {
            return false;
        }
        let end = addr + len;
        if end > RAM_BASE + self.ram_size {
            return false;
        }
        let start = (addr - RAM_BASE) as usize;
        self.ram[start..start + len as usize].fill(0);
        true
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&mut self, image: Vec<u8>) {
        if let Some(blk) = &mut self.virtio[0].blk {
            blk.set_disk(image);
        }
    }

    /// Deliver any pending virtio-input events (called once per run
    /// step by the emulator, so touch/keyboard events reach the guest
    /// even without a notify write).
    pub fn pump_input(&mut self) {
        let (ram, virtio) = (&mut self.ram, &mut self.virtio[2]);
        process_input_queue(ram, virtio);
    }

    fn virtio_slot(&self, addr: u64) -> Option<usize> {
        if (VIRTIO_BASE..VIRTIO_BASE + 4 * VIRTIO_SLOT_SIZE).contains(&addr) {
            Some(((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize)
        } else {
            None
        }
    }

    /// Drain a virtio slot's queues after a queue_notify.
    pub fn process_virtio(&mut self, slot: usize) {
        if slot >= self.virtio.len() {
            return;
        }
        // Disjoint borrows: ram vs the virtio slot.
        let kind = self.virtio[slot].kind;
        match kind {
            VirtioDeviceKind::Block => {
                let (ram, virtio) = (&mut self.ram, &mut self.virtio[slot]);
                process_blk_queue(ram, virtio);
            }
            VirtioDeviceKind::Gpu => {
                let (ram, virtio) = (&mut self.ram, &mut self.virtio[slot]);
                process_gpu_queue(ram, virtio);
            }
            VirtioDeviceKind::Input => {
                let (ram, virtio) = (&mut self.ram, &mut self.virtio[slot]);
                process_input_queue(ram, virtio);
            }
            VirtioDeviceKind::Unused => {}
        }
    }

    /// 32-bit MMIO read. Returns Some if the address is a 32-bit MMIO
    /// register (aligned), None to fall back to byte-wise access.
    fn read_u32_mmio(&mut self, addr: u64) -> Option<u32> {
        if !addr.is_multiple_of(4) {
            return None;
        }
        if (FB_BASE..=FB_REG_END).contains(&addr) {
            return Some(self.fb.read_reg(addr - FB_BASE));
        }
        if (PLIC_BASE..=PLIC_END).contains(&addr) {
            return Some(self.plic.read(addr - PLIC_BASE));
        }
        if let Some(slot) = self.virtio_slot(addr) {
            if slot < self.virtio.len() {
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                return Some(self.virtio[slot].read(off));
            }
        }
        None
    }

    /// 32-bit MMIO write. Returns true if handled.
    fn write_u32_mmio(&mut self, addr: u64, value: u32) -> bool {
        if !addr.is_multiple_of(4) {
            return false;
        }
        if (FB_BASE..=FB_REG_END).contains(&addr) {
            self.fb.write_reg(addr - FB_BASE, value);
            return true;
        }
        if (PLIC_BASE..=PLIC_END).contains(&addr) {
            self.plic.write(addr - PLIC_BASE, value);
            return true;
        }
        if let Some(slot) = self.virtio_slot(addr) {
            if slot < self.virtio.len() {
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                // QueueNotify is 0x050 (the old code watched 0x040,
                // which is QueuePFN in the legacy layout — a legacy
                // guest programming its queues would have spuriously
                // drained them, and a modern guest's notify never
                // fired at all).
                let is_notify = off == 0x050;
                self.virtio[slot].write(off, value);
                if is_notify {
                    self.process_virtio(slot);
                }
                return true;
            }
        }
        false
    }

    /// 64-bit MMIO read for the CLINT (mtime/mtimecmp are 64-bit).
    fn read_u64_mmio(&self, addr: u64) -> Option<u64> {
        if !addr.is_multiple_of(8) {
            return None;
        }
        if (CLINT_BASE..=CLINT_END).contains(&addr) {
            let off = addr - CLINT_BASE;
            return Some(match off {
                0x0000 => self.clint.msip as u64,
                0x4000 => self.clint.mtimecmp,
                0xbff8 => self.clint.mtime,
                _ => 0,
            });
        }
        None
    }

    fn write_u64_mmio(&mut self, addr: u64, value: u64) -> bool {
        if !addr.is_multiple_of(8) {
            return false;
        }
        if (CLINT_BASE..=CLINT_END).contains(&addr) {
            let off = addr - CLINT_BASE;
            match off {
                0x0000 => self.clint.msip = (value & 1) as u32,
                0x4000 => self.clint.mtimecmp = value,
                0xbff8 => self.clint.mtime = value,
                _ => {}
            }
            return true;
        }
        false
    }

    fn read_byte(&mut self, addr: u64) -> Option<u8> {
        if self.in_ram(addr) {
            return Some(self.ram[(addr - RAM_BASE) as usize]);
        }
        match addr {
            UART_BASE..=UART_END => {
                let v = self.uart.read(addr - UART_BASE);
                // RBR read drained the FIFO: drop the UART IRQ.
                if addr - UART_BASE == UART_RBR_THR && self.uart.input.is_empty() {
                    self.plic.set_pending(10, false);
                }
                Some(v)
            }
            CLINT_BASE..=CLINT_END => Some((self.clint.read(addr - CLINT_BASE) & 0xff) as u8),
            PLIC_BASE..=PLIC_END => Some((self.plic.read(addr - PLIC_BASE) & 0xff) as u8),
            FB_BASE..=FB_REG_END => {
                let reg = self.fb.read_reg((addr - FB_BASE) & !3);
                Some(((reg >> ((addr & 3) * 8)) & 0xff) as u8)
            }
            FB_PIXEL_BASE..=FB_PIXEL_END => {
                let off = (addr - FB_PIXEL_BASE) as usize;
                Some(self.fb.pixels.get(off).copied().unwrap_or(0))
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let slot = ((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize;
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                if slot < self.virtio.len() {
                    let reg = self.virtio[slot].read(off & !3);
                    Some(((reg >> ((off & 3) * 8)) & 0xff) as u8)
                } else {
                    Some(0)
                }
            }
            _ => None,
        }
    }

    fn write_byte(&mut self, addr: u64, value: u8) -> bool {
        if self.in_ram(addr) {
            self.ram[(addr - RAM_BASE) as usize] = value;
            return true;
        }
        match addr {
            UART_BASE..=UART_END => {
                self.uart.write(addr - UART_BASE, value);
                true
            }
            CLINT_BASE..=CLINT_END => {
                let off = addr - CLINT_BASE;
                let cur = self.clint.read64(off & !7);
                let shift = (off & 7) * 8;
                let mask = !(0xffu64 << shift);
                self.clint
                    .write(off & !7, (cur & mask) | ((value as u64) << shift));
                true
            }
            PLIC_BASE..=PLIC_END => {
                let off = addr - PLIC_BASE;
                let cur = self.plic.read(off & !3) as u64;
                let shift = (off & 3) * 8;
                let mask = !(0xffu64 << shift);
                self.plic
                    .write(off & !3, ((cur & mask) | ((value as u64) << shift)) as u32);
                true
            }
            FB_BASE..=FB_REG_END => {
                let off = addr - FB_BASE;
                let reg = self.fb.read_reg(off & !3);
                let shift = (off & 3) * 8;
                let mask = !(0xffu32 << shift);
                self.fb
                    .write_reg(off & !3, (reg & mask) | ((value as u32) << shift));
                true
            }
            FB_PIXEL_BASE..=FB_PIXEL_END => {
                let off = (addr - FB_PIXEL_BASE) as usize;
                if off < self.fb.pixels.len() {
                    self.fb.pixels[off] = value;
                }
                true
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let slot = ((addr - VIRTIO_BASE) / VIRTIO_SLOT_SIZE) as usize;
                let off = (addr - VIRTIO_BASE) % VIRTIO_SLOT_SIZE;
                if slot < self.virtio.len() {
                    let reg = self.virtio[slot].read(off & !3);
                    let shift = (off & 3) * 8;
                    let mask = !(0xffu32 << shift);
                    self.virtio[slot].write(off & !3, (reg & mask) | ((value as u32) << shift));
                }
                true
            }
            _ => false,
        }
    }

    fn read_bytes<const N: usize>(&mut self, addr: u64) -> Option<[u8; N]> {
        let mut buf = [0u8; N];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = self.read_byte(addr.wrapping_add(i as u64))?;
        }
        Some(buf)
    }

    fn write_bytes<const N: usize>(&mut self, addr: u64, bytes: [u8; N]) -> bool {
        for (i, b) in bytes.iter().enumerate() {
            if !self.write_byte(addr.wrapping_add(i as u64), *b) {
                return false;
            }
        }
        true
    }
}

impl MemoryBus for SystemBus {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        self.read_byte(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        let b = self
            .read_bytes::<2>(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        // MMIO registers are 32-bit: read them as a unit, not byte-wise.
        if let Some(v) = self.read_u32_mmio(addr) {
            return Ok(v);
        }
        let b = self
            .read_bytes::<4>(addr)
            .ok_or(Trap::new(TrapKind::LoadAccessFault, addr))?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FB_PIXEL_BASE, PLIC_BASE, RAM_BASE, UART_BASE, VIRTIO_BASE};

    fn bus() -> SystemBus {
        SystemBus::new(128 * 1024 * 1024)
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
        assert_eq!(b.uart.output, b"Z");
        // LSR reports THRE; DR appears when input waits.
        assert_eq!(b.read_u8(UART_BASE + 5), Ok(0x60));
        b.push_input(b'k');
        assert_eq!(b.read_u8(UART_BASE + 5), Ok(0x61));
        assert!(b.plic.pending & (1 << 10) != 0);
        assert_eq!(b.read_u8(UART_BASE), Ok(b'k'));
        // FIFO drained: the UART IRQ drops.
        assert_eq!(b.plic.pending & (1 << 10), 0);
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
        assert_eq!(b.fb.pixel(0, 0), 0x1122_3344);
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
        let w = |b: &mut SystemBus, off: u64, v: u32| {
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
        let mut b = bus();
        assert!(b.write_ram(RAM_BASE + 0x100, b"hello"));
        assert_eq!(&b.ram[0x100..0x105], b"hello");
        assert!(b.zero_ram(RAM_BASE + 0x100, 5));
        assert!(b.ram[0x100..0x105].iter().all(|&x| x == 0));
        assert!(!b.write_ram(RAM_BASE + 128 * 1024 * 1024 - 2, b"toolong"));
        assert!(!b.zero_ram(RAM_BASE - 1, 4));
    }
}
