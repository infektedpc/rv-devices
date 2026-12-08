//! Virtio-MMIO transport + devices (blk, gpu 2D, input).
//!
//! Ported from the proven core's `devices.rs`: split virtqueue
//! (descriptor table, avail ring, used ring) shared by all three
//! devices. The transport is dual-mode, like QEMU's virtio-mmio:
//! legacy (version 1) by default — queues programmed with
//! QueueNum/QueueAlign/QueuePFN, one contiguous block per queue —
//! and modern (version 2) via `VirtioMmio::new_modern` — queues
//! programmed with Desc/Avail/Used + QueueReady, `VERSION_1`
//! offered. Slots at 0x1000_1000 + slot*0x1000: slot 0 =
//! virtio-blk (device 2), slot 1 = virtio-gpu (device 16),
//! slot 2 = virtio-input (device 18), slot 3 = unused.
//
//! The register map is QEMU's (spec §4.2.2): Magic 0x000, Version
//! 0x004, DeviceID 0x008, VendorID 0x00c, DeviceFeatures 0x010,
//! DeviceFeaturesSel 0x014, DriverFeatures 0x020,
//! DriverFeaturesSel 0x024, GuestPageSize 0x028 (legacy),
//! QueueSel 0x030, QueueNumMax 0x034, QueueNum 0x038, QueueAlign
//! 0x03c (legacy), QueuePFN 0x040 (legacy), QueueReady 0x044
//! (modern), QueueNotify 0x050, InterruptStatus 0x060,
//! InterruptACK 0x064, Status 0x070, QueueDescLow/High
//! 0x080/0x084, QueueDriverLow/High 0x090/0x094,
//! QueueDeviceLow/High 0x0a0/0x0a4, ConfigGeneration 0x0fc,
//! Config 0x100+.
//!
//! Virtio-gpu implements the 2D command set only (GET_DISPLAY_INFO,
//! RESOURCE_CREATE_2D, ATTACH/DETACH_BACKING, SET_SCANOUT,
//! TRANSFER_TO_HOST_2D, RESOURCE_FLUSH, RESOURCE_UNREF). 3D/context
//! commands return VIRTIO_GPU_RESP_ERR_UNSPEC.
//!
//! Virtio-blk implements read (T_IN), write (T_OUT) and flush,
//! 512-byte sectors, backed by a disk image held in host memory.
//!
//! The queue processors operate on guest RAM as a byte slice
//! (`ram: &mut [u8]`); guest addresses in descriptors are physical
//! addresses into that RAM.

use std::collections::HashMap;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Split virtqueue helpers (operate on guest RAM as a byte slice)
// ---------------------------------------------------------------------------

pub const VIRTQ_DESC_F_NEXT: u16 = 1;
pub const VIRTQ_DESC_F_WRITE: u16 = 2;

#[derive(Debug, Clone)]
pub struct Desc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

pub fn read_desc(ram: &[u8], table: u64, index: u16) -> Option<Desc> {
    // `table` is a guest physical address; convert to a RAM offset.
    let base = table.checked_sub(crate::RAM_BASE)? as usize;
    let off = base.checked_add(index as u64 as usize * 16)?;
    if off + 16 > ram.len() {
        return None;
    }
    let addr = u64::from_le_bytes(ram[off..off + 8].try_into().ok()?);
    let len = u32::from_le_bytes(ram[off + 8..off + 12].try_into().ok()?);
    let flags = u16::from_le_bytes(ram[off + 12..off + 14].try_into().ok()?);
    let next = u16::from_le_bytes(ram[off + 14..off + 16].try_into().ok()?);
    Some(Desc {
        addr,
        len,
        flags,
        next,
    })
}

/// Read a whole descriptor chain starting at `head`. Returns the list of
/// (guest physical address, length, writable) buffers.
pub fn read_chain(ram: &[u8], table: u64, head: u16) -> Option<Vec<(u64, u32, bool)>> {
    let mut out = Vec::new();
    let mut idx = head;
    for _ in 0..64 {
        let d = read_desc(ram, table, idx)?;
        out.push((d.addr, d.len, d.flags & VIRTQ_DESC_F_WRITE != 0));
        if d.flags & VIRTQ_DESC_F_NEXT == 0 {
            return Some(out);
        }
        idx = d.next;
    }
    None
}

pub fn ram_slice(ram: &[u8], addr: u64, len: usize) -> Option<&[u8]> {
    let off = addr.checked_sub(crate::RAM_BASE)? as usize;
    if off + len > ram.len() {
        return None;
    }
    Some(&ram[off..off + len])
}

pub fn ram_slice_mut(ram: &mut [u8], addr: u64, len: usize) -> Option<&mut [u8]> {
    let off = addr.checked_sub(crate::RAM_BASE)? as usize;
    if off + len > ram.len() {
        return None;
    }
    Some(&mut ram[off..off + len])
}

/// Offset of the used ring inside a legacy queue block: the first
/// 4096-byte boundary after the descriptor table (`queue_size` ×
/// 16 bytes) and the avail ring (4 + `queue_size` × 2 + 2 bytes).
/// The legacy queue layout (one contiguous block per queue) puts
/// the descriptor table at +0, the avail ring right after it, and
/// the used ring here. Same formula as RustOS's
/// `legacy_used_offset` — the device and the driver must derive
/// the same address from the block's PFN.
pub const fn legacy_used_offset(queue_size: u16) -> usize {
    let desc = queue_size as usize * 16;
    let avail = 4 + queue_size as usize * 2 + 2;
    (desc + avail).div_ceil(4096) * 4096
}

/// A single split virtqueue (host side).
#[derive(Clone)]
pub struct VirtQueue {
    pub num: u16,
    pub ready: bool,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    /// Legacy queue alignment (QueueAlign register, default 4096).
    pub align: u32,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

impl Default for VirtQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtQueue {
    pub fn new() -> Self {
        Self {
            num: 256,
            ready: false,
            desc_addr: 0,
            avail_addr: 0,
            used_addr: 0,
            align: 4096,
            last_avail_idx: 0,
            used_idx: 0,
        }
    }

    pub fn avail_idx(&self, ram: &[u8]) -> Option<u16> {
        let off = self.avail_addr.checked_sub(crate::RAM_BASE)? as usize;
        if off + 4 > ram.len() {
            return None;
        }
        Some(u16::from_le_bytes([ram[off + 2], ram[off + 3]]))
    }

    pub fn avail_head(&self, ram: &[u8], index: u16) -> Option<u16> {
        let off = self.avail_addr.checked_sub(crate::RAM_BASE)? as usize;
        let at = off + 4 + (index as usize % self.num as usize) * 2;
        if at + 2 > ram.len() {
            return None;
        }
        Some(u16::from_le_bytes([ram[at], ram[at + 1]]))
    }

    pub fn push_used(&mut self, ram: &mut [u8], id: u32, len: u32) {
        let off = match self.used_addr.checked_sub(crate::RAM_BASE) {
            Some(o) => o as usize,
            None => return,
        };
        let slot = 4 + (self.used_idx as usize % self.num as usize) * 8;
        if off + slot + 8 > ram.len() {
            return;
        }
        ram[off + slot..off + slot + 4].copy_from_slice(&id.to_le_bytes());
        ram[off + slot + 4..off + slot + 8].copy_from_slice(&len.to_le_bytes());
        self.used_idx = self.used_idx.wrapping_add(1);
        ram[off + 2..off + 4].copy_from_slice(&self.used_idx.to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// Virtio-MMIO transport
// ---------------------------------------------------------------------------

pub const VIRTIO_MAGIC: u32 = 0x7472_6976; // "virt"
/// Legacy transport version (virtio 0.9 queue layout).
pub const VIRTIO_VERSION_LEGACY: u32 = 1;
/// Modern transport version (virtio 1.x).
pub const VIRTIO_VERSION_MODERN: u32 = 2;
/// Feature bit 32: the device speaks the modern (1.x) transport.
/// A modern-mode device MUST offer it; a legacy device never does.
pub const VIRTIO_F_VERSION_1: u64 = 1 << 32;
/// virtio-blk feature bit 9: the device supports FLUSH requests.
pub const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;
/// Largest queue size the device offers (QueueNumMax).
pub const VIRTIO_QUEUE_NUM_MAX: u16 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtioDeviceKind {
    Block,
    Gpu,
    Input,
    Unused,
}

pub struct VirtioMmio {
    pub kind: VirtioDeviceKind,
    pub device_id: u32,
    /// True for the legacy transport (version 1): queues are
    /// programmed with QueueNum/QueueAlign/QueuePFN and the
    /// device reports version 1, like QEMU on Joel's box. False
    /// for the modern transport (version 2): queues are
    /// programmed with Desc/Avail/Used + QueueReady, and the
    /// device offers `VIRTIO_F_VERSION_1`.
    pub legacy: bool,
    /// `ctz32` of the last GuestPageSize write (legacy only): the
    /// device turns a QueuePFN into a queue address as
    /// PFN << guest_page_shift. 0 until the guest writes
    /// GuestPageSize, and reset to 0 by a device reset — QEMU's
    /// behaviour (a guest that never writes it gets its queues
    /// at the raw PFN).
    pub guest_page_shift: u32,
    /// The last GuestPageSize value written (legacy only), read
    /// back at 0x028; 0 until the guest writes it.
    pub guest_page_size: u32,
    pub features: u64,
    pub driver_features: u64,
    pub feature_sel: u32,
    pub driver_feature_sel: u32,
    pub queue_sel: u32,
    pub queues: Vec<VirtQueue>,
    pub status: u32,
    pub interrupt_status: u32,
    pub config_gen: u32,
    /// Device-specific state, owned by the transport.
    pub blk: Option<VirtioBlkState>,
    pub gpu: Option<VirtioGpuState>,
    pub input: Option<VirtioInputState>,
}

impl VirtioMmio {
    /// A legacy (version 1) device — the default, matching QEMU
    /// on Joel's box (version 1 on every slot) and therefore the
    /// transport RustOS's drivers take on real hardware.
    pub fn new(kind: VirtioDeviceKind) -> Self {
        Self::new_mode(kind, true)
    }

    /// A modern (version 2) device, offering `VIRTIO_F_VERSION_1`.
    pub fn new_modern(kind: VirtioDeviceKind) -> Self {
        Self::new_mode(kind, false)
    }

    fn new_mode(kind: VirtioDeviceKind, legacy: bool) -> Self {
        let (device_id, features) = match kind {
            // Legacy blk offers FLUSH; modern blk offers FLUSH
            // plus VERSION_1. Gpu/input offer VERSION_1 only in
            // modern mode (no device-specific features either way).
            VirtioDeviceKind::Block => (
                2,
                if legacy {
                    VIRTIO_BLK_F_FLUSH
                } else {
                    VIRTIO_BLK_F_FLUSH | VIRTIO_F_VERSION_1
                },
            ),
            VirtioDeviceKind::Gpu => (16, if legacy { 0 } else { VIRTIO_F_VERSION_1 }),
            VirtioDeviceKind::Input => (18, if legacy { 0 } else { VIRTIO_F_VERSION_1 }),
            VirtioDeviceKind::Unused => (0, 0),
        };
        Self {
            kind,
            device_id,
            legacy,
            guest_page_shift: 0,
            guest_page_size: 0,
            features,
            driver_features: 0,
            feature_sel: 0,
            driver_feature_sel: 0,
            queue_sel: 0,
            queues: vec![VirtQueue::new(), VirtQueue::new()],
            status: 0,
            interrupt_status: 0,
            config_gen: 0,
            blk: if kind == VirtioDeviceKind::Block {
                Some(VirtioBlkState::default())
            } else {
                None
            },
            gpu: if kind == VirtioDeviceKind::Gpu {
                Some(VirtioGpuState::new())
            } else {
                None
            },
            input: if kind == VirtioDeviceKind::Input {
                Some(VirtioInputState::default())
            } else {
                None
            },
        }
    }

    pub fn reset(&mut self) {
        let kind = self.kind;
        let legacy = self.legacy;
        // A device reset clears negotiated state, not the backend:
        // the block device keeps its disk image across a reset
        // (QEMU keeps the drive attached). Without this, the
        // guest's init reset — the first step of every driver's
        // bring-up — would unmount the disk it is about to use
        // (capacity back to 0, every read OutOfRange).
        let disk = self.blk.take().map(|b| (b.disk, b.capacity_sectors));
        // The guest page shift/size are TRANSPORT state, not
        // device state: QEMU's soft reset (the Status=0 path,
        // `virtio_mmio_soft_reset`) leaves them alone — only a
        // full system reset clears them. Linux writes
        // GuestPageSize in `virtio_mmio_probe`, BEFORE the reset
        // in `register_virtio_device`, and never writes it again;
        // wiping the shift here made QueuePFN land at `PFN << 0`
        // and the queues never got processed, so Linux 7.4's
        // superblock read timed out with EIO (round 8).
        let (page_shift, page_size) = (self.guest_page_shift, self.guest_page_size);
        *self = Self::new_mode(kind, legacy);
        self.guest_page_shift = page_shift;
        self.guest_page_size = page_size;
        if let (Some(blk), Some((image, sectors))) = (&mut self.blk, disk) {
            blk.disk = image;
            blk.capacity_sectors = sectors;
        }
    }

    fn queue(&mut self) -> &mut VirtQueue {
        let idx = self.queue_sel as usize;
        if idx >= self.queues.len() {
            self.queues.resize_with(idx + 1, VirtQueue::new);
        }
        &mut self.queues[idx]
    }

    pub fn read(&mut self, offset: u64) -> u32 {
        match offset {
            0x000 => VIRTIO_MAGIC,
            0x004 => {
                if self.legacy {
                    VIRTIO_VERSION_LEGACY
                } else {
                    VIRTIO_VERSION_MODERN
                }
            }
            0x008 => self.device_id,
            0x00c => 0x554d, // "UM" vendor
            0x010 => {
                if self.feature_sel == 0 {
                    self.features as u32
                } else {
                    (self.features >> 32) as u32
                }
            }
            // Legacy-only registers: read back what the guest wrote
            // (0 / the default until then).
            0x028 => self.guest_page_size,
            0x034 => VIRTIO_QUEUE_NUM_MAX as u32,
            0x038 => self.queue().num as u32,
            0x03c => self.queue().align,
            0x044 => self.queue().ready as u32,
            0x060 => self.interrupt_status,
            0x070 => self.status,
            0x0fc => self.config_gen,
            0x100.. => self.read_config(offset - 0x100),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, value: u32) {
        match offset {
            0x014 => self.feature_sel = value,
            0x020 => {
                if self.driver_feature_sel == 0 {
                    self.driver_features =
                        (self.driver_features & 0xffff_ffff_0000_0000) | value as u64;
                } else {
                    self.driver_features =
                        (self.driver_features & 0xffff_ffff) | ((value as u64) << 32);
                }
            }
            0x024 => self.driver_feature_sel = value,
            0x028 => {
                // GuestPageSize (legacy only): the shift the device
                // applies to a QueuePFN. A 0 write leaves the shift
                // at 0 (QEMU's ctz32(0) is 32, but no guest writes
                // 0 — and a shift of 32 would place every queue
                // out of reach).
                self.guest_page_size = value;
                if value != 0 {
                    self.guest_page_shift = value.trailing_zeros();
                }
            }
            0x030 => self.queue_sel = value,
            0x038 => self.queue().num = value as u16,
            0x03c => self.queue().align = value,
            0x040 => {
                // QueuePFN (legacy only): program the selected
                // queue from one contiguous block — the descriptor
                // table at the block, the avail ring right after
                // it, the used ring at the first 4096-byte
                // boundary after the avail ring — and activate
                // the queue. There is no QueueReady in legacy
                // mode; this write is the activation.
                if self.legacy {
                    let shift = self.guest_page_shift;
                    let q = self.queue();
                    let base = (value as u64) << shift;
                    let num = q.num;
                    q.desc_addr = base;
                    q.avail_addr = base + (num as u64) * 16;
                    q.used_addr = base + legacy_used_offset(num) as u64;
                    q.ready = true;
                }
            }
            0x044 => {
                // QueueReady (modern only): a legacy guest's
                // write here is ignored — its queues activate
                // through QueuePFN.
                if !self.legacy {
                    self.queue().ready = value != 0;
                }
            }
            0x050 => {
                // QueueNotify: the bus drains the queue after this
                // write (see `SystemBus::write_u32_mmio`). Nothing
                // to record here.
            }
            0x064 => self.interrupt_status &= !value,
            0x070 => {
                if value == 0 {
                    self.reset();
                } else {
                    self.status = value;
                }
            }
            0x080 => {
                let q = self.queue();
                q.desc_addr = (q.desc_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x084 => {
                let q = self.queue();
                q.desc_addr = (q.desc_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x090 => {
                let q = self.queue();
                q.avail_addr = (q.avail_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x094 => {
                let q = self.queue();
                q.avail_addr = (q.avail_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x0a0 => {
                let q = self.queue();
                q.used_addr = (q.used_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x0a4 => {
                let q = self.queue();
                q.used_addr = (q.used_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x100.. => self.write_config(offset - 0x100, value),
            _ => {}
        }
    }

    fn read_config(&self, offset: u64) -> u32 {
        match self.kind {
            VirtioDeviceKind::Block => {
                if let Some(b) = &self.blk {
                    b.read_config(offset)
                } else {
                    0
                }
            }
            VirtioDeviceKind::Gpu => {
                // virtio-gpu config: events_read (4), events_clear (4),
                // num_scanouts (4), num_capsets (4).
                match offset {
                    0 => 0,
                    4 => 0,
                    8 => 1,
                    12 => 0,
                    _ => 0,
                }
            }
            VirtioDeviceKind::Input => {
                if let Some(i) = &self.input {
                    i.read_config(offset)
                } else {
                    0
                }
            }
            VirtioDeviceKind::Unused => 0,
        }
    }

    fn write_config(&mut self, offset: u64, value: u32) {
        if let Some(i) = &mut self.input {
            i.write_config(offset, value);
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-blk
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct VirtioBlkState {
    pub disk: Vec<u8>,
    pub capacity_sectors: u64,
}

impl VirtioBlkState {
    pub fn set_disk(&mut self, image: Vec<u8>) {
        self.capacity_sectors = (image.len() / 512) as u64;
        self.disk = image;
    }

    pub fn read_config(&self, offset: u64) -> u32 {
        // virtio_blk_config: capacity u64 at 0, size_max u32 at 8,
        // seg_max u32 at 12, geometry at 16...
        match offset {
            0 => self.capacity_sectors as u32,
            4 => (self.capacity_sectors >> 32) as u32,
            8 => 128,
            12 => 128,
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-gpu (2D)
// ---------------------------------------------------------------------------

pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x106;
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x107;
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;

#[derive(Default, Clone)]
pub struct GpuResource {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    /// Backing pages, as (guest physical address, length) pairs.
    pub backing: Vec<(u64, u32)>,
    /// Host-side pixel storage, XRGB8888.
    pub pixels: Vec<u8>,
}

#[derive(Default)]
pub struct VirtioGpuState {
    pub resources: HashMap<u32, GpuResource>,
    pub scanout_resource: u32,
    pub scanout_width: u32,
    pub scanout_height: u32,
    /// The frame a display view draws: XRGB8888.
    pub scanout_pixels: Vec<u8>,
    pub has_scanout: bool,
}

impl VirtioGpuState {
    pub fn new() -> Self {
        Self {
            scanout_width: 1024,
            scanout_height: 768,
            scanout_pixels: vec![0; 1024 * 768 * 4],
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-input
// ---------------------------------------------------------------------------

/// One Linux input event: type u16, code u16, value i32.
#[derive(Debug, Clone, Copy)]
pub struct InputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

impl InputEvent {
    pub fn key(code: u16, pressed: bool) -> Self {
        Self {
            ev_type: 1,
            code,
            value: pressed as i32,
        }
    }
    pub fn abs_x(x: i32) -> Self {
        Self {
            ev_type: 3,
            code: 0,
            value: x,
        }
    }
    pub fn abs_y(y: i32) -> Self {
        Self {
            ev_type: 3,
            code: 1,
            value: y,
        }
    }
    pub fn touch(pressed: bool) -> Self {
        Self {
            ev_type: 1,
            code: 330, // BTN_TOUCH
            value: pressed as i32,
        }
    }
    pub fn rel_x(dx: i32) -> Self {
        Self {
            ev_type: 2,
            code: 0,
            value: dx,
        }
    }
    pub fn rel_y(dy: i32) -> Self {
        Self {
            ev_type: 2,
            code: 1,
            value: dy,
        }
    }
    pub fn syn() -> Self {
        Self {
            ev_type: 0,
            code: 0,
            value: 0,
        }
    }
    pub fn to_bytes(&self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0..2].copy_from_slice(&self.ev_type.to_le_bytes());
        b[2..4].copy_from_slice(&self.code.to_le_bytes());
        b[4..8].copy_from_slice(&self.value.to_le_bytes());
        b
    }
}

#[derive(Default)]
pub struct VirtioInputState {
    pub select: u8,
    pub subsel: u8,
    pub pending: VecDeque<InputEvent>,
}

impl VirtioInputState {
    pub fn push(&mut self, ev: InputEvent) {
        self.pending.push_back(ev);
    }

    /// The payload for the current (select, subsel) pair: the
    /// bytes at config offset 8. A keyboard only: name, device
    /// IDs, EV_SYN + EV_KEY bitmaps. No REL/ABS bits — with ABS
    /// bits the guest's classifier would call this a mouse and
    /// route its key events to the compositor instead of the
    /// shell. A pointer needs its own slot (a tablet device),
    /// not a second capability on the keyboard.
    fn payload(&self) -> Vec<u8> {
        match (self.select, self.subsel) {
            (0x01, 0) => b"rv64emu keyboard\0".to_vec(),
            (0x03, 0) => {
                // virtio_input_devids: bustype, vendor, product,
                // version (u16 each).
                let mut p = Vec::with_capacity(8);
                p.extend_from_slice(&0x0006u16.to_le_bytes()); // BUS_VIRTUAL
                p.extend_from_slice(&0x1af4u16.to_le_bytes()); // vendor
                p.extend_from_slice(&0x0001u16.to_le_bytes()); // product
                p.extend_from_slice(&0x0001u16.to_le_bytes()); // version
                p
            }
            (0x11, 0) => vec![0x01],     // EV_SYN: SYN_REPORT
            (0x11, 1) => vec![0xff; 96], // EV_KEY: codes 0..=0x2ff
            _ => Vec::new(),
        }
    }

    pub fn read_config(&self, offset: u64) -> u32 {
        // virtio_input_config: select u8, subsel u8, size u8,
        // reserved[5], then the payload union at offset 8. The
        // size byte is what the guest's `select_config` reads to
        // learn how many payload bytes to copy.
        let payload = self.payload();
        let mut cfg = Vec::with_capacity(8 + payload.len());
        cfg.push(self.select);
        cfg.push(self.subsel);
        cfg.push(payload.len() as u8);
        cfg.extend_from_slice(&[0; 5]);
        cfg.extend_from_slice(&payload);
        let off = offset as usize;
        if off >= cfg.len() {
            return 0;
        }
        let mut word = [0u8; 4];
        let n = (cfg.len() - off).min(4);
        word[..n].copy_from_slice(&cfg[off..off + n]);
        u32::from_le_bytes(word)
    }

    pub fn write_config(&mut self, offset: u64, value: u32) {
        if offset == 0 {
            self.select = value as u8;
            self.subsel = (value >> 8) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Virtqueue processing (host side). Each function drains one queue's newly
// available descriptors and pushes used entries. Callers invoke these
// after a queue_notify write.
// ---------------------------------------------------------------------------

/// Process the virtio-blk request queue (queue 0).
pub fn process_blk_queue(ram: &mut [u8], mmio: &mut VirtioMmio) {
    let Some(blk) = &mut mmio.blk else {
        return;
    };

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        return;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return,
    };
    while mmio.queues[0].last_avail_idx != avail_idx {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        // Request header: first readable buffer, 16 bytes.
        let mut total_len = 0u32;
        if let Some((addr, len, writable)) = chain.first().copied() {
            if !writable && len >= 16 {
                if let Some(hdr) = ram_slice(ram, addr, 16) {
                    let req_type = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                    let sector = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                    let byte_off = (sector * 512) as usize;
                    // Data buffers are the middle descriptors; the last
                    // writable one is the status byte.
                    let mut data_bufs: Vec<(u64, u32, bool)> = chain[1..].to_vec();
                    let status_buf = data_bufs.pop();
                    let mut ok = true;
                    match req_type {
                        0 => {
                            // READ: copy disk -> guest data buffers.
                            // Data buffers are device-writable (WRITE flag).
                            let mut pos = byte_off;
                            for (daddr, dlen, dw) in &data_bufs {
                                if !*dw {
                                    continue;
                                }
                                let n = (*dlen) as usize;
                                if pos + n > blk.disk.len() {
                                    ok = false;
                                    break;
                                }
                                if let Some(dst) = ram_slice_mut(ram, *daddr, n) {
                                    dst.copy_from_slice(&blk.disk[pos..pos + n]);
                                } else {
                                    ok = false;
                                    break;
                                }
                                pos += n;
                            }
                        }
                        1 => {
                            // WRITE: copy guest data buffers -> disk.
                            let mut pos = byte_off;
                            for (daddr, dlen, dw) in &data_bufs {
                                if *dw {
                                    continue;
                                }
                                let n = (*dlen) as usize;
                                if let Some(src) = ram_slice(ram, *daddr, n) {
                                    if pos + n > blk.disk.len() {
                                        blk.disk.resize(pos + n, 0);
                                    }
                                    blk.disk[pos..pos + n].copy_from_slice(src);
                                } else {
                                    ok = false;
                                    break;
                                }
                                pos += n;
                            }
                            blk.capacity_sectors = (blk.disk.len() / 512) as u64;
                        }
                        4 => { /* FLUSH: nothing to do, image is in memory */ }
                        _ => {
                            ok = false;
                        }
                    }
                    if let Some((saddr, _slen, _)) = status_buf {
                        if let Some(dst) = ram_slice_mut(ram, saddr, 1) {
                            dst[0] = if ok { 0 } else { 1 };
                        }
                    }
                    // The used length is the bytes the device *wrote*
                    // into the chain (spec §2.6.8): the
                    // device-writable descriptors only (the data
                    // buffer on a read, plus the status byte) — not
                    // the readable request header. The guest checks
                    // `elem.len == buf_len + 1` on reads and `== 1`
                    // on writes/flush, so summing the whole chain
                    // made every request fail DeviceStatus.
                    total_len = chain
                        .iter()
                        .filter(|(_, _, w)| *w)
                        .map(|(_, l, _)| *l)
                        .sum();
                }
            }
        }
        let id = head as u32;
        // Borrow dance: q was borrowed via mmio.queues[0] above through
        // the blk borrow; re-borrow the queue to push the used entry.
        mmio.queues[0].push_used(ram, id, total_len);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        // Refresh avail_idx in case the guest added more while we worked.
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
}

/// Process the virtio-gpu control queue (queue 0).
pub fn process_gpu_queue(ram: &mut [u8], mmio: &mut VirtioMmio) {
    // Take the GPU state out briefly so we can use it while also
    // accessing the queue through mmio.
    let Some(mut gpu) = mmio.gpu.take() else {
        return;
    };

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        mmio.gpu = Some(gpu);
        return;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => {
            mmio.gpu = Some(gpu);
            return;
        }
    };
    while mmio.queues[0].last_avail_idx != avail_idx {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        let mut total_len = 0u32;
        if let Some((addr, len, writable)) = chain.first().copied() {
            if !writable && len >= 24 {
                let hdr = match ram_slice(ram, addr, 24) {
                    Some(h) => h.to_vec(),
                    None => Vec::new(),
                };
                if hdr.len() == 24 {
                    let cmd = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                    let flags = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let fence = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                    let ctx = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
                    let _ = (flags, fence, ctx);
                    // Response buffer: first writable descriptor.
                    let resp = chain.iter().find(|(_, _, w)| *w).copied();
                    total_len = handle_gpu_cmd(&mut gpu, ram, &chain, cmd, resp);
                }
            }
        }
        mmio.queues[0].push_used(ram, head as u32, total_len);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
    mmio.gpu = Some(gpu);
}

fn gpu_resp(ram: &mut [u8], resp: Option<(u64, u32, bool)>, resp_type: u32) -> u32 {
    if let Some((addr, len, _)) = resp {
        if len as usize >= 24 {
            if let Some(dst) = ram_slice_mut(ram, addr, 24) {
                dst[0..4].copy_from_slice(&resp_type.to_le_bytes());
                // flags, fence_id, ctx_id, ring_idx, padding = 0
                for b in dst.iter_mut().take(24).skip(4) {
                    *b = 0;
                }
                return 24;
            }
        }
    }
    0
}

fn handle_gpu_cmd(
    gpu: &mut VirtioGpuState,
    ram: &mut [u8],
    chain: &[(u64, u32, bool)],
    cmd: u32,
    resp: Option<(u64, u32, bool)>,
) -> u32 {
    let first = chain.first().copied();
    let read_cmd_bytes = |off: usize, n: usize| -> Vec<u8> {
        if let Some((addr, len, _)) = first {
            if (len as usize) >= off + n {
                if let Some(s) = ram_slice(ram, addr + off as u64, n) {
                    return s.to_vec();
                }
            }
        }
        Vec::new()
    };
    match cmd {
        VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
            // Response (spec §5.7.6): header (24) + num_scanouts
            // u32 + flags u32 + 16 display entries of 24 bytes
            // (rect x,y,w,h + enabled + flags) = 416 bytes.
            // Entry 0 is the scanout; entries 1..16 are disabled
            // zeros. (The old code wrote one 48-byte entry at the
            // wrong offsets — the guest reads entry 0 at offset
            // 32 and requires all 416 used bytes.)
            if let Some((addr, len, _)) = resp {
                if len as usize >= 416 {
                    if let Some(dst) = ram_slice_mut(ram, addr, 416) {
                        for b in dst.iter_mut() {
                            *b = 0;
                        }
                        dst[0..4].copy_from_slice(&VIRTIO_GPU_RESP_OK_DISPLAY_INFO.to_le_bytes());
                        dst[24..28].copy_from_slice(&1u32.to_le_bytes()); // num_scanouts
                                                                          // Entry 0 at 32: rect x=0, y=0, w, h; enabled.
                        dst[40..44].copy_from_slice(&gpu.scanout_width.to_le_bytes());
                        dst[44..48].copy_from_slice(&gpu.scanout_height.to_le_bytes());
                        dst[48..52].copy_from_slice(&1u32.to_le_bytes()); // enabled
                        return 416;
                    }
                }
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
            // Request after the 24-byte header: resource_id, format,
            // width, height = 16 bytes.
            let b = read_cmd_bytes(24, 16);
            if b.len() == 16 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let format = u32::from_le_bytes(b[4..8].try_into().unwrap());
                let width = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let height = u32::from_le_bytes(b[12..16].try_into().unwrap());
                let res = GpuResource {
                    width,
                    height,
                    format,
                    pixels: vec![0; (width as usize) * (height as usize) * 4],
                    ..Default::default()
                };
                gpu.resources.insert(rid, res);
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_UNREF => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                gpu.resources.remove(&rid);
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_SET_SCANOUT => {
            let b = read_cmd_bytes(24, 24);
            if b.len() == 24 {
                // rect x,y,w,h at 24, scanout_id at 40, resource_id at 44.
                let w = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let h = u32::from_le_bytes(b[12..16].try_into().unwrap());
                let rid = u32::from_le_bytes(b[20..24].try_into().unwrap());
                gpu.scanout_resource = rid;
                gpu.scanout_width = w;
                gpu.scanout_height = h;
                gpu.scanout_pixels = vec![0; (w as usize) * (h as usize) * 4];
                gpu.has_scanout = true;
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let nr = u32::from_le_bytes(b[4..8].try_into().unwrap());
                // Entries follow in the second readable descriptor:
                // (addr u64, length u32, padding u32) * nr.
                let mut entries = Vec::new();
                if let Some((addr, _, _)) = chain.get(1).copied() {
                    for i in 0..nr {
                        let off = addr + (i as u64) * 16;
                        if let Some(e) = ram_slice(ram, off, 16) {
                            let a = u64::from_le_bytes(e[0..8].try_into().unwrap());
                            let l = u32::from_le_bytes(e[8..12].try_into().unwrap());
                            entries.push((a, l));
                        }
                    }
                }
                if let Some(res) = gpu.resources.get_mut(&rid) {
                    res.backing = entries;
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                if let Some(res) = gpu.resources.get_mut(&rid) {
                    res.backing.clear();
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
            let b = read_cmd_bytes(24, 28);
            if b.len() == 28 {
                // Layout after the 24-byte header: rect x,y,w,h (16),
                // offset u64 (8), resource_id u32 (4), padding u32.
                let rid = u32::from_le_bytes(b[24..28].try_into().unwrap());
                let rx = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let ry = u32::from_le_bytes(b[4..8].try_into().unwrap());
                let rw = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let rh = u32::from_le_bytes(b[12..16].try_into().unwrap());
                if let Some(res) = gpu.resources.get(&rid) {
                    // Copy from guest backing pages into the resource pixels.
                    let mut pixels = res.pixels.clone();
                    let mut src_pos = 0usize;
                    for (addr, len) in &res.backing {
                        if let Some(src) = ram_slice(ram, *addr, *len as usize) {
                            let n = (*len as usize).min(pixels.len().saturating_sub(src_pos));
                            pixels[src_pos..src_pos + n].copy_from_slice(&src[..n]);
                            src_pos += n;
                        }
                    }
                    // If this resource is the scanout, copy the rect into
                    // the scanout frame (clamped).
                    if rid == gpu.scanout_resource && gpu.has_scanout {
                        let sw = gpu.scanout_width as usize;
                        for y in 0..rh as usize {
                            let sy = ry as usize + y;
                            if sy >= res.height as usize {
                                break;
                            }
                            if sy >= gpu.scanout_height as usize {
                                break;
                            }
                            for x in 0..rw as usize {
                                let sx = rx as usize + x;
                                if sx >= res.width as usize || sx >= sw {
                                    break;
                                }
                                let sp = (sy * res.width as usize + sx) * 4;
                                let dp = (sy * sw + sx) * 4;
                                if sp + 4 <= pixels.len() && dp + 4 <= gpu.scanout_pixels.len() {
                                    gpu.scanout_pixels[dp..dp + 4]
                                        .copy_from_slice(&pixels[sp..sp + 4]);
                                }
                            }
                        }
                    }
                    if let Some(res) = gpu.resources.get_mut(&rid) {
                        res.pixels = pixels;
                    }
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
            // Flush is a no-op for us: TRANSFER_TO_HOST_2D already updated
            // the scanout frame.
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA)
        }
        _ => gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC),
    }
}

/// Deliver pending virtio-input events to the guest's event queue (queue 0).
/// Returns the number of events delivered.
pub fn process_input_queue(ram: &mut [u8], mmio: &mut VirtioMmio) -> usize {
    let Some(input) = &mut mmio.input else {
        return 0;
    };
    if input.pending.is_empty() {
        return 0;
    }

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        return 0;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return 0,
    };
    let mut delivered = 0;
    while mmio.queues[0].last_avail_idx != avail_idx && !input.pending.is_empty() {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        // Write one event (8 bytes) into the first writable buffer.
        let mut wrote = false;
        for (addr, len, writable) in &chain {
            if *writable && *len >= 8 {
                if let Some(ev) = input.pending.pop_front() {
                    if let Some(dst) = ram_slice_mut(ram, *addr, 8) {
                        dst.copy_from_slice(&ev.to_bytes());
                        wrote = true;
                        delivered += 1;
                    }
                }
                break;
            }
        }
        if !wrote {
            break;
        }
        mmio.queues[0].push_used(ram, head as u32, 8);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
    }
    delivered
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small RAM arena for queue tests, with helpers to lay out a
    /// descriptor table / avail ring / used ring and a one-buffer chain.
    struct QueueHarness {
        ram: Vec<u8>,
        mmio: VirtioMmio,
        /// Next avail-ring index to publish (each submitted command
        /// must use a fresh index, or the device sees nothing new).
        avail_next: u16,
        desc_base: u64,
        avail_base: u64,
        used_base: u64,
    }

    impl QueueHarness {
        // Layout (guest physical): desc table 0x80001000, avail
        // 0x80002000, used 0x80003000, buffers from 0x80004000.
        fn new(kind: VirtioDeviceKind) -> Self {
            let mut mmio = VirtioMmio::new(kind);
            mmio.queues[0].desc_addr = crate::RAM_BASE + 0x1000;
            mmio.queues[0].avail_addr = crate::RAM_BASE + 0x2000;
            mmio.queues[0].used_addr = crate::RAM_BASE + 0x3000;
            mmio.queues[0].ready = true;
            Self {
                ram: vec![0; 0x10000],
                mmio,
                avail_next: 0,
                desc_base: crate::RAM_BASE + 0x1000,
                avail_base: crate::RAM_BASE + 0x2000,
                used_base: crate::RAM_BASE + 0x3000,
            }
        }

        /// Program queue 0 the legacy way (QueueSel/QueueNum/
        /// QueueAlign/GuestPageSize/QueuePFN), as RustOS's
        /// `setup_queue_legacy` does. The block is RAM+0x4000; the
        /// harness's ring offsets follow the derived addresses.
        fn legacy_setup(&mut self, num: u16) {
            let block = crate::RAM_BASE + 0x4000;
            self.mmio.write(0x030, 0);
            self.mmio.write(0x038, num as u32);
            self.mmio.write(0x03c, 4096);
            self.mmio.write(0x028, 4096);
            self.mmio.write(0x040, (block >> 12) as u32);
            assert!(self.mmio.queues[0].ready);
            self.desc_base = block;
            self.avail_base = block + (num as u64) * 16;
            self.used_base = block + legacy_used_offset(num) as u64;
        }

        fn off(pa: u64) -> usize {
            (pa - crate::RAM_BASE) as usize
        }

        /// Publish `head` as the next available descriptor.
        fn submit(&mut self, head: u16) {
            let idx = self.avail_next;
            self.avail_next = self.avail_next.wrapping_add(1);
            self.set_avail(idx, head);
        }

        fn set_desc(&mut self, idx: u16, addr: u64, len: u32, flags: u16, next: u16) {
            let off = Self::off(self.desc_base) + idx as usize * 16;
            self.ram[off..off + 8].copy_from_slice(&addr.to_le_bytes());
            self.ram[off + 8..off + 12].copy_from_slice(&len.to_le_bytes());
            self.ram[off + 12..off + 14].copy_from_slice(&flags.to_le_bytes());
            self.ram[off + 14..off + 16].copy_from_slice(&next.to_le_bytes());
        }

        fn set_avail(&mut self, idx: u16, head: u16) {
            // avail ring: flags u16, idx u16, ring[] u16.
            let off = Self::off(self.avail_base);
            self.ram[off + 2..off + 4].copy_from_slice(&(idx + 1).to_le_bytes());
            self.ram[off + 4 + (idx as usize % 256) * 2..off + 6 + (idx as usize % 256) * 2]
                .copy_from_slice(&head.to_le_bytes());
        }

        fn used_entry(&self, slot: usize) -> (u32, u32) {
            let off = Self::off(self.used_base) + 4 + slot * 8;
            (
                u32::from_le_bytes(self.ram[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(self.ram[off + 4..off + 8].try_into().unwrap()),
            )
        }

        fn used_idx(&self) -> u16 {
            let off = Self::off(self.used_base);
            u16::from_le_bytes([self.ram[off + 2], self.ram[off + 3]])
        }
    }

    const BUF: u64 = crate::RAM_BASE + 0x4000;

    #[test]
    fn transport_registers_identify_the_device() {
        // Legacy is the default: version 1, like QEMU on Joel's box.
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        assert_eq!(blk.read(0x000), VIRTIO_MAGIC);
        assert_eq!(blk.read(0x004), VIRTIO_VERSION_LEGACY);
        assert_eq!(blk.read(0x008), 2);
        let mut gpu = VirtioMmio::new(VirtioDeviceKind::Gpu);
        assert_eq!(gpu.read(0x008), 16);
        let mut input = VirtioMmio::new(VirtioDeviceKind::Input);
        assert_eq!(input.read(0x008), 18);
        // QueueNumMax is the device's max, not the programmed size.
        blk.write(0x030, 0);
        blk.write(0x038, 128);
        assert_eq!(blk.read(0x038), 128);
        assert_eq!(blk.read(0x034), VIRTIO_QUEUE_NUM_MAX as u32);
        // QueueAlign round-trips; QueueReady is meaningless in
        // legacy mode (queues activate through QueuePFN).
        blk.write(0x03c, 4096);
        assert_eq!(blk.read(0x03c), 4096);
        assert_eq!(blk.read(0x044), 0);
        // Status lives at 0x070 now; write of 0 resets the device.
        blk.write(0x070, 0xf);
        assert_eq!(blk.status, 0xf);
        blk.write(0x070, 0);
        assert_eq!(blk.status, 0);
        // A reset restores the legacy defaults; the page
        // shift/size were never written here, so they stay 0. (A
        // GuestPageSize written before a reset SURVIVES it — see
        // the Linux legacy-blk test in system.rs — because QEMU's
        // soft reset leaves the transport registers alone.)
        assert_eq!(blk.guest_page_shift, 0);
        assert_eq!(blk.guest_page_size, 0);
        // Modern mode: version 2, VERSION_1 offered in the high bank.
        let mut modern = VirtioMmio::new_modern(VirtioDeviceKind::Block);
        assert_eq!(modern.read(0x004), VIRTIO_VERSION_MODERN);
        modern.write(0x014, 1);
        assert_eq!(modern.read(0x010), 1); // VERSION_1 is bit 32
        modern.write(0x014, 0);
        assert_eq!(modern.read(0x010), 1 << 9); // FLUSH is bit 9
                                                // QueueReady round-trips in modern mode.
        modern.write(0x030, 0);
        modern.write(0x044, 1);
        assert_eq!(modern.read(0x044), 1);
        // Legacy blk offers FLUSH but not VERSION_1.
        let mut legacy_blk = VirtioMmio::new(VirtioDeviceKind::Block);
        legacy_blk.write(0x014, 1);
        assert_eq!(legacy_blk.read(0x010), 0);
        legacy_blk.write(0x014, 0);
        assert_eq!(legacy_blk.read(0x010), 1 << 9);
    }

    #[test]
    fn legacy_used_offset_matches_the_driver() {
        // Same formula as RustOS's legacy_used_offset: the device
        // and the driver must derive the same used-ring address
        // from the block's PFN.
        assert_eq!(legacy_used_offset(16), 4096);
        assert_eq!(legacy_used_offset(64), 4096);
        assert_eq!(legacy_used_offset(8), 4096);
        assert_eq!(legacy_used_offset(256), 8192);
    }

    #[test]
    fn legacy_queue_pfn_programs_desc_avail_used() {
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        // RustOS's setup_queue_legacy(0, 16, block): QueueSel,
        // QueueNum, QueueAlign, GuestPageSize, QueuePFN.
        blk.write(0x030, 0);
        blk.write(0x038, 16);
        blk.write(0x03c, 4096);
        assert_eq!(blk.read(0x028), 0); // not yet written
        blk.write(0x028, 4096);
        assert_eq!(blk.read(0x028), 4096);
        assert_eq!(blk.guest_page_shift, 12);
        let block = crate::RAM_BASE + 0x4000;
        blk.write(0x040, (block >> 12) as u32);
        let q = &blk.queues[0];
        assert!(q.ready);
        assert_eq!(q.desc_addr, block);
        assert_eq!(q.avail_addr, block + 16 * 16);
        assert_eq!(q.used_addr, block + 4096);
        // Without the GuestPageSize write the PFN is used raw
        // (QEMU's behaviour when the driver skips it — boot19's
        // timeouts: the queue lands at the raw PFN).
        let mut blk2 = VirtioMmio::new(VirtioDeviceKind::Block);
        blk2.write(0x030, 0);
        blk2.write(0x038, 16);
        blk2.write(0x040, (block >> 12) as u32);
        assert_eq!(blk2.queues[0].desc_addr, block >> 12);
    }

    #[test]
    fn blk_read_and_write_round_trip() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        // Request: header (desc 0) + data (desc 1, writable) + status
        // (desc 2, writable). Header: type READ (0), sector 2.
        // Buffers must not overlap: data spans 0x4100..0x4300, so the
        // status byte lives at 0x4300, not inside the data buffer.
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.ram[QueueHarness::off(hdr)..QueueHarness::off(hdr) + 16].copy_from_slice(&{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(h.ram[QueueHarness::off(status)], 0); // status OK
        assert!(
            h.ram[QueueHarness::off(data)..QueueHarness::off(data) + 512]
                .iter()
                .all(|&b| b == 0xaa)
        );
        // Used length is the bytes the device *wrote* (spec §2.6.8):
        // the data buffer plus the status byte — not the readable
        // request header (the old code summed the whole chain,
        // 16 + 512 + 1, and the guest rejected every request).
        assert_eq!(h.used_entry(0), (0, 512 + 1));
        assert_eq!(h.used_idx(), 1);
        assert_eq!(h.mmio.interrupt_status & 1, 1);

        // Now a WRITE to sector 1: data buffer is readable.
        let hdr2 = BUF + 0x400;
        let data2 = BUF + 0x500;
        let status2 = BUF + 0x700;
        for (i, b) in h.ram[QueueHarness::off(data2)..QueueHarness::off(data2) + 512]
            .iter_mut()
            .enumerate()
        {
            *b = (i & 0xff) as u8;
        }
        h.ram[QueueHarness::off(hdr2)..QueueHarness::off(hdr2) + 16].copy_from_slice(&{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&1u32.to_le_bytes());
            b[8..16].copy_from_slice(&1u64.to_le_bytes());
            b
        });
        h.set_desc(3, hdr2, 16, VIRTQ_DESC_F_NEXT, 4);
        h.set_desc(4, data2, 512, VIRTQ_DESC_F_NEXT, 5);
        h.set_desc(5, status2, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(3);
        process_blk_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(h.ram[QueueHarness::off(status2)], 0);
        let disk = &h.mmio.blk.as_ref().unwrap().disk;
        assert_eq!(disk[512], 0);
        assert_eq!(disk[512 + 511], 255);
        // A write: the device wrote only the status byte.
        assert_eq!(h.used_entry(1), (3, 1));
        assert_eq!(h.used_idx(), 2);
    }

    #[test]
    fn blk_read_past_end_fails_with_status() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0; 512]);
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.ram[QueueHarness::off(hdr)..QueueHarness::off(hdr) + 16].copy_from_slice(&{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&5u64.to_le_bytes()); // sector 5: past end
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(h.ram[QueueHarness::off(status)], 1);
    }

    /// Build a GPU command chain: desc 0 = request buffer, desc 1 =
    /// response buffer (writable). Returns the response buffer address.
    fn gpu_cmd(h: &mut QueueHarness, req: &[u8], resp_len: u32) -> u64 {
        let req_addr = BUF;
        let resp_addr = BUF + 0x1000;
        h.ram[QueueHarness::off(req_addr)..QueueHarness::off(req_addr) + req.len()]
            .copy_from_slice(req);
        h.set_desc(0, req_addr, req.len() as u32, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, resp_addr, resp_len, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        resp_addr
    }

    fn gpu_hdr(cmd: u32) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&cmd.to_le_bytes());
        b
    }

    #[test]
    fn gpu_2d_create_scanout_transfer() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Gpu);
        // CREATE_2D: resource 7, format 1 (BGRX), 4x2.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_2D).to_vec();
        req.extend_from_slice(&7u32.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&4u32.to_le_bytes());
        req.extend_from_slice(&2u32.to_le_bytes());
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp)..QueueHarness::off(resp) + 4]
                    .try_into()
                    .unwrap()
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert!(h.mmio.gpu.as_ref().unwrap().resources.contains_key(&7));

        // SET_SCANOUT: rect 4x2, resource 7.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_SET_SCANOUT).to_vec();
        req.extend_from_slice(&0u32.to_le_bytes()); // rect x
        req.extend_from_slice(&0u32.to_le_bytes()); // rect y
        req.extend_from_slice(&4u32.to_le_bytes()); // rect w
        req.extend_from_slice(&2u32.to_le_bytes()); // rect h
        req.extend_from_slice(&0u32.to_le_bytes()); // scanout id
        req.extend_from_slice(&7u32.to_le_bytes()); // resource id
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp)..QueueHarness::off(resp) + 4]
                    .try_into()
                    .unwrap()
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let gpu = h.mmio.gpu.as_ref().unwrap();
        assert!(gpu.has_scanout);
        assert_eq!(gpu.scanout_width, 4);
        assert_eq!(gpu.scanout_height, 2);

        // ATTACH_BACKING: resource 7, 1 entry -> a 4x2x4 = 32-byte page.
        let backing = BUF + 0x2000;
        for (i, b) in h.ram[QueueHarness::off(backing)..QueueHarness::off(backing) + 32]
            .iter_mut()
            .enumerate()
        {
            *b = (i + 1) as u8;
        }
        let entries = BUF + 0x3000;
        h.ram[QueueHarness::off(entries)..QueueHarness::off(entries) + 8]
            .copy_from_slice(&backing.to_le_bytes());
        h.ram[QueueHarness::off(entries) + 8..QueueHarness::off(entries) + 12]
            .copy_from_slice(&32u32.to_le_bytes());
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING).to_vec();
        req.extend_from_slice(&7u32.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        // Second descriptor: the entries array.
        let req_addr = BUF;
        h.ram[QueueHarness::off(req_addr)..QueueHarness::off(req_addr) + req.len()]
            .copy_from_slice(&req);
        h.set_desc(0, req_addr, req.len() as u32, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, entries, 16, VIRTQ_DESC_F_NEXT, 2);
        let resp_addr = BUF + 0x1000;
        h.set_desc(2, resp_addr, 24, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp_addr)..QueueHarness::off(resp_addr) + 4]
                    .try_into()
                    .unwrap()
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );

        // TRANSFER_TO_HOST_2D: rect 4x2, resource 7.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D).to_vec();
        req.extend_from_slice(&0u32.to_le_bytes()); // x
        req.extend_from_slice(&0u32.to_le_bytes()); // y
        req.extend_from_slice(&4u32.to_le_bytes()); // w
        req.extend_from_slice(&2u32.to_le_bytes()); // h
        req.extend_from_slice(&0u64.to_le_bytes()); // offset
        req.extend_from_slice(&7u32.to_le_bytes()); // resource id
        req.extend_from_slice(&0u32.to_le_bytes()); // padding
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp)..QueueHarness::off(resp) + 4]
                    .try_into()
                    .unwrap()
            ),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let gpu = h.mmio.gpu.as_ref().unwrap();
        assert_eq!(gpu.scanout_pixels[0], 1);
        assert_eq!(gpu.scanout_pixels[31], 32);
    }

    #[test]
    fn gpu_display_info_and_3d_rejected() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Gpu);
        // GET_DISPLAY_INFO: 416-byte response (spec §5.7.6:
        // header + num_scanouts + flags + 16 entries of 24).
        let req = gpu_hdr(VIRTIO_GPU_CMD_GET_DISPLAY_INFO).to_vec();
        let resp = gpu_cmd(&mut h, &req, 416);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        let rtype = u32::from_le_bytes(
            h.ram[QueueHarness::off(resp)..QueueHarness::off(resp) + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(rtype, VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp) + 24..QueueHarness::off(resp) + 28]
                    .try_into()
                    .unwrap()
            ),
            1 // num_scanouts
        );
        // Entry 0 at offset 32: rect x, y, w, h, enabled, flags.
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp) + 40..QueueHarness::off(resp) + 44]
                    .try_into()
                    .unwrap()
            ),
            1024
        );
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp) + 44..QueueHarness::off(resp) + 48]
                    .try_into()
                    .unwrap()
            ),
            768
        );
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp) + 48..QueueHarness::off(resp) + 52]
                    .try_into()
                    .unwrap()
            ),
            1 // enabled
        );
        assert_eq!(h.used_entry(0).1, 416); // used length is the full response
                                            // An unknown / 3D command returns ERR_UNSPEC.
        let req = gpu_hdr(0x200).to_vec(); // VIRTIO_GPU_CMD_CTX_CREATE
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(
                h.ram[QueueHarness::off(resp)..QueueHarness::off(resp) + 4]
                    .try_into()
                    .unwrap()
            ),
            VIRTIO_GPU_RESP_ERR_UNSPEC
        );
    }

    #[test]
    fn input_events_delivered_to_guest_queue() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Input);
        h.mmio
            .input
            .as_mut()
            .unwrap()
            .push(InputEvent::key(30, true)); // KEY_A press
        h.mmio.input.as_mut().unwrap().push(InputEvent::touch(true)); // BTN_TOUCH 330
                                                                      // Two writable buffers, one per event.
        let buf0 = BUF;
        let buf1 = BUF + 0x100;
        h.set_desc(0, buf0, 8, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, buf1, 8, VIRTQ_DESC_F_WRITE, 0);
        h.set_avail(0, 0);
        // avail idx must cover both buffers: two entries in the ring.
        let off = QueueHarness::off(crate::RAM_BASE + 0x2000);
        h.ram[off + 2..off + 4].copy_from_slice(&2u16.to_le_bytes());
        h.ram[off + 6..off + 8].copy_from_slice(&1u16.to_le_bytes());
        let n = process_input_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(n, 2);
        let ev0 = &h.ram[QueueHarness::off(buf0)..QueueHarness::off(buf0) + 8];
        assert_eq!(u16::from_le_bytes([ev0[0], ev0[1]]), 1); // EV_KEY
        assert_eq!(u16::from_le_bytes([ev0[2], ev0[3]]), 30);
        assert_eq!(i32::from_le_bytes(ev0[4..8].try_into().unwrap()), 1);
        let ev1 = &h.ram[QueueHarness::off(buf1)..QueueHarness::off(buf1) + 8];
        assert_eq!(u16::from_le_bytes([ev1[2], ev1[3]]), 330); // BTN_TOUCH
        assert_eq!(h.used_idx(), 2);
        assert!(h.mmio.input.as_ref().unwrap().pending.is_empty());
    }

    #[test]
    fn blk_disk_survives_a_device_reset() {
        // The guest's init reset (Status = 0) is the first step of
        // every driver's bring-up: it must clear negotiated state
        // without unmounting the disk. Before this fix the reset
        // recreated the block state empty, so the capacity read
        // back 0 and every read failed OutOfRange.
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        blk.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        assert_eq!(blk.blk.as_ref().unwrap().capacity_sectors, 4);
        blk.write(0x070, 0); // Status = 0: reset
        assert_eq!(blk.status, 0);
        assert_eq!(blk.blk.as_ref().unwrap().capacity_sectors, 4);
        assert_eq!(blk.blk.as_ref().unwrap().disk.len(), 512 * 4);
        assert!(blk.blk.as_ref().unwrap().disk.iter().all(|&b| b == 0xaa));
    }

    #[test]
    fn blk_read_round_trip_through_legacy_queue_setup() {
        // The same READ as blk_read_and_write_round_trip, but the
        // queue is programmed the legacy way (QueuePFN), as
        // RustOS's setup_queue_legacy does. Buffers live at
        // 0x8000+ so they cannot overlap the queue block at 0x4000.
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        h.legacy_setup(16);
        let hdr = crate::RAM_BASE + 0x8000;
        let data = hdr + 0x100;
        let status = hdr + 0x300;
        h.ram[QueueHarness::off(hdr)..QueueHarness::off(hdr) + 16].copy_from_slice(&{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(h.ram[QueueHarness::off(status)], 0); // status OK
        assert!(
            h.ram[QueueHarness::off(data)..QueueHarness::off(data) + 512]
                .iter()
                .all(|&b| b == 0xaa)
        );
        // Used length is the bytes the device wrote (data + status),
        // not the whole chain including the readable header.
        assert_eq!(h.used_entry(0), (0, 512 + 1));
        assert_eq!(h.used_idx(), 1);
        assert_eq!(h.mmio.interrupt_status & 1, 1);
    }

    #[test]
    fn blk_read_round_trip_through_modern_queue_setup() {
        // The same READ, programmed the modern way through the
        // registers (Desc/Avail/Used + QueueReady at the new
        // offsets), pinning the modern register map too.
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio = VirtioMmio::new_modern(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        h.mmio.write(0x030, 0);
        h.mmio.write(0x038, 16);
        h.mmio.write(0x080, (crate::RAM_BASE + 0x1000) as u32);
        h.mmio.write(0x084, 0);
        h.mmio.write(0x090, (crate::RAM_BASE + 0x2000) as u32);
        h.mmio.write(0x094, 0);
        h.mmio.write(0x0a0, (crate::RAM_BASE + 0x3000) as u32);
        h.mmio.write(0x0a4, 0);
        h.mmio.write(0x044, 1);
        assert!(h.mmio.queues[0].ready);
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.ram[QueueHarness::off(hdr)..QueueHarness::off(hdr) + 16].copy_from_slice(&{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&mut h.ram, &mut h.mmio);
        assert_eq!(h.ram[QueueHarness::off(status)], 0);
        assert!(
            h.ram[QueueHarness::off(data)..QueueHarness::off(data) + 512]
                .iter()
                .all(|&b| b == 0xaa)
        );
        assert_eq!(h.used_idx(), 1);
    }

    #[test]
    fn input_config_reports_a_keyboard() {
        let mut input = VirtioMmio::new(VirtioDeviceKind::Input);
        // ID_NAME: size 17, payload "rv64emu keyboard\0".
        input.write(0x100, 0x01);
        assert_eq!(input.read(0x100) & 0xff, 0x01);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 17);
        assert_eq!(&input.read(0x108).to_le_bytes(), b"rv64");
        assert_eq!(&input.read(0x10c).to_le_bytes(), b"emu ");
        // EV_KEY bitmap: 96 bytes, every key code advertised.
        input.write(0x100, 0x11 | (1 << 8));
        assert_eq!((input.read(0x100) >> 16) & 0xff, 96);
        assert_eq!(input.read(0x108), 0xffff_ffff);
        assert_eq!(input.read(0x108 + 92), 0xffff_ffff);
        // EV_SYN bitmap: one byte, bit 0 (SYN_REPORT).
        input.write(0x100, 0x11);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 1);
        assert_eq!(input.read(0x108) & 0xff, 0x01);
        // EV_ABS: nothing — a keyboard has no absolute axes, so
        // the guest classifies this as a keyboard, not a mouse.
        input.write(0x100, 0x11 | (3 << 8));
        assert_eq!((input.read(0x100) >> 16) & 0xff, 0);
        // Unknown selection: size 0.
        input.write(0x100, 0x42);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 0);
    }
}
