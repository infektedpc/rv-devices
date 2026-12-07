//! `rv-devices` — memory-mapped devices for `rv64-emu`.
//!
//! Machine model (QEMU `virt`-inspired, ported from the proven
//! core's `devices.rs` / `memory.rs`
//! (`riscv-emulator-android/crates/rv64emu/src/`)):
//!
//! * RAM at 0x8000_0000 (default 128 MiB)
//! * 16550 UART at 0x1000_0000 ([`uart`])
//! * CLINT at 0x0200_0000 (MSIP, MTIMECMP, MTIME) ([`clint`])
//! * PLIC at 0x0C00_0000 ([`plic`])
//! * Simple framebuffer at 0x4000_0000 (regs) / 0x4001_0000 (pixels)
//!   ([`fb`])
//! * virtio-MMIO slots at 0x1000_1000 (blk), 0x1000_2000 (gpu),
//!   0x1000_3000 (input) ([`virtio`])
//!
//! [`bus::SystemBus`] composes them into the physical bus
//! (implementing [`rv_core::MemoryBus`]) that the CPU's
//! [`rv_core::Sv39Memory`] translates through. [`sbi`] is the SBI
//! handler the system runner invokes for ECALLs from S/U-mode,
//! [`dtb`] builds the Linux device tree, and [`system`] is the
//! system-mode runner (bare-metal ELF boot + Linux kernel boot).

pub mod bus;
pub mod clint;
pub mod dtb;
pub mod fb;
pub mod plic;
pub mod sbi;
pub mod system;
pub mod uart;
pub mod virtio;

pub use bus::{HartState, SharedBus, SystemBus};
pub use clint::Clint;
pub use fb::{FbFormat, Framebuffer};
pub use plic::Plic;
pub use sbi::{handle_sbi, SystemCpu};
pub use system::{
    LoadError, LoadInfo, Segment, SystemEmulator, SystemOutcome, SystemRunOptions, SystemRunResult,
};
pub use uart::Uart;
pub use virtio::{InputEvent, VirtioDeviceKind, VirtioMmio};

/// Guest RAM base address.
pub const RAM_BASE: u64 = 0x8000_0000;
/// Default RAM size: 128 MiB.
pub const RAM_SIZE_DEFAULT: u64 = 128 * 1024 * 1024;
/// UART base address.
pub const UART_BASE: u64 = 0x1000_0000;
/// CLINT base address.
pub const CLINT_BASE: u64 = 0x0200_0000;
/// PLIC base address.
pub const PLIC_BASE: u64 = 0x0C00_0000;
/// Framebuffer register base address.
pub const FB_BASE: u64 = 0x4000_0000;
/// Framebuffer pixel buffer base address.
pub const FB_PIXEL_BASE: u64 = 0x4001_0000;
/// Maximum framebuffer pixels (1920x1080).
pub const FB_MAX_PIXELS: usize = 1920 * 1080;
/// Framebuffer pixel buffer end (exclusive).
pub const FB_PIXEL_END: u64 = FB_PIXEL_BASE + (FB_MAX_PIXELS * 4) as u64;
/// Virtio-MMIO slot 0 base address.
pub const VIRTIO_BASE: u64 = 0x1000_1000;
/// Virtio-MMIO slot size (0x1000 per slot, 4 slots).
pub const VIRTIO_SLOT_SIZE: u64 = 0x1000;
/// Where the generated DTB is placed: 1 MiB below the top of RAM.
pub const DTB_OFFSET_FROM_TOP: u64 = 1024 * 1024;
