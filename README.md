# rv-devices

System-mode peripherals for `rv64-emu` (part of the `rv64-emu` workspace):
UART (NS16550A), CLINT, PLIC, virtio-MMIO block / GPU (2D) / input,
a simple framebuffer, SBI (legacy putchar/getchar, DBCN console, TIME,
BASE, HSM, IPI/RFNC), a hand-built DTB builder, and the `SystemBus` +
`SystemEmulator` that wire them to `rv-core` for bare-metal ELF and
Linux kernel boots.

Ported from the proven `rv64emu` core in `riscv-emulator-android`
(RV64GC, Sv39, devices, ELF + kernel boot already verified there).

## Addresses (QEMU `virt` layout)

| Device | Address |
|---|---|
| UART 16550A | 0x10000000 (IRQ 10 via PLIC) |
| CLINT | 0x02000000 (mtime/mtimecmp/MSIP, 10 MHz) |
| PLIC | 0x0C000000 |
| Simple framebuffer | regs 0x40000000, pixels 0x40010000 (1024x768 XRGB8888) |
| virtio-blk | 0x10001000 |
| virtio-gpu (2D) | 0x10002000 |
| virtio-input | 0x10003000 |

RAM lives at 0x80000000 (128 MiB). Virtio IRQs are not wired — guests
poll the used ring. The GPU is 2D only; single hart only.
