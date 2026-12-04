//! 16550A UART (NS16550A-compatible, 8 registers).
//!
//! Ported from the proven core's `memory.rs` (`Uart`): THR/RBR,
//! IER, LCR (DLAB), MCR, LSR (THRE/TEMT always set, DR when input
//! waits), SCR, divisor latch. Output bytes go to `output` (drained
//! by the host); input bytes are pushed by the host with
//! [`Uart::push_input`]. New here: an optional host-stdout sink —
//! when `echo_stdout` is set, every output byte is also written to
//! the process stdout (the system runner enables this so guest UART
//! output reaches the terminal live).

use std::collections::VecDeque;
use std::io::Write;

/// 16550 UART register offsets.
pub const UART_RBR_THR: u64 = 0;
pub const UART_IER: u64 = 1;
pub const UART_IIR_FCR: u64 = 2;
pub const UART_LCR: u64 = 3;
pub const UART_MCR: u64 = 4;
pub const UART_LSR: u64 = 5;
pub const UART_MSR: u64 = 6;
pub const UART_SCR: u64 = 7;

/// Line Status Register bits.
pub const LSR_DR: u8 = 0x01; // data ready
pub const LSR_THRE: u8 = 0x20; // transmitter holding register empty
pub const LSR_TEMT: u8 = 0x40; // transmitter empty

#[derive(Default)]
pub struct Uart {
    pub ier: u8,
    pub lcr: u8,
    pub mcr: u8,
    pub scr: u8,
    pub divisor_latch: u16,
    pub input: VecDeque<u8>,
    /// Bytes written to THR by the guest (and by SBI putchar/DBCN).
    pub output: Vec<u8>,
    /// When true, every output byte is also written to host stdout.
    pub echo_stdout: bool,
}

impl Uart {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_input(&mut self, b: u8) {
        self.input.push_back(b);
    }

    pub fn push_input_str(&mut self, s: &str) {
        for b in s.bytes() {
            self.input.push_back(b);
        }
    }

    /// Record one output byte: into `output`, and to host stdout
    /// when the sink is enabled.
    pub fn push_output(&mut self, b: u8) {
        self.output.push(b);
        if self.echo_stdout {
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let _ = lock.write_all(&[b]);
            let _ = lock.flush();
        }
    }

    fn dlab(&self) -> bool {
        self.lcr & 0x80 != 0
    }

    pub fn read(&mut self, offset: u64) -> u8 {
        match offset {
            UART_RBR_THR => {
                if self.dlab() {
                    (self.divisor_latch & 0xff) as u8
                } else {
                    self.input.pop_front().unwrap_or(0)
                }
            }
            UART_IER => {
                if self.dlab() {
                    (self.divisor_latch >> 8) as u8
                } else {
                    self.ier
                }
            }
            UART_IIR_FCR => {
                // No interrupt pending, no FIFO: IIR = 0x01.
                0x01
            }
            UART_LCR => self.lcr,
            UART_MCR => self.mcr,
            UART_LSR => {
                let mut v = LSR_THRE | LSR_TEMT;
                if !self.input.is_empty() {
                    v |= LSR_DR;
                }
                v
            }
            UART_MSR => 0,
            UART_SCR => self.scr,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, value: u8) {
        match offset {
            UART_RBR_THR => {
                if self.dlab() {
                    self.divisor_latch = (self.divisor_latch & 0xff00) | value as u16;
                } else {
                    self.push_output(value);
                }
            }
            UART_IER => {
                if self.dlab() {
                    self.divisor_latch = (self.divisor_latch & 0x00ff) | ((value as u16) << 8);
                } else {
                    self.ier = value & 0x0f;
                }
            }
            UART_IIR_FCR => {}
            UART_LCR => self.lcr = value,
            UART_MCR => self.mcr = value,
            UART_MSR => {}
            UART_SCR => self.scr = value,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thr_write_captures_and_lsr_reports_thre() {
        let mut u = Uart::new();
        // THRE/TEMT are always set (transmitter never busy here).
        assert_eq!(u.read(UART_LSR), LSR_THRE | LSR_TEMT);
        u.write(UART_RBR_THR, b'A');
        assert_eq!(u.output, b"A");
        assert_eq!(u.read(UART_LSR), LSR_THRE | LSR_TEMT);
    }

    #[test]
    fn rbr_pops_input_and_lsr_dr_tracks_fifo() {
        let mut u = Uart::new();
        u.push_input_str("hi");
        assert_eq!(u.read(UART_LSR), LSR_THRE | LSR_TEMT | LSR_DR);
        assert_eq!(u.read(UART_RBR_THR), b'h');
        assert_eq!(u.read(UART_RBR_THR), b'i');
        assert_eq!(u.read(UART_LSR), LSR_THRE | LSR_TEMT);
        // Empty FIFO reads 0.
        assert_eq!(u.read(UART_RBR_THR), 0);
    }

    #[test]
    fn dlab_selects_divisor_latch() {
        let mut u = Uart::new();
        u.write(UART_LCR, 0x80); // DLAB = 1
        u.write(UART_RBR_THR, 0x34); // DLL
        u.write(UART_IER, 0x12); // DLM
        assert_eq!(u.divisor_latch, 0x1234);
        assert_eq!(u.read(UART_RBR_THR), 0x34);
        assert_eq!(u.read(UART_IER), 0x12);
        u.write(UART_LCR, 0x03); // DLAB = 0
        u.write(UART_IER, 0x05);
        assert_eq!(u.ier, 0x05);
        // IER keeps only the low 4 bits.
        u.write(UART_IER, 0xff);
        assert_eq!(u.ier, 0x0f);
    }

    #[test]
    fn scratch_and_mcr_round_trip() {
        let mut u = Uart::new();
        u.write(UART_SCR, 0xab);
        assert_eq!(u.read(UART_SCR), 0xab);
        u.write(UART_MCR, 0x0b);
        assert_eq!(u.read(UART_MCR), 0x0b);
        assert_eq!(u.read(UART_IIR_FCR), 0x01);
        assert_eq!(u.read(UART_MSR), 0);
    }
}
