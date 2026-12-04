//! Simple memory-mapped framebuffer.
//!
//! Ported from the proven core's `devices.rs` (`Framebuffer`):
//! registers at 0x4000_0000 (width, height, stride, format,
//! enabled), pixel buffer at 0x4001_0000 (XRGB8888, width*height*4
//! bytes, owned by the device, not guest RAM). Default 1024x768.
//! A bare-metal guest can draw by writing pixels; a GUI round reads
//! the same buffer.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FbFormat {
    Xrgb8888 = 0,
    Rgb565 = 1,
}

#[derive(Default)]
pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
    pub enabled: bool,
    pub pixels: Vec<u8>,
}

impl Framebuffer {
    pub fn new() -> Self {
        Self {
            width: 1024,
            height: 768,
            stride: 1024 * 4,
            format: 0,
            enabled: true,
            pixels: vec![0; 1024 * 768 * 4],
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.clamp(1, 1920);
        let h = height.clamp(1, 1080);
        self.width = w;
        self.height = h;
        self.stride = w * 4;
        self.pixels = vec![0; (w * h * 4) as usize];
    }

    pub fn read_reg(&self, offset: u64) -> u32 {
        match offset {
            0 => self.width,
            4 => self.height,
            8 => self.stride,
            12 => self.format,
            16 => self.enabled as u32,
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, offset: u64, value: u32) {
        match offset {
            0 => {
                let w = value.clamp(1, 1920);
                self.resize(w, self.height);
            }
            4 => {
                let h = value.clamp(1, 1080);
                self.resize(self.width, h);
            }
            8 => self.stride = value,
            12 => self.format = value,
            16 => self.enabled = value & 1 != 0,
            _ => {}
        }
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, argb: u32) {
        if x >= self.width || y >= self.height {
            return;
        }
        let off = ((y * self.width + x) * 4) as usize;
        if off + 4 <= self.pixels.len() {
            self.pixels[off..off + 4].copy_from_slice(&argb.to_le_bytes());
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> u32 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        let off = ((y * self.width + x) * 4) as usize;
        if off + 4 <= self.pixels.len() {
            u32::from_le_bytes([
                self.pixels[off],
                self.pixels[off + 1],
                self.pixels[off + 2],
                self.pixels[off + 3],
            ])
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_1024x768_xrgb() {
        let fb = Framebuffer::new();
        assert_eq!(fb.width, 1024);
        assert_eq!(fb.height, 768);
        assert_eq!(fb.stride, 1024 * 4);
        assert_eq!(fb.format, FbFormat::Xrgb8888 as u32);
        assert!(fb.enabled);
        assert_eq!(fb.pixels.len(), 1024 * 768 * 4);
        assert_eq!(fb.read_reg(0), 1024);
        assert_eq!(fb.read_reg(4), 768);
        assert_eq!(fb.read_reg(16), 1);
    }

    #[test]
    fn pixel_round_trip_and_bounds() {
        let mut fb = Framebuffer::new();
        fb.set_pixel(10, 20, 0x1122_3344);
        assert_eq!(fb.pixel(10, 20), 0x1122_3344);
        // Out of bounds is a no-op / reads 0.
        fb.set_pixel(2000, 20, 0xdead);
        fb.set_pixel(10, 900, 0xdead);
        assert_eq!(fb.pixel(2000, 20), 0);
        assert_eq!(fb.pixel(10, 900), 0);
        assert_eq!(fb.pixel(10, 20), 0x1122_3344);
    }

    #[test]
    fn resize_via_registers_clamps() {
        let mut fb = Framebuffer::new();
        fb.write_reg(0, 800);
        fb.write_reg(4, 600);
        assert_eq!(fb.width, 800);
        assert_eq!(fb.height, 600);
        assert_eq!(fb.pixels.len(), 800 * 600 * 4);
        // Clamped to the 1920x1080 maximum (and 1 minimum).
        fb.write_reg(0, 5000);
        fb.write_reg(4, 0);
        assert_eq!(fb.width, 1920);
        assert_eq!(fb.height, 1);
        fb.write_reg(16, 0);
        assert!(!fb.enabled);
        assert_eq!(fb.read_reg(16), 0);
    }
}
