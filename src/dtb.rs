//! Minimal Flattened Device Tree (FDT) builder for booting a RISC-V
//! Linux kernel on this emulator's machine model.
//!
//! Produces a version-17 FDT with: root, `chosen` (bootargs +
//! linux,initrd-start/end), `memory@80000000`, `cpus` (one hart,
//! `rv64imafdc`, sv39), and `soc` with uart@10000000, virtio@10001000
//! (blk), virtio@10002000 (gpu), virtio@10003000 (input), clint@2000000
//! and plic@c000000. No external crates; the blob is built byte by byte.

#[derive(Default)]
pub struct DtbBuilder {
    struct_block: Vec<u8>,
    strings: Vec<u8>,
    string_offsets: Vec<(String, u32)>,
}

fn align4(v: &mut Vec<u8>) {
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
}

impl DtbBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn string_off(&mut self, name: &str) -> u32 {
        if let Some((_, off)) = self.string_offsets.iter().find(|(n, _)| n == name) {
            return *off;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(name.as_bytes());
        self.strings.push(0);
        self.string_offsets.push((name.to_string(), off));
        off
    }

    pub fn begin_node(&mut self, name: &str) {
        self.struct_block.extend_from_slice(&1u32.to_be_bytes()); // FDT_BEGIN_NODE
        self.struct_block.extend_from_slice(name.as_bytes());
        self.struct_block.push(0);
        align4(&mut self.struct_block);
    }

    pub fn end_node(&mut self) {
        self.struct_block.extend_from_slice(&2u32.to_be_bytes()); // FDT_END_NODE
    }

    pub fn prop_str(&mut self, name: &str, value: &str) {
        let off = self.string_off(name);
        let mut data = value.as_bytes().to_vec();
        data.push(0);
        self.prop(name, &data, off);
    }

    pub fn prop_str_list(&mut self, name: &str, values: &[&str]) {
        let off = self.string_off(name);
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(v.as_bytes());
            data.push(0);
        }
        self.prop(name, &data, off);
    }

    pub fn prop_u32(&mut self, name: &str, values: &[u32]) {
        let off = self.string_off(name);
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(&v.to_be_bytes());
        }
        self.prop(name, &data, off);
    }

    pub fn prop_u64(&mut self, name: &str, values: &[u64]) {
        let off = self.string_off(name);
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(&v.to_be_bytes());
        }
        self.prop(name, &data, off);
    }

    pub fn prop_empty(&mut self, name: &str) {
        let off = self.string_off(name);
        self.prop(name, &[], off);
    }

    fn prop(&mut self, _name: &str, data: &[u8], name_off: u32) {
        self.struct_block.extend_from_slice(&3u32.to_be_bytes()); // FDT_PROP
        self.struct_block
            .extend_from_slice(&(data.len() as u32).to_be_bytes());
        self.struct_block.extend_from_slice(&name_off.to_be_bytes());
        self.struct_block.extend_from_slice(data);
        align4(&mut self.struct_block);
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.struct_block.extend_from_slice(&9u32.to_be_bytes()); // FDT_END
                                                                  // Layout: header (40) | mem-reservation block (16, just the
                                                                  // (0,0) terminator) | struct block | strings block. The old code
                                                                  // omitted the reservation block but still claimed struct_off=40,
                                                                  // so every header field after totalsize was shifted by 8 bytes
                                                                  // and a strict parser could not find mmu-type (the kernel then
                                                                  // defaulted to Sv57 and the satp write was rejected).
        let header_size = 40usize;
        let rsvmap_off = header_size;
        let rsvmap_len = 16usize;
        let struct_off = rsvmap_off + rsvmap_len;
        let strings_off = struct_off + self.struct_block.len();
        let total = strings_off + self.strings.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0xd00dfeed_u32.to_be_bytes()); // magic
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(&(struct_off as u32).to_be_bytes());
        out.extend_from_slice(&(strings_off as u32).to_be_bytes());
        out.extend_from_slice(&(rsvmap_off as u32).to_be_bytes());
        out.extend_from_slice(&17u32.to_be_bytes()); // version
        out.extend_from_slice(&16u32.to_be_bytes()); // last compatible version
        out.extend_from_slice(&0u32.to_be_bytes()); // boot cpuid
        out.extend_from_slice(&(self.strings.len() as u32).to_be_bytes());
        out.extend_from_slice(&(self.struct_block.len() as u32).to_be_bytes());
        out.extend_from_slice(&0u64.to_be_bytes()); // rsvmap address (terminator)
        out.extend_from_slice(&0u64.to_be_bytes()); // rsvmap size (terminator)
        out.extend_from_slice(&self.struct_block);
        out.extend_from_slice(&self.strings);
        out
    }
}

/// Build a DTB for a Linux kernel boot.
///
/// * `ram_size` — RAM size in bytes (memory node).
/// * `bootargs` — kernel command line.
/// * `initrd` — (start, end) physical addresses of the initrd, if any.
pub fn build_dtb(ram_size: u64, bootargs: &str, initrd: Option<(u64, u64)>) -> Vec<u8> {
    let mut b = DtbBuilder::new();
    b.begin_node("");
    b.prop_u32("#address-cells", &[2]);
    b.prop_u32("#size-cells", &[2]);
    b.prop_str("compatible", "rv64emu,virt");
    b.prop_str("model", "rv64emu-virt");
    // chosen
    b.begin_node("chosen");
    b.prop_str("bootargs", bootargs);
    if let Some((start, end)) = initrd {
        b.prop_u64("linux,initrd-start", &[start]);
        b.prop_u64("linux,initrd-end", &[end]);
    }
    b.end_node();
    // memory
    b.begin_node("memory@80000000");
    b.prop_str("device_type", "memory");
    b.prop_u64("reg", &[0x8000_0000, ram_size]);
    b.end_node();
    // cpus
    b.begin_node("cpus");
    b.prop_u32("#address-cells", &[1]);
    b.prop_u32("#size-cells", &[0]);
    b.prop_u32("timebase-frequency", &[10_000_000]);
    b.begin_node("cpu@0");
    b.prop_str("device_type", "cpu");
    b.prop_str("compatible", "riscv");
    b.prop_str("riscv,isa", "rv64imafdc");
    b.prop_str("mmu-type", "riscv,sv39");
    b.prop_u32("reg", &[0]);
    b.prop_str("status", "okay");
    b.begin_node("interrupt-controller");
    b.prop_u32("#interrupt-cells", &[1]);
    b.prop_empty("interrupt-controller");
    b.prop_str("compatible", "riscv,cpu-intc");
    b.prop_u32("phandle", &[1]);
    b.end_node();
    b.end_node();
    b.end_node();
    // soc
    b.begin_node("soc");
    b.prop_u32("#address-cells", &[2]);
    b.prop_u32("#size-cells", &[2]);
    b.prop_str("compatible", "simple-bus");
    b.prop_empty("ranges");
    // uart
    b.begin_node("serial@10000000");
    b.prop_str("compatible", "ns16550a");
    b.prop_u64("reg", &[0x1000_0000, 0x100]);
    b.prop_u32("interrupts", &[10]);
    b.prop_u32("interrupt-parent", &[2]);
    b.prop_u32("clock-frequency", &[3686400]);
    b.end_node();
    // virtio blk
    b.begin_node("virtio@10001000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_1000, 0x1000]);
    b.prop_u32("interrupts", &[1]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio gpu
    b.begin_node("virtio@10002000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_2000, 0x1000]);
    b.prop_u32("interrupts", &[2]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio input
    b.begin_node("virtio@10003000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_3000, 0x1000]);
    b.prop_u32("interrupts", &[3]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // clint
    b.begin_node("clint@2000000");
    b.prop_str("compatible", "riscv,clint0");
    b.prop_u64("reg", &[0x200_0000, 0x10000]);
    b.prop_u32("interrupts-extended", &[1, 3, 1, 7]);
    b.end_node();
    // plic
    b.begin_node("interrupt-controller@c000000");
    b.prop_str("compatible", "riscv,plic0");
    b.prop_u64("reg", &[0xc00_0000, 0x4000000]);
    b.prop_u32("#interrupt-cells", &[1]);
    b.prop_empty("interrupt-controller");
    b.prop_u32("phandle", &[2]);
    b.prop_u32("riscv,ndev", &[31]);
    b.end_node();
    b.end_node(); // soc
    b.end_node(); // root
    b.finish()
}
