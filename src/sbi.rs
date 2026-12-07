//! SBI (Supervisor Binary Interface) handler.
//!
//! Ported from the proven core's `Cpu::handle_sbi`
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`). The
//! machine-mode firmware is not a guest program here: an ECALL from
//! S-mode traps to M with mtvec=0, the system runner intercepts the
//! `StepOutcome::Ecall` and calls [`handle_sbi`], then returns past
//! the ECALL with `Cpu::return_from_ecall`. (A delegated ECALL-U
//! never reaches M — it is a syscall to the S-mode kernel, and the
//! runner leaves it alone; see `SystemEmulator::run`.)
//!
//! Handled extensions: legacy putchar (0x01) / getchar (0x02), DBCN
//! (0x4442434E: write/read/write-byte), TIME set_timer
//! (0x54494D45), BASE (0x10: spec version 2.0, impl id, probe),
//! HSM hart_get_status, IPI/RFNC no-op returning 0. Unknown EIDs
//! and fids return SBI_ERR_NOT_SUPPORTED (-2) in a0 (a1 = 0), never
//! trap. DBCN console reads/writes go through the CPU's bus, so
//! they translate under Sv39 like any other guest access.

use rv_core::{
    Cpu, MemoryBus, PrivilegeMode, Sv39Memory, CSR_MSTATUS, MIP_STIP, MSTATUS_MPP_MASK,
    MSTATUS_MPP_SHIFT,
};

use crate::bus::{HartState, SharedBus};

pub const SBI_LEGACY_PUTCHAR: u64 = 0x01;
pub const SBI_LEGACY_GETCHAR: u64 = 0x02;
pub const SBI_DBCN: u64 = 0x4442_434e; // "DBCN"
pub const SBI_TIME: u64 = 0x5449_4d45; // "TIME"
pub const SBI_BASE: u64 = 0x10;
pub const SBI_HSM: u64 = 0x0048_534d; // "HSM"
pub const SBI_IPI: u64 = 0x0073_5049; // "sPI"
pub const SBI_RFNC: u64 = 0x5246_4e43; // "RFNC"
/// SBI error values (spec 5.2): success (0), not supported (-2),
/// invalid parameter (-3), already started (-5).
pub const SBI_ERR_NOT_SUPPORTED: i64 = -2;
pub const SBI_ERR_INVALID_PARAM: i64 = -3;
pub const SBI_ERR_ALREADY_STARTED: i64 = -5;

/// The CPU type the system runner uses: a core over Sv39 translation
/// over the physical [`SystemBus`].
pub type SystemCpu = Cpu<Sv39Memory<SharedBus>>;

/// Handle an ECALL that reached M-mode as an SBI call. Returns
/// true when the ECALL was consumed here (the caller then advances
/// past it); false only when the caller is in M-mode, where there is
/// no SBI to call. Only ECALLs that trap to M ever reach this
/// function — the runner calls it only when the CPU is in M-mode
/// after the trap; a delegated ECALL-U is a syscall to the S-mode
/// kernel and is never passed here.
///
/// The caller mode is MPP, not the current privilege: the ECALL was
/// already taken as a trap by the time the runner calls this, so the
/// CPU is in M-mode and MPP holds the mode the ECALL came from. (A
/// direct call with the CPU still in S/U-mode — as in the unit tests
/// — reads the current privilege instead.)
pub fn handle_sbi(cpu: &mut SystemCpu) -> bool {
    let caller = if cpu.privilege == PrivilegeMode::Machine {
        match (cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MPP_MASK) >> MSTATUS_MPP_SHIFT {
            1 => PrivilegeMode::Supervisor,
            0 => PrivilegeMode::User,
            _ => return false, // MPP = M (or reserved): ECALL from M is not SBI
        }
    } else {
        cpu.privilege
    };
    if caller != PrivilegeMode::Supervisor && caller != PrivilegeMode::User {
        return false;
    }
    let a7 = cpu.reg(17);
    let a6 = cpu.reg(16);
    match a7 {
        SBI_LEGACY_PUTCHAR => {
            let ch = cpu.reg(10) as u8;
            cpu.bus.inner().borrow_mut().uart.push_output(ch);
            cpu.set_reg(10, 0);
            true
        }
        SBI_LEGACY_GETCHAR => {
            let v = cpu
                .bus
                .inner()
                .borrow_mut()
                .uart
                .input
                .pop_front()
                .map(|b| b as i64)
                .unwrap_or(-1);
            cpu.set_reg(10, v as u64);
            true
        }
        SBI_DBCN => {
            match a6 {
                0 => {
                    // Console write: a0 = addr, a1 = len.
                    let addr = cpu.reg(10);
                    let len = cpu.reg(11) as usize;
                    let mut out = Vec::new();
                    for i in 0..len {
                        match cpu.bus.read_u8(addr.wrapping_add(i as u64)) {
                            Ok(b) => out.push(b),
                            Err(_) => break,
                        }
                    }
                    let n = out.len() as u64;
                    for b in out {
                        cpu.bus.inner().borrow_mut().uart.push_output(b);
                    }
                    cpu.set_reg(10, n);
                    cpu.set_reg(11, 0);
                    true
                }
                1 => {
                    // Console read: a0 = addr, a1 = len. Fill from
                    // input. Pop the bytes first (dropping the bus
                    // borrow), then write them — the bus borrow
                    // cannot be held across the guest-memory write.
                    let addr = cpu.reg(10);
                    let len = cpu.reg(11) as usize;
                    let input: Vec<u8> = {
                        let mut bus = cpu.bus.inner().borrow_mut();
                        (0..len)
                            .filter_map(|_| bus.uart.input.pop_front())
                            .collect()
                    };
                    let mut n = 0usize;
                    for (i, b) in input.iter().enumerate() {
                        if cpu.bus.write_u8(addr.wrapping_add(i as u64), *b).is_ok() {
                            n += 1;
                        } else {
                            break;
                        }
                    }
                    cpu.set_reg(10, n as u64);
                    cpu.set_reg(11, 0);
                    true
                }
                2 => {
                    // Console write byte: a0 = byte.
                    let b = cpu.reg(10) as u8;
                    cpu.bus.inner().borrow_mut().uart.push_output(b);
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                _ => {
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                    true
                }
            }
        }
        SBI_TIME => {
            if a6 == 0 {
                // set_timer: a0 = stime_value (mtimecmp) for the
                // CALLING hart only — each hart has its own
                // MTIMECMP register. Like OpenSBI, clear STIP: the
                // timer interrupt the kernel just handled must not
                // retake.
                let v = cpu.reg(10);
                let hart = cpu.hart_id;
                cpu.bus.inner().borrow_mut().clint.set_mtimecmp(hart, v);
                cpu.set_interrupt_pending(MIP_STIP, false);
                cpu.set_reg(10, 0);
                cpu.set_reg(11, 0);
                true
            } else {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                true
            }
        }
        SBI_BASE => {
            match a6 {
                0 => {
                    // get spec version: 2.0
                    cpu.set_reg(10, 2);
                    cpu.set_reg(11, 0);
                    true
                }
                1 => {
                    // get impl id: 0 = generic
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                2 => {
                    // probe extension: a0 = ext id
                    let ext = cpu.reg(10);
                    let present = matches!(
                        ext,
                        SBI_DBCN | SBI_TIME | SBI_BASE | SBI_HSM | SBI_IPI | SBI_RFNC
                    );
                    cpu.set_reg(10, present as u64);
                    cpu.set_reg(11, 0);
                    true
                }
                3..=5 => {
                    // get_mvendorid / get_marchid / get_mimpid:
                    // generic implementation, unknown (0).
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                _ => {
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                    true
                }
            }
        }
        SBI_HSM => {
            // Hart State Management. hart_start queues a start
            // request in the shared bus; the runner applies it
            // before the target hart's next step (entering S-mode
            // at the given address, a0 = hartid, a1 = opaque —
            // see `SystemEmulator::apply_hart_start_requests`).
            match a6 {
                0 => {
                    // hart_start: a0 = hartid, a1 = start_addr,
                    // a2 = opaque. Compute the result inside a
                    // scoped bus borrow, then report it — the
                    // borrow guard cannot be alive across set_reg.
                    let target = cpu.reg(10) as usize;
                    let start_addr = cpu.reg(11);
                    let opaque = cpu.reg(12);
                    let result = {
                        let mut bus = cpu.bus.inner().borrow_mut();
                        if target >= bus.hart_count() {
                            SBI_ERR_NOT_SUPPORTED as u64
                        } else if bus.hart_states[target] == HartState::Started {
                            SBI_ERR_ALREADY_STARTED as u64
                        } else {
                            bus.hart_states[target] = HartState::Started;
                            bus.hart_start_reqs[target] = Some((start_addr, opaque));
                            0
                        }
                    };
                    cpu.set_reg(10, result);
                    cpu.set_reg(11, 0);
                    true
                }
                1 => {
                    // hart_stop: the calling hart stops itself.
                    let me = cpu.hart_id;
                    cpu.bus.inner().borrow_mut().hart_states[me] = HartState::Stopped;
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                2 => {
                    // hart_get_status: 0 = started, 1 = stopped.
                    let target = cpu.reg(10) as usize;
                    let result = {
                        let bus = cpu.bus.inner().borrow();
                        if target >= bus.hart_count() {
                            SBI_ERR_NOT_SUPPORTED as u64
                        } else {
                            match bus.hart_states[target] {
                                HartState::Started => 0,
                                HartState::Stopped => 1,
                            }
                        }
                    };
                    cpu.set_reg(10, result);
                    cpu.set_reg(11, 0);
                    true
                }
                _ => {
                    // hart_suspend (fid 3) and anything else:
                    // unsupported.
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                    true
                }
            }
        }
        SBI_IPI => {
            // send_ipi (fid 0): a0 = hart_mask, a1 =
            // hart_mask_base. Set MSIP on every targeted hart
            // (mask all-ones = all harts). A hart IPI-ing itself
            // is harmless: its MSIP is set and delivered like any
            // other pending software interrupt.
            if a6 == 0 {
                let mask = cpu.reg(10);
                let base = cpu.reg(11) as usize;
                {
                    let mut bus = cpu.bus.inner().borrow_mut();
                    let n = bus.hart_count();
                    if mask == u64::MAX {
                        for h in 0..n {
                            bus.clint.set_msip(h, true);
                        }
                    } else {
                        for i in 0..64 {
                            if (mask >> i) & 1 == 1 {
                                let h = base + i;
                                if h < n {
                                    bus.clint.set_msip(h, true);
                                }
                            }
                        }
                    }
                }
                cpu.set_reg(10, 0);
                cpu.set_reg(11, 0);
                true
            } else {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                true
            }
        }
        SBI_RFNC => {
            // Remote fence: single hart, nothing to fence.
            cpu.set_reg(10, 0);
            cpu.set_reg(11, 0);
            true
        }
        _ => {
            // Unknown extension: per the SBI spec, return
            // NOT_SUPPORTED rather than trapping to M-mode (whose
            // mtvec is 0 here, which would deadlock the guest).
            cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
            cpu.set_reg(11, 0);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::SystemBus;
    use crate::{RAM_BASE, RAM_SIZE_DEFAULT};
    use rv_core::{PrivilegeMode, Sv39Memory};

    fn test_cpu() -> SystemCpu {
        test_cpu_harts(1)
    }

    fn test_cpu_harts(n: usize) -> SystemCpu {
        let mut cpu = SystemCpu::new(Sv39Memory::new(SharedBus::new(SystemBus::with_harts(
            RAM_SIZE_DEFAULT,
            n,
        ))));
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu
    }

    /// Set up an SBI call: a7 = eid, a6 = fid, a0/a1 = args.
    fn sbi_call(cpu: &mut SystemCpu, eid: u64, fid: u64, a0: u64, a1: u64) {
        cpu.set_reg(17, eid);
        cpu.set_reg(16, fid);
        cpu.set_reg(10, a0);
        cpu.set_reg(11, a1);
    }

    #[test]
    fn legacy_putchar_captures_output() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'H' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'i' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().borrow().uart.output, b"Hi");
        assert_eq!(cpu.reg(10), 0);
    }

    #[test]
    fn legacy_getchar_pops_input_or_minus_one() {
        let mut cpu = test_cpu();
        cpu.bus.inner().borrow_mut().uart.push_input(b'x');
        sbi_call(&mut cpu, SBI_LEGACY_GETCHAR, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), b'x' as u64);
        sbi_call(&mut cpu, SBI_LEGACY_GETCHAR, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), (-1i64) as u64);
    }

    #[test]
    fn dbcn_write_reads_guest_memory() {
        let mut cpu = test_cpu();
        let msg = b"dbcn: hello\r\n";
        assert!(cpu
            .bus
            .inner()
            .borrow_mut()
            .write_ram(RAM_BASE + 0x1000, msg));
        sbi_call(&mut cpu, SBI_DBCN, 0, RAM_BASE + 0x1000, msg.len() as u64);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().borrow().uart.output, msg);
        assert_eq!(cpu.reg(10), msg.len() as u64); // bytes written
        assert_eq!(cpu.reg(11), 0);
        // Write byte.
        sbi_call(&mut cpu, SBI_DBCN, 2, b'!' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().borrow().uart.output[msg.len()], b'!');
        assert_eq!(cpu.reg(10), 0);
    }

    #[test]
    fn dbcn_read_fills_guest_memory_from_input() {
        let mut cpu = test_cpu();
        cpu.bus.inner().borrow_mut().uart.push_input_str("ab");
        sbi_call(&mut cpu, SBI_DBCN, 1, RAM_BASE + 0x2000, 4);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 2); // only 2 bytes waited
        assert_eq!(cpu.bus.inner().borrow().ram[0x2000], b'a');
        assert_eq!(cpu.bus.inner().borrow().ram[0x2001], b'b');
    }

    #[test]
    fn time_set_timer_writes_mtimecmp() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_TIME, 0, 0x1234_5678, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().borrow().clint.mtimecmp(0), 0x1234_5678);
        assert_eq!(cpu.reg(10), 0);
        // Unknown TIME fid -> -2.
        sbi_call(&mut cpu, SBI_TIME, 1, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn time_set_timer_is_per_hart() {
        // Hart 1's set_timer must not touch hart 0's MTIMECMP.
        let mut cpu = test_cpu_harts(2);
        cpu.hart_id = 1;
        sbi_call(&mut cpu, SBI_TIME, 0, 0xabcd, 0);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner().borrow();
        assert_eq!(bus.clint.mtimecmp(1), 0xabcd);
        assert_eq!(bus.clint.mtimecmp(0), u64::MAX);
    }

    #[test]
    fn base_version_impl_and_probe() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_BASE, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 2); // spec version 2.0
        sbi_call(&mut cpu, SBI_BASE, 1, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0); // impl id: generic
        sbi_call(&mut cpu, SBI_BASE, 2, SBI_DBCN, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 1);
        sbi_call(&mut cpu, SBI_BASE, 2, 0xdead, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_BASE, 3, 0, 0); // get_mvendorid
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_BASE, 9, 0, 0); // unknown fid
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn hsm_ipi_rfnc_and_unknown_eid() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_HSM, 2, 0, 0); // hart_get_status hart 0
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0); // hart 1: no such hart
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
        // hart_start on the already-running hart 0: -5.
        sbi_call(&mut cpu, SBI_HSM, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_ALREADY_STARTED as u64);
        // hart_start on a non-existent hart: -2.
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
        sbi_call(&mut cpu, SBI_IPI, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_RFNC, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, 0xdead_beef, 0, 0, 0); // unknown extension
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
        assert_eq!(cpu.reg(11), 0);
    }

    #[test]
    fn hsm_start_queues_request_for_a_stopped_hart() {
        let mut cpu = test_cpu_harts(2);
        // Hart 1 is stopped at boot.
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 1); // stopped
                                    // Start it at 0x80200000 with opaque = DTB address.
        cpu.set_reg(12, 0x8700_0000); // a2 = opaque
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0x8020_0000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        {
            let bus = cpu.bus.inner().borrow();
            assert_eq!(bus.hart_states[1], HartState::Started);
            assert_eq!(bus.hart_start_reqs[1], Some((0x8020_0000, 0x8700_0000)));
        }
        // Starting it again: already started (-5).
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0x8020_0000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_ALREADY_STARTED as u64);
        // hart_get_status now reports started.
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        // hart_suspend is unsupported.
        sbi_call(&mut cpu, SBI_HSM, 3, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn ipi_sets_msip_on_the_targeted_hart_only() {
        let mut cpu = test_cpu_harts(4);
        // Hart 0 sends an IPI to hart 2 only (mask bit 2, base 0).
        sbi_call(&mut cpu, SBI_IPI, 0, 1 << 2, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        let bus = cpu.bus.inner().borrow();
        assert_eq!(bus.clint.msip(0), 0);
        assert_eq!(bus.clint.msip(1), 0);
        assert_eq!(bus.clint.msip(2), 1);
        assert_eq!(bus.clint.msip(3), 0);
        drop(bus);
        // Mask all-ones targets every hart.
        sbi_call(&mut cpu, SBI_IPI, 0, u64::MAX, 0);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner().borrow();
        assert_eq!(bus.clint.msip(0), 1);
        assert_eq!(bus.clint.msip(1), 1);
        assert_eq!(bus.clint.msip(2), 1);
        assert_eq!(bus.clint.msip(3), 1);
        drop(bus);
        // Mask with base: mask bit 0, base 3 -> hart 3 only.
        cpu.bus.inner().borrow_mut().clint.clear_all_msip();
        sbi_call(&mut cpu, SBI_IPI, 0, 1, 3);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner().borrow();
        assert_eq!(bus.clint.msip(0), 0);
        assert_eq!(bus.clint.msip(1), 0);
        assert_eq!(bus.clint.msip(2), 0);
        assert_eq!(bus.clint.msip(3), 1);
    }

    #[test]
    fn m_mode_ecall_is_not_sbi() {
        let mut cpu = test_cpu();
        cpu.privilege = PrivilegeMode::Machine;
        // MPP = M: the ECALL came from M-mode itself.
        cpu.csrs
            .raw_write(rv_core::CSR_MSTATUS, 3 << rv_core::MSTATUS_MPP_SHIFT);
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'A' as u64, 0);
        assert!(!handle_sbi(&mut cpu));
        assert!(cpu.bus.inner().borrow().uart.output.is_empty());
    }
}
