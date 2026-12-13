use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, UnalignedAccessSupport,
};
use riscv_instruction::RV64Extensions;

fn base_extensions_rv64() -> Vec<RV64Extensions> {
    vec![
        RV64Extensions::I,
        RV64Extensions::M,
        RV64Extensions::Zmmul,
        RV64Extensions::F,
        RV64Extensions::D,
        RV64Extensions::C,
        RV64Extensions::Zca,
        RV64Extensions::Zcd,
        RV64Extensions::Zaamo,
        RV64Extensions::Zalrsc,
        // CXBoom*V4TraceConfig inherits the stock v4 BOOM configs. Those wire
        // in Zba/Zbb/Zbs through BOOM's decode table, but the exported runtime
        // providers do not decode the wider surface we previously advertised.
        //
        // The dual-hart formal timeout case kept re-entering trap_handler with
        // `mcause=2` and `mtval` matching testcase encodings for `xperm4`,
        // `aes64esm`, `aes64im`, `czero.nez`, and `fmin.h`, which rules out the
        // broader Zbkx/Zk/Zicond/Zfh/Zicbo* claims for the shipped artifacts.
        RV64Extensions::Zba,
        RV64Extensions::Zbb,
        RV64Extensions::Zbs,
        RV64Extensions::Zicsr,
        RV64Extensions::Zifencei,
        // RTL audit: BOOM inherits the rocket-chip CSRFile, so M+S+U are
        // implemented (PMP(8)), along with machine base + machine HPM.
        // The shipped v4 parameters set useHypervisor=false, so the H-only
        // mtinst/mtval2 domain is not present. mhpmcounter3-4 are real
        // (nPerfCounters=2) and 5-31 read 0 without trapping, so Zihpm is
        // diff-safe (read values are record-only); `time` is external, so
        // Zicntr stays absent.
        RV64Extensions::Sm,
        RV64Extensions::S,
        RV64Extensions::U,
        RV64Extensions::Zihpm,
    ]
}

pub fn isa_profiles() -> IsaExecutionProfileMap {
    let rv32 = IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv32);
    let rv64 = IsaExecutionProfile {
        supported: true,
        supports_dual_hart: true,
        max_hart_count: 2,
        coverage_mode_support: CoverageModeSupport::ALL,
        unaligned_access_support: UnalignedAccessSupport {
            aligned: true,
            unaligned: false,
        },
        lr_sc_reservation_set_strategy: riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
        sync_atomic_pma: None,
        extensions: IsaExtensions::rv64(base_extensions_rv64()),
    };

    IsaExecutionProfileMap { rv32, rv64 }
}

pub fn program_mem_range() -> (u64, u64) {
    // BOOM trace wrappers expose DRAM at 0x8000_0000 with a 128MB window.
    // Keep randomized addresses inside that mapped region to avoid deterministic
    // store/load access faults during initialization.
    (0x80010000, 0x87FFFFFF)
}

