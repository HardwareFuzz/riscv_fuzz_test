use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, UnalignedAccessSupport,
};
use riscv_instruction::RV32Extensions;

const KRONOS_RV32_EXTENSIONS: &[RV32Extensions] = &[
    RV32Extensions::I,
    RV32Extensions::Zicsr,
    RV32Extensions::Zifencei,
    // RTL audit: Kronos is M-only (mpp pinned to M) with a minimal machine base
    // (mstatus with only mie/mpie/mpp, plus real mcycle/minstret). Declaring Sm
    // keeps the machine-base CSRs in generation; misa/mhartid/mcountinhibit are
    // absent from this RTL and trap vs spike -- accepted exposure.
    RV32Extensions::Sm,
];

pub fn isa_profiles() -> IsaExecutionProfileMap {
    IsaExecutionProfileMap {
        rv32: IsaExecutionProfile {
            supported: true,
            supports_dual_hart: true,
            max_hart_count: 2,
            coverage_mode_support: CoverageModeSupport::ALL,
            unaligned_access_support: UnalignedAccessSupport {
                aligned: true,
                unaligned: false,
            },
            lr_sc_reservation_set_strategy:
                riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
            sync_atomic_pma: None,
            extensions: IsaExtensions::rv32(vec![
                KRONOS_RV32_EXTENSIONS[0],
                KRONOS_RV32_EXTENSIONS[1],
                KRONOS_RV32_EXTENSIONS[2],
                KRONOS_RV32_EXTENSIONS[3],
            ]),
        },
        rv64: IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv64),
    }
}

pub fn program_mem_range() -> (u64, u64) {
    // Closed interval.
    // Keep low RAM reserved for template state + perf symbols.
    (0x00000800, 0x00001FFF)
}

