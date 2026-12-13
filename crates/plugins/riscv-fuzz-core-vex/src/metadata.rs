use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, UnalignedAccessSupport,
};
use riscv_instruction::RV32Extensions;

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
                RV32Extensions::I,
                RV32Extensions::M,
                RV32Extensions::Zmmul,
                RV32Extensions::F,
                RV32Extensions::D,
                RV32Extensions::C,
                RV32Extensions::Zca,
                RV32Extensions::Zcf,
                RV32Extensions::Zcd,
                RV32Extensions::Zaamo,
                RV32Extensions::Zalrsc,
                RV32Extensions::Zicsr,
                RV32Extensions::Zifencei,
                // RTL audit: VexRiscv (GenMax/linuxFull) is M+S+U with an MMU
                // (satp) and full S domain including medeleg/mideleg, plus
                // machine base + mcycle/minstret and mcounteren. No PMP, no HPM,
                // no menvcfg/senvcfg, no H domain -- those CSRs are emitted and
                // trap vs spike, surfacing the defects (accepted exposure).
                RV32Extensions::Sm,
                RV32Extensions::S,
                RV32Extensions::U,
            ]),
        },
        rv64: IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv64),
    }
}

pub fn program_mem_range() -> (u64, u64) {
    // onChipRam is 128 KiB. Keep the upper 64 KiB for fuzz data so complete
    // initialization and harness sections in the lower half cannot be
    // overwritten by generated stores.
    (0x80010000, 0x8001FFFF)
}

