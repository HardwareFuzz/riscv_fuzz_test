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
                RV32Extensions::C,
                RV32Extensions::Zca,
            ]),
        },
        rv64: IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv64),
    }
}

pub fn program_mem_range() -> (u64, u64) {
    // Reserve the low 16 KiB for fixed hart reset/IRQ vectors plus shared data/bss.
    // Dual-hart PicoRV32 uses hart0 at 0x0000 and hart1 at 0x0800.
    (0x00004000, 0x0001FFFF)
}

