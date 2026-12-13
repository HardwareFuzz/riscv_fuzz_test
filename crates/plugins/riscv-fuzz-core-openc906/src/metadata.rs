use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, UnalignedAccessSupport,
};
use riscv_instruction::RV64Extensions;

pub fn isa_profiles() -> IsaExecutionProfileMap {
    IsaExecutionProfileMap {
        rv32: IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv32),
        rv64: IsaExecutionProfile {
            supported: true,
            supports_dual_hart: false,
            max_hart_count: 1,
            coverage_mode_support: CoverageModeSupport {
                off: true,
                light: true,
                full: true,
            },
            unaligned_access_support: UnalignedAccessSupport {
                aligned: true,
                unaligned: false,
            },
            lr_sc_reservation_set_strategy:
                riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
            sync_atomic_pma: None,
            extensions: IsaExtensions::rv64(vec![
                RV64Extensions::I,
                RV64Extensions::M,
                RV64Extensions::Zmmul,
                RV64Extensions::F,
                RV64Extensions::D,
                RV64Extensions::C,
                RV64Extensions::Zaamo,
                RV64Extensions::Zalrsc,
                RV64Extensions::Zca,
                RV64Extensions::Zcd,
                RV64Extensions::Zfh,
                RV64Extensions::Zfhmin,
                RV64Extensions::Zicsr,
                // RTL audit: the provider ships an MMU (satp/PTW) and an HPM
                // block, so declare the machine-side `Sm` and `Zihpm` surface.
                // C906 explicitly does not support U-mode traps (and therefore
                // does not satisfy the unified ISA dependency `S -> Sm + U`),
                // so keep `S` out of the executable metadata.  Advertising S
                // without U makes the generator reject every testcase before
                // execution; adding U would generate privilege instructions
                // the provider cannot execute.  This is a conservative
                // capability gate, not a waiver for missing S-mode behavior.
                RV64Extensions::Sm,
                RV64Extensions::Zihpm,
                RV64Extensions::Zifencei,
            ]),
        },
    }
}

pub fn program_mem_range() -> (u64, u64) {
    (0x0004_2000, 0x000d_ffff)
}

