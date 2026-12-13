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
            supports_dual_hart: true,
            max_hart_count: 2,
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
                // RTL audit: the provider ships an MMU (satp/PTW) with S-mode
                // and a user mode (cp0_yy_priv_mode == 2'b00 gates user-mode
                // privilege in ct_had_bkpt/ct_mmu_ptw), plus PMP and an HPM
                // block, so declare Sm/S/U/Zihpm. U is also required by the
                // unified-db march rule that S implies Sm+U; without it the
                // generator rejects the profile at plan time. menvcfg/
                // mcountinhibit are absent from this RTL; their CSRs are
                // emitted and trap vs spike, surfacing the defect (accepted
                // exposure).
                RV64Extensions::Sm,
                RV64Extensions::S,
                RV64Extensions::U,
                RV64Extensions::Zihpm,
                RV64Extensions::Zifencei,
            ]),
        },
    }
}

pub fn program_mem_range() -> (u64, u64) {
    (0x0004_2000, 0x000d_ffff)
}

