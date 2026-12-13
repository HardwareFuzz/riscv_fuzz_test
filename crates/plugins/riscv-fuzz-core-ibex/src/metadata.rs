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
                RV32Extensions::Zcb,
                // The shipped bmfull simple-system artifact still trips over
                // runtime-generated Zcmp macro instructions, so keep Zcmp out
                // of the advertised provider surface until the artifact is
                // validated end-to-end.
                RV32Extensions::B,
                RV32Extensions::Zba,
                RV32Extensions::Zbb,
                RV32Extensions::Zbc,
                RV32Extensions::Zbkb,
                RV32Extensions::Zbkx,
                RV32Extensions::Zbs,
                RV32Extensions::Zicsr,
                RV32Extensions::Zifencei,
                // RTL audit: ibex (maxperf-pmp-bmfull-icache) is M+U with PMP(16),
                // machine base + mcycle/minstret/mcountinhibit, and mcounteren;
                // there is no S-mode, no HPM (MHPMCounterNum=0), and no H domain.
                RV32Extensions::Sm,
                RV32Extensions::U,
            ]),
        },
        rv64: IsaExecutionProfile::unsupported(riscv_fuzz_plugin_api::ISABase::Rv64),
    }
}

pub fn program_mem_range() -> (u64, u64) {
    // The linker exposes ram at 0x0010_0000..0x0012_ffff. Reserve the upper
    // 64 KiB for fuzz data; the previous 0x0010_0200 start overlapped large
    // generated .text images and the old end exceeded the mapped RAM.
    (0x00120000, 0x0012FFFF)
}

