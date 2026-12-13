use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, SyncAtomicPmaDeclaration,
    UnalignedAccessSupport,
};
use riscv_instruction::{RV32Extensions, RV64Extensions};

fn base_extensions() -> Vec<RV32Extensions> {
    vec![
        RV32Extensions::I,
        RV32Extensions::M,
        RV32Extensions::Zmmul,
        RV32Extensions::F,
        RV32Extensions::D,
        RV32Extensions::C,
        RV32Extensions::B,
        RV32Extensions::Zca,
        RV32Extensions::Zcf,
        RV32Extensions::Zcd,
        // Rocket executes LR/SC + aq/rl forms, but the current GNU toolchain path
        // used by riscv-fuzz does not accept `-march=..._zalasr`, so keep the
        // advertised default set march-valid for build_elf_with_extensions().
        //
        // The shipped Rocket provider surface only wires:
        //   - WithB => Zba + Zbb + Zbs
        //   - WithConditionalZero => Zicond
        //   - WithFP16 => Zfh/Zfhmin
        // The source tree still contains definitions/tests for other families such as
        // Zbc/Zbkb/Zbkx/Zk/Zicbo, but they are not part of the current decode/execute path.
        RV32Extensions::Zaamo,
        RV32Extensions::Zalrsc,
        RV32Extensions::Zba,
        RV32Extensions::Zbb,
        RV32Extensions::Zbs,
        RV32Extensions::Zfh,
        RV32Extensions::Zfhmin,
        RV32Extensions::Zicond,
        RV32Extensions::Zicsr,
        RV32Extensions::Zifencei,
        // RTL audit: the RV32 trace config uses VM/S/U and PMP(8), but does
        // not include WithHypervisor; mtinst/mtval2 are therefore absent.
        // Machine HPM counters read zero without trapping, so Zihpm is
        // diff-safe (read values are record-only); `time` is external, so
        // Zicntr stays absent.
        RV32Extensions::Sm,
        RV32Extensions::S,
        RV32Extensions::U,
        RV32Extensions::Zihpm,
    ]
}

fn base_extensions_rv64() -> Vec<RV64Extensions> {
    vec![
        RV64Extensions::I,
        RV64Extensions::M,
        RV64Extensions::Zmmul,
        RV64Extensions::F,
        RV64Extensions::D,
        RV64Extensions::C,
        RV64Extensions::B,
        RV64Extensions::Zca,
        RV64Extensions::Zcd,
        // See RV32 note above: do not advertise Zalasr until the ELF build path
        // can safely lower it to an assembler-accepted `-march`.
        //
        // The RV64 max config adds the same B/Zicond/FP16 surface as RV32, plus
        // The RV64 max trace config includes WithHypervisor, so H is declared
        // for the RV64 profile. We still avoid advertising source-only families that are not in the
        // shipped decode/execute path, such as Zcb/Zacas/Zawrs/Zbc/Zbk*/Zk/Zicbo.
        RV64Extensions::Zaamo,
        RV64Extensions::Zalrsc,
        RV64Extensions::Zba,
        RV64Extensions::Zbb,
        RV64Extensions::Zbs,
        RV64Extensions::Zfh,
        RV64Extensions::Zfhmin,
        RV64Extensions::Zicond,
        RV64Extensions::Zicsr,
        RV64Extensions::Zifencei,
        // RTL audit: the Rocket configs (useVM=true + hypervisor, PMP(8), HPM
        // read-zero) implement M+S+U with the H-domain CSRs (mtinst/mtval2), so
        // declare Sm/S/U/Zihpm/H. mhpmcounter* read 0 without trapping, so Zihpm
        // is diff-safe (read values are record-only); `time` is external, so
        // Zicntr stays absent.
        RV64Extensions::Sm,
        RV64Extensions::S,
        RV64Extensions::U,
        RV64Extensions::Zihpm,
        RV64Extensions::H,
    ]
}

pub fn isa_profiles() -> IsaExecutionProfileMap {
    let rv32 = IsaExecutionProfile {
        supported: true,
        supports_dual_hart: true,
        max_hart_count: 2,
        coverage_mode_support: CoverageModeSupport::ALL,
        unaligned_access_support: UnalignedAccessSupport {
            aligned: true,
            unaligned: false,
        },
        lr_sc_reservation_set_strategy: riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
        // Rocket's generated image and its exact shared section are mapped in
        // the coherent DRAM window.  The RTL/wrapper audit proves naturally
        // aligned word/doubleword AMO and LR/SC accesses; no B/H or AMOCAS
        // evidence is advertised here.
        sync_atomic_pma: Some(SyncAtomicPmaDeclaration {
            ram_ranges: vec![(0x8000_0000, 0x8800_0000)],
            widths_bytes: vec![4, 8],
            supports_lrsc: true,
            supports_cas: false,
        }),
        extensions: IsaExtensions::rv32(base_extensions()),
    };
    let rv64 = IsaExecutionProfile {
        extensions: IsaExtensions::rv64(base_extensions_rv64()),
        ..rv32.clone()
    };

    IsaExecutionProfileMap { rv32, rv64 }
}

pub fn program_mem_range() -> (u64, u64) {
    // Rocket 2-hart wrappers expose DRAM at 0x8000_0000 with a 128MB window.
    // Keep randomized addresses inside that mapped region to avoid deterministic
    // store/load access faults during initialization.
    (0x80010000, 0x87FFFFFF)
}
