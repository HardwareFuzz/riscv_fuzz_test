use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, SyncAtomicPmaDeclaration,
    UnalignedAccessSupport,
};
use riscv_instruction::{RV32Extensions, RV64Extensions};

fn rv32_extensions() -> Vec<RV32Extensions> {
    vec![
        RV32Extensions::I,
        RV32Extensions::M,
        RV32Extensions::Zmmul,
        RV32Extensions::F,
        RV32Extensions::D,
        RV32Extensions::Q,
        RV32Extensions::C,
        RV32Extensions::H,
        RV32Extensions::S,
        RV32Extensions::U,
        RV32Extensions::Sdext,
        RV32Extensions::Sm,
        RV32Extensions::Smdbltrp,
        RV32Extensions::Smrnmi,
        RV32Extensions::Svinval,
        // Counter extensions: spike registers cycle/instret/time (Zicntr) and
        // mcounteren mask bits (Zihpm) only when these are in the ISA string.
        // Advertising them keeps the shared intersection able to enable the
        // counter CSRs on spike and avoid ISA-support false positives. The
        // counter-filter CSRs (mcyclecfg/minstretcfg) are registered under
        // EXT_SMCNTRPMF, so Smcntrpmf is declared to keep the reference aligned
        // with any core (e.g. XiangShan) that implements them.
        RV32Extensions::Zicntr,
        RV32Extensions::Zihpm,
        RV32Extensions::Smcntrpmf,
        RV32Extensions::Zca,
        RV32Extensions::Zcb,
        RV32Extensions::Zcf,
        RV32Extensions::Zcd,
        // Zilsd owns RV32 ld/sd (even register-pair 64-bit loads/stores). Zclsd
        // is deliberately absent: it requires Zilsd and is incompatible with
        // Zcf, which this profile keeps.
        RV32Extensions::Zilsd,
        RV32Extensions::Za128rs,
        RV32Extensions::Za64rs,
        RV32Extensions::Zaamo,
        RV32Extensions::Zabha,
        RV32Extensions::Zacas,
        RV32Extensions::Zalasr,
        RV32Extensions::Zalrsc,
        RV32Extensions::Zawrs,
        RV32Extensions::B,
        RV32Extensions::Zba,
        RV32Extensions::Zbb,
        RV32Extensions::Zbc,
        RV32Extensions::Zbkb,
        RV32Extensions::Zbkc,
        RV32Extensions::Zbkx,
        RV32Extensions::Zbs,
        RV32Extensions::Zfbfmin,
        RV32Extensions::Zfh,
        RV32Extensions::Zfhmin,
        RV32Extensions::Zicbom,
        RV32Extensions::Zicbop,
        RV32Extensions::Zicboz,
        RV32Extensions::Zicfilp,
        RV32Extensions::Zicfiss,
        RV32Extensions::Zicond,
        RV32Extensions::Zicsr,
        RV32Extensions::Zifencei,
        RV32Extensions::Zihintntl,
        RV32Extensions::Zihintpause,
        RV32Extensions::Zimop,
        RV32Extensions::Zcmop,
        RV32Extensions::Zvbb,
        RV32Extensions::Zvkb,
        RV32Extensions::Zvbc,
        RV32Extensions::Zvfbfmin,
        RV32Extensions::Zvfbfwma,
        RV32Extensions::Zvfh,
        RV32Extensions::Zvfhmin,
        RV32Extensions::Zvkg,
        RV32Extensions::Zvkned,
        RV32Extensions::Zvknha,
        RV32Extensions::Zvks,
        RV32Extensions::Zvksed,
        RV32Extensions::Zvksh,
        RV32Extensions::Zvkt,
        RV32Extensions::Zve32x,
        RV32Extensions::Zve32f,
        RV32Extensions::Zve64x,
        RV32Extensions::Zve64f,
        RV32Extensions::Zve64d,
        RV32Extensions::Zvl32b,
        RV32Extensions::Zvl64b,
        RV32Extensions::Zvl128b,
        RV32Extensions::V,
        RV32Extensions::Zknd,
        RV32Extensions::Zkne,
        RV32Extensions::Zknh,
        RV32Extensions::Zksed,
        RV32Extensions::Zksh,
    ]
}

fn rv64_extensions() -> Vec<RV64Extensions> {
    vec![
        RV64Extensions::I,
        RV64Extensions::M,
        RV64Extensions::Zmmul,
        RV64Extensions::F,
        RV64Extensions::D,
        RV64Extensions::Q,
        RV64Extensions::C,
        RV64Extensions::H,
        RV64Extensions::S,
        RV64Extensions::U,
        RV64Extensions::Sdext,
        RV64Extensions::Sm,
        RV64Extensions::Smdbltrp,
        RV64Extensions::Smrnmi,
        RV64Extensions::Svinval,
        // Counter extensions: spike registers cycle/instret/time (Zicntr) and
        // mcounteren mask bits (Zihpm) only when these are in the ISA string.
        // Advertising them keeps the shared intersection able to enable the
        // counter CSRs on spike and avoid ISA-support false positives. The
        // counter-filter CSRs (mcyclecfg/minstretcfg) are registered under
        // EXT_SMCNTRPMF, so Smcntrpmf is declared to keep the reference aligned
        // with any core (e.g. XiangShan) that implements them.
        RV64Extensions::Zicntr,
        RV64Extensions::Zihpm,
        RV64Extensions::Smcntrpmf,
        RV64Extensions::Zfa,
        RV64Extensions::Zca,
        RV64Extensions::Zcb,
        RV64Extensions::Zcd,
        RV64Extensions::Za128rs,
        RV64Extensions::Za64rs,
        RV64Extensions::Zaamo,
        RV64Extensions::Zabha,
        RV64Extensions::Zacas,
        RV64Extensions::Zalasr,
        RV64Extensions::Zalrsc,
        RV64Extensions::Zawrs,
        RV64Extensions::B,
        RV64Extensions::Zba,
        RV64Extensions::Zbb,
        RV64Extensions::Zbc,
        RV64Extensions::Zbkb,
        RV64Extensions::Zbkc,
        RV64Extensions::Zbkx,
        RV64Extensions::Zbs,
        RV64Extensions::Zfbfmin,
        RV64Extensions::Zfh,
        RV64Extensions::Zfhmin,
        RV64Extensions::Zicbom,
        RV64Extensions::Zicbop,
        RV64Extensions::Zicboz,
        RV64Extensions::Zicfilp,
        RV64Extensions::Zicfiss,
        RV64Extensions::Zicond,
        RV64Extensions::Zicsr,
        RV64Extensions::Zifencei,
        RV64Extensions::Zihintntl,
        RV64Extensions::Zihintpause,
        RV64Extensions::Zimop,
        RV64Extensions::Zcmop,
        RV64Extensions::Zvbb,
        RV64Extensions::Zvkb,
        RV64Extensions::Zvbc,
        RV64Extensions::Zvfbfmin,
        RV64Extensions::Zvfbfwma,
        RV64Extensions::Zvfh,
        RV64Extensions::Zvfhmin,
        RV64Extensions::Zvkg,
        RV64Extensions::Zvkned,
        RV64Extensions::Zvknha,
        RV64Extensions::Zvks,
        RV64Extensions::Zvksed,
        RV64Extensions::Zvksh,
        RV64Extensions::Zvkt,
        RV64Extensions::Zve32x,
        RV64Extensions::Zve32f,
        RV64Extensions::Zve64x,
        RV64Extensions::Zve64f,
        RV64Extensions::Zve64d,
        RV64Extensions::Zvl32b,
        RV64Extensions::Zvl64b,
        RV64Extensions::Zvl128b,
        RV64Extensions::V,
        RV64Extensions::Zkn,
        RV64Extensions::Zknd,
        RV64Extensions::Zkne,
        RV64Extensions::Zknh,
        RV64Extensions::Zksed,
        RV64Extensions::Zksh,
    ]
}

pub fn isa_profiles() -> IsaExecutionProfileMap {
    let rv32 = IsaExecutionProfile {
        supported: true,
        supports_dual_hart: true,
        max_hart_count: 64,
        coverage_mode_support: CoverageModeSupport {
            off: true,
            light: false,
            full: false,
        },
        unaligned_access_support: UnalignedAccessSupport {
            aligned: true,
            unaligned: true,
        },
        lr_sc_reservation_set_strategy:
            riscv_fuzz_plugin_api::LrScReservationSetStrategy::ExactAccess,
        // The Spike wrapper maps the linked image in the 0x8000_0000
        // main-memory window.  Only naturally aligned W/D atomic access
        // is included here; byte/halfword PMA evidence is intentionally
        // withheld until a provider-level audit covers it.
        sync_atomic_pma: Some(SyncAtomicPmaDeclaration {
            ram_ranges: vec![(0x8000_0000, 0x9000_0000)],
            widths_bytes: vec![4, 8],
            supports_lrsc: true,
            supports_cas: true,
        }),
        extensions: IsaExtensions::rv32(rv32_extensions()),
    };
    let rv64 = IsaExecutionProfile {
        extensions: IsaExtensions::rv64(rv64_extensions()),
        ..rv32.clone()
    };

    IsaExecutionProfileMap { rv32, rv64 }
}

pub fn program_mem_range() -> (u64, u64) {
    // The upper bound is unchanged so default Spike-only and existing high-RAM
    // diffs keep their previous high-end placement. The lower bound is an
    // envelope: strict diff passes its finalized testcase window to Spike,
    // which maps supported low windows explicitly at execution time.
    (0x00000000, 0x8FFFFFFF)
}

/// Half-open windows that Spike can add as ordinary RAM for a strict testcase.
/// Keep these synchronized with the providers' advertised program-memory pools.
/// The Kronos page is available only through the provider's ROM-free startup:
/// `--disable-dtb` omits the boot ROM and `--pcs` starts every hart at the ELF
/// entry. The debug-module page below 0x1000 remains unavailable.
pub fn additional_ordinary_ram_ranges() -> &'static [(u64, u64)] {
    &[
        (0x0000_1000, 0x0000_2000), // Kronos, with ROM-free startup
        (0x0000_4000, 0x0002_0000), // PicoRV32
        (0x0004_2000, 0x000E_0000), // OpenC910
        (0x0012_0000, 0x0013_0000), // Ibex
    ]
}
