use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_fuzz_plugin_api::metadata::{
    CoverageModeSupport, IsaExecutionProfile, IsaExecutionProfileMap, UnalignedAccessSupport,
};
use riscv_instruction::{RV32Extensions, RV64Extensions};

pub fn isa_profiles() -> IsaExecutionProfileMap {
    let unaligned_support = UnalignedAccessSupport {
        aligned: true,
        unaligned: false,
    };

    IsaExecutionProfileMap {
        rv32: IsaExecutionProfile {
            supported: true,
            supports_dual_hart: true,
            max_hart_count: 2,
            coverage_mode_support: CoverageModeSupport::ALL,
            unaligned_access_support: unaligned_support,
            lr_sc_reservation_set_strategy:
                riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
            sync_atomic_pma: None,
            // RV32 is backed by two wrapper families:
            //   - cv32a6_imac_sv32 for integer mode
            //   - cv32a6_full_sv32 for F mode
            //
            // The current metadata model can express that this plugin supports RV32+F,
            // but it cannot express per-float-profile scalar/compressed extension deltas.
            // Keep only the shared non-float-specific subset here and avoid advertising
            // RV32 extras that appear only in the float wrapper (such as Zcb/Zcmp/Zicond).
            extensions: IsaExtensions::rv32(vec![
                RV32Extensions::B,
                RV32Extensions::I,
                RV32Extensions::M,
                RV32Extensions::Zmmul,
                RV32Extensions::F,
                RV32Extensions::C,
                RV32Extensions::Zca,
                RV32Extensions::Zcf,
                RV32Extensions::Zaamo,
                RV32Extensions::Zalrsc,
                RV32Extensions::Zba,
                RV32Extensions::Zbb,
                RV32Extensions::Zbc,
                RV32Extensions::Zbs,
                RV32Extensions::Zbkb,
                RV32Extensions::Zbkx,
                RV32Extensions::Zknd,
                RV32Extensions::Zkne,
                RV32Extensions::Zknh,
                RV32Extensions::Zicsr,
                RV32Extensions::Zifencei,
                // The shipped cv32a6 wrappers fix RVU=1 and RVZicntr=1 at build
                // time, so mcounteren/menvcfg/menvcfgh and cycle/instret exist
                // in silicon. U/Zihpm are advertised so the shared ISA passed to
                // spike enables the matching CSRs there, instead of surfacing an
                // ISA-support mismatch on every such access. Zicntr is
                // deliberately NOT advertised: the RVZicntr=1 wrappers implement
                // only cycle/instret, never the time CSR (time is supplied by
                // the platform timer and read via MMIO, as upstream cva6). Since
                // Zicntr per spec also implies time, advertising it makes the
                // generator emit `time` access that cva6 traps on (0x2) while
                // spike (which registers time under EXT_ZICNTR) allows -- a false
                // diff. The CSR sampler gates defined-by-extension CSRs on the
                // declared set, so time/cycle/instret stay out of generation for
                // cva6. RTL audit additionally declares Sm (machine base + machine
                // HPM) and S (MMU/supervisor domain). H is deliberately NOT
                // advertised: cv32a6_full_sv32 (the shipped RV32 wrapper) sets
                // CVA6ConfigHExtEn = 0 -- the hypervisor extension is disabled for
                // 32-bit as it requires 64-bit -- so the H/VS CSR domain does not
                // exist in the RV32 silicon. Advertising H would make spike (given
                // H) allow `mtval2`/`mtinst` etc. while cva6 traps them as
                // illegal-instruction (0x2) -- a false diff.
                RV32Extensions::Sm,
                RV32Extensions::S,
                RV32Extensions::U,
                RV32Extensions::Zihpm,
            ]),
        },
        rv64: IsaExecutionProfile {
            supported: true,
            supports_dual_hart: true,
            max_hart_count: 2,
            coverage_mode_support: CoverageModeSupport::ALL,
            unaligned_access_support: unaligned_support,
            lr_sc_reservation_set_strategy:
                riscv_fuzz_plugin_api::LrScReservationSetStrategy::Unknown,
            sync_atomic_pma: None,
            // cv64a6_full_sv39 sets the RVZCMP/RVZCMT config bits, but the shipped
            // RV64 wrapper also has FpPresent enabled. In core/compressed_decoder.sv,
            // the C2 opcode slot first decodes `c.fldsp`/`c.fsdsp` when FpPresent is
            // true, and only falls through to Zcmp/Zcmt when floating-point is absent.
            // That makes the overlapping `cm.push/pop*` and `c.jt/c.jalt` encodings
            // unreachable in the current RV64 provider surface, so keep Zcmp/Zcmt out
            // of metadata and do not over-generate them.
            //
            // RTL audit: cv64a6_full_sv39 sets RVU=1/RVZicntr=1 and RVH=1 (full
            // H/VS CSR domain with mtinst/mtval2), and ships the S-mode MMU, so
            // Sm/S/H/U/Zihpm are all advertised to keep spike's reference ISA
            // aligned with the silicon. Zicntr itself is NOT advertised (see the
            // rv32 rationale): cva6 implements only cycle/instret, never the time
            // CSR, so advertising Zicntr would let the generator emit `time` that
            // cva6 traps on (0x2) while spike allows.
            extensions: IsaExtensions::rv64(vec![
                RV64Extensions::B,
                RV64Extensions::I,
                RV64Extensions::M,
                RV64Extensions::Zmmul,
                RV64Extensions::F,
                RV64Extensions::D,
                RV64Extensions::C,
                RV64Extensions::Zca,
                RV64Extensions::Zcb,
                RV64Extensions::Zcd,
                RV64Extensions::Zaamo,
                RV64Extensions::Zalrsc,
                RV64Extensions::Zba,
                RV64Extensions::Zbb,
                RV64Extensions::Zbc,
                RV64Extensions::Zbs,
                RV64Extensions::Zbkb,
                RV64Extensions::Zbkx,
                RV64Extensions::Zfhmin,
                RV64Extensions::Zknd,
                RV64Extensions::Zkne,
                RV64Extensions::Zknh,
                RV64Extensions::Zicond,
                RV64Extensions::Zicsr,
                RV64Extensions::Zifencei,
                RV64Extensions::Sm,
                RV64Extensions::S,
                RV64Extensions::H,
                RV64Extensions::U,
                RV64Extensions::Zihpm,
            ]),
        },
    }
}

pub fn program_mem_range() -> (u64, u64) {
    // The linker places .tohost/.data after variable-sized .text. Complete
    // dual-hart architectural initialization can exceed two pages, so reserve
    // 16 MiB for code and harness state before the fuzz-data window.
    (0x81000000, 0x8FFFFFFF)
}

