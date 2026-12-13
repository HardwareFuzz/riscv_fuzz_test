use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use rand::{Rng, SeedableRng, rngs::StdRng};
use riscv_fuzz_core_spike::{ExecutorConfig, SpikeExecutor};
use riscv_fuzz_plugin_api::{
    AlignmentMode, CoverageMode, ISABase as RuntimeIsaBase, InstructionEvent, IsaExtensions,
    OwnedExecuteRequest, TraceInstId, canonicalize_register_name,
};
use riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction;
use riscv_fuzz_toolchain::{build_elf::build_elf_with_extensions, march::march_from_extensions};
use riscv_instruction::catalog_audit::{
    AtomicExecutionResult, CatalogAtomicExecutionObservation, CatalogAuditAttempt,
    CatalogAuditPlan, CatalogAuditRecord, CatalogAuditReport, CatalogAuditStatus,
    CatalogCsrAttemptObservation, CatalogCsrSourceKind, CatalogInstructionAuditPlan,
    CatalogObservedOperandValue, CatalogVariantAuditPlan, ControlFlowClassification,
    ExpectedExceptionPolicy, ISABase, StageValidationResult, build_catalog_audit_plan,
    rv32_extensions_from_names, rv64_extensions_from_names,
};
use riscv_instruction::march_util::{InstructionBase, lookup_instruction_metadata};
use riscv_instruction::{
    GenerationOrder, GenerationPlan, RiscvInstruction, generate_sequences_with_rng_filtered,
};
use riscv_instruction_schema::MemoryConcurrencyClass;
use riscv_instruction_types::{
    AsmDecodeWithContext, AtomicBitValue, AtomicInstructionProfile, AtomicRegisterPlan,
    AtomicTransitionPlan, CsrAccessScenario, CsrSelectionConfig, CsrValuePattern, FLen,
    GenerationCoverageConfig, GenerationSelectionMode, InstructionSequenceHints, IntegerRegister,
    IsaDecodeContext, IsaProfile, LoadImmediatePurpose, MemoryAccessConfig, MemoryAddressPattern,
    MultihartAliasRelation, MultihartLifecyclePlan, MultihartMemoryLayoutContract,
    MultihartMemoryObject, MultihartMemoryOwnership, MultihartPmaDomain, PseudoInstruction,
    RandomConfig, RegisterBank, RegisterNumbering, RegisterOperandConfig, RegisterSegments,
    RuntimeOperandAccess, RuntimeOperandUsage, RuntimeRegisterAssignment,
    ScalarFloatingPointBoxingPattern, ScalarFloatingPointNanPayloadPattern,
    ScalarFloatingPointNanSign, ScalarFloatingPointValuePattern, ScalarIntegerExecutionConfig,
    ScalarIntegerValuePattern, StoreConditionalScenario, ValidatedValue, VectorExecutionConfig,
    VectorIndexPattern, VectorLmul, VectorMaskPattern, VectorOperandValuePattern,
    VectorRegisterGroupRelationship, VectorStartStrategy, VectorStridePattern, XLen, XLenImmediate,
    checked_in_standard_csr_catalog, classify_scalar_integer_value, plan_atomic_registers,
    plan_atomic_transition,
};
use serde::Serialize;

mod nway;
mod platform;
mod reducer;

const FROZEN_CATALOG_TOTAL: usize = 1_377;
const FROZEN_CSR_CATALOG_TOTAL: usize = 396;
const FROZEN_UNIFIED_DB_COMMIT: &str = "79922bb4fdf987be018cd3279a0bef1052ca67ad";
const DEFAULT_SEED: u64 = 0x4341_5441_4c4f_475f;
const VALUE_SWEEP_CASES: usize = ScalarIntegerValuePattern::ALL.len();
const SPIKE_BINARY_ENV: &str = "CX_RISCV_CORES_SPIKE";
const ATOMIC_AUDIT_ADDRESS: u64 = 0x8000_3000;
// Spike currently switches harts after a finite instruction quantum.  This
// budget is large enough to cross that quantum, while still small enough for
// the ELF's `tohost=3` timeout path to retire before the 20k-instruction
// stress-runner limit.
const MULTI_HART_EXIT_STRESS_WAIT_BUDGET: u64 = 2_048;
// Every audit-owned peer poll and retry must have a local countdown.  This is
// deliberately independent from Spike's wall-clock and instruction limits:
// an absent or trapped peer must make the ELF report failure through tohost,
// not leave the simulator running until the host kills it.
const DIRECTED_MULTI_HART_WAIT_BUDGET: u64 = 2_048;

const MINIMAL_LINKER_SCRIPT: &str = r#"OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text : { *(.text*) }
  .data : { *(.data*) }
  .bss : { *(.bss*) *(COMMON) }
}"#;

#[derive(Debug, Clone, Parser)]
#[command(
    name = "riscv-catalog-audit",
    about = "Generate, GNU-assemble, and Spike-run every checked-in RISC-V catalog instruction"
)]
struct Args {
    /// New output directory for JSON, Markdown, and replay artifacts.
    #[arg(long)]
    output: PathBuf,

    /// Deterministic root seed. Decimal and 0x-prefixed hexadecimal forms are accepted.
    #[arg(long, default_value_t = DEFAULT_SEED, value_parser = parse_u64)]
    seed: u64,

    /// Spike executable path or command.
    #[arg(long, default_value = "/opt/riscv/bin/spike")]
    spike: PathBuf,

    /// No-progress timeout for one Spike replay. Spike also enforces its instruction limit.
    #[arg(long, default_value_t = 5)]
    timeout_secs: u64,

    /// Number of deterministic random seeds for ordinary records. Value-sweep raises this to its
    /// semantic-domain size; CSR-sweep raises CSR records to the frozen CSR-catalog size.
    #[arg(long, default_value_t = 1)]
    seed_count: usize,

    /// Baseline executes the requested random seeds; value-sweep deterministically covers every
    /// generic scalar value class; CSR-sweep keeps all 1,377 records while cycling all 396 CSR
    /// addresses for each CSR instruction variant; atomic-sweep additionally attaches a typed
    /// single-hart AMO/CAS memory-transition oracle without reducing the catalog denominator.
    #[arg(long, value_enum, default_value_t = AuditMode::Baseline)]
    mode: AuditMode,

    /// Number of catalog records to generate, assemble, and Spike-run concurrently.
    #[arg(long, default_value_t = 1)]
    jobs: usize,

    /// Number of randomly selected concurrency targets executed by each hart in one
    /// multi-hart exit-stress capsule.  The first hart-0 target is always the
    /// catalog record which owns the scenario; remaining slots are selected only
    /// from records with the identical requested extension set.
    #[arg(long, default_value_t = 4, value_parser = parse_multi_hart_target_count)]
    multi_hart_targets_per_hart: usize,

    /// Existing failure artifact directory used by `--mode minimize`.
    #[arg(long)]
    failure: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum AuditMode {
    Baseline,
    ValueSweep,
    CsrSweep,
    AtomicSweep,
    /// Execute a separate typed two-hart AMO/CAS observation sweep. It keeps
    /// the catalog audit denominator intact and records provider-local traces
    /// without issuing a semantic result verdict.
    ConcurrencySweep,
    /// Run typed Zalrsc reservation/status capsules without treating SC as an
    /// ordinary AMO.  This has its own scenario denominator and report.
    ReservationSweep,
    /// Run multi-hart Zawrs wake capsules.  These remain separate from
    /// Zalrsc because WRS has no result operand and needs a wait-specific
    /// continuation contract.
    WaitSweep,
    /// Verify every Zihintntl/Zca non-temporal hint is directly adjacent to
    /// an explicit memory target and reaches the normal Spike continuation.
    HintSweep,
    /// Audit cache-block operation execution; CBO.ZERO gets a concrete data
    /// prefix observation while clean/flush/inval retain explicit
    /// nonfunctional-measurement status.
    CboSweep,
    /// Exercise the original FENCE.I target in a local self-modifying-code
    /// capsule and verify the patched instruction is fetched after it.
    FenceISweep,
    /// Exercise a portable two-hart code-update protocol: writer fence.i,
    /// explicit handoff, executor fence.i, then patched-code fetch.
    RemoteFenceISweep,
    /// Record every prefetch hint in a dedicated property denominator without
    /// misrepresenting a normal exit as a cache-placement measurement.
    PrefetchSweep,
    /// Randomly compose safe two-hart capsules from typed atomic, LR/SC, and
    /// acquire/release load/store records.  This mode deliberately validates
    /// only target retirement, continuation markers, bounded execution, and
    /// normal Spike exit; it is not a memory-model or semantic oracle.
    MultiHartExitStress,
    /// Run the same typed shared-memory denominator with bounded N-hart
    /// capsules for 2, 3, 4, 5 and 8 harts.  Spike remains the only exit
    /// oracle.
    NWayExitStress,
    /// Enumerate platform-agent contracts (timer/IPI/AIA/DMA/MMIO/remote
    /// cache/debug) without pretending that a CPU-only Spike capsule supplies
    /// those external events.
    PlatformSweep,
    /// Run every currently implemented multi-hart termination/property
    /// denominator below one reproducible output root.  Each child report
    /// keeps its own planned/reported/omitted invariants and artifacts; this
    /// orchestration mode never filters a child scenario.
    MultihartSweep,
    /// Replay a recorded multi-hart failure and conservatively minimize its
    /// materialized schedule.  This mode never changes the typed target,
    /// hart count, XLEN, or exact extension set.
    Minimize,
}

impl Args {
    fn default_seed_count(&self) -> usize {
        match self.mode {
            AuditMode::Baseline
            | AuditMode::CsrSweep
            | AuditMode::AtomicSweep
            | AuditMode::ConcurrencySweep
            | AuditMode::ReservationSweep
            | AuditMode::WaitSweep
            | AuditMode::HintSweep
            | AuditMode::CboSweep
            | AuditMode::FenceISweep
            | AuditMode::RemoteFenceISweep
            | AuditMode::PrefetchSweep
            | AuditMode::MultiHartExitStress
            | AuditMode::NWayExitStress
            | AuditMode::PlatformSweep
            | AuditMode::MultihartSweep
            | AuditMode::Minimize => self.seed_count,
            // ValueSweep is not only a scalar-value loop.  It also uses the
            // coverage-cycle CSR selector for Zicsr targets, so its lower
            // bound must grow with the typed generic CSR domain.  Otherwise
            // adding a legitimate CSR family silently truncates the final
            // selector portion of the sweep.
            AuditMode::ValueSweep => self.seed_count.max(value_sweep_case_count()),
        }
    }

    fn csr_seed_count(&self) -> usize {
        match self.mode {
            AuditMode::CsrSweep => self.seed_count.max(FROZEN_CSR_CATALOG_TOTAL),
            AuditMode::Baseline
            | AuditMode::ValueSweep
            | AuditMode::AtomicSweep
            | AuditMode::ConcurrencySweep
            | AuditMode::ReservationSweep
            | AuditMode::WaitSweep
            | AuditMode::HintSweep
            | AuditMode::CboSweep
            | AuditMode::FenceISweep
            | AuditMode::RemoteFenceISweep
            | AuditMode::PrefetchSweep
            | AuditMode::MultiHartExitStress
            | AuditMode::NWayExitStress
            | AuditMode::PlatformSweep
            | AuditMode::MultihartSweep
            | AuditMode::Minimize => self.default_seed_count(),
        }
    }

    fn effective_seed_count_for(&self, instruction: &CatalogInstructionAuditPlan) -> usize {
        if self.mode == AuditMode::CsrSweep && !instruction.csr_operands.is_empty() {
            self.csr_seed_count()
        } else {
            self.default_seed_count()
        }
    }
}

fn parse_u64(raw: &str) -> Result<u64, String> {
    raw.strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .map_or_else(
            || raw.parse::<u64>().map_err(|error| error.to_string()),
            |hex| u64::from_str_radix(hex, 16).map_err(|error| error.to_string()),
        )
}

/// The number of deterministic attempts needed by the generic value sweep.
/// Scalar patterns remain the lower bound, while the RV64 machine CSR
/// configuration is the current widest always-available typed CSR selector
/// domain.  This is intentionally computed from the core model rather than a
/// copied literal so adding a safe CSR family automatically expands coverage.
fn value_sweep_case_count() -> usize {
    let config = audit_random_config(
        ISABase::RV64,
        &["I".to_string()],
        AuditMode::ValueSweep,
        0,
        true,
    );
    VALUE_SWEEP_CASES.max(riscv_instruction_types::ReadableCsr::enabled_count(&config))
}

fn parse_multi_hart_target_count(raw: &str) -> Result<usize, String> {
    let count = raw.parse::<usize>().map_err(|error| error.to_string())?;
    if (1..=32).contains(&count) {
        Ok(count)
    } else {
        Err("multi-hart target count must be in 1..=32".to_string())
    }
}

#[derive(Default)]
struct StreamObservation {
    target_seen: bool,
    target_opcode: Option<String>,
    target_pc: Option<u64>,
    target_exceptions: Vec<String>,
    marker_seen: bool,
    last_committed_pc: Option<u64>,
    completed: bool,
    successful_tohost_exit: bool,
    failure: Option<String>,
    register_state: BTreeMap<String, u128>,
    target_operand_values: Vec<CatalogObservedOperandValue>,
}

/// Runtime-only state for a typed AMO/CAS transition.  The serializable
/// portion is kept in `CatalogAtomicExecutionObservation`; these register
/// names identify exactly which target write and post-target loads supply the
/// observed values without parsing rendered mnemonics.
struct AtomicExecutionTracker {
    observation: CatalogAtomicExecutionObservation,
    target_result_registers: Vec<String>,
    final_memory_registers: Vec<String>,
    target_result_values: BTreeMap<String, u128>,
}

#[derive(Debug, Serialize)]
struct ReplayMetadata<'a> {
    instruction: &'a str,
    trace_id: u64,
    sweep_index: usize,
    root_seed: u64,
    isa_base: ISABase,
    seed: u64,
    exact_extension_set: &'a [String],
    target_trace_inst_id: TraceInstId,
    marker_trace_inst_id: TraceInstId,
    expected_exception_policy: ExpectedExceptionPolicy,
    control_flow: ControlFlowClassification,
}

fn csr_observation_from_sequence(
    sequence: &riscv_instruction_types::InstructionSequence<RiscvInstruction>,
    isa_base: ISABase,
    config: &RandomConfig,
) -> Option<CatalogCsrAttemptObservation> {
    let setup = sequence.instruction.sequence_csr_write_setup()?;
    let (source_kind, source_encoded_value) = if let Some(rs1) = setup.rs1 {
        (CatalogCsrSourceKind::Register, ValidatedValue::get(&rs1))
    } else {
        (CatalogCsrSourceKind::Immediate, setup.immediate_source?)
    };
    let (selected_value_pattern, source_value) = sequence
        .pre_instructions
        .iter()
        .find_map(|instruction| {
            let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                immediate,
                purpose: LoadImmediatePurpose::CsrOperandValue { pattern },
                ..
            }) = instruction
            else {
                return None;
            };
            Some((*pattern, immediate.as_i64() as u64))
        })
        .map_or((None, None), |(pattern, value)| {
            (Some(pattern), Some(value))
        });
    let pure_read = !setup.access_kind.always_writes() && setup.write_source_is_zero;
    let write_attempted = setup.access_kind.always_writes() || !setup.write_source_is_zero;
    let writable = setup.csr.writable();
    let restore = write_attempted
        .then(|| sequence.post_instructions.first())
        .flatten();
    let readback_register = restore.and_then(|instruction| {
        instruction
            .register_operands()
            .into_iter()
            .find(|operand| {
                operand.usage == RuntimeOperandUsage::Destination
                    && operand.register.bank == RegisterBank::Integer
                    && operand.register.physical_number != 0
            })
            .map(|operand| format!("x{}", operand.register.physical_number))
    });
    let source_value = source_value.or_else(|| pure_read.then_some(0));
    let (pure_read_seed_pattern, pure_read_seed_value_hex) = sequence
        .pre_instructions
        .iter()
        .find_map(|instruction| {
            let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                immediate,
                purpose: LoadImmediatePurpose::CsrPureReadSeed { pattern },
                ..
            }) = instruction
            else {
                return None;
            };
            Some((
                *pattern,
                format_xlen_hex(immediate.as_i64() as u64, isa_base),
            ))
        })
        .map_or((None, None), |(pattern, value)| {
            (Some(pattern), Some(value))
        });
    let read_result_portability = setup
        .csr
        .access_result_portability(write_attempted, pure_read_seed_pattern.is_some());
    let result_register_number = sequence
        .instruction
        .register_operands()
        .into_iter()
        .find(|operand| {
            operand.usage == RuntimeOperandUsage::Destination
                && operand.register.bank == RegisterBank::Integer
        })
        .map(|operand| operand.register.physical_number);
    let result_register_record_only = result_register_number.is_some_and(|number| {
        config
            .register_operand_config
            .integer_register_is_record_only(number)
    });
    let result_register = result_register_number.map(|number| format!("x{number}"));
    let result_register_range = if result_register_record_only {
        let segments = &config
            .register_operand_config
            .record_only_integer_register_number_ranges;
        segments.min().zip(segments.max()).map(|(lo, hi)| (lo, hi))
    } else {
        None
    };
    Some(CatalogCsrAttemptObservation {
        address: setup.csr.name(),
        address_number: setup.csr.address(),
        access_kind: setup.access_kind,
        source_kind,
        source_encoded_value,
        source_value_hex: source_value.map(|value| format_xlen_hex(value, isa_base)),
        pure_read,
        write_attempted,
        architecturally_read_only: setup.csr.is_architecturally_read_only(),
        read_result_portability,
        result_register_record_only,
        result_register,
        result_register_range,
        pure_read_seed_pattern,
        pure_read_seed_value_hex,
        selected_value_pattern,
        behavior: writable.map(|csr| csr.behavior()),
        readback_register,
        readback_value_hex: None,
        restore_instruction: restore.map(ToString::to_string),
    })
}

fn populate_csr_readback(
    csr: &mut Option<CatalogCsrAttemptObservation>,
    observation: &StreamObservation,
    isa_base: ISABase,
) {
    let Some(csr) = csr else {
        return;
    };
    let Some(register) = csr.readback_register.as_ref() else {
        return;
    };
    csr.readback_value_hex = observation
        .register_state
        .get(register)
        .copied()
        .map(|value| format_xlen_hex(value as u64, isa_base));
}

fn format_xlen_hex(value: u64, isa_base: ISABase) -> String {
    match isa_base {
        ISABase::RV32 => format!("0x{:08x}", value as u32),
        ISABase::RV64 => format!("0x{value:016x}"),
    }
}

#[derive(Debug, Serialize)]
struct CatalogStressManifest {
    schema_version: u32,
    root_seed: u64,
    mode: AuditMode,
    sweep_root_seeds: Vec<u64>,
    default_seed_count: usize,
    csr_seed_count: usize,
    jobs: usize,
    catalog_total: usize,
    catalog_variant_total: usize,
    csr_catalog_total: usize,
    planned_variant_attempt_total: usize,
}

#[derive(Debug, Serialize)]
struct CatalogStressSummary {
    planned_variant_attempt_total: usize,
    reported_variant_attempt_total: usize,
    silently_omitted_variant_attempts: usize,
    status_counts: BTreeMap<CatalogAuditStatus, usize>,
    mutually_exclusive_status_total: usize,
    generated_success_attempts: usize,
    assembler_pass_attempts: usize,
    spike_execution_pass_attempts: usize,
    continuation_marker_reached_attempts: usize,
    successful_tohost_exit_attempts: usize,
    attempts_with_observed_target_operands: usize,
    planned_value_coverage_counts: BTreeMap<String, usize>,
    observed_target_value_class_counts: BTreeMap<String, usize>,
    csr_attempts: usize,
    csr_pure_read_attempts: usize,
    csr_write_attempts: usize,
    csr_read_only_address_attempts: usize,
    csr_post_write_readbacks: usize,
    csr_catalog_addresses_observed: usize,
    csr_catalog_addresses_omitted: usize,
    csr_address_counts: BTreeMap<String, usize>,
    csr_address_number_counts: BTreeMap<String, usize>,
    csr_value_pattern_counts: BTreeMap<String, usize>,
    csr_execution_risk_counts: BTreeMap<String, usize>,
    atomic_attempts: usize,
    atomic_observed_attempts: usize,
    atomic_unsatisfiable_attempts: usize,
    atomic_not_executed_attempts: usize,
}

#[derive(Debug, Serialize)]
struct CatalogStressReport {
    manifest: CatalogStressManifest,
    summary: CatalogStressSummary,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("catalog audit failed: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse();
    if args.timeout_secs == 0 {
        return Err("--timeout-secs must be nonzero".to_string());
    }
    if args.seed_count == 0 {
        return Err("--seed-count must be nonzero".to_string());
    }
    if args.jobs == 0 {
        return Err("--jobs must be nonzero".to_string());
    }
    if args.output.exists() {
        return Err(format!(
            "output directory already exists; choose a new path so an earlier baseline is never overwritten: {}",
            args.output.display()
        ));
    }
    if !args.spike.is_file() && args.spike.components().count() > 1 {
        return Err(format!(
            "Spike executable does not exist: {}",
            args.spike.display()
        ));
    }

    if args.mode == AuditMode::Minimize {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return reducer::run_failure_reducer(&args);
    }

    let plan = build_catalog_audit_plan(args.seed).map_err(|error| error.to_string())?;
    validate_frozen_plan(&plan)?;
    fs::create_dir_all(args.output.join("failures")).map_err(io_error)?;
    fs::create_dir_all(args.output.join("work")).map_err(io_error)?;
    write_json(args.output.join("catalog_plan.json"), &plan)?;

    // Multi-hart atomic execution has a distinct scenario denominator from
    // the catalog's one-final-status-per-instruction contract. Retain the
    // full catalog plan and emit provider-local observations; correctness is
    // left to normalized differential comparison across CPU providers.
    if args.mode == AuditMode::ConcurrencySweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_two_hart_atomic_sweep(&args, &plan);
    }
    if args.mode == AuditMode::ReservationSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_reservation_sweep(&args, &plan);
    }
    if args.mode == AuditMode::WaitSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_wait_sweep(&args, &plan);
    }
    if args.mode == AuditMode::HintSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_hint_sweep(&args, &plan);
    }
    if args.mode == AuditMode::CboSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_cbo_sweep(&args, &plan);
    }
    if args.mode == AuditMode::FenceISweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_fence_i_sweep(&args, &plan);
    }
    if args.mode == AuditMode::RemoteFenceISweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_remote_fence_i_sweep(&args, &plan);
    }
    if args.mode == AuditMode::PrefetchSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_prefetch_sweep(&args, &plan);
    }
    if args.mode == AuditMode::MultiHartExitStress {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_multi_hart_exit_stress(&args, &plan);
    }
    if args.mode == AuditMode::NWayExitStress {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return nway::run_nway_exit_stress(&args, &plan);
    }
    if args.mode == AuditMode::PlatformSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return platform::run_platform_sweep(&args, &plan);
    }
    if args.mode == AuditMode::MultihartSweep {
        unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };
        return run_multihart_sweep(&args, &plan);
    }

    let catalog_variant_total = plan
        .instructions
        .iter()
        .map(|instruction| instruction.variants.len())
        .sum::<usize>();
    let csr_catalog = checked_in_standard_csr_catalog();
    if csr_catalog.csrs.len() != FROZEN_CSR_CATALOG_TOTAL {
        return Err(format!(
            "frozen CSR catalog denominator changed: expected {FROZEN_CSR_CATALOG_TOTAL}, got {}",
            csr_catalog.csrs.len()
        ));
    }
    if csr_catalog.source.commit != FROZEN_UNIFIED_DB_COMMIT {
        return Err(format!(
            "frozen CSR catalog source changed: expected {FROZEN_UNIFIED_DB_COMMIT}, got {}",
            csr_catalog.source.commit
        ));
    }
    let default_seed_count = args.default_seed_count();
    let csr_seed_count = args.csr_seed_count();
    let planned_variant_attempt_total =
        plan.instructions
            .iter()
            .try_fold(0usize, |total, instruction| {
                instruction
                    .variants
                    .len()
                    .checked_mul(args.effective_seed_count_for(instruction))
                    .and_then(|attempts| total.checked_add(attempts))
                    .ok_or_else(|| "planned variant-attempt total overflowed usize".to_string())
            })?;
    let manifest = CatalogStressManifest {
        // Version 3 records the optional typed AMO/CAS transition sweep in
        // the companion stress report.
        schema_version: 3,
        root_seed: args.seed,
        mode: args.mode,
        sweep_root_seeds: (0..default_seed_count.max(csr_seed_count))
            .map(|index| derive_sweep_root_seed(args.seed, index))
            .collect(),
        default_seed_count,
        csr_seed_count,
        jobs: args.jobs,
        catalog_total: plan.catalog_total,
        catalog_variant_total,
        csr_catalog_total: csr_catalog.csrs.len(),
        planned_variant_attempt_total,
    };
    write_json(args.output.join("catalog_stress_manifest.json"), &manifest)?;

    unsafe { std::env::set_var(SPIKE_BINARY_ENV, &args.spike) };

    let records = run_all_records(&args, &plan)?;

    let report = CatalogAuditReport::from_records(&plan, records);
    // Always write the report first.  If an invariant fails, the malformed output remains
    // available for diagnosis while the command still exits unsuccessfully.
    write_json(args.output.join("catalog_audit.json"), &report)?;
    fs::write(
        args.output.join("catalog_audit.md"),
        report.render_markdown(),
    )
    .map_err(io_error)?;
    report
        .validate_against_plan(&plan)
        .map_err(|error| error.to_string())?;
    let stress_summary = summarize_stress_attempts(&report, &manifest)?;
    let stress_report = CatalogStressReport {
        manifest,
        summary: stress_summary,
    };
    write_json(args.output.join("catalog_stress.json"), &stress_report)?;
    fs::write(
        args.output.join("catalog_value_coverage.md"),
        render_value_coverage_markdown(&stress_report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;

    println!(
        "catalog audit complete: total={} reported={} omitted={} normal_exit={} variant_attempts={} default_seed_count={} csr_seed_count={} jobs={} output={}",
        report.summary.catalog_total,
        report.summary.reported_total,
        report.summary.silently_omitted,
        report.summary.normal_exit,
        stress_report.summary.reported_variant_attempt_total,
        stress_report.manifest.default_seed_count,
        stress_report.manifest.csr_seed_count,
        stress_report.manifest.jobs,
        args.output.display()
    );
    Ok(())
}

fn render_value_coverage_markdown(report: &CatalogStressReport) -> String {
    let mut markdown = String::new();
    markdown.push_str("# Catalog value coverage\n\n");
    markdown.push_str(&format!("- mode: `{:?}`\n", report.manifest.mode));
    markdown.push_str(&format!(
        "- variant attempts: `{}` / `{}`\n",
        report.summary.reported_variant_attempt_total, report.summary.planned_variant_attempt_total
    ));
    markdown.push_str(&format!(
        "- silently omitted attempts: `{}`\n",
        report.summary.silently_omitted_variant_attempts
    ));
    markdown.push_str(&format!(
        "- attempts with reconstructed target operands: `{}`\n\n",
        report.summary.attempts_with_observed_target_operands
    ));
    markdown.push_str("## Planned coverage domains\n\n");
    markdown.push_str("| Domain | Attempts |\n| --- | ---: |\n");
    for (domain, count) in &report.summary.planned_value_coverage_counts {
        markdown.push_str(&format!("| `{domain}` | {count} |\n"));
    }
    markdown.push_str("\n## Values observed immediately before targets\n\n");
    markdown.push_str("| Value class | Operand observations |\n| --- | ---: |\n");
    for (class, count) in &report.summary.observed_target_value_class_counts {
        markdown.push_str(&format!("| `{class}` | {count} |\n"));
    }
    markdown.push_str("\n## CSR access and readback coverage\n\n");
    markdown.push_str(&format!(
        "- CSR attempts: `{}`\n- pure reads: `{}`\n- writes: `{}`\n- read-only addresses: `{}`\n- post-write readbacks captured: `{}`\n- frozen CSR catalog addresses observed: `{}` / `{}`\n- silently omitted CSR addresses: `{}`\n\n",
        report.summary.csr_attempts,
        report.summary.csr_pure_read_attempts,
        report.summary.csr_write_attempts,
        report.summary.csr_read_only_address_attempts,
        report.summary.csr_post_write_readbacks,
        report.summary.csr_catalog_addresses_observed,
        report.manifest.csr_catalog_total,
        report.summary.csr_catalog_addresses_omitted,
    ));
    markdown.push_str("### CSR addresses\n\n| Address | Attempts |\n| --- | ---: |\n");
    for (address, count) in &report.summary.csr_address_counts {
        markdown.push_str(&format!("| `{address}` | {count} |\n"));
    }
    markdown.push_str("\n### CSR encodings\n\n| Encoding | Attempts |\n| --- | ---: |\n");
    for (address, count) in &report.summary.csr_address_number_counts {
        markdown.push_str(&format!("| `{address}` | {count} |\n"));
    }
    markdown.push_str("\n### CSR value patterns\n\n| Pattern | Attempts |\n| --- | ---: |\n");
    for (pattern, count) in &report.summary.csr_value_pattern_counts {
        markdown.push_str(&format!("| `{pattern}` | {count} |\n"));
    }
    markdown.push_str("\n### CSR execution risks\n\n| Risk | Attempts |\n| --- | ---: |\n");
    for (risk, count) in &report.summary.csr_execution_risk_counts {
        markdown.push_str(&format!("| `{risk}` | {count} |\n"));
    }
    markdown.push_str("\n## Typed AMO/CAS transition coverage\n\n");
    markdown.push_str(&format!(
        "- typed atomic attempts: `{}`\n- provider observations recorded: `{}`\n- explicitly unsatisfiable input alias/value configurations: `{}`\n- not executed because the base attempt failed: `{}`\n\n",
        report.summary.atomic_attempts,
        report.summary.atomic_observed_attempts,
        report.summary.atomic_unsatisfiable_attempts,
        report.summary.atomic_not_executed_attempts,
    ));
    markdown
}

#[derive(Debug, Serialize)]
struct MultihartSweepChild {
    mode: AuditMode,
    output_directory: String,
    report_file: String,
    runner_succeeded: bool,
    runner_error: Option<String>,
    planned_scenarios: Option<usize>,
    reported_scenarios: Option<usize>,
    silently_omitted: Option<usize>,
    mutually_exclusive_status_total: Option<usize>,
}

#[derive(Debug, Serialize)]
struct MultihartSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scope: &'static str,
    children: Vec<MultihartSweepChild>,
    planned_child_count: usize,
    reported_child_count: usize,
    silently_omitted_children: usize,
}

/// Run every currently implemented multi-hart family in one command.
///
/// This is intentionally an orchestration layer rather than a second
/// implementation of the capsules.  Each child keeps its own denominator,
/// typed target and replay artifacts.  The aggregate validates the common
/// scenario invariants and fails if any child runner reports an actionable
/// termination/protocol error; capability and platform gaps remain explicit
/// rows in the child reports.
fn run_multihart_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    const CHILDREN: &[(AuditMode, &str, &str)] = &[
        (
            AuditMode::ConcurrencySweep,
            "concurrency",
            "concurrency_scenarios.json",
        ),
        (
            AuditMode::ReservationSweep,
            "reservation",
            "reservation_scenarios.json",
        ),
        (AuditMode::WaitSweep, "wait", "wait_scenarios.json"),
        (AuditMode::HintSweep, "hint", "hint_scenarios.json"),
        (AuditMode::CboSweep, "cbo", "cbo_scenarios.json"),
        (AuditMode::FenceISweep, "fence_i", "fence_i_scenarios.json"),
        (
            AuditMode::RemoteFenceISweep,
            "remote_fence_i",
            "remote_fence_i_scenarios.json",
        ),
        (
            AuditMode::PrefetchSweep,
            "prefetch",
            "prefetch_scenarios.json",
        ),
        (
            AuditMode::MultiHartExitStress,
            "exit_stress",
            "multi_hart_exit_stress.json",
        ),
        (
            AuditMode::NWayExitStress,
            "nway_exit",
            "nway_exit_stress.json",
        ),
        (AuditMode::PlatformSweep, "platform", "platform_sweep.json"),
    ];

    let mut children = Vec::with_capacity(CHILDREN.len());
    let mut runner_errors = Vec::new();
    for (mode, name, report_name) in CHILDREN {
        let child_output = args.output.join(name);
        fs::create_dir_all(child_output.join("failures")).map_err(io_error)?;
        fs::create_dir_all(child_output.join("work")).map_err(io_error)?;
        write_json(child_output.join("catalog_plan.json"), plan)?;

        let mut child_args = args.clone();
        child_args.mode = *mode;
        child_args.output = child_output.clone();
        let runner_result = match mode {
            AuditMode::ConcurrencySweep => run_two_hart_atomic_sweep(&child_args, plan),
            AuditMode::ReservationSweep => run_reservation_sweep(&child_args, plan),
            AuditMode::WaitSweep => run_wait_sweep(&child_args, plan),
            AuditMode::HintSweep => run_hint_sweep(&child_args, plan),
            AuditMode::CboSweep => run_cbo_sweep(&child_args, plan),
            AuditMode::FenceISweep => run_fence_i_sweep(&child_args, plan),
            AuditMode::RemoteFenceISweep => run_remote_fence_i_sweep(&child_args, plan),
            AuditMode::PrefetchSweep => run_prefetch_sweep(&child_args, plan),
            AuditMode::MultiHartExitStress => run_multi_hart_exit_stress(&child_args, plan),
            AuditMode::NWayExitStress => nway::run_nway_exit_stress(&child_args, plan),
            AuditMode::PlatformSweep => platform::run_platform_sweep(&child_args, plan),
            AuditMode::Baseline
            | AuditMode::ValueSweep
            | AuditMode::CsrSweep
            | AuditMode::AtomicSweep
            | AuditMode::MultihartSweep
            | AuditMode::Minimize => Err(format!("mode {mode:?} is not a multi-hart child")),
        };
        let mut child = MultihartSweepChild {
            mode: *mode,
            output_directory: child_output.display().to_string(),
            report_file: child_output.join(report_name).display().to_string(),
            runner_succeeded: runner_result.is_ok(),
            runner_error: runner_result.as_ref().err().cloned(),
            planned_scenarios: None,
            reported_scenarios: None,
            silently_omitted: None,
            mutually_exclusive_status_total: None,
        };
        if let Err(error) = runner_result {
            runner_errors.push(format!("{mode:?}: {error}"));
        }
        let report_path = child_output.join(report_name);
        match read_multihart_child_summary(&report_path) {
            Ok(summary) => {
                child.planned_scenarios = Some(summary.0);
                child.reported_scenarios = Some(summary.1);
                child.silently_omitted = Some(summary.2);
                child.mutually_exclusive_status_total = Some(summary.3);
                if summary.0 != summary.1 || summary.2 != 0 || summary.3 != summary.1 {
                    runner_errors.push(format!(
                        "{mode:?}: child invariant failed planned={} reported={} omitted={} status_total={}",
                        summary.0, summary.1, summary.2, summary.3
                    ));
                }
            }
            Err(error) => runner_errors.push(format!("{mode:?}: {error}")),
        }
        children.push(child);
    }

    let report = MultihartSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scope: "All currently implemented typed multi-hart termination, atomic, reservation, hint, fence, and platform-contract denominators.",
        planned_child_count: CHILDREN.len(),
        reported_child_count: children.len(),
        silently_omitted_children: CHILDREN.len().saturating_sub(children.len()),
        children,
    };
    write_json(args.output.join("multihart_sweep.json"), &report)?;
    fs::write(
        args.output.join("multihart_sweep.md"),
        render_multihart_sweep_markdown(&report),
    )
    .map_err(io_error)?;
    if report.planned_child_count != report.reported_child_count
        || report.silently_omitted_children != 0
        || !runner_errors.is_empty()
    {
        return Err(format!(
            "multi-hart aggregate failed ({} errors); report={}",
            runner_errors.len(),
            args.output.join("multihart_sweep.json").display()
        ));
    }
    println!(
        "multi-hart aggregate complete: children={} output={}",
        report.reported_child_count,
        args.output.display()
    );
    Ok(())
}

fn read_multihart_child_summary(path: &Path) -> Result<(usize, usize, usize, usize), String> {
    let bytes = fs::read(path).map_err(io_error)?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("cannot parse {}: {error}", path.display()))?;
    let summary = value
        .get("summary")
        .ok_or_else(|| format!("{} has no summary object", path.display()))?;
    let planned = summary
        .get("planned_scenarios")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("{} summary has no planned_scenarios", path.display()))?
        as usize;
    let reported = summary
        .get("reported_scenarios")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("{} summary has no reported_scenarios", path.display()))?
        as usize;
    let omitted = summary
        .get("silently_omitted")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("{} summary has no silently_omitted", path.display()))?
        as usize;
    let status_total = summary
        .get("mutually_exclusive_status_total")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            format!(
                "{} summary has no mutually_exclusive_status_total",
                path.display()
            )
        })? as usize;
    Ok((planned, reported, omitted, status_total))
}

fn render_multihart_sweep_markdown(report: &MultihartSweepReport) -> String {
    let mut markdown = format!(
        "# Multi-hart aggregate sweep\n\n- Unified DB: `{}`\n- children: `{}` / `{}`\n- silently omitted children: `{}`\n\n| Mode | Child scenarios | Reported | Omitted | Status total | Runner | Report |\n| --- | ---: | ---: | ---: | ---: | --- | --- |\n",
        report.frozen_unified_db_commit,
        report.reported_child_count,
        report.planned_child_count,
        report.silently_omitted_children,
    );
    for child in &report.children {
        markdown.push_str(&format!(
            "| `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` |\n",
            format!("{:?}", child.mode),
            child
                .planned_scenarios
                .map_or_else(|| "-".into(), |v| v.to_string()),
            child
                .reported_scenarios
                .map_or_else(|| "-".into(), |v| v.to_string()),
            child
                .silently_omitted
                .map_or_else(|| "-".into(), |v| v.to_string()),
            child
                .mutually_exclusive_status_total
                .map_or_else(|| "-".into(), |v| v.to_string()),
            if child.runner_succeeded {
                "OK"
            } else {
                "FAILED"
            },
            child.report_file,
        ));
        if let Some(error) = &child.runner_error {
            markdown.push_str(&format!(
                "\n> `{}`: {}\n",
                format!("{:?}", child.mode),
                error
            ));
        }
    }
    markdown
}

/// Final status for one two-hart scenario.  This deliberately is not a
/// `CatalogAuditStatus`: catalog rows have exactly one GNU/Spike terminal
/// status, whereas a concurrency scenario additionally needs to distinguish a
/// protocol failure from an incomplete or failed execution observation.
///
/// Unlike `ConcurrencyScenarioStatus`, this status intentionally contains no
/// architectural-result category.  The exit stress is a generator and Spike
/// liveness test: an instruction is useful here when both harts retire their
/// requested typed targets, reach their own continuation marker, and the
/// capsule writes a successful `tohost` exit before the limit/deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum MultiHartExitStressStatus {
    Pass,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MarkerNotReached,
    NormalExitFailed,
    HarnessProtocolFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum MultiHartAddressTopology {
    /// Both harts use exactly the same naturally aligned object.
    Shared,
    /// The objects are sixteen bytes apart in a common cache-line-sized area.
    Adjacent,
    /// Each hart uses a separate aligned object.
    Disjoint,
}

#[derive(Debug, Clone, Serialize)]
struct MultiHartExitTarget {
    instruction_name: String,
    extension: String,
    source_typed_opcode: String,
    generated_instruction: String,
}

#[derive(Debug, Clone, Serialize)]
struct MultiHartExitStressScenario {
    scenario_id: String,
    anchor_instruction: String,
    extension: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    schedule_seed: u64,
    address_topology: MultiHartAddressTopology,
    lifecycle: MultihartLifecyclePlan,
    completion_owner_hart: usize,
    memory_layout_contract: MultihartMemoryLayoutContract,
    memory_objects: Vec<MultihartMemoryObject>,
    hart0_delay_nops: usize,
    hart1_delay_nops: usize,
    hart0_targets: Vec<MultiHartExitTarget>,
    hart1_targets: Vec<MultiHartExitTarget>,
    target_pcs_hart0: Vec<Option<u64>>,
    target_pcs_hart1: Vec<Option<u64>>,
    marker_pc_hart0: Option<u64>,
    marker_pc_hart1: Option<u64>,
    targets_committed_hart0: usize,
    targets_committed_hart1: usize,
    marker_reached_hart0: bool,
    marker_reached_hart1: bool,
    expected_exception_policy: String,
    observed_exception: Option<String>,
    continuation_resume_observed: Option<bool>,
    normal_exit: bool,
    final_status: MultiHartExitStressStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct MultiHartExitStressSummary {
    catalog_total: usize,
    eligible_records: usize,
    eligible_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<MultiHartExitStressStatus, usize>,
    target_slots_per_hart: usize,
    planned_target_commits: usize,
    target_commits_hart0: usize,
    target_commits_hart1: usize,
    markers_reached_both: usize,
    normal_exit: usize,
    completion_owner_counts: BTreeMap<usize, usize>,
}

#[derive(Debug, Serialize)]
struct MultiHartExitStressReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scope: &'static str,
    non_claims: &'static str,
    scenarios: Vec<MultiHartExitStressScenario>,
    summary: MultiHartExitStressSummary,
}

/// A multi-hart normal-exit capsule can safely drive these typed classes with
/// a data object owned by the harness.  We deliberately exclude WRS and WFI:
/// their useful behaviour is waiting, and forcing their exit needs an explicit
/// reservation-writer or interrupt environment.  Those have their own typed
/// capsules (`wait-sweep` and the platform-boundary report) rather than a
/// misleading generic timeout workaround.
fn is_multi_hart_exit_stress_eligible(instruction: &CatalogInstructionAuditPlan) -> bool {
    lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .is_some_and(|semantics| {
            matches!(
                semantics.class,
                MemoryConcurrencyClass::AtomicRmw
                    | MemoryConcurrencyClass::CompareAndSwap
                    | MemoryConcurrencyClass::LoadReserved
                    | MemoryConcurrencyClass::StoreConditional
                    | MemoryConcurrencyClass::AcquireLoad
                    | MemoryConcurrencyClass::ReleaseStore
            )
        })
}

/// Full-denominator two-hart liveness stress for the ordinary shared-memory
/// instruction families.  A scenario is anchored at every eligible catalog
/// variant, but each hart then receives a short random stream of compatible
/// typed targets.  Compatibility means the exact requested extension set is
/// identical: the stress runner never quietly enlarges an ISA just to create a
/// more interesting pair of instructions.
fn run_multi_hart_exit_stress(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let eligible = plan
        .instructions
        .iter()
        .filter(|instruction| is_multi_hart_exit_stress_eligible(instruction))
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return Err("multi-hart exit stress found no typed shared-memory records".to_string());
    }

    let mut scenarios = Vec::new();
    let mut eligible_variants = 0usize;
    for instruction in &eligible {
        for variant in &instruction.variants {
            eligible_variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_multi_hart_exit_stress_scenario(
                    args,
                    plan,
                    instruction,
                    &variant,
                    sweep_index,
                )?);
            }
        }
    }

    let mut status_counts = BTreeMap::new();
    let mut completion_owner_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
        *completion_owner_counts
            .entry(scenario.completion_owner_hart)
            .or_insert(0) += 1;
    }
    let target_slots = args.multi_hart_targets_per_hart;
    let summary = MultiHartExitStressSummary {
        catalog_total: plan.catalog_total,
        eligible_records: eligible.len(),
        eligible_variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_slots_per_hart: target_slots,
        planned_target_commits: scenarios.len() * target_slots * 2,
        target_commits_hart0: scenarios
            .iter()
            .map(|scenario| scenario.targets_committed_hart0)
            .sum(),
        target_commits_hart1: scenarios
            .iter()
            .map(|scenario| scenario.targets_committed_hart1)
            .sum(),
        markers_reached_both: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached_hart0 && scenario.marker_reached_hart1)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        completion_owner_counts,
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "multi-hart exit-stress invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total
        ));
    }
    let report = MultiHartExitStressReport {
        schema_version: 3,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scope: "Random two-hart execution/termination stress for typed AMO, CAS, LR/SC, and Zalasr acquire/release targets.",
        non_claims: "PASS means only that every requested target retired, both continuation markers retired, and Spike reached tohost before its instruction limit and wall-clock deadline. It does not judge Spike's atomic result, reservation semantics, ordering, coherence, or RVWMO conformance.",
        scenarios,
        summary,
    };
    write_json(args.output.join("multi_hart_exit_stress.json"), &report)?;
    fs::write(
        args.output.join("multi_hart_exit_stress.md"),
        render_multi_hart_exit_stress_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;

    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                MultiHartExitStressStatus::Pass
                    | MultiHartExitStressStatus::AssemblerUnsupported
                    | MultiHartExitStressStatus::SpikeUnsupported
                    | MultiHartExitStressStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "multi-hart exit stress found {actionable} generation or termination failures; report={}",
            args.output.join("multi_hart_exit_stress.json").display()
        ));
    }
    println!(
        "multi-hart exit stress complete: eligible_records={} scenarios={} normal_exit={} output={}",
        report.summary.eligible_records,
        report.summary.reported_scenarios,
        report.summary.normal_exit,
        args.output.display()
    );
    Ok(())
}

fn render_multi_hart_exit_stress_markdown(report: &MultiHartExitStressReport) -> String {
    let summary = &report.summary;
    let mut markdown = format!(
        "# Multi-hart random exit stress\n\n- Unified DB: `{}`\n- scope: {}\n- eligible records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- targets per hart: `{}`\n- committed target slots (hart 0 / hart 1 / planned): `{}` / `{}` / `{}`\n- both markers / normal exits: `{}` / `{}`\n- completion owners: `{:?}`\n\n## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n",
        report.frozen_unified_db_commit,
        report.scope,
        summary.eligible_records,
        summary.eligible_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_slots_per_hart,
        summary.target_commits_hart0,
        summary.target_commits_hart1,
        summary.planned_target_commits,
        summary.markers_reached_both,
        summary.normal_exit,
        summary.completion_owner_counts,
    );
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str(&format!("\n{}\n", report.non_claims));
    markdown
}

fn run_multi_hart_exit_stress_scenario(
    args: &Args,
    plan: &CatalogAuditPlan,
    anchor: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<MultiHartExitStressScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        anchor.trace_id,
        sanitize_component(&anchor.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed
    );
    let work_dir = args.output.join("work").join("multi_hart_exit").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let schedule_seed = derive_sweep_root_seed(
        args.seed ^ variant.generation_seed ^ 0x4d55_4c54_495f_4841,
        sweep_index,
    );
    let mut rng = StdRng::seed_from_u64(schedule_seed);
    let address_topology = match rng.random_range(0..3) {
        0 => MultiHartAddressTopology::Shared,
        1 => MultiHartAddressTopology::Adjacent,
        _ => MultiHartAddressTopology::Disjoint,
    };
    let completion_owner_hart = rng.random_range(0..2);
    let lifecycle = MultihartLifecyclePlan::new(
        2,
        MULTI_HART_EXIT_STRESS_WAIT_BUDGET as u32,
        completion_owner_hart as u32,
    )
    .map_err(|error| format!("invalid multi-hart lifecycle contract: {error}"))?;
    let memory_layout_contract = MultihartMemoryLayoutContract {
        cache_block_size_bytes: Some(64),
        ..MultihartMemoryLayoutContract::default()
    };
    memory_layout_contract
        .validate()
        .map_err(|error| format!("invalid multi-hart memory layout contract: {error}"))?;
    let memory_objects = ["stress_object", "stress_object_h1"]
        .into_iter()
        .map(|object_id| MultihartMemoryObject {
            object_id: object_id.to_string(),
            virtual_address: None,
            physical_address: None,
            size_bytes: 64,
            alignment_bytes: 64,
            pma: MultihartPmaDomain::CacheableCoherentMainMemory,
            ownership: MultihartMemoryOwnership::Shared,
            owner_hart: None,
            alias_relation: MultihartAliasRelation::NoAlias,
            readable: true,
            writable: true,
            executable: false,
            cacheable: true,
            coherent: true,
        })
        .collect::<Vec<_>>();
    for object in &memory_objects {
        memory_layout_contract
            .validate_object(object)
            .map_err(|error| format!("invalid multi-hart memory object: {error}"))?;
    }
    let mut scenario = MultiHartExitStressScenario {
        scenario_id: format!("multi-hart-exit-{slug}"),
        anchor_instruction: anchor.instruction_name.clone(),
        extension: anchor.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        schedule_seed,
        address_topology,
        lifecycle,
        completion_owner_hart,
        memory_layout_contract,
        memory_objects,
        hart0_delay_nops: rng.random_range(0..=31),
        hart1_delay_nops: rng.random_range(0..=31),
        hart0_targets: Vec::new(),
        hart1_targets: Vec::new(),
        target_pcs_hart0: Vec::new(),
        target_pcs_hart1: Vec::new(),
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        targets_committed_hart0: 0,
        targets_committed_hart1: 0,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        expected_exception_policy: "NONE_EXPECTED".to_string(),
        observed_exception: None,
        continuation_resume_observed: None,
        normal_exit: false,
        final_status: MultiHartExitStressStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    write_json(work_dir.join("lifecycle.json"), &scenario.lifecycle)?;
    write_json(
        work_dir.join("memory_layout_contract.json"),
        &scenario.memory_layout_contract,
    )?;
    write_json(
        work_dir.join("memory_objects.json"),
        &scenario.memory_objects,
    )?;

    let peers = plan
        .instructions
        .iter()
        .flat_map(|instruction| {
            instruction
                .variants
                .iter()
                .map(move |candidate| (instruction, candidate))
        })
        .filter(|(instruction, candidate)| {
            is_multi_hart_exit_stress_eligible(instruction)
                && instruction.extension == anchor.extension
                && candidate.isa_base == variant.isa_base
                && candidate.exact_requested_extension_set == variant.exact_requested_extension_set
        })
        .collect::<Vec<_>>();
    if peers.is_empty() {
        scenario.final_status = MultiHartExitStressStatus::HarnessProtocolFailed;
        scenario.failure_detail =
            Some("no exact-extension peer was available for anchor".to_string());
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::MultiHartExitStress,
        sweep_index,
        false,
    );
    for hart in 0..2 {
        for slot in 0..args.multi_hart_targets_per_hart {
            let (instruction, peer_variant) = if hart == 0 && slot == 0 {
                (anchor, variant)
            } else {
                peers[rng.random_range(0..peers.len())]
            };
            let generated_variant = variant_for_sweep(
                peer_variant,
                schedule_seed ^ ((hart as u64) << 32) ^ slot as u64,
                slot + 1,
            );
            let target =
                match generate_multi_hart_exit_target(instruction, &generated_variant, &config) {
                    Ok(target) => target,
                    Err((status, detail)) => {
                        scenario.final_status = match status {
                            CatalogAuditStatus::DependencyRejected => {
                                MultiHartExitStressStatus::DependencyRejected
                            }
                            _ => MultiHartExitStressStatus::GenerationFailed,
                        };
                        scenario.failure_detail = Some(detail);
                        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
                    }
                };
            if hart == 0 {
                scenario.hart0_targets.push(target);
            } else {
                scenario.hart1_targets.push(target);
            }
        }
    }
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = MultiHartExitStressStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
        }
    };
    let assembly = render_multi_hart_exit_stress_assembly_with_owner(
        variant.isa_base,
        &scenario.hart0_targets,
        &scenario.hart1_targets,
        scenario.address_topology,
        scenario.hart0_delay_nops,
        scenario.hart1_delay_nops,
        scenario.completion_owner_hart,
    );
    let asm_path = work_dir.join("scenario.s");
    fs::write(&asm_path, assembly).map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                MultiHartExitStressStatus::DependencyRejected
            } else {
                MultiHartExitStressStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = (0..args.multi_hart_targets_per_hart)
        .flat_map(|slot| {
            [
                (format!("h0_target_{slot}"), 0usize, slot),
                (format!("h1_target_{slot}"), 1usize, slot),
            ]
        })
        .chain([
            ("h0_marker".to_string(), 2usize, 0usize),
            ("h1_marker".to_string(), 3usize, 0usize),
            ("tohost".to_string(), 4usize, 0usize),
        ])
        .map(|(label, kind, slot)| {
            disassembly_label_address(&disassembly, &label).map(|pc| ((kind, slot), pc))
        })
        .collect::<Result<BTreeMap<_, _>, _>>();
    let labels = match labels {
        Ok(labels) => labels,
        Err(detail) => {
            scenario.final_status = MultiHartExitStressStatus::HarnessProtocolFailed;
            scenario.failure_detail = Some(detail);
            return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
        }
    };
    scenario.target_pcs_hart0 = (0..args.multi_hart_targets_per_hart)
        .map(|slot| labels.get(&(0, slot)).copied())
        .collect();
    scenario.target_pcs_hart1 = (0..args.multi_hart_targets_per_hart)
        .map(|slot| labels.get(&(1, slot)).copied())
        .collect();
    scenario.marker_pc_hart0 = labels.get(&(2, 0)).copied();
    scenario.marker_pc_hart1 = labels.get(&(3, 0)).copied();
    write_two_hart_spike_command_with_limit(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
        MULTI_HART_EXIT_STRESS_INSTRUCTION_LIMIT,
    )?;
    let spike = run_two_hart_spike_with_limit(
        args,
        &work_dir,
        &extensions,
        &build.executable_file,
        MULTI_HART_EXIT_STRESS_INSTRUCTION_LIMIT,
    )?;
    if spike.timed_out {
        scenario.final_status = MultiHartExitStressStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike_log_has_illegal_instruction(&spike.stderr) {
            MultiHartExitStressStatus::SpikeUnsupported
        } else {
            MultiHartExitStressStatus::HarnessProtocolFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    scenario.targets_committed_hart0 = scenario
        .target_pcs_hart0
        .iter()
        .flatten()
        .filter(|pc| spike_committed_at(&spike.stderr, 0, **pc))
        .count();
    scenario.targets_committed_hart1 = scenario
        .target_pcs_hart1
        .iter()
        .flatten()
        .filter(|pc| spike_committed_at(&spike.stderr, 1, **pc))
        .count();
    scenario.marker_reached_hart0 = spike_committed_at(&spike.stderr, 0, labels[&(2, 0)]);
    scenario.marker_reached_hart1 = spike_committed_at(&spike.stderr, 1, labels[&(3, 0)]);
    scenario.observed_exception = spike
        .stderr
        .lines()
        .find(|line| line.to_ascii_lowercase().contains("exception"))
        .map(str::to_string);
    scenario.continuation_resume_observed =
        Some(scenario.marker_reached_hart0 && scenario.marker_reached_hart1);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&(4, 0)]);
    if scenario.targets_committed_hart0 != args.multi_hart_targets_per_hart
        || scenario.targets_committed_hart1 != args.multi_hart_targets_per_hart
    {
        scenario.final_status = MultiHartExitStressStatus::TargetNotCommitted;
        scenario.failure_detail =
            Some("one or more requested typed targets did not commit".to_string());
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached_hart0 || !scenario.marker_reached_hart1 {
        scenario.final_status = MultiHartExitStressStatus::MarkerNotReached;
        scenario.failure_detail =
            Some("one or both continuation markers did not commit".to_string());
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = MultiHartExitStressStatus::NormalExitFailed;
        scenario.failure_detail =
            Some("no successful sole-owner tohost write observed".to_string());
        return preserve_multi_hart_exit_failure(args, scenario, &work_dir);
    }
    scenario.final_status = MultiHartExitStressStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn generate_multi_hart_exit_target(
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    config: &RandomConfig,
) -> Result<MultiHartExitTarget, (CatalogAuditStatus, String)> {
    let (mut sequences, source_typed_opcode) = generate_exact_target(instruction, variant, config)?;
    let target = sequences.first_mut().ok_or_else(|| {
        (
            CatalogAuditStatus::GenerationFailed,
            "generator returned no target".to_string(),
        )
    })?;
    let semantics = lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .ok_or_else(|| {
            (
                CatalogAuditStatus::GenerationFailed,
                "target has no typed concurrency metadata".to_string(),
            )
        })?;
    // Keep address/data/result roles disjoint from the synchronization
    // registers used by the harness.  This is role metadata, not a mnemonic
    // heuristic; CAS deliberately receives x10 for both compare and result.
    for (operand, register) in [
        (semantics.address_operand.as_deref(), 14),
        (semantics.data_operand.as_deref(), 12),
        (semantics.replacement_operand.as_deref(), 12),
        (semantics.compare_operand.as_deref(), 10),
        (semantics.result_operand.as_deref(), 10),
        (semantics.status_operand.as_deref(), 10),
    ] {
        if let Some(operand) = operand {
            atomic_set_target_register(&mut target.instruction, operand, register)
                .map_err(|detail| (CatalogAuditStatus::GenerationFailed, detail))?;
        }
    }
    Ok(MultiHartExitTarget {
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        source_typed_opcode,
        generated_instruction: target.instruction.to_string(),
    })
}

/// Render the finite two-hart exit capsule with an explicit completion owner.
/// The owner publishes `start_flag`, executes its own original typed targets,
/// waits only for the secondary hart's finite marker publication, and writes
/// the sole successful `tohost=1` value.  The secondary has one bounded start
/// wait, publishes its marker unconditionally after its target stream, and
/// parks.  No owner/secondary pair can form a circular wait.
fn render_multi_hart_exit_stress_assembly_with_owner(
    isa_base: ISABase,
    hart0_targets: &[MultiHartExitTarget],
    hart1_targets: &[MultiHartExitTarget],
    topology: MultiHartAddressTopology,
    hart0_delay_nops: usize,
    hart1_delay_nops: usize,
    completion_owner_hart: usize,
) -> String {
    assert!(
        completion_owner_hart < 2,
        "two-hart owner must be hart 0 or 1"
    );
    let secondary_hart = 1 - completion_owner_hart;
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    let target_lines = |hart: usize, targets: &[MultiHartExitTarget]| {
        targets
            .iter()
            .enumerate()
            .map(|(slot, target)| {
                format!(
                    "h{hart}_target_{slot}:\n    {}",
                    target.generated_instruction
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let nops = |count: usize| {
        (0..count)
            .map(|_| "    addi x0, x0, 0")
            .collect::<Vec<_>>()
            .join("\n")
    };
    let object_zeroing = match isa_base {
        ISABase::RV32 => {
            "    sw x0, 0(x14)\n    sw x0, 4(x14)\n    sw x0, 8(x14)\n    sw x0, 12(x14)\n    sw x0, 16(x14)\n    sw x0, 20(x14)"
        }
        ISABase::RV64 => "    sd x0, 0(x14)\n    sd x0, 8(x14)\n    sd x0, 16(x14)",
    };
    let hart1_address_setup = match topology {
        MultiHartAddressTopology::Shared => "    la x14, stress_object",
        MultiHartAddressTopology::Adjacent => "    la x14, stress_object\n    addi x14, x14, 16",
        MultiHartAddressTopology::Disjoint => "    la x14, stress_object_h1",
    };
    let address_setup_for_hart = |hart: usize| {
        if hart == 0 {
            "    la x14, stress_object".to_string()
        } else {
            hart1_address_setup.to_string()
        }
    };
    let targets_for_hart = |hart: usize| {
        if hart == 0 {
            hart0_targets
        } else {
            hart1_targets
        }
    };
    let delay_for_hart = |hart: usize| {
        if hart == 0 {
            hart0_delay_nops
        } else {
            hart1_delay_nops
        }
    };
    let owner_block = {
        let targets = target_lines(
            completion_owner_hart,
            targets_for_hart(completion_owner_hart),
        );
        let target_address = address_setup_for_hart(completion_owner_hart);
        let marker_value = 2020 + completion_owner_hart;
        let wait_label = format!("h{completion_owner_hart}_wait_marker{secondary_hart}");
        let complete_label = format!("h{completion_owner_hart}_marker");
        format!(
            r#"    # The completion owner initializes shared state and publishes the
    # only start transition.  Its final tohost write is unique.
    la x14, stress_object
{object_zeroing}
    la x14, stress_object_h1
{object_zeroing}
    la x24, start_flag
    sw x0, 0(x24)
    la x24, marker1_seen
    sw x0, 0(x24)
    fence rw, rw
    li x21, 1
    la x24, start_flag
    sw x21, 0(x24)
    fence rw, rw
{target_address}
    li x10, 0x13579bdf
    li x12, 0x2468ace1
{nops}
{targets}
    fence rw, rw
{complete_label}:
    addi x31, x0, {marker_value}
    li x23, {wait_budget}
{wait_label}:
    la x24, marker1_seen
    lw x22, 0(x24)
    bnez x22, h{completion_owner_hart}_complete
    addi x23, x23, -1
    bnez x23, {wait_label}
    j multi_hart_timeout
h{completion_owner_hart}_complete:
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b"#,
            object_zeroing = object_zeroing,
            target_address = target_address,
            nops = nops(delay_for_hart(completion_owner_hart)),
            targets = targets,
            complete_label = complete_label,
            marker_value = marker_value,
            wait_budget = MULTI_HART_EXIT_STRESS_WAIT_BUDGET,
            wait_label = wait_label,
            completion_owner_hart = completion_owner_hart,
            tohost_store = tohost_store,
        )
    };
    let secondary_block = {
        let targets = target_lines(secondary_hart, targets_for_hart(secondary_hart));
        let target_address = address_setup_for_hart(secondary_hart);
        let marker_value = 2020 + secondary_hart;
        format!(
            r#"    # The secondary has a bounded start wait and then publishes
    # its marker before parking; it never waits for the owner to exit.
    li x23, {wait_budget}
h{secondary_hart}_wait_start:
    la x24, start_flag
    lw x22, 0(x24)
    bnez x22, h{secondary_hart}_start_ready
    addi x23, x23, -1
    bnez x23, h{secondary_hart}_wait_start
    j multi_hart_timeout
h{secondary_hart}_start_ready:
    fence rw, rw
{target_address}
    li x10, 0x89abcdef
    li x12, 0x10203041
{nops}
{targets}
    fence rw, rw
h{secondary_hart}_marker:
    addi x31, x0, {marker_value}
    li x21, 1
    la x24, marker1_seen
    sw x21, 0(x24)
2:  wfi
    j 2b"#,
            wait_budget = MULTI_HART_EXIT_STRESS_WAIT_BUDGET,
            secondary_hart = secondary_hart,
            target_address = target_address,
            nops = nops(delay_for_hart(secondary_hart)),
            targets = targets,
            marker_value = marker_value,
        )
    };
    format!(
        r#".section .text
.globl _start
_start:
    csrr x10, mhartid
    bnez x10, hart1

hart0:
{hart0_block}

hart1:
{hart1_block}

multi_hart_timeout:
    li x21, 3
    la x24, tohost
    {tohost_store}
3:  wfi
    j 3b

.section .data
.align 6
stress_object: .zero 64
.align 6
stress_object_h1: .zero 64
.align 6
start_flag: .word 0
.align 6
marker1_seen: .word 0
.align 6
tohost: .dword 0
"#,
        hart0_block = if completion_owner_hart == 0 {
            owner_block.as_str()
        } else {
            secondary_block.as_str()
        },
        hart1_block = if completion_owner_hart == 1 {
            owner_block.as_str()
        } else {
            secondary_block.as_str()
        },
        tohost_store = tohost_store,
    )
}

fn preserve_multi_hart_exit_failure(
    args: &Args,
    mut scenario: MultiHartExitStressScenario,
    work_dir: &Path,
) -> Result<MultiHartExitStressScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum ConcurrencyScenarioStatus {
    /// The capsule executed and provider-local outputs were recorded. No
    /// single-provider semantic verdict is issued; result correctness belongs
    /// to normalized cross-provider differential comparison.
    ObservationOnly,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MarkerNotReached,
    NormalExitFailed,
    HarnessProtocolFailed,
}

#[derive(Debug, Clone, Serialize)]
struct TwoHartAtomicInputs {
    operation: riscv_instruction_types::AtomicSequenceOperation,
    access_width_bytes: u16,
    data_hex: String,
    compare_hex: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct TwoHartAtomicRegisters {
    address: Vec<String>,
    data: Vec<String>,
    destination: Vec<String>,
    final_observer: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct TwoHartAtomicScenario {
    scenario_id: String,
    instruction_name: String,
    extension: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    schedule_seed: u64,
    hart0_delay_nops: usize,
    hart1_delay_nops: usize,
    source_typed_opcode_hart0: String,
    source_typed_opcode_hart1: String,
    generated_instruction_sequence_hart0: Vec<String>,
    generated_instruction_sequence_hart1: Vec<String>,
    profile: AtomicInstructionProfile,
    initial_memory_hex: String,
    hart0_inputs: TwoHartAtomicInputs,
    hart1_inputs: TwoHartAtomicInputs,
    registers: TwoHartAtomicRegisters,
    physical_object_label: String,
    target_pc_hart0: Option<u64>,
    target_pc_hart1: Option<u64>,
    marker_pc_hart0: Option<u64>,
    marker_pc_hart1: Option<u64>,
    final_observer_pc_hart0: Option<u64>,
    final_observer_pc_hart1: Option<u64>,
    target_committed_hart0: bool,
    target_committed_hart1: bool,
    marker_reached_hart0: bool,
    marker_reached_hart1: bool,
    normal_exit: bool,
    observed_old_hart0_hex: Option<String>,
    observed_old_hart1_hex: Option<String>,
    observed_final_hart0_hex: Option<String>,
    observed_final_hart1_hex: Option<String>,
    final_status: ConcurrencyScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct TwoHartAtomicSummary {
    catalog_total: usize,
    catalog_records_with_direct_atomic_profile: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<ConcurrencyScenarioStatus, usize>,
    target_committed_both: usize,
    marker_reached_both: usize,
    normal_exit: usize,
    completed_observation_only: usize,
}

#[derive(Debug, Serialize)]
struct TwoHartAtomicReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    schedule_seed_formula: &'static str,
    scenarios: Vec<TwoHartAtomicScenario>,
    summary: TwoHartAtomicSummary,
}

const TWO_HART_OBJECT_LABEL: &str = "atomic_object";
const TWO_HART_INSTRUCTION_LIMIT: u64 = 50_000;
/// Exit-stress capsules have bounded straight-line bodies.  A small limit
/// turns an unsupported instruction that repeatedly traps at the reset vector
/// into a prompt, reproducible capability result instead of spending tens of
/// thousands of commit-log lines in a non-progress loop.
const MULTI_HART_EXIT_STRESS_INSTRUCTION_LIMIT: u64 = 20_000;

/// Run every direct Zaamo/Zabha/Zacas variant through a real two-hart
/// capsule.  Both harts execute the same original typed catalog target, with
/// independently planned data/compare values.  This avoids manufacturing a
/// cross-extension opcode pair or widening the requested extension set.
fn run_two_hart_atomic_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let direct_records = plan
        .instructions
        .iter()
        .filter(|instruction| matches!(instruction.extension.as_str(), "Zaamo" | "Zabha" | "Zacas"))
        .collect::<Vec<_>>();
    if direct_records.len() != 164 {
        return Err(format!(
            "frozen direct AMO/CAS record denominator changed: expected 164, got {}",
            direct_records.len()
        ));
    }

    let mut scenarios = Vec::new();
    for instruction in direct_records {
        for variant in &instruction.variants {
            // A direct atomic record can own one or both XLEN variants.  The
            // profile check remains authoritative, so parser/catalog changes
            // cannot silently produce a non-atomic scenario.
            if atomic_profile_for(instruction, variant.isa_base)?.is_none() {
                return Err(format!(
                    "direct atomic record `{}` {:?} lacks typed profile",
                    instruction.instruction_name, variant.isa_base
                ));
            }
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_two_hart_atomic_scenario(
                    args,
                    instruction,
                    &variant,
                    sweep_index,
                )?);
            }
        }
    }

    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = TwoHartAtomicSummary {
        catalog_total: plan.catalog_total,
        catalog_records_with_direct_atomic_profile: 164,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed_both: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed_hart0 && scenario.target_committed_hart1)
            .count(),
        marker_reached_both: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached_hart0 && scenario.marker_reached_hart1)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        completed_observation_only: scenarios
            .iter()
            .filter(|scenario| scenario.final_status == ConcurrencyScenarioStatus::ObservationOnly)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "two-hart scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total
        ));
    }
    let report = TwoHartAtomicReport {
        schema_version: 2,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        schedule_seed_formula: "SplitMix64(root_seed xor variant_seed xor 0x54574f5f48415254)",
        scenarios,
        summary,
    };
    write_json(args.output.join("concurrency_scenarios.json"), &report)?;
    fs::write(
        args.output.join("concurrency_scenarios.md"),
        render_two_hart_atomic_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable_failures = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                ConcurrencyScenarioStatus::ObservationOnly
                    | ConcurrencyScenarioStatus::AssemblerUnsupported
                    | ConcurrencyScenarioStatus::SpikeUnsupported
                    | ConcurrencyScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable_failures != 0 {
        return Err(format!(
            "two-hart atomic observation run found {actionable_failures} generation, protocol, timeout, or execution failures; report={}",
            args.output.join("concurrency_scenarios.json").display()
        ));
    }
    println!(
        "two-hart atomic observations complete: catalog_total={} direct_atomic_records={} scenarios={} observed={} output={}",
        report.summary.catalog_total,
        report.summary.catalog_records_with_direct_atomic_profile,
        report.summary.reported_scenarios,
        report.summary.completed_observation_only,
        args.output.display()
    );
    Ok(())
}

fn render_two_hart_atomic_markdown(report: &TwoHartAtomicReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Two-hart atomic execution observations\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- catalog records: `{}`\n- direct AMO/CAS records: `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- completed observations (not semantically judged): `{}`\n- both targets committed: `{}`\n- both markers reached: `{}`\n- normal exits: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.catalog_total,
        summary.catalog_records_with_direct_atomic_profile,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.completed_observation_only,
        summary.target_committed_both,
        summary.marker_reached_both,
        summary.normal_exit,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str("\nThis report records execution and trace observations only. It does not compare observed values with an instruction-crates semantic model; CPU result correctness is determined by normalized cross-provider differential comparison. GNU/Spike execution failures remain rows in `concurrency_scenarios.json`; they are not removed from the scenario denominator.\n");
    markdown
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum ReservationScenarioKind {
    LoadReservedCleanup,
    StoreConditionalWithoutPriorLoadReserved,
    StoreConditionalSameHartSuccess,
    StoreConditionalExternalStoreFailure,
    StoreConditionalExternalStoreConditionalFailure,
    StoreConditionalExternalAmoFailure,
    /// ExactAccess-only domain: an LR at a different physical address does
    /// not reserve the target SC address.  Larger architectural reservation
    /// sets are allowed, so the report labels this as a selected-profile
    /// expectation rather than a universal LR/SC theorem.
    StoreConditionalDifferentAddressExactAccessFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum ReservationScenarioStatus {
    Pass,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MarkerNotReached,
    NormalExitFailed,
    ReservationOutcomeMismatch,
    HarnessProtocolFailed,
}

#[derive(Debug, Clone, Serialize)]
struct ReservationScenario {
    scenario_id: String,
    instruction_name: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    /// Scenario-intrinsic requirements are explicitly declared here instead
    /// of being silently inferred or completed from the target request.
    harness_required_extensions: Vec<String>,
    execution_extension_set: Vec<String>,
    generation_seed: u64,
    schedule_seed: u64,
    scenario_kind: ReservationScenarioKind,
    source_typed_opcode: String,
    generated_target: String,
    profile: riscv_instruction_types::LrScInstructionProfile,
    initial_memory_hex: String,
    data_hex: Option<String>,
    external_writer_value_hex: Option<String>,
    external_writer_kind: Option<String>,
    reservation_address_relation: String,
    expected_outcome_scope: String,
    target_pc_hart0: Option<u64>,
    marker_pc_hart0: Option<u64>,
    marker_pc_hart1: Option<u64>,
    final_observer_pc_hart0: Option<u64>,
    target_committed: bool,
    marker_reached_hart0: bool,
    marker_reached_hart1: bool,
    normal_exit: bool,
    observed_target_value_hex: Option<String>,
    observed_final_memory_hex: Option<String>,
    final_status: ReservationScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ReservationSweepSummary {
    catalog_total: usize,
    lr_sc_records: usize,
    lr_sc_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<ReservationScenarioStatus, usize>,
    target_committed: usize,
    both_markers_reached: usize,
    normal_exit: usize,
    architectural_outcome_pass: usize,
}

#[derive(Debug, Serialize)]
struct ReservationSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    reservation_set_contract: &'static str,
    scenarios: Vec<ReservationScenario>,
    summary: ReservationSweepSummary,
}

const RESERVATION_OBJECT_LABEL: &str = "reservation_object";
const RESERVATION_INSTRUCTION_LIMIT: u64 = 50_000;

fn reservation_harness_required_extensions(
    scenario_kind: ReservationScenarioKind,
) -> &'static [&'static str] {
    match scenario_kind {
        // This is a declared multi-instruction scenario requirement.  It is
        // not an extension-completion rule for the Zalrsc target: reports
        // preserve the target and harness extension sets independently.
        ReservationScenarioKind::StoreConditionalExternalAmoFailure => &["Zaamo"],
        _ => &[],
    }
}

fn reservation_execution_extension_set(
    variant: &CatalogVariantAuditPlan,
    scenario_kind: ReservationScenarioKind,
) -> Vec<String> {
    explicit_execution_extension_set(
        variant,
        reservation_harness_required_extensions(scenario_kind),
    )
}

fn explicit_execution_extension_set(
    variant: &CatalogVariantAuditPlan,
    explicit_requirements: &[&str],
) -> Vec<String> {
    let mut extensions = variant.exact_requested_extension_set.clone();
    for required in explicit_requirements {
        if !extensions.iter().any(|extension| extension == required) {
            extensions.push((*required).to_string());
        }
    }
    extensions.sort_unstable();
    extensions
}

fn lr_sc_profile_for(
    instruction: &CatalogInstructionAuditPlan,
    isa_base: ISABase,
) -> Result<riscv_instruction_types::LrScInstructionProfile, String> {
    let metadata = lookup_instruction_metadata(&instruction.instruction_name).ok_or_else(|| {
        format!(
            "catalog instruction `{}` has no runtime metadata",
            instruction.instruction_name
        )
    })?;
    metadata
        .lr_sc_profile(match isa_base {
            ISABase::RV32 => InstructionBase::RV32,
            ISABase::RV64 => InstructionBase::RV64,
        })
        .ok_or_else(|| {
            format!(
                "catalog LR/SC `{}` {:?} has no typed LR/SC profile",
                instruction.instruction_name, isa_base
            )
        })
}

fn reservation_kinds(
    operation: riscv_instruction_types::LrScSequenceOperation,
) -> &'static [ReservationScenarioKind] {
    use riscv_instruction_types::LrScSequenceOperation as Operation;
    match operation {
        Operation::LoadReservedWord | Operation::LoadReservedDoubleword => {
            &[ReservationScenarioKind::LoadReservedCleanup]
        }
        Operation::StoreConditionalWord | Operation::StoreConditionalDoubleword => &[
            ReservationScenarioKind::StoreConditionalWithoutPriorLoadReserved,
            ReservationScenarioKind::StoreConditionalSameHartSuccess,
            ReservationScenarioKind::StoreConditionalExternalStoreFailure,
            ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure,
            ReservationScenarioKind::StoreConditionalExternalAmoFailure,
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure,
        ],
    }
}

fn run_reservation_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| instruction.extension == "Zalrsc")
        .collect::<Vec<_>>();
    if records.len() != 16 {
        return Err(format!(
            "frozen Zalrsc record denominator changed: expected 16, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records.iter().copied() {
        for variant in &instruction.variants {
            variants += 1;
            let profile = lr_sc_profile_for(instruction, variant.isa_base)?;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                for kind in reservation_kinds(profile.operation) {
                    scenarios.push(run_reservation_scenario(
                        args,
                        instruction,
                        &variant,
                        sweep_index,
                        *kind,
                    )?);
                }
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = ReservationSweepSummary {
        catalog_total: plan.catalog_total,
        lr_sc_records: records.len(),
        lr_sc_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed)
            .count(),
        both_markers_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached_hart0 && scenario.marker_reached_hart1)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        architectural_outcome_pass: scenarios
            .iter()
            .filter(|scenario| scenario.final_status == ReservationScenarioStatus::Pass)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "reservation scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total,
        ));
    }
    let report = ReservationSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        reservation_set_contract: "Spike profile: ExactAccess; same-address external store must invalidate the victim reservation",
        scenarios,
        summary,
    };
    write_json(args.output.join("reservation_scenarios.json"), &report)?;
    fs::write(
        args.output.join("reservation_scenarios.md"),
        render_reservation_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                ReservationScenarioStatus::Pass
                    | ReservationScenarioStatus::AssemblerUnsupported
                    | ReservationScenarioStatus::SpikeUnsupported
                    | ReservationScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "reservation sweep found {actionable} protocol or architectural failures; report={}",
            args.output.join("reservation_scenarios.json").display()
        ));
    }
    println!(
        "reservation audit complete: records={} variants={} scenarios={} pass={} output={}",
        report.summary.lr_sc_records,
        report.summary.lr_sc_variants,
        report.summary.reported_scenarios,
        report.summary.architectural_outcome_pass,
        args.output.display(),
    );
    Ok(())
}

fn render_reservation_markdown(report: &ReservationSweepReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Typed LR/SC reservation audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- Zalrsc records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits: `{}`\n- both markers: `{}`\n- normal exits: `{}`\n- architectural outcome PASS: `{}`\n- reservation-set contract: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.lr_sc_records,
        summary.lr_sc_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_committed,
        summary.both_markers_reached,
        summary.normal_exit,
        summary.architectural_outcome_pass,
        report.reservation_set_contract,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown
}

fn run_reservation_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
    scenario_kind: ReservationScenarioKind,
) -> Result<ReservationScenario, String> {
    let profile = lr_sc_profile_for(instruction, variant.isa_base)?;
    let slug = format!(
        "{:04}_{}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        format!("{scenario_kind:?}").to_ascii_lowercase(),
        sweep_index,
        variant.generation_seed,
    );
    let work_dir = args.output.join("work").join("reservation").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let schedule_seed = derive_sweep_root_seed(
        args.seed ^ variant.generation_seed ^ 0x5245_5345_5256_4154,
        sweep_index,
    );
    let scenario_id = format!("reservation-{slug}");
    let empty = || {
        reservation_empty_scenario(
            &scenario_id,
            instruction,
            variant,
            schedule_seed,
            scenario_kind,
            profile.clone(),
            ReservationScenarioStatus::GenerationFailed,
        )
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::ReservationSweep,
        sweep_index,
        false,
    );
    let (mut sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                let mut scenario = empty();
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    ReservationScenarioStatus::DependencyRejected
                } else {
                    ReservationScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_reservation_failure(args, scenario, &work_dir);
            }
        };
    let target = sequences
        .first_mut()
        .ok_or_else(|| "LR/SC generator returned no target sequence".to_string())?;
    atomic_set_target_register(&mut target.instruction, &profile.address_operand, 14)?;
    if let Some(data_operand) = &profile.data_operand {
        atomic_set_target_register(&mut target.instruction, data_operand, 12)?;
    }
    atomic_set_target_register(&mut target.instruction, &profile.result_operand, 10)?;
    let target_asm = target.instruction.to_string();
    let value_mask = if profile.access_width_bytes == 8 {
        u64::MAX
    } else {
        (1u64 << (u32::from(profile.access_width_bytes) * 8)) - 1
    };
    let initial = (variant.generation_seed ^ 0x9e37_79b9_7f4a_7c15) & value_mask;
    let data = (schedule_seed ^ 0xd1b5_4a32_d192_ed03) & value_mask;
    let external = (data ^ value_mask).wrapping_add(1) & value_mask;
    let cleanup = (initial ^ 0xa5a5_a5a5_a5a5_a5a5) & value_mask;
    let expected_final = match scenario_kind {
        ReservationScenarioKind::LoadReservedCleanup => cleanup,
        ReservationScenarioKind::StoreConditionalWithoutPriorLoadReserved => initial,
        ReservationScenarioKind::StoreConditionalSameHartSuccess => data,
        ReservationScenarioKind::StoreConditionalExternalStoreFailure
        | ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure
        | ReservationScenarioKind::StoreConditionalExternalAmoFailure => external,
        ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => initial,
    };
    let mut scenario = ReservationScenario {
        scenario_id,
        instruction_name: instruction.instruction_name.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        harness_required_extensions: reservation_harness_required_extensions(scenario_kind)
            .iter()
            .map(|extension| (*extension).to_string())
            .collect(),
        execution_extension_set: reservation_execution_extension_set(variant, scenario_kind),
        generation_seed: variant.generation_seed,
        schedule_seed,
        scenario_kind,
        source_typed_opcode,
        generated_target: target_asm.clone(),
        profile: profile.clone(),
        initial_memory_hex: reservation_hex(initial, profile.access_width_bytes),
        data_hex: profile
            .data_operand
            .as_ref()
            .map(|_| reservation_hex(data, profile.access_width_bytes)),
        external_writer_value_hex: matches!(
            scenario_kind,
            ReservationScenarioKind::StoreConditionalExternalStoreFailure
                | ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure
                | ReservationScenarioKind::StoreConditionalExternalAmoFailure
        )
        .then(|| reservation_hex(external, profile.access_width_bytes)),
        external_writer_kind: match scenario_kind {
            ReservationScenarioKind::StoreConditionalExternalStoreFailure => {
                Some("ordinary_store".to_string())
            }
            ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure => {
                Some("store_conditional_retry".to_string())
            }
            ReservationScenarioKind::StoreConditionalExternalAmoFailure => {
                Some("amoswap".to_string())
            }
            _ => None,
        },
        reservation_address_relation: match scenario_kind {
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => {
                "different_address".to_string()
            }
            _ => "same_address".to_string(),
        },
        expected_outcome_scope: match scenario_kind {
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => {
                "selected_spike_exact_access_profile".to_string()
            }
            _ => "architectural_or_selected_profile".to_string(),
        },
        target_pc_hart0: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        final_observer_pc_hart0: None,
        target_committed: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_target_value_hex: None,
        observed_final_memory_hex: None,
        final_status: ReservationScenarioStatus::HarnessProtocolFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let extensions =
        match runtime_extensions_from_names(variant.isa_base, &scenario.execution_extension_set) {
            Ok(extensions) => extensions,
            Err(detail) => {
                scenario.final_status = ReservationScenarioStatus::DependencyRejected;
                scenario.failure_detail = Some(detail);
                return preserve_reservation_failure(args, scenario, &work_dir);
            }
        };
    let assembly = render_reservation_assembly(
        variant.isa_base,
        &profile,
        scenario_kind,
        initial,
        data,
        external,
        cleanup,
        &target_asm,
    );
    let asm_path = work_dir.join("scenario.s");
    fs::write(&asm_path, assembly).map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                ReservationScenarioStatus::DependencyRejected
            } else {
                ReservationScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_reservation_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = ["h0_target", "h0_final", "h0_marker", "h1_marker", "tohost"]
        .into_iter()
        .enumerate()
        .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(|detail| format!("reservation harness labels: {detail}"))?;
    scenario.target_pc_hart0 = labels.get(&0).copied();
    scenario.final_observer_pc_hart0 = labels.get(&1).copied();
    scenario.marker_pc_hart0 = labels.get(&2).copied();
    scenario.marker_pc_hart1 = labels.get(&3).copied();
    write_reservation_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
    )?;
    let spike = run_reservation_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = ReservationScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction")
            || spike.stderr.contains("illegal_instruction")
        {
            ReservationScenarioStatus::SpikeUnsupported
        } else {
            ReservationScenarioStatus::HarnessProtocolFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    let target_pc = labels[&0];
    let final_pc = labels[&1];
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, target_pc);
    scenario.marker_reached_hart0 = spike_committed_at(&spike.stderr, 0, labels[&2]);
    scenario.marker_reached_hart1 = spike_committed_at(&spike.stderr, 1, labels[&3]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&4]);
    if !scenario.target_committed {
        scenario.final_status = ReservationScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed LR/SC target did not commit".to_string());
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached_hart0 || !scenario.marker_reached_hart1 {
        scenario.final_status = ReservationScenarioStatus::MarkerNotReached;
        scenario.failure_detail =
            Some("one or both reservation markers did not commit".to_string());
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = ReservationScenarioStatus::NormalExitFailed;
        scenario.failure_detail =
            Some("no successful sole-owner tohost write observed".to_string());
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let target_value = spike_register_span_at(
        &spike.stderr,
        0,
        target_pc,
        &["x10".to_string()],
        xlen_bytes,
        xlen_bytes,
    );
    let final_value = spike_register_span_at(
        &spike.stderr,
        0,
        final_pc,
        &["x16".to_string()],
        xlen_bytes,
        profile.access_width_bytes,
    );
    let Some((target_value, final_value)) = target_value.zip(final_value) else {
        scenario.final_status = ReservationScenarioStatus::HarnessProtocolFailed;
        scenario.failure_detail = Some(
            "target status/result or final observer write missing from Spike trace".to_string(),
        );
        return preserve_reservation_failure(args, scenario, &work_dir);
    };
    scenario.observed_target_value_hex = Some(reservation_hex(
        target_value.as_u128() as u64,
        if profile.data_operand.is_some() {
            xlen_bytes
        } else {
            profile.access_width_bytes
        },
    ));
    scenario.observed_final_memory_hex = Some(reservation_hex(
        final_value.as_u128() as u64,
        profile.access_width_bytes,
    ));
    let status_ok = match scenario_kind {
        ReservationScenarioKind::LoadReservedCleanup => {
            (target_value.as_u128() as u64 & value_mask) == initial
        }
        ReservationScenarioKind::StoreConditionalWithoutPriorLoadReserved
        | ReservationScenarioKind::StoreConditionalExternalStoreFailure
        | ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure
        | ReservationScenarioKind::StoreConditionalExternalAmoFailure
        | ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => {
            target_value.as_u128() != 0
        }
        ReservationScenarioKind::StoreConditionalSameHartSuccess => target_value.as_u128() == 0,
    };
    if !status_ok || (final_value.as_u128() as u64 & value_mask) != expected_final {
        scenario.final_status = ReservationScenarioStatus::ReservationOutcomeMismatch;
        scenario.failure_detail = Some(format!(
            "reservation outcome mismatch: status_ok={status_ok} expected_final={} observed_final={}",
            reservation_hex(expected_final, profile.access_width_bytes),
            reservation_hex(final_value.as_u128() as u64, profile.access_width_bytes),
        ));
        return preserve_reservation_failure(args, scenario, &work_dir);
    }
    scenario.final_status = ReservationScenarioStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn reservation_empty_scenario(
    scenario_id: &str,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    schedule_seed: u64,
    scenario_kind: ReservationScenarioKind,
    profile: riscv_instruction_types::LrScInstructionProfile,
    status: ReservationScenarioStatus,
) -> ReservationScenario {
    ReservationScenario {
        scenario_id: scenario_id.to_string(),
        instruction_name: instruction.instruction_name.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        harness_required_extensions: reservation_harness_required_extensions(scenario_kind)
            .iter()
            .map(|extension| (*extension).to_string())
            .collect(),
        execution_extension_set: reservation_execution_extension_set(variant, scenario_kind),
        generation_seed: variant.generation_seed,
        schedule_seed,
        scenario_kind,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        profile,
        initial_memory_hex: String::new(),
        data_hex: None,
        external_writer_value_hex: None,
        external_writer_kind: None,
        reservation_address_relation: match scenario_kind {
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => {
                "different_address".to_string()
            }
            _ => "same_address".to_string(),
        },
        expected_outcome_scope: match scenario_kind {
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => {
                "selected_spike_exact_access_profile".to_string()
            }
            _ => "architectural_or_selected_profile".to_string(),
        },
        target_pc_hart0: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        final_observer_pc_hart0: None,
        target_committed: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_target_value_hex: None,
        observed_final_memory_hex: None,
        final_status: status,
        failure_detail: None,
        artifact_paths: Vec::new(),
    }
}

fn preserve_reservation_failure(
    args: &Args,
    mut scenario: ReservationScenario,
    work_dir: &Path,
) -> Result<ReservationScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn reservation_hex(value: u64, width_bytes: u16) -> String {
    format!("0x{:0width$x}", value, width = usize::from(width_bytes) * 2)
}

fn render_reservation_assembly(
    isa_base: ISABase,
    profile: &riscv_instruction_types::LrScInstructionProfile,
    scenario: ReservationScenarioKind,
    initial: u64,
    data: u64,
    external: u64,
    cleanup: u64,
    target: &str,
) -> String {
    let width = profile.access_width_bytes;
    let store = atomic_store_mnemonic(width).expect("LR/SC width store helper");
    let load = atomic_load_mnemonic(width).expect("LR/SC width load helper");
    let suffix = match width {
        4 => "w",
        8 => "d",
        _ => unreachable!("typed LR/SC width is W/D"),
    };
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    let h0_external_writer_handoff = format!(
        "    lr.{suffix} x11, 0(x14)\n    li x12, 0x{data:x}\n    li x21, 1\n    la x24, writer_go\n    sw x21, 0(x24)\n    li x23, {wait_budget}\nh0_wait_writer:\n    la x24, writer_done\n    lw x22, 0(x24)\n    bnez x22, h0_writer_observed\n    addi x23, x23, -1\n    bnez x23, h0_wait_writer\n    j reservation_timeout\nh0_writer_observed:",
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    );
    let h1_external_writer_wait = format!(
        "    li x23, {wait_budget}\nh1_wait_writer:\n    la x24, writer_go\n    lw x22, 0(x24)\n    bnez x22, h1_writer_released\n    addi x23, x23, -1\n    bnez x23, h1_wait_writer\n    j reservation_timeout\nh1_writer_released:",
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    );
    let (h0_after_object_initialization, h0_before_target, h0_after_target, h1_before_done) =
        match scenario {
            ReservationScenarioKind::LoadReservedCleanup => (
                String::new(),
                String::new(),
                format!("    li x12, 0x{cleanup:x}\n    sc.{suffix} x11, x12, 0(x14)"),
                String::new(),
            ),
            ReservationScenarioKind::StoreConditionalWithoutPriorLoadReserved => (
                String::new(),
                format!("    li x12, 0x{data:x}"),
                String::new(),
                String::new(),
            ),
            ReservationScenarioKind::StoreConditionalSameHartSuccess => (
                String::new(),
                format!("    lr.{suffix} x11, 0(x14)\n    li x12, 0x{data:x}"),
                String::new(),
                String::new(),
            ),
            ReservationScenarioKind::StoreConditionalExternalStoreFailure => (
                String::new(),
                h0_external_writer_handoff.clone(),
                String::new(),
                format!(
                    "{h1_external_writer_wait}\n    la x14, {object}\n    li x13, 0x{external:x}\n    {store} x13, 0(x14)\n    fence rw, rw\n    li x21, 1\n    la x24, writer_done\n    sw x21, 0(x24)",
                    object = RESERVATION_OBJECT_LABEL,
                ),
            ),
            ReservationScenarioKind::StoreConditionalExternalStoreConditionalFailure => (
                String::new(),
                h0_external_writer_handoff.clone(),
                String::new(),
                format!(
                    "{h1_external_writer_wait}\n    la x14, {object}\n    li x13, 0x{external:x}\n    li x23, {wait_budget}\nh1_external_sc_retry:\n    lr.{suffix} x11, 0(x14)\n    sc.{suffix} x15, x13, 0(x14)\n    beqz x15, h1_external_sc_done\n    addi x23, x23, -1\n    bnez x23, h1_external_sc_retry\n    j reservation_timeout\nh1_external_sc_done:\n    fence rw, rw\n    li x21, 1\n    la x24, writer_done\n    sw x21, 0(x24)",
                    object = RESERVATION_OBJECT_LABEL,
                    wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
                ),
            ),
            ReservationScenarioKind::StoreConditionalExternalAmoFailure => (
                String::new(),
                h0_external_writer_handoff,
                String::new(),
                format!(
                    "{h1_external_writer_wait}\n    la x14, {object}\n    li x13, 0x{external:x}\n    amoswap.{suffix} x15, x13, (x14)\n    fence rw, rw\n    li x21, 1\n    la x24, writer_done\n    sw x21, 0(x24)",
                    object = RESERVATION_OBJECT_LABEL,
                ),
            ),
            ReservationScenarioKind::StoreConditionalDifferentAddressExactAccessFailure => (
                format!(
                    "    la x15, reservation_origin\n    li x13, 0x{initial:x}\n    {store} x13, 0(x15)"
                ),
                format!("    lr.{suffix} x11, 0(x15)\n    li x12, 0x{data:x}"),
                String::new(),
                String::new(),
            ),
        };
    format!(
        r#".section .text
.globl _start
_start:
    csrr x10, mhartid
    bnez x10, hart1

hart0:
    la x14, {object}
    li x13, 0x{initial:x}
    {store} x13, 0(x14)
{h0_after_object_initialization}
    la x24, start_flag
    sw x0, 0(x24)
    la x24, done0
    sw x0, 0(x24)
    la x24, done1
    sw x0, 0(x24)
    la x24, writer_go
    sw x0, 0(x24)
    la x24, writer_done
    sw x0, 0(x24)
    la x24, marker1_seen
    sw x0, 0(x24)
    fence rw, rw
    li x21, 1
    la x24, start_flag
    sw x21, 0(x24)
    fence rw, rw
    la x14, {object}
{h0_before_target}
h0_target:
    {target}
{h0_after_target}
    fence rw, rw
    li x21, 1
    la x24, done0
    sw x21, 0(x24)
    li x23, {wait_budget}
h0_wait_done1:
    la x24, done1
    lw x22, 0(x24)
    bnez x22, h0_done1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_done1
    j reservation_timeout
h0_done1_observed:
    fence rw, rw
    li x23, {wait_budget}
h0_wait_marker1:
    la x24, marker1_seen
    lw x22, 0(x24)
    bnez x22, h0_marker1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_marker1
    j reservation_timeout
h0_marker1_observed:
    fence rw, rw
    la x14, {object}
h0_final:
    {load} x16, 0(x14)
h0_marker:
    addi x31, x0, 1900
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

hart1:
    li x23, {wait_budget}
h1_wait_start:
    la x24, start_flag
    lw x22, 0(x24)
    bnez x22, h1_start_observed
    addi x23, x23, -1
    bnez x23, h1_wait_start
    j reservation_timeout
h1_start_observed:
    fence rw, rw
{h1_before_done}
    li x21, 1
    la x24, done1
    sw x21, 0(x24)
    li x23, {wait_budget}
h1_wait_done0:
    la x24, done0
    lw x22, 0(x24)
    bnez x22, h1_done0_observed
    addi x23, x23, -1
    bnez x23, h1_wait_done0
    j reservation_timeout
h1_done0_observed:
    fence rw, rw
h1_marker:
    addi x31, x0, 1901
    li x21, 1
    la x24, marker1_seen
    sw x21, 0(x24)
2:  wfi
    j 2b

reservation_timeout:
    li x21, 3
    la x24, tohost
    {tohost_store}
3:  wfi
    j 3b

.section .data
.align 6
{object}: .zero 64
.align 6
reservation_origin: .zero 64
.align 6
start_flag: .word 0
.align 6
done0: .word 0
.align 6
done1: .word 0
.align 6
writer_go: .word 0
.align 6
writer_done: .word 0
.align 6
marker1_seen: .word 0
.align 6
tohost: .dword 0
"#,
        object = RESERVATION_OBJECT_LABEL,
        initial = initial,
        store = store,
        h0_after_object_initialization = h0_after_object_initialization,
        h0_before_target = h0_before_target,
        target = target,
        h0_after_target = h0_after_target,
        load = load,
        tohost_store = tohost_store,
        h1_before_done = h1_before_done,
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    )
}

fn write_reservation_spike_command(
    path: PathBuf,
    args: &Args,
    extensions: &IsaExtensions,
    executable: &Path,
) -> Result<(), String> {
    let march = march_from_extensions(extensions).map_err(|error| error.to_string())?;
    let name = executable
        .file_name()
        .ok_or_else(|| format!("reservation ELF has no filename: {}", executable.display()))?;
    fs::write(
        path,
        format!(
            "# Run from this artifact directory.\n{} -p2 --isa={} --priv=m --log-commits -l --instructions={} ./{}\n",
            args.spike.display(),
            march.to_uppercase(),
            RESERVATION_INSTRUCTION_LIMIT,
            name.to_string_lossy(),
        ),
    )
    .map_err(io_error)
}

fn run_reservation_spike(
    args: &Args,
    work_dir: &Path,
    extensions: &IsaExtensions,
    executable: &Path,
) -> Result<SpikeCommandOutput, String> {
    // The generic direct two-hart executor already guarantees bounded wall
    // time and artifact-backed commit logging.  Reservation scenarios use a
    // separate instruction limit only to make their replay contract explicit.
    let _ = RESERVATION_INSTRUCTION_LIMIT;
    run_two_hart_spike(args, work_dir, extensions, executable)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum WaitScenarioKind {
    ReservationEstablishedExternalStoreContinuation,
}

#[derive(Debug, Clone, Serialize)]
struct WaitScenario {
    scenario_id: String,
    instruction_name: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    harness_required_extensions: Vec<String>,
    execution_extension_set: Vec<String>,
    generation_seed: u64,
    schedule_seed: u64,
    scenario_kind: WaitScenarioKind,
    source_typed_opcode: String,
    generated_target: String,
    reservation_width_bytes: u16,
    initial_memory_hex: String,
    external_writer_value_hex: String,
    target_pc_hart0: Option<u64>,
    writer_store_pc_hart1: Option<u64>,
    marker_pc_hart0: Option<u64>,
    marker_pc_hart1: Option<u64>,
    final_observer_pc_hart0: Option<u64>,
    target_committed: bool,
    writer_store_committed_before_target: bool,
    marker_reached_hart0: bool,
    marker_reached_hart1: bool,
    normal_exit: bool,
    observed_final_memory_hex: Option<String>,
    final_status: ReservationScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct WaitSweepSummary {
    catalog_total: usize,
    zawrs_records: usize,
    zawrs_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<ReservationScenarioStatus, usize>,
    target_committed: usize,
    both_markers_reached: usize,
    normal_exit: usize,
    writer_store_committed_before_target: usize,
    architectural_outcome_pass: usize,
}

#[derive(Debug, Serialize)]
struct WaitSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    reservation_set_contract: &'static str,
    scenarios: Vec<WaitScenario>,
    summary: WaitSweepSummary,
}

const WAIT_HARNESS_REQUIRED_EXTENSIONS: &[&str] = &["Zalrsc"];

fn wait_reservation_width(isa_base: ISABase) -> u16 {
    match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    }
}

fn run_wait_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| instruction.extension == "Zawrs")
        .collect::<Vec<_>>();
    if records.len() != 2 {
        return Err(format!(
            "frozen Zawrs record denominator changed: expected 2, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records.iter().copied() {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_wait_scenario(
                    args,
                    instruction,
                    &variant,
                    sweep_index,
                    WaitScenarioKind::ReservationEstablishedExternalStoreContinuation,
                )?);
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = WaitSweepSummary {
        catalog_total: plan.catalog_total,
        zawrs_records: records.len(),
        zawrs_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed)
            .count(),
        both_markers_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached_hart0 && scenario.marker_reached_hart1)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        writer_store_committed_before_target: scenarios
            .iter()
            .filter(|scenario| scenario.writer_store_committed_before_target)
            .count(),
        architectural_outcome_pass: scenarios
            .iter()
            .filter(|scenario| scenario.final_status == ReservationScenarioStatus::Pass)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "wait scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total,
        ));
    }
    let report = WaitSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        reservation_set_contract: "Spike profile: ExactAccess; hart 0 establishes an LR reservation and hart 1 performs a same-address store. The report preserves whether the writer committed before the WRS target retired; that schedule observation is not required for normal-continuation PASS.",
        scenarios,
        summary,
    };
    write_json(args.output.join("wait_scenarios.json"), &report)?;
    fs::write(
        args.output.join("wait_scenarios.md"),
        render_wait_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                ReservationScenarioStatus::Pass
                    | ReservationScenarioStatus::AssemblerUnsupported
                    | ReservationScenarioStatus::SpikeUnsupported
                    | ReservationScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "wait sweep found {actionable} protocol or architectural failures; report={}",
            args.output.join("wait_scenarios.json").display()
        ));
    }
    println!(
        "wait audit complete: records={} variants={} scenarios={} pass={} output={}",
        report.summary.zawrs_records,
        report.summary.zawrs_variants,
        report.summary.reported_scenarios,
        report.summary.architectural_outcome_pass,
        args.output.display(),
    );
    Ok(())
}

fn render_wait_markdown(report: &WaitSweepReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Typed Zawrs wake audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- Zawrs records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits: `{}`\n- both markers: `{}`\n- normal exits: `{}`\n- writer store before WRS target: `{}`\n- architectural outcome PASS: `{}`\n- reservation-set contract: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.zawrs_records,
        summary.zawrs_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_committed,
        summary.both_markers_reached,
        summary.normal_exit,
        summary.writer_store_committed_before_target,
        summary.architectural_outcome_pass,
        report.reservation_set_contract,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown
}

fn run_wait_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
    scenario_kind: WaitScenarioKind,
) -> Result<WaitScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        format!("{scenario_kind:?}").to_ascii_lowercase(),
        sweep_index,
        variant.generation_seed,
    );
    let scenario_id = format!("wait-{slug}");
    let work_dir = args.output.join("work").join("wait").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let schedule_seed = derive_sweep_root_seed(
        args.seed ^ variant.generation_seed ^ 0x5741_4954_5f57_414b,
        sweep_index,
    );
    let width = wait_reservation_width(variant.isa_base);
    let value_mask = if width == 8 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let initial = (variant.generation_seed ^ 0xa4c2_3e7d_7ab9_1901) & value_mask;
    let external = (schedule_seed ^ 0x5bd1_e995_7132_6f4d) & value_mask;
    let mut scenario = wait_empty_scenario(
        &scenario_id,
        instruction,
        variant,
        schedule_seed,
        scenario_kind,
        width,
    );
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::WaitSweep,
        sweep_index,
        false,
    );
    let (sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    ReservationScenarioStatus::DependencyRejected
                } else {
                    ReservationScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_wait_failure(args, scenario, &work_dir);
            }
        };
    let Some(target) = sequences.first() else {
        scenario.final_status = ReservationScenarioStatus::GenerationFailed;
        scenario.failure_detail = Some("Zawrs generator returned no target sequence".to_string());
        return preserve_wait_failure(args, scenario, &work_dir);
    };
    let target_asm = target.instruction.to_string();
    scenario.source_typed_opcode = source_typed_opcode;
    scenario.generated_target = target_asm.clone();
    scenario.initial_memory_hex = reservation_hex(initial, width);
    scenario.external_writer_value_hex = reservation_hex(external, width);
    let extensions =
        match runtime_extensions_from_names(variant.isa_base, &scenario.execution_extension_set) {
            Ok(extensions) => extensions,
            Err(detail) => {
                scenario.final_status = ReservationScenarioStatus::DependencyRejected;
                scenario.failure_detail = Some(detail);
                return preserve_wait_failure(args, scenario, &work_dir);
            }
        };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_wait_assembly(variant.isa_base, width, initial, external, &target_asm),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                ReservationScenarioStatus::DependencyRejected
            } else {
                ReservationScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_wait_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = [
        "h0_target",
        "h0_final",
        "h0_marker",
        "h1_writer_store",
        "h1_marker",
        "tohost",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
    .collect::<Result<BTreeMap<_, _>, _>>()
    .map_err(|detail| format!("wait harness labels: {detail}"))?;
    scenario.target_pc_hart0 = labels.get(&0).copied();
    scenario.final_observer_pc_hart0 = labels.get(&1).copied();
    scenario.marker_pc_hart0 = labels.get(&2).copied();
    scenario.writer_store_pc_hart1 = labels.get(&3).copied();
    scenario.marker_pc_hart1 = labels.get(&4).copied();
    write_reservation_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
    )?;
    let spike = run_reservation_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = ReservationScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction")
            || spike.stderr.contains("illegal_instruction")
        {
            ReservationScenarioStatus::SpikeUnsupported
        } else {
            ReservationScenarioStatus::HarnessProtocolFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.marker_reached_hart0 = spike_committed_at(&spike.stderr, 0, labels[&2]);
    scenario.marker_reached_hart1 = spike_committed_at(&spike.stderr, 1, labels[&4]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&5]);
    scenario.writer_store_committed_before_target =
        spike_commit_ordinal(&spike.stderr, 1, labels[&3])
            .zip(spike_commit_ordinal(&spike.stderr, 0, labels[&0]))
            .is_some_and(|(writer, target)| writer < target);
    if !scenario.target_committed {
        scenario.final_status = ReservationScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed Zawrs target did not commit".to_string());
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached_hart0 || !scenario.marker_reached_hart1 {
        scenario.final_status = ReservationScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("one or both wait markers did not commit".to_string());
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = ReservationScenarioStatus::NormalExitFailed;
        scenario.failure_detail =
            Some("no successful sole-owner tohost write observed".to_string());
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let Some(final_value) = spike_register_span_at(
        &spike.stderr,
        0,
        labels[&1],
        &["x16".to_string()],
        xlen_bytes,
        width,
    ) else {
        scenario.final_status = ReservationScenarioStatus::HarnessProtocolFailed;
        scenario.failure_detail = Some("final observer write missing from Spike trace".to_string());
        return preserve_wait_failure(args, scenario, &work_dir);
    };
    scenario.observed_final_memory_hex = Some(reservation_hex(final_value.as_u128() as u64, width));
    if (final_value.as_u128() as u64 & value_mask) != external {
        scenario.final_status = ReservationScenarioStatus::ReservationOutcomeMismatch;
        scenario.failure_detail = Some(format!(
            "wait wake final memory mismatch: expected={} observed={}",
            reservation_hex(external, width),
            reservation_hex(final_value.as_u128() as u64, width),
        ));
        return preserve_wait_failure(args, scenario, &work_dir);
    }
    scenario.final_status = ReservationScenarioStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn wait_empty_scenario(
    scenario_id: &str,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    schedule_seed: u64,
    scenario_kind: WaitScenarioKind,
    width: u16,
) -> WaitScenario {
    WaitScenario {
        scenario_id: scenario_id.to_string(),
        instruction_name: instruction.instruction_name.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        harness_required_extensions: WAIT_HARNESS_REQUIRED_EXTENSIONS
            .iter()
            .map(|extension| (*extension).to_string())
            .collect(),
        execution_extension_set: explicit_execution_extension_set(
            variant,
            WAIT_HARNESS_REQUIRED_EXTENSIONS,
        ),
        generation_seed: variant.generation_seed,
        schedule_seed,
        scenario_kind,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        reservation_width_bytes: width,
        initial_memory_hex: String::new(),
        external_writer_value_hex: String::new(),
        target_pc_hart0: None,
        writer_store_pc_hart1: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        final_observer_pc_hart0: None,
        target_committed: false,
        writer_store_committed_before_target: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_final_memory_hex: None,
        final_status: ReservationScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    }
}

fn preserve_wait_failure(
    args: &Args,
    mut scenario: WaitScenario,
    work_dir: &Path,
) -> Result<WaitScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_wait_assembly(
    isa_base: ISABase,
    reservation_width: u16,
    initial: u64,
    external: u64,
    target: &str,
) -> String {
    let store = atomic_store_mnemonic(reservation_width).expect("Zawrs reservation store helper");
    let load = atomic_load_mnemonic(reservation_width).expect("Zawrs final observer helper");
    let lr_suffix = match reservation_width {
        4 => "w",
        8 => "d",
        _ => unreachable!("wait harness reservation width is W/D"),
    };
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    csrr x10, mhartid
    bnez x10, hart1

hart0:
    la x14, wait_object
    li x13, 0x{initial:x}
    {store} x13, 0(x14)
    la x24, start_flag
    sw x0, 0(x24)
    la x24, done0
    sw x0, 0(x24)
    la x24, done1
    sw x0, 0(x24)
    la x24, marker1_seen
    sw x0, 0(x24)
    fence rw, rw
    li x21, 1
    la x24, start_flag
    sw x21, 0(x24)
    fence rw, rw
    la x14, wait_object
    lr.{lr_suffix} x11, 0(x14)
h0_target:
    {target}
    fence rw, rw
    li x21, 1
    la x24, done0
    sw x21, 0(x24)
    li x23, {wait_budget}
h0_wait_done1:
    la x24, done1
    lw x22, 0(x24)
    bnez x22, h0_done1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_done1
    j wait_timeout
h0_done1_observed:
    fence rw, rw
    li x23, {wait_budget}
h0_wait_marker1:
    la x24, marker1_seen
    lw x22, 0(x24)
    bnez x22, h0_marker1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_marker1
    j wait_timeout
h0_marker1_observed:
    fence rw, rw
    la x14, wait_object
h0_final:
    {load} x16, 0(x14)
h0_marker:
    addi x31, x0, 1910
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

hart1:
    li x23, {wait_budget}
h1_wait_start:
    la x24, start_flag
    lw x22, 0(x24)
    bnez x22, h1_start_observed
    addi x23, x23, -1
    bnez x23, h1_wait_start
    j wait_timeout
h1_start_observed:
    fence rw, rw
    la x14, wait_object
    li x13, 0x{external:x}
h1_writer_store:
    {store} x13, 0(x14)
    fence rw, rw
    li x21, 1
    la x24, done1
    sw x21, 0(x24)
    li x23, {wait_budget}
h1_wait_done0:
    la x24, done0
    lw x22, 0(x24)
    bnez x22, h1_done0_observed
    addi x23, x23, -1
    bnez x23, h1_wait_done0
    j wait_timeout
h1_done0_observed:
    fence rw, rw
h1_marker:
    addi x31, x0, 1911
    li x21, 1
    la x24, marker1_seen
    sw x21, 0(x24)
2:  wfi
    j 2b

wait_timeout:
    li x21, 3
    la x24, tohost
    {tohost_store}
3:  wfi
    j 3b

.section .data
.align 6
wait_object: .zero 64
.align 6
start_flag: .word 0
.align 6
done0: .word 0
.align 6
done1: .word 0
.align 6
marker1_seen: .word 0
.align 6
tohost: .dword 0
"#,
        initial = initial,
        external = external,
        store = store,
        load = load,
        lr_suffix = lr_suffix,
        target = target,
        tohost_store = tohost_store,
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum HintScenarioStatus {
    Pass,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MemoryTargetNotCommitted,
    HintNotAdjacent,
    MarkerNotReached,
    NormalExitFailed,
    MemoryObservationMismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum HintMemoryTargetKind {
    LoadWord,
    StoreWord,
}

impl HintMemoryTargetKind {
    const ALL: [Self; 2] = [Self::LoadWord, Self::StoreWord];

    fn assembly(self) -> &'static str {
        match self {
            Self::LoadWord => "lw x16, 0(x14)",
            Self::StoreWord => "sw x16, 0(x14)",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::LoadWord => "scalar_load_word",
            Self::StoreWord => "scalar_store_word",
        }
    }
}

#[derive(Debug, Serialize)]
struct HintScenario {
    scenario_id: String,
    instruction_name: String,
    extension: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    source_typed_opcode: String,
    generated_target: String,
    target_encoding_length_bytes: u8,
    next_memory_target: String,
    memory_target_kind: HintMemoryTargetKind,
    target_pc: Option<u64>,
    next_memory_pc: Option<u64>,
    marker_pc: Option<u64>,
    target_committed: bool,
    next_memory_target_committed: bool,
    direct_adjacency_verified: bool,
    marker_reached: bool,
    normal_exit: bool,
    expected_memory_value_hex: String,
    observed_memory_value_hex: Option<String>,
    final_status: HintScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct HintSweepSummary {
    catalog_total: usize,
    non_temporal_hint_records: usize,
    non_temporal_hint_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<HintScenarioStatus, usize>,
    target_committed: usize,
    next_memory_target_committed: usize,
    direct_adjacency_verified: usize,
    marker_reached: usize,
    normal_exit: usize,
}

#[derive(Debug, Serialize)]
struct HintSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scenarios: Vec<HintScenario>,
    summary: HintSweepSummary,
}

const HINT_MEMORY_INITIAL_VALUE: u32 = 0x6e74_6c31;
const HINT_STORE_VALUE: u32 = 0x6e74_6c53;

fn is_non_temporal_hint(instruction: &CatalogInstructionAuditPlan) -> bool {
    lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .is_some_and(|semantics| semantics.class == MemoryConcurrencyClass::NonTemporalHint)
}

fn run_hint_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| is_non_temporal_hint(instruction))
        .collect::<Vec<_>>();
    if records.len() != 8 {
        return Err(format!(
            "frozen non-temporal hint record denominator changed: expected 8, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records.iter().copied() {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                for memory_target_kind in HintMemoryTargetKind::ALL {
                    scenarios.push(run_hint_scenario(
                        args,
                        instruction,
                        &variant,
                        sweep_index,
                        memory_target_kind,
                    )?);
                }
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = HintSweepSummary {
        catalog_total: plan.catalog_total,
        non_temporal_hint_records: records.len(),
        non_temporal_hint_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed)
            .count(),
        next_memory_target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.next_memory_target_committed)
            .count(),
        direct_adjacency_verified: scenarios
            .iter()
            .filter(|scenario| scenario.direct_adjacency_verified)
            .count(),
        marker_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "hint scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total,
        ));
    }
    let report = HintSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scenarios,
        summary,
    };
    write_json(args.output.join("hint_scenarios.json"), &report)?;
    fs::write(
        args.output.join("hint_scenarios.md"),
        render_hint_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                HintScenarioStatus::Pass
                    | HintScenarioStatus::AssemblerUnsupported
                    | HintScenarioStatus::SpikeUnsupported
                    | HintScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "hint sweep found {actionable} execution failures; report={}",
            args.output.join("hint_scenarios.json").display()
        ));
    }
    println!(
        "hint audit complete: records={} variants={} scenarios={} adjacency={} output={}",
        report.summary.non_temporal_hint_records,
        report.summary.non_temporal_hint_variants,
        report.summary.reported_scenarios,
        report.summary.direct_adjacency_verified,
        args.output.display(),
    );
    Ok(())
}

fn render_hint_markdown(report: &HintSweepReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Typed non-temporal hint adjacency audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- NTL records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits: `{}`\n- next memory target commits: `{}`\n- direct adjacency: `{}`\n- markers: `{}`\n- normal exits: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.non_temporal_hint_records,
        summary.non_temporal_hint_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_committed,
        summary.next_memory_target_committed,
        summary.direct_adjacency_verified,
        summary.marker_reached,
        summary.normal_exit,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str("\nA PASS proves only target identity, immediate next-memory placement, the scalar load/store effect observed by a following load, marker and Spike normal exit.  NTL is a hint; this report intentionally makes no cache-allocation or performance claim.\n");
    markdown
}

fn run_hint_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
    memory_target_kind: HintMemoryTargetKind,
) -> Result<HintScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        memory_target_kind.name(),
        sweep_index,
        variant.generation_seed,
    );
    let scenario_id = format!("hint-{slug}");
    let work_dir = args.output.join("work").join("hint").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let expected_memory_value = match memory_target_kind {
        HintMemoryTargetKind::LoadWord => HINT_MEMORY_INITIAL_VALUE,
        HintMemoryTargetKind::StoreWord => HINT_STORE_VALUE,
    };
    let metadata = lookup_instruction_metadata(&instruction.instruction_name).ok_or_else(|| {
        format!(
            "catalog non-temporal hint `{}` has no runtime metadata",
            instruction.instruction_name
        )
    })?;
    let mut scenario = HintScenario {
        scenario_id,
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        target_encoding_length_bytes: metadata.encoding_length_bytes(),
        next_memory_target: memory_target_kind.assembly().to_string(),
        memory_target_kind,
        target_pc: None,
        next_memory_pc: None,
        marker_pc: None,
        target_committed: false,
        next_memory_target_committed: false,
        direct_adjacency_verified: false,
        marker_reached: false,
        normal_exit: false,
        expected_memory_value_hex: format!("0x{expected_memory_value:08x}"),
        observed_memory_value_hex: None,
        final_status: HintScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::HintSweep,
        sweep_index,
        false,
    );
    let (sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    HintScenarioStatus::DependencyRejected
                } else {
                    HintScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_hint_failure(args, scenario, &work_dir);
            }
        };
    let Some(target) = sequences.first() else {
        scenario.failure_detail = Some("NTL generator returned no target sequence".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    };
    scenario.source_typed_opcode = source_typed_opcode;
    scenario.generated_target = target.instruction.to_string();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = HintScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_hint_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_hint_assembly(
            variant.isa_base,
            &scenario.generated_target,
            memory_target_kind,
        ),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                HintScenarioStatus::DependencyRejected
            } else {
                HintScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_hint_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = [
        "h0_hint",
        "h0_next_memory",
        "h0_observer",
        "h0_marker",
        "tohost",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
    .collect::<Result<BTreeMap<_, _>, _>>()
    .map_err(|detail| format!("hint harness labels: {detail}"))?;
    scenario.target_pc = labels.get(&0).copied();
    scenario.next_memory_pc = labels.get(&1).copied();
    scenario.marker_pc = labels.get(&3).copied();
    scenario.direct_adjacency_verified =
        labels[&1] == labels[&0].saturating_add(u64::from(scenario.target_encoding_length_bytes));
    write_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        build.executable_file.clone(),
    )?;
    let spike = run_single_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = HintScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction")
            || spike.stderr.contains("illegal_instruction")
        {
            HintScenarioStatus::SpikeUnsupported
        } else {
            HintScenarioStatus::GenerationFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.next_memory_target_committed = spike_committed_at(&spike.stderr, 0, labels[&1]);
    scenario.marker_reached = spike_committed_at(&spike.stderr, 0, labels[&3]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&4]);
    if !scenario.target_committed {
        scenario.final_status = HintScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed NTL target did not commit".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    if !scenario.next_memory_target_committed {
        scenario.final_status = HintScenarioStatus::MemoryTargetNotCommitted;
        scenario.failure_detail =
            Some("memory instruction following NTL did not commit".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    if !scenario.direct_adjacency_verified {
        scenario.final_status = HintScenarioStatus::HintNotAdjacent;
        scenario.failure_detail = Some(format!(
            "hint PC 0x{:x} plus encoded length {} does not equal memory target PC 0x{:x}",
            labels[&0], scenario.target_encoding_length_bytes, labels[&1]
        ));
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached {
        scenario.final_status = HintScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("hint continuation marker did not commit".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = HintScenarioStatus::NormalExitFailed;
        scenario.failure_detail = Some("no successful tohost write observed".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let Some(observed) = spike_register_span_at(
        &spike.stderr,
        0,
        labels[&2],
        &["x17".to_string()],
        xlen_bytes,
        4,
    ) else {
        scenario.final_status = HintScenarioStatus::MemoryObservationMismatch;
        scenario.failure_detail =
            Some("post-target memory observer result missing from Spike trace".to_string());
        return preserve_hint_failure(args, scenario, &work_dir);
    };
    scenario.observed_memory_value_hex = Some(format!("0x{:08x}", observed.as_u128() as u32));
    if observed.as_u128() as u32 != expected_memory_value {
        scenario.final_status = HintScenarioStatus::MemoryObservationMismatch;
        scenario.failure_detail = Some(format!(
            "post-target memory mismatch: expected=0x{expected_memory_value:08x} observed=0x{:08x}",
            observed.as_u128() as u32,
        ));
        return preserve_hint_failure(args, scenario, &work_dir);
    }
    scenario.final_status = HintScenarioStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn preserve_hint_failure(
    args: &Args,
    mut scenario: HintScenario,
    work_dir: &Path,
) -> Result<HintScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_hint_assembly(
    isa_base: ISABase,
    target: &str,
    memory_target_kind: HintMemoryTargetKind,
) -> String {
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    la x14, hint_memory
    li x13, 0x{initial:08x}
    sw x13, 0(x14)
    li x16, 0x{store_value:08x}
h0_hint:
    {target}
h0_next_memory:
    {memory_target}
h0_observer:
    lw x17, 0(x14)
h0_marker:
    addi x31, x0, 1920
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

.section .data
.align 6
hint_memory: .word 0
.align 6
tohost: .dword 0
"#,
        initial = HINT_MEMORY_INITIAL_VALUE,
        target = target,
        memory_target = memory_target_kind.assembly(),
        store_value = HINT_STORE_VALUE,
        tohost_store = tohost_store,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum CboScenarioStatus {
    Pass,
    NonfunctionalNotMeasured,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MarkerNotReached,
    NormalExitFailed,
    ZeroPrefixMismatch,
}

#[derive(Debug, Serialize)]
struct CboScenario {
    scenario_id: String,
    instruction_name: String,
    extension: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    source_typed_opcode: String,
    generated_target: String,
    object_alignment_bytes: u16,
    target_pc: Option<u64>,
    observer_pc: Option<u64>,
    marker_pc: Option<u64>,
    target_committed: bool,
    marker_reached: bool,
    normal_exit: bool,
    observed_prefix_word_hex: Option<String>,
    final_status: CboScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct CboSweepSummary {
    catalog_total: usize,
    cache_block_operation_records: usize,
    cache_block_operation_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<CboScenarioStatus, usize>,
    target_committed: usize,
    marker_reached: usize,
    normal_exit: usize,
    cbo_zero_prefix_pass: usize,
    nonfunctional_not_measured: usize,
}

#[derive(Debug, Serialize)]
struct CboSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scenarios: Vec<CboScenario>,
    summary: CboSweepSummary,
}

const CBO_OBJECT_ALIGNMENT_BYTES: u16 = 64;
const CBO_INITIAL_PREFIX_WORD: u32 = 0x6362_6f31;

fn is_cache_block_operation(instruction: &CatalogInstructionAuditPlan) -> bool {
    lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .is_some_and(|semantics| semantics.class == MemoryConcurrencyClass::CacheBlockOperation)
}

fn run_cbo_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| is_cache_block_operation(instruction))
        .collect::<Vec<_>>();
    if records.len() != 4 {
        return Err(format!(
            "frozen cache-block operation record denominator changed: expected 4, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records.iter().copied() {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_cbo_scenario(args, instruction, &variant, sweep_index)?);
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = CboSweepSummary {
        catalog_total: plan.catalog_total,
        cache_block_operation_records: records.len(),
        cache_block_operation_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed)
            .count(),
        marker_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        cbo_zero_prefix_pass: scenarios
            .iter()
            .filter(|scenario| {
                scenario.instruction_name == "cbo.zero"
                    && scenario.final_status == CboScenarioStatus::Pass
            })
            .count(),
        nonfunctional_not_measured: scenarios
            .iter()
            .filter(|scenario| scenario.final_status == CboScenarioStatus::NonfunctionalNotMeasured)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "CBO scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total,
        ));
    }
    let report = CboSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scenarios,
        summary,
    };
    write_json(args.output.join("cbo_scenarios.json"), &report)?;
    fs::write(
        args.output.join("cbo_scenarios.md"),
        render_cbo_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                CboScenarioStatus::Pass
                    | CboScenarioStatus::NonfunctionalNotMeasured
                    | CboScenarioStatus::AssemblerUnsupported
                    | CboScenarioStatus::SpikeUnsupported
                    | CboScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "CBO sweep found {actionable} execution failures; report={}",
            args.output.join("cbo_scenarios.json").display()
        ));
    }
    println!(
        "CBO audit complete: records={} variants={} scenarios={} cbo_zero_pass={} output={}",
        report.summary.cache_block_operation_records,
        report.summary.cache_block_operation_variants,
        report.summary.reported_scenarios,
        report.summary.cbo_zero_prefix_pass,
        args.output.display(),
    );
    Ok(())
}

fn render_cbo_markdown(report: &CboSweepReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Typed cache-block operation audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- CBO records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits: `{}`\n- markers: `{}`\n- normal exits: `{}`\n- CBO.ZERO prefix observations: `{}`\n- clean/flush/inval nonfunctional-not-measured: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.cache_block_operation_records,
        summary.cache_block_operation_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_committed,
        summary.marker_reached,
        summary.normal_exit,
        summary.cbo_zero_prefix_pass,
        summary.nonfunctional_not_measured,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str("\n`cbo.zero` checks only a four-byte prefix at a 64-byte-aligned object; it does not assume a platform cache-block size.  CBO clean/flush/inval require a declared dirty/coherence/incoherent-observer contract, so normal execution is deliberately `NONFUNCTIONAL_NOT_MEASURED`, not PASS.\n");
    markdown
}

fn run_cbo_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<CboScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed,
    );
    let scenario_id = format!("cbo-{slug}");
    let work_dir = args.output.join("work").join("cbo").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let mut scenario = CboScenario {
        scenario_id,
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        object_alignment_bytes: CBO_OBJECT_ALIGNMENT_BYTES,
        target_pc: None,
        observer_pc: None,
        marker_pc: None,
        target_committed: false,
        marker_reached: false,
        normal_exit: false,
        observed_prefix_word_hex: None,
        final_status: CboScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::CboSweep,
        sweep_index,
        false,
    );
    let (mut sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    CboScenarioStatus::DependencyRejected
                } else {
                    CboScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_cbo_failure(args, scenario, &work_dir);
            }
        };
    let Some(target) = sequences.first_mut() else {
        scenario.failure_detail = Some("CBO generator returned no target sequence".to_string());
        return preserve_cbo_failure(args, scenario, &work_dir);
    };
    atomic_set_target_register(&mut target.instruction, "xs1", 14)?;
    scenario.source_typed_opcode = source_typed_opcode;
    scenario.generated_target = target.instruction.to_string();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = CboScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_cbo_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_cbo_assembly(variant.isa_base, &scenario.generated_target),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                CboScenarioStatus::DependencyRejected
            } else {
                CboScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_cbo_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = ["h0_target", "h0_observer", "h0_marker", "tohost"]
        .into_iter()
        .enumerate()
        .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(|detail| format!("CBO harness labels: {detail}"))?;
    scenario.target_pc = labels.get(&0).copied();
    scenario.observer_pc = labels.get(&1).copied();
    scenario.marker_pc = labels.get(&2).copied();
    write_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        build.executable_file.clone(),
    )?;
    let spike = run_single_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = CboScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_cbo_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction")
            || spike.stderr.contains("illegal_instruction")
        {
            CboScenarioStatus::SpikeUnsupported
        } else {
            CboScenarioStatus::GenerationFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_cbo_failure(args, scenario, &work_dir);
    }
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.marker_reached = spike_committed_at(&spike.stderr, 0, labels[&2]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&3]);
    if !scenario.target_committed {
        scenario.final_status = CboScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed CBO target did not commit".to_string());
        return preserve_cbo_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached {
        scenario.final_status = CboScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("CBO continuation marker did not commit".to_string());
        return preserve_cbo_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = CboScenarioStatus::NormalExitFailed;
        scenario.failure_detail = Some("no successful tohost write observed".to_string());
        return preserve_cbo_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let observed = spike_register_span_at(
        &spike.stderr,
        0,
        labels[&1],
        &["x16".to_string()],
        xlen_bytes,
        4,
    );
    scenario.observed_prefix_word_hex =
        observed.map(|value| format!("0x{:08x}", value.as_u128() as u32));
    if scenario.instruction_name == "cbo.zero" {
        if observed.is_none_or(|value| value.as_u128() as u32 != 0) {
            scenario.final_status = CboScenarioStatus::ZeroPrefixMismatch;
            scenario.failure_detail = Some(format!(
                "cbo.zero prefix mismatch: expected=0 observed={}",
                scenario
                    .observed_prefix_word_hex
                    .as_deref()
                    .unwrap_or("missing")
            ));
            return preserve_cbo_failure(args, scenario, &work_dir);
        }
        scenario.final_status = CboScenarioStatus::Pass;
    } else {
        scenario.final_status = CboScenarioStatus::NonfunctionalNotMeasured;
    }
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn preserve_cbo_failure(
    args: &Args,
    mut scenario: CboScenario,
    work_dir: &Path,
) -> Result<CboScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_cbo_assembly(isa_base: ISABase, target: &str) -> String {
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    la x14, cbo_object
    li x13, 0x{initial:08x}
    sw x13, 0(x14)
h0_target:
    {target}
h0_observer:
    lw x16, 0(x14)
h0_marker:
    addi x31, x0, 1930
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

.section .data
.align 6
cbo_object: .zero 128
.align 6
tohost: .dword 0
"#,
        initial = CBO_INITIAL_PREFIX_WORD,
        target = target,
        tohost_store = tohost_store,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum FenceIScenarioStatus {
    Pass,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    PatchedInstructionNotCommitted,
    PatchedInstructionMismatch,
    MarkerNotReached,
    NormalExitFailed,
}

#[derive(Debug, Serialize)]
struct FenceIScenario {
    scenario_id: String,
    instruction_name: String,
    extension: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    source_typed_opcode: String,
    generated_target: String,
    patched_instruction_assembly: String,
    patched_instruction_encoding_hex: String,
    expected_patched_register_value: u64,
    target_pc: Option<u64>,
    patched_instruction_pc: Option<u64>,
    marker_pc: Option<u64>,
    target_committed: bool,
    patched_instruction_committed: bool,
    marker_reached: bool,
    normal_exit: bool,
    observed_patched_register_value: Option<u64>,
    final_status: FenceIScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct FenceISweepSummary {
    catalog_total: usize,
    fence_i_records: usize,
    fence_i_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<FenceIScenarioStatus, usize>,
    target_committed: usize,
    patched_instruction_committed: usize,
    marker_reached: usize,
    normal_exit: usize,
    self_modifying_code_pass: usize,
}

#[derive(Debug, Serialize)]
struct FenceISweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scenarios: Vec<FenceIScenario>,
    summary: FenceISweepSummary,
}

const FENCE_I_PATCHED_VALUE: u64 = 77;
const FENCE_I_PATCHED_ENCODING: u32 = 0x04d0_0893; // addi x17, x0, 77
const FENCE_I_PATCHED_RESULT_REGISTER: u8 = 17;

fn is_instruction_fetch_fence(instruction: &CatalogInstructionAuditPlan) -> bool {
    lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .is_some_and(|semantics| semantics.class == MemoryConcurrencyClass::InstructionFetchFence)
}

fn run_fence_i_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| is_instruction_fetch_fence(instruction))
        .collect::<Vec<_>>();
    if records.len() != 1 {
        return Err(format!(
            "frozen FENCE.I record denominator changed: expected 1, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records.iter().copied() {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_fence_i_scenario(
                    args,
                    instruction,
                    &variant,
                    sweep_index,
                )?);
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = FenceISweepSummary {
        catalog_total: plan.catalog_total,
        fence_i_records: records.len(),
        fence_i_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.target_committed)
            .count(),
        patched_instruction_committed: scenarios
            .iter()
            .filter(|scenario| scenario.patched_instruction_committed)
            .count(),
        marker_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
        self_modifying_code_pass: scenarios
            .iter()
            .filter(|scenario| scenario.final_status == FenceIScenarioStatus::Pass)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "FENCE.I scenario invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total,
        ));
    }
    let report = FenceISweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scenarios,
        summary,
    };
    write_json(args.output.join("fence_i_scenarios.json"), &report)?;
    fs::write(
        args.output.join("fence_i_scenarios.md"),
        render_fence_i_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                FenceIScenarioStatus::Pass
                    | FenceIScenarioStatus::AssemblerUnsupported
                    | FenceIScenarioStatus::SpikeUnsupported
                    | FenceIScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "FENCE.I sweep found {actionable} execution failures; report={}",
            args.output.join("fence_i_scenarios.json").display()
        ));
    }
    println!(
        "FENCE.I audit complete: records={} variants={} scenarios={} self_modifying_code_pass={} output={}",
        report.summary.fence_i_records,
        report.summary.fence_i_variants,
        report.summary.reported_scenarios,
        report.summary.self_modifying_code_pass,
        args.output.display(),
    );
    Ok(())
}

fn render_fence_i_markdown(report: &FenceISweepReport) -> String {
    let summary = &report.summary;
    let mut markdown = String::new();
    markdown.push_str("# Typed FENCE.I self-modifying-code audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- FENCE.I records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits: `{}`\n- patched instruction commits: `{}`\n- markers: `{}`\n- normal exits: `{}`\n- local SMC PASS: `{}`\n\n",
        report.frozen_unified_db_commit,
        summary.fence_i_records,
        summary.fence_i_variants,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.target_committed,
        summary.patched_instruction_committed,
        summary.marker_reached,
        summary.normal_exit,
        summary.self_modifying_code_pass,
    ));
    markdown.push_str("## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str("\nA PASS proves local writable/executable code modification, the original typed FENCE.I target, subsequent fetch of the patched instruction, marker, and Spike normal exit.  It does not prove remote-hart update, Ziccif/Ziccid platform coherence, IPI, or a portable remote-fence protocol.\n");
    markdown
}

fn run_fence_i_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<FenceIScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed,
    );
    let scenario_id = format!("fence-i-{slug}");
    let work_dir = args.output.join("work").join("fence_i").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let mut scenario = FenceIScenario {
        scenario_id,
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        patched_instruction_assembly: format!(
            "addi x{FENCE_I_PATCHED_RESULT_REGISTER}, x0, {FENCE_I_PATCHED_VALUE}"
        ),
        patched_instruction_encoding_hex: format!("0x{FENCE_I_PATCHED_ENCODING:08x}"),
        expected_patched_register_value: FENCE_I_PATCHED_VALUE,
        target_pc: None,
        patched_instruction_pc: None,
        marker_pc: None,
        target_committed: false,
        patched_instruction_committed: false,
        marker_reached: false,
        normal_exit: false,
        observed_patched_register_value: None,
        final_status: FenceIScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::FenceISweep,
        sweep_index,
        false,
    );
    let (sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    FenceIScenarioStatus::DependencyRejected
                } else {
                    FenceIScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_fence_i_failure(args, scenario, &work_dir);
            }
        };
    let Some(target) = sequences.first() else {
        scenario.failure_detail = Some("FENCE.I generator returned no target sequence".to_string());
        return preserve_fence_i_failure(args, scenario, &work_dir);
    };
    scenario.source_typed_opcode = source_typed_opcode;
    scenario.generated_target = target.instruction.to_string();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = FenceIScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_fence_i_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_fence_i_assembly(variant.isa_base, &scenario.generated_target),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                FenceIScenarioStatus::DependencyRejected
            } else {
                FenceIScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_fence_i_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = ["h0_target", "patched_instruction", "h0_marker", "tohost"]
        .into_iter()
        .enumerate()
        .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(|detail| format!("FENCE.I harness labels: {detail}"))?;
    scenario.target_pc = labels.get(&0).copied();
    scenario.patched_instruction_pc = labels.get(&1).copied();
    scenario.marker_pc = labels.get(&2).copied();
    write_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        build.executable_file.clone(),
    )?;
    let spike = run_single_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = FenceIScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction")
            || spike.stderr.contains("illegal_instruction")
        {
            FenceIScenarioStatus::SpikeUnsupported
        } else {
            FenceIScenarioStatus::GenerationFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.patched_instruction_committed = spike_committed_at(&spike.stderr, 0, labels[&1]);
    scenario.marker_reached = spike_committed_at(&spike.stderr, 0, labels[&2]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&3]);
    if !scenario.target_committed {
        scenario.final_status = FenceIScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed FENCE.I target did not commit".to_string());
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.patched_instruction_committed {
        scenario.final_status = FenceIScenarioStatus::PatchedInstructionNotCommitted;
        scenario.failure_detail = Some("patched instruction did not commit".to_string());
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached {
        scenario.final_status = FenceIScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("FENCE.I continuation marker did not commit".to_string());
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = FenceIScenarioStatus::NormalExitFailed;
        scenario.failure_detail = Some("no successful tohost write observed".to_string());
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let Some(value) = spike_register_span_at(
        &spike.stderr,
        0,
        labels[&1],
        &[format!("x{FENCE_I_PATCHED_RESULT_REGISTER}")],
        xlen_bytes,
        xlen_bytes,
    ) else {
        scenario.final_status = FenceIScenarioStatus::PatchedInstructionMismatch;
        scenario.failure_detail = Some(format!(
            "patched x{} write missing from Spike trace",
            FENCE_I_PATCHED_RESULT_REGISTER
        ));
        return preserve_fence_i_failure(args, scenario, &work_dir);
    };
    scenario.observed_patched_register_value = Some(value.as_u128() as u64);
    if value.as_u128() as u64 != FENCE_I_PATCHED_VALUE {
        scenario.final_status = FenceIScenarioStatus::PatchedInstructionMismatch;
        scenario.failure_detail = Some(format!(
            "patched instruction result mismatch: expected={} observed={}",
            FENCE_I_PATCHED_VALUE,
            value.as_u128()
        ));
        return preserve_fence_i_failure(args, scenario, &work_dir);
    }
    scenario.final_status = FenceIScenarioStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn preserve_fence_i_failure(
    args: &Args,
    mut scenario: FenceIScenario,
    work_dir: &Path,
) -> Result<FenceIScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_fence_i_assembly(isa_base: ISABase, target: &str) -> String {
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    la x14, patched_instruction
    li x13, 0x{patched_encoding:08x}
    sw x13, 0(x14)
h0_target:
    {target}
    jalr x0, x14, 0
h0_fallthrough:
    ebreak

patched_instruction:
    .word 0x00000013
    j h0_after_patch

h0_after_patch:
    nop
h0_marker:
    addi x31, x0, 1940
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

.section .data
.align 6
tohost: .dword 0
"#,
        target = target,
        patched_encoding = FENCE_I_PATCHED_ENCODING,
        tohost_store = tohost_store,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum RemoteFenceIScenarioStatus {
    Pass,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    WriterTargetNotCommitted,
    ExecutorFenceNotCommitted,
    PatchedInstructionNotCommitted,
    PatchedInstructionMismatch,
    MarkerNotReached,
    NormalExitFailed,
}

#[derive(Debug, Serialize)]
struct RemoteFenceIScenario {
    scenario_id: String,
    instruction_name: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    source_typed_opcode: String,
    writer_typed_target: String,
    executor_typed_target: String,
    target_pc_hart0: Option<u64>,
    executor_fence_pc_hart1: Option<u64>,
    patched_instruction_pc_hart1: Option<u64>,
    marker_pc_hart0: Option<u64>,
    marker_pc_hart1: Option<u64>,
    writer_target_committed: bool,
    executor_fence_committed: bool,
    patched_instruction_committed: bool,
    marker_reached_hart0: bool,
    marker_reached_hart1: bool,
    normal_exit: bool,
    observed_patched_register_value: Option<u64>,
    final_status: RemoteFenceIScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct RemoteFenceISweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scenarios: Vec<RemoteFenceIScenario>,
    summary: RemoteFenceISweepSummary,
}

#[derive(Debug, Serialize)]
struct RemoteFenceISweepSummary {
    catalog_total: usize,
    fence_i_records: usize,
    fence_i_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<RemoteFenceIScenarioStatus, usize>,
    writer_target_committed: usize,
    executor_fence_committed: usize,
    patched_instruction_committed: usize,
    both_markers_reached: usize,
    normal_exit: usize,
}

fn run_remote_fence_i_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| is_instruction_fetch_fence(instruction))
        .collect::<Vec<_>>();
    if records.len() != 1 {
        return Err(format!(
            "expected exactly one FENCE.I record, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_remote_fence_i_scenario(
                    args,
                    instruction,
                    &variant,
                    sweep_index,
                )?);
            }
        }
    }
    let mut summary = BTreeMap::new();
    for scenario in &scenarios {
        *summary.entry(scenario.final_status).or_insert(0) += 1;
    }
    if summary.values().sum::<usize>() != scenarios.len() {
        return Err("remote FENCE.I mutually-exclusive status invariant failed".to_string());
    }
    let summary = RemoteFenceISweepSummary {
        catalog_total: plan.catalog_total,
        fence_i_records: 1,
        fence_i_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: summary.values().sum(),
        status_counts: summary,
        writer_target_committed: scenarios
            .iter()
            .filter(|scenario| scenario.writer_target_committed)
            .count(),
        executor_fence_committed: scenarios
            .iter()
            .filter(|scenario| scenario.executor_fence_committed)
            .count(),
        patched_instruction_committed: scenarios
            .iter()
            .filter(|scenario| scenario.patched_instruction_committed)
            .count(),
        both_markers_reached: scenarios
            .iter()
            .filter(|scenario| scenario.marker_reached_hart0 && scenario.marker_reached_hart1)
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err("remote FENCE.I report denominator invariant failed".to_string());
    }
    let report = RemoteFenceISweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scenarios,
        summary,
    };
    write_json(args.output.join("remote_fence_i_scenarios.json"), &report)?;
    fs::write(
        args.output.join("remote_fence_i_scenarios.md"),
        render_remote_fence_i_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                RemoteFenceIScenarioStatus::Pass
                    | RemoteFenceIScenarioStatus::AssemblerUnsupported
                    | RemoteFenceIScenarioStatus::SpikeUnsupported
                    | RemoteFenceIScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!("remote FENCE.I sweep found {actionable} failures"));
    }
    Ok(())
}

fn render_remote_fence_i_markdown(report: &RemoteFenceISweepReport) -> String {
    let mut markdown = String::from("# Typed remote FENCE.I protocol audit\n\n");
    markdown.push_str(&format!(
        "- Unified DB: `{}`\n- scenarios: `{}`\n\n## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n",
        report.frozen_unified_db_commit,
        report.summary.reported_scenarios,
    ));
    for (status, count) in &report.summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str("\nPASS proves this explicit two-hart protocol: writer patches code then executes the original typed FENCE.I; after a release/acquire handoff, executor executes the same typed FENCE.I and fetches the patched code. It does not claim IPI, Ziccif/Ziccid, arbitrary remote visibility, or an interrupt-safe platform service.\n");
    markdown
}

fn run_remote_fence_i_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<RemoteFenceIScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed,
    );
    let work_dir = args.output.join("work").join("remote_fence_i").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let mut scenario = RemoteFenceIScenario {
        scenario_id: format!("remote-fence-i-{slug}"),
        instruction_name: instruction.instruction_name.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        source_typed_opcode: String::new(),
        writer_typed_target: String::new(),
        executor_typed_target: String::new(),
        target_pc_hart0: None,
        executor_fence_pc_hart1: None,
        patched_instruction_pc_hart1: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        writer_target_committed: false,
        executor_fence_committed: false,
        patched_instruction_committed: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_patched_register_value: None,
        final_status: RemoteFenceIScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::RemoteFenceISweep,
        sweep_index,
        false,
    );
    let (sequences, source_typed_opcode) =
        match generate_exact_target(instruction, variant, &config) {
            Ok(value) => value,
            Err((status, detail)) => {
                scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                    RemoteFenceIScenarioStatus::DependencyRejected
                } else {
                    RemoteFenceIScenarioStatus::GenerationFailed
                };
                scenario.failure_detail = Some(detail);
                return preserve_remote_fence_i_failure(args, scenario, &work_dir);
            }
        };
    let Some(target) = sequences.first() else {
        scenario.failure_detail = Some("FENCE.I generator returned no target".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    };
    let target_asm = target.instruction.to_string();
    scenario.source_typed_opcode = source_typed_opcode;
    scenario.writer_typed_target = target_asm.clone();
    scenario.executor_typed_target = target_asm.clone();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = RemoteFenceIScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_remote_fence_i_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_remote_fence_i_assembly(variant.isa_base, &target_asm),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                RemoteFenceIScenarioStatus::DependencyRejected
            } else {
                RemoteFenceIScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_remote_fence_i_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = [
        "h0_target",
        "h1_fence",
        "patched_instruction",
        "h0_marker",
        "h1_marker",
        "tohost",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, label)| disassembly_label_address(&disassembly, label).map(|pc| (index, pc)))
    .collect::<Result<BTreeMap<_, _>, _>>()
    .map_err(|detail| format!("remote FENCE.I labels: {detail}"))?;
    scenario.target_pc_hart0 = labels.get(&0).copied();
    scenario.executor_fence_pc_hart1 = labels.get(&1).copied();
    scenario.patched_instruction_pc_hart1 = labels.get(&2).copied();
    scenario.marker_pc_hart0 = labels.get(&3).copied();
    scenario.marker_pc_hart1 = labels.get(&4).copied();
    write_two_hart_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
    )?;
    let spike = run_two_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = RemoteFenceIScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction") {
            RemoteFenceIScenarioStatus::SpikeUnsupported
        } else {
            RemoteFenceIScenarioStatus::GenerationFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    scenario.writer_target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.executor_fence_committed = spike_committed_at(&spike.stderr, 1, labels[&1]);
    scenario.patched_instruction_committed = spike_committed_at(&spike.stderr, 1, labels[&2]);
    scenario.marker_reached_hart0 = spike_committed_at(&spike.stderr, 0, labels[&3]);
    scenario.marker_reached_hart1 = spike_committed_at(&spike.stderr, 1, labels[&4]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&5]);
    if !scenario.writer_target_committed {
        scenario.final_status = RemoteFenceIScenarioStatus::WriterTargetNotCommitted;
        scenario.failure_detail = Some("writer typed target missing".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.executor_fence_committed {
        scenario.final_status = RemoteFenceIScenarioStatus::ExecutorFenceNotCommitted;
        scenario.failure_detail = Some("executor typed target missing".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.patched_instruction_committed {
        scenario.final_status = RemoteFenceIScenarioStatus::PatchedInstructionNotCommitted;
        scenario.failure_detail = Some("executor never fetched patched code".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached_hart0 || !scenario.marker_reached_hart1 {
        scenario.final_status = RemoteFenceIScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("one remote protocol marker missing".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = RemoteFenceIScenarioStatus::NormalExitFailed;
        scenario.failure_detail = Some("sole-owner tohost exit missing".to_string());
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let Some(value) = spike_register_span_at(
        &spike.stderr,
        1,
        labels[&2],
        &[format!("x{FENCE_I_PATCHED_RESULT_REGISTER}")],
        xlen_bytes,
        xlen_bytes,
    ) else {
        scenario.final_status = RemoteFenceIScenarioStatus::PatchedInstructionMismatch;
        scenario.failure_detail = Some(format!(
            "patched x{} write missing",
            FENCE_I_PATCHED_RESULT_REGISTER
        ));
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    };
    scenario.observed_patched_register_value = Some(value.as_u128() as u64);
    if value.as_u128() as u64 != FENCE_I_PATCHED_VALUE {
        scenario.final_status = RemoteFenceIScenarioStatus::PatchedInstructionMismatch;
        scenario.failure_detail = Some(format!(
            "expected patched x{}={} observed={}",
            FENCE_I_PATCHED_RESULT_REGISTER,
            FENCE_I_PATCHED_VALUE,
            value.as_u128()
        ));
        return preserve_remote_fence_i_failure(args, scenario, &work_dir);
    }
    scenario.final_status = RemoteFenceIScenarioStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn preserve_remote_fence_i_failure(
    args: &Args,
    mut scenario: RemoteFenceIScenario,
    work_dir: &Path,
) -> Result<RemoteFenceIScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_remote_fence_i_assembly(isa_base: ISABase, target: &str) -> String {
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    csrr x10, mhartid
    bnez x10, hart1
hart0:
    la x14, patched_instruction
    li x13, 0x{patched_encoding:08x}
    sw x13, 0(x14)
h0_target:
    {target}
    fence rw, rw
    li x21, 1
    la x24, code_ready
    sw x21, 0(x24)
    li x23, {wait_budget}
h0_wait_done1:
    la x24, done1
    lw x22, 0(x24)
    bnez x22, h0_done1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_done1
    j remote_fence_i_timeout
h0_done1_observed:
    fence rw, rw
    li x23, {wait_budget}
h0_wait_marker1:
    la x24, marker1_seen
    lw x22, 0(x24)
    bnez x22, h0_marker1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_marker1
    j remote_fence_i_timeout
h0_marker1_observed:
    nop
h0_marker:
    addi x31, x0, 1950
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b
hart1:
    li x23, {wait_budget}
h1_wait_ready:
    la x24, code_ready
    lw x22, 0(x24)
    bnez x22, h1_ready_observed
    addi x23, x23, -1
    bnez x23, h1_wait_ready
    j remote_fence_i_timeout
h1_ready_observed:
    fence rw, rw
h1_fence:
    {target}
    la x14, patched_instruction
    jalr x0, x14, 0
h1_fallthrough:
    ebreak
patched_instruction:
    .word 0x00000013
    j h1_after_patch
h1_after_patch:
    nop
    li x21, 1
    la x24, done1
    sw x21, 0(x24)
    li x23, {wait_budget}
h1_wait_done0:
    la x24, done0
    lw x22, 0(x24)
    bnez x22, h1_done0_observed
    addi x23, x23, -1
    bnez x23, h1_wait_done0
    j remote_fence_i_timeout
h1_done0_observed:
    nop
h1_marker:
    addi x31, x0, 1951
    li x21, 1
    la x24, marker1_seen
    sw x21, 0(x24)
2:  wfi
    j 2b
remote_fence_i_timeout:
    li x21, 3
    la x24, tohost
    {tohost_store}
3:  wfi
    j 3b
.section .data
.align 6
code_ready: .word 0
.align 6
done0: .word 1
.align 6
done1: .word 0
.align 6
marker1_seen: .word 0
.align 6
tohost: .dword 0
"#,
        patched_encoding = FENCE_I_PATCHED_ENCODING,
        target = target,
        tohost_store = tohost_store,
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum PrefetchScenarioStatus {
    NonfunctionalNotMeasured,
    GenerationFailed,
    DependencyRejected,
    AssemblerUnsupported,
    SpikeUnsupported,
    TimeoutOrHang,
    TargetNotCommitted,
    MarkerNotReached,
    NormalExitFailed,
}

#[derive(Debug, Serialize)]
struct PrefetchScenario {
    scenario_id: String,
    instruction_name: String,
    isa_base: ISABase,
    exact_requested_extension_set: Vec<String>,
    generation_seed: u64,
    source_typed_opcode: String,
    generated_target: String,
    target_pc: Option<u64>,
    marker_pc: Option<u64>,
    target_committed: bool,
    marker_reached: bool,
    normal_exit: bool,
    final_status: PrefetchScenarioStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct PrefetchSweepReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scenarios: Vec<PrefetchScenario>,
    summary: PrefetchSweepSummary,
}

#[derive(Debug, Serialize)]
struct PrefetchSweepSummary {
    catalog_total: usize,
    prefetch_records: usize,
    prefetch_variants: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<PrefetchScenarioStatus, usize>,
    target_committed: usize,
    marker_reached: usize,
    normal_exit: usize,
}

fn is_prefetch_hint(instruction: &CatalogInstructionAuditPlan) -> bool {
    lookup_instruction_metadata(&instruction.instruction_name)
        .and_then(|metadata| metadata.concurrency_semantics())
        .is_some_and(|semantics| semantics.class == MemoryConcurrencyClass::PrefetchHint)
}

fn run_prefetch_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let records = plan
        .instructions
        .iter()
        .filter(|instruction| is_prefetch_hint(instruction))
        .collect::<Vec<_>>();
    if records.len() != 3 {
        return Err(format!(
            "expected 3 prefetch records, got {}",
            records.len()
        ));
    }
    let mut scenarios = Vec::new();
    let mut variants = 0usize;
    for instruction in records {
        for variant in &instruction.variants {
            variants += 1;
            for sweep_index in 0..args.seed_count {
                let variant = variant_for_sweep(variant, args.seed, sweep_index);
                scenarios.push(run_prefetch_scenario(
                    args,
                    instruction,
                    &variant,
                    sweep_index,
                )?);
            }
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
    }
    let summary = PrefetchSweepSummary {
        catalog_total: plan.catalog_total,
        prefetch_records: 3,
        prefetch_variants: variants,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_committed: scenarios.iter().filter(|s| s.target_committed).count(),
        marker_reached: scenarios.iter().filter(|s| s.marker_reached).count(),
        normal_exit: scenarios.iter().filter(|s| s.normal_exit).count(),
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err("prefetch report denominator invariant failed".to_string());
    }
    let report = PrefetchSweepReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scenarios,
        summary,
    };
    write_json(args.output.join("prefetch_scenarios.json"), &report)?;
    fs::write(
        args.output.join("prefetch_scenarios.md"),
        render_prefetch_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|s| {
            !matches!(
                s.final_status,
                PrefetchScenarioStatus::NonfunctionalNotMeasured
                    | PrefetchScenarioStatus::AssemblerUnsupported
                    | PrefetchScenarioStatus::SpikeUnsupported
                    | PrefetchScenarioStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "prefetch sweep found {actionable} execution failures"
        ));
    }
    Ok(())
}

fn render_prefetch_markdown(report: &PrefetchSweepReport) -> String {
    let s = &report.summary;
    let mut out = format!(
        "# Typed prefetch audit\n\n- Unified DB: `{}`\n- records / variants: `{}` / `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- target commits / markers / normal exits: `{}` / `{}` / `{}`\n\n## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n",
        report.frozen_unified_db_commit,
        s.prefetch_records,
        s.prefetch_variants,
        s.reported_scenarios,
        s.planned_scenarios,
        s.silently_omitted,
        s.target_committed,
        s.marker_reached,
        s.normal_exit
    );
    for (status, count) in &s.status_counts {
        out.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    out.push_str("\nA safe address, target commit, marker, and normal exit show executable continuation only. Prefetch is non-faulting/performance-oriented; cache state, allocation, bandwidth, timing, PMA and privilege properties remain `NONFUNCTIONAL_NOT_MEASURED`.\n");
    out
}

fn run_prefetch_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<PrefetchScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed
    );
    let work_dir = args.output.join("work").join("prefetch").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let mut scenario = PrefetchScenario {
        scenario_id: format!("prefetch-{slug}"),
        instruction_name: instruction.instruction_name.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        source_typed_opcode: String::new(),
        generated_target: String::new(),
        target_pc: None,
        marker_pc: None,
        target_committed: false,
        marker_reached: false,
        normal_exit: false,
        final_status: PrefetchScenarioStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::PrefetchSweep,
        sweep_index,
        false,
    );
    let (mut sequences, source) = match generate_exact_target(instruction, variant, &config) {
        Ok(v) => v,
        Err((status, detail)) => {
            scenario.final_status = if status == CatalogAuditStatus::DependencyRejected {
                PrefetchScenarioStatus::DependencyRejected
            } else {
                PrefetchScenarioStatus::GenerationFailed
            };
            scenario.failure_detail = Some(detail);
            return preserve_prefetch_failure(args, scenario, &work_dir);
        }
    };
    let Some(target) = sequences.first_mut() else {
        scenario.failure_detail = Some("prefetch generator returned no target".to_string());
        return preserve_prefetch_failure(args, scenario, &work_dir);
    };
    atomic_set_target_register(&mut target.instruction, "xs1", 14)?;
    scenario.source_typed_opcode = source;
    scenario.generated_target = target.instruction.to_string();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(v) => v,
        Err(detail) => {
            scenario.final_status = PrefetchScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_prefetch_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_prefetch_assembly(variant.isa_base, &scenario.generated_target),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(v) => v,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                PrefetchScenarioStatus::DependencyRejected
            } else {
                PrefetchScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_prefetch_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let labels = ["h0_target", "h0_marker", "tohost"]
        .into_iter()
        .enumerate()
        .map(|(i, l)| disassembly_label_address(&disassembly, l).map(|pc| (i, pc)))
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(|detail| format!("prefetch labels: {detail}"))?;
    scenario.target_pc = labels.get(&0).copied();
    scenario.marker_pc = labels.get(&1).copied();
    write_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        build.executable_file.clone(),
    )?;
    let spike = run_single_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    if spike.timed_out {
        scenario.final_status = PrefetchScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_prefetch_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike.stderr.contains("illegal instruction") {
            PrefetchScenarioStatus::SpikeUnsupported
        } else {
            PrefetchScenarioStatus::GenerationFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_prefetch_failure(args, scenario, &work_dir);
    }
    scenario.target_committed = spike_committed_at(&spike.stderr, 0, labels[&0]);
    scenario.marker_reached = spike_committed_at(&spike.stderr, 0, labels[&1]);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, labels[&2]);
    if !scenario.target_committed {
        scenario.final_status = PrefetchScenarioStatus::TargetNotCommitted;
        scenario.failure_detail = Some("typed prefetch target missing".to_string());
        return preserve_prefetch_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached {
        scenario.final_status = PrefetchScenarioStatus::MarkerNotReached;
        scenario.failure_detail = Some("prefetch marker missing".to_string());
        return preserve_prefetch_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = PrefetchScenarioStatus::NormalExitFailed;
        scenario.failure_detail = Some("tohost exit missing".to_string());
        return preserve_prefetch_failure(args, scenario, &work_dir);
    }
    scenario.final_status = PrefetchScenarioStatus::NonfunctionalNotMeasured;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn preserve_prefetch_failure(
    args: &Args,
    mut scenario: PrefetchScenario,
    work_dir: &Path,
) -> Result<PrefetchScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

fn render_prefetch_assembly(isa_base: ISABase, target: &str) -> String {
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    format!(
        r#".section .text
.globl _start
_start:
    la x14, prefetch_anchor
h0_target:
    {target}
h0_marker:
    addi x31, x0, 1960
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b
.section .data
.align 6
prefetch_anchor: .zero 64
.align 6
tohost: .dword 0
"#,
        target = target,
        tohost_store = tohost_store
    )
}

fn run_two_hart_atomic_scenario(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<TwoHartAtomicScenario, String> {
    let slug = format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        sweep_index,
        variant.generation_seed
    );
    let work_dir = args.output.join("work").join("concurrency").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let scenario_id = format!("two-hart-{slug}");
    let schedule_seed = derive_sweep_root_seed(
        args.seed ^ variant.generation_seed ^ 0x5457_4f5f_4841_5254,
        sweep_index,
    );
    let mut schedule_rng = StdRng::seed_from_u64(schedule_seed ^ 0x4445_4c41_595f_4154);
    let hart0_delay_nops = schedule_rng.random_range(0..=31);
    let hart1_delay_nops = schedule_rng.random_range(0..=31);
    let (profile, address_operand, data_operand, result_operand) =
        atomic_profile_for(instruction, variant.isa_base)?.ok_or_else(|| {
            format!(
                "atomic scenario `{}` has no typed profile",
                instruction.instruction_name
            )
        })?;
    let empty = || {
        two_hart_empty_scenario(
            &scenario_id,
            instruction,
            variant,
            schedule_seed,
            profile,
            ConcurrencyScenarioStatus::GenerationFailed,
        )
    };

    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        AuditMode::ConcurrencySweep,
        sweep_index,
        false,
    );
    let (mut targets0, source0) = match generate_exact_target(instruction, variant, &config) {
        Ok(value) => value,
        Err((status, detail)) => {
            let mut scenario = empty();
            scenario.final_status = match status {
                CatalogAuditStatus::DependencyRejected => {
                    ConcurrencyScenarioStatus::DependencyRejected
                }
                _ => ConcurrencyScenarioStatus::GenerationFailed,
            };
            scenario.failure_detail = Some(detail);
            return preserve_two_hart_failure(args, scenario, &work_dir);
        }
    };
    let hart1_variant = variant_for_sweep(variant, schedule_seed, 1);
    let (mut targets1, source1) = match generate_exact_target(instruction, &hart1_variant, &config)
    {
        Ok(value) => value,
        Err((status, detail)) => {
            let mut scenario = empty();
            scenario.source_typed_opcode_hart0 = source0;
            scenario.final_status = match status {
                CatalogAuditStatus::DependencyRejected => {
                    ConcurrencyScenarioStatus::DependencyRejected
                }
                _ => ConcurrencyScenarioStatus::GenerationFailed,
            };
            scenario.failure_detail = Some(detail);
            return preserve_two_hart_failure(args, scenario, &work_dir);
        }
    };
    let target0 = targets0
        .first_mut()
        .ok_or_else(|| "atomic target generator returned no hart0 sequence".to_string())?;
    let target1 = targets1
        .first_mut()
        .ok_or_else(|| "atomic target generator returned no hart1 sequence".to_string())?;

    // Pair spans occur only in RV32 AMOCAS.D and RV64 AMOCAS.Q.  These fixed,
    // even starts preserve every typed span without introducing x0 or helper
    // register aliases: destination x10[..], data x12[..], address x14.
    let destination = 10;
    let data = 12;
    let address = 14;
    for target in [&mut target0.instruction, &mut target1.instruction] {
        atomic_set_target_register(target, &address_operand, address)?;
        atomic_set_target_register(target, &data_operand, data)?;
        atomic_set_target_register(target, &result_operand, destination)?;
    }
    let target0_asm = target0.instruction.to_string();
    let target1_asm = target1.instruction.to_string();

    let mut rng0 = StdRng::seed_from_u64(variant.generation_seed ^ 0x4841_5254_305f_4154);
    let mut rng1 = StdRng::seed_from_u64(schedule_seed ^ 0x4841_5254_315f_4154);
    let transition0 = plan_atomic_transition(
        profile.operation,
        profile.access_width_bytes,
        &mut rng0,
        &config,
    )
    .map_err(|error| format!("plan hart0 atomic transition: {error}"))?;
    let transition1 = plan_atomic_transition(
        profile.operation,
        profile.access_width_bytes,
        &mut rng1,
        &config,
    )
    .map_err(|error| format!("plan hart1 atomic transition: {error}"))?;
    let hart0_operation = riscv_instruction_types::AtomicOperationInput {
        operation: profile.operation,
        access_width_bytes: profile.access_width_bytes,
        data: transition0.data_register,
        compare: transition0.compare_register,
    };
    let hart1_operation = riscv_instruction_types::AtomicOperationInput {
        operation: profile.operation,
        access_width_bytes: profile.access_width_bytes,
        data: transition1.data_register,
        compare: transition1.compare_register,
    };
    let registers = TwoHartAtomicRegisters {
        address: atomic_register_names(address, 1),
        data: atomic_register_names(data, profile.data_register_span),
        destination: atomic_register_names(destination, profile.destination_register_span),
        final_observer: atomic_register_names(16, profile.destination_register_span),
    };
    let mut scenario = TwoHartAtomicScenario {
        scenario_id,
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        schedule_seed,
        hart0_delay_nops,
        hart1_delay_nops,
        source_typed_opcode_hart0: source0,
        source_typed_opcode_hart1: source1,
        generated_instruction_sequence_hart0: vec![target0_asm.clone()],
        generated_instruction_sequence_hart1: vec![target1_asm.clone()],
        profile,
        initial_memory_hex: atomic_value_hex(transition0.initial_memory),
        hart0_inputs: atomic_operation_inputs(hart0_operation),
        hart1_inputs: atomic_operation_inputs(hart1_operation),
        registers,
        physical_object_label: TWO_HART_OBJECT_LABEL.to_string(),
        target_pc_hart0: None,
        target_pc_hart1: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        final_observer_pc_hart0: None,
        final_observer_pc_hart1: None,
        target_committed_hart0: false,
        target_committed_hart1: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_old_hart0_hex: None,
        observed_old_hart1_hex: None,
        observed_final_hart0_hex: None,
        observed_final_hart1_hex: None,
        final_status: ConcurrencyScenarioStatus::HarnessProtocolFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = ConcurrencyScenarioStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_two_hart_failure(args, scenario, &work_dir);
        }
    };
    let assembly = render_two_hart_atomic_assembly(
        variant.isa_base,
        profile,
        transition0.initial_memory,
        hart0_operation,
        hart1_operation,
        &target0_asm,
        &target1_asm,
        hart0_delay_nops,
        hart1_delay_nops,
    );
    let asm_path = work_dir.join("scenario.s");
    fs::write(&asm_path, assembly).map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                ConcurrencyScenarioStatus::DependencyRejected
            } else {
                ConcurrencyScenarioStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_two_hart_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    let label = |name| disassembly_label_address(&disassembly, name);
    let labels = match [
        ("h0_target", 0usize),
        ("h1_target", 1),
        ("h0_final", 2),
        ("h1_final", 3),
        ("h0_marker", 4),
        ("h1_marker", 5),
        ("tohost", 6),
    ]
    .into_iter()
    .map(|(name, index)| label(name).map(|address| (index, address)))
    .collect::<Result<BTreeMap<_, _>, _>>()
    {
        Ok(labels) => labels,
        Err(detail) => {
            scenario.final_status = ConcurrencyScenarioStatus::HarnessProtocolFailed;
            scenario.failure_detail = Some(detail);
            return preserve_two_hart_failure(args, scenario, &work_dir);
        }
    };
    scenario.target_pc_hart0 = labels.get(&0).copied();
    scenario.target_pc_hart1 = labels.get(&1).copied();
    scenario.final_observer_pc_hart0 = labels.get(&2).copied();
    scenario.final_observer_pc_hart1 = labels.get(&3).copied();
    scenario.marker_pc_hart0 = labels.get(&4).copied();
    scenario.marker_pc_hart1 = labels.get(&5).copied();
    write_two_hart_spike_command(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
    )?;
    let spike = run_two_hart_spike(args, &work_dir, &extensions, &build.executable_file)?;
    fs::write(work_dir.join("spike_stdout.log"), &spike.stdout).map_err(io_error)?;
    fs::write(work_dir.join("spike_stderr.log"), &spike.stderr).map_err(io_error)?;
    if spike.timed_out {
        scenario.final_status = ConcurrencyScenarioStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_two_hart_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        scenario.final_status = if spike_log_has_illegal_instruction(&spike.stderr) {
            ConcurrencyScenarioStatus::SpikeUnsupported
        } else {
            ConcurrencyScenarioStatus::HarnessProtocolFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_two_hart_failure(args, scenario, &work_dir);
    }
    let target0_pc = labels[&0];
    let target1_pc = labels[&1];
    let final0_pc = labels[&2];
    let final1_pc = labels[&3];
    let marker0_pc = labels[&4];
    let marker1_pc = labels[&5];
    let tohost = labels[&6];
    scenario.target_committed_hart0 = spike_committed_at(&spike.stderr, 0, target0_pc);
    scenario.target_committed_hart1 = spike_committed_at(&spike.stderr, 1, target1_pc);
    scenario.marker_reached_hart0 = spike_committed_at(&spike.stderr, 0, marker0_pc);
    scenario.marker_reached_hart1 = spike_committed_at(&spike.stderr, 1, marker1_pc);
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, tohost);
    if !scenario.target_committed_hart0 || !scenario.target_committed_hart1 {
        scenario.final_status = ConcurrencyScenarioStatus::TargetNotCommitted;
        scenario.failure_detail =
            Some("one or both typed atomic targets did not commit".to_string());
        return preserve_two_hart_failure(args, scenario, &work_dir);
    }
    if !scenario.marker_reached_hart0 || !scenario.marker_reached_hart1 {
        scenario.final_status = ConcurrencyScenarioStatus::MarkerNotReached;
        scenario.failure_detail =
            Some("one or both continuation markers did not commit".to_string());
        return preserve_two_hart_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = ConcurrencyScenarioStatus::NormalExitFailed;
        scenario.failure_detail =
            Some("no successful sole-owner tohost write observed".to_string());
        return preserve_two_hart_failure(args, scenario, &work_dir);
    }
    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let destination_registers =
        atomic_register_names(destination, profile.destination_register_span);
    let final_registers = atomic_register_names(16, profile.destination_register_span);
    let old0 = spike_register_span_at(
        &spike.stderr,
        0,
        target0_pc,
        &destination_registers,
        xlen_bytes,
        profile.access_width_bytes,
    );
    let old1 = spike_register_span_at(
        &spike.stderr,
        1,
        target1_pc,
        &destination_registers,
        xlen_bytes,
        profile.access_width_bytes,
    );
    let final0 = spike_register_span_from_loads(
        &spike.stderr,
        0,
        final0_pc,
        &final_registers,
        xlen_bytes,
        profile.access_width_bytes,
    );
    let final1 = spike_register_span_from_loads(
        &spike.stderr,
        1,
        final1_pc,
        &final_registers,
        xlen_bytes,
        profile.access_width_bytes,
    );
    let Some((old0, old1, final0, final1)) = old0
        .zip(old1)
        .zip(final0)
        .zip(final1)
        .map(|(((old0, old1), final0), final1)| (old0, old1, final0, final1))
    else {
        scenario.final_status = ConcurrencyScenarioStatus::HarnessProtocolFailed;
        scenario.failure_detail =
            Some("target/final register write missing from Spike trace".to_string());
        return preserve_two_hart_failure(args, scenario, &work_dir);
    };
    scenario.observed_old_hart0_hex = Some(atomic_value_hex(old0));
    scenario.observed_old_hart1_hex = Some(atomic_value_hex(old1));
    scenario.observed_final_hart0_hex = Some(atomic_value_hex(final0));
    scenario.observed_final_hart1_hex = Some(atomic_value_hex(final1));
    scenario.final_status = ConcurrencyScenarioStatus::ObservationOnly;
    scenario.failure_detail = None;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

fn atomic_operation_inputs(
    operation: riscv_instruction_types::AtomicOperationInput,
) -> TwoHartAtomicInputs {
    TwoHartAtomicInputs {
        operation: operation.operation,
        access_width_bytes: operation.access_width_bytes,
        data_hex: atomic_value_hex(operation.data),
        compare_hex: operation.compare.map(atomic_value_hex),
    }
}

fn two_hart_empty_scenario(
    scenario_id: &str,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    schedule_seed: u64,
    profile: AtomicInstructionProfile,
    status: ConcurrencyScenarioStatus,
) -> TwoHartAtomicScenario {
    let empty_input = TwoHartAtomicInputs {
        operation: profile.operation,
        access_width_bytes: profile.access_width_bytes,
        data_hex: String::new(),
        compare_hex: None,
    };
    TwoHartAtomicScenario {
        scenario_id: scenario_id.to_string(),
        instruction_name: instruction.instruction_name.clone(),
        extension: instruction.extension.clone(),
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        schedule_seed,
        hart0_delay_nops: 0,
        hart1_delay_nops: 0,
        source_typed_opcode_hart0: String::new(),
        source_typed_opcode_hart1: String::new(),
        generated_instruction_sequence_hart0: Vec::new(),
        generated_instruction_sequence_hart1: Vec::new(),
        profile,
        initial_memory_hex: String::new(),
        hart0_inputs: empty_input.clone(),
        hart1_inputs: empty_input,
        registers: TwoHartAtomicRegisters {
            address: Vec::new(),
            data: Vec::new(),
            destination: Vec::new(),
            final_observer: Vec::new(),
        },
        physical_object_label: TWO_HART_OBJECT_LABEL.to_string(),
        target_pc_hart0: None,
        target_pc_hart1: None,
        marker_pc_hart0: None,
        marker_pc_hart1: None,
        final_observer_pc_hart0: None,
        final_observer_pc_hart1: None,
        target_committed_hart0: false,
        target_committed_hart1: false,
        marker_reached_hart0: false,
        marker_reached_hart1: false,
        normal_exit: false,
        observed_old_hart0_hex: None,
        observed_old_hart1_hex: None,
        observed_final_hart0_hex: None,
        observed_final_hart1_hex: None,
        final_status: status,
        failure_detail: None,
        artifact_paths: Vec::new(),
    }
}

fn preserve_two_hart_failure(
    args: &Args,
    mut scenario: TwoHartAtomicScenario,
    work_dir: &Path,
) -> Result<TwoHartAtomicScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

struct SpikeCommandOutput {
    success: bool,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

fn run_two_hart_spike(
    args: &Args,
    work_dir: &Path,
    extensions: &IsaExtensions,
    executable: &Path,
) -> Result<SpikeCommandOutput, String> {
    run_two_hart_spike_with_limit(
        args,
        work_dir,
        extensions,
        executable,
        TWO_HART_INSTRUCTION_LIMIT,
    )
}

fn run_two_hart_spike_with_limit(
    args: &Args,
    work_dir: &Path,
    extensions: &IsaExtensions,
    executable: &Path,
    instruction_limit: u64,
) -> Result<SpikeCommandOutput, String> {
    run_multihart_spike_with_limit(args, work_dir, extensions, executable, 2, instruction_limit)
}

fn run_multihart_spike_with_limit(
    args: &Args,
    work_dir: &Path,
    extensions: &IsaExtensions,
    executable: &Path,
    hart_count: usize,
    instruction_limit: u64,
) -> Result<SpikeCommandOutput, String> {
    if !(1..=32).contains(&hart_count) {
        return Err(format!(
            "invalid Spike hart count {hart_count}; expected 1..=32"
        ));
    }
    // `work_dir` is also the child process' current directory.  Build
    // helpers intentionally return paths relative to the audit process, so
    // passing that relative path directly would make Spike look for
    // `work_dir/work_dir/scenario.elf`.  Canonicalize before changing cwd;
    // this keeps every multi-hart replay usable from both relative and
    // absolute output roots and makes the saved command line reproducible.
    let executable = resolve_spike_executable_for_child(executable, "multi-hart")?;
    let march = march_from_extensions(extensions)
        .map_err(|error| error.to_string())?
        .to_uppercase();
    // Commit logging is intentionally verbose.  Redirect it straight to the
    // replay artifact rather than keeping a pipe unread while polling the
    // child: a busy-waiting hart can otherwise fill the pipe and manufacture a
    // host-side timeout before the other hart gets a chance to publish done.
    let stdout_path = work_dir.join("spike_stdout.log");
    let stderr_path = work_dir.join("spike_stderr.log");
    let stdout = fs::File::create(&stdout_path).map_err(io_error)?;
    let stderr = fs::File::create(&stderr_path).map_err(io_error)?;
    let mut child = Command::new(&args.spike)
        .current_dir(work_dir)
        .args([
            &format!("-p{hart_count}"),
            &format!("--isa={march}"),
            "--priv=m",
            "--log-commits",
            "-l",
            &format!("--instructions={instruction_limit}"),
        ])
        .arg(&executable)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|error| format!("spawn Spike: {error}"))?;
    let deadline = Instant::now() + Duration::from_secs(args.timeout_secs);
    let status = loop {
        if let Some(status) = child.try_wait().map_err(io_error)? {
            break Some(status);
        }
        if Instant::now() >= deadline {
            child.kill().map_err(io_error)?;
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    child.wait().map_err(io_error)?;
    Ok(SpikeCommandOutput {
        success: status.is_some_and(|status| status.success()),
        timed_out: status.is_none(),
        stdout: fs::read_to_string(stdout_path).map_err(io_error)?,
        stderr: fs::read_to_string(stderr_path).map_err(io_error)?,
    })
}

fn run_single_hart_spike(
    args: &Args,
    work_dir: &Path,
    extensions: &IsaExtensions,
    executable: &Path,
) -> Result<SpikeCommandOutput, String> {
    // See the multi-hart runner: the child runs from `work_dir`, therefore
    // the ELF argument must be absolute when the build path was relative.
    let executable = resolve_spike_executable_for_child(executable, "single-hart")?;
    let march = march_from_extensions(extensions)
        .map_err(|error| error.to_string())?
        .to_uppercase();
    let extension_names = match extensions {
        IsaExtensions::Rv32(values) => values.iter().map(ToString::to_string).collect(),
        IsaExtensions::Rv64(values) => values.iter().map(ToString::to_string).collect(),
    };
    let stdout_path = work_dir.join("spike_stdout.log");
    let stderr_path = work_dir.join("spike_stderr.log");
    let stdout = fs::File::create(&stdout_path).map_err(io_error)?;
    let stderr = fs::File::create(&stderr_path).map_err(io_error)?;
    let mut child = Command::new(&args.spike)
        .current_dir(work_dir)
        .args([
            "-p1",
            &format!("--isa={march}"),
            &format!("--priv={}", spike_priv_mode(&extension_names)),
            "--log-commits",
            "-l",
            "--instructions=50000",
        ])
        .arg(&executable)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|error| format!("spawn Spike: {error}"))?;
    let deadline = Instant::now() + Duration::from_secs(args.timeout_secs);
    let status = loop {
        if let Some(status) = child.try_wait().map_err(io_error)? {
            break Some(status);
        }
        if Instant::now() >= deadline {
            child.kill().map_err(io_error)?;
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    child.wait().map_err(io_error)?;
    Ok(SpikeCommandOutput {
        success: status.is_some_and(|status| status.success()),
        timed_out: status.is_none(),
        stdout: fs::read_to_string(stdout_path).map_err(io_error)?,
        stderr: fs::read_to_string(stderr_path).map_err(io_error)?,
    })
}

fn resolve_spike_executable_for_child(executable: &Path, family: &str) -> Result<PathBuf, String> {
    executable.canonicalize().map_err(|error| {
        format!(
            "cannot resolve {family} Spike executable {}: {error}",
            executable.display()
        )
    })
}

fn write_two_hart_spike_command(
    path: PathBuf,
    args: &Args,
    extensions: &IsaExtensions,
    executable: &Path,
) -> Result<(), String> {
    write_two_hart_spike_command_with_limit(
        path,
        args,
        extensions,
        executable,
        TWO_HART_INSTRUCTION_LIMIT,
    )
}

fn write_two_hart_spike_command_with_limit(
    path: PathBuf,
    args: &Args,
    extensions: &IsaExtensions,
    executable: &Path,
    instruction_limit: u64,
) -> Result<(), String> {
    write_multihart_spike_command_with_limit(
        path,
        args,
        extensions,
        executable,
        2,
        instruction_limit,
    )
}

fn write_multihart_spike_command_with_limit(
    path: PathBuf,
    args: &Args,
    extensions: &IsaExtensions,
    executable: &Path,
    hart_count: usize,
    instruction_limit: u64,
) -> Result<(), String> {
    if !(1..=32).contains(&hart_count) {
        return Err(format!(
            "invalid Spike hart count {hart_count}; expected 1..=32"
        ));
    }
    let march = march_from_extensions(extensions).map_err(|error| error.to_string())?;
    let name = executable
        .file_name()
        .ok_or_else(|| format!("two-hart ELF has no file name: {}", executable.display()))?;
    fs::write(
        path,
        format!(
            "# Run from this artifact directory.\n{} -p{} --isa={} --priv=m --log-commits -l --instructions={} ./{}\n",
            args.spike.display(),
            hart_count,
            march.to_uppercase(),
            instruction_limit,
            name.to_string_lossy(),
        ),
    )
    .map_err(io_error)
}

fn spike_committed_at(log: &str, hart: u32, pc: u64) -> bool {
    log.lines().any(|line| {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        fields.len() >= 4
            && fields[0] == "core"
            && fields[1].trim_end_matches(':') == hart.to_string()
            && parse_spike_hex(fields[3]) == Some(pc)
    })
}

/// The Spike commit log is emitted in the global execution order.  A wait
/// capsule needs more than two PCs being present: its wake writer must commit
/// before the waiting target can retire.  Preserve that ordering explicitly
/// rather than accepting a schedule where the target happened to fall through
/// before hart 1 wrote the reservation object.
fn spike_commit_ordinal(log: &str, hart: u32, pc: u64) -> Option<usize> {
    log.lines().enumerate().find_map(|(ordinal, line)| {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        (fields.len() >= 4
            && fields[0] == "core"
            && fields[1].trim_end_matches(':') == hart.to_string()
            && parse_spike_hex(fields[3]) == Some(pc))
        .then_some(ordinal)
    })
}

fn spike_register_span_at(
    log: &str,
    hart: u32,
    pc: u64,
    registers: &[String],
    xlen_bytes: u16,
    access_width_bytes: u16,
) -> Option<AtomicBitValue> {
    let mut values = BTreeMap::new();
    for line in log.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 5
            || fields[0] != "core"
            || fields[1].trim_end_matches(':') != hart.to_string()
            || parse_spike_hex(fields[3]) != Some(pc)
        {
            continue;
        }
        for register in registers {
            if let Some(index) = fields.iter().position(|field| *field == register) {
                if let Some(value) = fields
                    .get(index + 1)
                    .and_then(|value| parse_spike_hex(value))
                {
                    values.insert(register.clone(), u128::from(value));
                }
            }
        }
    }
    let value = atomic_join_observed_chunks(registers, &values, xlen_bytes)?;
    // B/H/W register writeback is sign-extended on RV64, while the atomic
    // linearization object is the raw access-width bit-vector.  Pair spans
    // still reconstruct all XLEN chunks before this truncation.
    AtomicBitValue::new(access_width_bytes, value).ok()
}

/// The final object observer uses one explicit load per XLEN chunk.  Unlike an
/// AMOCAS pair result, those writes occur at consecutive PCs, not on one
/// instruction-commit line.  Keep that distinction explicit rather than
/// treating a missing high chunk as a target trace failure.
fn spike_register_span_from_loads(
    log: &str,
    hart: u32,
    first_pc: u64,
    registers: &[String],
    xlen_bytes: u16,
    access_width_bytes: u16,
) -> Option<AtomicBitValue> {
    let mut values = BTreeMap::new();
    for (index, register) in registers.iter().enumerate() {
        let pc = first_pc.checked_add((index as u64) * 4)?;
        let value = spike_register_span_at(
            log,
            hart,
            pc,
            std::slice::from_ref(register),
            xlen_bytes,
            xlen_bytes,
        )?;
        values.insert(register.clone(), value.as_u128());
    }
    let value = atomic_join_observed_chunks(registers, &values, xlen_bytes)?;
    AtomicBitValue::new(access_width_bytes, value).ok()
}

fn render_two_hart_atomic_assembly(
    isa_base: ISABase,
    profile: AtomicInstructionProfile,
    initial_memory: AtomicBitValue,
    hart0: riscv_instruction_types::AtomicOperationInput,
    hart1: riscv_instruction_types::AtomicOperationInput,
    target0: &str,
    target1: &str,
    hart0_delay_nops: usize,
    hart1_delay_nops: usize,
) -> String {
    let xlen_bytes = match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let initial = render_memory_initialization(initial_memory, isa_base);
    let hart0_values = render_target_register_initialization(profile, hart0, isa_base);
    let hart1_values = render_target_register_initialization(profile, hart1, isa_base);
    let final_loads = render_final_observer_loads(profile.access_width_bytes, isa_base);
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    let render_nops = |count: usize| {
        (0..count)
            .map(|_| "    addi x0, x0, 0")
            .collect::<Vec<_>>()
            .join("\n")
    };
    let hart0_delay = render_nops(hart0_delay_nops);
    let hart1_delay = render_nops(hart1_delay_nops);
    let _ = xlen_bytes;
    format!(
        r#".section .text
.globl _start
_start:
    # Follow the bare-metal startup ABI used by the existing Spike harness:
    # the boot ROM passes/uses a0 for hart identity.  The atomic target may
    # later overwrite x10, but only after this one-time dispatch.
    csrr x10, mhartid
    bnez x10, hart1

hart0:
    la x14, {object}
{initial}
    la x24, start_flag
    sw x0, 0(x24)
    la x24, done0
    sw x0, 0(x24)
    la x24, done1
    sw x0, 0(x24)
    la x24, marker1_seen
    sw x0, 0(x24)
    fence rw, rw
    li x21, 1
    la x24, start_flag
    sw x21, 0(x24)
    fence rw, rw
    la x14, {object}
{hart0_values}
{hart0_delay}
h0_target:
    {target0}
    fence rw, rw
    li x21, 1
    la x24, done0
    sw x21, 0(x24)
    li x23, {wait_budget}
h0_wait_done1:
    la x24, done1
    lw x22, 0(x24)
    bnez x22, h0_done1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_done1
    j atomic_timeout
h0_done1_observed:
    fence rw, rw
    li x23, {wait_budget}
h0_wait_marker1:
    la x24, marker1_seen
    lw x22, 0(x24)
    bnez x22, h0_marker1_observed
    addi x23, x23, -1
    bnez x23, h0_wait_marker1
    j atomic_timeout
h0_marker1_observed:
    fence rw, rw
    la x14, {object}
h0_final:
{final_loads}
h0_marker:
    addi x31, x0, 2000
    li x21, 1
    la x24, tohost
    {tohost_store}
1:  j 1b

hart1:
    li x23, {wait_budget}
h1_wait_start:
    la x24, start_flag
    lw x22, 0(x24)
    bnez x22, h1_start_observed
    addi x23, x23, -1
    bnez x23, h1_wait_start
    j atomic_timeout
h1_start_observed:
    fence rw, rw
    la x14, {object}
{hart1_values}
{hart1_delay}
h1_target:
    {target1}
    fence rw, rw
    li x21, 1
    la x24, done1
    sw x21, 0(x24)
    li x23, {wait_budget}
h1_wait_done0:
    la x24, done0
    lw x22, 0(x24)
    bnez x22, h1_done0_observed
    addi x23, x23, -1
    bnez x23, h1_wait_done0
    j atomic_timeout
h1_done0_observed:
    fence rw, rw
    la x14, {object}
h1_final:
{final_loads}
h1_marker:
    addi x31, x0, 2001
    li x21, 1
    la x24, marker1_seen
    sw x21, 0(x24)
2:  wfi
    j 2b

atomic_timeout:
    li x21, 3
    la x24, tohost
    {tohost_store}
3:  wfi
    j 3b

.section .data
.align 6
{object}: .zero 64
.align 6
start_flag: .word 0
.align 6
done0: .word 0
.align 6
done1: .word 0
.align 6
marker1_seen: .word 0
.align 6
tohost: .dword 0
"#,
        object = TWO_HART_OBJECT_LABEL,
        initial = initial,
        hart0_values = hart0_values,
        hart1_values = hart1_values,
        hart0_delay = hart0_delay,
        hart1_delay = hart1_delay,
        target0 = target0,
        target1 = target1,
        final_loads = final_loads,
        tohost_store = tohost_store,
        wait_budget = DIRECTED_MULTI_HART_WAIT_BUDGET,
    )
}

fn render_memory_initialization(initial: AtomicBitValue, isa_base: ISABase) -> String {
    let xlen_bytes = match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    atomic_chunks(initial, xlen_bytes)
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let offset = index * usize::from(xlen_bytes);
            let store = if xlen_bytes == 4 { "sw" } else { "sd" };
            format!("    li x13, 0x{value:x}\n    {store} x13, {offset}(x14)")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_target_register_initialization(
    profile: AtomicInstructionProfile,
    operation: riscv_instruction_types::AtomicOperationInput,
    isa_base: ISABase,
) -> String {
    let xlen_bytes = match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let mut lines = Vec::new();
    for (offset, value) in atomic_chunks(operation.data, xlen_bytes)
        .into_iter()
        .enumerate()
    {
        lines.push(format!("    li x{}, 0x{value:x}", 12 + offset));
    }
    if profile.operation.is_compare_and_swap() {
        for (offset, value) in atomic_chunks(operation.compare.expect("CAS compare"), xlen_bytes)
            .into_iter()
            .enumerate()
        {
            lines.push(format!("    li x{}, 0x{value:x}", 10 + offset));
        }
    }
    lines.join("\n")
}

fn render_final_observer_loads(access_width_bytes: u16, isa_base: ISABase) -> String {
    atomic_memory_chunk_widths(access_width_bytes, isa_base)
        .into_iter()
        .enumerate()
        .map(|(index, (width, offset))| {
            let mnemonic = atomic_load_mnemonic(width).expect("typed final observer width");
            format!("    {mnemonic} x{}, {offset}(x14)", 16 + index)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_all_records(
    args: &Args,
    plan: &CatalogAuditPlan,
) -> Result<Vec<CatalogAuditRecord>, String> {
    let worker_count = args.jobs.min(plan.instructions.len().max(1));
    let next_index = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::channel::<(usize, Result<CatalogAuditRecord, String>)>();

    thread::scope(|scope| {
        for _ in 0..worker_count {
            let sender = sender.clone();
            let next_index = &next_index;
            scope.spawn(move || {
                loop {
                    let index = next_index.fetch_add(1, Ordering::Relaxed);
                    let Some(instruction) = plan.instructions.get(index) else {
                        break;
                    };
                    if sender
                        .send((index, run_instruction_record(args, instruction)))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        drop(sender);

        let mut slots = (0..plan.instructions.len())
            .map(|_| None)
            .collect::<Vec<Option<Result<CatalogAuditRecord, String>>>>();
        for _ in 0..plan.instructions.len() {
            let (index, result) = receiver
                .recv()
                .map_err(|error| format!("catalog audit worker stopped early: {error}"))?;
            slots[index] = Some(result);
        }

        slots
            .into_iter()
            .enumerate()
            .map(|(index, slot)| {
                slot.ok_or_else(|| format!("catalog audit worker omitted record index {index}"))?
            })
            .collect()
    })
}

fn run_instruction_record(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
) -> Result<CatalogAuditRecord, String> {
    let effective_seed_count = args.effective_seed_count_for(instruction);
    let attempt_capacity = instruction
        .variants
        .len()
        .checked_mul(effective_seed_count)
        .ok_or_else(|| "per-instruction attempt capacity overflowed usize".to_string())?;
    let mut attempts = Vec::with_capacity(attempt_capacity);
    for variant in &instruction.variants {
        for sweep_index in 0..effective_seed_count {
            let sweep_variant = variant_for_sweep(variant, args.seed, sweep_index);
            attempts.push(run_variant(args, instruction, &sweep_variant, sweep_index)?);
        }
    }
    let generated_success = !attempts.is_empty()
        && attempts.iter().all(|attempt| {
            !attempt.generated_instruction_sequence.is_empty()
                && !matches!(
                    attempt.final_status,
                    CatalogAuditStatus::MissingStrategy
                        | CatalogAuditStatus::GenerationFailed
                        | CatalogAuditStatus::DependencyRejected
                )
        });
    let final_status = aggregate_status(&attempts);
    let reproducible_artifact_paths = attempts
        .iter()
        .flat_map(|attempt| attempt.artifact_paths.iter().cloned())
        .collect();
    Ok(CatalogAuditRecord {
        plan: instruction.clone(),
        attempts,
        generated_success,
        final_status,
        failure_category: final_status,
        reproducible_artifact_paths,
    })
}

fn validate_frozen_plan(plan: &CatalogAuditPlan) -> Result<(), String> {
    if plan.catalog_total != FROZEN_CATALOG_TOTAL {
        return Err(format!(
            "frozen catalog denominator changed: expected {FROZEN_CATALOG_TOTAL}, got {}",
            plan.catalog_total
        ));
    }
    if plan.source.commit != FROZEN_UNIFIED_DB_COMMIT {
        return Err(format!(
            "frozen Unified DB commit changed: expected {FROZEN_UNIFIED_DB_COMMIT}, got {}",
            plan.source.commit
        ));
    }
    if plan.instructions.len() != plan.catalog_total {
        return Err(format!(
            "plan omitted catalog rows: catalog_total={} planned={}",
            plan.catalog_total,
            plan.instructions.len()
        ));
    }
    Ok(())
}

fn derive_sweep_root_seed(root_seed: u64, sweep_index: usize) -> u64 {
    if sweep_index == 0 {
        return root_seed;
    }
    let mut value =
        root_seed.wrapping_add((sweep_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn variant_for_sweep(
    variant: &CatalogVariantAuditPlan,
    root_seed: u64,
    sweep_index: usize,
) -> CatalogVariantAuditPlan {
    let mut variant = variant.clone();
    let sweep_root_seed = derive_sweep_root_seed(root_seed, sweep_index);
    variant.generation_seed ^= root_seed ^ sweep_root_seed;
    variant
}

fn csr_catalog_probe_opcode(name: &str) -> bool {
    matches!(name, "csrrs" | "csrrc" | "csrrsi" | "csrrci")
}

fn summarize_stress_attempts(
    report: &CatalogAuditReport,
    manifest: &CatalogStressManifest,
) -> Result<CatalogStressSummary, String> {
    let attempts = report
        .records
        .iter()
        .flat_map(|record| record.attempts.iter())
        .collect::<Vec<_>>();
    let reported_variant_attempt_total = attempts.len();
    let mut status_counts = BTreeMap::new();
    for attempt in &attempts {
        *status_counts.entry(attempt.final_status).or_insert(0) += 1;
    }
    let mutually_exclusive_status_total = status_counts.values().sum();
    let mut observed_target_value_class_counts = BTreeMap::new();
    let mut planned_value_coverage_counts = BTreeMap::new();
    for planned in attempts
        .iter()
        .flat_map(|attempt| attempt.planned_value_coverage.iter())
    {
        *planned_value_coverage_counts
            .entry(planned.clone())
            .or_insert(0) += 1;
    }
    for value in attempts
        .iter()
        .flat_map(|attempt| attempt.target_operand_values.iter())
    {
        for class in &value.value_classes {
            *observed_target_value_class_counts
                .entry(class.clone())
                .or_insert(0) += 1;
        }
    }
    let csr_attempts = attempts
        .iter()
        .filter_map(|attempt| attempt.csr_observation.as_ref())
        .collect::<Vec<_>>();
    let atomic_attempts = attempts
        .iter()
        .filter_map(|attempt| attempt.atomic_observation.as_ref())
        .collect::<Vec<_>>();
    let mut csr_address_counts = BTreeMap::new();
    let mut csr_address_number_counts = BTreeMap::new();
    let mut csr_value_pattern_counts = BTreeMap::new();
    let mut csr_execution_risk_counts = BTreeMap::new();
    for csr in &csr_attempts {
        *csr_address_counts.entry(csr.address.clone()).or_insert(0) += 1;
        if let Some(address) = csr.address_number {
            *csr_address_number_counts
                .entry(format!("0x{address:03x}"))
                .or_insert(0) += 1;
        }
        if let Some(pattern) = csr.selected_value_pattern {
            *csr_value_pattern_counts
                .entry(format!("{pattern:?}"))
                .or_insert(0) += 1;
        }
        if let Some(behavior) = csr.behavior {
            *csr_execution_risk_counts
                .entry(format!("{:?}", behavior.execution_risk))
                .or_insert(0) += 1;
        }
    }
    let catalog_addresses = checked_in_standard_csr_catalog()
        .csrs
        .iter()
        .map(|csr| csr.address)
        .collect::<BTreeSet<_>>();
    let observed_catalog_addresses = csr_attempts
        .iter()
        .filter_map(|csr| csr.address_number)
        .filter(|address| catalog_addresses.contains(address))
        .collect::<BTreeSet<_>>();
    let summary = CatalogStressSummary {
        planned_variant_attempt_total: manifest.planned_variant_attempt_total,
        reported_variant_attempt_total,
        silently_omitted_variant_attempts: manifest
            .planned_variant_attempt_total
            .saturating_sub(reported_variant_attempt_total),
        status_counts,
        mutually_exclusive_status_total,
        generated_success_attempts: attempts
            .iter()
            .filter(|attempt| !attempt.generated_instruction_sequence.is_empty())
            .count(),
        assembler_pass_attempts: attempts
            .iter()
            .filter(|attempt| attempt.assembler_validation == StageValidationResult::Pass)
            .count(),
        spike_execution_pass_attempts: attempts
            .iter()
            .filter(|attempt| attempt.spike_execution == StageValidationResult::Pass)
            .count(),
        continuation_marker_reached_attempts: attempts
            .iter()
            .filter(|attempt| attempt.continuation_marker_reached)
            .count(),
        successful_tohost_exit_attempts: attempts
            .iter()
            .filter(|attempt| attempt.final_normal_exit)
            .count(),
        attempts_with_observed_target_operands: attempts
            .iter()
            .filter(|attempt| !attempt.target_operand_values.is_empty())
            .count(),
        planned_value_coverage_counts,
        observed_target_value_class_counts,
        csr_attempts: csr_attempts.len(),
        csr_pure_read_attempts: csr_attempts.iter().filter(|csr| csr.pure_read).count(),
        csr_write_attempts: csr_attempts
            .iter()
            .filter(|csr| csr.write_attempted)
            .count(),
        csr_read_only_address_attempts: csr_attempts
            .iter()
            .filter(|csr| csr.architecturally_read_only)
            .count(),
        csr_post_write_readbacks: csr_attempts
            .iter()
            .filter(|csr| csr.readback_value_hex.is_some())
            .count(),
        csr_catalog_addresses_observed: observed_catalog_addresses.len(),
        csr_catalog_addresses_omitted: catalog_addresses
            .len()
            .saturating_sub(observed_catalog_addresses.len()),
        csr_address_counts,
        csr_address_number_counts,
        csr_value_pattern_counts,
        csr_execution_risk_counts,
        atomic_attempts: atomic_attempts.len(),
        atomic_observed_attempts: atomic_attempts
            .iter()
            .filter(|observation| observation.result == AtomicExecutionResult::Observed)
            .count(),
        atomic_unsatisfiable_attempts: atomic_attempts
            .iter()
            .filter(|observation| {
                observation.result == AtomicExecutionResult::UnsatisfiableConfiguration
            })
            .count(),
        atomic_not_executed_attempts: atomic_attempts
            .iter()
            .filter(|observation| observation.result == AtomicExecutionResult::NotExecuted)
            .count(),
    };
    validate_stress_invariants(report, manifest, &summary)?;
    Ok(summary)
}

fn validate_stress_invariants(
    report: &CatalogAuditReport,
    manifest: &CatalogStressManifest,
    summary: &CatalogStressSummary,
) -> Result<(), String> {
    if summary.reported_variant_attempt_total != summary.planned_variant_attempt_total {
        return Err(format!(
            "reported variant attempts must equal planned attempts: planned={} reported={}",
            summary.planned_variant_attempt_total, summary.reported_variant_attempt_total
        ));
    }
    if summary.silently_omitted_variant_attempts != 0 {
        return Err(format!(
            "silently omitted variant attempts must be zero, got {}",
            summary.silently_omitted_variant_attempts
        ));
    }
    if summary.mutually_exclusive_status_total != summary.planned_variant_attempt_total {
        return Err(format!(
            "variant attempt status total must equal planned attempts: planned={} status_total={}",
            summary.planned_variant_attempt_total, summary.mutually_exclusive_status_total
        ));
    }
    if manifest.mode == AuditMode::CsrSweep {
        if summary.csr_catalog_addresses_observed != manifest.csr_catalog_total
            || summary.csr_catalog_addresses_omitted != 0
        {
            return Err(format!(
                "CSR sweep must report every frozen CSR address: catalog={} observed={} omitted={}",
                manifest.csr_catalog_total,
                summary.csr_catalog_addresses_observed,
                summary.csr_catalog_addresses_omitted
            ));
        }
    }
    for record in &report.records {
        let expected_seed_count =
            if manifest.mode == AuditMode::CsrSweep && !record.plan.csr_operands.is_empty() {
                manifest.csr_seed_count
            } else {
                manifest.default_seed_count
            };
        let expected = record
            .plan
            .variants
            .len()
            .checked_mul(expected_seed_count)
            .ok_or_else(|| "record attempt expectation overflowed usize".to_string())?;
        if record.attempts.len() != expected {
            return Err(format!(
                "instruction `{}` must report {expected} variant attempts, got {}",
                record.plan.instruction_name,
                record.attempts.len()
            ));
        }
        for attempt in &record.attempts {
            let Some(csr) = attempt.csr_observation.as_ref() else {
                continue;
            };
            if csr.pure_read == csr.write_attempted {
                return Err(format!(
                    "instruction `{}` CSR attempt must be exactly one of pure-read or write",
                    record.plan.instruction_name
                ));
            }
            if csr.architecturally_read_only && csr.write_attempted {
                return Err(format!(
                    "instruction `{}` attempted to write read-only CSR `{}`",
                    record.plan.instruction_name, csr.address
                ));
            }
            if csr.pure_read
                && (csr.restore_instruction.is_some() || csr.readback_register.is_some())
            {
                return Err(format!(
                    "instruction `{}` pure-read CSR `{}` unexpectedly emitted a write/restore capsule",
                    record.plan.instruction_name, csr.address
                ));
            }
            if csr.write_attempted
                && attempt.final_status == CatalogAuditStatus::Pass
                && attempt.target_exception_result.is_empty()
                && csr.readback_value_hex.is_none()
            {
                return Err(format!(
                    "instruction `{}` successful CSR write to `{}` did not capture post-write readback",
                    record.plan.instruction_name, csr.address
                ));
            }
        }
        if manifest.mode == AuditMode::AtomicSweep {
            for attempt in &record.attempts {
                // Generation failure has no typed target to decorate.  Every
                // generated AMO/CAS target, including GNU/Spike unsupported
                // cases, must nevertheless retain an explicit observation so
                // it cannot disappear from the semantic denominator.
                if attempt.original_typed_opcode.is_some() {
                    let expected_atomic =
                        atomic_profile_for(&record.plan, attempt.isa_base)?.is_some();
                    if expected_atomic != attempt.atomic_observation.is_some() {
                        return Err(format!(
                            "atomic sweep observation coverage mismatch for `{}` {:?}: expected_atomic={} observed={}",
                            record.plan.instruction_name,
                            attempt.isa_base,
                            expected_atomic,
                            attempt.atomic_observation.is_some(),
                        ));
                    }
                }
            }
        }
        for variant in &record.plan.variants {
            let matching = record
                .attempts
                .iter()
                .filter(|attempt| attempt.isa_base == variant.isa_base)
                .collect::<Vec<_>>();
            if matching.len() != expected_seed_count {
                return Err(format!(
                    "instruction `{}` {:?} must report {} seeds, got {}",
                    record.plan.instruction_name,
                    variant.isa_base,
                    expected_seed_count,
                    matching.len()
                ));
            }
            let unique_seeds = matching
                .iter()
                .map(|attempt| attempt.generation_seed)
                .collect::<BTreeSet<_>>();
            if unique_seeds.len() != expected_seed_count {
                return Err(format!(
                    "instruction `{}` {:?} has duplicate generation seeds: {:?}",
                    record.plan.instruction_name, variant.isa_base, unique_seeds
                ));
            }
            let coverage_cycle_required = manifest.mode == AuditMode::ValueSweep
                || (manifest.mode == AuditMode::CsrSweep && !record.plan.csr_operands.is_empty());
            if coverage_cycle_required {
                let cycle_indices = matching
                    .iter()
                    .filter_map(|attempt| attempt.value_coverage_cycle_index)
                    .collect::<BTreeSet<_>>();
                let expected = (0..expected_seed_count as u64).collect::<BTreeSet<_>>();
                if cycle_indices != expected {
                    return Err(format!(
                        "instruction `{}` {:?} sweep must report every coverage cycle exactly once: expected={expected:?} got={cycle_indices:?}",
                        record.plan.instruction_name, variant.isa_base
                    ));
                }
            }
            if manifest.mode == AuditMode::CsrSweep
                && csr_catalog_probe_opcode(&record.plan.instruction_name)
            {
                let observed = matching
                    .iter()
                    .filter_map(|attempt| attempt.csr_observation.as_ref())
                    .map(|csr| {
                        if !csr.pure_read || csr.write_attempted {
                            return Err(format!(
                                "instruction `{}` CSR catalog probe attempted a write to `{}`",
                                record.plan.instruction_name, csr.address
                            ));
                        }
                        csr.address_number.ok_or_else(|| {
                            format!(
                                "instruction `{}` CSR catalog probe omitted the numeric address for `{}`",
                                record.plan.instruction_name, csr.address
                            )
                        })
                    })
                    .collect::<Result<BTreeSet<_>, _>>()?;
                let expected = checked_in_standard_csr_catalog()
                    .csrs
                    .iter()
                    .map(|csr| csr.address)
                    .collect::<BTreeSet<_>>();
                if observed != expected {
                    return Err(format!(
                        "instruction `{}` {:?} CSR sweep did not cover the exact frozen address set: expected={} observed={}",
                        record.plan.instruction_name,
                        variant.isa_base,
                        expected.len(),
                        observed.len()
                    ));
                }
            }
        }
    }
    Ok(())
}

fn atomic_profile_for(
    instruction: &CatalogInstructionAuditPlan,
    isa_base: ISABase,
) -> Result<Option<(AtomicInstructionProfile, String, String, String)>, String> {
    let metadata = lookup_instruction_metadata(&instruction.instruction_name).ok_or_else(|| {
        format!(
            "catalog instruction `{}` has no runtime metadata",
            instruction.instruction_name
        )
    })?;
    let base = match isa_base {
        ISABase::RV32 => InstructionBase::RV32,
        ISABase::RV64 => InstructionBase::RV64,
    };
    let Some(profile) = metadata.atomic_profile(base) else {
        return Ok(None);
    };
    let semantics = metadata.concurrency_semantics().ok_or_else(|| {
        format!(
            "atomic instruction `{}` has no concurrency semantics",
            instruction.instruction_name
        )
    })?;
    let address = semantics.address_operand.clone().ok_or_else(|| {
        format!(
            "atomic `{}` lacks a typed address operand",
            instruction.instruction_name
        )
    })?;
    let data = semantics.data_operand.clone().ok_or_else(|| {
        format!(
            "atomic `{}` lacks a typed data operand",
            instruction.instruction_name
        )
    })?;
    let result = semantics.result_operand.clone().ok_or_else(|| {
        format!(
            "atomic `{}` lacks a typed result operand",
            instruction.instruction_name
        )
    })?;
    Ok(Some((profile, address, data, result)))
}

fn atomic_value_hex(value: AtomicBitValue) -> String {
    let digits = usize::from(value.width_bytes) * 2;
    format!("0x{:0digits$x}", value.as_u128())
}

fn atomic_chunks(value: AtomicBitValue, xlen_bytes: u16) -> Vec<u64> {
    let count = usize::from(value.width_bytes.div_ceil(xlen_bytes));
    (0..count)
        .map(|index| (value.as_u128() >> (index * usize::from(xlen_bytes) * 8)) as u64)
        .collect()
}

fn atomic_register_names(start: u8, span: u8) -> Vec<String> {
    (0..span)
        .map(|offset| format!("x{}", start + offset))
        .collect()
}

fn atomic_unsatisfiable(
    profile: AtomicInstructionProfile,
    transition: AtomicTransitionPlan,
    registers: AtomicRegisterPlan,
    detail: impl Into<String>,
) -> AtomicExecutionTracker {
    AtomicExecutionTracker {
        observation: CatalogAtomicExecutionObservation {
            profile,
            transition,
            registers,
            address_hex: format!("0x{ATOMIC_AUDIT_ADDRESS:016x}"),
            observed_old_value_hex: None,
            observed_final_memory_hex: None,
            result: AtomicExecutionResult::UnsatisfiableConfiguration,
            detail: Some(detail.into()),
        },
        target_result_registers: Vec::new(),
        final_memory_registers: Vec::new(),
        target_result_values: BTreeMap::new(),
    }
}

fn atomic_helper_instruction(
    assembly: &str,
    isa_base: ISABase,
) -> Result<RiscvInstruction, String> {
    let context = match isa_base {
        ISABase::RV32 => IsaDecodeContext::RV32,
        ISABase::RV64 => IsaDecodeContext::RV64,
    };
    RiscvInstruction::decode_asm_with_context(assembly, context)
        .map_err(|error| format!("failed to construct typed atomic helper `{assembly}`: {error}"))
}

fn atomic_load_immediate(
    register: u8,
    value: u64,
    config: &RandomConfig,
) -> Result<RiscvInstruction, String> {
    let rd = IntegerRegister::new(register)
        .map_err(|error| format!("invalid atomic helper register x{register}: {error}"))?;
    Ok(RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
        rd,
        immediate: XLenImmediate::from_unsigned_bits_for(config.isa_profile, value),
        purpose: LoadImmediatePurpose::Generic,
    }))
}

fn atomic_set_target_register(
    target: &mut RiscvInstruction,
    operand: &str,
    register: u8,
) -> Result<(), String> {
    target
        .set_register_operand(
            operand,
            RuntimeRegisterAssignment {
                bank: RegisterBank::Integer,
                number: register,
                numbering: RegisterNumbering::Physical,
            },
        )
        .map_err(|error| format!("failed to assign atomic {operand}=x{register}: {error}"))?;
    Ok(())
}

fn atomic_scratch_registers(
    registers: AtomicRegisterPlan,
    chunks: usize,
) -> Result<Vec<u8>, String> {
    let mut occupied = BTreeSet::new();
    occupied.insert(registers.address);
    for number in registers.data..registers.data.saturating_add(registers.data_span) {
        occupied.insert(number);
    }
    for number in registers.destination
        ..registers
            .destination
            .saturating_add(registers.destination_span)
    {
        occupied.insert(number);
    }
    let scratch = (1..=31)
        .rev()
        .filter(|number| !occupied.contains(number))
        .take(chunks)
        .collect::<Vec<_>>();
    if scratch.len() != chunks {
        return Err(format!(
            "atomic setup needs {chunks} scratch registers outside address/data/destination set {occupied:?}"
        ));
    }
    Ok(scratch)
}

fn atomic_store_mnemonic(width_bytes: u16) -> Option<&'static str> {
    match width_bytes {
        1 => Some("sb"),
        2 => Some("sh"),
        4 => Some("sw"),
        8 => Some("sd"),
        _ => None,
    }
}

fn atomic_load_mnemonic(width_bytes: u16) -> Option<&'static str> {
    match width_bytes {
        1 => Some("lb"),
        2 => Some("lh"),
        4 => Some("lw"),
        8 => Some("ld"),
        _ => None,
    }
}

fn atomic_memory_chunk_widths(access_width_bytes: u16, isa_base: ISABase) -> Vec<(u16, u16)> {
    let xlen_bytes = match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    if access_width_bytes <= xlen_bytes {
        return vec![(access_width_bytes, 0)];
    }
    (0..access_width_bytes)
        .step_by(usize::from(xlen_bytes))
        .map(|offset| (xlen_bytes, offset))
        .collect()
}

/// Attach a typed single-hart AMO/CAS transition setup to the selected target.
/// A relationship that cannot simultaneously preserve its requested source
/// values and the fixed mapped address is recorded as an explicit structured
/// unsatisfiable configuration; it is never rewritten into another alias mode.
fn prepare_atomic_execution(
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    config: &RandomConfig,
    sequence: &mut riscv_instruction_types::InstructionSequence<RiscvInstruction>,
) -> Result<Option<AtomicExecutionTracker>, String> {
    let Some((profile, address_operand, data_operand, result_operand)) =
        atomic_profile_for(instruction, variant.isa_base)?
    else {
        return Ok(None);
    };
    let mut rng = StdRng::seed_from_u64(variant.generation_seed ^ 0x4154_4f4d_4943_5f53u64);
    let transition = plan_atomic_transition(
        profile.operation,
        profile.access_width_bytes,
        &mut rng,
        config,
    )
    .map_err(|error| format!("atomic transition planner: {error}"))?;
    let registers = plan_atomic_registers(
        profile.data_register_span,
        profile.destination_register_span,
        &mut rng,
        config,
    )
    .map_err(|error| format!("atomic register planner: {error}"))?;

    let xlen_bytes = match variant.isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let expected_data = transition.data_register.as_u128();
    let expected_compare = transition.compare_register.map(AtomicBitValue::as_u128);
    let address_value = u128::from(ATOMIC_AUDIT_ADDRESS);

    if registers.data == registers.address && expected_data != address_value {
        let detail = format!(
            "requested {:?} makes data register x{} also the address register, but data={} differs from mapped address 0x{ATOMIC_AUDIT_ADDRESS:x}",
            registers.relationship,
            registers.data,
            atomic_value_hex(transition.data_register),
        );
        return Ok(Some(atomic_unsatisfiable(
            profile, transition, registers, detail,
        )));
    }
    if profile.operation.is_compare_and_swap() {
        if registers.destination == registers.address && expected_compare != Some(address_value) {
            return Ok(Some(atomic_unsatisfiable(
                profile,
                transition,
                registers,
                format!(
                    "requested {:?} makes CAS compare/result x{} also the address register, but compare={:?} differs from mapped address 0x{ATOMIC_AUDIT_ADDRESS:x}",
                    registers.relationship, registers.destination, expected_compare
                ),
            )));
        }
        if registers.destination == registers.data && expected_compare != Some(expected_data) {
            return Ok(Some(atomic_unsatisfiable(
                profile,
                transition,
                registers,
                format!(
                    "requested {:?} makes CAS compare/result and replacement share x{}, but compare={:?} differs from replacement={expected_data:#x}",
                    registers.relationship, registers.destination, expected_compare
                ),
            )));
        }
        if registers.destination == 0 && expected_compare != Some(0) {
            return Ok(Some(atomic_unsatisfiable(
                profile,
                transition,
                registers,
                format!(
                    "requested DestinationIsZero makes CAS compare x0, but compare={:?} is nonzero",
                    expected_compare
                ),
            )));
        }
    }
    if registers.data == 0 && expected_data != 0 {
        let detail = format!(
            "requested DataIsZero requires source x0, but data={} is nonzero",
            atomic_value_hex(transition.data_register)
        );
        return Ok(Some(atomic_unsatisfiable(
            profile, transition, registers, detail,
        )));
    }

    atomic_set_target_register(
        &mut sequence.instruction,
        &address_operand,
        registers.address,
    )?;
    atomic_set_target_register(&mut sequence.instruction, &data_operand, registers.data)?;
    atomic_set_target_register(
        &mut sequence.instruction,
        &result_operand,
        registers.destination,
    )?;

    let chunks = atomic_memory_chunk_widths(profile.access_width_bytes, variant.isa_base);
    let scratch = atomic_scratch_registers(registers, chunks.len())?;
    sequence.pre_instructions.push(atomic_load_immediate(
        registers.address,
        ATOMIC_AUDIT_ADDRESS,
        config,
    )?);

    let initial_chunks = atomic_chunks(transition.initial_memory, xlen_bytes);
    for ((chunk_width, offset), (&scratch_register, value)) in chunks
        .iter()
        .zip(scratch.iter().zip(initial_chunks.into_iter()))
    {
        sequence
            .pre_instructions
            .push(atomic_load_immediate(scratch_register, value, config)?);
        let mnemonic = atomic_store_mnemonic(*chunk_width)
            .ok_or_else(|| format!("no typed atomic store helper for {chunk_width}-byte chunk"))?;
        sequence.pre_instructions.push(atomic_helper_instruction(
            &format!(
                "{mnemonic} x{scratch_register}, {offset}(x{})",
                registers.address
            ),
            variant.isa_base,
        )?);
    }

    for (offset, value) in atomic_chunks(transition.data_register, xlen_bytes)
        .into_iter()
        .enumerate()
    {
        sequence.pre_instructions.push(atomic_load_immediate(
            registers.data + offset as u8,
            value,
            config,
        )?);
    }
    if let Some(compare) = transition.compare_register {
        for (offset, value) in atomic_chunks(compare, xlen_bytes).into_iter().enumerate() {
            sequence.pre_instructions.push(atomic_load_immediate(
                registers.destination + offset as u8,
                value,
                config,
            )?);
        }
    }

    let final_memory_registers = scratch
        .iter()
        .map(|register| format!("x{register}"))
        .collect::<Vec<_>>();
    // AMO/CAS permits the destination to alias the address register.  The
    // target has already committed by the time post-instructions execute, so
    // restore the fixed mapped address only after the trace callback captured
    // the returned old value.
    if registers.destination == registers.address {
        sequence.post_instructions.push(atomic_load_immediate(
            registers.address,
            ATOMIC_AUDIT_ADDRESS,
            config,
        )?);
    }
    for ((chunk_width, offset), &scratch_register) in chunks.iter().zip(&scratch) {
        let mnemonic = atomic_load_mnemonic(*chunk_width)
            .ok_or_else(|| format!("no typed atomic load helper for {chunk_width}-byte chunk"))?;
        sequence.post_instructions.push(atomic_helper_instruction(
            &format!(
                "{mnemonic} x{scratch_register}, {offset}(x{})",
                registers.address
            ),
            variant.isa_base,
        )?);
    }

    Ok(Some(AtomicExecutionTracker {
        observation: CatalogAtomicExecutionObservation {
            profile,
            transition,
            registers,
            address_hex: format!("0x{ATOMIC_AUDIT_ADDRESS:016x}"),
            observed_old_value_hex: None,
            observed_final_memory_hex: None,
            result: AtomicExecutionResult::NotRun,
            detail: None,
        },
        target_result_registers: atomic_register_names(
            registers.destination,
            profile.destination_register_span,
        ),
        final_memory_registers,
        target_result_values: BTreeMap::new(),
    }))
}

fn atomic_join_observed_chunks(
    names: &[String],
    values: &BTreeMap<String, u128>,
    xlen_bytes: u16,
) -> Option<u128> {
    names
        .iter()
        .enumerate()
        .try_fold(0u128, |combined, (index, name)| {
            values.get(name).map(|value| {
                combined
                    | ((*value & ((1u128 << (u32::from(xlen_bytes) * 8)).wrapping_sub(1)))
                        << (index * usize::from(xlen_bytes) * 8))
            })
        })
}

fn complete_atomic_observation(
    tracker: &mut AtomicExecutionTracker,
    stream: &StreamObservation,
    isa_base: ISABase,
    execution_status: CatalogAuditStatus,
) -> bool {
    if tracker.observation.result == AtomicExecutionResult::UnsatisfiableConfiguration {
        return false;
    }
    if execution_status != CatalogAuditStatus::Pass {
        tracker.observation.result = AtomicExecutionResult::NotExecuted;
        tracker.observation.detail = Some(format!(
            "base catalog execution finished as {execution_status:?}; atomic oracle was not evaluated"
        ));
        return false;
    }
    let xlen_bytes = match isa_base {
        ISABase::RV32 => 4,
        ISABase::RV64 => 8,
    };
    let observed_old = if tracker.observation.registers.destination == 0 {
        None
    } else {
        atomic_join_observed_chunks(
            &tracker.target_result_registers,
            &tracker.target_result_values,
            xlen_bytes,
        )
    };
    let observed_final = atomic_join_observed_chunks(
        &tracker.final_memory_registers,
        &stream.register_state,
        xlen_bytes,
    );
    tracker.observation.observed_old_value_hex = observed_old.map(|value| {
        atomic_value_hex(
            AtomicBitValue::new(tracker.observation.profile.access_width_bytes, value)
                .expect("catalog atomic profile uses a supported width"),
        )
    });
    tracker.observation.observed_final_memory_hex = observed_final.map(|value| {
        atomic_value_hex(
            AtomicBitValue::new(tracker.observation.profile.access_width_bytes, value)
                .expect("catalog atomic profile uses a supported width"),
        )
    });
    // Keep provider observations for reports. This single-provider catalog
    // tool must not classify a CPU result against the generator's software
    // prediction; correctness belongs to normalized differential execution.
    tracker.observation.result = AtomicExecutionResult::Observed;
    tracker.observation.detail = Some(
        "provider values recorded; correctness is established by normalized differential execution"
            .to_string(),
    );
    true
}

fn run_variant(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
) -> Result<CatalogAuditAttempt, String> {
    let base_slug = match variant.isa_base {
        ISABase::RV32 => "rv32",
        ISABase::RV64 => "rv64",
    };
    let case_slug = sanitize_component(&instruction.instruction_name);
    let work_dir = args.output.join("work").join(format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id, case_slug, base_slug, sweep_index, variant.generation_seed
    ));
    fs::create_dir_all(&work_dir).map_err(io_error)?;

    let config = audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        args.mode,
        sweep_index,
        !instruction.csr_operands.is_empty(),
    );
    let planned_value_coverage = planned_value_coverage(instruction, &config);
    write_json(work_dir.join("generation_config.json"), &config)?;
    let replay_metadata_path = work_dir.join("replay_metadata.json");

    let generation = generate_exact_target(instruction, variant, &config);
    let (mut sequences, original_typed_opcode) = match generation {
        Ok(generated) => generated,
        Err((status, detail)) => {
            let mut attempt = empty_attempt(instruction, variant, status, detail);
            attempt.value_coverage_cycle_index = coverage_cycle_index(&config);
            attempt.planned_value_coverage = planned_value_coverage.clone();
            let failure_dir = preserve_failure(args, instruction, variant, sweep_index, &work_dir)?;
            attempt.artifact_paths = artifact_paths(&failure_dir);
            write_json(failure_dir.join("attempt.json"), &attempt)?;
            return Ok(attempt);
        }
    };

    // The atomic capsule intentionally edits the same typed sequence that the
    // catalog generator returned.  Do this before deriving trace indices: the
    // target must remain the original typed opcode, while its setup and
    // post-target observation helpers become part of the traceable stream.
    let mut atomic_tracker = if args.mode == AuditMode::AtomicSweep {
        prepare_atomic_execution(instruction, variant, &config, &mut sequences[0])?
    } else {
        None
    };
    let mut csr_observation =
        csr_observation_from_sequence(&sequences[0], variant.isa_base, &config);
    let target_trace_index = sequences[0]
        .pre_instructions
        .iter()
        .filter(|instruction| is_traceable_input_instruction(&instruction.to_string()))
        .count();
    let marker_trace_index = traceable_sequence_len(&sequences[0]);
    let marker = marker_instruction(instruction.trace_id, variant.isa_base)?;
    let marker_asm = marker.to_string();
    sequences.push(riscv_instruction_types::InstructionSequence::new(marker));
    let generated_instruction_sequence = flatten_rendered_sequences(&sequences);
    write_json(work_dir.join("typed_sequences.json"), &sequences)?;

    let target_trace_inst_id = TraceInstId::new(0, target_trace_index);
    let marker_trace_inst_id = TraceInstId::new(0, marker_trace_index);
    write_json(
        &replay_metadata_path,
        &ReplayMetadata {
            instruction: &instruction.instruction_name,
            trace_id: instruction.trace_id,
            sweep_index,
            root_seed: args.seed,
            isa_base: variant.isa_base,
            seed: variant.generation_seed,
            exact_extension_set: &variant.exact_requested_extension_set,
            target_trace_inst_id,
            marker_trace_inst_id,
            expected_exception_policy: instruction.expected_exception_policy,
            control_flow: instruction.control_flow,
        },
    )?;

    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            let mut attempt = CatalogAuditAttempt {
                isa_base: variant.isa_base,
                exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
                generation_seed: variant.generation_seed,
                value_coverage_cycle_index: coverage_cycle_index(&config),
                planned_value_coverage: planned_value_coverage.clone(),
                generated_instruction_sequence,
                original_typed_opcode: Some(original_typed_opcode),
                assembler_validation: StageValidationResult::NotRun,
                spike_capability_validation: StageValidationResult::NotRun,
                spike_execution: StageValidationResult::NotRun,
                target_trace_identity: Some(format_trace_id(target_trace_inst_id)),
                target_pc: None,
                last_committed_pc: None,
                target_exception_result: Vec::new(),
                target_operand_values: Vec::new(),
                atomic_observation: atomic_tracker.map(|tracker| tracker.observation),
                csr_observation: csr_observation.clone(),
                continuation_marker: marker_asm,
                continuation_marker_reached: false,
                final_normal_exit: false,
                final_status: CatalogAuditStatus::DependencyRejected,
                failure_detail: Some(detail),
                artifact_paths: Vec::new(),
            };
            let failure_dir = preserve_failure(args, instruction, variant, sweep_index, &work_dir)?;
            attempt.artifact_paths = artifact_paths(&failure_dir);
            write_json(failure_dir.join("attempt.json"), &attempt)?;
            return Ok(attempt);
        }
    };

    let request = OwnedExecuteRequest {
        run_root: work_dir.join("spike"),
        isa_base: runtime_base(variant.isa_base),
        hart_inputs: vec![(0, sequences)],
        extension_override: Some(extensions.clone()),
        float_mode_override: None,
        alignment_mode: AlignmentMode::AllowUnaligned,
        coverage_mode: CoverageMode::Off,
        testcase_ram_range: None,
    };

    let gnu_dir = work_dir.join("gnu");
    fs::create_dir_all(&gnu_dir).map_err(io_error)?;
    let gnu_asm_path = gnu_dir.join("target.s");
    let gnu_program = request.with_borrowed(|request| {
        let lines = request.per_hart_asm_lines();
        let body = lines
            .first()
            .map(|(_, lines)| lines.join("\n"))
            .unwrap_or_else(|| "nop".to_string());
        format!("    .section .text\n    .globl _start\n_start:\n{body}\n")
    });
    fs::write(&gnu_asm_path, gnu_program).map_err(io_error)?;
    if let Err(error) = build_elf_with_extensions(&gnu_asm_path, &extensions, MINIMAL_LINKER_SCRIPT)
    {
        let detail = error.to_string();
        let status = if dependency_error(&detail) {
            CatalogAuditStatus::DependencyRejected
        } else {
            CatalogAuditStatus::AssemblerUnsupported
        };
        let mut attempt = CatalogAuditAttempt {
            isa_base: variant.isa_base,
            exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
            generation_seed: variant.generation_seed,
            value_coverage_cycle_index: coverage_cycle_index(&config),
            planned_value_coverage: planned_value_coverage.clone(),
            generated_instruction_sequence,
            original_typed_opcode: Some(original_typed_opcode),
            assembler_validation: if status == CatalogAuditStatus::AssemblerUnsupported {
                StageValidationResult::Unsupported
            } else {
                StageValidationResult::Failed
            },
            spike_capability_validation: StageValidationResult::NotRun,
            spike_execution: StageValidationResult::NotRun,
            target_trace_identity: Some(format_trace_id(target_trace_inst_id)),
            target_pc: None,
            last_committed_pc: None,
            target_exception_result: Vec::new(),
            target_operand_values: Vec::new(),
            atomic_observation: atomic_tracker.map(|tracker| tracker.observation),
            csr_observation: csr_observation.clone(),
            continuation_marker: marker_asm,
            continuation_marker_reached: false,
            final_normal_exit: false,
            final_status: status,
            failure_detail: Some(detail),
            artifact_paths: Vec::new(),
        };
        let failure_dir = preserve_failure(args, instruction, variant, sweep_index, &work_dir)?;
        attempt.artifact_paths = artifact_paths(&failure_dir);
        write_json(failure_dir.join("attempt.json"), &attempt)?;
        return Ok(attempt);
    }

    fs::create_dir_all(&request.run_root).map_err(io_error)?;
    write_spike_command(
        request.run_root.join("spike_command.txt"),
        args,
        &extensions,
        request.run_root.join("program.elf"),
    )?;
    let mut executor_config = ExecutorConfig::new(
        request.run_root.clone(),
        request.isa_base,
        "catalog-audit-spike".to_string(),
    );
    executor_config.set_extension_override(extensions);
    executor_config.timeout = Some(Duration::from_secs(args.timeout_secs));
    let executor = SpikeExecutor::new(executor_config);
    let mut observation = StreamObservation::default();
    request.with_borrowed(|borrowed| {
        borrowed.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
            executor.execute_streaming(
                &request.run_root,
                per_hart,
                typed_sequences,
                &mut |event| {
                    observe_event(
                        event,
                        target_trace_inst_id,
                        marker_trace_inst_id,
                        variant.isa_base,
                        &mut observation,
                        &mut atomic_tracker,
                    )
                },
            );
        });
    });

    if observation.completed {
        match spike_success_exit_observed(&request.run_root) {
            Ok(successful_exit) => observation.successful_tohost_exit = successful_exit,
            Err(detail) => observation.failure = Some(detail),
        }
    }

    let (status, failure_detail) = classify_execution(&original_typed_opcode, &observation);
    if let Some(tracker) = atomic_tracker.as_mut() {
        complete_atomic_observation(tracker, &observation, variant.isa_base, status);
    }
    let assembler_validation = StageValidationResult::Pass;
    let spike_capability_validation = if status == CatalogAuditStatus::SpikeUnsupported {
        StageValidationResult::Unsupported
    } else if observation.failure.is_some() {
        StageValidationResult::Failed
    } else {
        StageValidationResult::Pass
    };
    let spike_execution = if status == CatalogAuditStatus::Pass {
        StageValidationResult::Pass
    } else if status == CatalogAuditStatus::SpikeUnsupported {
        StageValidationResult::Unsupported
    } else {
        StageValidationResult::Failed
    };
    populate_csr_readback(&mut csr_observation, &observation, variant.isa_base);
    let mut attempt = CatalogAuditAttempt {
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        value_coverage_cycle_index: coverage_cycle_index(&config),
        planned_value_coverage,
        generated_instruction_sequence,
        original_typed_opcode: Some(original_typed_opcode),
        assembler_validation,
        spike_capability_validation,
        spike_execution,
        target_trace_identity: Some(format_trace_id(target_trace_inst_id)),
        target_pc: observation.target_pc,
        last_committed_pc: observation.last_committed_pc,
        target_exception_result: observation.target_exceptions,
        target_operand_values: observation.target_operand_values,
        atomic_observation: atomic_tracker.map(|tracker| tracker.observation),
        csr_observation,
        continuation_marker: marker_asm,
        continuation_marker_reached: observation.marker_seen,
        final_normal_exit: observation.successful_tohost_exit,
        final_status: status,
        failure_detail,
        artifact_paths: Vec::new(),
    };

    let atomic_semantic_gap = attempt
        .atomic_observation
        .as_ref()
        .is_some_and(|observation| {
            matches!(
                observation.result,
                AtomicExecutionResult::UnsatisfiableConfiguration
                    | AtomicExecutionResult::NotExecuted
            )
        });
    if status == CatalogAuditStatus::Pass && !atomic_semantic_gap {
        fs::remove_dir_all(&work_dir).map_err(io_error)?;
    } else {
        let failure_dir = preserve_failure(args, instruction, variant, sweep_index, &work_dir)?;
        attempt.artifact_paths = artifact_paths(&failure_dir);
        write_json(failure_dir.join("attempt.json"), &attempt)?;
    }
    Ok(attempt)
}

fn generate_exact_target(
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    config: &RandomConfig,
) -> Result<
    (
        Vec<riscv_instruction_types::InstructionSequence<RiscvInstruction>>,
        String,
    ),
    (CatalogAuditStatus, String),
> {
    let mut rng = StdRng::seed_from_u64(variant.generation_seed);
    let filter = |mnemonic: &str| mnemonic.eq_ignore_ascii_case(&instruction.instruction_name);
    let sequences = match variant.isa_base {
        ISABase::RV32 => {
            let extensions = rv32_extensions_from_names(&variant.exact_requested_extension_set)
                .map_err(|error| (CatalogAuditStatus::DependencyRejected, error.to_string()))?;
            // Use the per-base primary (Zilsd for RV32 ld/sd, Zclsd for the
            // compressed pair): the generator buckets instructions by it, so
            // the audit plan must name the same bucket it will generate from.
            let primary = extensions
                .iter()
                .copied()
                .find(|extension| extension.to_string() == variant.primary_extension)
                .ok_or_else(|| {
                    (
                        CatalogAuditStatus::DependencyRejected,
                        format!("primary extension {} is absent", variant.primary_extension),
                    )
                })?;
            let enabled = extensions
                .iter()
                .copied()
                .filter(|extension| *extension != primary)
                .collect::<Vec<_>>();
            let plan = GenerationPlan::new([(primary, 1)])
                .with_enabled_extensions(enabled)
                .with_order(GenerationOrder::Sequential);
            generate_sequences_with_rng_filtered(&mut rng, &plan, config, &filter)
        }
        ISABase::RV64 => {
            let extensions = rv64_extensions_from_names(&variant.exact_requested_extension_set)
                .map_err(|error| (CatalogAuditStatus::DependencyRejected, error.to_string()))?;
            let primary = extensions
                .iter()
                .copied()
                .find(|extension| extension.to_string() == variant.primary_extension)
                .ok_or_else(|| {
                    (
                        CatalogAuditStatus::DependencyRejected,
                        format!("primary extension {} is absent", variant.primary_extension),
                    )
                })?;
            let enabled = extensions
                .iter()
                .copied()
                .filter(|extension| *extension != primary)
                .collect::<Vec<_>>();
            let plan = GenerationPlan::new([(primary, 1)])
                .with_enabled_extensions(enabled)
                .with_order(GenerationOrder::Sequential);
            generate_sequences_with_rng_filtered(&mut rng, &plan, config, &filter)
        }
    }
    .map_err(|error| {
        let detail = error.to_string();
        (classify_generation_failure(&detail), detail)
    })?;

    let Some(sequence) = sequences.first() else {
        return Err((
            CatalogAuditStatus::GenerationFailed,
            "generator returned success with no sequence".to_string(),
        ));
    };
    let original_typed_opcode = sequence
        .instruction
        .sequence_catalog_instruction_name()
        .ok_or_else(|| {
            (
                CatalogAuditStatus::GenerationFailed,
                "generated catalog instruction is missing typed opcode metadata".to_string(),
            )
        })?
        .to_string();
    if !original_typed_opcode.eq_ignore_ascii_case(&instruction.instruction_name) {
        return Err((
            CatalogAuditStatus::GenerationFailed,
            format!(
                "exact target filter requested `{}`, generator returned typed opcode `{original_typed_opcode}`",
                instruction.instruction_name
            ),
        ));
    }
    Ok((sequences, original_typed_opcode))
}

fn audit_random_config(
    isa_base: ISABase,
    extensions: &[String],
    mode: AuditMode,
    sweep_index: usize,
    has_csr_operand: bool,
) -> RandomConfig {
    let deterministic_coverage =
        mode == AuditMode::ValueSweep || (mode == AuditMode::CsrSweep && has_csr_operand);
    let e_base = extensions.iter().any(|extension| extension == "E");
    let has_vector_64 = extensions
        .iter()
        .any(|extension| matches!(extension.as_str(), "V" | "Zve64x" | "Zve64f" | "Zve64d"));
    let has_vector_16_float = extensions
        .iter()
        .any(|extension| extension.starts_with("Zvfh") || extension.starts_with("Zvfbf"));
    let (integer_min, integer_max, record_only_segments) = if e_base {
        // RV32E has only x0..x15.  x7 is reserved exclusively for a raw CSR
        // value that may differ across conforming CPUs; x8..x15 are the
        // ordinary operand/helper space. Explicit x0 constant-source roles do
        // not require x0 in that random writable range.
        (8, 15, RegisterSegments::single(7, 7))
    } else {
        // Keep all integer roles visibly disjoint: x7 is record-only and
        // x8..x31 is the ordinary operand/helper domain. Atomic x0, CSR pure
        // reads, discard links, and return-address links are explicit named
        // architectural roles rather than random value-carrying registers.
        (8, 31, RegisterSegments::single(7, 7))
    };
    let mut config = RandomConfig {
        isa_profile: IsaProfile::new(
            match isa_base {
                ISABase::RV32 => XLen::X32,
                ISABase::RV64 => XLen::X64,
            },
            audit_flen(extensions),
        ),
        edge_case_probability: if deterministic_coverage { 1.0 } else { 0.5 },
        memory_access_config: MemoryAccessConfig {
            memory_base_address_range: (0x8000_2000, 0x8000_3fff),
            memory_offset_immediate_range: (-256, 256),
            memory_base_register_number_ranges: RegisterSegments::single(8, 15),
            address_patterns: vec![
                MemoryAddressPattern::AlignedInterior,
                MemoryAddressPattern::AlignedLowest,
                MemoryAddressPattern::AlignedHighest,
                MemoryAddressPattern::CacheLineEdge,
                MemoryAddressPattern::PageEdge,
            ],
            cache_block_size_bytes: Some(64),
        },
        register_operand_config: RegisterOperandConfig {
            integer_register_number_ranges: RegisterSegments::single(integer_min, integer_max),
            record_only_integer_register_number_ranges: record_only_segments,
            floating_point_register_number_ranges: RegisterSegments::single(0, 31),
            vector_register_number_ranges: RegisterSegments::single(0, 31),
        },
        ..RandomConfig::default()
    };
    config.scalar_integer_execution_config = ScalarIntegerExecutionConfig::comprehensive_directed();
    config.generation_coverage_config = GenerationCoverageConfig {
        selection_mode: if deterministic_coverage {
            GenerationSelectionMode::CoverageCycle
        } else {
            GenerationSelectionMode::Random
        },
        cycle_index: sweep_index as u64,
    };
    config.csr_selection_config = CsrSelectionConfig {
        catalog_read_probes_enabled: mode == AuditMode::CsrSweep && has_csr_operand,
        machine_csr_operands_enabled: true,
        pmp_csr_operands_enabled: false,
        supervisor_csr_operands_enabled: false,
        indirect_csr_operands_enabled: extensions.iter().any(|extension| extension == "Sscsrind"),
        hypervisor_csr_operands_enabled: false,
        virtual_supervisor_csr_operands_enabled: false,
        rnmi_csr_operands_enabled: extensions.iter().any(|extension| extension == "Smrnmi"),
        floating_csr_operands_enabled: extensions.iter().any(|extension| extension == "F"),
        vector_csr_operands_enabled: extensions
            .iter()
            .any(|extension| extension == "V" || extension.starts_with("Zv")),
        debug_csr_operands_enabled: false,
        table_jump_csr_operands_enabled: extensions.iter().any(|extension| extension == "Zcmt"),
        // The audit tool sweeps the whole CSR catalog regardless of which core
        // declares which extension, so leave the defined-by-extension gate
        // empty (no gate). The `extensions` list above already controls the
        // privilege/domain booleans.
        enabled_defining_extensions: Vec::new(),
        unsupported_csr_names: Vec::new(),
    };
    config.csr_execution_config.machine_mode_access = true;
    // The catalog harness initializes mstatus with MIE clear and writes zero
    // to mie before the generated target stream begins.
    config
        .csr_execution_config
        .machine_interrupts_initially_disabled = true;
    config.csr_execution_config.debug_mode_access = true;
    config.csr_execution_config.floating_state_enabled = true;
    config.csr_execution_config.vector_state_enabled = true;
    config.csr_execution_config.linearize_writes = true;
    config.csr_execution_config.pmp_entries_unlocked = false;
    // `misa`, trap-vector/epc, delegation, translation-root, and JVT writes
    // need their own valid-handler/address-space capsule.  The catalog exit
    // run keeps them out of the generic random CSR domain rather than relying
    // on a later restore to recover from an arbitrary temporary value.
    config.csr_execution_config.execution_control_writes = false;
    config.csr_execution_config.access_scenarios = CsrAccessScenario::ALL.to_vec();
    config.csr_execution_config.write_value_patterns = CsrValuePattern::SAFE.to_vec();
    config.csr_execution_config.intentional_warl_coercion = false;
    config.csr_execution_config.capture_write_readback = true;
    config.csr_execution_config.seed_comparable_pure_reads = has_csr_operand;
    config.table_jump_config.jvt_writable = true;
    config.privileged_return_config.machine_mode_csr_access = true;
    config
        .privileged_return_config
        .software_constructed_rnmi_context = true;
    config.privileged_return_config.external_debug_mode = true;
    config.wait_config.supervisor_tw_trap = true;
    config.wait_config.supervisor_pmp_entry0_unlocked = true;
    config.lr_sc_execution_config.store_conditional_scenarios = vec![
        StoreConditionalScenario::ConstrainedLoopEventuallySucceeds,
        StoreConditionalScenario::ForcedFailureByInterveningSc,
    ];
    config.lr_sc_execution_config.eventuality_region = true;
    config
        .lr_sc_execution_config
        .reservation_set_has_no_external_writers = true;
    config
        .lr_sc_execution_config
        .trap_handlers_preserve_forced_failure = true;
    config.lr_sc_execution_config.constrained_loop_retry_budget = Some(64);
    config.floating_point_execution_config.fflags_initial_values = vec![0, 1, 31];
    config
        .floating_point_execution_config
        .dynamic_rounding_modes = vec![0, 1, 2, 3, 4];
    config.floating_point_execution_config.source_value_patterns = vec![
        ScalarFloatingPointValuePattern::PositiveZero,
        ScalarFloatingPointValuePattern::NegativeZero,
        ScalarFloatingPointValuePattern::PositiveOne,
        ScalarFloatingPointValuePattern::NegativeOne,
        ScalarFloatingPointValuePattern::PositiveInfinity,
        ScalarFloatingPointValuePattern::NegativeInfinity,
        ScalarFloatingPointValuePattern::MinSubnormal,
        ScalarFloatingPointValuePattern::NegativeMinSubnormal,
        ScalarFloatingPointValuePattern::MaxSubnormal,
        ScalarFloatingPointValuePattern::NegativeMaxSubnormal,
        ScalarFloatingPointValuePattern::MinNormal,
        ScalarFloatingPointValuePattern::NegativeMinNormal,
        ScalarFloatingPointValuePattern::MaxFinite,
        ScalarFloatingPointValuePattern::NegativeMaxFinite,
        ScalarFloatingPointValuePattern::PositiveHalf,
        ScalarFloatingPointValuePattern::NegativeHalf,
        ScalarFloatingPointValuePattern::PositiveTwo,
        ScalarFloatingPointValuePattern::NegativeTwo,
        ScalarFloatingPointValuePattern::PositiveOneBelow,
        ScalarFloatingPointValuePattern::PositiveOneAbove,
        ScalarFloatingPointValuePattern::NegativeOneTowardZero,
        ScalarFloatingPointValuePattern::NegativeOneAwayFromZero,
        ScalarFloatingPointValuePattern::QuietNan,
        ScalarFloatingPointValuePattern::SignalingNan,
        ScalarFloatingPointValuePattern::RandomBits,
    ];
    config
        .floating_point_execution_config
        .source_nan_payload_patterns = vec![
        ScalarFloatingPointNanPayloadPattern::Minimum,
        ScalarFloatingPointNanPayloadPattern::Maximum,
        ScalarFloatingPointNanPayloadPattern::Alternating,
        ScalarFloatingPointNanPayloadPattern::Random,
    ];
    config.floating_point_execution_config.source_nan_signs = vec![
        ScalarFloatingPointNanSign::Positive,
        ScalarFloatingPointNanSign::Negative,
    ];
    config
        .floating_point_execution_config
        .source_boxing_patterns = vec![
        ScalarFloatingPointBoxingPattern::Valid,
        ScalarFloatingPointBoxingPattern::InvalidUpperZero,
        ScalarFloatingPointBoxingPattern::InvalidUpperAlternating,
        ScalarFloatingPointBoxingPattern::InvalidUpperRandom,
    ];
    config
        .floating_point_execution_config
        .source_scratch_memory_address_range = Some((0x8000_5000, 0x8000_503f));
    let mut vector_sew_bits = vec![8, 16, 32];
    if has_vector_64 {
        vector_sew_bits.push(64);
    }
    let mut floating_sew_bits = vec![32];
    if has_vector_64 {
        floating_sew_bits.push(64);
    }
    if has_vector_16_float {
        floating_sew_bits.insert(0, 16);
    }
    config.vector_execution_config = VectorExecutionConfig {
        state_enabled: true,
        vlen_bits: 128,
        elen_bits: if has_vector_64 { 64 } else { 32 },
        sew_bits: vector_sew_bits,
        floating_sew_bits,
        lmul_values: vec![
            VectorLmul::Mf8,
            VectorLmul::Mf4,
            VectorLmul::Mf2,
            VectorLmul::M1,
            VectorLmul::M2,
            VectorLmul::M4,
            VectorLmul::M8,
        ],
        active_element_count_range: (1, 8),
        // The universal baseline uses vstart=0.  Nonzero restart positions remain explicit
        // metadata-derived boundary candidates and are exercised by the vector family sweep.
        vstart_strategies: vec![VectorStartStrategy::Zero],
        vxrm_values: vec![0, 1, 2, 3],
        vxsat_values: vec![false, true],
        append_vxsat_readback: true,
        index_patterns: vec![
            VectorIndexPattern::SingleElementZero,
            VectorIndexPattern::ElementStride,
            VectorIndexPattern::ReverseElementStride,
        ],
        stride_patterns: vec![
            VectorStridePattern::SingleElementZero,
            VectorStridePattern::PositiveElementStride,
            VectorStridePattern::NegativeElementStride,
        ],
        tail_agnostic_probability: 0.5,
        mask_agnostic_probability: 0.5,
        masked_operation_probability: 0.5,
        mask_patterns: vec![
            VectorMaskPattern::AllActive,
            VectorMaskPattern::AllInactive,
            VectorMaskPattern::SparseAlternating,
            VectorMaskPattern::DenseAlternating,
        ],
        register_group_relationships: vec![
            VectorRegisterGroupRelationship::Disjoint,
            VectorRegisterGroupRelationship::SourcesAlias,
            VectorRegisterGroupRelationship::SourcesOverlap,
            VectorRegisterGroupRelationship::AllOperandsAlias,
            VectorRegisterGroupRelationship::DestinationAliasesSource,
            VectorRegisterGroupRelationship::DestinationOverlapsLowSource,
            VectorRegisterGroupRelationship::DestinationOverlapsHighSource,
            VectorRegisterGroupRelationship::DestinationIsV0,
        ],
        operand_value_patterns: vec![
            VectorOperandValuePattern::Zero,
            VectorOperandValuePattern::One,
            VectorOperandValuePattern::AllOnes,
            VectorOperandValuePattern::SignedMinimum,
            VectorOperandValuePattern::SignedMaximum,
            VectorOperandValuePattern::AlternatingBitsLow,
            VectorOperandValuePattern::AlternatingBitsHigh,
            VectorOperandValuePattern::LaneIndex,
            VectorOperandValuePattern::ReverseLaneIndex,
            VectorOperandValuePattern::WalkingOne,
            VectorOperandValuePattern::WalkingZero,
            VectorOperandValuePattern::SmallSignedCycle,
            VectorOperandValuePattern::ByteLaneSentinel,
            VectorOperandValuePattern::CarryPropagation,
            VectorOperandValuePattern::RoundingTie,
            VectorOperandValuePattern::RoundingTieMinusOne,
            VectorOperandValuePattern::RoundingTiePlusOne,
            VectorOperandValuePattern::RandomBits,
        ],
        operand_scratch_memory_address_range: Some((0x8000_6000, 0x8000_601f)),
    };
    if mode == AuditMode::ValueSweep {
        let mut scalar_patterns = ScalarIntegerValuePattern::ALL.to_vec();
        if isa_base == ISABase::RV32 {
            scalar_patterns.retain(|pattern| {
                *pattern != ScalarIntegerValuePattern::Rv64LowWordWithHighWordNoise
            });
        }
        config
            .scalar_integer_execution_config
            .generic_value_patterns = vec![scalar_patterns[sweep_index % scalar_patterns.len()]];

        let floating_patterns = config
            .floating_point_execution_config
            .source_value_patterns
            .clone();
        config.floating_point_execution_config.source_value_patterns =
            vec![floating_patterns[sweep_index % floating_patterns.len()]];
        let vector_patterns = config
            .vector_execution_config
            .operand_value_patterns
            .clone();
        config.vector_execution_config.operand_value_patterns =
            vec![vector_patterns[sweep_index % vector_patterns.len()]];
        let mask_patterns = config.vector_execution_config.mask_patterns.clone();
        config.vector_execution_config.mask_patterns =
            vec![mask_patterns[sweep_index % mask_patterns.len()]];
        let address_patterns = config.memory_access_config.address_patterns.clone();
        config.memory_access_config.address_patterns =
            vec![address_patterns[sweep_index % address_patterns.len()]];
    }
    config
}

fn audit_flen(extensions: &[String]) -> Option<FLen> {
    if extensions.iter().any(|extension| extension == "Q") {
        Some(FLen::F128)
    } else if extensions.iter().any(|extension| extension == "D") {
        Some(FLen::F64)
    } else if extensions.iter().any(|extension| {
        matches!(
            extension.as_str(),
            "F" | "Zfh" | "Zfhmin" | "Zfbfmin" | "Zvfh" | "Zvfhmin"
        ) || extension.starts_with("Zvfbf")
    }) {
        Some(FLen::F32)
    } else {
        None
    }
}

fn planned_value_coverage(
    instruction: &CatalogInstructionAuditPlan,
    config: &RandomConfig,
) -> Vec<String> {
    let mut planned = Vec::new();
    planned.push(format!(
        "selection_mode={:?}",
        config.generation_coverage_config.selection_mode
    ));
    planned.push(format!(
        "generic_integer_patterns={:?}",
        config
            .scalar_integer_execution_config
            .generic_value_patterns
    ));
    if !instruction.floating_register_operands.is_empty() {
        planned.push(format!(
            "floating_patterns={:?}",
            config.floating_point_execution_config.source_value_patterns
        ));
        planned.push(format!(
            "floating_nan_payloads={:?}",
            config
                .floating_point_execution_config
                .source_nan_payload_patterns
        ));
        planned.push(format!(
            "floating_nan_signs={:?}",
            config.floating_point_execution_config.source_nan_signs
        ));
        planned.push(format!(
            "floating_boxing_patterns={:?}",
            config
                .floating_point_execution_config
                .source_boxing_patterns
        ));
    }
    if !instruction.vector_register_operands.is_empty() {
        planned.push(format!(
            "vector_operand_patterns={:?}",
            config.vector_execution_config.operand_value_patterns
        ));
        planned.push(format!(
            "vector_mask_patterns={:?}",
            config.vector_execution_config.mask_patterns
        ));
        planned.push(format!(
            "vector_register_relationships={:?}",
            config.vector_execution_config.register_group_relationships
        ));
    }
    if instruction.memory.is_some() {
        planned.push(format!(
            "memory_address_patterns={:?}",
            config.memory_access_config.address_patterns
        ));
    }
    if !instruction.csr_operands.is_empty() {
        planned.push(format!(
            "csr_access_scenarios={:?}",
            config.csr_execution_config.access_scenarios
        ));
        planned.push(format!(
            "csr_write_value_patterns={:?}",
            config.csr_execution_config.write_value_patterns
        ));
        planned.push(format!(
            "csr_capture_write_readback={}",
            config.csr_execution_config.capture_write_readback
        ));
        planned.push(format!(
            "csr_catalog_read_probes_enabled={}",
            config.csr_selection_config.catalog_read_probes_enabled
        ));
        if config.csr_selection_config.catalog_read_probes_enabled {
            planned.push(format!(
                "csr_catalog_source_commit={}",
                checked_in_standard_csr_catalog().source.commit
            ));
        }
    }
    planned
}

fn coverage_cycle_index(config: &RandomConfig) -> Option<u64> {
    (config.generation_coverage_config.selection_mode == GenerationSelectionMode::CoverageCycle)
        .then_some(config.generation_coverage_config.cycle_index)
}

fn marker_instruction(trace_id: u64, isa_base: ISABase) -> Result<RiscvInstruction, String> {
    if trace_id > 2_047 {
        return Err(format!(
            "trace id {trace_id} does not fit the continuation marker immediate"
        ));
    }
    let context = match isa_base {
        ISABase::RV32 => IsaDecodeContext::RV32,
        ISABase::RV64 => IsaDecodeContext::RV64,
    };
    RiscvInstruction::decode_asm_with_context(&format!("addi x15, x0, {trace_id}"), context)
        .map_err(|error| format!("build continuation marker for trace {trace_id}: {error}"))
}

fn exact_runtime_extensions(variant: &CatalogVariantAuditPlan) -> Result<IsaExtensions, String> {
    runtime_extensions_from_names(variant.isa_base, &variant.exact_requested_extension_set)
}

fn runtime_extensions_from_names(
    isa_base: ISABase,
    extension_names: &[String],
) -> Result<IsaExtensions, String> {
    match isa_base {
        ISABase::RV32 => rv32_extensions_from_names(extension_names)
            .map(IsaExtensions::rv32)
            .map_err(|error| error.to_string()),
        ISABase::RV64 => rv64_extensions_from_names(extension_names)
            .map(IsaExtensions::rv64)
            .map_err(|error| error.to_string()),
    }
}

fn runtime_base(base: ISABase) -> RuntimeIsaBase {
    match base {
        ISABase::RV32 => RuntimeIsaBase::Rv32,
        ISABase::RV64 => RuntimeIsaBase::Rv64,
    }
}

fn traceable_sequence_len(
    sequence: &riscv_instruction_types::InstructionSequence<RiscvInstruction>,
) -> usize {
    sequence
        .pre_instructions
        .iter()
        .chain(std::iter::once(&sequence.instruction))
        .chain(sequence.post_instructions.iter())
        .filter(|instruction| is_traceable_input_instruction(&instruction.to_string()))
        .count()
}

fn flatten_rendered_sequences(
    sequences: &[riscv_instruction_types::InstructionSequence<RiscvInstruction>],
) -> Vec<String> {
    sequences
        .iter()
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .map(ToString::to_string)
        .collect()
}

fn observe_event(
    event: InstructionEvent,
    target: TraceInstId,
    marker: TraceInstId,
    isa_base: ISABase,
    observation: &mut StreamObservation,
    atomic_tracker: &mut Option<AtomicExecutionTracker>,
) -> bool {
    match event {
        InstructionEvent::Instruction {
            hart_id: _,
            instruction,
        } => {
            observation.last_committed_pc = Some(instruction.pc);
            if instruction.trace_inst_id == Some(target) {
                observation.target_seen = true;
                observation.target_operand_values = target_operand_values(
                    &instruction.instruction,
                    &observation.register_state,
                    isa_base,
                );
                observation.target_opcode = instruction
                    .instruction
                    .sequence_catalog_instruction_name()
                    .map(str::to_string);
                observation.target_pc = Some(instruction.pc);
                observation.target_exceptions = instruction
                    .exceptions
                    .iter()
                    .map(ToString::to_string)
                    .collect();
                // Capture the target's commit writes before updating the
                // global reconstructed register file.  In particular, an
                // AMO/CAS may legally use `rd` as one of its inputs; its
                // pre-commit input is in `target_operand_values`, while this
                // is the architecturally returned old value.
                if let Some(tracker) = atomic_tracker.as_mut() {
                    for write in &instruction.register_writes {
                        if let Some(register) = canonicalize_register_name(&write.name)
                            && tracker.target_result_registers.contains(&register)
                        {
                            tracker.target_result_values.insert(register, write.value);
                        }
                    }
                }
            }
            if instruction.trace_inst_id == Some(marker) {
                observation.marker_seen = true;
            }
            for write in &instruction.register_writes {
                if let Some(register) = canonicalize_register_name(&write.name) {
                    observation.register_state.insert(register, write.value);
                }
            }
            true
        }
        InstructionEvent::Progress { .. } => true,
        InstructionEvent::Completed { .. } => {
            observation.completed = true;
            false
        }
        InstructionEvent::Failed { error } => {
            observation.failure = Some(error.to_string());
            false
        }
    }
}

fn target_operand_values(
    instruction: &RiscvInstruction,
    register_state: &BTreeMap<String, u128>,
    isa_base: ISABase,
) -> Vec<CatalogObservedOperandValue> {
    let mut observed = Vec::new();
    let mut seen = BTreeSet::new();
    for operand in instruction.register_operands() {
        if !seen.insert(operand.name) {
            continue;
        }
        let register = match operand.register.bank {
            RegisterBank::Integer => format!("x{}", operand.register.physical_number),
            RegisterBank::FloatingPoint => format!("f{}", operand.register.physical_number),
            RegisterBank::Vector => format!("v{}", operand.register.physical_number),
        };
        let value = if register == "x0" {
            Some(0)
        } else {
            register_state.get(&register).copied()
        };
        let register_bank = format!("{:?}", operand.register.bank);
        let value_classes = value.map_or_else(Vec::new, |value| {
            classify_observed_value(value, operand.register.bank, isa_base)
        });
        observed.push(CatalogObservedOperandValue {
            operand_name: operand.name.to_string(),
            register,
            register_bank,
            raw_value_hex: value.map(|value| format!("0x{value:x}")),
            value_classes,
        });
    }
    observed
}

fn classify_observed_value(value: u128, bank: RegisterBank, isa_base: ISABase) -> Vec<String> {
    if bank != RegisterBank::Integer {
        return vec![
            match bank {
                RegisterBank::FloatingPoint => "FLOAT_RAW_BITS",
                RegisterBank::Vector => "VECTOR_TRACE_VALUE",
                RegisterBank::Integer => unreachable!(),
            }
            .to_string(),
        ];
    }
    let bits = match isa_base {
        ISABase::RV32 => 32,
        ISABase::RV64 => 64,
    };
    classify_scalar_integer_value(value as u64, bits)
        .into_iter()
        .map(|pattern| pattern.as_str().to_string())
        .collect()
}

/// Classify the development-time execution contract.  This runner deliberately
/// records every target exception but does not judge whether the exception was
/// architecturally expected: the only execution success condition is that the
/// original typed target was reached and the program resumed through its
/// continuation marker to the normal `tohost` exit.  An exception that does
/// not resume still fails naturally because the marker/exit is absent.
fn classify_execution(
    original_typed_opcode: &str,
    observation: &StreamObservation,
) -> (CatalogAuditStatus, Option<String>) {
    if let Some(failure) = observation.failure.as_ref() {
        let lowercase = failure.to_ascii_lowercase();
        let status = if lowercase.contains("timed out")
            || lowercase.contains("instruction limit")
            || lowercase.contains("--instructions")
        {
            CatalogAuditStatus::TimeoutOrHang
        } else if lowercase.contains("unknown extension")
            || lowercase.contains("unsupported extension")
            || lowercase.contains("bad --isa")
            || lowercase.contains("cannot parse isa")
        {
            CatalogAuditStatus::SpikeUnsupported
        } else if lowercase.contains("trace mapping")
            || lowercase.contains("trace instruction")
            || lowercase.contains("pc mapping")
        {
            CatalogAuditStatus::TraceMappingFailed
        } else {
            CatalogAuditStatus::NormalExitFailed
        };
        return (status, Some(failure.clone()));
    }
    if !observation.target_seen {
        return (
            CatalogAuditStatus::TraceMappingFailed,
            Some("Spike completed without a typed target trace row".to_string()),
        );
    }
    if observation.target_opcode.as_deref() != Some(original_typed_opcode) {
        return (
            CatalogAuditStatus::TraceMappingFailed,
            Some(format!(
                "typed source opcode changed: requested `{original_typed_opcode}`, observed `{:?}`",
                observation.target_opcode
            )),
        );
    }
    if !observation.marker_seen {
        return (
            CatalogAuditStatus::MarkerNotReached,
            Some("unique continuation marker did not execute".to_string()),
        );
    }
    if !observation.completed {
        return (
            CatalogAuditStatus::NormalExitFailed,
            Some("Spike did not emit normal completion".to_string()),
        );
    }
    if !observation.successful_tohost_exit {
        return (
            CatalogAuditStatus::TimeoutOrHang,
            Some(
                "Spike stopped without committing the harness success write to tohost; the instruction limit was reached before normal exit"
                    .to_string(),
            ),
        );
    }
    (CatalogAuditStatus::Pass, None)
}

fn spike_success_exit_observed(run_root: &Path) -> Result<bool, String> {
    let disassembly = fs::read_to_string(run_root.join("program.dump")).map_err(io_error)?;
    let tohost = disassembly_label_address(&disassembly, "tohost")?;
    let spike_log = fs::read_to_string(run_root.join("spike_stderr.log")).map_err(io_error)?;
    Ok(spike_log_has_successful_tohost_store(&spike_log, tohost))
}

fn disassembly_label_address(disassembly: &str, label: &str) -> Result<u64, String> {
    let exact_definition = format!("<{label}>:");
    let exact_reference = format!("<{label}>");
    for line in disassembly.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        // Only accept the symbol-definition form emitted by objdump.  A
        // branch/jump instruction also contains `<label>` in its target
        // operand, but the token immediately before it is the instruction
        // operand (for example `x22,x0,8000010c`), not the label address.
        let Some(label_index) = fields.iter().position(|field| *field == exact_definition) else {
            continue;
        };
        // GNU objdump places the address in the first field of a symbol
        // definition (`000000008000010c <label>:`).  Keep the search
        // bounded to fields before the label so this also handles an
        // optional leading address decoration without ever selecting an
        // instruction operand.
        for candidate in fields[..label_index].iter().rev() {
            let address = candidate.trim_end_matches(':');
            if let Ok(value) = u64::from_str_radix(address, 16) {
                return Ok(value);
            }
        }
        return Err(format!(
            "Spike disassembly label `{label}` has no hexadecimal address"
        ));
    }

    // Some objdump formats do not emit a standalone symbol-definition line
    // for a data symbol and only expose it in an instruction's `# address
    // <symbol>` comment.  This is a definition of the referenced address,
    // unlike a branch operand, which has no `#` comment.  Parse only the
    // hexadecimal field between `#` and the symbol token.
    for line in disassembly.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let Some(label_index) = fields.iter().position(|field| *field == exact_reference) else {
            continue;
        };
        let Some(comment_index) = fields[..label_index].iter().position(|field| *field == "#")
        else {
            continue;
        };
        for candidate in fields[comment_index + 1..label_index].iter().rev() {
            let address = candidate.trim_end_matches(':');
            if let Ok(value) = u64::from_str_radix(address, 16) {
                return Ok(value);
            }
        }
    }
    Err(format!(
        "Spike disassembly is missing required label `{label}`"
    ))
}

fn spike_log_has_successful_tohost_store(spike_log: &str, tohost: u64) -> bool {
    spike_log.lines().any(|line| {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        fields.windows(3).any(|window| {
            window[0] == "mem"
                && parse_spike_hex(window[1]) == Some(tohost)
                && parse_spike_hex(window[2]) == Some(1)
        })
    })
}

fn spike_log_has_illegal_instruction(spike_log: &str) -> bool {
    let log = spike_log.to_ascii_lowercase();
    log.contains("illegal instruction")
        || log.contains("illegal_instruction")
        || log.contains("trap_illegal_instruction")
}

fn parse_spike_hex(value: &str) -> Option<u64> {
    u64::from_str_radix(value.strip_prefix("0x")?, 16).ok()
}

fn classify_generation_failure(detail: &str) -> CatalogAuditStatus {
    let lowercase = detail.to_ascii_lowercase();
    if dependency_error(detail) {
        CatalogAuditStatus::DependencyRejected
    } else if lowercase.contains("no instruction candidate")
        || lowercase.contains("defines no directly owned instructions")
        || lowercase.contains("not supported by sequence generation")
        || lowercase.contains("missing sequence")
        || lowercase.contains("no execution strategy")
    {
        CatalogAuditStatus::MissingStrategy
    } else {
        CatalogAuditStatus::GenerationFailed
    }
}

fn dependency_error(detail: &str) -> bool {
    let lowercase = detail.to_ascii_lowercase();
    lowercase.contains("invalid rv32 extension selection")
        || lowercase.contains("invalid rv64 extension selection")
        || lowercase.contains("unsatisfied extension")
        || lowercase.contains("extensions conflict")
        || lowercase.contains("missing base isa")
}

fn aggregate_status(attempts: &[CatalogAuditAttempt]) -> CatalogAuditStatus {
    if attempts
        .iter()
        .all(|attempt| attempt.final_status == CatalogAuditStatus::Pass)
    {
        return CatalogAuditStatus::Pass;
    }
    for status in [
        CatalogAuditStatus::DependencyRejected,
        CatalogAuditStatus::MissingStrategy,
        CatalogAuditStatus::GenerationFailed,
        CatalogAuditStatus::AssemblerUnsupported,
        CatalogAuditStatus::SpikeUnsupported,
        CatalogAuditStatus::TimeoutOrHang,
        CatalogAuditStatus::TraceMappingFailed,
        CatalogAuditStatus::UnexpectedException,
        CatalogAuditStatus::ExpectedExceptionNotRaised,
        CatalogAuditStatus::MarkerNotReached,
        CatalogAuditStatus::NormalExitFailed,
    ] {
        if attempts
            .iter()
            .any(|attempt| attempt.final_status == status)
        {
            return status;
        }
    }
    CatalogAuditStatus::NormalExitFailed
}

fn empty_attempt(
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    status: CatalogAuditStatus,
    detail: String,
) -> CatalogAuditAttempt {
    CatalogAuditAttempt {
        isa_base: variant.isa_base,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        generation_seed: variant.generation_seed,
        value_coverage_cycle_index: None,
        planned_value_coverage: Vec::new(),
        generated_instruction_sequence: Vec::new(),
        original_typed_opcode: None,
        assembler_validation: StageValidationResult::NotRun,
        spike_capability_validation: StageValidationResult::NotRun,
        spike_execution: StageValidationResult::NotRun,
        target_trace_identity: None,
        target_pc: None,
        last_committed_pc: None,
        target_exception_result: Vec::new(),
        target_operand_values: Vec::new(),
        atomic_observation: None,
        csr_observation: None,
        continuation_marker: format!("addi x15, x0, {}", instruction.trace_id),
        continuation_marker_reached: false,
        final_normal_exit: false,
        final_status: status,
        failure_detail: Some(detail),
        artifact_paths: Vec::new(),
    }
}

fn preserve_failure(
    args: &Args,
    instruction: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
    work_dir: &Path,
) -> Result<PathBuf, String> {
    let base_slug = match variant.isa_base {
        ISABase::RV32 => "rv32",
        ISABase::RV64 => "rv64",
    };
    let failure_dir = args.output.join("failures").join(format!(
        "{:04}_{}_{}_seed_{:04}_{:016x}",
        instruction.trace_id,
        sanitize_component(&instruction.instruction_name),
        base_slug,
        sweep_index,
        variant.generation_seed
    ));
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    Ok(failure_dir)
}

fn artifact_paths(directory: &Path) -> Vec<String> {
    let mut paths = Vec::new();
    collect_artifact_paths(directory, &mut paths);
    paths.sort();
    paths
}

fn collect_artifact_paths(directory: &Path, paths: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_artifact_paths(&path, paths);
        } else {
            paths.push(path.display().to_string());
        }
    }
}

fn write_spike_command(
    path: PathBuf,
    args: &Args,
    extensions: &IsaExtensions,
    elf: PathBuf,
) -> Result<(), String> {
    let march = march_from_extensions(extensions).map_err(|error| error.to_string())?;
    let extension_names = match extensions {
        IsaExtensions::Rv32(values) => values.iter().map(ToString::to_string).collect(),
        IsaExtensions::Rv64(values) => values.iter().map(ToString::to_string).collect(),
    };
    let priv_mode = spike_priv_mode(&extension_names);
    let elf_name = elf
        .file_name()
        .ok_or_else(|| format!("Spike ELF path has no file name: {}", elf.display()))?;
    let command = format!(
        "# Run from this artifact directory.\n{} -p1 --isa={} --priv={} --log-commits -l --instructions=50000 ./{}\n",
        args.spike.display(),
        march.to_uppercase(),
        priv_mode,
        elf_name.to_string_lossy()
    );
    fs::write(path, command).map_err(io_error)
}

fn spike_priv_mode(extension_names: &BTreeSet<String>) -> &'static str {
    if extension_names.iter().any(|extension| {
        extension == "S"
            || extension == "H"
            || extension == "Sdext"
            || extension.starts_with("Ss")
            || extension.starts_with("Sv")
            || extension.starts_with("Sh")
    }) {
        "msu"
    } else {
        "m"
    }
}

fn format_trace_id(trace_id: TraceInstId) -> String {
    format!("hart{}:{}", trace_id.hart_id, trace_id.local_index)
}

fn sanitize_component(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn write_json(path: impl AsRef<Path>, value: &impl Serialize) -> Result<(), String> {
    let encoded = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    fs::write(path.as_ref(), encoded).map_err(io_error)
}

fn io_error(error: std::io::Error) -> String {
    error.to_string()
}

