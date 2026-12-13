use riscv_fuzz_plugin_api::ISABase;
use riscv_fuzz_plugin_api::metadata::FloatExtension;
use riscv_instruction_types::RandomGenerationError;
use thiserror::Error;

pub mod atomic_pma;
pub mod config;
pub mod execution_artifacts;
pub mod fragment_manifest;
pub mod fragment_provider;
pub mod fragment_request;
pub mod generation_policy;
pub mod impls;
pub mod instruction;
mod instruction_layout;
pub mod memory_observation;
pub mod sequence_filter;
pub mod sequence_plan;
pub mod testcase;

pub use generation_policy::{
    DifferentialComparisonOracle, DifferentialGenerationPolicy, DifferentialRunMode,
    config_for_generation_policy, effective_multihart_contract, extensions_for_generation_policy,
    validate_differential_run_mode, validate_generated_testcase_policy,
    validate_generated_testcase_policy_with_oracle, validate_generation_policy,
    validate_generation_policy_with_oracle,
    validate_realized_comparison_effect_and_typed_oracle_coverage,
    validate_realized_comparison_effect_contract_only,
};

pub use impls::generate_random_testcase_for_policy;

#[derive(Debug, Error)]
pub enum GenerationError {
    #[error(
        "testcase_config.extension_counts explicitly requests `{extension}`={requested_count} for {isa_base:?}, but the selected implementation intersection does not support that extension"
    )]
    ConfiguredExtensionUnsupported {
        isa_base: ISABase,
        extension: String,
        requested_count: usize,
    },

    #[error(
        "need at least {required} helper integer registers from register_operand_config.integer_register_number_range, but only {available} usable registers are available"
    )]
    InsufficientIntegerHelperRegisters { required: usize, available: usize },

    #[error(
        "need at least {required} memory-base registers from memory_access_config.memory_base_register_number_range, but only {available} usable registers are available"
    )]
    InsufficientMemoryBaseRegisters { required: usize, available: usize },

    #[error("memory range not found for RISC-V implementation: {core_id}")]
    MemRangeNotFound { core_id: String },

    #[error("memory range configuration failed: {source}")]
    MemRange {
        #[from]
        #[source]
        source: MemRangeError,
    },

    #[error("failed to generate random instruction sequences: {source}")]
    RandomSequence {
        #[from]
        #[source]
        source: RandomGenerationError,
    },

    #[error("paired-fragment coverage targets could not be constructed: {failures:?}")]
    FragmentTargetConstructionFailures {
        failures: Vec<riscv_instruction::fragments::ScheduledFragmentGenerationFailure>,
    },

    #[error("generated instruction capability contract violated: {details}")]
    GeneratedInstructionCapabilityMismatch { details: String },

    #[error("generation policy `{policy}` rejected the testcase: {details}")]
    GenerationPolicyViolation { policy: String, details: String },

    #[error("generated testcase requires an unavailable comparison oracle: {details}")]
    ComparisonOracleUnsupported { details: String },

    #[error(
        "memory access offset range [{min}, {max}] is incompatible with mem_size {mem_size} and max access width {width}"
    )]
    InvalidMemAccessOffset {
        min: i64,
        max: i64,
        mem_size: u64,
        width: u64,
    },

    #[error(
        "floating-point source scratch range [{start}, {end}] must fit mem_size {mem_size} and provide {required_bytes} bytes for {hart_count} hart(s)"
    )]
    InvalidFloatingPointSourceScratch {
        start: u64,
        end: u64,
        mem_size: u64,
        required_bytes: u64,
        hart_count: u32,
    },

    #[error(
        "floating-point source scratch beginning at {scratch_start} leaves no ordinary memory base compatible with offsets [{offset_min}, {offset_max}] and max access width {width}"
    )]
    FloatingPointSourceScratchConsumesMemoryWindow {
        scratch_start: u64,
        offset_min: i64,
        offset_max: i64,
        width: u64,
    },

    #[error(
        "vector operand scratch range [{start}, {end}] must fit mem_size {mem_size} and provide {required_bytes} bytes for {hart_count} hart(s) at VLEN={vlen_bits}"
    )]
    InvalidVectorOperandScratch {
        start: u64,
        end: u64,
        mem_size: u64,
        required_bytes: u64,
        hart_count: u32,
        vlen_bits: u32,
    },

    #[error(
        "vector operand scratch beginning at {scratch_start} leaves no ordinary memory base compatible with offsets [{offset_min}, {offset_max}] and max access width {width}"
    )]
    VectorOperandScratchConsumesMemoryWindow {
        scratch_start: u64,
        offset_min: i64,
        offset_max: i64,
        width: u64,
    },

    #[error("memory start address {addr:#x} exceeds supported range")]
    MemoryAddressOutOfRange { addr: u64 },

    #[error("memory range map is empty")]
    EmptyMemRange,

    #[error(
        "vector initialization requires csr_execution_config.vector_state_enabled=true; select the explicit machine-mode, Zicsr, and vector capabilities needed to establish mstatus.VS"
    )]
    VectorExecutionContractMissing,

    #[error(
        "multicore memory window size overflow for mem_size {mem_size} and hart_count {hart_count}"
    )]
    MulticoreMemoryWindowOverflow { mem_size: u64, hart_count: u32 },

    #[error("architectural initialization requires hart_count in 1..=64, got {hart_count}")]
    InvalidInitializationHartCount { hart_count: u32 },

    #[error("unknown extension `{extension}` for {isa_base:?} in testcase_config.extension_counts")]
    UnknownExtensionCount {
        isa_base: ISABase,
        extension: String,
    },

    #[error(
        "unknown extension `{extension}` for {isa_base:?} in testcase_config.required_instruction_targets"
    )]
    UnknownRequiredInstructionExtension {
        isa_base: ISABase,
        extension: String,
    },

    #[error(
        "testcase_config.required_instruction_targets requests `{instruction}` from `{extension}` for {isa_base:?}, but testcase_config.extension_counts does not explicitly enable that extension"
    )]
    RequiredInstructionExtensionNotExplicit {
        isa_base: ISABase,
        extension: String,
        instruction: String,
    },

    #[error(
        "testcase_config.required_instruction_targets requests `{instruction}` from `{extension}` for {isa_base:?}, but the selected implementation intersection does not support that extension"
    )]
    RequiredInstructionExtensionUnsupported {
        isa_base: ISABase,
        extension: String,
        instruction: String,
    },

    #[error(
        "testcase_config.required_multihart_family_targets requires a multi-hart testcase and cannot be used with hart_count={hart_count}"
    )]
    RequiredMultihartFamilyNeedsMultipleHarts { hart_count: u32 },

    #[error(
        "testcase_config.required_multihart_family_targets cannot be mixed with nonzero random extension counts or testcase_config.required_instruction_targets"
    )]
    RequiredMultihartFamilyMixedWithRandomTargets,

    #[error(
        "typed multi-hart family batch requires {required_hart_count} harts, but testcase_config declares {configured_hart_count}"
    )]
    RequiredMultihartFamilyHartCountMismatch {
        required_hart_count: u32,
        configured_hart_count: u32,
    },

    #[error(
        "typed multi-hart family `{family_kind}/{family_name}/{variant_key}` requires explicit extension `{extension}`, but testcase_config.extension_counts does not contain it"
    )]
    RequiredMultihartFamilyExtensionNotExplicit {
        family_kind: String,
        family_name: String,
        variant_key: String,
        extension: String,
    },

    #[error(
        "testcase_config.extension_counts has no extension supported by the selected implementations for {isa_base:?}"
    )]
    EmptyEffectiveExtensionCounts { isa_base: ISABase },

    #[error("multicore sync config field `{field}` must be in [0, 1], got {value}")]
    InvalidMulticoreSyncRatio { field: &'static str, value: f64 },

    #[error(
        "cross-hart LR/SC config requires cross_hart_lr_sc_pair_count == 0 exactly when cross_hart_lr_sc_scenarios is empty, got pair_count={pair_count}, scenario_count={scenario_count}"
    )]
    CrossHartLrScScenarioCountMismatch {
        pair_count: usize,
        scenario_count: usize,
    },

    #[error("cross-hart LR/SC scenario domain contains duplicate {scenario:?}")]
    DuplicateCrossHartLrScScenario {
        scenario: crate::testcase::CrossHartLrScScenario,
    },

    #[error(
        "cross-hart LR/SC generation requires testcase_config.extension_counts to explicitly declare `{extension}`"
    )]
    CrossHartLrScExtensionNotExplicit { extension: &'static str },

    #[error(
        "cross-hart LR/SC generation requires `{extension}`, but the selected implementation extension intersection does not contain it"
    )]
    CrossHartLrScExtensionUnsupported { extension: &'static str },

    #[error(
        "cross-hart LR/SC scenario {scenario:?} requires lr_sc_execution_config.{capability}=true"
    )]
    CrossHartLrScCapabilityMissing {
        scenario: crate::testcase::CrossHartLrScScenario,
        capability: &'static str,
    },

    #[error(
        "cross-hart LR/SC scenario {scenario:?} requires an explicit naturally aligned reservation-set strategy, but lr_sc_reservation_set_strategy is {strategy:?}"
    )]
    CrossHartLrScReservationSetStrategyUnavailable {
        scenario: crate::testcase::CrossHartLrScScenario,
        strategy: Option<crate::testcase::LrScReservationSetStrategy>,
    },

    #[error(
        "lr_sc_reservation_set_strategy must be omitted when the platform strategy is unknown; explicitly selecting `Unknown` is not a usable execution contract"
    )]
    CrossHartLrScUnknownReservationSetStrategy,

    #[error(
        "lr_sc_reservation_set_strategy={strategy:?} conflicts with explicitly selected extension `{extension}`"
    )]
    CrossHartLrScReservationSetStrategyConflict {
        strategy: crate::testcase::LrScReservationSetStrategy,
        extension: &'static str,
    },

    #[error(
        "implementation `{core_id}` declares LR/SC reservation-set strategy {actual:?}, but testcase_config requires {requested:?}"
    )]
    CrossHartLrScReservationSetStrategyUnsupportedByImplementation {
        core_id: String,
        requested: crate::testcase::LrScReservationSetStrategy,
        actual: crate::testcase::LrScReservationSetStrategy,
    },

    #[error(
        "multicore sync config range `{field}` must satisfy 1 <= min <= max, got [{min}, {max}]"
    )]
    InvalidMulticoreSyncBlockRange {
        field: &'static str,
        min: usize,
        max: usize,
    },

    #[error(
        "requested double-precision extension for {isa_base:?} but intersection does not include D"
    )]
    RequestedDoubleUnsupported { isa_base: ISABase },

    #[error(
        "requested quad-precision extension for {isa_base:?} but intersection does not include the explicit F+D+Q chain"
    )]
    RequestedQuadUnsupported { isa_base: ISABase },

    #[error(
        "requested float extension {choice:?} for {isa_base:?} but not supported by selected implementations"
    )]
    RequestedFloatUnsupported {
        isa_base: ISABase,
        choice: FloatExtension,
    },

    #[error(
        "requested F-only for {isa_base:?} but no F-only binary available for at least one implementation"
    )]
    RequestedFloatToggleUnsupported { isa_base: ISABase },

    #[error(
        "multicore instruction generation requested but {core_id} does not support multicore templates"
    )]
    UnsupportedMulticore { core_id: String },

    #[error("failed to build canonical structured testcase: {message}")]
    StructuredInstructionBuildFailed { message: String },
}

#[derive(Debug, Error)]
pub enum MemRangeError {
    #[error("no RISC-V implementations available to compute memory range")]
    NoImplementations,

    #[error(
        "selected implementations have no common program memory range (intersection [{start:#x}, {end:#x}])"
    )]
    NoCommonMemoryRange { start: u64, end: u64 },

    #[error("selected implementations have no common declared ordinary RAM window: {providers:?}")]
    NoCommonOrdinaryRamRange { providers: Vec<String> },

    #[error("requested memory size {requested} exceeds minimum available memory size {available}")]
    MemorySizeExceedsAvailable { requested: u64, available: u64 },

    #[error("requested memory size {size} is not aligned to word size {word_size}")]
    MemoryNotWordAligned { size: u64, word_size: u64 },

    #[error(
        "requested memory size {size} is less than the maximum instruction access width {width}"
    )]
    MemorySizeTooSmall { size: u64, width: u64 },

    #[error("memory range size {actual} should equal mem_size {expected}")]
    MemoryRangeSizeMismatch { actual: u64, expected: u64 },
}

