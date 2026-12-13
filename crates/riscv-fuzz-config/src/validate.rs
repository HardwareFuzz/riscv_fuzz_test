//! Cross-field validation rules for [`ExperimentConfig`].
//!
//! Validation is split in two phases so the I/O-free portion can run before we
//! touch the filesystem or spawn plugin discovery:
//!
//! - [`validate_structural`]: pure, runs without any I/O. Catches structural
//!   errors before we attempt to discover plugins.
//! - [`validate_against_runtime_metadata`]: requires a snapshot of discovered
//!   core metadata. Run once cores have been discovered to enforce R11
//!   (workload ↔ core capability compatibility).
//!
//! Each [`ValidationError`] variant maps to exactly one rule from the
//! refactor plan. Errors carry enough context for end users to fix their
//! configuration without reading source.

use std::collections::{HashMap, HashSet};

use riscv_fuzz_plugin_api::{
    ISABase,
    coverage::CoverageMode,
    metadata::{CorePluginMetadata, FloatExtension, IsaExecutionProfile},
};
use riscv_fuzz_testcase_engine::testcase::{
    CrossHartLrScScenario, HartConfig, LrScReservationSetStrategy, TestCaseConfig,
};
use thiserror::Error;

use crate::schema::{
    DiffRunConfig, DiffSpikeRunConfig, ExperimentConfig, MatrixConfig, ReplayRunConfig, RunKind,
    UsizeRange,
};

#[derive(Debug, Error)]
pub enum ValidationError {
    #[error("testcase_config.random_config is invalid: {message}")]
    RandomConfigInvalid { message: String },
    #[error("testcase_config.hart_config.sync is invalid: {message}")]
    MultihartConfigInvalid { message: String },
    #[error("generation policy is invalid: {message}")]
    GenerationPolicyInvalid { message: String },

    // --- R2 / R3 ---
    #[error("testcase_config.hart_config.kind = single must not declare multi-hart sync state")]
    MulticoreSyncOnSingleHart,
    #[error("testcase_config.hart_config.kind = multi requires sync settings")]
    MulticoreSyncMissingForMultihart,
    #[error(
        "testcase_config.extension_counts.Zalrsc is nonzero but testcase_config.random_config.lr_sc_execution_config.store_conditional_scenarios is empty"
    )]
    ZalrscRequiresStoreConditionalScenario,
    #[error(
        "cross-hart LR/SC config requires cross_hart_lr_sc_pair_count == 0 exactly when cross_hart_lr_sc_scenarios is empty, got pair_count={pair_count}, scenario_count={scenario_count}"
    )]
    CrossHartLrScScenarioCountMismatch {
        pair_count: usize,
        scenario_count: usize,
    },
    #[error("cross-hart LR/SC scenario domain contains duplicate {scenario:?}")]
    DuplicateCrossHartLrScScenario { scenario: CrossHartLrScScenario },
    #[error(
        "cross-hart LR/SC generation requires testcase_config.extension_counts to explicitly declare `{extension}`"
    )]
    CrossHartLrScExtensionNotExplicit { extension: &'static str },
    #[error(
        "cross-hart LR/SC scenario {scenario:?} requires lr_sc_execution_config.{capability}=true"
    )]
    CrossHartLrScCapabilityMissing {
        scenario: CrossHartLrScScenario,
        capability: &'static str,
    },
    #[error(
        "cross-hart LR/SC scenario {scenario:?} requires an explicit naturally aligned reservation-set strategy, but lr_sc_reservation_set_strategy is {strategy:?}"
    )]
    CrossHartLrScReservationSetStrategyUnavailable {
        scenario: CrossHartLrScScenario,
        strategy: Option<LrScReservationSetStrategy>,
    },
    #[error(
        "lr_sc_reservation_set_strategy must be omitted when the platform strategy is unknown; explicitly selecting `Unknown` is not a usable execution contract"
    )]
    CrossHartLrScUnknownReservationSetStrategy,
    #[error(
        "lr_sc_reservation_set_strategy={strategy:?} conflicts with explicitly selected extension `{extension}`"
    )]
    CrossHartLrScReservationSetStrategyConflict {
        strategy: LrScReservationSetStrategy,
        extension: &'static str,
    },
    #[error(
        "cross-hart Zawrs generation requires testcase_config.extension_counts to explicitly declare `{extension}`"
    )]
    CrossHartZawrsExtensionNotExplicit { extension: &'static str },
    #[error(
        "cross-hart translation-fence generation requires testcase_config.extension_counts to explicitly declare `{extension}`"
    )]
    CrossHartTranslationFenceExtensionNotExplicit { extension: &'static str },
    #[error(
        "cross-hart active SATP generation requires testcase_config.extension_counts to explicitly declare `{extension}`"
    )]
    CrossHartActiveSatpExtensionNotExplicit { extension: &'static str },

    // --- R4 ---
    #[error(
        "testcase_config.float_extension = none conflicts with testcase_config.random_config.csr_selection_config.floating_csr_operands_enabled = true"
    )]
    FloatNoneVsCsrFloating,
    #[error(
        "testcase_config.float_extension = none conflicts with nonempty testcase_config.random_config.floating_point_execution_config.fflags_initial_values"
    )]
    FloatNoneVsFflagsContract,

    // --- R5 ---
    #[error(
        "testcase_config.random_config.csr_selection_config.floating_csr_operands_enabled = true requires testcase_config.float_extension != none"
    )]
    CsrFloatingRequiresFloatExtension,

    // --- R7 ---
    #[error(
        "testcase_config.random_config.memory_access_config.memory_offset_immediate_range upper bound {upper} exceeds mem_size * 1024 = {region_bytes}"
    )]
    MemoryAccessOffsetExceedsRegion { upper: i64, region_bytes: i64 },

    #[error("{run_kind} requires [runner.{section}] to be present")]
    RunnerSectionMissing {
        run_kind: &'static str,
        section: &'static str,
    },
    #[error("{run_kind} requires [replay].testcase_path to be set")]
    ReplayTestcasePathMissing { run_kind: &'static str },
    #[error("diff-spike requires targets.reference_core = \"spike\" (found `{found}`)")]
    DiffSpikeReferenceCoreUnsupported { found: String },
    #[error("diff-spike targets.selected must not include the fixed reference core `spike`")]
    DiffSpikeTargetsContainReferenceCore,

    // --- R10 ---
    #[error("{field} range is invalid: lower bound {min} > upper bound {max}")]
    RangeMinExceedsMax {
        field: &'static str,
        min: u64,
        max: u64,
    },
    // --- R11 ---
    #[error("core `{core}` is not compatible with workload: {reason}")]
    CoreIncompatibleWithWorkload { core: String, reason: String },
    #[error("core `{core}` was selected but no plugin with that core_id was discovered")]
    CoreNotDiscovered { core: String },

    // --- Matrix ---
    #[error("matrix config is invalid: {message}")]
    MatrixConfigInvalid { message: String },
}

/// Run all I/O-free validation rules against `cfg`.
///
/// This collects the *first* failure for any given rule but does not
/// short-circuit between rules — callers see one error at a time, walking the
/// structural checks in a deterministic order.
pub fn validate_structural(cfg: &ExperimentConfig) -> Result<(), ValidationError> {
    validate_testcase_structural(&cfg.testcase_config)
}

pub fn validate_diff_run_config(cfg: &DiffRunConfig) -> Result<(), ValidationError> {
    validate_testcase_structural(&cfg.testcase_config)?;
    // Legacy generation-policy and result-oracle settings do not gate a
    // multi-hart comparison. The testcase is generated once and its observed
    // output is compared across providers.
    Ok(())
}

pub fn validate_diff_spike_run_config(cfg: &DiffSpikeRunConfig) -> Result<(), ValidationError> {
    validate_testcase_structural(&cfg.testcase_config)?;
    if cfg.targets.reference_core.trim() != "spike" {
        return Err(ValidationError::DiffSpikeReferenceCoreUnsupported {
            found: cfg.targets.reference_core.clone(),
        });
    }
    if cfg
        .targets
        .selected
        .iter()
        .any(|core_id| core_id.eq_ignore_ascii_case("spike"))
    {
        return Err(ValidationError::DiffSpikeTargetsContainReferenceCore);
    }
    Ok(())
}

pub fn validate_replay_run_config(cfg: &ReplayRunConfig) -> Result<(), ValidationError> {
    if cfg.replay.testcase_path.as_os_str().is_empty() {
        return Err(ValidationError::ReplayTestcasePathMissing { run_kind: "replay" });
    }
    Ok(())
}

/// I/O-free validation for a matrix config. Checks the batch-parameter
/// invariants; per-profile diff-spike configs are validated by
/// [`crate::validate_diff_spike_run_config`] at load time in the CLI handler.
pub fn validate_matrix_config(cfg: &MatrixConfig) -> Result<(), ValidationError> {
    let fail = |message: String| Err(ValidationError::MatrixConfigInvalid { message });
    if cfg.profiles.is_empty() {
        return fail("at least one [[matrix.profiles]] entry is required".into());
    }
    if cfg.cases == 0 {
        return fail("matrix.cases must be >= 1".into());
    }
    if cfg.parallel == 0 {
        return fail("matrix.parallel must be >= 1".into());
    }
    if cfg.execution_timeout_seconds == 0 {
        return fail("matrix.execution_timeout_seconds must be >= 1".into());
    }
    if cfg.max_cases == 0 {
        return fail("matrix.max_cases must be >= 1".into());
    }
    let mut seen_labels = HashSet::new();
    for profile in &cfg.profiles {
        if !seen_labels.insert(profile.label.as_str()) {
            return fail(format!(
                "profile label `{}` is duplicated; labels must be unique within a matrix",
                profile.label
            ));
        }
        if profile.label.is_empty() {
            return fail("profile label must not be empty".into());
        }
        if profile.core.trim().is_empty() {
            return fail(format!(
                "profile `{}`: core must not be empty",
                profile.label
            ));
        }
        if profile.core.eq_ignore_ascii_case("spike") {
            return fail(format!(
                "profile `{}`: core `spike` is the fixed reference and must not be listed as a target",
                profile.label
            ));
        }
        if profile.config.as_os_str().is_empty() {
            return fail(format!(
                "profile `{}`: config path must not be empty",
                profile.label
            ));
        }
    }
    Ok(())
}

fn validate_testcase_structural(testcase_config: &TestCaseConfig) -> Result<(), ValidationError> {
    let random_config = &testcase_config.random_config;
    random_config
        .validate()
        .map_err(|error| ValidationError::RandomConfigInvalid {
            message: error.to_string(),
        })?;
    let memory_access = &random_config.memory_access_config;
    let register_operands = &random_config.register_operand_config;
    let csr_selection = &random_config.csr_selection_config;
    let zalrsc_requested = testcase_config
        .extension_counts
        .get("Zalrsc")
        .is_some_and(|count| *count > 0);
    if zalrsc_requested
        && random_config
            .lr_sc_execution_config
            .store_conditional_scenarios
            .is_empty()
    {
        return Err(ValidationError::ZalrscRequiresStoreConditionalScenario);
    }

    // R2 / R3
    match &testcase_config.hart_config {
        HartConfig::Single => {}
        HartConfig::Multi { hart_count, sync } => {
            sync.validate_hart_count(*hart_count).map_err(|error| {
                ValidationError::MultihartConfigInvalid {
                    message: error.to_string(),
                }
            })?;
            check_usize_range(
                "testcase_config.hart_config.sync.independent_block_len_range",
                tuple_to_usize_range(sync.independent_block_len_range),
            )?;
            check_usize_range(
                "testcase_config.hart_config.sync.interaction_block_len_range",
                tuple_to_usize_range(sync.interaction_block_len_range),
            )?;
            // Validate only the shape of the generation settings here.
            // Provider outcomes and cross-hart memory effects are checked by
            // comparing the executions, not by a local result model.
            // The generator validates the configured sampling ranges and
            // required extensions. This config loader does not infer legal
            // execution outcomes from those requests.
            sync.validate()
                .map_err(|error| ValidationError::MultihartConfigInvalid {
                    message: error.to_string(),
                })?;
        }
    }

    // R4
    if matches!(testcase_config.float_extension, FloatExtension::None) {
        if csr_selection.floating_csr_operands_enabled {
            return Err(ValidationError::FloatNoneVsCsrFloating);
        }
        if !random_config
            .floating_point_execution_config
            .fflags_initial_values
            .is_empty()
        {
            return Err(ValidationError::FloatNoneVsFflagsContract);
        }
    }

    // R5
    if csr_selection.floating_csr_operands_enabled
        && matches!(testcase_config.float_extension, FloatExtension::None)
    {
        return Err(ValidationError::CsrFloatingRequiresFloatExtension);
    }

    // R7
    let region_bytes = (testcase_config.mem_size as i64).saturating_mul(1024);
    let upper = memory_access.memory_offset_immediate_range.1;
    if upper > region_bytes {
        return Err(ValidationError::MemoryAccessOffsetExceedsRegion {
            upper,
            region_bytes,
        });
    }

    // R10 — range sanity.  Every register role is multi-segment; each segment
    // must be well ordered (lo <= hi).  Cross-segment disjointness and the
    // record-only coverage constraint are enforced by the core
    // `RandomConfig::validate()` above.
    check_register_segments(
        "testcase_config.random_config.memory_access_config.memory_base_register_number_ranges",
        memory_access.memory_base_register_number_ranges.as_slice(),
    )?;
    check_register_segments(
        "testcase_config.random_config.register_operand_config.integer_register_number_ranges",
        register_operands.integer_register_number_ranges.as_slice(),
    )?;
    check_register_segments(
        "testcase_config.random_config.register_operand_config.floating_point_register_number_ranges",
        register_operands
            .floating_point_register_number_ranges
            .as_slice(),
    )?;
    check_register_segments(
        "testcase_config.random_config.register_operand_config.vector_register_number_ranges",
        register_operands.vector_register_number_ranges.as_slice(),
    )?;
    // Memory bases are ordinary comparable integer values. Every executable
    // memory capsule overwrites its selected base immediately before use, so
    // the broad integer operand envelope may overlap this narrower role. The
    // core RandomConfig validator above still rejects any overlap between the
    // memory-base range and the exclusive record-only result range.
    // Floating-point and vector registers are separate architectural banks. Their numeric
    // indices may overlap integer memory-base numbers without naming the same physical register.
    check_i64_tuple(
        "testcase_config.random_config.memory_access_config.memory_offset_immediate_range",
        memory_access.memory_offset_immediate_range,
    )?;
    Ok(())
}

pub fn validate_for_run_kind(
    cfg: &ExperimentConfig,
    run_kind: RunKind,
) -> Result<(), ValidationError> {
    validate_structural(cfg)?;
    match run_kind {
        RunKind::Diff => Ok(()),
        RunKind::DiffSpike => Ok(()),
        RunKind::Replay => {
            let Some(replay) = cfg.runner.replay.as_ref() else {
                return Err(ValidationError::RunnerSectionMissing {
                    run_kind: run_kind.title(),
                    section: run_kind.runner_section(),
                });
            };
            if replay.testcase_path.as_os_str().is_empty() {
                return Err(ValidationError::ReplayTestcasePathMissing {
                    run_kind: run_kind.title(),
                });
            }
            Ok(())
        }
    }
}

fn check_register_segments(
    name: &'static str,
    segments: &[(u8, u8)],
) -> Result<(), ValidationError> {
    for (lo, hi) in segments {
        if lo > hi {
            return Err(ValidationError::RangeMinExceedsMax {
                field: name,
                min: *lo as u64,
                max: *hi as u64,
            });
        }
    }
    Ok(())
}

fn check_i64_tuple(name: &'static str, r: (i64, i64)) -> Result<(), ValidationError> {
    if r.0 > r.1 {
        Err(ValidationError::RangeMinExceedsMax {
            field: name,
            min: r.0 as u64,
            max: r.1 as u64,
        })
    } else {
        Ok(())
    }
}

fn check_usize_range(name: &'static str, r: UsizeRange) -> Result<(), ValidationError> {
    if r.min > r.max {
        Err(ValidationError::RangeMinExceedsMax {
            field: name,
            min: r.min as u64,
            max: r.max as u64,
        })
    } else {
        Ok(())
    }
}

fn tuple_to_usize_range(range: (usize, usize)) -> UsizeRange {
    UsizeRange {
        min: range.0,
        max: range.1,
    }
}

/// Validate that every selected core in `cfg.cores.selected` has a discovered
/// plugin whose metadata satisfies the workload (R11). On mismatch, the
/// returned error names the failing capability.
///
/// The `discovered` map is keyed by `core_id` (the new field name added in
/// step 6 of the refactor; until then plugin code still calls it `core_id`).
pub fn validate_against_runtime_metadata(
    cfg: &ExperimentConfig,
    discovered: &HashMap<String, CorePluginMetadata>,
) -> Result<(), ValidationError> {
    for core_id in &cfg.cores.selected {
        let Some(meta) = discovered.get(core_id) else {
            return Err(ValidationError::CoreNotDiscovered {
                core: core_id.clone(),
            });
        };
        validate_core_runtime_requirements(
            core_id,
            meta,
            cfg.testcase_config.isa_base,
            cfg.testcase_config.hart_count(),
            None,
            cfg.testcase_config.float_extension,
            cfg.reporting.coverage_collection,
            None,
        )?;
    }
    Ok(())
}

pub fn validate_core_runtime_requirements(
    core: &str,
    metadata: &CorePluginMetadata,
    isa_base: ISABase,
    hart_count: u32,
    require_unaligned_memory_access: Option<bool>,
    float_extension: FloatExtension,
    coverage_mode: CoverageMode,
    lr_sc_reservation_set_strategy: Option<LrScReservationSetStrategy>,
) -> Result<(), ValidationError> {
    let profile = profile_for(&metadata.isa_profiles, isa_base);
    check_core(
        core,
        isa_base,
        profile,
        hart_count,
        require_unaligned_memory_access,
        float_extension,
        coverage_mode,
        lr_sc_reservation_set_strategy,
    )
}

fn profile_for(
    profiles: &riscv_fuzz_plugin_api::metadata::IsaExecutionProfileMap,
    base: ISABase,
) -> &IsaExecutionProfile {
    match base {
        ISABase::Rv32 => &profiles.rv32,
        ISABase::Rv64 => &profiles.rv64,
    }
}

fn check_core(
    core: &str,
    isa_base: ISABase,
    profile: &IsaExecutionProfile,
    hart_count: u32,
    require_unaligned_memory_access: Option<bool>,
    float_extension: FloatExtension,
    coverage_mode: CoverageMode,
    lr_sc_reservation_set_strategy: Option<LrScReservationSetStrategy>,
) -> Result<(), ValidationError> {
    let _ = coverage_mode;
    if !profile.supported {
        return Err(ValidationError::CoreIncompatibleWithWorkload {
            core: core.into(),
            reason: format!("does not support {isa_base:?}"),
        });
    }
    if hart_count > profile.effective_max_hart_count() {
        return Err(ValidationError::CoreIncompatibleWithWorkload {
            core: core.into(),
            reason: format!(
                "workload requires {hart_count} harts but core profile supports at most {}",
                profile.effective_max_hart_count()
            ),
        });
    }
    if let Some(requested) = lr_sc_reservation_set_strategy
        && profile.lr_sc_reservation_set_strategy != requested
    {
        return Err(ValidationError::CoreIncompatibleWithWorkload {
            core: core.into(),
            reason: format!(
                "testcase requires LR/SC reservation-set strategy {requested:?}, but core metadata declares {:?}",
                profile.lr_sc_reservation_set_strategy
            ),
        });
    }
    // Coverage collection is optional instrumentation. A metadata declaration
    // must not decide whether the architectural testcase is executed.
    if let Some(require_unaligned_memory_access) = require_unaligned_memory_access {
        let alignment_mode = if require_unaligned_memory_access {
            riscv_fuzz_plugin_api::metadata::AlignmentMode::AllowUnaligned
        } else {
            riscv_fuzz_plugin_api::metadata::AlignmentMode::RequireAligned
        };
        if !profile.unaligned_access_support.supports(alignment_mode) {
            return Err(ValidationError::CoreIncompatibleWithWorkload {
                core: core.into(),
                reason: format!(
                    "does not support testcase_config.unaligned_access_required = {}",
                    require_unaligned_memory_access
                ),
            });
        }
    }
    let needs_float = !matches!(float_extension, FloatExtension::None);
    if needs_float && !profile.extensions.has_enabled_float() {
        return Err(ValidationError::CoreIncompatibleWithWorkload {
            core: core.into(),
            reason: format!(
                "testcase_config.float_extension = {:?} but core advertises no F/D/Q extension",
                float_extension
            ),
        });
    }
    let (has_f, has_d, has_q) = match &profile.extensions {
        riscv_fuzz_plugin_api::IsaExtensions::Rv32(exts) => (
            exts.contains(&riscv_instruction::RV32Extensions::F),
            exts.contains(&riscv_instruction::RV32Extensions::D),
            exts.contains(&riscv_instruction::RV32Extensions::Q),
        ),
        riscv_fuzz_plugin_api::IsaExtensions::Rv64(exts) => (
            exts.contains(&riscv_instruction::RV64Extensions::F),
            exts.contains(&riscv_instruction::RV64Extensions::D),
            exts.contains(&riscv_instruction::RV64Extensions::Q),
        ),
    };
    let missing_chain = match float_extension {
        FloatExtension::None => None,
        FloatExtension::F if !has_f => Some("F"),
        FloatExtension::FD if !(has_f && has_d) => Some("F+D"),
        FloatExtension::FDQ if !(has_f && has_d && has_q) => Some("F+D+Q"),
        FloatExtension::F | FloatExtension::FD | FloatExtension::FDQ => None,
    };
    if let Some(required) = missing_chain {
        return Err(ValidationError::CoreIncompatibleWithWorkload {
            core: core.into(),
            reason: format!(
                "testcase_config.float_extension = {float_extension:?} requires explicit {required} extensions"
            ),
        });
    }
    Ok(())
}
