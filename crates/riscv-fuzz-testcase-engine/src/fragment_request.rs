//! Map a testcase configuration onto a paired-fragment program request.
//!
//! The engine owns the persisted testcase configuration; the instruction
//! crates own the fragment geometry. This module is the single translation
//! between them, so a configuration change cannot silently produce a request
//! whose registers, layout or widths contradict the configuration the
//! comparator will use.

use crate::GenerationError;
use crate::testcase::TestCaseConfig;
use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_instruction::fragments::{
    FragmentCapabilities, FragmentCoverageScheduler, FragmentCoverageSchedulerState,
    FragmentCoverageSnapshot, FragmentProgramRequest, FragmentRegisters, RegSet,
    ScheduledFragmentRequest, selectable_variants_for_request,
};
use riscv_instruction_types::XLen;
use std::collections::BTreeSet;

/// Build the fragment request for one testcase configuration.
pub(crate) fn request_for_testcase(
    config: &TestCaseConfig,
    xlen: XLen,
    hart_count: u32,
    seed: u64,
    extensions: &IsaExtensions,
    atomic_pma_eligibility: &crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<FragmentProgramRequest, GenerationError> {
    let expected_base = match xlen {
        XLen::X32 => riscv_fuzz_plugin_api::ISABase::Rv32,
        XLen::X64 => riscv_fuzz_plugin_api::ISABase::Rv64,
    };
    if extensions.isa_base() != expected_base {
        return Err(GenerationError::ComparisonOracleUnsupported {
            details: "paired-fragment XLEN does not match the final provider ISA extensions".into(),
        });
    }
    let (registers, ordinary, record_only) = register_roles_for_testcase(config)?;

    let layout = layout_for_testcase(config, hart_count);
    let enabled_extensions = extension_names(extensions);
    let mut request = FragmentProgramRequest::dual_hart_for_extensions(
        xlen,
        enabled_extensions.iter().cloned(),
        seed,
    )
    .map_err(|details| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "paired-fragment ISA extensions",
            details,
        ),
    })?;
    request.hart_count = hart_count;
    request.layout = layout;
    request.randomization = config.fragment_randomization;
    request.coverage_target_candidate_attempt_limit =
        config.fragment_coverage_candidate_attempt_limit;
    request.coverage_target_no_progress_limit = config.fragment_coverage_no_progress_limit;
    request.required_target_candidate_attempt_limit =
        config.required_target_candidate_attempt_limit;
    request.required_target_no_progress_limit = config.required_target_no_progress_limit;
    request.registers = registers;
    request.writable_registers = RegSet::from_numbers(&ordinary);
    request.common_registers = RegSet::from_numbers(&ordinary);
    // Provider-relative addresses have a dedicated record-only role. They
    // are never poll TEMP: their values may feed certified address operands,
    // while variable poll observations must not escape their protocol.
    request.temp_registers = RegSet::from_numbers(
        &record_only
            .iter()
            .copied()
            .filter(|register| *register != registers.address)
            .collect::<Vec<_>>(),
    );
    request.record_only_registers = RegSet::from_numbers(&record_only);
    request.width_bytes_domain = widths_for_config(config, xlen);
    request.amo_width_bytes_domain =
        amo_widths_for_extensions(&enabled_extensions, xlen, atomic_pma_eligibility);
    request.stride_bytes_domain = vec![8, 64, 128];
    request.body_length_range = body_length_for_config(config);
    request.rounds_range = rounds_for_config(config);
    request.capabilities =
        capabilities_for_extensions(&enabled_extensions, xlen, atomic_pma_eligibility);
    request.execution_profile = execution_profile_for_testcase(config);
    if request.execution_profile.system.is_some() {
        request.layout = riscv_instruction::fragments::FragmentLayout::system_dual_hart();
    }
    let profile = &request.execution_profile;
    if profile.admits_lrsc()
        && (enabled_extensions.contains("A") || enabled_extensions.contains("Zalrsc"))
        && atomic_pma_eligibility.supports_lrsc
        && atomic_pma_eligibility.allows_width(4)
    {
        request.lrsc_width_bytes_domain = vec![4];
        request.capabilities.lrsc = true;
    }
    request.capabilities.cache_block =
        profile.admits_cmo() && enabled_extensions.contains("Zicbom");
    request.capabilities.fp = profile.admits_fp()
        && enabled_extensions.contains("Zicsr")
        && (enabled_extensions.contains("F")
            || enabled_extensions.contains("D")
            || enabled_extensions.contains("Q"));
    request.capabilities.vector = profile.admits_vector()
        && enabled_extensions.contains("Zicsr")
        && (enabled_extensions.contains("V")
            || enabled_extensions
                .iter()
                .any(|name| name.starts_with("Zve")));
    // `jalr` is admitted only for a normal, interrupt-controlled execution
    // profile. The B0 builder still requires its separate capsule span, two
    // disposable record-only TEMP registers, and a positive random BODY
    // budget before it can emit any indirect edge.
    request.capabilities.local_indirect_call = profile.admits_poll()
        && request.supports_instruction("jalr")
        && request.supports_instruction("auipc")
        && request.supports_instruction("addi");
    let system_facts = config
        .fragment_provider_contract
        .as_ref()
        .and_then(|contract| contract.system_environment.as_ref());
    if let (Some(system), Some(facts)) = (profile.system.as_ref(), system_facts) {
        request.capabilities.code_patch = system.code_slot.is_some()
            && facts.dynamic_code_retirement
            && enabled_extensions.contains("Zifencei");
        request.capabilities.translation = system.static_alias.is_some() || system.sv39.is_some();
        if system.expected_trap.is_some() && !facts.expected_trap_trace {
            return Err(GenerationError::ComparisonOracleUnsupported {
                details: "system expected-trap profile lacks provider-bound precise cause/tval/handler observations".into(),
            });
        }
    }
    request.capabilities.misaligned_complete = profile.architectural_byte_effects
        && profile.contiguous_private_pages
        && profile.page_bytes == Some(4096)
        && config.unaligned_access_required == Some(true);
    if request.capabilities.misaligned_complete && request.execution_profile.system.is_none() {
        request.layout = riscv_instruction::fragments::FragmentLayout::cross_page_dual_hart();
    }
    // First try one candidate for every shape admitted by the final ISA,
    // platform, observation and layout facts, then offer a second randomized
    // pass so the composer can spend leftover ASM/control budget on longer
    // slot bodies and additional instruction mixes. The composer prioritizes
    // the distinct-shape pass and packs only complete instances, so repeats
    // cannot crowd out an earlier shape or exceed the per-hart 400-op limit.
    // Keep the request within its schema ceiling; very large supported domains
    // still get the complete first pass before any repeated candidates.
    request.fragment_count = selectable_variants_for_request(&request)
        .len()
        .saturating_mul(2)
        .clamp(1, 128);
    request.max_control_words = control_capacity_for_request(&request, request.fragment_count);
    request
        .validate()
        .map_err(|details| GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "paired-fragment request",
                details,
            ),
        })?;
    Ok(request)
}

/// Provider-pair bound generation domain used by both production and coverage.
/// `extensions` must be the final policy-adjusted execution ISA. This helper
/// binds the real collector facts and prepares independently assembled S17
/// artifacts before asking the same request builder used by production.
pub fn request_for_provider_generation(
    config: &TestCaseConfig,
    impls: &[String],
    extensions: &riscv_fuzz_plugin_api::IsaExtensions,
    seed: u64,
    atomic_pma: &crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<FragmentProgramRequest, GenerationError> {
    if extensions.isa_base() != config.isa_base {
        return Err(GenerationError::ComparisonOracleUnsupported {
            details: "fragment coverage/generation ISA differs from its configuration".into(),
        });
    }
    let mut bound = config.clone();
    crate::fragment_provider::bind_fragment_provider_contract(impls, extensions, &mut bound)?;
    let xlen = match config.isa_base {
        riscv_fuzz_plugin_api::ISABase::Rv32 => XLen::X32,
        riscv_fuzz_plugin_api::ISABase::Rv64 => XLen::X64,
    };
    // Production removes V/Zve from the executable march when any provider
    // lacks the full vector-state contract. Keep coverage's request domain
    // byte-for-byte aligned with the ISA that production will actually run.
    let generation_extensions = if bound
        .fragment_provider_contract
        .as_ref()
        .and_then(|contract| contract.common_vlen_bits)
        .is_none()
    {
        crate::generation_policy::extensions_for_multihart(extensions.clone())
    } else {
        extensions.clone()
    };
    request_for_testcase(
        &bound,
        xlen,
        bound.hart_count(),
        seed,
        &generation_extensions,
        atomic_pma,
    )
}

/// Schedule a batch of provider-bound, coverage-focused fragment requests.
///
/// The base request is built through [`request_for_provider_generation`], so
/// every scheduled target uses the final provider ISA intersection and the
/// bound platform/collector facts used by ordinary testcase generation. The
/// generation seed initializes each target's request; `selection_seed` only
/// controls which eligible targets are selected and in what order. Existing
/// callers that need one un-focused request can continue using
/// [`request_for_provider_generation`] directly. This compatibility wrapper
/// starts a fresh rotation; callers that make repeated bounded batches should
/// use [`schedule_provider_fragment_generation_batch_with_state`].
pub fn schedule_provider_fragment_generation_batch(
    config: &TestCaseConfig,
    impls: &[String],
    extensions: &IsaExtensions,
    generation_seed: u64,
    atomic_pma: &crate::atomic_pma::ExactAtomicPmaEligibility,
    coverage: &FragmentCoverageSnapshot,
    batch_limit: usize,
    selection_seed: u64,
) -> Result<Vec<ScheduledFragmentRequest>, GenerationError> {
    let mut state = FragmentCoverageSchedulerState::default();
    schedule_provider_fragment_generation_batch_with_state(
        config,
        impls,
        extensions,
        generation_seed,
        atomic_pma,
        coverage,
        &mut state,
        batch_limit,
        selection_seed,
    )
}

/// Stateful form of [`schedule_provider_fragment_generation_batch`].
///
/// Reuse and persist `state` for the same provider/ISA profile across calls.
/// This preserves age-based rotation when a caller has a larger target set
/// than its per-call batch limit. Construction/eligibility remains derived
/// from the provider-bound request, and selection never increments coverage.
pub fn schedule_provider_fragment_generation_batch_with_state(
    config: &TestCaseConfig,
    impls: &[String],
    extensions: &IsaExtensions,
    generation_seed: u64,
    atomic_pma: &crate::atomic_pma::ExactAtomicPmaEligibility,
    coverage: &FragmentCoverageSnapshot,
    state: &mut FragmentCoverageSchedulerState,
    batch_limit: usize,
    selection_seed: u64,
) -> Result<Vec<ScheduledFragmentRequest>, GenerationError> {
    let request =
        request_for_provider_generation(config, impls, extensions, generation_seed, atomic_pma)?;
    FragmentCoverageScheduler::schedule_batch_with_state(
        &request,
        coverage,
        state,
        batch_limit,
        selection_seed,
    )
    .map_err(|details| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "provider-bound paired-fragment coverage schedule",
            details,
        ),
    })
}

/// Canonical extension names from the final provider/policy intersection.
/// This is the exact architectural extension set for a fragment request;
/// testcase extension counts remain generation targets and cannot grant
/// missing ISA support.
fn extension_names(extensions: &IsaExtensions) -> BTreeSet<String> {
    match extensions {
        IsaExtensions::Rv32(values) => {
            riscv_instruction::march_util::expand_enabled_rv32_extension_names(values)
        }
        IsaExtensions::Rv64(values) => {
            riscv_instruction::march_util::expand_enabled_rv64_extension_names(values)
        }
    }
}

pub(crate) fn register_roles_for_testcase(
    config: &TestCaseConfig,
) -> Result<(FragmentRegisters, Vec<u8>, Vec<u8>), GenerationError> {
    let register_config = &config.random_config.register_operand_config;
    let writable = register_config.integer_register_number_ranges.clone();
    let record_only = register_config
        .record_only_integer_register_number_ranges
        .clone();

    // The generator needs eight distinct roles: four ordinary data values,
    // three protocol temporaries, and one provider-relative address. Take
    // them from the configured
    // intervals when those intervals can supply them, and fail closed when
    // they cannot: guessing a register would put a value outside the interval
    // the comparator classifies.
    //
    // x0, ra, sp, gp and tp are never allocated to a fragment role. x0 is not
    // writable, and the four reserved ABI registers hold the provider's own
    // ABI state (return address, stack pointer, globals pointer, thread
    // pointer); letting a fragment clobber them would corrupt the observation
    // scaffolding around the compared program.
    let ordinary = writable
        .numbers()
        .filter(|register| !RESERVED_GPRS.contains(register))
        .filter(|register| !record_only.contains(*register))
        .collect::<Vec<_>>();
    let record_only_registers = record_only
        .numbers()
        .filter(|register| !RESERVED_GPRS.contains(register))
        .filter(|register| !ordinary.contains(register))
        .collect::<Vec<_>>();

    if ordinary.len() < 4 || record_only_registers.len() < 4 {
        return Err(GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "paired-fragment register contract",
                format!(
                    "the fragment generator needs four ordinary data registers and four record-only registers (three protocol temporaries plus one dedicated address), but the configuration provides {} ordinary and {} record-only",
                    ordinary.len(),
                    record_only_registers.len()
                ),
            ),
        });
    }
    // Pin the fixed roles to the configured intervals so the persisted
    // classification and the emitted program agree. The returned roles must be
    // carried into the request: discarding them would leave the request on the
    // default roles, which are outside the configuration's own intervals.
    let registers =
        FragmentRegisters::from_register_pools(&ordinary, &record_only_registers).map_err(|details| {
            GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment register contract",
                    details,
                ),
            }
        })?;

    Ok((registers, ordinary, record_only_registers))
}

/// Apply only platform facts established by the existing execution prefix.
/// Optional collector/VM/FP/vector promises come from the persisted provider
/// intersection; enabling an ISA extension alone never creates those facts.
pub(crate) fn execution_profile_for_testcase(
    config: &TestCaseConfig,
) -> riscv_instruction::fragments::FragmentExecutionProfile {
    let mut profile = config.fragment_execution_profile.clone();
    // Provider execution enters the generated stream after the common prefix
    // has cleared mstatus.MIE and mie. Sealed fragments never re-enable them.
    // Keep a false prefix fact fail-closed even if the optional profile claims
    // that interrupts were disabled independently.
    profile.interrupts_disabled = config
        .random_config
        .csr_execution_config
        .machine_interrupts_initially_disabled;
    crate::fragment_provider::apply_bound_profile(config, &mut profile);
    profile
}

/// Bytes reserved for one-shot control words. Each word occupies an
/// eight-byte aligned slot so every generated address stays naturally aligned.
pub(crate) const CONTROL_WORDS_FOR_CAPACITY: u32 = 64;

/// The span of one one-shot control word, matching the fragment layout's own
/// stride contract.
pub(crate) const CONTROL_WORD_STRIDE: u64 = 8;

/// The one-shot control words one sealed instance owns: four shell words for
/// READY/DONE plus its own internal BODY words.
const SHELL_CONTROL_WORDS: u32 = 4;

/// General-purpose registers a fragment role is never drawn from: x0 is not
/// writable, and ra/sp/gp/tp carry the provider ABI's own state.
const RESERVED_GPRS: [u8; 5] = [0, 1, 2, 3, 4];

/// Layout sized so every access address fits one `addi` displacement.
/// The dual-hart Kronos compliance top has one 8 KiB unified SRAM for code and
/// data. Keep the shared/private fragment windows unchanged, but bound its
/// one-shot control reserve so the generated data image can coexist with the
/// executable in that SRAM. 256 control words is still far above the 14 words
/// used by the previously failing long case, while the request's instruction
/// budget continues to bound the generated code.
const KRONOS_DUAL_HART_CONTROL_BYTES: u64 = 2048;

fn layout_for_testcase(
    config: &TestCaseConfig,
    hart_count: u32,
) -> riscv_instruction::fragments::FragmentLayout {
    if hart_count == 2 {
        let includes_kronos = config
            .fragment_provider_contract
            .as_ref()
            .is_some_and(|contract| contract.providers.contains_key("kronos"));
        if includes_kronos {
            return riscv_instruction::fragments::FragmentLayout::for_harts(
                2,
                128,
                192,
                512,
                KRONOS_DUAL_HART_CONTROL_BYTES,
            );
        }
        return riscv_instruction::fragments::FragmentLayout::dual_hart();
    }
    riscv_instruction::fragments::FragmentLayout::for_harts(
        hart_count,
        128,
        64,
        1024,
        u64::from(CONTROL_WORDS_FOR_CAPACITY) * 8,
    )
}

fn branch_slot_opcodes(
    request: &FragmentProgramRequest,
    domain: &[(
        riscv_instruction_types::FragmentKind,
        riscv_instruction::fragments::VariantShape,
    )],
) -> Vec<String> {
    if domain.iter().any(|(kind, shape)| {
        *kind == riscv_instruction_types::FragmentKind::Reg
            && matches!(shape.name, "dependent-branch" | "forward-diamond")
    }) {
        request.supported_conditional_branch_opcodes()
    } else {
        Vec::new()
    }
}

fn focusable_alu_opcodes(request: &FragmentProgramRequest) -> Vec<String> {
    riscv_instruction::fragments::focusable_integer_alu_opcodes(request)
}

/// The control-word capacity a request must reserve.
///
/// Every instance owns four shell words plus its shape's internal rendezvous
/// words, so the capacity has to cover the worst case over the whole shape
/// domain rather than one fragment's share. The layout's own region bounds the
/// request, because the composer allocates out of exactly that region.
pub(crate) fn control_capacity_for_request(
    request: &FragmentProgramRequest,
    fragment_count: usize,
) -> u32 {
    let per_fragment = riscv_instruction::fragments::selectable_variants_for_request(request)
        .into_iter()
        .map(|(_, shape)| SHELL_CONTROL_WORDS.saturating_add(shape.control_words))
        .max()
        .unwrap_or(SHELL_CONTROL_WORDS);
    let needed = per_fragment.saturating_mul(fragment_count.max(1) as u32);
    let region = (request.layout.control_size / CONTROL_WORD_STRIDE) as u32;
    needed.min(region).max(per_fragment)
}

/// The coverage shape a slot selects from the request-supported domain.
///
/// The ledger's slot index must name a shape the request can actually
/// schedule: seeding the request does not constrain the descriptor draw, so a
/// case would otherwise be able to run a shape nobody scheduled. The label is
/// `KIND::shape`, matching the coverage ledger's own slot labels.
pub(crate) fn focus_variant_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    if domain.is_empty() {
        return None;
    }
    // Coverage cells are contiguous: every concrete scene shape, then the
    // request-derived exact opcode domains in their documented order. Target
    // cells pin the shape that owns the corresponding certified emission slot.
    let alu_opcodes = focusable_alu_opcodes(request);
    let alu_end = domain.len() as u64 + alu_opcodes.len() as u64;
    let amo_end = alu_end + request.supported_amo_opcodes().len() as u64;
    let memory_end = amo_end + request.supported_scalar_memory_opcodes().len() as u64;
    let fp_end = memory_end + request.supported_fp_opcodes().len() as u64;
    let vector_end = fp_end + request.supported_vector_opcodes().len() as u64;
    let branch_end = vector_end + branch_slot_opcodes(request, &domain).len() as u64;
    let (kind, shape) = if slot < domain.len() as u64 {
        domain[slot as usize]
    } else if slot < alu_end {
        let opcode = alu_opcodes.get((slot - domain.len() as u64) as usize)?;
        let target_shape = if riscv_instruction::fragments::variant_has_alu_slot(
            request,
            riscv_instruction_types::FragmentKind::Reg,
            "dataflow-mesh",
            opcode,
        ) && domain.iter().any(|(kind, shape)| {
            *kind == riscv_instruction_types::FragmentKind::Reg && shape.name == "dataflow-mesh"
        }) {
            "dataflow-mesh"
        } else {
            "register-chain"
        };
        domain.iter().copied().find(|(kind, shape)| {
            *kind == riscv_instruction_types::FragmentKind::Reg && shape.name == target_shape
        })?
    } else if slot < memory_end {
        domain.iter().copied().find(|(kind, shape)| {
            *kind == riscv_instruction_types::FragmentKind::PrivateMem
                && shape.name == "private-memory-mix"
        })?
    } else if slot < fp_end {
        domain.iter().copied().find(|(kind, shape)| {
            *kind == riscv_instruction_types::FragmentKind::OrderedShared
                && shape.name == "fp-rounding"
        })?
    } else if slot < vector_end {
        domain.iter().copied().find(|(kind, shape)| {
            *kind == riscv_instruction_types::FragmentKind::OrderedShared
                && shape.name == "vector-frozen"
        })?
    } else if slot < branch_end {
        domain
            .iter()
            .copied()
            .find(|(kind, shape)| {
                *kind == riscv_instruction_types::FragmentKind::Reg
                    && shape.name == "dependent-branch"
            })
            .or_else(|| {
                domain.iter().copied().find(|(kind, shape)| {
                    *kind == riscv_instruction_types::FragmentKind::Reg
                        && shape.name == "forward-diamond"
                })
            })?
    } else {
        let goal = focus_dataflow_relation_for_slot(request, slot)?;
        let (required_kind, required_shape) = match goal {
            riscv_instruction::fragments::DataflowRelationGoal::Chain => {
                (riscv_instruction_types::FragmentKind::Reg, "register-chain")
            }
            riscv_instruction::fragments::DataflowRelationGoal::FanIn
            | riscv_instruction::fragments::DataflowRelationGoal::FanOut => {
                (riscv_instruction_types::FragmentKind::Reg, "dataflow-mesh")
            }
            riscv_instruction::fragments::DataflowRelationGoal::WriteAfterWrite => {
                (riscv_instruction_types::FragmentKind::Reg, "waw-chain")
            }
            riscv_instruction::fragments::DataflowRelationGoal::AddressLate
            | riscv_instruction::fragments::DataflowRelationGoal::DataLate => (
                riscv_instruction_types::FragmentKind::PrivateMem,
                "private-memory-mix",
            ),
            riscv_instruction::fragments::DataflowRelationGoal::WidthStateTransition => {
                (riscv_instruction_types::FragmentKind::Reg, "register-chain")
            }
        };
        domain
            .iter()
            .copied()
            .find(|(kind, shape)| *kind == required_kind && shape.name == required_shape)?
    };
    Some(format!("{}::{}", kind.as_str(), shape.name))
}

/// Dataflow topology coverage cells appended after the request-derived opcode
/// cells. The first six cells preserve the existing relation order; subsequent
/// cells bind one exact, request-supported ALU opcode per width-state relation.
/// The exact generation request stores this goal, so replay and the manifest
/// validator can prove the selected relation was the scheduled one.
pub(crate) fn focus_dataflow_relation_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<riscv_instruction::fragments::DataflowRelationGoal> {
    use riscv_instruction::fragments::DataflowRelationGoal;

    let start = riscv_instruction::fragments::selectable_variants_for_request(request).len() as u64
        + focusable_alu_opcodes(request).len() as u64
        + request.supported_amo_opcodes().len() as u64
        + request.supported_scalar_memory_opcodes().len() as u64
        + request.supported_fp_opcodes().len() as u64
        + request.supported_vector_opcodes().len() as u64
        + branch_slot_opcodes(
            request,
            &riscv_instruction::fragments::selectable_variants_for_request(request),
        )
        .len() as u64;
    let offset = slot.checked_sub(start)?;
    match offset {
        0 => Some(DataflowRelationGoal::Chain),
        1 => Some(DataflowRelationGoal::FanIn),
        2 => Some(DataflowRelationGoal::FanOut),
        3 => Some(DataflowRelationGoal::WriteAfterWrite),
        4 => Some(DataflowRelationGoal::AddressLate),
        5 => Some(DataflowRelationGoal::DataLate),
        width_offset => {
            let opcode_index = usize::try_from(width_offset.checked_sub(6)?).ok()?;
            let opcodes = request.supported_width_state_transition_opcodes();
            let opcode = opcodes.get(opcode_index)?;
            validated_width_state_transition_request(request, opcode)
                .map(|_| DataflowRelationGoal::WidthStateTransition)
        }
    }
}

/// Return a request that proves an exact width-state-transition target is
/// admissible in the current ISA, extension, and execution-profile domain.
fn validated_width_state_transition_request(
    request: &FragmentProgramRequest,
    opcode: &str,
) -> Option<FragmentProgramRequest> {
    use riscv_instruction::fragments::DataflowRelationGoal;

    let mut focused = request.clone();
    focused.focus_variant = None;
    focused.focus_alu_opcode = Some(opcode.to_owned());
    focused.focus_amo_opcode = None;
    focused.focus_memory_opcode = None;
    focused.focus_fp_opcode = None;
    focused.focus_vector_opcode = None;
    focused.focus_branch_opcode = None;
    focused.focus_dataflow_relation = Some(DataflowRelationGoal::WidthStateTransition);
    focused.validate().ok()?;
    Some(focused)
}

/// The ALU opcode a deterministic testcase coverage slot should exercise.
/// Uses the exact request-derived XLEN/extension domain; no parallel opcode
/// allowlist is maintained here.
pub(crate) fn focus_alu_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let shape_domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let operations = focusable_alu_opcodes(request);
    if shape_domain.is_empty() {
        return None;
    }

    let relation_start = shape_domain.len() as u64
        + operations.len() as u64
        + request.supported_amo_opcodes().len() as u64
        + request.supported_scalar_memory_opcodes().len() as u64
        + request.supported_fp_opcodes().len() as u64
        + request.supported_vector_opcodes().len() as u64
        + branch_slot_opcodes(request, &shape_domain).len() as u64;
    let width_start = relation_start.checked_add(6)?;
    if slot >= width_start {
        let opcode_index = usize::try_from(slot.checked_sub(width_start)?).ok()?;
        let opcodes = request.supported_width_state_transition_opcodes();
        let operation = opcodes.get(opcode_index)?.clone();
        let Some(focus) = focus_variant_for_slot(request, slot) else {
            return None;
        };
        return (focus == "REG::register-chain"
            && validated_width_state_transition_request(request, &operation).is_some())
        .then(|| operation.clone());
    }

    if slot < shape_domain.len() as u64
        || slot >= shape_domain.len() as u64 + operations.len() as u64
    {
        return None;
    }
    if operations.is_empty() {
        return None;
    }
    let operation_index = (slot - shape_domain.len() as u64) % operations.len() as u64;
    let operation = operations.get(operation_index as usize)?;
    let Some(focus) = focus_variant_for_slot(request, slot) else {
        return None;
    };
    shape_domain
        .iter()
        .any(|(kind, shape)| {
            format!("{}::{}", kind.as_str(), shape.name) == focus
                && riscv_instruction::fragments::variant_has_alu_slot(
                    request, *kind, shape.name, operation,
                )
        })
        .then(|| operation.clone())
}

/// Exact ordinary AMO opcode selected by the final XLEN, extension and PMA
/// width intersection. CAS is absent because this slot does not construct a
/// guaranteed compare match.
pub(crate) fn focus_amo_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let shape_domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let alu_end = shape_domain.len() as u64 + focusable_alu_opcodes(request).len() as u64;
    let operations = request.supported_amo_opcodes();
    let amo_end = alu_end + operations.len() as u64;
    if shape_domain.is_empty() || slot < alu_end || slot >= amo_end {
        return None;
    }
    operations.get((slot - alu_end) as usize).cloned()
}

/// Exact ordinary scalar load/store target scheduled after scene, integer ALU
/// and PMA-admitted AMO coverage cells.
pub(crate) fn focus_memory_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let shape_domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let memory_start = shape_domain.len() as u64
        + focusable_alu_opcodes(request).len() as u64
        + request.supported_amo_opcodes().len() as u64;
    if shape_domain.is_empty() {
        return None;
    }
    let operations = request.supported_scalar_memory_opcodes();
    if let Some(relation) = focus_dataflow_relation_for_slot(request, slot) {
        return match relation {
            riscv_instruction::fragments::DataflowRelationGoal::AddressLate => {
                operations.into_iter().find(|operation| {
                    request
                        .scalar_memory_operation(operation)
                        .is_some_and(|(_, is_store, _)| !is_store)
                })
            }
            riscv_instruction::fragments::DataflowRelationGoal::DataLate => {
                operations.into_iter().find(|operation| {
                    request
                        .scalar_memory_operation(operation)
                        .is_some_and(|(_, is_store, _)| is_store)
                })
            }
            _ => None,
        };
    }
    if slot < memory_start || slot >= memory_start + operations.len() as u64 {
        return None;
    }
    operations.get((slot - memory_start) as usize).cloned()
}

/// Exact FP opcode selected after the request-derived scalar memory targets.
pub(crate) fn focus_fp_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let start = domain.len() as u64
        + focusable_alu_opcodes(request).len() as u64
        + request.supported_amo_opcodes().len() as u64
        + request.supported_scalar_memory_opcodes().len() as u64;
    let operations = request.supported_fp_opcodes();
    let offset = slot.checked_sub(start)?;
    if offset >= operations.len() as u64 {
        return None;
    }
    operations.get(offset as usize).cloned()
}

/// Exact vector opcode selected after the request-derived FP targets.
pub(crate) fn focus_vector_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let start = domain.len() as u64
        + focusable_alu_opcodes(request).len() as u64
        + request.supported_amo_opcodes().len() as u64
        + request.supported_scalar_memory_opcodes().len() as u64
        + request.supported_fp_opcodes().len() as u64;
    let operations = request.supported_vector_opcodes();
    let offset = slot.checked_sub(start)?;
    if offset >= operations.len() as u64 {
        return None;
    }
    operations.get(offset as usize).cloned()
}

/// Exact conditional-branch opcode selected after the provider-derived vector
/// target cells. The request owns the XLEN/extension-aware opcode set, while
/// `focus_variant_for_slot` binds the slot to an admitted closed branch scene.
pub(crate) fn focus_branch_opcode_for_slot(
    request: &FragmentProgramRequest,
    slot: u64,
) -> Option<String> {
    let domain = riscv_instruction::fragments::selectable_variants_for_request(request);
    let start = domain.len() as u64
        + focusable_alu_opcodes(request).len() as u64
        + request.supported_amo_opcodes().len() as u64
        + request.supported_scalar_memory_opcodes().len() as u64
        + request.supported_fp_opcodes().len() as u64
        + request.supported_vector_opcodes().len() as u64;
    let operations = branch_slot_opcodes(request, &domain);
    let offset = slot.checked_sub(start)?;
    if offset >= operations.len() as u64 {
        return None;
    }
    operations.get(offset as usize).cloned()
}

pub(crate) fn body_length_for_config(
    config: &TestCaseConfig,
) -> riscv_instruction::fragments::InclusiveRange {
    if let Some(range) = config.fragment_body_budget_range {
        return range;
    }
    let requested = config
        .required_instruction_targets
        .values()
        .map(Vec::len)
        .sum::<usize>();
    // Keep the variety-first pass compact (the composer uses the lower bound
    // for the first instance of each supported scene), while allowing its
    // budget-fill passes to build substantially longer opcode/dataflow chains.
    // The request's finalized per-hart machine-code budget still caps the
    // linked result at MAX_ASM_INSTRUCTIONS_PER_PROGRAM, and the composer
    // shrinks complete candidates to that remaining budget instead of
    // truncating a fragment.
    const DENSE_BODY_OPERATION_BUDGET: u64 = 64;
    if requested == 0 {
        // Give the first instance of each admitted shape enough work to form
        // an actual producer/consumer edge. A one-operation first pass only
        // exercises a destination write; it cannot demonstrate that the
        // randomized result reaches a later ordinary instruction. Repeated
        // shape passes may still grow to the full budget, and the composer
        // packs complete candidates against the final per-hart ASM limit.
        riscv_instruction::fragments::InclusiveRange::new(2, DENSE_BODY_OPERATION_BUDGET)
    } else {
        // A required target adds protocol-body steps rather than an unrelated
        // private stream: the fragment generator expands each fragment's body.
        // Reserve a larger randomized tail around that target so the focused
        // instruction participates in a multi-opcode producer/consumer path.
        // Requests with many mandatory targets must remain inside the
        // instruction crate's 0..=256 slot-budget schema. Leave room for the
        // randomized tail while still expanding the lower bound with the
        // number of selected targets; the final per-hart machine-instruction
        // budget remains the authoritative packed-program limit.
        let min = (4 + (requested / 4) as u64).min(192);
        riscv_instruction::fragments::InclusiveRange::new(
            min,
            min.saturating_add(DENSE_BODY_OPERATION_BUDGET).min(256),
        )
    }
}

fn rounds_for_config(config: &TestCaseConfig) -> riscv_instruction::fragments::InclusiveRange {
    let requested = config
        .required_instruction_targets
        .values()
        .map(Vec::len)
        .sum::<usize>();
    let max = (1 + requested / 8).clamp(1, 4) as u64;
    riscv_instruction::fragments::InclusiveRange::new(1, max)
}

/// Optional platform capabilities the configuration and the provider pair
/// together establish.
///
/// A fragment variant that needs a capability absent here is never selected, so
/// the generator cannot emit an access shape whose comparison rests on a
/// platform contract nobody declared.
fn capabilities_for_extensions(
    enabled_extensions: &BTreeSet<String>,
    xlen: XLen,
    atomic_pma_eligibility: &crate::atomic_pma::ExactAtomicPmaEligibility,
) -> FragmentCapabilities {
    // A guaranteed-success `amocas` needs Zacas, a provider pair that attests
    // CAS, and a width the pair's atomic PMA covers. It also needs the width to
    // be one the generator's ordinary register split can hold in a single
    // register, so an eight-byte CAS is only offered on RV64.
    let cas_width = if enabled_extensions.contains("Zacas")
        && (enabled_extensions.contains("Zaamo") || enabled_extensions.contains("A"))
        && atomic_pma_eligibility.supports_cas
    {
        let candidate = if xlen == XLen::X64 { 8u8 } else { 4u8 };
        if atomic_pma_eligibility.allows_width(candidate) {
            candidate
        } else {
            0
        }
    } else {
        0
    };
    if cas_width == 0 {
        return FragmentCapabilities::none();
    }
    FragmentCapabilities::with_cas(cas_width)
}

/// Ordinary access widths available to the configuration.
fn widths_for_config(config: &TestCaseConfig, xlen: XLen) -> Vec<u8> {
    let mut widths = vec![1u8, 2, 4];
    if xlen == XLen::X64 {
        widths.push(8);
    }
    if config.unaligned_access_required == Some(true) {
        // Unaligned access is a separate platform contract; the fragment
        // generator only emits naturally aligned accesses, so the flag does
        // not change what it may emit.
    }
    widths
}

/// Atomic access widths supported by the final execution ISA and provider PMA.
///
/// A narrow AMO needs Zabha; a W/D AMO needs Zaamo. The generator's shared
/// invariant updates use the atomic memory operations, so the domain is
/// derived from the exact final ISA rather than assumed from the target XLEN.
fn amo_widths_for_extensions(
    enabled_extensions: &BTreeSet<String>,
    xlen: XLen,
    atomic_pma_eligibility: &crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Vec<u8> {
    if !atomic_pma_eligibility.enabled {
        // No provider pair declared a common atomic PMA, so no atomic shared
        // update may be emitted. The generator then uses only non-atomic
        // image-preserving updates.
        return Vec::new();
    }
    let zaamo = enabled_extensions.contains("Zaamo") || enabled_extensions.contains("A");
    let zabha = enabled_extensions.contains("Zabha");
    let mut widths = Vec::new();
    if zabha {
        widths.extend([1u8, 2]);
    }
    if zaamo {
        widths.push(4);
        if xlen == XLen::X64 {
            widths.push(8);
        }
    }
    // The provider pair's declared atomic PMA is an independent fact: a width
    // the selected ISA enables but the providers do not attest must not be
    // emitted, because the comparison would then rest on an unchecked
    // platform assumption.
    widths.retain(|width| atomic_pma_eligibility.allows_width(*width));
    widths
}
