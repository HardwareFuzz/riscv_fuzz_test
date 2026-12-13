use std::collections::{BTreeMap, BTreeSet};

use riscv_fuzz_plugin_api::FloatExtension;
use riscv_fuzz_plugin_api::{ISABase, IsaExtensions};
use riscv_instruction::{
    MemoryAccessInstruction, RV32_I_ADDI, RV32IInstructions, RV32Instruction, RiscvInstruction,
};
pub use riscv_instruction_types::{
    CrossHartActivePteGlobality, CrossHartActiveSatpConfig, CrossHartActiveSatpScenario,
    CrossHartActiveSatpTarget, CrossHartCmoConfig, CrossHartCmoScenario, CrossHartFenceConfig,
    CrossHartFenceScenario, CrossHartInstructionFetchConfig, CrossHartInstructionFetchScenario,
    CrossHartLrScScenario, CrossHartNonTemporalHintConfig, CrossHartNonTemporalHintScenario,
    CrossHartRemoteShootdownIpiConfig, CrossHartScPolicy, CrossHartShadowStackConfig,
    CrossHartShadowStackScenario, CrossHartStackFrameConfig, CrossHartStackFrameScenario,
    CrossHartTableJumpConfig, CrossHartTableJumpScenario, CrossHartTranslationExecutionContext,
    CrossHartTranslationFenceConfig, CrossHartTranslationFenceScenario,
    CrossHartTranslationFenceScope, CrossHartTranslationFenceTarget, CrossHartVectorMemoryConfig,
    CrossHartVectorMemoryScenario, CrossHartZawrsConfig, CrossHartZawrsContinuationPolicy,
    CrossHartZawrsReservationState, CrossHartZawrsScenario, LrScExecutionConfig,
    LrScReservationSetStrategy, MultihartAddressTopology, MultihartHotspotConfig,
    MultihartHotspotScenario, MultihartHotspotTopology, MultihartInteractionGraph,
    MultihartMemoryInteractionScenario, MultihartSequenceConfig as MulticoreSyncConfig,
    StoreConditionalScenario,
};
use riscv_instruction_types::{
    CsrSelectionConfig, Immediate, InstructionSequence, IntegerRegister, MemoryAccessConfig,
    MultihartRecordOnlyReason, PseudoInstruction, RandomConfig, RegisterOperandConfig,
    RegisterSegments, ValidatedValue,
};
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use thiserror::Error;

pub type RenderedInstructionPair = (String, Option<i64>);
pub type RenderedPairsPerHart = Vec<(u32, Vec<RenderedInstructionPair>)>;
pub type TypedSequencesPerHart = Vec<(u32, Vec<InstructionSequence<RiscvInstruction>>)>;

fn rendered_pair(instruction: &RiscvInstruction) -> RenderedInstructionPair {
    (instruction.to_string(), instruction.offset_operand_value())
}

fn flatten_sequence(sequence: &InstructionSequence<RiscvInstruction>) -> Vec<RiscvInstruction> {
    let mut instructions =
        Vec::with_capacity(sequence.pre_instructions.len() + 1 + sequence.post_instructions.len());
    instructions.extend(sequence.pre_instructions.iter().cloned());
    instructions.push(sequence.instruction.clone());
    instructions.extend(sequence.post_instructions.iter().cloned());
    instructions
}

/// Return the strict XiangShan execution-progress directive carried by a
/// hart, if the original testcase has one.  The directive is a non-retiring
/// comment pseudo normally attached to test sequence zero; sequence-level
/// reduction must carry it to the first retained sequence instead of silently
/// dropping one hart's provider contract.
fn execution_progress_directive(hart: &HartProgram) -> Option<RiscvInstruction> {
    hart.sequences(HartPhase::Init)
        .into_iter()
        .chain(hart.sequences(HartPhase::Test))
        .flat_map(|sequence| sequence_traceable_entries(sequence))
        .find(|instruction| {
            matches!(
                instruction,
                RiscvInstruction::Pseudo(PseudoInstruction::MultihartExecutionProgressBound { .. })
            )
        })
        .cloned()
}

/// Keep one progress directive per hart after test-sequence replacement.
/// Progress comments are not traceable and therefore do not alter sequence
/// locations, comparison effects, or RecordOnly policy.
fn preserve_execution_progress_directives(
    original_harts: &[HartProgram],
    reduced_harts: &mut [HartProgram],
) {
    for original in original_harts {
        let Some(directive) = execution_progress_directive(original) else {
            continue;
        };
        let Some(reduced) = reduced_harts
            .iter_mut()
            .find(|hart| hart.hart_id == original.hart_id)
        else {
            continue;
        };
        let has_directive = reduced
            .sequences(HartPhase::Init)
            .into_iter()
            .chain(reduced.sequences(HartPhase::Test))
            .flat_map(|sequence| sequence_traceable_entries(sequence))
            .any(|instruction| {
                matches!(
                    instruction,
                    RiscvInstruction::Pseudo(
                        PseudoInstruction::MultihartExecutionProgressBound { .. }
                    )
                )
            });
        if has_directive {
            continue;
        }
        if let Some(sequence) = reduced
            .test
            .first_mut()
            .or_else(|| reduced.init.first_mut())
        {
            sequence.pre_instructions.insert(0, directive);
        } else {
            // A reducer may remove every payload sequence from one hart.  Keep
            // the provider contract materializable with a non-retiring
            // directive plus a harmless typed nop, rather than falling back to
            // XiangShan's legacy (and potentially mismatched) wait mode.
            reduced.test.push(InstructionSequence {
                pre_instructions: vec![directive],
                instruction: typed_nop_instruction(),
                post_instructions: Vec::new(),
            });
        }
    }
}

/// Remove provider progress directives when their proof metadata is no longer
/// available.  A reducer must never leave a stale comment that widens a
/// provider's polling loop after the corresponding plan has been discarded.
fn remove_execution_progress_directives(harts: &mut [HartProgram]) {
    for hart in harts {
        for sequence in hart.init.iter_mut().chain(hart.test.iter_mut()) {
            sequence.pre_instructions.retain(|instruction| {
                !matches!(
                    instruction,
                    RiscvInstruction::Pseudo(
                        PseudoInstruction::MultihartExecutionProgressBound { .. }
                    )
                )
            });
            sequence.post_instructions.retain(|instruction| {
                !matches!(
                    instruction,
                    RiscvInstruction::Pseudo(
                        PseudoInstruction::MultihartExecutionProgressBound { .. }
                    )
                )
            });
        }
    }
}

/// Recompute the execution-progress proof after a reduction or an exact test
/// sequence replacement.  The original bound is tied to the complete stream;
/// copying it blindly leaves the plan internally inconsistent as soon as a
/// sequence is removed (and can either reject a valid replay or retain stale
/// per-hart polling metadata).  If the reduced stream cannot be proven finite,
/// drop the proof and its directives rather than guessing a timeout.
fn synchronize_execution_progress_metadata(
    harts: &mut [HartProgram],
    plan: &mut Option<riscv_instruction_types::MultihartSequencePlan>,
) {
    let Some(original_progress) = plan
        .as_ref()
        .and_then(|candidate| candidate.execution_progress_bound.as_ref())
        .cloned()
    else {
        remove_execution_progress_directives(harts);
        return;
    };

    let Some(candidate_plan) = plan.as_ref() else {
        remove_execution_progress_directives(harts);
        return;
    };
    let Some(recomputed) =
        recompute_execution_progress_bound(&original_progress, candidate_plan, harts)
    else {
        if let Some(candidate_plan) = plan.as_mut() {
            candidate_plan.execution_progress_bound = None;
        }
        remove_execution_progress_directives(harts);
        return;
    };

    let lr_sc_budgets_by_hart = harts
        .iter()
        .map(|hart| {
            let mut budgets = candidate_plan
                .cross_hart_lr_sc_protocols
                .iter()
                .filter(|record| {
                    record.victim_hart_id == hart.hart_id
                        || record.aggressor_hart_id == hart.hart_id
                })
                .filter_map(|record| {
                    record.progress_budget.as_ref().map(|progress| {
                        riscv_instruction_types::MultihartLrScDirectiveBudget {
                            pair_index: record.pair_index,
                            request_poll_budget: progress.selected_request_poll_budget,
                            acknowledgement_poll_budget: progress
                                .selected_acknowledgement_poll_budget,
                        }
                    })
                })
                .collect::<Vec<_>>();
            budgets.sort_by_key(|budget| budget.pair_index);
            (hart.hart_id, budgets)
        })
        .collect::<BTreeMap<_, _>>();

    if let Some(candidate_plan) = plan.as_mut() {
        candidate_plan.execution_progress_bound = Some(recomputed.clone());
    }

    for hart in harts {
        let Some(lr_sc_budgets) = lr_sc_budgets_by_hart.get(&hart.hart_id) else {
            continue;
        };
        for sequence in hart.init.iter_mut().chain(hart.test.iter_mut()) {
            for instruction in sequence
                .pre_instructions
                .iter_mut()
                .chain(std::iter::once(&mut sequence.instruction))
                .chain(sequence.post_instructions.iter_mut())
            {
                let RiscvInstruction::Pseudo(PseudoInstruction::MultihartExecutionProgressBound {
                    directive,
                }) = instruction
                else {
                    continue;
                };
                directive.final_wait_poll_budget = recomputed.final_wait_poll_budget;
                directive.final_wait_budget_hard_limit = recomputed.final_wait_budget_hard_limit;
                directive.lr_sc_budgets = lr_sc_budgets.clone();
            }
        }
    }
}

fn recompute_execution_progress_bound(
    original: &riscv_instruction_types::MultihartExecutionProgressBound,
    plan: &riscv_instruction_types::MultihartSequencePlan,
    harts: &[HartProgram],
) -> Option<riscv_instruction_types::MultihartExecutionProgressBound> {
    if harts.len() != plan.hart_count as usize
        || original.per_hart_traceable_instruction_upper_bounds.len() != harts.len()
    {
        return None;
    }

    let mut per_hart = vec![None; plan.hart_count as usize];
    for hart in harts {
        let slot = usize::try_from(hart.hart_id).ok()?;
        let bound =
            riscv_instruction::multihart::derive_hart_traceable_instruction_upper_bound(&hart.test)
                .ok()?;
        if bound == 0 || per_hart.get(slot)?.is_some() {
            return None;
        }
        *per_hart.get_mut(slot)? = Some(bound);
    }
    let per_hart = per_hart.into_iter().collect::<Option<Vec<_>>>()?;
    let maximum = per_hart.iter().copied().max()?;
    let minimum = per_hart.iter().copied().min()?;
    let final_wait_poll_budget: u64 = maximum
        .checked_mul(u64::from(
            original.max_poll_iterations_per_peer_traceable_instruction,
        ))
        .and_then(|value| value.checked_add(u64::from(original.fixed_poll_iteration_margin)))?;
    if final_wait_poll_budget == 0 || final_wait_poll_budget > original.final_wait_budget_hard_limit
    {
        return None;
    }
    Some(riscv_instruction_types::MultihartExecutionProgressBound {
        per_hart_traceable_instruction_upper_bounds: per_hart,
        max_hart_traceable_instruction_upper_bound: maximum,
        max_pairwise_skew_traceable_instruction_upper_bound: maximum - minimum,
        final_wait_poll_budget,
        final_wait_budget_hard_limit: original.final_wait_budget_hard_limit,
        max_poll_iterations_per_peer_traceable_instruction: original
            .max_poll_iterations_per_peer_traceable_instruction,
        fixed_poll_iteration_margin: original.fixed_poll_iteration_margin,
    })
}

fn sequence_traceable_len(sequence: &InstructionSequence<RiscvInstruction>) -> usize {
    sequence_traceable_entries(sequence)
        .filter(|instruction| instruction_is_traceable(instruction))
        .count()
}

fn instruction_is_traceable(instruction: &RiscvInstruction) -> bool {
    riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
        &instruction.to_string(),
    )
}

fn sequence_traceable_entry_at(
    sequence: &InstructionSequence<RiscvInstruction>,
    traceable_index: usize,
    current: &mut usize,
) -> Option<RiscvInstruction> {
    for instruction in sequence_traceable_entries(sequence) {
        if !instruction_is_traceable(instruction) {
            continue;
        }
        if *current == traceable_index {
            return Some(instruction.clone());
        }
        *current += 1;
    }
    None
}

fn sequence_traceable_entries(
    sequence: &InstructionSequence<RiscvInstruction>,
) -> impl Iterator<Item = &RiscvInstruction> {
    sequence
        .pre_instructions
        .iter()
        .chain(std::iter::once(&sequence.instruction))
        .chain(sequence.post_instructions.iter())
}

/// Labels defined by a cross-hart rendezvous prefix prepended to this sequence.
///
/// The label half of a cross-hart rendezvous capsule (coupled-target launch,
/// coupled LR/SC protocol helpers, ...) is a `Label` pseudo in the sequence's
/// `pre_instructions`. Only rendezvous prefixes define and cross-reference local
/// labels across harts, so collecting `Label` definitions from pre-instructions
/// is a precise proxy for "this sequence is the label-defining half".
fn sequence_defined_rendezvous_labels(
    sequence: &InstructionSequence<RiscvInstruction>,
) -> Vec<String> {
    sequence
        .pre_instructions
        .iter()
        .filter_map(|instruction| match instruction {
            RiscvInstruction::Pseudo(PseudoInstruction::Label { name }) => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// Whether any instruction in this sequence `lla`-references one of `labels`.
fn sequence_lla_references_any(
    sequence: &InstructionSequence<RiscvInstruction>,
    labels: &BTreeSet<String>,
) -> bool {
    sequence_traceable_entries(sequence).any(|instruction| {
        matches!(
            instruction,
            RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { label, .. })
                if labels.contains(label)
        )
    })
}

fn rendered_pairs_for_sequence(
    sequence: &InstructionSequence<RiscvInstruction>,
) -> Vec<RenderedInstructionPair> {
    sequence_traceable_entries(sequence)
        .map(rendered_pair)
        .collect()
}

fn instruction_is_shared_base_address_marker(instruction: &RiscvInstruction) -> bool {
    matches!(
        instruction,
        RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
            purpose: riscv_instruction_types::LoadImmediatePurpose::BaseAddress,
            ..
        })
    )
}

fn hart_from_sequences(
    sequences: Vec<InstructionSequence<RiscvInstruction>>,
) -> Vec<RiscvInstruction> {
    let mut instructions = Vec::new();
    for sequence in &sequences {
        instructions.extend(flatten_sequence(sequence));
    }
    instructions
}

fn hart_rendered_pairs(hart: &[RiscvInstruction]) -> Vec<RenderedInstructionPair> {
    hart.iter().map(rendered_pair).collect()
}

fn hart_traceable_entry_at(
    hart: &[RiscvInstruction],
    traceable_index: usize,
    current: &mut usize,
) -> Option<RiscvInstruction> {
    for instruction in hart {
        if *current == traceable_index {
            return Some(instruction.clone());
        }
        *current += 1;
    }
    None
}

fn typed_nop_instruction() -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::I(RV32IInstructions::ADDI(RV32_I_ADDI {
        xd: IntegerRegister::new(0).expect("x0 is valid"),
        xs1: IntegerRegister::new(0).expect("x0 is valid"),
        imm: Immediate::<12>::new(0).expect("zero immediate is valid"),
    })))
}

fn relocation_sets_empty(sets: &[BTreeSet<usize>]) -> bool {
    sets.iter().all(BTreeSet::is_empty)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StructuredTestInstructions {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub harts: Vec<Vec<RiscvInstruction>>,
    #[serde(default, skip_serializing_if = "relocation_sets_empty")]
    pub shared_base_address_indices: Vec<BTreeSet<usize>>,
}

impl StructuredTestInstructions {
    pub fn from_harts(harts: Vec<Vec<InstructionSequence<RiscvInstruction>>>) -> Self {
        let harts = harts
            .into_iter()
            .map(hart_from_sequences)
            .collect::<Vec<_>>();
        let shared_base_address_indices = vec![BTreeSet::new(); harts.len()];
        Self {
            harts,
            shared_base_address_indices,
        }
    }

    pub fn from_hart_programs(harts: &[HartProgram], phase: HartPhase) -> Self {
        let hart_count = harts
            .iter()
            .map(|hart| hart.hart_id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut program = Self {
            harts: vec![Vec::new(); hart_count],
            shared_base_address_indices: vec![BTreeSet::new(); hart_count],
        };

        for hart in harts {
            let hart_idx = hart.hart_id as usize;
            let sequences = hart.sequences(phase);
            let shared_sequences = hart.shared_sequence_indices(phase);
            let mut flat_idx = 0usize;
            for (seq_idx, sequence) in sequences.iter().enumerate() {
                for instruction in flatten_sequence(sequence) {
                    if shared_sequences.contains(&seq_idx)
                        && instruction_is_shared_base_address_marker(&instruction)
                    {
                        program.mark_shared_base_address_index(hart_idx, flat_idx);
                    }
                    program.push_instruction_to_hart(hart_idx, instruction);
                    flat_idx += 1;
                }
            }
        }

        program.normalize();
        program
    }

    fn ensure_relocation_shape(&mut self) {
        while self.shared_base_address_indices.len() < self.harts.len() {
            self.shared_base_address_indices.push(BTreeSet::new());
        }
    }

    pub fn normalize(&mut self) {
        self.ensure_relocation_shape();
    }

    pub fn ensure_non_empty_harts(&mut self) {
        self.ensure_relocation_shape();
        for hart in &mut self.harts {
            if hart.is_empty() {
                hart.push(typed_nop_instruction());
            }
        }
    }

    pub fn push_to_hart<T>(&mut self, hart_idx: usize, instruction: T)
    where
        T: Into<RiscvInstruction>,
    {
        while self.harts.len() <= hart_idx {
            self.harts.push(Vec::new());
        }
        self.ensure_relocation_shape();
        self.harts[hart_idx].push(instruction.into());
    }

    pub fn mark_shared_base_address_index(&mut self, hart_idx: usize, instruction_idx: usize) {
        self.ensure_relocation_shape();
        while self.shared_base_address_indices.len() <= hart_idx {
            self.shared_base_address_indices.push(BTreeSet::new());
        }
        self.shared_base_address_indices[hart_idx].insert(instruction_idx);
    }

    pub fn push_pseudo_to_hart(&mut self, hart_idx: usize, pseudo: PseudoInstruction) {
        self.push_to_hart(hart_idx, pseudo);
    }

    pub fn push_instruction_to_hart(&mut self, hart_idx: usize, instruction: RiscvInstruction) {
        self.push_to_hart(hart_idx, instruction);
    }

    pub fn rendered_pairs_for_hart(&self, hart_idx: usize) -> Option<Vec<RenderedInstructionPair>> {
        self.harts
            .get(hart_idx)
            .map(|hart| hart_rendered_pairs(hart))
    }

    pub fn rendered_pairs(&self) -> Vec<RenderedInstructionPair> {
        let mut pairs = Vec::new();
        for hart in self.harts.iter() {
            pairs.extend(hart_rendered_pairs(hart));
        }
        pairs
    }

    pub fn rendered_pairs_per_hart(&self) -> RenderedPairsPerHart {
        self.harts
            .iter()
            .enumerate()
            .map(|(idx, hart)| (idx as u32, hart_rendered_pairs(hart)))
            .collect()
    }

    pub fn rendered_lines_per_hart(&self) -> Vec<(u32, Vec<String>)> {
        self.harts
            .iter()
            .enumerate()
            .map(|(idx, hart)| {
                (
                    idx as u32,
                    hart_rendered_pairs(hart)
                        .into_iter()
                        .map(|(line, _)| line)
                        .collect(),
                )
            })
            .collect()
    }

    pub fn rendered_lines(&self) -> Vec<String> {
        self.rendered_pairs()
            .into_iter()
            .map(|(line, _)| line)
            .collect()
    }

    pub fn rendered_line_count(&self) -> usize {
        self.harts
            .iter()
            .map(|hart| hart_rendered_pairs(hart).len())
            .sum()
    }

    pub fn traceable_instruction_count(&self) -> usize {
        self.harts.iter().map(Vec::len).sum()
    }

    pub fn traceable_instruction_at(&self, traceable_index: usize) -> Option<String> {
        self.traceable_entry_at(traceable_index)
            .map(|instruction| instruction.to_string())
    }

    pub fn traceable_entry_at(&self, traceable_index: usize) -> Option<RiscvInstruction> {
        let mut current = 0usize;
        for hart in &self.harts {
            if let Some(entry) = hart_traceable_entry_at(hart, traceable_index, &mut current) {
                return Some(entry);
            }
        }
        None
    }

    pub fn remove_matching_instructions<F>(&mut self, mut should_remove: F)
    where
        F: FnMut(&RiscvInstruction) -> bool,
    {
        self.ensure_relocation_shape();
        for (hart_idx, hart) in self.harts.iter_mut().enumerate() {
            let shared = self
                .shared_base_address_indices
                .get(hart_idx)
                .cloned()
                .unwrap_or_default();
            let mut new_shared = BTreeSet::new();
            let mut new_hart = Vec::with_capacity(hart.len());
            for (idx, instruction) in hart.iter().cloned().enumerate() {
                if should_remove(&instruction) {
                    continue;
                }
                let new_idx = new_hart.len();
                if shared.contains(&idx) {
                    new_shared.insert(new_idx);
                }
                new_hart.push(instruction);
            }
            *hart = new_hart;
            if let Some(slot) = self.shared_base_address_indices.get_mut(hart_idx) {
                *slot = new_shared;
            }
        }
    }

    pub fn without_test_indices(&self, remove: &BTreeSet<usize>) -> Self {
        if remove.is_empty() {
            return self.clone();
        }

        let mut traceable_idx = 0usize;
        let mut harts = Vec::with_capacity(self.harts.len());
        let mut shared_base_address_indices = Vec::with_capacity(self.harts.len());
        for (hart_idx, hart) in self.harts.iter().enumerate() {
            let shared = self
                .shared_base_address_indices
                .get(hart_idx)
                .cloned()
                .unwrap_or_default();
            let mut new_hart = Vec::with_capacity(hart.len());
            let mut new_shared = BTreeSet::new();
            for (idx, instruction) in hart.iter().cloned().enumerate() {
                if remove.contains(&traceable_idx) {
                    traceable_idx += 1;
                    continue;
                }
                let new_idx = new_hart.len();
                if shared.contains(&idx) {
                    new_shared.insert(new_idx);
                }
                new_hart.push(instruction);
                traceable_idx += 1;
            }
            harts.push(new_hart);
            shared_base_address_indices.push(new_shared);
        }
        Self {
            harts,
            shared_base_address_indices,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HartConfig {
    #[default]
    Single,
    Multi {
        hart_count: u32,
        sync: MulticoreSyncConfig,
    },
}

impl HartConfig {
    pub fn hart_count(&self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Multi { hart_count, .. } => *hart_count,
        }
    }

    pub fn is_multihart(&self) -> bool {
        matches!(self, Self::Multi { .. })
    }

    pub fn sync_config(&self) -> Option<&MulticoreSyncConfig> {
        match self {
            Self::Single => None,
            Self::Multi { sync, .. } => Some(sync),
        }
    }
}

fn default_testcase_isa_base() -> ISABase {
    ISABase::Rv64
}

pub type ExtensionCounts = BTreeMap<String, usize>;
/// Exact catalog mnemonics that must be generated once per hart, grouped by
/// their primary extension.  An empty map retains ordinary seeded-random
/// generation.  Nonempty entries are strict targets: generation fails rather
/// than substituting another opcode or silently dropping a mnemonic.
pub type RequiredInstructionTargets = BTreeMap<String, Vec<String>>;

/// One exact typed multi-hart family matrix row.  The instruction crate owns
/// the authoritative family and variant domains; testcase generation only
/// persists the requested identities and refuses unknown keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequiredMultihartFamilyTarget {
    pub family_kind: String,
    pub family_name: String,
    pub variant_key: String,
}

pub type RequiredMultihartFamilyTargets = Vec<RequiredMultihartFamilyTarget>;

fn default_testcase_extension_counts() -> ExtensionCounts {
    BTreeMap::from([("I".to_string(), 20)])
}

fn default_fragment_randomization() -> riscv_instruction::fragments::FragmentRandomization {
    riscv_instruction::fragments::FragmentRandomization::On
}

fn default_fragment_coverage_candidate_attempt_limit() -> u32 {
    riscv_instruction::fragments::DEFAULT_FRAGMENT_COVERAGE_CANDIDATE_ATTEMPTS
}

fn default_fragment_coverage_no_progress_limit() -> u32 {
    riscv_instruction::fragments::DEFAULT_FRAGMENT_COVERAGE_CANDIDATE_ATTEMPTS
}

fn default_testcase_mem_size() -> u64 {
    64
}

fn default_unaligned_access_required() -> Option<bool> {
    Some(false)
}

fn default_testcase_vector_execution_config() -> riscv_instruction_types::VectorExecutionConfig {
    riscv_instruction_types::VectorExecutionConfig {
        lmul_values: vec![
            riscv_instruction_types::VectorLmul::Mf8,
            riscv_instruction_types::VectorLmul::Mf4,
            riscv_instruction_types::VectorLmul::Mf2,
            riscv_instruction_types::VectorLmul::M1,
            riscv_instruction_types::VectorLmul::M2,
            riscv_instruction_types::VectorLmul::M4,
            riscv_instruction_types::VectorLmul::M8,
        ],
        active_element_count_range: (1, 8),
        vstart_strategies: vec![riscv_instruction_types::VectorStartStrategy::Zero],
        vxrm_values: vec![0, 1, 2, 3],
        vxsat_values: vec![false, true],
        append_vxsat_readback: true,
        index_patterns: vec![
            riscv_instruction_types::VectorIndexPattern::SingleElementZero,
            riscv_instruction_types::VectorIndexPattern::ElementStride,
            riscv_instruction_types::VectorIndexPattern::ReverseElementStride,
        ],
        stride_patterns: vec![
            riscv_instruction_types::VectorStridePattern::SingleElementZero,
            riscv_instruction_types::VectorStridePattern::PositiveElementStride,
            riscv_instruction_types::VectorStridePattern::NegativeElementStride,
        ],
        tail_agnostic_probability: 0.5,
        mask_agnostic_probability: 0.5,
        masked_operation_probability: 0.5,
        mask_patterns: vec![
            riscv_instruction_types::VectorMaskPattern::AllActive,
            riscv_instruction_types::VectorMaskPattern::AllInactive,
            riscv_instruction_types::VectorMaskPattern::SparseAlternating,
            riscv_instruction_types::VectorMaskPattern::DenseAlternating,
        ],
        register_group_relationships: vec![
            riscv_instruction_types::VectorRegisterGroupRelationship::Disjoint,
            riscv_instruction_types::VectorRegisterGroupRelationship::SourcesAlias,
            riscv_instruction_types::VectorRegisterGroupRelationship::SourcesOverlap,
            riscv_instruction_types::VectorRegisterGroupRelationship::AllOperandsAlias,
            riscv_instruction_types::VectorRegisterGroupRelationship::DestinationAliasesSource,
            riscv_instruction_types::VectorRegisterGroupRelationship::DestinationOverlapsLowSource,
            riscv_instruction_types::VectorRegisterGroupRelationship::DestinationOverlapsHighSource,
            riscv_instruction_types::VectorRegisterGroupRelationship::DestinationIsV0,
        ],
        operand_value_patterns: vec![
            riscv_instruction_types::VectorOperandValuePattern::Zero,
            riscv_instruction_types::VectorOperandValuePattern::One,
            riscv_instruction_types::VectorOperandValuePattern::AllOnes,
            riscv_instruction_types::VectorOperandValuePattern::SignedMinimum,
            riscv_instruction_types::VectorOperandValuePattern::SignedMaximum,
            riscv_instruction_types::VectorOperandValuePattern::AlternatingBitsLow,
            riscv_instruction_types::VectorOperandValuePattern::AlternatingBitsHigh,
            riscv_instruction_types::VectorOperandValuePattern::LaneIndex,
            riscv_instruction_types::VectorOperandValuePattern::ReverseLaneIndex,
            riscv_instruction_types::VectorOperandValuePattern::WalkingOne,
            riscv_instruction_types::VectorOperandValuePattern::WalkingZero,
            riscv_instruction_types::VectorOperandValuePattern::SmallSignedCycle,
            riscv_instruction_types::VectorOperandValuePattern::ByteLaneSentinel,
            riscv_instruction_types::VectorOperandValuePattern::CarryPropagation,
            riscv_instruction_types::VectorOperandValuePattern::RoundingTie,
            riscv_instruction_types::VectorOperandValuePattern::RoundingTieMinusOne,
            riscv_instruction_types::VectorOperandValuePattern::RoundingTiePlusOne,
            riscv_instruction_types::VectorOperandValuePattern::RandomBits,
        ],
        // Two private VLEN=128 slices: hart 0 uses 32..47 and hart 1 uses 48..63.
        operand_scratch_memory_address_range: Some((32, 63)),
        ..riscv_instruction_types::VectorExecutionConfig::default()
    }
}

fn default_testcase_random_config() -> RandomConfig {
    RandomConfig {
        isa_profile: riscv_instruction_types::IsaProfile::rv64(),
        memory_access_config: MemoryAccessConfig {
            memory_base_address_range: MemoryAccessConfig::default().memory_base_address_range,
            memory_offset_immediate_range: (0, 16),
            // Keep the default integer roles visually and structurally disjoint:
            // x5-x6 bases, x8-x16 ordinary, x17-x31 record-only.
            memory_base_register_number_ranges: RegisterSegments::single(5, 6),
            address_patterns: vec![
                riscv_instruction_types::MemoryAddressPattern::AlignedInterior,
                riscv_instruction_types::MemoryAddressPattern::AlignedLowest,
                riscv_instruction_types::MemoryAddressPattern::AlignedHighest,
                riscv_instruction_types::MemoryAddressPattern::CacheLineEdge,
                riscv_instruction_types::MemoryAddressPattern::PageEdge,
            ],
            cache_block_size_bytes: None,
        },
        // Instruction-crate defaults intentionally leave SC outcomes unconfigured. Workloads
        // that request Zalrsc must explicitly select their platform-valid scenarios.
        lr_sc_execution_config: riscv_instruction_types::LrScExecutionConfig::default(),
        atomic_execution_config: riscv_instruction_types::AtomicExecutionConfig::default(),
        register_operand_config: RegisterOperandConfig {
            // x0/x1 remain available through explicit architectural roles;
            // they are not random writable operands or helpers.
            integer_register_number_ranges: RegisterSegments::single(8, 16),
            record_only_integer_register_number_ranges: RegisterSegments::single(17, 31),
            floating_point_register_number_ranges: RegisterSegments::single(13, 20),
            vector_register_number_ranges: RegisterSegments::single(0, 31),
        },
        csr_selection_config: CsrSelectionConfig {
            machine_csr_operands_enabled: true,
            ..CsrSelectionConfig::default()
        },
        csr_execution_config: riscv_instruction_types::CsrExecutionConfig::default(),
        scalar_integer_execution_config: riscv_instruction_types::ScalarIntegerExecutionConfig {
            generic_value_patterns:
                riscv_instruction_types::ScalarIntegerValuePattern::ALL.to_vec(),
            division_scenarios: vec![
                riscv_instruction_types::IntegerDivisionScenario::ZeroDividend,
                riscv_instruction_types::IntegerDivisionScenario::ZeroDivisor,
                riscv_instruction_types::IntegerDivisionScenario::EqualNonzero,
                riscv_instruction_types::IntegerDivisionScenario::DividendLessThanDivisor,
                riscv_instruction_types::IntegerDivisionScenario::UnitDivisor,
                riscv_instruction_types::IntegerDivisionScenario::NegativeOneDivisor,
                riscv_instruction_types::IntegerDivisionScenario::ExactMultiple,
                riscv_instruction_types::IntegerDivisionScenario::NonzeroRemainder,
                riscv_instruction_types::IntegerDivisionScenario::OppositeSigns,
                riscv_instruction_types::IntegerDivisionScenario::SignedOverflow,
                riscv_instruction_types::IntegerDivisionScenario::SignedExtremes,
                riscv_instruction_types::IntegerDivisionScenario::UnsignedExtremes,
                riscv_instruction_types::IntegerDivisionScenario::AlternatingBits,
                riscv_instruction_types::IntegerDivisionScenario::WordHighBitsNoise,
            ],
            add_sub_scenarios: vec![
                riscv_instruction_types::IntegerAddSubScenario::ZeroIdentity,
                riscv_instruction_types::IntegerAddSubScenario::EqualNonzero,
                riscv_instruction_types::IntegerAddSubScenario::UnsignedCarryOut,
                riscv_instruction_types::IntegerAddSubScenario::UnsignedBorrow,
                riscv_instruction_types::IntegerAddSubScenario::NoCarryOrBorrow,
                riscv_instruction_types::IntegerAddSubScenario::LongCarryPropagation,
                riscv_instruction_types::IntegerAddSubScenario::LongBorrowPropagation,
                riscv_instruction_types::IntegerAddSubScenario::SignBitTransition,
                riscv_instruction_types::IntegerAddSubScenario::CancellationToZero,
                riscv_instruction_types::IntegerAddSubScenario::SignedPositiveOverflow,
                riscv_instruction_types::IntegerAddSubScenario::SignedNegativeOverflow,
                riscv_instruction_types::IntegerAddSubScenario::AlternatingBits,
                riscv_instruction_types::IntegerAddSubScenario::WordHighBitsNoise,
            ],
            comparison_scenarios: vec![
                riscv_instruction_types::IntegerComparisonScenario::EqualNonzero,
                riscv_instruction_types::IntegerComparisonScenario::LowAscending,
                riscv_instruction_types::IntegerComparisonScenario::LowDescending,
                riscv_instruction_types::IntegerComparisonScenario::SignBitVsZero,
                riscv_instruction_types::IntegerComparisonScenario::ZeroVsSignBit,
                riscv_instruction_types::IntegerComparisonScenario::SignedMaxVsSignedMin,
                riscv_instruction_types::IntegerComparisonScenario::SignedMinVsSignedMax,
                riscv_instruction_types::IntegerComparisonScenario::AlternatingBits,
            ],
            multiply_scenarios: vec![
                riscv_instruction_types::IntegerMultiplyScenario::ZeroProduct,
                riscv_instruction_types::IntegerMultiplyScenario::OneIdentity,
                riscv_instruction_types::IntegerMultiplyScenario::EqualNonzero,
                riscv_instruction_types::IntegerMultiplyScenario::PowerOfTwoCrossTerm,
                riscv_instruction_types::IntegerMultiplyScenario::SignedMinTimesNegativeOne,
                riscv_instruction_types::IntegerMultiplyScenario::SignedMinSquared,
                riscv_instruction_types::IntegerMultiplyScenario::SignedNegativeTimesUnsignedMax,
                riscv_instruction_types::IntegerMultiplyScenario::UnsignedMaxSquared,
                riscv_instruction_types::IntegerMultiplyScenario::AlternatingBits,
                riscv_instruction_types::IntegerMultiplyScenario::WordHighBitsNoise,
            ],
            shift_scenarios: vec![
                riscv_instruction_types::IntegerShiftScenario::ZeroAmountIdentity,
                riscv_instruction_types::IntegerShiftScenario::OneBitBoundary,
                riscv_instruction_types::IntegerShiftScenario::MaximumEffectiveAmount,
                riscv_instruction_types::IntegerShiftScenario::MaskedWidthAmount,
                riscv_instruction_types::IntegerShiftScenario::MaskedWidthPlusOne,
                riscv_instruction_types::IntegerShiftScenario::AllOnesAmount,
                riscv_instruction_types::IntegerShiftScenario::EqualNonzero,
                riscv_instruction_types::IntegerShiftScenario::WordHighBitsNoise,
            ],
            shamt_scenarios: vec![
                riscv_instruction_types::IntegerShamtScenario::ZeroAmountIdentity,
                riscv_instruction_types::IntegerShamtScenario::OneBitBoundary,
                riscv_instruction_types::IntegerShamtScenario::MidpointAmount,
                riscv_instruction_types::IntegerShamtScenario::MaximumAmount,
                riscv_instruction_types::IntegerShamtScenario::AlternatingBits,
                riscv_instruction_types::IntegerShamtScenario::WordHighBitsNoise,
            ],
            shamt_register_scenarios: vec![
                riscv_instruction_types::IntegerShamtRegisterScenario::DistinctSourceDestination,
                riscv_instruction_types::IntegerShamtRegisterScenario::SourceAliasesDestination,
            ],
            bitmanip_scenarios: vec![
                riscv_instruction_types::IntegerBitManipScenario::ZeroBoundary,
                riscv_instruction_types::IntegerBitManipScenario::OnesBoundary,
                riscv_instruction_types::IntegerBitManipScenario::AlternatingBits,
                riscv_instruction_types::IntegerBitManipScenario::EqualNonzero,
                riscv_instruction_types::IntegerBitManipScenario::SignedExtremes,
                riscv_instruction_types::IntegerBitManipScenario::UnsignedExtremes,
                riscv_instruction_types::IntegerBitManipScenario::CarrylessCrossHalf,
                riscv_instruction_types::IntegerBitManipScenario::ConditionalZero,
                riscv_instruction_types::IntegerBitManipScenario::ConditionalNonzero,
                riscv_instruction_types::IntegerBitManipScenario::WordHighBitsNoise,
            ],
            bitmanip_register_scenarios: vec![
                riscv_instruction_types::IntegerBitManipRegisterScenario::AllDistinct,
                riscv_instruction_types::IntegerBitManipRegisterScenario::DestinationAliasesSource1,
                riscv_instruction_types::IntegerBitManipRegisterScenario::DestinationAliasesSource2,
                riscv_instruction_types::IntegerBitManipRegisterScenario::SourcesAliasDestinationDistinct,
                riscv_instruction_types::IntegerBitManipRegisterScenario::AllAlias,
                riscv_instruction_types::IntegerBitManipRegisterScenario::Source1IsZeroRegister,
                riscv_instruction_types::IntegerBitManipRegisterScenario::Source2IsZeroRegister,
            ],
            unary_bitmanip_scenarios: vec![
                riscv_instruction_types::IntegerUnaryBitManipScenario::Zero,
                riscv_instruction_types::IntegerUnaryBitManipScenario::AllOnes,
                riscv_instruction_types::IntegerUnaryBitManipScenario::LeastSignificantOne,
                riscv_instruction_types::IntegerUnaryBitManipScenario::MostSignificantOne,
                riscv_instruction_types::IntegerUnaryBitManipScenario::AlternatingBits,
                riscv_instruction_types::IntegerUnaryBitManipScenario::SparseBytes,
                riscv_instruction_types::IntegerUnaryBitManipScenario::PositiveExtensionBoundary,
                riscv_instruction_types::IntegerUnaryBitManipScenario::NegativeExtensionBoundary,
                riscv_instruction_types::IntegerUnaryBitManipScenario::WordHighBitsNoise,
                riscv_instruction_types::IntegerUnaryBitManipScenario::InterleaveHalves,
            ],
            unary_bitmanip_register_scenarios: vec![
                riscv_instruction_types::IntegerUnaryBitManipRegisterScenario::DistinctSourceDestination,
                riscv_instruction_types::IntegerUnaryBitManipRegisterScenario::SourceAliasesDestination,
                riscv_instruction_types::IntegerUnaryBitManipRegisterScenario::SourceIsZeroRegister,
            ],
            crypto_scenarios: vec![
                riscv_instruction_types::IntegerCryptoScenario::Zero,
                riscv_instruction_types::IntegerCryptoScenario::AllOnes,
                riscv_instruction_types::IntegerCryptoScenario::AlternatingBits,
                riscv_instruction_types::IntegerCryptoScenario::LeastSignificantOne,
                riscv_instruction_types::IntegerCryptoScenario::MostSignificantOne,
                riscv_instruction_types::IntegerCryptoScenario::EqualNonzero,
                riscv_instruction_types::IntegerCryptoScenario::PackHalfwordBoundaries,
                riscv_instruction_types::IntegerCryptoScenario::PackByteBoundaries,
                riscv_instruction_types::IntegerCryptoScenario::XpermIdentity,
                riscv_instruction_types::IntegerCryptoScenario::XpermReverse,
                riscv_instruction_types::IntegerCryptoScenario::XpermOutOfRange,
                riscv_instruction_types::IntegerCryptoScenario::HashKnownPattern,
                riscv_instruction_types::IntegerCryptoScenario::WordHighBitsNoise,
                riscv_instruction_types::IntegerCryptoScenario::Sha512CrossWord,
                riscv_instruction_types::IntegerCryptoScenario::CipherKnownPattern,
                riscv_instruction_types::IntegerCryptoScenario::ByteSelectDistinct,
                riscv_instruction_types::IntegerCryptoScenario::AesKeyScheduleKnownPattern,
            ],
            crypto_register_scenarios: vec![
                riscv_instruction_types::IntegerCryptoRegisterScenario::UnaryDistinctSourceDestination,
                riscv_instruction_types::IntegerCryptoRegisterScenario::UnarySourceAliasesDestination,
                riscv_instruction_types::IntegerCryptoRegisterScenario::UnarySourceIsZeroRegister,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinaryAllDistinct,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinaryDestinationAliasesSource1,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinaryDestinationAliasesSource2,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinarySourcesAliasDestinationDistinct,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinaryAllAlias,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinarySource1IsZeroRegister,
                riscv_instruction_types::IntegerCryptoRegisterScenario::BinarySource2IsZeroRegister,
            ],
            // AES32/SM4 byte selects and AES64KS1I rounds are exact encoded domains. Keep every
            // legal value available to the family adapter; reserved encodings are not clamped or
            // silently replaced by the generator.
            crypto_byte_select_values: vec![0, 1, 2, 3],
            aes_key_schedule_round_numbers: (0..=10).collect(),
        },
        generation_coverage_config:
            riscv_instruction_types::GenerationCoverageConfig::default(),
        // Cross-instruction strategies are opt-in because the default I=20 request does not
        // guarantee that two dependency-safe opcodes survive random selection and filtering.
        // Shipped fuzz experiments enable the strategy with an explicit pattern domain.
        register_dependency_config: riscv_instruction_types::RegisterDependencyConfig::default(),
        // The small library default likewise cannot guarantee two compatible vector targets.
        // Production fuzz configurations opt in explicitly and generation then fails if the
        // requested chain coverage is unavailable.
        vector_register_dependency_config:
            riscv_instruction_types::RegisterDependencyConfig::default(),
        floating_point_execution_config: riscv_instruction_types::FloatingPointExecutionConfig {
            fflags_initial_values: Vec::new(),
            dynamic_rounding_modes: vec![0, 1, 2, 3, 4],
            source_value_patterns: vec![
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveZero,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeZero,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveOne,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeOne,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveInfinity,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeInfinity,
                riscv_instruction_types::ScalarFloatingPointValuePattern::MinSubnormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeMinSubnormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::MaxSubnormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeMaxSubnormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::MinNormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeMinNormal,
                riscv_instruction_types::ScalarFloatingPointValuePattern::MaxFinite,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeMaxFinite,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveHalf,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeHalf,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveTwo,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeTwo,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveOneBelow,
                riscv_instruction_types::ScalarFloatingPointValuePattern::PositiveOneAbove,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeOneTowardZero,
                riscv_instruction_types::ScalarFloatingPointValuePattern::NegativeOneAwayFromZero,
                riscv_instruction_types::ScalarFloatingPointValuePattern::QuietNan,
                riscv_instruction_types::ScalarFloatingPointValuePattern::SignalingNan,
                riscv_instruction_types::ScalarFloatingPointValuePattern::RandomBits,
            ],
            source_nan_payload_patterns: vec![
                riscv_instruction_types::ScalarFloatingPointNanPayloadPattern::Minimum,
                riscv_instruction_types::ScalarFloatingPointNanPayloadPattern::Maximum,
                riscv_instruction_types::ScalarFloatingPointNanPayloadPattern::Alternating,
                riscv_instruction_types::ScalarFloatingPointNanPayloadPattern::Random,
            ],
            source_nan_signs: vec![
                riscv_instruction_types::ScalarFloatingPointNanSign::Positive,
                riscv_instruction_types::ScalarFloatingPointNanSign::Negative,
            ],
            source_boxing_patterns: vec![
                riscv_instruction_types::ScalarFloatingPointBoxingPattern::Valid,
                riscv_instruction_types::ScalarFloatingPointBoxingPattern::InvalidUpperZero,
                riscv_instruction_types::ScalarFloatingPointBoxingPattern::InvalidUpperAlternating,
                riscv_instruction_types::ScalarFloatingPointBoxingPattern::InvalidUpperRandom,
            ],
            // Two private 16-byte slices: hart 0 uses 32..47 and hart 1 uses 48..63.
            source_scratch_memory_address_range: Some((32, 63)),
        },
        control_flow_execution_config: riscv_instruction_types::ControlFlowExecutionConfig::default(
        ),
        instruction_fetch_fault_config:
            riscv_instruction_types::InstructionFetchFaultConfig::default(),
        vector_execution_config: default_testcase_vector_execution_config(),
        table_jump_config: riscv_instruction_types::TableJumpConfig::default(),
        privileged_return_config: riscv_instruction_types::PrivilegedReturnConfig::default(),
        wait_config: riscv_instruction_types::WaitConfig::default(),
        // Preserve a majority high-entropy lane while making generic architectural boundaries
        // common enough to reach individual targets in long mixed-instruction programs.
        edge_case_probability: 0.35,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestCaseConfig {
    #[serde(default = "default_testcase_isa_base")]
    pub isa_base: ISABase,
    #[serde(default = "default_testcase_extension_counts")]
    pub extension_counts: ExtensionCounts,
    /// Controls whether paired fragments emit their request-bounded random
    /// BODY slots. The fixed scene protocol and extension-derived instruction
    /// domain are retained in either mode; `Off` is useful for reproducing the
    /// original fixed-shape baseline.
    #[serde(default = "default_fragment_randomization")]
    pub fragment_randomization: riscv_instruction::fragments::FragmentRandomization,
    /// Optional explicit per-fragment BODY operation budget. When absent,
    /// retain the historical target-count-derived range. The instruction
    /// generator imposes its existing 0..=256 per-fragment hard bound and the
    /// final linked ASM budget remains authoritative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_body_budget_range: Option<riscv_instruction::fragments::InclusiveRange>,
    /// Bounded candidate retries for one scheduler-selected target.
    #[serde(default = "default_fragment_coverage_candidate_attempt_limit")]
    pub fragment_coverage_candidate_attempt_limit: u32,
    /// Stop retrying the selected target after this many consecutive rejected
    /// candidates, even if the overall candidate limit is larger.
    #[serde(default = "default_fragment_coverage_no_progress_limit")]
    pub fragment_coverage_no_progress_limit: u32,
    /// Optional strict multi-opcode target attempt override. None preserves
    /// the legacy target-count-derived 1..=64 attempt policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_target_candidate_attempt_limit: Option<u32>,
    /// Optional strict-target no-progress override. None equals its effective
    /// total attempt bound, preserving legacy candidate/seed order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_target_no_progress_limit: Option<u32>,
    #[serde(default)]
    pub required_instruction_targets: RequiredInstructionTargets,
    #[serde(default)]
    pub required_multihart_family_targets: RequiredMultihartFamilyTargets,
    #[serde(default = "default_testcase_mem_size")]
    pub mem_size: u64,
    /// Give every hart a disjoint runtime memory window of `mem_size` bytes.
    ///
    /// The instruction generator chooses logical addresses in the ordinary
    /// `[0, mem_size)` window. Runtime materialization adds
    /// `hart_id * mem_size` to `BaseAddress` pseudos in both phases and
    /// `mem_range` is enlarged to cover all slices. Keeping this contract
    /// explicit prevents a zero shared-interaction ratio from being mistaken
    /// for a proof that ordinary random addresses cannot overlap.
    #[serde(default)]
    pub private_memory_per_hart: bool,
    #[serde(default)]
    pub float_extension: FloatExtension,
    #[serde(default = "default_unaligned_access_required")]
    pub unaligned_access_required: Option<bool>,
    #[serde(default = "default_testcase_random_config")]
    pub random_config: RandomConfig,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub hart_config: HartConfig,
    /// Explicit optional platform/collector contract; ISA flags alone do not enable it.
    #[serde(default)]
    pub fragment_execution_profile: riscv_instruction::fragments::FragmentExecutionProfile,
    /// Metadata-derived common collectors and fixed environments, checked
    /// again against loaded providers immediately before replay/execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_provider_contract: Option<crate::fragment_provider::FragmentProviderContract>,
}

impl Default for TestCaseConfig {
    fn default() -> Self {
        Self {
            isa_base: default_testcase_isa_base(),
            extension_counts: default_testcase_extension_counts(),
            fragment_randomization: default_fragment_randomization(),
            fragment_body_budget_range: None,
            fragment_coverage_candidate_attempt_limit:
                default_fragment_coverage_candidate_attempt_limit(),
            fragment_coverage_no_progress_limit:
                default_fragment_coverage_no_progress_limit(),
            required_target_candidate_attempt_limit: None,
            required_target_no_progress_limit: None,
            required_instruction_targets: RequiredInstructionTargets::new(),
            required_multihart_family_targets: RequiredMultihartFamilyTargets::new(),
            mem_size: default_testcase_mem_size(),
            private_memory_per_hart: false,
            float_extension: FloatExtension::default(),
            unaligned_access_required: default_unaligned_access_required(),
            random_config: default_testcase_random_config(),
            seed: None,
            hart_config: HartConfig::default(),
            fragment_execution_profile: Default::default(),
            fragment_provider_contract: None,
        }
    }
}

impl TestCaseConfig {
    pub fn hart_count(&self) -> u32 {
        self.hart_config.hart_count()
    }

    pub fn is_multihart(&self) -> bool {
        self.hart_config.is_multihart()
    }

    pub fn multicore_sync_config(&self) -> Option<&MulticoreSyncConfig> {
        self.hart_config.sync_config()
    }

    /// Return the mapped memory size required by the runtime materializer.
    ///
    /// A private multi-hart testcase owns one logical window per hart.  The
    /// checked multiplication is deliberately kept in the testcase contract
    /// so generation, rendering, and artifact reporting cannot silently use
    /// different overflow behaviour.
    pub fn effective_memory_size_bytes(&self) -> Result<u64, crate::GenerationError> {
        if !self.private_memory_per_hart || self.hart_count() <= 1 {
            return Ok(self.mem_size);
        }
        self.mem_size
            .checked_mul(u64::from(self.hart_count()))
            .ok_or(crate::GenerationError::MulticoreMemoryWindowOverflow {
                mem_size: self.mem_size,
                hart_count: self.hart_count(),
            })
    }

    /// Return the per-hart runtime stride for ordinary target memory bases.
    pub fn private_memory_stride_bytes(&self) -> u64 {
        if self.private_memory_per_hart && self.hart_count() > 1 {
            self.mem_size
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HartPhase {
    Init,
    Test,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct HartProgram {
    pub hart_id: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub init: Vec<InstructionSequence<RiscvInstruction>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test: Vec<InstructionSequence<RiscvInstruction>>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub shared_init_sequence_indices: BTreeSet<usize>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub shared_test_sequence_indices: BTreeSet<usize>,
}

impl HartProgram {
    pub fn sequences(&self, phase: HartPhase) -> &[InstructionSequence<RiscvInstruction>] {
        match phase {
            HartPhase::Init => &self.init,
            HartPhase::Test => &self.test,
        }
    }

    pub fn sequences_mut(
        &mut self,
        phase: HartPhase,
    ) -> &mut Vec<InstructionSequence<RiscvInstruction>> {
        match phase {
            HartPhase::Init => &mut self.init,
            HartPhase::Test => &mut self.test,
        }
    }

    pub fn shared_sequence_indices(&self, phase: HartPhase) -> &BTreeSet<usize> {
        match phase {
            HartPhase::Init => &self.shared_init_sequence_indices,
            HartPhase::Test => &self.shared_test_sequence_indices,
        }
    }

    pub fn shared_sequence_indices_mut(&mut self, phase: HartPhase) -> &mut BTreeSet<usize> {
        match phase {
            HartPhase::Init => &mut self.shared_init_sequence_indices,
            HartPhase::Test => &mut self.shared_test_sequence_indices,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedTestCase {
    pub config: TestCaseConfig,
    pub harts: Vec<HartProgram>,
    // BTreeMap: serialized key order must be deterministic across processes
    // (HashMap iteration order is per-process randomized, which made
    // testcase.json bytes differ between runs of the same seed).
    pub mem_range: BTreeMap<String, (u64, u64)>,
    pub extensions: IsaExtensions,
    pub multihart_sequence_plan: Option<riscv_instruction_types::MultihartSequencePlan>,
}

/// Metadata returned when a sealed fragment testcase is regenerated with a
/// smaller randomized BODY budget while preserving a caller's failure
/// predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentBodyBudgetReductionMetadata {
    /// Inclusive BODY operation range recorded by the returned fragment
    /// generator request.
    pub body_length_min: u64,
    pub body_length_max: u64,
    /// Effective randomized operation budget. This is zero when randomization
    /// is disabled, even if the persisted request retains a positive range.
    pub reduced_budget: u64,
    /// Number of lower-budget candidate compositions attempted.
    pub candidate_attempts: usize,
    /// Candidates rejected by the fragment composer before predicate
    /// evaluation, usually because the fixed focused shape could not be
    /// composed under the unchanged request constraints.
    pub composition_rejections: usize,
}

/// Metadata returned when only one B2 shared-table reader is shortened by
/// removing complete paired read/consumer iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentSharedTableReadReductionMetadata {
    pub owner_instance_id: u64,
    pub original_body_length: usize,
    pub reduced_body_length: usize,
    pub original_iteration_span_count: usize,
    pub reduced_iteration_span_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the S15-only V28 auxiliary BODY reducer. The
/// protected retry/readback core remains fixed while the prelude and
/// post-readback consumer chains are recomposed at a lower independent budget.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS15LrscAuxiliaryReductionMetadata {
    pub owner_instance_id: u64,
    pub original_auxiliary_budget: usize,
    pub reduced_auxiliary_budget: usize,
    pub protected_retry_unit_count: usize,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the owner-local S15 reducer that removes only whole
/// successful reservation/readback units.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS15LrscRetryReductionMetadata {
    pub owner_instance_id: u64,
    pub original_retry_unit_count: usize,
    pub reduced_retry_unit_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S18 leaf-PTE lifecycle reducer.
/// The complete PTE publication, targeted invalidation, translated consumers,
/// and pre-DONE restore lifecycle stay fixed while optional BODY work shrinks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS18LeafPteReductionMetadata {
    pub owner_instance_id: u64,
    pub body_length_min: u64,
    pub body_length_max: u64,
    pub reduced_budget: u64,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S19 expected-fault recovery
/// reducer. Its fixed exception/resume and page-table restoration lifecycle
/// remain in place while optional recovery BODY sites shrink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS19ExpectedFaultReductionMetadata {
    pub owner_instance_id: u64,
    pub body_length_min: u64,
    pub body_length_max: u64,
    pub reduced_budget: u64,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S20 CMO/image preservation
/// reducer. Its initialized byte image, CMO/fence envelope, publication and
/// peer snapshot remain intact while randomized update chains shrink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS20CmoRelationReductionMetadata {
    pub owner_instance_id: u64,
    pub original_owner_body_length: usize,
    pub reduced_owner_body_length: usize,
    /// Unchanged request-wide BODY range; S20 reduction no longer edits it.
    pub body_length_min: u64,
    pub body_length_max: u64,
    /// Retained owner-local BODY iteration count.
    pub reduced_budget: u64,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S01 byte-lane reducer. Both
/// harts retain all owned byte lanes, the paired publication/poll JOIN and
/// their post-JOIN full-word consumer while repeated lane iterations shrink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS01ByteLaneReductionMetadata {
    pub owner_instance_id: u64,
    pub body_length_min: u64,
    pub body_length_max: u64,
    pub reduced_budget: u64,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub original_lane_iteration_count: usize,
    pub reduced_lane_iteration_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S02 store-merge reducer. A
/// candidate removes only complete optional paired iterations after the
/// fixed first merge, while preserving each retained byte-source/readback
/// relation and the surrounding sealed core. The request-wide BODY ceiling
/// remains unchanged; `reduced_budget` is the retained owner iteration count.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS02StoreMergeReductionMetadata {
    pub owner_instance_id: u64,
    pub body_length_min: u64,
    pub body_length_max: u64,
    pub reduced_budget: u64,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata for request-budget reduction of the paired S13/PPO12 proof
/// relation. The publication, poll, dependent Z store/readback and Data-load
/// consumer remain sealed while only the randomized producer/consumer work
/// is recomposed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS13Ppo12ReductionMetadata {
    pub relation_count: usize,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub reduced_budget: u64,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the per-instance S06 reducer. Only complete paired
/// tail pressure iterations in the selected false-sharing scene are removed;
/// its request-wide random BODY budget and other fragments remain unchanged.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS06FalseSharingReductionMetadata {
    pub owner_instance_id: u64,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the per-instance S07 known-image reducer. Only
/// complete paired tail iterations of the selected stable-update instance
/// are removed; the shared-byte image and all other fragment instances stay
/// fixed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS07KnownImageReductionMetadata {
    pub owner_instance_id: u64,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the S21 FP-rounding target-prefix reducer. The
/// terminal typed FP target/conversion/GPR-consumer relation is retained on
/// both harts while only the selected instance's earlier target prefix shrinks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS21FpRoundingReductionMetadata {
    pub owner_instance_id: u64,
    pub original_target_count: usize,
    pub reduced_target_count: usize,
    pub original_terminal_relation_sites: usize,
    pub reduced_terminal_relation_sites: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the B3 owner-local runtime-init consumer reducer.
/// Stable-update and memory events remain fixed; only the recursive ordinary
/// GPR consumer prefix is shortened.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentB3RuntimeInitInvariantReductionMetadata {
    pub owner_instance_id: u64,
    pub original_consumer_budget: usize,
    pub reduced_consumer_budget: usize,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata for shortening any typed B3 stable-update result-consumer span.
pub type FragmentB3StableUpdateConsumerReductionMetadata =
    FragmentB3RuntimeInitInvariantReductionMetadata;

/// Metadata returned by the S22 owner-local vector consumer-tail reducer.
/// The vector probe, complete V15 byte relation and state restoration remain
/// fixed while only post-restore GPR consumers are removed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS22VectorFrozenConsumerReductionMetadata {
    pub owner_instance_id: u64,
    pub original_consumer_budget: usize,
    pub reduced_consumer_budget: usize,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the S05 split/cross-page access reducer. Only
/// complete paired tail iterations in the selected private-memory instance
/// are removed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS05AccessReductionMetadata {
    pub owner_instance_id: u64,
    pub variant: String,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata for S04 reduction. Only complete paired static-alias iterations
/// are removed, with the VA/PA mapping and retained reads-from consumers
/// revalidated in the sealed manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS04StaticAliasReductionMetadata {
    pub owner_instance_id: u64,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

    /// Metadata returned when one owner-local randomized BODY is shortened.
    /// The request-wide BODY range and every peer instance remain fixed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentOwnerRandomBodyReductionMetadata {
    pub owner_instance_id: u64,
    pub shape: String,
    pub original_body_length: usize,
    pub reduced_body_length: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned when an ordinary B1 private-memory-mix owner is reduced
/// by complete access iterations with its original INIT plan retained.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentB1PrivateMemoryMixReductionMetadata {
    pub owner_instance_id: u64,
    pub original_body_length: usize,
    pub reduced_body_length: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned by the relation-aware S03 forwarding-guard reducer.
/// Guard INIT bytes and fixed guard-load consumers remain exact while the
/// randomized write-area iteration prefix shrinks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentS03ForwardingGuardReductionMetadata {
    pub owner_instance_id: u64,
    pub body_length_min: u64,
    pub body_length_max: u64,
    pub reduced_budget: u64,
    pub original_linked_site_count: usize,
    pub reduced_linked_site_count: usize,
    pub original_iteration_count: usize,
    pub reduced_iteration_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned when complete paired tail access units are removed from
/// one focused B1 AddressLate instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FragmentB1AddressLateReductionMetadata {
    pub owner_instance_id: u64,
    pub original_access_unit_count: usize,
    pub reduced_access_unit_count: usize,
    pub original_random_body_site_count: usize,
    pub reduced_random_body_site_count: usize,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
    pub relation_rejections: usize,
}

/// Metadata returned when a request-focused ALU producer/target/consumer
/// component is reduced through the sealed fragment composer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FragmentAluChainReductionMetadata {
    pub focused_opcode: String,
    pub original_chain_site_count: usize,
    pub reduced_chain_site_count: usize,
    pub reduced_budget: u64,
    pub candidate_attempts: usize,
    pub composition_rejections: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HartLayoutError {
    #[error(
        "multi-hart testcase config requires hart_count in 2..={max_hart_count}, found {hart_count}"
    )]
    InvalidConfiguredHartCount {
        hart_count: u32,
        max_hart_count: u32,
    },
    #[error(
        "testcase config declares {configured_hart_count} hart(s), but persisted testcase contains {persisted_hart_count} hart program(s)"
    )]
    HartCountMismatch {
        configured_hart_count: u32,
        persisted_hart_count: usize,
    },
    #[error(
        "persisted testcase hart slot {slot} must have canonical hart_id {expected_hart_id}, found {actual_hart_id}"
    )]
    NonCanonicalHartId {
        slot: usize,
        expected_hart_id: u32,
        actual_hart_id: u32,
    },
    #[error(
        "persisted multihart sequence plan declares {planned_hart_count} hart(s), but testcase config declares {configured_hart_count}"
    )]
    SequencePlanHartCountMismatch {
        configured_hart_count: u32,
        planned_hart_count: u32,
    },
    #[error(
        "persisted memory range for implementation `{impl_ref}` is reversed: start 0x{start:x} > end 0x{end:x}"
    )]
    ReversedMemoryRange {
        impl_ref: String,
        start: u64,
        end: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedTestCase {
    pub config: TestCaseConfig,
    pub harts: Vec<HartProgram>,
    pub mem_range: BTreeMap<String, (u64, u64)>,
    pub extensions: IsaExtensions,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multihart_sequence_plan: Option<riscv_instruction_types::MultihartSequencePlan>,
}

impl Serialize for GeneratedTestCase {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        PersistedTestCase {
            config: self.config.clone(),
            harts: self.harts.clone(),
            mem_range: self.mem_range.clone(),
            extensions: self.extensions.clone(),
            multihart_sequence_plan: self.multihart_sequence_plan.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GeneratedTestCase {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let persisted = PersistedTestCase::deserialize(deserializer)?;
        let testcase = Self {
            config: persisted.config,
            harts: persisted.harts,
            mem_range: persisted.mem_range,
            extensions: persisted.extensions,
            multihart_sequence_plan: persisted.multihart_sequence_plan,
        };
        testcase.validate_hart_layout().map_err(D::Error::custom)?;
        Ok(testcase)
    }
}

fn structured_to_phase_sequences(
    program: &StructuredTestInstructions,
) -> Vec<(Vec<InstructionSequence<RiscvInstruction>>, BTreeSet<usize>)> {
    program
        .harts
        .iter()
        .enumerate()
        .map(|(hart_idx, hart)| {
            let shared_flat = program
                .shared_base_address_indices
                .get(hart_idx)
                .cloned()
                .unwrap_or_default();
            let mut sequences = Vec::with_capacity(hart.len());
            let mut shared_sequences = BTreeSet::new();
            for (inst_idx, instruction) in hart.iter().cloned().enumerate() {
                sequences.push(InstructionSequence::new(instruction));
                if shared_flat.contains(&inst_idx) {
                    shared_sequences.insert(inst_idx);
                }
            }
            (sequences, shared_sequences)
        })
        .collect()
}

fn empty_hart_program(hart_id: u32) -> HartProgram {
    HartProgram {
        hart_id,
        init: Vec::new(),
        test: Vec::new(),
        shared_init_sequence_indices: BTreeSet::new(),
        shared_test_sequence_indices: BTreeSet::new(),
    }
}

fn ensure_hart_program_count(harts: &mut Vec<HartProgram>, hart_count: usize) {
    while harts.len() < hart_count {
        harts.push(empty_hart_program(harts.len() as u32));
    }
}

fn apply_phase_program(
    harts: &mut Vec<HartProgram>,
    phase: HartPhase,
    program: &StructuredTestInstructions,
) {
    let phase_harts = structured_to_phase_sequences(program);
    let hart_count = harts.len().max(phase_harts.len());
    ensure_hart_program_count(harts, hart_count);
    for (hart_idx, hart) in harts.iter_mut().enumerate().take(hart_count) {
        let (sequences, shared_sequences) = phase_harts
            .get(hart_idx)
            .cloned()
            .unwrap_or_else(|| (Vec::new(), BTreeSet::new()));
        *hart.sequences_mut(phase) = sequences;
        *hart.shared_sequence_indices_mut(phase) = shared_sequences;
    }
}

fn merge_hart_payloads<T>(
    init: Vec<(u32, Vec<T>)>,
    test: Vec<(u32, Vec<T>)>,
) -> Vec<(u32, Vec<T>)> {
    init.into_iter()
        .zip(test)
        .map(
            |((hart_id, mut init_values), (test_hart_id, test_values))| {
                debug_assert_eq!(hart_id, test_hart_id);
                init_values.extend(test_values);
                (hart_id, init_values)
            },
        )
        .collect()
}

fn phase_traceable_len(harts: &[HartProgram], phase: HartPhase) -> usize {
    harts
        .iter()
        .flat_map(|hart| hart.sequences(phase))
        .map(sequence_traceable_len)
        .sum()
}

fn phase_traceable_entry_at(
    harts: &[HartProgram],
    phase: HartPhase,
    traceable_index: usize,
) -> Option<RiscvInstruction> {
    let mut current = 0usize;
    for hart in harts {
        for sequence in hart.sequences(phase) {
            if let Some(entry) =
                sequence_traceable_entry_at(sequence, traceable_index, &mut current)
            {
                return Some(entry);
            }
        }
    }
    None
}

fn phase_rendered_pairs_per_hart(
    harts: &[HartProgram],
    phase: HartPhase,
    impl_ref: &str,
    mem_range: &BTreeMap<String, (u64, u64)>,
    config: &TestCaseConfig,
) -> Result<RenderedPairsPerHart, String> {
    Ok(
        materialized_phase_sequences_per_hart_for_impl(harts, phase, impl_ref, mem_range, config)?
            .into_iter()
            .map(|(hart_id, sequences)| {
                let rendered = sequences
                    .iter()
                    .flat_map(rendered_pairs_for_sequence)
                    .collect::<Vec<_>>();
                (hart_id, rendered)
            })
            .collect(),
    )
}

fn materialized_phase_sequences_per_hart_for_impl(
    harts: &[HartProgram],
    phase: HartPhase,
    impl_ref: &str,
    mem_range: &BTreeMap<String, (u64, u64)>,
    config: &TestCaseConfig,
) -> Result<TypedSequencesPerHart, String> {
    let (start, _end) = mem_range
        .get(impl_ref)
        .copied()
        .ok_or_else(|| format!("mem_range missing implementation {impl_ref}"))?;
    let shared_offset = i64::try_from(start)
        .map_err(|_| format!("provider memory start 0x{start:x} exceeds signed runtime range"))?;

    harts
        .iter()
        .map(|hart| {
            Ok((
                hart.hart_id,
                materialize_hart_sequences_for_runtime(hart, phase, shared_offset, config)?,
            ))
        })
        .collect()
}

fn materialize_hart_sequences_for_runtime(
    hart: &HartProgram,
    phase: HartPhase,
    shared_offset: i64,
    config: &TestCaseConfig,
) -> Result<Vec<InstructionSequence<RiscvInstruction>>, String> {
    let private_stride = config.private_memory_stride_bytes();
    let private_hart_offset = if private_stride != 0 {
        private_stride
            .checked_mul(u64::from(hart.hart_id))
            .ok_or_else(|| {
                format!(
                    "private memory offset overflow for hart {} and stride {}",
                    hart.hart_id, private_stride
                )
            })?
    } else {
        0
    };
    let private_hart_offset = i64::try_from(private_hart_offset).map_err(|_| {
        format!(
            "private memory offset for hart {} exceeds signed runtime range",
            hart.hart_id
        )
    })?;
    let sequences = hart
        .sequences(phase)
        .iter()
        .map(|sequence| {
            let mut sequence = sequence.clone();
            for instruction in sequence
                .pre_instructions
                .iter_mut()
                .chain(std::iter::once(&mut sequence.instruction))
                .chain(sequence.post_instructions.iter_mut())
            {
                reoffset_instruction_for_runtime(
                    instruction,
                    shared_offset,
                    private_hart_offset,
                    hart.hart_id,
                )?;
            }
            Ok(sequence)
        })
        .collect::<Result<Vec<_>, String>>()?;

    Ok(sequences)
}

fn reoffset_instruction_for_runtime(
    instruction: &mut RiscvInstruction,
    shared_offset: i64,
    private_hart_offset: i64,
    hart_id: u32,
) -> Result<(), String> {
    if let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
        immediate, purpose, ..
    }) = instruction
    {
        let purpose_offset = match purpose {
            riscv_instruction_types::LoadImmediatePurpose::BaseAddress => shared_offset
                .checked_add(private_hart_offset)
                .ok_or_else(|| "provider/private memory base offset overflow".to_string())?,
            riscv_instruction_types::LoadImmediatePurpose::FloatingPointSourceAddress => {
                shared_offset
                    .checked_add(i64::from(hart_id).checked_mul(16).ok_or_else(|| {
                        "floating-point source address hart offset overflow".to_string()
                    })?)
                    .ok_or_else(|| "floating-point source address offset overflow".to_string())?
            }
            riscv_instruction_types::LoadImmediatePurpose::VectorOperandSourceAddress {
                hart_stride_bytes,
            } => shared_offset
                .checked_add(
                    i64::from(hart_id)
                        .checked_mul(i64::from(*hart_stride_bytes))
                        .ok_or_else(|| "vector source address hart offset overflow".to_string())?,
                )
                .ok_or_else(|| "vector source address offset overflow".to_string())?,
            riscv_instruction_types::LoadImmediatePurpose::CsrValue
            | riscv_instruction_types::LoadImmediatePurpose::CsrOperandValue { .. }
            | riscv_instruction_types::LoadImmediatePurpose::CsrPureReadSeed { .. }
            | riscv_instruction_types::LoadImmediatePurpose::MultihartInitializationBoundary {
                ..
            }
            | riscv_instruction_types::LoadImmediatePurpose::LrScRetryCounter { .. }
            | riscv_instruction_types::LoadImmediatePurpose::Generic => return Ok(()),
        };
        let next = immediate
            .as_i64()
            .checked_add(purpose_offset)
            .ok_or_else(|| "runtime LoadImmediate relocation overflow".to_string())?;
        *immediate = match immediate {
            riscv_instruction_types::XLenImmediate::X32(_) => {
                riscv_instruction_types::XLenImmediate::X32(next as i32)
            }
            riscv_instruction_types::XLenImmediate::X64(_) => {
                riscv_instruction_types::XLenImmediate::X64(next)
            }
        };
    }
    Ok(())
}

impl GeneratedTestCase {
    /// Validate the exact persisted/runtime hart identity contract.
    ///
    /// Hart programs are positional at provider boundaries, so a valid
    /// testcase contains exactly the configured number of harts in canonical
    /// `0..hart_count` order.  No caller may fill holes, discard extra harts,
    /// reorder ids, or reduce an unsupported N-hart testcase to two harts.
    pub fn validate_hart_layout(&self) -> Result<(), HartLayoutError> {
        // `mem_range` is an inclusive interval and is consumed directly by
        // the comparison environment after replay.  Without this check a
        // hand-edited/reduced testcase can serialize a reversed range and
        // only fail much later as an opaque execution/evidence error.
        if let Some((impl_ref, &(start, end))) =
            self.mem_range.iter().find(|(_, (start, end))| start > end)
        {
            return Err(HartLayoutError::ReversedMemoryRange {
                impl_ref: impl_ref.clone(),
                start,
                end,
            });
        }

        let configured_hart_count = self.config.hart_count();
        if let HartConfig::Multi { hart_count, .. } = &self.config.hart_config {
            if !(2..=MulticoreSyncConfig::MAX_HART_COUNT).contains(hart_count) {
                return Err(HartLayoutError::InvalidConfiguredHartCount {
                    hart_count: *hart_count,
                    max_hart_count: MulticoreSyncConfig::MAX_HART_COUNT,
                });
            }
        }

        if self.harts.len() != configured_hart_count as usize {
            return Err(HartLayoutError::HartCountMismatch {
                configured_hart_count,
                persisted_hart_count: self.harts.len(),
            });
        }

        for (slot, hart) in self.harts.iter().enumerate() {
            let expected_hart_id = slot as u32;
            if hart.hart_id != expected_hart_id {
                return Err(HartLayoutError::NonCanonicalHartId {
                    slot,
                    expected_hart_id,
                    actual_hart_id: hart.hart_id,
                });
            }
        }

        if let Some(plan) = &self.multihart_sequence_plan {
            if plan.hart_count != configured_hart_count {
                return Err(HartLayoutError::SequencePlanHartCountMismatch {
                    configured_hart_count,
                    planned_hart_count: plan.hart_count,
                });
            }
        }

        Ok(())
    }

    pub fn impl_refs(&self) -> Vec<String> {
        self.mem_range
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn init_program(&self) -> StructuredTestInstructions {
        StructuredTestInstructions::from_hart_programs(&self.harts, HartPhase::Init)
    }

    pub fn test_program(&self) -> StructuredTestInstructions {
        StructuredTestInstructions::from_hart_programs(&self.harts, HartPhase::Test)
    }

    pub fn set_init_program(&mut self, program: StructuredTestInstructions) {
        self.replace_phase_program(HartPhase::Init, program);
    }

    pub fn set_test_program(&mut self, program: StructuredTestInstructions) {
        self.replace_phase_program(HartPhase::Test, program);
    }

    pub fn push_test_instruction_to_hart(
        &mut self,
        hart_idx: usize,
        instruction: RiscvInstruction,
    ) {
        self.ensure_hart(hart_idx);
        self.harts[hart_idx]
            .test
            .push(InstructionSequence::new(instruction));
    }

    pub fn push_test_pseudo_to_hart(&mut self, hart_idx: usize, pseudo: PseudoInstruction) {
        self.push_test_instruction_to_hart(hart_idx, pseudo.into());
    }

    pub fn hart_for_test_index(&self, target_test_index: usize) -> Option<u32> {
        let mut current = 0usize;
        for hart in &self.harts {
            for sequence in &hart.test {
                let seq_len = sequence_traceable_len(sequence);
                if target_test_index < current + seq_len {
                    return Some(hart.hart_id);
                }
                current += seq_len;
            }
        }
        None
    }

    fn ensure_hart(&mut self, hart_idx: usize) {
        ensure_hart_program_count(&mut self.harts, hart_idx + 1);
    }

    /// Build an exact old-slot to new-slot map for a caller that replaces the
    /// test sequence vectors directly.  Comparison effects are tied to the
    /// structural sequence slot, so retaining a plan is only sound when the
    /// replacement contains the same sequence object.  Prefer the same slot
    /// when it is unchanged; otherwise accept a unique structural match.  An
    /// ambiguous duplicate is intentionally left unmapped and its effect is
    /// dropped by `reduced_comparison_plan` instead of being attached to an
    /// arbitrary instruction.
    fn exact_test_sequence_slot_remap(
        &self,
        replacement_harts: &[HartProgram],
    ) -> BTreeMap<u32, BTreeMap<usize, usize>> {
        let mut remapped = BTreeMap::new();
        for original in &self.harts {
            let Some(replacement) = replacement_harts
                .iter()
                .find(|hart| hart.hart_id == original.hart_id)
            else {
                continue;
            };
            let mut used_new_slots = BTreeSet::new();
            let mut slots = BTreeMap::new();
            for (old_slot, old_sequence) in original.test.iter().enumerate() {
                if replacement
                    .test
                    .get(old_slot)
                    .is_some_and(|candidate| candidate == old_sequence)
                    && used_new_slots.insert(old_slot)
                {
                    slots.insert(old_slot, old_slot);
                    continue;
                }

                let candidates = replacement
                    .test
                    .iter()
                    .enumerate()
                    .filter(|(new_slot, candidate)| {
                        !used_new_slots.contains(new_slot) && *candidate == old_sequence
                    })
                    .map(|(new_slot, _)| new_slot)
                    .collect::<Vec<_>>();
                if candidates.len() == 1 {
                    let new_slot = candidates[0];
                    used_new_slots.insert(new_slot);
                    slots.insert(old_slot, new_slot);
                }
            }
            if !slots.is_empty() {
                remapped.insert(original.hart_id, slots);
            }
        }
        remapped
    }

    fn replace_phase_program(&mut self, phase: HartPhase, program: StructuredTestInstructions) {
        apply_phase_program(&mut self.harts, phase, &program);
        if phase == HartPhase::Test {
            self.multihart_sequence_plan = None;
        }
    }

    pub fn with_test_sequences_by_hart(
        &self,
        mut sequences_by_hart: BTreeMap<u32, Vec<InstructionSequence<RiscvInstruction>>>,
    ) -> Self {
        // This API historically cleared the complete multihart plan.  That
        // made reducer-produced replay cases silently lose exact relocation
        // effects (notably ordinary `lla`) even when the target sequence was
        // retained unchanged.  Construct the candidate vectors first, derive
        // only exact structural mappings, and let the same conservative plan
        // remapper used by `without_test_indices` retain what is provably
        // valid.
        let mut replacement_harts = self.harts.clone();
        if let Some(max_hart_id) = sequences_by_hart.keys().copied().max() {
            ensure_hart_program_count(&mut replacement_harts, max_hart_id as usize + 1);
        }
        for hart in &mut replacement_harts {
            hart.test = sequences_by_hart.remove(&hart.hart_id).unwrap_or_default();
            hart.shared_test_sequence_indices.clear();
        }
        let remapped_slots = self.exact_test_sequence_slot_remap(&replacement_harts);
        self.with_remapped_test_sequences_by_hart(
            replacement_harts
                .into_iter()
                .map(|hart| (hart.hart_id, hart.test))
                .collect(),
            &remapped_slots,
        )
    }

    /// Replace test sequences while preserving only comparison metadata whose
    /// original slots have an explicit, exact mapping into the replacement.
    /// Newly inserted sequences carry no generator comparison semantics.
    pub fn with_remapped_test_sequences_by_hart(
        &self,
        mut sequences_by_hart: BTreeMap<u32, Vec<InstructionSequence<RiscvInstruction>>>,
        remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
    ) -> Self {
        // A sealed fragment program has no arbitrary instruction spans to cut.
        // Its contract lives in the per-instance manifest, so any generic
        // rewrite would leave a case the persisted record no longer describes.
        // There is no way for this API to express a legal fragment edit, so it
        // returns the input unchanged instead of emitting a case whose
        // certificate no longer holds.
        if self
            .multihart_sequence_plan
            .as_ref()
            .is_some_and(|plan| plan.fragment_plan.is_some())
        {
            return self.clone();
        }
        let mut updated = self.clone();
        if let Some(max_hart_id) = sequences_by_hart.keys().copied().max() {
            updated.ensure_hart(max_hart_id as usize);
        }
        for hart in &mut updated.harts {
            hart.test = sequences_by_hart.remove(&hart.hart_id).unwrap_or_default();
            hart.shared_test_sequence_indices = self
                .harts
                .iter()
                .find(|original| original.hart_id == hart.hart_id)
                .into_iter()
                .flat_map(|original| original.shared_test_sequence_indices.iter())
                .filter_map(|slot| {
                    remapped_slots
                        .get(&hart.hart_id)
                        .and_then(|slots| slots.get(slot))
                        .copied()
                })
                .collect();
        }
        preserve_execution_progress_directives(&self.harts, &mut updated.harts);
        updated.multihart_sequence_plan = remap_plan_for_reduced_case(
            self.multihart_sequence_plan.as_ref(),
            remapped_slots,
            &updated,
        );
        synchronize_execution_progress_metadata(
            &mut updated.harts,
            &mut updated.multihart_sequence_plan,
        );
        updated
    }

    pub fn with_test_sequences_per_hart(&self, sequences_per_hart: TypedSequencesPerHart) -> Self {
        self.with_test_sequences_by_hart(sequences_per_hart.into_iter().collect())
    }

    /// Reestablish comparable data inputs after generation or structural edits.
    /// Existing instruction identities and comparison witnesses are mapped
    /// exactly across inserted typed seeds. Callers retaining a target index
    /// must translate it with the returned old-to-new traceable index map.
    /// Unmodified persisted replay cases are intentionally not rewritten.
    pub fn repair_multihart_address_data_aliases(&mut self) -> BTreeMap<usize, usize> {
        let original = test_instruction_locations(&self.harts);
        // The same provider-relative address can leak into ordinary data in a
        // single-hart stream; there is no peer required for this repair. Keep
        // the historical method name for persisted callers, but apply the
        // typed address/data pass to every non-empty topology.
        if self.harts.is_empty() {
            return original.values().map(|index| (*index, *index)).collect();
        }
        let xlen = match self.config.isa_base {
            ISABase::Rv32 => riscv_instruction_types::XLen::X32,
            ISABase::Rv64 => riscv_instruction_types::XLen::X64,
        };
        let mut locations = BTreeMap::new();
        for hart in &mut self.harts {
            locations.extend(
                riscv_instruction::multihart::repair_instruction_stream_address_data_aliases(
                    &mut hart.test,
                    &hart.init,
                    hart.hart_id,
                    xlen,
                )
                .expect("typed address repair only seeds validated integer-register operands"),
            );
        }
        let updated = test_instruction_locations(&self.harts);
        let indices = original
            .into_iter()
            .map(|(location, old_index)| {
                let repaired_location = locations
                    .get(&location)
                    .expect("address repair preserves every original traceable instruction");
                let new_index = updated
                    .get(repaired_location)
                    .expect("repaired instruction has a traceable testcase position");
                (old_index, *new_index)
            })
            .collect();
        if let Some(plan) = &mut self.multihart_sequence_plan {
            let remap = |location| locations.get(&location).copied();
            for record in &mut plan.comparison_effects {
                record.location = remap(record.location)
                    .expect("retained effect refers to an original traceable instruction");
                remap_comparison_effect_witnesses(&mut record.effect, &remap)
                    .expect("address repair preserves every retained comparison witness");
            }
            for record in &mut plan.local_lr_sc_retry_protocols {
                for location in [
                    &mut record.counter_initialization_location,
                    &mut record.status_location,
                    &mut record.counter_decrement_location,
                    &mut record.timeout_witness_location,
                ] {
                    *location = remap(*location)
                        .expect("address repair preserves local LR/SC protocol locations");
                }
            }
        }
        synchronize_execution_progress_metadata(&mut self.harts, &mut self.multihart_sequence_plan);
        indices
    }

    fn materialized_phase_sequences_per_hart(
        &self,
        phase: HartPhase,
        impl_ref: &str,
    ) -> Result<TypedSequencesPerHart, String> {
        crate::generation_policy::validate_local_lr_sc_retry_contract(self)
            .map_err(|error| error.to_string())?;
        materialized_phase_sequences_per_hart_for_impl(
            &self.harts,
            phase,
            impl_ref,
            &self.mem_range,
            &self.config,
        )
    }

    pub fn combined_rendered_lines_of(&self, impl_ref: &str) -> Option<Vec<String>> {
        Some(
            self.combined_rendered_pairs_per_hart_of(impl_ref)?
                .into_iter()
                .flat_map(|(_, pairs)| pairs.into_iter().map(|(line, _)| line))
                .collect(),
        )
    }

    pub fn combined_rendered_pairs_per_hart_of(
        &self,
        impl_ref: &str,
    ) -> Option<RenderedPairsPerHart> {
        crate::generation_policy::validate_local_lr_sc_retry_contract(self).ok()?;
        let init = phase_rendered_pairs_per_hart(
            &self.harts,
            HartPhase::Init,
            impl_ref,
            &self.mem_range,
            &self.config,
        )
        .ok()?;
        let test = phase_rendered_pairs_per_hart(
            &self.harts,
            HartPhase::Test,
            impl_ref,
            &self.mem_range,
            &self.config,
        )
        .ok()?;
        Some(merge_hart_payloads(init, test))
    }

    pub fn combined_typed_sequences_per_hart_of(
        &self,
        impl_ref: &str,
    ) -> Option<TypedSequencesPerHart> {
        let init = self
            .materialized_phase_sequences_per_hart(HartPhase::Init, impl_ref)
            .ok()?;
        let test = self
            .materialized_phase_sequences_per_hart(HartPhase::Test, impl_ref)
            .ok()?;
        Some(merge_hart_payloads(init, test))
    }

    pub fn combined_mem_offsets_of(&self, impl_ref: &str) -> Option<Vec<Option<i64>>> {
        Some(
            self.combined_rendered_pairs_per_hart_of(impl_ref)?
                .into_iter()
                .flat_map(|(_, pairs)| pairs.into_iter().map(|(_, offset)| offset))
                .collect(),
        )
    }

    pub fn init_traceable_len(&self) -> usize {
        phase_traceable_len(&self.harts, HartPhase::Init)
    }

    pub fn test_traceable_len(&self) -> usize {
        phase_traceable_len(&self.harts, HartPhase::Test)
    }

    pub fn traceable_test_entry_at(&self, test_index: usize) -> Option<RiscvInstruction> {
        phase_traceable_entry_at(&self.harts, HartPhase::Test, test_index)
    }

    pub fn traceable_test_instruction_at(&self, test_index: usize) -> Option<String> {
        self.traceable_test_entry_at(test_index)
            .map(|instruction| instruction.to_string())
    }

    pub fn traceable_test_pair_at(&self, test_index: usize) -> Option<(String, Option<i64>)> {
        self.traceable_test_entry_at(test_index).map(|instruction| {
            let offset = instruction.offset_operand_value();
            (instruction.to_string(), offset)
        })
    }

    /// Expand selected traceable test indices to their complete instruction-sequence capsules.
    ///
    /// Random instruction sequences are structural units: setup instructions, the target
    /// instruction, local labels, control-flow trampolines, LR/SC retry loops and cleanup
    /// instructions may depend on one another. Removing only one rendered instruction can leave
    /// dangling labels or execute a `jalr` with an uninitialized target register. Reducers must
    /// therefore remove the complete sequence containing any selected index.
    ///
    /// The closure is also cross-hart label-aware: a sequence whose `pre_instructions`
    /// carry a [`PseudoInstruction::Label`] definition (the label half of a cross-hart
    /// rendezvous capsule, e.g. coupled-target launch / LR/SC protocol helpers) may be
    /// referenced by `lla` from a sequence on another hart. Removing the defining half
    /// while the referencing half survives produces an `undefined reference` link error,
    /// so sequences that `lla`-reference labels defined by a removed sequence are pulled
    /// into the closure as well.
    pub fn test_sequence_removal_closure(&self, remove: &BTreeSet<usize>) -> BTreeSet<usize> {
        if remove.is_empty() {
            return BTreeSet::new();
        }

        // First pass: collect the sequence ranges removed by the per-hart structural
        // closure, and remember which of them define rendezvous labels.
        let mut traceable_idx = 0usize;
        let mut closure = BTreeSet::new();
        let mut removed_defined_labels = BTreeSet::new();
        for hart in &self.harts {
            for sequence in &hart.test {
                let sequence_start = traceable_idx;
                let sequence_end = sequence_start + sequence_traceable_len(sequence);
                traceable_idx = sequence_end;
                if remove.range(sequence_start..sequence_end).next().is_some() {
                    closure.extend(sequence_start..sequence_end);
                    for label in sequence_defined_rendezvous_labels(sequence) {
                        removed_defined_labels.insert(label);
                    }
                }
            }
        }

        // Second pass: pull in any sequence (on any hart) that `lla`-references a label
        // defined by a removed sequence. Cross-hart rendezvous prefixes are the only
        // construct that both define a label on one sequence and `lla` it from another.
        if !removed_defined_labels.is_empty() {
            let mut traceable_idx = 0usize;
            let mut cross_hart_extended = BTreeSet::new();
            for hart in &self.harts {
                for sequence in &hart.test {
                    let sequence_start = traceable_idx;
                    let sequence_end = sequence_start + sequence_traceable_len(sequence);
                    traceable_idx = sequence_end;
                    if closure.range(sequence_start..sequence_end).next().is_some() {
                        continue;
                    }
                    if sequence_lla_references_any(sequence, &removed_defined_labels) {
                        cross_hart_extended.extend(sequence_start..sequence_end);
                    }
                }
            }
            closure.extend(cross_hart_extended);
        }

        closure
    }

    /// Return whether the structural sequence containing `test_index` consists of exactly one
    /// instruction and has no setup or cleanup helpers.
    ///
    /// This is intentionally stricter than checking the traceable span length: labels and
    /// assembler-option directives are not traceable, but copying an instruction away from those
    /// helpers can still leave unresolved local symbols or change its execution contract.
    pub fn test_sequence_is_structural_singleton(&self, test_index: usize) -> Option<bool> {
        let mut traceable_idx = 0usize;
        for hart in &self.harts {
            for sequence in &hart.test {
                let sequence_end = traceable_idx + sequence_traceable_len(sequence);
                if (traceable_idx..sequence_end).contains(&test_index) {
                    return Some(
                        sequence.pre_instructions.is_empty()
                            && sequence.post_instructions.is_empty(),
                    );
                }
                traceable_idx = sequence_end;
            }
        }
        None
    }

    /// Return the structural capsule (pre+main+post sequence) containing `test_index`,
    /// together with the traceable offset of `test_index` within it.
    ///
    /// Only traceable entries count toward the offset, matching the shared traceable
    /// test-index contract used by execution reports and write localization.
    pub fn test_capsule_at(
        &self,
        test_index: usize,
    ) -> Option<(InstructionSequence<RiscvInstruction>, usize)> {
        let mut traceable_idx = 0usize;
        for hart in &self.harts {
            for sequence in &hart.test {
                let sequence_end = traceable_idx + sequence_traceable_len(sequence);
                if (traceable_idx..sequence_end).contains(&test_index) {
                    let mut offset = 0usize;
                    for instruction in sequence_traceable_entries(sequence) {
                        if !instruction_is_traceable(instruction) {
                            continue;
                        }
                        if traceable_idx + offset == test_index {
                            return Some((sequence.clone(), offset));
                        }
                        offset += 1;
                    }
                    unreachable!("test_index is within the capsule's traceable span; qed");
                }
                traceable_idx = sequence_end;
            }
        }
        None
    }

    pub fn init_rendered_line_count_of(&self, impl_ref: &str) -> Option<usize> {
        Some(
            phase_rendered_pairs_per_hart(
                &self.harts,
                HartPhase::Init,
                impl_ref,
                &self.mem_range,
                &self.config,
            )
            .ok()?
            .into_iter()
            .map(|(_, pairs)| {
                pairs
                    .iter()
                    .filter(|(line, _)| {
                        riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                            line,
                        )
                    })
                    .count()
            })
            .sum(),
        )
    }

    pub fn init_rendered_line_at_of(&self, impl_ref: &str, index: usize) -> Option<String> {
        let mut current = 0usize;
        for (_hart_id, pairs) in phase_rendered_pairs_per_hart(
            &self.harts,
            HartPhase::Init,
            impl_ref,
            &self.mem_range,
            &self.config,
        )
        .ok()?
        {
            let traceable = pairs
                .into_iter()
                .filter(|(line, _)| {
                    riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(line)
                })
                .collect::<Vec<_>>();
            if index < current + traceable.len() {
                return traceable
                    .into_iter()
                    .nth(index - current)
                    .map(|(line, _)| line);
            }
            current += traceable.len();
        }
        None
    }

    pub fn without_test_indices(&self, remove: &BTreeSet<usize>) -> Self {
        if remove.is_empty() {
            return self.clone();
        }
        // A sealed fragment program is one capsule per hart: no index subset
        // can describe a smaller legal program, and a partial removal would
        // execute a case whose persisted manifest no longer matches. The
        // caller keeps the original case instead of a silently invalid one.
        if self
            .multihart_sequence_plan
            .as_ref()
            .is_some_and(|plan| plan.fragment_plan.is_some())
        {
            return self.clone();
        }

        let removal_closure = self.test_sequence_removal_closure(remove);
        let mut new_case = self.clone();
        let mut traceable_idx = 0usize;
        let mut remapped_slots = BTreeMap::<u32, BTreeMap<usize, usize>>::new();
        for hart in &mut new_case.harts {
            let original_shared = hart.shared_test_sequence_indices.clone();
            let mut new_test = Vec::new();
            let mut new_shared = BTreeSet::new();
            for (seq_idx, sequence) in hart.test.iter().enumerate() {
                let seq_start = traceable_idx;
                let seq_end = seq_start + sequence_traceable_len(sequence);
                traceable_idx = seq_end;
                if removal_closure.range(seq_start..seq_end).next().is_some() {
                    continue;
                }
                let new_seq_idx = new_test.len();
                new_test.push(sequence.clone());
                remapped_slots
                    .entry(hart.hart_id)
                    .or_default()
                    .insert(seq_idx, new_seq_idx);
                if original_shared.contains(&seq_idx) {
                    new_shared.insert(new_seq_idx);
                }
            }
            hart.test = new_test;
            hart.shared_test_sequence_indices = new_shared;
        }
        preserve_execution_progress_directives(&self.harts, &mut new_case.harts);
        // Preserve only comparison semantics that can be mapped exactly onto
        // the reduced slot vectors. In particular, a one-sided LR/SC protocol
        // is not a valid oracle: remove both sides' effects so their ordinary
        // architectural writes become conservatively reportable. Schedule,
        // graph and dependency records are deliberately rebuilt as empty
        // defaults rather than copying stale slot identities.
        new_case.multihart_sequence_plan = remap_plan_for_reduced_case(
            self.multihart_sequence_plan.as_ref(),
            &remapped_slots,
            &new_case,
        );
        synchronize_execution_progress_metadata(
            &mut new_case.harts,
            &mut new_case.multihart_sequence_plan,
        );
        new_case.repair_multihart_address_data_aliases();
        new_case
    }

    /// Remove whole paired-fragment instances from a sealed fragment program.
    ///
    /// A fragment capsule is not a slot: each instance owns one INIT/READY/
    /// BODY/DONE block on both harts and a sparse set of one-shot control
    /// words, so the only legal structural edit is deleting a complete
    /// instance. The caller proposes a subset of `instance_id`s; both harts'
    /// raw block instructions, the per-instance record and every comparison
    /// effect owned by a removed instance disappear together, while the data
    /// section, target, cleanup, initial data, object metadata and every
    /// surviving instance's identity and control words are preserved. The
    /// rebuilt case is revalidated against its own manifest before it is
    /// returned, so a reduction that cannot be proven legal fails closed
    /// instead of emitting an unverifiable testcase.
    pub fn without_fragment_instances(
        &self,
        instance_ids: &BTreeSet<u64>,
    ) -> Result<Self, crate::GenerationError> {
        self.transform_fragment_program("paired-fragment instance reduction", |program| {
            riscv_instruction::fragments::remove_fragment_instances(program, instance_ids)
        })
    }

    /// Apply one complete common permutation to a sealed testcase.
    ///
    /// The order must contain every instance identity exactly once. Each
    /// instance retains its inputs, resource binding, internal instructions
    /// and one-shot flags; the library rebuilds both hart manifests and effect
    /// locations for the new placement. A permutation is a new final program,
    /// so its results are compared across providers, not against the old order.
    pub fn with_fragment_permutation(
        &self,
        instance_order: &[u64],
    ) -> Result<Self, crate::GenerationError> {
        self.transform_fragment_program("paired-fragment common permutation", |program| {
            riscv_instruction::fragments::permute_fragment_instances(program, instance_order)
        })
    }

    /// Recompose this sealed fragment testcase with a lower randomized BODY
    /// budget while preserving a caller-defined failure predicate.
    ///
    /// The predicate receives each fully recomposed
    /// [`ComposedFragmentProgram`](riscv_instruction::fragments::ComposedFragmentProgram).
    /// The request's seed, ISA, focus, weights, resources/profile, and requested
    /// fragment count stay fixed. The returned testcase is rebuilt through
    /// the same fragment-manifest validation path as whole-instance removal
    /// and permutation.
    pub fn with_reduced_fragment_body_budget<F>(
        &self,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentBodyBudgetReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment BODY budget reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_fragment_body_budget_preserving_failure(
                        program,
                        max_candidate_attempts,
                        |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentBodyBudgetReductionMetadata {
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Rebuild one ordinary B0 register-chain owner with a smaller randomized
    /// BODY while keeping the request-wide budget and peer fragment instances
    /// unchanged. The candidate is accepted only after the instruction-crate
    /// checker verifies exact RandomBody prefixes and fixed non-RandomBody
    /// streams on both harts.
    pub fn with_reduced_fragment_owner_random_body<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentOwnerRandomBodyReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{
            FragmentReductionError, FragmentValidationError, OwnerRandomBodyReductionShape,
        };

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment owner-local ordinary BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_owner_random_body_preserving_failure(
                        program,
                        owner_instance_id,
                        OwnerRandomBodyReductionShape::RegisterChain,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the owner-local BODY failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentOwnerRandomBodyReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    shape: "register-chain".into(),
                    original_body_length: reduced.original_body_length,
                    reduced_body_length: reduced.reduced_body_length,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce one sealed scene's randomized BODY without changing the
    /// request-wide budget or any peer instance. Relation-specific shapes are
    /// independently checked by the instruction crate before this adapter
    /// rebuilds the testcase manifest.
    pub fn with_reduced_fragment_owner_scene_body<F>(
        &self,
        owner_instance_id: u64,
        shape: riscv_instruction::fragments::OwnerRandomBodyReductionShape,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentOwnerRandomBodyReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment owner-local scene BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_owner_random_body_preserving_failure(
                        program,
                        owner_instance_id,
                        shape,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the owner-local scene BODY failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentOwnerRandomBodyReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    shape: reduced.shape.binding().1.to_string(),
                    original_body_length: reduced.original_body_length,
                    reduced_body_length: reduced.reduced_body_length,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only one sealed B2 shared-table-read owner by complete
    /// read/consumer iteration prefixes. Other instances, the request-wide
    /// BODY budget, shared-table initialization and protocol boundaries remain
    /// unchanged; each candidate is revalidated before the failure predicate.
    pub fn with_reduced_fragment_shared_table_read<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentSharedTableReadReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment B2 shared-table-read iteration reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_shared_table_read_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the B2 shared-table-read failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentSharedTableReadReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_body_length: reduced.original_body_length,
                    reduced_body_length: reduced.reduced_body_length,
                    original_iteration_span_count: reduced.original_iteration_span_count,
                    reduced_iteration_span_count: reduced.reduced_iteration_span_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only the V28 S15 LR/SC prelude and readback-consumer budget,
    /// preserving the request's BODY range and the protected retry/readback
    /// unit count.
    pub fn with_reduced_fragment_s15_lrsc_auxiliary_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS15LrscAuxiliaryReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S15 LR/SC auxiliary BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s15_lrsc_auxiliary_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S15 auxiliary failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS15LrscAuxiliaryReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_auxiliary_budget: reduced.original_auxiliary_budget,
                    reduced_auxiliary_budget: reduced.reduced_auxiliary_budget,
                    protected_retry_unit_count: reduced.protected_retry_unit_count,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only complete LR/SC-success/readback units in one sealed S15
    /// instance. The request-wide BODY range and independent auxiliary budget
    /// remain unchanged, and every candidate must keep the Scene/access/
    /// dataflow contract before the runner evaluates its failure predicate.
    pub fn with_reduced_fragment_s15_lrsc_retry_units<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS15LrscRetryReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S15 LR/SC successful-unit reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s15_lrsc_retry_units_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S15 retry-unit failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS15LrscRetryReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_retry_unit_count: reduced.original_retry_unit_count,
                    reduced_retry_unit_count: reduced.reduced_retry_unit_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce an active S18 leaf-PTE scenario's request BODY budget while
    /// retaining its typed PTE versions, publication order, targeted fence,
    /// translated-load consumers, and complete restore-before-DONE contract.
    pub fn with_reduced_fragment_s18_leaf_pte_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS18LeafPteReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S18 leaf-PTE lifecycle BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s18_leaf_pte_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S18 leaf-PTE failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS18LeafPteReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce an active S19 expected-fault scenario's request BODY budget
    /// while retaining the fixed trap/resume witness, both parent-PTE
    /// versions, peer recovery handoffs, local restore fences and final
    /// translated readback consumer.
    pub fn with_reduced_fragment_s19_expected_fault_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS19ExpectedFaultReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S19 expected-fault recovery BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s19_expected_fault_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S19 expected-fault recovery failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS19ExpectedFaultReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only one active S20 cache-block instance's randomized update
    /// tail. The request BODY range and every peer instance remain unchanged;
    /// the initialized image, update/readback links, CMO fences, handoff and
    /// complete peer snapshot are revalidated before accepting a candidate.
    pub fn with_reduced_fragment_s20_cmo_relation_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS20CmoRelationReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S20 CMO preservation lifecycle BODY reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s20_cmo_relation_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| {
                            Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                        },
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S20 CMO preservation failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS20CmoRelationReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_owner_body_length: reduced.original_owner_body_length,
                    reduced_owner_body_length: reduced.reduced_owner_body_length,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce an active S01 byte-lane scene's request BODY budget while
    /// retaining every lane writer/readback, both publication/poll pairs,
    /// complete joined-word sources and each post-JOIN result consumer.
    pub fn with_reduced_fragment_s01_byte_lane_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS01ByteLaneReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S01 byte-lane/JOIN consumer BODY reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s01_byte_lane_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S01 byte-lane failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS01ByteLaneReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    original_lane_iteration_count: reduced.original_lane_iteration_count,
                    reduced_lane_iteration_count: reduced.reduced_lane_iteration_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce an active S02 store-merge BODY budget by removing complete
    /// optional suffix iterations. This compatibility entry point now uses
    /// the owner-local iteration override; the typed reducer checks both hart
    /// streams, per-byte youngest-store provenance, merged load and ordinary
    /// consumer before a candidate reaches the caller's replay predicate.
    pub fn with_reduced_fragment_s02_store_merge_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        failure_predicate: F,
    ) -> Result<(Self, FragmentS02StoreMergeReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        self.with_reduced_fragment_s02_store_merge_iterations(
            owner_instance_id,
            max_candidate_attempts,
            failure_predicate,
        )
    }

    /// Reduce the selected S02 instance by deleting complete optional paired
    /// merge iterations while keeping the request-wide budget and all other
    /// instances fixed.
    pub fn with_reduced_fragment_s02_store_merge_iterations<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS02StoreMergeReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S02 store-merge relation BODY reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s02_store_merge_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S02 store-merge failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS02StoreMergeReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce the randomized budget of one or more S13/PPO12 fragments while
    /// preserving their complete cross-hart publication, poll, dependent
    /// store, designated readback and consumer contracts. The instruction
    /// library rebuilds and validates each candidate before invoking the
    /// caller's failure predicate; this testcase adapter then revalidates the
    /// finalized paired manifest and comparison tables.
    pub fn with_reduced_fragment_s13_ppo12_relation_budget<F>(
        &self,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS13Ppo12ReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S13/PPO12 relation BODY reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s13_ppo12_relation_preserving_failure(
                    program,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S13/PPO12 relation failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS13Ppo12ReductionMetadata {
                    relation_count: reduced.relation_count,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    reduced_budget: reduced.reduced_budget,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce one S06 instance using its serde-persisted, per-instance budget
    /// override. The request-wide BODY range is left unchanged; the typed
    /// reducer validates the ordinal remap, access order, JOIN and cross-hart
    /// consumer relation before this candidate reaches the caller.
    pub fn with_reduced_fragment_s06_false_sharing_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS06FalseSharingReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S06 false-sharing complete-iteration reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s06_false_sharing_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S06 false-sharing failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS06FalseSharingReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce one S07 known-image mirror instance by removing only complete
    /// paired tail iterations. The typed reducer requires schema-32 iteration
    /// spans, preserves the fixed INIT image and every retained mirror/AMO
    /// event, and keeps the producer-to-AMOOR-to-consumer relation intact.
    pub fn with_reduced_fragment_s07_known_image_iterations<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS07KnownImageReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S07 known-image complete-iteration reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s07_known_image_iterations_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S07 known-image failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS07KnownImageReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only the owner-local B3 result-consumer prefix. The typed reducer
    /// preserves the full INIT/shared-image and stable-update event sequence
    /// and changes only the paired recursive GPR consumer span.
    pub fn with_reduced_fragment_b3_stable_update_consumer<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentB3StableUpdateConsumerReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment B3 stable-update consumer-prefix reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_b3_stable_update_consumer_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the B3 stable-update consumer failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentB3RuntimeInitInvariantReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_consumer_budget: reduced.original_consumer_budget,
                    reduced_consumer_budget: reduced.reduced_consumer_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Backward-compatible adapter for the original runtime-init B3 reducer.
    pub fn with_reduced_fragment_b3_runtime_init_invariant<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        failure_predicate: F,
    ) -> Result<(Self, FragmentB3RuntimeInitInvariantReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        self.with_reduced_fragment_b3_stable_update_consumer(
            owner_instance_id,
            max_candidate_attempts,
            failure_predicate,
        )
    }

    /// Reduce only the owner-local S21 FP target prefix. The typed reducer
    /// keeps at least one target and its V29 conversion/ordinary consumer,
    /// together with the fixed FP/CSR setup and restoration capsule.
    pub fn with_reduced_fragment_s21_fp_rounding<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS21FpRoundingReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S21 FP target-prefix reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s21_fp_rounding_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S21 FP failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS21FpRoundingReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_target_count: reduced.original_target_count,
                    reduced_target_count: reduced.reduced_target_count,
                    original_terminal_relation_sites: reduced.original_terminal_relation_sites,
                    reduced_terminal_relation_sites: reduced.reduced_terminal_relation_sites,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only S22's post-restore GPR consumer tail. The typed reducer
    /// reconstructs the paired Scene relation and fail-closes unless the
    /// vector target, V15 whole-register byte source, state restoration and
    /// every memory access remain unchanged.
    pub fn with_reduced_fragment_s22_vector_frozen_consumer_tail<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS22VectorFrozenConsumerReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S22 vector-frozen post-restore consumer-tail reduction",
            |program| {
                let reduced =
                    riscv_instruction::fragments::reduce_s22_vector_frozen_consumer_preserving_failure(
                        program,
                        owner_instance_id,
                        max_candidate_attempts,
                        |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                    )
                    .map_err(|error| match error {
                        FragmentReductionError::Validation(error) => error,
                        FragmentReductionError::Predicate(never) => match never {},
                        FragmentReductionError::OriginalDoesNotMatch => {
                            FragmentValidationError::Request(
                                "the original fragment testcase does not satisfy the S22 vector consumer failure predicate"
                                    .into(),
                            )
                        }
                    })?;
                metadata = Some(FragmentS22VectorFrozenConsumerReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_consumer_budget: reduced.original_consumer_budget,
                    reduced_consumer_budget: reduced.reduced_consumer_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce a single S05 split-access or cross-page instance by deleting
    /// only complete paired tail iterations. The request-wide BODY range,
    /// fixed INIT/restore skeleton and all peer instances remain unchanged.
    pub fn with_reduced_fragment_s05_access_iterations<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS05AccessReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S05 complete-access-iteration reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s05_access_iterations_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S05 access failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS05AccessReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    variant: reduced.variant.as_str().to_owned(),
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce one S04 static VA-alias owner by removing complete paired tail
    /// iterations. Each retained producer/store/alias-readback/consumer unit
    /// and the final VA-to-PA bindings are rechecked before replay.
    pub fn with_reduced_fragment_s04_static_alias_iterations<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS04StaticAliasReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S04 static-alias complete-iteration reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s04_static_alias_iterations_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S04 static-alias failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS04StaticAliasReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only complete paired tail memory-access units from one focused
    /// B1 AddressLate instance. The request-wide BODY range and all peer
    /// instances remain fixed; the typed reducer verifies the selector,
    /// dynamic address envelope, retained accesses, and load consumer before
    /// returning a recomposed candidate.
    pub fn with_reduced_fragment_b1_address_late_access_units<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentB1AddressLateReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment B1 AddressLate complete-access-unit reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_b1_address_late_access_units_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the B1 AddressLate failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentB1AddressLateReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_access_unit_count: reduced.original_access_unit_count,
                    reduced_access_unit_count: reduced.reduced_access_unit_count,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce only complete mixed-memory iterations from one unfocused B1
    /// private-memory-mix owner. Its full original address/width plan keeps
    /// the INIT footprint fixed; peer instances and the request-wide budget
    /// are unchanged.
    pub fn with_reduced_fragment_b1_private_memory_mix<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentB1PrivateMemoryMixReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment B1 private-memory-mix complete-iteration reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_b1_private_memory_mix_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the B1 private-memory-mix failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentB1PrivateMemoryMixReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    original_body_length: reduced.original_body_length,
                    reduced_body_length: reduced.reduced_body_length,
                    original_random_body_site_count: reduced.original_random_body_site_count,
                    reduced_random_body_site_count: reduced.reduced_random_body_site_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce an active S03 forwarding-guard BODY while retaining protected
    /// INIT guard bytes, each fixed guard-load consumer and the randomized
    /// same-address write-area store/readback/consumer path.
    pub fn with_reduced_fragment_s03_forwarding_guard_budget<F>(
        &self,
        owner_instance_id: u64,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentS03ForwardingGuardReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{FragmentReductionError, FragmentValidationError};

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment S03 forwarding-guard relation BODY reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_s03_forwarding_guard_preserving_failure(
                    program,
                    owner_instance_id,
                    max_candidate_attempts,
                    |candidate| Ok::<_, std::convert::Infallible>(failure_predicate(candidate)),
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => FragmentValidationError::Request(
                        "the original fragment testcase does not satisfy the S03 forwarding-guard failure predicate"
                            .into(),
                    ),
                })?;
                metadata = Some(FragmentS03ForwardingGuardReductionMetadata {
                    owner_instance_id: reduced.owner_instance_id,
                    body_length_min: reduced.body_length_range.min,
                    body_length_max: reduced.body_length_range.max,
                    reduced_budget: reduced.reduced_budget,
                    original_linked_site_count: reduced.original_linked_site_count,
                    reduced_linked_site_count: reduced.reduced_linked_site_count,
                    original_iteration_count: reduced.original_iteration_count,
                    reduced_iteration_count: reduced.reduced_iteration_count,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                    relation_rejections: reduced.relation_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    /// Reduce a focused ALU producer/target/consumer component while keeping
    /// its exact target and caller-defined static failure predicate.
    ///
    /// Every candidate is recomposed from the persisted request and then
    /// passes the same sealed manifest, Scene contract, pair-shape and
    /// comparison-effect validation as other fragment transforms. This entry
    /// point is intentionally limited to requests with `focus_alu_opcode`;
    /// other producer/consumer families remain unchanged and fail closed.
    pub fn with_reduced_fragment_alu_chain<F>(
        &self,
        max_candidate_attempts: usize,
        mut failure_predicate: F,
    ) -> Result<(Self, FragmentAluChainReductionMetadata), crate::GenerationError>
    where
        F: FnMut(&riscv_instruction::fragments::ComposedFragmentProgram) -> bool,
    {
        use riscv_instruction::fragments::{
            FragmentReductionError, FragmentValidationError,
        };

        let mut metadata = None;
        let updated = self.transform_fragment_program(
            "paired-fragment focused ALU producer-consumer reduction",
            |program| {
                let reduced = riscv_instruction::fragments::reduce_focused_alu_chain_preserving_failure(
                    program,
                    max_candidate_attempts,
                    |candidate| {
                        Ok::<_, std::convert::Infallible>(failure_predicate(candidate))
                    },
                )
                .map_err(|error| match error {
                    FragmentReductionError::Validation(error) => error,
                    FragmentReductionError::Predicate(never) => match never {},
                    FragmentReductionError::OriginalDoesNotMatch => {
                        FragmentValidationError::Request(
                            "the original fragment testcase does not satisfy the focused ALU failure predicate"
                                .into(),
                        )
                    }
                })?;
                metadata = Some(FragmentAluChainReductionMetadata {
                    focused_opcode: reduced.focused_opcode,
                    original_chain_site_count: reduced.original_chain_site_count,
                    reduced_chain_site_count: reduced.reduced_chain_site_count,
                    reduced_budget: reduced.reduced_budget,
                    candidate_attempts: reduced.candidate_attempts,
                    composition_rejections: reduced.composition_rejections,
                });
                Ok(reduced.program)
            },
        )?;
        let metadata = metadata.expect("fragment transform invokes its closure on success");
        Ok((updated, metadata))
    }

    fn transform_fragment_program(
        &self,
        context: &'static str,
        transform: impl FnOnce(
            &riscv_instruction::fragments::ComposedFragmentProgram,
        ) -> Result<
            riscv_instruction::fragments::ComposedFragmentProgram,
            riscv_instruction::fragments::FragmentValidationError,
        >,
    ) -> Result<Self, crate::GenerationError> {
        let fail = |details: String| crate::GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(context, details),
        };
        let plan = self
            .multihart_sequence_plan
            .as_ref()
            .ok_or_else(|| fail("testcase has no multi-hart plan".to_string()))?;
        let record = plan
            .fragment_plan
            .as_ref()
            .ok_or_else(|| fail("testcase is not a sealed paired-fragment program".to_string()))?;
        // Revalidate the finalized configuration and outer comparison tables
        // as well as the source manifest, even for a no-op edit. A stale TEMP
        // classification or provider contract must not acquire a certificate
        // merely because the requested deletion/permutation changes no code.
        crate::fragment_manifest::validate_fragment_manifest(self, record).map_err(fail)?;
        let mut streams = Vec::with_capacity(self.harts.len());
        for hart in &self.harts {
            let [capsule] = hart.test.as_slice() else {
                return Err(fail(format!(
                    "hart {} carries {} fragment capsules, but a sealed program gives each hart exactly one",
                    hart.hart_id,
                    hart.test.len()
                )));
            };
            streams.push(riscv_instruction::fragments::HartStream {
                pre_instructions: capsule.pre_instructions.clone(),
                instruction: capsule.instruction.clone(),
                post_instructions: capsule.post_instructions.clone(),
            });
        }
        let program = riscv_instruction::fragments::ComposedFragmentProgram {
            harts: streams,
            traceable_counts: self
                .harts
                .iter()
                .map(|hart| hart.test.iter().map(sequence_traceable_len).sum())
                .collect(),
            data: record.initial_data.clone(),
            comparison_effects: record.comparison_effects.clone(),
            record: record.clone(),
        };
        let transformed = transform(&program).map_err(|error| fail(error.to_string()))?;
        let mut updated = self.clone();
        for (hart, stream) in updated.harts.iter_mut().zip(&transformed.harts) {
            hart.test = vec![InstructionSequence {
                pre_instructions: stream.pre_instructions.clone(),
                instruction: stream.instruction.clone(),
                post_instructions: stream.post_instructions.clone(),
            }];
        }
        let mut transformed_plan = plan.clone();
        transformed_plan.comparison_effects = transformed.comparison_effects.clone();
        transformed_plan.memory_objects = transformed.record.objects.clone();
        transformed_plan.fragment_plan = Some(transformed.record.clone());
        updated.multihart_sequence_plan = Some(transformed_plan);
        crate::fragment_manifest::validate_fragment_manifest(&updated, &transformed.record)
            .map_err(fail)?;
        Ok(updated)
    }
}

fn test_instruction_locations(
    harts: &[HartProgram],
) -> BTreeMap<riscv_instruction_types::MultihartComparisonEffectLocation, usize> {
    use riscv_instruction_types::{
        MultihartComparisonEffectLocation, MultihartSequenceEffectPhase,
    };
    let mut locations = BTreeMap::new();
    let mut global_index = 0;
    for hart in harts {
        for (sequence_slot, sequence) in hart.test.iter().enumerate() {
            for (phase, instructions) in [
                (
                    MultihartSequenceEffectPhase::Pre,
                    sequence.pre_instructions.as_slice(),
                ),
                (
                    MultihartSequenceEffectPhase::Target,
                    std::slice::from_ref(&sequence.instruction),
                ),
                (
                    MultihartSequenceEffectPhase::Post,
                    sequence.post_instructions.as_slice(),
                ),
            ] {
                for (traceable_ordinal, _) in instructions
                    .iter()
                    .filter(|instruction| instruction_is_traceable(instruction))
                    .enumerate()
                {
                    locations.insert(
                        MultihartComparisonEffectLocation {
                            hart_id: hart.hart_id,
                            sequence_slot,
                            phase,
                            traceable_ordinal,
                        },
                        global_index,
                    );
                    global_index += 1;
                }
            }
        }
    }
    locations
}

fn remap_comparison_location(
    location: riscv_instruction_types::MultihartComparisonEffectLocation,
    remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
) -> Option<riscv_instruction_types::MultihartComparisonEffectLocation> {
    let sequence_slot = remapped_slots
        .get(&location.hart_id)?
        .get(&location.sequence_slot)
        .copied()?;
    Some(riscv_instruction_types::MultihartComparisonEffectLocation {
        sequence_slot,
        ..location
    })
}

fn remap_derived_comparison_effect_locations(
    effect: &mut riscv_instruction_types::MultihartComparisonEffect,
    remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
) -> Option<()> {
    remap_comparison_effect_witnesses(effect, &|location| {
        remap_comparison_location(location, remapped_slots)
    })
}

pub(crate) fn remap_comparison_effect_witnesses(
    effect: &mut riscv_instruction_types::MultihartComparisonEffect,
    remap: &impl Fn(
        riscv_instruction_types::MultihartComparisonEffectLocation,
    ) -> Option<riscv_instruction_types::MultihartComparisonEffectLocation>,
) -> Option<()> {
    use riscv_instruction_types::{
        MultihartComparisonEffect, MultihartDerivedRegisterOperand, MultihartDerivedRegisterWitness,
    };

    match effect {
        MultihartComparisonEffect::PrivateScaffold {
            restore_witness: Some(witness),
            ..
        } => {
            *witness = remap(*witness)?;
        }
        MultihartComparisonEffect::DerivedRegister {
            expression,
            witnesses,
            ..
        } => {
            for operand in &mut expression.operands {
                match operand {
                    MultihartDerivedRegisterOperand::Register { producer, .. } => {
                        *producer = remap(*producer)?;
                    }
                    MultihartDerivedRegisterOperand::InstructionStartPc { location, .. } => {
                        *location = remap(*location)?;
                    }
                    MultihartDerivedRegisterOperand::Immediate { .. }
                    | MultihartDerivedRegisterOperand::SymbolAddress { .. } => {}
                }
            }
            for witness in witnesses {
                let location = match witness {
                    MultihartDerivedRegisterWitness::RegisterOperand { location, .. }
                    | MultihartDerivedRegisterWitness::MemoryLoad { location, .. }
                    | MultihartDerivedRegisterWitness::MemoryStore { location, .. }
                    | MultihartDerivedRegisterWitness::CsrWrite { location, .. }
                    | MultihartDerivedRegisterWitness::TargetOperand { location, .. }
                    | MultihartDerivedRegisterWitness::ImplicitLinkWrite { location } => location,
                };
                *location = remap(*location)?;
            }
        }
        MultihartComparisonEffect::PrivateScaffold { .. }
        | MultihartComparisonEffect::DeterministicRegister { .. }
        | MultihartComparisonEffect::ComparableRegister
        | MultihartComparisonEffect::RecordOnlyRegister { .. }
        | MultihartComparisonEffect::ScheduleProperty { .. }
        | MultihartComparisonEffect::RelocatedAddress { .. }
        | MultihartComparisonEffect::ProgramCounterRelativeAddress => {}
    }
    Some(())
}

fn comparison_effect_symbol_dependencies(
    effect: &riscv_instruction_types::MultihartComparisonEffect,
) -> Vec<String> {
    use riscv_instruction_types::{MultihartComparisonEffect, MultihartDerivedRegisterOperand};
    match effect {
        MultihartComparisonEffect::RelocatedAddress { symbol, .. } => vec![symbol.clone()],
        MultihartComparisonEffect::DerivedRegister { expression, .. } => expression
            .operands
            .iter()
            .filter_map(|operand| match operand {
                MultihartDerivedRegisterOperand::SymbolAddress { symbol, .. } => {
                    Some(symbol.clone())
                }
                MultihartDerivedRegisterOperand::Register { .. }
                | MultihartDerivedRegisterOperand::Immediate { .. }
                | MultihartDerivedRegisterOperand::InstructionStartPc { .. } => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn reduced_portable_schedule_stream_matches(
    schedule: &riscv_instruction_types::MultihartSchedulePlan,
    harts: &[HartProgram],
) -> Option<bool> {
    use riscv_instruction_types::{
        MultihartBackoffStrategy, MultihartLaunchOrder, MultihartSchedulePhase,
        MultihartScheduleShape,
    };

    let hart_count = u32::try_from(harts.len()).ok()?;
    let expected_order = (0..hart_count).collect::<Vec<_>>();
    if hart_count < 2
        || schedule.launch_order != MultihartLaunchOrder::HartIdAscending
        || schedule.realized_hart_order != expected_order
        || schedule.backoff_strategy != MultihartBackoffStrategy::Fixed
        || schedule.epoch_count != 1
        || schedule.completion_owner_hart != 0
        || !(1..=3).contains(&schedule.max_total_delay_instructions_per_hart)
    {
        return None;
    }
    let delayed_hart = match schedule.shape {
        MultihartScheduleShape::AscendingSkew => hart_count - 1,
        MultihartScheduleShape::DescendingSkew => 0,
        _ => return None,
    };
    let delay_points = schedule
        .points
        .iter()
        .filter(|point| point.delay_count != 0)
        .collect::<Vec<_>>();
    let [delay_point] = delay_points.as_slice() else {
        return None;
    };
    if delay_point.hart_id != delayed_hart
        || delay_point.epoch != 0
        || delay_point.phase != MultihartSchedulePhase::PreTarget
        || delay_point.strategy != MultihartBackoffStrategy::Fixed
        || delay_point.delay_count != schedule.max_total_delay_instructions_per_hart
    {
        return None;
    }

    let phases = [
        MultihartSchedulePhase::Launch,
        MultihartSchedulePhase::PreTarget,
        MultihartSchedulePhase::BetweenTargets,
        MultihartSchedulePhase::PostTarget,
    ];
    if schedule.points.len() != hart_count as usize * phases.len() {
        return None;
    }
    let mut seen = BTreeSet::new();
    for point in &schedule.points {
        if point.hart_id >= hart_count
            || point.epoch != 0
            || point.strategy != MultihartBackoffStrategy::Fixed
            || !phases.contains(&point.phase)
            || !seen.insert((point.hart_id, point.phase))
        {
            return None;
        }
        let expected_delay =
            if point.hart_id == delayed_hart && point.phase == MultihartSchedulePhase::PreTarget {
                schedule.max_total_delay_instructions_per_hart
            } else {
                0
            };
        if point.delay_count != expected_delay {
            return None;
        }
    }
    if seen.len() != hart_count as usize * phases.len() {
        return None;
    }

    let Some(delayed_hart_program) = harts.iter().find(|hart| hart.hart_id == delayed_hart) else {
        return Some(false);
    };
    let Some(first_sequence) = delayed_hart_program.test.first() else {
        return Some(false);
    };
    let trailing_nops = first_sequence
        .pre_instructions
        .iter()
        .rev()
        .take_while(|instruction| *instruction == &RiscvInstruction::Pseudo(PseudoInstruction::Nop))
        .count();
    Some(trailing_nops >= schedule.max_total_delay_instructions_per_hart as usize)
}

fn reduced_comparison_plan(
    original: &riscv_instruction_types::MultihartSequencePlan,
    remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
    harts: &[HartProgram],
) -> Option<riscv_instruction_types::MultihartSequencePlan> {
    use riscv_instruction_types::{
        CoupledTargetRendezvousRecord, CrossHartFenceScenario, CrossHartScPolicy,
        MultihartBoundedStopCondition, MultihartComparisonEffect,
        MultihartComparisonProtocolFamily, MultihartComparisonProtocolReference,
        MultihartLrScAttemptRole, MultihartLrScParticipant, MultihartScheduleProperty,
        MultihartScheduleRole,
    };

    let available_relocated_symbols = original
        .comparison_effects
        .iter()
        .filter(|effect| remap_comparison_location(effect.location, remapped_slots).is_some())
        .flat_map(|effect| comparison_effect_symbol_dependencies(&effect.effect))
        .collect::<BTreeSet<_>>();

    let mut excluded_slots = BTreeSet::<(u32, usize)>::new();
    let mut retained_protocols = BTreeSet::<MultihartComparisonProtocolReference>::new();
    // All protocol records below are tied to structural sequence slots.  Keep
    // the slot lookup in one place so every family applies the same
    // fail-closed rule after a reducer/replay remap: if any endpoint of a
    // protocol capsule is absent, exclude the complete capsule and its
    // protocol effects instead of leaving an orphaned schedule oracle behind.
    let remap_slot = |hart_id: u32, slot: usize| {
        remapped_slots
            .get(&hart_id)
            .and_then(|slots| slots.get(&slot))
            .copied()
    };

    // NTL capsules own three structural slots: the hint, its adjacent scalar
    // access, and the peer access.  Older reduction code omitted this family
    // from the rebuilt plan.  The schedule effects then lost their protocol
    // reference while the shared-load/relocation effects survived, which
    // turned a valid reduced capsule into an execution/evidence failure.
    let mut non_temporal_hint_protocols = Vec::new();
    for record in &original.cross_hart_non_temporal_hint_protocols {
        let hint_slot = remap_slot(record.hinted_hart_id, record.hint_slot);
        let hinted_memory_slot = remap_slot(record.hinted_hart_id, record.hinted_memory_slot);
        let peer_slot = remap_slot(record.peer_hart_id, record.peer_slot);
        let complete = hint_slot
            .zip(hinted_memory_slot)
            .zip(peer_slot)
            .is_some_and(|_| {
                record.poll_budget != 0
                    && !record.original_typed_hint_opcode.is_empty()
                    && !record.original_typed_memory_opcode.is_empty()
                    && !record.original_typed_peer_opcode.is_empty()
                    && !excluded_slots.contains(&(record.hinted_hart_id, record.hint_slot))
                    && !excluded_slots.contains(&(record.hinted_hart_id, record.hinted_memory_slot))
                    && !excluded_slots.contains(&(record.peer_hart_id, record.peer_slot))
            });
        let Some(((hint_slot, hinted_memory_slot), peer_slot)) =
            hint_slot.zip(hinted_memory_slot).zip(peer_slot)
        else {
            excluded_slots.insert((record.hinted_hart_id, record.hint_slot));
            excluded_slots.insert((record.hinted_hart_id, record.hinted_memory_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.hinted_hart_id, record.hint_slot));
            excluded_slots.insert((record.hinted_hart_id, record.hinted_memory_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.hint_slot = hint_slot;
        retained.hinted_memory_slot = hinted_memory_slot;
        retained.peer_slot = peer_slot;
        non_temporal_hint_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartNonTemporalHint,
            instance_index: record.pair_index,
        });
    }

    // These families each own one typed endpoint per hart.  Their helper and
    // handshake effects are location-scoped, so retaining a record is sound
    // exactly when both endpoint slots survive the structural remap.  The
    // original testcase has already passed the family validator; a reduction
    // never edits instructions inside a retained sequence, therefore the
    // complete effect witness survives with the mapped locations.
    let mut zawrs_protocols = Vec::new();
    for record in &original.cross_hart_zawrs_protocols {
        let victim_slot = remap_slot(record.victim_hart_id, record.wait_slot);
        let writer_slot = remap_slot(record.writer_hart_id, record.writer_slot);
        let complete = victim_slot.zip(writer_slot).is_some_and(|_| {
            !excluded_slots.contains(&(record.victim_hart_id, record.wait_slot))
                && !excluded_slots.contains(&(record.writer_hart_id, record.writer_slot))
        });
        let Some((victim_slot, writer_slot)) = victim_slot.zip(writer_slot) else {
            excluded_slots.insert((record.victim_hart_id, record.wait_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.victim_hart_id, record.wait_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.wait_slot = victim_slot;
        retained.writer_slot = writer_slot;
        zawrs_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartZawrs,
            instance_index: record.pair_index,
        });
    }

    let mut cmo_protocols = Vec::new();
    for record in &original.cross_hart_cmo_protocols {
        let cmo_slot = remap_slot(record.operator_hart_id, record.cmo_slot);
        let observer_slot = remap_slot(record.observer_hart_id, record.observer_slot);
        let complete = cmo_slot.zip(observer_slot).is_some_and(|_| {
            !excluded_slots.contains(&(record.operator_hart_id, record.cmo_slot))
                && !excluded_slots.contains(&(record.observer_hart_id, record.observer_slot))
        });
        let Some((cmo_slot, observer_slot)) = cmo_slot.zip(observer_slot) else {
            excluded_slots.insert((record.operator_hart_id, record.cmo_slot));
            excluded_slots.insert((record.observer_hart_id, record.observer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.operator_hart_id, record.cmo_slot));
            excluded_slots.insert((record.observer_hart_id, record.observer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.cmo_slot = cmo_slot;
        retained.observer_slot = observer_slot;
        cmo_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartCmo,
            instance_index: record.pair_index,
        });
    }

    let mut vector_memory_protocols = Vec::new();
    for record in &original.cross_hart_vector_memory_protocols {
        let vector_slot = remap_slot(record.vector_hart_id, record.vector_slot);
        let peer_slot = remap_slot(record.peer_hart_id, record.peer_slot);
        let complete = vector_slot.zip(peer_slot).is_some_and(|_| {
            !excluded_slots.contains(&(record.vector_hart_id, record.vector_slot))
                && !excluded_slots.contains(&(record.peer_hart_id, record.peer_slot))
        });
        let Some((vector_slot, peer_slot)) = vector_slot.zip(peer_slot) else {
            excluded_slots.insert((record.vector_hart_id, record.vector_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.vector_hart_id, record.vector_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.vector_slot = vector_slot;
        retained.peer_slot = peer_slot;
        vector_memory_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartVectorMemory,
            instance_index: record.pair_index,
        });
    }

    // A protocol family may share a structural endpoint with another family
    // in a hand-authored/replayed plan.  One family can therefore add an
    // endpoint to `excluded_slots` after an earlier family has tentatively
    // retained its record.  Reconcile all four newly handled families once
    // their exclusion marks are final, and remove stale protocol references
    // together with the records so schedule effects cannot become orphaned.
    loop {
        let before = excluded_slots.len();
        let retained_ntl = non_temporal_hint_protocols
            .iter()
            .filter(|record| {
                !excluded_slots.contains(&(record.hinted_hart_id, record.hint_slot))
                    && !excluded_slots.contains(&(record.hinted_hart_id, record.hinted_memory_slot))
                    && !excluded_slots.contains(&(record.peer_hart_id, record.peer_slot))
            })
            .cloned()
            .collect::<Vec<_>>();
        for record in non_temporal_hint_protocols.iter().filter(|record| {
            !retained_ntl
                .iter()
                .any(|kept| kept.pair_index == record.pair_index)
        }) {
            excluded_slots.insert((record.hinted_hart_id, record.hint_slot));
            excluded_slots.insert((record.hinted_hart_id, record.hinted_memory_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
        }
        non_temporal_hint_protocols = retained_ntl;

        let retained_zawrs = zawrs_protocols
            .iter()
            .filter(|record| {
                !excluded_slots.contains(&(record.victim_hart_id, record.wait_slot))
                    && !excluded_slots.contains(&(record.writer_hart_id, record.writer_slot))
            })
            .cloned()
            .collect::<Vec<_>>();
        for record in zawrs_protocols.iter().filter(|record| {
            !retained_zawrs
                .iter()
                .any(|kept| kept.pair_index == record.pair_index)
        }) {
            excluded_slots.insert((record.victim_hart_id, record.wait_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
        }
        zawrs_protocols = retained_zawrs;

        let retained_cmo = cmo_protocols
            .iter()
            .filter(|record| {
                !excluded_slots.contains(&(record.operator_hart_id, record.cmo_slot))
                    && !excluded_slots.contains(&(record.observer_hart_id, record.observer_slot))
            })
            .cloned()
            .collect::<Vec<_>>();
        for record in cmo_protocols.iter().filter(|record| {
            !retained_cmo
                .iter()
                .any(|kept| kept.pair_index == record.pair_index)
        }) {
            excluded_slots.insert((record.operator_hart_id, record.cmo_slot));
            excluded_slots.insert((record.observer_hart_id, record.observer_slot));
        }
        cmo_protocols = retained_cmo;

        let retained_vector = vector_memory_protocols
            .iter()
            .filter(|record| {
                !excluded_slots.contains(&(record.vector_hart_id, record.vector_slot))
                    && !excluded_slots.contains(&(record.peer_hart_id, record.peer_slot))
            })
            .cloned()
            .collect::<Vec<_>>();
        for record in vector_memory_protocols.iter().filter(|record| {
            !retained_vector
                .iter()
                .any(|kept| kept.pair_index == record.pair_index)
        }) {
            excluded_slots.insert((record.vector_hart_id, record.vector_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
        }
        vector_memory_protocols = retained_vector;
        if excluded_slots.len() == before {
            break;
        }
    }
    retained_protocols.retain(|protocol| match protocol.family {
        MultihartComparisonProtocolFamily::CrossHartNonTemporalHint => non_temporal_hint_protocols
            .iter()
            .any(|record| record.pair_index == protocol.instance_index),
        MultihartComparisonProtocolFamily::CrossHartZawrs => zawrs_protocols
            .iter()
            .any(|record| record.pair_index == protocol.instance_index),
        MultihartComparisonProtocolFamily::CrossHartCmo => cmo_protocols
            .iter()
            .any(|record| record.pair_index == protocol.instance_index),
        MultihartComparisonProtocolFamily::CrossHartVectorMemory => vector_memory_protocols
            .iter()
            .any(|record| record.pair_index == protocol.instance_index),
        _ => true,
    });

    let mut local_lr_sc_protocols = Vec::new();
    for record in &original.local_lr_sc_retry_protocols {
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::LocalLrSc,
            instance_index: record.instance_index,
        };
        let status_effect_is_complete = original.comparison_effects.iter().any(|effect| {
            effect.location == record.status_location
                && effect.destination_register == Some(record.status_register)
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::LrScStatus {
                            protocol: candidate,
                            participant: MultihartLrScParticipant::Victim,
                            attempt: MultihartLrScAttemptRole::VictimRetry,
                            policy: CrossHartScPolicy::FiniteRetryRecordOnly,
                            retry_bound,
                            stop_condition: Some(
                                MultihartBoundedStopCondition::ScSuccessOrTimeoutFailure
                            ),
                        },
                    } if *candidate == protocol && *retry_bound == record.retry_budget
                )
        });
        let counter_effect_is_complete = |location| {
            original.comparison_effects.iter().any(|effect| {
                effect.location == location
                    && effect.destination_register == Some(record.counter_register)
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::BoundedCounter {
                                protocol: candidate,
                                role: MultihartScheduleRole::LocalLrScRetry,
                                initial,
                                stop_condition:
                                    MultihartBoundedStopCondition::ScSuccessOrTimeoutFailure,
                            },
                        } if *candidate == protocol && *initial == record.retry_budget
                    )
            })
        };
        let timeout_effect_is_complete = original.comparison_effects.iter().any(|effect| {
            effect.location == record.timeout_witness_location
                && effect.destination_register.is_none()
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::ProtocolTimeoutFailure {
                            protocol: candidate,
                            role: MultihartScheduleRole::LocalLrScRetry,
                        },
                    } if *candidate == protocol
                )
        });
        if !status_effect_is_complete
            || !counter_effect_is_complete(record.counter_initialization_location)
            || !counter_effect_is_complete(record.counter_decrement_location)
            || !timeout_effect_is_complete
        {
            continue;
        }

        let Some(sequence_slot) = remapped_slots
            .get(&record.hart_id)
            .and_then(|slots| slots.get(&record.sequence_slot))
            .copied()
        else {
            continue;
        };
        let Some(counter_initialization_location) =
            remap_comparison_location(record.counter_initialization_location, remapped_slots)
        else {
            continue;
        };
        let Some(status_location) =
            remap_comparison_location(record.status_location, remapped_slots)
        else {
            continue;
        };
        let Some(counter_decrement_location) =
            remap_comparison_location(record.counter_decrement_location, remapped_slots)
        else {
            continue;
        };
        let Some(timeout_witness_location) =
            remap_comparison_location(record.timeout_witness_location, remapped_slots)
        else {
            continue;
        };
        let mut retained = record.clone();
        retained.sequence_slot = sequence_slot;
        retained.counter_initialization_location = counter_initialization_location;
        retained.status_location = status_location;
        retained.counter_decrement_location = counter_decrement_location;
        retained.timeout_witness_location = timeout_witness_location;
        local_lr_sc_protocols.push(retained);
        retained_protocols.insert(protocol);
    }

    let mut lr_sc_protocols = Vec::new();
    for record in &original.cross_hart_lr_sc_protocols {
        let victim_slot = remapped_slots
            .get(&record.victim_hart_id)
            .and_then(|slots| slots.get(&record.victim_slot))
            .copied();
        let aggressor_slot = remapped_slots
            .get(&record.aggressor_hart_id)
            .and_then(|slots| slots.get(&record.aggressor_slot))
            .copied();
        let descriptor_is_complete = record.memory_object.as_ref().is_some_and(|object| {
            !object.target_symbol.is_empty()
                && !object.writer_symbol.is_empty()
                && object.size_bytes != 0
                && record.writer_address_offset < object.size_bytes
                && available_relocated_symbols.contains(&object.target_symbol)
                && available_relocated_symbols.contains(&object.writer_symbol)
        });
        let Some((victim_slot, aggressor_slot)) = victim_slot.zip(aggressor_slot) else {
            excluded_slots.insert((record.victim_hart_id, record.victim_slot));
            excluded_slots.insert((record.aggressor_hart_id, record.aggressor_slot));
            continue;
        };
        if !descriptor_is_complete {
            excluded_slots.insert((record.victim_hart_id, record.victim_slot));
            excluded_slots.insert((record.aggressor_hart_id, record.aggressor_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.victim_slot = victim_slot;
        retained.aggressor_slot = aggressor_slot;
        lr_sc_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::LrSc,
            instance_index: record.pair_index,
        });
    }

    let mut shadow_stack_protocols = Vec::new();
    for record in &original.cross_hart_shadow_stack_protocols {
        let hart_a_slot = remapped_slots
            .get(&record.hart_a_id)
            .and_then(|slots| slots.get(&record.hart_a_slot))
            .copied();
        let hart_b_slot = remapped_slots
            .get(&record.hart_b_id)
            .and_then(|slots| slots.get(&record.hart_b_slot))
            .copied();
        let symbols = [
            Some(record.hart_a_stack_slot_label.as_str()),
            Some(record.hart_a_stack_top_label.as_str()),
            Some(record.hart_b_stack_slot_label.as_str()),
            Some(record.hart_b_stack_top_label.as_str()),
            Some(record.hart_a_root_page_table_label.as_str()),
            record.hart_a_intermediate_page_table_label.as_deref(),
            Some(record.hart_a_leaf_page_table_label.as_str()),
            Some(record.hart_b_root_page_table_label.as_str()),
            record.hart_b_intermediate_page_table_label.as_deref(),
            Some(record.hart_b_leaf_page_table_label.as_str()),
        ];
        let metadata_is_complete = record.xlen_word_bytes != 0
            && record.shadow_stack_page_bytes != 0
            && symbols
                .into_iter()
                .flatten()
                .all(|symbol| !symbol.is_empty() && available_relocated_symbols.contains(symbol));
        let Some((hart_a_slot, hart_b_slot)) = hart_a_slot.zip(hart_b_slot) else {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        };
        if !metadata_is_complete {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.hart_a_slot = hart_a_slot;
        retained.hart_b_slot = hart_b_slot;
        shadow_stack_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::ShadowStack,
            instance_index: record.pair_index,
        });
    }

    let mut active_satp_protocols = Vec::new();
    for record in &original.cross_hart_active_satp_protocols {
        let invalidator_slot = remapped_slots
            .get(&record.invalidator_hart_id)
            .and_then(|slots| slots.get(&record.invalidator_slot))
            .copied();
        let writer_slot = remapped_slots
            .get(&record.writer_hart_id)
            .and_then(|slots| slots.get(&record.writer_slot))
            .copied();
        let symbols = [
            Some(record.old_page_label.as_str()),
            Some(record.new_page_label.as_str()),
            Some(record.root_page_table_label.as_str()),
            record.replacement_root_page_table_label.as_deref(),
            record.vs_root_page_table_label.as_deref(),
            record.g_root_page_table_label.as_deref(),
            record.intermediate_page_table_label.as_deref(),
            record.replacement_intermediate_page_table_label.as_deref(),
            Some(record.leaf_page_table_label.as_str()),
            record.replacement_leaf_page_table_label.as_deref(),
            record.initial_leaf_physical_page_label.as_deref(),
            record.replacement_leaf_physical_page_label.as_deref(),
            Some(record.request_label.as_str()),
            Some(record.acknowledge_label.as_str()),
        ];
        let optional_root_sizes_are_complete = record
            .replacement_root_page_table_label
            .as_ref()
            .is_none_or(|_| record.replacement_root_page_table_bytes != 0)
            && record
                .vs_root_page_table_label
                .as_ref()
                .is_none_or(|_| record.vs_root_page_table_bytes != 0)
            && record
                .g_root_page_table_label
                .as_ref()
                .is_none_or(|_| record.g_root_page_table_bytes != 0);
        let metadata_is_complete = record.root_page_table_bytes != 0
            && optional_root_sizes_are_complete
            && symbols
                .into_iter()
                .flatten()
                .all(|symbol| !symbol.is_empty() && available_relocated_symbols.contains(symbol));
        let Some((invalidator_slot, writer_slot)) = invalidator_slot.zip(writer_slot) else {
            excluded_slots.insert((record.invalidator_hart_id, record.invalidator_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        };
        if !metadata_is_complete {
            excluded_slots.insert((record.invalidator_hart_id, record.invalidator_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.invalidator_slot = invalidator_slot;
        retained.writer_slot = writer_slot;
        active_satp_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::ActiveSatp,
            instance_index: record.pair_index,
        });
    }

    // Remote FENCE.I capsules own a complete bounded-poll/code-outcome
    // contract. Keep the metadata only when both original typed slots, every
    // relocation root, the handshake/counter effects, the explicit guard
    // timeout witness, and the patched-code outcome survive. Dropping the
    // record would make a reduced replay reject legitimate postlude LLA roots
    // as arbitrary record-only writes; retaining a partial record would hide a
    // missing protocol witness.
    let mut instruction_fetch_protocols = Vec::new();
    for record in &original.cross_hart_instruction_fetch_protocols {
        let writer_slot = remapped_slots
            .get(&record.writer_hart_id)
            .and_then(|slots| slots.get(&record.writer_slot))
            .copied();
        let executor_slot = remapped_slots
            .get(&record.executor_hart_id)
            .and_then(|slots| slots.get(&record.executor_slot))
            .copied();
        let labels = [
            record.ready_label.as_str(),
            record.code_label.as_str(),
            record.continuation_label.as_str(),
        ];
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartInstructionFetch,
            instance_index: record.pair_index,
        };
        let has_relocation = |hart_id: u32,
                              sequence_slot: usize,
                              phase: riscv_instruction_types::MultihartSequenceEffectPhase,
                              destination: u8,
                              symbol: &str| {
            original.comparison_effects.iter().any(|effect| {
                effect.location.hart_id == hart_id
                    && effect.location.sequence_slot == sequence_slot
                    && effect.location.phase == phase
                    && effect.destination_register == Some(destination)
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::RelocatedAddress {
                            symbol: candidate,
                            addend: 0,
                        } if candidate == symbol
                    )
            })
        };
        let relocation_contract_is_complete = has_relocation(
            record.writer_hart_id,
            record.writer_slot,
            riscv_instruction_types::MultihartSequenceEffectPhase::Pre,
            record.writer_helper_registers[0],
            &record.code_label,
        ) && has_relocation(
            record.writer_hart_id,
            record.writer_slot,
            riscv_instruction_types::MultihartSequenceEffectPhase::Post,
            record.writer_helper_registers[0],
            &record.ready_label,
        ) && has_relocation(
            record.executor_hart_id,
            record.executor_slot,
            riscv_instruction_types::MultihartSequenceEffectPhase::Pre,
            record.executor_helper_registers[0],
            &record.ready_label,
        ) && has_relocation(
            record.executor_hart_id,
            record.executor_slot,
            riscv_instruction_types::MultihartSequenceEffectPhase::Post,
            record.executor_helper_registers[2],
            &record.continuation_label,
        ) && has_relocation(
            record.executor_hart_id,
            record.executor_slot,
            riscv_instruction_types::MultihartSequenceEffectPhase::Post,
            record.executor_helper_registers[0],
            &record.code_label,
        );
        let executor_handshake_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.executor_hart_id
                    && effect.location.sequence_slot == record.executor_slot
                    && effect.destination_register == Some(record.executor_helper_registers[1])
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::HandshakeObservation {
                                protocol: candidate,
                                object_symbol,
                                role: MultihartScheduleRole::CrossHartInstructionFetchExecutorPoll,
                                poll_budget,
                                published_value: 1,
                                timeout_value: 0,
                                timeout_is_failure: false,
                                expected_nonzero_if_observed: true,
                            },
                        } if *candidate == protocol
                            && object_symbol == &record.ready_label
                            && *poll_budget == record.poll_budget
                    )
            })
            .count();
        let executor_counter_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.executor_hart_id
                    && effect.location.sequence_slot == record.executor_slot
                    && effect.destination_register == Some(record.executor_helper_registers[3])
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::BoundedCounter {
                                protocol: candidate,
                                role: MultihartScheduleRole::CrossHartInstructionFetchExecutorPoll,
                                initial,
                                stop_condition: MultihartBoundedStopCondition::PeerNonzeroOrBoundedFallThrough,
                            },
                        } if *candidate == protocol && *initial == record.poll_budget
                    )
            })
            .count();
        let code_outcome_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.executor_hart_id
                    && effect.location.sequence_slot == record.executor_slot
                    && effect.location.phase
                        == riscv_instruction_types::MultihartSequenceEffectPhase::Post
                    && effect.destination_register == Some(record.patched_result_register)
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::InstructionFetchCodeOutcome {
                                protocol: candidate,
                                code_symbol,
                                continuation_symbol,
                                patched_result_register,
                                patched_result_value,
                            },
                        } if *candidate == protocol
                            && code_symbol == &record.code_label
                            && continuation_symbol == &record.continuation_label
                            && *patched_result_register == record.patched_result_register
                            && *patched_result_value == record.patched_result_value
                    )
            })
            .count();
        let timeout_witness_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.executor_hart_id
                    && effect.location.sequence_slot == record.executor_slot
                    && effect.location.phase
                        == riscv_instruction_types::MultihartSequenceEffectPhase::Post
                    && effect.destination_register.is_none()
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::ProtocolTimeoutFailure {
                                protocol: candidate,
                                role: MultihartScheduleRole::CrossHartInstructionFetchExecutorPoll,
                            },
                        } if *candidate == protocol
                    )
            })
            .count();
        let metadata_is_complete = record.poll_budget != 0
            && !record.original_typed_writer_opcode.is_empty()
            && !record.original_typed_executor_opcode.is_empty()
            && labels
                .into_iter()
                .all(|symbol| !symbol.is_empty() && available_relocated_symbols.contains(symbol))
            && relocation_contract_is_complete
            && executor_handshake_effects == 1
            && executor_counter_effects == 2
            && code_outcome_effects == 1
            && timeout_witness_effects == 1;
        let Some((writer_slot, executor_slot)) = writer_slot.zip(executor_slot) else {
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            excluded_slots.insert((record.executor_hart_id, record.executor_slot));
            continue;
        };
        if !metadata_is_complete {
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            excluded_slots.insert((record.executor_hart_id, record.executor_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.writer_slot = writer_slot;
        retained.executor_slot = executor_slot;
        instruction_fetch_protocols.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartInstructionFetch,
            instance_index: record.pair_index,
        });
    }

    // A cross-hart fence's observer loop is meaningful only when its complete
    // schedule oracle survives. In particular, retaining just a handshake
    // load while losing the bounded counter (or the publisher data witness)
    // would turn a partial capsule into an unproven legal-result exemption.
    let mut fence_protocols = Vec::new();
    for record in &original.cross_hart_fence_protocols {
        let publisher_slot = remapped_slots
            .get(&record.publisher_hart_id)
            .and_then(|slots| slots.get(&record.fence_slot))
            .copied();
        let observer_slot = remapped_slots
            .get(&record.observer_hart_id)
            .and_then(|slots| slots.get(&record.observer_slot))
            .copied();
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartFence,
            instance_index: record.pair_index,
        };
        let handshake_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::FenceHandshakeObservation {
                            protocol: candidate,
                            flag_address,
                            role: MultihartScheduleRole::CrossHartFenceObserverPoll,
                            poll_budget,
                            ..
                        },
                    } if *candidate == protocol
                        && *flag_address == record.flag_address
                        && *poll_budget == record.poll_budget
                ) && effect.location.hart_id == record.observer_hart_id
                    && effect.location.sequence_slot == record.observer_slot
            })
            .count();
        let has_publisher_address_scaffolds = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.publisher_hart_id
                    && effect.location.sequence_slot == record.fence_slot
                    && effect.destination_register == Some(record.publisher_helper_registers[0])
                    && matches!(
                        effect.effect,
                        MultihartComparisonEffect::PrivateScaffold { .. }
                    )
            })
            .count()
            == 3;
        let publisher_signal_scaffolds = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.publisher_hart_id
                    && effect.location.sequence_slot == record.fence_slot
                    && effect.destination_register == Some(record.publisher_helper_registers[2])
                    && matches!(
                        effect.effect,
                        MultihartComparisonEffect::PrivateScaffold { .. }
                    )
            })
            .count();
        let observer_address_scaffolds = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.observer_hart_id
                    && effect.location.sequence_slot == record.observer_slot
                    && effect.destination_register == Some(record.observer_helper_registers[0])
                    && matches!(
                        effect.effect,
                        MultihartComparisonEffect::PrivateScaffold { .. }
                    )
            })
            .count();
        let counter_effects = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                effect.location.hart_id == record.observer_hart_id
                    && effect.location.sequence_slot == record.observer_slot
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::BoundedCounter {
                                protocol: candidate,
                                role: MultihartScheduleRole::CrossHartFenceObserverPoll,
                                initial,
                                stop_condition:
                                    MultihartBoundedStopCondition::PeerNonzeroOrBoundedFallThrough,
                            },
                        } if *candidate == protocol && *initial == record.poll_budget
                    )
            })
            .count();
        let expected_data_observations = match record.scenario {
            CrossHartFenceScenario::LoadFenceLoadObserved => 2,
            CrossHartFenceScenario::StoreFenceLoadObserved
            | CrossHartFenceScenario::LoadFenceStoreObserved => 1,
            CrossHartFenceScenario::StoreFenceStoreObserved => 0,
        };
        let data_observation_count = original
            .comparison_effects
            .iter()
            .filter(|effect| {
                (matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::FenceDataObservation {
                            protocol: candidate,
                            data_address,
                        },
                    } if *candidate == protocol && *data_address == record.data_address
                ) || matches!(
                    &effect.effect,
                    MultihartComparisonEffect::RecordOnlyRegister {
                        reason: MultihartRecordOnlyReason::FenceDataObservation
                    }
                )) && effect.location.hart_id == record.publisher_hart_id
                    && effect.location.sequence_slot == record.fence_slot
            })
            .count();
        let metadata_is_complete = record.data_address != record.flag_address
            && record.data_address % 4 == 0
            && record.flag_address % 4 == 0
            && record.poll_budget != 0
            && !record.original_typed_fence_opcode.is_empty()
            && !record.original_typed_observer_opcode.is_empty()
            && has_publisher_address_scaffolds
            && publisher_signal_scaffolds == 1
            && observer_address_scaffolds == 1
            && handshake_effects == 1
            && counter_effects == 2
            && data_observation_count == expected_data_observations;
        let Some((publisher_slot, observer_slot)) = publisher_slot.zip(observer_slot) else {
            excluded_slots.insert((record.publisher_hart_id, record.fence_slot));
            excluded_slots.insert((record.observer_hart_id, record.observer_slot));
            continue;
        };
        if !metadata_is_complete {
            excluded_slots.insert((record.publisher_hart_id, record.fence_slot));
            excluded_slots.insert((record.observer_hart_id, record.observer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.fence_slot = publisher_slot;
        retained.observer_slot = observer_slot;
        fence_protocols.push(retained);
        retained_protocols.insert(protocol);
    }

    // Keep stack-frame, table-jump, and translation-fence capsules only as
    // complete protocol units. Their generated helper labels are recovered
    // from exact comparison effects; a missing side or witness excludes both
    // original slots so reduction cannot leave a blind schedule exemption.
    let protocol_slots =
        |a_hart: u32, a_slot: usize, b_hart: u32, b_slot: usize| -> Option<(usize, usize)> {
            remapped_slots
                .get(&a_hart)
                .and_then(|slots| slots.get(&a_slot))
                .copied()
                .zip(
                    remapped_slots
                        .get(&b_hart)
                        .and_then(|slots| slots.get(&b_slot))
                        .copied(),
                )
        };
    let has_family_effect = |family: MultihartComparisonProtocolFamily,
                             instance_index: usize,
                             hart_id: u32,
                             sequence_slot: usize| {
        original.comparison_effects.iter().any(|effect| {
            effect.location.hart_id == hart_id
                && effect.location.sequence_slot == sequence_slot
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty { property }
                        if match property {
                            MultihartScheduleProperty::HandshakeObservation { protocol, .. }
                            | MultihartScheduleProperty::FenceHandshakeObservation { protocol, .. }
                            | MultihartScheduleProperty::BoundedCounter { protocol, .. }
                            | MultihartScheduleProperty::ProtocolTimeoutFailure { protocol, .. }
                            | MultihartScheduleProperty::LrScStatus { protocol, .. }
                            | MultihartScheduleProperty::LrScFinalValue { protocol, .. }
                            | MultihartScheduleProperty::ActiveSatpLoad { protocol, .. }
                            | MultihartScheduleProperty::InstructionFetchCodeOutcome { protocol, .. }
                            | MultihartScheduleProperty::FenceDataObservation { protocol, .. } => {
                                protocol.family == family
                                    && protocol.instance_index == instance_index
                            }
                        }
                )
        })
    };
    let mut stack_frame_protocols = Vec::new();
    for record in &original.cross_hart_stack_frame_protocols {
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartStackFrame,
            instance_index: record.pair_index,
        };
        let complete_side = |hart_id: u32, slot: usize, helpers: [u8; 4]| {
            let handshakes = original
                .comparison_effects
                .iter()
                .filter(|effect| {
                    effect.location.hart_id == hart_id
                        && effect.location.sequence_slot == slot
                        && effect.destination_register == Some(helpers[1])
                        && matches!(
                            &effect.effect,
                            MultihartComparisonEffect::ScheduleProperty {
                                property: MultihartScheduleProperty::HandshakeObservation {
                                    protocol: candidate,
                                    role: MultihartScheduleRole::CrossHartStackFrameLaunchPoll,
                                    poll_budget,
                                    ..
                                },
                            } if *candidate == protocol && *poll_budget == record.poll_budget
                        )
                })
                .count();
            let counters = original
                .comparison_effects
                .iter()
                .filter(|effect| {
                    effect.location.hart_id == hart_id
                        && effect.location.sequence_slot == slot
                        && effect.destination_register == Some(helpers[3])
                        && matches!(
                            &effect.effect,
                            MultihartComparisonEffect::ScheduleProperty {
                                property: MultihartScheduleProperty::BoundedCounter {
                                    protocol: candidate,
                                    role: MultihartScheduleRole::CrossHartStackFrameLaunchPoll,
                                    initial,
                                    ..
                                },
                            } if *candidate == protocol && *initial == record.poll_budget
                        )
                })
                .count();
            handshakes == 1 && counters == 2
        };
        let slots = protocol_slots(
            record.stack_hart_id,
            record.stack_slot,
            record.peer_hart_id,
            record.peer_slot,
        );
        let complete = slots.is_some()
            && record.poll_budget != 0
            && !record.original_typed_stack_opcode.is_empty()
            && !record.original_typed_peer_opcode.is_empty()
            && complete_side(
                record.stack_hart_id,
                record.stack_slot,
                record.stack_helper_registers,
            )
            && complete_side(
                record.peer_hart_id,
                record.peer_slot,
                record.peer_helper_registers,
            )
            && has_family_effect(
                protocol.family,
                protocol.instance_index,
                record.stack_hart_id,
                record.stack_slot,
            );
        let Some((stack_slot, peer_slot)) = slots else {
            excluded_slots.insert((record.stack_hart_id, record.stack_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.stack_hart_id, record.stack_slot));
            excluded_slots.insert((record.peer_hart_id, record.peer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.stack_slot = stack_slot;
        retained.peer_slot = peer_slot;
        stack_frame_protocols.push(retained);
        retained_protocols.insert(protocol);
    }

    let mut table_jump_protocols = Vec::new();
    for record in &original.cross_hart_table_jump_protocols {
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartTableJump,
            instance_index: record.pair_index,
        };
        let slots = protocol_slots(
            record.executor_hart_id,
            record.table_jump_slot,
            record.writer_hart_id,
            record.writer_slot,
        );
        let executor_poll = slots.is_some_and(|_| {
            let handshake = original
                .comparison_effects
                .iter()
                .filter(|effect| {
                    effect.location.hart_id == record.executor_hart_id
                        && effect.location.sequence_slot == record.table_jump_slot
                        && effect.destination_register == Some(record.executor_helper_registers[1])
                        && matches!(
                            &effect.effect,
                            MultihartComparisonEffect::ScheduleProperty {
                                property: MultihartScheduleProperty::HandshakeObservation {
                                    protocol: candidate,
                                    role: MultihartScheduleRole::CrossHartTableJumpExecutorPoll,
                                    poll_budget,
                                    ..
                                },
                            } if *candidate == protocol && *poll_budget == record.poll_budget
                        )
                })
                .count();
            let counters = original
                .comparison_effects
                .iter()
                .filter(|effect| {
                    effect.location.hart_id == record.executor_hart_id
                        && effect.location.sequence_slot == record.table_jump_slot
                        && effect.destination_register == Some(record.executor_helper_registers[3])
                        && matches!(
                            &effect.effect,
                            MultihartComparisonEffect::ScheduleProperty {
                                property: MultihartScheduleProperty::BoundedCounter {
                                    protocol: candidate,
                                    role: MultihartScheduleRole::CrossHartTableJumpExecutorPoll,
                                    initial,
                                    ..
                                },
                            } if *candidate == protocol && *initial == record.poll_budget
                        )
                })
                .count();
            handshake == 1 && counters == 2
        });
        let complete = slots.is_some()
            && record.poll_budget != 0
            && record.entry_width_bytes == record.writer_access_width_bytes
            && !record.ready_label.is_empty()
            && !record.table_label.is_empty()
            && !record.table_entry_label.is_empty()
            && !record.replacement_trampoline_label.is_empty()
            && !record.continuation_label.is_empty()
            && executor_poll;
        let Some((executor_slot, writer_slot)) = slots else {
            excluded_slots.insert((record.executor_hart_id, record.table_jump_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.executor_hart_id, record.table_jump_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.table_jump_slot = executor_slot;
        retained.writer_slot = writer_slot;
        table_jump_protocols.push(retained);
        retained_protocols.insert(protocol);
    }

    let mut translation_fence_protocols = Vec::new();
    for record in &original.cross_hart_translation_fence_protocols {
        let protocol = MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CrossHartTranslationFence,
            instance_index: record.pair_index,
        };
        let slots = protocol_slots(
            record.invalidator_hart_id,
            record.invalidator_slot,
            record.writer_hart_id,
            record.writer_slot,
        );
        let writer_poll = original.comparison_effects.iter().filter(|effect| {
            effect.location.hart_id == record.writer_hart_id
                && effect.location.sequence_slot == record.writer_slot
                && effect.destination_register == Some(record.writer_helper_registers[3])
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::HandshakeObservation {
                            protocol: candidate,
                            role: MultihartScheduleRole::CrossHartTranslationFenceWriterRequestPoll,
                            poll_budget,
                            ..
                        },
                    } if *candidate == protocol && *poll_budget == record.poll_budget
                )
        }).count();
        let writer_counters = original.comparison_effects.iter().filter(|effect| {
            effect.location.hart_id == record.writer_hart_id
                && effect.location.sequence_slot == record.writer_slot
                && effect.destination_register == Some(record.writer_helper_registers[5])
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::BoundedCounter {
                            protocol: candidate,
                            role: MultihartScheduleRole::CrossHartTranslationFenceWriterRequestPoll,
                            initial,
                            ..
                        },
                    } if *candidate == protocol && *initial == record.poll_budget
                )
        }).count();
        let invalidator_poll = original.comparison_effects.iter().filter(|effect| {
            effect.location.hart_id == record.invalidator_hart_id
                && effect.location.sequence_slot == record.invalidator_slot
                && effect.destination_register == Some(record.invalidator_helper_registers[3])
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::HandshakeObservation {
                            protocol: candidate,
                            role: MultihartScheduleRole::CrossHartTranslationFenceInvalidatorAcknowledgementPoll,
                            ..
                        },
                    } if *candidate == protocol
                )
        }).count();
        let invalidator_counters = original.comparison_effects.iter().filter(|effect| {
            effect.location.hart_id == record.invalidator_hart_id
                && effect.location.sequence_slot == record.invalidator_slot
                && effect.destination_register == Some(record.invalidator_helper_registers[5])
                && matches!(
                    &effect.effect,
                    MultihartComparisonEffect::ScheduleProperty {
                        property: MultihartScheduleProperty::BoundedCounter {
                            protocol: candidate,
                            role: MultihartScheduleRole::CrossHartTranslationFenceInvalidatorAcknowledgementPoll,
                            ..
                        },
                    } if *candidate == protocol
                )
        }).count();
        let expected_invalidator = usize::from(record.peer_write_must_precede_target);
        let complete = slots.is_some()
            && record.poll_budget != 0
            && matches!(record.pte_width_bytes, 4 | 8)
            && record.local_invalidation_only
            && !record.active_translation_mapping
            && [
                record.pte_metadata_label.as_str(),
                record.request_label.as_str(),
                record.acknowledge_label.as_str(),
            ]
            .into_iter()
            .all(|symbol| !symbol.is_empty() && available_relocated_symbols.contains(symbol))
            && writer_poll == 1
            && writer_counters == 2
            && invalidator_poll == expected_invalidator
            && invalidator_counters == expected_invalidator;
        let Some((invalidator_slot, writer_slot)) = slots else {
            excluded_slots.insert((record.invalidator_hart_id, record.invalidator_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        };
        if !complete {
            excluded_slots.insert((record.invalidator_hart_id, record.invalidator_slot));
            excluded_slots.insert((record.writer_hart_id, record.writer_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.invalidator_slot = invalidator_slot;
        retained.writer_slot = writer_slot;
        translation_fence_protocols.push(retained);
        retained_protocols.insert(protocol);
    }

    // Generic coupled slots and hotspot members are ownership units.  Keep an
    // endpoint only when the complete unit still has an exact slot mapping;
    // otherwise exclude both sides so their RecordOnly/schedule effects do
    // not survive as orphan metadata in a reduced testcase.
    let is_generic_coupled_slot = |pair: &riscv_instruction_types::MultihartCoupledSlot| {
        matches!(
            pair.interaction_kind,
            riscv_instruction_types::MultihartInteractionKind::PlainMemory
                | riscv_instruction_types::MultihartInteractionKind::AtomicContention
                | riscv_instruction_types::MultihartInteractionKind::AtomicWithPlainMemory
                | riscv_instruction_types::MultihartInteractionKind::CorrelatedHartLocalRegisters
        )
    };
    for pair in original
        .coupled_slots
        .iter()
        .filter(|pair| is_generic_coupled_slot(pair))
    {
        let complete = remap_slot(pair.hart_a_id, pair.hart_a_slot)
            .zip(remap_slot(pair.hart_b_id, pair.hart_b_slot))
            .is_some_and(|_| {
                !excluded_slots.contains(&(pair.hart_a_id, pair.hart_a_slot))
                    && !excluded_slots.contains(&(pair.hart_b_id, pair.hart_b_slot))
            });
        if !complete {
            excluded_slots.insert((pair.hart_a_id, pair.hart_a_slot));
            excluded_slots.insert((pair.hart_b_id, pair.hart_b_slot));
        }
    }

    let mut hotspot_groups = Vec::new();
    for group in &original.hotspot_groups {
        let complete = group.members.iter().all(|member| {
            remap_slot(member.hart_id, member.slot).is_some()
                && !excluded_slots.contains(&(member.hart_id, member.slot))
        });
        if !complete {
            for member in &group.members {
                excluded_slots.insert((member.hart_id, member.slot));
            }
            continue;
        }
        let mut retained = group.clone();
        for member in &mut retained.members {
            member.slot = remap_slot(member.hart_id, member.slot)
                .expect("hotspot member mapping checked above");
        }
        hotspot_groups.push(retained);
    }

    // Coupled-target launch helpers are part of the sequence prefix, so a
    // sequence-slot reduction keeps the complete capsule whenever both
    // target slots survive.  Older reducer code rebuilt the plan with an
    // empty rendezvous list; its relocation effects survived, but the exact
    // poll-counter/handshake properties did not.  That made a legal
    // schedule-dependent `addi counter,counter,-1` look like an ordinary GPR
    // mismatch in reduced replay.  Retain the record only after checking both
    // sides' typed witnesses, so a partial capsule never creates a schedule
    // exemption.
    let coupled_launch_effects_complete =
        |record: &CoupledTargetRendezvousRecord,
         hart_id: u32,
         sequence_slot: usize,
         helpers: [u8; 4]| {
            let protocol = MultihartComparisonProtocolReference {
                family: MultihartComparisonProtocolFamily::CoupledTargetRendezvous,
                instance_index: record.pair_index,
            };
            let counter_effects = original
                .comparison_effects
                .iter()
                .filter(|effect| {
                    effect.location.hart_id == hart_id
                        && effect.location.sequence_slot == sequence_slot
                        && effect.destination_register == Some(helpers[3])
                        && matches!(
                            &effect.effect,
                            MultihartComparisonEffect::ScheduleProperty {
                                property: MultihartScheduleProperty::BoundedCounter {
                                    protocol: candidate,
                                    role: MultihartScheduleRole::CoupledTargetLaunchPoll,
                                    initial,
                                    stop_condition: MultihartBoundedStopCondition::PeerNonzeroOrBoundedFallThrough,
                                },
                            } if *candidate == protocol && *initial == record.poll_budget
                        )
                })
                .count();
            let handshake_effect = original.comparison_effects.iter().any(|effect| {
                effect.location.hart_id == hart_id
                    && effect.location.sequence_slot == sequence_slot
                    && effect.destination_register == Some(helpers[1])
                    && matches!(
                        &effect.effect,
                        MultihartComparisonEffect::ScheduleProperty {
                            property: MultihartScheduleProperty::HandshakeObservation {
                                protocol: candidate,
                                role: MultihartScheduleRole::CoupledTargetLaunchPoll,
                                poll_budget,
                                timeout_is_failure: false,
                                ..
                            },
                        } if *candidate == protocol && *poll_budget == record.poll_budget
                    )
            });
            counter_effects >= 2 && handshake_effect
        };

    let mut coupled_target_rendezvous = Vec::new();
    for record in &original.coupled_target_rendezvous {
        let Some(hart_a_slot) = remap_slot(record.hart_a_id, record.hart_a_slot) else {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        };
        let Some(hart_b_slot) = remap_slot(record.hart_b_id, record.hart_b_slot) else {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        };
        let has_generic_pair = original.coupled_slots.iter().any(|pair| {
            is_generic_coupled_slot(pair)
                && pair.hart_a_id == record.hart_a_id
                && pair.hart_a_slot == record.hart_a_slot
                && pair.hart_b_id == record.hart_b_id
                && pair.hart_b_slot == record.hart_b_slot
        });
        if !has_generic_pair
            || excluded_slots.contains(&(record.hart_a_id, record.hart_a_slot))
            || excluded_slots.contains(&(record.hart_b_id, record.hart_b_slot))
        {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        }
        if !coupled_launch_effects_complete(
            record,
            record.hart_a_id,
            record.hart_a_slot,
            record.hart_a_helper_registers,
        ) || !coupled_launch_effects_complete(
            record,
            record.hart_b_id,
            record.hart_b_slot,
            record.hart_b_helper_registers,
        ) {
            excluded_slots.insert((record.hart_a_id, record.hart_a_slot));
            excluded_slots.insert((record.hart_b_id, record.hart_b_slot));
            continue;
        }
        let mut retained = record.clone();
        retained.hart_a_slot = hart_a_slot;
        retained.hart_b_slot = hart_b_slot;
        coupled_target_rendezvous.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::CoupledTargetRendezvous,
            instance_index: record.pair_index,
        });
    }

    // Hotspot rendezvous is an N-way protocol.  Remap every member together
    // and retain its protocol identity only when the full member set remains.
    let mut hotspot_rendezvous = Vec::new();
    let mut dropped_hotspot_groups = BTreeSet::new();
    for record in &original.hotspot_rendezvous {
        let Some(group) = hotspot_groups
            .iter()
            .find(|group| group.group_index == record.group_index)
        else {
            dropped_hotspot_groups.insert(record.group_index);
            continue;
        };
        let Some(original_group) = original
            .hotspot_groups
            .iter()
            .find(|group| group.group_index == record.group_index)
        else {
            continue;
        };
        let record_members = record
            .members
            .iter()
            .map(|member| (member.hart_id, member.slot))
            .collect::<BTreeSet<_>>();
        let expected_members = original_group
            .members
            .iter()
            .map(|member| (member.hart_id, member.slot))
            .collect::<BTreeSet<_>>();
        let complete = record.members.len() == group.members.len()
            && record_members == expected_members
            && original_group.members.iter().all(|member| {
                remap_slot(member.hart_id, member.slot).is_some()
                    && !excluded_slots.contains(&(member.hart_id, member.slot))
            });
        if !complete {
            dropped_hotspot_groups.insert(record.group_index);
            for member in &original_group.members {
                excluded_slots.insert((member.hart_id, member.slot));
            }
            continue;
        }
        let mut retained = record.clone();
        for member in &mut retained.members {
            member.slot = remap_slot(member.hart_id, member.slot)
                .expect("hotspot rendezvous member mapping checked above");
        }
        hotspot_rendezvous.push(retained);
        retained_protocols.insert(MultihartComparisonProtocolReference {
            family: MultihartComparisonProtocolFamily::HotspotRendezvous,
            instance_index: record.group_index,
        });
    }
    if !dropped_hotspot_groups.is_empty() {
        for group in &original.hotspot_groups {
            if dropped_hotspot_groups.contains(&group.group_index) {
                for member in &group.members {
                    excluded_slots.insert((member.hart_id, member.slot));
                }
            }
        }
        hotspot_groups.retain(|group| !dropped_hotspot_groups.contains(&group.group_index));
        hotspot_rendezvous.retain(|record| !dropped_hotspot_groups.contains(&record.group_index));
    }

    // Every stateful family above is reduced independently, but protocol
    // endpoints may overlap.  For example, a translation-fence writer can
    // also be the peer byte access of an NTL capsule.  A later family may
    // therefore invalidate a record that an earlier loop tentatively kept.
    // `excluded_slots` is keyed by original locations while retained records
    // contain remapped locations, so build one ownership index from the
    // corresponding original records and reconcile all families together.
    let mut protocol_endpoints =
        BTreeMap::<MultihartComparisonProtocolReference, BTreeSet<(u32, usize)>>::new();
    let mut add_protocol_endpoints =
        |family: MultihartComparisonProtocolFamily,
         instance_index: usize,
         endpoints: &[(u32, usize)]| {
            protocol_endpoints
                .entry(MultihartComparisonProtocolReference {
                    family,
                    instance_index,
                })
                .or_default()
                .extend(endpoints.iter().copied());
        };

    for record in &local_lr_sc_protocols {
        if let Some(source) = original
            .local_lr_sc_retry_protocols
            .iter()
            .find(|candidate| candidate.instance_index == record.instance_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::LocalLrSc,
                record.instance_index,
                &[(source.hart_id, source.sequence_slot)],
            );
        }
    }
    for record in &lr_sc_protocols {
        if let Some(source) = original
            .cross_hart_lr_sc_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::LrSc,
                record.pair_index,
                &[
                    (source.victim_hart_id, source.victim_slot),
                    (source.aggressor_hart_id, source.aggressor_slot),
                ],
            );
        }
    }
    for record in &shadow_stack_protocols {
        if let Some(source) = original
            .cross_hart_shadow_stack_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::ShadowStack,
                record.pair_index,
                &[
                    (source.hart_a_id, source.hart_a_slot),
                    (source.hart_b_id, source.hart_b_slot),
                ],
            );
        }
    }
    for record in &active_satp_protocols {
        if let Some(source) = original
            .cross_hart_active_satp_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::ActiveSatp,
                record.pair_index,
                &[
                    (source.invalidator_hart_id, source.invalidator_slot),
                    (source.writer_hart_id, source.writer_slot),
                ],
            );
        }
    }
    for record in &instruction_fetch_protocols {
        if let Some(source) = original
            .cross_hart_instruction_fetch_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartInstructionFetch,
                record.pair_index,
                &[
                    (source.writer_hart_id, source.writer_slot),
                    (source.executor_hart_id, source.executor_slot),
                ],
            );
        }
    }
    for record in &fence_protocols {
        if let Some(source) = original
            .cross_hart_fence_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartFence,
                record.pair_index,
                &[
                    (source.publisher_hart_id, source.fence_slot),
                    (source.observer_hart_id, source.observer_slot),
                ],
            );
        }
    }
    for record in &stack_frame_protocols {
        if let Some(source) = original
            .cross_hart_stack_frame_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartStackFrame,
                record.pair_index,
                &[
                    (source.stack_hart_id, source.stack_slot),
                    (source.peer_hart_id, source.peer_slot),
                ],
            );
        }
    }
    for record in &table_jump_protocols {
        if let Some(source) = original
            .cross_hart_table_jump_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartTableJump,
                record.pair_index,
                &[
                    (source.executor_hart_id, source.table_jump_slot),
                    (source.writer_hart_id, source.writer_slot),
                ],
            );
        }
    }
    for record in &translation_fence_protocols {
        if let Some(source) = original
            .cross_hart_translation_fence_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartTranslationFence,
                record.pair_index,
                &[
                    (source.invalidator_hart_id, source.invalidator_slot),
                    (source.writer_hart_id, source.writer_slot),
                ],
            );
        }
    }
    for record in &non_temporal_hint_protocols {
        if let Some(source) = original
            .cross_hart_non_temporal_hint_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartNonTemporalHint,
                record.pair_index,
                &[
                    (source.hinted_hart_id, source.hint_slot),
                    (source.hinted_hart_id, source.hinted_memory_slot),
                    (source.peer_hart_id, source.peer_slot),
                ],
            );
        }
    }
    for record in &zawrs_protocols {
        if let Some(source) = original
            .cross_hart_zawrs_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartZawrs,
                record.pair_index,
                &[
                    (source.victim_hart_id, source.wait_slot),
                    (source.writer_hart_id, source.writer_slot),
                ],
            );
        }
    }
    for record in &cmo_protocols {
        if let Some(source) = original
            .cross_hart_cmo_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartCmo,
                record.pair_index,
                &[
                    (source.operator_hart_id, source.cmo_slot),
                    (source.observer_hart_id, source.observer_slot),
                ],
            );
        }
    }
    for record in &vector_memory_protocols {
        if let Some(source) = original
            .cross_hart_vector_memory_protocols
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CrossHartVectorMemory,
                record.pair_index,
                &[
                    (source.vector_hart_id, source.vector_slot),
                    (source.peer_hart_id, source.peer_slot),
                ],
            );
        }
    }
    for record in &coupled_target_rendezvous {
        if let Some(source) = original
            .coupled_target_rendezvous
            .iter()
            .find(|candidate| candidate.pair_index == record.pair_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::CoupledTargetRendezvous,
                record.pair_index,
                &[
                    (source.hart_a_id, source.hart_a_slot),
                    (source.hart_b_id, source.hart_b_slot),
                ],
            );
        }
    }
    for record in &hotspot_rendezvous {
        if let Some(source) = original
            .hotspot_groups
            .iter()
            .find(|candidate| candidate.group_index == record.group_index)
        {
            add_protocol_endpoints(
                MultihartComparisonProtocolFamily::HotspotRendezvous,
                record.group_index,
                &source
                    .members
                    .iter()
                    .map(|member| (member.hart_id, member.slot))
                    .collect::<Vec<_>>(),
            );
        }
    }
    drop(add_protocol_endpoints);

    // Dropping one capsule excludes its complete endpoint unit.  Repeating
    // until no endpoint grows handles capsules that share an endpoint while
    // retaining the exact original/remapped distinction above.
    loop {
        let dropped = protocol_endpoints
            .iter()
            .filter(|(_, endpoints)| {
                endpoints
                    .iter()
                    .any(|endpoint| excluded_slots.contains(endpoint))
            })
            .map(|(protocol, _)| *protocol)
            .filter(|protocol| retained_protocols.contains(protocol))
            .collect::<Vec<_>>();
        if dropped.is_empty() {
            break;
        }
        for protocol in dropped {
            retained_protocols.remove(&protocol);
            if let Some(endpoints) = protocol_endpoints.get(&protocol) {
                excluded_slots.extend(endpoints.iter().copied());
            }
        }
    }
    retained_protocols.retain(|protocol| protocol_endpoints.contains_key(protocol));

    let protocol_is_retained = |family, instance_index| {
        retained_protocols.contains(&MultihartComparisonProtocolReference {
            family,
            instance_index,
        })
    };
    local_lr_sc_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::LocalLrSc,
            record.instance_index,
        )
    });
    lr_sc_protocols.retain(|record| {
        protocol_is_retained(MultihartComparisonProtocolFamily::LrSc, record.pair_index)
    });
    shadow_stack_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::ShadowStack,
            record.pair_index,
        )
    });
    active_satp_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::ActiveSatp,
            record.pair_index,
        )
    });
    instruction_fetch_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartInstructionFetch,
            record.pair_index,
        )
    });
    fence_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartFence,
            record.pair_index,
        )
    });
    stack_frame_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartStackFrame,
            record.pair_index,
        )
    });
    table_jump_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartTableJump,
            record.pair_index,
        )
    });
    translation_fence_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartTranslationFence,
            record.pair_index,
        )
    });
    non_temporal_hint_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartNonTemporalHint,
            record.pair_index,
        )
    });
    zawrs_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartZawrs,
            record.pair_index,
        )
    });
    cmo_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartCmo,
            record.pair_index,
        )
    });
    vector_memory_protocols.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CrossHartVectorMemory,
            record.pair_index,
        )
    });
    coupled_target_rendezvous.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::CoupledTargetRendezvous,
            record.pair_index,
        )
    });
    hotspot_rendezvous.retain(|record| {
        protocol_is_retained(
            MultihartComparisonProtocolFamily::HotspotRendezvous,
            record.group_index,
        )
    });
    hotspot_groups.retain(|group| {
        original
            .hotspot_groups
            .iter()
            .find(|candidate| candidate.group_index == group.group_index)
            .is_some_and(|source| {
                source
                    .members
                    .iter()
                    .all(|member| !excluded_slots.contains(&(member.hart_id, member.slot)))
            })
    });

    // Preserve the shared coupled-slot index itself.  Family-specific
    // reducers mark incomplete capsules in `excluded_slots`; generic pairs
    // are retained independently of whether they have a rendezvous record.
    let mut retained_specialized_endpoints = BTreeSet::new();
    for record in &lr_sc_protocols {
        retained_specialized_endpoints.insert((record.victim_hart_id, record.victim_slot));
        retained_specialized_endpoints.insert((record.aggressor_hart_id, record.aggressor_slot));
    }
    for record in &shadow_stack_protocols {
        retained_specialized_endpoints.insert((record.hart_a_id, record.hart_a_slot));
        retained_specialized_endpoints.insert((record.hart_b_id, record.hart_b_slot));
    }
    for record in &active_satp_protocols {
        retained_specialized_endpoints
            .insert((record.invalidator_hart_id, record.invalidator_slot));
        retained_specialized_endpoints.insert((record.writer_hart_id, record.writer_slot));
    }
    for record in &stack_frame_protocols {
        retained_specialized_endpoints.insert((record.stack_hart_id, record.stack_slot));
        retained_specialized_endpoints.insert((record.peer_hart_id, record.peer_slot));
    }
    for record in &table_jump_protocols {
        retained_specialized_endpoints.insert((record.executor_hart_id, record.table_jump_slot));
        retained_specialized_endpoints.insert((record.writer_hart_id, record.writer_slot));
    }
    for record in &translation_fence_protocols {
        retained_specialized_endpoints
            .insert((record.invalidator_hart_id, record.invalidator_slot));
        retained_specialized_endpoints.insert((record.writer_hart_id, record.writer_slot));
    }
    for record in &instruction_fetch_protocols {
        retained_specialized_endpoints.insert((record.writer_hart_id, record.writer_slot));
        retained_specialized_endpoints.insert((record.executor_hart_id, record.executor_slot));
    }
    for record in &fence_protocols {
        retained_specialized_endpoints.insert((record.publisher_hart_id, record.fence_slot));
        retained_specialized_endpoints.insert((record.observer_hart_id, record.observer_slot));
    }
    for record in &non_temporal_hint_protocols {
        retained_specialized_endpoints.insert((record.hinted_hart_id, record.hint_slot));
        retained_specialized_endpoints.insert((record.hinted_hart_id, record.hinted_memory_slot));
        retained_specialized_endpoints.insert((record.peer_hart_id, record.peer_slot));
    }
    for record in &zawrs_protocols {
        retained_specialized_endpoints.insert((record.victim_hart_id, record.wait_slot));
        retained_specialized_endpoints.insert((record.writer_hart_id, record.writer_slot));
    }
    for record in &cmo_protocols {
        retained_specialized_endpoints.insert((record.operator_hart_id, record.cmo_slot));
        retained_specialized_endpoints.insert((record.observer_hart_id, record.observer_slot));
    }
    for record in &vector_memory_protocols {
        retained_specialized_endpoints.insert((record.vector_hart_id, record.vector_slot));
        retained_specialized_endpoints.insert((record.peer_hart_id, record.peer_slot));
    }
    let mut coupled_slots = Vec::new();
    for pair in &original.coupled_slots {
        let Some(hart_a_slot) = remap_slot(pair.hart_a_id, pair.hart_a_slot) else {
            continue;
        };
        let Some(hart_b_slot) = remap_slot(pair.hart_b_id, pair.hart_b_slot) else {
            continue;
        };
        if excluded_slots.contains(&(pair.hart_a_id, pair.hart_a_slot))
            || excluded_slots.contains(&(pair.hart_b_id, pair.hart_b_slot))
        {
            continue;
        }
        if !is_generic_coupled_slot(pair)
            && (!retained_specialized_endpoints.contains(&(pair.hart_a_id, hart_a_slot))
                || !retained_specialized_endpoints.contains(&(pair.hart_b_id, hart_b_slot)))
        {
            continue;
        }
        let mut retained = pair.clone();
        retained.hart_a_slot = hart_a_slot;
        retained.hart_b_slot = hart_b_slot;
        coupled_slots.push(retained);
    }

    let mut comparison_effects = Vec::new();
    for record in &original.comparison_effects {
        if excluded_slots.contains(&(record.location.hart_id, record.location.sequence_slot)) {
            continue;
        }
        let Some(location) = remap_comparison_location(record.location, remapped_slots) else {
            continue;
        };
        if let MultihartComparisonEffect::ScheduleProperty { property } = &record.effect {
            let protocol = match property {
                MultihartScheduleProperty::LrScStatus { protocol, .. }
                | MultihartScheduleProperty::HandshakeObservation { protocol, .. }
                | MultihartScheduleProperty::FenceHandshakeObservation { protocol, .. }
                | MultihartScheduleProperty::BoundedCounter { protocol, .. }
                | MultihartScheduleProperty::ProtocolTimeoutFailure { protocol, .. }
                | MultihartScheduleProperty::LrScFinalValue { protocol, .. }
                | MultihartScheduleProperty::ActiveSatpLoad { protocol, .. }
                | MultihartScheduleProperty::InstructionFetchCodeOutcome { protocol, .. }
                | MultihartScheduleProperty::FenceDataObservation { protocol, .. } => protocol,
            };
            if !retained_protocols.contains(protocol) {
                continue;
            }
        }
        let mut retained = record.clone();
        retained.location = location;
        if remap_derived_comparison_effect_locations(&mut retained.effect, remapped_slots).is_none()
        {
            continue;
        }
        if let MultihartComparisonEffect::DerivedRegister { witnesses, .. } = &retained.effect {
            let all_protocols_retained = witnesses.iter().all(|witness| match witness {
                riscv_instruction_types::MultihartDerivedRegisterWitness::MemoryStore {
                    protocol,
                    ..
                } => retained_protocols.contains(protocol),
                _ => true,
            });
            if !all_protocols_retained {
                continue;
            }
        }
        comparison_effects.push(retained);
    }

    // Removing one nested producer/consumer witness must not leave another
    // derived effect pointing at stale semantics. Compute a small fixed point
    // over exact effect keys; missing links become ordinary observable writes.
    loop {
        let records_snapshot = comparison_effects.clone();
        let keys = comparison_effects
            .iter()
            .map(|record| (record.location, record.destination_register))
            .collect::<BTreeSet<_>>();
        let before = comparison_effects.len();
        comparison_effects.retain(|record| {
            let MultihartComparisonEffect::DerivedRegister {
                expression,
                witnesses,
                ..
            } = &record.effect
            else {
                return true;
            };
            let producers_exist = expression.operands.iter().all(|operand| match operand {
                riscv_instruction_types::MultihartDerivedRegisterOperand::Register {
                    register,
                    producer,
                } => keys.contains(&(*producer, Some(*register))),
                _ => true,
            });
            let consumers_exist = witnesses.iter().all(|witness| match witness {
                riscv_instruction_types::MultihartDerivedRegisterWitness::RegisterOperand {
                    location,
                    source_register,
                    ..
                } => records_snapshot.iter().any(|consumer| {
                    consumer.location == *location
                        && matches!(
                            &consumer.effect,
                            MultihartComparisonEffect::DerivedRegister { expression, .. }
                                if expression.operands.iter().any(|operand| matches!(
                                    operand,
                                    riscv_instruction_types::MultihartDerivedRegisterOperand::Register {
                                        register,
                                        producer,
                                    } if register == source_register && producer == &record.location
                                ))
                        )
                }),
                _ => true,
            });
            producers_exist && consumers_exist
        });
        if comparison_effects.len() == before {
            break;
        }
    }

    if comparison_effects.is_empty()
        && local_lr_sc_protocols.is_empty()
        && lr_sc_protocols.is_empty()
        && shadow_stack_protocols.is_empty()
        && active_satp_protocols.is_empty()
        && stack_frame_protocols.is_empty()
        && table_jump_protocols.is_empty()
        && translation_fence_protocols.is_empty()
        && instruction_fetch_protocols.is_empty()
        && fence_protocols.is_empty()
        && non_temporal_hint_protocols.is_empty()
        && zawrs_protocols.is_empty()
        && cmo_protocols.is_empty()
        && vector_memory_protocols.is_empty()
        && coupled_slots.is_empty()
        && hotspot_groups.is_empty()
    {
        if original.hart_count <= 1 {
            return None;
        }
        // A multi-hart private prefix still needs a realized geometry plan
        // after its final shared capsule is removed. Keep no comparison
        // exemptions or progress directive from the discarded protocols.
        let mut final_slot_counts = vec![0; original.hart_count as usize];
        for hart in harts {
            *final_slot_counts.get_mut(hart.hart_id as usize)? = hart.test.len();
        }
        let mut shared_base_address_sequence_indices =
            vec![BTreeSet::new(); original.hart_count as usize];
        let mut protected_sequence_indices = vec![BTreeSet::new(); original.hart_count as usize];
        for (hart_index, slots) in original
            .shared_base_address_sequence_indices
            .iter()
            .enumerate()
        {
            for slot in slots {
                if !excluded_slots.contains(&(hart_index as u32, *slot))
                    && let Some(mapped) = remap_slot(hart_index as u32, *slot)
                {
                    shared_base_address_sequence_indices[hart_index].insert(mapped);
                }
            }
        }
        for (hart_index, slots) in original.protected_sequence_indices.iter().enumerate() {
            for slot in slots {
                if !excluded_slots.contains(&(hart_index as u32, *slot))
                    && let Some(mapped) = remap_slot(hart_index as u32, *slot)
                {
                    protected_sequence_indices[hart_index].insert(mapped);
                }
            }
        }
        return Some(riscv_instruction_types::MultihartSequencePlan {
            hart_count: original.hart_count,
            original_slot_counts: final_slot_counts.clone(),
            final_slot_counts,
            shared_base_address_sequence_indices,
            protected_sequence_indices,
            memory_layout_contract: original.memory_layout_contract.clone(),
            generator_loops_are_bounded: original.generator_loops_are_bounded,
            ..Default::default()
        });
    }

    let mut final_slot_counts = vec![0usize; original.hart_count as usize];
    for hart in harts {
        let count = final_slot_counts.get_mut(hart.hart_id as usize)?;
        *count = hart.test.len();
    }
    let mut reduced = riscv_instruction_types::MultihartSequencePlan::default();
    reduced.hart_count = original.hart_count;
    reduced.original_slot_counts = final_slot_counts.clone();
    reduced.final_slot_counts = final_slot_counts;
    reduced.schedule = original.schedule.clone();
    if reduced_portable_schedule_stream_matches(&reduced.schedule, harts) == Some(false) {
        // Portable strict schedule coverage is materialized as trailing NOPs
        // on the delayed hart's first sequence. If reduction removes that
        // sequence, discard only the now-unmaterialized schedule metadata;
        // retaining its positive delay point would make the strict validator
        // reject every subsequent candidate.
        reduced.schedule = riscv_instruction_types::MultihartSchedulePlan::default();
    }
    reduced.interaction_graph = original.interaction_graph;
    reduced.interaction_graph_edges = original.interaction_graph_edges.clone();
    reduced.local_lr_sc_retry_protocols = local_lr_sc_protocols;
    reduced.cross_hart_lr_sc_protocols = lr_sc_protocols;
    reduced.cross_hart_shadow_stack_protocols = shadow_stack_protocols;
    reduced.cross_hart_active_satp_protocols = active_satp_protocols;
    reduced.cross_hart_stack_frame_protocols = stack_frame_protocols;
    reduced.cross_hart_table_jump_protocols = table_jump_protocols;
    reduced.cross_hart_translation_fence_protocols = translation_fence_protocols;
    reduced.cross_hart_instruction_fetch_protocols = instruction_fetch_protocols;
    reduced.cross_hart_fence_protocols = fence_protocols;
    reduced.cross_hart_non_temporal_hint_protocols = non_temporal_hint_protocols;
    reduced.cross_hart_zawrs_protocols = zawrs_protocols;
    reduced.cross_hart_cmo_protocols = cmo_protocols;
    reduced.cross_hart_vector_memory_protocols = vector_memory_protocols;
    reduced.coupled_slots = coupled_slots;
    reduced.hotspot_groups = hotspot_groups;
    reduced.coupled_target_rendezvous = coupled_target_rendezvous;
    reduced.hotspot_rendezvous = hotspot_rendezvous;
    reduced.comparison_effects = comparison_effects;
    reduced.target_interaction_count = reduced
        .coupled_slots
        .iter()
        .filter(|pair| is_generic_coupled_slot(pair) && pair.address_topology.is_some())
        .count();
    reduced.target_hotspot_group_count = reduced.hotspot_groups.len();
    reduced.realized_correlated_register_count = reduced
        .coupled_slots
        .iter()
        .filter(|pair| {
            is_generic_coupled_slot(pair)
                && pair.interaction_kind
                    == riscv_instruction_types::MultihartInteractionKind::CorrelatedHartLocalRegisters
        })
        .count();
    let retained_coupled_metadata = reduced.coupled_slots.clone();
    for pair in &retained_coupled_metadata {
        if let Some(scenario) = pair.memory_scenario {
            *reduced
                .realized_memory_scenario_counts
                .entry(scenario)
                .or_insert(0) += 1;
        }
        match pair.address_topology {
            Some(riscv_instruction_types::MultihartAddressTopology::SameAddress) => {
                reduced.realized_shared_memory_count += 1;
            }
            Some(riscv_instruction_types::MultihartAddressTopology::PartialOverlap) => {
                reduced.realized_shared_memory_count += 1;
                reduced.realized_partial_overlap_count += 1;
            }
            Some(riscv_instruction_types::MultihartAddressTopology::SameCacheLine) => {
                reduced.realized_false_sharing_count += 1;
            }
            Some(riscv_instruction_types::MultihartAddressTopology::DifferentCacheLine) => {
                reduced.realized_disjoint_control_count += 1;
            }
            None => {}
        }
    }
    let retained_hotspot_metadata = reduced.hotspot_groups.clone();
    for group in &retained_hotspot_metadata {
        *reduced
            .realized_hotspot_scenario_counts
            .entry(group.scenario)
            .or_insert(0) += 1;
        *reduced
            .realized_hotspot_topology_counts
            .entry(group.topology)
            .or_insert(0) += 1;
    }
    reduced.shared_base_address_sequence_indices =
        vec![BTreeSet::new(); reduced.hart_count as usize];
    reduced.protected_sequence_indices = vec![BTreeSet::new(); reduced.hart_count as usize];
    for (hart_index, slots) in original
        .shared_base_address_sequence_indices
        .iter()
        .enumerate()
    {
        let hart_id = hart_index as u32;
        for slot in slots {
            if excluded_slots.contains(&(hart_id, *slot)) {
                continue;
            }
            if let Some(new_slot) = remap_slot(hart_id, *slot) {
                reduced.shared_base_address_sequence_indices[hart_index].insert(new_slot);
            }
        }
    }
    for (hart_index, slots) in original.protected_sequence_indices.iter().enumerate() {
        let hart_id = hart_index as u32;
        for slot in slots {
            if excluded_slots.contains(&(hart_id, *slot)) {
                continue;
            }
            if let Some(new_slot) = remap_slot(hart_id, *slot) {
                reduced.protected_sequence_indices[hart_index].insert(new_slot);
            }
        }
    }
    for pair in &retained_coupled_metadata {
        for (hart_id, slot) in [
            (pair.hart_a_id, pair.hart_a_slot),
            (pair.hart_b_id, pair.hart_b_slot),
        ] {
            let index = hart_id as usize;
            reduced.protected_sequence_indices[index].insert(slot);
            if pair.address_topology.is_some() {
                reduced.shared_base_address_sequence_indices[index].insert(slot);
            }
        }
    }
    for group in &retained_hotspot_metadata {
        for member in &group.members {
            let index = member.hart_id as usize;
            reduced.protected_sequence_indices[index].insert(member.slot);
            reduced.shared_base_address_sequence_indices[index].insert(member.slot);
        }
    }
    reduced.memory_layout_contract = original.memory_layout_contract.clone();
    reduced.memory_objects = original
        .memory_objects
        .iter()
        .filter(|object| {
            !object.object_id.starts_with("multihart.hotspot.")
                || reduced.hotspot_groups.iter().any(|group| {
                    object.object_id == format!("multihart.hotspot.{}", group.group_index)
                })
        })
        .cloned()
        .collect();
    reduced.lifecycle = original.lifecycle.clone();
    // The provider consumes this ABI contract from one comment directive
    // per hart.  Its proof is tied to the current stream lengths, so derive
    // it again instead of copying bounds from the pre-reduction testcase.
    reduced.execution_progress_bound = original
        .execution_progress_bound
        .as_ref()
        .and_then(|progress| recompute_execution_progress_bound(progress, &reduced, harts));
    reduced.generator_loops_are_bounded = original.generator_loops_are_bounded;
    Some(reduced)
}

/// Rebuild a reduced plan and retain a conservative effect-only fallback when
/// a full protocol plan cannot be validated after reduction.  This is
/// important for the reducer's smallest witnesses: an ordinary `lla` may be
/// the only retained comparison effect once its surrounding protocol helpers
/// have been removed.  Dropping the entire plan in that situation turns a
/// precise relocation rule into a raw address diff.
fn remap_plan_for_reduced_case(
    original: Option<&riscv_instruction_types::MultihartSequencePlan>,
    remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
    updated: &GeneratedTestCase,
) -> Option<riscv_instruction_types::MultihartSequencePlan> {
    let original = original?;
    // A paired-fragment program has no arbitrary instruction spans to cut.
    // Each hart carries one sealed capsule whose INIT/READY/BODY/DONE ordinals
    // are recorded per instance, and the sealed contract permits no
    // between-fragment boundary, so generic slot reduction cannot preserve it:
    // dropping the capsule leaves a hart with no stream, and keeping it leaves
    // every other hart's ordinal space unrebased. Guard the fragment input
    // instead of emitting a reduced case whose plan no longer describes it.
    if original.fragment_plan.is_some() {
        return None;
    }
    let candidate = reduced_comparison_plan(original, remapped_slots, &updated.harts);
    if let Some(plan) = candidate {
        let mut candidate_case = updated.clone();
        candidate_case.multihart_sequence_plan = Some(plan.clone());
        let plan_validation = plan.validate_execution_contracts();
        let effect_validation =
            crate::memory_observation::MultihartComparisonEffectIndex::new(&candidate_case);
        if plan_validation.is_ok() && effect_validation.is_ok() {
            return Some(plan);
        }
    }

    let fallback = reduced_effect_only_plan(original, remapped_slots, &updated.harts)?;
    let mut fallback_case = updated.clone();
    fallback_case.multihart_sequence_plan = Some(fallback.clone());
    if fallback.validate_execution_contracts().is_ok()
        && crate::memory_observation::MultihartComparisonEffectIndex::new(&fallback_case).is_ok()
    {
        Some(fallback)
    } else {
        None
    }
}

/// Keep only comparison effects whose own locations and private witnesses can
/// be mapped exactly.  Protocol/schedule effects are intentionally omitted:
/// without their complete protocol capsules they are not an oracle.  Ordinary
/// architectural writes remain visible to the comparator, while exact
/// relocated, deterministic, and valid private-scaffold observations survive.
fn reduced_effect_only_plan(
    original: &riscv_instruction_types::MultihartSequencePlan,
    remapped_slots: &BTreeMap<u32, BTreeMap<usize, usize>>,
    harts: &[HartProgram],
) -> Option<riscv_instruction_types::MultihartSequencePlan> {
    use riscv_instruction_types::MultihartComparisonEffect;

    let mut comparison_effects = Vec::new();
    for record in &original.comparison_effects {
        if !matches!(
            record.effect,
            MultihartComparisonEffect::RelocatedAddress { .. }
                | MultihartComparisonEffect::DeterministicRegister { .. }
                | MultihartComparisonEffect::PrivateScaffold { .. }
        ) {
            continue;
        }
        let Some(location) = remap_comparison_location(record.location, remapped_slots) else {
            continue;
        };
        let mut retained = record.clone();
        retained.location = location;
        if remap_derived_comparison_effect_locations(&mut retained.effect, remapped_slots).is_none()
        {
            continue;
        }
        comparison_effects.push(retained);
    }
    if comparison_effects.is_empty() {
        return None;
    }

    let final_slot_counts = harts.iter().map(|hart| hart.test.len()).collect::<Vec<_>>();
    let mut reduced = riscv_instruction_types::MultihartSequencePlan {
        hart_count: original.hart_count,
        original_slot_counts: final_slot_counts.clone(),
        final_slot_counts,
        comparison_effects,
        execution_progress_bound: None,
        // The fallback has no generator-owned loop/protocol semantics.  It is
        // a finite, replayable effect table only.
        generator_loops_are_bounded: true,
        ..riscv_instruction_types::MultihartSequencePlan::default()
    };
    reduced.execution_progress_bound = original
        .execution_progress_bound
        .as_ref()
        .and_then(|progress| recompute_execution_progress_bound(progress, &reduced, harts));
    Some(reduced)
}

