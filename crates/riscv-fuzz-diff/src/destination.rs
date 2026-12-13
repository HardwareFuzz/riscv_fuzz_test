//! Differential comparison of architectural side-effect destinations.
//!
//! This policy deliberately ignores written values.  It verifies that two
//! implementations attribute the same source instruction to the same
//! architectural register names and normalized memory byte offsets.  If
//! either implementation reports a precise trap for an instruction, that
//! instruction is excluded from destination comparison because the two
//! implementations may legitimately expose different optional ISA surfaces.

use std::collections::{BTreeMap, BTreeSet};

use riscv_fuzz_plugin_api::{
    ExecutionOutput, InstructionTerminalKind, TraceInstId, canonicalize_register_name,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffectDestinationObservation {
    pub trace_inst_id: TraceInstId,
    pub pcs: Vec<u64>,
    pub decoded_instructions: Vec<String>,
    pub trapped: bool,
    pub register_names: Vec<String>,
    /// Byte offsets from the implementation-specific testcase memory base.
    /// Callers must normalize [`ExecutionOutput`] before comparison.
    pub memory_offsets: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SideEffectDestinationMismatchKind {
    MissingBothTraces,
    MissingReferenceTrace,
    MissingTargetTrace,
    UnexpectedTraceIdentity,
    RegisterDestinations,
    MemoryDestinations,
    RegisterAndMemoryDestinations,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffectDestinationMismatch {
    pub trace_inst_id: TraceInstId,
    pub kind: SideEffectDestinationMismatchKind,
    pub reference: Option<SideEffectDestinationObservation>,
    pub target: Option<SideEffectDestinationObservation>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrapIgnoredInstruction {
    pub trace_inst_id: TraceInstId,
    pub reference_trapped: bool,
    pub target_trapped: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffectDestinationComparison {
    pub reference_core_id: String,
    pub target_core_id: String,
    pub total_trace_instructions: usize,
    pub compared_without_trap: usize,
    pub matching_without_trap: usize,
    pub ignored_due_to_trap: usize,
    pub mismatch_count: usize,
    pub trap_ignored_instructions: Vec<TrapIgnoredInstruction>,
    pub mismatches: Vec<SideEffectDestinationMismatch>,
}

impl SideEffectDestinationComparison {
    pub fn passed(&self) -> bool {
        self.compared_without_trap > 0 && self.mismatches.is_empty()
    }
}

#[derive(Debug, Default)]
struct ObservationAccumulator {
    pcs: BTreeSet<u64>,
    decoded_instructions: BTreeSet<String>,
    trapped: bool,
    register_names: BTreeSet<String>,
    memory_offsets: BTreeSet<u64>,
}

impl ObservationAccumulator {
    fn finish(self, trace_inst_id: TraceInstId) -> SideEffectDestinationObservation {
        SideEffectDestinationObservation {
            trace_inst_id,
            pcs: self.pcs.into_iter().collect(),
            decoded_instructions: self.decoded_instructions.into_iter().collect(),
            trapped: self.trapped,
            register_names: self.register_names.into_iter().collect(),
            memory_offsets: self.memory_offsets.into_iter().collect(),
        }
    }
}

fn destination_observations(
    output: &ExecutionOutput,
) -> BTreeMap<TraceInstId, SideEffectDestinationObservation> {
    let mut observations = BTreeMap::<TraceInstId, ObservationAccumulator>::new();
    for hart in output.per_hart.values() {
        for row in &hart.instructions {
            let Some(trace_inst_id) = row.trace_inst_id else {
                continue;
            };
            let observation = observations.entry(trace_inst_id).or_default();
            observation.pcs.insert(row.pc);
            observation
                .decoded_instructions
                .insert(row.instruction.to_string());
            observation.trapped |= !row.exceptions.is_empty()
                || row.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap)
                || row.timing.retired == Some(false);
            observation
                .register_names
                .extend(row.register_writes.iter().filter_map(|write| {
                    let name = canonicalize_register_name(&write.name)
                        .unwrap_or_else(|| write.name.trim().to_ascii_lowercase());
                    // x0 is architecturally immutable.  Some provider logs
                    // print an attempted rd=x0 write while others correctly
                    // omit it; neither represents an architectural register
                    // side effect, so it must not create a false mismatch.
                    (name != "x0").then_some(name)
                }));
            observation
                .memory_offsets
                .extend(row.memory_writes.iter().map(|write| write.addr));
        }
    }
    observations
        .into_iter()
        .map(|(trace_inst_id, observation)| (trace_inst_id, observation.finish(trace_inst_id)))
        .collect()
}

/// Compare only architectural side-effect destinations.
///
/// Memory writes must already be normalized to offsets from each
/// implementation's testcase memory base.  [`riscv_fuzz_testcase_engine::impls::execute`]
/// performs that normalization before returning its outputs.
pub fn compare_side_effect_destinations(
    reference: &ExecutionOutput,
    target: &ExecutionOutput,
) -> SideEffectDestinationComparison {
    let reference_observations = destination_observations(reference);
    let target_observations = destination_observations(target);
    let trace_inst_ids = reference_observations
        .keys()
        .chain(target_observations.keys())
        .copied()
        .collect::<BTreeSet<_>>();

    compare_observations(
        reference,
        target,
        &reference_observations,
        &target_observations,
        trace_inst_ids,
        None,
    )
}

/// Compare destinations for an explicit caller-supplied source-instruction
/// denominator.
///
/// Unlike [`compare_side_effect_destinations`], this variant detects an
/// instruction that is absent from both logs.  Provider health tests should
/// use it with all traceable input identities so two identical parser gaps
/// cannot silently pass.
pub fn compare_side_effect_destinations_for_expected(
    reference: &ExecutionOutput,
    target: &ExecutionOutput,
    expected_trace_inst_ids: impl IntoIterator<Item = TraceInstId>,
) -> SideEffectDestinationComparison {
    let reference_observations = destination_observations(reference);
    let target_observations = destination_observations(target);
    let expected_trace_inst_ids = expected_trace_inst_ids.into_iter().collect::<BTreeSet<_>>();
    let trace_inst_ids = expected_trace_inst_ids
        .iter()
        .chain(reference_observations.keys())
        .chain(target_observations.keys())
        .copied()
        .collect::<BTreeSet<_>>();

    compare_observations(
        reference,
        target,
        &reference_observations,
        &target_observations,
        trace_inst_ids,
        Some(&expected_trace_inst_ids),
    )
}

/// Compare an explicit subset of the source-instruction denominator.
///
/// Source identities outside `expected_trace_inst_ids` are intentionally not
/// inspected.  This is useful when a health test compares the generated test
/// phase while excluding scheduler-dependent initialization loops.
pub fn compare_side_effect_destinations_for_expected_subset(
    reference: &ExecutionOutput,
    target: &ExecutionOutput,
    expected_trace_inst_ids: impl IntoIterator<Item = TraceInstId>,
) -> SideEffectDestinationComparison {
    let reference_observations = destination_observations(reference);
    let target_observations = destination_observations(target);
    let expected_trace_inst_ids = expected_trace_inst_ids.into_iter().collect::<BTreeSet<_>>();

    compare_observations(
        reference,
        target,
        &reference_observations,
        &target_observations,
        expected_trace_inst_ids.clone(),
        Some(&expected_trace_inst_ids),
    )
}

fn compare_observations(
    reference: &ExecutionOutput,
    target: &ExecutionOutput,
    reference_observations: &BTreeMap<TraceInstId, SideEffectDestinationObservation>,
    target_observations: &BTreeMap<TraceInstId, SideEffectDestinationObservation>,
    trace_inst_ids: BTreeSet<TraceInstId>,
    expected_trace_inst_ids: Option<&BTreeSet<TraceInstId>>,
) -> SideEffectDestinationComparison {
    let mut compared_without_trap = 0usize;
    let mut matching_without_trap = 0usize;
    let mut trap_ignored_instructions = Vec::new();
    let mut mismatches = Vec::new();

    for trace_inst_id in trace_inst_ids.iter().copied() {
        let reference_observation = reference_observations.get(&trace_inst_id);
        let target_observation = target_observations.get(&trace_inst_id);
        let reference_trapped = reference_observation.is_some_and(|row| row.trapped);
        let target_trapped = target_observation.is_some_and(|row| row.trapped);
        if reference_trapped || target_trapped {
            trap_ignored_instructions.push(TrapIgnoredInstruction {
                trace_inst_id,
                reference_trapped,
                target_trapped,
            });
            continue;
        }

        compared_without_trap += 1;
        let kind = if expected_trace_inst_ids
            .is_some_and(|expected| !expected.contains(&trace_inst_id))
        {
            Some(SideEffectDestinationMismatchKind::UnexpectedTraceIdentity)
        } else {
            match (reference_observation, target_observation) {
                (None, None) => Some(SideEffectDestinationMismatchKind::MissingBothTraces),
                (None, Some(_)) => Some(SideEffectDestinationMismatchKind::MissingReferenceTrace),
                (Some(_), None) => Some(SideEffectDestinationMismatchKind::MissingTargetTrace),
                (Some(reference), Some(target)) => {
                    let register_mismatch = reference.register_names != target.register_names;
                    let memory_mismatch = reference.memory_offsets != target.memory_offsets;
                    match (register_mismatch, memory_mismatch) {
                        (false, false) => None,
                        (true, false) => {
                            Some(SideEffectDestinationMismatchKind::RegisterDestinations)
                        }
                        (false, true) => {
                            Some(SideEffectDestinationMismatchKind::MemoryDestinations)
                        }
                        (true, true) => {
                            Some(SideEffectDestinationMismatchKind::RegisterAndMemoryDestinations)
                        }
                    }
                }
            }
        };

        if let Some(kind) = kind {
            mismatches.push(SideEffectDestinationMismatch {
                trace_inst_id,
                kind,
                reference: reference_observation.cloned(),
                target: target_observation.cloned(),
            });
        } else {
            matching_without_trap += 1;
        }
    }

    SideEffectDestinationComparison {
        reference_core_id: reference.core_id.clone(),
        target_core_id: target.core_id.clone(),
        total_trace_instructions: trace_inst_ids.len(),
        compared_without_trap,
        matching_without_trap,
        ignored_due_to_trap: trap_ignored_instructions.len(),
        mismatch_count: mismatches.len(),
        trap_ignored_instructions,
        mismatches,
    }
}

