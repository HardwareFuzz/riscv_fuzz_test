use std::collections::{BTreeMap, HashMap};

use riscv_fuzz_plugin_api::{
    ExecutionOutput, ISABase, MemoryObservationRegions, PerfMetrics,
    context::{
        ExecutionContextOutput, HartExecutionContextOutput, LogicalInstructionContextOutput,
    },
};
use riscv_fuzz_testcase_engine::memory_observation::ExecutionComparisonEnvironment;
use riscv_fuzz_toolchain::{
    ContextBuildError,
    build_execution_context_output_with_memory_observation_regions_and_initial_memory,
    build_partial_execution_context_output_with_memory_observation_regions_and_initial_memory,
};
use riscv_instruction::RiscvInstruction;
use riscv_instruction_types::InstructionSequence;

#[derive(Debug, Clone, PartialEq)]
pub struct DiffExecutionView {
    /// Raw per-hart rows are retained for semantic oracles whose dynamic
    /// attempts cannot be reconstructed from the merged logical view (notably
    /// bounded LR/SC retry loops sharing one trace identity).
    pub per_hart: BTreeMap<u32, HartExecutionContextOutput>,
    /// Raw framework rows (rows without a testcase `TraceInstId`) are kept
    /// separately from source-mapped rows.  Some providers report a real
    /// peer-hart memory commit as framework/transport output, so dropping this
    /// map would make the cross-hart race oracle lose the only overlap witness.
    /// These rows are evidence only; they never become logical testcase
    /// instructions or widen the architectural write comparison scope.
    pub framework_per_hart: BTreeMap<u32, HartExecutionContextOutput>,
    pub memory_observation_regions: MemoryObservationRegions,
    pub comparison_environment: ExecutionComparisonEnvironment,
    pub logical_view: Vec<LogicalInstructionContextOutput>,
    pub mem_range: (u64, u64),
    pub core_id: String,
    pub isa_base: ISABase,
    pub perf: PerfMetrics,
}

impl DiffExecutionView {
    pub fn logical_instruction_count(&self) -> usize {
        self.logical_view.len()
    }

    pub fn logical_instruction(&self, index: usize) -> Option<&LogicalInstructionContextOutput> {
        self.logical_view.get(index)
    }

    pub fn logical_instruction_by_hart_local(
        &self,
        hart_id: u32,
        local_instruction_index: usize,
    ) -> Option<&LogicalInstructionContextOutput> {
        self.logical_view.iter().find(|instruction| {
            instruction.hart_id == hart_id
                && instruction.local_instruction_index == local_instruction_index
        })
    }

    /// Build an index from `(hart_id, local_instruction_index)` to the position
    /// in `logical_view`, so lookups by hart-local index are O(1) instead of an
    /// O(n) linear scan.
    ///
    /// The index is a pure function of `logical_view`: two views with equal
    /// logical content produce equal indexes, so it does not participate in
    /// `PartialEq`.  Streaming execution builds this once per view construction
    /// and caches it alongside the view, because a logical view can grow to tens
    /// of thousands of entries and the streaming comparison probes it once per
    /// advanced frontier index.
    pub(crate) fn logical_instruction_index(&self) -> HashMap<(u32, usize), usize> {
        let mut index = HashMap::with_capacity(self.logical_view.len());
        for (position, instruction) in self.logical_view.iter().enumerate() {
            // Keep the first occurrence, matching the historical `.find()` order
            // semantics should any view ever contain duplicate hart-local keys.
            index
                .entry((instruction.hart_id, instruction.local_instruction_index))
                .or_insert(position);
        }
        index
    }
}

pub(crate) fn diff_execution_view_from_context_with_comparison_environment(
    value: ExecutionContextOutput,
    comparison_environment: ExecutionComparisonEnvironment,
) -> DiffExecutionView {
    DiffExecutionView {
        per_hart: value.per_hart,
        framework_per_hart: value.framework_per_hart,
        memory_observation_regions: comparison_environment.memory_regions.clone(),
        comparison_environment,
        logical_view: value.logical_view,
        mem_range: value.mem_range,
        core_id: value.core_id,
        isa_base: value.isa_base,
        perf: value.perf,
    }
}

pub(crate) fn build_diff_execution_view_with_comparison_environment(
    output: ExecutionOutput,
    mem_range: (u64, u64),
    comparison_environment: &ExecutionComparisonEnvironment,
    per_hart_input_instructions: &[(u32, Vec<InstructionSequence<RiscvInstruction>>)],
) -> Result<DiffExecutionView, ContextBuildError> {
    build_execution_context_output_with_memory_observation_regions_and_initial_memory(
        output,
        mem_range,
        &comparison_environment.memory_regions,
        per_hart_input_instructions,
        &comparison_environment.initial_memory,
    )
    .map(|context| {
        diff_execution_view_from_context_with_comparison_environment(
            context,
            comparison_environment.clone(),
        )
    })
}

pub(crate) fn build_partial_diff_execution_view_with_comparison_environment(
    output: ExecutionOutput,
    mem_range: (u64, u64),
    comparison_environment: &ExecutionComparisonEnvironment,
    per_hart_input_instructions: &[(u32, Vec<InstructionSequence<RiscvInstruction>>)],
) -> Result<DiffExecutionView, ContextBuildError> {
    build_partial_execution_context_output_with_memory_observation_regions_and_initial_memory(
        output,
        mem_range,
        &comparison_environment.memory_regions,
        per_hart_input_instructions,
        &comparison_environment.initial_memory,
    )
    .map(|context| {
        diff_execution_view_from_context_with_comparison_environment(
            context,
            comparison_environment.clone(),
        )
    })
}

pub(crate) fn build_diff_execution_view_with_weak_fallback_and_comparison_environment(
    output: ExecutionOutput,
    mem_range: (u64, u64),
    comparison_environment: &ExecutionComparisonEnvironment,
    per_hart_input_instructions: &[(u32, Vec<InstructionSequence<RiscvInstruction>>)],
) -> Result<DiffExecutionView, ContextBuildError> {
    match build_diff_execution_view_with_comparison_environment(
        output.clone(),
        mem_range,
        comparison_environment,
        per_hart_input_instructions,
    ) {
        Ok(view) => Ok(view),
        Err(ContextBuildError::MissingLogicalInstructionExecution { .. }) => {
            build_partial_diff_execution_view_with_comparison_environment(
                output,
                mem_range,
                comparison_environment,
                per_hart_input_instructions,
            )
        }
        Err(error) => Err(error),
    }
}
