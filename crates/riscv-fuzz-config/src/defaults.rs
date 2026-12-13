//! Compile-time defaults for every configuration field.
//!
//! Every default value used by `schema.rs` lives here so users can find one
//! authoritative source for "what happens if I leave this field out". Helpers
//! are exposed as `pub(crate)` const fns and consumed via `#[serde(default = ...)]`.

#![allow(dead_code)]

use riscv_fuzz_plugin_api::{ISABase, coverage::CoverageMode, metadata::FloatExtension};

use crate::schema::{I64Range, U8Range, UsizeRange};

// ----------- workload -----------
pub(crate) const fn workload_isa_base() -> ISABase {
    ISABase::Rv64
}
pub(crate) const fn workload_hart_count() -> u32 {
    1
}
pub(crate) const fn workload_require_unaligned_memory_access() -> bool {
    false
}
pub(crate) const fn workload_float_extension() -> FloatExtension {
    FloatExtension::None
}

// memory
pub(crate) const fn memory_region_size_kib() -> u64 {
    64
}
pub(crate) const fn memory_access_offset_range_bytes() -> I64Range {
    I64Range { min: 0, max: 16 }
}

// registers
pub(crate) const fn registers_scratch() -> U8Range {
    U8Range { min: 8, max: 12 }
}
pub(crate) const fn registers_integer() -> U8Range {
    U8Range { min: 13, max: 20 }
}
pub(crate) const fn registers_floating_point() -> U8Range {
    U8Range { min: 13, max: 20 }
}
pub(crate) const fn registers_vector() -> U8Range {
    U8Range { min: 13, max: 20 }
}

// csr operands
pub(crate) const fn csr_machine() -> bool {
    true
}
pub(crate) const fn csr_supervisor() -> bool {
    false
}
pub(crate) const fn csr_hypervisor() -> bool {
    false
}
pub(crate) const fn csr_virtual_supervisor() -> bool {
    false
}
pub(crate) const fn csr_rnmi() -> bool {
    false
}
pub(crate) const fn csr_floating() -> bool {
    false
}
pub(crate) const fn csr_vector() -> bool {
    false
}
pub(crate) const fn csr_debug() -> bool {
    false
}

// random
pub(crate) const fn random_edge_case_probability() -> f64 {
    0.2
}

// multicore
pub(crate) const fn multicore_shared_address_ratio() -> f64 {
    0.70
}
pub(crate) const fn multicore_interaction_slot_ratio() -> f64 {
    0.35
}
pub(crate) const fn multicore_independent_block_length_range() -> UsizeRange {
    UsizeRange { min: 4, max: 16 }
}
pub(crate) const fn multicore_interaction_block_length_range() -> UsizeRange {
    UsizeRange { min: 2, max: 8 }
}
pub(crate) const fn multicore_prefer_focused_sequences() -> bool {
    true
}

// diff & diff_spike
pub(crate) const fn diff_max_cases() -> usize {
    5
}
/// Safety backstop for first-difference reduction. The total wall-clock budget and
/// DUT event-gap watchdog are the primary termination mechanisms.
pub(crate) const fn diff_max_reduction_rounds() -> usize {
    128
}
pub(crate) const fn diff_history_dependent_diff_min_test_instructions() -> usize {
    50
}

pub(crate) fn diff_spike_reference_core() -> String {
    "spike".to_string()
}

// reporting
pub(crate) const fn reporting_coverage_collection() -> CoverageMode {
    CoverageMode::Off
}
pub(crate) const fn reporting_emit_execution_json() -> bool {
    true
}
pub(crate) const fn reporting_emit_execution_markdown() -> bool {
    true
}
pub(crate) const fn reporting_delete_successful_pass_artifacts() -> bool {
    true
}
pub(crate) const fn reporting_delete_successful_run_artifacts() -> bool {
    true
}

pub(crate) const fn diff_dedup_enabled() -> bool {
    true
}

// cores
pub(crate) const fn cores_concurrency() -> usize {
    30
}
pub(crate) const fn cores_execution_timeout_seconds() -> u64 {
    30
}

// matrix (batch diff-spike orchestration)
pub(crate) const fn matrix_default_cases() -> usize {
    1
}
pub(crate) const fn matrix_default_parallel() -> usize {
    1
}
pub(crate) const fn matrix_default_seed_base() -> u64 {
    0
}
pub(crate) const fn matrix_default_seed_stride() -> u64 {
    1
}
pub(crate) const fn matrix_default_max_cases() -> usize {
    1
}
/// Wall-clock budget per matrix cell. This is the external orchestration
/// backstop; the diff runner has a long reduction/pass budget and a separate
/// short streaming event-gap watchdog.
pub(crate) const fn matrix_default_execution_timeout_seconds() -> u64 {
    86_400
}
