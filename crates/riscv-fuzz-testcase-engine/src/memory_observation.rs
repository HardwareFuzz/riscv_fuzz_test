//! Host-side resolution of provider-relative protocol symbols and exact memory
//! observation regions.
//!
//! The plugin ABI intentionally carries neither ELF symbols nor generator
//! comparison policy. This module joins the typed testcase plan to a retained
//! raw `ExecutionOutput` before memory normalization. Only a destination at an
//! exact typed `RelocatedAddress` location may establish a symbol anchor, and
//! only an explicitly described protocol object may extend the ordinary
//! program-memory observation range.

use std::collections::{BTreeMap, BTreeSet};

use riscv_fuzz_plugin_api::{
    ExecutionOutput, ISABase, MemoryObservationRegion, MemoryObservationRegionError,
    MemoryObservationRegions, TraceInstId, canonicalize_register_name,
};
use riscv_instruction::{RegisterBank, RiscvInstruction, RuntimeOperandAccess};
use riscv_instruction_types::{
    InstructionSequenceHints, MultihartComparisonEffect, MultihartComparisonEffectLocation,
    MultihartComparisonEffectRecord, MultihartDerivedRegisterExpression,
    MultihartDerivedRegisterOperand, MultihartDerivedRegisterOperation,
    MultihartSequenceEffectPhase, PseudoInstruction, RuntimeOperandUsage,
};
use thiserror::Error;

use crate::testcase::GeneratedTestCase;

#[derive(Debug, Error)]
pub enum MemoryObservationEvidenceError {
    #[error("memory range is missing for implementation `{impl_ref}`")]
    MissingProgramMemoryRange { impl_ref: String },
    #[error(
        "comparison effect location (hart {hart_id}, slot {sequence_slot}, {phase:?}, ordinal {traceable_ordinal}) does not resolve to a testcase trace instruction"
    )]
    InvalidEffectLocation {
        hart_id: u32,
        sequence_slot: usize,
        phase: MultihartSequenceEffectPhase,
        traceable_ordinal: usize,
    },
    #[error(
        "relocated-address effect for symbol `{symbol}` at hart {hart_id} local {local_index} has no destination register"
    )]
    RelocatedAddressMissingDestination {
        symbol: String,
        hart_id: u32,
        local_index: usize,
    },
    #[error("{isa_base:?} relocated-address write to {register} is outside XLEN: 0x{value:x}")]
    RelocatedAddressValueOutOfRange {
        isa_base: ISABase,
        register: String,
        value: u128,
    },
    #[error(
        "terminal expansion component for symbol `{symbol}` at hart {hart_id} local {local_index} wrote conflicting {register} values {values:?}"
    )]
    ConflictingTerminalComponentValues {
        symbol: String,
        hart_id: u32,
        local_index: usize,
        register: String,
        values: Vec<u64>,
    },
    #[error(
        "relocated address 0x{value:x} for symbol `{symbol}` cannot be adjusted by addend {addend}"
    )]
    RelocatedAddressArithmetic {
        symbol: String,
        value: u64,
        addend: i64,
    },
    #[error("symbol `{symbol}` resolved to conflicting provider anchors {anchors:?}")]
    ConflictingSymbolAnchors { symbol: String, anchors: Vec<u64> },
    #[error("required protocol symbol `{symbol}` has no terminal relocated-address evidence")]
    MissingRequiredSymbol { symbol: String },
    #[error("named protocol object `{symbol}` has conflicting sizes {left_size} and {right_size}")]
    ConflictingObjectSize {
        symbol: String,
        left_size: u64,
        right_size: u64,
    },
    #[error("named protocol object `{symbol}` has no nonzero exact size")]
    MissingObjectSize { symbol: String },
    #[error("named protocol object `{symbol}` has conflicting address-selection policies")]
    ConflictingObjectAddressPolicy { symbol: String },
    #[error(
        "writes {writes:?} for named protocol object `{symbol}` match no exact provider address candidate {candidates:?}"
    )]
    ObjectWritesOutsideAddressCandidates {
        symbol: String,
        candidates: Vec<(u64, u64)>,
        writes: Vec<u64>,
    },
    #[error(
        "writes {writes:?} for named protocol object `{symbol}` ambiguously match provider address candidates {candidates:?}"
    )]
    AmbiguousObjectAddressCandidates {
        symbol: String,
        candidates: Vec<(u64, u64)>,
        writes: Vec<u64>,
    },
    #[error("named protocol object `{symbol}` provider-address candidate overflowed")]
    ObjectAddressCandidateOverflow { symbol: String },
    #[error(
        "shadow-stack protocol {pair_index} hart {hart_id} slot {sequence_slot} companion `{opcode}` resolves to {matches} executable locations"
    )]
    InvalidShadowStackCompanionLocation {
        pair_index: usize,
        hart_id: u32,
        sequence_slot: usize,
        opcode: String,
        matches: usize,
    },
    #[error(
        "shadow-stack trace instruction hart {hart_id} local {local_index} has conflicting memory-operation metadata"
    )]
    ConflictingShadowStackMemoryOperation { hart_id: u32, local_index: usize },
    #[error("named protocol object `{symbol}` has no exact provider address-domain evidence")]
    MissingObjectAddressEvidence { symbol: String },
    #[error(
        "LR/SC writer symbol `{writer_symbol}` for object `{target_symbol}` has conflicting offsets {left_offset} and {right_offset}"
    )]
    ConflictingWriterOffset {
        target_symbol: String,
        writer_symbol: String,
        left_offset: u64,
        right_offset: u64,
    },
    #[error(
        "LR/SC writer symbol `{writer_symbol}` resolved to 0x{actual:x}, expected 0x{expected:x} relative to `{target_symbol}`"
    )]
    WriterAnchorMismatch {
        target_symbol: String,
        writer_symbol: String,
        expected: u64,
        actual: u64,
    },
    #[error(
        "LR/SC writer symbol `{writer_symbol}` uses offset {offset}, outside object `{target_symbol}` size {size_bytes}"
    )]
    WriterOffsetOutsideObject {
        target_symbol: String,
        writer_symbol: String,
        offset: u64,
        size_bytes: u64,
    },
    #[error(
        "canonical memory layout has no address space for protocol object `{symbol}` of size {size_bytes}"
    )]
    CanonicalLayoutOverflow { symbol: String, size_bytes: u64 },
    #[error(
        "derived register effect at hart {hart_id} local {local_index} has invalid dynamic evidence: {details}"
    )]
    InvalidDerivedRegisterEvidence {
        hart_id: u32,
        local_index: usize,
        details: String,
    },
    #[error(transparent)]
    InvalidRegions(#[from] MemoryObservationRegionError),
}

/// Provider-independent index from raw trace identity to exact comparison
/// effects. Constructing it validates every location once, avoiding an O(N^2)
/// plan scan while diff and streaming code advance through large traces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultihartComparisonEffectIndex {
    by_trace_inst_id: BTreeMap<TraceInstId, Vec<MultihartComparisonEffectRecord>>,
}

impl MultihartComparisonEffectIndex {
    pub fn new(testcase: &GeneratedTestCase) -> Result<Self, MemoryObservationEvidenceError> {
        let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
            return Ok(Self::default());
        };
        let mut by_trace_inst_id = BTreeMap::new();
        for record in &plan.comparison_effects {
            // Typed effects are optional normalization hints. A stale record
            // after testcase reduction cannot invalidate provider execution;
            // without a resolvable location, leave that observed value raw.
            let Some(trace_inst_id) = trace_inst_id_for_effect_location(testcase, record.location)
            else {
                continue;
            };
            by_trace_inst_id
                .entry(trace_inst_id)
                .or_insert_with(Vec::new)
                .push(record.clone());
        }
        for records in by_trace_inst_id.values_mut() {
            records
                .sort_by(|left, right| left.destination_register.cmp(&right.destination_register));
        }
        Ok(Self { by_trace_inst_id })
    }

    pub fn effects_for_trace_inst_id(
        &self,
        trace_inst_id: TraceInstId,
    ) -> &[MultihartComparisonEffectRecord] {
        self.by_trace_inst_id
            .get(&trace_inst_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn effects_for_hart_local(
        &self,
        hart_id: u32,
        local_instruction_index: usize,
    ) -> &[MultihartComparisonEffectRecord] {
        self.effects_for_trace_inst_id(TraceInstId::new(hart_id, local_instruction_index))
    }

    pub fn iter(
        &self,
    ) -> impl Iterator<Item = (TraceInstId, &MultihartComparisonEffectRecord)> + '_ {
        self.by_trace_inst_id
            .iter()
            .flat_map(|(trace_inst_id, records)| {
                records.iter().map(move |record| (*trace_inst_id, record))
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionComparisonEnvironment {
    pub memory_regions: MemoryObservationRegions,
    /// Canonical byte snapshot after every hart's initialization phase and
    /// before any test-phase instruction is eligible to run.  Initialization
    /// stores are traceable input instructions, but they are owned by the
    /// hart that materializes them.  A later shared-memory observation on a
    /// different hart still needs this global snapshot; seeding each hart's
    /// context from only its own writes otherwise makes a valid AMO/CAS
    /// initial-value tuple look absent.
    pub initial_memory: BTreeMap<u64, u8>,
    pub comparison_effects: MultihartComparisonEffectIndex,
    shadow_stack_memory_operations: BTreeMap<TraceInstId, ShadowStackMemoryOperation>,
    symbol_anchors: BTreeMap<String, u64>,
    canonical_symbol_ordinals: BTreeMap<String, u64>,
    canonical_derived_ordinals: BTreeMap<(TraceInstId, u8), u64>,
    instruction_start_pcs: BTreeMap<TraceInstId, u64>,
    missing_required_symbols: Vec<String>,
    missing_object_address_evidence: Vec<String>,
}

impl ExecutionComparisonEnvironment {
    pub fn without_comparison_metadata(memory_regions: MemoryObservationRegions) -> Self {
        Self {
            memory_regions,
            initial_memory: BTreeMap::new(),
            comparison_effects: MultihartComparisonEffectIndex::default(),
            shadow_stack_memory_operations: BTreeMap::new(),
            symbol_anchors: BTreeMap::new(),
            canonical_symbol_ordinals: BTreeMap::new(),
            canonical_derived_ordinals: BTreeMap::new(),
            instruction_start_pcs: BTreeMap::new(),
            missing_required_symbols: Vec::new(),
            missing_object_address_evidence: Vec::new(),
        }
    }

    pub fn shadow_stack_memory_operation(
        &self,
        trace_inst_id: TraceInstId,
    ) -> Option<&ShadowStackMemoryOperation> {
        self.shadow_stack_memory_operations.get(&trace_inst_id)
    }

    pub fn symbol_anchor(&self, symbol: &str) -> Option<u64> {
        self.symbol_anchors.get(symbol).copied()
    }

    pub fn instruction_start_pc(&self, trace_inst_id: TraceInstId) -> Option<u64> {
        self.instruction_start_pcs.get(&trace_inst_id).copied()
    }

    /// Provider-independent token for one exact derived destination. Integer
    /// architectural values occupy at most the low 64 bits, so the high-bit
    /// namespace cannot collide with a real RV32/RV64 GPR value.
    pub fn canonical_derived_value(
        &self,
        trace_inst_id: TraceInstId,
        destination_register: u8,
    ) -> Option<u128> {
        let ordinal = self
            .canonical_derived_ordinals
            .get(&(trace_inst_id, destination_register))?;
        Some((1_u128 << 127) | u128::from(*ordinal))
    }

    /// Stable u128 identity for a relocated `(symbol, addend)` value. The high
    /// half names the symbol and the low half preserves the signed addend's bit
    /// pattern; it is comparison state, not a provider address.
    pub fn canonical_relocated_value(&self, symbol: &str, addend: i64) -> Option<u128> {
        let ordinal = self.canonical_symbol_ordinals.get(symbol).copied()?;
        Some((u128::from(ordinal) << 64) | u128::from(addend as u64))
    }

    /// Convert a provider address into a symbol-relative comparison value.
    /// The observed displacement is preserved, so a bad CPU result remains
    /// different after normalization instead of being checked against the
    /// generator's declared addend.
    pub fn canonicalize_relocated_observation(
        &self,
        symbol: &str,
        register: &str,
        observed: u128,
        isa_base: ISABase,
    ) -> Result<u128, MemoryObservationEvidenceError> {
        let anchor = self.symbol_anchor(symbol).ok_or_else(|| {
            MemoryObservationEvidenceError::MissingRequiredSymbol {
                symbol: symbol.to_string(),
            }
        })?;
        let actual = xlen_address(observed, isa_base, register)?;
        let observed_displacement = match isa_base {
            ISABase::Rv32 => (actual as u32).wrapping_sub(anchor as u32) as i32 as i64,
            ISABase::Rv64 => actual.wrapping_sub(anchor) as i64,
        };
        self.canonical_relocated_value(symbol, observed_displacement)
            .ok_or_else(|| MemoryObservationEvidenceError::MissingRequiredSymbol {
                symbol: symbol.to_string(),
            })
    }

    /// Compatibility wrapper for callers that still pass the generated
    /// addend. The value is intentionally not used as a result oracle.
    #[deprecated(note = "use canonicalize_relocated_observation; provider values are observations")]
    pub fn validate_and_canonicalize_relocated_value(
        &self,
        symbol: &str,
        _declared_addend: i64,
        register: &str,
        observed: u128,
        isa_base: ISABase,
    ) -> Result<u128, MemoryObservationEvidenceError> {
        self.canonicalize_relocated_observation(symbol, register, observed, isa_base)
    }

    pub fn missing_required_symbols(&self) -> &[String] {
        &self.missing_required_symbols
    }

    pub fn require_complete(self) -> Result<Self, MemoryObservationEvidenceError> {
        if let Some(symbol) = self.missing_required_symbols.first() {
            return Err(MemoryObservationEvidenceError::MissingRequiredSymbol {
                symbol: symbol.clone(),
            });
        }
        if let Some(symbol) = self.missing_object_address_evidence.first() {
            return Err(
                MemoryObservationEvidenceError::MissingObjectAddressEvidence {
                    symbol: symbol.clone(),
                },
            );
        }
        Ok(self)
    }
}

/// Count the traceable rows in one typed sequence.  The provider attaches
/// `TraceInstId::local_index` to both init and test instructions, so the
/// per-hart initialization boundary can be recovered from the persisted
/// testcase without parsing provider assembly or framework labels.
fn sequence_traceable_len(
    sequence: &riscv_instruction_types::InstructionSequence<RiscvInstruction>,
) -> usize {
    sequence
        .pre_instructions
        .iter()
        .chain(std::iter::once(&sequence.instruction))
        .chain(sequence.post_instructions.iter())
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                &instruction.to_string(),
            )
        })
        .count()
}

fn hart_initialization_traceable_len(hart: &crate::testcase::HartProgram) -> usize {
    hart.init.iter().map(sequence_traceable_len).sum()
}

/// Recover the canonical memory state established by the testcase's init
/// phase.  This intentionally consumes only traceable init rows.  Framework
/// rows also write lifecycle flags and completion words, and including their
/// final values would turn a post-test framework write into an AMO initial
/// value.  Rows with timing are applied in observed cycle order; untimed rows
/// retain the stable hart/raw order as a deterministic fallback.
fn initial_memory_snapshot(
    testcase: &GeneratedTestCase,
    raw_output: &ExecutionOutput,
    memory_regions: &MemoryObservationRegions,
) -> BTreeMap<u64, u8> {
    let init_lengths = testcase
        .harts
        .iter()
        .map(|hart| (hart.hart_id, hart_initialization_traceable_len(hart)))
        .collect::<BTreeMap<_, _>>();

    let mut rows = raw_output
        .per_hart
        .iter()
        .flat_map(|(hart_id, hart)| {
            let init_len = init_lengths.get(hart_id).copied().unwrap_or(0);
            hart.instructions
                .iter()
                .enumerate()
                .filter_map(move |(raw_index, row)| {
                    let trace = row.trace_inst_id?;
                    if trace.hart_id != *hart_id || trace.local_index >= init_len {
                        return None;
                    }
                    Some((
                        row.timing.clk_start.unwrap_or(u64::MAX),
                        *hart_id,
                        raw_index,
                        row,
                    ))
                })
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|(cycle, hart_id, raw_index, _)| (*cycle, *hart_id, *raw_index));

    // ELF-initialized capsule bytes are part of the input, and therefore have
    // no retired initialization stores. Seed their explicit data directives
    // before applying runtime initialization evidence. This never fabricates
    // a payload store or fills a missing execution result.
    let mut snapshot = BTreeMap::new();
    // The paired-fragment generator materializes its shared data image as
    // explicit data directives in the hart that owns the section. Those bytes
    // are part of the ELF input, so they have no retired initialization store
    // and must be seeded here. This never fabricates a payload store.
    for hart in &testcase.harts {
        for sequence in &hart.test {
            let mut cursor = None;
            for instruction in &sequence.pre_instructions {
                match instruction {
                    RiscvInstruction::Pseudo(PseudoInstruction::Label { name })
                        if name == riscv_instruction::fragments::DATA_SYMBOL =>
                    {
                        cursor = memory_regions
                            .regions()
                            .iter()
                            .find(|region| region.name() == name)
                            .map(|region| region.canonical_range());
                    }
                    RiscvInstruction::Pseudo(PseudoInstruction::LiteralBytes { bytes }) => {
                        if let Some((start, end)) = cursor {
                            for (offset, byte) in bytes.iter().enumerate() {
                                if let Some(address) = start
                                    .checked_add(offset as u64)
                                    .filter(|address| *address <= end)
                                {
                                    snapshot.insert(address, *byte);
                                }
                            }
                            cursor = start
                                .checked_add(bytes.len() as u64)
                                .map(|next| (next, end));
                        }
                    }
                    RiscvInstruction::Pseudo(PseudoInstruction::ZeroFill { bytes }) => {
                        if let Some((start, end)) = cursor {
                            for offset in 0..u64::from(*bytes)
                                .min(end.saturating_sub(start).saturating_add(1))
                            {
                                snapshot.insert(start + offset, 0);
                            }
                            cursor = start.checked_add(u64::from(*bytes)).map(|next| (next, end));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for (_, _, _, row) in rows {
        for write in &row.memory_writes {
            // Normalized provider output normally already carries canonical
            // logical addresses.  Accept an absolute provider address as a
            // compatibility fallback when it belongs to a declared region.
            let canonical = memory_regions.canonicalize_address(write.addr).or_else(|| {
                memory_regions
                    .region_containing_canonical_address(write.addr)
                    .map(|_| write.addr)
            });
            if let Some(address) = canonical {
                snapshot.insert(address, write.value);
            }
        }
    }
    snapshot
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NamedObjectAddressPolicy {
    Anchor,
    PhysicalOrVirtualAlias {
        operation_trace_inst_ids: Vec<TraceInstId>,
        alias_offset_bytes: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowStackMemoryOperation {
    pub pair_index: usize,
    pub hart_id: u32,
    pub sequence_slot: usize,
    pub stack_symbol: String,
    pub access_width_bytes: u16,
    pub writes_memory: bool,
}

#[derive(Debug, Clone)]
struct NamedObjectRequirement {
    size_bytes: u64,
    writer_offsets: BTreeMap<String, u64>,
    address_policy: NamedObjectAddressPolicy,
}

pub fn build_execution_comparison_environment(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    raw_output: &ExecutionOutput,
) -> Result<ExecutionComparisonEnvironment, MemoryObservationEvidenceError> {
    build_execution_comparison_environment_with_mode(testcase, impl_ref, raw_output, true)
}

/// Build the comparison environment for a streaming snapshot.
///
/// A stream can end in the middle of an assembler pseudo expansion.  In that
/// mode a source-mapped `lla` row is never sufficient evidence on its own: the
/// AUIPC half must not be promoted to a relocated symbol anchor.  The final
/// completed snapshot uses [`build_execution_comparison_environment`] and
/// therefore retains support for providers that intentionally emit a single
/// complete pseudo row.
pub fn build_partial_execution_comparison_environment(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    raw_output: &ExecutionOutput,
) -> Result<ExecutionComparisonEnvironment, MemoryObservationEvidenceError> {
    build_execution_comparison_environment_with_mode(testcase, impl_ref, raw_output, false)
}

fn build_execution_comparison_environment_with_mode(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    raw_output: &ExecutionOutput,
    allow_single_row_relocated_pseudo: bool,
) -> Result<ExecutionComparisonEnvironment, MemoryObservationEvidenceError> {
    let mem_range = testcase.mem_range.get(impl_ref).copied().ok_or_else(|| {
        MemoryObservationEvidenceError::MissingProgramMemoryRange {
            impl_ref: impl_ref.to_string(),
        }
    })?;
    let comparison_effects = MultihartComparisonEffectIndex::new(testcase)?;
    let shadow_stack_memory_operations =
        shadow_stack_memory_operation_index(testcase).unwrap_or_default();
    let symbol_anchors = resolve_relocated_symbol_anchors(
        raw_output,
        &comparison_effects,
        testcase.config.isa_base,
        allow_single_row_relocated_pseudo,
    )
    .unwrap_or_default();
    let instruction_start_pcs = resolve_instruction_start_pcs(raw_output);
    // The comparison environment supplies mechanical address/layout
    // normalization only. Do not calculate expected register values, replay
    // ISA arithmetic, or check provider memory bytes against generator-side
    // predictions here: those are execution results and must remain visible
    // to the normalized cross-provider comparator, including when they are
    // wrong. Typed effect metadata may be incomplete after reduction, in which
    // case retain raw addresses instead of rejecting provider output.
    let requirements =
        named_protocol_object_requirements(testcase, &shadow_stack_memory_operations)
            .unwrap_or_default();

    let main_region = MemoryObservationRegion::from_inclusive_range(
        MemoryObservationRegions::PROGRAM_MEMORY_NAME,
        mem_range,
        0,
    )?;
    let mut canonical_cursor = main_region.canonical_range().1.checked_add(1);
    let mut missing_required_symbols = BTreeSet::new();
    let mut missing_object_address_evidence = BTreeSet::new();
    let mut object_regions = Vec::new();

    for (target_symbol, requirement) in &requirements {
        let Some(canonical_start) = canonical_cursor else {
            // If no canonical slot remains, retain provider addresses raw.
            continue;
        };
        let Some(span) = requirement.size_bytes.checked_sub(1) else {
            continue;
        };
        let Some(canonical_end) = canonical_start.checked_add(span) else {
            canonical_cursor = None;
            continue;
        };
        canonical_cursor = canonical_end.checked_add(1);

        let Some(target_anchor) = symbol_anchors.get(target_symbol).copied() else {
            missing_required_symbols.insert(target_symbol.clone());
            for writer_symbol in requirement.writer_offsets.keys() {
                if !symbol_anchors.contains_key(writer_symbol) {
                    missing_required_symbols.insert(writer_symbol.clone());
                }
            }
            continue;
        };

        for (writer_symbol, writer_offset) in &requirement.writer_offsets {
            if *writer_offset >= requirement.size_bytes {
                return Err(MemoryObservationEvidenceError::WriterOffsetOutsideObject {
                    target_symbol: target_symbol.clone(),
                    writer_symbol: writer_symbol.clone(),
                    offset: *writer_offset,
                    size_bytes: requirement.size_bytes,
                });
            }
            let Some(writer_anchor) = symbol_anchors.get(writer_symbol).copied() else {
                missing_required_symbols.insert(writer_symbol.clone());
                continue;
            };
            // These are observed provider addresses. A mismatch with the
            // generated alias relationship cannot invalidate CPU comparison;
            // it means this object cannot safely share the target's canonical
            // mapping, so retain the observations for ordinary comparison.
            let _ = (target_anchor, writer_anchor);
        }

        let Some(provider_start) =
            provider_object_start(target_symbol, requirement, target_anchor, raw_output)
        else {
            missing_object_address_evidence.insert(target_symbol.clone());
            continue;
        };
        let object_region = match MemoryObservationRegion::from_size(
            target_symbol.clone(),
            provider_start,
            requirement.size_bytes,
            canonical_start,
        ) {
            Ok(region) => region,
            Err(_) => {
                // Address overflow makes this one object impossible to map.
                // Keep its provider values raw for the normal comparator.
                missing_object_address_evidence.insert(target_symbol.clone());
                continue;
            }
        };
        let (main_start, main_end) = main_region.absolute_range();
        let (object_start, object_end) = object_region.absolute_range();
        let overlaps_main = object_start <= main_end && main_start <= object_end;
        let fully_inside_main = object_start >= main_start && object_end <= main_end;
        if overlaps_main && !fully_inside_main {
            // Do not create a partial object overlay. Preserve the ordinary
            // main-memory address mapping for this object instead.
            missing_object_address_evidence.insert(target_symbol.clone());
            continue;
        }
        object_regions.push(object_region);
    }

    // A symbol-addressed object can sit inside the provider's broad program
    // memory range. Give that object its own provider-independent address,
    // while splitting the broad range around it so the regions remain
    // disjoint. Bytes outside the typed object retain their original linear
    // main-memory mapping.
    let mut regions = split_main_region_around_objects(&main_region, &object_regions)?;
    regions.extend(object_regions);
    let memory_regions = match MemoryObservationRegions::new(regions) {
        Ok(regions) => regions,
        Err(_) => {
            // Overlapping/conflicting provider object ranges cannot be
            // canonicalized unambiguously. Fall back to the provider's main
            // program-memory map and leave the remaining addresses raw.
            MemoryObservationRegions::new(vec![main_region.clone()])?
        }
    };
    let initial_memory = initial_memory_snapshot(testcase, raw_output, &memory_regions);
    let required_derived_symbols = comparison_effects
        .iter()
        .flat_map(|(_, record)| comparison_effect_symbols(&record.effect))
        .collect::<BTreeSet<_>>();
    missing_required_symbols.extend(
        required_derived_symbols
            .iter()
            .filter(|symbol| !symbol_anchors.contains_key(*symbol))
            .cloned(),
    );
    let canonical_symbol_ordinals = required_derived_symbols
        .into_iter()
        .enumerate()
        .map(|(index, symbol)| {
            let ordinal = u64::try_from(index)
                .ok()
                .and_then(|index| index.checked_add(1))
                .expect("a symbol vector cannot contain more than u64::MAX entries");
            (symbol, ordinal)
        })
        .collect();
    let canonical_derived_ordinals = comparison_effects
        .iter()
        .filter_map(|(trace_inst_id, record)| {
            matches!(
                &record.effect,
                MultihartComparisonEffect::DerivedRegister { .. }
            )
            .then_some((trace_inst_id, record.destination_register?))
        })
        .enumerate()
        .map(|(index, key)| {
            let ordinal = u64::try_from(index)
                .ok()
                .and_then(|index| index.checked_add(1))
                .expect("an effect vector cannot contain more than u64::MAX entries");
            (key, ordinal)
        })
        .collect();

    Ok(ExecutionComparisonEnvironment {
        memory_regions,
        initial_memory,
        comparison_effects,
        shadow_stack_memory_operations,
        symbol_anchors,
        canonical_symbol_ordinals,
        canonical_derived_ordinals,
        instruction_start_pcs,
        missing_required_symbols: missing_required_symbols.into_iter().collect(),
        missing_object_address_evidence: missing_object_address_evidence.into_iter().collect(),
    })
}

fn comparison_effect_symbols(effect: &MultihartComparisonEffect) -> Vec<String> {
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
        MultihartComparisonEffect::PrivateScaffold { .. }
        | MultihartComparisonEffect::DeterministicRegister { .. }
        | MultihartComparisonEffect::ComparableRegister
        | MultihartComparisonEffect::ProgramCounterRelativeAddress
        | MultihartComparisonEffect::RecordOnlyRegister { .. }
        | MultihartComparisonEffect::ScheduleProperty { .. } => Vec::new(),
    }
}

fn resolve_instruction_start_pcs(raw_output: &ExecutionOutput) -> BTreeMap<TraceInstId, u64> {
    let mut starts = BTreeMap::new();
    for hart in raw_output.per_hart.values() {
        for row in &hart.instructions {
            if let Some(trace_inst_id) = row.trace_inst_id {
                starts.entry(trace_inst_id).or_insert(row.pc);
            }
        }
    }
    starts
}

fn invalid_derived_register(
    trace_inst_id: TraceInstId,
    details: impl Into<String>,
) -> MemoryObservationEvidenceError {
    MemoryObservationEvidenceError::InvalidDerivedRegisterEvidence {
        hart_id: trace_inst_id.hart_id,
        local_index: trace_inst_id.local_index,
        details: details.into(),
    }
}

/// A relocated-address effect normally appears in provider traces as the two
/// real instructions emitted for `lla` (AUIPC followed by ADDI).  A few
/// providers, and the deliberately compact host-side fixtures, retain the
/// typed pseudo instruction or materialize it as a single non-expansion write.
/// A lone AUIPC, or an ADDI whose source is the destination itself, is not
/// sufficient evidence: it is an incomplete expansion and must not establish
/// a symbol anchor.  Other single-row spellings are already the provider's
/// complete representation of the typed effect and may be used.
fn single_row_relocated_write_is_complete(
    row: &riscv_fuzz_plugin_api::AsmInstructionExecution,
    destination_register: u8,
    allow_single_row_relocated_pseudo: bool,
) -> bool {
    if matches!(
        &row.instruction,
        riscv_instruction::RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, .. })
            if rd.physical_index() == destination_register
    ) {
        return allow_single_row_relocated_pseudo;
    }

    let tokens = row
        .instruction
        .to_string()
        .replace(',', " ")
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>();
    let destination = format!("x{destination_register}");
    match tokens.first().map(String::as_str) {
        Some("auipc") => false,
        Some("addi") => {
            // The terminal component of an LLA expansion is `addi rd, rd,
            // lo`; seeing only that row is the same incomplete expansion as
            // seeing only AUIPC.
            !(tokens.get(1).map(String::as_str) == Some(destination.as_str())
                && tokens.get(2).map(String::as_str) == Some(destination.as_str()))
        }
        _ => true,
    }
}

/// Return the architectural link destination and encoded instruction length
/// for the exact jump spellings emitted by the assembler.  Link-PC derived
/// effects are intentionally limited to these opcodes; `jr`/`c.jr` (x0 link)
/// and every ordinary register write remain ordinary observations.
fn rendered_link_register_and_length(tokens: &[&str]) -> Option<(u8, i64)> {
    match tokens.first().copied()? {
        "c.jal" | "c.jalr" => Some((1, 2)),
        "jal" | "jalr" => tokens
            .get(1)
            .and_then(|token| token.strip_prefix('x'))
            .and_then(|number| number.parse::<u8>().ok())
            .filter(|register| *register != 0 && *register <= 31)
            .map(|register| (register, 4)),
        _ => None,
    }
}

/// Return integer source registers in the architectural operand order rendered
/// by the instruction syntax.
///
/// `RuntimeOperandAccess::register_operands` deliberately follows the typed
/// instruction fields.  For R-type instructions those fields are encoded as
/// `xs2, xs1, xd`, while the assembly spelling (and the derived expression)
/// is `rd, xs1, xs2`.  Comparing the raw runtime vector therefore rejects a
/// valid `add x24, x24, x17` as `[17, 24]` versus `[24, 17]`.  We still keep
/// order significant here: parsing the source positions preserves the
/// distinction between `sub a, b` and `sub b, a` instead of hiding a bad
/// operand mapping by sorting or treating the inputs as a set.
fn rendered_derived_source_registers(
    row: &riscv_fuzz_plugin_api::AsmInstructionExecution,
) -> Vec<u8> {
    let rendered = row.instruction.to_string().replace(',', " ");
    let tokens = rendered.split_whitespace().collect::<Vec<_>>();
    let source_positions: &[usize] = match tokens.first().copied() {
        Some("add" | "sub" | "and" | "or") => &[2, 3],
        Some("mv" | "addi" | "andi" | "ori" | "slli" | "srli") => &[2],
        _ => &[],
    };
    let rendered_sources = source_positions
        .iter()
        .filter_map(|index| tokens.get(*index))
        .filter_map(|token| canonicalize_register_name(token))
        .filter_map(|name| {
            name.strip_prefix('x')
                .and_then(|number| number.parse::<u8>().ok())
        })
        .filter(|register| *register != 0)
        .collect::<Vec<_>>();

    // All currently accepted derived operations have a canonical assembly
    // source spelling.  Retain the typed metadata fallback for a future
    // provider spelling that cannot be parsed here; it still preserves the
    // old strict behavior for that unsupported spelling rather than silently
    // accepting a mismatch.
    if rendered_sources.len() == source_positions.len() {
        rendered_sources
    } else {
        row.instruction
            .register_operands()
            .into_iter()
            .filter(|operand| {
                operand.register.bank == RegisterBank::Integer
                    && matches!(
                        operand.usage,
                        RuntimeOperandUsage::Source | RuntimeOperandUsage::MemoryBase
                    )
                    && operand.register.physical_number != 0
            })
            .map(|operand| operand.register.physical_number)
            .collect()
    }
}

fn validate_raw_derived_instruction_shape(
    row: &riscv_fuzz_plugin_api::AsmInstructionExecution,
    trace_inst_id: TraceInstId,
    destination_register: u8,
    expression: &MultihartDerivedRegisterExpression,
) -> Result<(), MemoryObservationEvidenceError> {
    let rendered = row.instruction.to_string().replace(',', " ");
    let normalized_tokens = rendered
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>();
    let tokens = normalized_tokens
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let destination = format!("x{destination_register}");
    let is_instruction_pc =
        expression.operation == MultihartDerivedRegisterOperation::ReadInstructionStartPc;
    let link = rendered_link_register_and_length(&tokens);
    if !is_instruction_pc && tokens.get(1).copied() != Some(destination.as_str()) {
        return Err(invalid_derived_register(
            trace_inst_id,
            format!(
                "effect declares {destination}, but dynamic instruction is `{}`",
                row.instruction
            ),
        ));
    }
    let expected_mnemonics: &[&str] = match expression.operation {
        MultihartDerivedRegisterOperation::ReadInstructionStartPc => {
            &["csrrs", "jal", "jalr", "c.jal", "c.jalr"]
        }
        MultihartDerivedRegisterOperation::Move => &["mv", "addi"],
        MultihartDerivedRegisterOperation::Add => &["add", "addi"],
        MultihartDerivedRegisterOperation::Sub => &["sub"],
        MultihartDerivedRegisterOperation::And => &["and", "andi"],
        MultihartDerivedRegisterOperation::Or => &["or", "ori"],
        MultihartDerivedRegisterOperation::ShiftLeftLogical => &["slli"],
        MultihartDerivedRegisterOperation::ShiftRightLogical => &["srli"],
    };
    if !tokens
        .first()
        .is_some_and(|mnemonic| expected_mnemonics.contains(mnemonic))
    {
        return Err(invalid_derived_register(
            trace_inst_id,
            format!(
                "derived {:?} metadata does not match dynamic instruction `{}`",
                expression.operation, row.instruction
            ),
        ));
    }
    if is_instruction_pc {
        if let Some((link_register, expected_length)) = link {
            if link_register != destination_register {
                return Err(invalid_derived_register(
                    trace_inst_id,
                    format!(
                        "link-PC effect declares {destination}, but dynamic instruction `{}` links x{link_register}",
                        row.instruction
                    ),
                ));
            }
            let [MultihartDerivedRegisterOperand::InstructionStartPc { addend, .. }] =
                expression.operands.as_slice()
            else {
                return Err(invalid_derived_register(
                    trace_inst_id,
                    format!(
                        "link-PC effect for {destination} must contain one InstructionStartPc operand"
                    ),
                ));
            };
            if *addend != expected_length {
                return Err(invalid_derived_register(
                    trace_inst_id,
                    format!(
                        "link-PC effect for {destination} must use PC addend {expected_length}, got {addend}"
                    ),
                ));
            }
        } else if tokens.as_slice() != ["csrrs", destination.as_str(), "mepc", "x0"] {
            return Err(invalid_derived_register(
                trace_inst_id,
                format!(
                    "instruction-PC effect requires exact `csrrs {destination}, mepc, x0` or a link jump, got `{}`",
                    row.instruction
                ),
            ));
        } else if let [MultihartDerivedRegisterOperand::InstructionStartPc { addend, .. }] =
            expression.operands.as_slice()
        {
            if *addend != 0 {
                return Err(invalid_derived_register(
                    trace_inst_id,
                    format!("mepc instruction-PC effect must use addend 0, got {addend}"),
                ));
            }
        }
    }
    if expression.operation == MultihartDerivedRegisterOperation::Move
        && tokens.first().copied() == Some("addi")
        && (tokens.len() != 4 || tokens.last().copied() != Some("0"))
    {
        return Err(invalid_derived_register(
            trace_inst_id,
            format!(
                "lowered move requires exact `addi {destination}, rs, 0`, got `{}`",
                row.instruction
            ),
        ));
    }
    let actual_sources = rendered_derived_source_registers(row);
    let declared_sources = expression
        .operands
        .iter()
        .filter_map(|operand| match operand {
            MultihartDerivedRegisterOperand::Register { register, .. } => Some(*register),
            MultihartDerivedRegisterOperand::Immediate { .. }
            | MultihartDerivedRegisterOperand::SymbolAddress { .. }
            | MultihartDerivedRegisterOperand::InstructionStartPc { .. } => None,
        })
        .collect::<Vec<_>>();
    if expression.operation != MultihartDerivedRegisterOperation::ReadInstructionStartPc
        && actual_sources != declared_sources
    {
        return Err(invalid_derived_register(
            trace_inst_id,
            format!(
                "declared sources {declared_sources:?} do not match dynamic sources {actual_sources:?}"
            ),
        ));
    }
    Ok(())
}

fn insert_named_object_requirement(
    requirements: &mut BTreeMap<String, NamedObjectRequirement>,
    symbol: &str,
    size_bytes: u64,
) -> Result<(), MemoryObservationEvidenceError> {
    insert_named_object_requirement_with_policy(
        requirements,
        symbol,
        size_bytes,
        NamedObjectAddressPolicy::Anchor,
    )
}

fn insert_named_object_requirement_with_policy(
    requirements: &mut BTreeMap<String, NamedObjectRequirement>,
    symbol: &str,
    size_bytes: u64,
    address_policy: NamedObjectAddressPolicy,
) -> Result<(), MemoryObservationEvidenceError> {
    if size_bytes == 0 {
        return Err(MemoryObservationEvidenceError::MissingObjectSize {
            symbol: symbol.to_string(),
        });
    }
    let requirement =
        requirements
            .entry(symbol.to_string())
            .or_insert_with(|| NamedObjectRequirement {
                size_bytes,
                writer_offsets: BTreeMap::new(),
                address_policy: address_policy.clone(),
            });
    if requirement.size_bytes != size_bytes {
        return Err(MemoryObservationEvidenceError::ConflictingObjectSize {
            symbol: symbol.to_string(),
            left_size: requirement.size_bytes,
            right_size: size_bytes,
        });
    }
    if requirement.address_policy != address_policy {
        return Err(
            MemoryObservationEvidenceError::ConflictingObjectAddressPolicy {
                symbol: symbol.to_string(),
            },
        );
    }
    Ok(())
}

fn shadow_stack_memory_operation_index(
    testcase: &GeneratedTestCase,
) -> Result<BTreeMap<TraceInstId, ShadowStackMemoryOperation>, MemoryObservationEvidenceError> {
    let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
        return Ok(BTreeMap::new());
    };
    let mut operations = BTreeMap::new();
    for protocol in &plan.cross_hart_shadow_stack_protocols {
        for (hart_id, sequence_slot, target_opcode, companion_opcode, stack_symbol, access_width) in [
            (
                protocol.hart_a_id,
                protocol.hart_a_slot,
                protocol.hart_a_original_typed_opcode.as_str(),
                protocol.hart_a_companion_opcode.as_deref(),
                protocol.hart_a_stack_slot_label.as_str(),
                protocol.hart_a_access_width_bytes,
            ),
            (
                protocol.hart_b_id,
                protocol.hart_b_slot,
                protocol.hart_b_original_typed_opcode.as_str(),
                protocol.hart_b_companion_opcode.as_deref(),
                protocol.hart_b_stack_slot_label.as_str(),
                protocol.hart_b_access_width_bytes,
            ),
        ] {
            let target_location = MultihartComparisonEffectLocation {
                hart_id,
                sequence_slot,
                phase: MultihartSequenceEffectPhase::Target,
                traceable_ordinal: 0,
            };
            let target_trace_inst_id = trace_inst_id_for_effect_location(testcase, target_location)
                .ok_or(MemoryObservationEvidenceError::InvalidEffectLocation {
                    hart_id,
                    sequence_slot,
                    phase: MultihartSequenceEffectPhase::Target,
                    traceable_ordinal: 0,
                })?;
            insert_shadow_stack_memory_operation(
                &mut operations,
                target_trace_inst_id,
                ShadowStackMemoryOperation {
                    pair_index: protocol.pair_index,
                    hart_id,
                    sequence_slot,
                    stack_symbol: stack_symbol.to_string(),
                    access_width_bytes: access_width,
                    writes_memory: shadow_stack_opcode_writes_memory(target_opcode),
                },
            )?;

            let Some(companion_opcode) = companion_opcode else {
                continue;
            };
            let companion_catalog_name = companion_opcode
                .split_whitespace()
                .next()
                .unwrap_or(companion_opcode);
            let sequence = testcase
                .harts
                .iter()
                .find(|hart| hart.hart_id == hart_id)
                .and_then(|hart| hart.test.get(sequence_slot))
                .ok_or(MemoryObservationEvidenceError::InvalidEffectLocation {
                    hart_id,
                    sequence_slot,
                    phase: MultihartSequenceEffectPhase::Target,
                    traceable_ordinal: 0,
                })?;
            let companion_locations = [
                (
                    MultihartSequenceEffectPhase::Pre,
                    sequence.pre_instructions.as_slice(),
                ),
                (
                    MultihartSequenceEffectPhase::Post,
                    sequence.post_instructions.as_slice(),
                ),
            ]
            .into_iter()
            .flat_map(|(phase, instructions)| {
                instructions
                    .iter()
                    .filter(|instruction| instruction_is_traceable(instruction))
                    .enumerate()
                    .filter_map(move |(traceable_ordinal, instruction)| {
                        (instruction.sequence_catalog_instruction_name()
                            == Some(companion_catalog_name))
                        .then_some(MultihartComparisonEffectLocation {
                            hart_id,
                            sequence_slot,
                            phase,
                            traceable_ordinal,
                        })
                    })
            })
            .collect::<Vec<_>>();
            if companion_locations.len() != 1 {
                return Err(
                    MemoryObservationEvidenceError::InvalidShadowStackCompanionLocation {
                        pair_index: protocol.pair_index,
                        hart_id,
                        sequence_slot,
                        opcode: companion_opcode.to_string(),
                        matches: companion_locations.len(),
                    },
                );
            }
            let companion_trace_inst_id =
                trace_inst_id_for_effect_location(testcase, companion_locations[0]).ok_or(
                    MemoryObservationEvidenceError::InvalidEffectLocation {
                        hart_id,
                        sequence_slot,
                        phase: companion_locations[0].phase,
                        traceable_ordinal: companion_locations[0].traceable_ordinal,
                    },
                )?;
            insert_shadow_stack_memory_operation(
                &mut operations,
                companion_trace_inst_id,
                ShadowStackMemoryOperation {
                    pair_index: protocol.pair_index,
                    hart_id,
                    sequence_slot,
                    stack_symbol: stack_symbol.to_string(),
                    access_width_bytes: access_width,
                    writes_memory: shadow_stack_opcode_writes_memory(companion_catalog_name),
                },
            )?;
        }
    }
    Ok(operations)
}

fn insert_shadow_stack_memory_operation(
    operations: &mut BTreeMap<TraceInstId, ShadowStackMemoryOperation>,
    trace_inst_id: TraceInstId,
    operation: ShadowStackMemoryOperation,
) -> Result<(), MemoryObservationEvidenceError> {
    if let Some(previous) = operations.insert(trace_inst_id, operation.clone())
        && previous != operation
    {
        return Err(
            MemoryObservationEvidenceError::ConflictingShadowStackMemoryOperation {
                hart_id: trace_inst_id.hart_id,
                local_index: trace_inst_id.local_index,
            },
        );
    }
    Ok(())
}

fn split_main_region_around_objects(
    main_region: &MemoryObservationRegion,
    object_regions: &[MemoryObservationRegion],
) -> Result<Vec<MemoryObservationRegion>, MemoryObservationRegionError> {
    let (main_start, main_end) = main_region.absolute_range();
    let (canonical_start, _) = main_region.canonical_range();
    let mut excluded = object_regions
        .iter()
        .filter_map(|region| {
            let (start, end) = region.absolute_range();
            (start >= main_start && end <= main_end).then_some((start, end))
        })
        .collect::<Vec<_>>();
    if excluded.is_empty() {
        return Ok(vec![main_region.clone()]);
    }
    excluded.sort_unstable();

    let mut merged = Vec::<(u64, u64)>::new();
    for (start, end) in excluded {
        if let Some((_, previous_end)) = merged.last_mut()
            && start <= previous_end.saturating_add(1)
        {
            *previous_end = (*previous_end).max(end);
        } else {
            merged.push((start, end));
        }
    }

    let mut regions = Vec::with_capacity(merged.len() + 1);
    let mut cursor = Some(main_start);
    for (index, (excluded_start, excluded_end)) in merged.iter().copied().enumerate() {
        let Some(segment_start) = cursor else {
            break;
        };
        if segment_start < excluded_start {
            let segment_canonical_start = canonical_start
                .checked_add(segment_start - main_start)
                .expect("subrange canonical start is inside the validated main region");
            regions.push(MemoryObservationRegion::from_inclusive_range(
                format!(
                    "{}-gap-{index}",
                    MemoryObservationRegions::PROGRAM_MEMORY_NAME
                ),
                (segment_start, excluded_start - 1),
                segment_canonical_start,
            )?);
        }
        cursor = excluded_end.checked_add(1);
    }

    if let Some(segment_start) = cursor
        && segment_start <= main_end
    {
        let segment_canonical_start = canonical_start
            .checked_add(segment_start - main_start)
            .expect("subrange canonical start is inside the validated main region");
        regions.push(MemoryObservationRegion::from_inclusive_range(
            format!(
                "{}-gap-{}",
                MemoryObservationRegions::PROGRAM_MEMORY_NAME,
                merged.len()
            ),
            (segment_start, main_end),
            segment_canonical_start,
        )?);
    }
    Ok(regions)
}

fn shadow_stack_opcode_writes_memory(opcode: &str) -> bool {
    !opcode.contains("sspopchk") && opcode != "ssrdp"
}

fn named_protocol_object_requirements(
    testcase: &GeneratedTestCase,
    shadow_stack_memory_operations: &BTreeMap<TraceInstId, ShadowStackMemoryOperation>,
) -> Result<BTreeMap<String, NamedObjectRequirement>, MemoryObservationEvidenceError> {
    let mut requirements = BTreeMap::<String, NamedObjectRequirement>::new();
    let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
        return Ok(requirements);
    };
    if plan.fragment_plan.is_some() {
        for object in &plan.memory_objects {
            if object.object_id == riscv_instruction::fragments::DATA_SYMBOL {
                insert_named_object_requirement(
                    &mut requirements,
                    &object.object_id,
                    object.size_bytes,
                )?;
            }
        }
    }
    for protocol in &plan.cross_hart_lr_sc_protocols {
        let Some(object) = protocol.memory_object.as_ref() else {
            continue;
        };
        let size_bytes = u64::from(object.size_bytes);
        let writer_offset = u64::from(protocol.writer_address_offset);
        insert_named_object_requirement(&mut requirements, &object.target_symbol, size_bytes)?;
        let requirement = requirements
            .get_mut(&object.target_symbol)
            .expect("the exact target requirement was just inserted");
        if let Some(previous) = requirement
            .writer_offsets
            .insert(object.writer_symbol.clone(), writer_offset)
            && previous != writer_offset
        {
            return Err(MemoryObservationEvidenceError::ConflictingWriterOffset {
                target_symbol: object.target_symbol.clone(),
                writer_symbol: object.writer_symbol.clone(),
                left_offset: previous,
                right_offset: writer_offset,
            });
        }
    }

    // Shadow target logs use different address domains: Spike reports the
    // original virtual address while XiangShan reports the translated physical
    // address. Preserve only memory-writing targets and select one of those two
    // exact intervals from the target row's raw write evidence. Page-table PTE
    // writes are deliberately not exposed as generic memory effects because
    // their PPN payload is provider-relative and requires a typed oracle.
    for protocol in &plan.cross_hart_shadow_stack_protocols {
        for (hart_id, sequence_slot, stack_slot, access_width) in [
            (
                protocol.hart_a_id,
                protocol.hart_a_slot,
                protocol.hart_a_stack_slot_label.as_str(),
                protocol.hart_a_access_width_bytes,
            ),
            (
                protocol.hart_b_id,
                protocol.hart_b_slot,
                protocol.hart_b_stack_slot_label.as_str(),
                protocol.hart_b_access_width_bytes,
            ),
        ] {
            if access_width == 0 {
                continue;
            }
            let operation_trace_inst_ids = shadow_stack_memory_operations
                .iter()
                .filter_map(|(trace_inst_id, operation)| {
                    (operation.hart_id == hart_id
                        && operation.sequence_slot == sequence_slot
                        && operation.stack_symbol == stack_slot)
                        .then_some(*trace_inst_id)
                })
                .collect::<Vec<_>>();
            if operation_trace_inst_ids.is_empty() {
                return Err(MemoryObservationEvidenceError::InvalidEffectLocation {
                    hart_id,
                    sequence_slot,
                    phase: MultihartSequenceEffectPhase::Target,
                    traceable_ordinal: 0,
                });
            }
            insert_named_object_requirement_with_policy(
                &mut requirements,
                stack_slot,
                u64::from(access_width),
                NamedObjectAddressPolicy::PhysicalOrVirtualAlias {
                    operation_trace_inst_ids,
                    alias_offset_bytes: protocol.virtual_alias_offset_bytes,
                },
            )?;
        }
    }

    // Active backing-page initialization and request/ack words carry stable
    // literal data and can be compared after address canonicalization. PTE
    // table stores carry provider-specific PPNs; they are checked against the
    // resolved page/table symbols before normalization instead of being raw
    // cross-provider memory effects.
    const ACTIVE_PAGE_BYTES: u64 = 4096;
    for protocol in &plan.cross_hart_active_satp_protocols {
        for page in [&protocol.old_page_label, &protocol.new_page_label] {
            insert_named_object_requirement(&mut requirements, page, ACTIVE_PAGE_BYTES)?;
        }
        insert_named_object_requirement(&mut requirements, &protocol.request_label, 4)?;
        insert_named_object_requirement(&mut requirements, &protocol.acknowledge_label, 4)?;
    }

    // The instruction generator owns the object sizes for ordinary generated
    // synchronized data too. Import those typed objects directly so providers
    // with different ELF layouts can normalize their observed addresses while
    // retaining the same byte outputs for comparison.
    for object in &plan.memory_objects {
        if let Some(existing) = requirements.get(&object.object_id) {
            if existing.size_bytes != object.size_bytes {
                return Err(MemoryObservationEvidenceError::ConflictingObjectSize {
                    symbol: object.object_id.clone(),
                    left_size: existing.size_bytes,
                    right_size: object.size_bytes,
                });
            }
        } else {
            insert_named_object_requirement(
                &mut requirements,
                &object.object_id,
                object.size_bytes,
            )?;
        }
    }
    Ok(requirements)
}

fn provider_object_start(
    symbol: &str,
    requirement: &NamedObjectRequirement,
    anchor: u64,
    raw_output: &ExecutionOutput,
) -> Option<u64> {
    let NamedObjectAddressPolicy::PhysicalOrVirtualAlias {
        operation_trace_inst_ids,
        alias_offset_bytes,
    } = &requirement.address_policy
    else {
        return Some(anchor);
    };
    let virtual_alias = anchor.checked_add(*alias_offset_bytes)?;
    let mut starts = BTreeSet::from([anchor, virtual_alias]);
    let writes = raw_output
        .per_hart
        .values()
        .flat_map(|hart| hart.instructions.iter())
        .filter(|row| {
            row.trace_inst_id
                .is_some_and(|trace_inst_id| operation_trace_inst_ids.contains(&trace_inst_id))
        })
        .flat_map(|row| row.memory_writes.iter().map(|write| write.addr))
        .collect::<Vec<_>>();
    if writes.is_empty() {
        // Without an observed address, skip layout normalization and let the
        // ordinary comparator inspect the provider output.
        return None;
    }

    starts.retain(|start| {
        let Some(end) = start.checked_add(requirement.size_bytes.saturating_sub(1)) else {
            return false;
        };
        writes
            .iter()
            .all(|address| (*start..=end).contains(address))
    });
    match starts.len() {
        1 => starts.first().copied(),
        // An unresolvable/ambiguous mapping is not a reason to reject an
        // execution. Leave the addresses in provider coordinates so their
        // differences remain visible to the normal cross-provider compare.
        _ => {
            let _ = symbol;
            None
        }
    }
}

fn resolve_relocated_symbol_anchors(
    raw_output: &ExecutionOutput,
    effects: &MultihartComparisonEffectIndex,
    isa_base: ISABase,
    allow_single_row_relocated_pseudo: bool,
) -> Result<BTreeMap<String, u64>, MemoryObservationEvidenceError> {
    let mut anchors = BTreeMap::<String, BTreeSet<u64>>::new();
    for (trace_inst_id, records) in &effects.by_trace_inst_id {
        for record in records {
            let MultihartComparisonEffect::RelocatedAddress { symbol, addend } = &record.effect
            else {
                continue;
            };
            let destination = record.destination_register.ok_or_else(|| {
                MemoryObservationEvidenceError::RelocatedAddressMissingDestination {
                    symbol: symbol.clone(),
                    hart_id: trace_inst_id.hart_id,
                    local_index: trace_inst_id.local_index,
                }
            })?;
            let destination_name = format!("x{destination}");
            let Some(hart) = raw_output.per_hart.get(&trace_inst_id.hart_id) else {
                continue;
            };
            let rows = hart
                .instructions
                .iter()
                .filter(|row| row.trace_inst_id == Some(*trace_inst_id))
                .filter_map(|row| {
                    row.register_writes
                        .iter()
                        .rev()
                        .find(|write| {
                            canonicalize_register_name(&write.name).as_deref()
                                == Some(destination_name.as_str())
                        })
                        .map(|write| (row.pc, write.value))
                })
                .collect::<Vec<_>>();
            // `lla` is a two-instruction AUIPC+ADDI expansion. Providers may
            // stop a partial trace after the AUIPC, leaving a perfectly valid
            // looking (but non-terminal) PC-relative value. Do not turn that
            // intermediate value into a symbol anchor; leave the requirement
            // incomplete so the caller reports missing evidence instead of a
            // fabricated/conflicting address.
            let distinct_component_pcs = rows.iter().map(|(pc, _)| *pc).collect::<BTreeSet<_>>();
            let single_row_complete = rows.len() == 1
                && hart
                    .instructions
                    .iter()
                    .filter(|row| row.trace_inst_id == Some(*trace_inst_id))
                    .any(|row| {
                        single_row_relocated_write_is_complete(
                            row,
                            destination,
                            allow_single_row_relocated_pseudo,
                        )
                    });
            if distinct_component_pcs.len() < 2 && !single_row_complete {
                continue;
            }
            // A relocated-address pseudo instruction (currently `lla`) expands
            // to a fixed sequence such as AUIPC+ADDI.  The same expansion may
            // execute repeatedly in a polling loop, and a partial trace can
            // end on the AUIPC of the last iteration.  Choosing the last
            // dynamic row therefore makes the anchor depend on where tracing
            // stopped rather than on the terminal component of the expansion.
            // Static instruction PCs are monotonic within this expansion, so
            // use the highest component PC and aggregate all observations at
            // that PC.  This keeps the resolver deterministic while retaining
            // strict conflict detection for genuinely different final values.
            let Some(terminal_pc) = rows.iter().map(|(pc, _)| *pc).max() else {
                continue;
            };
            let Ok(mut terminal_values) = rows
                .iter()
                .filter(|(pc, _)| *pc == terminal_pc)
                .map(|(_, value)| xlen_address(*value, isa_base, &destination_name))
                .collect::<Result<Vec<_>, _>>()
            else {
                continue;
            };
            terminal_values.sort_unstable();
            terminal_values.dedup();
            if terminal_values.len() != 1 {
                // Conflicting CPU observations cannot establish a stable
                // address anchor. Keep them raw for cross-provider comparison.
                continue;
            }
            let value = terminal_values[0];
            if let Some(anchor) = remove_signed_addend(value, *addend) {
                anchors.entry(symbol.clone()).or_default().insert(anchor);
            }
        }
    }

    Ok(anchors
        .into_iter()
        .filter_map(|(symbol, anchors)| {
            (anchors.len() == 1).then(|| (symbol, *anchors.first().expect("one anchor")))
        })
        .collect::<BTreeMap<_, _>>())
}

fn xlen_address(
    value: u128,
    isa_base: ISABase,
    register: &str,
) -> Result<u64, MemoryObservationEvidenceError> {
    match isa_base {
        ISABase::Rv32 => Ok((value & u128::from(u32::MAX)) as u64),
        ISABase::Rv64 => u64::try_from(value).map_err(|_| {
            MemoryObservationEvidenceError::RelocatedAddressValueOutOfRange {
                isa_base,
                register: register.to_string(),
                value,
            }
        }),
    }
}

fn remove_signed_addend(value: u64, addend: i64) -> Option<u64> {
    if addend >= 0 {
        value.checked_sub(addend as u64)
    } else {
        value.checked_add(addend.unsigned_abs())
    }
}

pub fn trace_inst_id_for_effect_location(
    testcase: &GeneratedTestCase,
    location: MultihartComparisonEffectLocation,
) -> Option<TraceInstId> {
    let hart = testcase
        .harts
        .iter()
        .find(|hart| hart.hart_id == location.hart_id)?;
    let sequence = hart.test.get(location.sequence_slot)?;
    let init_len = hart
        .init
        .iter()
        .map(traceable_sequence_len)
        .try_fold(0usize, usize::checked_add)?;
    let prior_test_len = hart
        .test
        .iter()
        .take(location.sequence_slot)
        .map(traceable_sequence_len)
        .try_fold(0usize, usize::checked_add)?;
    let pre_len = traceable_instruction_count(&sequence.pre_instructions);
    let target_len = usize::from(instruction_is_traceable(&sequence.instruction));
    let phase_offset = match location.phase {
        MultihartSequenceEffectPhase::Pre => {
            (location.traceable_ordinal < pre_len).then_some(location.traceable_ordinal)?
        }
        MultihartSequenceEffectPhase::Target => {
            (target_len == 1 && location.traceable_ordinal == 0).then_some(pre_len)?
        }
        MultihartSequenceEffectPhase::Post => {
            let post_len = traceable_instruction_count(&sequence.post_instructions);
            (location.traceable_ordinal < post_len)
                .then_some(pre_len + target_len + location.traceable_ordinal)?
        }
    };
    let local_index = init_len
        .checked_add(prior_test_len)?
        .checked_add(phase_offset)?;
    Some(TraceInstId::new(location.hart_id, local_index))
}

pub fn instruction_for_effect_location(
    testcase: &GeneratedTestCase,
    location: MultihartComparisonEffectLocation,
) -> Option<&riscv_instruction::RiscvInstruction> {
    let hart = testcase
        .harts
        .iter()
        .find(|hart| hart.hart_id == location.hart_id)?;
    let sequence = hart.test.get(location.sequence_slot)?;
    match location.phase {
        MultihartSequenceEffectPhase::Pre => sequence
            .pre_instructions
            .iter()
            .filter(|instruction| instruction_is_traceable(instruction))
            .nth(location.traceable_ordinal),
        MultihartSequenceEffectPhase::Target => (location.traceable_ordinal == 0
            && instruction_is_traceable(&sequence.instruction))
        .then_some(&sequence.instruction),
        MultihartSequenceEffectPhase::Post => sequence
            .post_instructions
            .iter()
            .filter(|instruction| instruction_is_traceable(instruction))
            .nth(location.traceable_ordinal),
    }
}

fn traceable_sequence_len(
    sequence: &riscv_instruction_types::InstructionSequence<riscv_instruction::RiscvInstruction>,
) -> usize {
    traceable_instruction_count(&sequence.pre_instructions)
        + usize::from(instruction_is_traceable(&sequence.instruction))
        + traceable_instruction_count(&sequence.post_instructions)
}

fn traceable_instruction_count(instructions: &[riscv_instruction::RiscvInstruction]) -> usize {
    instructions
        .iter()
        .filter(|instruction| instruction_is_traceable(instruction))
        .count()
}

fn instruction_is_traceable(instruction: &riscv_instruction::RiscvInstruction) -> bool {
    riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
        &instruction.to_string(),
    )
}

