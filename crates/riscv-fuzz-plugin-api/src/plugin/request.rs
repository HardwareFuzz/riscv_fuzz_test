use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use riscv_instruction::{
    RegisterBank, RiscvInstruction, RuntimeOperandAccess, RuntimeOperandUsage,
    march_util::InstructionMetadataLookup,
};
use riscv_instruction_types::{InstructionSequence, LoadImmediatePurpose, PseudoInstruction};

use crate::coverage::CoverageMode;
use crate::error::ImplExecutionError;
use crate::execution::ExecutionOutput;
use crate::isa::{ISABase, IsaExtensions};
use crate::metadata::CorePluginMetadata;
use crate::metadata::{AlignmentMode, FloatExtension};

pub type PerHartTypedSequences<'a> = &'a [(u32, &'a [InstructionSequence<RiscvInstruction>])];

pub fn typed_sequences_for_hart<'a>(
    typed_sequences: Option<PerHartTypedSequences<'a>>,
    hart_id: u32,
) -> Option<&'a [InstructionSequence<RiscvInstruction>]> {
    typed_sequences?
        .iter()
        .find_map(|(candidate_hart, sequences)| (*candidate_hart == hart_id).then_some(*sequences))
        .filter(|sequences| !sequences.is_empty())
}

pub fn validate_typed_execution_output(
    _output: &mut ExecutionOutput,
    typed_sequences: PerHartTypedSequences<'_>,
) -> Result<(), ImplExecutionError> {
    for &(hart_id, expected_sequences) in typed_sequences {
        let hart = _output.per_hart.get(&hart_id).ok_or_else(|| {
            ImplExecutionError::Generic(format!(
                "plugin output is missing hart {hart_id} for typed execution"
            ))
        })?;
        let expected_flattened = flattened_typed_instructions(expected_sequences);
        for instruction in &hart.instructions {
            let Some(trace_inst_id) = instruction.trace_inst_id else {
                continue;
            };
            if trace_inst_id.hart_id != hart_id {
                return Err(ImplExecutionError::Generic(format!(
                    "plugin output row at pc 0x{:x} for hart {hart_id} points at hart {}",
                    instruction.pc, trace_inst_id.hart_id
                )));
            }
            if expected_flattened.get(trace_inst_id.local_index).is_none() {
                return Err(ImplExecutionError::Generic(format!(
                    "plugin output row at pc 0x{:x} for hart {hart_id} points at missing trace instruction {} (available={})",
                    instruction.pc,
                    trace_inst_id.local_index,
                    expected_flattened.len()
                )));
            }
            // The output instruction spelling is provider evidence. Do not
            // judge it against a local model of what the CPU should have
            // executed; keep only the trace identity checks needed to align
            // observations across providers. Architectural disagreements are
            // reported by comparing the providers' observed results.
        }
    }
    Ok(())
}

/// Validate the dynamic identity of every collected instruction row.
///
/// A token or a legacy `(pc, clk_start)` pair can distinguish repeated
/// executions of one static instruction. An untimed legacy row cannot: a
/// repeated PC may be either another retirement or a late update to the first
/// row. Callers that require a complete execution must preserve those rows and
/// reject the ambiguous trace instead of silently merging it.
pub fn validate_dynamic_execution_identity(
    output: &ExecutionOutput,
) -> Result<(), ImplExecutionError> {
    for (&hart_id, hart) in &output.per_hart {
        let mut seen_legacy_rows = BTreeSet::new();
        let mut seen_tokens = BTreeSet::new();
        let mut previous_term_seq: Option<u64> = None;
        let mut previous_instret_seq: Option<u64> = None;
        for (row_index, instruction) in hart.instructions.iter().enumerate() {
            let timing = &instruction.timing;
            if timing.is_recorded() && !timing.is_consistent() {
                return Err(ImplExecutionError::Generic(format!(
                    "plugin output for hart {hart_id} row {row_index} at pc 0x{:x} contains inconsistent instruction timing",
                    instruction.pc
                )));
            }
            let Some(token) = timing.token else {
                // A few legacy providers expose ordered per-hart retirement
                // cycles but no CX Trace V2 token.  Their (PC, start-cycle)
                // pair is a stable dynamic identity, and the streaming delta
                // uses the same key.  Untimed duplicate PCs remain ambiguous
                // and are still rejected.
                let legacy_key = (instruction.pc, timing.clk_start);
                if seen_legacy_rows.insert(legacy_key) {
                    continue;
                }
                return Err(ImplExecutionError::Generic(format!(
                    "plugin output for hart {hart_id} contains duplicate legacy asm row pc 0x{:x} at clk_start={:?}; dynamic rows require a distinct start cycle or CX Trace V2 token",
                    instruction.pc, timing.clk_start
                )));
            };
            if !seen_tokens.insert(token) {
                return Err(ImplExecutionError::Generic(format!(
                    "plugin output for hart {hart_id} contains duplicate dynamic instruction token {token}"
                )));
            }

            let term_seq = timing.term_seq.expect("consistent V2 timing has term_seq");
            if let Some(previous) = previous_term_seq {
                let expected = previous.checked_add(1).ok_or_else(|| {
                    ImplExecutionError::Generic(format!(
                        "plugin output for hart {hart_id} term_seq overflow after {previous}"
                    ))
                })?;
                if term_seq != expected {
                    return Err(ImplExecutionError::Generic(format!(
                        "plugin output for hart {hart_id} has non-contiguous term_seq at row {row_index}: expected {expected}, got {term_seq}"
                    )));
                }
            }
            previous_term_seq = Some(term_seq);

            if timing.retired == Some(true) {
                let actual = timing
                    .instret_seq
                    .expect("consistent retired V2 timing has instret_seq");
                if let Some(previous) = previous_instret_seq {
                    let expected = previous.checked_add(1).ok_or_else(|| {
                        ImplExecutionError::Generic(format!(
                            "plugin output for hart {hart_id} instret_seq overflow after {previous}"
                        ))
                    })?;
                    if actual != expected {
                        return Err(ImplExecutionError::Generic(format!(
                            "plugin output for hart {hart_id} has non-contiguous instret_seq at row {row_index}: expected {expected}, got {actual}"
                        )));
                    }
                }
                previous_instret_seq = Some(actual);
            }
        }
    }
    Ok(())
}

pub fn flattened_sequence_instruction_count(
    sequences: &[InstructionSequence<RiscvInstruction>],
) -> usize {
    flattened_typed_instructions(sequences).len()
}

/// Flatten the exact traceable source instructions in the order used for
/// `TraceInstId::local_index` assignment.  Keeping this in the plugin API
/// avoids letting each provider (or the streaming comparator) reimplement a
/// subtly different notion of a traceable row.
pub fn flattened_typed_instructions(
    sequences: &[InstructionSequence<RiscvInstruction>],
) -> Vec<RiscvInstruction> {
    sequences
        .iter()
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .filter(|instruction| is_traceable_typed_instruction(instruction))
        .cloned()
        .collect()
}

fn is_traceable_typed_instruction(instruction: &RiscvInstruction) -> bool {
    let trimmed = instruction.to_string();
    let trimmed = trimmed.trim();
    !trimmed.is_empty()
        && !trimmed.starts_with('#')
        && !trimmed.starts_with("//")
        && !trimmed.starts_with(';')
        && !trimmed.starts_with('.')
        && !trimmed.ends_with(':')
}

/// Return a stable source identity for a traceable typed instruction.
///
/// Provider memory windows are intentionally relocated per implementation.
/// Their typed `BaseAddress`, floating-point source-address, and vector
/// source-address helpers therefore carry different immediates even though
/// they are the same static source row.  Normalize only those explicitly
/// relocatable helpers; every ordinary instruction operand remains part of the
/// identity.
///
/// `LoadImmediatePurpose` is generator metadata, not an architectural opcode
/// operand.  It is deliberately omitted from the signature: GNU objdump and
/// provider traces reconstruct a plain `li` as `Generic`, even when the
/// generator tagged the same instruction as `CsrValue`, `CsrOperandValue`, or
/// another private setup role.  Comparing that metadata would turn a valid
/// source/disassembly round trip into a false execution failure while still
/// allowing an actual opcode/operand mismatch to be caught below.
pub fn typed_instruction_signature(instruction: &RiscvInstruction) -> String {
    let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { purpose, .. }) = instruction
    else {
        return instruction.to_string();
    };

    let mut normalized = instruction.clone();
    if matches!(
        purpose,
        LoadImmediatePurpose::BaseAddress
            | LoadImmediatePurpose::FloatingPointSourceAddress
            | LoadImmediatePurpose::VectorOperandSourceAddress { .. }
    ) && let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { immediate, .. }) =
        &mut normalized
    {
        *immediate = match immediate {
            riscv_instruction_types::XLenImmediate::X32(_) => {
                riscv_instruction_types::XLenImmediate::X32(0)
            }
            riscv_instruction_types::XLenImmediate::X64(_) => {
                riscv_instruction_types::XLenImmediate::X64(0)
            }
        };
    }
    // Keep the signature in the same textual domain as provider disassembly.
    // The purpose was used only to decide whether the immediate is
    // relocatable; it is not part of the emitted instruction identity.
    normalized.to_string()
}

/// Compare a provider-observed instruction with its typed source identity.
///
/// The source side still carries `LoadImmediatePurpose`, but the instruction
/// crossing the plugin ABI is reconstructed from plain assembly/protobuf and
/// therefore normally comes back as a `Generic` `li`.  For an explicitly
/// relocatable source helper, apply that source role to the observed operand
/// before comparing.  This keeps the comparison strict for the destination
/// register and every non-relocatable immediate while accepting only the
/// provider-relative address rewrite that the testcase contract authorizes.
pub fn typed_instruction_matches(expected: &RiscvInstruction, observed: &RiscvInstruction) -> bool {
    if observed_is_single_instruction_lla(expected, observed) {
        return true;
    }
    let expected_signature = typed_instruction_signature(expected);
    let observed_signature = typed_instruction_signature_for_expected(expected, observed);
    expected_signature == observed_signature
}

/// Some link layouts let GNU `as`/`ld` materialize `lla rd, symbol` as one
/// absolute `addi rd, x0, imm` row. Accept that concrete spelling for typed
/// identity checks; the exact comparison evidence layer still verifies the
/// observed address against its relocated symbol before treating it as a
/// complete effect.
fn observed_is_single_instruction_lla(
    expected: &RiscvInstruction,
    observed: &RiscvInstruction,
) -> bool {
    let RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, .. }) = expected else {
        return false;
    };
    if observed.to_string().split_whitespace().next() != Some("addi") {
        return false;
    }

    let operands = observed.register_operands();
    let destinations = operands
        .iter()
        .filter(|operand| operand.usage == RuntimeOperandUsage::Destination)
        .collect::<Vec<_>>();
    let sources = operands
        .iter()
        .filter(|operand| operand.usage == RuntimeOperandUsage::Source)
        .collect::<Vec<_>>();
    destinations.len() == 1
        && sources.len() == 1
        && destinations[0].register.bank == RegisterBank::Integer
        && destinations[0].register.physical_number == rd.physical_index()
        && sources[0].register.bank == RegisterBank::Integer
        && sources[0].register.physical_number == 0
}

fn typed_instruction_signature_for_expected(
    expected: &RiscvInstruction,
    observed: &RiscvInstruction,
) -> String {
    let relocatable = matches!(
        expected,
        RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
            purpose: LoadImmediatePurpose::BaseAddress
                | LoadImmediatePurpose::FloatingPointSourceAddress
                | LoadImmediatePurpose::VectorOperandSourceAddress { .. },
            ..
        })
    );
    if !relocatable {
        return typed_instruction_signature(observed);
    }

    let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { immediate, .. }) = observed
    else {
        return typed_instruction_signature(observed);
    };
    let mut normalized = observed.clone();
    if let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
        immediate: observed_immediate,
        ..
    }) = &mut normalized
    {
        *observed_immediate = match immediate {
            riscv_instruction_types::XLenImmediate::X32(_) => {
                riscv_instruction_types::XLenImmediate::X32(0)
            }
            riscv_instruction_types::XLenImmediate::X64(_) => {
                riscv_instruction_types::XLenImmediate::X64(0)
            }
        };
    }
    normalized.to_string()
}

fn init_barrier_data(hart_count: u32) -> String {
    format!(
        r#".pushsection .data.riscv_fuzz_sync,"aw",@progbits
.balign 4
.Lriscv_fuzz_init_ready:
.zero {}
.Lriscv_fuzz_init_release:
.word 0
.popsection"#,
        hart_count.max(2) * 4
    )
}

fn multihart_initialization_boundary(instruction: &RiscvInstruction) -> Option<(u32, u32)> {
    let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { purpose, .. }) = instruction
    else {
        return None;
    };
    match purpose {
        LoadImmediatePurpose::MultihartInitializationBoundary {
            hart_id,
            hart_count,
        } => Some((*hart_id, *hart_count)),
        _ => None,
    }
}

fn render_sequences_as_asm_lines(
    hart_id: u32,
    sequences: &[InstructionSequence<RiscvInstruction>],
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut boundary_hart_count = None;
    for seq in sequences {
        for instruction in &seq.pre_instructions {
            render_instruction_as_asm_lines(instruction, &mut lines, &mut boundary_hart_count);
        }
        render_instruction_as_asm_lines(&seq.instruction, &mut lines, &mut boundary_hart_count);
        for instruction in &seq.post_instructions {
            render_instruction_as_asm_lines(instruction, &mut lines, &mut boundary_hart_count);
        }
    }
    if let Some(hart_count) = boundary_hart_count
        && hart_id == 0
    {
        lines.push(init_barrier_data(hart_count));
    }
    wrap_with_roi_markers(hart_id, lines)
}

fn roi_marker_lines(hart_id: u32, marker: &str) -> Vec<String> {
    let symbol = format!("cx_roi_{marker}_h{hart_id}");
    vec![
        ".option push".to_string(),
        ".option norvc".to_string(),
        format!(".globl {symbol}"),
        format!("{symbol}:"),
        ".4byte 0x00000013 /* addi x0, x0, 0 */".to_string(),
        ".option pop".to_string(),
    ]
}

fn wrap_with_roi_markers(hart_id: u32, payload: Vec<String>) -> Vec<String> {
    // Keep the core template's testcase label at a distinct address from the
    // global ROI symbol.  GNU objdump emits only one name when adjacent labels
    // alias the same address, which made providers that delimit their mapping
    // with `testcase_code:` fail to find that local label.  This fixed-width
    // framework NOP is outside the measured ROI and, as an assembler directive,
    // cannot consume a caller source-instruction identity.
    let mut lines = vec![
        ".option push".to_string(),
        ".option norvc".to_string(),
        ".4byte 0x00000013 /* CX ROI pre-marker guard */".to_string(),
        ".option pop".to_string(),
    ];
    lines.extend(roi_marker_lines(hart_id, "begin"));
    lines.extend(payload);
    lines.extend(roi_marker_lines(hart_id, "end"));
    lines
}

fn render_instruction_as_asm_lines(
    instruction: &RiscvInstruction,
    lines: &mut Vec<String>,
    boundary_hart_count: &mut Option<u32>,
) {
    if let Some((_, hart_count)) = multihart_initialization_boundary(instruction) {
        *boundary_hart_count = Some(hart_count);
    }
    let asm = instruction.to_string();
    let Some(metadata) = instruction.instruction_metadata() else {
        // Pseudo instructions and assembler directives intentionally inherit
        // the surrounding option state.  Control-flow capsules use that fact
        // to force their sentinel NOP to a specific width.
        lines.push(asm);
        return;
    };

    // GNU as is allowed to compress a standard spelling such as `ebreak` or
    // `addi` whenever C is enabled.  Conversely, a compressed catalog entry
    // must be assembled with RVC enabled.  Scope the option to this one real
    // instruction so the emitted opcode still represents the typed IR value.
    lines.push(".option push".to_string());
    lines.push(if metadata.is_compressed_encoding() {
        ".option rvc".to_string()
    } else {
        ".option norvc".to_string()
    });
    lines.push(asm);
    lines.push(".option pop".to_string());
}

#[derive(Debug, Clone, Copy)]
pub struct ExecuteRequest<'a> {
    pub run_root: &'a Path,
    pub isa_base: ISABase,
    pub hart_inputs: PerHartTypedSequences<'a>,
    pub extension_override: Option<&'a IsaExtensions>,
    pub float_mode_override: Option<FloatExtension>,
    pub alignment_mode: AlignmentMode,
    pub coverage_mode: CoverageMode,
    /// Inclusive physical testcase RAM interval shared by all providers.
    /// `None` preserves the legacy provider memory-map behavior.
    pub testcase_ram_range: Option<(u64, u64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OwnedExecuteRequest {
    pub run_root: PathBuf,
    pub isa_base: ISABase,
    pub hart_inputs: Vec<(u32, Vec<InstructionSequence<RiscvInstruction>>)>,
    pub extension_override: Option<IsaExtensions>,
    pub float_mode_override: Option<FloatExtension>,
    pub alignment_mode: AlignmentMode,
    pub coverage_mode: CoverageMode,
    /// Inclusive physical testcase RAM interval shared by all providers.
    /// Old serialized requests omit this field and retain the legacy behavior.
    #[serde(default)]
    pub testcase_ram_range: Option<(u64, u64)>,
}

impl OwnedExecuteRequest {
    pub fn with_borrowed<R>(&self, f: impl FnOnce(ExecuteRequest<'_>) -> R) -> R {
        let hart_inputs = self
            .hart_inputs
            .iter()
            .map(|(hart_id, sequences)| (*hart_id, sequences.as_slice()))
            .collect::<Vec<_>>();

        f(ExecuteRequest {
            run_root: &self.run_root,
            isa_base: self.isa_base,
            hart_inputs: &hart_inputs,
            extension_override: self.extension_override.as_ref(),
            float_mode_override: self.float_mode_override,
            alignment_mode: self.alignment_mode,
            coverage_mode: self.coverage_mode,
            testcase_ram_range: self.testcase_ram_range,
        })
    }
}

impl From<ExecuteRequest<'_>> for OwnedExecuteRequest {
    fn from(request: ExecuteRequest<'_>) -> Self {
        Self {
            run_root: request.run_root.to_path_buf(),
            isa_base: request.isa_base,
            hart_inputs: request
                .hart_inputs
                .iter()
                .map(|(hart_id, sequences)| (*hart_id, sequences.to_vec()))
                .collect(),
            extension_override: request.extension_override.cloned(),
            float_mode_override: request.float_mode_override,
            alignment_mode: request.alignment_mode,
            coverage_mode: request.coverage_mode,
            testcase_ram_range: request.testcase_ram_range,
        }
    }
}

pub fn build_per_hart_asm(
    hart_inputs: PerHartTypedSequences<'_>,
    isa_base: ISABase,
    build: impl FnOnce(&[(u32, &[String])], ISABase) -> Result<String, crate::error::ConfigError>,
) -> Result<String, crate::error::ConfigError> {
    let per_hart_owned: Vec<(u32, Vec<String>)> = hart_inputs
        .iter()
        .map(|(hart_id, sequences)| (*hart_id, render_sequences_as_asm_lines(*hart_id, sequences)))
        .collect();
    let per_hart_borrowed: Vec<(u32, &[String])> = per_hart_owned
        .iter()
        .map(|(hart_id, lines)| (*hart_id, lines.as_slice()))
        .collect();
    build(per_hart_borrowed.as_slice(), isa_base)
}

pub fn validate_execute_request_with_config<C>(
    request: &ExecuteRequest<'_>,
    metadata: &CorePluginMetadata,
    build_config: impl FnOnce(&ExecuteRequest<'_>, &Path, ISABase) -> Result<C, ImplExecutionError>,
) -> Result<(), ImplExecutionError> {
    request.validate_basic_plugin_request(metadata)?;
    let _ = build_config(request, request.run_root, request.isa_base)?;
    Ok(())
}

pub fn execute_with_config<C>(
    request: ExecuteRequest<'_>,
    build_config: impl FnOnce(&ExecuteRequest<'_>, &Path, ISABase) -> Result<C, ImplExecutionError>,
    execute: impl FnOnce(C, &Path, &[(u32, &[String])]) -> Result<ExecutionOutput, ImplExecutionError>,
) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_lines(|per_hart| execute(config, run_root, per_hart))?;
    request.finalize_execution_output(output)
}

impl<'a> ExecuteRequest<'a> {
    /// Per-hart asm-rendered input instructions, wrapped in fixed-width CX
    /// Trace V2 ROI markers. Core templates must place their start barrier and
    /// hart-skew compensation before these returned lines.
    pub fn per_hart_asm_lines(&self) -> Vec<(u32, Vec<String>)> {
        self.hart_inputs
            .iter()
            .map(|(hart_id, sequences)| {
                (*hart_id, render_sequences_as_asm_lines(*hart_id, sequences))
            })
            .collect()
    }

    pub fn with_per_hart_asm_lines<R>(&self, f: impl FnOnce(&[(u32, &[String])]) -> R) -> R {
        let per_hart_owned = self.per_hart_asm_lines();
        let per_hart_borrowed: Vec<(u32, &[String])> = per_hart_owned
            .iter()
            .map(|(hart_id, lines)| (*hart_id, lines.as_slice()))
            .collect();
        f(per_hart_borrowed.as_slice())
    }

    pub fn with_per_hart_asm_and_typed_sequences<R>(
        &self,
        f: impl FnOnce(&[(u32, &[String])], Option<PerHartTypedSequences<'_>>) -> R,
    ) -> R {
        let per_hart_owned = self.per_hart_asm_lines();
        let per_hart_borrowed: Vec<(u32, &[String])> = per_hart_owned
            .iter()
            .map(|(hart_id, lines)| (*hart_id, lines.as_slice()))
            .collect();
        f(per_hart_borrowed.as_slice(), Some(self.hart_inputs))
    }

    pub fn effective_hart_ids(&self) -> Vec<u32> {
        self.hart_inputs
            .iter()
            .map(|(hart_id, _)| *hart_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn effective_hart_count(&self) -> usize {
        self.effective_hart_ids().len()
    }

    pub fn hart_instruction_counts(&self) -> Vec<(u32, usize)> {
        let mut per_hart: BTreeMap<u32, usize> = BTreeMap::new();
        for &(hart_id, sequences) in self.hart_inputs {
            *per_hart.entry(hart_id).or_default() +=
                flattened_sequence_instruction_count(sequences);
        }
        per_hart.into_iter().collect()
    }

    pub fn validate_basic_plugin_request(
        &self,
        metadata: &CorePluginMetadata,
    ) -> Result<Vec<u32>, ImplExecutionError> {
        if self.hart_inputs.is_empty() {
            return Err(ImplExecutionError::Generic(
                "execute request must contain at least one hart input".to_string(),
            ));
        }

        let mut seen_harts = BTreeSet::new();
        for &(hart_id, _) in self.hart_inputs {
            if !seen_harts.insert(hart_id) {
                return Err(ImplExecutionError::Generic(format!(
                    "duplicate hart input for hart {}",
                    hart_id
                )));
            }
        }

        let effective_hart_ids = self.effective_hart_ids();
        if effective_hart_ids.is_empty() {
            return Err(ImplExecutionError::Generic(
                "execute request must resolve to at least one hart".to_string(),
            ));
        }
        let profile = metadata.isa_profiles.for_isa(self.isa_base);
        if effective_hart_ids.len() as u32 > profile.effective_max_hart_count() {
            return Err(ImplExecutionError::Generic(format!(
                "implementation {} supports at most {} harts, requested {}",
                metadata.core_id,
                profile.effective_max_hart_count(),
                effective_hart_ids.len()
            )));
        }

        profile
            .resolve_extensions(self.extension_override, self.float_mode_override)
            .map_err(ImplExecutionError::Generic)?;

        Ok(effective_hart_ids)
    }

    pub fn finalize_execution_output(
        &self,
        mut output: ExecutionOutput,
    ) -> Result<ExecutionOutput, ImplExecutionError> {
        let expected_hart_ids = self
            .hart_instruction_counts()
            .iter()
            .map(|(hart_id, _)| *hart_id)
            .collect::<BTreeSet<_>>();
        let actual_hart_ids = output.per_hart.keys().copied().collect::<BTreeSet<_>>();

        if actual_hart_ids != expected_hart_ids {
            return Err(ImplExecutionError::Generic(format!(
                "plugin returned mismatched per_hart outputs: expected {:?}, got {:?}",
                expected_hart_ids, actual_hart_ids
            )));
        }

        for hart_id in expected_hart_ids {
            output.perf.per_hart.entry(hart_id).or_default();
        }

        validate_dynamic_execution_identity(&output)?;
        validate_typed_execution_output(&mut output, self.hart_inputs)?;

        Ok(output)
    }

    pub fn resolved_extensions(
        &self,
        metadata: &CorePluginMetadata,
    ) -> Result<IsaExtensions, ImplExecutionError> {
        metadata
            .isa_profiles
            .for_isa(self.isa_base)
            .resolve_extensions(self.extension_override, self.float_mode_override)
            .map_err(ImplExecutionError::Generic)
    }

    pub fn apply_config_common_fields<C>(
        &self,
        metadata: &CorePluginMetadata,
        config: &mut C,
        mut set_extensions: impl FnMut(&mut C, IsaExtensions),
        mut set_coverage_mode: impl FnMut(&mut C, CoverageMode),
    ) -> Result<(), ImplExecutionError> {
        let extensions = self.resolved_extensions(metadata)?;
        set_extensions(config, extensions);
        set_coverage_mode(config, self.coverage_mode);
        Ok(())
    }
}

