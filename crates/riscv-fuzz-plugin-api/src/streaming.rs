//! Streaming execution API for real-time per-instruction result delivery.
//!
//! Each streamed row is the same flat asm execution record used in
//! `ExecutionOutput`. Testcase rows carry `AsmInstructionExecution::trace_inst_id`;
//! framework rows, including trap-handler instructions, carry `None`. A
//! `Completed` event asserts that every dynamic retired instruction and precise
//! trap event, plus every architectural register/CSR and memory-byte write, was
//! delivered; see the provider obligation on `AsmInstructionExecution`.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::{fs, io, path::Path};

use crate::error::ImplExecutionError;
use crate::execution::{AsmInstructionExecution, HartExecutionOutput, PerfMetrics};

fn merge_optional_field<T: Clone + Debug + Eq>(
    field: &str,
    existing: &mut Option<T>,
    incoming: &Option<T>,
) -> Result<bool, String> {
    match (&*existing, incoming) {
        (None, Some(value)) => {
            *existing = Some(value.clone());
            Ok(true)
        }
        (Some(left), Some(right)) if left != right => Err(format!(
            "streaming plugin changed immutable instruction timing field {field} from {left:?} to {right:?}"
        )),
        _ => Ok(false),
    }
}

/// A single event emitted by a streaming plugin execution.
#[derive(Debug)]
pub enum InstructionEvent {
    /// A dynamic architectural terminal row on one hart. `instruction.trace_inst_id`
    /// determines whether it maps to a testcase input instruction or framework
    /// code. Rows are required for every retirement and precise trap event.
    Instruction {
        hart_id: u32,
        instruction: AsmInstructionExecution,
    },
    /// Provider-side work observed while no new architectural row is ready.
    ///
    /// This is a liveness signal only. Collectors and differential comparison
    /// must not turn it into architectural state or execution completion.
    Progress {
        observed_bytes: Option<u64>,
        observed_records: Option<u64>,
    },
    /// Execution finished with a complete architectural trace. The caller must
    /// not expect further instruction rows for this implementation after
    /// receiving this variant; the provider asserts that no dynamic rows or
    /// architectural register/byte writes were omitted.
    Completed { perf: PerfMetrics },
    /// Execution failed with an error.
    Failed { error: ImplExecutionError },
}

/// Collects streaming events into a full `HartExecutionOutput` per hart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CollectorInstructionKey {
    /// A V2 dynamic token is unique within a hart, even when the static PC
    /// executes repeatedly.
    Token { hart_id: u32, token: u64 },
    /// Timed legacy providers have no token; a static PC plus start cycle
    /// identifies one dynamic execution while still allowing a later update.
    Legacy {
        hart_id: u32,
        pc: u64,
        clk_start: Option<u64>,
    },
}

pub struct StreamingCollector {
    pub per_hart: BTreeMap<u32, HartExecutionOutput>,
    pub perf: Option<PerfMetrics>,
    pub error: Option<ImplExecutionError>,
    instruction_index: HashMap<CollectorInstructionKey, usize>,
}

impl StreamingCollector {
    pub fn new() -> Self {
        Self {
            per_hart: BTreeMap::new(),
            perf: None,
            error: None,
            instruction_index: HashMap::new(),
        }
    }

    fn ensure_hart(&mut self, hart_id: u32) -> &mut HartExecutionOutput {
        self.per_hart
            .entry(hart_id)
            .or_insert_with(|| HartExecutionOutput::empty(hart_id))
    }

    fn merge_timing(
        existing: &mut crate::execution::InstructionTiming,
        incoming: &crate::execution::InstructionTiming,
    ) -> Result<bool, String> {
        if !incoming.is_recorded() {
            return Ok(false);
        }
        if !existing.is_recorded() {
            let replacement = incoming.clone().normalized();
            if !replacement.is_consistent() {
                return Err("streaming plugin supplied inconsistent instruction timing".to_string());
            }
            *existing = replacement;
            return Ok(true);
        }

        let mut merged = existing.clone();
        let mut changed = false;
        changed |= merge_optional_field("clk_start", &mut merged.clk_start, &incoming.clk_start)?;
        changed |= merge_optional_field("clk_end", &mut merged.clk_end, &incoming.clk_end)?;
        changed |= merge_optional_field("clk_span", &mut merged.clk_span, &incoming.clk_span)?;
        changed |= merge_optional_field("token", &mut merged.token, &incoming.token)?;
        changed |= merge_optional_field("term_seq", &mut merged.term_seq, &incoming.term_seq)?;
        changed |= merge_optional_field(
            "instret_seq",
            &mut merged.instret_seq,
            &incoming.instret_seq,
        )?;
        changed |= merge_optional_field(
            "commit_slot",
            &mut merged.commit_slot,
            &incoming.commit_slot,
        )?;
        changed |= merge_optional_field("retired", &mut merged.retired, &incoming.retired)?;
        changed |= merge_optional_field(
            "terminal_kind",
            &mut merged.terminal_kind,
            &incoming.terminal_kind,
        )?;
        merged = merged.normalized();
        if !merged.is_consistent() {
            return Err("streaming plugin supplied inconsistent instruction timing".to_string());
        }
        changed |= *existing != merged;
        *existing = merged;
        Ok(changed)
    }

    fn merge_asm_row(
        existing: &mut AsmInstructionExecution,
        incoming: &AsmInstructionExecution,
    ) -> Result<bool, String> {
        if existing.pc != incoming.pc {
            return Err(format!(
                "streaming plugin attempted to merge different pcs 0x{:x} and 0x{:x}",
                existing.pc, incoming.pc
            ));
        }
        if existing.instruction != incoming.instruction {
            return Err(format!(
                "streaming plugin changed an already collected row at pc 0x{:x}",
                incoming.pc
            ));
        }
        if existing.trace_inst_id != incoming.trace_inst_id {
            return Err(format!(
                "streaming plugin changed trace instruction id at pc 0x{:x} from {:?} to {:?}",
                incoming.pc, existing.trace_inst_id, incoming.trace_inst_id
            ));
        }

        let mut changed = false;
        if incoming
            .machine_encoding
            .is_some_and(|encoding| !encoding.is_well_formed())
        {
            return Err(format!(
                "streaming plugin supplied invalid dynamic instruction encoding at pc 0x{:x}",
                incoming.pc
            ));
        }
        changed |= merge_optional_field(
            "machine_encoding",
            &mut existing.machine_encoding,
            &incoming.machine_encoding,
        )?;
        match (&existing.source_annotation, &incoming.source_annotation) {
            (None, Some(annotation)) => {
                existing.source_annotation = Some(annotation.clone());
                changed = true;
            }
            (Some(left), Some(right)) if left != right => {
                return Err(format!(
                    "streaming plugin changed source annotation at pc 0x{:x}",
                    incoming.pc
                ));
            }
            _ => {}
        }

        for exception in &incoming.exceptions {
            if !existing.exceptions.contains(exception) {
                existing.exceptions.push(exception.clone());
                changed = true;
            }
        }

        for write in &incoming.register_writes {
            if let Some(current) = existing
                .register_writes
                .iter_mut()
                .find(|current| current.name == write.name)
            {
                if current != write {
                    *current = write.clone();
                    changed = true;
                }
            } else {
                existing.register_writes.push(write.clone());
                changed = true;
            }
        }
        existing
            .register_writes
            .sort_by(|left, right| left.name.cmp(&right.name));

        for write in &incoming.memory_writes {
            if let Some(current) = existing
                .memory_writes
                .iter_mut()
                .find(|current| current.addr == write.addr)
            {
                if current != write {
                    *current = write.clone();
                    changed = true;
                }
            } else {
                existing.memory_writes.push(write.clone());
                changed = true;
            }
        }
        existing.memory_writes.sort_by_key(|write| write.addr);

        if let Some(incoming_reads) = &incoming.memory_reads {
            if let Some(existing_reads) = existing.memory_reads.as_mut() {
                for read in incoming_reads {
                    if let Some(current) = existing_reads.iter_mut().find(|current| {
                        current.event_id == read.event_id
                            && current.address == read.address
                            && current.width_bytes == read.width_bytes
                    }) {
                        if current != read {
                            return Err(format!(
                                "streaming plugin changed a direct memory-read observation at pc 0x{:x}",
                                incoming.pc
                            ));
                        }
                    } else {
                        existing_reads.push(read.clone());
                        changed = true;
                    }
                }
                existing_reads.sort_by(|left, right| {
                    (
                        left.event_id.provider.as_str(),
                        left.event_id.hart_id,
                        left.event_id.token,
                        left.address,
                        left.width_bytes,
                    )
                        .cmp(&(
                            right.event_id.provider.as_str(),
                            right.event_id.hart_id,
                            right.event_id.token,
                            right.address,
                            right.width_bytes,
                        ))
                });
            } else {
                existing.memory_reads = Some(incoming_reads.clone());
                changed = true;
            }
        }

        changed |= Self::merge_timing(&mut existing.timing, &incoming.timing)?;
        Ok(changed)
    }

    fn merge_instruction(
        &mut self,
        hart_id: u32,
        instruction: AsmInstructionExecution,
    ) -> Result<bool, String> {
        // An untimed legacy PC is not a dynamic identity. Preserve each row
        // occurrence so complete-trace validation can reject repeated PCs
        // instead of silently merging loop iterations and losing writes.
        if instruction.timing.token.is_none() && instruction.timing.clk_start.is_none() {
            self.ensure_hart(hart_id).instructions.push(instruction);
            return Ok(true);
        }

        let key = match instruction.timing.token {
            Some(token) => CollectorInstructionKey::Token { hart_id, token },
            None => CollectorInstructionKey::Legacy {
                hart_id,
                pc: instruction.pc,
                clk_start: instruction.timing.clk_start,
            },
        };
        let indexed_position = self.instruction_index.get(&key).copied();
        let fallback_result;
        {
            let hart_output = self.ensure_hart(hart_id);
            if let Some(position) = indexed_position
                && let Some(existing) = hart_output.instructions.get_mut(position)
            {
                return Self::merge_asm_row(existing, &instruction);
            }

            // The public `per_hart` map is intentionally exposed for final
            // context construction and a few integration tests.  If a caller
            // populated it directly, the private index is not aware of those
            // rows; repair that one lookup lazily instead of rebuilding the
            // whole index for every event.
            if let Some((position, existing)) = hart_output
                .instructions
                .iter_mut()
                .enumerate()
                .find(|(_, row)| match instruction.timing.token {
                    Some(token) => row.timing.token == Some(token),
                    None => {
                        row.timing.token.is_none()
                            && row.pc == instruction.pc
                            && row.timing.clk_start == instruction.timing.clk_start
                    }
                })
            {
                fallback_result = Some((position, Self::merge_asm_row(existing, &instruction)));
            } else {
                fallback_result = None;
            }
        }
        if let Some((position, result)) = fallback_result {
            if result.is_ok() {
                self.instruction_index.insert(key, position);
            }
            return result;
        }

        // Live snapshots may emit caller-traceable rows before the final
        // snapshot supplies earlier framework rows.  A V2 token identifies a
        // dynamic instruction, while term_seq defines its architectural order
        // on this hart, so insert a newly observed V2 row before the first
        // later terminal.  Existing-token updates have already taken the
        // merge path above and therefore never create or reposition a row.
        //
        // Keep the append-only legacy behavior unchanged: neither a static PC
        // nor a provider-specific start cycle is an architectural ordering
        // key, and sorting by either would conflate or reorder executions.
        let inserted_position;
        let needs_index_rebuild;
        {
            let hart_output = self.ensure_hart(hart_id);
            if instruction.timing.token.is_some()
                && let Some(incoming_term_seq) = instruction.timing.term_seq
            {
                let append_in_order = hart_output
                    .instructions
                    .last()
                    .and_then(|row| row.timing.term_seq)
                    .is_none_or(|term_seq| term_seq <= incoming_term_seq);
                if append_in_order {
                    // Normal streaming traffic arrives in terminal order.  Keep
                    // that common path O(1), including for very large traces.
                    hart_output.instructions.push(instruction);
                    inserted_position = hart_output.instructions.len() - 1;
                    needs_index_rebuild = false;
                } else {
                    let insert_at = hart_output
                        .instructions
                        .iter()
                        .position(|row| {
                            row.timing
                                .term_seq
                                .is_some_and(|term_seq| term_seq > incoming_term_seq)
                        })
                        .unwrap_or(hart_output.instructions.len());
                    hart_output.instructions.insert(insert_at, instruction);
                    inserted_position = insert_at;
                    needs_index_rebuild = true;
                }
            } else {
                hart_output.instructions.push(instruction);
                inserted_position = hart_output.instructions.len() - 1;
                needs_index_rebuild = false;
            }
        }

        if needs_index_rebuild {
            self.instruction_index
                .retain(|existing_key, _| match existing_key {
                    CollectorInstructionKey::Token {
                        hart_id: key_hart, ..
                    }
                    | CollectorInstructionKey::Legacy {
                        hart_id: key_hart, ..
                    } => *key_hart != hart_id,
                });
            if let Some(hart_output) = self.per_hart.get(&hart_id) {
                for (position, row) in hart_output.instructions.iter().enumerate() {
                    let row_key = match row.timing.token {
                        Some(token) => CollectorInstructionKey::Token { hart_id, token },
                        None => CollectorInstructionKey::Legacy {
                            hart_id,
                            pc: row.pc,
                            clk_start: row.timing.clk_start,
                        },
                    };
                    self.instruction_index.insert(row_key, position);
                }
            }
        } else {
            self.instruction_index.insert(key, inserted_position);
        }
        Ok(true)
    }

    /// Feed a single event into the collector. Returns false if execution ended
    /// (either `Completed` or `Failed`), true if more events are expected.
    pub fn push(&mut self, event: InstructionEvent) -> bool {
        match event {
            InstructionEvent::Instruction {
                hart_id,
                instruction,
            } => {
                if let Err(message) = self.merge_instruction(hart_id, instruction) {
                    self.error = Some(ImplExecutionError::Generic(message));
                    return false;
                }
                true
            }
            InstructionEvent::Progress { .. } => true,
            InstructionEvent::Completed { perf } => {
                self.perf = Some(perf);
                false
            }
            InstructionEvent::Failed { error } => {
                self.error = Some(error);
                false
            }
        }
    }

    /// Consume the collector, returning a final per-hart map if no error
    /// occurred.
    pub fn finish(
        self,
    ) -> Result<(BTreeMap<u32, HartExecutionOutput>, PerfMetrics), ImplExecutionError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        Ok((self.per_hart, self.perf.unwrap_or_default()))
    }
}

impl Default for StreamingCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EmissionKey {
    hart_id: u32,
    pc: u64,
    token: Option<u64>,
    // Legacy providers do not expose a dynamic token.  Their per-hart start
    // cycle distinguishes repeated executions of the same static PC.
    legacy_clk_start: Option<u64>,
    /// Untimed legacy rows are emitted only from a terminal full snapshot.
    /// This per-PC occurrence index preserves repeated rows in that snapshot
    /// without pretending it is a runtime token.
    legacy_untimed_occurrence: Option<usize>,
}

/// Emits newly stable rows and later row completions from repeated
/// `HartExecutionOutput` snapshots.
pub struct StreamingOutputDelta {
    emitted: BTreeMap<EmissionKey, AsmInstructionExecution>,
}

impl StreamingOutputDelta {
    pub fn new() -> Self {
        Self {
            emitted: BTreeMap::new(),
        }
    }

    pub fn emit_per_hart_delta(
        &mut self,
        per_hart: &BTreeMap<u32, HartExecutionOutput>,
        final_snapshot: bool,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> bool {
        // A snapshot can contain a long prefix for hart 0 followed by a short
        // prefix for hart 1. Emitting one whole hart at a time lets the first
        // prefix fill the runner's bounded provider queue and can delay
        // delivery of the other hart's already-observed progress. First build
        // each hart's next delta row, then deliver at most one event per hart
        // per pass.
        // This makes host-side event delivery fair while preserving each
        // hart's local instruction order. It does not claim that the provider
        // CPU scheduler itself is fair; that requires provider-side evidence.
        let harts = per_hart
            .iter()
            .map(|(hart_id, hart_output)| (*hart_id, hart_output))
            .collect::<Vec<_>>();
        let mut next_instruction = vec![0usize; harts.len()];

        loop {
            let mut emitted_any = false;
            for ((hart_id, hart_output), next_index) in
                harts.iter().zip(next_instruction.iter_mut())
            {
                if let Some(event) = self.next_hart_delta_event(
                    *hart_id,
                    hart_output,
                    next_index,
                    final_snapshot,
                )
                {
                    emitted_any = true;
                    if !emit(event) {
                        return false;
                    }
                }
            }
            if !emitted_any {
                return true;
            }
        }
    }

    fn next_hart_delta_event(
        &mut self,
        hart_id: u32,
        hart_output: &HartExecutionOutput,
        next_index: &mut usize,
        final_snapshot: bool,
    ) -> Option<InstructionEvent> {
        while *next_index < hart_output.instructions.len() {
            let row_index = *next_index;
            let instruction = &hart_output.instructions[row_index];
            *next_index += 1;
            let untimed_legacy = instruction.timing.token.is_none()
                && instruction.timing.clk_start.is_none();
            if untimed_legacy && !final_snapshot {
                // No stable dynamic identity exists with which to merge an
                // early row against a later snapshot. Defer these rows until
                // the complete snapshot and keep every repeated-PC row then.
                continue;
            }
            let legacy_untimed_occurrence = untimed_legacy.then(|| {
                hart_output.instructions[..row_index]
                    .iter()
                    .filter(|previous| {
                        previous.pc == instruction.pc
                            && previous.timing.token.is_none()
                            && previous.timing.clk_start.is_none()
                    })
                    .count()
            });
            let key = EmissionKey {
                hart_id,
                pc: instruction.pc,
                token: instruction.timing.token,
                legacy_clk_start: instruction
                    .timing
                    .token
                    .is_none()
                    .then_some(instruction.timing.clk_start)
                    .flatten(),
                legacy_untimed_occurrence,
            };
            if let Some(existing) = self.emitted.get_mut(&key) {
                let mut merged = existing.clone();
                let changed = match StreamingCollector::merge_asm_row(&mut merged, instruction) {
                    Ok(changed) => changed,
                    Err(message) => {
                        *next_index = hart_output.instructions.len();
                        return Some(InstructionEvent::Failed {
                            error: ImplExecutionError::Generic(message),
                        });
                    }
                };
                if !changed {
                    continue;
                }
                *existing = merged.clone();
                return Some(InstructionEvent::Instruction {
                    hart_id,
                    instruction: merged,
                });
            }
            let event = InstructionEvent::Instruction {
                hart_id,
                instruction: instruction.clone(),
            };
            self.emitted.insert(key, instruction.clone());
            return Some(event);
        }

        None
    }
}

impl Default for StreamingOutputDelta {
    fn default() -> Self {
        Self::new()
    }
}

fn instruction_ready_by_timing(
    instruction: &AsmInstructionExecution,
    stable_before_cycle: Option<u64>,
    include_untimed: bool,
) -> bool {
    let Some(limit) = stable_before_cycle else {
        return include_untimed;
    };
    // A streamed row is only stable once its retirement window has closed.
    // Using `clk_start` first can emit a row before later trace parsing fills in
    // its final writes or end cycle, which then looks like a forbidden update.
    if let Some(cycle) = instruction.timing.clk_end {
        cycle < limit
    } else if instruction.timing.clk_start.is_some() {
        false
    } else {
        include_untimed
    }
}

/// Return a snapshot prefix whose rows are ready to emit according to timing.
pub fn filter_hart_output_by_timing(
    hart: &HartExecutionOutput,
    stable_before_cycle: Option<u64>,
    include_untimed: bool,
) -> HartExecutionOutput {
    HartExecutionOutput {
        hart_id: hart.hart_id,
        instructions: hart
            .instructions
            .iter()
            .filter(|instruction| {
                instruction_ready_by_timing(instruction, stable_before_cycle, include_untimed)
            })
            .cloned()
            .collect(),
    }
}

pub fn filter_per_hart_output_by_timing(
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    stable_before_cycle: Option<u64>,
    include_untimed: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    per_hart
        .iter()
        .map(|(hart_id, hart)| {
            (
                *hart_id,
                filter_hart_output_by_timing(hart, stable_before_cycle, include_untimed),
            )
        })
        .collect()
}

pub fn complete_line_prefix_len(bytes: &[u8], include_trailing_partial: bool) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let complete_len = if include_trailing_partial {
        bytes.len()
    } else {
        bytes
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map(|index| index + 1)
            .unwrap_or(0)
    };
    (complete_len > 0).then_some(complete_len)
}

pub fn read_complete_utf8_prefix(
    path: &Path,
    include_trailing_partial: bool,
) -> io::Result<Option<(String, usize)>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(complete_len) = complete_line_prefix_len(&bytes, include_trailing_partial) else {
        return Ok(None);
    };
    Ok(Some((
        String::from_utf8_lossy(&bytes[..complete_len]).into_owned(),
        complete_len,
    )))
}

