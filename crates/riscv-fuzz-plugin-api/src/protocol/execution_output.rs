use std::collections::BTreeMap;

use crate::{
    AsmInstructionExecution, ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics,
    ISABase, InstructionTerminalKind, InstructionTiming, MemValue, MemoryReadFromByte,
    MemoryReadObservation, MemoryReadObservationSource, PerfMetrics, ProviderMemoryEventId,
    RegisterValue, TraceInstId,
};
use riscv_instruction::{
    AsmDecodeWithContext, IsaDecodeContext, RV32Instruction, RV32ZicsrInstructions,
    RV64Instruction, RV64ZicsrInstructions, RiscvInstruction,
};
use riscv_instruction_types::{ReadableCsr, WritableCsr};

use super::common::{
    decode_message, encode_message, isa_base_from_proto, isa_base_to_proto, pb, required,
};

pub(crate) fn encode_execution_output(output: &ExecutionOutput) -> Result<Vec<u8>, String> {
    let message = execution_output_to_proto(output)?;
    Ok(encode_message(&message))
}

pub(crate) fn decode_execution_output(bytes: &[u8]) -> Result<ExecutionOutput, String> {
    let message: pb::ExecutionOutput = decode_message(bytes, "execution output")?;
    execution_output_from_proto(message)
}

fn execution_output_to_proto(output: &ExecutionOutput) -> Result<pb::ExecutionOutput, String> {
    Ok(pb::ExecutionOutput {
        per_hart: output
            .per_hart
            .values()
            .map(hart_execution_output_to_proto)
            .collect::<Result<Vec<_>, _>>()?,
        core_id: output.core_id.clone(),
        isa_base: isa_base_to_proto(output.isa_base),
        perf: Some(perf_metrics_to_proto(&output.perf)?),
    })
}

pub(crate) fn isa_base_to_ctx(isa_base: ISABase) -> IsaDecodeContext {
    match isa_base {
        ISABase::Rv32 => IsaDecodeContext::RV32,
        ISABase::Rv64 => IsaDecodeContext::RV64,
    }
}

fn execution_output_from_proto(message: pb::ExecutionOutput) -> Result<ExecutionOutput, String> {
    let isa_base = isa_base_from_proto(message.isa_base, "execution output.isa_base")?;
    let ctx = isa_base_to_ctx(isa_base);
    Ok(ExecutionOutput {
        per_hart: per_hart_execution_output_from_proto(message.per_hart, ctx)?,
        core_id: message.core_id,
        isa_base,
        perf: perf_metrics_from_proto(required(message.perf, "execution output.perf")?)?,
    })
}

fn hart_execution_output_to_proto(
    output: &HartExecutionOutput,
) -> Result<pb::HartExecutionOutput, String> {
    Ok(pb::HartExecutionOutput {
        hart_id: output.hart_id,
        instructions: output
            .instructions
            .iter()
            .map(asm_instruction_execution_to_proto)
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn per_hart_execution_output_from_proto(
    entries: Vec<pb::HartExecutionOutput>,
    ctx: IsaDecodeContext,
) -> Result<BTreeMap<u32, HartExecutionOutput>, String> {
    let mut per_hart = BTreeMap::new();
    for entry in entries {
        let hart_id = entry.hart_id;
        let decoded = HartExecutionOutput {
            hart_id,
            instructions: entry
                .instructions
                .into_iter()
                .map(|i| asm_instruction_execution_from_proto(i, ctx))
                .collect::<Result<Vec<_>, _>>()?,
        };

        if per_hart.insert(hart_id, decoded).is_some() {
            return Err(format!(
                "duplicate execution output entry for hart {}",
                hart_id
            ));
        }
    }
    Ok(per_hart)
}

fn exception_cause_from_proto(message: pb::ExceptionCause) -> ExceptionCause {
    ExceptionCause {
        code: message.code,
        raw: message.raw,
        tval: message.tval,
    }
}

fn exception_cause_to_proto(cause: &ExceptionCause) -> pb::ExceptionCause {
    pb::ExceptionCause {
        code: cause.code,
        raw: cause.raw.clone(),
        tval: cause.tval,
    }
}

fn trace_inst_id_to_proto(id: TraceInstId) -> Result<pb::TraceInstId, String> {
    Ok(pb::TraceInstId {
        hart_id: id.hart_id,
        local_index: u64::try_from(id.local_index).map_err(|_| {
            format!(
                "execution output trace source local_index {} does not fit into u64",
                id.local_index
            )
        })?,
    })
}

fn trace_inst_id_from_proto(message: pb::TraceInstId) -> Result<TraceInstId, String> {
    Ok(TraceInstId {
        hart_id: message.hart_id,
        local_index: usize::try_from(message.local_index).map_err(|_| {
            format!(
                "execution output trace source local_index {} does not fit into usize",
                message.local_index
            )
        })?,
    })
}

fn provider_memory_event_id_to_proto(
    id: &ProviderMemoryEventId,
) -> Result<pb::ProviderMemoryEventId, String> {
    if id.provider.trim().is_empty() {
        return Err("memory observation event provider must not be empty".to_string());
    }
    Ok(pb::ProviderMemoryEventId {
        provider: id.provider.clone(),
        hart_id: id.hart_id,
        token: id.token,
    })
}

fn provider_memory_event_id_from_proto(
    message: pb::ProviderMemoryEventId,
) -> Result<ProviderMemoryEventId, String> {
    if message.provider.trim().is_empty() {
        return Err("memory observation event provider must not be empty".to_string());
    }
    Ok(ProviderMemoryEventId {
        provider: message.provider,
        hart_id: message.hart_id,
        token: message.token,
    })
}

fn memory_read_observation_to_proto(
    observation: &MemoryReadObservation,
) -> Result<pb::MemoryReadObservation, String> {
    validate_memory_read_observation(observation)?;
    Ok(pb::MemoryReadObservation {
        address: observation.address,
        width_bytes: u32::from(observation.width_bytes),
        value_lo: observation.value as u64,
        value_hi: (observation.value >> 64) as u64,
        event_id: Some(provider_memory_event_id_to_proto(&observation.event_id)?),
        source: Some(pb::MemoryReadObservationSource {
            provider: observation.source.provider.clone(),
            interface: observation.source.interface.clone(),
        }),
        read_from: observation
            .read_from
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|source| {
                Ok(pb::MemoryReadFromByte {
                    address: source.address,
                    store_event: Some(provider_memory_event_id_to_proto(&source.store_event)?),
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    })
}

fn memory_read_observation_from_proto(
    message: pb::MemoryReadObservation,
) -> Result<MemoryReadObservation, String> {
    let width_bytes = u8::try_from(message.width_bytes)
        .map_err(|_| "memory read observation width exceeds u8".to_string())?;
    let source_metadata = required(message.source, "memory read observation.source")?;
    if source_metadata.provider.trim().is_empty() || source_metadata.interface.trim().is_empty() {
        return Err("memory read observation source must name a provider and interface".to_string());
    }
    let event_id = provider_memory_event_id_from_proto(required(
        message.event_id,
        "memory read observation.event_id",
    )?)?;
    let read_from = (!message.read_from.is_empty())
        .then(|| {
            message
                .read_from
                .into_iter()
                .map(|source| {
                    Ok(MemoryReadFromByte {
                        address: source.address,
                        store_event: provider_memory_event_id_from_proto(required(
                            source.store_event,
                            "memory read observation.read_from.store_event",
                        )?)?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .transpose()?;
    let observation = MemoryReadObservation {
        address: message.address,
        width_bytes,
        value: u128::from(message.value_lo) | (u128::from(message.value_hi) << 64),
        event_id,
        source: MemoryReadObservationSource {
            provider: source_metadata.provider,
            interface: source_metadata.interface,
        },
        read_from,
    };
    validate_memory_read_observation(&observation)?;
    Ok(observation)
}

fn validate_memory_read_observation(
    observation: &MemoryReadObservation,
) -> Result<(), String> {
    if observation.width_bytes == 0 || observation.width_bytes > 16 {
        return Err("memory read observation width must be between 1 and 16 bytes".to_string());
    }
    if observation
        .address
        .checked_add(u64::from(observation.width_bytes))
        .is_none()
    {
        return Err("memory read observation address range overflows u64".to_string());
    }
    if observation.source.provider.trim().is_empty()
        || observation.source.interface.trim().is_empty()
    {
        return Err("memory read observation source must name a provider and interface".to_string());
    }
    if observation.event_id.provider != observation.source.provider
        || observation.read_from.as_ref().is_some_and(|sources| {
            sources.len() != usize::from(observation.width_bytes)
                || sources
                    .iter()
                    .any(|source| source.store_event.provider != observation.source.provider)
        })
    {
        return Err("memory read event and source provider identities do not match".to_string());
    }
    if let Some(sources) = &observation.read_from {
        let mut addresses = sources.iter().map(|source| source.address).collect::<Vec<_>>();
        addresses.sort_unstable();
        let expected = (0..u64::from(observation.width_bytes))
            .filter_map(|offset| observation.address.checked_add(offset))
            .collect::<Vec<_>>();
        if addresses != expected {
            return Err("memory read source identities do not cover each accessed byte exactly once".to_string());
        }
    }
    Ok(())
}

pub(crate) fn asm_instruction_execution_to_proto(
    instruction: &AsmInstructionExecution,
) -> Result<pb::AsmInstructionExecution, String> {
    Ok(pb::AsmInstructionExecution {
        pc: instruction.pc,
        machine_encoding: instruction
            .machine_encoding
            .map(|encoding| pb::InstructionEncoding {
                word: encoding.word,
                size_bytes: u32::from(encoding.size_bytes),
            }),
        instruction: instruction.instruction.to_string(),
        source_annotation: instruction.source_annotation.clone(),
        trace_inst_id: instruction
            .trace_inst_id
            .map(trace_inst_id_to_proto)
            .transpose()?,
        exceptions: instruction
            .exceptions
            .iter()
            .map(exception_cause_to_proto)
            .collect(),
        register_writes: instruction
            .register_writes
            .iter()
            .map(|register| pb::RegisterValue {
                name: register.name.clone(),
                value: register.value as u64,
                value_hi: (register.value >> 64) as u64,
                observed_bits: register
                    .observed_bits
                    .as_ref()
                    .map(|bits| pb::RegisterBits {
                        width_bits: bits.width_bits,
                        little_endian: bits.little_endian.clone(),
                    }),
            })
            .collect(),
        memory_writes: instruction
            .memory_writes
            .iter()
            .map(mem_value_to_proto)
            .collect::<Result<Vec<_>, _>>()?,
        memory_reads: instruction
            .memory_reads
            .as_ref()
            .map(|observations| {
                observations
                    .iter()
                    .map(memory_read_observation_to_proto)
                    .collect::<Result<Vec<_>, _>>()
                    .map(|entries| pb::MemoryReadObservations { entries })
            })
            .transpose()?,
        timing: Some(instruction_timing_to_proto(&instruction.timing)),
    })
}

pub(crate) fn asm_instruction_execution_from_proto(
    instruction: pb::AsmInstructionExecution,
    ctx: IsaDecodeContext,
) -> Result<AsmInstructionExecution, String> {
    Ok(AsmInstructionExecution {
        pc: instruction.pc,
        machine_encoding: instruction
            .machine_encoding
            .map(|encoding| {
                let encoding = crate::InstructionEncoding {
                    word: encoding.word,
                    size_bytes: u8::try_from(encoding.size_bytes)
                        .map_err(|_| "instruction length exceeds u8")?,
                };
                if !encoding.is_well_formed() {
                    return Err("invalid physical instruction encoding".to_string());
                }
                Ok(encoding)
            })
            .transpose()?,
        instruction: decode_protocol_instruction(&instruction.instruction, ctx)?,
        source_annotation: instruction.source_annotation,
        trace_inst_id: instruction
            .trace_inst_id
            .map(trace_inst_id_from_proto)
            .transpose()?,
        exceptions: instruction
            .exceptions
            .into_iter()
            .map(exception_cause_from_proto)
            .collect(),
        register_writes: instruction
            .register_writes
            .into_iter()
            .map(|register| RegisterValue {
                name: register.name,
                value: u128::from(register.value) | (u128::from(register.value_hi) << 64),
                observed_bits: register.observed_bits.map(|bits| crate::RegisterBits {
                    width_bits: bits.width_bits,
                    little_endian: bits.little_endian,
                }),
            })
            .collect(),
        memory_writes: instruction
            .memory_writes
            .into_iter()
            .map(mem_value_from_proto)
            .collect::<Result<Vec<_>, _>>()?,
        memory_reads: instruction
            .memory_reads
            .map(|observations| {
                observations
                    .entries
                    .into_iter()
                    .map(memory_read_observation_from_proto)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        timing: instruction_timing_from_proto(required(
            instruction.timing,
            "execution output.hart.instructions.timing",
        )?)?,
    })
}

fn decode_protocol_instruction(
    asm: &str,
    ctx: IsaDecodeContext,
) -> Result<RiscvInstruction, String> {
    match RiscvInstruction::decode_asm_with_context(asm, ctx) {
        Ok(instruction) => Ok(instruction),
        Err(original_error) => decode_numeric_custom_csr(asm, ctx)
            .ok_or_else(|| format!("execution output.instruction parse error: {original_error}")),
    }
}

fn decode_numeric_custom_csr(asm: &str, ctx: IsaDecodeContext) -> Option<RiscvInstruction> {
    let mut fields = asm.split(',').map(str::trim);
    let first = fields.next()?;
    let mut first_fields = first.split_whitespace();
    let mnemonic = first_fields.next()?;
    if !matches!(mnemonic, "csrrs" | "csrrw") {
        return None;
    }
    let rd = first_fields.next()?;
    let csr_text = fields.next()?;
    let rs1 = fields.next()?;
    if fields.next().is_some() {
        return None;
    }
    let address = csr_text
        .strip_prefix("0x")
        .or_else(|| csr_text.strip_prefix("0X"))
        .and_then(|value| u16::from_str_radix(value, 16).ok())
        .or_else(|| csr_text.parse::<u16>().ok())
        .filter(|address| *address <= 0x0fff)?;

    let mut instruction = RiscvInstruction::decode_asm_with_context(
        &format!("{mnemonic} {rd}, mstatus, {rs1}"),
        ctx,
    )
    .ok()?;
    match (mnemonic, &mut instruction) {
        (
            "csrrs",
            RiscvInstruction::RV32(RV32Instruction::Zicsr(RV32ZicsrInstructions::CSRRS(inner))),
        ) => inner.csr = ReadableCsr::Catalog(address),
        (
            "csrrs",
            RiscvInstruction::RV64(RV64Instruction::Zicsr(RV64ZicsrInstructions::CSRRS(inner))),
        ) => inner.csr = ReadableCsr::Catalog(address),
        (
            "csrrw",
            RiscvInstruction::RV32(RV32Instruction::Zicsr(RV32ZicsrInstructions::CSRRW(inner))),
        ) => inner.csr = WritableCsr::Catalog(address),
        (
            "csrrw",
            RiscvInstruction::RV64(RV64Instruction::Zicsr(RV64ZicsrInstructions::CSRRW(inner))),
        ) => inner.csr = WritableCsr::Catalog(address),
        _ => return None,
    }
    Some(instruction)
}

fn mem_value_to_proto(value: &MemValue) -> Result<pb::MemValue, String> {
    Ok(pb::MemValue {
        addr: value.addr,
        value: u32::from(value.value),
    })
}

fn mem_value_from_proto(message: pb::MemValue) -> Result<MemValue, String> {
    Ok(MemValue {
        addr: message.addr,
        value: u8::try_from(message.value).map_err(|_| {
            format!(
                "execution output.mem_value {} does not fit into u8",
                message.value
            )
        })?,
    })
}

fn instruction_timing_to_proto(timing: &InstructionTiming) -> pb::InstructionTiming {
    pb::InstructionTiming {
        clk_start: timing.clk_start,
        clk_end: timing.clk_end,
        clk_span: timing.clk_span,
        token: timing.token,
        term_seq: timing.term_seq,
        instret_seq: timing.instret_seq,
        commit_slot: timing.commit_slot,
        retired: timing.retired,
        terminal_kind: timing.terminal_kind.map(|kind| match kind {
            InstructionTerminalKind::ArchCommit => pb::InstructionTerminalKind::ArchCommit as i32,
            InstructionTerminalKind::PreciseTrap => pb::InstructionTerminalKind::PreciseTrap as i32,
        }),
    }
}

fn instruction_timing_from_proto(
    message: pb::InstructionTiming,
) -> Result<InstructionTiming, String> {
    let terminal_kind = message
        .terminal_kind
        .map(|raw| {
            pb::InstructionTerminalKind::try_from(raw)
                .map_err(|_| format!("unknown instruction terminal kind {raw}"))
                .and_then(|kind| match kind {
                    pb::InstructionTerminalKind::ArchCommit => {
                        Ok(InstructionTerminalKind::ArchCommit)
                    }
                    pb::InstructionTerminalKind::PreciseTrap => {
                        Ok(InstructionTerminalKind::PreciseTrap)
                    }
                    pb::InstructionTerminalKind::Unspecified => {
                        Err("unspecified instruction terminal kind".to_string())
                    }
                })
        })
        .transpose()?;
    Ok(InstructionTiming {
        clk_start: message.clk_start,
        clk_end: message.clk_end,
        clk_span: message.clk_span,
        token: message.token,
        term_seq: message.term_seq,
        instret_seq: message.instret_seq,
        commit_slot: message.commit_slot,
        retired: message.retired,
        terminal_kind,
    }
    .normalized())
}

pub(crate) fn perf_metrics_to_proto(perf: &PerfMetrics) -> Result<pb::PerfMetrics, String> {
    Ok(pb::PerfMetrics {
        global_cycles: perf.global_cycles,
        per_hart: perf
            .per_hart
            .iter()
            .map(|(hart_id, metrics)| pb::PerHartPerfMetrics {
                hart_id: *hart_id,
                metrics: Some(hart_perf_metrics_to_proto(metrics)),
            })
            .collect(),
        notes: perf.notes.clone(),
    })
}

pub(crate) fn perf_metrics_from_proto(message: pb::PerfMetrics) -> Result<PerfMetrics, String> {
    let mut per_hart = BTreeMap::new();
    for entry in message.per_hart {
        let metrics = hart_perf_metrics_from_proto(required(
            entry.metrics,
            "execution output.perf.per_hart.metrics",
        )?);
        if per_hart.insert(entry.hart_id, metrics).is_some() {
            return Err(format!(
                "duplicate perf metrics entry for hart {}",
                entry.hart_id
            ));
        }
    }

    Ok(PerfMetrics {
        global_cycles: message.global_cycles,
        per_hart,
        notes: message.notes,
    })
}

fn hart_perf_metrics_to_proto(metrics: &HartPerfMetrics) -> pb::HartPerfMetrics {
    pb::HartPerfMetrics {
        mcycle_start: metrics.mcycle_start,
        mcycle_end: metrics.mcycle_end,
        minstret_start: metrics.minstret_start,
        minstret_end: metrics.minstret_end,
        roi_start_cycle: metrics.roi_start_cycle,
        roi_end_cycle: metrics.roi_end_cycle,
        roi_cycles: metrics.roi_cycles,
        retired_in_roi: metrics.retired_in_roi,
        payload_terminal_count: metrics.payload_terminal_count,
        trap_count: metrics.trap_count,
    }
}

fn hart_perf_metrics_from_proto(message: pb::HartPerfMetrics) -> HartPerfMetrics {
    HartPerfMetrics {
        mcycle_start: message.mcycle_start,
        mcycle_end: message.mcycle_end,
        minstret_start: message.minstret_start,
        minstret_end: message.minstret_end,
        roi_start_cycle: message.roi_start_cycle,
        roi_end_cycle: message.roi_end_cycle,
        roi_cycles: message.roi_cycles,
        retired_in_roi: message.retired_in_roi,
        payload_terminal_count: message.payload_terminal_count,
        trap_count: message.trap_count,
    }
}
