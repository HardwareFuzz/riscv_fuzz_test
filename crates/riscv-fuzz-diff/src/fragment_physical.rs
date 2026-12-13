//! The linked, per-hart instruction image is evidence independent of a DUT
//! trace. Source pseudo identities remain intact; their physical expansions
//! come from the existing ELF disassembly and Tracer source mapping.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use riscv_fuzz_plugin_api::{ISABase, InstructionEncoding, PreparedExecution};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use riscv_fuzz_toolchain::build_elf::sync_data_section_range;
use riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction;
use riscv_fuzz_toolchain::{Tracer, symbol_address_from_disassembly};
use riscv_instruction::march_util::InstructionMetadataLookup;
use riscv_instruction::fragments::{
    FragmentProgramRequest, FragmentRandomization, FragmentRngScheme, FragmentSpec,
};
use riscv_instruction::{
    AsmDecodeWithContext, IsaDecodeContext, MemoryAccessInstruction, RiscvInstruction,
    RuntimeOperandAccess,
};
use riscv_instruction_types::fragments::FRAGMENT_DATA_SYMBOL;
use riscv_instruction_types::{
    FragmentInstructionRole, FragmentKind, FragmentInstanceRecord, InstructionSequence,
    PseudoInstruction, RegisterBank, RuntimeOperandUsage, XLen,
};
use serde::Serialize;

use crate::types::DiffAnalysisError;

fn fault(message: impl Into<String>) -> DiffAnalysisError {
    DiffAnalysisError::ComparisonEvidence {
        details: format!(
            "FRAGMENT_POLL_PROTOCOL_FAULT: physical manifest: {}",
            message.into()
        ),
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalInstruction {
    pub pc: u64,
    pub encoding: u32,
    pub length_bytes: u8,
    pub instruction: RiscvInstruction,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalSite {
    pub source: RiscvInstruction,
    pub role: Option<FragmentInstructionRole>,
    pub instance_id: Option<u64>,
    pub instructions: Vec<PhysicalInstruction>,
    pub branch_target: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalWindow {
    pub instance_id: u64,
    pub hart_id: u32,
    pub kind: String,
    pub source_start: usize,
    pub source_end: usize,
    pub pc_start: u64,
    pub pc_end: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalCodeVersion {
    pub instance_id: u64,
    pub version: u32,
    pub execution_hart: u32,
    pub artifact_symbol: String,
    pub slot_pc: u64,
    /// The expected installed identity, established by the independently
    /// assembled artifact. These PCs are never entered into the static source
    /// map; runtime consumption still requires actual retirement bytes.
    pub instructions: Vec<PhysicalInstruction>,
    pub restores_baseline: bool,
}

/// Final-ELF raw control-flow evidence for one V23 local-call capsule. The
/// callee and caller-continuation labels are logical local labels reconstructed
/// from the sealed source ordinals because the V23 typed manifest uses fixed
/// numeric JAL displacements rather than assembler label operands.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalV23LocalCallEdge {
    pub instance_id: u64,
    pub hart_id: u32,
    pub scene_span_id: String,
    pub span_start_source_ordinal: usize,
    pub span_end_source_ordinal: usize,
    pub link_temp_initialization_source_ordinal: usize,
    pub skip_source_ordinal: usize,
    pub skip_target_source_ordinal: usize,
    pub callee_source_ordinal: usize,
    pub return_source_ordinal: usize,
    pub call_source_ordinal: usize,
    pub caller_continuation_source_ordinal: usize,
    pub callee_local_label: String,
    pub caller_continuation_local_label: String,
    pub skip_pc: u64,
    pub skip_target_pc: u64,
    pub link_temp_initialization_pc: u64,
    pub call_pc: u64,
    pub call_target_pc: u64,
    /// Exact architectural PC+4 value written by the raw JAL link field.
    pub jal_link_value_pc: u64,
    pub callee_pc: u64,
    pub return_pc: u64,
    pub return_target_pc: u64,
    pub caller_continuation_pc: u64,
    pub cleanup_pc: u64,
    /// First linked instruction after the six-site sealed capsule.
    pub capsule_end_pc: u64,
    pub link_register: u8,
    pub skip_encoding: u32,
    pub link_temp_initialization_encoding: u32,
    pub call_encoding: u32,
    pub return_encoding: u32,
    pub cleanup_encoding: u32,
    pub return_rd: u8,
    pub return_rs1: u8,
    pub return_immediate: i64,
    pub indirect_target_cardinality: usize,
}

/// Final-ELF reconstruction of the V31 AUIPC/ADDI/JALR local-call relation.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalV31LocalIndirectCallCfg {
    pub instance_id: u64,
    pub hart_id: u32,
    pub scene_span_id: String,
    pub span_start_source_ordinal: usize,
    pub span_end_source_ordinal: usize,
    pub auipc_source_ordinal: usize,
    pub addi_source_ordinal: usize,
    pub call_source_ordinal: usize,
    pub callee_source_ordinal: usize,
    pub return_source_ordinal: usize,
    pub caller_consumer_source_ordinal: usize,
    pub target_register: u8,
    pub link_register: u8,
    pub auipc_pc: u64,
    pub auipc_target_base_pc: u64,
    pub addi_target_pc: u64,
    pub call_target_pc: u64,
    pub callee_pc: u64,
    pub call_link_pc: u64,
    pub return_target_pc: u64,
    pub caller_consumer_pc: u64,
    pub target_cardinality: usize,
    pub auipc_encoding: u32,
    pub addi_encoding: u32,
    pub call_encoding: u32,
    pub return_encoding: u32,
}

/// Final-ELF binding for the framework trap-handler path required by S19.
/// The contiguous entry-to-mret image binds every executed handler PC and
/// encoding; the three named CSR writers support exact raw-event checks.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalS19TrapHandlerBaseline {
    pub instance_id: u64,
    pub hart_id: u32,
    pub entry_pc: u64,
    pub instructions: Vec<PhysicalInstruction>,
    pub mepc_entry_read: PhysicalInstruction,
    pub mcause_entry_read: PhysicalInstruction,
    pub mtval_entry_read: PhysicalInstruction,
    pub mepc_resume_write: PhysicalInstruction,
    pub mcause_zero_write: PhysicalInstruction,
    pub mtval_zero_write: PhysicalInstruction,
    pub mret: PhysicalInstruction,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PhysicalImageIdentity {
    pub path: &'static str,
    pub size_bytes: usize,
    pub fingerprint_algorithm: &'static str,
    pub fingerprint: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ProviderPhysicalManifest {
    pub schema_version: u32,
    pub isa_base: ISABase,
    /// Identity of the exact final ELF bytes whose disassembly and fragment
    /// source sites were independently checked below. This is a stable
    /// reproduction checksum, not a cryptographic authenticity claim.
    pub final_elf: PhysicalImageIdentity,
    /// Independent final-ELF/source-manifest verification. The pass runner
    /// persists this beside the physical trace map so production differential
    /// runs receive the same post-link checks as `exec generate`.
    pub elf_verification: riscv_fuzz_toolchain::FragmentElfVerificationReport,
    pub data_base: u64,
    pub data_end: u64,
    /// Provider-relative address roles bound to the sealed request and the
    /// caller's existing record-only interval, distinct from protocol TEMP.
    pub address_registers: Vec<u8>,
    pub harts: BTreeMap<u32, BTreeMap<usize, PhysicalSite>>,
    pub protected_windows: Vec<PhysicalWindow>,
    /// Dormant executable artifacts assembled from the typed code-version
    /// source. Their linked bytes certify the independently supplied patch
    /// image, without using the DUT's installed image as a reference.
    pub code_artifacts: BTreeMap<String, Vec<PhysicalInstruction>>,
    pub code_versions: Vec<PhysicalCodeVersion>,
    /// V23 call/return edges reconstructed from the persisted Scene span and
    /// sealed source ordinals, then rechecked from final ELF raw bytes/PCs.
    pub v23_local_call_edges: Vec<PhysicalV23LocalCallEdge>,
    /// V31 AUIPC/ADDI/JALR target bindings reconstructed from typed Scene CFG
    /// and independently rechecked against final ELF encodings and PCs.
    pub v31_local_indirect_call_cfgs: Vec<PhysicalV31LocalIndirectCallCfg>,
    /// S19 handler paths reconstructed from the exact final ELF.
    pub s19_trap_handler_baselines: Vec<PhysicalS19TrapHandlerBaseline>,
}

/// Compare each provider's pre-execution physical-map commitment against an
/// independently reconstructed map from its committed final ELF.
pub(crate) fn validate_prepared_physical_manifests(
    impl_order: &[String],
    prepared: &BTreeMap<String, PreparedExecution>,
    physical: &BTreeMap<String, ProviderPhysicalManifest>,
) -> Result<(), DiffAnalysisError> {
    if prepared.len() != impl_order.len() || physical.len() != impl_order.len() {
        return Err(fault("prepared image or physical manifest provider set is incomplete"));
    }
    for provider in impl_order {
        let commitment = prepared
            .get(provider)
            .ok_or_else(|| fault(format!("{provider}: prepare commitment is missing")))?;
        let manifest = physical
            .get(provider)
            .ok_or_else(|| fault(format!("{provider}: independent physical manifest is missing")))?;
        if commitment.core_id != *provider
            || commitment.image_path != Path::new("program.elf")
            || commitment.image_size_bytes != manifest.final_elf.size_bytes
            || commitment.image_fingerprint != manifest.final_elf.fingerprint
            || commitment.image_fingerprint_algorithm != manifest.final_elf.fingerprint_algorithm
        {
            return Err(fault(format!(
                "{provider}: provider image commitment differs from the final ELF inspected by the host"
            )));
        }
        if commitment.hart_manifests.len() != manifest.harts.len() {
            return Err(fault(format!(
                "{provider}: prepared physical maps do not cover every testcase hart"
            )));
        }
        for (hart_id, expected_sites) in &manifest.harts {
            let submitted_sites = commitment.hart_manifests.get(hart_id).ok_or_else(|| {
                fault(format!("{provider}: prepared physical map lacks hart {hart_id}"))
            })?;
            if submitted_sites.len() != expected_sites.len() {
                return Err(fault(format!(
                    "{provider} hart {hart_id}: prepared map has {} source sites, host reconstructed {}",
                    submitted_sites.len(),
                    expected_sites.len()
                )));
            }
            for (submitted, (ordinal, expected)) in submitted_sites.iter().zip(expected_sites) {
                if submitted.source_ordinal != *ordinal
                    || submitted.source_instruction != expected.source.to_string()
                    || submitted.physical_instructions.len() != expected.instructions.len()
                {
                    return Err(fault(format!(
                        "{provider} hart {hart_id} source ordinal {ordinal}: provider and host physical-map shape differs"
                    )));
                }
                for (submitted_instruction, expected_instruction) in submitted
                    .physical_instructions
                    .iter()
                    .zip(&expected.instructions)
                {
                    if submitted_instruction.pc != expected_instruction.pc
                        || submitted_instruction.encoding != expected_instruction.encoding
                        || submitted_instruction.length_bytes != expected_instruction.length_bytes
                        || submitted_instruction.instruction
                            != expected_instruction.instruction.to_string()
                    {
                        return Err(fault(format!(
                            "{provider} hart {hart_id} source ordinal {ordinal}: provider committed bytes differ from independent ELF decoding"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct StrictFragmentImageHartBinding {
    provider: String,
    hart_id: u32,
    image_artifact: String,
    image_size_bytes: usize,
    image_fingerprint_algorithm: String,
    image_fingerprint: String,
    hart_manifest_fingerprint_algorithm: &'static str,
    hart_manifest_fingerprint: String,
}

#[derive(Serialize)]
struct StrictFragmentImageBindingArtifact {
    schema_version: u32,
    report_type: &'static str,
    status: &'static str,
    binding_basis: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: String,
    providers: Vec<String>,
    hart_ids: Vec<u32>,
    canonical_provider: Option<String>,
    canonical_image_size_bytes: Option<usize>,
    canonical_image_fingerprint_algorithm: Option<String>,
    canonical_image_fingerprint: Option<String>,
    archived_canonical_image_artifact: Option<&'static str>,
    provider_hart_bindings: Vec<StrictFragmentImageHartBinding>,
    failure_reason: Option<String>,
}

fn stable_elf_fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// Bind the exact testcase to each provider's independently verified final ELF
/// and per-hart physical map. This runs after all provider workers have
/// completed but before the runner's completed-output differential comparison.
/// Providers can have different boot wrappers, load addresses, and relocated
/// physical PCs, so the linked ELF files and physical maps are not required to
/// be byte-identical. The per-provider verifier certifies each image against
/// the same testcase and logical fragment IDs; this artifact records those
/// provider-local identities together with the shared testcase fingerprint.
pub(crate) fn certify_strict_fragment_image_binding(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_dir: &Path,
    manifests: &BTreeMap<String, ProviderPhysicalManifest>,
) -> Result<(), DiffAnalysisError> {
    let testcase_bytes = serde_json::to_vec(testcase)
        .map_err(|error| fault(format!("cannot fingerprint strict testcase: {error}")))?;
    let expected_harts = testcase
        .harts
        .iter()
        .map(|hart| hart.hart_id)
        .collect::<BTreeSet<_>>();
    let mut artifact = StrictFragmentImageBindingArtifact {
        schema_version: 1,
        report_type: "strict_fragment_final_image_binding",
        status: "unknown",
        binding_basis: "shared testcase fingerprint with independently certified provider-local final ELF identities and per-hart physical maps",
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        testcase_fingerprint: format!("fnv1a64:{}", stable_elf_fingerprint(&testcase_bytes)),
        providers: impl_order.to_vec(),
        hart_ids: expected_harts.iter().copied().collect(),
        canonical_provider: None,
        canonical_image_size_bytes: None,
        canonical_image_fingerprint_algorithm: None,
        canonical_image_fingerprint: None,
        archived_canonical_image_artifact: None,
        provider_hart_bindings: Vec::new(),
        failure_reason: None,
    };

    let validation = (|| -> Result<(), (&'static str, String)> {
        if impl_order.len() < 2 {
            return Err((
                "unknown",
                "strict fragment image binding requires at least two selected providers".into(),
            ));
        }
        if manifests.len() != impl_order.len() {
            return Err((
                "unknown",
                format!(
                    "physical manifests cover {} of {} providers",
                    manifests.len(),
                    impl_order.len()
                ),
            ));
        }
        for provider in impl_order {
            let manifest = manifests.get(provider).ok_or_else(|| {
                (
                    "unknown",
                    format!("provider `{provider}` has no certified physical manifest"),
                )
            })?;
            if manifest.final_elf.path != "program.elf"
                || manifest.final_elf.fingerprint_algorithm != "fnv1a64_over_exact_file_bytes"
            {
                return Err((
                    "unknown",
                    format!("provider `{provider}` has an unsupported final ELF identity"),
                ));
            }
            let image_path = pass_dir.join(provider).join(manifest.final_elf.path);
            let image_bytes = fs::read(&image_path).map_err(|error| {
                (
                    "unknown",
                    format!(
                        "provider `{provider}` final ELF is unreadable at {}: {error}",
                        image_path.display()
                    ),
                )
            })?;
            let image_fingerprint = stable_elf_fingerprint(&image_bytes);
            if image_bytes.len() != manifest.final_elf.size_bytes
                || image_fingerprint != manifest.final_elf.fingerprint
            {
                return Err((
                    "unknown",
                    format!(
                        "provider `{provider}` final ELF bytes do not match its certified size/fingerprint"
                    ),
                ));
            }
            let provider_harts = manifest.harts.keys().copied().collect::<BTreeSet<_>>();
            if provider_harts != expected_harts {
                return Err((
                    "unknown",
                    format!(
                        "provider `{provider}` final physical map does not cover the testcase hart set"
                    ),
                ));
            }

            for hart_id in &expected_harts {
                let hart_manifest = manifest.harts.get(hart_id).ok_or_else(|| {
                    (
                        "unknown",
                        format!("provider `{provider}` has no physical map for hart {hart_id}"),
                    )
                })?;
                let hart_manifest_bytes = serde_json::to_vec(hart_manifest).map_err(|error| {
                    (
                        "unknown",
                        format!(
                            "provider `{provider}` hart {hart_id} physical map cannot be fingerprinted: {error}"
                        ),
                    )
                })?;
                artifact
                    .provider_hart_bindings
                    .push(StrictFragmentImageHartBinding {
                        provider: provider.clone(),
                        hart_id: *hart_id,
                        image_artifact: format!("{provider}/{}", manifest.final_elf.path),
                        image_size_bytes: manifest.final_elf.size_bytes,
                        image_fingerprint_algorithm: manifest
                            .final_elf
                            .fingerprint_algorithm
                            .to_string(),
                        image_fingerprint: image_fingerprint.clone(),
                        hart_manifest_fingerprint_algorithm: "fnv1a64_over_exact_serialized_hart_physical_manifest",
                        hart_manifest_fingerprint: format!(
                            "fnv1a64:{}",
                            stable_elf_fingerprint(&hart_manifest_bytes)
                        ),
                    });
            }
        }
        Ok(())
    })();

    let error = match validation {
        Ok(()) => {
            artifact.status = "verified";
            None
        }
        Err((status, reason)) => {
            artifact.status = status;
            artifact.failure_reason = Some(reason.clone());
            Some(reason)
        }
    };
    let artifact_path = pass_dir.join("strict_fragment_image_binding.json");
    let encoded = serde_json::to_vec_pretty(&artifact)
        .map_err(|serialization| fault(format!("cannot serialize image binding: {serialization}")))?;
    fs::write(&artifact_path, encoded).map_err(|io| {
        fault(format!(
            "cannot persist strict image binding at {}: {io}",
            artifact_path.display()
        ))
    })?;

    if let Some(reason) = error {
        return Err(fault(format!(
            "strict fragment comparison is withheld because final provider image identity is not proven: {reason}"
        )));
    }
    Ok(())
}

fn flattened(sequences: &[InstructionSequence<RiscvInstruction>]) -> Vec<&RiscvInstruction> {
    sequences
        .iter()
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .collect()
}

fn source_register(instruction: &RiscvInstruction, name: &str) -> Option<u8> {
    instruction
        .register_operands()
        .iter()
        .find(|operand| operand.name == name && operand.register.bank == RegisterBank::Integer)
        .map(|operand| operand.register.physical_number)
}

fn number(text: &str) -> Option<i64> {
    if let Some(hex) = text.trim().strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok().map(|value| value as i64)
    } else {
        text.trim().parse().ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawConditionalBranch {
    mnemonic: &'static str,
    rs1: u8,
    rs2: u8,
    displacement: i64,
}

fn sign_extend_field(value: u32, bits: u32) -> i64 {
    let sign = 1u32 << (bits - 1);
    i64::from(((value ^ sign).wrapping_sub(sign)) as i32)
}

/// Reconstruct a final B-type or compressed CB-type branch from the bytes
/// already mapped by Tracer. The disassembler's printed operands are not used
/// as the source of the displacement or register fields.
fn decode_raw_conditional_branch(step: &PhysicalInstruction) -> Option<RawConditionalBranch> {
    let word = step.encoding;
    if step.length_bytes == 4 && word & 0x7f == 0x63 {
        let mnemonic = match (word >> 12) & 0x7 {
            0b000 => "beq",
            0b001 => "bne",
            0b100 => "blt",
            0b101 => "bge",
            0b110 => "bltu",
            0b111 => "bgeu",
            _ => return None,
        };
        let immediate = (((word >> 31) & 1) << 12)
            | (((word >> 7) & 1) << 11)
            | (((word >> 25) & 0x3f) << 5)
            | (((word >> 8) & 0xf) << 1);
        return Some(RawConditionalBranch {
            mnemonic,
            rs1: ((word >> 15) & 0x1f) as u8,
            rs2: ((word >> 20) & 0x1f) as u8,
            displacement: sign_extend_field(immediate, 13),
        });
    }
    if step.length_bytes == 2 && word <= u16::MAX as u32 && word & 0b11 == 0b01 {
        let mnemonic = match (word >> 13) & 0x7 {
            0b110 => "beq",
            0b111 => "bne",
            _ => return None,
        };
        let immediate = (((word >> 12) & 1) << 8)
            | (((word >> 5) & 0x3) << 6)
            | (((word >> 2) & 1) << 5)
            | (((word >> 10) & 0x3) << 3)
            | (((word >> 3) & 0x3) << 1);
        return Some(RawConditionalBranch {
            mnemonic,
            rs1: 8 + ((word >> 7) & 0x7) as u8,
            rs2: 0,
            displacement: sign_extend_field(immediate, 9),
        });
    }
    None
}

fn decode_raw_direct_jal(step: &PhysicalInstruction) -> Option<(u8, i64)> {
    let word = step.encoding;
    if step.length_bytes != 4 || word & 0x7f != 0x6f {
        return None;
    }
    let immediate = (((word >> 31) & 1) << 20)
        | (((word >> 12) & 0xff) << 12)
        | (((word >> 20) & 1) << 11)
        | (((word >> 21) & 0x3ff) << 1);
    Some((((word >> 7) & 0x1f) as u8, sign_extend_field(immediate, 21)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawJalr {
    rd: u8,
    rs1: u8,
    immediate: i64,
}

/// Decode a final 32-bit I-type JALR directly from the linked instruction
/// word. Its textual disassembly is deliberately not used to infer any field.
fn decode_raw_jalr(step: &PhysicalInstruction) -> Option<RawJalr> {
    let word = step.encoding;
    if step.length_bytes != 4 || word & 0x7f != 0x67 || (word >> 12) & 0x7 != 0 {
        return None;
    }
    Some(RawJalr {
        rd: ((word >> 7) & 0x1f) as u8,
        rs1: ((word >> 15) & 0x1f) as u8,
        immediate: sign_extend_field((word >> 20) & 0xfff, 12),
    })
}

fn decode_raw_compressed_direct_jump(step: &PhysicalInstruction) -> Option<i64> {
    let word = step.encoding;
    if step.length_bytes != 2 || word > u16::MAX as u32 || word & 0b11 != 0b01 {
        return None;
    }
    if (word >> 13) & 0x7 != 0b101 {
        return None;
    }
    let immediate = (((word >> 12) & 1) << 11)
        | (((word >> 8) & 1) << 10)
        | (((word >> 9) & 0x3) << 8)
        | (((word >> 6) & 1) << 7)
        | (((word >> 7) & 1) << 6)
        | (((word >> 2) & 1) << 5)
        | (((word >> 11) & 1) << 4)
        | (((word >> 3) & 0x7) << 1);
    Some(sign_extend_field(immediate, 12))
}

fn pc_relative_target(pc: u64, displacement: i64, isa: ISABase) -> u64 {
    match isa {
        ISABase::Rv32 => u64::from((pc as u32).wrapping_add(displacement as i32 as u32)),
        ISABase::Rv64 => pc.wrapping_add(displacement as u64),
    }
}

fn jalr_target(base: u64, displacement: i64, isa: ISABase) -> u64 {
    match isa {
        ISABase::Rv32 => {
            u64::from((base as u32).wrapping_add(displacement as i32 as u32) & !1)
        }
        ISABase::Rv64 => base.wrapping_add(displacement as u64) & !1,
    }
}

fn verify_jump_target(
    physical: &[PhysicalInstruction],
    label: &str,
    labels: &BTreeMap<String, u64>,
    isa: ISABase,
) -> Result<Option<u64>, DiffAnalysisError> {
    let target = *labels
        .get(label)
        .ok_or_else(|| fault(format!("unbound/nonlocal jump label {label}")))?;
    let [jump] = physical else {
        return Err(fault("a protected direct jump expanded to multiple instructions"));
    };
    let encoded_target = if let Some((rd, displacement)) = decode_raw_direct_jal(jump) {
        if rd != 0 {
            return Err(fault(format!(
                "jump to {label} encoded a linking JAL with rd=x{rd}"
            )));
        }
        pc_relative_target(jump.pc, displacement, isa)
    } else if let Some(displacement) = decode_raw_compressed_direct_jump(jump) {
        pc_relative_target(jump.pc, displacement, isa)
    } else {
        return Err(fault(format!(
            "jump to {label} is not a directly encoded JAL or C.J at 0x{:x}",
            jump.pc
        )));
    };
    if encoded_target != target {
        return Err(fault(format!(
            "raw jump at 0x{:x} targets 0x{encoded_target:x}, but final ELF label {label} resolves to 0x{target:x}",
            jump.pc
        )));
    }
    Ok(Some(target))
}

/// Verify the assembler's constant construction from decoded instructions,
/// without predicting any DUT result or introducing another instruction encoder.
fn verify_li(source: &PseudoInstruction, physical: &[PhysicalInstruction], isa: ISABase) -> bool {
    let PseudoInstruction::LoadImmediate { rd, immediate, .. } = source else {
        return false;
    };
    let destination = rd.physical_index();
    let mask = if isa == ISABase::Rv32 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    let mut value = None::<u64>;
    for step in physical {
        let instruction = &step.instruction;
        let Some(metadata) = instruction.instruction_metadata() else {
            return false;
        };
        let destinations = instruction
            .register_operands()
            .into_iter()
            .filter(|operand| operand.usage == RuntimeOperandUsage::Destination)
            .collect::<Vec<_>>();
        if destinations.len() != 1 || destinations[0].register.physical_number != destination {
            return false;
        }
        let text = instruction.to_string();
        let Some(input) = text.rsplit(',').next().and_then(number) else {
            return false;
        };
        let source =
            source_register(instruction, "xs1").or_else(|| source_register(instruction, "rs1"));
        let prior = match source {
            Some(0) => Some(0),
            Some(register) if register == destination => value,
            None => None,
            _ => return false,
        };
        value = match metadata.mnemonic() {
            "lui" => Some(i64::from(((input as u32) << 12) as i32) as u64 & mask),
            "addi" => prior.map(|value| value.wrapping_add_signed(input) & mask),
            "addiw" if isa == ISABase::Rv64 => {
                prior.map(|value| i64::from(value.wrapping_add_signed(input) as u32 as i32) as u64)
            }
            "slli" if input >= 0 && input < if isa == ISABase::Rv32 { 32 } else { 64 } => {
                prior.map(|value| value << input as u32 & mask)
            }
            "srli" if input >= 0 && input < if isa == ISABase::Rv32 { 32 } else { 64 } => {
                prior.map(|value| value >> input as u32)
            }
            _ => return false,
        };
    }
    value == Some(immediate.as_i64() as u64 & mask)
}

fn verify_expansion(
    source: &RiscvInstruction,
    physical: &[PhysicalInstruction],
    labels: &BTreeMap<String, u64>,
    data_base: u64,
    isa: ISABase,
) -> Result<Option<u64>, DiffAnalysisError> {
    let invalid = || {
        fault(format!(
            "source `{source}` does not match its complete linked expansion"
        ))
    };
    if physical.is_empty()
        || physical.windows(2).any(|steps| {
            steps[0].pc.checked_add(u64::from(steps[0].length_bytes)) != Some(steps[1].pc)
        })
    {
        return Err(invalid());
    }
    match source {
        RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { .. }) => {
            let RiscvInstruction::Pseudo(pseudo) = source else {
                unreachable!()
            };
            if !verify_li(pseudo, physical, isa) {
                return Err(invalid());
            }
        }
        RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, label }) => {
            if label != FRAGMENT_DATA_SYMBOL || physical.len() != 2 {
                return Err(invalid());
            }
            let first = &physical[0];
            let last = &physical[1].instruction;
            let Some((upper_rd, high)) =
                super::fragment_runtime::address_auipc_operand(&first.instruction, isa)
            else {
                return Err(invalid());
            };
            let Some((lower_rd, lower_rs, low)) =
                super::fragment_runtime::address_addi_operands(last, isa)
            else {
                return Err(invalid());
            };
            let mask = if isa == ISABase::Rv32 {
                u64::from(u32::MAX)
            } else {
                u64::MAX
            };
            if upper_rd != rd.physical_index()
                || lower_rd != upper_rd
                || lower_rs != upper_rd
                || first.pc.wrapping_add_signed(high).wrapping_add_signed(low) & mask != data_base
            {
                return Err(invalid());
            }
        }
        RiscvInstruction::Pseudo(PseudoInstruction::Jump { label }) => {
            return verify_jump_target(physical, label, labels, isa);
        }
        RiscvInstruction::Pseudo(PseudoInstruction::BranchNotEqual { rs1, rs2, label }) => {
            return verify_branch(
                physical,
                "bne",
                rs1.physical_index(),
                Some(rs2.physical_index()),
                label,
                labels,
                isa,
            );
        }
        RiscvInstruction::Pseudo(PseudoInstruction::ConditionalBranch {
            mnemonic,
            rs1,
            rs2,
            label,
        }) => {
            return verify_branch(
                physical,
                mnemonic,
                rs1.physical_index(),
                rs2.map(|register| register.physical_index()),
                label,
                labels,
                isa,
            );
        }
        RiscvInstruction::Pseudo(PseudoInstruction::BranchNotZero { rs, label }) => {
            return verify_branch(
                physical,
                "bne",
                rs.physical_index(),
                Some(0),
                label,
                labels,
                isa,
            );
        }
        RiscvInstruction::Pseudo(PseudoInstruction::Move { rd, rs }) => {
            if physical.len() != 1
                || super::fragment_runtime::address_addi_operands(&physical[0].instruction, isa)
                    != Some((rd.physical_index(), rs.physical_index(), 0))
            {
                return Err(invalid());
            }
        }
        RiscvInstruction::Pseudo(PseudoInstruction::Nop) => {
            if physical.len() != 1
                || super::fragment_runtime::address_addi_operands(&physical[0].instruction, isa)
                    != Some((0, 0, 0))
            {
                return Err(invalid());
            }
        }
        RiscvInstruction::Pseudo(_) => return Err(invalid()),
        _ if physical.len() == 1 && physical[0].instruction == *source => {}
        _ => return Err(invalid()),
    }
    Ok(None)
}

fn verify_branch(
    physical: &[PhysicalInstruction],
    mnemonic: &str,
    rs1: u8,
    rs2: Option<u8>,
    label: &str,
    labels: &BTreeMap<String, u64>,
    isa: ISABase,
) -> Result<Option<u64>, DiffAnalysisError> {
    let target = *labels
        .get(label)
        .ok_or_else(|| fault(format!("unbound/nonlocal branch label {label}")))?;
    let [branch] = physical else {
        return Err(fault(
            "a protected branch expanded to multiple instructions",
        ));
    };
    let instruction = &branch.instruction;
    let expected_raw_mnemonic = match mnemonic {
        "beqz" | "c.beqz" => "beq",
        "bnez" | "c.bnez" => "bne",
        other => other,
    };
    let raw = decode_raw_conditional_branch(branch).ok_or_else(|| {
        fault(format!(
            "branch to {label} at 0x{:x} has no supported raw conditional encoding 0x{:08x}/{}B",
            branch.pc, branch.encoding, branch.length_bytes
        ))
    })?;
    let raw_target = pc_relative_target(branch.pc, raw.displacement, isa);
    let integer_source_count = instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.usage == RuntimeOperandUsage::Source
                && operand.register.bank == RegisterBank::Integer
        })
        .count();
    // Label-based source branches do not carry a numeric source offset. Their
    // target is independently bound through `labels` and checked against the
    // decoded final ELF displacement above; when the source does carry a
    // numeric offset, also require that value to resolve to the same target.
    if instruction
        .instruction_metadata()
        .is_none_or(|metadata| !metadata.has_control_flow() || metadata.mnemonic() != mnemonic)
        || integer_source_count != 1 + usize::from(rs2.is_some())
        || source_register(instruction, "xs1").or_else(|| source_register(instruction, "rs1"))
            != Some(rs1)
        || rs2.is_some_and(|expected| {
            source_register(instruction, "xs2").or_else(|| source_register(instruction, "rs2"))
                != Some(expected)
        })
        || raw.mnemonic != expected_raw_mnemonic
        || raw.rs1 != rs1
        || raw.rs2 != rs2.unwrap_or(0)
        || raw_target != target
        || instruction
            .offset_operand_value()
            .is_some_and(|offset| branch.pc.checked_add_signed(offset) != Some(target))
    {
        return Err(fault(format!(
            "branch at 0x{:x} lost its typed inputs or exact target {label}",
            branch.pc
        )));
    }
    Ok(Some(target))
}

fn linked_site<'a>(
    sites: &'a BTreeMap<usize, PhysicalSite>,
    ordinal: usize,
) -> Result<&'a PhysicalSite, DiffAnalysisError> {
    sites.get(&ordinal).ok_or_else(|| {
        fault(format!(
            "protected source ordinal {ordinal} has no linked instruction"
        ))
    })
}

fn end_pc(site: &PhysicalSite) -> Result<u64, DiffAnalysisError> {
    let last = site
        .instructions
        .last()
        .ok_or_else(|| fault("empty linked source site"))?;
    last.pc
        .checked_add(u64::from(last.length_bytes))
        .ok_or_else(|| fault("physical PC range overflow"))
}

fn integer_destination(instruction: &RiscvInstruction) -> Option<u8> {
    let destinations = instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.usage == RuntimeOperandUsage::Destination
                && operand.register.bank == RegisterBank::Integer
        })
        .map(|operand| operand.register.physical_number)
        .collect::<Vec<_>>();
    match destinations.as_slice() {
        [destination] => Some(*destination),
        _ => None,
    }
}

fn verify_unique_local_target(
    sites: &BTreeMap<usize, PhysicalSite>,
    fragment_id: u64,
    fragment_source_start: usize,
    fragment_instruction_count: usize,
    target_pc: u64,
    expected_source_ordinal: usize,
) -> Result<(), DiffAnalysisError> {
    let fragment_source_end = fragment_source_start
        .checked_add(fragment_instruction_count)
        .ok_or_else(|| fault("V23 fragment source range overflow"))?;
    let mut matches = Vec::new();
    for (&ordinal, site) in sites.range(fragment_source_start..fragment_source_end) {
        for (physical_index, instruction) in site.instructions.iter().enumerate() {
            if instruction.pc == target_pc {
                matches.push((ordinal, physical_index, site.instance_id));
            }
        }
    }
    if matches.as_slice() != [(expected_source_ordinal, 0, Some(fragment_id))] {
        return Err(fault(format!(
            "V23 raw target 0x{target_pc:x} does not uniquely bind to fragment {fragment_id} source ordinal {expected_source_ordinal}"
        )));
    }
    Ok(())
}

fn scene_emitter_span_range(
    fragment: &FragmentInstanceRecord,
    hart_id: u32,
    span_id: &str,
    evidence_name: &str,
) -> Result<Option<(usize, usize)>, DiffAnalysisError> {
    let scene_json = fragment
        .scene_ir_json
        .as_deref()
        .ok_or_else(|| fault(format!("{evidence_name} fragment manifest has no persisted Scene span table")))?;
    let scene: serde_json::Value = serde_json::from_str(scene_json)
        .map_err(|error| fault(format!("{evidence_name} Scene span table is malformed: {error}")))?;
    let spans = scene
        .get("emitter_spans")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| fault(format!("{evidence_name} Scene manifest omits its emitter_spans table")))?;
    let matching = spans
        .iter()
        .filter(|span| {
            span.get("slot_id").and_then(serde_json::Value::as_str) == Some(span_id)
                && span.get("hart_id").and_then(serde_json::Value::as_u64)
                    == Some(u64::from(hart_id))
        })
        .collect::<Vec<_>>();
    if matching.len() > 1 {
        return Err(fault(format!(
            "{evidence_name} Scene manifest contains multiple {span_id} spans for hart {hart_id}"
        )));
    }
    let Some(span) = matching.first().copied() else {
        return Ok(None);
    };
    let first = span
        .get("first_ordinal")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| fault(format!("{evidence_name} Scene span has an invalid first_ordinal")))?;
    let end = span
        .get("end_ordinal")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| fault(format!("{evidence_name} Scene span has an invalid end_ordinal")))?;
    if first >= end {
        return Err(fault(format!("{evidence_name} Scene span is empty or reversed")));
    }
    Ok(Some((first, end)))
}

fn v23_scene_span_range(
    fragment: &FragmentInstanceRecord,
    hart_id: u32,
) -> Result<Option<(usize, usize)>, DiffAnalysisError> {
    scene_emitter_span_range(
        fragment,
        hart_id,
        "b0-register-chain-local-call-v23",
        "V23",
    )
}

fn v31_scene_span_range(
    fragment: &FragmentInstanceRecord,
    hart_id: u32,
) -> Result<Option<(usize, usize)>, DiffAnalysisError> {
    scene_emitter_span_range(
        fragment,
        hart_id,
        "b0-register-chain-local-indirect-call-v31",
        "V31",
    )
}

fn raw_link_temp_zero_initializer(step: &PhysicalInstruction) -> Option<u8> {
    if step.length_bytes == 4 {
        let word = step.encoding;
        if word & 0x7f == 0x13 && (word >> 12) & 0x7 == 0 {
            let rd = ((word >> 7) & 0x1f) as u8;
            let rs1 = ((word >> 15) & 0x1f) as u8;
            let immediate = sign_extend_field((word >> 20) & 0xfff, 12);
            if rd != 0 && rs1 == 0 && immediate == 0 {
                return Some(rd);
            }
        }
    }
    if step.length_bytes == 2 {
        let halfword = step.encoding as u16;
        if step.encoding <= u16::MAX as u32
            && halfword & 0b11 == 0b01
            && (halfword >> 13) & 0x7 == 0b010
        {
            let rd = ((halfword >> 7) & 0x1f) as u8;
            let immediate = (((halfword >> 12) & 1) << 5) | ((halfword >> 2) & 0x1f);
            if rd != 0 && sign_extend_field(u32::from(immediate), 6) == 0 {
                return Some(rd);
            }
        }
    }
    None
}

fn raw_gpr_alu_destination(step: &PhysicalInstruction) -> Option<u8> {
    if step.length_bytes != 4 {
        return None;
    }
    let opcode = step.encoding & 0x7f;
    if !matches!(opcode, 0x13 | 0x33 | 0x17 | 0x1b | 0x37 | 0x3b) {
        return None;
    }
    let destination = ((step.encoding >> 7) & 0x1f) as u8;
    (destination != 0).then_some(destination)
}

fn raw_addi_fields(step: &PhysicalInstruction) -> Option<(u8, u8, i64)> {
    if step.length_bytes != 4
        || step.encoding & 0x7f != 0x13
        || (step.encoding >> 12) & 0x7 != 0
    {
        return None;
    }
    Some((
        ((step.encoding >> 7) & 0x1f) as u8,
        ((step.encoding >> 15) & 0x1f) as u8,
        sign_extend_field((step.encoding >> 20) & 0xfff, 12),
    ))
}

fn raw_auipc_fields(step: &PhysicalInstruction) -> Option<(u8, i64)> {
    if step.length_bytes != 4 || step.encoding & 0x7f != 0x17 {
        return None;
    }
    Some((
        ((step.encoding >> 7) & 0x1f) as u8,
        i64::from((step.encoding & 0xffff_f000) as i32),
    ))
}

fn fragment_source_at<'a>(
    sites: &'a BTreeMap<usize, PhysicalSite>,
    source_start: usize,
    local_ordinal: usize,
) -> Result<&'a RiscvInstruction, DiffAnalysisError> {
    let ordinal = source_start
        .checked_add(local_ordinal)
        .ok_or_else(|| fault("V23 source ordinal overflow"))?;
    Ok(&linked_site(sites, ordinal)?.source)
}

/// Revalidate the V23 local-call capsule after linking. The typed per-fragment
/// instruction manifest identifies the six source sites and their local
/// callee/continuation ordinals; all edge targets and JALR fields below come
/// from the final ELF instruction words returned by Tracer.
fn verify_v23_local_call_edges(
    fragment: &FragmentInstanceRecord,
    hart_id: u32,
    source_start: usize,
    sites: &BTreeMap<usize, PhysicalSite>,
    isa: ISABase,
    instruction_alignment_bytes: u64,
) -> Result<Vec<PhysicalV23LocalCallEdge>, DiffAnalysisError> {
    if fragment.kind != FragmentKind::Reg || fragment.variant != "register-chain" {
        return Ok(Vec::new());
    }
    let spec: FragmentSpec = serde_json::from_str(&fragment.descriptor_json).map_err(|error| {
        fault(format!(
            "B0 register-chain fragment {} descriptor cannot be decoded for V23 CFG binding: {error}",
            fragment.instance_id
        ))
    })?;
    if spec.instance_id != fragment.instance_id
        || spec.kind != fragment.kind
        || spec.variant != fragment.variant
    {
        return Err(fault(
            "B0 V23 typed descriptor identity differs from its fragment manifest",
        ));
    }
    if !matches!(
        spec.rng_scheme,
        FragmentRngScheme::IsolatedV23
            | FragmentRngScheme::IsolatedV24
            | FragmentRngScheme::IsolatedV25
            | FragmentRngScheme::IsolatedV26
            | FragmentRngScheme::IsolatedV27
            | FragmentRngScheme::IsolatedV28
            | FragmentRngScheme::IsolatedV29
            | FragmentRngScheme::IsolatedV30
            | FragmentRngScheme::IsolatedV31
            | FragmentRngScheme::IsolatedV32
            | FragmentRngScheme::IsolatedV33
            | FragmentRngScheme::IsolatedV34
            | FragmentRngScheme::IsolatedV35
            | FragmentRngScheme::IsolatedV36
            | FragmentRngScheme::IsolatedV37
    ) || spec.body_length == 0
    {
        return Ok(Vec::new());
    }

    let hart = hart_id as usize;
    let seal = fragment
        .seals
        .get(hart)
        .ok_or_else(|| fault("V23 fragment manifest omits a hart seal"))?;
    let count = *fragment
        .traceable_instructions
        .get(hart)
        .ok_or_else(|| fault("V23 fragment manifest omits a hart source count"))?;
    let roles = fragment
        .instruction_roles
        .get(hart)
        .ok_or_else(|| fault("V23 fragment manifest omits hart instruction roles"))?;
    if roles.len() != count
        || seal.body_start > seal.body_end
        || seal.body_end > count
        || source_start.checked_add(count).is_none()
    {
        return Err(fault("V23 fragment source/seal ranges are inconsistent"));
    }

    let mut body_controls = Vec::new();
    for ordinal in seal.body_start..seal.body_end {
        if fragment_source_at(sites, source_start, ordinal)?
            .instruction_metadata()
            .is_some_and(|metadata| metadata.has_control_flow())
        {
            body_controls.push(ordinal);
        }
    }
    let v23_span = v23_scene_span_range(fragment, hart_id)?;
    let v31_span = if matches!(
        spec.rng_scheme,
        FragmentRngScheme::IsolatedV31
            | FragmentRngScheme::IsolatedV32
            | FragmentRngScheme::IsolatedV33
            | FragmentRngScheme::IsolatedV34
            | FragmentRngScheme::IsolatedV35
            | FragmentRngScheme::IsolatedV36
            | FragmentRngScheme::IsolatedV37
    ) {
        v31_scene_span_range(fragment, hart_id)?
    } else {
        None
    };
    let is_in_span = |ordinal: usize, span: Option<(usize, usize)>| {
        span.is_some_and(|(first, end)| first <= ordinal && ordinal < end)
    };
    if v23_span
        .zip(v31_span)
        .is_some_and(|((v23_start, v23_end), (v31_start, v31_end))| {
            v23_start < v31_end && v31_start < v23_end
        })
    {
        return Err(fault(
            "V23 and V31 register-chain Scene spans overlap in the sealed BODY",
        ));
    }
    if body_controls.iter().any(|ordinal| {
        !is_in_span(*ordinal, v23_span)
            && !is_in_span(*ordinal, v31_span)
    }) {
        return Err(fault(
            "V23 register-chain BODY contains control flow outside its typed V23/V31 local-call spans",
        ));
    }
    let Some((scene_span_start, span_end)) = v23_span else {
        // V23 is optional. If the only BODY control flow belongs to the
        // separately sealed V31 capsule, its verifier below owns those sites.
        return Ok(Vec::new());
    };
    let v23_controls = body_controls
        .iter()
        .copied()
        .filter(|ordinal| scene_span_start <= *ordinal && *ordinal < span_end)
        .collect::<Vec<_>>();
    let [start, return_local, call_local] = v23_controls.as_slice() else {
        return Err(fault(
            "V23 register-chain BODY has an incomplete or ambiguous local-call CFG",
        ));
    };
    let expected_return = scene_span_start
        .checked_add(2)
        .ok_or_else(|| fault("V23 local-call span overflow"))?;
    let expected_call = scene_span_start
        .checked_add(3)
        .ok_or_else(|| fault("V23 local-call span overflow"))?;
    if *start != scene_span_start
        || *return_local != expected_return
        || *call_local != expected_call
        || span_end.checked_sub(scene_span_start) != Some(6)
        || scene_span_start < seal.body_start
        || span_end > seal.body_end
    {
        return Err(fault(
            "V23 local-call CFG edges and persisted Scene span do not match the typed six-site source layout",
        ));
    }

    let local = (0..6)
        .map(|offset| fragment_source_at(sites, source_start, *start + offset))
        .collect::<Result<Vec<_>, _>>()?;
    let [skip, callee, return_site, call, continuation, cleanup] = local.as_slice() else {
        return Err(fault("V23 local-call typed source span is incomplete"));
    };
    let link = integer_destination(call)
        .ok_or_else(|| fault("V23 local call has no unique integer link destination"))?;
    let configured_temps = fragment
        .temp_registers
        .get(hart as usize)
        .ok_or_else(|| fault("V23 fragment manifest omits the hart TEMP register set"))?;
    let writable_registers = fragment
        .writable_registers
        .get(hart as usize)
        .ok_or_else(|| fault("V23 fragment manifest omits the hart writable register set"))?;
    if !matches!(link, 6..=31)
        || !configured_temps.contains(&link)
        || writable_registers.contains(&link)
    {
        return Err(fault(
            "V23 JAL link register is not one fixed non-writable configured TEMP",
        ));
    }
    let skip_target = *call_local;
    let callee_local = *start + 1;
    let continuation_local = *start + 4;
    let mnemonic = |instruction: &RiscvInstruction| {
        instruction
            .instruction_metadata()
            .map(|metadata| metadata.mnemonic())
    };
    let expected_roles = [
        FragmentInstructionRole::RequiredStep,
        FragmentInstructionRole::RandomBody,
        FragmentInstructionRole::RequiredStep,
        FragmentInstructionRole::RequiredStep,
        FragmentInstructionRole::RandomBody,
        FragmentInstructionRole::RequiredStep,
    ];
    if roles.get(*start..span_end) != Some(expected_roles.as_slice())
        || skip.to_string() != "jal x0, . + 12"
        || mnemonic(skip) != Some("jal")
        || mnemonic(return_site) != Some("jalr")
        || integer_destination(return_site) != Some(0)
        || source_register(return_site, "xs1").or_else(|| source_register(return_site, "rs1"))
            != Some(link)
        || return_site.to_string() != format!("jalr x0, 0(x{link})")
        || call.to_string() != format!("jal x{link}, . + -8")
        || mnemonic(call) != Some("jal")
        || cleanup.to_string() != format!("addi x{link}, x0, 0")
        || callee
            .instruction_metadata()
            .is_none_or(|metadata| metadata.has_control_flow())
        || continuation
            .instruction_metadata()
            .is_none_or(|metadata| metadata.has_control_flow())
        || !callee.memory_operands().is_empty()
        || !continuation.memory_operands().is_empty()
    {
        return Err(fault(
            "V23 typed manifest no longer declares its exact local call/return source edges",
        ));
    }

    let physical_sites = (0..6)
        .map(|offset| {
            linked_site(sites, source_start + *start + offset)
                .map(|site| site.instructions.as_slice())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if physical_sites
        .iter()
        .any(|instructions| instructions.len() != 1 || instructions[0].length_bytes != 4)
    {
        return Err(fault(
            "V23 local-call sites were relaxed or expanded from their fixed 32-bit source layout",
        ));
    }
    if physical_sites.windows(2).any(|pair| {
        pair[0][0]
            .pc
            .checked_add(4)
            != Some(pair[1][0].pc)
    }) {
        return Err(fault(
            "V23 local-call final ELF sites are not six adjacent 32-bit instructions",
        ));
    }

    let link_initializers = (0..seal.body_start)
        .filter_map(|local_ordinal| {
            let ordinal = source_start.checked_add(local_ordinal)?;
            let site = sites.get(&ordinal)?;
            let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                rd, immediate, ..
            }) = &site.source
            else {
                return None;
            };
            (rd.physical_index() == link && immediate.as_i64() == 0)
                .then_some((ordinal, site))
        })
        .collect::<Vec<_>>();
    let [(link_initializer_source_ordinal, link_initializer_site)] =
        link_initializers.as_slice()
    else {
        return Err(fault(
            "V23 configured link TEMP does not have exactly one typed zero initializer before BODY",
        ));
    };
    let [link_initializer_machine] = link_initializer_site.instructions.as_slice() else {
        return Err(fault(
            "V23 link TEMP initializer is not one independently verifiable final instruction",
        ));
    };
    if raw_link_temp_zero_initializer(link_initializer_machine) != Some(link) {
        return Err(fault(
            "V23 final ELF link TEMP initializer bytes do not encode the configured register's zero value",
        ));
    }

    let skip_machine = &physical_sites[0][0];
    let callee_machine = &physical_sites[1][0];
    let return_machine = &physical_sites[2][0];
    let call_machine = &physical_sites[3][0];
    let continuation_machine = &physical_sites[4][0];
    let cleanup_machine = &physical_sites[5][0];
    let (skip_rd, skip_displacement) = decode_raw_direct_jal(skip_machine)
        .ok_or_else(|| fault("V23 local skip is not a raw 32-bit JAL"))?;
    let (call_rd, call_displacement) = decode_raw_direct_jal(call_machine)
        .ok_or_else(|| fault("V23 local call is not a raw 32-bit JAL"))?;
    let raw_return = decode_raw_jalr(return_machine)
        .ok_or_else(|| fault("V23 local return is not a raw 32-bit JALR"))?;
    let callee_raw_destination = raw_gpr_alu_destination(callee_machine)
        .ok_or_else(|| fault("V23 callee bytes are not a supported raw 32-bit GPR ALU form"))?;
    let continuation_raw_destination = raw_gpr_alu_destination(continuation_machine)
        .ok_or_else(|| fault("V23 caller consumer bytes are not a supported raw 32-bit GPR ALU form"))?;
    let raw_cleanup = raw_addi_fields(cleanup_machine)
        .ok_or_else(|| fault("V23 cleanup bytes are not a raw 32-bit ADDI"))?;
    let skip_target_pc = pc_relative_target(skip_machine.pc, skip_displacement, isa);
    let call_target_pc = pc_relative_target(call_machine.pc, call_displacement, isa);
    let call_link_value = pc_relative_target(call_machine.pc, 4, isa);
    let return_target_pc = jalr_target(call_link_value, raw_return.immediate, isa);
    let capsule_end_pc = cleanup_machine
        .pc
        .checked_add(u64::from(cleanup_machine.length_bytes))
        .ok_or_else(|| fault("V23 local-call capsule end PC overflow"))?;
    let expected_skip_pc = skip_machine.pc;
    let expected_call_pc = call_machine.pc;
    let callee_pc = physical_sites[1][0].pc;
    let return_pc = return_machine.pc;
    let caller_continuation_pc = continuation_machine.pc;

    let v23_mismatches = [
        (skip_rd != 0).then_some("skip_rd"),
        (skip_displacement != 12).then_some("skip_displacement"),
        (skip_target_pc != expected_call_pc).then_some("skip_target"),
        (call_rd != link).then_some("call_rd"),
        (call_displacement != -8).then_some("call_displacement"),
        (call_target_pc != callee_pc).then_some("call_target"),
        (callee_raw_destination != integer_destination(callee).unwrap_or(0))
            .then_some("callee_destination"),
        (callee_raw_destination == link).then_some("callee_aliases_link"),
        (callee_machine.instruction.to_string() != callee.to_string())
            .then_some("callee_final_text"),
        (raw_return.rd != 0).then_some("return_rd"),
        (raw_return.rs1 != link).then_some("return_rs1"),
        (raw_return.immediate != 0).then_some("return_immediate"),
        (call_link_value != caller_continuation_pc).then_some("call_link_value"),
        (return_target_pc != caller_continuation_pc).then_some("return_target"),
        (continuation_raw_destination != integer_destination(continuation).unwrap_or(0))
            .then_some("continuation_destination"),
        (continuation_raw_destination == link).then_some("continuation_aliases_link"),
        (continuation_machine.instruction.to_string() != continuation.to_string())
            .then_some("continuation_final_text"),
        (raw_cleanup != (link, 0, 0)).then_some("cleanup_fields"),
        (skip_target_pc % instruction_alignment_bytes != 0).then_some("skip_target_alignment"),
        (call_target_pc % instruction_alignment_bytes != 0).then_some("call_target_alignment"),
        (return_target_pc % instruction_alignment_bytes != 0)
            .then_some("return_target_alignment"),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    if !v23_mismatches.is_empty() {
        return Err(fault(format!(
            "V23 final ELF raw local-call evidence mismatch: {}",
            v23_mismatches.join(", ")
        )));
    }

    let next_source_ordinal = source_start
        .checked_add(span_end)
        .ok_or_else(|| fault("V23 local-call capsule-end source ordinal overflow"))?;
    let next_source_pc = linked_site(sites, next_source_ordinal)?
        .instructions
        .first()
        .map(|instruction| instruction.pc)
        .ok_or_else(|| fault("V23 local-call capsule has no following sealed instruction"))?;
    if next_source_pc != capsule_end_pc {
        return Err(fault(
            "V23 final ELF cleanup does not fall through to the end of its exact Scene span",
        ));
    }

    let global_start = source_start + *start;
    let global_skip_target = source_start + skip_target;
    let global_callee = source_start + callee_local;
    let global_return = source_start + *start + 2;
    let global_call = source_start + *call_local;
    let global_continuation = source_start + continuation_local;
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        count,
        skip_target_pc,
        global_skip_target,
    )?;
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        count,
        call_target_pc,
        global_callee,
    )?;
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        count,
        return_target_pc,
        global_continuation,
    )?;

    Ok(vec![PhysicalV23LocalCallEdge {
        instance_id: fragment.instance_id,
        hart_id,
        span_start_source_ordinal: global_start,
        skip_source_ordinal: global_start,
        skip_target_source_ordinal: global_skip_target,
        callee_source_ordinal: global_callee,
        return_source_ordinal: global_return,
        call_source_ordinal: global_call,
        caller_continuation_source_ordinal: global_continuation,
        callee_local_label: format!("fragment_{}_hart_{}_callee", fragment.instance_id, hart_id),
        caller_continuation_local_label: format!(
            "fragment_{}_hart_{}_caller_continuation",
            fragment.instance_id, hart_id
        ),
        skip_pc: expected_skip_pc,
        skip_target_pc,
        call_pc: expected_call_pc,
        call_target_pc,
        callee_pc,
        return_pc,
        return_target_pc,
        caller_continuation_pc,
        cleanup_pc: cleanup_machine.pc,
        capsule_end_pc,
        link_register: link,
        skip_encoding: skip_machine.encoding,
        link_temp_initialization_encoding: link_initializer_machine.encoding,
        call_encoding: call_machine.encoding,
        return_encoding: return_machine.encoding,
        cleanup_encoding: cleanup_machine.encoding,
        return_rd: raw_return.rd,
        return_rs1: raw_return.rs1,
        return_immediate: raw_return.immediate,
        link_temp_initialization_source_ordinal: *link_initializer_source_ordinal,
        link_temp_initialization_pc: link_initializer_machine.pc,
        jal_link_value_pc: call_link_value,
        indirect_target_cardinality: 1,
        scene_span_id: "b0-register-chain-local-call-v23".into(),
        span_end_source_ordinal: source_start + span_end,
    }])
}

fn verify_v31_local_indirect_call_cfgs(
    fragment: &FragmentInstanceRecord,
    hart_id: u32,
    source_start: usize,
    sites: &BTreeMap<usize, PhysicalSite>,
    isa: ISABase,
) -> Result<Vec<PhysicalV31LocalIndirectCallCfg>, DiffAnalysisError> {
    if fragment.kind != FragmentKind::Reg || fragment.variant != "register-chain" {
        return Ok(Vec::new());
    }
    let spec: FragmentSpec = serde_json::from_str(&fragment.descriptor_json).map_err(|error| {
        fault(format!(
            "B0 register-chain fragment {} descriptor cannot be decoded for V31 CFG binding: {error}",
            fragment.instance_id
        ))
    })?;
    if spec.instance_id != fragment.instance_id
        || spec.kind != fragment.kind
        || spec.variant != fragment.variant
    {
        return Err(fault("B0 V31 typed descriptor identity differs from its fragment manifest"));
    }
    if !matches!(
        spec.rng_scheme,
        FragmentRngScheme::IsolatedV31
            | FragmentRngScheme::IsolatedV32
            | FragmentRngScheme::IsolatedV33
            | FragmentRngScheme::IsolatedV34
            | FragmentRngScheme::IsolatedV35
            | FragmentRngScheme::IsolatedV36
            | FragmentRngScheme::IsolatedV37
    )
        || spec.body_length == 0
    {
        return Ok(Vec::new());
    }
    let scene: serde_json::Value = serde_json::from_str(
        fragment
            .scene_ir_json
            .as_deref()
            .ok_or_else(|| fault("V31 fragment has no typed Scene/Slot manifest"))?,
    )
    .map_err(|error| fault(format!("V31 Scene/Slot manifest is malformed: {error}")))?;
    let scene_version = scene
        .get("scene_ir_schema_version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| fault("V31 Scene/Slot manifest omits its schema version"))?;
    let Some(relation) = scene.get("local_indirect_call_cfg") else {
        if scene_version >= 37 {
            return Err(fault("V31 Scene schema declares local CFG support but omits its CFG"));
        }
        return Ok(Vec::new());
    };
    if relation.is_null() {
        if scene_version >= 37 {
            return Err(fault("V31 Scene schema declares local CFG support but stores a null CFG"));
        }
        return Ok(Vec::new());
    }
    if scene_version < 37
        || relation
            .get("scene_id")
            .and_then(serde_json::Value::as_str)
            != Some("REG:register-chain")
        || relation
            .get("unique_callee_per_hart")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        || relation
            .get("preserves_ra")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        || relation
            .get("restores_record_only_temporaries")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        || relation
            .get("normal_completion_required")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
    {
        return Err(fault("V31 Scene CFG omits its sealed lifecycle/uniqueness contract"));
    }
    let cfgs = relation
        .get("harts")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| fault("V31 Scene CFG omits per-hart local call records"))?;
    if cfgs.len() != 2
        || relation
            .get("relation_id")
            .and_then(serde_json::Value::as_str)
            != Some("b0.local_indirect_call.v31")
    {
        return Err(fault("V31 Scene CFG has an unexpected identity or hart cardinality"));
    }
    let matching = cfgs
        .iter()
        .filter(|cfg| {
            cfg.get("hart_id").and_then(serde_json::Value::as_u64)
                == Some(u64::from(hart_id))
        })
        .collect::<Vec<_>>();
    let [cfg] = matching.as_slice() else {
        return Err(fault(format!(
            "V31 Scene CFG must contain exactly one local call record for hart {hart_id}"
        )));
    };
    let read_usize = |field: &str| {
        cfg.get(field)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| fault(format!("V31 Scene CFG has invalid {field}")))
    };
    let read_register = |field: &str| {
        cfg.get(field)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u8::try_from(value).ok())
            .filter(|register| *register != 0)
            .ok_or_else(|| fault(format!("V31 Scene CFG has invalid {field}")))
    };
    let first = read_usize("first_ordinal")?;
    let end = read_usize("end_ordinal")?;
    let entry = read_usize("entry_ordinal")?;
    let callee = read_usize("callee_ordinal")?;
    let return_site = read_usize("callee_return_ordinal")?;
    let auipc = read_usize("auipc_ordinal")?;
    let addi = read_usize("addi_ordinal")?;
    let call = read_usize("call_ordinal")?;
    let continuation = read_usize("caller_consumer_ordinal")?;
    let target_cleanup = read_usize("target_cleanup_ordinal")?;
    let link_cleanup = read_usize("link_cleanup_ordinal")?;
    let target = read_register("target_register")?;
    let link = read_register("link_register")?;
    let result_register = read_register("result_register")?;
    let temps = fragment
        .temp_registers
        .get(hart_id as usize)
        .ok_or_else(|| fault("V31 fragment manifest omits the hart TEMP set"))?;
    let writable = fragment
        .writable_registers
        .get(hart_id as usize)
        .ok_or_else(|| fault("V31 fragment manifest omits the hart writable-register set"))?;
    if end.checked_sub(first) != Some(9)
        || (entry, callee, return_site, auipc, addi, call, continuation, target_cleanup, link_cleanup)
            != (
                first,
                first + 1,
                first + 2,
                first + 3,
                first + 4,
                first + 5,
                first + 6,
                first + 7,
                first + 8,
            )
        || cfg.get("span_id").and_then(serde_json::Value::as_str)
            != Some("b0-register-chain-local-indirect-call-v31")
        || cfg
            .get("target_pc_delta_from_auipc")
            .and_then(serde_json::Value::as_i64)
            != Some(-8)
        || target == link
        || !temps.contains(&target)
        || !temps.contains(&link)
        || writable.contains(&target)
        || writable.contains(&link)
    {
        return Err(fault("V31 Scene CFG ordinals or target/link binding are inconsistent"));
    }
    let source_end = source_start
        .checked_add(*fragment.traceable_instructions.get(hart_id as usize).ok_or_else(|| {
            fault("V31 fragment manifest omits its source instruction count")
        })?)
        .ok_or_else(|| fault("V31 fragment source range overflow"))?;
    let span_global_start = source_start
        .checked_add(first)
        .ok_or_else(|| fault("V31 local span start ordinal overflow"))?;
    let span_global_end = source_start
        .checked_add(end)
        .ok_or_else(|| fault("V31 local span end ordinal overflow"))?;
    let seal = fragment
        .seals
        .get(hart_id as usize)
        .ok_or_else(|| fault("V31 fragment manifest omits its hart seal"))?;
    if first < seal.body_start || end > seal.body_end || seal.body_start > seal.body_end {
        return Err(fault("V31 indirect-call span escapes the sealed BODY"));
    }
    let mut initializer_count = BTreeMap::<u8, usize>::new();
    for local_ordinal in 0..seal.body_start {
        let global = source_start
            .checked_add(local_ordinal)
            .ok_or_else(|| fault("V31 TEMP initializer ordinal overflow"))?;
        let site = linked_site(sites, global)?;
        let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
            rd,
            immediate,
            ..
        }) = &site.source
        else {
            continue;
        };
        let register = if rd.to_string() == format!("x{target}") {
            target
        } else if rd.to_string() == format!("x{link}") {
            link
        } else {
            continue;
        };
        if immediate.as_i64() != 0
            || site.instructions.len() != 1
            || raw_link_temp_zero_initializer(&site.instructions[0]) != Some(register)
        {
            return Err(fault("V31 scratch TEMP initializer is not a final-ELF zero write"));
        }
        *initializer_count.entry(register).or_default() += 1;
    }
    if initializer_count.get(&target) != Some(&1) || initializer_count.get(&link) != Some(&1) {
        return Err(fault("V31 target and link TEMPs need one zero initializer before READY"));
    }
    let span_end_pc = sites
        .get(&span_global_end)
        .and_then(|site| site.instructions.first())
        .map(|instruction| instruction.pc)
        .ok_or_else(|| fault("V31 call span has no following final-ELF source site"))?;
    let mut physical = Vec::with_capacity(9);
    for local in first..end {
        let global = source_start
            .checked_add(local)
            .ok_or_else(|| fault("V31 source ordinal overflow"))?;
        let site = linked_site(sites, global)?;
        if site.instance_id != Some(fragment.instance_id)
            || site.instructions.len() != 1
            || site.instructions[0].length_bytes != 4
            || site.source != site.instructions[0].instruction
        {
            return Err(fault(
                "V31 local indirect-call source site did not map to one final 32-bit instruction",
            ));
        }
        physical.push(&site.instructions[0]);
    }
    if physical.windows(2).any(|pair| pair[0].pc.checked_add(4) != Some(pair[1].pc)) {
        return Err(fault("V31 final ELF call capsule is not nine adjacent 32-bit instructions"));
    }
    for local in 0..fragment.traceable_instructions[hart_id as usize] {
        let global = source_start
            .checked_add(local)
            .ok_or_else(|| fault("V31 TEMP-use source ordinal overflow"))?;
        let site = linked_site(sites, global)?;
        for operand in site.source.register_operands().into_iter().filter(|operand| {
            operand.register.bank == RegisterBank::Integer
                && matches!(operand.register.physical_number, register if register == target || register == link)
        }) {
            let register = operand.register.physical_number;
            let usage = operand.usage;
            let allowed = if local < seal.body_start {
                matches!(
                    &site.source,
                    RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                        rd,
                        immediate,
                        ..
                    }) if rd.to_string() == format!("x{register}")
                        && immediate.as_i64() == 0
                        && usage == RuntimeOperandUsage::Destination
                )
            } else if (first..end).contains(&local) {
                match register {
                    r if r == target => matches!(
                        (local - first, usage),
                        (3, RuntimeOperandUsage::Destination)
                            | (4, RuntimeOperandUsage::Source)
                            | (4, RuntimeOperandUsage::Destination)
                            | (5, RuntimeOperandUsage::Source)
                            | (7, RuntimeOperandUsage::Destination)
                    ),
                    r if r == link => matches!(
                        (local - first, usage),
                        (2, RuntimeOperandUsage::Source)
                            | (5, RuntimeOperandUsage::Destination)
                            | (8, RuntimeOperandUsage::Destination)
                    ),
                    _ => false,
                }
            } else {
                false
            };
            if !allowed {
                return Err(fault("V31 scratch TEMP leaks outside its capsule or cleanup"));
            }
        }
    }
    let [skip, _callee, return_machine, auipc_machine, addi_machine, call_machine, consumer, target_cleanup, link_cleanup] =
        physical.as_slice()
    else {
        return Err(fault("V31 final ELF call capsule has an incomplete physical layout"));
    };
    let (skip_rd, skip_imm) = decode_raw_direct_jal(skip)
        .ok_or_else(|| fault("V31 entry skip is not a raw 32-bit JAL"))?;
    let raw_return = decode_raw_jalr(return_machine)
        .ok_or_else(|| fault("V31 callee return is not a raw 32-bit JALR"))?;
    let (raw_target, auipc_delta) = raw_auipc_fields(auipc_machine)
        .ok_or_else(|| fault("V31 target producer is not a raw 32-bit AUIPC"))?;
    let raw_addi = raw_addi_fields(addi_machine)
        .ok_or_else(|| fault("V31 target fold is not a raw 32-bit ADDI"))?;
    let raw_call = decode_raw_jalr(call_machine)
        .ok_or_else(|| fault("V31 indirect call is not a raw 32-bit JALR"))?;
    let raw_target_cleanup = raw_addi_fields(target_cleanup)
        .ok_or_else(|| fault("V31 target TEMP cleanup is not a raw ADDI"))?;
    let raw_link_cleanup = raw_addi_fields(link_cleanup)
        .ok_or_else(|| fault("V31 link TEMP cleanup is not a raw ADDI"))?;
    let auipc_base = pc_relative_target(auipc_machine.pc, auipc_delta, isa);
    let computed_target = pc_relative_target(auipc_base, raw_addi.2, isa);
    let call_target = jalr_target(computed_target, raw_call.immediate, isa);
    let call_link = pc_relative_target(call_machine.pc, 4, isa);
    let return_target = jalr_target(call_link, raw_return.immediate, isa);
    let expected_callee_global = source_start
        .checked_add(callee)
        .ok_or_else(|| fault("V31 callee source ordinal overflow"))?;
    let expected_consumer_global = source_start
        .checked_add(continuation)
        .ok_or_else(|| fault("V31 caller consumer source ordinal overflow"))?;
    let callee_instruction = &physical[1].instruction;
    let consumer_instruction = &physical[6].instruction;
    let callee_sources = callee_instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.register.bank == RegisterBank::Integer
                && operand.usage == RuntimeOperandUsage::Source
        })
        .map(|operand| operand.register.physical_number)
        .collect::<Vec<_>>();
    let consumer_sources = consumer_instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.register.bank == RegisterBank::Integer
                && operand.usage == RuntimeOperandUsage::Source
        })
        .map(|operand| operand.register.physical_number)
        .collect::<Vec<_>>();
    let callee_pc = physical[1].pc;
    let consumer_pc = consumer.pc;
    let span_start_pc = physical[0].pc;
    let skip_target = pc_relative_target(skip.pc, skip_imm, isa);
    let target_cleanup_source = fragment_source_at(sites, source_start, first + 7)?;
    let link_cleanup_source = fragment_source_at(sites, source_start, first + 8)?;
    if skip_rd != 0
        || skip_imm != 12
        || skip_target != auipc_machine.pc
        || raw_target != target
        || auipc_delta != 0
        || raw_addi != (target, target, -8)
        || computed_target != callee_pc
        || raw_call.rd != link
        || raw_call.rs1 != target
        || raw_call.immediate != 0
        || call_target != callee_pc
        || raw_return.rd != 0
        || raw_return.rs1 != link
        || raw_return.immediate != 0
        || call_link != consumer_pc
        || return_target != consumer_pc
        || raw_target_cleanup != (target, 0, 0)
        || raw_link_cleanup != (link, 0, 0)
        || target_cleanup_source.to_string() != format!("addi x{target}, x0, 0")
        || link_cleanup_source.to_string() != format!("addi x{link}, x0, 0")
        || raw_gpr_alu_destination(&physical[1]) != Some(result_register)
        || !consumer_sources.contains(&result_register)
        || callee_sources.is_empty()
        || raw_gpr_alu_destination(consumer) == Some(target)
        || raw_gpr_alu_destination(consumer) == Some(link)
        || physical[0].pc != span_start_pc
        || span_end_pc != link_cleanup.pc.checked_add(4).ok_or_else(|| fault("V31 capsule end PC overflow"))?
        || source_end <= span_global_end
        || physical.iter().any(|instruction| {
            instruction
                .instruction
                .register_operands()
                .iter()
                .any(|operand| {
                    operand.register.bank == RegisterBank::Integer
                        && operand.register.physical_number == 1
                })
        })
        || fragment_source_at(sites, source_start, first)?.to_string() != "jal x0, . + 12"
        || fragment_source_at(sites, source_start, first + 3)?.to_string()
            != format!("auipc x{target}, 0")
        || fragment_source_at(sites, source_start, first + 4)?.to_string()
            != format!("addi x{target}, x{target}, -8")
        || fragment_source_at(sites, source_start, first + 5)?.to_string()
            != format!("jalr x{link}, 0(x{target})")
        || fragment_source_at(sites, source_start, first + 2)?.to_string()
            != format!("jalr x0, 0(x{link})")
        || fragment_source_at(sites, source_start, first + 1)?
            .register_operands()
            .iter()
            .any(|operand| operand.register.bank == RegisterBank::Integer && operand.register.physical_number == 1)
        || fragment_source_at(sites, source_start, first + 2)?
            .register_operands()
            .iter()
            .any(|operand| operand.register.bank == RegisterBank::Integer && operand.register.physical_number == 1)
        || fragment_source_at(sites, source_start, first + 5)?
            .register_operands()
            .iter()
            .any(|operand| operand.register.bank == RegisterBank::Integer && operand.register.physical_number == 1)
    {
        return Err(fault(
            "V31 final ELF raw AUIPC/ADDI/JALR fields do not bind the unique local callee and return consumer",
        ));
    }
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        source_end - source_start,
        computed_target,
        expected_callee_global,
    )?;
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        source_end - source_start,
        skip_target,
        source_start
            .checked_add(first + 3)
            .ok_or_else(|| fault("V31 skip target ordinal overflow"))?,
    )?;
    verify_unique_local_target(
        sites,
        fragment.instance_id,
        source_start,
        source_end - source_start,
        return_target,
        expected_consumer_global,
    )?;

    Ok(vec![PhysicalV31LocalIndirectCallCfg {
        instance_id: fragment.instance_id,
        hart_id,
        scene_span_id: "b0-register-chain-local-indirect-call-v31".into(),
        span_start_source_ordinal: span_global_start,
        span_end_source_ordinal: span_global_end,
        auipc_source_ordinal: source_start + auipc,
        addi_source_ordinal: source_start + addi,
        call_source_ordinal: source_start + call,
        callee_source_ordinal: expected_callee_global,
        return_source_ordinal: source_start + return_site,
        caller_consumer_source_ordinal: expected_consumer_global,
        target_register: target,
        link_register: link,
        auipc_pc: auipc_machine.pc,
        auipc_target_base_pc: auipc_base,
        addi_target_pc: computed_target,
        call_target_pc: call_target,
        callee_pc,
        call_link_pc: call_link,
        return_target_pc: return_target,
        caller_consumer_pc: consumer_pc,
        target_cardinality: 1,
        auipc_encoding: auipc_machine.encoding,
        addi_encoding: addi_machine.encoding,
        call_encoding: call_machine.encoding,
        return_encoding: return_machine.encoding,
    }])
}

fn code_artifacts(
    record: &riscv_instruction_types::FragmentPlanRecord,
    disassembly: &str,
    tracer: &Tracer,
    isa: ISABase,
    source_pcs: &BTreeSet<u64>,
) -> Result<BTreeMap<String, Vec<PhysicalInstruction>>, DiffAnalysisError> {
    let mut artifacts: BTreeMap<String, Vec<PhysicalInstruction>> = BTreeMap::new();
    let context = if isa == ISABase::Rv64 {
        IsaDecodeContext::RV64
    } else {
        IsaDecodeContext::RV32
    };
    for version in record
        .fragments
        .iter()
        .filter_map(|instance| instance.system.as_ref())
        .flat_map(|system| &system.code_versions)
    {
        if version.artifact_symbol.is_empty()
            || version.toolchain_fingerprint.is_empty()
            || version.instructions.is_empty()
            || version.size_bytes as usize != version.bytes.len()
            || version.instructions.len().checked_mul(4) != Some(version.bytes.len())
        {
            return Err(fault(
                "code-version artifact lacks complete four-byte typed source and bytes",
            ));
        }
        let start = symbol_address_from_disassembly(disassembly, &version.artifact_symbol)
            .ok_or_else(|| {
                fault(format!(
                    "missing linked code artifact {}",
                    version.artifact_symbol
                ))
            })?;
        let mut image = Vec::with_capacity(version.instructions.len());
        let mut bytes = Vec::with_capacity(version.bytes.len());
        for (index, source) in version.instructions.iter().enumerate() {
            let pc = start
                .checked_add(
                    (index as u64)
                        .checked_mul(4)
                        .ok_or_else(|| fault("artifact PC overflow"))?,
                )
                .ok_or_else(|| fault("artifact PC overflow"))?;
            let (encoding, length_bytes) = tracer.encoding_for_pc(&pc).ok_or_else(|| {
                fault(format!(
                    "code artifact {} lacks instruction {index}",
                    version.artifact_symbol
                ))
            })?;
            let instruction = tracer
                .instruction_for_pc(&pc)
                .and_then(|instruction| instruction.parsed_disassembly.clone())
                .ok_or_else(|| {
                    fault(format!(
                        "code artifact {} lacks decoded instruction {index}",
                        version.artifact_symbol
                    ))
                })?;
            let typed =
                RiscvInstruction::decode_asm_with_context(source, context).map_err(|error| {
                    fault(format!(
                        "code artifact typed instruction is invalid: {error}"
                    ))
                })?;
            let observed_bytes = InstructionEncoding {
                word: encoding,
                size_bytes: length_bytes,
            }
            .bytes()
            .ok_or_else(|| fault("code artifact encoding has an invalid ISA width"))?;
            if length_bytes != 4
                || source_pcs.contains(&pc)
                || instruction != typed
                || matches!(typed, RiscvInstruction::Pseudo(_))
            {
                return Err(fault(format!(
                    "code artifact {} differs from its typed instruction or overlaps the hart stream",
                    version.artifact_symbol
                )));
            }
            bytes.extend(observed_bytes);
            image.push(PhysicalInstruction {
                pc,
                encoding,
                length_bytes,
                instruction,
            });
        }
        if bytes != version.bytes {
            return Err(fault(format!(
                "code artifact {} linked bytes differ from the supplied version image",
                version.artifact_symbol
            )));
        }
        if let Some(prior) = artifacts.get(&version.artifact_symbol) {
            if prior.len() != image.len()
                || prior.iter().zip(&image).any(|(left, right)| {
                    left.pc != right.pc
                        || left.encoding != right.encoding
                        || left.instruction != right.instruction
                })
            {
                return Err(fault(
                    "one code artifact symbol was reused for different versions",
                ));
            }
        } else {
            artifacts.insert(version.artifact_symbol.clone(), image);
        }
    }
    Ok(artifacts)
}

fn csr_writer_fields(instruction: &PhysicalInstruction) -> Option<(u16, u8, u8, u8)> {
    if instruction.length_bytes != 4 || instruction.encoding & 0x7f != 0x73 {
        return None;
    }
    let word = instruction.encoding;
    Some((
        ((word >> 20) & 0x0fff) as u16,
        ((word >> 12) & 0x7) as u8,
        ((word >> 15) & 0x1f) as u8,
        ((word >> 7) & 0x1f) as u8,
    ))
}

fn csr_reader_fields(instruction: &PhysicalInstruction) -> Option<(u16, u8)> {
    let (csr, funct3, rs1_or_zimm, rd) = csr_writer_fields(instruction)?;
    // Accept only read-only `csrr rd, csr` (CSRRS rd, csr, x0) sites.
    (funct3 == 2 && rs1_or_zimm == 0 && rd != 0).then_some((csr, rd))
}

fn s19_trap_handler_baseline(
    instance_id: u64,
    hart_id: u32,
    disassembly: &str,
    tracer: &Tracer,
) -> Result<PhysicalS19TrapHandlerBaseline, DiffAnalysisError> {
    let entry_pc = symbol_address_from_disassembly(disassembly, "trap_handler")
        .ok_or_else(|| fault("S19 final ELF has no `trap_handler` symbol"))?;
    let mut instructions = Vec::new();
    let mut pc = entry_pc;
    let mret = loop {
        if instructions.len() >= 1024 {
            return Err(fault("S19 trap handler has no bounded entry-to-mret path"));
        }
        let (encoding, length_bytes) = tracer
            .encoding_for_pc(&pc)
            .ok_or_else(|| fault(format!("S19 trap handler has no final-ELF encoding at 0x{pc:x}")))?;
        let instruction = tracer
            .instruction_for_pc(&pc)
            .and_then(|instruction| instruction.parsed_disassembly.clone())
            .ok_or_else(|| fault(format!("S19 trap handler instruction at 0x{pc:x} cannot be decoded")))?;
        let physical = PhysicalInstruction {
            pc,
            encoding,
            length_bytes,
            instruction,
        };
        instructions.push(physical.clone());
        if encoding == 0x3020_0073 && length_bytes == 4 {
            break physical;
        }
        pc = pc
            .checked_add(u64::from(length_bytes))
            .ok_or_else(|| fault("S19 trap handler PC overflow before mret"))?;
    };

    let unique_writer = |csr: u16, zero: bool| -> Result<PhysicalInstruction, DiffAnalysisError> {
        let candidates = instructions
            .iter()
            .filter(|instruction| {
                let Some((observed_csr, funct3, rs1_or_zimm, rd)) =
                    csr_writer_fields(instruction)
                else {
                    return false;
                };
                if observed_csr != csr || rd != 0 {
                    return false;
                }
                if zero {
                    (funct3 == 1 || funct3 == 5) && rs1_or_zimm == 0
                } else {
                    funct3 == 1 && rs1_or_zimm != 0
                }
            })
            .cloned()
            .collect::<Vec<_>>();
        match candidates.as_slice() {
            [instruction] => Ok(instruction.clone()),
            [] => Err(fault(format!(
                "S19 final trap handler does not contain the required exact {} writer before mret",
                match csr {
                    0x341 => "mepc resume-PC",
                    0x342 => "mcause zero-baseline",
                    0x343 => "mtval zero-baseline",
                    _ => "trap-CSR",
                }
            ))),
            _ => Err(fault(format!(
                "S19 final trap handler contains {} ambiguous writers for CSR 0x{csr:03x}",
                candidates.len()
            ))),
        }
    };

    let unique_reader = |csr: u16| -> Result<PhysicalInstruction, DiffAnalysisError> {
        let candidates = instructions
            .iter()
            .filter(|instruction| {
                csr_reader_fields(instruction)
                    .is_some_and(|(observed_csr, _)| observed_csr == csr)
            })
            .cloned()
            .collect::<Vec<_>>();
        match candidates.as_slice() {
            [instruction] => Ok(instruction.clone()),
            [] => Err(fault(format!(
                "S19 final trap handler does not read required CSR 0x{csr:03x} before mret"
            ))),
            _ => Err(fault(format!(
                "S19 final trap handler contains {} ambiguous reads for CSR 0x{csr:03x}",
                candidates.len()
            ))),
        }
    };

    let mepc_entry_read = unique_reader(0x341)?;
    let mcause_entry_read = unique_reader(0x342)?;
    let mtval_entry_read = unique_reader(0x343)?;
    let mepc_resume_write = unique_writer(0x341, false)?;
    let mcause_zero_write = unique_writer(0x342, true)?;
    let mtval_zero_write = unique_writer(0x343, true)?;
    let mepc_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mepc_resume_write.pc)
        .ok_or_else(|| fault("S19 mepc writer escapes the final handler path"))?;
    let mcause_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mcause_zero_write.pc)
        .ok_or_else(|| fault("S19 mcause reset escapes the final handler path"))?;
    let mtval_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mtval_zero_write.pc)
        .ok_or_else(|| fault("S19 mtval reset escapes the final handler path"))?;
    let mepc_read_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mepc_entry_read.pc)
        .ok_or_else(|| fault("S19 mepc read escapes the final handler path"))?;
    let mcause_read_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mcause_entry_read.pc)
        .ok_or_else(|| fault("S19 mcause read escapes the final handler path"))?;
    let mtval_read_index = instructions
        .iter()
        .position(|instruction| instruction.pc == mtval_entry_read.pc)
        .ok_or_else(|| fault("S19 mtval read escapes the final handler path"))?;
    if !(mepc_read_index < mcause_read_index
        && mcause_read_index < mtval_read_index
        && mtval_read_index < mepc_index
        && mepc_index < mcause_index
        && mcause_index < mtval_index)
        || instructions.last().is_none_or(|instruction| instruction.pc != mret.pc)
    {
        return Err(fault(
            "S19 trap handler does not establish mepc, then clear mcause/mtval, before mret",
        ));
    }

    Ok(PhysicalS19TrapHandlerBaseline {
        instance_id,
        hart_id,
        entry_pc,
        instructions,
        mepc_entry_read,
        mcause_entry_read,
        mtval_entry_read,
        mepc_resume_write,
        mcause_zero_write,
        mtval_zero_write,
        mret,
    })
}

/// Build and persist all static sites even when execution never reaches them.
pub(crate) fn certify_fragment_physical_artifacts(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_dir: &Path,
) -> Result<BTreeMap<String, ProviderPhysicalManifest>, DiffAnalysisError> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    else {
        return Ok(BTreeMap::new());
    };
    if record.schema_version != 3 || record.hart_count != 2 || record.fragments.is_empty() {
        return Err(fault(
            "sealed address-role contract requires a nonempty schema 3 fragment plan with two harts",
        ));
    }
    let generator_request: FragmentProgramRequest = serde_json::from_str(&record.generator_request)
        .map_err(|error| fault(format!("sealed fragment generator request is invalid: {error}")))?;
    let address_register = super::fragment_runtime::validate_fragment_address_register_contract(
        testcase, record,
    )?;
    super::fragment_runtime::validate_runtime_fragment_typed_stream(testcase, record)
        .map_err(|error| fault(format!("sealed address-role source validation failed: {error}")))?;
    // C and compressed Zc subsets set IALIGN=16; without them the image
    // requires 32-bit instruction alignment. Local targets are separately
    // bound to exact sealed source sites below.
    let instruction_alignment_bytes = if generator_request
        .enabled_extensions
        .iter()
        .any(|extension| extension == "C" || extension.starts_with("Zc"))
    {
        2
    } else {
        4
    };
    let has_s19 = record.fragments.iter().any(|fragment| {
        fragment.kind == FragmentKind::OrderedShared
            && fragment.variant == "expected-page-fault"
    });
    let s19_randomization_requested = if has_s19 {
        let requested = generator_request.randomization == FragmentRandomization::On
            && generator_request.body_length_range.max > 0;
        if requested
            && !generator_request
                .execution_profile
                .system
                .as_ref()
                .is_some_and(|profile| profile.trap_csr_baseline_observable)
        {
            return Err(fault(
                "positive-budget randomized S19 has no provider-derived trap-CSR baseline capability",
            ));
        }
        requested
    } else {
        false
    };
    let isa = if record.xlen == XLen::X64 {
        ISABase::Rv64
    } else {
        ISABase::Rv32
    };
    let [object] = record.objects.as_slice() else {
        return Err(fault("expected one complete fragment data object"));
    };
    let mut providers = BTreeMap::new();
    for impl_ref in impl_order {
        let directory = pass_dir.join(impl_ref);
        let dump_path = directory.join("program.dump");
        let elf_path = directory.join("program.elf");
        let disassembly = std::fs::read_to_string(&dump_path).map_err(|error| {
            fault(format!(
                "{impl_ref}: linked disassembly is unavailable: {error}"
            ))
        })?;
        let s19_trap_handler_baselines = if s19_randomization_requested {
            let tracer = Tracer::new(&[], &dump_path, isa).map_err(|error| {
                fault(format!(
                    "{impl_ref}: cannot decode final ELF trap-handler instructions: {error}"
                ))
            })?;
            record
                .fragments
                .iter()
                .filter(|fragment| {
                    fragment.kind == FragmentKind::OrderedShared
                        && fragment.variant == "expected-page-fault"
                })
                .map(|fragment| {
                    let system = fragment.system.as_ref().ok_or_else(|| {
                        fault("positive-budget S19 instance has no sealed system trap record")
                    })?;
                    let [trap] = system.expected_traps.as_slice() else {
                        return Err(fault(
                            "positive-budget S19 instance must seal exactly one expected trap",
                        ));
                    };
                    s19_trap_handler_baseline(
                        fragment.instance_id,
                        trap.hart_id,
                        &disassembly,
                        &tracer,
                    )
                })
                .collect::<Result<Vec<_>, DiffAnalysisError>>()?
        } else {
            Vec::new()
        };
        let (data_base, data_end) = sync_data_section_range(&elf_path)
            .map_err(|error| fault(format!("{impl_ref}: {}: {error}", elf_path.display())))?
            .ok_or_else(|| {
                fault(format!(
                    "{impl_ref}: missing independently linked data section"
                ))
            })?;
        let elf_bytes = std::fs::read(&elf_path).map_err(|error| {
            fault(format!("{impl_ref}: cannot read final ELF image: {error}"))
        })?;
        let final_elf = PhysicalImageIdentity {
            path: "program.elf",
            size_bytes: elf_bytes.len(),
            fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
            fingerprint: stable_elf_fingerprint(&elf_bytes),
        };
        if object.object_id != FRAGMENT_DATA_SYMBOL
            || data_end.checked_sub(data_base) != Some(object.size_bytes)
            || object.size_bytes != record.initial_data.len() as u64
            || object.size_bytes == 0
            || object.alignment_bytes == 0
            || !object.alignment_bytes.is_power_of_two()
            || data_base % u64::from(object.alignment_bytes) != 0
            || symbol_address_from_disassembly(&disassembly, FRAGMENT_DATA_SYMBOL)
                .is_some_and(|symbol| symbol != data_base)
        {
            return Err(fault(format!(
                "{impl_ref}: ELF fragment data binding differs from the sealed object"
            )));
        }
        let typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| fault(format!("{impl_ref}: missing final per-hart typed source")))?;
        let typed_harts = typed.iter().map(|(hart, _)| *hart).collect::<BTreeSet<_>>();
        let declared_harts = (0..record.hart_count).collect::<BTreeSet<_>>();
        if typed_harts != declared_harts {
            return Err(fault(
                "final linked source does not contain exactly the declared harts",
            ));
        }
        let init_source_per_hart = (0..record.hart_count)
            .map(|hart_id| {
                let hart = testcase
                    .harts
                    .iter()
                    .find(|hart| hart.hart_id == hart_id)
                    .ok_or_else(|| fault(format!("missing INIT source for hart {hart_id}")))?;
                let sequences = typed
                    .iter()
                    .find(|(candidate_hart, _)| *candidate_hart == hart_id)
                    .map(|(_, sequences)| sequences)
                    .ok_or_else(|| fault(format!("missing typed source for hart {hart_id}")))?;
                Ok(sequences
                    .iter()
                    .take(hart.init.len())
                    .flat_map(|sequence| {
                        sequence
                            .pre_instructions
                            .iter()
                            .chain(std::iter::once(&sequence.instruction))
                            .chain(sequence.post_instructions.iter())
                    })
                    .map(ToString::to_string)
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>, DiffAnalysisError>>()?;
        let elf_verification =
            riscv_fuzz_toolchain::verify_fragment_manifest_against_elf_with_prefix(
                record,
                &init_source_per_hart,
                &dump_path,
                isa,
            )
            .map_err(|error| {
                fault(format!(
                    "{impl_ref}: final ELF fragment verification failed: {error}"
                ))
            })?;
        if !elf_verification.all_fragment_memory_effects_reconstructed {
            return Err(fault(format!(
                "{impl_ref}: final ELF verifier could not independently reconstruct all declared fragment byte effects ({} unsupported access row(s)); refusing to build a physical manifest",
                elf_verification.unsupported_fragment_memory_effect_row_count,
            )));
        }
        let verification_json =
            serde_json::to_vec_pretty(&elf_verification).map_err(|error| fault(error.to_string()))?;
        std::fs::write(directory.join("fragment_elf_verification.json"), verification_json)
            .map_err(|error| {
                fault(format!(
                    "{impl_ref}: cannot persist final ELF verification report: {error}"
                ))
            })?;
        let mut manifest = ProviderPhysicalManifest {
            schema_version: 8,
            isa_base: isa,
            final_elf,
            elf_verification,
            data_base,
            data_end,
            address_registers: vec![address_register],
            harts: BTreeMap::new(),
            protected_windows: Vec::new(),
            code_artifacts: BTreeMap::new(),
            code_versions: Vec::new(),
            v23_local_call_edges: Vec::new(),
            v31_local_indirect_call_cfgs: Vec::new(),
            s19_trap_handler_baselines,
        };
        let mut owners = BTreeSet::new();
        for (hart, sequences) in &typed {
            let begin = format!("cx_roi_begin_h{hart}:");
            let end = format!("cx_roi_end_h{hart}:");
            let tracer = Tracer::new_for_sequences_with_section_labels(
                sequences,
                &dump_path,
                &[(begin.as_str(), end.as_str())],
                isa,
            )
            .map_err(|error| {
                fault(format!(
                    "{impl_ref} hart {hart}: source/ELF mapping: {error}"
                ))
            })?;
            let input = flattened(sequences);
            let source = input
                .iter()
                .filter(|instruction| is_traceable_input_instruction(&instruction.to_string()))
                .copied()
                .collect::<Vec<_>>();
            if tracer.trace_inst_count() != source.len() {
                return Err(fault("static source ordinal mapping is incomplete"));
            }
            let program = testcase
                .harts
                .iter()
                .find(|program| program.hart_id == *hart)
                .ok_or_else(|| fault("missing hart program"))?;
            let init_count = flattened(&program.init)
                .into_iter()
                .filter(|instruction| is_traceable_input_instruction(&instruction.to_string()))
                .count();
            let mut bindings = BTreeMap::new();
            let mut expected_start = 0;
            for fragment in &record.fragments {
                let index = *hart as usize;
                let start = *fragment
                    .start_ordinals
                    .get(index)
                    .ok_or_else(|| fault("fragment lacks hart start ordinal"))?;
                let count = *fragment
                    .traceable_instructions
                    .get(index)
                    .ok_or_else(|| fault("fragment lacks hart instruction count"))?;
                let roles = fragment
                    .instruction_roles
                    .get(index)
                    .ok_or_else(|| fault("fragment lacks hart roles"))?;
                let seal = fragment
                    .seals
                    .get(index)
                    .ok_or_else(|| fault("fragment lacks hart seal"))?;
                let original = fragment
                    .instruction_manifest
                    .get(index)
                    .ok_or_else(|| fault("fragment lacks hart static source"))?
                    .iter()
                    .filter(|text| is_traceable_input_instruction(text))
                    .collect::<Vec<_>>();
                if start != expected_start
                    || count == 0
                    || roles.len() != count
                    || original.len() != count
                    || !(seal.init_end <= seal.body_start
                        && seal.body_start <= seal.body_end
                        && seal.body_end <= seal.end
                        && seal.end == count)
                {
                    return Err(fault(
                        "fragment source, roles, seals or contiguous ordinal range is malformed",
                    ));
                }
                expected_start = start
                    .checked_add(count)
                    .ok_or_else(|| fault("fragment ordinal overflow"))?;
                for local in 0..count {
                    let ordinal = init_count
                        .checked_add(start)
                        .and_then(|base| base.checked_add(local))
                        .ok_or_else(|| fault("fragment ordinal overflow"))?;
                    if source
                        .get(ordinal)
                        .is_none_or(|instruction| instruction.to_string() != *original[local])
                        || bindings
                            .insert(ordinal, (fragment.instance_id, roles[local]))
                            .is_some()
                    {
                        return Err(fault(
                            "sealed source differs from its final linked source identity",
                        ));
                    }
                }
            }
            let mut sites = BTreeMap::new();
            for (ordinal, instruction) in source.iter().enumerate() {
                let pcs = tracer
                    .get_pcs_for_trace_inst(ordinal)
                    .ok_or_else(|| fault("static source has no linked PC"))?;
                if pcs.is_empty() {
                    return Err(fault("static source expansion is empty"));
                }
                let binding = bindings.get(&ordinal).copied();
                let mut physical = Vec::with_capacity(pcs.len());
                for pc in pcs {
                    let (encoding, length_bytes) = tracer
                        .encoding_for_pc(pc)
                        .ok_or_else(|| fault("linked site lacks instruction bytes"))?;
                    let decoded = tracer
                        .instruction_for_pc(pc)
                        .and_then(|instruction| instruction.parsed_disassembly.clone())
                        .ok_or_else(|| {
                            fault(format!("cannot decode linked instruction at 0x{pc:x}"))
                        })?;
                    if !owners.insert(*pc)
                        || !(InstructionEncoding {
                            word: encoding,
                            size_bytes: length_bytes,
                        })
                        .is_well_formed()
                    {
                        return Err(fault(format!(
                            "PC 0x{pc:x} is reused or violates the sealed physical width"
                        )));
                    }
                    physical.push(PhysicalInstruction {
                        pc: *pc,
                        encoding,
                        length_bytes,
                        instruction: decoded,
                    });
                }
                if let Some((instance_id, role)) = binding
                    && matches!(
                        role,
                        FragmentInstructionRole::RandomBody
                            | FragmentInstructionRole::RequiredStep
                    )
                {
                    crate::fragment_runtime::validate_final_elf_slot_effect_support(
                        testcase,
                        impl_order,
                        role,
                        &physical,
                    )
                    .map_err(|reason| {
                        fault(format!(
                            "{impl_ref} hart {hart} fragment {instance_id} source {ordinal} ({instruction}) has unsupported final-ELF architectural effects: {reason}"
                        ))
                    })?;
                }
                sites.insert(
                    ordinal,
                    PhysicalSite {
                        source: (*instruction).clone(),
                        role: binding.map(|binding| binding.1),
                        instance_id: binding.map(|binding| binding.0),
                        instructions: physical,
                        branch_target: None,
                    },
                );
            }
            let mut labels = BTreeMap::new();
            let mut ordinal = 0;
            for instruction in input {
                if let RiscvInstruction::Pseudo(PseudoInstruction::Label { name }) = instruction {
                    if let Some(next) = sites
                        .get(&ordinal)
                        .and_then(|site| site.instructions.first())
                    {
                        if labels.insert(name.clone(), next.pc).is_some() {
                            return Err(fault("duplicate final program label"));
                        }
                    }
                }
                if is_traceable_input_instruction(&instruction.to_string()) {
                    ordinal += 1;
                }
            }
            let mut previous = None;
            for (&ordinal, site) in &mut sites {
                if ordinal < init_count {
                    continue;
                }
                if site.instance_id.is_some() {
                    site.branch_target = verify_expansion(
                        &site.source,
                        &site.instructions,
                        &labels,
                        data_base,
                        isa,
                    )?;
                }
                let first = site
                    .instructions
                    .first()
                    .ok_or_else(|| fault("empty physical site"))?;
                if site.instructions.windows(2).any(|pair| {
                    pair[0].pc.checked_add(u64::from(pair[0].length_bytes)) != Some(pair[1].pc)
                }) || previous.is_some_and(|end| end != first.pc)
                {
                    return Err(fault(
                        "final sites have an inserted instruction, gap or reordered expansion",
                    ));
                }
                previous = Some(end_pc(site)?);
            }
            for fragment in &record.fragments {
                let base = init_count + fragment.start_ordinals[*hart as usize];
                let seal = &fragment.seals[*hart as usize];
                manifest.v23_local_call_edges.extend(verify_v23_local_call_edges(
                    fragment,
                    *hart,
                    base,
                    &sites,
                    isa,
                    instruction_alignment_bytes,
                )?);
                manifest.v31_local_indirect_call_cfgs.extend(
                    verify_v31_local_indirect_call_cfgs(
                        fragment,
                        *hart,
                        base,
                        &sites,
                        isa,
                    )?,
                );
                for (kind, start, end) in [
                    ("INIT", 0, seal.init_end),
                    ("READY", seal.init_end, seal.body_start),
                    ("BODY", seal.body_start, seal.body_end),
                    ("DONE", seal.body_end, seal.end),
                ] {
                    if start == end {
                        continue;
                    }
                    let first = linked_site(&sites, base + start)?
                        .instructions
                        .first()
                        .ok_or_else(|| fault("protected window is empty"))?;
                    let last = linked_site(&sites, base + end - 1)?;
                    manifest.protected_windows.push(PhysicalWindow {
                        instance_id: fragment.instance_id,
                        hart_id: *hart,
                        kind: kind.into(),
                        source_start: base + start,
                        source_end: base + end,
                        pc_start: first.pc,
                        pc_end: end_pc(last)?,
                    });
                }
                for poll in fragment.polls.iter().filter(|poll| poll.hart_id == *hart) {
                    let load = &linked_site(
                        &sites,
                        base.checked_add(poll.load_ordinal)
                            .ok_or_else(|| fault("poll ordinal overflow"))?,
                    )?
                    .instructions;
                    let branch_site = linked_site(
                        &sites,
                        base.checked_add(poll.branch_ordinal)
                            .ok_or_else(|| fault("poll ordinal overflow"))?,
                    )?;
                    let branch = &branch_site.instructions;
                    if load.len() != 1
                        || branch.len() != 1
                        || load[0].pc.checked_add(4) != Some(branch[0].pc)
                        || branch_site.branch_target != Some(load[0].pc)
                    {
                        return Err(fault("poll's two protected machine instructions changed"));
                    }
                    manifest.protected_windows.push(PhysicalWindow {
                        instance_id: fragment.instance_id,
                        hart_id: *hart,
                        kind: "POLL".into(),
                        source_start: base + poll.load_ordinal,
                        source_end: base + poll.branch_ordinal + 1,
                        pc_start: load[0].pc,
                        pc_end: end_pc(branch_site)?,
                    });
                }
                for retry in fragment
                    .retries
                    .iter()
                    .filter(|retry| retry.hart_id == *hart)
                {
                    let lr = &linked_site(
                        &sites,
                        base.checked_add(retry.lr_ordinal)
                            .ok_or_else(|| fault("retry ordinal overflow"))?,
                    )?
                    .instructions;
                    let sc = &linked_site(
                        &sites,
                        base.checked_add(retry.sc_ordinal)
                            .ok_or_else(|| fault("retry ordinal overflow"))?,
                    )?
                    .instructions;
                    let branch_site = linked_site(
                        &sites,
                        base.checked_add(retry.branch_ordinal)
                            .ok_or_else(|| fault("retry ordinal overflow"))?,
                    )?;
                    let branch = &branch_site.instructions;
                    if lr.len() != 1
                        || sc.len() != 1
                        || branch.len() != 1
                        || lr[0].pc.checked_add(4) != Some(sc[0].pc)
                        || sc[0].pc.checked_add(4) != Some(branch[0].pc)
                        || branch_site.branch_target != Some(lr[0].pc)
                    {
                        return Err(fault("constrained LR/SC machine window changed"));
                    }
                    manifest.protected_windows.push(PhysicalWindow {
                        instance_id: fragment.instance_id,
                        hart_id: *hart,
                        kind: "CONSTRAINED_LRSC".into(),
                        source_start: base + retry.lr_ordinal,
                        source_end: base + retry.branch_ordinal + 1,
                        pc_start: lr[0].pc,
                        pc_end: end_pc(branch_site)?,
                    });
                }
            }
            manifest.harts.insert(*hart, sites);
        }
        let physical = Tracer::new(&[], &dump_path, isa)
            .map_err(|error| fault(format!("cannot inspect linked code artifacts: {error}")))?;
        manifest.code_artifacts = code_artifacts(record, &disassembly, &physical, isa, &owners)?;
        for fragment in &record.fragments {
            let Some(system) = &fragment.system else {
                continue;
            };
            for version in &system.code_versions {
                let slot_pc = data_base
                    .checked_add(version.slot_offset)
                    .ok_or_else(|| fault("installed code-version PC overflow"))?;
                if slot_pc
                    .checked_add(u64::from(version.size_bytes))
                    .is_none_or(|end| end > data_end)
                {
                    return Err(fault(
                        "installed code-version range escapes the fragment data object",
                    ));
                }
                let mut instructions = manifest
                    .code_artifacts
                    .get(&version.artifact_symbol)
                    .ok_or_else(|| fault("installed code version has no assembled artifact"))?
                    .clone();
                for (index, instruction) in instructions.iter_mut().enumerate() {
                    instruction.pc = slot_pc
                        .checked_add(index as u64 * 4)
                        .ok_or_else(|| fault("installed code-version PC overflow"))?;
                }
                manifest.code_versions.push(PhysicalCodeVersion {
                    instance_id: fragment.instance_id,
                    version: version.version,
                    execution_hart: version.execution_hart,
                    artifact_symbol: version.artifact_symbol.clone(),
                    slot_pc,
                    instructions,
                    restores_baseline: version.restores_baseline,
                });
            }
        }
        let json =
            serde_json::to_vec_pretty(&manifest).map_err(|error| fault(error.to_string()))?;
        std::fs::write(directory.join("fragment_physical_manifest.json"), json).map_err(
            |error| {
                fault(format!(
                    "{impl_ref}: cannot persist physical manifest: {error}"
                ))
            },
        )?;
        providers.insert(impl_ref.clone(), manifest);
    }
    Ok(providers)
}
