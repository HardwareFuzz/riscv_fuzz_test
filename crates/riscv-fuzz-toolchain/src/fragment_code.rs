//! Assemble dormant multi-hart code-patch versions with the configured GNU
//! RISC-V toolchain. The fragment generator supplies typed instructions; this
//! adapter records their real bytes and toolchain identity without encoding
//! any instruction itself.

use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_instruction::{
    AsmDecodeWithContext, RiscvInstruction,
    fragments::{FragmentCodeEncoding, FragmentProgramRequest},
};
use riscv_instruction_types::{FRAGMENT_CODE_SLOT_MAX_BYTES, FRAGMENT_CODE_SLOT_MIN_BYTES, XLen};

use crate::{build_elf::build_elf_with_extensions, tracer::Tracer};

static NEXT_SCRATCH_ID: AtomicU64 = AtomicU64::new(0);

const SYMBOL: &str = "riscv_fragment_code_version";
const LINKER_SCRIPT: &str = "SECTIONS { . = 0x10000; .text : { *(.text*) } }";
const MIN_VERSION_WORDS: usize = (FRAGMENT_CODE_SLOT_MIN_BYTES / 4) as usize;
const MAX_VERSION_WORDS: usize = (FRAGMENT_CODE_SLOT_MAX_BYTES / 4) as usize;

#[derive(Debug, thiserror::Error)]
pub enum FragmentCodeArtifactError {
    #[error("could not create scratch directory: {0}")]
    Scratch(std::io::Error),
    #[error("could not write typed code-version assembly: {0}")]
    Source(std::io::Error),
    #[error("configured RISC-V toolchain could not assemble the code version: {0}")]
    Assemble(String),
    #[error("configured RISC-V assembler identity is unavailable: {0}")]
    ToolchainIdentity(std::io::Error),
    #[error("assembled code version has no complete ELF-backed instruction identity: {0}")]
    Encoding(String),
}

struct ScratchDirectory(PathBuf);

impl Drop for ScratchDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Use the library's typed instruction builder, then the repository's fixed
/// assembler/linker/objdump pipeline to make two exact eight-byte artifacts.
///
/// The returned records are suitable for `FragmentCodeSlotProfile.versions`.
/// The caller remains responsible for binding the resulting slot to the
/// provider's executable/writable mapping and for persisting these records in
/// the request. Unsupported assembler syntax or missing physical evidence is
/// an error; no fallback word encoder is used.
pub fn assemble_fragment_code_versions(
    registers: riscv_instruction::fragments::FragmentRegisters,
    old_immediate: i16,
    new_immediate: i16,
    extensions: &IsaExtensions,
) -> Result<Vec<FragmentCodeEncoding>, FragmentCodeArtifactError> {
    assemble_fragment_code_versions_for_size(registers, old_immediate, new_immediate, 8, extensions)
}

/// Assemble the fixed baseline/alternate versions for a provider-attested
/// code-slot size. The final JALR remains at the same offset in both versions;
/// larger slots use the typed builder's deterministic NOP padding.
pub fn assemble_fragment_code_versions_for_size(
    registers: riscv_instruction::fragments::FragmentRegisters,
    old_immediate: i16,
    new_immediate: i16,
    size_bytes: u32,
    extensions: &IsaExtensions,
) -> Result<Vec<FragmentCodeEncoding>, FragmentCodeArtifactError> {
    let xlen = match extensions.isa_base() {
        riscv_fuzz_plugin_api::ISABase::Rv32 => XLen::X32,
        riscv_fuzz_plugin_api::ISABase::Rv64 => XLen::X64,
    };
    let versions = riscv_instruction::fragments::code_patch_version_instructions_for_size(
        registers,
        old_immediate,
        new_immediate,
        size_bytes,
        xlen,
    )
    .map_err(|error| FragmentCodeArtifactError::Encoding(error.to_string()))?;
    assemble_typed_versions(&versions, extensions)
}

/// Assemble request-seeded bounded ALU chains plus the fixed return in each
/// equal-length code version. `None` means the positive-budget request has no
/// supported binary integer ALU operation or cannot fit at least two budgeted
/// operations; callers must reject the candidate with a reason rather than
/// substituting the fixed legacy capsule.
pub fn assemble_randomized_fragment_code_versions(
    request: &FragmentProgramRequest,
    seed: u64,
    extensions: &IsaExtensions,
) -> Result<Option<Vec<FragmentCodeEncoding>>, FragmentCodeArtifactError> {
    let Some(versions) =
        riscv_instruction::fragments::randomized_code_patch_version_instructions(request, seed)
            .map_err(|error| FragmentCodeArtifactError::Encoding(error.to_string()))?
    else {
        return Ok(None);
    };
    assemble_typed_versions(&versions, extensions).map(Some)
}

/// Independently rebuild persisted typed code sources with the configured
/// assembler. This is used when replaying an already randomized S17 profile;
/// the profile's bytes are accepted only if the current toolchain reproduces
/// the same source-linked instruction identities.
pub fn reassemble_fragment_code_versions_from_sources(
    versions: &[Vec<String>],
    extensions: &IsaExtensions,
) -> Result<Vec<FragmentCodeEncoding>, FragmentCodeArtifactError> {
    if versions.len() != 2
        || versions
            .iter()
            .any(|version| !(MIN_VERSION_WORDS..=MAX_VERSION_WORDS).contains(&version.len()))
        || versions[0].len() != versions[1].len()
    {
        return Err(FragmentCodeArtifactError::Encoding(
            "S17 code sources must contain two equal-length bounded word-aligned versions".into(),
        ));
    }
    let fingerprint = toolchain_fingerprint(extensions)?;
    versions
        .iter()
        .map(|instructions| assemble_one_version_sources(instructions, extensions, &fingerprint))
        .collect()
}

fn assemble_typed_versions(
    versions: &[Vec<RiscvInstruction>; 2],
    extensions: &IsaExtensions,
) -> Result<Vec<FragmentCodeEncoding>, FragmentCodeArtifactError> {
    if versions[0].len() != versions[1].len()
        || !(MIN_VERSION_WORDS..=MAX_VERSION_WORDS).contains(&versions[0].len())
    {
        return Err(FragmentCodeArtifactError::Encoding(
            "S17 typed code versions must have one shared bounded slot size".into(),
        ));
    }
    let fingerprint = toolchain_fingerprint(extensions)?;
    versions
        .iter()
        .map(|instructions| {
            let rendered = instructions
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            assemble_one_version_sources(&rendered, extensions, &fingerprint)
        })
        .collect()
}

fn toolchain_fingerprint(extensions: &IsaExtensions) -> Result<String, FragmentCodeArtifactError> {
    let toolchain_identity =
        assembler_identity().map_err(FragmentCodeArtifactError::ToolchainIdentity)?;
    Ok(format!(
        "{}; target-march={}",
        toolchain_identity.trim(),
        crate::march::march_from_extensions(extensions)
            .map_err(|error| FragmentCodeArtifactError::Assemble(error.to_string()))?
    ))
}

fn assemble_one_version_sources(
    instructions: &[String],
    extensions: &IsaExtensions,
    fingerprint: &str,
) -> Result<FragmentCodeEncoding, FragmentCodeArtifactError> {
    if !(MIN_VERSION_WORDS..=MAX_VERSION_WORDS).contains(&instructions.len()) {
        return Err(FragmentCodeArtifactError::Encoding(format!(
            "S17 code version has {} source instructions; expected 2 to 16 fixed-width words",
            instructions.len()
        )));
    }
    let context = match extensions.isa_base() {
        riscv_fuzz_plugin_api::ISABase::Rv32 => riscv_instruction_types::IsaDecodeContext::RV32,
        riscv_fuzz_plugin_api::ISABase::Rv64 => riscv_instruction_types::IsaDecodeContext::RV64,
    };
    for source in instructions {
        let typed =
            RiscvInstruction::decode_asm_with_context(source, context).map_err(|error| {
                FragmentCodeArtifactError::Encoding(format!(
                    "S17 source is not one typed architectural instruction: {error}"
                ))
            })?;
        if source.lines().count() != 1
            || typed.to_string() != *source
            || matches!(typed, RiscvInstruction::Pseudo(_))
        {
            return Err(FragmentCodeArtifactError::Encoding(
                "S17 source must be one canonical non-pseudo instruction per word".into(),
            ));
        }
    }
    let scratch = create_scratch().map_err(FragmentCodeArtifactError::Scratch)?;
    let assembly = scratch.0.join("code.S");
    let body = instructions.join("\n    ");
    let source = format!(
        ".option push\n.option norvc\n.option norelax\n.section .text,\"ax\"\n.globl {SYMBOL}\n{SYMBOL}:\n    {body}\n.option pop\n"
    );
    fs::write(&assembly, source).map_err(FragmentCodeArtifactError::Source)?;
    let built = build_elf_with_extensions(&assembly, extensions, LINKER_SCRIPT)
        .map_err(|error| FragmentCodeArtifactError::Assemble(error.to_string()))?;
    let disassembly =
        fs::read_to_string(&built.disassembly_file).map_err(FragmentCodeArtifactError::Source)?;
    let start =
        crate::tracer::symbol_address_from_disassembly(&disassembly, SYMBOL).ok_or_else(|| {
            FragmentCodeArtifactError::Encoding("version label was stripped from objdump".into())
        })?;
    let tracer = Tracer::new(&[], &built.disassembly_file, extensions.isa_base())
        .map_err(|error| FragmentCodeArtifactError::Encoding(error.to_string()))?;
    if !tracer.has_elf_encodings() {
        return Err(FragmentCodeArtifactError::Encoding(
            "objdump supplied no ELF instruction encodings".into(),
        ));
    }
    let mut bytes = Vec::with_capacity(instructions.len() * 4);
    for (index, _) in instructions.iter().enumerate() {
        let pc = start
            .checked_add((index as u64).checked_mul(4).ok_or_else(|| {
                FragmentCodeArtifactError::Encoding("version instruction PC overflow".into())
            })?)
            .ok_or_else(|| {
                FragmentCodeArtifactError::Encoding("version instruction PC overflow".into())
            })?;
        let (word, size) = tracer.encoding_for_pc(&pc).ok_or_else(|| {
            FragmentCodeArtifactError::Encoding(format!(
                "no machine encoding is present at version PC 0x{pc:x}"
            ))
        })?;
        if size != 4 {
            return Err(FragmentCodeArtifactError::Encoding(format!(
                "code version instruction at 0x{pc:x} occupies {size} bytes; expected 4"
            )));
        }
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    if bytes.len() != instructions.len() * 4 {
        return Err(FragmentCodeArtifactError::Encoding(format!(
            "assembled version has {} bytes, expected {}",
            bytes.len(),
            instructions.len() * 4
        )));
    }
    Ok(FragmentCodeEncoding {
        instructions: instructions.to_vec(),
        bytes,
        toolchain_fingerprint: fingerprint.to_string(),
    })
}

fn create_scratch() -> Result<ScratchDirectory, std::io::Error> {
    let base = std::env::temp_dir();
    for _ in 0..64 {
        let id = NEXT_SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("riscv-fragment-code-{}-{id}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(ScratchDirectory(path)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not reserve a unique code-version scratch directory",
    ))
}

fn assembler_identity() -> Result<String, std::io::Error> {
    let output = Command::new("riscv64-unknown-elf-as")
        .arg("--version")
        .output()?;
    if !output.status.success() {
        return Err(std::io::Error::other(format!(
            "assembler --version exited with {}",
            output.status
        )));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.lines().next().unwrap_or_default();
    if first.trim().is_empty() {
        return Err(std::io::Error::other(
            "assembler --version returned no identity",
        ));
    }
    Ok(first.to_string())
}
