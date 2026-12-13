use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use riscv_fuzz_plugin_api::{IsaExtensions, SyncAtomicPmaDeclaration};

use crate::error::BuildElfError;
use crate::{
    mabi::mabi_from_extensions,
    march::{filter_extensions_for_gnu_assembler, march_from_extensions},
};

#[derive(Debug, Clone)]
pub struct ElfBuildResult {
    pub assembly_file: PathBuf,
    pub object_file: PathBuf,
    pub executable_file: PathBuf,
    pub disassembly_file: PathBuf,
}

/// Linked writable section that contains exact multi-hart payload and flags.
pub const SYNC_DATA_SECTION_NAME: &str = ".data.riscv_fuzz_sync";

/// Atomic operations found in the provider's final harness assembly.  This
/// is intentionally derived from the assembly that the provider is about to
/// link, so provider-only boot/barrier code is included in the same PMA check
/// as the generated exact capsule.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncAtomicAccessProfile {
    pub widths_bytes: BTreeSet<u8>,
    pub supports_lrsc: bool,
    pub supports_cas: bool,
    pub saw_atomic: bool,
    pub unknown_width: bool,
}

/// Infer the widths and atomic families from a rendered RISC-V assembly
/// program.  The generated harness emits canonical mnemonics such as
/// `amoadd.w.aq`, `lr.d`, `sc.w.rl`, and `amocas.d`; comments and assembler
/// directives are ignored.  An unknown atomic suffix is retained as a
/// fail-closed `unknown_width` result rather than being silently treated as a
/// supported access.
pub fn infer_sync_atomic_access_profile(assembly: &str) -> SyncAtomicAccessProfile {
    let mut profile = SyncAtomicAccessProfile::default();
    for source_line in assembly.lines() {
        let line = source_line
            .split_once('#')
            .map_or(source_line, |(line, _)| line);
        let mnemonic = line
            .trim()
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if mnemonic.is_empty() || mnemonic.starts_with('.') || mnemonic.ends_with(':') {
            continue;
        }
        let is_lrsc = mnemonic.starts_with("lr.") || mnemonic.starts_with("sc.");
        let is_amo = mnemonic.starts_with("amo");
        if !is_lrsc && !is_amo {
            continue;
        }
        profile.saw_atomic = true;
        profile.supports_lrsc |= is_lrsc;
        profile.supports_cas |= mnemonic.starts_with("amocas.");

        let width = mnemonic.split('.').find_map(|part| match part {
            "b" => Some(1),
            "h" => Some(2),
            "w" => Some(4),
            "d" => Some(8),
            _ => None,
        });
        if let Some(width) = width {
            profile.widths_bytes.insert(width);
        } else {
            profile.unknown_width = true;
        }
    }
    profile
}

/// Check the concrete ELF produced by a provider against its declared atomic
/// PMA.  Missing/malformed metadata, unsupported capabilities, and a sync
/// section outside the declaration are returned with the stable
/// `COMPARISON_ORACLE_UNSUPPORTED` marker so the diff layer can classify them
/// as a capability gap.  ELF I/O/format failures remain ordinary provider
/// execution failures.
pub fn validate_sync_atomic_pma_elf(
    elf_path: &Path,
    declaration: Option<&SyncAtomicPmaDeclaration>,
    required_widths: &BTreeSet<u8>,
    supports_lrsc: bool,
    supports_cas: bool,
) -> Result<(), String> {
    let section = sync_data_section_range(elf_path)
        .map_err(|error| format!("sync atomic PMA ELF inspection failed: {error}"))?;
    let declaration = declaration.ok_or_else(|| {
        "COMPARISON_ORACLE_UNSUPPORTED: provider has no sync_atomic_pma declaration".to_string()
    })?;
    if !declaration.is_well_formed() {
        return Err(
            "COMPARISON_ORACLE_UNSUPPORTED: provider sync_atomic_pma declaration is malformed"
                .to_string(),
        );
    }
    let (start, end) = section.ok_or_else(|| {
        "COMPARISON_ORACLE_UNSUPPORTED: linked ELF has no non-empty .data.riscv_fuzz_sync section"
            .to_string()
    })?;
    let size = end
        .checked_sub(start)
        .ok_or_else(|| "sync atomic PMA ELF section range is reversed".to_string())?;
    // Every exact capsule publishes progress through a 32-bit flag word,
    // independently of the payload operation width.
    let mut widths = required_widths.clone();
    widths.insert(4);
    for width in widths {
        if !declaration.covers(start, size, width) {
            return Err(format!(
                "COMPARISON_ORACLE_UNSUPPORTED: linked sync section [0x{start:x},0x{end:x}) is not covered by an atomic PMA range for {width}-byte accesses"
            ));
        }
    }
    if supports_lrsc && !declaration.supports_lrsc {
        return Err(
            "COMPARISON_ORACLE_UNSUPPORTED: provider declaration does not support LR/SC in the declared PMA domain"
                .to_string(),
        );
    }
    if supports_cas && !declaration.supports_cas {
        return Err(
            "COMPARISON_ORACLE_UNSUPPORTED: provider declaration does not support AMOCAS in the declared PMA domain"
                .to_string(),
        );
    }
    Ok(())
}

/// Return the linked virtual-address interval `[start, end)` of exact shared
/// state. A missing section is normal for a testcase without that state.
/// Malformed, empty, or ambiguous sections are errors so execution gates can
/// fail closed instead of silently treating invalid placement as absent.
pub fn sync_data_section_range(elf_path: &Path) -> Result<Option<(u64, u64)>, BuildElfError> {
    let bytes = fs::read(elf_path).map_err(|source| BuildElfError::ElfRead {
        path: elf_path.to_path_buf(),
        source,
    })?;
    parse_elf_section_range(&bytes, SYNC_DATA_SECTION_NAME.as_bytes()).map_err(|reason| {
        BuildElfError::ElfFormat {
            path: elf_path.to_path_buf(),
            reason,
        }
    })
}

fn parse_elf_section_range(bytes: &[u8], wanted: &[u8]) -> Result<Option<(u64, u64)>, String> {
    if bytes.get(..4) != Some(b"\x7fELF") {
        return Err("missing ELF magic".to_string());
    }
    if bytes.get(5) != Some(&1) {
        return Err("expected little-endian ELF".to_string());
    }
    if bytes.get(6) != Some(&1) {
        return Err("unsupported ELF identification version".to_string());
    }
    let (
        header_size,
        section_header_size,
        section_offset,
        entry_size_offset,
        count_offset,
        names_index_offset,
    ) = match bytes.get(4) {
        Some(1) => (52, 40, 32, 46, 48, 50),
        Some(2) => (64, 64, 40, 58, 60, 62),
        _ => return Err("unsupported ELF class".to_string()),
    };
    if bytes.len() < header_size {
        return Err("truncated ELF header".to_string());
    }
    let elf64 = header_size == 64;
    let section_offset = if elf64 {
        read_u64(bytes, section_offset)?
    } else {
        u64::from(read_u32(bytes, section_offset)?)
    };
    let entry_size = usize::from(read_u16(bytes, entry_size_offset)?);
    let count = usize::from(read_u16(bytes, count_offset)?);
    let names_index = usize::from(read_u16(bytes, names_index_offset)?);
    if entry_size < section_header_size || count == 0 || names_index == 0 || names_index >= count {
        return Err("unsupported or malformed ELF section-header table".to_string());
    }
    let table_size = count
        .checked_mul(entry_size)
        .ok_or("ELF section-header table size overflow")?;
    let table = read_bytes(bytes, section_offset, table_size)?;
    let header = |index: usize| &table[index * entry_size..index * entry_size + entry_size];
    let names_header = header(names_index);
    let (names_offset, names_size) = section_file_span(names_header, elf64)?;
    let names = read_bytes(bytes, names_offset, names_size)?;

    let mut result = None;
    for index in 0..count {
        let section = header(index);
        let name_offset = read_u32(section, 0)? as usize;
        let name_tail = names
            .get(name_offset..)
            .ok_or("ELF section name offset outside string table")?;
        let name_length = name_tail
            .iter()
            .position(|byte| *byte == 0)
            .ok_or("unterminated ELF section name")?;
        if &name_tail[..name_length] != wanted {
            continue;
        }
        if result.is_some() {
            return Err("duplicate exact shared-state ELF section".to_string());
        }
        let section_type = read_u32(section, 4)?;
        let (flags, address, size) = if elf64 {
            (
                read_u64(section, 8)?,
                read_u64(section, 16)?,
                read_u64(section, 32)?,
            )
        } else {
            (
                u64::from(read_u32(section, 8)?),
                u64::from(read_u32(section, 12)?),
                u64::from(read_u32(section, 20)?),
            )
        };
        if section_type != 1 || flags & 0x3 != 0x3 || size == 0 {
            return Err(
                "exact shared-state section must be nonempty writable allocated PROGBITS"
                    .to_string(),
            );
        }
        let end = address
            .checked_add(size)
            .ok_or("exact shared-state section address overflow")?;
        result = Some((address, end));
    }
    Ok(result)
}

fn section_file_span(section: &[u8], elf64: bool) -> Result<(u64, usize), String> {
    if elf64 {
        let size = read_u64(section, 32)?;
        Ok((
            read_u64(section, 24)?,
            usize::try_from(size).map_err(|_| "ELF string table too large")?,
        ))
    } else {
        Ok((
            u64::from(read_u32(section, 16)?),
            read_u32(section, 20)? as usize,
        ))
    }
}

fn read_bytes(bytes: &[u8], offset: u64, size: usize) -> Result<&[u8], String> {
    let start = usize::try_from(offset).map_err(|_| "ELF offset exceeds host address space")?;
    let end = start.checked_add(size).ok_or("ELF byte range overflow")?;
    bytes
        .get(start..end)
        .ok_or("ELF byte range outside file".to_string())
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = bytes
        .get(offset..offset + 2)
        .ok_or("truncated ELF field")?
        .try_into()
        .map_err(|_| "truncated ELF field")?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = bytes
        .get(offset..offset + 4)
        .ok_or("truncated ELF field")?
        .try_into()
        .map_err(|_| "truncated ELF field")?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = bytes
        .get(offset..offset + 8)
        .ok_or("truncated ELF field")?
        .try_into()
        .map_err(|_| "truncated ELF field")?;
    Ok(u64::from_le_bytes(bytes))
}

/// GCC's RISC-V driver can lag the colocated binutils assembler for extensions that do not
/// affect preprocessing. Preprocessing `.S` does not encode instructions, so remove only
/// extensions that the driver rejects there while retaining the exact full ISA for `as`.
/// This is tool routing, not dependency completion or an execution-capability change.
fn gcc_preprocessor_march(assembler_march: &str) -> String {
    const ASSEMBLER_ONLY_EXTENSIONS: &[&str] = &["smrnmi"];

    let mut parts = assembler_march.split('_');
    let base = parts.next().unwrap_or(assembler_march);
    // GCC 15 rejects the ratified Q ISA in `-march`, while the colocated binutils 2.45
    // assembler accepts and encodes it. Keep Q in the assembler ISA and omit it only from
    // this preprocessing-only driver invocation.
    let preprocessor_base = if let Some(single_letter_extensions) = base.strip_prefix("rv32") {
        format!("rv32{}", single_letter_extensions.replace('q', ""))
    } else if let Some(single_letter_extensions) = base.strip_prefix("rv64") {
        format!("rv64{}", single_letter_extensions.replace('q', ""))
    } else {
        base.to_string()
    };
    std::iter::once(preprocessor_base.as_str())
        .chain(parts.filter(|extension| !ASSEMBLER_ONLY_EXTENSIONS.contains(extension)))
        .collect::<Vec<_>>()
        .join("_")
}

pub fn build_elf_with_extensions<P: AsRef<std::path::Path>>(
    assembly_file: P,
    extensions: &IsaExtensions,
    linker_script_content: &str,
) -> Result<ElfBuildResult, BuildElfError> {
    // The testcase keeps the provider's full extension intersection for
    // execution and metadata, while the colocated GNU toolchain may not know
    // how to spell recent metadata-only extensions such as Zalasr. Keep that
    // distinction at the ELF boundary so the simulator can still receive its
    // full provider profile after the ordinary assembly has been built.
    let assembler_extensions = filter_extensions_for_gnu_assembler(extensions.clone());
    let march =
        march_from_extensions(&assembler_extensions)
            .map_err(|source| BuildElfError::MarchBuild { source })?;
    let mabi =
        mabi_from_extensions(&assembler_extensions)
            .map_err(|source| BuildElfError::MabiBuild { source })?;

    let tool_prefix = "riscv64-unknown-elf";

    let assembly_file_path = assembly_file.as_ref().to_path_buf();
    let linker_script_path = assembly_file_path.with_extension("ld");
    fs::write(&linker_script_path, linker_script_content).map_err(|source| {
        BuildElfError::LinkerScriptWrite {
            path: linker_script_path.clone(),
            source,
        }
    })?;

    let preprocessed_file: Result<PathBuf, BuildElfError> =
        if assembly_file_path.extension().is_some_and(|e| e == "S") {
            let preprocessed_path = assembly_file_path.with_extension("s");
            let preprocessor_march = gcc_preprocessor_march(&march);

            let gcc_cmd = format!("{}-gcc", tool_prefix);
            let mut cmd = Command::new(&gcc_cmd);
            cmd.arg(format!("-march={}", preprocessor_march));
            cmd.arg(format!("-mabi={}", mabi));
            cmd.arg("-E");
            cmd.arg(&assembly_file_path);
            cmd.arg("-o");
            cmd.arg(&preprocessed_path);

            execute_command(&mut cmd, &gcc_cmd, "preprocessing")?;
            Ok(preprocessed_path)
        } else {
            Ok(assembly_file_path.clone())
        };

    let input_for_assembler = preprocessed_file?;

    let object_file = assembly_file_path.with_extension("o");
    let as_cmd = format!("{}-as", tool_prefix);
    let mut cmd = Command::new(&as_cmd);
    cmd.arg(format!("-mabi={}", mabi));
    cmd.arg("-g")
        .arg("-o")
        .arg(&object_file)
        .arg(format!("-march={}", march))
        .arg(&input_for_assembler);

    execute_command(&mut cmd, &as_cmd, "assembling")?;

    let executable_file = assembly_file_path.with_extension("elf");
    let ld_cmd = format!("{}-ld", tool_prefix);
    let mut cmd = Command::new(&ld_cmd);
    cmd.arg("-o")
        .arg(&executable_file)
        .arg(&object_file)
        .arg("-T")
        .arg(linker_script_path);

    match extensions.isa_base() {
        riscv_fuzz_plugin_api::ISABase::Rv32 => cmd.arg("-m").arg("elf32lriscv"),
        riscv_fuzz_plugin_api::ISABase::Rv64 => cmd.arg("-m").arg("elf64lriscv"),
    };

    execute_command(&mut cmd, &ld_cmd, "linking")?;

    let disassembly_file = assembly_file_path.with_extension("dump");
    let objdump_cmd = format!("{}-objdump", tool_prefix);
    let mut cmd = Command::new(&objdump_cmd);
    cmd.arg("-d")
        .arg("-S")
        .arg(&executable_file)
        .arg("--disassembler-options=no-aliases,numeric");

    let output = execute_command(&mut cmd, &objdump_cmd, "disassembling")?;

    fs::write(&disassembly_file, output.stdout).map_err(|source| {
        BuildElfError::DisassemblyWrite {
            path: disassembly_file.clone(),
            source,
        }
    })?;

    if let Some((hart_count, instruction_count)) =
        crate::testcase_size::check_detected_linked_multihart_instruction_limit(
            &disassembly_file,
            crate::testcase_size::MULTIHART_TESTCASE_INSTRUCTION_LIMIT,
        )
        .map_err(|reason| BuildElfError::TestcaseSizeValidation { reason })?
    {
        log::info!(
            "Linked multi-hart testcase size: maximum {instruction_count}/{} machine instructions in one of {hart_count} hart ASM regions",
            crate::testcase_size::MULTIHART_TESTCASE_INSTRUCTION_LIMIT,
        );
    }

    Ok(ElfBuildResult {
        assembly_file: input_for_assembler,
        object_file,
        executable_file,
        disassembly_file,
    })
}

fn execute_command(
    cmd: &mut Command,
    command: &str,
    stage: &'static str,
) -> Result<std::process::Output, BuildElfError> {
    log::info!("Executing {} command: {:?}", stage, cmd);
    let output = cmd.output().map_err(|source| BuildElfError::CommandSpawn {
        stage,
        command: command.to_string(),
        source,
    })?;

    if output.status.success() {
        Ok(output)
    } else {
        let stderr = {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stderr_trimmed = stderr.trim();
            if stderr_trimmed.is_empty() {
                String::from_utf8_lossy(&output.stdout).trim().to_owned()
            } else {
                stderr_trimmed.to_owned()
            }
        };

        Err(BuildElfError::CommandFailure {
            stage,
            command: command.to_string(),
            stderr,
        })
    }
}

