use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use riscv_fuzz_plugin_api::{
    ISABase, PreparedExecution, PreparedHartSite, PreparedPhysicalInstruction,
};

use crate::{build_elf::ElfBuildResult, Tracer};

pub const PREPARED_IMAGE_FINGERPRINT_ALGORITHM: &str = "fnv1a64_over_exact_file_bytes";
pub const PREPARED_ELF_PROVIDER_HANDLE: &str = "riscv-fuzz-elf-prepared-v1";

pub fn exact_file_fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// Commit the linked image and its final physical source map. The caller
/// supplies tracers it has already built from that ELF; no simulator is
/// started by this helper.
pub fn commit_prepared_elf(
    core_id: impl Into<String>,
    isa_base: ISABase,
    run_root: &Path,
    build: &ElfBuildResult,
    tracers: &BTreeMap<u32, Tracer>,
) -> Result<PreparedExecution, String> {
    let image_path = build
        .executable_file
        .strip_prefix(run_root)
        .map_err(|_| "prepared ELF is outside the provider run root".to_string())?
        .to_path_buf();
    if image_path.is_absolute()
        || image_path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err("prepared ELF path escapes the provider run root".into());
    }
    let image_bytes = fs::read(&build.executable_file)
        .map_err(|error| format!("cannot read prepared ELF: {error}"))?;
    let mut hart_manifests = BTreeMap::new();
    for (hart_id, tracer) in tracers {
        let mut sites = Vec::with_capacity(tracer.trace_inst_count());
        for source_ordinal in 0..tracer.trace_inst_count() {
            let pcs = tracer
                .get_pcs_for_trace_inst(source_ordinal)
                .ok_or_else(|| {
                    format!(
                        "hart {hart_id} source ordinal {source_ordinal} has no linked PC"
                    )
                })?;
            if pcs.is_empty() {
                return Err(format!(
                    "hart {hart_id} source ordinal {source_ordinal} has an empty ELF mapping"
                ));
            }
            let first = tracer.instruction_for_pc(&pcs[0]).ok_or_else(|| {
                format!("hart {hart_id} source ordinal {source_ordinal} has no mapped source")
            })?;
            let source_instruction = first
                .source_instruction
                .as_ref()
                .or(first.parsed_disassembly.as_ref())
                .map(ToString::to_string)
                .ok_or_else(|| {
                    format!("hart {hart_id} source ordinal {source_ordinal} is not typed")
                })?;
            let mut physical_instructions = Vec::with_capacity(pcs.len());
            for pc in pcs {
                let (encoding, length_bytes) = tracer.encoding_for_pc(pc).ok_or_else(|| {
                    format!("hart {hart_id} PC 0x{pc:x} has no final encoding")
                })?;
                let instruction = tracer
                    .instruction_for_pc(pc)
                    .and_then(|instruction| instruction.parsed_disassembly.as_ref())
                    .map(ToString::to_string)
                    .ok_or_else(|| {
                        format!("hart {hart_id} PC 0x{pc:x} has no decoded final instruction")
                    })?;
                physical_instructions.push(PreparedPhysicalInstruction {
                    pc: *pc,
                    encoding,
                    length_bytes,
                    instruction,
                });
            }
            sites.push(PreparedHartSite {
                source_ordinal,
                source_instruction,
                physical_instructions,
            });
        }
        hart_manifests.insert(*hart_id, sites);
    }
    Ok(PreparedExecution {
        core_id: core_id.into(),
        isa_base,
        image_path,
        image_size_bytes: image_bytes.len(),
        image_fingerprint_algorithm: PREPARED_IMAGE_FINGERPRINT_ALGORITHM.into(),
        image_fingerprint: exact_file_fingerprint(&image_bytes),
        hart_manifests,
        provider_handle: PREPARED_ELF_PROVIDER_HANDLE.into(),
    })
}

/// Reopen the provider's already-built ELF sidecars after the prepare barrier.
/// This deliberately performs no assembler, linker, or objdump invocation.
pub fn open_committed_elf(
    run_root: &Path,
    prepared: &PreparedExecution,
) -> Result<ElfBuildResult, String> {
    if prepared.provider_handle != PREPARED_ELF_PROVIDER_HANDLE
        || prepared.image_path.is_absolute()
        || prepared
            .image_path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err("unsupported or unsafe prepared ELF handle".into());
    }
    let executable_file = run_root.join(&prepared.image_path);
    let image = fs::read(&executable_file)
        .map_err(|error| format!("cannot reopen committed ELF: {error}"))?;
    if image.len() != prepared.image_size_bytes
        || exact_file_fingerprint(&image) != prepared.image_fingerprint
    {
        return Err("committed ELF bytes changed after the image barrier".into());
    }
    let assembly_file = executable_file.with_extension("s");
    let object_file = executable_file.with_extension("o");
    let disassembly_file = executable_file.with_extension("dump");
    for sidecar in [&assembly_file, &object_file, &disassembly_file] {
        if !sidecar.is_file() {
            return Err(format!(
                "prepared ELF sidecar is missing: {}",
                sidecar.display()
            ));
        }
    }
    Ok(ElfBuildResult {
        assembly_file,
        object_file,
        executable_file,
        disassembly_file,
    })
}

pub fn prepared_image_path(build: &ElfBuildResult, run_root: &Path) -> Result<PathBuf, String> {
    build
        .executable_file
        .strip_prefix(run_root)
        .map(Path::to_path_buf)
        .map_err(|_| "prepared ELF is outside the provider run root".into())
}
