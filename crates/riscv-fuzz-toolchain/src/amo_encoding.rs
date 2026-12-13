use std::collections::{BTreeMap, BTreeSet};

use riscv_fuzz_plugin_api::ISABase;
use riscv_instruction::catalog_audit::{
    ISABase as CatalogIsaBase, Instruction, checked_in_instruction_catalog,
};
use riscv_instruction_types::{FragmentInstructionRole, FragmentPlanRecord};
use serde::{Deserialize, Serialize};

use crate::{
    trace_instruction::is_traceable_input_instruction,
    tracer::{FragmentElfLinkedSite, FragmentElfVerificationReport},
};

const ORDINARY_AMO_FUNCT5: [(u8, &str); 9] = [
    (0b00000, "amoadd"),
    (0b00001, "amoswap"),
    (0b00100, "amoxor"),
    (0b01000, "amoor"),
    (0b01100, "amoand"),
    (0b10000, "amomin"),
    (0b10100, "amomax"),
    (0b11000, "amominu"),
    (0b11100, "amomaxu"),
];

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalElfAmoEncodingReport {
    pub schema_version: u32,
    pub report_type: String,
    pub source_candidate_count: usize,
    pub catalog_verified_site_count: usize,
    pub random_body_catalog_verified_site_count: usize,
    pub excluded_candidate_count: usize,
    pub excluded_by_reason: BTreeMap<String, usize>,
    pub verified_sites: Vec<FinalElfAmoEncodingSite>,
    pub excluded_sites: Vec<ExcludedFinalElfAmoSite>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalElfAmoEncodingSite {
    pub logical_site_id: String,
    pub hart_id: usize,
    pub source_ordinal: usize,
    pub fragment_instance_id: u64,
    pub fragment_local_ordinal: usize,
    pub instruction_role: String,
    pub pc: u64,
    pub encoding: u32,
    pub mnemonic: String,
    pub linked_mnemonic: String,
    pub catalog_instruction_name: String,
    pub opcode: u8,
    pub funct5: u8,
    pub aq: bool,
    pub rl: bool,
    pub funct3: u8,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub memory_width_bytes: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludedFinalElfAmoSite {
    pub logical_site_id: String,
    pub hart_id: usize,
    pub source_ordinal: usize,
    pub fragment_instance_id: u64,
    pub fragment_local_ordinal: usize,
    pub source_instruction: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
struct ParsedAmoSource {
    mnemonic: String,
    rd: Option<u8>,
    rs1: Option<u8>,
    rs2: Option<u8>,
}

#[derive(Debug, Clone)]
struct DecodedAmoWord {
    mnemonic: String,
    opcode: u8,
    funct5: u8,
    aq: bool,
    rl: bool,
    funct3: u8,
    rd: u8,
    rs1: u8,
    rs2: u8,
    memory_width_bytes: u8,
}

/// Verify the ordinary RMW AMO subset represented by the sealed fragment
/// manifest. A site is counted only when the fragment's per-instruction role
/// and paired read/write access rows identify it uniquely, its typed source
/// and final disassembly agree, and one complete catalog encoding record
/// uniquely matches every fixed bit and explicit register field.
pub fn verify_fragment_amo_catalog_fields(
    record: &FragmentPlanRecord,
    prefix_source_per_hart: &[Vec<String>],
    linked_report: &FragmentElfVerificationReport,
    isa_base: ISABase,
) -> Result<FinalElfAmoEncodingReport, String> {
    if record.hart_count as usize != linked_report.hart_count
        || record.hart_programs.len() != linked_report.hart_count
        || (!prefix_source_per_hart.is_empty()
            && prefix_source_per_hart.len() != linked_report.hart_count)
    {
        return Err("AMO final-field verification requires matching plan, prefix, and linked hart counts".into());
    }
    if !prefix_source_per_hart.is_empty()
        && prefix_source_per_hart.len() != linked_report.hart_count
    {
        return Err("AMO final-field verification requires one source prefix per hart".into());
    }
    let prefix_lengths = (0..linked_report.hart_count)
        .map(|hart_id| {
            prefix_source_per_hart
                .get(hart_id)
                .into_iter()
                .flatten()
                .filter(|instruction| is_traceable_input_instruction(instruction))
                .count()
        })
        .collect::<Vec<_>>();
    let mut linked_by_ordinal = BTreeMap::new();
    for site in &linked_report.linked_sites {
        if linked_by_ordinal
            .insert((site.hart_id, site.source_ordinal), site)
            .is_some()
        {
            return Err(format!(
                "duplicate linked source ordinal h{}:{} prevents unique AMO mapping",
                site.hart_id, site.source_ordinal
            ));
        }
    }

    let mut output = FinalElfAmoEncodingReport {
        schema_version: 1,
        report_type: "final_elf_ordinary_amo_catalog_encoding_verification".to_string(),
        ..Default::default()
    };
    let catalog_base = match isa_base {
        ISABase::Rv32 => CatalogIsaBase::RV32,
        ISABase::Rv64 => CatalogIsaBase::RV64,
    };

    for (fragment_index, fragment) in record.fragments.iter().enumerate() {
        for hart_id in 0..linked_report.hart_count {
            let start = *fragment.start_ordinals.get(hart_id).ok_or_else(|| {
                format!("fragment {} has no hart {hart_id} start ordinal", fragment.instance_id)
            })?;
            let traceable_count = *fragment.traceable_instructions.get(hart_id).ok_or_else(|| {
                format!("fragment {} has no hart {hart_id} instruction count", fragment.instance_id)
            })?;
            let instructions = fragment
                .instruction_manifest
                .get(hart_id)
                .ok_or_else(|| format!("fragment {} lacks hart {hart_id} source manifest", fragment.instance_id))?
                .iter()
                .filter(|line| is_traceable_input_instruction(line))
                .collect::<Vec<_>>();
            let roles = fragment
                .instruction_roles
                .get(hart_id)
                .ok_or_else(|| format!("fragment {} lacks hart {hart_id} role manifest", fragment.instance_id))?;
            if instructions.len() != traceable_count || roles.len() != traceable_count {
                return Err(format!(
                    "fragment {} hart {hart_id} has inconsistent instruction/role metadata for AMO binding",
                    fragment.instance_id
                ));
            }

            for local_ordinal in 0..traceable_count {
                let source_ordinal = prefix_lengths[hart_id]
                    .checked_add(start)
                    .and_then(|value| value.checked_add(local_ordinal))
                    .ok_or_else(|| "prefix, fragment, and AMO source ordinal overflow".to_string())?;
                let site = linked_by_ordinal
                    .get(&(hart_id, source_ordinal))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "fragment {} AMO metadata source h{hart_id}:{source_ordinal} has no unique linked instruction site",
                            fragment.instance_id
                        )
                    })?;
                let manifest_source = instructions[local_ordinal].trim();
                if normalize_instruction_text(manifest_source)
                    != normalize_instruction_text(&site.source_instruction)
                {
                    let source_mnemonic = first_mnemonic(manifest_source);
                    if source_mnemonic.is_some_and(|mnemonic| mnemonic.starts_with("amo")) {
                        return Err(format!(
                            "fragment {} AMO manifest source '{}' differs from linked source '{}' at h{hart_id}:{source_ordinal}",
                            fragment.instance_id, manifest_source, site.source_instruction
                        ));
                    }
                }
                let source_for_decode = manifest_source;
                let mnemonic = first_mnemonic(source_for_decode).unwrap_or_default();
                if !mnemonic.starts_with("amo") {
                    continue;
                }
                output.source_candidate_count += 1;
                let Some(parsed) = parse_ordinary_amo_source(source_for_decode) else {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "source spelling is an alias, non-ordinary atomic operation, or ambiguous AMO form",
                    );
                    continue;
                };

                let role = roles[local_ordinal];
                if role != FragmentInstructionRole::RandomBody {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMO is not tagged as a randomized BODY instruction",
                    );
                    continue;
                }
                let seal = fragment.seals.get(hart_id).ok_or_else(|| {
                    format!("fragment {} lacks hart {hart_id} seal", fragment.instance_id)
                })?;
                if local_ordinal < seal.body_start || local_ordinal >= seal.body_end {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMO source is outside the sealed BODY interval",
                    );
                    continue;
                }

                let access_rows = fragment
                    .accesses
                    .iter()
                    .filter(|access| {
                        access.fragment_index == fragment_index
                            && access.hart_id as usize == hart_id
                            && access.traceable_ordinal == local_ordinal
                    })
                    .collect::<Vec<_>>();
                let dynamic_access_rows = fragment
                    .dynamic_accesses
                    .iter()
                    .filter(|access| {
                        access.fragment_index == fragment_index
                            && access.hart_id as usize == hart_id
                            && access.traceable_ordinal == local_ordinal
                    })
                    .count();
                if dynamic_access_rows != 0
                    || access_rows.len() != 2
                    || access_rows.iter().any(|access| access.poll)
                {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMO lacks exactly one static paired read/write access binding",
                    );
                    continue;
                }
                let reads = access_rows.iter().filter(|access| !access.write).collect::<Vec<_>>();
                let writes = access_rows.iter().filter(|access| access.write).collect::<Vec<_>>();
                if reads.len() != 1
                    || writes.len() != 1
                    || reads[0].object_id != writes[0].object_id
                    || reads[0].byte_offset != writes[0].byte_offset
                    || reads[0].width_bytes != writes[0].width_bytes
                {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMO access metadata is not one read and one write to the same byte range",
                    );
                    continue;
                }

                if site.machine_sites.len() != 1 {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMO source does not map to exactly one final machine instruction",
                    );
                    continue;
                }
                let machine = &site.machine_sites[0];
                let Some(decoded) = decode_ordinary_amo(machine.encoding, machine.byte_len, isa_base) else {
                    return Err(format!(
                        "fragment AMO source '{}' at {} does not map to a supported ordinary 32-bit AMO encoding 0x{:08x}/{}B",
                        site.source_instruction, site.logical_site_id, machine.encoding, machine.byte_len
                    ));
                };
                let (Some(rd), Some(rs1), Some(rs2)) = (parsed.rd, parsed.rs1, parsed.rs2) else {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "typed AMO operands are outside supported explicit GPR syntax",
                    );
                    continue;
                };
                if parsed.mnemonic != decoded.mnemonic
                    || rd != decoded.rd
                    || rs1 != decoded.rs1
                    || rs2 != decoded.rs2
                {
                    return Err(format!(
                        "fragment AMO typed source '{}' at {} disagrees with final raw fields: source mnemonic/rd/rs1/rs2={}/{}/{}/{}, raw={}/{}/{}/{} (0x{:08x})",
                        site.source_instruction,
                        site.logical_site_id,
                        parsed.mnemonic,
                        rd,
                        rs1,
                        rs2,
                        decoded.mnemonic,
                        decoded.rd,
                        decoded.rs1,
                        decoded.rs2,
                        machine.encoding
                    ));
                }
                if access_rows[0].width_bytes != decoded.memory_width_bytes {
                    return Err(format!(
                        "fragment AMO source '{}' at {} has {}-byte access metadata but raw funct3 encodes {} bytes",
                        site.source_instruction,
                        site.logical_site_id,
                        access_rows[0].width_bytes,
                        decoded.memory_width_bytes
                    ));
                }
                let linked_mnemonic = first_mnemonic(&machine.disassembly).unwrap_or_default();
                if linked_mnemonic != decoded.mnemonic {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "linked disassembly uses an alias or ambiguous AMO mnemonic spelling",
                    );
                    continue;
                }
                let catalog_matches = matching_catalog_records(machine.encoding, catalog_base);
                if catalog_matches.len() != 1 {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        if catalog_matches.is_empty() {
                            "final AMO encoding has no checked-in catalog record"
                        } else {
                            "final AMO encoding matches multiple checked-in catalog records"
                        },
                    );
                    continue;
                }
                let catalog = catalog_matches[0];
                if catalog.name != decoded.mnemonic {
                    return Err(format!(
                        "final AMO encoding at {} decodes as '{}' but its unique catalog record is '{}'",
                        site.logical_site_id, decoded.mnemonic, catalog.name
                    ));
                }
                if !amo_catalog_variables_are_complete(catalog, catalog_base) {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "unique AMO catalog record lacks an exact xs1/xs2/xd field map",
                    );
                    continue;
                }

                output.catalog_verified_site_count += 1;
                if role == FragmentInstructionRole::RandomBody {
                    output.random_body_catalog_verified_site_count += 1;
                }
                output.verified_sites.push(FinalElfAmoEncodingSite {
                    logical_site_id: site.logical_site_id.clone(),
                    hart_id,
                    source_ordinal,
                    fragment_instance_id: fragment.instance_id,
                    fragment_local_ordinal: local_ordinal,
                    instruction_role: format!("{role:?}"),
                    pc: machine.pc,
                    encoding: machine.encoding,
                    mnemonic: decoded.mnemonic.to_string(),
                    linked_mnemonic: linked_mnemonic.to_string(),
                    catalog_instruction_name: catalog.name.clone(),
                    opcode: decoded.opcode,
                    funct5: decoded.funct5,
                    aq: decoded.aq,
                    rl: decoded.rl,
                    funct3: decoded.funct3,
                    rd: decoded.rd,
                    rs1: decoded.rs1,
                    rs2: decoded.rs2,
                    memory_width_bytes: decoded.memory_width_bytes,
                });
            }
        }
    }
    output.excluded_candidate_count = output.excluded_sites.len();
    Ok(output)
}

fn exclude(
    report: &mut FinalElfAmoEncodingReport,
    linked: &FragmentElfLinkedSite,
    instance_id: u64,
    local_ordinal: usize,
    reason: &'static str,
) {
    *report
        .excluded_by_reason
        .entry(reason.to_string())
        .or_default() += 1;
    report.excluded_sites.push(ExcludedFinalElfAmoSite {
        logical_site_id: linked.logical_site_id.clone(),
        hart_id: linked.hart_id,
        source_ordinal: linked.source_ordinal,
        fragment_instance_id: instance_id,
        fragment_local_ordinal: local_ordinal,
        source_instruction: linked.source_instruction.clone(),
        reason: reason.to_string(),
    });
}

fn parse_ordinary_amo_source(source: &str) -> Option<ParsedAmoSource> {
    let mut words = source.split_whitespace();
    let mnemonic = words.next()?.to_ascii_lowercase();
    let canonical_mnemonic = ordinary_amo_name(&mnemonic)?;
    let operands = words.collect::<Vec<_>>().join(" ");
    let operands = operands.split(',').map(str::trim).collect::<Vec<_>>();
    if operands.len() != 3 {
        return Some(ParsedAmoSource {
            mnemonic: canonical_mnemonic,
            rd: None,
            rs1: None,
            rs2: None,
        });
    }
    let address = operands[2].trim();
    let rs1_text = address
        .strip_prefix('(')
        .and_then(|text| text.strip_suffix(')'))
        .or_else(|| {
            let open = address.rfind('(')?;
            let displacement = address[..open].trim();
            (displacement == "0" || displacement == "").then(|| {
                address[open + 1..].trim_end_matches(')').trim()
            })
        });
    Some(ParsedAmoSource {
        mnemonic: canonical_mnemonic,
        rd: parse_gpr(operands[0]),
        rs2: parse_gpr(operands[1]),
        rs1: rs1_text.and_then(parse_gpr),
    })
}

fn ordinary_amo_name(mnemonic: &str) -> Option<String> {
    let (base, suffix) = mnemonic.split_once('.')?;
    if !ORDINARY_AMO_FUNCT5.iter().any(|(_, candidate)| *candidate == base) {
        return None;
    }
    let suffix_parts = suffix.split('.').collect::<Vec<_>>();
    let width = suffix_parts.first().copied()?;
    if !matches!(width, "b" | "h" | "w" | "d") {
        return None;
    }
    if suffix_parts.len() > 2
        || suffix_parts.get(1).is_some_and(|order| !matches!(*order, "aq" | "rl" | "aqrl"))
    {
        return None;
    }
    let width = suffix_parts[0];
    if !matches!(width, "b" | "h" | "w" | "d") {
        return None;
    }
    let order = suffix_parts.get(1).copied().unwrap_or("");
    Some(match order {
        "" => format!("{base}.{width}"),
        "aq" | "rl" | "aqrl" => format!("{base}.{width}.{order}"),
        _ => return None,
    })
}

fn decode_ordinary_amo(word: u32, byte_len: u8, isa_base: ISABase) -> Option<DecodedAmoWord> {
    if byte_len != 4 || word & 0x7f != 0x2f {
        return None;
    }
    let funct5 = ((word >> 27) & 0x1f) as u8;
    let base = ORDINARY_AMO_FUNCT5
        .iter()
        .find_map(|(value, name)| (*value == funct5).then_some(*name))?;
    let funct3 = ((word >> 12) & 0x7) as u8;
    let memory_width_bytes = match funct3 {
        0 => 1,
        1 => 2,
        2 => 4,
        3 if isa_base == ISABase::Rv64 => 8,
        _ => return None,
    };
    let aq = (word >> 26) & 1 != 0;
    let rl = (word >> 25) & 1 != 0;
    let suffix = match (aq, rl) {
        (true, true) => ".aqrl",
        (true, false) => ".aq",
        (false, true) => ".rl",
        (false, false) => "",
    };
    let width_suffix = match memory_width_bytes {
        1 => "b",
        2 => "h",
        4 => "w",
        8 => "d",
        _ => return None,
    };
    let full_mnemonic = format!("{base}.{width_suffix}{suffix}");
    let mnemonic = full_mnemonic;
    Some(DecodedAmoWord {
        mnemonic,
        opcode: (word & 0x7f) as u8,
        funct5,
        aq,
        rl,
        funct3,
        rd: ((word >> 7) & 0x1f) as u8,
        rs1: ((word >> 15) & 0x1f) as u8,
        rs2: ((word >> 20) & 0x1f) as u8,
        memory_width_bytes,
    })
}

fn matching_catalog_records(
    word: u32,
    isa_base: CatalogIsaBase,
) -> Vec<&'static Instruction> {
    checked_in_instruction_catalog()
        .iter()
        .filter(|instruction| instruction.isa_bases.contains(&isa_base))
        .filter(|instruction| {
            instruction
                .encoding
                .as_ref()
                .and_then(|encoding| encoding.form_for(isa_base))
                .is_some_and(|form| encoding_pattern_matches(&form.match_pattern, word))
        })
        .collect()
}

fn encoding_pattern_matches(pattern: &str, word: u32) -> bool {
    if pattern.len() != 32 {
        return false;
    }
    pattern.bytes().enumerate().all(|(index, byte)| {
        let bit = (word >> (31 - index)) & 1;
        match byte {
            b'0' => bit == 0,
            b'1' => bit == 1,
            b'-' => true,
            _ => false,
        }
    })
}

fn amo_catalog_variables_are_complete(instruction: &Instruction, isa_base: CatalogIsaBase) -> bool {
    let Some(form) = instruction
        .encoding
        .as_ref()
        .and_then(|encoding| encoding.form_for(isa_base))
    else {
        return false;
    };
    let Some(variables) = form.variables.as_ref() else {
        return false;
    };
    if variables.len() != 3 || variables.iter().any(|variable| variable.alias.is_some()) {
        return false;
    }
    let mut fields = BTreeSet::new();
    for variable in variables {
        if !fields.insert((variable.name.as_str(), variable.location.as_str())) {
            return false;
        }
    }
    fields.contains(&("xd", "11-7"))
        && fields.contains(&("xs1", "19-15"))
        && fields.contains(&("xs2", "24-20"))
        && form
            .match_pattern
            .bytes()
            .enumerate()
            .all(|(index, byte)| {
                let bit = 31 - index;
                let variable = matches!(bit, 7..=11 | 15..=19 | 20..=24);
                if variable { byte == b'-' } else { byte != b'-' }
            })
}

fn parse_gpr(text: &str) -> Option<u8> {
    let text = text.trim().to_ascii_lowercase();
    if let Some(index) = text.strip_prefix('x') {
        return index.parse::<u8>().ok().filter(|value| *value < 32);
    }
    Some(match text.as_str() {
        "zero" => 0,
        "ra" => 1,
        "sp" => 2,
        "gp" => 3,
        "tp" => 4,
        "t0" => 5,
        "t1" => 6,
        "t2" => 7,
        "s0" | "fp" => 8,
        "s1" => 9,
        "a0" => 10,
        "a1" => 11,
        "a2" => 12,
        "a3" => 13,
        "a4" => 14,
        "a5" => 15,
        "a6" => 16,
        "a7" => 17,
        "s2" => 18,
        "s3" => 19,
        "s4" => 20,
        "s5" => 21,
        "s6" => 22,
        "s7" => 23,
        "s8" => 24,
        "s9" => 25,
        "s10" => 26,
        "s11" => 27,
        "t3" => 28,
        "t4" => 29,
        "t5" => 30,
        "t6" => 31,
        _ => return None,
    })
}

fn first_mnemonic(instruction: &str) -> Option<String> {
    instruction
        .split_whitespace()
        .next()
        .map(|mnemonic| mnemonic.trim().to_ascii_lowercase())
}

fn normalize_instruction_text(instruction: &str) -> String {
    instruction.split_whitespace().collect::<Vec<_>>().join(" ")
}
