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

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalElfZacasEncodingReport {
    pub schema_version: u32,
    pub report_type: String,
    pub direct_source_candidate_count: usize,
    pub catalog_verified_site_count: usize,
    pub random_body_catalog_verified_site_count: usize,
    pub excluded_candidate_count: usize,
    pub excluded_by_reason: BTreeMap<String, usize>,
    pub verified_sites: Vec<FinalElfZacasEncodingSite>,
    pub excluded_sites: Vec<ExcludedFinalElfZacasSite>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalElfZacasEncodingSite {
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
pub struct ExcludedFinalElfZacasSite {
    pub logical_site_id: String,
    pub hart_id: usize,
    pub source_ordinal: usize,
    pub fragment_instance_id: u64,
    pub fragment_local_ordinal: usize,
    pub source_instruction: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedAmocas {
    mnemonic: String,
    rd: Option<u8>,
    rs1: Option<u8>,
    rs2: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodedAmocas {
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

/// Decode only direct AMOCAS.W/D encodings in a sealed randomized BODY and
/// bind their raw fields to the sealed source, linked disassembly, and exactly
/// one checked-in Zacas catalog row. This is encoding evidence only: it does
/// not establish operand legality, CAS success/failure, ordering, or runtime
/// memory/register semantics.
pub fn verify_fragment_zacas_catalog_fields(
    record: &FragmentPlanRecord,
    prefix_source_per_hart: &[Vec<String>],
    linked_report: &FragmentElfVerificationReport,
    isa_base: ISABase,
) -> Result<FinalElfZacasEncodingReport, String> {
    if record.hart_count as usize != linked_report.hart_count
        || record.hart_programs.len() != linked_report.hart_count
        || (!prefix_source_per_hart.is_empty()
            && prefix_source_per_hart.len() != linked_report.hart_count)
    {
        return Err(
            "Zacas final-field verification requires matching plan, prefix, and linked hart counts"
                .into(),
        );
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
                "duplicate linked source ordinal h{}:{} prevents unique Zacas mapping",
                site.hart_id, site.source_ordinal
            ));
        }
    }

    let catalog_base = match isa_base {
        ISABase::Rv32 => CatalogIsaBase::RV32,
        ISABase::Rv64 => CatalogIsaBase::RV64,
    };
    let mut output = FinalElfZacasEncodingReport {
        schema_version: 1,
        report_type: "final_elf_zacas_amocas_catalog_encoding_verification".into(),
        ..Default::default()
    };

    for (fragment_index, fragment) in record.fragments.iter().enumerate() {
        for hart_id in 0..linked_report.hart_count {
            let start = *fragment.start_ordinals.get(hart_id).ok_or_else(|| {
                format!(
                    "fragment {} has no hart {hart_id} start ordinal",
                    fragment.instance_id
                )
            })?;
            let traceable_count = *fragment.traceable_instructions.get(hart_id).ok_or_else(|| {
                format!(
                    "fragment {} has no hart {hart_id} instruction count",
                    fragment.instance_id
                )
            })?;
            let instructions = fragment
                .instruction_manifest
                .get(hart_id)
                .ok_or_else(|| {
                    format!(
                        "fragment {} lacks hart {hart_id} source manifest",
                        fragment.instance_id
                    )
                })?
                .iter()
                .filter(|line| is_traceable_input_instruction(line))
                .collect::<Vec<_>>();
            let roles = fragment.instruction_roles.get(hart_id).ok_or_else(|| {
                format!(
                    "fragment {} lacks hart {hart_id} role manifest",
                    fragment.instance_id
                )
            })?;
            if instructions.len() != traceable_count || roles.len() != traceable_count {
                return Err(format!(
                    "fragment {} hart {hart_id} has inconsistent instruction/role metadata for Zacas binding",
                    fragment.instance_id
                ));
            }

            for local_ordinal in 0..traceable_count {
                let source_ordinal = prefix_lengths[hart_id]
                    .checked_add(start)
                    .and_then(|value| value.checked_add(local_ordinal))
                    .ok_or_else(|| "prefix, fragment, and Zacas source ordinal overflow".to_string())?;
                let site = linked_by_ordinal
                    .get(&(hart_id, source_ordinal))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "fragment {} Zacas metadata source h{hart_id}:{source_ordinal} has no unique linked instruction site",
                            fragment.instance_id
                        )
                    })?;
                let manifest_source = instructions[local_ordinal].trim();
                let source_mnemonic = first_mnemonic(manifest_source).unwrap_or_default();
                if !source_mnemonic.starts_with("amocas") {
                    continue;
                }
                output.direct_source_candidate_count += 1;
                if normalize_instruction_text(manifest_source)
                    != normalize_instruction_text(&site.source_instruction)
                {
                    return Err(format!(
                        "fragment {} sealed AMOCAS source '{}' differs from linked source '{}' at h{hart_id}:{source_ordinal}",
                        fragment.instance_id, manifest_source, site.source_instruction
                    ));
                }

                let role = roles[local_ordinal];
                if role != FragmentInstructionRole::RandomBody {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMOCAS is not tagged as a randomized BODY instruction",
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
                        "AMOCAS source is outside the sealed BODY interval",
                    );
                    continue;
                }

                let Some(parsed) = parse_direct_amocas(manifest_source) else {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "source spelling is a pseudo/alias, unsupported width, or ambiguous AMOCAS form",
                    );
                    continue;
                };
                let (Some(rd), Some(rs1), Some(rs2)) = (parsed.rd, parsed.rs1, parsed.rs2) else {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMOCAS source operands are outside the supported explicit GPR syntax",
                    );
                    continue;
                };
                if site.machine_sites.len() != 1 {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "AMOCAS source does not map to exactly one final machine instruction",
                    );
                    continue;
                }

                let machine = &site.machine_sites[0];
                let Some(decoded) = decode_amocas(machine.encoding, machine.byte_len) else {
                    return Err(format!(
                        "direct AMOCAS source '{}' at {} does not map to a supported 32-bit Zacas .w/.d encoding: 0x{:08x}/{}B",
                        manifest_source, site.logical_site_id, machine.encoding, machine.byte_len
                    ));
                };
                if parsed.mnemonic != decoded.mnemonic
                    || rd != decoded.rd
                    || rs1 != decoded.rs1
                    || rs2 != decoded.rs2
                {
                    return Err(format!(
                        "sealed AMOCAS source '{}' at {} disagrees with final raw fields: source={}/{}/{}/{}, raw={}/{}/{}/{} (0x{:08x})",
                        manifest_source,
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

                let Some(linked) = parse_direct_amocas(&machine.disassembly) else {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "linked disassembly is an alias, pseudo, or ambiguous AMOCAS spelling",
                    );
                    continue;
                };
                if linked.mnemonic != decoded.mnemonic
                    || linked.rd != Some(decoded.rd)
                    || linked.rs1 != Some(decoded.rs1)
                    || linked.rs2 != Some(decoded.rs2)
                {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "linked disassembly operands or direct mnemonic disagree with final raw fields",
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
                            "final AMOCAS encoding has no checked-in catalog row"
                        } else {
                            "final AMOCAS encoding matches multiple checked-in catalog rows"
                        },
                    );
                    continue;
                }
                let catalog = catalog_matches[0];
                if catalog.extension.as_str() != "Zacas" || catalog.name != decoded.mnemonic {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "unique final AMOCAS catalog row is not the exact matching Zacas form",
                    );
                    continue;
                }
                if !amo_catalog_variables_are_complete(catalog, catalog_base) {
                    exclude(
                        &mut output,
                        site,
                        fragment.instance_id,
                        local_ordinal,
                        "unique Zacas catalog row lacks an exact xs1/xs2/xd field map",
                    );
                    continue;
                }

                output.catalog_verified_site_count += 1;
                output.random_body_catalog_verified_site_count += 1;
                output.verified_sites.push(FinalElfZacasEncodingSite {
                    logical_site_id: site.logical_site_id.clone(),
                    hart_id,
                    source_ordinal,
                    fragment_instance_id: fragment.instance_id,
                    fragment_local_ordinal: local_ordinal,
                    instruction_role: format!("{role:?}"),
                    pc: machine.pc,
                    encoding: machine.encoding,
                    mnemonic: decoded.mnemonic.clone(),
                    linked_mnemonic: linked.mnemonic,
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
    report: &mut FinalElfZacasEncodingReport,
    linked: &FragmentElfLinkedSite,
    instance_id: u64,
    local_ordinal: usize,
    reason: &'static str,
) {
    *report
        .excluded_by_reason
        .entry(reason.to_string())
        .or_default() += 1;
    report.excluded_sites.push(ExcludedFinalElfZacasSite {
        logical_site_id: linked.logical_site_id.clone(),
        hart_id: linked.hart_id,
        source_ordinal: linked.source_ordinal,
        fragment_instance_id: instance_id,
        fragment_local_ordinal: local_ordinal,
        source_instruction: linked.source_instruction.clone(),
        reason: reason.to_string(),
    });
}

fn parse_direct_amocas(source: &str) -> Option<ParsedAmocas> {
    let mut words = source.split_whitespace();
    let mnemonic = words.next()?.to_ascii_lowercase();
    let parsed_mnemonic = normalize_amocas_name(&mnemonic)?;
    let operands = words.collect::<Vec<_>>().join(" ");
    let operands = operands.split(',').map(str::trim).collect::<Vec<_>>();
    if operands.len() != 3 {
        return Some(ParsedAmocas {
            mnemonic: parsed_mnemonic,
            rd: None,
            rs1: None,
            rs2: None,
        });
    }
    let address = operands[2];
    let rs1 = address
        .strip_prefix('(')
        .and_then(|text| text.strip_suffix(')'))
        .and_then(parse_gpr);
    Some(ParsedAmocas {
        mnemonic: parsed_mnemonic,
        rd: parse_gpr(operands[0]),
        rs1,
        rs2: parse_gpr(operands[1]),
    })
}

fn normalize_amocas_name(mnemonic: &str) -> Option<String> {
    let (base, ordering) = if let Some(base) = mnemonic.strip_suffix(".aqrl") {
        (base, ".aqrl")
    } else if let Some(base) = mnemonic.strip_suffix(".aq") {
        (base, ".aq")
    } else if let Some(base) = mnemonic.strip_suffix(".rl") {
        (base, ".rl")
    } else {
        (mnemonic, "")
    };
    let (operation, width) = base.split_once('.')?;
    if operation != "amocas" || !matches!(width, "w" | "d") {
        return None;
    }
    Some(format!("amocas.{width}{ordering}"))
}

fn decode_amocas(word: u32, byte_len: u8) -> Option<DecodedAmocas> {
    if byte_len != 4 || word & 0x7f != 0x2f {
        return None;
    }
    let funct5 = ((word >> 27) & 0x1f) as u8;
    let funct3 = ((word >> 12) & 0x7) as u8;
    let memory_width_bytes = match funct3 {
        0b010 => 4,
        0b011 => 8,
        _ => return None,
    };
    if funct5 != 0b00101 {
        return None;
    }
    let aq = (word >> 26) & 1 != 0;
    let rl = (word >> 25) & 1 != 0;
    let width = if memory_width_bytes == 4 { "w" } else { "d" };
    let order = match (aq, rl) {
        (true, true) => ".aqrl",
        (true, false) => ".aq",
        (false, true) => ".rl",
        (false, false) => "",
    };
    Some(DecodedAmocas {
        mnemonic: format!("amocas.{width}{order}"),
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

fn matching_catalog_records(word: u32, isa_base: CatalogIsaBase) -> Vec<&'static Instruction> {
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
    pattern.len() == 32
        && pattern.bytes().enumerate().all(|(index, byte)| {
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
        && form.match_pattern.bytes().enumerate().all(|(index, byte)| {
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
