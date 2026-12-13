use std::collections::{BTreeMap, BTreeSet};

use riscv_instruction_types::checked_in_standard_csr_catalog;
use serde::Serialize;

use crate::tracer::{
    FragmentElfRawCsrSite, FragmentElfVerificationReport,
};

const DIRECT_CSR_MNEMONICS: [(&str, u8, bool); 6] = [
    ("csrrw", 0b001, false),
    ("csrrs", 0b010, false),
    ("csrrc", 0b011, false),
    ("csrrwi", 0b101, true),
    ("csrrsi", 0b110, true),
    ("csrrci", 0b111, true),
];

const CSR_PSEUDO_ALIASES: [&str; 7] = [
    "csrr", "csrw", "csrs", "csrc", "csrwi", "csrsi", "csrci",
];

#[derive(Debug, Clone, Serialize)]
pub struct FinalElfCsrEncodingReport {
    pub schema_version: u32,
    pub report_type: &'static str,
    pub policy: &'static str,
    pub direct_source_candidate_count: usize,
    pub catalog_verified_count: usize,
    pub excluded_candidate_count: usize,
    pub excluded_by_reason: BTreeMap<String, usize>,
    pub verified_sites: Vec<FinalElfCsrEncodingSite>,
    pub excluded_sites: Vec<ExcludedFinalElfCsrSite>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FinalElfCsrEncodingSite {
    pub logical_site_id: String,
    pub hart_id: usize,
    pub source_ordinal: usize,
    pub pc: u64,
    pub encoding: u32,
    pub mnemonic: String,
    pub linked_mnemonic: String,
    pub csr_address: u16,
    pub csr_name: String,
    pub funct3: u8,
    pub rd: u8,
    pub rs1: Option<u8>,
    pub zimm: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExcludedFinalElfCsrSite {
    pub logical_site_id: String,
    pub hart_id: usize,
    pub source_ordinal: usize,
    pub source_instruction: String,
    pub reason: String,
}

#[derive(Debug, Clone, Copy)]
struct ParsedDirectCsr {
    mnemonic: &'static str,
    funct3: u8,
    immediate_source: bool,
    rd: Option<u8>,
    csr_address: Option<u16>,
    source_field: Option<u8>,
}

/// Independently reconstruct the final ELF Zicsr fields from linked-site
/// bytes, bind them to the typed source and linked mnemonic, and retain only
/// CSR addresses uniquely present in the checked-in standard CSR catalog.
/// Unknown addresses and pseudo/ambiguous spellings are explicitly excluded;
/// a raw encoding that contradicts a parseable direct typed source rejects the
/// entire final-image verification.
pub fn verify_final_elf_csr_catalog_fields(
    report: &mut FragmentElfVerificationReport,
) -> Result<FinalElfCsrEncodingReport, String> {
    let mut seen_sites = BTreeSet::new();
    let mut result = FinalElfCsrEncodingReport {
        schema_version: 1,
        report_type: "final_elf_csr_catalog_encoding_verification",
        policy: "count only direct six-form Zicsr encodings whose source fields, linked mnemonic, raw fields, and unique checked-in standard CSR entry agree; exclude unknown CSR numbers and aliases",
        direct_source_candidate_count: 0,
        catalog_verified_count: 0,
        excluded_candidate_count: 0,
        excluded_by_reason: BTreeMap::new(),
        verified_sites: Vec::new(),
        excluded_sites: Vec::new(),
    };
    let mut normalized_raw_sites = Vec::new();

    for linked_site in &report.linked_sites {
        let expected_site_id = format!("h{}:source:{}", linked_site.hart_id, linked_site.source_ordinal);
        if linked_site.logical_site_id != expected_site_id {
            return Err(format!(
                "linked final-ELF site identity '{}' does not match hart/source ordinal '{}'; refusing CSR field accounting",
                linked_site.logical_site_id, expected_site_id
            ));
        }
        if !seen_sites.insert(linked_site.logical_site_id.clone()) {
            return Err(format!(
                "duplicate linked final-ELF logical site '{}' prevents unique CSR source binding",
                linked_site.logical_site_id
            ));
        }

        let first_word = linked_site
            .source_instruction
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if CSR_PSEUDO_ALIASES.contains(&first_word.as_str()) {
            result.direct_source_candidate_count += 1;
            exclude(
                &mut result,
                linked_site,
                "CSR pseudo alias is outside the direct six-form encoding subset",
            );
            continue;
        }
        let Some(parsed) = parse_direct_csr(&linked_site.source_instruction) else {
            continue;
        };
        result.direct_source_candidate_count += 1;

        let (Some(rd), Some(source_field)) = (parsed.rd, parsed.source_field) else {
            exclude(
                &mut result,
                linked_site,
                "source operands are ambiguous or outside the supported explicit register/immediate syntax",
            );
            continue;
        };
        if parsed.immediate_source && source_field > 31 {
            exclude(
                &mut result,
                linked_site,
                "source zimm is outside the architectural five-bit field",
            );
            continue;
        }
        if !parsed.immediate_source && source_field > 31 {
            exclude(
                &mut result,
                linked_site,
                "source rs1 is outside the architectural register field",
            );
            continue;
        }

        if linked_site.machine_sites.len() != 1 {
            exclude(
                &mut result,
                linked_site,
                "direct CSR source does not map to exactly one final machine instruction",
            );
            continue;
        }
        let machine = &linked_site.machine_sites[0];
        if machine.byte_len != 4 {
            return Err(format!(
                "direct CSR source '{}' at {} maps to a {}-byte instruction, expected one 32-bit Zicsr encoding",
                linked_site.source_instruction, linked_site.logical_site_id, machine.byte_len
            ));
        }
        let word = machine.encoding;
        if word & 0x7f != 0x73 {
            return Err(format!(
                "direct CSR source '{}' at {} maps to non-Zicsr raw encoding 0x{word:08x}",
                linked_site.source_instruction, linked_site.logical_site_id
            ));
        }
        let raw_funct3 = ((word >> 12) & 0x7) as u8;
        if raw_funct3 != parsed.funct3 {
            return Err(format!(
                "direct CSR source '{}' at {} expects funct3=0b{:03b}, final ELF encodes 0b{:03b} (0x{word:08x})",
                linked_site.source_instruction,
                linked_site.logical_site_id,
                parsed.funct3,
                raw_funct3
            ));
        }
        let raw_rd = ((word >> 7) & 0x1f) as u8;
        let raw_source = ((word >> 15) & 0x1f) as u8;
        let raw_csr_address = ((word >> 20) & 0x0fff) as u16;
        if raw_rd != rd || raw_source != source_field {
            return Err(format!(
                "direct CSR source '{}' at {} disagrees with final ELF rd/source fields: source rd=x{rd}, source field={source_field}, raw rd=x{raw_rd}, raw source={raw_source} (0x{word:08x})",
                linked_site.source_instruction, linked_site.logical_site_id
            ));
        }
        if parsed
            .csr_address
            .is_some_and(|expected_address| expected_address != raw_csr_address)
        {
            return Err(format!(
                "direct CSR source '{}' at {} disagrees with final ELF CSR field: source address={:?}, raw address=0x{raw_csr_address:03x} (0x{word:08x})",
                linked_site.source_instruction,
                linked_site.logical_site_id,
                parsed.csr_address
            ));
        }

        let linked_mnemonic = machine
            .disassembly
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if linked_mnemonic != parsed.mnemonic {
            exclude(
                &mut result,
                linked_site,
                "linked disassembly uses a different or ambiguous CSR mnemonic spelling",
            );
            continue;
        }

        let Some(csr_address) = parsed.csr_address else {
            exclude(
                &mut result,
                linked_site,
                "CSR operand is not a recognized numeric address or checked-in CSR name",
            );
            continue;
        };
        let Some(csr_name) = unique_standard_csr_name(csr_address) else {
            exclude(
                &mut result,
                linked_site,
                "CSR address is unknown or ambiguous in the checked-in standard CSR catalog",
            );
            continue;
        };

        let raw_site = FragmentElfRawCsrSite {
            logical_site_id: linked_site.logical_site_id.clone(),
            hart_id: linked_site.hart_id,
            pc: machine.pc,
            encoding: word,
            mnemonic: parsed.mnemonic.to_string(),
            funct3: raw_funct3,
            rd: raw_rd,
            csr_address,
            rs1: (!parsed.immediate_source).then_some(raw_source),
            zimm: parsed.immediate_source.then_some(raw_source),
        };
        normalized_raw_sites.push(raw_site);
        result.verified_sites.push(FinalElfCsrEncodingSite {
            logical_site_id: linked_site.logical_site_id.clone(),
            hart_id: linked_site.hart_id,
            source_ordinal: linked_site.source_ordinal,
            pc: machine.pc,
            encoding: word,
            mnemonic: parsed.mnemonic.to_string(),
            linked_mnemonic,
            csr_address,
            csr_name,
            funct3: raw_funct3,
            rd: raw_rd,
            rs1: (!parsed.immediate_source).then_some(raw_source),
            zimm: parsed.immediate_source.then_some(raw_source),
        });
    }

    result.catalog_verified_count = result.verified_sites.len();
    result.excluded_candidate_count = result.excluded_sites.len();
    report.raw_csr_decoded_instruction_count = normalized_raw_sites.len();
    report.raw_csr_sites = normalized_raw_sites;
    Ok(result)
}

fn exclude(
    report: &mut FinalElfCsrEncodingReport,
    site: &crate::tracer::FragmentElfLinkedSite,
    reason: &'static str,
) {
    *report
        .excluded_by_reason
        .entry(reason.to_string())
        .or_default() += 1;
    report.excluded_sites.push(ExcludedFinalElfCsrSite {
        logical_site_id: site.logical_site_id.clone(),
        hart_id: site.hart_id,
        source_ordinal: site.source_ordinal,
        source_instruction: site.source_instruction.clone(),
        reason: reason.to_string(),
    });
}

fn parse_direct_csr(source: &str) -> Option<ParsedDirectCsr> {
    let mut words = source.split_whitespace();
    let mnemonic = words.next()?.to_ascii_lowercase();
    let (mnemonic, funct3, immediate_source) = *DIRECT_CSR_MNEMONICS
        .iter()
        .find(|(name, _, _)| *name == mnemonic.as_str())?;
    let rest = words.collect::<Vec<_>>().join(" ");
    let operands = rest.split(',').map(str::trim).collect::<Vec<_>>();
    if operands.len() != 3 {
        return Some(ParsedDirectCsr {
            mnemonic,
            funct3,
            immediate_source,
            rd: None,
            csr_address: None,
            source_field: None,
        });
    }
    let rd = parse_gpr(operands[0]);
    let csr_address = parse_csr_address(operands[1]);
    let source_field = if immediate_source {
        parse_integer(operands[2]).filter(|value| *value <= 31)
    } else {
        parse_gpr(operands[2])
    };
    Some(ParsedDirectCsr {
        mnemonic,
        funct3,
        immediate_source,
        rd,
        csr_address,
        source_field,
    })
}

fn parse_csr_address(text: &str) -> Option<u16> {
    let normalized = text.trim().to_ascii_lowercase();
    let numeric = normalized
        .strip_prefix("0x")
        .and_then(|digits| u16::from_str_radix(digits, 16).ok())
        .or_else(|| normalized.parse::<u16>().ok())
        .filter(|address| *address <= 0x0fff);
    if numeric.is_some() {
        return numeric;
    }
    let mut matches = checked_in_standard_csr_catalog()
        .csrs
        .iter()
        .filter(|entry| entry.name.eq_ignore_ascii_case(&normalized));
    let first = matches.next()?.address;
    matches.next().is_none().then_some(first)
}

fn unique_standard_csr_name(address: u16) -> Option<String> {
    let mut matches = checked_in_standard_csr_catalog()
        .csrs
        .iter()
        .filter(|entry| entry.address == address);
    let first = matches.next()?.name.clone();
    matches.next().is_none().then_some(first)
}

fn parse_integer(text: &str) -> Option<u8> {
    let normalized = text.trim().to_ascii_lowercase();
    normalized
        .strip_prefix("0x")
        .and_then(|digits| u8::from_str_radix(digits, 16).ok())
        .or_else(|| normalized.parse::<u8>().ok())
}

fn parse_gpr(text: &str) -> Option<u8> {
    let normalized = text.trim().to_ascii_lowercase();
    if let Some(index) = normalized.strip_prefix('x') {
        return index
            .parse::<u8>()
            .ok()
            .filter(|register| *register < 32);
    }
    let register = match normalized.as_str() {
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
    };
    Some(register)
}
