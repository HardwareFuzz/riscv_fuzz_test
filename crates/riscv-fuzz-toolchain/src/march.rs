

// Utilities for canonicalizing RISC-V ISA strings (aka `-march` values).
//
// The logic implemented in this module mirrors the canonical ordering rules
// used by GCC/binutils, which can be found under
// `gcc/gcc/common/config/riscv/riscv-common.cc` in this repository.  In
// particular, single-letter extensions appear in the order defined by
// `riscv_supported_std_ext`, while multi-letter extensions are grouped by
// their prefix (`z`, `s`, `x`) and then ordered alphabetically.  This matches
// the behaviour of `riscv_subset_list::to_string` that eventually feeds the
// assembler.

use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_instruction::{
    RV32Extensions, RV64Extensions,
    march_util::{
        MarchValidationError, validate_rv32_gnu_extensions, validate_rv32_spike_extensions,
        validate_rv64_gnu_extensions, validate_rv64_spike_extensions,
    },
};
use std::collections::HashSet;

use crate::error::{BuildMarchError, BuildMarchRequirement};

fn is_vector_extension_name(name: &str) -> bool {
    name == "v" || name.starts_with("zv") || name.starts_with("zve")
}

fn extension_name<E: std::fmt::Debug>(ext: &E) -> String {
    format!("{ext:?}").to_ascii_lowercase()
}

fn map_validation_error(error: MarchValidationError) -> BuildMarchError {
    match error {
        MarchValidationError::ExtensionRequires { ext, required } => {
            BuildMarchError::ExtensionRequires {
                ext: ext.to_ascii_lowercase(),
                required: required.to_ascii_lowercase(),
            }
        }
        MarchValidationError::ExtensionsConflict { left, right } => {
            BuildMarchError::ExtensionsConflict {
                left: left.to_ascii_lowercase(),
                right: right.to_ascii_lowercase(),
            }
        }
        MarchValidationError::ExtensionOnlyForXlen { ext, required_xlen } => {
            BuildMarchError::ExtensionOnlyForXlen {
                ext: ext.to_ascii_lowercase(),
                required_xlen,
            }
        }
        MarchValidationError::UnsatisfiedExtensionRequirements { ext, alternatives } => {
            BuildMarchError::UnsatisfiedExtensionRequirements {
                ext: ext.to_ascii_lowercase(),
                alternatives: alternatives
                    .into_iter()
                    .map(|alternative| BuildMarchRequirement {
                        all_of: alternative
                            .all_of
                            .into_iter()
                            .map(|name| name.to_ascii_lowercase())
                            .collect(),
                        none_of: alternative
                            .none_of
                            .into_iter()
                            .map(|name| name.to_ascii_lowercase())
                            .collect(),
                    })
                    .collect(),
            }
        }
    }
}

pub fn march_from_extensions(extensions: &IsaExtensions) -> Result<String, BuildMarchError> {
    match extensions {
        IsaExtensions::Rv32(extensions) => {
            if extensions.is_empty() {
                return Err(BuildMarchError::UnsupportedIsaBase);
            }
            march_from_rv32_extensions(extensions)
        }
        IsaExtensions::Rv64(extensions) => {
            if extensions.is_empty() {
                return Err(BuildMarchError::UnsupportedIsaBase);
            }
            march_from_rv64_extensions(extensions)
        }
    }
}

pub fn validate_spike_extensions(extensions: &IsaExtensions) -> Result<(), BuildMarchError> {
    match extensions {
        IsaExtensions::Rv32(extensions) => {
            validate_rv32_spike_extensions(extensions).map_err(map_validation_error)
        }
        IsaExtensions::Rv64(extensions) => {
            validate_rv64_spike_extensions(extensions).map_err(map_validation_error)
        }
    }
}

/// Remove ISA metadata that the colocated GNU assembler cannot spell in a
/// `-march` string. Core metadata is intentionally broader than the local
/// assembler (for example Spike advertises recently ratified privileged or
/// address-space extensions), so callers that need to build a portable
/// execution template can keep the capability intersection while applying
/// this small toolchain boundary filter.
pub fn filter_extensions_for_gnu_assembler(extensions: IsaExtensions) -> IsaExtensions {
    fn supported<E: std::fmt::Debug>(extension: &E) -> bool {
        let name = extension_name(extension).to_ascii_lowercase();
        is_supported_extension(&name) || is_non_textual_gnu_capability(&name)
    }

    match extensions {
        IsaExtensions::Rv32(values) => {
            IsaExtensions::rv32(values.into_iter().filter(supported).collect())
        }
        IsaExtensions::Rv64(values) => {
            IsaExtensions::rv64(values.into_iter().filter(supported).collect())
        }
    }
}

const SUPPORTED_EXTENSIONS: &[&str] = &[
    "i",
    "e",
    "m",
    "a",
    "f",
    "d",
    "q",
    "c",
    "b",
    "h",
    "v",
    "zicsr",
    "zifencei",
    "zicond",
    "za64rs",
    "za128rs",
    "zabha",
    "zacas",
    "zaamo",
    "zalrsc",
    "zawrs",
    "zba",
    "zbb",
    "zbc",
    "zbs",
    "zfinx",
    "zdinx",
    "zhinx",
    "zhinxmin",
    "zbkb",
    "zbkc",
    "zbkx",
    "zkne",
    "zknd",
    "zknh",
    "zkr",
    "zksed",
    "zksh",
    "zkt",
    "zihintntl",
    "zihintpause",
    "zicboz",
    "zicbom",
    "zicbop",
    "zic64b",
    "ziccamoa",
    "ziccif",
    "zicclsm",
    "ziccrse",
    "zicfiss",
    "zicfilp",
    "zimop",
    "zcmop",
    "zicntr",
    "zihpm",
    "zk",
    "zkn",
    "zks",
    "ztso",
    "zve32x",
    "zve32f",
    "zve64x",
    "zve64f",
    "zve64d",
    "zvbb",
    "zvbc",
    "zvkb",
    "zvkg",
    "zvkn",
    "zvknc",
    "zvkng",
    "zvkned",
    "zvknha",
    "zvknhb",
    "zvks",
    "zvksc",
    "zvksg",
    "zvksed",
    "zvksh",
    "zvkt",
    "zvl32b",
    "zvl64b",
    "zvl128b",
    "zvl256b",
    "zvl512b",
    "zvl1024b",
    "zvl2048b",
    "zvl4096b",
    "zvl8192b",
    "zvl16384b",
    "zvl32768b",
    "zvl65536b",
    "zfbfmin",
    "zfh",
    "zfhmin",
    "zvfbfmin",
    "zvfbfwma",
    "zvfhmin",
    "zvfh",
    "zfa",
    "zmmul",
    "zca",
    "zcb",
    "zce",
    "zcf",
    "zcd",
    "zclsd",
    // zilsd stays out: the installed GNU assembler rejects it as an
    // unsupported standard extension. Runtime provider capabilities retain it.
    "zcmp",
    "zcmt",
    "smaia",
    "smepmp",
    "smstateen",
    "ssaia",
    "sscofpmf",
    "ssstateen",
    "sstc",
    "svinval",
    "svnapot",
    "svpbmt",
    "svvptc",
    "smrnmi",
    "xcvmac",
    "xcvalu",
    "xcvelw",
    "xcvsimd",
    "xcvbi",
    "xtheadba",
    "xtheadbb",
    "xtheadbs",
    "xtheadcmo",
    "xtheadcondmov",
    "xtheadfmemidx",
    "xtheadfmv",
    "xtheadint",
    "xtheadmac",
    "xtheadmemidx",
    "xtheadmempair",
    "xtheadsync",
    "xtheadvector",
    "xtheadzvamo",
    "xventanacondops",
    "xsfvcp",
    "xsfcease",
    "xsfvqmaccqoq",
    "xsfvqmaccdod",
    "xsfvfnrclipxfqf",
    "zqinx",
];

fn is_supported_extension(name: &str) -> bool {
    SUPPORTED_EXTENSIONS.contains(&name)
}

fn is_non_textual_gnu_capability(name: &str) -> bool {
    // These extensions configure registers/CSRs rather than adding textually
    // encodable instructions, so they must stay out of the `-march` string:
    // some GNU assemblers reject them there. `smcntrpmf` gates only the
    // counter-filter CSRs (mcyclecfg/minstretcfg), which are written via the
    // Zicsr instructions already covered by the base `-march`.
    matches!(name, "u" | "s" | "sm" | "sdext" | "smcntrpmf")
}

/// Build a canonical `-march` string for RV32 from the supplied extensions.
pub fn march_from_rv32_extensions(exts: &[RV32Extensions]) -> Result<String, BuildMarchError> {
    validate_rv32_gnu_extensions(exts).map_err(map_validation_error)?;
    build_march(32, exts.iter().map(extension_name))
}

/// Build a canonical `-march` string for RV64 from the supplied extensions.
pub fn march_from_rv64_extensions(exts: &[RV64Extensions]) -> Result<String, BuildMarchError> {
    validate_rv64_gnu_extensions(exts).map_err(map_validation_error)?;
    build_march(64, exts.iter().map(extension_name))
}

fn build_march<I>(xlen: u32, names: I) -> Result<String, BuildMarchError>
where
    I: IntoIterator<Item = String>,
{
    let mut unique: HashSet<String> = HashSet::new();
    for name in names {
        if is_non_textual_gnu_capability(&name) {
            continue;
        }
        if !is_supported_extension(&name) {
            return Err(BuildMarchError::UnsupportedExtension { ext: name });
        }
        unique.insert(name);
    }

    let has_i = unique.contains("i");
    let has_e = unique.contains("e");

    match (has_i, has_e) {
        (false, false) => return Err(BuildMarchError::MissingBaseIsa),
        (true, true) => return Err(BuildMarchError::ConflictingBaseIsa),
        _ => {}
    }

    // The caller's extension set is authoritative. Missing dependencies are
    // errors; this layer must never silently widen the requested ISA.
    validate_extensions(xlen, &unique)?;

    let mut list: Vec<String> = unique.into_iter().collect();
    list.sort_by(|a, b| canonical_cmp(a, b));

    let mut march = format!("rv{}", xlen);
    let mut first = true;
    for name in list {
        if first {
            march.push_str(&name);
            first = false;
            continue;
        }

        if name.len() == 1 {
            march.push_str(&name);
        } else {
            march.push('_');
            march.push_str(&name);
        }
    }

    Ok(march)
}

fn validate_extensions(xlen: u32, exts: &HashSet<String>) -> Result<(), BuildMarchError> {
    let has = |name: &str| exts.contains(name);

    if has("h") && !has("i") {
        return Err(BuildMarchError::ExtensionRequires {
            ext: "h".into(),
            required: "i".into(),
        });
    }

    require_all("q", &["d", "f"], has)?;

    if xlen == 64 && has("zcf") {
        return Err(BuildMarchError::ExtensionOnlyForXlen {
            ext: "zcf".into(),
            required_xlen: 32,
        });
    }

    if has("c") {
        if !has("zca") {
            return Err(BuildMarchError::ExtensionRequires {
                ext: "c".into(),
                required: "zca".into(),
            });
        }

        if xlen == 32 && has("f") && !has("zcf") {
            return Err(BuildMarchError::ExtensionRequires {
                ext: "c".into(),
                required: "zcf".into(),
            });
        }

        if has("d") && !has("zcd") {
            return Err(BuildMarchError::ExtensionRequires {
                ext: "c".into(),
                required: "zcd".into(),
            });
        }
    }

    if has("zcd") && has("zcmp") {
        return Err(BuildMarchError::ExtensionsConflict {
            left: "zcd".into(),
            right: "zcmp".into(),
        });
    }

    if has("zclsd") && ((has("c") && has("f")) || has("zcf")) {
        return Err(BuildMarchError::ExtensionsConflict {
            left: "zclsd".into(),
            right: if has("zcf") { "zcf" } else { "c+f" }.into(),
        });
    }

    if has("zfinx")
        && let Some(conflict) = ["f", "d", "q", "zfh", "zfhmin"]
            .iter()
            .find(|&&name| has(name))
    {
        return Err(BuildMarchError::ExtensionsConflict {
            left: "zfinx".into(),
            right: (*conflict).into(),
        });
    }

    if has("xtheadvector")
        && let Some(conflict) = exts
            .iter()
            .find(|name| name.as_str() != "xtheadvector" && is_vector_extension_name(name))
    {
        return Err(BuildMarchError::ExtensionsConflict {
            left: "xtheadvector".into(),
            right: conflict.clone(),
        });
    }

    Ok(())
}

fn require_all<F>(ext: &str, requirements: &[&str], has: F) -> Result<(), BuildMarchError>
where
    F: Fn(&str) -> bool,
{
    if !has(ext) {
        return Ok(());
    }

    for req in requirements {
        if !has(req) {
            return Err(BuildMarchError::ExtensionRequires {
                ext: ext.into(),
                required: (*req).into(),
            });
        }
    }

    Ok(())
}

fn canonical_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if a == b {
        return Ordering::Equal;
    }

    let a_single = a.len() == 1;
    let b_single = b.len() == 1;

    match (a_single, b_single) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => {
            if let (Some(first_a), Some(first_b)) = (a.chars().next(), b.chars().next()) {
                let rank_a = single_letter_rank(first_a);
                let rank_b = single_letter_rank(first_b);
                rank_a.cmp(&rank_b)
            } else {
                a.cmp(b)
            }
        }
        (false, false) => {
            let rank_a = multi_letter_rank(a);
            let rank_b = multi_letter_rank(b);
            if rank_a == rank_b {
                a.cmp(b)
            } else {
                rank_a.cmp(&rank_b)
            }
        }
    }
}

fn single_letter_rank(ext: char) -> i32 {
    const STANDARD_ORDER: &str = "mafdqlcbkjtpvnh";

    match ext {
        'i' => 0,
        'e' => 1,
        _ => {
            if let Some(pos) = STANDARD_ORDER.find(ext) {
                (pos as i32) + 2
            } else {
                (STANDARD_ORDER.len() as i32) + 2 + (ext as i32 - 'a' as i32)
            }
        }
    }
}

fn multi_letter_rank(name: &str) -> (i32, i32) {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return (3, 0);
    };
    let high = match first {
        'z' => 0,
        's' => 1,
        'x' => 2,
        _ => 3,
    };

    let low = if first == 'z' {
        chars.next().map(single_letter_rank).unwrap_or(i32::MAX)
    } else {
        0
    };

    (high, low)
}
