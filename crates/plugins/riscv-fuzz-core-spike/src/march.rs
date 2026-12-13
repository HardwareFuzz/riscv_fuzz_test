//! Spike ISA string builder
//!
//! This crate provides utilities for constructing RISC-V ISA strings compatible with Spike,
//! the RISC-V ISA simulator. It uses the extension enums from the `riscv-instruction` crate.

use riscv_instruction::{RV32Extensions, RV64Extensions};
use std::collections::HashSet;
use thiserror::Error;

/// Re-export the extension enums for convenience
pub use riscv_instruction::{RV32Extensions as RV32Ext, RV64Extensions as RV64Ext};

fn extension_name<E: std::fmt::Debug>(ext: &E) -> String {
    format!("{ext:?}").to_ascii_lowercase()
}

fn is_non_textual_spike_extension(name: &str) -> bool {
    matches!(name, "sm" | "sdext")
}

/// Errors that can occur while building an ISA string for Spike
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BuildIsaError {
    #[error("missing base ISA extension (expected I)")]
    MissingBaseIsa,

    #[error("extension `{ext}` requires `{required}`")]
    ExtensionRequires { ext: String, required: String },

    #[error("extensions `{left}` and `{right}` conflict")]
    ExtensionsConflict { left: String, right: String },

    #[error("extension `{ext}` is only valid for rv{required_xlen}")]
    ExtensionOnlyForXlen { ext: String, required_xlen: u32 },

    #[error("unsupported extension: {ext}")]
    UnsupportedExtension { ext: String },
}

/// Build an ISA string for RV32 from the supplied extensions, compatible with Spike
pub fn isa_from_rv32_extensions(exts: &[RV32Extensions]) -> Result<String, BuildIsaError> {
    build_isa(32, exts.iter().map(extension_name))
}

/// Build an ISA string for RV64 from the supplied extensions, compatible with Spike
pub fn isa_from_rv64_extensions(exts: &[RV64Extensions]) -> Result<String, BuildIsaError> {
    build_isa(64, exts.iter().map(extension_name))
}

fn build_isa<I>(xlen: u32, names: I) -> Result<String, BuildIsaError>
where
    I: IntoIterator<Item = String>,
{
    let mut exts: HashSet<String> = names.into_iter().collect();

    // Check for base ISA - only I is supported in the external enum
    if !exts.contains("i") {
        return Err(BuildIsaError::MissingBaseIsa);
    }

    apply_implications(xlen, &mut exts);
    validate_extensions(xlen, &exts)?;
    format_isa_string(xlen, &exts)
}

fn insert_all(exts: &mut HashSet<String>, names: &[&str]) -> bool {
    names.iter().fold(false, |changed, name| {
        exts.insert((*name).to_string()) || changed
    })
}

fn has_all(exts: &HashSet<String>, names: &[&str]) -> bool {
    names.iter().all(|name| exts.contains(*name))
}

fn apply_implications(xlen: u32, exts: &mut HashSet<String>) {
    loop {
        let mut changed = false;

        if exts.contains("a") {
            changed |= insert_all(exts, &["zaamo", "zalrsc"]);
        }

        // Spike's parser treats the A and B base letters as shorthand for these subsets.
        if has_all(exts, &["zaamo", "zalrsc"]) {
            changed |= exts.insert("a".to_string());
        }
        if exts.contains("b") {
            changed |= insert_all(exts, &["zba", "zbb", "zbs"]);
        }
        if has_all(exts, &["zba", "zbb", "zbs"]) {
            changed |= exts.insert("b".to_string());
        }

        if exts.contains("c") {
            changed |= insert_all(exts, &["zca"]);
            if xlen == 32 && exts.contains("f") {
                changed |= insert_all(exts, &["zcf"]);
            }
            if exts.contains("d") {
                changed |= insert_all(exts, &["zcd"]);
            }
        }

        if exts.contains("d") {
            changed |= insert_all(exts, &["f"]);
        }

        if exts.contains("q") {
            changed |= insert_all(exts, &["d", "f"]);
        }

        if exts.contains("zfh") {
            changed |= insert_all(exts, &["zfhmin"]);
        }

        if exts.contains("zfhmin") {
            changed |= insert_all(exts, &["f"]);
        }

        if exts.contains("zvfh") {
            changed |= insert_all(exts, &["zvfhmin", "zfhmin"]);
        }

        if exts.contains("zvfhmin") {
            changed |= insert_all(exts, &["zve32f"]);
        }

        if exts.contains("zkn") {
            changed |= insert_all(exts, &["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh"]);
        }

        if exts.contains("zk") {
            changed |= insert_all(
                exts,
                &["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh", "zkr"],
            );
        }

        if exts.contains("zks") {
            changed |= insert_all(exts, &["zbkb", "zbkc", "zbkx", "zksed", "zksh"]);
        }

        if exts.contains("zacas") {
            changed |= insert_all(exts, &["zaamo"]);
        }

        if exts.contains("zabha") {
            changed |= insert_all(exts, &["zaamo"]);
        }

        if exts.contains("zawrs") {
            changed |= insert_all(exts, &["zalrsc"]);
        }

        if exts.contains("za64rs") {
            changed |= insert_all(exts, &["zalrsc"]);
        }

        if exts.contains("za128rs") {
            changed |= insert_all(exts, &["zalrsc"]);
        }

        if exts.contains("zicfiss") {
            changed |= insert_all(exts, &["zaamo", "zimop"]);
        }
        if has_all(exts, &["zicfiss", "zca"]) {
            changed |= exts.insert("zcmop".to_string());
        }

        if exts.contains("zfbfmin") {
            changed |= insert_all(exts, &["f"]);
        }

        if exts.contains("zce") {
            changed |= insert_all(exts, &["zcb", "zcmp", "zcmt"]);
            if xlen == 32 && exts.contains("f") {
                changed |= insert_all(exts, &["zcf"]);
            }
        }

        if exts.contains("zcf") {
            changed |= insert_all(exts, &["f", "zca"]);
        }

        if exts.contains("zcb") {
            changed |= insert_all(exts, &["zca"]);
        }

        if exts.contains("zcd") {
            changed |= insert_all(exts, &["d", "f", "zca"]);
        }

        if exts.contains("zcmp") {
            changed |= insert_all(exts, &["zca"]);
        }

        if exts.contains("zcmop") {
            changed |= insert_all(exts, &["zca"]);
        }

        if exts.contains("zcmt") {
            changed |= insert_all(exts, &["zca", "zicsr"]);
        }

        if exts.contains("zclsd") {
            changed |= insert_all(exts, &["zilsd", "zca"]);
        }

        if exts.contains("v") {
            changed |= insert_all(exts, &["zve64d", "zvl128b"]);
        }

        if exts.contains("zve32x") {
            changed |= insert_all(exts, &["zicsr", "zvl32b"]);
        }

        if exts.contains("zve32f") {
            changed |= insert_all(exts, &["f", "zve32x", "zvl32b"]);
        }

        if exts.contains("zve64x") {
            changed |= insert_all(exts, &["zve32x", "zvl64b"]);
        }

        if exts.contains("zve64f") {
            changed |= insert_all(exts, &["zve32f", "zve64x", "zvl64b"]);
        }

        if exts.contains("zve64d") {
            changed |= insert_all(exts, &["d", "zve64f"]);
        }

        if exts.contains("zvl64b") {
            changed |= insert_all(exts, &["zvl32b"]);
        }

        if exts.contains("zvl128b") {
            changed |= insert_all(exts, &["zvl64b"]);
        }

        if exts.contains("zvl256b") {
            changed |= insert_all(exts, &["zvl128b"]);
        }

        if exts.contains("zvl512b") {
            changed |= insert_all(exts, &["zvl256b"]);
        }

        if exts.contains("zvbb") {
            changed |= insert_all(exts, &["zvkb"]);
        }

        if exts.contains("zvfbfmin") {
            changed |= insert_all(exts, &["zve32f"]);
        }

        if exts.contains("zvfbfwma") {
            changed |= insert_all(exts, &["zve32f", "zfbfmin"]);
        }

        if exts.contains("zvkn") {
            changed |= insert_all(exts, &["zvkned", "zvknhb", "zvkb", "zvkt"]);
        }

        if exts.contains("zvknc") {
            changed |= insert_all(exts, &["zvkn", "zvbc"]);
        }

        if exts.contains("zvkng") {
            changed |= insert_all(exts, &["zvkn", "zvkg"]);
        }

        if exts.contains("zvks") {
            changed |= insert_all(exts, &["zvksed", "zvksh", "zvkb", "zvkt"]);
        }

        if exts.contains("zvksc") {
            changed |= insert_all(exts, &["zvks", "zvbc"]);
        }

        if exts.contains("zvksg") {
            changed |= insert_all(exts, &["zvks", "zvkg"]);
        }

        if exts.contains("zdinx") {
            changed |= insert_all(exts, &["zfinx"]);
        }

        if exts.contains("zhinxmin") {
            changed |= insert_all(exts, &["zfinx"]);
        }

        if exts.contains("zhinx") {
            changed |= insert_all(exts, &["zhinxmin"]);
        }

        if exts.contains("zqinx") {
            changed |= insert_all(exts, &["zdinx"]);
        }

        if !changed {
            break;
        }
    }
}

fn validate_extensions(xlen: u32, exts: &HashSet<String>) -> Result<(), BuildIsaError> {
    let has = |name: &str| exts.contains(name);

    if xlen == 64 && has("zcf") {
        return Err(BuildIsaError::ExtensionOnlyForXlen {
            ext: "zcf".to_string(),
            required_xlen: 32,
        });
    }

    if xlen == 64 && has("zclsd") {
        return Err(BuildIsaError::ExtensionOnlyForXlen {
            ext: "zclsd".to_string(),
            required_xlen: 32,
        });
    }

    if xlen == 64 && has("zilsd") {
        return Err(BuildIsaError::ExtensionOnlyForXlen {
            ext: "zilsd".to_string(),
            required_xlen: 32,
        });
    }

    if has("zcd") && has("zcmp") {
        return Err(BuildIsaError::ExtensionsConflict {
            left: "zcd".to_string(),
            right: "zcmp".to_string(),
        });
    }

    if has("zcd") && has("zcmt") {
        return Err(BuildIsaError::ExtensionsConflict {
            left: "zcd".to_string(),
            right: "zcmt".to_string(),
        });
    }

    if has("zclsd") && has("zcf") {
        return Err(BuildIsaError::ExtensionsConflict {
            left: "zclsd".to_string(),
            right: "zcf".to_string(),
        });
    }

    if has("zfinx") {
        for conflict in ["f", "d", "q", "zfh", "zfhmin"] {
            if has(conflict) {
                return Err(BuildIsaError::ExtensionsConflict {
                    left: "zfinx".to_string(),
                    right: conflict.to_string(),
                });
            }
        }
    }

    if has("h") && !has("s") {
        return Err(BuildIsaError::ExtensionRequires {
            ext: "h".to_string(),
            required: "s".to_string(),
        });
    }

    Ok(())
}

fn format_isa_string(xlen: u32, exts: &HashSet<String>) -> Result<String, BuildIsaError> {
    let mut result = format!("rv{}", xlen);

    // Match the single-letter ordering accepted by Spike's isa_parser.
    // Supervisor mode is selected via `--priv`, so plain `s` is not serialized here.
    const SINGLE_LETTER_ORDER: &str = "iemafdqcbpvh";

    // Add single-letter extensions in order
    for ch in SINGLE_LETTER_ORDER.chars() {
        let ext = ch.to_string();
        if exts.contains(&ext) {
            result.push(ch);
        }
    }

    // Collect multi-letter extensions
    let mut multi_letter: Vec<String> = exts
        .iter()
        .filter(|e| e.len() > 1 && !is_non_textual_spike_extension(e))
        .cloned()
        .collect();

    // Sort multi-letter extensions alphabetically (Spike style)
    multi_letter.sort();

    // Add multi-letter extensions with underscore separators
    for ext in multi_letter {
        result.push('_');
        result.push_str(&ext);
    }

    Ok(result)
}

