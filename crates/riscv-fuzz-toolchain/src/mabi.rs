//! Utilities for constructing canonical RISC-V `-mabi` strings from the same
//! extension enums used for building `-march` strings.
//!
//! Given the canonical extension lists defined in `riscv-march-builder`, the
//! helpers below derive the appropriate ABI name while enforcing the standard
//! relationships between base ISAs and floating-point register usage.

use riscv_fuzz_plugin_api::IsaExtensions;
use riscv_instruction::{RV32Extensions, RV64Extensions};
use std::fmt::{Display, Formatter};

use crate::error::BuildMabiError;

pub fn mabi_from_extensions(extensions: &IsaExtensions) -> Result<String, BuildMabiError> {
    match extensions {
        IsaExtensions::Rv32(extensions) => {
            if extensions.is_empty() {
                return Err(BuildMabiError::UnsupportedIsaBase);
            }
            mabi_from_rv32_extensions(extensions)
        }
        IsaExtensions::Rv64(extensions) => {
            if extensions.is_empty() {
                return Err(BuildMabiError::UnsupportedIsaBase);
            }
            mabi_from_rv64_extensions(extensions)
        }
    }
}

/// Build an `-mabi` string for RV32 from the supplied components.
pub fn mabi_from_rv32_extensions(exts: &[RV32Extensions]) -> Result<String, BuildMabiError> {
    build_mabi(
        BaseFor::Rv32,
        exts.iter().map(|ext| match ext {
            RV32Extensions::I => MabiComponent::Base(BaseKind::Ilp32),
            RV32Extensions::F => MabiComponent::Float(FloatFlavor::F),
            RV32Extensions::D => MabiComponent::Float(FloatFlavor::D),
            RV32Extensions::Q => MabiComponent::Float(FloatFlavor::Q),
            _ => MabiComponent::Other,
        }),
    )
}

/// Build an `-mabi` string for RV64 from the supplied components.
pub fn mabi_from_rv64_extensions(exts: &[RV64Extensions]) -> Result<String, BuildMabiError> {
    build_mabi(
        BaseFor::Rv64,
        exts.iter().map(|ext| match ext {
            RV64Extensions::I => MabiComponent::Base(BaseKind::Lp64),
            RV64Extensions::F => MabiComponent::Float(FloatFlavor::F),
            RV64Extensions::D => MabiComponent::Float(FloatFlavor::D),
            RV64Extensions::Q => MabiComponent::Float(FloatFlavor::Q),
            _ => MabiComponent::Other,
        }),
    )
}

enum BaseFor {
    Rv32,
    Rv64,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum BaseKind {
    Ilp32,
    Lp64,
}

impl Display for BaseKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BaseKind::Ilp32 => "ilp32",
            BaseKind::Lp64 => "lp64",
        })
    }
}

enum MabiComponent {
    Base(BaseKind),
    Float(FloatFlavor),
    Other,
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum FloatFlavor {
    F,
    D,
    Q,
}

#[derive(Default)]
struct FloatPresence {
    has_f: bool,
    has_d: bool,
    has_q: bool,
}

impl FloatPresence {
    fn record(&mut self, flavor: FloatFlavor) {
        match flavor {
            FloatFlavor::F => self.has_f = true,
            FloatFlavor::D => self.has_d = true,
            FloatFlavor::Q => self.has_q = true,
        }
    }

    fn validate(&self) -> Result<(), BuildMabiError> {
        if self.has_q && !self.has_d {
            return Err(BuildMabiError::FloatRequires {
                ext: "q",
                required: "d",
            });
        }

        if self.has_d && !self.has_f {
            return Err(BuildMabiError::FloatRequires {
                ext: "d",
                required: "f",
            });
        }

        Ok(())
    }

    fn highest_suffix(&self) -> Option<char> {
        // The ratified psABI defines hard-float calling conventions through D. Q is an ISA
        // execution capability, not an `ilp32q`/`lp64q` ABI suffix; quad-precision values do
        // not widen the selected ABI beyond the D calling convention.
        if self.has_d {
            Some('d')
        } else if self.has_f {
            Some('f')
        } else {
            None
        }
    }
}

fn build_mabi<I>(base_for: BaseFor, components: I) -> Result<String, BuildMabiError>
where
    I: IntoIterator<Item = MabiComponent>,
{
    let mut base: Option<BaseKind> = None;
    let mut floats = FloatPresence::default();

    for component in components {
        match component {
            MabiComponent::Base(candidate) => {
                if let Some(existing) = base {
                    if existing != candidate {
                        return Err(BuildMabiError::ConflictingBase {
                            existing: existing.to_string(),
                            requested: candidate.to_string(),
                        });
                    }
                } else {
                    base = Some(candidate);
                }
            }
            MabiComponent::Float(flavor) => {
                floats.record(flavor);
            }
            MabiComponent::Other => {}
        }
    }

    let base = match base {
        Some(base) => base,
        None => match base_for {
            BaseFor::Rv32 => return Err(BuildMabiError::MissingBase),
            BaseFor::Rv64 => return Err(BuildMabiError::MissingBase),
        },
    };

    floats.validate()?;

    let mut mabi = base.to_string();
    if let Some(suffix) = floats.highest_suffix() {
        mabi.push(suffix);
    }

    Ok(mabi)
}

