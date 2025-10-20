use std::fmt::Display;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(PartialEq, Eq, Debug, Clone, Copy, Serialize, Deserialize, ValueEnum)]
pub enum ISABase {
    Rv32,
    Rv64,
}

impl Display for ISABase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            ISABase::Rv32 => "RV32",
            ISABase::Rv64 => "RV64",
        };
        write!(f, "{name}")
    }
}

impl ISABase {
    pub fn to_str(&self) -> &'static str {
        match self {
            ISABase::Rv32 => "rv32",
            ISABase::Rv64 => "rv64",
        }
    }

    // 自然字大小，单位字节
    pub fn word_size(&self) -> usize {
        match self {
            ISABase::Rv32 => 4,
            ISABase::Rv64 => 8,
        }
    }

    // 指令能访问的最大内存宽度，单位字节
    pub fn instruction_max_access_width(&self) -> usize {
        match self {
            ISABase::Rv32 => 4, // LW 是最大的
            ISABase::Rv64 => 8, // LD 是最大的
        }
    }
}
