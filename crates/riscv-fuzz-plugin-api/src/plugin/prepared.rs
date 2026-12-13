use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::ISABase;

/// Exact provider build committed before any simulator is started.
///
/// `image_path` is relative to the execute request's run root. The manager
/// re-reads the file and checks its byte identity before accepting a prepare
/// result. Providers must execute this artifact through
/// `execute_prepared_streaming`; they must not rebuild it there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedExecution {
    pub core_id: String,
    pub isa_base: ISABase,
    pub image_path: PathBuf,
    pub image_size_bytes: usize,
    pub image_fingerprint_algorithm: String,
    pub image_fingerprint: String,
    /// Source-ordinal to final-ELF physical instruction mapping per hart.
    /// This is independently reconstructed and compared by the diff host.
    pub hart_manifests: BTreeMap<u32, Vec<PreparedHartSite>>,
    /// Provider-private handle. It must identify the prepared artifact and
    /// must not contain caller-controlled paths outside `image_path`.
    pub provider_handle: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedHartSite {
    pub source_ordinal: usize,
    pub source_instruction: String,
    pub physical_instructions: Vec<PreparedPhysicalInstruction>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedPhysicalInstruction {
    pub pc: u64,
    pub encoding: u32,
    pub length_bytes: u8,
    pub instruction: String,
}
