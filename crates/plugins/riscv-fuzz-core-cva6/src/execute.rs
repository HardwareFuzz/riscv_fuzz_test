use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use thiserror::Error;

use super::{
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::metadata::FloatExtension;
use riscv_fuzz_plugin_api::streaming::{
    InstructionEvent, StreamingOutputDelta, complete_line_prefix_len,
};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ConfigError, ElfError, ExceptionCause, ExecutionOutput,
    HartExecutionOutput, HartPerfMetrics, ISABase, ImplExecutionError, InstructionTerminalKind,
    InstructionTiming, IsaExtensions, LogParseError, MemValue as TraitMemValue,
    MemoryReadObservation, MemoryReadObservationSource, ParseError, PerHartTypedSequences,
    PerfMetrics, PreparedExecution, ProcessError, ProviderMemoryEventId,
    RegisterValue as TraitRegisterValue,
    TraceInstId, configure_command_process_group, kill_child_process_group,
    typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    tracer::{
        Tracer, build_raw_hart_execution_output, filter_per_hart_output_for_streaming_by_tracer,
    },
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const CVA6_RV32_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C";
const CVA6_RV32F_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C";
const CVA6_RV64_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_1C";
const CVA6_RV32_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C_COV";
const CVA6_RV32F_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C_COV";
const CVA6_RV64_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_1C_COV";
const CVA6_RV32_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C_COV_LIGHT";
const CVA6_RV32F_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_1C_COV_LIGHT";
const CVA6_RV64_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_1C_COV_LIGHT";

const CVA6_RV32_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C";
const CVA6_RV32F_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C";
const CVA6_RV64_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_2C";
const CVA6_RV32_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C_COV";
const CVA6_RV32F_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C_COV";
const CVA6_RV64_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_2C_COV";
const CVA6_RV32_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C_COV_LIGHT";
const CVA6_RV32F_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV32F_2C_COV_LIGHT";
const CVA6_RV64_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_CVA6_RV64FD_2C_COV_LIGHT";

#[derive(Debug, Error)]
pub enum CVA6Error {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("CVA6 binary not found: {path}")]
    BinaryNotFound { path: String },

    #[error(transparent)]
    ProcessError(#[from] ProcessError),

    #[error(transparent)]
    LogParseError(#[from] LogParseError),

    #[error(transparent)]
    ParseError(#[from] ParseError),

    #[error(transparent)]
    ElfError(#[from] ElfError),

    #[error(transparent)]
    IoError(#[from] std::io::Error),

    #[error(transparent)]
    BuildElf(#[from] BuildElfError),

    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error("failed to build ELF: {0}")]
    BuildElfError(String),

    #[error("malformed CVA6 CX Trace V2 record ({detail}): {line}")]
    MalformedCxTraceV2 { detail: String, line: String },
}

impl From<CVA6Error> for ImplExecutionError {
    fn from(value: CVA6Error) -> Self {
        match value {
            CVA6Error::ProcessError(err) => err.into(),
            CVA6Error::LogParseError(err) => err.into(),
            CVA6Error::ParseError(err) => err.into(),
            CVA6Error::ElfError(err) => err.into(),
            CVA6Error::IoError(err) => err.into(),
            other => ImplExecutionError::Other(Box::new(other)),
        }
    }
}

/// Check if a command is available, either as a file path or in PATH
fn is_command_available(path_or_command: &Path) -> bool {
    // If it looks like a file path (contains directory separator or is absolute), check if file exists
    if path_or_command.components().count() > 1 || path_or_command.is_absolute() {
        return path_or_command.exists();
    }

    // Otherwise, search in PATH
    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            let candidate = dir.join(path_or_command);
            if candidate.exists() {
                return true;
            }
        }
    }

    false
}

/// Resolve CVA6 binary path by checking environment variables.
/// Returns error if none of the environment variables are set.
fn get_binary_from_env(env_var: &str) -> Result<PathBuf, CVA6Error> {
    let path = env::var(env_var).map_err(|_| CVA6Error::EnvVarNotSet {
        var: env_var.to_string(),
    })?;

    if path.is_empty() {
        return Err(CVA6Error::EnvVarNotSet {
            var: env_var.to_string(),
        });
    }

    let path_buf = PathBuf::from(&path);
    if !path_buf.exists() {
        return Err(CVA6Error::BinaryNotFound {
            path: path_buf.display().to_string(),
        });
    }

    Ok(path_buf)
}

fn resolve_wrapper_elf_path(elf_path: &Path, run_dir: &Path) -> Result<PathBuf, CVA6Error> {
    if elf_path.is_absolute() {
        if elf_path.is_file() {
            return Ok(elf_path.to_path_buf());
        }
        return Err(CVA6Error::BuildElfError(format!(
            "built ELF path does not exist: {}",
            elf_path.display()
        )));
    }

    if elf_path.exists() {
        return fs::canonicalize(elf_path).map_err(|err| {
            CVA6Error::BuildElfError(format!(
                "failed to canonicalize built ELF {}: {err}",
                elf_path.display()
            ))
        });
    }

    let Some(file_name) = elf_path.file_name() else {
        return Err(CVA6Error::BuildElfError(format!(
            "built ELF path has no file name: {}",
            elf_path.display()
        )));
    };

    let candidate = run_dir.join(file_name);
    if !candidate.is_file() {
        return Err(CVA6Error::BuildElfError(format!(
            "built ELF path does not exist: {}; run-dir candidate also missing: {}",
            elf_path.display(),
            candidate.display()
        )));
    }

    fs::canonicalize(&candidate).map_err(|err| {
        CVA6Error::BuildElfError(format!(
            "failed to canonicalize run-dir ELF candidate {}: {err}",
            candidate.display()
        ))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
struct TraceKey {
    hart_id: u32,
    pc: u64,
}

impl TraceKey {
    fn new(hart_id: u32, pc: u64) -> Self {
        Self { hart_id, pc }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub source: ExceptionSource,
    pub kind: String,
    pub pc: u64,
    pub code: Option<u64>,
    pub token: Option<u64>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub enum ExceptionSource {
    Rvfi,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub index: u8,
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub instruction: Option<u32>,
    pub token: Option<u64>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryWriteByte {
    pub lane: u8,
    pub address: u64,
    pub value: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub pc: u64,
    pub address: u64,
    pub value: u64,
    pub width: usize,
    pub mask: u64,
    pub instruction: Option<u32>,
    pub byte_writes: Vec<MemoryWriteByte>,
    pub token: Option<u64>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryRead {
    pub pc: u64,
    pub address: u64,
    pub width: u8,
    /// Architectural load result from the same RVFI row, before sign/zero
    /// extended register data is consumed by later instructions.
    pub value: u64,
    pub mask: u64,
    pub instruction: u32,
    /// This observation is retained only when CX Trace V2 supplied a unique
    /// dynamic token. Legacy same-PC aggregation cannot identify one event.
    pub token: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTrace {
    pub hart_id: u32,
    pub pc: u64,
    pub instruction: Option<u32>,
    pub cause: Option<u64>,
    pub timing: InstructionTiming,
}

/// CVA6 RVFI trace organized by PC (matching Rocket's structure)
#[derive(Debug, Clone, Serialize, Default)]
pub struct RvfiTrace {
    register_writes: HashMap<TraceKey, Vec<RegisterWrite>>,
    memory_writes: HashMap<TraceKey, Vec<MemoryWrite>>,
    memory_reads: HashMap<TraceKey, Vec<MemoryRead>>,
    exceptions: HashMap<TraceKey, ExceptionEvent>,
    instruction_timings: HashMap<TraceKey, InstructionTrace>,
    v2_terminals: Vec<InstructionTrace>,
}

impl RvfiTrace {
    fn has_content(&self) -> bool {
        !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.memory_reads.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
            || !self.v2_terminals.is_empty()
    }

    fn observed_pcs_for_hart(&self, hart_id: u32) -> Vec<u64> {
        self.register_writes
            .keys()
            .chain(self.memory_writes.keys())
            .chain(self.memory_reads.keys())
            .chain(self.exceptions.keys())
            .chain(self.instruction_timings.keys())
            .filter(|key| key.hart_id == hart_id)
            .map(|key| key.pc)
            .collect()
    }

    fn register_writes_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&[RegisterWrite]> {
        self.register_writes
            .get(&TraceKey::new(hart_id, pc))
            .map(Vec::as_slice)
    }

    fn memory_writes_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&[MemoryWrite]> {
        self.memory_writes
            .get(&TraceKey::new(hart_id, pc))
            .map(Vec::as_slice)
    }

    fn exception_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&ExceptionEvent> {
        self.exceptions.get(&TraceKey::new(hart_id, pc))
    }

    fn instruction_timing_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&InstructionTrace> {
        self.instruction_timings.get(&TraceKey::new(hart_id, pc))
    }

    fn has_v2_for_hart(&self, hart_id: u32) -> bool {
        self.v2_terminals
            .iter()
            .any(|entry| entry.hart_id == hart_id)
    }
}

/// Token-indexed side effects for CX Trace V2.
///
/// V2 terminals identify dynamic instructions with a token, while the legacy
/// trace maps above are keyed by `(hart, pc)`.  A polling loop can execute one
/// PC millions of times; scanning that whole PC bucket for every terminal
/// makes output construction quadratic.  Build the token index once per
/// snapshot so each terminal looks up its side effects in O(1).
struct V2WriteIndex<'a> {
    register_writes: HashMap<(u32, u64, u64), Vec<&'a RegisterWrite>>,
    memory_writes: HashMap<(u32, u64, u64), Vec<&'a MemoryWrite>>,
    memory_reads: HashMap<(u32, u64, u64), Vec<&'a MemoryRead>>,
}

impl<'a> V2WriteIndex<'a> {
    fn new(trace: &'a RvfiTrace) -> Self {
        let mut register_writes = HashMap::new();
        for (key, writes) in &trace.register_writes {
            for write in writes {
                let Some(token) = write.token else {
                    continue;
                };
                register_writes
                    .entry((key.hart_id, key.pc, token))
                    .or_insert_with(Vec::new)
                    .push(write);
            }
        }

        let mut memory_writes = HashMap::new();
        for (key, writes) in &trace.memory_writes {
            for write in writes {
                let Some(token) = write.token else {
                    continue;
                };
                memory_writes
                    .entry((key.hart_id, key.pc, token))
                    .or_insert_with(Vec::new)
                    .push(write);
            }
        }

        let mut memory_reads = HashMap::new();
        for (key, reads) in &trace.memory_reads {
            for read in reads {
                memory_reads
                    .entry((key.hart_id, key.pc, read.token))
                    .or_insert_with(Vec::new)
                    .push(read);
            }
        }

        Self {
            register_writes,
            memory_writes,
            memory_reads,
        }
    }

    fn register_writes_for(
        &self,
        hart_id: u32,
        pc: u64,
        token: u64,
    ) -> Option<&[&'a RegisterWrite]> {
        self.register_writes
            .get(&(hart_id, pc, token))
            .map(Vec::as_slice)
    }

    fn memory_writes_for(&self, hart_id: u32, pc: u64, token: u64) -> Option<&[&'a MemoryWrite]> {
        self.memory_writes
            .get(&(hart_id, pc, token))
            .map(Vec::as_slice)
    }

    fn memory_reads_for(&self, hart_id: u32, pc: u64, token: u64) -> Option<&[&'a MemoryRead]> {
        self.memory_reads
            .get(&(hart_id, pc, token))
            .map(Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
pub struct TraceConfig {
    pub rvfi_paths: Vec<PathBuf>,
}

impl TraceConfig {
    pub fn new(rvfi_path: impl Into<PathBuf>) -> Self {
        Self {
            rvfi_paths: vec![rvfi_path.into()],
        }
    }

    pub fn from_run_directory(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            rvfi_paths: vec![dir.join("trace_rvfi_hart_00000000.dasm")],
        }
    }

    pub fn from_run_directory_with_harts(
        dir: impl AsRef<Path>,
        expected_harts: u32,
    ) -> Result<Self, CVA6Error> {
        let dir = dir.as_ref();
        let mut rvfi_paths = Vec::new();
        let harts = expected_harts.max(1);

        for hart in 0u32..harts {
            let candidates = [
                dir.join(format!("trace_rvfi_hart_{hart:08}.dasm")),
                dir.join(format!("trace_hart_{hart}.dasm")),
            ];
            let Some(path) = candidates.iter().find(|path| path.is_file()) else {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "missing CVA6 RVFI trace for hart{hart}: tried {}",
                        candidates
                            .iter()
                            .map(|p| p.display().to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
                .into());
            };
            rvfi_paths.push(path.to_path_buf());
        }

        Ok(Self { rvfi_paths })
    }
}

pub fn analyze_traces(config: &TraceConfig) -> Result<RvfiTrace, CVA6Error> {
    if config.rvfi_paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no CVA6 RVFI traces configured for analysis",
        )
        .into());
    }

    let mut traces = Vec::with_capacity(config.rvfi_paths.len());
    for (index, path) in config.rvfi_paths.iter().enumerate() {
        info!("Analyzing RVFI trace from {:?}", path);
        let hart_id = trace_hart_id_from_path(path).unwrap_or(index as u32);
        traces.push(parse_rvfi_file(path, hart_id)?);
    }

    let rvfi = merge_rvfi_traces(traces)?;

    let total_reg_writes: usize = rvfi.register_writes.values().map(|v| v.len()).sum();
    let total_mem_writes: usize = rvfi.memory_writes.values().map(|v| v.len()).sum();
    let total_timing_records = rvfi.instruction_timings.len();
    debug!(
        "RVFI trace parsed: {} PCs with register writes (total {}), {} PCs with memory writes (total {}), {} PCs with exceptions, {} PCs with timing-only entries (total {})",
        rvfi.register_writes.len(),
        total_reg_writes,
        rvfi.memory_writes.len(),
        total_mem_writes,
        rvfi.exceptions.len(),
        rvfi.instruction_timings.len(),
        total_timing_records
    );

    info!("Trace analysis complete");
    Ok(rvfi)
}

fn merge_rvfi_traces(traces: Vec<RvfiTrace>) -> Result<RvfiTrace, CVA6Error> {
    let mut merged = RvfiTrace::default();

    for trace in traces {
        append_rvfi_trace_unchecked(&mut merged, trace)?;
    }

    merged.v2_terminals.sort_by_key(|entry| {
        (
            entry.hart_id,
            entry.timing.term_seq.unwrap_or(u64::MAX),
            entry.timing.commit_slot.unwrap_or(u32::MAX),
        )
    });
    let mut seen_tokens = HashSet::new();
    let mut last_term_by_hart = HashMap::new();
    let mut last_instret_by_hart = HashMap::new();
    for entry in &merged.v2_terminals {
        let token = entry
            .timing
            .token
            .ok_or_else(|| invalid_cva6_trace("CVA6 V2 terminal is missing token".to_string()))?;
        if !seen_tokens.insert((entry.hart_id, token)) {
            return Err(invalid_cva6_trace(format!(
                "duplicate CVA6 V2 token {} for hart {}",
                token, entry.hart_id
            )));
        }
        let term_seq = entry.timing.term_seq.unwrap_or(u64::MAX);
        if let Some(previous) = last_term_by_hart.insert(entry.hart_id, term_seq)
            && term_seq != previous + 1
        {
            return Err(invalid_cva6_trace(format!(
                "CVA6 hart {} term_seq jumped from {} to {}",
                entry.hart_id, previous, term_seq
            )));
        }
        if let Some(instret_seq) = entry.timing.instret_seq
            && let Some(previous) = last_instret_by_hart.insert(entry.hart_id, instret_seq)
            && instret_seq != previous + 1
        {
            return Err(invalid_cva6_trace(format!(
                "CVA6 hart {} instret_seq jumped from {} to {}",
                entry.hart_id, previous, instret_seq
            )));
        }
    }

    Ok(merged)
}

/// Append one parsed trace chunk without re-sorting or validating the complete
/// V2 stream.  Streaming CVA6 traces are appended in file order; doing a full
/// `merge_rvfi_traces` for every 25 ms poll made parsing quadratic in the
/// number of committed instructions.  The final merge still performs the
/// complete token/sequence validation once the child exits.
fn append_rvfi_trace_unchecked(
    destination: &mut RvfiTrace,
    trace: RvfiTrace,
) -> Result<(), CVA6Error> {
    for (key, writes) in trace.register_writes {
        let destination_writes = destination.register_writes.entry(key).or_default();
        for write in writes {
            // CX Trace V2 gives every dynamic instruction a unique token. A
            // repeated static PC can therefore be appended in O(1); scanning
            // the whole per-PC vector for a token on every row would turn
            // long loops into another quadratic parser hot spot. Duplicate
            // V2 terminals are rejected by the final merge validation.
            if write.token.is_some() {
                destination_writes.push(write);
                continue;
            }
            if let Some(existing) = destination_writes.iter_mut().find(|existing| {
                existing.token == write.token && existing.register == write.register
            }) {
                if register_write_should_replace(existing, &write) {
                    *existing = write;
                }
            } else {
                destination_writes.push(write);
            }
        }
    }
    for (key, writes) in trace.memory_writes {
        let destination_writes = destination.memory_writes.entry(key).or_default();
        for write in writes {
            // V2 memory side effects use the same unique dynamic token; keep
            // the append path O(1). Legacy token-less rows retain strict
            // replacement/conflict checking below.
            if write.token.is_some() {
                destination_writes.push(write);
                continue;
            }
            if let Some(existing) = destination_writes
                .iter_mut()
                .find(|existing| existing.token == write.token && existing.address == write.address)
            {
                if !memory_write_payload_matches(existing, &write)
                    && !memory_write_should_replace(existing, &write)
                {
                    return Err(invalid_cva6_trace(format!(
                        "conflicting CVA6 memory write at hart={} pc=0x{:x} addr=0x{:x}",
                        key.hart_id, key.pc, write.address
                    )));
                }
                if memory_write_should_replace(existing, &write) {
                    *existing = write;
                }
            } else {
                destination_writes.push(write);
            }
        }
    }
    for (key, reads) in trace.memory_reads {
        let destination_reads = destination.memory_reads.entry(key).or_default();
        for read in reads {
            if let Some(existing) = destination_reads.iter().find(|existing| {
                existing.token == read.token && existing.address == read.address
            }) {
                if !memory_read_payload_matches(existing, &read) {
                    return Err(invalid_cva6_trace(format!(
                        "conflicting CVA6 memory read at hart={} pc=0x{:x} addr=0x{:x} token={}",
                        key.hart_id, key.pc, read.address, read.token
                    )));
                }
            } else {
                destination_reads.push(read);
            }
        }
    }
    for (key, event) in trace.exceptions {
        if destination.exceptions.insert(key, event).is_some() {
            return Err(invalid_cva6_trace(format!(
                "duplicate CVA6 exception at hart={} pc=0x{:x}",
                key.hart_id, key.pc
            )));
        }
    }
    for (key, timing) in trace.instruction_timings {
        if let Some(existing) = destination.instruction_timings.get_mut(&key) {
            merge_instruction_timing(&mut existing.timing, &timing.timing);
        } else {
            destination.instruction_timings.insert(key, timing);
        }
    }
    destination.v2_terminals.extend(trace.v2_terminals);
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
    pub extension_override: Option<IsaExtensions>,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Result<Self, CVA6Error> {
        Ok(Self {
            work_dir,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
            extension_override: None,
        })
    }

    pub fn set_extension_override(&mut self, extensions: IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    pub fn resolved_extensions(&self) -> IsaExtensions {
        if let Some(extensions) = &self.extension_override {
            return extensions.clone();
        }

        isa_profiles().for_isa(self.isa_base).extensions.clone()
    }
}

pub struct Cva6Executor {
    config: ExecutorConfig,
}

impl Cva6Executor {
    pub fn new(config: ExecutorConfig) -> Self {
        debug!("Instantiating CVA6 executor with config: {:?}", config);
        Self { config }
    }

    fn get_cva6_binary(&self, multicore: bool) -> Result<PathBuf, CVA6Error> {
        let cov_mode = self.config.coverage_mode;
        let profiles = isa_profiles();
        let profile = profiles.for_isa(self.config.isa_base);
        let float_choice = profile.active_float_extension(&self.config.resolved_extensions());
        debug!("CVA6: Detected coverage mode: {:?}", cov_mode);

        let env_var = match (multicore, self.config.isa_base, cov_mode, float_choice) {
            (multicore, isa_base, _, FloatExtension::FDQ) => {
                return Err(CVA6Error::BuildElfError(format!(
                    "CVA6 {isa_base:?} does not provide a Q-capable wrapper (multicore={multicore})"
                )));
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Off, FloatExtension::None) => {
                CVA6_RV32_BINARY_ENV
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Full, FloatExtension::None) => {
                CVA6_RV32_COV_BINARY_ENV
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Light, FloatExtension::None) => {
                CVA6_RV32_COV_LIGHT_BINARY_ENV
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Off, FloatExtension::F) => {
                CVA6_RV32F_BINARY_ENV
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Full, FloatExtension::F) => {
                CVA6_RV32F_COV_BINARY_ENV
            }
            (false, ISABase::Rv32, coverage::CoverageMode::Light, FloatExtension::F) => {
                CVA6_RV32F_COV_LIGHT_BINARY_ENV
            }
            (false, ISABase::Rv64, coverage::CoverageMode::Off, _) => CVA6_RV64_BINARY_ENV,
            (false, ISABase::Rv64, coverage::CoverageMode::Full, _) => CVA6_RV64_COV_BINARY_ENV,
            (false, ISABase::Rv64, coverage::CoverageMode::Light, _) => {
                CVA6_RV64_COV_LIGHT_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Off, FloatExtension::None) => {
                CVA6_RV32_2HART_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Full, FloatExtension::None) => {
                CVA6_RV32_2HART_COV_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Light, FloatExtension::None) => {
                CVA6_RV32_2HART_COV_LIGHT_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Off, FloatExtension::F) => {
                CVA6_RV32F_2HART_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Full, FloatExtension::F) => {
                CVA6_RV32F_2HART_COV_BINARY_ENV
            }
            (true, ISABase::Rv32, coverage::CoverageMode::Light, FloatExtension::F) => {
                CVA6_RV32F_2HART_COV_LIGHT_BINARY_ENV
            }
            (true, ISABase::Rv64, coverage::CoverageMode::Off, _) => CVA6_RV64_2HART_BINARY_ENV,
            (true, ISABase::Rv64, coverage::CoverageMode::Full, _) => {
                CVA6_RV64_2HART_COV_BINARY_ENV
            }
            (true, ISABase::Rv64, coverage::CoverageMode::Light, _) => {
                CVA6_RV64_2HART_COV_LIGHT_BINARY_ENV
            }
            (multicore, ISABase::Rv32, _, FloatExtension::FD) => {
                return Err(CVA6Error::BuildElfError(format!(
                    "CVA6 RV32 does not provide an FD-capable wrapper (multicore={multicore})"
                )));
            }
        };

        debug!("CVA6: Using environment variable: {}", env_var);

        get_binary_from_env(env_var)
    }

    fn ensure_work_dir(&self, dir: &Path) -> Result<(), CVA6Error> {
        debug!("Ensuring work directory exists at {}", dir.display());
        fs::create_dir_all(dir)?;
        debug!("Work directory ready at {}", dir.display());
        Ok(())
    }

    fn cleanup_trace_files(&self, trace_dir: &Path) {
        for hart in 0u32..2u32 {
            let name = format!("trace_rvfi_hart_{hart:08}.dasm");
            let path = trace_dir.join(name);
            if !path.exists() {
                continue;
            }
            match fs::remove_file(&path) {
                Ok(_) => debug!("Removed stale trace file {}", path.display()),
                Err(err) => warn!(
                    "Failed to remove stale trace file {}: {}",
                    path.display(),
                    err
                ),
            }
        }
    }

    fn build_program(&self, per_hart: PerHartAsm<'_>) -> Result<String, CVA6Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        debug!(
            "Building assembly program for {} testcase instructions",
            total_insts
        );
        Ok(build_asm(per_hart, self.config.isa_base)?)
    }

    fn compile_and_run_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<RunArtifacts, CVA6Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Starting CVA6 compile-and-run flow with {} testcase instructions in {}",
            total_insts,
            run_dir.display()
        );
        self.ensure_work_dir(run_dir)?;
        self.cleanup_trace_files(run_dir);
        let harts = per_hart.len() as u32;

        let asm_path = run_dir.join("program.S");
        let program = self.build_program(per_hart)?;
        fs::write(&asm_path, &program)?;
        debug!("Assembly written to {}", asm_path.display());

        let extensions = self.config.resolved_extensions();
        let build_result = build_elf_with_extensions(&asm_path, &extensions, linker_script())
            .map_err(|err| {
                error!(
                    "Failed to build ELF for CVA6 execution (asm={}, isa={:?}, impl={:?}): {:#}",
                    asm_path.display(),
                    self.config.isa_base,
                    self.config.core_id.clone(),
                    err
                );
                err
            })?;
        info!(
            "ELF build complete: exe={}, disasm={}",
            build_result.executable_file.display(),
            build_result.disassembly_file.display()
        );

        self.invoke_cva6(run_dir, &build_result, harts)?;
        info!("CVA6 execution finished successfully");

        let trace_config = TraceConfig::from_run_directory_with_harts(run_dir, harts)?;
        debug!("Collecting traces using {:?}", trace_config);
        let summary = analyze_traces(&trace_config)?;
        info!("Trace parsing succeeded");

        Ok(RunArtifacts {
            rvfi: summary,
            disassembly_file: build_result.disassembly_file,
        })
    }

    /// Compile the program and run CVA6, but skip trace parsing / ExecutionOutput construction.
    ///
    /// Intended for fast batch workflows where only side-effects
    /// such as coverage.dat are needed.
    pub fn compile_and_run_only_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<(), CVA6Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Starting CVA6 compile-and-run (no trace analysis) with {} testcase instructions in {}",
            total_insts,
            run_dir.display()
        );
        self.ensure_work_dir(run_dir)?;
        self.cleanup_trace_files(run_dir);
        let harts = per_hart.len() as u32;

        let asm_path = run_dir.join("program.S");
        let program = self.build_program(per_hart)?;
        fs::write(&asm_path, &program)?;

        let extensions = self.config.resolved_extensions();
        let build_result = build_elf_with_extensions(&asm_path, &extensions, linker_script())
            .map_err(|err| {
                error!(
                    "Failed to build ELF for CVA6 execution (asm={}, isa={:?}, impl={:?}): {:#}",
                    asm_path.display(),
                    self.config.isa_base,
                    self.config.core_id.clone(),
                    err
                );
                err
            })?;

        self.invoke_cva6(run_dir, &build_result, harts)?;
        Ok(())
    }

    fn invoke_cva6(
        &self,
        run_dir: &Path,
        build_result: &ElfBuildResult,
        harts: u32,
    ) -> Result<(), CVA6Error> {
        let cva6_binary = self.get_cva6_binary(harts > 1)?;
        info!(
            "Invoking CVA6 binary {} with executable {}",
            cva6_binary.display(),
            build_result.executable_file.display()
        );
        if !is_command_available(&cva6_binary) {
            error!(
                "CVA6 binary not available at {} (not found as file or in PATH)",
                cva6_binary.display()
            );
            return Err(CVA6Error::BinaryNotFound {
                path: cva6_binary.display().to_string(),
            });
        }

        let riscv_root = env::var("RISCV").map_err(|_| CVA6Error::EnvVarNotSet {
            var: "RISCV".to_string(),
        })?;
        debug!("Using RISCV toolchain at {}", riscv_root);
        let nm_path = Path::new(&riscv_root)
            .join("bin")
            .join("riscv64-unknown-elf-nm");
        if !is_command_available(&nm_path) {
            error!(
                "RISCV toolchain missing nm executable at {} (not found as file or in PATH)",
                nm_path.display()
            );
            return Err(CVA6Error::BuildElfError(format!(
                "RISCV 工具链缺少 nm 可执行文件: {:?} (not found as file or in PATH)",
                nm_path
            )));
        }

        info!(
            "Locating tohost symbol using {} -B {}",
            nm_path.display(),
            build_result.executable_file.display()
        );
        let nm_output = Command::new(&nm_path)
            .arg("-B")
            .arg(&build_result.executable_file)
            .output()?;
        if !nm_output.status.success() {
            error!(
                "{} failed: {}",
                nm_path.display(),
                String::from_utf8_lossy(&nm_output.stderr)
            );
            return Err(CVA6Error::BuildElfError(format!(
                "`{}` failed to locate tohost symbol: {}",
                nm_path.display(),
                String::from_utf8_lossy(&nm_output.stderr)
            )));
        }

        let nm_stdout = String::from_utf8(nm_output.stdout).map_err(|e| {
            CVA6Error::BuildElfError(format!("Failed to parse nm output as UTF-8: {}", e))
        })?;
        let tohost_addr = nm_stdout
            .lines()
            .find_map(|line| {
                let mut parts = line.split_whitespace();
                let addr = parts.next()?;
                let _symbol_type = parts.next()?;
                let symbol = parts.next()?;
                if symbol == "tohost" {
                    Some(addr.to_string())
                } else {
                    None
                }
            })
            .ok_or_else(|| CVA6Error::BuildElfError("未能在 ELF 中找到 tohost 符号".to_string()))?;
        debug!("Located tohost symbol at 0x{}", tohost_addr);

        let use_coverage = self.config.coverage_mode.is_enabled();
        let coverage_path = if use_coverage {
            let path = run_dir.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            Some(path)
        } else {
            None
        };

        let mut cmd = Command::new(&cva6_binary);

        // CVA6 is executed with `current_dir(run_dir)`. Resolve the built ELF and trace
        // directory explicitly so path issues fail immediately instead of silently degrading.
        let elf_path = resolve_wrapper_elf_path(&build_result.executable_file, run_dir)?;
        let trace_dir = fs::canonicalize(run_dir).map_err(|err| {
            CVA6Error::BuildElfError(format!(
                "failed to canonicalize run directory {}: {err}",
                run_dir.display()
            ))
        })?;

        cmd.arg(&elf_path)
            .arg(format!("+elf_file={}", elf_path.display()))
            .arg(format!("+tohost_addr={}", tohost_addr))
            .arg(format!("+trace_log_dir={}", trace_dir.display()))
            .arg(format!("+num_harts={harts}"))
            .arg("+debug_disable");

        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }

        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Launching CVA6: {}", command_display);

        let mut child = cmd.spawn().map_err(|err| {
            CVA6Error::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: err,
            })
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture CVA6 stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture CVA6 stderr"))?;

        let stdout_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            let mut reader = BufReader::new(stdout_reader);
            reader.read_to_end(&mut buffer)?;
            Ok(buffer)
        });
        let stderr_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            let mut reader = BufReader::new(stderr_reader);
            reader.read_to_end(&mut buffer)?;
            Ok(buffer)
        });

        let timeout = self.config.timeout;
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut timed_out = false;
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            let current_trace_size = cva6_total_trace_size(run_dir, harts);
            if current_trace_size != last_trace_size {
                last_trace_size = current_trace_size;
                last_progress_at = Some(Instant::now());
            }
            if let Some(limit) = timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                timed_out = true;
                let _ = kill_child_process_group(&mut child);
                break child.wait()?;
            }
            thread::sleep(Duration::from_millis(50));
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| io::Error::other("CVA6 stdout reader thread panicked"))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| io::Error::other("CVA6 stderr reader thread panicked"))??;

        let stdout_path = run_dir.join("cva6_stdout.log");
        let stderr_path = run_dir.join("cva6_stderr.log");
        fs::write(&stdout_path, &stdout_bytes).map_err(|err| {
            error!(
                "Failed to persist CVA6 stdout to {}: {}",
                stdout_path.display(),
                err
            );
            CVA6Error::from(ProcessError::FileWriteFailed {
                path: stdout_path.clone(),
                source: err,
            })
        })?;
        fs::write(&stderr_path, &stderr_bytes).map_err(|err| {
            error!(
                "Failed to persist CVA6 stderr to {}: {}",
                stderr_path.display(),
                err
            );
            CVA6Error::from(ProcessError::FileWriteFailed {
                path: stderr_path.clone(),
                source: err,
            })
        })?;

        debug!(
            "CVA6 stdout saved to {} | stderr saved to {}",
            stdout_path.display(),
            stderr_path.display()
        );

        if timed_out {
            if let Some(limit) = timeout {
                error!(
                    "CVA6 execution timed out after {:?}. Logs saved to {} and {}",
                    limit,
                    stdout_path.display(),
                    stderr_path.display()
                );
                return Err(CVA6Error::from(ProcessError::TimedOut {
                    command: command_display,
                    timeout: limit,
                }));
            } else {
                unreachable!("timed_out implies timeout was set");
            }
        }

        if !status.success() {
            let stdout_text = String::from_utf8_lossy(&stdout_bytes).to_string();
            let stderr_text = String::from_utf8_lossy(&stderr_bytes).to_string();
            let combined_error = if stdout_text.trim().is_empty() {
                stderr_text.clone()
            } else if stderr_text.trim().is_empty() {
                stdout_text.clone()
            } else {
                format!("{stderr_text}\n--- stdout ---\n{stdout_text}")
            };
            error!(
                "CVA6 execution failed with status {:?}. Logs saved to {} and {}",
                status.code(),
                stdout_path.display(),
                stderr_path.display()
            );
            return Err(CVA6Error::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: combined_error,
            }));
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(CVA6Error::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    CVA6Error::from(ProcessError::ProcessFailed {
                        command: command_display.clone(),
                        stderr: format!(
                            "coverage enabled but failed to parse {}: {err}",
                            cov_path.display()
                        ),
                    })
                })?;

            info!("Coverage file written to {}", cov_path.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }

        debug!("CVA6 process exited successfully");
        Ok(())
    }
}

struct RunArtifacts {
    rvfi: RvfiTrace,
    disassembly_file: PathBuf,
}

impl Cva6Executor {
    pub fn execute<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, CVA6Error> {
        self.execute_with_typed_sequences(run_folder, per_hart, None)
    }

    /// Execute a run while retaining the generator's typed sequence mapping.
    ///
    /// The normal (non-streaming) path used to reconstruct the source mapping
    /// from the rendered assembly lines alone.  That is not sufficient for a
    /// pseudo such as `lla`: the objdump contains two architectural rows
    /// (`auipc` and `addi`) under one source line, while a best-effort textual
    /// match can associate the first row with the logical instruction.  The
    /// typed sequence mapper is contiguous and records both PCs under the same
    /// logical slot, so relocated-address effects observe the final `addi`
    /// value instead of the intermediate `auipc` value.
    pub fn execute_with_typed_sequences<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, CVA6Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Executing CVA6 run for {} testcase instructions",
            total_insts
        );
        let run_dir = run_folder.as_ref().to_owned();
        info!("Using CVA6 run directory {}", run_dir.display());

        let artifacts = self.compile_and_run_with_dir(&run_dir, per_hart)?;

        let RunArtifacts {
            rvfi,
            disassembly_file,
        } = artifacts;
        let harts = per_hart.len() as u32;

        let exception_count = rvfi.exceptions.len();
        info!("CVA6 run complete: {} exceptions (by PC)", exception_count);

        let perf = extract_perf_metrics_from_cva6_rvfi(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            &run_dir,
            &disassembly_file,
            &rvfi,
        )?;

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = cva6_section_labels_for_hart(harts, hart_id);
            let tracer_result =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                };
            let tracer = tracer_result.map_err(|e| {
                CVA6Error::from(ElfError::DumpLoadFailed {
                    path: disassembly_file.clone(),
                    source: e,
                })
            })?;
            let hart_output = build_execution_output(&rvfi, hart_id, &tracer);
            per_hart_out.insert(hart_id, hart_output);
        }

        let mut out = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        out.per_hart = per_hart_out;
        out.perf = perf;
        attach_cva6_v2_roi_metrics(&mut out.perf, &out.per_hart, &disassembly_file)?;
        Ok(out)
    }

    pub fn execute_streaming<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute_streaming_inner(
            run_folder.as_ref(),
            per_hart,
            typed_sequences,
            None,
            emit,
        ) {
            Ok(Some(perf)) => {
                emit(InstructionEvent::Completed { perf });
            }
            Ok(None) => {}
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: ImplExecutionError::from(error),
                });
            }
        }
    }

    pub fn execute_streaming_prepared<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute_streaming_inner(
            run_folder.as_ref(),
            per_hart,
            typed_sequences,
            Some(prepared),
            emit,
        ) {
            Ok(Some(perf)) => {
                emit(InstructionEvent::Completed { perf });
            }
            Ok(None) => {}
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: ImplExecutionError::from(error),
                });
            }
        }
    }

    pub fn prepare_for_streaming(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<PreparedExecution, CVA6Error> {
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;
        let asm_path = run_dir.join("program.S");
        let program = self.build_program(per_hart)?;
        fs::write(&asm_path, &program)?;
        let extensions = self.config.resolved_extensions();
        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = cva6_section_labels_for_hart(harts, hart_id);
            let tracer = if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id)
            {
                Tracer::new_for_sequences_with_section_labels(
                    sequences,
                    &build.disassembly_file,
                    section_labels,
                    self.config.isa_base,
                )
            } else {
                Tracer::new_with_section_labels(
                    hart_insts,
                    &build.disassembly_file,
                    section_labels,
                    self.config.isa_base,
                )
            }
            .map_err(|source| {
                CVA6Error::from(ElfError::DumpLoadFailed {
                    path: build.disassembly_file.clone(),
                    source,
                })
            })?;
            tracers.insert(hart_id, tracer);
        }
        riscv_fuzz_toolchain::commit_prepared_elf(
            self.config.core_id.clone(),
            self.config.isa_base,
            run_dir,
            &build,
            &tracers,
        )
        .map_err(CVA6Error::BuildElfError)
    }

    fn execute_streaming_inner(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, CVA6Error> {
        if self.config.isa_base != ISABase::Rv32 && self.config.isa_base != ISABase::Rv64 {
            return Err(CVA6Error::Config(ConfigError::UnsupportedIsaBase {
                core_id: "cva6".to_string(),
                isa_base: self.config.isa_base.to_string(),
            }));
        }
        self.ensure_work_dir(run_dir)?;
        self.cleanup_trace_files(run_dir);
        let harts = per_hart.len() as u32;
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(CVA6Error::BuildElfError(
                    "prepared CVA6 provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_dir, prepared)
                .map_err(CVA6Error::BuildElfError)?
        } else {
            let asm_path = run_dir.join("program.S");
            let program = self.build_program(per_hart)?;
            fs::write(&asm_path, &program)?;
            let extensions = self.config.resolved_extensions();
            build_elf_with_extensions(&asm_path, &extensions, linker_script()).map_err(|err| {
                error!(
                    "Failed to build ELF for CVA6 streaming (asm={}, isa={:?}, impl={:?}): {:#}",
                    asm_path.display(),
                    self.config.isa_base,
                    self.config.core_id.clone(),
                    err
                );
                err
            })?
        };

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = cva6_section_labels_for_hart(harts, hart_id);
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &build.disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &build.disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|source| {
                    CVA6Error::from(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source,
                    })
                })?;
            tracers.insert(hart_id, tracer);
        }

        let cva6_binary = self.get_cva6_binary(harts > 1)?;
        if !is_command_available(&cva6_binary) {
            return Err(CVA6Error::BinaryNotFound {
                path: cva6_binary.display().to_string(),
            });
        }
        let riscv_root = env::var("RISCV").map_err(|_| CVA6Error::EnvVarNotSet {
            var: "RISCV".to_string(),
        })?;
        let nm_path = Path::new(&riscv_root)
            .join("bin")
            .join("riscv64-unknown-elf-nm");
        if !is_command_available(&nm_path) {
            return Err(CVA6Error::BuildElfError(format!(
                "RISCV 工具链缺少 nm 可执行文件: {:?} (not found as file or in PATH)",
                nm_path
            )));
        }
        let nm_output = Command::new(&nm_path)
            .arg("-B")
            .arg(&build.executable_file)
            .output()?;
        if !nm_output.status.success() {
            return Err(CVA6Error::BuildElfError(format!(
                "`{}` failed to locate tohost symbol: {}",
                nm_path.display(),
                String::from_utf8_lossy(&nm_output.stderr)
            )));
        }
        let nm_stdout = String::from_utf8(nm_output.stdout).map_err(|error| {
            CVA6Error::BuildElfError(format!("Failed to parse nm output as UTF-8: {error}"))
        })?;
        let tohost_addr = nm_stdout
            .lines()
            .find_map(|line| {
                let mut parts = line.split_whitespace();
                let addr = parts.next()?;
                let _symbol_type = parts.next()?;
                let symbol = parts.next()?;
                (symbol == "tohost").then(|| addr.to_string())
            })
            .ok_or_else(|| CVA6Error::BuildElfError("未能在 ELF 中找到 tohost 符号".to_string()))?;

        let coverage_path = if self.config.coverage_mode.is_enabled() {
            let path = run_dir.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            Some(path)
        } else {
            None
        };
        let elf_path = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;
        let trace_dir = fs::canonicalize(run_dir).map_err(|err| {
            CVA6Error::BuildElfError(format!(
                "failed to canonicalize run directory {}: {err}",
                run_dir.display()
            ))
        })?;
        let mut cmd = Command::new(&cva6_binary);
        cmd.arg(&elf_path)
            .arg(format!("+elf_file={}", elf_path.display()))
            .arg(format!("+tohost_addr={}", tohost_addr))
            .arg(format!("+trace_log_dir={}", trace_dir.display()))
            .arg(format!("+num_harts={harts}"))
            .arg("+debug_disable");
        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Launching CVA6 streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            CVA6Error::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture CVA6 stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture CVA6 stderr"))?;
        let stdout_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            BufReader::new(stdout_reader).read_to_end(&mut buffer)?;
            Ok(buffer)
        });
        let stderr_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            BufReader::new(stderr_reader).read_to_end(&mut buffer)?;
            Ok(buffer)
        });

        let mut delta = StreamingOutputDelta::new();
        let mut trace_states = BTreeMap::<u32, StreamingTraceTailState>::new();
        let mut last_progress_at = Some(Instant::now());
        // Building a complete `HartExecutionOutput` walks every V2 terminal
        // seen so far.  CVA6 can append hundreds of thousands of terminals;
        // rebuilding that output on every 25 ms poll is quadratic and can
        // starve the simulator's output pipes.  Emit sufficiently large
        // append-only batches while retaining the final exact snapshot (and
        // therefore the first-difference semantics of StreamingOutputDelta).
        let mut last_stream_snapshot_terminal_count = 0usize;
        // Keep snapshots coarse for the long polling traces produced by the
        // dual-hart CVA6 sweep.  The final snapshot remains exact; frequent
        // full-history materialization only repeats work and can dominate the
        // parser runtime without improving the diff frontier.
        const STREAM_SNAPSHOT_BATCH_TERMINALS: usize = 1_048_576;
        let mut timed_out = None;
        let mut status = None;
        loop {
            let exited = if let Some(exit_status) = child.try_wait()? {
                status = Some(exit_status);
                true
            } else {
                false
            };

            let (saw_new_bytes, parsed_new_content) =
                parse_streaming_cva6_trace_updates(run_dir, harts, &mut trace_states, exited)?;
            if saw_new_bytes {
                last_progress_at = Some(Instant::now());
            }
            let streamed_terminal_count = trace_states
                .values()
                .map(|state| state.trace.v2_terminals.len())
                .sum::<usize>();
            if parsed_new_content
                && cva6_states_have_stable_streaming_identity(
                    &trace_states,
                    tracers.keys().copied(),
                )
                && (exited
                    || streamed_terminal_count
                        >= last_stream_snapshot_terminal_count
                            .saturating_add(STREAM_SNAPSHOT_BATCH_TERMINALS))
            {
                let ready = streaming_snapshot_from_cva6_states(&trace_states, &tracers, false);
                last_stream_snapshot_terminal_count = streamed_terminal_count;
                if !delta.emit_per_hart_delta(&ready, false, emit) {
                    let _ = kill_child_process_group(&mut child);
                    let _ = child.wait();
                    let _ = join_cva6_log_thread(stdout_handle, "stdout")?;
                    let _ = join_cva6_log_thread(stderr_handle, "stderr")?;
                    return Ok(None);
                }
            }

            if exited {
                break;
            }
            if let Some(limit) = self.config.timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                timed_out = Some(limit);
                let _ = kill_child_process_group(&mut child);
                status = Some(child.wait()?);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        let stdout_bytes = join_cva6_log_thread(stdout_handle, "stdout")?;
        let stderr_bytes = join_cva6_log_thread(stderr_handle, "stderr")?;
        let stdout_path = run_dir.join("cva6_stdout.log");
        let stderr_path = run_dir.join("cva6_stderr.log");
        fs::write(&stdout_path, &stdout_bytes).map_err(|err| {
            CVA6Error::from(ProcessError::FileWriteFailed {
                path: stdout_path.clone(),
                source: err,
            })
        })?;
        fs::write(&stderr_path, &stderr_bytes).map_err(|err| {
            CVA6Error::from(ProcessError::FileWriteFailed {
                path: stderr_path.clone(),
                source: err,
            })
        })?;

        if let Some(limit) = timed_out {
            return Err(CVA6Error::from(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }
        let status = match status {
            Some(status) => status,
            None => child.wait()?,
        };
        if !status.success() {
            let stdout_text = String::from_utf8_lossy(&stdout_bytes).to_string();
            let stderr_text = String::from_utf8_lossy(&stderr_bytes).to_string();
            let combined_error = if stdout_text.trim().is_empty() {
                stderr_text
            } else if stderr_text.trim().is_empty() {
                stdout_text
            } else {
                format!("{stderr_text}\n--- stdout ---\n{stdout_text}")
            };
            return Err(CVA6Error::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: combined_error,
            }));
        }

        let final_rvfi = if trace_states.is_empty() {
            let trace_config = TraceConfig::from_run_directory_with_harts(run_dir, harts)?;
            analyze_traces(&trace_config)?
        } else {
            let merged = merge_rvfi_traces(
                trace_states
                    .values()
                    .map(|state| state.trace.clone())
                    .collect::<Vec<_>>(),
            )?;
            if merged.has_content() {
                merged
            } else {
                let trace_config = TraceConfig::from_run_directory_with_harts(run_dir, harts)?;
                analyze_traces(&trace_config)?
            }
        };
        let ready = streaming_snapshot_from_cva6_trace(&final_rvfi, &tracers, true);
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(CVA6Error::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    CVA6Error::from(ProcessError::ProcessFailed {
                        command: command_display.clone(),
                        stderr: format!(
                            "coverage enabled but failed to parse {}: {err}",
                            cov_path.display()
                        ),
                    })
                })?;
            info!("Coverage file written to {}", cov_path.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }

        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let mut perf = PerfMetrics {
            global_cycles: parse_global_cycles_from_text(&stdout),
            ..Default::default()
        };
        attach_cva6_v2_roi_metrics(&mut perf, &ready, &build.disassembly_file)?;
        Ok(Some(perf))
    }
}

fn cva6_trace_path_candidates(run_dir: &Path, hart: u32) -> [PathBuf; 2] {
    [
        run_dir.join(format!("trace_rvfi_hart_{hart:08}.dasm")),
        run_dir.join(format!("trace_hart_{hart}.dasm")),
    ]
}

fn cva6_total_trace_size(run_dir: &Path, harts: u32) -> u64 {
    (0..harts.max(1))
        .flat_map(|hart| cva6_trace_path_candidates(run_dir, hart))
        .filter_map(|path| fs::metadata(path).ok().map(|metadata| metadata.len()))
        .sum()
}

#[derive(Debug, Default)]
struct StreamingTraceTailState {
    read_offset: u64,
    pending: Vec<u8>,
    trace: RvfiTrace,
}

#[derive(Debug, Default, Clone, Copy)]
struct StreamingTraceTailUpdate {
    saw_new_bytes: bool,
    parsed_new_content: bool,
}

impl StreamingTraceTailState {
    fn ingest_path(
        &mut self,
        path: &Path,
        hart_id: u32,
        include_trailing_partial: bool,
    ) -> Result<StreamingTraceTailUpdate, CVA6Error> {
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(StreamingTraceTailUpdate::default());
            }
            Err(error) => return Err(error.into()),
        };

        if metadata.len() < self.read_offset {
            self.read_offset = 0;
            self.pending.clear();
            self.trace = RvfiTrace::default();
        }

        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(self.read_offset))?;
        let mut new_bytes = Vec::new();
        file.read_to_end(&mut new_bytes)?;
        self.read_offset += new_bytes.len() as u64;

        let mut update = StreamingTraceTailUpdate {
            saw_new_bytes: !new_bytes.is_empty(),
            parsed_new_content: false,
        };
        if self.pending.is_empty() && new_bytes.is_empty() {
            return Ok(update);
        }

        let mut buffered = std::mem::take(&mut self.pending);
        buffered.extend_from_slice(&new_bytes);
        let Some(complete_len) = complete_line_prefix_len(&buffered, include_trailing_partial)
        else {
            self.pending = buffered;
            return Ok(update);
        };

        let complete_bytes = buffered[..complete_len].to_vec();
        self.pending = buffered[complete_len..].to_vec();
        let delta = parse_rvfi(Cursor::new(complete_bytes), hart_id)?;
        if delta.has_content() {
            append_rvfi_trace_unchecked(&mut self.trace, delta)?;
            update.parsed_new_content = true;
        }
        Ok(update)
    }
}

fn parse_streaming_cva6_trace_updates(
    run_dir: &Path,
    harts: u32,
    states: &mut BTreeMap<u32, StreamingTraceTailState>,
    include_trailing_partial: bool,
) -> Result<(bool, bool), CVA6Error> {
    let mut saw_new_bytes = false;
    let mut parsed_new_content = false;

    for hart in 0..harts.max(1) {
        let Some(path) = cva6_trace_path_candidates(run_dir, hart)
            .into_iter()
            .find(|candidate| candidate.is_file())
        else {
            continue;
        };
        let state = states.entry(hart).or_default();
        let update = state.ingest_path(&path, hart, include_trailing_partial)?;
        saw_new_bytes |= update.saw_new_bytes;
        parsed_new_content |= update.parsed_new_content;
    }

    Ok((saw_new_bytes, parsed_new_content))
}

fn cva6_states_have_stable_streaming_identity(
    states: &BTreeMap<u32, StreamingTraceTailState>,
    hart_ids: impl IntoIterator<Item = u32>,
) -> bool {
    hart_ids.into_iter().all(|hart_id| {
        states
            .get(&hart_id)
            .is_some_and(|state| state.trace.has_v2_for_hart(hart_id))
    })
}

fn streaming_snapshot_from_cva6_states(
    states: &BTreeMap<u32, StreamingTraceTailState>,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| {
            let output = if let Some(state) = states.get(hart_id) {
                let v2_write_index = V2WriteIndex::new(&state.trace);
                build_execution_output_streaming_with_index(
                    &state.trace,
                    *hart_id,
                    tracer,
                    &v2_write_index,
                )
            } else {
                let empty = RvfiTrace::default();
                let v2_write_index = V2WriteIndex::new(&empty);
                build_execution_output_streaming_with_index(
                    &empty,
                    *hart_id,
                    tracer,
                    &v2_write_index,
                )
            };
            (*hart_id, output)
        })
        .collect::<BTreeMap<_, _>>();
    if final_snapshot {
        return per_hart;
    }

    let stable_before_cycle_by_hart = tracers
        .keys()
        .map(|hart_id| {
            let stable = states.get(hart_id).and_then(|state| {
                if state.trace.has_v2_for_hart(*hart_id) {
                    state
                        .trace
                        .v2_terminals
                        .iter()
                        .filter(|entry| entry.hart_id == *hart_id)
                        .filter_map(|entry| entry.timing.clk_end)
                        .max()
                } else {
                    state
                        .trace
                        .instruction_timings
                        .iter()
                        .filter(|(key, _)| key.hart_id == *hart_id)
                        .filter_map(|(_, entry)| entry.timing.clk_start.or(entry.timing.clk_end))
                        .max()
                }
            });
            (*hart_id, stable)
        })
        .collect::<BTreeMap<_, _>>();
    filter_per_hart_output_for_streaming_by_tracer(
        &per_hart,
        tracers,
        &stable_before_cycle_by_hart,
        false,
    )
}

fn streaming_snapshot_from_cva6_trace(
    rvfi: &RvfiTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    let v2_write_index = V2WriteIndex::new(rvfi);
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| {
            (
                *hart_id,
                build_execution_output_with_index(rvfi, *hart_id, tracer, &v2_write_index),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if final_snapshot {
        per_hart
    } else {
        let stable_before_cycle_by_hart = tracers
            .keys()
            .map(|hart_id| {
                let stable = if rvfi.has_v2_for_hart(*hart_id) {
                    rvfi.v2_terminals
                        .iter()
                        .filter(|entry| entry.hart_id == *hart_id)
                        .filter_map(|entry| entry.timing.clk_end)
                        .max()
                } else {
                    rvfi.instruction_timings
                        .iter()
                        .filter(|(key, _)| key.hart_id == *hart_id)
                        .filter_map(|(_, entry)| entry.timing.clk_start.or(entry.timing.clk_end))
                        .max()
                };
                (*hart_id, stable)
            })
            .collect::<BTreeMap<_, _>>();
        filter_per_hart_output_for_streaming_by_tracer(
            &per_hart,
            tracers,
            &stable_before_cycle_by_hart,
            false,
        )
    }
}

fn join_cva6_log_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, CVA6Error> {
    handle
        .join()
        .map_err(|_| {
            CVA6Error::from(io::Error::other(format!(
                "CVA6 {stream_name} reader thread panicked"
            )))
        })?
        .map_err(CVA6Error::from)
}

fn extract_perf_metrics_from_cva6_rvfi(
    _isa_base: ISABase,
    _riscv_impl: String,
    _harts: u32,
    _perf_enabled: bool,
    run_dir: &Path,
    _dump_path: &Path,
    _rvfi: &RvfiTrace,
) -> Result<PerfMetrics, CVA6Error> {
    let stdout_path = run_dir.join("cva6_stdout.log");
    let stdout = fs::read_to_string(&stdout_path).map_err(|err| {
        CVA6Error::IoError(io::Error::new(
            err.kind(),
            format!(
                "failed to read CVA6 stdout log {}: {err}",
                stdout_path.display()
            ),
        ))
    })?;

    Ok(PerfMetrics {
        global_cycles: parse_global_cycles_from_text(&stdout),
        ..Default::default()
    })
}

fn attach_cva6_v2_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    dump_path: &Path,
) -> Result<(), CVA6Error> {
    static SYMBOL_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"^(?P<addr>[0-9a-fA-F]+)\s+<(?P<symbol>[^>]+)>:\s*$").unwrap());
    let v2_harts = per_hart
        .iter()
        .filter(|(_, output)| output.instructions.iter().any(|row| row.timing.is_v2()))
        .map(|(hart_id, _)| *hart_id)
        .collect::<Vec<_>>();
    if v2_harts.is_empty() {
        return Ok(());
    }
    let dump = fs::read_to_string(dump_path)?;
    let wanted = v2_harts
        .iter()
        .flat_map(|hart| {
            [
                format!("cx_roi_begin_h{hart}"),
                format!("cx_roi_end_h{hart}"),
            ]
        })
        .collect::<HashSet<_>>();
    let mut symbols = HashMap::new();
    for line in dump.lines() {
        let Some(cap) = SYMBOL_RE.captures(line.trim()) else {
            continue;
        };
        let symbol = cap.name("symbol").map(|value| value.as_str()).unwrap_or("");
        if !wanted.contains(symbol) {
            continue;
        }
        let raw_addr = cap.name("addr").map(|value| value.as_str()).unwrap_or("");
        let addr = u64::from_str_radix(raw_addr, 16).map_err(|source| {
            CVA6Error::from(ParseError::HexParseError {
                value: raw_addr.to_string(),
                source,
            })
        })?;
        symbols.insert(symbol.to_string(), addr);
    }
    for hart_id in v2_harts {
        let begin_name = format!("cx_roi_begin_h{hart_id}");
        let end_name = format!("cx_roi_end_h{hart_id}");
        let begin = symbols
            .get(&begin_name)
            .copied()
            .ok_or_else(|| CVA6Error::BuildElfError(format!("missing ROI marker {begin_name}")))?;
        let end = symbols
            .get(&end_name)
            .copied()
            .ok_or_else(|| CVA6Error::BuildElfError(format!("missing ROI marker {end_name}")))?;
        let metrics = HartPerfMetrics::measure_roi(&per_hart[&hart_id], begin, end)
            .map_err(|error| CVA6Error::BuildElfError(error.to_string()))?;
        perf.per_hart.insert(hart_id, metrics);
    }
    Ok(())
}

/// Build ExecutionOutput from CVA6 trace (matching Rocket's approach)
fn build_execution_output(rvfi: &RvfiTrace, hart_id: u32, tracer: &Tracer) -> HartExecutionOutput {
    let v2_write_index = V2WriteIndex::new(rvfi);
    build_execution_output_with_index(rvfi, hart_id, tracer, &v2_write_index)
}

fn build_execution_output_with_index(
    rvfi: &RvfiTrace,
    hart_id: u32,
    tracer: &Tracer,
    v2_write_index: &V2WriteIndex<'_>,
) -> HartExecutionOutput {
    if rvfi.has_v2_for_hart(hart_id) {
        return build_v2_execution_output(rvfi, hart_id, tracer, true, v2_write_index);
    }
    let observed_pcs = rvfi.observed_pcs_for_hart(hart_id);

    build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = rvfi
                .register_writes_for_hart_pc(hart_id, pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .map(|write| TraitRegisterValue {
                    name: write.register.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            regs.sort_by(|a, b| compare_register_names(&a.name, &b.name));
            regs
        },
        |pc| {
            let mut mems = rvfi
                .memory_writes_for_hart_pc(hart_id, pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .flat_map(store_bytes_from_write)
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            rvfi.exception_for_hart_pc(hart_id, pc)
                .map(|event| {
                    vec![if let Some(code) = event.code {
                        ExceptionCause::from_code(code, event.kind.clone())
                    } else {
                        warn!(
                            "CVA6: unknown exception kind '{}' at PC 0x{:x}",
                            event.kind, event.pc
                        );
                        ExceptionCause::unknown(event.kind.clone())
                    }]
                })
                .unwrap_or_default()
        },
        |pc| {
            let mut timing_opt: Option<(u64, u64, InstructionTiming)> = None;
            if let Some(writes) = rvfi.register_writes_for_hart_pc(hart_id, pc) {
                for write in writes {
                    if write.timing.is_recorded() {
                        let timing_end = write
                            .timing
                            .clk_end
                            .unwrap_or(write.timing.clk_start.unwrap_or(0));
                        if timing_opt
                            .as_ref()
                            .map(|(existing_pc, existing_end, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && timing_end >= *existing_end)
                            })
                            .unwrap_or(true)
                        {
                            timing_opt = Some((pc, timing_end, write.timing.clone()));
                        }
                    }
                }
            }
            if let Some(writes) = rvfi.memory_writes_for_hart_pc(hart_id, pc) {
                for write in writes {
                    if write.timing.is_recorded() {
                        let timing_end = write
                            .timing
                            .clk_end
                            .unwrap_or(write.timing.clk_start.unwrap_or(0));
                        if timing_opt
                            .as_ref()
                            .map(|(existing_pc, existing_end, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && timing_end >= *existing_end)
                            })
                            .unwrap_or(true)
                        {
                            timing_opt = Some((pc, timing_end, write.timing.clone()));
                        }
                    }
                }
            }
            if let Some(event) = rvfi.exception_for_hart_pc(hart_id, pc)
                && event.timing.is_recorded()
            {
                let timing_end = event
                    .timing
                    .clk_end
                    .unwrap_or(event.timing.clk_start.unwrap_or(0));
                if timing_opt
                    .as_ref()
                    .map(|(existing_pc, existing_end, _)| {
                        pc > *existing_pc || (pc == *existing_pc && timing_end >= *existing_end)
                    })
                    .unwrap_or(true)
                {
                    timing_opt = Some((pc, timing_end, event.timing.clone()));
                }
            }
            if let Some(entry) = rvfi.instruction_timing_for_hart_pc(hart_id, pc)
                && entry.timing.is_recorded()
            {
                let timing_end = entry
                    .timing
                    .clk_end
                    .unwrap_or(entry.timing.clk_start.unwrap_or(0));
                if timing_opt
                    .as_ref()
                    .map(|(existing_pc, existing_end, _)| {
                        pc > *existing_pc || (pc == *existing_pc && timing_end >= *existing_end)
                    })
                    .unwrap_or(true)
                {
                    timing_opt = Some((pc, timing_end, entry.timing.clone()));
                }
            }
            timing_opt.map(|(_, _, timing)| timing).unwrap_or_default()
        },
    )
}

/// Build a live CVA6 V2 snapshot from a per-hart append-only trace.  The V2
/// parser preserves `term_seq` order within each hart, so sorting the complete
/// history on every streaming batch is unnecessary.  The final snapshot still
/// goes through the strictly sorted path above.
fn build_execution_output_streaming_with_index(
    rvfi: &RvfiTrace,
    hart_id: u32,
    tracer: &Tracer,
    v2_write_index: &V2WriteIndex<'_>,
) -> HartExecutionOutput {
    if rvfi.has_v2_for_hart(hart_id) {
        return build_v2_execution_output(rvfi, hart_id, tracer, false, v2_write_index);
    }
    build_execution_output_with_index(rvfi, hart_id, tracer, v2_write_index)
}

fn build_v2_execution_output(
    rvfi: &RvfiTrace,
    hart_id: u32,
    tracer: &Tracer,
    sort_terminals: bool,
    v2_write_index: &V2WriteIndex<'_>,
) -> HartExecutionOutput {
    let mut terminals = rvfi
        .v2_terminals
        .iter()
        .filter(|entry| entry.hart_id == hart_id)
        .collect::<Vec<_>>();
    if sort_terminals {
        terminals.sort_by_key(|entry| {
            (
                entry.timing.term_seq.unwrap_or(u64::MAX),
                entry.timing.commit_slot.unwrap_or(u32::MAX),
            )
        });
    }
    let mut instructions = Vec::with_capacity(terminals.len());
    for terminal in terminals {
        let Some(token) = terminal.timing.token else {
            continue;
        };
        let Some(traced) = tracer.instruction_for_pc(&terminal.pc) else {
            warn!(
                "CVA6 V2 terminal PC 0x{:x} token {} is absent from ELF dump",
                terminal.pc, token
            );
            continue;
        };
        let Some(instruction) = traced
            .source_instruction
            .clone()
            .or_else(|| traced.parsed_disassembly.clone())
        else {
            warn!(
                "CVA6 V2 instruction at PC 0x{:x} token {} could not be decoded",
                terminal.pc, token
            );
            continue;
        };
        let mut register_writes = v2_write_index
            .register_writes_for(hart_id, terminal.pc, token)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .map(|write| TraitRegisterValue {
                name: write.register.clone(),
                value: u128::from(write.value),
                observed_bits: None,
            })
            .collect::<Vec<_>>();
        register_writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));
        let mut memory_writes = v2_write_index
            .memory_writes_for(hart_id, terminal.pc, token)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .flat_map(|write| store_bytes_from_write(*write))
            .map(|(addr, value)| TraitMemValue { addr, value })
            .collect::<Vec<_>>();
        memory_writes.sort_by_key(|write| write.addr);
        let memory_reads = v2_write_index.memory_reads_for(hart_id, terminal.pc, token).map(|reads| {
            reads
                .iter()
                .map(|read| MemoryReadObservation {
                    address: read.address,
                    width_bytes: read.width,
                    value: u128::from(read.value),
                    event_id: ProviderMemoryEventId {
                        provider: "cva6".to_string(),
                        hart_id,
                        token: read.token,
                    },
                    source: MemoryReadObservationSource {
                        provider: "cva6".to_string(),
                        interface: "rvfi_v2_load_sideband".to_string(),
                    },
                    read_from: None,
                })
                .collect()
        });
        let exceptions =
            if terminal.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap) {
                let cause = terminal.cause.unwrap_or(u64::MAX);
                vec![ExceptionCause::from_code(cause, format!("0x{cause:x}"))]
            } else {
                Vec::new()
            };
        instructions.push(AsmInstructionExecution {
            pc: terminal.pc,
            instruction,
            source_annotation: traced.source_line.clone(),
            trace_inst_id: traced
                .trace_inst_local_index
                .map(|index| TraceInstId::new(hart_id, index)),
            exceptions,
            register_writes,
            memory_writes,
            memory_reads,
            timing: terminal.timing.clone(),
            machine_encoding: None,
        });
    }
    HartExecutionOutput {
        hart_id,
        instructions,
    }
}

fn cva6_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "exit:")],
    }
}

/// Extract bytes from CVA6 memory write using mask
/// The mask indicates which bytes in an 8-byte aligned block are accessed.
/// Each bit in the mask corresponds to a byte offset within the aligned block.
fn store_bytes_from_write(write: &MemoryWrite) -> Vec<(u64, u8)> {
    debug_assert!(
        write.mask & !0xff == 0,
        "CVA6 parser must reject masks wider than one 8-byte data field"
    );
    let mask = write.mask;
    if mask == 0 {
        return Vec::new();
    }

    if !write.byte_writes.is_empty() {
        let mut bytes = write
            .byte_writes
            .iter()
            .map(|lane| (lane.address, lane.value))
            .collect::<Vec<_>>();
        bytes.sort_by_key(|(addr, _)| *addr);
        debug_assert!(
            bytes.len() == write.width || bytes.len() == mask.count_ones() as usize,
            "mask/width mismatch: mask=0x{mask:x}, width={}, bytes={}",
            write.width,
            bytes.len()
        );
        return bytes;
    }

    // Determine the start of the block covered by the mask. The RVFI log records the effective
    // address (base + offset), so recover the block base by subtracting the lowest asserted bit.
    let lowest_bit = mask.trailing_zeros() as u64;
    let base_addr = write.address.saturating_sub(lowest_bit);

    let mut bytes = Vec::with_capacity(write.width.max(1));
    let mut remaining = mask;
    while remaining != 0 {
        let bit_idx = remaining.trailing_zeros() as u64;
        let addr = base_addr + bit_idx;
        let shift = (bit_idx * 8) as u32;
        let value = ((write.value >> shift) & 0xFF) as u8;
        bytes.push((addr, value));
        remaining &= remaining - 1;
    }

    debug_assert!(
        bytes.len() == write.width || bytes.len() == mask.count_ones() as usize,
        "mask/width mismatch: mask=0x{mask:x}, width={}, bytes={}",
        write.width,
        bytes.len()
    );

    bytes
}

fn parse_rvfi_file<P: AsRef<Path>>(path: P, hart_id: u32) -> Result<RvfiTrace, CVA6Error> {
    let file = File::open(path.as_ref())?;
    let reader = BufReader::new(file);
    parse_rvfi(reader, hart_id)
}

/// Convert memory mask to byte count
/// The mask is a bitmap where each bit represents one byte in an 8-byte aligned block.
/// 0x01 (0b00000001) -> 1 byte at offset 0
/// 0x03 (0b00000011) -> 2 bytes at offset 0-1
/// 0x30 (0b00110000) -> 2 bytes at offset 4-5
/// 0x0f (0b00001111) -> 4 bytes at offset 0-3
/// 0xff (0b11111111) -> 8 bytes at offset 0-7
/// We count the total number of 1 bits to determine the access width.
fn mask_to_width(mask: u64) -> usize {
    if mask == 0 {
        return 0;
    }
    // Count total number of 1 bits in the mask
    mask.count_ones() as usize
}

fn validate_memory_mask(mask: u64, pc: u64, addr: u64) -> Result<(), CVA6Error> {
    if (mask & !0xff) != 0 {
        return Err(CVA6Error::from(LogParseError::InvalidLineFormat {
            line: format!(
                "CVA6 RVFI memory mask 0x{mask:x} selects lanes beyond the 8-byte data field at PC 0x{pc:x} addr=0x{addr:x}"
            ),
        }));
    }
    Ok(())
}

fn invalid_cva6_trace(message: impl Into<String>) -> CVA6Error {
    CVA6Error::from(LogParseError::InvalidLineFormat {
        line: message.into(),
    })
}

fn instruction_timing_bounds(timing: &InstructionTiming) -> Option<(u64, u64)> {
    if !timing.is_recorded() {
        return None;
    }

    if let (Some(start), Some(end)) = (timing.clk_start, timing.clk_end) {
        return (end >= start).then_some((start, end));
    }
    if let (Some(start), Some(span)) = (timing.clk_start, timing.clk_span) {
        return (span > 0)
            .then(|| start.checked_add(span - 1))
            .flatten()
            .map(|end| (start, end));
    }
    if let (Some(end), Some(span)) = (timing.clk_end, timing.clk_span) {
        return (span > 0)
            .then(|| end.checked_sub(span - 1))
            .flatten()
            .map(|start| (start, end));
    }
    if let Some(start) = timing.clk_start {
        return Some((start, start));
    }
    timing.clk_end.map(|end| (end, end))
}

fn timing_preference_key(timing: &InstructionTiming) -> Option<(u64, u64)> {
    instruction_timing_bounds(timing).map(|(start, end)| (end, start))
}

fn register_write_should_replace(existing: &RegisterWrite, candidate: &RegisterWrite) -> bool {
    match (
        timing_preference_key(&existing.timing),
        timing_preference_key(&candidate.timing),
    ) {
        (Some(existing_key), Some(candidate_key)) => candidate_key >= existing_key,
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (None, None) => true,
    }
}

fn memory_write_payload_matches(existing: &MemoryWrite, candidate: &MemoryWrite) -> bool {
    existing.address == candidate.address
        && existing.value == candidate.value
        && existing.width == candidate.width
        && existing.mask == candidate.mask
        && existing.instruction == candidate.instruction
        && existing.byte_writes == candidate.byte_writes
}

fn memory_read_payload_matches(existing: &MemoryRead, candidate: &MemoryRead) -> bool {
    existing.address == candidate.address
        && existing.width == candidate.width
        && existing.value == candidate.value
        && existing.mask == candidate.mask
        && existing.instruction == candidate.instruction
        && existing.token == candidate.token
}

fn scalar_integer_load_width_bytes(instruction: u32) -> Option<u8> {
    if instruction & 0x7f != 0b0000011 {
        return None;
    }
    match (instruction >> 12) & 0x7 {
        0b000 | 0b100 => Some(1),
        0b001 | 0b101 => Some(2),
        0b010 | 0b110 => Some(4),
        0b011 => Some(8),
        _ => None,
    }
}

fn memory_write_should_replace(existing: &MemoryWrite, candidate: &MemoryWrite) -> bool {
    match (
        timing_preference_key(&existing.timing),
        timing_preference_key(&candidate.timing),
    ) {
        (Some(existing_key), Some(candidate_key)) => candidate_key > existing_key,
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (None, None) => true,
    }
}

fn merge_instruction_timing(existing: &mut InstructionTiming, candidate: &InstructionTiming) {
    if !candidate.is_recorded() {
        return;
    }
    if !existing.is_recorded() {
        *existing = candidate.clone();
        return;
    }

    let start = [existing as &InstructionTiming, candidate]
        .into_iter()
        .filter_map(|timing| instruction_timing_bounds(timing).map(|(start, _)| start))
        .min();
    let end = [existing as &InstructionTiming, candidate]
        .into_iter()
        .filter_map(|timing| instruction_timing_bounds(timing).map(|(_, end)| end))
        .max();

    if let (Some(start), Some(end)) = (start, end) {
        *existing = InstructionTiming::new(Some(start), Some(end), None);
        return;
    }

    let clk_start = [existing.clk_start, candidate.clk_start]
        .into_iter()
        .flatten()
        .min();
    let clk_end = [existing.clk_end, candidate.clk_end]
        .into_iter()
        .flatten()
        .max();

    if let (Some(start), Some(end)) = (clk_start.or(clk_end), clk_end.or(clk_start)) {
        *existing = InstructionTiming::new(Some(start), Some(end), None);
        return;
    }

    let clk_span = [existing.clk_span, candidate.clk_span]
        .into_iter()
        .flatten()
        .max();
    *existing = InstructionTiming::new(None, None, clk_span);
}

fn parse_instruction_timing_from_text(text: &str) -> Result<InstructionTiming, CVA6Error> {
    static TIMING_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\bclk_(start|end|span)\s*[:=]\s*([0-9][0-9_]*)").unwrap());

    let mut clk_start = None;
    let mut clk_end = None;
    let mut clk_span = None;

    for cap in TIMING_RE.captures_iter(text) {
        let key = cap.get(1).map(|m| m.as_str()).unwrap_or_default();
        let raw = cap.get(2).map(|m| m.as_str()).unwrap_or_default();
        let normalized: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
        let value = normalized.parse::<u64>().map_err(|source| {
            CVA6Error::from(ParseError::IntParseError {
                value: raw.to_string(),
                source,
            })
        })?;
        match key {
            "start" => clk_start = Some(value),
            "end" => clk_end = Some(value),
            "span" => clk_span = Some(value),
            _ => {}
        }
    }

    Ok(InstructionTiming::new(clk_start, clk_end, clk_span))
}

fn parse_optional_trace_token(text: &str) -> Result<Option<u64>, CVA6Error> {
    static TOKEN_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\btoken\s*[:=]\s*([0-9][0-9_]*)").unwrap());
    let Some(cap) = TOKEN_RE.captures(text) else {
        return Ok(None);
    };
    let raw = cap.get(1).map(|value| value.as_str()).unwrap_or_default();
    let normalized: String = raw.chars().filter(|ch| ch.is_ascii_digit()).collect();
    normalized.parse::<u64>().map(Some).map_err(|source| {
        CVA6Error::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })
}

fn malformed_cva6_v2(line: &str, detail: impl Into<String>) -> CVA6Error {
    CVA6Error::MalformedCxTraceV2 {
        detail: detail.into(),
        line: line.to_string(),
    }
}

fn parse_cva6_v2_terminal(
    line: &str,
    expected_hart: u32,
) -> Result<Option<InstructionTrace>, CVA6Error> {
    if !line.starts_with("CXTRACE ") {
        return Ok(None);
    }
    let fields: HashMap<&str, &str> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|field| field.split_once('='))
        .collect();
    if fields.get("v").copied() != Some("2")
        || fields.get("event").copied() != Some("inst_terminal")
    {
        return Ok(None);
    }
    let required = |key: &str| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| malformed_cva6_v2(line, format!("missing {key}")))
    };
    let decimal = |key: &str| -> Result<u64, CVA6Error> {
        let raw = required(key)?;
        raw.parse::<u64>()
            .map_err(|_| malformed_cva6_v2(line, format!("invalid decimal {key}={raw}")))
    };
    if required("core")? != "cva6"
        || required("start_kind")? != "backend_alloc"
        || required("start_valid")? != "1"
    {
        return Err(malformed_cva6_v2(line, "invalid core/start metadata"));
    }
    let hart_id = u32::try_from(decimal("hart")?)
        .map_err(|_| malformed_cva6_v2(line, "hart does not fit u32"))?;
    if hart_id != expected_hart {
        return Err(malformed_cva6_v2(
            line,
            format!("line hart {hart_id} does not match trace file hart {expected_hart}"),
        ));
    }
    let terminal_kind = match required("end_kind")? {
        "arch_commit" => InstructionTerminalKind::ArchCommit,
        "precise_trap" => InstructionTerminalKind::PreciseTrap,
        other => return Err(malformed_cva6_v2(line, format!("invalid end_kind={other}"))),
    };
    let retired = required("retired")? == "1";
    let trap = required("trap")? == "1";
    if retired != (terminal_kind == InstructionTerminalKind::ArchCommit) || retired == trap {
        return Err(malformed_cva6_v2(
            line,
            "retired/trap disagree with end_kind",
        ));
    }
    let token = decimal("token")?;
    let term_seq = decimal("term_seq")?;
    let instret_seq = if retired {
        Some(decimal("instret_seq")?)
    } else {
        if required("instret_seq")? != "-" {
            return Err(malformed_cva6_v2(line, "trap must use instret_seq=-"));
        }
        None
    };
    let commit_slot = u32::try_from(decimal("commit_slot")?)
        .map_err(|_| malformed_cva6_v2(line, "commit_slot does not fit u32"))?;
    let parse_hex = |key: &str| -> Result<u64, CVA6Error> {
        let raw = required(key)?;
        u64::from_str_radix(raw.trim_start_matches("0x"), 16)
            .map_err(|_| malformed_cva6_v2(line, format!("invalid hex {key}={raw}")))
    };
    let pc = parse_hex("pc")?;
    let instruction = u32::try_from(parse_hex("insn")?)
        .map_err(|_| malformed_cva6_v2(line, "insn does not fit u32"))?;
    let insn_len = decimal("insn_len")?;
    if !matches!(insn_len, 2 | 4) {
        return Err(malformed_cva6_v2(line, "insn_len must be 2 or 4"));
    }
    let start = decimal("start_cycle")?;
    let end = decimal("end_cycle")?;
    let span = decimal("span")?;
    if start == 0 || end < start || span != end - start + 1 {
        return Err(malformed_cva6_v2(line, "invalid inclusive cycle interval"));
    }
    let cause = if retired {
        if required("cause")? != "none" {
            return Err(malformed_cva6_v2(line, "normal commit must use cause=none"));
        }
        0
    } else {
        parse_hex("cause")?
    };
    let _privilege = decimal("priv")?;
    Ok(Some(InstructionTrace {
        hart_id,
        pc,
        instruction: Some(instruction),
        cause: Some(cause),
        timing: InstructionTiming::new_v2(
            start,
            end,
            token,
            term_seq,
            instret_seq,
            commit_slot,
            terminal_kind,
        ),
    }))
}

fn trace_hart_id_from_path(path: &Path) -> Option<u32> {
    let name = path.file_name()?.to_str()?;
    if let Some(raw) = name
        .strip_prefix("trace_rvfi_hart_")
        .and_then(|value| value.strip_suffix(".dasm"))
    {
        return raw.parse().ok();
    }
    if let Some(raw) = name
        .strip_prefix("trace_hart_")
        .and_then(|value| value.strip_suffix(".dasm"))
    {
        return raw.parse().ok();
    }
    None
}

fn parse_rvfi<R: std::io::BufRead>(reader: R, hart_id: u32) -> Result<RvfiTrace, CVA6Error> {
    // CVA6 RVFI log patterns (with mandatory masks):
    // Register write (no load): "3 0x<PC> (0x<instr>) x<reg> 0x<value>" or "f<reg>"
    // Load instruction: "3 0x<PC> (0x<instr>) x<reg> 0x<value> mem 0x<addr> 0x<rmask>"
    // Store instruction: "3 0x<PC> (0x<instr>) mem 0x<addr> 0x<value> 0x<wmask> [lane]0x<byte>@0x<addr> ..."
    // Atomic/complex instruction: "3 0x<PC> (0x<instr>) x<reg> 0x<value> mem 0x<addr> 0x<mem_val> 0x<wmask> [lane]0x<byte>@0x<addr> ..."
    // Exception: "<KIND> exception @ 0x<PC> (0x<instr>)"

    // Register write with optional load address and MANDATORY rmask, OR optional store with wmask and segments
    const REG_PATTERN: &str = r"^\s*3\s+0x(?P<pc>[0-9a-fA-F]+)\s+\(0x(?P<instr>[0-9a-fA-F]+)\)\s+(?P<reg_type>[xf])\s*(?P<reg>\d+)\s+0x(?P<val>[0-9a-fA-F]+)(?:\s+mem\s+0x(?P<addr>[0-9a-fA-F]+)\s+0x(?P<mem_val>[0-9a-fA-F]+)(?:\s+0x(?P<wmask>[0-9a-fA-F]+)(?P<segments>(?:\s+\[\s*\d+\]0x[0-9a-fA-F]+@0x[0-9a-fA-F]+)*))?)?";
    static REG_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(REG_PATTERN));

    // Store instruction with MANDATORY wmask (no register write at the beginning)
    const MEM_PATTERN: &str = r"^\s*3\s+0x(?P<pc>[0-9a-fA-F]+)\s+\(0x(?P<instr>[0-9a-fA-F]+)\)\s+mem\s+0x(?P<addr>[0-9a-fA-F]+)\s+0x(?P<val>[0-9a-fA-F]+)\s+0x(?P<wmask>[0-9a-fA-F]+)(?P<segments>(?:\s+\[\s*\d+\]0x[0-9a-fA-F]+@0x[0-9a-fA-F]+)*)(?:\s+[A-Za-z_][A-Za-z0-9_]*=\S+)*\s*$";
    static MEM_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(MEM_PATTERN));
    const MEM_SEGMENT_PATTERN: &str =
        r"\[\s*(?P<lane>\d+)\]0x(?P<val>[0-9a-fA-F]+)@0x(?P<byte_addr>[0-9a-fA-F]+)";
    static MEM_SEG_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(MEM_SEGMENT_PATTERN));

    const EXC_PATTERN: &str =
        r"^(?P<kind>\w+)\s+exception\s+@\s+0x(?P<pc>[0-9a-fA-F]+)\s+\(0x(?P<instr>[0-9a-fA-F]+)\)";
    static EXC_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(EXC_PATTERN));
    const INST_PATTERN: &str = r"^\s*3\s+0x(?P<pc>[0-9a-fA-F]+)\s+\(0x(?P<instr>[0-9a-fA-F]+)\)";
    static INST_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(INST_PATTERN));

    let reg_re = compiled_regex(&REG_RE, REG_PATTERN)?;
    let mem_re = compiled_regex(&MEM_RE, MEM_PATTERN)?;
    let mem_segment_re = compiled_regex(&MEM_SEG_RE, MEM_SEGMENT_PATTERN)?;
    let exc_re = compiled_regex(&EXC_RE, EXC_PATTERN)?;
    let inst_re = compiled_regex(&INST_RE, INST_PATTERN)?;

    let mut temp_reg_writes: HashMap<u64, HashMap<(Option<u64>, String), RegisterWrite>> =
        HashMap::new();
    let mut temp_mem_writes: HashMap<u64, HashMap<(Option<u64>, u64), MemoryWrite>> =
        HashMap::new();
    let mut temp_mem_reads: HashMap<u64, HashMap<(u64, u64), MemoryRead>> = HashMap::new();
    let mut exceptions: HashMap<u64, ExceptionEvent> = HashMap::new();
    let mut instruction_timings: HashMap<u64, InstructionTrace> = HashMap::new();
    let mut v2_terminals = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();

        if trimmed.is_empty() {
            continue;
        }

        if let Some(terminal) = parse_cva6_v2_terminal(trimmed, hart_id)? {
            v2_terminals.push(terminal);
            continue;
        }

        let timing = parse_instruction_timing_from_text(trimmed)?;
        let trace_token = parse_optional_trace_token(trimmed)?;

        // Try to match exception first
        if let Some(cap) = exc_re.captures(trimmed) {
            let kind = cap
                .name("kind")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "kind".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .to_string();
            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;

            // Token-aware precise traps are represented by the following V2
            // master record.  Do not collapse or reject repeated same-PC trap
            // occurrences in the legacy compatibility map.
            if trace_token.is_some() {
                continue;
            }

            if let Some(previous) = exceptions.get(&pc) {
                if previous.kind != kind {
                    return Err(invalid_cva6_trace(format!(
                        "conflicting CVA6 exception at pc=0x{pc:x}: {} vs {kind}",
                        previous.kind
                    )));
                }
                return Err(invalid_cva6_trace(format!(
                    "duplicate CVA6 exception at pc=0x{pc:x}: {kind}"
                )));
            }
            exceptions.insert(
                pc,
                ExceptionEvent {
                    source: ExceptionSource::Rvfi,
                    pc,
                    code: None,
                    kind,
                    token: trace_token,
                    timing,
                },
            );
            continue;
        }

        // Try to match register write
        if let Some(cap) = reg_re.captures(trimmed) {
            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;
            let instr_str = cap
                .name("instr")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "instr".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let instr = u32::from_str_radix(instr_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: instr_str.to_string(),
                    source: e,
                })
            })?;
            let reg_type = cap
                .name("reg_type")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "reg_type".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let reg_num_str = cap
                .name("reg")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "reg".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let reg_num: usize = reg_num_str.parse().map_err(|e| {
                CVA6Error::from(ParseError::IntParseError {
                    value: reg_num_str.to_string(),
                    source: e,
                })
            })?;
            let val_str = cap
                .name("val")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "val".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let value = u64::from_str_radix(val_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: val_str.to_string(),
                    source: e,
                })
            })?;

            if reg_num < 32 {
                let register_name = format!("{}{}", reg_type, reg_num);
                let writes = temp_reg_writes.entry(pc).or_default();
                let candidate = RegisterWrite {
                    index: reg_num as u8,
                    pc,
                    register: register_name.clone(),
                    value,
                    instruction: Some(instr),
                    token: trace_token,
                    timing: timing.clone(),
                };
                match writes.entry((trace_token, register_name)) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        if register_write_should_replace(entry.get(), &candidate) {
                            entry.insert(candidate);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(candidate);
                    }
                }
            }

            // The RVFI row's `mem <effective-address> <rmask>` fields are a
            // direct read-sideband for scalar integer loads. Preserve one
            // observation only when CX Trace V2 supplies a unique token and
            // the mask agrees with the decoded access width. Legacy PC-only
            // aggregation and unsupported load encodings stay unknown.
            if let (Some(token), Some(addr_match), Some(mask_match), Some(width)) = (
                trace_token,
                cap.name("addr"),
                cap.name("mem_val"),
                scalar_integer_load_width_bytes(instr),
            ) {
                let addr = u64::from_str_radix(addr_match.as_str(), 16).map_err(|source| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: addr_match.as_str().to_string(),
                        source,
                    })
                })?;
                let rmask = u64::from_str_radix(mask_match.as_str(), 16).map_err(|source| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: mask_match.as_str().to_string(),
                        source,
                    })
                })?;
                let mask_width = mask_to_width(rmask);
                let low_lane = rmask.trailing_zeros();
                let contiguous_mask = rmask != 0
                    && low_lane < 8
                    && (rmask >> low_lane) == ((1u64 << width) - 1)
                    && usize::from(width) == mask_width
                    && (addr & 7) == u64::from(low_lane);
                if contiguous_mask {
                    let candidate = MemoryRead {
                        pc,
                        address: addr,
                        width,
                        value,
                        mask: rmask,
                        instruction: instr,
                        token,
                        timing: timing.clone(),
                    };
                    let reads = temp_mem_reads.entry(pc).or_default();
                    match reads.entry((token, addr)) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            if !memory_read_payload_matches(entry.get(), &candidate) {
                                return Err(invalid_cva6_trace(format!(
                                    "conflicting CVA6 memory read at pc=0x{pc:x} addr=0x{addr:x} token={token}"
                                )));
                            }
                        }
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(candidate);
                        }
                    }
                }
            }

            // Check if this line also contains a memory write (atomic/complex instruction)
            // Pattern: x<reg> 0x<val> mem 0x<addr> 0x<mem_val> 0x<wmask> [segments]
            if let Some(wmask_str) = cap.name("wmask") {
                let addr_str = cap
                    .name("addr")
                    .ok_or_else(|| {
                        CVA6Error::from(LogParseError::MissingCaptureGroup {
                            group: "addr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let addr = u64::from_str_radix(addr_str, 16).map_err(|e| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: addr_str.to_string(),
                        source: e,
                    })
                })?;

                let mem_val_str = cap
                    .name("mem_val")
                    .ok_or_else(|| {
                        CVA6Error::from(LogParseError::MissingCaptureGroup {
                            group: "mem_val".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let mem_value = u64::from_str_radix(mem_val_str, 16).map_err(|e| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: mem_val_str.to_string(),
                        source: e,
                    })
                })?;

                let wmask = u64::from_str_radix(wmask_str.as_str(), 16).map_err(|e| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: wmask_str.as_str().to_string(),
                        source: e,
                    })
                })?;
                validate_memory_mask(wmask, pc, addr)?;

                // Parse optional lane/value annotations
                let segments_str = cap.name("segments").map(|m| m.as_str()).unwrap_or("");
                let mut byte_writes: Vec<MemoryWriteByte> = Vec::new();
                let mut remaining = segments_str.trim();
                while !remaining.is_empty() {
                    let captures = mem_segment_re.captures(remaining).ok_or_else(|| {
                        CVA6Error::from(LogParseError::InvalidLineFormat {
                            line: trimmed.to_string(),
                        })
                    })?;
                    let matched = captures.get(0).ok_or_else(|| {
                        CVA6Error::from(LogParseError::InvalidLineFormat {
                            line: trimmed.to_string(),
                        })
                    })?;
                    if matched.start() != 0 {
                        let prefix = &remaining[..matched.start()];
                        if !prefix.trim().is_empty() {
                            return Err(CVA6Error::from(LogParseError::InvalidLineFormat {
                                line: trimmed.to_string(),
                            }));
                        }
                    }

                    let lane_str = captures
                        .name("lane")
                        .ok_or_else(|| {
                            CVA6Error::from(LogParseError::MissingCaptureGroup {
                                group: "lane".to_string(),
                                line: trimmed.to_string(),
                            })
                        })?
                        .as_str();
                    let lane = lane_str.parse::<u8>().map_err(|e| {
                        CVA6Error::from(ParseError::IntParseError {
                            value: lane_str.to_string(),
                            source: e,
                        })
                    })?;

                    let byte_str = captures
                        .name("val")
                        .ok_or_else(|| {
                            CVA6Error::from(LogParseError::MissingCaptureGroup {
                                group: "val".to_string(),
                                line: trimmed.to_string(),
                            })
                        })?
                        .as_str();
                    let byte_value = u8::from_str_radix(byte_str, 16).map_err(|e| {
                        CVA6Error::from(ParseError::HexParseError {
                            value: format!("0x{}", byte_str),
                            source: e,
                        })
                    })?;

                    let byte_addr_str = captures
                        .name("byte_addr")
                        .ok_or_else(|| {
                            CVA6Error::from(LogParseError::MissingCaptureGroup {
                                group: "byte_addr".to_string(),
                                line: trimmed.to_string(),
                            })
                        })?
                        .as_str();
                    let byte_addr = u64::from_str_radix(byte_addr_str, 16).map_err(|e| {
                        CVA6Error::from(ParseError::HexParseError {
                            value: byte_addr_str.to_string(),
                            source: e,
                        })
                    })?;

                    byte_writes.push(MemoryWriteByte {
                        lane,
                        address: byte_addr,
                        value: byte_value,
                    });

                    remaining = remaining[matched.end()..].trim_start();
                }

                byte_writes.sort_by_key(|entry| entry.lane);

                let mask_width = mask_to_width(wmask);
                let width = if !byte_writes.is_empty() {
                    if byte_writes.len() != mask_width {
                        return Err(CVA6Error::LogParseError(LogParseError::InvalidLineFormat {
                            line: format!(
                                "CVA6 RVFI mem-write width mismatch at PC 0x{pc:x}: mask_width={} byte_writes={} (addr=0x{addr:x}, mask=0x{wmask:x})",
                                mask_width,
                                byte_writes.len()
                            ),
                        }));
                    }
                    byte_writes.len()
                } else {
                    mask_width
                };

                let writes = temp_mem_writes.entry(pc).or_default();
                let candidate = MemoryWrite {
                    pc,
                    address: addr,
                    value: mem_value,
                    width,
                    mask: wmask,
                    instruction: Some(instr),
                    byte_writes,
                    token: trace_token,
                    timing: timing.clone(),
                };
                match writes.entry((trace_token, addr)) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let existing = entry.get();
                        if !memory_write_payload_matches(existing, &candidate)
                            && !memory_write_should_replace(existing, &candidate)
                        {
                            return Err(invalid_cva6_trace(format!(
                                "conflicting CVA6 memory write at pc=0x{pc:x} addr=0x{addr:x}"
                            )));
                        }
                        if memory_write_should_replace(existing, &candidate) {
                            entry.insert(candidate);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(candidate);
                    }
                }
            }

            // If there's a "mem" field but no wmask, it's a load instruction
            // We don't record loads as memory writes
            continue;
        }

        // Try to match memory write (store)
        if let Some(cap) = mem_re.captures(trimmed) {
            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;
            let instr_str = cap
                .name("instr")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "instr".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let instr = u32::from_str_radix(instr_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: instr_str.to_string(),
                    source: e,
                })
            })?;
            let addr_str = cap
                .name("addr")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "addr".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let addr = u64::from_str_radix(addr_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: addr_str.to_string(),
                    source: e,
                })
            })?;
            let value_str = cap
                .name("val")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "val".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let value = u64::from_str_radix(value_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: value_str.to_string(),
                    source: e,
                })
            })?;

            // Calculate width from MANDATORY wmask field
            let wmask_match = cap.name("wmask").ok_or_else(|| {
                CVA6Error::from(LogParseError::MissingCaptureGroup {
                    group: "wmask".to_string(),
                    line: trimmed.to_string(),
                })
            })?;
            let wmask = u64::from_str_radix(wmask_match.as_str(), 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: wmask_match.as_str().to_string(),
                    source: e,
                })
            })?;
            validate_memory_mask(wmask, pc, addr)?;

            // Parse optional lane/value annotations (e.g. "[0]0x12@0x1000")
            let segments_str = cap.name("segments").map(|m| m.as_str()).unwrap_or("");
            let mut byte_writes: Vec<MemoryWriteByte> = Vec::new();
            let mut remaining = segments_str.trim();
            while !remaining.is_empty() {
                let captures = mem_segment_re.captures(remaining).ok_or_else(|| {
                    CVA6Error::from(LogParseError::InvalidLineFormat {
                        line: trimmed.to_string(),
                    })
                })?;
                let matched = captures.get(0).ok_or_else(|| {
                    CVA6Error::from(LogParseError::InvalidLineFormat {
                        line: trimmed.to_string(),
                    })
                })?;
                if matched.start() != 0 {
                    let prefix = &remaining[..matched.start()];
                    if !prefix.trim().is_empty() {
                        return Err(CVA6Error::from(LogParseError::InvalidLineFormat {
                            line: trimmed.to_string(),
                        }));
                    }
                }

                let lane_str = captures
                    .name("lane")
                    .ok_or_else(|| {
                        CVA6Error::from(LogParseError::MissingCaptureGroup {
                            group: "lane".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let lane = lane_str.parse::<u8>().map_err(|e| {
                    CVA6Error::from(ParseError::IntParseError {
                        value: lane_str.to_string(),
                        source: e,
                    })
                })?;

                let byte_str = captures
                    .name("val")
                    .ok_or_else(|| {
                        CVA6Error::from(LogParseError::MissingCaptureGroup {
                            group: "val".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let byte_value = u8::from_str_radix(byte_str, 16).map_err(|e| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: format!("0x{}", byte_str),
                        source: e,
                    })
                })?;

                let byte_addr_str = captures
                    .name("byte_addr")
                    .ok_or_else(|| {
                        CVA6Error::from(LogParseError::MissingCaptureGroup {
                            group: "byte_addr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let byte_addr = u64::from_str_radix(byte_addr_str, 16).map_err(|e| {
                    CVA6Error::from(ParseError::HexParseError {
                        value: byte_addr_str.to_string(),
                        source: e,
                    })
                })?;

                byte_writes.push(MemoryWriteByte {
                    lane,
                    address: byte_addr,
                    value: byte_value,
                });

                remaining = remaining[matched.end()..].trim_start();
            }

            byte_writes.sort_by_key(|entry| entry.lane);

            let mask_width = mask_to_width(wmask);
            let width = if !byte_writes.is_empty() {
                if byte_writes.len() != mask_width {
                    return Err(CVA6Error::LogParseError(LogParseError::InvalidLineFormat {
                        line: format!(
                            "CVA6 RVFI mem-write width mismatch at PC 0x{pc:x}: mask_width={} byte_writes={} (addr=0x{addr:x}, mask=0x{wmask:x})",
                            mask_width,
                            byte_writes.len()
                        ),
                    }));
                }
                byte_writes.len()
            } else {
                mask_width
            };

            let writes = temp_mem_writes.entry(pc).or_default();
            let candidate = MemoryWrite {
                pc,
                address: addr,
                value,
                width,
                mask: wmask,
                instruction: Some(instr),
                byte_writes,
                token: trace_token,
                timing,
            };
            match writes.entry((trace_token, addr)) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    let existing = entry.get();
                    if !memory_write_payload_matches(existing, &candidate)
                        && !memory_write_should_replace(existing, &candidate)
                    {
                        return Err(invalid_cva6_trace(format!(
                            "conflicting CVA6 memory write at pc=0x{pc:x} addr=0x{addr:x}"
                        )));
                    }
                    if memory_write_should_replace(existing, &candidate) {
                        entry.insert(candidate);
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(candidate);
                }
            }
            continue;
        }

        if timing.is_recorded()
            && let Some(cap) = inst_re.captures(trimmed)
        {
            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    CVA6Error::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                CVA6Error::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;
            if let Some(existing) = instruction_timings.get_mut(&pc) {
                merge_instruction_timing(&mut existing.timing, &timing);
            } else {
                instruction_timings.insert(
                    pc,
                    InstructionTrace {
                        hart_id,
                        pc,
                        instruction: None,
                        cause: None,
                        timing: timing.clone(),
                    },
                );
            }
        }
    }

    // Convert intermediate HashMaps to final Vec format
    let register_writes: HashMap<TraceKey, Vec<RegisterWrite>> = temp_reg_writes
        .into_iter()
        .map(|(pc, reg_map)| (TraceKey::new(hart_id, pc), reg_map.into_values().collect()))
        .collect();

    let memory_writes: HashMap<TraceKey, Vec<MemoryWrite>> = temp_mem_writes
        .into_iter()
        .map(|(pc, mem_map)| (TraceKey::new(hart_id, pc), mem_map.into_values().collect()))
        .collect();

    let memory_reads: HashMap<TraceKey, Vec<MemoryRead>> = temp_mem_reads
        .into_iter()
        .map(|(pc, read_map)| (TraceKey::new(hart_id, pc), read_map.into_values().collect()))
        .collect();

    let exceptions: HashMap<TraceKey, ExceptionEvent> = exceptions
        .into_iter()
        .map(|(pc, event)| (TraceKey::new(hart_id, pc), event))
        .collect();

    let instruction_timings: HashMap<TraceKey, InstructionTrace> = instruction_timings
        .into_iter()
        .map(|(pc, timing)| (TraceKey::new(hart_id, pc), timing))
        .collect();

    let total_reg_writes: usize = register_writes.values().map(|v| v.len()).sum();
    let total_mem_writes: usize = memory_writes.values().map(|v| v.len()).sum();
    let total_mem_reads: usize = memory_reads.values().map(|v| v.len()).sum();
    let total_exceptions: usize = exceptions.len();
    let total_timing_records = instruction_timings.len();

    debug!(
        "CVA6 RVFI trace parsed: {} PCs with register writes (total {}), {} PCs with memory writes (total {}), {} PCs with token-bound memory reads (total {}), {} PCs with exceptions, {} PCs with timing-only entries (total {})",
        register_writes.len(),
        total_reg_writes,
        memory_writes.len(),
        total_mem_writes,
        memory_reads.len(),
        total_mem_reads,
        total_exceptions,
        instruction_timings.len(),
        total_timing_records
    );

    Ok(RvfiTrace {
        register_writes,
        memory_writes,
        memory_reads,
        exceptions,
        instruction_timings,
        v2_terminals,
    })
}

fn register_sort_key(name: &str) -> Option<(char, &str)> {
    let mut chars = name.chars();
    let prefix = chars.next()?;
    let number = chars.as_str();
    if number.is_empty() {
        return None;
    }
    if !number.chars().all(|ch| ch.is_ascii_digit()) {
        return None;
    }
    let normalized = number.trim_start_matches('0');
    let normalized = if normalized.is_empty() {
        "0"
    } else {
        normalized
    };
    Some((prefix, normalized))
}

fn compare_register_names(left: &str, right: &str) -> Ordering {
    match (register_sort_key(left), register_sort_key(right)) {
        (Some((left_prefix, left_num)), Some((right_prefix, right_num))) => left_prefix
            .cmp(&right_prefix)
            .then_with(|| left_num.len().cmp(&right_num.len()))
            .then_with(|| left_num.cmp(right_num)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left.cmp(right),
    }
}

fn compiled_regex<'a>(
    lazy: &'a Lazy<Result<Regex, regex::Error>>,
    pattern: &'static str,
) -> Result<&'a Regex, CVA6Error> {
    lazy.as_ref().map_err(|err| {
        CVA6Error::from(LogParseError::RegexCompilationFailed {
            pattern: pattern.to_string(),
            source: err.clone(),
        })
    })
}

