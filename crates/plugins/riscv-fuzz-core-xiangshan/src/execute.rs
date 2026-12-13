use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, info};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use thiserror::Error;

use super::{
    asm::{
        XiangShanExecutionProgressBound, build_asm, linker_script,
        xiangshan_execution_progress_bound,
    },
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ConfigError, ElfError, ExceptionCause, ExecutionOutput,
    FloatExtension, HartExecutionOutput, HartPerfMetrics, ISABase, ImplExecutionError,
    InstructionTerminalKind, InstructionTiming, IsaExtensions, MemValue as TraitMemValue,
    ParseError, PerHartTypedSequences, PerfMetrics, PreparedExecution, ProcessError,
    RegisterValue as TraitRegisterValue, RoiMeasurementError, TraceInstId, UNKNOWN_EXCEPTION_CODE,
    canonicalize_register_name, configure_command_process_group,
    flattened_sequence_instruction_count, kill_child_process_group, parse_register_name,
    typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    tracer::{TracedInstruction, Tracer, build_raw_hart_execution_output},
};
use riscv_instruction::{
    AsmDecodeWithContext, RegisterBank, RuntimeOperandAccess, RuntimeOperandUsage,
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const XIANGSHAN_EMU_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_1C";
const XIANGSHAN_EMU_COV_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_1C_COV";
const XIANGSHAN_EMU_COV_LIGHT_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_1C_COV_LIGHT";
const XIANGSHAN_EMU_NO_UNALIGNED_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_1C";
const XIANGSHAN_EMU_NO_UNALIGNED_COV_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_1C_COV";
const XIANGSHAN_EMU_NO_UNALIGNED_COV_LIGHT_ENV: &str =
    "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_1C_COV_LIGHT";
const XIANGSHAN_EMU_2HART_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_2C";
const XIANGSHAN_EMU_2HART_COV_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_2C_COV";
const XIANGSHAN_EMU_2HART_COV_LIGHT_ENV: &str =
    "CX_RISCV_CORES_XIANGSHAN_RV64FD_UNALIGNED_2C_COV_LIGHT";
const XIANGSHAN_EMU_NO_UNALIGNED_2HART_ENV: &str = "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_2C";
const XIANGSHAN_EMU_NO_UNALIGNED_2HART_COV_ENV: &str =
    "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_2C_COV";
const XIANGSHAN_EMU_NO_UNALIGNED_2HART_COV_LIGHT_ENV: &str =
    "CX_RISCV_CORES_XIANGSHAN_RV64FD_ALIGNED_2C_COV_LIGHT";

pub(crate) fn xiangshan_emu_env_var(
    multicore: bool,
    mode: coverage::CoverageMode,
    allow_unaligned: bool,
    float_extension: FloatExtension,
) -> Option<&'static str> {
    if float_extension == FloatExtension::FDQ {
        return None;
    }

    // XiangShan publishes one FD-capable simulator per alignment/hart/coverage
    // tuple. None and F workloads use that capability superset instead of
    // requiring duplicate F-only binaries.
    let env_var = match (allow_unaligned, multicore, mode) {
        (true, false, coverage::CoverageMode::Off) => XIANGSHAN_EMU_ENV,
        (true, false, coverage::CoverageMode::Full) => XIANGSHAN_EMU_COV_ENV,
        (true, false, coverage::CoverageMode::Light) => XIANGSHAN_EMU_COV_LIGHT_ENV,
        (false, false, coverage::CoverageMode::Off) => XIANGSHAN_EMU_NO_UNALIGNED_ENV,
        (false, false, coverage::CoverageMode::Full) => XIANGSHAN_EMU_NO_UNALIGNED_COV_ENV,
        (false, false, coverage::CoverageMode::Light) => XIANGSHAN_EMU_NO_UNALIGNED_COV_LIGHT_ENV,
        (true, true, coverage::CoverageMode::Off) => XIANGSHAN_EMU_2HART_ENV,
        (true, true, coverage::CoverageMode::Full) => XIANGSHAN_EMU_2HART_COV_ENV,
        (true, true, coverage::CoverageMode::Light) => XIANGSHAN_EMU_2HART_COV_LIGHT_ENV,
        (false, true, coverage::CoverageMode::Off) => XIANGSHAN_EMU_NO_UNALIGNED_2HART_ENV,
        (false, true, coverage::CoverageMode::Full) => XIANGSHAN_EMU_NO_UNALIGNED_2HART_COV_ENV,
        (false, true, coverage::CoverageMode::Light) => {
            XIANGSHAN_EMU_NO_UNALIGNED_2HART_COV_LIGHT_ENV
        }
    };
    Some(env_var)
}

#[derive(Debug, Error)]
pub enum XiangShanError {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("XiangShan emulator not found: {path}")]
    BinaryNotFound { path: String },

    #[error(transparent)]
    ProcessError(#[from] ProcessError),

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

    #[error("XiangShan commit trace is empty")]
    EmptyTrace,

    #[error(
        "XiangShan execution safety limit was reached; refusing a truncated trace ({detail}). See log: {log_path}"
    )]
    ExecutionLimitExceeded { detail: String, log_path: PathBuf },

    #[error("malformed XiangShan CX Trace V2 record: {detail}; line={line}")]
    MalformedCxTraceV2 { detail: String, line: String },

    #[error("source PC mapping missing for instruction index {index}")]
    NoPcMapping { index: usize },

    #[error(
        "XiangShan trace contains duplicate {kind} record for hart {hart} pc 0x{pc:016x}: {detail}"
    )]
    DuplicateTraceRecord {
        kind: &'static str,
        hart: u32,
        pc: u64,
        detail: String,
    },

    #[error(
        "XiangShan trace contains conflicting {kind} records for hart {hart} pc 0x{pc:016x}: {detail}"
    )]
    ConflictingTraceRecord {
        kind: &'static str,
        hart: u32,
        pc: u64,
        detail: String,
    },

    #[error("XiangShan trace is incomplete for trace instruction {source_index}: {detail}")]
    IncompleteTrace { source_index: usize, detail: String },

    #[error("XiangShan emulator exited with status {status:?}. See logs for details.")]
    NonZeroExit {
        status: Option<i32>,
        stdout: String,
        stderr: String,
    },
}

impl From<XiangShanError> for ImplExecutionError {
    fn from(value: XiangShanError) -> Self {
        match value {
            XiangShanError::ProcessError(err) => err.into(),
            XiangShanError::ParseError(err) => err.into(),
            XiangShanError::ElfError(err) => err.into(),
            XiangShanError::IoError(err) => err.into(),
            other => ImplExecutionError::Other(Box::new(other)),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub pc: u64,
    pub addr: u64,
    pub bytes: Vec<(u64, u8)>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub pc: u64,
    pub cause: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTrace {
    pub pc: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
struct V2Terminal {
    hart_id: u32,
    pc: u64,
    instruction: u32,
    cause: u64,
    timing: InstructionTiming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
struct TraceKey {
    hart: u32,
    pc: u64,
}

impl TraceKey {
    fn new(hart: u32, pc: u64) -> Self {
        Self { hart, pc }
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingStandaloneMemLine {
    pc: u64,
    addr: u64,
    data: u64,
    mask: u8,
}

#[derive(Debug, Clone)]
struct RetiredRegisterWriteHint {
    pc: u64,
    logical_dest: u32,
    value: u64,
    physical_dest_zero: bool,
    timing: InstructionTiming,
    terminal_token: Option<u64>,
}

/// Architectural register data from the compact commit stream.
///
/// The legacy `registers` map is indexed only by `(hart, pc)` and therefore
/// folds repeated executions of a PC into one last-value summary.  V2 commit
/// records with a second bracket retain the architectural retirement sequence
/// (`[hart][instret]`), which is the identity needed to bind a value to one
/// dynamic terminal.  Keeping this stream separate also lets V2 prefer the
/// canonical compact value when the legacy retired line carries stale physical
/// register data for the same PC/destination.
#[derive(Debug, Clone)]
struct CompactRegisterWrite {
    hart_id: u32,
    commit_seq: Option<u64>,
    pc: u64,
    register: String,
    value: u64,
}

#[derive(Debug, Clone, Default)]
pub struct XiangShanTrace {
    registers: HashMap<TraceKey, Vec<RegisterWrite>>,
    compact_register_writes: Vec<CompactRegisterWrite>,
    memory: HashMap<TraceKey, Vec<MemoryWrite>>,
    exceptions: HashMap<TraceKey, ExceptionEvent>,
    instruction_timings: HashMap<TraceKey, Vec<InstructionTrace>>,
    retired_write_hints: HashMap<TraceKey, Vec<RetiredRegisterWriteHint>>,
    v2_terminals: Vec<V2Terminal>,
}

impl XiangShanTrace {
    fn has_content(&self) -> bool {
        !self.registers.is_empty()
            || !self.compact_register_writes.is_empty()
            || !self.memory.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
            || !self.retired_write_hints.is_empty()
            || !self.v2_terminals.is_empty()
    }

    fn max_cycle_for_hart(&self, hart_id: u32) -> Option<u64> {
        if self.has_v2_for_hart(hart_id) {
            return self
                .v2_terminals
                .iter()
                .filter(|entry| entry.hart_id == hart_id)
                .filter_map(|entry| entry.timing.clk_end)
                .max();
        }
        self.instruction_timings
            .iter()
            .filter(|(key, _)| key.hart == hart_id)
            .flat_map(|(_, entries)| entries.iter())
            .filter_map(|entry| entry.timing.clk_start.or(entry.timing.clk_end))
            .max()
    }

    fn has_v2_for_hart(&self, hart_id: u32) -> bool {
        self.v2_terminals
            .iter()
            .any(|entry| entry.hart_id == hart_id)
    }



    fn exception(&self, hart: u32, pc: u64) -> Option<&ExceptionEvent> {
        self.exceptions.get(&TraceKey::new(hart, pc))
    }

    fn instruction_timing_entries(&self, hart: u32, pc: u64) -> Option<&Vec<InstructionTrace>> {
        self.instruction_timings.get(&TraceKey::new(hart, pc))
    }



    fn exceptions_contain_pc(&self, hart: u32, pc: u64) -> bool {
        self.exceptions.contains_key(&TraceKey::new(hart, pc))
    }
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub timeout_overridden: bool,
    pub extension_override: Option<IsaExtensions>,
    pub extra_emu_args: Vec<String>,
    pub allow_unaligned: bool,
    pub coverage_mode: coverage::CoverageMode,
    pub float_mode_override: Option<FloatExtension>,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
    pub const DEFAULT_MULTICORE_TIMEOUT: Duration = Duration::from_secs(300);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            timeout_overridden: false,
            extension_override: None,
            extra_emu_args: Vec::new(),
            allow_unaligned: true,
            coverage_mode: coverage::CoverageMode::Off,
            float_mode_override: None,
        }
    }

    fn effective_timeout(&self, multicore: bool) -> Option<Duration> {
        if multicore {
            return match self.timeout {
                Some(timeout) => Some(timeout.max(Self::DEFAULT_MULTICORE_TIMEOUT)),
                None => Some(Self::DEFAULT_MULTICORE_TIMEOUT),
            };
        }
        self.timeout
    }

    pub fn set_extension_override(&mut self, extensions: IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    pub fn set_float_mode_override(&mut self, float_mode: FloatExtension) {
        self.float_mode_override = Some(float_mode);
    }

    pub fn resolved_extensions(&self) -> IsaExtensions {
        if let Some(map) = &self.extension_override {
            map.clone()
        } else {
            isa_profiles().for_isa(self.isa_base).extensions.clone()
        }
    }

    fn active_float_extension(&self) -> FloatExtension {
        if let Some(float_mode) = self.float_mode_override {
            return float_mode;
        }
        let profiles = isa_profiles();
        let profile = profiles.for_isa(self.isa_base);
        profile.active_float_extension(&self.resolved_extensions())
    }

    fn emulator_env_var(&self, multicore: bool) -> Result<&'static str, XiangShanError> {
        xiangshan_emu_env_var(
            multicore,
            self.coverage_mode,
            self.allow_unaligned,
            self.active_float_extension(),
        )
        .ok_or_else(|| {
            XiangShanError::BuildElfError(
                "XiangShan metadata does not provide a Q-capable emulator".to_string(),
            )
        })
    }

    fn emulator_path(&self, multicore: bool) -> Result<PathBuf, XiangShanError> {
        let env_var = self.emulator_env_var(multicore)?;
        let path = env::var(env_var).map_err(|_| XiangShanError::EnvVarNotSet {
            var: env_var.to_string(),
        })?;

        if path.is_empty() {
            return Err(XiangShanError::EnvVarNotSet {
                var: env_var.to_string(),
            });
        }

        let path_buf = PathBuf::from(&path);
        if !path_buf.exists() {
            return Err(XiangShanError::BinaryNotFound {
                path: path_buf.display().to_string(),
            });
        }

        Ok(path_buf)
    }
}

fn resolve_wrapper_elf_path(elf_path: &Path, run_dir: &Path) -> Result<PathBuf, XiangShanError> {
    if elf_path.is_absolute() {
        if elf_path.is_file() {
            return Ok(elf_path.to_path_buf());
        }
        return Err(XiangShanError::BuildElfError(format!(
            "built ELF path does not exist: {}",
            elf_path.display()
        )));
    }

    if elf_path.exists() {
        return fs::canonicalize(elf_path).map_err(|err| {
            XiangShanError::BuildElfError(format!(
                "failed to canonicalize built ELF {}: {err}",
                elf_path.display()
            ))
        });
    }

    let Some(file_name) = elf_path.file_name() else {
        return Err(XiangShanError::BuildElfError(format!(
            "built ELF path has no file name: {}",
            elf_path.display()
        )));
    };

    let candidate = run_dir.join(file_name);
    if !candidate.is_file() {
        return Err(XiangShanError::BuildElfError(format!(
            "built ELF path does not exist: {}; run-dir candidate also missing: {}",
            elf_path.display(),
            candidate.display()
        )));
    }

    fs::canonicalize(&candidate).map_err(|err| {
        XiangShanError::BuildElfError(format!(
            "failed to canonicalize run-dir ELF candidate {}: {err}",
            candidate.display()
        ))
    })
}

fn extract_xs_log_payload(line: &str) -> Option<&str> {
    static RE_COMPACT_COMMIT: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\[\d+\](?:\[\d+\])?\s+commit pc [^\r\n]*").unwrap());
    static RE_COMPACT_EXCEPTION: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\[\d+\](?:\[\d+\])?\s+exception pc [^\r\n]*").unwrap());

    if line.trim().is_empty() {
        return None;
    }

    for marker in [
        "Usage: ",
        "unrecognized option",
        "HIT GOOD TRAP",
        "HIT BAD TRAP",
        "Refill test failed!",
        "retired hart",
        "store commit hart",
        "trap hart",
        "CXTRACE_HEADER ",
        "CXTRACE ",
        "mem pc ",
        "instrCnt",
        "cycleCnt",
        "Cycles: ",
        "EXCEEDING CYCLE/INSTR LIMIT",
    ] {
        if let Some(start) = line.find(marker) {
            return Some(line[start..].trim());
        }
    }

    if let Some(matched) = RE_COMPACT_COMMIT.find(line) {
        return Some(line[matched.start()..matched.end()].trim());
    }
    if let Some(matched) = RE_COMPACT_EXCEPTION.find(line) {
        return Some(line[matched.start()..matched.end()].trim());
    }

    None
}

fn filtered_log_write_error(path: &Path, source: std::io::Error) -> XiangShanError {
    XiangShanError::ProcessError(ProcessError::FileWriteFailed {
        path: path.to_path_buf(),
        source,
    })
}

fn drain_xs_log_stream<R: Read>(
    reader: R,
    writer: Arc<Mutex<fs::File>>,
    path: PathBuf,
) -> Result<(), XiangShanError> {
    let mut reader = BufReader::new(reader);
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader
            .read_line(&mut line)
            .map_err(XiangShanError::IoError)?;
        if bytes_read == 0 {
            break;
        }
        let Some(line) = line.strip_suffix('\n') else {
            break;
        };
        let line = line.strip_suffix('\r').unwrap_or(line);
        let mut writer = writer.lock().map_err(|err| {
            filtered_log_write_error(
                &path,
                std::io::Error::other(format!("filtered XiangShan log writer poisoned: {err}")),
            )
        })?;
        writeln!(writer, "{line}").map_err(|source| filtered_log_write_error(&path, source))?;
    }

    Ok(())
}

fn configure_xs_termination_command(cmd: &mut Command) {
    // This provider run is the target-side termination check. The shipped
    // XiangShan binary exposes the real runtime switch as `--no-diff`; an
    // environment variable does not disable NEMU. Keep RTL commit tracing
    // enabled separately below, but do not let NEMU abort a valid
    // trap-resume program before it reaches the harness exit.
    cmd.arg("--no-diff");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct XiangShanRuntimeLimits {
    max_cycles: u64,
    max_instructions: u64,
    log_end: Option<u64>,
}

fn has_xs_option(extra_emu_args: &[String], option: &str) -> bool {
    let equals_prefix = format!("{option}=");
    extra_emu_args
        .iter()
        .any(|arg| arg == option || arg.starts_with(&equals_prefix))
}

/// Return the last valid positive decimal value supplied for a XiangShan
/// wrapper option. Both `--name=N` and `--name N` spellings are supported.
fn parse_xs_positive_u64_option(extra_emu_args: &[String], option: &str) -> Option<u64> {
    let equals_prefix = format!("{option}=");
    let mut parsed = None;
    let mut index = 0usize;
    while index < extra_emu_args.len() {
        let arg = &extra_emu_args[index];
        let value = if arg == option {
            index = index.saturating_add(1);
            extra_emu_args.get(index).map(String::as_str)
        } else {
            arg.strip_prefix(&equals_prefix)
        };
        if let Some(value) = value
            && let Ok(value) = value.parse::<u64>()
            && value > 0
        {
            parsed = Some(value);
        }
        index = index.saturating_add(1);
    }
    parsed
}

/// Install the three coupled safety limits used by the XiangShan wrapper.
/// Commit-trace display is cycle-gated by `--log-end`, so its implicit value
/// must cover the actual `--max-cycles` value instead of silently ending the
/// trace before the simulator's execution limit.
fn configure_xs_runtime_limits(
    cmd: &mut Command,
    extra_emu_args: &[String],
    calculated_max_instructions: u64,
    default_max_cycles: u64,
) -> XiangShanRuntimeLimits {
    let has_max_cycles = has_xs_option(extra_emu_args, "--max-cycles");
    let max_cycles =
        parse_xs_positive_u64_option(extra_emu_args, "--max-cycles").unwrap_or(default_max_cycles);
    if !has_max_cycles {
        cmd.arg(format!("--max-cycles={max_cycles}"));
    }

    let has_max_instructions = has_xs_option(extra_emu_args, "--max-instr");
    let max_instructions = parse_xs_positive_u64_option(extra_emu_args, "--max-instr")
        .unwrap_or(calculated_max_instructions);
    if !has_max_instructions {
        cmd.arg(format!("--max-instr={max_instructions}"));
    }

    let has_log_end = has_xs_option(extra_emu_args, "--log-end");
    let explicit_log_end = parse_xs_positive_u64_option(extra_emu_args, "--log-end");
    let log_end = if has_log_end {
        explicit_log_end
    } else {
        // `emu.cpp` disables commit tracing before ticking a cycle when
        // `cycleCnt >= log_end`.  Keep the final allowed cycle observable.
        let implicit_log_end = max_cycles.saturating_add(1);
        cmd.arg(format!("--log-end={implicit_log_end}"));
        Some(implicit_log_end)
    };

    XiangShanRuntimeLimits {
        max_cycles,
        max_instructions,
        log_end,
    }
}

fn join_xs_log_drain(
    handle: thread::JoinHandle<Result<(), XiangShanError>>,
    stream_name: &str,
) -> Result<(), XiangShanError> {
    handle.join().map_err(|payload| {
        let detail = if let Some(message) = payload.downcast_ref::<&str>() {
            (*message).to_string()
        } else if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else {
            "unknown panic payload".to_string()
        };
        XiangShanError::IoError(std::io::Error::other(format!(
            "XiangShan {stream_name} log drain thread panicked: {detail}"
        )))
    })?
}

const XIANGSHAN_DEFAULT_MAX_INSTR: u64 = 50_000;
const XIANGSHAN_MULTIHART_MIN_MAX_INSTR: u64 = 1_000_000;
// GNU `li` is the largest pseudo used by generated bounded-loop capsules.  It
// expands to at most eight RV64 machine instructions, so applying this factor
// after expanding every statically recognizable countdown loop is a
// conservative machine-instruction ceiling rather than an empirical scale.
const XIANGSHAN_MAX_PSEUDO_EXPANSION: u64 = 8;
const XIANGSHAN_UNRESOLVED_BACK_EDGE_ALLOWANCE: u64 = 1_000_000;
const XIANGSHAN_MULTIHART_HARNESS_MARGIN: u64 = 131_072;
const XIANGSHAN_INITIAL_STREAM_SNAPSHOT_BYTES: u64 = 256 * 1024;
const XIANGSHAN_MAX_LIVE_SNAPSHOT_BYTES: u64 = 8 * 1024 * 1024;
const XIANGSHAN_STREAM_PROGRESS_MIN_BYTES: u64 = 64 * 1024;
const XIANGSHAN_STREAM_PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct XiangShanInstructionBudget {
    max_static_instructions_per_hart: u64,
    max_dynamic_asm_instructions_per_hart: u64,
    bounded_backedges: u64,
    unresolved_backedges: u64,
    progress: XiangShanExecutionProgressBound,
    runtime_instruction_margin: u64,
    max_instructions: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BoundedAsmEstimate {
    static_instructions: u64,
    dynamic_instructions: u64,
    bounded_backedges: u64,
    unresolved_backedges: u64,
}

fn is_asm_instruction(line: &str) -> bool {
    !line.is_empty()
        && !line.starts_with('#')
        && !line.starts_with("//")
        && !line.starts_with(';')
        && !line.starts_with('.')
        && !line.ends_with(':')
}

fn normalized_asm_tokens(line: &str) -> Vec<String> {
    line.split_once('#')
        .map_or(line, |(code, _)| code)
        .replace(',', " ")
        .split_whitespace()
        .map(|token| token.trim().to_ascii_lowercase())
        .collect()
}

fn canonical_budget_register(raw: &str) -> String {
    canonicalize_register_name(raw).unwrap_or_else(|| raw.trim().to_ascii_lowercase())
}

fn parse_positive_asm_immediate(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    let value = if let Some(hex) = raw.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()?
    } else {
        u64::try_from(raw.parse::<i128>().ok()?).ok()?
    };
    (value > 0).then_some(value)
}

/// Expand the finite countdown loops emitted by the instruction generator.
///
/// A generated backedge has the typed shape `li counter, budget`; `label:`;
/// ...; `addi counter, counter, -1`; `bnez counter, label`.  We charge every
/// instruction in that body for all remaining iterations.  A backward branch
/// that does not have this finite countdown proof receives a separate large
/// allowance instead of being hidden by an empirical static multiplier.
fn bounded_asm_estimate(lines: &[String]) -> BoundedAsmEstimate {
    let source = lines
        .iter()
        .flat_map(|line| line.lines())
        .map(|line| {
            line.split_once('#')
                .map_or(line, |(code, _)| code)
                .trim()
                .to_string()
        })
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    let labels = source
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            line.strip_suffix(':')
                .filter(|name| !name.chars().any(char::is_whitespace))
                .map(|name| (name.to_ascii_lowercase(), index))
        })
        .collect::<HashMap<_, _>>();
    let static_instructions = source
        .iter()
        .filter(|line| is_asm_instruction(line))
        .count()
        .try_into()
        .unwrap_or(u64::MAX);
    let mut dynamic_instructions = static_instructions;
    let mut bounded_backedges = 0u64;
    let mut unresolved_backedges = 0u64;

    for (branch_index, line) in source.iter().enumerate() {
        let tokens = normalized_asm_tokens(line);
        let (counter, target) = match tokens.as_slice() {
            [op, counter, target, ..] if op == "bnez" => {
                (canonical_budget_register(counter), target.as_str())
            }
            [op, left, right, target, ..] if op == "bne" && left == "x0" => {
                (canonical_budget_register(right), target.as_str())
            }
            [op, left, right, target, ..] if op == "bne" && right == "x0" => {
                (canonical_budget_register(left), target.as_str())
            }
            _ => continue,
        };
        let Some(&label_index) = labels.get(target) else {
            continue;
        };
        if label_index >= branch_index {
            continue;
        }
        let decrements_counter = source[label_index..branch_index].iter().any(|candidate| {
            let tokens = normalized_asm_tokens(candidate);
            matches!(
                tokens.as_slice(),
                [op, rd, rs, immediate, ..]
                    if matches!(op.as_str(), "addi" | "addiw")
                        && canonical_budget_register(rd) == counter
                        && canonical_budget_register(rs) == counter
                        && immediate == "-1"
            )
        });
        let budget = source[..label_index].iter().rev().find_map(|candidate| {
            let tokens = normalized_asm_tokens(candidate);
            match tokens.as_slice() {
                [op, register, value, ..]
                    if op == "li" && canonical_budget_register(register) == counter =>
                {
                    parse_positive_asm_immediate(value)
                }
                _ => None,
            }
        });
        let Some(budget) = budget.filter(|_| decrements_counter) else {
            unresolved_backedges = unresolved_backedges.saturating_add(1);
            continue;
        };
        let body_instructions: u64 = source[label_index..=branch_index]
            .iter()
            .filter(|candidate| is_asm_instruction(candidate))
            .count()
            .try_into()
            .unwrap_or(u64::MAX);
        dynamic_instructions = dynamic_instructions
            .saturating_add(budget.saturating_sub(1).saturating_mul(body_instructions));
        bounded_backedges = bounded_backedges.saturating_add(1);
    }

    BoundedAsmEstimate {
        static_instructions,
        dynamic_instructions,
        bounded_backedges,
        unresolved_backedges,
    }
}

fn xiangshan_instruction_budget(
    per_hart: PerHartAsm<'_>,
    typed_sequences: Option<PerHartTypedSequences<'_>>,
    isa_base: ISABase,
) -> Result<XiangShanInstructionBudget, ConfigError> {
    let progress = xiangshan_execution_progress_bound(per_hart, isa_base)?;
    let runtime_instruction_margin = progress.runtime_instruction_margin()?;
    let estimates = per_hart
        .iter()
        .map(|(hart_id, assembly)| {
            let mut estimate = bounded_asm_estimate(assembly);
            let typed_static = typed_sequences_for_hart(typed_sequences, *hart_id)
                .map(flattened_sequence_instruction_count)
                .and_then(|count| u64::try_from(count).ok())
                .unwrap_or(0);
            estimate.static_instructions = estimate.static_instructions.max(typed_static);
            estimate.dynamic_instructions = estimate.dynamic_instructions.max(typed_static);
            estimate
        })
        .collect::<Vec<_>>();
    let max_static_instructions_per_hart = estimates
        .iter()
        .map(|estimate| estimate.static_instructions)
        .max()
        .unwrap_or(0);
    let max_dynamic_asm_instructions_per_hart = estimates
        .iter()
        .map(|estimate| estimate.dynamic_instructions)
        .max()
        .unwrap_or(0);
    let bounded_backedges = estimates
        .iter()
        .map(|estimate| estimate.bounded_backedges)
        .sum();
    let unresolved_backedges = estimates
        .iter()
        .map(|estimate| estimate.unresolved_backedges)
        .sum();
    let payload_max_instructions = if per_hart.len() <= 1 {
        XIANGSHAN_DEFAULT_MAX_INSTR
    } else {
        estimates
            .iter()
            .map(|estimate| {
                estimate
                    .dynamic_instructions
                    .saturating_mul(XIANGSHAN_MAX_PSEUDO_EXPANSION)
                    .saturating_add(
                        estimate
                            .unresolved_backedges
                            .saturating_mul(XIANGSHAN_UNRESOLVED_BACK_EDGE_ALLOWANCE),
                    )
            })
            .max()
            .unwrap_or(0)
            .saturating_add(XIANGSHAN_MULTIHART_HARNESS_MARGIN)
            .max(XIANGSHAN_MULTIHART_MIN_MAX_INSTR)
    };
    let max_instructions = payload_max_instructions
        .checked_add(runtime_instruction_margin)
        .ok_or_else(|| ConfigError::InvalidConfiguration {
            message: format!(
                "XIANGSHAN_EXECUTION_PROGRESS_BOUND_INVALID: payload max-instr {payload_max_instructions} plus final-wait margin {runtime_instruction_margin} overflows u64"
            ),
        })?;
    Ok(XiangShanInstructionBudget {
        max_static_instructions_per_hart,
        max_dynamic_asm_instructions_per_hart,
        bounded_backedges,
        unresolved_backedges,
        progress,
        runtime_instruction_margin,
        max_instructions,
    })
}

/// Geometric checkpoints bound all live full-log reparsing to less than twice
/// the final checkpoint size. A final post-exit parse adds one more linear pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamingSnapshotSchedule {
    next_log_bytes: u64,
    live_reparsed_bytes: u64,
    snapshot_count: u32,
}

impl StreamingSnapshotSchedule {
    fn new() -> Self {
        Self {
            next_log_bytes: XIANGSHAN_INITIAL_STREAM_SNAPSHOT_BYTES,
            live_reparsed_bytes: 0,
            snapshot_count: 0,
        }
    }

    fn should_snapshot(&mut self, log_bytes: u64) -> bool {
        if log_bytes < self.next_log_bytes
            || self.next_log_bytes > XIANGSHAN_MAX_LIVE_SNAPSHOT_BYTES
            || log_bytes > XIANGSHAN_MAX_LIVE_SNAPSHOT_BYTES
        {
            return false;
        }
        self.live_reparsed_bytes = self.live_reparsed_bytes.saturating_add(log_bytes);
        self.snapshot_count = self.snapshot_count.saturating_add(1);
        self.next_log_bytes = self
            .next_log_bytes
            .saturating_mul(2)
            .max(log_bytes.saturating_mul(2))
            .max(log_bytes.saturating_add(1));
        true
    }
}

/// Emit liveness without inventing an architectural instruction.  Progress is
/// sent only after the commit log grows, so a genuinely stalled emulator
/// cannot keep its event-gap watchdog alive.
#[derive(Debug, Default)]
struct StreamingProgressEmitter {
    last_callback_at: Duration,
    last_callback_log_bytes: u64,
    max_callback_gap: Duration,
    callback_count: u64,
    progress_count: u64,
}

impl StreamingProgressEmitter {
    fn observe_event(&mut self, _event: &InstructionEvent, now: Duration, log_bytes: u64) {
        self.record_callback(now, log_bytes);
    }

    fn record_callback(&mut self, now: Duration, log_bytes: u64) {
        self.max_callback_gap = self
            .max_callback_gap
            .max(now.saturating_sub(self.last_callback_at));
        self.last_callback_at = now;
        self.last_callback_log_bytes = log_bytes;
        self.callback_count = self.callback_count.saturating_add(1);
    }

    fn emit_if_due(
        &mut self,
        now: Duration,
        log_bytes: u64,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Option<bool> {
        if now.saturating_sub(self.last_callback_at) < XIANGSHAN_STREAM_PROGRESS_INTERVAL
            && log_bytes.saturating_sub(self.last_callback_log_bytes)
                < XIANGSHAN_STREAM_PROGRESS_MIN_BYTES
        {
            return None;
        }
        if log_bytes <= self.last_callback_log_bytes {
            return None;
        }
        info!(
            "XiangShan streaming progress: log_bytes={log_bytes} elapsed_ms={}",
            now.as_millis(),
        );
        let keep_going = emit(InstructionEvent::Progress {
            observed_bytes: Some(log_bytes),
            observed_records: None,
        });
        self.progress_count = self.progress_count.saturating_add(1);
        self.record_callback(now, log_bytes);
        Some(keep_going)
    }

    fn emit_parser_progress_if_due(
        &mut self,
        now: Duration,
        log_bytes: u64,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Option<bool> {
        if now.saturating_sub(self.last_callback_at) < XIANGSHAN_STREAM_PROGRESS_INTERVAL {
            return None;
        }
        let keep_going = emit(InstructionEvent::Progress {
            observed_bytes: Some(log_bytes),
            observed_records: None,
        });
        self.progress_count = self.progress_count.saturating_add(1);
        self.record_callback(now, log_bytes);
        Some(keep_going)
    }
}

fn run_xiangshan_streaming_postprocess<T, F>(
    work: F,
    log_bytes: u64,
    streaming_started: Instant,
    progress: &mut StreamingProgressEmitter,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) -> Result<Option<T>, XiangShanError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, XiangShanError> + Send + 'static,
{
    // Keep parsing isolated from the callback path. Even if a plugin host
    // momentarily blocks while accepting Progress, the strict parser keeps
    // consuming the already-closed log on its own thread.
    let worker = thread::spawn(work);
    while !worker.is_finished() {
        thread::sleep(Duration::from_millis(25));
        if progress
            .emit_parser_progress_if_due(streaming_started.elapsed(), log_bytes, emit)
            .is_some_and(|keep_going| !keep_going)
        {
            // The parse thread owns no simulator or mutable framework state;
            // dropping its handle lets a cancelled comparison return without
            // inventing a Failed event. The thread exits after its finite file
            // pass completes.
            return Ok(None);
        }
    }
    let result = worker.join().map_err(|payload| {
        let detail = if let Some(message) = payload.downcast_ref::<&str>() {
            (*message).to_string()
        } else if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else {
            "unknown panic payload".to_string()
        };
        XiangShanError::IoError(std::io::Error::other(format!(
            "XiangShan final streaming postprocess thread panicked: {detail}"
        )))
    })?;
    result.map(Some)
}

fn log_xiangshan_parse_summary(
    phase: &str,
    log_bytes: usize,
    elapsed: Duration,
    trace: &XiangShanTrace,
) {
    let mut terminals = BTreeMap::<u32, usize>::new();
    let mut committed = BTreeMap::<u32, usize>::new();
    for terminal in &trace.v2_terminals {
        *terminals.entry(terminal.hart_id).or_default() += 1;
        if terminal.timing.instret_seq.is_some() {
            *committed.entry(terminal.hart_id).or_default() += 1;
        }
    }
    info!(
        "XiangShan {phase} trace parse: bytes={log_bytes} elapsed_ms={} terminals_by_hart={terminals:?} commits_by_hart={committed:?}",
        elapsed.as_millis()
    );
}

#[derive(Debug)]
pub struct XiangShanExecutor {
    config: ExecutorConfig,
}

impl XiangShanExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// Compile the program and run XiangShan, but skip trace parsing / ExecutionOutput construction.
    ///
    /// Intended for fast batch workflows where only side-effects
    /// such as coverage.dat are needed.
    pub fn compile_and_run<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
    ) -> Result<(), XiangShanError> {
        if self.config.isa_base != ISABase::Rv64 {
            return Err(XiangShanError::Config(ConfigError::UnsupportedIsaBase {
                core_id: "XiangShan".to_string(),
                isa_base: format!("{:?}", self.config.isa_base),
            }));
        }

        let run_dir = run_root.as_ref();
        fs::create_dir_all(run_dir).map_err(|e| {
            XiangShanError::ProcessError(ProcessError::DirectoryCreationFailed {
                path: run_dir.to_path_buf(),
                source: e,
            })
        })?;

        let extensions = self.config.resolved_extensions();
        let program = build_asm(per_hart, self.config.isa_base)?;
        let asm_path = run_dir.join("program.S");
        fs::write(&asm_path, &program).map_err(|e| {
            XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                path: asm_path.clone(),
                source: e,
            })
        })?;

        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        let _ = self.run_emu(run_dir, &build, per_hart, None)?;
        Ok(())
    }

    pub fn execute<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, XiangShanError> {
        self.execute_with_typed_sequences(run_root, per_hart, None)
    }

    /// Execute a testcase while retaining the generator's typed sequence
    /// mapping.  Assembly-only source matching is ambiguous for pseudo
    /// instructions such as `lla`, whose `auipc`/`addi` expansion produces
    /// multiple architectural rows under one logical instruction.  The typed
    /// mapper keeps those rows attached to the same source slot and preserves
    /// the final relocated value for comparison/evidence validation.
    pub fn execute_with_typed_sequences<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, XiangShanError> {
        if self.config.isa_base != ISABase::Rv64 {
            return Err(XiangShanError::Config(ConfigError::UnsupportedIsaBase {
                core_id: "XiangShan".to_string(),
                isa_base: format!("{:?}", self.config.isa_base),
            }));
        }

        let run_dir = run_root.as_ref();
        fs::create_dir_all(run_dir).map_err(|e| {
            XiangShanError::ProcessError(ProcessError::DirectoryCreationFailed {
                path: run_dir.to_path_buf(),
                source: e,
            })
        })?;

        let extensions = self.config.resolved_extensions();
        let program = build_asm(per_hart, self.config.isa_base)?;
        let asm_path = run_dir.join("program.S");
        fs::write(&asm_path, &program).map_err(|e| {
            XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                path: asm_path.clone(),
                source: e,
            })
        })?;

        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        let harts = per_hart.len() as u32;
        let run_result = self.run_emu(run_dir, &build, per_hart, typed_sequences)?;

        let trace = parse_xs_commit_trace(&run_result.commit_log_path)?;

        let mut perf = extract_perf_metrics_from_xs_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            &build.disassembly_file,
            &trace,
            &run_result.commit_log_path,
        )?;

        let mut per_hart_out = BTreeMap::new();
        let final_snapshot = run_result.exit_disposition.requires_final_snapshot();
        let partial_stop_reason = run_result.exit_disposition.partial_stop_reason();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let labels = xiangshan_section_labels_for_hart(harts, hart_id);
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|e| {
                    XiangShanError::ElfError(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source: e,
                    })
                })?;
            let mut hart_output = build_execution_output(&trace, hart_id, &tracer, final_snapshot)?;
            if let Some(reason) = partial_stop_reason {
                annotate_partial_trace_termination(&mut hart_output, reason);
            }
            per_hart_out.insert(hart_id, hart_output);
        }
        attach_xs_v2_roi_metrics(
            &mut perf,
            &per_hart_out,
            &build.disassembly_file,
            run_result.exit_disposition.requires_final_snapshot(),
        )?;

        let mut out = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        out.per_hart = per_hart_out;
        out.perf = perf;
        Ok(out)
    }

    pub fn execute_streaming<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute_streaming_inner(run_root.as_ref(), per_hart, typed_sequences, None, emit) {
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

    pub fn execute_streaming_prepared<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute_streaming_inner(
            run_root.as_ref(),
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
    ) -> Result<PreparedExecution, XiangShanError> {
        if self.config.isa_base != ISABase::Rv64 {
            return Err(XiangShanError::Config(ConfigError::UnsupportedIsaBase {
                core_id: "XiangShan".to_string(),
                isa_base: format!("{:?}", self.config.isa_base),
            }));
        }
        fs::create_dir_all(run_dir).map_err(|source| {
            XiangShanError::ProcessError(ProcessError::DirectoryCreationFailed {
                path: run_dir.to_path_buf(),
                source,
            })
        })?;
        let _instruction_budget =
            xiangshan_instruction_budget(per_hart, typed_sequences, self.config.isa_base)?;
        let program = build_asm(per_hart, self.config.isa_base)?;
        let asm_path = run_dir.join("program.S");
        fs::write(&asm_path, &program).map_err(|source| {
            XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                path: asm_path.clone(),
                source,
            })
        })?;
        let build = build_elf_with_extensions(
            &asm_path,
            &self.config.resolved_extensions(),
            linker_script(),
        )?;
        let harts = per_hart.len() as u32;
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let labels = xiangshan_section_labels_for_hart(harts, hart_id);
            let tracer = if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id)
            {
                Tracer::new_for_sequences_with_section_labels(
                    sequences,
                    &build.disassembly_file,
                    labels,
                    self.config.isa_base,
                )
            } else {
                Tracer::new_with_section_labels(
                    hart_insts,
                    &build.disassembly_file,
                    labels,
                    self.config.isa_base,
                )
            }
            .map_err(|source| {
                XiangShanError::ElfError(ElfError::DumpLoadFailed {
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
        .map_err(XiangShanError::BuildElfError)
    }

    fn execute_streaming_inner(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, XiangShanError> {
        if self.config.isa_base != ISABase::Rv64 {
            return Err(XiangShanError::Config(ConfigError::UnsupportedIsaBase {
                core_id: "XiangShan".to_string(),
                isa_base: format!("{:?}", self.config.isa_base),
            }));
        }

        fs::create_dir_all(run_dir).map_err(|source| {
            XiangShanError::ProcessError(ProcessError::DirectoryCreationFailed {
                path: run_dir.to_path_buf(),
                source,
            })
        })?;
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(XiangShanError::BuildElfError(
                    "prepared XiangShan provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_dir, prepared)
                .map_err(XiangShanError::BuildElfError)?
        } else {
            let program = build_asm(per_hart, self.config.isa_base)?;
            let asm_path = run_dir.join("program.S");
            fs::write(&asm_path, &program).map_err(|source| {
                XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                    path: asm_path.clone(),
                    source,
                })
            })?;
            build_elf_with_extensions(
                &asm_path,
                &self.config.resolved_extensions(),
                linker_script(),
            )?
        };
        let harts = per_hart.len() as u32;
        let instruction_budget =
            xiangshan_instruction_budget(per_hart, typed_sequences, self.config.isa_base)?;
        info!(
            "XiangShan instruction budget: harts={harts} max_static_instructions_per_hart={} max_dynamic_asm_instructions_per_hart={} bounded_backedges={} unresolved_backedges={} progress_mode={} final_wait_iterations={} final_wait_hard_limit={} runtime_instruction_margin={} max_instructions={}",
            instruction_budget.max_static_instructions_per_hart,
            instruction_budget.max_dynamic_asm_instructions_per_hart,
            instruction_budget.bounded_backedges,
            instruction_budget.unresolved_backedges,
            instruction_budget.progress.mode.label(),
            instruction_budget.progress.final_wait_iterations,
            instruction_budget.progress.hard_limit,
            instruction_budget.runtime_instruction_margin,
            instruction_budget.max_instructions
        );

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let labels = xiangshan_section_labels_for_hart(harts, hart_id);
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|source| {
                    XiangShanError::ElfError(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source,
                    })
                })?;
            tracers.insert(hart_id, tracer);
        }

        let emu_path_raw = self.config.emulator_path(harts > 1)?;
        let emu_path = emu_path_raw.canonicalize().map_err(|err| {
            if emu_path_raw.exists() {
                XiangShanError::IoError(err)
            } else {
                XiangShanError::BinaryNotFound {
                    path: emu_path_raw.display().to_string(),
                }
            }
        })?;
        let commit_log_path = run_dir.join("skiptrap.commit.log");
        let coverage_path = if self.config.coverage_mode.is_enabled() {
            Some(run_dir.join("coverage.dat"))
        } else {
            None
        };
        let mut cmd = Command::new(&emu_path);
        cmd.current_dir(run_dir);
        configure_xs_termination_command(&mut cmd);

        let has_ram_size_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--ram-size" || arg.starts_with("--ram-size="));
        let has_log_begin_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--log-begin" || arg.starts_with("--log-begin="));
        let has_dump_commit_trace_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--dump-commit-trace");
        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;

        cmd.arg("--image").arg(&elf_arg);
        if !has_ram_size_arg {
            cmd.arg("--ram-size=128MB");
        }
        let runtime_limits = configure_xs_runtime_limits(
            &mut cmd,
            &self.config.extra_emu_args,
            instruction_budget.max_instructions,
            instruction_budget.progress.default_max_cycles(),
        );
        info!(
            "XiangShan streaming runtime limits: max_cycles={} max_instructions={} log_end={:?}",
            runtime_limits.max_cycles, runtime_limits.max_instructions, runtime_limits.log_end,
        );
        if !has_dump_commit_trace_arg {
            cmd.arg("--dump-commit-trace");
        }
        if !has_log_begin_arg {
            cmd.arg("--log-begin=0");
        }
        if coverage_path.is_some() {
            cmd.arg("--dump-coverage");
        }
        if let Some(ref cov) = coverage_path {
            cmd.arg("--coverage-file").arg(cov);
        }
        for arg in &self.config.extra_emu_args {
            cmd.arg(arg);
        }

        let filtered_log = Arc::new(Mutex::new(fs::File::create(&commit_log_path).map_err(
            |source| {
                XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                    path: commit_log_path.clone(),
                    source,
                })
            },
        )?));
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let mut command_parts = Vec::new();
        command_parts.push(quote_os_str(emu_path.as_os_str()));
        command_parts.extend(cmd.get_args().map(quote_os_str));
        let command_display = format!(
            "cd \"{}\" && {}",
            run_dir.display(),
            command_parts.join(" ")
        );
        info!("Launching XiangShan streaming command: {}", command_display);

        let mut child = cmd.spawn().map_err(|source| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: std::io::Error::other("child stdout pipe missing"),
            })
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: std::io::Error::other("child stderr pipe missing"),
            })
        })?;
        let stdout_log = Arc::clone(&filtered_log);
        let stdout_path = commit_log_path.clone();
        let stdout_drain =
            thread::spawn(move || drain_xs_log_stream(stdout, stdout_log, stdout_path));
        let stderr_log = Arc::clone(&filtered_log);
        let stderr_path = commit_log_path.clone();
        let stderr_drain =
            thread::spawn(move || drain_xs_log_stream(stderr, stderr_log, stderr_path));

        let streaming_started = Instant::now();
        let mut delta = StreamingOutputDelta::new();
        let mut progress_emitter = StreamingProgressEmitter::default();
        let mut snapshot_schedule = StreamingSnapshotSchedule::new();
        let mut last_progress_at = Some(Instant::now());
        let mut last_commit_log_size = 0u64;
        let mut timed_out = None;
        let timeout = self.config.effective_timeout(harts > 1);
        let status = loop {
            if let Some(exit_status) = child.try_wait().map_err(|source| {
                XiangShanError::ProcessError(ProcessError::SpawnFailed {
                    command: command_display.clone(),
                    source,
                })
            })? {
                break exit_status;
            }
            let current_commit_log_size = fs::metadata(&commit_log_path)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            if current_commit_log_size != last_commit_log_size {
                last_commit_log_size = current_commit_log_size;
                last_progress_at = Some(Instant::now());
            }
            if progress_emitter
                .emit_if_due(streaming_started.elapsed(), current_commit_log_size, emit)
                .is_some_and(|keep_going| !keep_going)
            {
                let _ = kill_child_process_group(&mut child);
                let _ = child.wait();
                join_xs_log_drain(stdout_drain, "stdout")?;
                join_xs_log_drain(stderr_drain, "stderr")?;
                return Ok(None);
            }
            if snapshot_schedule.should_snapshot(current_commit_log_size)
                && let Some((log_text, complete_len)) =
                    riscv_fuzz_plugin_api::read_complete_utf8_prefix(&commit_log_path, false)?
            {
                let parse_started = Instant::now();
                match parse_xs_commit_trace_reader(log_text.as_bytes()) {
                    Ok(trace) if trace.has_content() => {
                        log_xiangshan_parse_summary(
                            "live",
                            complete_len,
                            parse_started.elapsed(),
                            &trace,
                        );
                        let ready =
                            streaming_snapshot_from_xiangshan_trace(&trace, &tracers, false)?;
                        let callback_now = streaming_started.elapsed();
                        let mut tracked_emit = |event| {
                            progress_emitter.observe_event(
                                &event,
                                callback_now,
                                current_commit_log_size,
                            );
                            emit(event)
                        };
                        let keep_going =
                            delta.emit_per_hart_delta(&ready, false, &mut tracked_emit);
                        if !keep_going {
                            let _ = kill_child_process_group(&mut child);
                            let _ = child.wait();
                            join_xs_log_drain(stdout_drain, "stdout")?;
                            join_xs_log_drain(stderr_drain, "stderr")?;
                            return Ok(None);
                        }
                    }
                    Ok(_) => {}
                    Err(error) => return Err(error),
                }
            }
            if let Some(limit) = timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                timed_out = Some(limit);
                let _ = kill_child_process_group(&mut child);
                break child.wait()?;
            }
            thread::sleep(Duration::from_millis(25));
        };

        join_xs_log_drain(stdout_drain, "stdout")?;
        join_xs_log_drain(stderr_drain, "stderr")?;

        if let Some(limit) = timed_out {
            return Err(XiangShanError::ProcessError(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }

        let exit_disposition =
            classify_xiangshan_exit_status(status, &command_display, &commit_log_path)?;

        if let Some(cov_path) = &coverage_path {
            if !cov_path.exists() {
                return Err(XiangShanError::ProcessError(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov_path).map_err(|err| {
                    XiangShanError::ProcessError(ProcessError::ProcessFailed {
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

        let final_log_bytes = fs::metadata(&commit_log_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        let final_parse_started = Instant::now();
        let final_commit_log_path = commit_log_path.clone();
        let Some((trace, mut ready)) = run_xiangshan_streaming_postprocess(
            move || {
                let trace = parse_xs_commit_trace(final_commit_log_path)?;
                let ready = if exit_disposition.requires_final_snapshot() {
                    streaming_snapshot_from_xiangshan_trace(&trace, &tracers, true)?
                } else {
                    tracers
                        .iter()
                        .map(|(hart_id, tracer)| {
                            build_execution_output(&trace, *hart_id, tracer, false)
                                .map(|output| (*hart_id, output))
                        })
                        .collect::<Result<BTreeMap<_, _>, _>>()?
                };
                Ok((trace, ready))
            },
            final_log_bytes,
            streaming_started,
            &mut progress_emitter,
            emit,
        )?
        else {
            return Ok(None);
        };
        log_xiangshan_parse_summary(
            "final",
            usize::try_from(final_log_bytes).unwrap_or(usize::MAX),
            final_parse_started.elapsed(),
            &trace,
        );
        info!(
            "XiangShan streaming parse work: live_snapshots={} live_reparsed_bytes={} final_log_bytes={final_log_bytes}",
            snapshot_schedule.snapshot_count, snapshot_schedule.live_reparsed_bytes
        );
        if let Some(reason) = exit_disposition.partial_stop_reason() {
            for output in ready.values_mut() {
                annotate_partial_trace_termination(output, reason);
            }
        }
        let callback_now = streaming_started.elapsed();
        let mut tracked_emit = |event| {
            progress_emitter.observe_event(&event, callback_now, final_log_bytes);
            emit(event)
        };
        if !delta.emit_per_hart_delta(&ready, true, &mut tracked_emit) {
            return Ok(None);
        }
        info!(
            "XiangShan streaming callback work: callbacks={} progress_events={} max_callback_gap_ms={}",
            progress_emitter.callback_count,
            progress_emitter.progress_count,
            progress_emitter.max_callback_gap.as_millis()
        );
        let mut perf = extract_perf_metrics_from_xs_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            &build.disassembly_file,
            &trace,
            &commit_log_path,
        )?;
        attach_xs_v2_roi_metrics(
            &mut perf,
            &ready,
            &build.disassembly_file,
            exit_disposition.requires_final_snapshot(),
        )?;
        Ok(Some(perf))
    }

    fn run_emu(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<XiangShanRunResult, XiangShanError> {
        let multicore = per_hart.len() > 1;
        let instruction_budget =
            xiangshan_instruction_budget(per_hart, typed_sequences, self.config.isa_base)?;
        info!(
            "XiangShan instruction budget: harts={} max_static_instructions_per_hart={} max_dynamic_asm_instructions_per_hart={} bounded_backedges={} unresolved_backedges={} progress_mode={} final_wait_iterations={} final_wait_hard_limit={} runtime_instruction_margin={} max_instructions={}",
            per_hart.len(),
            instruction_budget.max_static_instructions_per_hart,
            instruction_budget.max_dynamic_asm_instructions_per_hart,
            instruction_budget.bounded_backedges,
            instruction_budget.unresolved_backedges,
            instruction_budget.progress.mode.label(),
            instruction_budget.progress.final_wait_iterations,
            instruction_budget.progress.hard_limit,
            instruction_budget.runtime_instruction_margin,
            instruction_budget.max_instructions
        );
        let emu_path_raw = self.config.emulator_path(multicore)?;
        let emu_path = emu_path_raw.canonicalize().map_err(|err| {
            if emu_path_raw.exists() {
                XiangShanError::IoError(err)
            } else {
                XiangShanError::BinaryNotFound {
                    path: emu_path_raw.display().to_string(),
                }
            }
        })?;

        let commit_log_path = run_dir.join("skiptrap.commit.log");
        let coverage_path = if self.config.coverage_mode.is_enabled() {
            Some(run_dir.join("coverage.dat"))
        } else {
            None
        };

        let mut cmd = Command::new(&emu_path);
        cmd.current_dir(run_dir);

        configure_xs_termination_command(&mut cmd);

        let has_ram_size_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--ram-size" || arg.starts_with("--ram-size="));
        let has_log_begin_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--log-begin" || arg.starts_with("--log-begin="));
        let has_dump_commit_trace_arg = self
            .config
            .extra_emu_args
            .iter()
            .any(|arg| arg == "--dump-commit-trace");

        // The XiangShan wrapper runs with `current_dir(run_dir)`. Resolve the built ELF
        // explicitly so missing or ambiguous paths fail immediately instead of silently degrading.
        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;

        cmd.arg("--image").arg(&elf_arg);

        // Keep the default RAM size aligned with our conservative program_mem_range.
        if !has_ram_size_arg {
            cmd.arg("--ram-size=128MB");
        }

        // XiangShan can hang in the post-exit spin loop when GOODTRAP is not recognized
        // (e.g. difftest not loaded / misconfigured). Put conservative, coupled
        // execution and trace caps in place so the trace window cannot end first.
        let runtime_limits = configure_xs_runtime_limits(
            &mut cmd,
            &self.config.extra_emu_args,
            instruction_budget.max_instructions,
            instruction_budget.progress.default_max_cycles(),
        );
        info!(
            "XiangShan runtime limits: max_cycles={} max_instructions={} log_end={:?}",
            runtime_limits.max_cycles, runtime_limits.max_instructions, runtime_limits.log_end,
        );

        // Always request compact difftest commit trace so architectural register / exception
        // events do not depend on the heavyweight global debug stream.
        if !has_dump_commit_trace_arg {
            cmd.arg("--dump-commit-trace");
        }

        if !has_log_begin_arg {
            cmd.arg("--log-begin=0");
        }

        if coverage_path.is_some() {
            cmd.arg("--dump-coverage");
        }
        if let Some(ref cov) = coverage_path {
            cmd.arg("--coverage-file").arg(cov);
        }
        for arg in &self.config.extra_emu_args {
            cmd.arg(arg);
        }
        let filtered_log = Arc::new(Mutex::new(fs::File::create(&commit_log_path).map_err(
            |e| {
                XiangShanError::ProcessError(ProcessError::FileWriteFailed {
                    path: commit_log_path.clone(),
                    source: e,
                })
            },
        )?));
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);

        let mut command_parts = Vec::new();
        command_parts.push(quote_os_str(emu_path.as_os_str()));
        command_parts.extend(cmd.get_args().map(quote_os_str));

        let command_display = format!(
            "cd \"{}\" && {}",
            run_dir.display(),
            command_parts.join(" ")
        );
        info!("Launching XiangShan command: {}", command_display);

        let mut child = cmd.spawn().map_err(|err| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: err,
            })
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: std::io::Error::other("child stdout pipe missing"),
            })
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            XiangShanError::ProcessError(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: std::io::Error::other("child stderr pipe missing"),
            })
        })?;
        let stdout_log = Arc::clone(&filtered_log);
        let stdout_path = commit_log_path.clone();
        let stdout_drain =
            thread::spawn(move || drain_xs_log_stream(stdout, stdout_log, stdout_path));
        let stderr_log = Arc::clone(&filtered_log);
        let stderr_path = commit_log_path.clone();
        let stderr_drain =
            thread::spawn(move || drain_xs_log_stream(stderr, stderr_log, stderr_path));

        let timeout = self.config.effective_timeout(multicore);
        let mut last_progress_at = Some(Instant::now());
        let mut last_commit_log_size = 0u64;
        let wait_result = loop {
            if let Some(status) = child.try_wait().map_err(|e| {
                XiangShanError::ProcessError(ProcessError::SpawnFailed {
                    command: command_display.clone(),
                    source: e,
                })
            })? {
                break Ok(status);
            }
            let current_commit_log_size = fs::metadata(&commit_log_path)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            if current_commit_log_size != last_commit_log_size {
                last_commit_log_size = current_commit_log_size;
                last_progress_at = Some(Instant::now());
            }
            if let Some(limit) = timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                let _ = kill_child_process_group(&mut child);
                let _ = child.wait();
                break Err(XiangShanError::ProcessError(ProcessError::TimedOut {
                    command: command_display.clone(),
                    timeout: limit,
                }));
            }
            // avoid busy spin
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        join_xs_log_drain(stdout_drain, "stdout")?;
        join_xs_log_drain(stderr_drain, "stderr")?;
        let status = wait_result?;

        let exit_disposition =
            classify_xiangshan_exit_status(status, &command_display, &commit_log_path)?;

        if let Some(cov_path) = &coverage_path {
            if !cov_path.exists() {
                return Err(XiangShanError::ProcessError(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov_path).map_err(|err| {
                    XiangShanError::ProcessError(ProcessError::ProcessFailed {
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

        Ok(XiangShanRunResult {
            build: build.clone(),
            commit_log_path,
            exit_disposition,
        })
    }
}

fn extract_perf_metrics_from_xs_trace(
    _isa_base: ISABase,
    _riscv_impl: String,
    _harts: u32,
    _perf_enabled: bool,
    _dump_path: &Path,
    _trace: &XiangShanTrace,
    commit_log_path: &Path,
) -> Result<PerfMetrics, XiangShanError> {
    let log_text = fs::read_to_string(commit_log_path).map_err(|err| {
        XiangShanError::IoError(std::io::Error::new(
            err.kind(),
            format!(
                "failed to read XiangShan commit log {}: {err}",
                commit_log_path.display()
            ),
        ))
    })?;

    Ok(PerfMetrics {
        global_cycles: parse_global_cycles_from_text(&log_text),
        ..Default::default()
    })
}

fn attach_xs_v2_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    dump_path: &Path,
    require_complete_roi: bool,
) -> Result<(), XiangShanError> {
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
            XiangShanError::from(ParseError::HexParseError {
                value: raw_addr.to_string(),
                source,
            })
        })?;
        symbols.insert(symbol.to_string(), addr);
    }
    for hart_id in v2_harts {
        let begin_name = format!("cx_roi_begin_h{hart_id}");
        let end_name = format!("cx_roi_end_h{hart_id}");
        let begin = symbols.get(&begin_name).copied().ok_or_else(|| {
            XiangShanError::BuildElfError(format!("missing ROI marker {begin_name}"))
        })?;
        let end = symbols.get(&end_name).copied().ok_or_else(|| {
            XiangShanError::BuildElfError(format!("missing ROI marker {end_name}"))
        })?;
        let metrics = match HartPerfMetrics::measure_roi(&per_hart[&hart_id], begin, end) {
            Ok(metrics) => metrics,
            // A difftest abort may legitimately stop a partial diagnostic trace
            // before the ROI end marker. Emulator instruction/cycle limit exits
            // are classified and rejected separately, so they cannot reach this
            // fallback as a seemingly complete execution. Genuine trace
            // corruption still propagates as an error.
            Err(
                RoiMeasurementError::MissingMarker { .. } | RoiMeasurementError::MarkerOrder { .. },
            ) if !require_complete_roi => HartPerfMetrics::default(),
            Err(error) => return Err(XiangShanError::BuildElfError(error.to_string())),
        };
        perf.per_hart.insert(hart_id, metrics);
    }
    Ok(())
}

fn xs_commit_log_has_commit_records(log_text: &str) -> bool {
    log_text.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("retired hart")
            || trimmed.starts_with("commit pc")
            || (trimmed.starts_with('[') && trimmed.contains("] commit pc"))
    })
}

fn xs_commit_log_has_difftest_abort(log_text: &str) -> bool {
    log_text.contains(" different at pc = ")
        || log_text.contains("ABORT at pc =")
        || log_text.contains("HIT BAD TRAP")
}

fn read_xs_commit_log_for_error(commit_log_path: &Path) -> Result<String, XiangShanError> {
    fs::read_to_string(commit_log_path).map_err(|err| {
        XiangShanError::IoError(std::io::Error::new(
            err.kind(),
            format!(
                "failed to read XiangShan commit log {}: {err}",
                commit_log_path.display()
            ),
        ))
    })
}

fn find_xiangshan_execution_limit_marker(
    commit_log_path: &Path,
) -> Result<Option<String>, XiangShanError> {
    let file = fs::File::open(commit_log_path).map_err(|err| {
        XiangShanError::IoError(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect XiangShan commit log {}: {err}",
                commit_log_path.display()
            ),
        ))
    })?;
    for line in BufReader::new(file).lines() {
        let line = line?;
        if let Some(marker) = line.find("EXCEEDING CYCLE/INSTR LIMIT") {
            return Ok(Some(line[marker..].trim().to_string()));
        }
    }
    Ok(None)
}

fn xiangshan_unsuccessful_status_error(
    code: Option<i32>,
    log_text: &str,
    command_display: &str,
    commit_log_path: &Path,
) -> XiangShanError {
    if code == Some(1) && log_text.contains("Refill test failed!") {
        return XiangShanError::ProcessError(ProcessError::ProcessFailed {
            command: command_display.to_string(),
            stderr: format!(
                "XiangShan refill self-check aborted. See log: {}",
                commit_log_path.display()
            ),
        });
    }

    let stderr = if xs_commit_log_has_commit_records(log_text) {
        format!(
            "XiangShan emulator exited with status {:?} after producing commit records. Treating the commit trace as incomplete/truncated instead of returning partial per-instruction results. See log: {}",
            code,
            commit_log_path.display()
        )
    } else {
        format!(
            "XiangShan emulator exited with status {:?} before producing any commit records. See log: {}",
            code,
            commit_log_path.display()
        )
    };

    XiangShanError::ProcessError(ProcessError::ProcessFailed {
        command: command_display.to_string(),
        stderr,
    })
}

fn classify_xiangshan_exit_status(
    status: std::process::ExitStatus,
    command_display: &str,
    commit_log_path: &Path,
) -> Result<XiangShanExitDisposition, XiangShanError> {
    if let Some(detail) = find_xiangshan_execution_limit_marker(commit_log_path)? {
        return Err(XiangShanError::ExecutionLimitExceeded {
            detail,
            log_path: commit_log_path.to_path_buf(),
        });
    }
    if status.success() {
        return Ok(XiangShanExitDisposition::Complete);
    }

    let log_text = read_xs_commit_log_for_error(commit_log_path)?;
    if status.code() == Some(1)
        && xs_commit_log_has_commit_records(&log_text)
        && xs_commit_log_has_difftest_abort(&log_text)
    {
        return Ok(XiangShanExitDisposition::PartialDifftestAbort);
    }

    Err(xiangshan_unsuccessful_status_error(
        status.code(),
        &log_text,
        command_display,
        commit_log_path,
    ))
}

#[derive(Debug)]
pub struct XiangShanRunResult {
    #[allow(dead_code)]
    pub build: ElfBuildResult,
    pub commit_log_path: PathBuf,
    pub exit_disposition: XiangShanExitDisposition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XiangShanExitDisposition {
    Complete,
    PartialDifftestAbort,
}

impl XiangShanExitDisposition {
    fn requires_final_snapshot(self) -> bool {
        matches!(self, Self::Complete)
    }

    fn partial_stop_reason(self) -> Option<&'static str> {
        match self {
            Self::Complete => None,
            Self::PartialDifftestAbort => {
                Some("xiangshan difftest aborted after committing a partial trace")
            }
        }
    }
}

fn streaming_snapshot_from_xiangshan_trace(
    trace: &XiangShanTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> Result<BTreeMap<u32, HartExecutionOutput>, XiangShanError> {
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| {
            build_execution_output(trace, *hart_id, tracer, final_snapshot)
                .map(|output| (*hart_id, output))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    if final_snapshot {
        validate_final_pc_completeness(trace, tracers)?;
        Ok(per_hart)
    } else {
        let stable_before_cycle_by_hart = tracers
            .keys()
            .map(|hart_id| (*hart_id, trace.max_cycle_for_hart(*hart_id)))
            .collect::<BTreeMap<_, _>>();
        Ok(filter_per_hart_output_for_streaming(
            &per_hart,
            tracers,
            &stable_before_cycle_by_hart,
        ))
    }
}

fn filter_per_hart_output_for_streaming(
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    tracers: &BTreeMap<u32, Tracer>,
    stable_before_cycle_by_hart: &BTreeMap<u32, Option<u64>>,
) -> BTreeMap<u32, HartExecutionOutput> {
    per_hart
        .iter()
        .map(|(hart_id, hart)| {
            let Some(tracer) = tracers.get(hart_id) else {
                return (
                    *hart_id,
                    HartExecutionOutput {
                        hart_id: hart.hart_id,
                        instructions: Vec::new(),
                    },
                );
            };
            (
                *hart_id,
                filter_hart_output_for_streaming(
                    hart,
                    tracer,
                    stable_before_cycle_by_hart.get(hart_id).copied().flatten(),
                ),
            )
        })
        .collect()
}

fn filter_hart_output_for_streaming(
    hart: &HartExecutionOutput,
    tracer: &Tracer,
    stable_before_cycle: Option<u64>,
) -> HartExecutionOutput {
    let mut instructions = Vec::new();
    for instruction in &hart.instructions {
        if instruction.trace_inst_id.is_none() {
            continue;
        }
        if !instruction_ready_for_streaming(instruction, tracer, stable_before_cycle) {
            break;
        }
        instructions.push(instruction.clone());
    }

    HartExecutionOutput {
        hart_id: hart.hart_id,
        instructions,
    }
}

fn instruction_ready_for_streaming(
    instruction: &AsmInstructionExecution,
    tracer: &Tracer,
    stable_before_cycle: Option<u64>,
) -> bool {
    let Some(limit) = stable_before_cycle else {
        return false;
    };
    let Some(cycle) = instruction.timing.clk_end else {
        return false;
    };
    if cycle >= limit {
        return false;
    }
    if !instruction.exceptions.is_empty() {
        return true;
    }

    let Some(trace_instruction) = tracer.instruction_for_pc(&instruction.pc) else {
        return true;
    };
    let Some(op) = opcode(&trace_instruction.disassembly) else {
        return true;
    };
    if scalar_store_width(op).is_some() || float_store_width(op).is_some() {
        return !instruction.memory_writes.is_empty();
    }
    let expected = expected_destination_registers_for_traced_instruction(trace_instruction);
    if expected.is_empty() {
        return true;
    }
    instruction
        .register_writes
        .iter()
        .filter_map(|write| canonicalize_register_name(&write.name))
        .collect::<HashSet<_>>()
        .is_superset(&expected)
}

fn expected_source_pcs(tracer: &Tracer, source_index: usize) -> Vec<u64> {
    tracer
        .get_pcs_for_trace_inst(source_index)
        .cloned()
        .unwrap_or_default()
}

fn normalize_disassembly_for_decode(disassembly: &str) -> String {
    disassembly
        .replace(',', ", ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn destination_registers_for_instruction(
    instruction: &riscv_instruction::RiscvInstruction,
) -> HashSet<String> {
    instruction
        .register_operands()
        .into_iter()
        .filter(|operand| operand.usage == RuntimeOperandUsage::Destination)
        .filter_map(|operand| match operand.register.bank {
            RegisterBank::Integer if operand.register.physical_number == 0 => None,
            RegisterBank::Integer => Some(format!("x{}", operand.register.physical_number)),
            RegisterBank::FloatingPoint => Some(format!("f{}", operand.register.physical_number)),
            RegisterBank::Vector => Some(format!("v{}", operand.register.physical_number)),
        })
        .collect()
}

fn expected_destination_registers(disassembly: &str) -> HashSet<String> {
    let normalized = normalize_disassembly_for_decode(disassembly);
    let instruction = riscv_instruction::RiscvInstruction::decode_asm_with_context(
        &normalized,
        riscv_instruction::IsaDecodeContext::RV64,
    )
    .ok();
    let Some(instruction) = instruction else {
        return HashSet::new();
    };
    destination_registers_for_instruction(&instruction)
}

fn expected_destination_registers_for_traced_instruction(
    trace_instruction: &TracedInstruction,
) -> HashSet<String> {
    if let Some(instruction) = trace_instruction
        .parsed_disassembly
        .as_ref()
        .or(trace_instruction.source_instruction.as_ref())
    {
        return destination_registers_for_instruction(instruction);
    }
    expected_destination_registers(&trace_instruction.disassembly)
}

fn build_execution_output(
    trace: &XiangShanTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<HartExecutionOutput, XiangShanError> {
    validate_trace_records(trace)?;
    if trace.has_v2_for_hart(hart_id) {
        return build_v2_execution_output(trace, hart_id, tracer);
    }
    let associated_memory = associate_memory_writes(trace, hart_id, tracer);
    let register_writes =
        associate_missing_register_writes(trace, hart_id, tracer, &associated_memory);
    let observed_pcs = trace
        .registers
        .keys()
        .filter(|key| key.hart == hart_id)
        .map(|key| key.pc)
        .chain(register_writes.keys().copied())
        .chain(associated_memory.keys().copied())
        .chain(
            trace
                .exceptions
                .keys()
                .filter(|key| key.hart == hart_id)
                .map(|key| key.pc),
        )
        .chain(
            trace
                .instruction_timings
                .keys()
                .filter(|key| key.hart == hart_id)
                .map(|key| key.pc),
        )
        .collect::<Vec<_>>();

    let observed_pc_set = observed_pcs.iter().copied().collect::<HashSet<_>>();
    if final_snapshot {
        validate_final_observed_pcs_complete(
            tracer,
            hart_id,
            &observed_pc_set,
            &register_writes,
            &associated_memory,
            trace,
        )?;
    }
    let output = build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = Vec::new();
            if let Some(writes) = register_writes.get(&pc) {
                for write in writes {
                    regs.push(TraitRegisterValue {
                        name: write.register.clone(),
                        value: u128::from(write.value),
                        observed_bits: None,
                    });
                }
            }
            regs.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.value.cmp(&b.value)));
            regs
        },
        |pc| {
            let mut mems = associated_memory
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .flat_map(|write| write.bytes.iter().copied())
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            trace
                .exception(hart_id, pc)
                .map(|event| {
                    if event.cause == UNKNOWN_EXCEPTION_CODE {
                        vec![ExceptionCause::unknown("unknown XiangShan exceptionVec")]
                    } else {
                        vec![ExceptionCause::from_code(
                            event.cause,
                            format!("0x{:x}", event.cause),
                        )]
                    }
                })
                .unwrap_or_default()
        },
        |pc| {
            let mut timing_opt: Option<(u64, InstructionTiming)> = None;
            if let Some(entries) = trace.instruction_timing_entries(hart_id, pc) {
                for entry in entries {
                    let key = entry
                        .timing
                        .clk_end
                        .or(entry.timing.clk_start)
                        .or(entry.timing.clk_span)
                        .unwrap_or(0);
                    match &mut timing_opt {
                        Some((best_key, best_timing)) if key >= *best_key => {
                            *best_key = key;
                            *best_timing = entry.timing.clone();
                        }
                        None => timing_opt = Some((key, entry.timing.clone())),
                        _ => {}
                    }
                }
            }
            timing_opt.map(|(_, timing)| timing).unwrap_or_default()
        },
    );
    Ok(filter_unobserved_output(output, &observed_pc_set))
}

fn timing_identifies_terminal(
    side_effect: &InstructionTiming,
    terminal: &InstructionTiming,
) -> bool {
    side_effect.clk_start.is_some()
        && side_effect.clk_end.is_some()
        && side_effect.clk_start == terminal.clk_start
        && side_effect.clk_end == terminal.clk_end
}

/// Return the dynamic identity available on XiangShan's legacy timed side
/// effect records.  `store commit` rows carry the backend-allocation cycle,
/// but they do not carry the CXTRACE V2 token.  A hart cannot allocate two
/// executions of the same static PC in the same cycle, so the start cycle is
/// the stable identity shared by the store-visibility row and its V2 terminal.
///
/// The store-commit end cycle is intentionally not part of this identity: it
/// describes the memory visibility interval and is four cycles earlier than
/// the architectural terminal end in the current XiangShan trace format.
fn memory_event_identity(timing: &InstructionTiming) -> Option<u64> {
    timing.clk_start
}

/// Whether two memory records can be the same dynamic event for strict
/// duplicate/conflict checking.  Records without a start cycle are legacy
/// summaries and remain conservatively grouped together.  A keyed record and
/// an unkeyed record are also grouped together: without an identity it is not
/// safe to silently accept a possibly conflicting legacy payload.
fn memory_event_matches(left: &InstructionTiming, right: &InstructionTiming) -> bool {
    match (memory_event_identity(left), memory_event_identity(right)) {
        (Some(left), Some(right)) => left == right,
        _ => true,
    }
}

/// Match a timed `store commit` side effect to its CXTRACE V2 terminal.
/// XiangShan reports the same backend-allocation/start cycle for both rows,
/// while the store-visibility end cycle need not equal the architectural
/// terminal end cycle.  Matching only the start cycle preserves one-to-one
/// dynamic binding without treating the two timing domains as identical.
fn memory_timing_identifies_terminal(
    side_effect: &InstructionTiming,
    terminal: &InstructionTiming,
) -> bool {
    matches!(
        (memory_event_identity(side_effect), terminal.clk_start),
        (Some(side_start), Some(terminal_start)) if side_start == terminal_start
    )
}

/// Index dynamic evidence once per hart. A bounded polling loop can retire
/// the same PC tens of thousands of times; scanning and sorting the complete
/// trace for every terminal makes postprocessing quadratic in that history.
/// These keys select the same evidence as the reference lookup above. They
/// do not fold repeated PCs, infer missing writes, or relax binding guards.
struct V2RegisterEvidenceIndex<'a> {
    terminal_count_by_pc: HashMap<u64, usize>,
    compact: HashMap<(u64, Option<u64>), Vec<TraitRegisterValue>>,
    retired: HashMap<(u64, Option<u64>), Vec<&'a RetiredRegisterWriteHint>>,
}

impl<'a> V2RegisterEvidenceIndex<'a> {
    fn new(trace: &'a XiangShanTrace, hart_id: u32, tracer: &Tracer) -> Self {
        let mut terminals_by_pc = HashMap::<u64, Vec<&V2Terminal>>::new();
        for terminal in &trace.v2_terminals {
            if terminal.hart_id == hart_id {
                terminals_by_pc
                    .entry(terminal.pc)
                    .or_default()
                    .push(terminal);
            }
        }
        let terminal_count_by_pc = terminals_by_pc
            .iter()
            .map(|(pc, terminals)| (*pc, terminals.len()))
            .collect();
        let mut compact_by_pc = HashMap::<u64, Vec<&CompactRegisterWrite>>::new();
        for write in &trace.compact_register_writes {
            if write.hart_id == hart_id {
                compact_by_pc.entry(write.pc).or_default().push(write);
            }
        }
        let mut compact = HashMap::new();
        for (pc, mut terminals) in terminals_by_pc {
            let Some(traced) = tracer.instruction_for_pc(&pc) else {
                continue;
            };
            let writes = compact_by_pc.get(&pc).map(Vec::as_slice).unwrap_or(&[]);
            if terminals.len() > 1 {
                terminals.sort_by_key(|terminal| {
                    (
                        terminal.timing.term_seq.unwrap_or(u64::MAX),
                        terminal.timing.commit_slot.unwrap_or(u32::MAX),
                    )
                });
                let expected_registers =
                    expected_destination_registers_for_traced_instruction(traced)
                        .iter()
                        .map(|register| canonical_register_name(register))
                        .collect::<HashSet<_>>();
                if terminals.len() != writes.len()
                    || terminals.iter().any(|terminal| {
                        terminal.timing.terminal_kind != Some(InstructionTerminalKind::ArchCommit)
                            || terminal.timing.instret_seq.is_none()
                    })
                    || expected_registers.is_empty()
                    || writes.iter().any(|write| write.commit_seq.is_none())
                    || !writes
                        .windows(2)
                        .all(|pair| pair[0].commit_seq < pair[1].commit_seq)
                    || writes.iter().any(|write| {
                        !expected_registers.contains(&canonical_register_name(&write.register))
                    })
                {
                    continue;
                }
                for (terminal, write) in terminals.into_iter().zip(writes) {
                    if let Some(token) = terminal.timing.token {
                        // Keep the first ordinal for a token, exactly as the
                        // old position() lookup did. Trace validation still
                        // independently rejects duplicate V2 identities.
                        compact.entry((pc, Some(token))).or_insert_with(|| {
                            vec![TraitRegisterValue {
                                name: canonical_register_name(&write.register),
                                value: u128::from(write.value),
                                observed_bits: None,
                            }]
                        });
                    }
                }
            } else {
                let terminal = terminals[0];
                let exact = terminal.timing.instret_seq.and_then(|commit_seq| {
                    let matching = writes
                        .iter()
                        .copied()
                        .filter(|write| write.commit_seq == Some(commit_seq))
                        .collect::<Vec<_>>();
                    (!matching.is_empty()).then_some(matching)
                });
                let selected = exact.unwrap_or_else(|| writes.to_vec());
                let mut by_register = BTreeMap::new();
                for write in selected {
                    let register = canonical_register_name(&write.register);
                    by_register.insert(
                        register.clone(),
                        TraitRegisterValue {
                            name: register,
                            value: u128::from(write.value),
                            observed_bits: None,
                        },
                    );
                }
                compact.insert(
                    (pc, terminal.timing.token),
                    by_register.into_values().collect(),
                );
            }
        }
        let mut retired = HashMap::<_, Vec<_>>::new();
        for (key, hints) in &trace.retired_write_hints {
            if key.hart == hart_id {
                for hint in hints {
                    retired
                        .entry((key.pc, hint.terminal_token))
                        .or_default()
                        .push(hint);
                }
            }
        }
        Self {
            terminal_count_by_pc,
            compact,
            retired,
        }
    }

    fn compact_writes(&self, terminal: &V2Terminal) -> Vec<TraitRegisterValue> {
        self.compact
            .get(&(terminal.pc, terminal.timing.token))
            .cloned()
            .unwrap_or_default()
    }

    fn retired_hints(&self, terminal: &V2Terminal) -> &[&'a RetiredRegisterWriteHint] {
        self.retired
            .get(&(terminal.pc, terminal.timing.token))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

fn bind_retired_write_hints_to_v2_terminals(trace: &mut XiangShanTrace) {
    let mut terminals_by_key = HashMap::<_, Vec<_>>::new();
    for terminal in &trace.v2_terminals {
        terminals_by_key
            .entry(TraceKey::new(terminal.hart_id, terminal.pc))
            .or_default()
            .push(terminal);
    }
    for (key, hints) in &mut trace.retired_write_hints {
        let Some(terminals) = terminals_by_key.get(key) else {
            continue;
        };

        // The retirement hints and CX terminals are both emitted in dynamic
        // retirement order.  Cycle intervals are not unique on a superscalar
        // loop: two executions of the same PC can have identical start/end
        // cycles.  Drive the queue from terminals, not hints.  A growing live
        // snapshot can legitimately end after a hint line and before its V2
        // terminal; that trailing hint is not an execution row yet and must
        // not fail the stream.  Conversely, an output terminal without a
        // matched hint remains without that write, so the downstream typed
        // evidence checker reports it conservatively.
        let mut next_hint = 0usize;
        for terminal in terminals {
            let Some(relative_index) = hints[next_hint..]
                .iter()
                .position(|hint| timing_identifies_terminal(&hint.timing, &terminal.timing))
            else {
                continue;
            };
            let hint_index = next_hint + relative_index;
            if let Some(token) = terminal.timing.token {
                hints[hint_index].terminal_token = Some(token);
            }
            next_hint = hint_index.saturating_add(1);
        }
    }
}

/// Recover the architectural result of an AUIPC when XiangShan's commit
/// instrumentation reports an existing write as an all-zero value.
///
/// The XiangShan commit/ROB lines used by the provider can expose `pdest=0`
/// and `data=0` for AUIPC even though the instruction has retired.  This is a
/// provider trace bookkeeping defect: the value is not a legal AUIPC result
/// except in the special case where the architectural PC-relative sum itself
/// is zero.  Use the raw V2 instruction encoding and terminal PC to reconstruct
/// the value, but only when a write for the encoded destination already exists
/// and every observed candidate is zero.  A missing write, a non-zero wrong
/// value, or any mixed evidence remains reportable to the diff evidence
/// validator; this path does not weaken `ProviderRelativePc` validation.
fn repair_zero_auipc_writeback(terminal: &V2Terminal, regs: &mut Vec<TraitRegisterValue>) {
    // AUIPC has opcode 0b0010111.  The raw V2 instruction is preferable to
    // textual disassembly here because the latter may be source-expanded.
    if terminal.timing.terminal_kind != Some(InstructionTerminalKind::ArchCommit)
        || terminal.instruction & 0x7f != 0x17
    {
        return;
    }
    let destination = format!("x{}", (terminal.instruction >> 7) & 0x1f);
    let observed = regs
        .iter()
        .filter(|write| canonical_register_name(&write.name) == destination)
        .map(|write| write.value)
        .collect::<Vec<_>>();
    if observed.is_empty() || observed.iter().any(|value| *value != 0) {
        return;
    }

    // Bits [31:12] already contain the signed 32-bit AUIPC offset.  Casting
    // through i32 performs the required sign extension for RV64; wrapping_add
    // gives the corresponding RV32 low-word behavior after normalization.
    let offset = i64::from(terminal.instruction as i32 & !0xfff);
    let architectural_value = terminal.pc.wrapping_add(offset as u64);
    regs.retain(|write| canonical_register_name(&write.name) != destination);
    regs.push(TraitRegisterValue {
        name: destination,
        value: u128::from(architectural_value),
        observed_bits: None,
    });
}

fn build_v2_execution_output(
    trace: &XiangShanTrace,
    hart_id: u32,
    tracer: &Tracer,
) -> Result<HartExecutionOutput, XiangShanError> {
    let associated_memory = associate_memory_writes(trace, hart_id, tracer);
    let register_writes =
        associate_missing_register_writes(trace, hart_id, tracer, &associated_memory);
    let register_evidence = V2RegisterEvidenceIndex::new(trace, hart_id, tracer);
    let mut terminals = trace
        .v2_terminals
        .iter()
        .filter(|terminal| terminal.hart_id == hart_id)
        .collect::<Vec<_>>();
    terminals.sort_by_key(|terminal| {
        (
            terminal.timing.term_seq.unwrap_or(u64::MAX),
            terminal.timing.commit_slot.unwrap_or(u32::MAX),
        )
    });

    let mut instructions = Vec::with_capacity(terminals.len());
    for terminal in terminals {
        if !terminal.timing.is_consistent() {
            return Err(malformed_xs_v2(
                &format!(
                    "hart={} token={:?} pc=0x{:x}",
                    hart_id, terminal.timing.token, terminal.pc
                ),
                "provider constructed an inconsistent V2 timing",
            ));
        }
        let Some(traced) = tracer.instruction_for_pc(&terminal.pc) else {
            // The architectural trace covers reset/boot and post-test harness
            // code as well.  Only the ELF section selected for this hart is a
            // provider instruction row.
            continue;
        };
        let Some(instruction) = traced
            .source_instruction
            .clone()
            .or_else(|| traced.parsed_disassembly.clone())
        else {
            continue;
        };
        let pc_is_dynamic = register_evidence
            .terminal_count_by_pc
            .get(&terminal.pc)
            .copied()
            .unwrap_or_default()
            > 1;
        let canonical_compact_writes = register_evidence.compact_writes(terminal);
        let canonical_compact_registers = canonical_compact_writes
            .iter()
            .map(|write| canonical_register_name(&write.name))
            .collect::<HashSet<_>>();
        let exact_retired_writes = register_evidence
            .retired_hints(terminal)
            .iter()
            .filter_map(|hint| {
                let register =
                    synthesized_retired_hint_register_name(tracer, hint.pc, hint.logical_dest)?;
                let value =
                    synthesized_retired_hint_value(tracer, hint.pc, hint.logical_dest, hint)?;
                Some(TraitRegisterValue {
                    name: register,
                    value: u128::from(value),
                    observed_bits: None,
                })
            })
            // A retired hint is an auxiliary physical/ROB observation.  When
            // the same dynamic PC/destination has a compact architectural
            // commit, the compact value is canonical and the stale hint must
            // not overwrite it.
            .filter(|write| {
                !canonical_compact_registers.contains(&canonical_register_name(&write.name))
            })
            .collect::<Vec<_>>();
        let exact_retired_registers = exact_retired_writes
            .iter()
            .map(|write| canonical_register_name(&write.name))
            .collect::<HashSet<_>>();
        // Legacy side-effect lines do not yet carry a CX token.  Attach them
        // only when the PC identifies one dynamic terminal, or when their
        // architectural-retire interval exactly identifies this token.  This
        // prevents same-PC loops and the other hart from contaminating rows;
        // ambiguous physical store-visibility records remain auxiliary.  A
        // compact commit with an exact V2 retirement sequence is canonical and
        // has already displaced any same-PC/destination retired hint above.
        let mut regs = register_writes
            .get(&terminal.pc)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .filter(|write| {
                (!pc_is_dynamic || timing_identifies_terminal(&write.timing, &terminal.timing))
                    && !exact_retired_registers.contains(&canonical_register_name(&write.register))
                    && !canonical_compact_registers
                        .contains(&canonical_register_name(&write.register))
            })
            .map(|write| TraitRegisterValue {
                name: write.register.clone(),
                value: u128::from(write.value),
                observed_bits: None,
            })
            .collect::<Vec<_>>();
        regs.extend(canonical_compact_writes);
        regs.extend(exact_retired_writes);
        // XiangShan's legacy `retired`/compact bookkeeping can expose a
        // stale zero for the link destination of a retired jump: the BJU
        // no-writeback debug path may overwrite the same debug record after
        // the architectural writeback.  The architectural value is exact for
        // this opcode and terminal PC, so repair only an existing, typed link
        // write.  Do not synthesize a missing write, and do not touch jr/x0,
        // traps, or ordinary register writes; those remain reportable.
        if terminal.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit)
            && let Some((link_register, instruction_length)) =
                xiangshan_link_register_and_length(&instruction)
        {
            let canonical_link = terminal.pc.wrapping_add(instruction_length);
            let link_values = regs
                .iter()
                .filter(|write| canonical_register_name(&write.name) == link_register)
                .map(|write| write.value)
                .collect::<Vec<_>>();
            // The known Rob.scala bookkeeping defect produces an unambiguous
            // zero candidate (compact and retired records agree on zero).
            // If a non-zero value is present, retain it so a real wrong link
            // remains a reportable architectural difference.
            if !link_values.is_empty() && link_values.iter().all(|value| *value == 0) {
                regs.retain(|write| canonical_register_name(&write.name) != link_register);
                regs.push(TraitRegisterValue {
                    name: link_register,
                    value: u128::from(canonical_link),
                    observed_bits: None,
                });
            }
        }
        repair_zero_auipc_writeback(terminal, &mut regs);
        regs.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then(left.value.cmp(&right.value))
        });
        regs.dedup();

        let mut mems = associated_memory
            .get(&terminal.pc)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .filter(|write| {
                !pc_is_dynamic || memory_timing_identifies_terminal(&write.timing, &terminal.timing)
            })
            .flat_map(|write| write.bytes.iter().copied())
            .map(|(addr, value)| TraitMemValue { addr, value })
            .collect::<Vec<_>>();
        mems.sort_by_key(|write| write.addr);
        mems.dedup();

        let exceptions =
            if terminal.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap) {
                vec![ExceptionCause::from_code(
                    terminal.cause,
                    format!("0x{:x}", terminal.cause),
                )]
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
            register_writes: regs,
            memory_writes: mems,
            memory_reads: None,
            timing: terminal.timing.clone(),
            machine_encoding: None,
        });
    }
    Ok(HartExecutionOutput {
        hart_id,
        instructions,
    })
}

fn validate_final_observed_pcs_complete(
    tracer: &Tracer,
    hart_id: u32,
    observed_pcs: &HashSet<u64>,
    register_writes: &HashMap<u64, Vec<RegisterWrite>>,
    associated_memory: &HashMap<u64, Vec<MemoryWrite>>,
    trace: &XiangShanTrace,
) -> Result<(), XiangShanError> {
    let mut checked = HashSet::new();
    for instruction in tracer.instructions() {
        let Some(source_index) = instruction.trace_inst_local_index else {
            continue;
        };
        if !checked.insert(source_index) {
            continue;
        }
        let Some(expected) = tracer.get_pcs_for_trace_inst(source_index) else {
            continue;
        };
        if expected
            .iter()
            .any(|pc| trace.exceptions_contain_pc(hart_id, *pc))
        {
            continue;
        }
        if traced_instruction_group_is_architecturally_covered(
            tracer,
            source_index,
            expected,
            observed_pcs,
            register_writes,
            associated_memory,
        ) {
            continue;
        }
        if let Some(missing) = expected.iter().copied().find(|pc| {
            !observed_pcs.contains(pc) && !traced_pc_is_architecturally_inert(tracer, *pc)
        }) {
            return Err(XiangShanError::IncompleteTrace {
                source_index,
                detail: format!("missing pc=0x{missing:x} before output construction"),
            });
        }
    }
    Ok(())
}

fn traced_instruction_group_is_architecturally_covered(
    tracer: &Tracer,
    source_index: usize,
    expected_pcs: &[u64],
    observed_pcs: &HashSet<u64>,
    register_writes: &HashMap<u64, Vec<RegisterWrite>>,
    associated_memory: &HashMap<u64, Vec<MemoryWrite>>,
) -> bool {
    let observed_expected_pcs = expected_pcs
        .iter()
        .copied()
        .filter(|pc| observed_pcs.contains(pc))
        .collect::<Vec<_>>();
    if observed_expected_pcs.is_empty() {
        return false;
    }
    if observed_expected_pcs.len() == expected_pcs.len() {
        return true;
    }

    let expected_registers = expected_pcs
        .iter()
        .filter_map(|pc| tracer.instruction_for_pc(pc))
        .filter(|instruction| instruction.trace_inst_local_index == Some(source_index))
        .flat_map(expected_destination_registers_for_traced_instruction)
        .map(|register| canonical_register_name(&register))
        .collect::<HashSet<_>>();
    if !expected_registers.is_empty() {
        let observed_registers = observed_expected_pcs
            .iter()
            .filter_map(|pc| register_writes.get(pc))
            .flat_map(|writes| writes.iter())
            .map(|write| canonical_register_name(&write.register))
            .collect::<HashSet<_>>();
        if observed_registers.is_superset(&expected_registers) {
            return true;
        }
    }

    let has_memory_side_effect = expected_pcs
        .iter()
        .filter_map(|pc| tracer.instruction_for_pc(pc))
        .filter_map(|instruction| opcode(&instruction.disassembly))
        .any(|op| {
            scalar_store_width(op).is_some()
                || float_store_width(op).is_some()
                || op.starts_with("amo")
                || op.starts_with("lr.")
                || op.starts_with("sc.")
        });
    if has_memory_side_effect
        && observed_expected_pcs.iter().any(|pc| {
            associated_memory
                .get(pc)
                .is_some_and(|writes| !writes.is_empty())
        })
    {
        return true;
    }

    false
}

fn filter_unobserved_output(
    mut output: HartExecutionOutput,
    observed_pcs: &HashSet<u64>,
) -> HartExecutionOutput {
    output
        .instructions
        .retain(|row| observed_pcs.contains(&row.pc));
    output
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutputRowLocation {
    row_index: usize,
}

fn row_order_key(row: &AsmInstructionExecution) -> (u64, u64) {
    (
        row.timing
            .clk_end
            .or(row.timing.clk_start)
            .or(row.timing.clk_span)
            .unwrap_or(0),
        row.pc,
    )
}

fn terminal_output_row_location(output: &HartExecutionOutput) -> Option<OutputRowLocation> {
    output
        .instructions
        .iter()
        .enumerate()
        .max_by_key(|(_, row)| row_order_key(row))
        .map(|(row_index, _)| OutputRowLocation { row_index })
}

fn annotate_partial_trace_termination(output: &mut HartExecutionOutput, reason: &str) {
    let Some(location) = terminal_output_row_location(output) else {
        return;
    };

    let marker = ExceptionCause::unknown(reason);
    if let Some(row) = output.instructions.get_mut(location.row_index)
        && row.exceptions.is_empty()
    {
        row.exceptions.push(marker);
    }
}

fn validate_trace_records(trace: &XiangShanTrace) -> Result<(), XiangShanError> {
    for (key, writes) in &trace.memory {
        // A repeated address is a valid sequence when every occurrence has a
        // distinct timed dynamic identity (for example, an AMO polling loop).
        // Keep the legacy strictness for unkeyed records, and reject a mix of
        // keyed and unkeyed records because that mix cannot be associated
        // safely with one terminal.
        let mut seen = HashMap::<(Option<u64>, u64), u8>::new();
        let mut seen_by_addr = HashMap::<u64, u8>::new();
        let mut seen_keyed_addresses = HashSet::<u64>::new();
        let mut seen_unkeyed_addresses = HashSet::<u64>::new();
        for write in writes {
            for (addr, value) in &write.bytes {
                let identity = memory_event_identity(&write.timing);
                let mixed_identity = match identity {
                    Some(_) => seen_unkeyed_addresses.contains(addr),
                    None => seen_keyed_addresses.contains(addr),
                };
                let previous = seen
                    .get(&(identity, *addr))
                    .copied()
                    .or_else(|| seen_by_addr.get(addr).copied().filter(|_| mixed_identity));
                if let Some(previous) = previous {
                    let detail = format!(
                        "memory byte 0x{addr:016x} appears more than once (0x{previous:02x}, 0x{value:02x})"
                    );
                    return Err(if previous == *value {
                        XiangShanError::DuplicateTraceRecord {
                            kind: "memory",
                            hart: key.hart,
                            pc: key.pc,
                            detail,
                        }
                    } else {
                        XiangShanError::ConflictingTraceRecord {
                            kind: "memory",
                            hart: key.hart,
                            pc: key.pc,
                            detail,
                        }
                    });
                }
                seen.insert((identity, *addr), *value);
                seen_by_addr.entry(*addr).or_insert(*value);
                if identity.is_some() {
                    seen_keyed_addresses.insert(*addr);
                } else {
                    seen_unkeyed_addresses.insert(*addr);
                }
            }
        }
    }

    Ok(())
}

/// Whether the traced instruction at `pc` is architecturally inert with respect
/// to the completeness check: it commits no architectural side effect the
/// check tracks — it writes only `x0` (or nothing), performs no memory access,
/// and cannot raise an exception.
///
/// Such an instruction may legitimately be absent from the observed trace when
/// it is unreachable dead code. The generator's coupled-launch rendezvous emits
/// a 2-byte `c.j` followed by an assembler `.balign` filler `c.addi x0,0`
/// (encoding `0x0001`); the `c.j` jumps over the filler, so it never commits,
/// yet the dump-block-to-source-line mapping attributes both PCs to the
/// `j ...after_data` source line. Requiring that dead PC to appear in the
/// trace falsely flags every such launch as truncated.
fn traced_pc_is_architecturally_inert(tracer: &Tracer, pc: u64) -> bool {
    let Some(instruction) = tracer.instruction_for_pc(&pc) else {
        return false;
    };
    if !expected_destination_registers_for_traced_instruction(instruction).is_empty() {
        return false;
    }
    let Some(op) = opcode(&instruction.disassembly) else {
        return false;
    };
    if scalar_store_width(op).is_some()
        || float_store_width(op).is_some()
        || op.starts_with("amo")
        || op.starts_with("lr.")
        || op.starts_with("sc.")
    {
        return false;
    }
    // Instructions that raise an exception or mutate architectural state
    // (CSR, privilege, control transfer to a trap) even without a register or
    // memory write are not inert: their absence could hide a real diff.
    !matches!(
        op,
        "ecall"
            | "ebreak"
            | "unimp"
            | "c.unimp"
            | "wfi"
            | "mret"
            | "sret"
            | "uret"
            | "csrrw"
            | "csrrs"
            | "csrrc"
            | "csrrwi"
            | "csrrsi"
            | "csrrci"
            | "csrw"
            | "csrs"
            | "csrc"
            | "csrwi"
            | "csrsi"
            | "csrci"
    )
}

fn validate_final_pc_completeness(
    trace: &XiangShanTrace,
    tracers: &BTreeMap<u32, Tracer>,
) -> Result<(), XiangShanError> {
    for (&hart_id, tracer) in tracers {
        let observed = observed_trace_pcs(trace, hart_id);
        for source_index in source_indices_for_tracer(tracer) {
            let expected = expected_source_pcs(tracer, source_index);
            if expected.is_empty() {
                continue;
            }
            let observed_expected = expected
                .iter()
                .copied()
                .filter(|pc| observed.contains(pc))
                .collect::<Vec<_>>();
            if observed_expected.is_empty() {
                continue;
            }
            if let Some(exception_pc) = expected
                .iter()
                .copied()
                .find(|pc| trace.exceptions_contain_pc(hart_id, *pc))
            {
                let mut required = Vec::new();
                for pc in expected.iter().copied() {
                    required.push(pc);
                    if pc == exception_pc {
                        break;
                    }
                }
                let missing = required
                    .iter()
                    .copied()
                    .filter(|pc| !observed.contains(pc))
                    .filter(|pc| !traced_pc_is_architecturally_inert(tracer, *pc))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Err(XiangShanError::IncompleteTrace {
                        source_index,
                        detail: format!(
                            "missing PCs before exception: {}",
                            format_pc_list(&missing)
                        ),
                    });
                }
                let after_exception = expected
                    .iter()
                    .copied()
                    .skip_while(|pc| *pc != exception_pc)
                    .skip(1)
                    .filter(|pc| observed.contains(pc))
                    .collect::<Vec<_>>();
                if !after_exception.is_empty() {
                    return Err(XiangShanError::ConflictingTraceRecord {
                        kind: "source instruction",
                        hart: hart_id,
                        pc: exception_pc,
                        detail: format!(
                            "instruction has exception and later observed PCs: {}",
                            format_pc_list(&after_exception)
                        ),
                    });
                }
            } else {
                if traced_instruction_group_is_architecturally_covered_in_trace(
                    tracer,
                    hart_id,
                    source_index,
                    &expected,
                    &observed,
                    trace,
                ) {
                    continue;
                }
                let missing = expected
                    .iter()
                    .copied()
                    .filter(|pc| !observed.contains(pc))
                    .filter(|pc| !traced_pc_is_architecturally_inert(tracer, *pc))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Err(XiangShanError::IncompleteTrace {
                        source_index,
                        detail: format!("missing PCs: {}", format_pc_list(&missing)),
                    });
                }
            }
        }
    }
    Ok(())
}

fn traced_instruction_group_is_architecturally_covered_in_trace(
    tracer: &Tracer,
    hart_id: u32,
    source_index: usize,
    expected_pcs: &[u64],
    observed_pcs: &HashSet<u64>,
    trace: &XiangShanTrace,
) -> bool {
    let observed_expected_pcs = expected_pcs
        .iter()
        .copied()
        .filter(|pc| observed_pcs.contains(pc))
        .collect::<Vec<_>>();
    if observed_expected_pcs.is_empty() {
        return false;
    }
    if observed_expected_pcs.len() == expected_pcs.len() {
        return true;
    }

    let expected_registers = expected_pcs
        .iter()
        .filter_map(|pc| tracer.instruction_for_pc(pc))
        .filter(|instruction| instruction.trace_inst_local_index == Some(source_index))
        .flat_map(expected_destination_registers_for_traced_instruction)
        .map(|register| canonical_register_name(&register))
        .collect::<HashSet<_>>();
    if !expected_registers.is_empty() {
        let observed_registers = observed_expected_pcs
            .iter()
            .filter_map(|pc| trace.registers.get(&TraceKey::new(hart_id, *pc)))
            .flat_map(|writes| writes.iter())
            .map(|write| canonical_register_name(&write.register))
            .collect::<HashSet<_>>();
        if observed_registers.is_superset(&expected_registers) {
            return true;
        }
    }

    let has_memory_side_effect = expected_pcs
        .iter()
        .filter_map(|pc| tracer.instruction_for_pc(pc))
        .filter_map(|instruction| opcode(&instruction.disassembly))
        .any(|op| {
            scalar_store_width(op).is_some()
                || float_store_width(op).is_some()
                || op.starts_with("amo")
                || op.starts_with("lr.")
                || op.starts_with("sc.")
        });
    if has_memory_side_effect
        && observed_expected_pcs.iter().any(|pc| {
            trace
                .memory
                .get(&TraceKey::new(hart_id, *pc))
                .is_some_and(|writes| !writes.is_empty())
        })
    {
        return true;
    }

    false
}

fn observed_trace_pcs(trace: &XiangShanTrace, hart_id: u32) -> HashSet<u64> {
    trace
        .registers
        .keys()
        .chain(trace.memory.keys())
        .chain(trace.exceptions.keys())
        .chain(trace.instruction_timings.keys())
        .filter(|key| key.hart == hart_id)
        .map(|key| key.pc)
        .collect()
}

fn source_indices_for_tracer(tracer: &Tracer) -> Vec<usize> {
    let mut indices = tracer
        .instructions()
        .iter()
        .filter_map(|inst| inst.trace_inst_local_index)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices
}

fn format_pc_list(pcs: &[u64]) -> String {
    pcs.iter()
        .map(|pc| format!("0x{pc:016x}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn associate_memory_writes(
    trace: &XiangShanTrace,
    hart_id: u32,
    _tracer: &Tracer,
) -> HashMap<u64, Vec<MemoryWrite>> {
    trace
        .memory
        .iter()
        .filter(|(key, _)| key.hart == hart_id)
        .map(|(key, writes)| (key.pc, writes.clone()))
        .collect()
}

fn associate_missing_register_writes(
    trace: &XiangShanTrace,
    hart_id: u32,
    tracer: &Tracer,
    _associated_memory: &HashMap<u64, Vec<MemoryWrite>>,
) -> HashMap<u64, Vec<RegisterWrite>> {
    let mut writes = trace
        .registers
        .iter()
        .filter(|(key, _)| key.hart == hart_id)
        .map(|(key, writes)| (key.pc, writes.clone()))
        .collect::<HashMap<_, _>>();

    for (key, hints) in trace
        .retired_write_hints
        .iter()
        .filter(|(key, _)| key.hart == hart_id)
    {
        for hint in hints {
            let entry = writes.entry(key.pc).or_default();
            if entry
                .iter()
                .any(|write| register_number(&write.register) == Some(hint.logical_dest))
            {
                continue;
            }
            let Some(register) =
                synthesized_retired_hint_register_name(tracer, hint.pc, hint.logical_dest)
            else {
                continue;
            };
            let Some(value) =
                synthesized_retired_hint_value(tracer, hint.pc, hint.logical_dest, hint)
            else {
                continue;
            };
            entry.push(RegisterWrite {
                pc: hint.pc,
                register,
                value,
                timing: hint.timing.clone(),
            });
        }
    }

    writes
}

fn synthesized_retired_hint_register_name(
    tracer: &Tracer,
    pc: u64,
    logical_dest: u32,
) -> Option<String> {
    let trace_instruction = tracer.instruction_for_pc(&pc)?;
    let mut matches = expected_destination_registers_for_traced_instruction(trace_instruction)
        .into_iter()
        .filter(|register| register_number(register) == Some(logical_dest))
        .collect::<Vec<_>>();
    if matches.len() == 1 {
        return matches.pop();
    }

    let opcode = opcode(&trace_instruction.disassembly)?;
    if !(opcode.starts_with("mop.r.") || opcode.starts_with("mop.rr.")) {
        return None;
    }

    let operands = trace_instruction
        .disassembly
        .split_once(char::is_whitespace)
        .map(|(_, operands)| operands.trim())?;
    let first_operand = operands.split(',').next()?.trim();
    let parsed = parse_register_name(first_operand)?;
    if u32::from(parsed.index) != logical_dest {
        return None;
    }

    Some(first_operand.to_ascii_lowercase())
}

fn synthesized_retired_hint_value(
    tracer: &Tracer,
    pc: u64,
    logical_dest: u32,
    hint: &RetiredRegisterWriteHint,
) -> Option<u64> {
    tracer.instruction_for_pc(&pc)?;
    let register = synthesized_retired_hint_register_name(tracer, pc, logical_dest)?;
    // XiangShan's legacy ROB line always exposes the integer-side data field. For an FPR or
    // vector destination that field is commonly zero and is not the architectural write value;
    // only the compact commit record carries the authoritative non-integer payload.
    if !register.starts_with('x') {
        return None;
    }
    if !hint.physical_dest_zero {
        return Some(hint.value);
    }
    if register_number(&register) != Some(logical_dest) {
        return None;
    }

    // A physical destination of 0 means the write went to physical register 0, which XiangShan's
    // register file hardwires to zero. That is exactly what move elimination
    // (`addi rd, rs, 0` / `li rd, 0` / `c.li rd, 0`: `pdest` aliases the source's physical
    // register) and Zimop produce: no physical register is allocated, `pdest` becomes 0, and the
    // retired line's `data` field is stale writeback garbage rather than the architectural value.
    // The architectural value is 0, matching what the compact commit record would produce
    // (`pregs_xrf[0] == 0`), so the two commit streams stay consistent. (For the rare non-move
    // case such as `auipc` that also logs `pdest 0`, the compact stream records the same 0 from
    // `pregs_xrf[0]`, and such pc-derived results are excluded from cross-core comparison.)
    Some(0)
}

fn opcode(disassembly: &str) -> Option<&str> {
    disassembly.split_whitespace().next()
}

fn scalar_store_width(opcode: &str) -> Option<usize> {
    match opcode {
        "sb" | "c.sb" => Some(1),
        "sh" | "c.sh" => Some(2),
        "sw" | "c.sw" | "c.swsp" => Some(4),
        "sd" | "c.sd" | "c.sdsp" => Some(8),
        _ => None,
    }
}

fn float_store_width(opcode: &str) -> Option<usize> {
    match opcode {
        "fsh" => Some(2),
        "fsw" | "c.fsw" | "c.fswsp" => Some(4),
        "fsd" | "c.fsd" | "c.fsdsp" => Some(8),
        _ => None,
    }
}

fn xiangshan_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "testcase_code_end:")],
    }
}

fn register_number(register: &str) -> Option<u32> {
    parse_register_name(register).map(|parsed| parsed.index as u32)
}

fn canonical_register_name(register: &str) -> String {
    match parse_register_name(register) {
        Some(parsed) => match parsed.bank {
            RegisterBank::Integer => format!("x{}", parsed.index),
            RegisterBank::FloatingPoint => format!("f{}", parsed.index),
            RegisterBank::Vector => format!("v{}", parsed.index),
        },
        None => register.to_ascii_lowercase(),
    }
}

/// Return the exact link destination and architectural return-address length
/// for a retired jump.  Compressed `c.jal`/`c.jalr` implicitly write x1 and
/// return `pc+2`; 32-bit `jal`/`jalr` use their explicit non-zero rd and return
/// `pc+4`.  This helper is intentionally opcode-scoped so the compatibility
/// path cannot hide a normal x1 mismatch.
fn xiangshan_link_register_and_length(
    instruction: &riscv_instruction::RiscvInstruction,
) -> Option<(String, u64)> {
    let tokens = instruction
        .to_string()
        .replace(',', " ")
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>();
    match tokens.first()?.as_str() {
        "c.jal" | "c.jalr" => Some(("x1".to_string(), 2)),
        "jal" | "jalr" => {
            let register = tokens
                .get(1)
                .and_then(|token| token.strip_prefix('x'))
                .and_then(|number| number.parse::<u8>().ok())
                .filter(|register| (1..=31).contains(register))?;
            Some((format!("x{register}"), 4))
        }
        _ => None,
    }
}

fn commit_disassembly_text(rest: &str) -> &str {
    let trimmed = rest.trim_start();
    if trimmed.starts_with('(')
        && let Some(close_idx) = trimmed.find(')')
    {
        return trimmed[close_idx + 1..].trim_start();
    }
    trimmed
}

fn commit_first_operand(rest: &str) -> Option<&str> {
    let asm = commit_disassembly_text(rest);
    let space_idx = asm.find(char::is_whitespace)?;
    let operands = asm[space_idx..].trim_start();
    operands.split(',').next().map(str::trim)
}

fn commit_destination_register(
    dst_num: u32,
    dst_prefix: Option<&str>,
    rest: &str,
) -> Result<String, XiangShanError> {
    if let Some(prefix) = dst_prefix {
        return Ok(match prefix {
            "f" | "F" => format!("f{}", dst_num),
            "v" | "V" => format!("v{}", dst_num),
            _ => format!("x{}", dst_num),
        });
    }

    if let Some(first_operand) = commit_first_operand(rest)
        && let Some(parsed) = parse_register_name(first_operand)
        && u32::from(parsed.index) == dst_num
    {
        return Ok(first_operand
            .trim()
            .trim_end_matches(',')
            .to_ascii_lowercase());
    }

    Ok(format!("x{}", dst_num))
}

fn parse_xs_commit_trace<P: AsRef<Path>>(path: P) -> Result<XiangShanTrace, XiangShanError> {
    let file = fs::File::open(path.as_ref()).map_err(|e| {
        XiangShanError::ProcessError(ProcessError::LogFileOpenFailed {
            path: path.as_ref().to_path_buf(),
            source: e,
        })
    })?;
    let reader = BufReader::new(file);
    parse_xs_commit_trace_reader(reader)
}

fn malformed_xs_v2(line: &str, detail: impl Into<String>) -> XiangShanError {
    XiangShanError::MalformedCxTraceV2 {
        detail: detail.into(),
        line: line.to_string(),
    }
}

fn parse_xs_v2_terminal(line: &str) -> Result<Option<V2Terminal>, XiangShanError> {
    if !line.starts_with("CXTRACE ") {
        return Ok(None);
    }
    let fields = line
        .split_whitespace()
        .skip(1)
        .filter_map(|field| field.split_once('='))
        .collect::<HashMap<_, _>>();
    if fields.get("v").copied() != Some("2")
        || fields.get("event").copied() != Some("inst_terminal")
    {
        return Ok(None);
    }
    let required = |key: &str| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| malformed_xs_v2(line, format!("missing {key}")))
    };
    let decimal = |key: &str| -> Result<u64, XiangShanError> {
        let raw = required(key)?;
        raw.parse::<u64>()
            .map_err(|_| malformed_xs_v2(line, format!("invalid decimal {key}={raw}")))
    };
    let hexadecimal = |key: &str| -> Result<u64, XiangShanError> {
        let raw = required(key)?;
        u64::from_str_radix(raw.trim_start_matches("0x"), 16)
            .map_err(|_| malformed_xs_v2(line, format!("invalid hexadecimal {key}={raw}")))
    };
    if required("core")? != "xiangshan"
        || required("start_kind")? != "backend_alloc"
        || required("start_valid")? != "1"
    {
        return Err(malformed_xs_v2(line, "invalid core/start metadata"));
    }
    let hart_id = u32::try_from(decimal("hart")?)
        .map_err(|_| malformed_xs_v2(line, "hart does not fit u32"))?;
    let terminal_kind = match required("end_kind")? {
        "arch_commit" => InstructionTerminalKind::ArchCommit,
        "precise_trap" => InstructionTerminalKind::PreciseTrap,
        other => return Err(malformed_xs_v2(line, format!("invalid end_kind={other}"))),
    };
    let retired = required("retired")? == "1";
    let trap = required("trap")? == "1";
    if retired != (terminal_kind == InstructionTerminalKind::ArchCommit) || retired == trap {
        return Err(malformed_xs_v2(
            line,
            "retired/trap disagree with terminal kind",
        ));
    }
    let token = decimal("token")?;
    let term_seq = decimal("term_seq")?;
    let instret_seq = if retired {
        Some(decimal("instret_seq")?)
    } else {
        if required("instret_seq")? != "-" {
            return Err(malformed_xs_v2(line, "precise trap must use instret_seq=-"));
        }
        None
    };
    let commit_slot = u32::try_from(decimal("commit_slot")?)
        .map_err(|_| malformed_xs_v2(line, "commit_slot does not fit u32"))?;
    let pc = hexadecimal("pc")?;
    let instruction = u32::try_from(hexadecimal("insn")?)
        .map_err(|_| malformed_xs_v2(line, "insn does not fit u32"))?;
    let insn_len = decimal("insn_len")?;
    if !matches!(insn_len, 2 | 4) || (insn_len == 2 && instruction > 0xffff) {
        return Err(malformed_xs_v2(line, "invalid insn/insn_len pair"));
    }
    let start = decimal("start_cycle")?;
    let end = decimal("end_cycle")?;
    let span = decimal("span")?;
    if start == 0 || end < start || span != end - start + 1 {
        return Err(malformed_xs_v2(line, "invalid inclusive cycle interval"));
    }
    let cause = if retired {
        if required("cause")? != "none" {
            return Err(malformed_xs_v2(line, "normal commit must use cause=none"));
        }
        0
    } else {
        hexadecimal("cause")?
    };
    let _privilege = decimal("priv")?;
    Ok(Some(V2Terminal {
        hart_id,
        pc,
        instruction,
        cause,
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

fn validate_xs_v2_terminals(terminals: &[V2Terminal]) -> Result<(), XiangShanError> {
    let mut seen_tokens = HashMap::<u32, HashSet<u64>>::new();
    let mut next_term = HashMap::<u32, u64>::new();
    let mut next_instret = HashMap::<u32, u64>::new();
    let mut cycle_slots = HashMap::<(u32, u64), u32>::new();
    for terminal in terminals {
        let token = terminal.timing.token.expect("V2 constructor sets token");
        if !seen_tokens
            .entry(terminal.hart_id)
            .or_default()
            .insert(token)
        {
            return Err(malformed_xs_v2(
                &format!("hart={} token={token}", terminal.hart_id),
                "duplicate token",
            ));
        }
        let expected_term = next_term.entry(terminal.hart_id).or_default();
        if terminal.timing.term_seq != Some(*expected_term) {
            return Err(malformed_xs_v2(
                &format!("hart={} token={token}", terminal.hart_id),
                format!(
                    "term_seq is {:?}, expected {}",
                    terminal.timing.term_seq, *expected_term
                ),
            ));
        }
        *expected_term += 1;
        if terminal.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit) {
            let expected_instret = next_instret.entry(terminal.hart_id).or_default();
            if terminal.timing.instret_seq != Some(*expected_instret) {
                return Err(malformed_xs_v2(
                    &format!("hart={} token={token}", terminal.hart_id),
                    format!(
                        "instret_seq is {:?}, expected {}",
                        terminal.timing.instret_seq, *expected_instret
                    ),
                ));
            }
            *expected_instret += 1;
        } else if terminal.timing.instret_seq.is_some() {
            return Err(malformed_xs_v2(
                &format!("hart={} token={token}", terminal.hart_id),
                "precise trap consumed instret_seq",
            ));
        }
        let end = terminal
            .timing
            .clk_end
            .expect("V2 constructor sets end cycle");
        let expected_slot = cycle_slots.entry((terminal.hart_id, end)).or_default();
        if terminal.timing.commit_slot != Some(*expected_slot) {
            return Err(malformed_xs_v2(
                &format!("hart={} token={token}", terminal.hart_id),
                format!(
                    "commit_slot is {:?}, expected {} at end cycle {end}",
                    terminal.timing.commit_slot, *expected_slot
                ),
            ));
        }
        *expected_slot += 1;
    }
    Ok(())
}

fn parse_xs_commit_trace_reader<R: BufRead>(reader: R) -> Result<XiangShanTrace, XiangShanError> {
    static RE_COMMIT: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"^\[(?P<log_a>\d+)\](?:\[(?P<log_b>\d+)\])?\s+commit pc (?P<pc>[0-9a-fA-F]{16}) inst (?P<inst>[0-9a-fA-F]{8}) wen (?P<wen>\d+) dst (?:(?P<dstprefix>[xXfFvV]))?(?P<dst>\d{1,2}) data (?P<data>[0-9a-fA-F]{16}) idx (?P<rob>[0-9a-fA-F]{3})(?P<rest>.*)$",
        )
        .unwrap()
    });
    static RE_EXCEPTION: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"^\[(?P<log_a>\d+)\](?:\[(?P<log_b>\d+)\])?\s+exception pc (?P<pc>[0-9a-fA-F]{16}) inst (?P<inst>[0-9a-fA-F]{8}) cause (?P<cause>[0-9a-fA-F]{16})(?P<rest>.*)$",
        )
        .unwrap()
    });
    static RE_MEM_LINE: Lazy<Regex> = Lazy::new(|| {
        // log-only mode standalone mem line: "mem pc <pc> addr <addr> data <data> mask 0x.."
        Regex::new(r"^mem pc (?P<pc>[0-9a-fA-F]{16}) addr (?P<addr>[0-9a-fA-F]{16}) data (?P<data>[0-9a-fA-F]{16}) mask 0x(?P<mask>[0-9a-fA-F]{2})$").unwrap()
    });
    static RE_INLINE_MEM_IN_COMMIT: Lazy<Regex> = Lazy::new(|| {
        // Inline memory fragment on commit line: "... addr <addr> data <data> mask 0x.. <asm>"
        Regex::new(
            r"addr (?P<addr>[0-9a-fA-F]{16}) data (?P<data>[0-9a-fA-F]{16}) mask 0x(?P<mask>[0-9a-fA-F]{2})",
        )
        .unwrap()
    });
    static RE_RETIRE_TIMING: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"^.*?\bretired\s+hart\s+(?P<hart>\d+)\s+pc\s+(?P<pc>[0-9a-fA-F]+)\s+wen\s+(?P<wen>\d+)\s+ldest\s+(?P<ldest>\d+)\s+pdest\s+(?P<pdest>[0-9a-fA-F]+)\s+data\s+(?P<data>[0-9a-fA-F]+)\s+fflags:\s+\S+\s+vxsat:\s+\S+\s+clk_start\s+(?P<clk_start>\d+)\s+clk_end\s+(?P<clk_end>\d+)\s+clk_span\s+(?P<clk_span>\d+)$",
        )
        .unwrap()
    });
    static RE_STORE_COMMIT_TIMING: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"^.*?\bstore\s+commit\s+hart\s+(?P<hart>\d+)\s+pc\s+0x(?P<pc>[0-9a-fA-F]+)\s+robidx\s+\d+\s+addr\s+(?P<addr>[0-9a-fA-F]+)\s+data_lo\s+(?P<data_lo>[0-9a-fA-F]+)\s+data_hi\s+(?P<data_hi>[0-9a-fA-F]+)\s+mask\s+(?P<mask>[0-9a-fA-F]+)\s+wline\s+[0-9a-fA-F]+\s+vecsplit\s+[0-9a-fA-F]+\s+clk_start\s+(?P<clk_start>\d+)\s+clk_end\s+(?P<clk_end>\d+)\s+clk_span\s+(?P<clk_span>\d+)$",
        )
        .unwrap()
    });
    static RE_TRAP_TIMING: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"^.*?\btrap\s+hart\s+(?P<hart>\d+)\s+pc\s+(?P<pc>[0-9a-fA-F]+)\s+intr\s+(?P<intr>\d+)\s+excp\s+(?P<excp>\d+)\s+exceptionVec\s+(?P<exception_vec>[0-9a-fA-F]+)(?:\s+clk_start\s+(?P<clk_start>\d+)\s+clk_end\s+(?P<clk_end>\d+)\s+clk_span\s+(?P<clk_span>\d+))?.*$",
        )
        .unwrap()
    });

    let mut trace = XiangShanTrace::default();
    // Preserve the legacy first-recorded-field fold incrementally. Re-folding
    // every prior timing on each compact commit is quadratic for polling PCs.
    let mut aggregated_timings = HashMap::<TraceKey, InstructionTiming>::new();
    let mut harts_for_pc = HashMap::<u64, BTreeSet<u32>>::new();
    let mut pending_mem_lines = Vec::<PendingStandaloneMemLine>::new();
    let mut recognized_trace_line_count = 0usize;
    let mut saw_usage_header = false;
    let mut usage_error_line: Option<String> = None;
    let mut in_diagnostic_commit_instr_trace = false;
    let parse_u32_dec = |value: &str| -> Result<u32, XiangShanError> {
        value.parse().map_err(|source| {
            XiangShanError::ParseError(ParseError::IntParseError {
                value: value.to_string(),
                source,
            })
        })
    };
    let parse_u64_dec = |value: &str| -> Result<u64, XiangShanError> {
        value.parse().map_err(|source| {
            XiangShanError::ParseError(ParseError::IntParseError {
                value: value.to_string(),
                source,
            })
        })
    };
    let parse_u64_hex = |value: &str| -> Result<u64, XiangShanError> {
        u64::from_str_radix(value, 16).map_err(|source| {
            XiangShanError::ParseError(ParseError::HexParseError {
                value: value.to_string(),
                source,
            })
        })
    };
    let parse_timing = |caps: &regex::Captures<'_>| -> Result<InstructionTiming, XiangShanError> {
        let parse_component = |name: &str| -> Result<Option<u64>, XiangShanError> {
            caps.name(name)
                .map(|m| {
                    m.as_str().parse::<u64>().map_err(|source| {
                        XiangShanError::ParseError(ParseError::IntParseError {
                            value: m.as_str().to_string(),
                            source,
                        })
                    })
                })
                .transpose()
        };
        Ok(InstructionTiming::new(
            parse_component("clk_start")?,
            parse_component("clk_end")?,
            parse_component("clk_span")?,
        ))
    };
    let parse_compact_hart = |caps: &regex::Captures<'_>| -> Result<u32, XiangShanError> {
        if caps.name("log_b").is_some() {
            parse_u32_dec(caps.name("log_a").unwrap().as_str())
        } else {
            Ok(0)
        }
    };
    for line in reader.lines() {
        let line = line.map_err(XiangShanError::IoError)?;
        let raw_trimmed = line.trim();
        if raw_trimmed.is_empty() {
            continue;
        }
        let trimmed = extract_xs_log_payload(raw_trimmed).unwrap_or(raw_trimmed);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("==============") {
            in_diagnostic_commit_instr_trace = trimmed.contains("Commit Instr Trace");
            continue;
        }
        if in_diagnostic_commit_instr_trace {
            continue;
        }
        if trimmed.starts_with("Usage: ") {
            saw_usage_header = true;
            continue;
        }
        if trimmed.contains("unrecognized option") {
            usage_error_line = Some(trimmed.to_string());
            continue;
        }

        if let Some(terminal) = parse_xs_v2_terminal(trimmed)? {
            recognized_trace_line_count += 1;
            harts_for_pc
                .entry(terminal.pc)
                .or_default()
                .insert(terminal.hart_id);
            trace.v2_terminals.push(terminal);
            continue;
        }

        if let Some(cap) = RE_RETIRE_TIMING.captures(trimmed) {
            recognized_trace_line_count += 1;
            let hart = parse_u32_dec(cap.name("hart").unwrap().as_str())?;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            let timing = parse_timing(&cap)?;
            harts_for_pc.entry(pc).or_default().insert(hart);
            merge_instruction_timing(
                aggregated_timings
                    .entry(TraceKey::new(hart, pc))
                    .or_default(),
                &timing,
            );
            trace
                .instruction_timings
                .entry(TraceKey::new(hart, pc))
                .or_default()
                .push(InstructionTrace {
                    pc,
                    timing: timing.clone(),
                });
            let ldest = parse_u32_dec(cap.name("ldest").unwrap().as_str())?;
            if ldest != 0 {
                let merged =
                    merge_timing_into_existing_register_write(&mut trace, hart, pc, ldest, &timing);
                let wen = cap.name("wen").unwrap().as_str() == "1";
                if wen {
                    let pdest = parse_u64_hex(cap.name("pdest").unwrap().as_str())?;
                    let value = parse_u64_hex(cap.name("data").unwrap().as_str())?;
                    // The PC-indexed register map is a legacy summary and therefore
                    // collapses repeated executions of a loop instruction.  Preserve
                    // every architectural retirement as well: V2 output uses these
                    // exact timing-tagged hints to reconstruct one write per dynamic
                    // terminal instead of attaching a folded first/last value.
                    trace
                        .retired_write_hints
                        .entry(TraceKey::new(hart, pc))
                        .or_default()
                        .push(RetiredRegisterWriteHint {
                            pc,
                            logical_dest: ldest,
                            value,
                            physical_dest_zero: pdest == 0,
                            timing,
                            terminal_token: None,
                        });
                }
                if merged || !wen {
                    continue;
                }
            }
            continue;
        }

        if let Some(cap) = RE_STORE_COMMIT_TIMING.captures(trimmed) {
            recognized_trace_line_count += 1;
            let hart = parse_u32_dec(cap.name("hart").unwrap().as_str())?;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            let addr = parse_u64_hex(cap.name("addr").unwrap().as_str())?;
            let data_lo = cap.name("data_lo").unwrap().as_str();
            let data_hi = cap.name("data_hi").unwrap().as_str();
            let mask = cap.name("mask").unwrap().as_str();
            let timing = parse_timing(&cap)?;
            harts_for_pc.entry(pc).or_default().insert(hart);
            merge_instruction_timing(
                aggregated_timings
                    .entry(TraceKey::new(hart, pc))
                    .or_default(),
                &timing,
            );
            trace
                .instruction_timings
                .entry(TraceKey::new(hart, pc))
                .or_default()
                .push(InstructionTrace {
                    pc,
                    timing: timing.clone(),
                });
            let bytes = expand_store_bytes_wide(addr, data_lo, data_hi, mask)?;
            if !merge_timing_into_existing_memory_write(&mut trace, hart, pc, addr, &bytes, &timing)
            {
                upsert_memory_write(&mut trace, hart, pc, addr, bytes, timing)?;
            }
            continue;
        }

        if let Some(cap) = RE_TRAP_TIMING.captures(trimmed) {
            recognized_trace_line_count += 1;
            let hart = parse_u32_dec(cap.name("hart").unwrap().as_str())?;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            let timing = parse_timing(&cap)?;
            harts_for_pc.entry(pc).or_default().insert(hart);
            merge_instruction_timing(
                aggregated_timings
                    .entry(TraceKey::new(hart, pc))
                    .or_default(),
                &timing,
            );
            trace
                .instruction_timings
                .entry(TraceKey::new(hart, pc))
                .or_default()
                .push(InstructionTrace {
                    pc,
                    timing: timing.clone(),
                });
            if let Some(existing) = trace.exceptions.get_mut(&TraceKey::new(hart, pc)) {
                merge_instruction_timing(&mut existing.timing, &timing);
            }
            continue;
        }

        if let Some(cap) = RE_COMMIT.captures(trimmed) {
            recognized_trace_line_count += 1;
            let hart = parse_compact_hart(&cap)?;
            // In the V2 spelling `[hart][instret]`, the optional second
            // bracket is the architectural retirement sequence.  Legacy
            // `[seq]` records have no dynamic identity and remain only a
            // folded PC summary.
            let commit_seq = cap
                .name("log_b")
                .map(|value| parse_u64_dec(value.as_str()))
                .transpose()?;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            harts_for_pc.entry(pc).or_default().insert(hart);
            let wen = cap.name("wen").unwrap().as_str() == "1";
            let rest = cap
                .name("rest")
                .ok_or_else(|| {
                    XiangShanError::ParseError(ParseError::ValueParseError {
                        text: trimmed.to_string(),
                    })
                })?
                .as_str();
            if wen {
                let dst_str = cap.name("dst").unwrap().as_str();
                // Normalize register index to remove any leading zeros (e.g., x03 -> x3)
                let dst_num = parse_u32_dec(dst_str)?;
                let data = parse_u64_hex(cap.name("data").unwrap().as_str())?;

                let register = commit_destination_register(
                    dst_num,
                    cap.name("dstprefix").map(|m| m.as_str()),
                    rest,
                )?;
                let timing =
                    cached_aggregated_instruction_timing(&trace, &aggregated_timings, hart, pc);
                upsert_register_write(&mut trace, hart, pc, register.clone(), data, timing)?;
                trace.compact_register_writes.push(CompactRegisterWrite {
                    hart_id: hart,
                    commit_seq,
                    pc,
                    register,
                    value: data,
                });
            }

            // Parse inline memory write fragments on commit lines (newer XiangShan logs).
            // Older logs also emit standalone "mem pc ..." lines; we deduplicate here.
            if let Some(mem_cap) = RE_INLINE_MEM_IN_COMMIT.captures(rest) {
                let addr = parse_u64_hex(mem_cap.name("addr").unwrap().as_str())?;
                let data = parse_u64_hex(mem_cap.name("data").unwrap().as_str())?;
                let mask = u8::from_str_radix(mem_cap.name("mask").unwrap().as_str(), 16).map_err(
                    |source| {
                        XiangShanError::ParseError(ParseError::HexParseError {
                            value: mem_cap.name("mask").unwrap().as_str().to_string(),
                            source,
                        })
                    },
                )?;
                let bytes = expand_store_bytes(addr, data, mask);
                let timing =
                    cached_aggregated_instruction_timing(&trace, &aggregated_timings, hart, pc);
                upsert_memory_write(&mut trace, hart, pc, addr, bytes, timing)?;
            }

            continue;
        }

        if let Some(cap) = RE_EXCEPTION.captures(trimmed) {
            recognized_trace_line_count += 1;
            let hart = parse_compact_hart(&cap)?;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            let cause = parse_u64_hex(cap.name("cause").unwrap().as_str())?;
            harts_for_pc.entry(pc).or_default().insert(hart);
            let key = TraceKey::new(hart, pc);
            let timing =
                cached_aggregated_instruction_timing(&trace, &aggregated_timings, hart, pc);
            match trace.exceptions.get_mut(&key) {
                Some(existing) if existing.cause == cause => {
                    merge_instruction_timing(&mut existing.timing, &timing);
                }
                Some(existing) => {
                    return Err(XiangShanError::ConflictingTraceRecord {
                        kind: "exception",
                        hart,
                        pc,
                        detail: format!(
                            "exception cause appears more than once (0x{:016x}, 0x{cause:016x})",
                            existing.cause
                        ),
                    });
                }
                None => {
                    trace
                        .exceptions
                        .insert(key, ExceptionEvent { pc, cause, timing });
                }
            }
            continue;
        }

        if let Some(cap) = RE_MEM_LINE.captures(trimmed) {
            recognized_trace_line_count += 1;
            let pc = parse_u64_hex(cap.name("pc").unwrap().as_str())?;
            let addr = parse_u64_hex(cap.name("addr").unwrap().as_str())?;
            let data = parse_u64_hex(cap.name("data").unwrap().as_str())?;
            let mask =
                u8::from_str_radix(cap.name("mask").unwrap().as_str(), 16).map_err(|source| {
                    XiangShanError::ParseError(ParseError::HexParseError {
                        value: cap.name("mask").unwrap().as_str().to_string(),
                        source,
                    })
                })?;
            pending_mem_lines.push(PendingStandaloneMemLine {
                pc,
                addr,
                data,
                mask,
            });
            continue;
        }

        debug!("Unrecognized XiangShan commit trace line: {}", trimmed);
    }

    if recognized_trace_line_count == 0 && saw_usage_header {
        let detail = usage_error_line.unwrap_or_else(|| {
            "XiangShan emulator printed usage/help instead of commit trace".to_string()
        });
        return Err(XiangShanError::ParseError(ParseError::ValueParseError {
            text: detail,
        }));
    }

    for pending in pending_mem_lines {
        let harts = harts_for_pc.get(&pending.pc).ok_or_else(|| {
            XiangShanError::ParseError(ParseError::ValueParseError {
                text: format!(
                    "mem line for pc 0x{:016x} has no explicit hart context anywhere in the trace",
                    pending.pc
                ),
            })
        })?;
        if harts.len() != 1 {
            let observed = harts
                .iter()
                .map(|hart| hart.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(XiangShanError::ParseError(ParseError::ValueParseError {
                text: format!(
                    "mem line for pc 0x{:016x} is ambiguous across harts: observed explicit contexts {{{observed}}}",
                    pending.pc
                ),
            }));
        }
        let hart = *harts.iter().next().expect("checked len == 1");
        let bytes = expand_store_bytes(pending.addr, pending.data, pending.mask);
        let timing =
            cached_aggregated_instruction_timing(&trace, &aggregated_timings, hart, pending.pc);
        upsert_memory_write(&mut trace, hart, pending.pc, pending.addr, bytes, timing)?;
    }

    validate_xs_v2_terminals(&trace.v2_terminals)?;
    bind_retired_write_hints_to_v2_terminals(&mut trace);
    Ok(trace)
}

fn expand_store_bytes(addr: u64, data: u64, mask: u8) -> Vec<(u64, u8)> {
    let mut result = Vec::new();
    for i in 0..8 {
        if (mask & (1 << i)) != 0 {
            let byte = ((data >> (i * 8)) & 0xFF) as u8;
            result.push((addr + i as u64, byte));
        }
    }
    result
}

fn parse_hex_bytes_le(value: &str) -> Result<Vec<u8>, XiangShanError> {
    let normalized = if value.len().is_multiple_of(2) {
        value.to_string()
    } else {
        format!("0{value}")
    };

    let mut result = Vec::with_capacity(normalized.len() / 2);
    for idx in (0..normalized.len()).step_by(2).rev() {
        let byte = u8::from_str_radix(&normalized[idx..idx + 2], 16).map_err(|source| {
            XiangShanError::ParseError(ParseError::HexParseError {
                value: value.to_string(),
                source,
            })
        })?;
        result.push(byte);
    }
    Ok(result)
}

fn expand_store_bytes_wide(
    addr: u64,
    data_lo: &str,
    data_hi: &str,
    mask: &str,
) -> Result<Vec<(u64, u8)>, XiangShanError> {
    let mut result = Vec::new();
    let mut data_bytes = parse_hex_bytes_le(data_lo)?;
    data_bytes.extend(parse_hex_bytes_le(data_hi)?);
    let mask_bytes = parse_hex_bytes_le(mask)?;

    for lane in 0..(mask_bytes.len() * 8) {
        let mask_byte = mask_bytes[lane / 8];
        if (mask_byte & (1u8 << (lane % 8))) != 0 {
            let byte = data_bytes.get(lane).copied().ok_or_else(|| {
                XiangShanError::ParseError(ParseError::ValueParseError {
                    text: format!(
                        "wide store mask selects byte lane {lane}, but data has only {} byte(s): data_lo={data_lo} data_hi={data_hi} mask={mask}",
                        data_bytes.len()
                    ),
                })
            })?;
            result.push((addr + lane as u64, byte));
        }
    }
    Ok(result)
}

fn merge_instruction_timing(existing: &mut InstructionTiming, candidate: &InstructionTiming) {
    if !candidate.is_recorded() {
        return;
    }
    if !existing.is_recorded() {
        *existing = candidate.clone();
        return;
    }

    if existing.clk_start.is_none() {
        existing.clk_start = candidate.clk_start;
    }
    if existing.clk_end.is_none() {
        existing.clk_end = candidate.clk_end;
    }
    if existing.clk_span.is_none() {
        existing.clk_span = candidate.clk_span;
    }
    *existing = existing.clone().normalized();
}

fn cached_aggregated_instruction_timing(
    _trace: &XiangShanTrace,
    cache: &HashMap<TraceKey, InstructionTiming>,
    hart: u32,
    pc: u64,
) -> InstructionTiming {
    let key = TraceKey::new(hart, pc);
    let timing = cache.get(&key).cloned().unwrap_or_default();
    timing
}

fn merge_timing_into_existing_register_write(
    trace: &mut XiangShanTrace,
    hart: u32,
    pc: u64,
    logical_dest: u32,
    timing: &InstructionTiming,
) -> bool {
    let Some(entry) = trace.registers.get_mut(&TraceKey::new(hart, pc)) else {
        return false;
    };
    let Some(existing) = entry
        .iter_mut()
        .find(|write| register_number(&write.register) == Some(logical_dest))
    else {
        return false;
    };
    merge_instruction_timing(&mut existing.timing, timing);
    true
}

fn merge_timing_into_existing_memory_write(
    trace: &mut XiangShanTrace,
    hart: u32,
    pc: u64,
    addr: u64,
    bytes: &[(u64, u8)],
    timing: &InstructionTiming,
) -> bool {
    let Some(entry) = trace.memory.get_mut(&TraceKey::new(hart, pc)) else {
        return false;
    };
    let incoming_identity = memory_event_identity(timing);
    let same_payload = |write: &MemoryWrite| write.addr == addr && write.bytes.as_slice() == bytes;

    // A second timed row with the same start cycle is another copy of the
    // same dynamic event.  Return false so `upsert_memory_write` performs the
    // strict duplicate/conflict check instead of silently folding the copy.
    if entry.iter().any(|write| {
        same_payload(write)
            && matches!(
                (memory_event_identity(&write.timing), incoming_identity),
                (Some(existing), Some(incoming)) if existing == incoming
            )
    }) {
        return false;
    }

    // An inline/standalone payload may have been inserted before its timed
    // `store commit` companion.  It has no dynamic identity, so merge it only
    // when it is the sole payload for this address.  If several dynamic rows
    // already exist, associating an unkeyed payload would be ambiguous and is
    // deliberately left to the strict upsert path.
    if incoming_identity.is_some() {
        let unkeyed = entry
            .iter()
            .enumerate()
            .filter(|(_, write)| {
                same_payload(write) && memory_event_identity(&write.timing).is_none()
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let payload_count = entry.iter().filter(|write| same_payload(write)).count();
        if unkeyed.len() == 1 && payload_count == 1 {
            let existing = &mut entry[unkeyed[0]];
            merge_instruction_timing(&mut existing.timing, timing);
            return true;
        }
    }

    false
}

fn upsert_register_write(
    trace: &mut XiangShanTrace,
    hart: u32,
    pc: u64,
    register: String,
    value: u64,
    timing: InstructionTiming,
) -> Result<(), XiangShanError> {
    upsert_register_write_map(&mut trace.registers, hart, pc, register, value, timing)
}

fn upsert_register_write_map(
    register_writes: &mut HashMap<TraceKey, Vec<RegisterWrite>>,
    hart: u32,
    pc: u64,
    register: String,
    value: u64,
    timing: InstructionTiming,
) -> Result<(), XiangShanError> {
    let entry = register_writes.entry(TraceKey::new(hart, pc)).or_default();
    let parsed_register = parse_register_name(&register);
    if let Some(existing) = entry.iter_mut().find(|write| {
        write.register == register
            || match (parse_register_name(&write.register), parsed_register) {
                (Some(left), Some(right)) => left == right,
                _ => false,
            }
    }) {
        if existing.register != register {
            existing.register = register.clone();
        }
        existing.value = value;
        merge_instruction_timing(&mut existing.timing, &timing);
        return Ok(());
    }
    entry.push(RegisterWrite {
        pc,
        register,
        value,
        timing,
    });
    Ok(())
}

fn upsert_memory_write(
    trace: &mut XiangShanTrace,
    hart: u32,
    pc: u64,
    addr: u64,
    bytes: Vec<(u64, u8)>,
    timing: InstructionTiming,
) -> Result<(), XiangShanError> {
    if bytes.is_empty() {
        return Ok(());
    }

    let entry = trace.memory.entry(TraceKey::new(hart, pc)).or_default();
    if let Some(existing) = entry
        .iter()
        .find(|write| write.addr == addr && memory_event_matches(&write.timing, &timing))
    {
        let detail = format!(
            "memory write at addr 0x{addr:016x} appears more than once ({:?}, {:?})",
            existing.bytes, bytes
        );
        return Err(if existing.bytes == bytes {
            XiangShanError::DuplicateTraceRecord {
                kind: "memory",
                hart,
                pc,
                detail,
            }
        } else {
            XiangShanError::ConflictingTraceRecord {
                kind: "memory",
                hart,
                pc,
                detail,
            }
        });
    }

    entry.push(MemoryWrite {
        pc,
        addr,
        bytes,
        timing,
    });
    Ok(())
}

fn quote_os_str(arg: &OsStr) -> String {
    let value = arg.to_string_lossy();
    if value.is_empty() {
        "\"\"".to_string()
    } else if value.chars().all(|c| !c.is_whitespace() && c != '"') {
        value.to_string()
    } else {
        format!("\"{}\"", value.replace('"', "\\\""))
    }
}
