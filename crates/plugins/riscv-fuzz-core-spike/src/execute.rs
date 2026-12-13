use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use riscv_instruction::{
    AsmDecodeWithContext, RiscvInstruction,
    catalog_audit::checked_in_instruction_catalog,
    catalog_audit::{AssemblySyntax, ISABase as CatalogIsaBase, OperandKind, RegisterBank},
    csr_config_from_rv32_extensions, csr_config_from_rv64_extensions,
};
use serde::Serialize;
use thiserror::Error;

use super::march;
use super::{
    asm::{build_asm_with_lifecycle, build_asm_with_rnmi, linker_script_at_base},
    debug_controller::drive_dret_debug_mode,
    memory_layout::SpikeMemoryLayout,
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::{
    ConfigError, ElfError, ExecutionOutput, HartExecutionOutput, ISABase, ImplExecutionError,
    InstructionTiming, IsaExtensions, LogParseError, MemValue as TraitMemValue, ParseError,
    PerHartTypedSequences, PerfMetrics, PreparedExecution, PreparedHartSite,
    PreparedPhysicalInstruction, ProcessError, RegisterValue as TraitRegisterValue,
    configure_command_process_group, kill_child_process_group, typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    march::filter_extensions_for_gnu_assembler,
    tracer::{
        DynamicInstructionRecord, Tracer, build_raw_hart_execution_output,
        try_build_dynamic_hart_execution_output,
    },
};
use riscv_instruction_types::IsaDecodeContext;

/// Stop Spike before reaping it. A failed process-group signal must not be
/// followed by an unbounded `Child::wait()`: fall back to killing the direct
/// child, and only wait once termination was requested successfully. If group
/// termination fails, try to stop and reap the direct child but still report
/// the group failure so callers do not join readers that may be held open by a
/// surviving descendant.
fn terminate_and_reap_spike(child: &mut std::process::Child) -> io::Result<ExitStatus> {
    match kill_child_process_group(child) {
        Ok(()) => child.wait(),
        Err(group_error) => match child.kill() {
            Ok(()) => match child.wait() {
                Ok(_) => Err(io::Error::new(
                    group_error.kind(),
                    format!(
                        "failed to kill Spike process group ({group_error}); direct child was killed and reaped"
                    ),
                )),
                Err(wait_error) => Err(io::Error::new(
                    wait_error.kind(),
                    format!(
                        "failed to kill Spike process group ({group_error}) and failed to reap direct child ({wait_error})"
                    ),
                )),
            },
            Err(error) if error.kind() == io::ErrorKind::NotFound => match child.wait() {
                Ok(_) => Err(group_error),
                Err(wait_error) => Err(io::Error::new(
                    wait_error.kind(),
                    format!(
                        "failed to kill Spike process group ({group_error}); child was already gone but could not be reaped ({wait_error})"
                    ),
                )),
            },
            Err(child_error) => {
                return Err(io::Error::new(
                    child_error.kind(),
                    format!(
                        "failed to kill Spike process group ({group_error}) and direct child ({child_error})"
                    ),
                ));
            }
        },
    }
}

/// Convenience alias: explicit per-hart asm lines.
pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

pub(crate) const SPIKE_BINARY_ENV: &str = "CX_RISCV_CORES_SPIKE";
/// Optional per-invocation upper bound for Spike's instruction watchdog.
///
/// The default remains the size-scaled limit below.  A sweep can set this
/// explicitly to keep a malformed/randomly stuck harness from spending the
/// majority of its run replaying the terminal spin loop after a `tohost`
/// failure.  The value is intentionally opt-in so normal users retain the
/// historical size-scaled safety margin.
const SPIKE_INSTRUCTION_LIMIT_ENV: &str = "RISCV_FUZZ_SPIKE_INSTRUCTION_LIMIT";
const DEFAULT_SPIKE_TIMEOUT: Duration = Duration::from_secs(2);
const MIN_SPIKE_INSTRUCTION_LIMIT: u64 = 100_000;
const MAX_SPIKE_INSTRUCTION_LIMIT: u64 = 10_000_000;
const SPIKE_INSTRUCTION_LIMIT_SCALE: u64 = 2_048;
const DRET_DEBUG_STARTUP_INSTRUCTION_BUDGET: u64 = 20_000_000;
const DRET_DEBUG_BREAKPOINT_INSTRUCTION_BUDGET: u64 = 32_000_000;
const DRET_DEBUG_CONTROLLER_MIN_TIMEOUT: Duration = Duration::from_secs(60);
/// Bound the stderr reader ahead of the streaming parser so Spike cannot
/// finish a long trace before an early callback stop is observed.
const STREAMING_LOG_QUEUE_CAPACITY: usize = 64;
/// Preserve the streams already captured when the diff callback asks Spike to
/// stop.  The normal completion path writes these files after waiting for the
/// process; the early-return path must persist them explicitly for artifact
/// audits of the first divergence.
fn persist_streaming_early_stop_artifacts(
    run_dir: &Path,
    stdout: &[u8],
    stderr_lines: &[String],
) -> io::Result<()> {
    fs::write(run_dir.join("spike_stdout.log"), stdout)?;
    fs::write(run_dir.join("spike_stderr.log"), stderr_lines.join("\n"))?;
    let marker = format!(
        "{{\n  \"streaming_terminated_early\": true,\n  \"reason\": \"diff_callback_false\",\n  \"stdout_bytes\": {},\n  \"stderr_lines\": {}\n}}\n",
        stdout.len(),
        stderr_lines.len(),
    );
    fs::write(run_dir.join("streaming_terminated_early.json"), marker)
}

#[derive(Debug, Error)]
pub enum SpikeError {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("Spike binary not found: {path}")]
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

    #[error("Spike Debug Module controller failed: {0}")]
    DebugController(String),

    #[error("Spike harness reported failure through tohost value 0x{value:x}")]
    HarnessExitFailure { value: u64 },

    #[error(
        "Spike stopped without the harness writing success value 1 to tohost; the instruction limit may have been exhausted before normal exit"
    )]
    NormalExitNotObserved,
}

impl From<SpikeError> for ImplExecutionError {
    fn from(value: SpikeError) -> Self {
        match value {
            SpikeError::ProcessError(err) => err.into(),
            SpikeError::LogParseError(err) => err.into(),
            SpikeError::ParseError(err) => err.into(),
            SpikeError::ElfError(err) => err.into(),
            SpikeError::IoError(err) => err.into(),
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

pub(crate) fn spike_priv_mode_for_extensions(extensions: &IsaExtensions) -> &'static str {
    let csr_config = match extensions {
        IsaExtensions::Rv32(values) => csr_config_from_rv32_extensions(values),
        IsaExtensions::Rv64(values) => csr_config_from_rv64_extensions(values),
    };

    if csr_config.supervisor_csr_operands_enabled
        || csr_config.hypervisor_csr_operands_enabled
        || csr_config.virtual_supervisor_csr_operands_enabled
        || csr_config.debug_csr_operands_enabled
    {
        "msu"
    } else if matches!(
        extensions,
        IsaExtensions::Rv32(values)
            if values.contains(&riscv_instruction::RV32Extensions::U)
    ) || matches!(
        extensions,
        IsaExtensions::Rv64(values)
            if values.contains(&riscv_instruction::RV64Extensions::U)
    ) {
        // Spike's `--priv=m` removes the user-defined CSR surface even when
        // the program itself never leaves M-mode. In particular, mcounteren
        // and menvcfg are defined by U/Sm and become illegal under
        // `--priv=m`. Keep U enabled whenever the shared ISA advertises it;
        // generated code still starts in M-mode, so this does not broaden the
        // execution path, only the architectural CSR surface.
        "mu"
    } else {
        "m"
    }
}

fn resolve_wrapper_elf_path(elf_path: &Path, run_dir: &Path) -> Result<PathBuf, SpikeError> {
    if elf_path.is_absolute() {
        if elf_path.is_file() {
            return Ok(elf_path.to_path_buf());
        }
        return Err(SpikeError::BuildElfError(format!(
            "built ELF path does not exist: {}",
            elf_path.display()
        )));
    }

    if elf_path.exists() {
        return fs::canonicalize(elf_path).map_err(|err| {
            SpikeError::BuildElfError(format!(
                "failed to canonicalize built ELF {}: {err}",
                elf_path.display()
            ))
        });
    }

    let Some(file_name) = elf_path.file_name() else {
        return Err(SpikeError::BuildElfError(format!(
            "built ELF path has no file name: {}",
            elf_path.display()
        )));
    };

    let candidate = run_dir.join(file_name);
    if !candidate.is_file() {
        return Err(SpikeError::BuildElfError(format!(
            "built ELF path does not exist: {}; run-dir candidate also missing: {}",
            elf_path.display(),
            candidate.display()
        )));
    }

    fs::canonicalize(&candidate).map_err(|err| {
        SpikeError::BuildElfError(format!(
            "failed to canonicalize run-dir ELF candidate {}: {err}",
            candidate.display()
        ))
    })
}

fn spike_args_specify_instruction_limit(args: &[String]) -> bool {
    args.iter()
        .any(|arg| arg == "--instructions" || arg.starts_with("--instructions="))
}

fn recommended_spike_instruction_limit(total_lines: usize) -> u64 {
    (total_lines.max(1) as u64)
        .saturating_mul(SPIKE_INSTRUCTION_LIMIT_SCALE)
        .clamp(MIN_SPIKE_INSTRUCTION_LIMIT, MAX_SPIKE_INSTRUCTION_LIMIT)
}

fn spike_instruction_limit(total_lines: usize, debug_sites: Option<&GeneratedDebugSites>) -> u64 {
    if let Some(limit) = env::var(SPIKE_INSTRUCTION_LIMIT_ENV)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        // An explicitly configured cap is also useful for bounded smoke
        // runners whose programs are much smaller than the production
        // default. Keep the default floor in `recommended_*`, but do not
        // silently discard a positive caller-provided limit below it.
        .filter(|limit| *limit > 0)
    {
        return limit.min(MAX_SPIKE_INSTRUCTION_LIMIT);
    }

    match debug_sites {
        Some(sites) => recommended_dret_instruction_limit(total_lines, sites),
        None => recommended_spike_instruction_limit(total_lines),
    }
}

fn recommended_dret_instruction_limit(
    total_lines: usize,
    debug_sites: &GeneratedDebugSites,
) -> u64 {
    recommended_spike_instruction_limit(total_lines)
        .saturating_add(DRET_DEBUG_STARTUP_INSTRUCTION_BUDGET)
        .saturating_add(
            (debug_sites.breakpoint_widths.len() as u64)
                .saturating_mul(DRET_DEBUG_BREAKPOINT_INSTRUCTION_BUDGET),
        )
}

#[derive(Debug, Clone, Default)]
struct GeneratedDebugSites {
    dret_entries: BTreeMap<u64, u64>,
    breakpoint_widths: BTreeMap<u64, u64>,
}

fn generated_debug_sites(disassembly_file: &Path) -> Result<GeneratedDebugSites, SpikeError> {
    let disassembly = fs::read_to_string(disassembly_file)?;
    let mut opcodes = BTreeMap::new();
    for line in disassembly.lines() {
        let Some((address, body)) = line.split_once(':') else {
            continue;
        };
        let mut fields = body.split_whitespace();
        let Some(opcode) = fields.next() else {
            continue;
        };
        let Ok(opcode) = u32::from_str_radix(opcode, 16) else {
            continue;
        };
        let pc = u64::from_str_radix(address.trim(), 16).map_err(|error| {
            SpikeError::BuildElfError(format!(
                "invalid instruction address `{}` in {}: {error}",
                address.trim(),
                disassembly_file.display()
            ))
        })?;
        opcodes.insert(pc, opcode);
    }

    let breakpoint_widths = opcodes
        .iter()
        .filter_map(|(&pc, &opcode)| match opcode {
            0x0010_0073 => Some((pc, 4)),
            0x0000_9002 => Some((pc, 2)),
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let mut dret_entries = BTreeMap::new();
    for (&dret_pc, &opcode) in &opcodes {
        if opcode != 0x7b20_0073 {
            continue;
        }
        let entry_pc = dret_pc.checked_sub(4).ok_or_else(|| {
            SpikeError::BuildElfError(format!(
                "DRET at 0x{dret_pc:x} in {} has no preceding capsule EBREAK",
                disassembly_file.display()
            ))
        })?;
        if opcodes.get(&entry_pc) != Some(&0x0010_0073) {
            return Err(SpikeError::BuildElfError(format!(
                "DRET at 0x{dret_pc:x} in {} is not immediately preceded by the required 32-bit EBREAK Debug Mode entry",
                disassembly_file.display()
            )));
        }
        dret_entries.insert(entry_pc, dret_pc);
    }
    Ok(GeneratedDebugSites {
        dret_entries,
        breakpoint_widths,
    })
}

fn symbol_address_from_disassembly(disassembly: &str, symbol: &str) -> Option<u64> {
    let marker = format!("<{symbol}>");
    disassembly.lines().find_map(|line| {
        let (prefix, _) = line.split_once(&marker)?;
        let address = prefix.split_whitespace().next_back()?.trim_end_matches(':');
        u64::from_str_radix(address, 16).ok()
    })
}

fn disassembly_symbol_address(disassembly_file: &Path, symbol: &str) -> Result<u64, SpikeError> {
    let disassembly = fs::read_to_string(disassembly_file)?;
    symbol_address_from_disassembly(&disassembly, symbol).ok_or_else(|| {
        SpikeError::BuildElfError(format!(
            "missing symbol `{symbol}` in {}",
            disassembly_file.display()
        ))
    })
}

fn validate_tohost_exit_values(values: impl IntoIterator<Item = u64>) -> Result<(), SpikeError> {
    let values = values.into_iter().collect::<Vec<_>>();
    if values.len() == 1 && values[0] == 1 {
        return Ok(());
    }
    if let Some(value) = values.into_iter().find(|value| *value != 1) {
        return Err(SpikeError::HarnessExitFailure { value });
    }
    Err(SpikeError::NormalExitNotObserved)
}

/// Detect the harness terminal store while Spike is still producing its
/// commit log. The non-streaming executor keeps the complete trace for later
/// parsing, but should not keep replaying the harness's deliberate exit spin
/// after the first non-zero `tohost` write.
fn spike_log_line_has_nonzero_tohost_write(line: &[u8], tohost_address: u64) -> bool {
    let Ok(line) = std::str::from_utf8(line) else {
        return false;
    };
    line.split("mem ").skip(1).any(|memory| {
        let mut fields = memory.split_ascii_whitespace();
        let Some(address) = fields
            .next()
            .and_then(|value| value.strip_prefix("0x"))
            .and_then(|value| u64::from_str_radix(value, 16).ok())
        else {
            return false;
        };
        if address != tohost_address {
            return false;
        }
        fields
            .next()
            .and_then(|value| value.strip_prefix("0x"))
            .and_then(|value| u64::from_str_radix(value, 16).ok())
            .is_some_and(|value| value != 0)
    })
}

fn spike_log_has_nonzero_tohost_write(log: &[u8], tohost_address: u64) -> bool {
    log.split(|byte| *byte == b'\n')
        .any(|line| spike_log_line_has_nonzero_tohost_write(line, tohost_address))
}

fn validate_trace_normal_exit(
    trace: &SpikeTrace,
    disassembly_file: &Path,
) -> Result<(), SpikeError> {
    let tohost = disassembly_symbol_address(disassembly_file, "tohost")?;
    validate_tohost_exit_values(
        trace
            .memory_writes
            .values()
            .flatten()
            .filter(|write| write.address == tohost)
            .map(|write| write.value),
    )
}

fn reserve_remote_bitbang_port() -> Result<u16, SpikeError> {
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))?;
    Ok(listener.local_addr()?.port())
}

fn debug_controller_arg_conflict(args: &[String]) -> Option<&str> {
    args.iter().find_map(|arg| {
        ["--halted", "--rbb-port", "--dm-progsize", "--instructions"]
            .into_iter()
            .find(|owned| arg == *owned || arg.starts_with(&format!("{owned}=")))
    })
}

fn prepare_dret_debug_port(
    config: &ExecutorConfig,
    dret_sites: &BTreeMap<u64, u64>,
) -> Result<Option<u16>, SpikeError> {
    if dret_sites.is_empty() {
        return Ok(None);
    }
    if !config.external_debug_enabled() {
        return Err(SpikeError::DebugController(
            "the program contains DRET but the exact extension set does not contain Sdext"
                .to_string(),
        ));
    }
    if let Some(argument) = debug_controller_arg_conflict(&config.spike_args) {
        return Err(SpikeError::DebugController(format!(
            "provider-owned DRET orchestration conflicts with caller Spike argument `{argument}`"
        )));
    }
    reserve_remote_bitbang_port().map(Some)
}

fn finish_dret_debug_controller(
    handle: &mut Option<thread::JoinHandle<Result<(), String>>>,
) -> Result<(), String> {
    match handle.take() {
        Some(handle) => handle
            .join()
            .map_err(|_| "Spike Debug Module controller panicked".to_string())?,
        None => Ok(()),
    }
}

/// Spike 日志中的寄存器变化记录
#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub hart: u32,
    pub index: u16,
    pub pc: u64,
    pub register: String,
    pub value: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_bits: Option<riscv_fuzz_plugin_api::RegisterBits>,
}

/// Spike 日志中的内存变化记录
#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub hart: u32,
    pub pc: u64,
    pub address: u64,
    pub value: u64,
    pub width: usize,
}

/// Spike 日志中的异常记录
#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub hart: u32,
    pub cause: String,
    pub pc: u64,
    pub mcause: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tval: Option<u64>,
}

/// Spike trap names (from riscv-isa-sim `riscv/trap.h`) mapped to their
/// architectural mcause codes (from `riscv/encoding.h`). Spike's exception log
/// lines carry only the trap name; the surrounding commit log usually does not
/// expose the subsequent mcause write, so the code must be resolved from the
/// name. Trap names are unambiguous for synchronous exceptions, and keeping the
/// mapping here means the diff runner compares real mcause codes instead of
/// falling back to `unknown` (`-1`) for every non-illegal trap.
fn spike_trap_name_to_code(name: &str) -> Option<u64> {
    Some(match name {
        "trap_instruction_address_misaligned" => 0x0,
        "trap_instruction_access_fault" => 0x1,
        "trap_illegal_instruction" => 0x2,
        "trap_breakpoint" => 0x3,
        "trap_load_address_misaligned" => 0x4,
        "trap_load_access_fault" => 0x5,
        "trap_store_address_misaligned" => 0x6,
        "trap_store_access_fault" => 0x7,
        "trap_user_ecall" => 0x8,
        "trap_supervisor_ecall" => 0x9,
        "trap_virtual_supervisor_ecall" => 0xa,
        "trap_machine_ecall" => 0xb,
        "trap_instruction_page_fault" => 0xc,
        "trap_load_page_fault" => 0xd,
        "trap_store_page_fault" => 0xf,
        "trap_double_trap" => 0x10,
        "trap_software_check" => 0x12,
        "trap_instruction_guest_page_fault" => 0x14,
        "trap_load_guest_page_fault" => 0x15,
        "trap_virtual_instruction" => 0x16,
        "trap_store_guest_page_fault" => 0x17,
        _ => return None,
    })
}

fn normalized_exception_cause(event: &ExceptionEvent) -> riscv_fuzz_plugin_api::ExceptionCause {
    // Spike names this architectural synchronous exception unambiguously even
    // when the surrounding commit log does not expose the subsequent mcause
    // write. Preserve the raw spelling, but still provide the architectural
    // code so the diff runner's exception comparison works for every trap
    // spike can raise, not just illegal instruction.
    let mut cause = event
        .mcause
        .or_else(|| spike_trap_name_to_code(&event.cause))
        .map(|code| riscv_fuzz_plugin_api::ExceptionCause::from_code(code, event.cause.clone()))
        .unwrap_or_else(|| riscv_fuzz_plugin_api::ExceptionCause::unknown(event.cause.clone()));
    cause.tval = event.tval;
    cause
}

/// Spike 日志解析结果
#[derive(Debug, Clone, Serialize, Default)]
pub struct SpikeTrace {
    pub register_writes: HashMap<u64, Vec<RegisterWrite>>,
    pub memory_writes: HashMap<u64, Vec<MemoryWrite>>,
    pub exceptions: HashMap<u32, HashMap<u64, ExceptionEvent>>,
}

#[derive(Debug, Clone, Serialize)]
struct SpikeDynamicEvent {
    hart: u32,
    pc: u64,
    machine_encoding: Option<riscv_fuzz_plugin_api::InstructionEncoding>,
    register_writes: Vec<RegisterWrite>,
    memory_writes: Vec<MemoryWrite>,
    exceptions: Vec<ExceptionEvent>,
}

/// Internal parse result. `SpikeTrace` is re-exported by this crate, so keep
/// its public layout and serialization stable while the executor also retains
/// the ordered dynamic stream needed to build `ExecutionOutput` correctly.
#[derive(Debug, Clone, Default)]
struct ParsedSpikeTrace {
    summary: SpikeTrace,
    dynamic_events: Vec<SpikeDynamicEvent>,
}

impl std::ops::Deref for ParsedSpikeTrace {
    type Target = SpikeTrace;

    fn deref(&self) -> &Self::Target {
        &self.summary
    }
}

impl std::ops::DerefMut for ParsedSpikeTrace {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.summary
    }
}

trait SpikeTraceSource {
    fn summary(&self) -> &SpikeTrace;
    fn dynamic_events(&self) -> &[SpikeDynamicEvent];
}

impl SpikeTraceSource for SpikeTrace {
    fn summary(&self) -> &SpikeTrace {
        self
    }

    fn dynamic_events(&self) -> &[SpikeDynamicEvent] {
        &[]
    }
}

impl SpikeTraceSource for ParsedSpikeTrace {
    fn summary(&self) -> &SpikeTrace {
        &self.summary
    }

    fn dynamic_events(&self) -> &[SpikeDynamicEvent] {
        &self.dynamic_events
    }
}

#[derive(Debug, Clone)]
struct StreamSourceIdentity {
    trace_inst_id: Option<riscv_fuzz_plugin_api::TraceInstId>,
    instruction: RiscvInstruction,
}

fn resolve_stream_trace_inst_identity(
    tracers: &HashMap<u32, Tracer>,
    hart_id: u32,
    pc: u64,
    strict_typed_mapping: bool,
) -> Result<Option<StreamSourceIdentity>, String> {
    let Some(tracer) = tracers.get(&hart_id) else {
        return if strict_typed_mapping {
            Err(format!(
                "Spike typed trace mapping missing tracer for hart={hart_id} pc=0x{pc:x}"
            ))
        } else {
            Ok(None)
        };
    };

    // Tracer maintains a hash index for exactly this hot path.  Streaming
    // Spike emits one row for every dynamic retirement (including long
    // bounded polling loops); scanning the static instruction vector here
    // made that path O(dynamic_rows * static_program_size) and could hold the
    // simulator behind the bounded event queue for minutes.
    let Some(traced) = tracer.instruction_for_pc(&pc) else {
        return Ok(None);
    };

    if strict_typed_mapping {
        let Some(local_index) = traced.trace_inst_local_index else {
            return if traced.source_instruction.is_none() {
                Ok(traced
                    .parsed_disassembly
                    .clone()
                    .map(|instruction| StreamSourceIdentity {
                        trace_inst_id: None,
                        instruction,
                    }))
            } else {
                Err(format!(
                    "Spike typed trace mapping missing trace instruction local index for hart={hart_id} pc=0x{pc:x}"
                ))
            };
        };
        let instruction = traced
            .source_instruction
            .clone()
            .or_else(|| traced.parsed_disassembly.clone())
            .ok_or_else(|| {
                format!(
                    "Spike typed trace mapping missing decoded instruction for hart={hart_id} pc=0x{pc:x}"
                )
            })?;

        return Ok(Some(StreamSourceIdentity {
            trace_inst_id: Some(riscv_fuzz_plugin_api::TraceInstId::new(
                hart_id,
                local_index,
            )),
            instruction,
        }));
    }

    let Some(local_index) = traced.trace_inst_local_index else {
        return Ok(traced
            .parsed_disassembly
            .clone()
            .or_else(|| traced.source_instruction.clone())
            .map(|instruction| StreamSourceIdentity {
                trace_inst_id: None,
                instruction,
            }));
    };
    let Some(instruction) = traced
        .source_instruction
        .clone()
        .or_else(|| traced.parsed_disassembly.clone())
    else {
        return Ok(None);
    };
    Ok(Some(StreamSourceIdentity {
        trace_inst_id: Some(riscv_fuzz_plugin_api::TraceInstId::new(
            hart_id,
            local_index,
        )),
        instruction,
    }))
}

struct StreamedPcRow<'a> {
    pc: u64,
    machine_encoding: Option<riscv_fuzz_plugin_api::InstructionEncoding>,
    hart_id: u32,
    reg_writes: &'a [TraitRegisterValue],
    mem_writes: &'a [(u64, MemoryWrite)],
    exceptions: &'a [ExceptionEvent],
    tracers: &'a HashMap<u32, Tracer>,
    strict_typed_mapping: bool,
    /// Spike's commit log has no architectural cycle/token identity.  Keep a
    /// provider-local monotonic start marker for traceable rows so repeated
    /// executions of one static PC (most importantly LR/SC retries) cannot be
    /// merged by the streaming collector's legacy `(hart, pc, clk_start)` key.
    legacy_sequence: Option<&'a mut u64>,
}

fn emit_streamed_pc_row(
    row: StreamedPcRow<'_>,
    emit_fn: &mut dyn FnMut(riscv_fuzz_plugin_api::streaming::InstructionEvent) -> bool,
) -> Result<bool, String> {
    let identity = resolve_stream_trace_inst_identity(
        row.tracers,
        row.hart_id,
        row.pc,
        row.strict_typed_mapping,
    )?;
    let identity = match identity {
        Some(identity) => identity,
        None if row.strict_typed_mapping => {
            let bytes = match row
                .machine_encoding
                .filter(|encoding| encoding.is_well_formed())
            {
                Some(encoding) => encoding
                    .bytes()
                    .ok_or("incomplete dynamic instruction encoding")?,
                None if !row.exceptions.is_empty() => Vec::new(),
                None => {
                    return Err(format!(
                        "Spike unmapped dynamic row lacks witnessed instruction bytes: hart={} pc=0x{:x}",
                        row.hart_id, row.pc
                    ));
                }
            };
            // An empty marker retains a genuine trap with unavailable fetch
            // bytes; it grants neither source identity nor code-version proof.
            StreamSourceIdentity {
                trace_inst_id: None,
                instruction: RiscvInstruction::Pseudo(
                    riscv_instruction_types::PseudoInstruction::LiteralBytes { bytes },
                ),
            }
        }
        None => {
            let bytes = match row
                .machine_encoding
                .filter(|encoding| encoding.is_well_formed())
            {
                Some(encoding) => encoding
                    .bytes()
                    .ok_or("incomplete dynamic instruction encoding")?,
                None if !row.exceptions.is_empty() => Vec::new(),
                None => {
                    return Err(format!(
                        "Spike unmapped dynamic row lacks witnessed instruction bytes: hart={} pc=0x{:x}",
                        row.hart_id, row.pc
                    ));
                }
            };
            StreamSourceIdentity {
                trace_inst_id: None,
                instruction: RiscvInstruction::Pseudo(
                    riscv_instruction_types::PseudoInstruction::LiteralBytes { bytes },
                ),
            }
        }
    };

    let mut mem_vals: Vec<riscv_fuzz_plugin_api::MemValue> = Vec::new();
    for (_pc, mw) in row
        .mem_writes
        .iter()
        .filter(|(_, mw)| mw.hart == row.hart_id)
    {
        for (addr, byte) in store_bytes_from_write(mw) {
            mem_vals.push(riscv_fuzz_plugin_api::MemValue { addr, value: byte });
        }
    }
    mem_vals.sort_by_key(|m| m.addr);

    let exception_causes: Vec<riscv_fuzz_plugin_api::ExceptionCause> = row
        .exceptions
        .iter()
        .filter(|e| e.hart == row.hart_id && !e.cause.contains("interrupt"))
        .map(normalized_exception_cause)
        .collect();

    let mut sorted_regs = row.reg_writes.to_vec();
    sorted_regs.sort_by(|a, b| compare_register_names(&a.name, &b.name));

    let timing = if let Some(sequence) = row.legacy_sequence {
        *sequence = sequence
            .checked_add(1)
            .ok_or_else(|| "Spike streaming legacy instruction sequence overflowed".to_string())?;
        // This is deliberately a legacy provider-specific start marker, not a
        // CX Trace V2 cycle.  It only supplies a stable identity for repeated
        // commit-log rows; Spike does not expose allocation/commit cycles.
        riscv_fuzz_plugin_api::InstructionTiming::new(Some(*sequence), Some(*sequence), Some(1))
    } else {
        riscv_fuzz_plugin_api::InstructionTiming::default()
    };

    let asm_inst = riscv_fuzz_plugin_api::AsmInstructionExecution {
        pc: row.pc,
        machine_encoding: row.machine_encoding,
        instruction: identity.instruction,
        source_annotation: None,
        trace_inst_id: identity.trace_inst_id,
        exceptions: exception_causes,
        register_writes: sorted_regs,
        memory_writes: mem_vals,
        memory_reads: None,
        timing,
    };

    Ok(emit_fn(
        riscv_fuzz_plugin_api::streaming::InstructionEvent::Instruction {
            hart_id: row.hart_id,
            instruction: asm_inst,
        },
    ))
}

fn emit_streamed_dynamic_event(
    event: &SpikeDynamicEvent,
    tracers: &HashMap<u32, Tracer>,
    strict_typed_mapping: bool,
    legacy_sequences: &mut HashMap<u32, u64>,
    emit_fn: &mut dyn FnMut(riscv_fuzz_plugin_api::streaming::InstructionEvent) -> bool,
) -> Result<bool, String> {
    let record = dynamic_instruction_record(event);
    let memory_writes = event
        .memory_writes
        .iter()
        .cloned()
        .map(|write| (event.pc, write))
        .collect::<Vec<_>>();
    emit_streamed_pc_row(
        StreamedPcRow {
            pc: event.pc,
            machine_encoding: event.machine_encoding,
            hart_id: event.hart,
            reg_writes: &record.register_writes,
            mem_writes: &memory_writes,
            exceptions: &event.exceptions,
            tracers,
            strict_typed_mapping,
            legacy_sequence: Some(legacy_sequences.entry(event.hart).or_default()),
        },
        emit_fn,
    )
}

/// 基本配置，描述 Spike 运行所需的环境。
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub spike_args: Vec<String>,
    /// Inclusive physical address range used by this testcase. Spike normally
    /// maps only its default high RAM; a supported provider-specific window
    /// is added to that map for this execution.
    pub testcase_ram_range: Option<(u64, u64)>,
    pub timeout: Option<Duration>,
    extension_override: Option<IsaExtensions>,
    runtime_enable_zicclsm: bool,
}

impl ExecutorConfig {
    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            spike_args: Vec::new(),
            testcase_ram_range: None,
            timeout: Some(DEFAULT_SPIKE_TIMEOUT),
            extension_override: None,
            runtime_enable_zicclsm: false,
        }
    }

    pub fn set_extension_override(&mut self, extensions: IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    pub fn enable_runtime_zicclsm(&mut self) {
        self.runtime_enable_zicclsm = true;
    }

    pub fn set_testcase_ram_range(&mut self, range: Option<(u64, u64)>) {
        self.testcase_ram_range = range;
    }

    fn memory_layout(&self) -> Result<SpikeMemoryLayout, SpikeError> {
        SpikeMemoryLayout::plan(self.testcase_ram_range, &self.spike_args).map_err(|reason| {
            SpikeError::BuildElfError(format!("invalid Spike physical memory layout: {reason}"))
        })
    }

    /// Keep physical testcase RAM identical to the DUT and reserve a disjoint
    /// image window for the Spike harness before assembly.
    fn linker_script(&self) -> Result<String, SpikeError> {
        Ok(linker_script_at_base(self.memory_layout()?.image_start))
    }

    pub(crate) fn testcase_memory_map_arg(&self) -> Result<Option<String>, SpikeError> {
        Ok(self.memory_layout()?.memory_map_argument())
    }

    fn resolved_extensions(&self) -> IsaExtensions {
        if let Some(ref override_map) = self.extension_override {
            override_map.clone()
        } else {
            isa_profiles().for_isa(self.isa_base).extensions.clone()
        }
    }

    fn validate_owned_vector_geometry(&self) -> Result<(), SpikeError> {
        if self.resolved_extensions().has_enabled_vector()
            && self
                .spike_args
                .iter()
                .any(|argument| argument == "--varch" || argument.starts_with("--varch="))
        {
            return Err(SpikeError::BuildElfError(
                "Spike --varch is owned by the provider's complete VLEN=128/ELEN=64 collection contract".into(),
            ));
        }
        Ok(())
    }

    fn harness_extensions(&self) -> IsaExtensions {
        // The plugin metadata intentionally describes the full capability
        // profile, including recently ratified privileged/address-space
        // extensions that this checkout's GNU assembler cannot spell in a
        // `-march` string (for example Smdbltrp and Zalasr).  Keep that full
        // profile for runtime feature checks (`resolved_extensions`), but
        // narrow the ELF harness boundary to assembler-safe extensions.  A
        // metadata-only extension must not make an unrelated strategy cell
        // fail before Spike is launched.
        let mut extensions = filter_extensions_for_gnu_assembler(self.resolved_extensions());
        match &mut extensions {
            IsaExtensions::Rv32(values) => {
                if !values.contains(&riscv_instruction::RV32Extensions::Zicsr) {
                    values.push(riscv_instruction::RV32Extensions::Zicsr);
                }
            }
            IsaExtensions::Rv64(values) => {
                if !values.contains(&riscv_instruction::RV64Extensions::Zicsr) {
                    values.push(riscv_instruction::RV64Extensions::Zicsr);
                }
            }
        }
        extensions
    }

    /// ISA string supplied to Spike. Unlike the GNU assembler march, this
    /// retains instruction extensions that GNU cannot spell, such as Zalasr.
    /// Zicsr is added because the provider's boot and termination harness uses
    /// CSR instructions even when the generated testcase profile omits it.
    fn runtime_extensions(&self) -> IsaExtensions {
        let mut extensions = self.resolved_extensions();
        match &mut extensions {
            IsaExtensions::Rv32(values) => {
                if !values.contains(&riscv_instruction::RV32Extensions::Zicsr) {
                    values.push(riscv_instruction::RV32Extensions::Zicsr);
                }
            }
            IsaExtensions::Rv64(values) => {
                if !values.contains(&riscv_instruction::RV64Extensions::Zicsr) {
                    values.push(riscv_instruction::RV64Extensions::Zicsr);
                }
            }
        }
        extensions
    }

    fn rnmi_enabled(&self) -> bool {
        match self.resolved_extensions() {
            IsaExtensions::Rv32(values) => {
                values.contains(&riscv_instruction::RV32Extensions::Smrnmi)
            }
            IsaExtensions::Rv64(values) => {
                values.contains(&riscv_instruction::RV64Extensions::Smrnmi)
            }
        }
    }

    fn external_debug_enabled(&self) -> bool {
        match self.resolved_extensions() {
            IsaExtensions::Rv32(values) => {
                values.contains(&riscv_instruction::RV32Extensions::Sdext)
            }
            IsaExtensions::Rv64(values) => {
                values.contains(&riscv_instruction::RV64Extensions::Sdext)
            }
        }
    }

    fn runtime_isa_string(&self, isa_string: &str) -> String {
        if !self.runtime_enable_zicclsm
            || isa_string
                .split('_')
                .any(|ext| ext.eq_ignore_ascii_case("zicclsm"))
        {
            return isa_string.to_string();
        }

        format!("{isa_string}_zicclsm")
    }

    fn spike_binary(&self) -> Result<PathBuf, SpikeError> {
        let spike_binary = env::var(SPIKE_BINARY_ENV).map_err(|_| SpikeError::EnvVarNotSet {
            var: SPIKE_BINARY_ENV.to_string(),
        })?;
        Ok(PathBuf::from(spike_binary))
    }
}

/// Replace only typed, catalog-backed instructions whose primary extension is
/// absent from the assembler march and whose encoding is a 32-bit,
/// integer-register-only form. This lets Spike execute recently ratified
/// instructions even when the colocated GNU assembler cannot parse their
/// mnemonic, while leaving every other source line untouched.
fn lower_gnu_filtered_register_instructions(
    program: &str,
    isa_base: ISABase,
    assembler_extensions: &IsaExtensions,
) -> Result<String, String> {
    let catalog_base = match isa_base {
        ISABase::Rv32 => CatalogIsaBase::RV32,
        ISABase::Rv64 => CatalogIsaBase::RV64,
    };
    let decode_context = match isa_base {
        ISABase::Rv32 => IsaDecodeContext::RV32,
        ISABase::Rv64 => IsaDecodeContext::RV64,
    };
    let enabled_extensions = match assembler_extensions {
        IsaExtensions::Rv32(values) => values
            .iter()
            .map(|extension| format!("{extension:?}").to_ascii_lowercase())
            .collect::<HashSet<_>>(),
        IsaExtensions::Rv64(values) => values
            .iter()
            .map(|extension| format!("{extension:?}").to_ascii_lowercase())
            .collect::<HashSet<_>>(),
    };

    let mut lowered = String::with_capacity(program.len());
    for line_with_ending in program.split_inclusive('\n') {
        let (line, ending) = line_with_ending
            .strip_suffix('\n')
            .map_or((line_with_ending, ""), |line| (line, "\n"));
        let Some((instruction_start, instruction_end, instruction_text)) =
            instruction_span_on_line(line)
        else {
            lowered.push_str(line);
            lowered.push_str(ending);
            continue;
        };
        let Some(decoded) =
            RiscvInstruction::decode_asm_with_context(instruction_text, decode_context).ok()
        else {
            lowered.push_str(line);
            lowered.push_str(ending);
            continue;
        };
        let mnemonic = instruction_text
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        // Keep decode as the authority that the source is a real instruction;
        // catalog lookup then supplies the exact raw encoding contract.
        let _ = decoded;
        let Some(record) = checked_in_instruction_catalog()
            .iter()
            .find(|record| record.name.eq_ignore_ascii_case(&mnemonic))
        else {
            lowered.push_str(line);
            lowered.push_str(ending);
            continue;
        };
        if !record.isa_bases.contains(&catalog_base) {
            lowered.push_str(line);
            lowered.push_str(ending);
            continue;
        }
        let primary = record.primary_extension_for(catalog_base).as_str();
        if enabled_extensions.contains(&primary.to_ascii_lowercase()) {
            lowered.push_str(line);
            lowered.push_str(ending);
            continue;
        }

        let encoding = encode_catalog_instruction(record, catalog_base, instruction_text)
            .map_err(|error| format!("cannot lower GNU-filtered `{mnemonic}`: {error}"))?;
        lowered.push_str(&line[..instruction_start]);
        lowered.push_str(&format!(".4byte 0x{encoding:08x}"));
        // Preserve any original comment first, then keep the typed source
        // spelling in a final comment. GNU consumes only the raw directive;
        // post-link tooling uses the marker to preserve source ordinals.
        lowered.push_str(&line[instruction_end..]);
        lowered.push_str(&format!(" # CX_RISCV_TYPED: {instruction_text}"));
        lowered.push_str(ending);
    }
    Ok(lowered)
}

/// Locate a single source instruction on an assembly line, preserving labels,
/// indentation, trailing whitespace, and comments around a possible rewrite.
fn instruction_span_on_line(line: &str) -> Option<(usize, usize, &str)> {
    let code_end = line.find('#').unwrap_or(line.len());
    let code = &line[..code_end];
    let leading = code.len().checked_sub(code.trim_start().len())?;
    let mut start = leading;
    let rest = &code[start..];
    if rest.is_empty() || rest.starts_with('.') {
        return None;
    }

    // Also handle a label and instruction on the same line. Numeric local
    // labels (for example `1: addi ...`) use the same rule.
    if let Some(colon) = rest.find(':') {
        let first_space = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if colon < first_space {
            start += colon + 1;
            start += code[start..].len() - code[start..].trim_start().len();
        }
    }
    let token_end = code[start..]
        .find(char::is_whitespace)
        .map(|offset| start + offset)
        .unwrap_or(code.len());
    if token_end == start {
        return None;
    }
    let mnemonic = &code[start..token_end];
    if mnemonic.starts_with('.') || mnemonic.ends_with(':') {
        return None;
    }
    let instruction_start = start;
    let instruction_end = code.trim_end().len();
    if instruction_start >= instruction_end {
        return None;
    }
    Some((
        instruction_start,
        instruction_end,
        code[instruction_start..instruction_end].trim(),
    ))
}

fn encode_catalog_instruction(
    record: &riscv_instruction::catalog_audit::Instruction,
    isa_base: CatalogIsaBase,
    source: &str,
) -> Result<u32, String> {
    if !record.operands.iter().all(|operand| {
        matches!(operand.kind, OperandKind::Register(register) if register.bank == RegisterBank::Integer)
    }) {
        return Err("catalog operands are not exclusively integer registers".to_string());
    }
    let format = match &record.assembly_syntax {
        AssemblySyntax::Format(format) => format,
        AssemblySyntax::RustCode(_) => return Err("catalog has no declarative syntax".to_string()),
    };
    let (format_mnemonic, format_operands) = format
        .split_once(char::is_whitespace)
        .unwrap_or((format.as_str(), ""));
    if !format_mnemonic.eq_ignore_ascii_case(&record.name) {
        return Err("catalog syntax mnemonic disagrees with record name".to_string());
    }
    let (source_mnemonic, source_operands) = source
        .split_once(char::is_whitespace)
        .unwrap_or((source, ""));
    if !source_mnemonic.eq_ignore_ascii_case(&record.name) {
        return Err("source mnemonic disagrees with catalog record".to_string());
    }
    let format_operands = split_asm_operands(format_operands);
    let source_operands = split_asm_operands(source_operands);
    if format_operands.len() != source_operands.len() {
        return Err("source operand count disagrees with catalog syntax".to_string());
    }

    let mut values = HashMap::<String, u32>::new();
    for (template, actual) in format_operands.into_iter().zip(source_operands) {
        if let Some(open) = template.find('{') {
            let close = template[open + 1..]
                .find('}')
                .map(|offset| open + 1 + offset)
                .ok_or_else(|| "malformed catalog operand placeholder".to_string())?;
            if template[close + 1..].contains('{') || template[..open].contains('}') {
                return Err("unsupported compound catalog operand syntax".to_string());
            }
            let name = &template[open + 1..close];
            let prefix = template[..open].trim();
            let suffix = template[close + 1..].trim();
            let actual = actual.trim();
            let register = actual
                .strip_prefix(prefix)
                .and_then(|value| value.strip_suffix(suffix))
                .map(str::trim)
                .ok_or_else(|| {
                    format!("operand `{actual}` does not match catalog field `{name}`")
                })?;
            let register_number = register
                .strip_prefix('x')
                .and_then(|number| number.parse::<u32>().ok())
                .filter(|number| *number < 32)
                .ok_or_else(|| format!("`{register}` is not a physical integer register"))?;
            if values.insert(name.to_string(), register_number).is_some() {
                return Err(format!("catalog field `{name}` occurs more than once"));
            }
        } else if !template.trim().eq_ignore_ascii_case(actual.trim()) {
            return Err(format!(
                "fixed operand `{actual}` disagrees with `{template}`"
            ));
        }
    }

    let encoding = record
        .encoding
        .as_ref()
        .and_then(|encoding| encoding.form_for(isa_base))
        .ok_or_else(|| "catalog has no encoding for this ISA base".to_string())?;
    let pattern = encoding.match_pattern.as_bytes();
    if pattern.len() != 32 {
        return Err(format!(
            "expected a 32-bit encoding pattern, found {} bits",
            pattern.len()
        ));
    }
    // Operandless fixed encodings such as WFI have no variable fields in the
    // catalog.  An absent variable list is therefore valid only when the
    // encoding pattern itself contains no don't-care bits; the coverage check
    // below still rejects incomplete or inconsistent field metadata.
    let variables = encoding.variables.as_deref().unwrap_or(&[]);
    let mut word = 0u32;
    let mut assigned = 0u32;
    for (index, bit) in pattern.iter().enumerate() {
        let bit_index = 31 - index;
        match bit {
            b'0' => {}
            b'1' => word |= 1u32 << bit_index,
            b'-' => {}
            _ => return Err("catalog encoding pattern contains an invalid character".to_string()),
        }
    }
    for variable in variables {
        let value = *values
            .get(&variable.name)
            .ok_or_else(|| format!("source is missing register field `{}`", variable.name))?;
        let (high, low) = match variable.location.split_once('-') {
            Some((high, low)) => (
                high.parse::<u32>()
                    .map_err(|_| "invalid field high bit".to_string())?,
                low.parse::<u32>()
                    .map_err(|_| "invalid field low bit".to_string())?,
            ),
            None => {
                let bit = variable
                    .location
                    .parse::<u32>()
                    .map_err(|_| "invalid field bit".to_string())?;
                (bit, bit)
            }
        };
        if high > 31 || low > high {
            return Err(format!("invalid field range `{}`", variable.location));
        }
        let width = high - low + 1;
        if width < 32 && value >= (1u32 << width) {
            return Err(format!(
                "register field `{}` exceeds its width",
                variable.name
            ));
        }
        for bit_index in low..=high {
            let mask = 1u32 << bit_index;
            let pattern_bit = pattern[31 - bit_index as usize];
            if pattern_bit != b'-' || assigned & mask != 0 {
                return Err(format!(
                    "field `{}` overlaps a fixed or assigned encoding bit",
                    variable.name
                ));
            }
            assigned |= mask;
        }
        word |= value << low;
    }
    let variable_mask = pattern.iter().enumerate().fold(0u32, |mask, (index, bit)| {
        if *bit == b'-' {
            mask | (1u32 << (31 - index))
        } else {
            mask
        }
    });
    if assigned != variable_mask {
        return Err(
            "catalog variable locations do not cover all variable encoding bits".to_string(),
        );
    }
    Ok(word)
}

fn split_asm_operands(operands: &str) -> Vec<&str> {
    if operands.trim().is_empty() {
        Vec::new()
    } else {
        operands.split(',').map(str::trim).collect()
    }
}

/// Spike 执行器，只负责编译和执行，不封装输出解析。
#[derive(Debug)]
pub struct SpikeExecutor {
    config: ExecutorConfig,
}

impl SpikeExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// 编译汇编程序并运行 Spike，返回原始输出及构建产物。
    pub fn compile_and_run_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<SpikeRunResult, SpikeError> {
        self.config.validate_owned_vector_geometry()?;
        let total_lines: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Starting Spike compile-and-run with {} testcase instructions across {} hart(s) in {}",
            total_lines,
            per_hart.len(),
            run_dir.display()
        );
        let program = self.build_program(per_hart)?;
        self.compile_and_run_program_with_dir(run_dir, per_hart.len() as u32, total_lines, program)
    }

    /// Compile and run a caller-supplied typed lifecycle.  This is the
    /// lifecycle-aware counterpart to [`compile_and_run_with_dir`]: the
    /// caller chooses the completion owner and finite poll budget in the
    /// `MultihartLifecyclePlan`, while the executor keeps the same exact ISA,
    /// assembler, Spike instruction limit, timeout, trace and tohost checks.
    /// No target stream is regenerated or reordered here.
    pub fn compile_and_run_with_lifecycle_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        lifecycle: &riscv_instruction_types::MultihartLifecyclePlan,
    ) -> Result<SpikeRunResult, SpikeError> {
        lifecycle
            .validate()
            .map_err(|error| ConfigError::InvalidConfiguration {
                message: format!("invalid multihart lifecycle: {error}"),
            })?;
        if lifecycle.hart_count as usize != per_hart.len() {
            return Err(ConfigError::InvalidConfiguration {
                message: format!(
                    "lifecycle hart_count {} does not match per-hart assembly count {}",
                    lifecycle.hart_count,
                    per_hart.len()
                ),
            }
            .into());
        }
        let total_lines: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        let program = build_asm_with_lifecycle(per_hart, self.config.isa_base, lifecycle)?;
        self.compile_and_run_program_with_dir(run_dir, per_hart.len() as u32, total_lines, program)
    }

    /// Convenience wrapper that uses the executor work directory.
    pub fn compile_and_run_with_lifecycle(
        &self,
        per_hart: PerHartAsm<'_>,
        lifecycle: &riscv_instruction_types::MultihartLifecyclePlan,
    ) -> Result<SpikeRunResult, SpikeError> {
        self.compile_and_run_with_lifecycle_with_dir(&self.config.work_dir, per_hart, lifecycle)
    }

    fn compile_and_run_program_with_dir(
        &self,
        run_dir: &Path,
        hart_count: u32,
        total_lines: usize,
        program: String,
    ) -> Result<SpikeRunResult, SpikeError> {
        self.ensure_work_dir(run_dir)?;

        let extensions = self.config.harness_extensions();
        let asm_path = self.write_program(run_dir, &program)?;
        let build = build_elf_with_extensions(
            &asm_path,
            &extensions,
            &self.config.linker_script()?,
        )
        .map_err(|err| {
            error!(
                "Failed to build ELF for Spike execution (asm={}, isa={:?}, impl={:?}): {:#}",
                asm_path.display(),
                self.config.isa_base,
                self.config.core_id.clone(),
                err
            );
            err
        })?;
        info!("ELF build completed at {}", build.executable_file.display());

        let runtime_extensions = self.config.runtime_extensions();
        let isa_string = match &runtime_extensions {
            IsaExtensions::Rv32(extensions) => march::isa_from_rv32_extensions(extensions),
            IsaExtensions::Rv64(extensions) => march::isa_from_rv64_extensions(extensions),
        }
        .map_err(|err| {
            error!(
                "Failed to derive ISA string for Spike (isa={:?}): {:#}",
                self.config.isa_base, err
            );
            SpikeError::BuildElfError(format!("Failed to derive ISA string for Spike: {}", err))
        })?;

        let output = self.run_spike(run_dir, &build, &isa_string, hart_count, total_lines)?;
        let trace = parse_spike_log(BufReader::new(output.stderr.as_bytes()))?;
        validate_trace_normal_exit(&trace, &build.disassembly_file)?;
        info!("Spike finished with status {:?}", output.status.code());

        Ok(output)
    }

    /// 编译汇编程序并运行 Spike，返回原始输出及构建产物。
    pub fn compile_and_run(&self, per_hart: PerHartAsm<'_>) -> Result<SpikeRunResult, SpikeError> {
        self.compile_and_run_with_dir(&self.config.work_dir, per_hart)
    }

    /// 只执行编译步骤，返回构建后的 ELF 结果。
    pub fn compile(&self, per_hart: PerHartAsm<'_>) -> Result<ElfBuildResult, SpikeError> {
        let total_lines: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Compiling Spike program with {} testcase instructions across {} hart(s)",
            total_lines,
            per_hart.len()
        );
        self.ensure_work_dir(&self.config.work_dir)?;
        let extensions = self.config.harness_extensions();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(&self.config.work_dir, &program)?;
        let build =
            build_elf_with_extensions(&asm_path, &extensions, &self.config.linker_script()?)
                .map_err(|err| {
                    error!(
                        "Failed to build ELF for Spike (asm={}, isa={:?}, impl={:?}): {:#}",
                        asm_path.display(),
                        self.config.isa_base,
                        self.config.core_id.clone(),
                        err
                    );
                    err
                })?;
        info!(
            "Spike compilation finished: {}",
            build.executable_file.display()
        );
        self.validated_boot_arguments(&build, per_hart.len() as u32)?;
        Ok(build)
    }

    /// Verify the linked allocation, including bss and load-segment padding,
    /// before an image can be prepared or executed. Keep the exact selection
    /// beside the ELF so a replay can inspect its RAM and boot requirements.
    fn validated_boot_arguments(
        &self,
        build: &ElfBuildResult,
        hart_count: u32,
    ) -> Result<Vec<String>, SpikeError> {
        let layout = self.config.memory_layout()?;
        let bytes = fs::read(&build.executable_file)?;
        let elf = layout
            .validate_elf(&bytes)
            .map_err(SpikeError::BuildElfError)?;
        let expected_entry = disassembly_symbol_address(&build.disassembly_file, "_start")?;
        if elf.entry != expected_entry {
            return Err(SpikeError::BuildElfError(format!(
                "Spike ELF entry 0x{:x} differs from the wrapper _start at 0x{expected_entry:x}",
                elf.entry
            )));
        }
        let evidence_path = build
            .executable_file
            .with_file_name("spike_memory_layout.json");
        fs::write(evidence_path, layout.evidence_json(&elf, hart_count))?;
        Ok(layout.boot_arguments(elf.entry, hart_count))
    }

    fn ensure_work_dir(&self, dir: &Path) -> Result<(), SpikeError> {
        if dir.exists() {
            return Ok(());
        }

        fs::create_dir_all(dir).map_err(|err| {
            error!("Failed to create work directory {}: {}", dir.display(), err);
            SpikeError::from(err)
        })
    }

    fn write_program(&self, dir: &Path, program: &str) -> Result<PathBuf, SpikeError> {
        // The generated harness contains no C-preprocessor directives.  Feed it straight to GNU
        // as so GCC's frontend cannot reject an otherwise assembler-supported exact ISA string
        // (for example a Zve/V request that intentionally does not declare M). A small,
        // catalog-checked lowering handles typed instructions whose extension GNU cannot spell.
        let asm_path = dir.join("program.s");
        let assembler_extensions = self.config.harness_extensions();
        let assembler_program = lower_gnu_filtered_register_instructions(
            program,
            self.config.isa_base,
            &assembler_extensions,
        )
        .map_err(|error| {
            SpikeError::BuildElfError(format!("cannot lower Spike harness assembly: {error}"))
        })?;
        fs::write(&asm_path, assembler_program).map_err(|err| {
            error!(
                "Failed to write assembly file {}: {}",
                asm_path.display(),
                err
            );
            err
        })?;
        debug!("Assembly written to {}", asm_path.display());
        Ok(asm_path)
    }

    fn build_program(&self, per_hart: PerHartAsm<'_>) -> Result<String, SpikeError> {
        Ok(build_asm_with_rnmi(
            per_hart,
            self.config.isa_base,
            self.config.rnmi_enabled(),
        )?)
    }

    fn run_spike(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        isa_string: &str,
        hart_count: u32,
        total_lines: usize,
    ) -> Result<SpikeRunResult, SpikeError> {
        let spike_binary = self.config.spike_binary()?;
        let extensions = self.config.resolved_extensions();
        let testcase_memory_map_arg = self.config.testcase_memory_map_arg()?;
        let boot_arguments = self.validated_boot_arguments(build, hart_count)?;
        let debug_sites = generated_debug_sites(&build.disassembly_file)?;
        let debug_port = prepare_dret_debug_port(&self.config, &debug_sites.dret_entries)?;
        let tohost_address = disassembly_symbol_address(&build.disassembly_file, "tohost")?;

        // Check if executable is available (either as file path or in PATH)
        if !is_command_available(&spike_binary) {
            return Err(SpikeError::BinaryNotFound {
                path: spike_binary.display().to_string(),
            });
        }

        let mut cmd = Command::new(&spike_binary);
        cmd.arg(format!("-p{hart_count}"));
        cmd.arg(format!(
            "--isa={}",
            self.config.runtime_isa_string(isa_string).to_uppercase()
        ));
        cmd.arg(format!(
            "--priv={}",
            spike_priv_mode_for_extensions(&extensions)
        ));
        cmd.arg("--log-commits");
        // The provider's finalized ISA string carries the Zvl/Zve geometry.
        // Let Spike derive VLEN/ELEN from that string: Spike 1.1.1 supports
        // this contract but does not recognize the later `--varch` option.
        cmd.arg("-l");
        if let Some(port) = debug_port {
            cmd.arg("--halted");
            cmd.arg(format!("--rbb-port={port}"));
            cmd.arg("--dm-progsize=3");
        }
        if !spike_args_specify_instruction_limit(&self.config.spike_args) {
            let instruction_limit =
                spike_instruction_limit(total_lines, debug_port.is_some().then_some(&debug_sites));
            cmd.arg(format!("--instructions={instruction_limit}"));
        }
        if let Some(argument) = testcase_memory_map_arg {
            cmd.arg(argument);
        }
        cmd.args(&boot_arguments);
        cmd.args(&self.config.spike_args);

        // Spike is executed with `current_dir(run_dir)`. Resolve the built ELF explicitly so
        // missing or ambiguous paths fail immediately instead of silently degrading.
        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;

        cmd.arg(elf_arg);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);

        let command_display = format!("{:?}", cmd);
        info!("Launching Spike command: {}", command_display);

        let mut child = cmd.spawn().map_err(|err| {
            error!("Failed to execute spike command: {}", err);
            SpikeError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: err,
            })
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Spike stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Spike stderr"))?;

        let (progress_tx, progress_rx) = std::sync::mpsc::channel::<()>();
        let (tohost_tx, tohost_rx) = std::sync::mpsc::channel::<()>();
        let mut debug_controller_handle = debug_port.map(|port| {
            let progress = progress_tx.clone();
            let debug_sites = debug_sites.clone();
            let xlen = match self.config.isa_base {
                ISABase::Rv32 => 32,
                ISABase::Rv64 => 64,
            };
            let controller_timeout = self
                .config
                .timeout
                .unwrap_or(DRET_DEBUG_CONTROLLER_MIN_TIMEOUT)
                .max(DRET_DEBUG_CONTROLLER_MIN_TIMEOUT);
            thread::spawn(move || {
                drive_dret_debug_mode(
                    port,
                    xlen,
                    hart_count,
                    debug_sites.dret_entries,
                    debug_sites.breakpoint_widths,
                    controller_timeout,
                    progress,
                )
            })
        });
        let stdout_progress_tx = progress_tx.clone();
        let stdout_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            let mut reader = BufReader::new(stdout_reader);
            let mut chunk = [0u8; 4096];
            loop {
                let read = reader.read(&mut chunk)?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&chunk[..read]);
                let _ = stdout_progress_tx.send(());
            }
            Ok(buffer)
        });
        let stderr_progress_tx = progress_tx.clone();
        let stderr_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            let mut reader = BufReader::new(stderr_reader);
            let mut line = Vec::new();
            let mut unreported_bytes = 0usize;
            let mut terminal_write_reported = false;
            loop {
                line.clear();
                let read = reader.read_until(b'\n', &mut line)?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&line);
                unreported_bytes = unreported_bytes.saturating_add(read);
                if !terminal_write_reported
                    && spike_log_line_has_nonzero_tohost_write(&line, tohost_address)
                {
                    terminal_write_reported = true;
                    let _ = tohost_tx.send(());
                }
                // Keep the inactivity watchdog's notification rate bounded;
                // one message per commit row would itself become costly on a
                // long replay that has not reached tohost yet.
                if unreported_bytes >= 4096 {
                    let _ = stderr_progress_tx.send(());
                    unreported_bytes = 0;
                }
            }
            if unreported_bytes > 0 {
                let _ = stderr_progress_tx.send(());
            }
            Ok(buffer)
        });
        drop(progress_tx);

        let timeout = self.config.timeout;
        let mut last_progress_at = Some(Instant::now());
        let mut timed_out = false;
        let mut tohost_channel_open = true;
        let status = loop {
            while progress_rx.try_recv().is_ok() {
                last_progress_at = Some(Instant::now());
            }

            // Wait briefly for the stderr reader to report the terminal
            // tohost store. Waking on that notification avoids spending the
            // rest of the 50ms polling interval replaying the harness's exit
            // spin loop, while the short timeout still polls child status and
            // enforces the inactivity watchdog.
            let poll_interval = Duration::from_millis(2);
            let wait_duration = timeout
                .and_then(|limit| last_progress_at.map(|last| limit.saturating_sub(last.elapsed())))
                .unwrap_or(poll_interval)
                .min(poll_interval);
            let terminal_write_observed = if tohost_channel_open {
                match tohost_rx.recv_timeout(wait_duration) {
                    Ok(()) => true,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => false,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        tohost_channel_open = false;
                        thread::sleep(wait_duration);
                        false
                    }
                }
            } else {
                thread::sleep(wait_duration);
                false
            };
            // Prefer an already parsed terminal commit over the child status:
            // Spike may hit its instruction limit immediately after writing
            // tohost, before this polling thread observes the notification.
            if terminal_write_observed {
                break terminate_and_reap_spike(&mut child)?;
            }
            while progress_rx.try_recv().is_ok() {
                last_progress_at = Some(Instant::now());
            }
            if tohost_channel_open && tohost_rx.try_recv().is_ok() {
                break terminate_and_reap_spike(&mut child)?;
            }
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if let Some(limit) = timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                timed_out = true;
                break terminate_and_reap_spike(&mut child)?;
            }
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| io::Error::other("stdout reader panicked"))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| io::Error::other("stderr reader panicked"))??;
        let debug_controller_result = finish_dret_debug_controller(&mut debug_controller_handle);

        let stdout_path = run_dir.join("spike_stdout.log");
        let stderr_path = run_dir.join("spike_stderr.log");
        fs::write(&stdout_path, &stdout_bytes).map_err(|err| {
            error!(
                "Failed to persist Spike stdout to {}: {}",
                stdout_path.display(),
                err
            );
            SpikeError::from(ProcessError::FileWriteFailed {
                path: stdout_path.clone(),
                source: err,
            })
        })?;
        fs::write(&stderr_path, &stderr_bytes).map_err(|err| {
            error!(
                "Failed to persist Spike stderr to {}: {}",
                stderr_path.display(),
                err
            );
            SpikeError::from(ProcessError::FileWriteFailed {
                path: stderr_path.clone(),
                source: err,
            })
        })?;

        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();

        if timed_out {
            if let Some(limit) = timeout {
                error!("Spike execution timed out after {:?}", limit);
                return Err(SpikeError::from(ProcessError::TimedOut {
                    command: command_display,
                    timeout: limit,
                }));
            } else {
                unreachable!("timed_out implies timeout was set");
            }
        }

        // A non-zero tohost store is the harness terminal marker. Treat the
        // intentional process-group kill the same way as natural completion.
        // Use the captured bytes, rather than the notification alone, as
        // evidence: the row must be retained for the trace parser to validate
        // exactly one value of 1 and reject failures or missing markers.
        let terminal_write_retained =
            spike_log_has_nonzero_tohost_write(&stderr_bytes, tohost_address);
        if !status.success() && !terminal_write_retained {
            error!(
                "Spike process exited unsuccessfully with status {:?}; stderr persisted to {}",
                status.code(),
                stderr_path.display()
            );
            return Err(SpikeError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr,
            }));
        }
        if let Err(error) = debug_controller_result {
            return Err(SpikeError::DebugController(error));
        }

        Ok(SpikeRunResult {
            build: build.clone(),
            isa: isa_string.to_string(),
            status,
            stdout,
            stderr,
            stdout_path,
            stderr_path,
        })
    }
}

/// Spike 执行结果，便于后续查看 Spike 的原始输出。
#[derive(Debug)]
pub struct SpikeRunResult {
    pub build: ElfBuildResult,
    pub isa: String,
    pub status: ExitStatus,
    pub stdout: String,
    pub stderr: String,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
}

/// Helper function to compile regex patterns with error handling
fn compile_regex(pattern: &str) -> Result<Regex, LogParseError> {
    Regex::new(pattern).map_err(|e| LogParseError::RegexCompilationFailed {
        pattern: pattern.to_string(),
        source: e,
    })
}

// Module-level regex statics shared by both parse_spike_log and execute_streaming.
// Spike log format:
//   core   0: <priv> 0x<pc> (0x<instr>) [reg/mem writes...]
//   core   0: exception <kind>, epc 0x<pc>
static REG_CHANGE_LINE_RE: Lazy<Result<Regex, LogParseError>> = Lazy::new(|| {
    compile_regex(
        r"^core\s+(?P<hart>\d+):\s+(?P<priv>[0-7])\s+0x(?P<pc>[0-9a-fA-F]+)\s+\(0x(?P<instr>[0-9a-fA-F]+)\)",
    )
});

static REG_MATCH_RE: Lazy<Result<Regex, LogParseError>> = Lazy::new(|| {
    compile_regex(
        r"\b(?P<prefix>[xfvc])(?P<reg>\d+)(?:_(?P<csrname>[a-zA-Z0-9_]+))?\s+0x(?P<val>[0-9a-fA-F]+)",
    )
});

static MEM_RE: Lazy<Result<Regex, LogParseError>> =
    Lazy::new(|| compile_regex(r"mem\s+0x(?P<addr>[0-9a-fA-F]+)(?:\s+0x(?P<data>[0-9a-fA-F]+))?"));

static EXCEPTION_RE: Lazy<Result<Regex, LogParseError>> = Lazy::new(|| {
    compile_regex(
        r"^core\s+(?P<hart>\d+):\s+exception\s+(?P<kind>\w+),\s+epc\s+0x(?P<pc>[0-9a-fA-F]+)(?:,\s+(?:mcause|cause)\s+0x(?P<mcause>[0-9a-fA-F]+))?",
    )
});

static TRAP_VALUE_RE: Lazy<Result<Regex, LogParseError>> =
    Lazy::new(|| compile_regex(r"^core\s+(?P<hart>\d+):\s+tval\s+0x(?P<tval>[0-9a-fA-F]+)\s*$"));

fn parse_spike_trap_value(line: &str) -> Result<Option<(u32, u64)>, SpikeError> {
    let Some(captures) = compiled_regex(&TRAP_VALUE_RE)?.captures(line) else {
        return Ok(None);
    };
    let hart = captures
        .name("hart")
        .ok_or_else(|| SpikeError::BuildElfError("missing trap hart".into()))?
        .as_str();
    let tval = captures
        .name("tval")
        .ok_or_else(|| SpikeError::BuildElfError("missing trap value".into()))?
        .as_str();
    Ok(Some((
        hart.parse().map_err(|source| {
            SpikeError::from(ParseError::IntParseError {
                value: hart.into(),
                source,
            })
        })?,
        u64::from_str_radix(tval, 16).map_err(|source| {
            SpikeError::from(ParseError::HexParseError {
                value: tval.into(),
                source,
            })
        })?,
    )))
}

fn parse_spike_terminal_line(
    trimmed: &str,
    commit_re: &Regex,
    register_re: &Regex,
    memory_re: &Regex,
    exception_re: &Regex,
) -> Result<Option<SpikeDynamicEvent>, SpikeError> {
    if let Some(captures) = exception_re.captures(trimmed) {
        let hart_text = captures
            .name("hart")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "hart".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let hart = hart_text.parse::<u32>().map_err(|source| {
            SpikeError::from(ParseError::IntParseError {
                value: hart_text.to_string(),
                source,
            })
        })?;
        let cause = captures
            .name("kind")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "kind".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str()
            .to_string();
        let pc_text = captures
            .name("pc")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "pc".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let pc = u64::from_str_radix(pc_text, 16).map_err(|source| {
            SpikeError::from(ParseError::HexParseError {
                value: pc_text.to_string(),
                source,
            })
        })?;
        let mcause = captures
            .name("mcause")
            .map(|value| {
                u64::from_str_radix(value.as_str(), 16).map_err(|source| {
                    SpikeError::from(ParseError::HexParseError {
                        value: value.as_str().to_string(),
                        source,
                    })
                })
            })
            .transpose()?;

        return Ok(Some(SpikeDynamicEvent {
            hart,
            pc,
            machine_encoding: None,
            register_writes: Vec::new(),
            memory_writes: Vec::new(),
            exceptions: vec![ExceptionEvent {
                hart,
                cause,
                pc,
                mcause,
                tval: None,
            }],
        }));
    }

    let Some(captures) = commit_re.captures(trimmed) else {
        return Ok(None);
    };
    let hart_text = captures
        .name("hart")
        .ok_or_else(|| {
            SpikeError::from(LogParseError::MissingCaptureGroup {
                group: "hart".to_string(),
                line: trimmed.to_string(),
            })
        })?
        .as_str();
    let hart = hart_text.parse::<u32>().map_err(|source| {
        SpikeError::from(ParseError::IntParseError {
            value: hart_text.to_string(),
            source,
        })
    })?;
    let pc_text = captures
        .name("pc")
        .ok_or_else(|| {
            SpikeError::from(LogParseError::MissingCaptureGroup {
                group: "pc".to_string(),
                line: trimmed.to_string(),
            })
        })?
        .as_str();
    let pc = u64::from_str_radix(pc_text, 16).map_err(|source| {
        SpikeError::from(ParseError::HexParseError {
            value: pc_text.to_string(),
            source,
        })
    })?;

    let instruction_hex = captures
        .name("instr")
        .ok_or_else(|| {
            SpikeError::from(LogParseError::InvalidLineFormat {
                line: trimmed.into(),
            })
        })?
        .as_str();
    let word = u32::from_str_radix(instruction_hex, 16).map_err(|source| {
        SpikeError::from(ParseError::HexParseError {
            value: instruction_hex.into(),
            source,
        })
    })?;
    let machine_encoding = riscv_fuzz_plugin_api::InstructionEncoding {
        word,
        size_bytes: u8::try_from(instruction_hex.len() / 2).unwrap_or(0),
    };
    if !machine_encoding.is_well_formed() {
        return Err(SpikeError::from(LogParseError::InvalidLineFormat {
            line: trimmed.into(),
        }));
    }
    let mut register_names = HashSet::new();
    let mut register_writes = Vec::new();
    for register_capture in register_re.captures_iter(trimmed) {
        let prefix = register_capture
            .name("prefix")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "prefix".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let register_text = register_capture
            .name("reg")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "reg".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let value_text = register_capture
            .name("val")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "val".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let register_index = register_text.parse::<u16>().map_err(|source| {
            SpikeError::from(ParseError::IntParseError {
                value: format!("{prefix}{register_text}"),
                source,
            })
        })?;
        if (prefix != "c" && register_index > 31) || (prefix == "c" && register_index > 4095) {
            return Err(SpikeError::from(LogParseError::InvalidLineFormat {
                line: trimmed.into(),
            }));
        }
        // Spike commit_log_print_value emits every byte of FLEN/VLEN, and
        // prints CSR updates under c<address>_<name>. Preserve the actual
        // printed width instead of fitting a vector into u128 or padding it.
        let observed_bits =
            riscv_fuzz_plugin_api::RegisterBits::from_hex(value_text).map_err(|message| {
                SpikeError::from(LogParseError::InvalidLineFormat {
                    line: format!("{message}: {trimmed}"),
                })
            })?;
        let value = observed_bits.low_u128();
        let register = if prefix == "c" {
            register_capture
                .name("csrname")
                .map(|name| name.as_str().to_string())
                .unwrap_or_else(|| format!("c{register_index}"))
        } else {
            format!("{prefix}{register_index}")
        };
        if !register_names.insert(register.clone()) {
            return Err(SpikeError::from(LogParseError::InvalidLineFormat {
                line: format!(
                    "duplicate Spike register write in one commit row for hart={hart} pc=0x{pc:x} {register}"
                ),
            }));
        }
        register_writes.push(RegisterWrite {
            hart,
            index: register_index,
            pc,
            register,
            value,
            observed_bits: Some(observed_bits),
        });
    }

    // A vector store can legally target one address more than once.  Keep the
    // commit-line lane order; downstream byte expansion remains attached to
    // this one dynamic instruction attempt.
    let mut memory_writes = Vec::new();
    for memory_capture in memory_re.captures_iter(trimmed) {
        let address_text = memory_capture
            .name("addr")
            .ok_or_else(|| {
                SpikeError::from(LogParseError::MissingCaptureGroup {
                    group: "addr".to_string(),
                    line: trimmed.to_string(),
                })
            })?
            .as_str();
        let address = u64::from_str_radix(address_text, 16).map_err(|source| {
            SpikeError::from(ParseError::HexParseError {
                value: address_text.to_string(),
                source,
            })
        })?;
        let Some(data_match) = memory_capture.name("data") else {
            continue;
        };
        let data_text = data_match.as_str();
        if data_text.is_empty() {
            return Err(SpikeError::from(LogParseError::InvalidLineFormat {
                line: format!(
                    "empty data for memory store at PC 0x{pc:016x}, address 0x{address:016x}: {trimmed}"
                ),
            }));
        }
        let width = data_text.len().div_ceil(2);
        if width > 8 {
            return Err(SpikeError::from(LogParseError::InvalidLineFormat {
                line: format!("store width {width} exceeds 8 bytes at PC 0x{pc:016x}: {trimmed}"),
            }));
        }
        let value = u64::from_str_radix(data_text, 16).map_err(|source| {
            SpikeError::from(ParseError::HexParseError {
                value: data_text.to_string(),
                source,
            })
        })?;
        memory_writes.push(MemoryWrite {
            hart,
            pc,
            address,
            value,
            width,
        });
    }

    Ok(Some(SpikeDynamicEvent {
        hart,
        pc,
        machine_encoding: Some(machine_encoding),
        register_writes,
        memory_writes,
        exceptions: Vec::new(),
    }))
}

/// 解析 Spike 日志
fn parse_spike_log<R: BufRead>(reader: R) -> Result<ParsedSpikeTrace, SpikeError> {
    // Spike 日志格式示例：
    // core   0: 0x0000000000001000 (0x00000297) auipc   t0, 0x0
    // core   0: 3 0x0000000000001000 (0x00000297) x5  0x0000000000001000
    // core   0: 3 0x000000000000100c (0x0182b283) x5  0x0000000080000000 mem 0x0000000000001018
    // core   0: exception trap_load_address_misaligned, epc 0x000000008000005c
    // core   0:           tval 0x0000000080000027

    let commit_re = compiled_regex(&REG_CHANGE_LINE_RE)?;
    let register_re = compiled_regex(&REG_MATCH_RE)?;
    let memory_re = compiled_regex(&MEM_RE)?;
    let exception_re = compiled_regex(&EXCEPTION_RE)?;

    let mut trace = ParsedSpikeTrace::default();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((hart, tval)) = parse_spike_trap_value(trimmed)? {
            let exception = trace
                .dynamic_events
                .last_mut()
                .filter(|event| event.hart == hart)
                .and_then(|event| event.exceptions.last_mut())
                .ok_or_else(|| {
                    SpikeError::BuildElfError(
                        "Spike tval has no adjacent architectural trap event".into(),
                    )
                })?;
            if exception.tval.replace(tval).is_some() {
                return Err(SpikeError::BuildElfError(
                    "Spike trap contains duplicate tval evidence".into(),
                ));
            }
            if let Some(indexed) = trace
                .summary
                .exceptions
                .get_mut(&hart)
                .and_then(|events| events.get_mut(&exception.pc))
            {
                indexed.tval = Some(tval);
            }
            continue;
        }
        let Some(event) =
            parse_spike_terminal_line(trimmed, commit_re, register_re, memory_re, exception_re)?
        else {
            continue;
        };

        for write in &event.register_writes {
            trace
                .register_writes
                .entry(write.pc)
                .or_default()
                .push(write.clone());
        }
        for write in &event.memory_writes {
            trace
                .memory_writes
                .entry(write.pc)
                .or_default()
                .push(write.clone());
        }
        for exception in &event.exceptions {
            // Keep the first event as a compatibility index for diagnostics.
            // The ordered dynamic stream below is authoritative and preserves
            // repeated or differing exceptions at the same static PC.
            trace
                .exceptions
                .entry(exception.hart)
                .or_default()
                .entry(exception.pc)
                .or_insert_with(|| exception.clone());
        }
        trace.dynamic_events.push(event);
    }

    let total_reg_writes: usize = trace.register_writes.values().map(Vec::len).sum();
    let total_mem_writes: usize = trace.memory_writes.values().map(Vec::len).sum();
    let total_exceptions: usize = trace
        .dynamic_events
        .iter()
        .map(|event| event.exceptions.len())
        .sum();

    debug!(
        "Spike trace parsed: {} dynamic events, {} PCs with register writes (total {}), {} PCs with memory writes (total {}), {} exception events",
        trace.dynamic_events.len(),
        trace.register_writes.len(),
        total_reg_writes,
        trace.memory_writes.len(),
        total_mem_writes,
        total_exceptions
    );

    Ok(trace)
}

impl SpikeExecutor {
    pub fn execute<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, SpikeError> {
        self.execute_with_typed_sequences(run_folder, per_hart, None)
    }

    /// Execute a completed run while preserving the generator's typed source
    /// mapping.  The plugin ABI's legacy entry point only carries rendered
    /// assembly lines, but replay/tests can still provide the original
    /// `InstructionSequence`s.  Keeping that mapping here is important for
    /// pseudo instructions such as `lla`, whose `auipc` and `addi` rows share
    /// one logical source slot and must be reduced to the final architectural
    /// value.
    pub fn execute_with_typed_sequences<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, SpikeError> {
        let total_lines: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Executing Spike run for {} testcase instructions across {} hart(s)",
            total_lines,
            per_hart.len()
        );

        let run_dir = run_folder.as_ref().to_owned();
        info!("Using Spike run directory {}", run_dir.display());

        let run_result = self.compile_and_run_with_dir(&run_dir, per_hart)?;

        // 解析 Spike 日志（spike 输出所有trace到stderr）
        let trace = {
            let file = std::fs::File::open(&run_result.stderr_path).map_err(|e| {
                SpikeError::from(ProcessError::LogFileOpenFailed {
                    path: run_result.stderr_path.clone(),
                    source: e,
                })
            })?;
            let reader = BufReader::new(file);
            parse_spike_log(reader)?
        };
        validate_trace_normal_exit(&trace, &run_result.build.disassembly_file)?;

        let hart_count = per_hart.len() as u32;

        let perf = extract_perf_metrics_from_spike_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            &run_result.build.disassembly_file,
            &trace,
            &run_result.stdout,
            &run_result.stderr,
        );
        let total_exceptions: usize = trace
            .exceptions
            .values()
            .map(|per_hart| per_hart.len())
            .sum();

        info!(
            "Spike run complete: {} register writes, {} memory writes, {} exceptions",
            trace.register_writes.len(),
            trace.memory_writes.len(),
            total_exceptions
        );

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let owned_labels = spike_section_labels_for_hart(hart_count, hart_id, hart_insts);
            let labels = owned_labels
                .iter()
                .map(|(start, end)| (start.as_str(), end.as_str()))
                .collect::<Vec<_>>();
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &run_result.build.disassembly_file,
                        &labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &run_result.build.disassembly_file,
                        &labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|e| {
                    SpikeError::from(ElfError::DumpLoadFailed {
                        path: run_result.build.disassembly_file.clone(),
                        source: e,
                    })
                })?;
            let hart_output = build_execution_output(&trace, hart_id, &tracer)?;
            per_hart_out.insert(hart_id, hart_output);
        }

        let mut out = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        out.per_hart = per_hart_out;
        out.perf = perf;
        Ok(out)
    }

    /// Execute with streaming: compile synchronously, then read Spike stderr
    /// line-by-line and emit per-instruction events as instructions complete.
    ///
    /// The `emit` callback receives `InstructionEvent`s.  Returning `false` from
    /// `emit` signals early termination — Spike is killed and the method returns
    /// immediately.
    pub fn execute_streaming<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        emit: &mut dyn FnMut(riscv_fuzz_plugin_api::streaming::InstructionEvent) -> bool,
    ) {
        self.execute_streaming_inner(run_folder, per_hart, typed_sequences, None, emit);
    }

    /// Execute the exact ELF committed by `prepare_for_streaming`.
    pub fn execute_streaming_prepared<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(riscv_fuzz_plugin_api::streaming::InstructionEvent) -> bool,
    ) {
        self.execute_streaming_inner(run_folder, per_hart, typed_sequences, Some(prepared), emit);
    }

    fn execute_streaming_inner<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(riscv_fuzz_plugin_api::streaming::InstructionEvent) -> bool,
    ) {
        use riscv_fuzz_plugin_api::streaming::InstructionEvent;

        let run_dir = run_folder.as_ref().to_owned();

        // 1. Compile ELF and build tracers — synchronous, fast.
        let (run_result, tracers) =
            match self.compile_for_streaming(&run_dir, per_hart, typed_sequences, prepared) {
                Ok(v) => v,
                Err(e) => {
                    emit(InstructionEvent::Failed {
                        error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                    });
                    return;
                }
            };
        let debug_sites = match generated_debug_sites(&run_result.build.disassembly_file) {
            Ok(sites) => sites,
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(error),
                });
                return;
            }
        };
        let tohost_address =
            match disassembly_symbol_address(&run_result.build.disassembly_file, "tohost") {
                Ok(address) => address,
                Err(error) => {
                    emit(InstructionEvent::Failed {
                        error: riscv_fuzz_plugin_api::ImplExecutionError::from(error),
                    });
                    return;
                }
            };
        let debug_port = match prepare_dret_debug_port(&self.config, &debug_sites.dret_entries) {
            Ok(port) => port,
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(error),
                });
                return;
            }
        };

        // 2. Launch Spike with stderr piped.
        let hart_count = per_hart.len() as u32;
        let extensions = self.config.runtime_extensions();
        let isa_string = match &extensions {
            IsaExtensions::Rv32(ext) => super::march::isa_from_rv32_extensions(ext),
            IsaExtensions::Rv64(ext) => super::march::isa_from_rv64_extensions(ext),
        };
        let isa_string = match isa_string {
            Ok(s) => s,
            Err(e) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(e.to_string()),
                });
                return;
            }
        };

        let spike_binary = match self.config.spike_binary() {
            Ok(b) => b,
            Err(e) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                });
                return;
            }
        };

        if !is_command_available(&spike_binary) {
            emit(InstructionEvent::Failed {
                error: riscv_fuzz_plugin_api::ImplExecutionError::Other(Box::new(
                    SpikeError::BinaryNotFound {
                        path: spike_binary.display().to_string(),
                    },
                )),
            });
            return;
        }

        if let Err(error) = self.config.validate_owned_vector_geometry() {
            emit(InstructionEvent::Failed {
                error: error.into(),
            });
            return;
        }
        let testcase_memory_map_arg = match self.config.testcase_memory_map_arg() {
            Ok(argument) => argument,
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: error.into(),
                });
                return;
            }
        };
        let boot_arguments = match self.validated_boot_arguments(&run_result.build, hart_count) {
            Ok(arguments) => arguments,
            Err(error) => {
                emit(InstructionEvent::Failed {
                    error: error.into(),
                });
                return;
            }
        };
        let mut cmd = std::process::Command::new(&spike_binary);
        cmd.arg(format!("-p{hart_count}"));
        cmd.arg(format!(
            "--isa={}",
            self.config.runtime_isa_string(&isa_string).to_uppercase()
        ));
        cmd.arg(format!(
            "--priv={}",
            spike_priv_mode_for_extensions(&extensions)
        ));
        cmd.arg("--log-commits");
        // Match execute(): the ISA string fixes the vector geometry, and the
        // supported Spike versions derive it without a `--varch` option.
        cmd.arg("-l");
        if let Some(port) = debug_port {
            cmd.arg("--halted");
            cmd.arg(format!("--rbb-port={port}"));
            cmd.arg("--dm-progsize=3");
        }
        if !spike_args_specify_instruction_limit(&self.config.spike_args) {
            let instruction_limit = spike_instruction_limit(
                run_result.total_lines,
                debug_port.is_some().then_some(&debug_sites),
            );
            cmd.arg(format!("--instructions={instruction_limit}"));
        }
        if let Some(argument) = testcase_memory_map_arg {
            cmd.arg(argument);
        }
        cmd.args(&boot_arguments);
        cmd.args(&self.config.spike_args);

        let elf_arg = match resolve_wrapper_elf_path(&run_result.build.executable_file, &run_dir) {
            Ok(p) => p,
            Err(e) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                });
                return;
            }
        };
        cmd.arg(elf_arg);
        cmd.current_dir(&run_dir);
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        configure_command_process_group(&mut cmd);

        let command_display = format!("{:?}", cmd);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(
                        ProcessError::SpawnFailed {
                            command: command_display,
                            source: e,
                        },
                    ),
                });
                return;
            }
        };

        let stdout_pipe = match child.stdout.take() {
            Some(p) => p,
            None => {
                let cleanup_error = terminate_and_reap_spike(&mut child).err();
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                        cleanup_error.map_or_else(
                            || "failed to capture Spike stdout".to_string(),
                            |error| {
                                format!(
                                    "failed to capture Spike stdout; process cleanup failed: {error}"
                                )
                            },
                        ),
                    ),
                });
                return;
            }
        };
        let stderr_pipe = match child.stderr.take() {
            Some(p) => p,
            None => {
                let cleanup_error = terminate_and_reap_spike(&mut child).err();
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                        cleanup_error.map_or_else(
                            || "failed to capture Spike stderr".to_string(),
                            |error| {
                                format!(
                                    "failed to capture Spike stderr; process cleanup failed: {error}"
                                )
                            },
                        ),
                    ),
                });
                return;
            }
        };
        let (debug_progress_tx, debug_progress_rx) = std::sync::mpsc::channel::<()>();
        let mut debug_controller_handle = debug_port.map(|port| {
            let xlen = match self.config.isa_base {
                ISABase::Rv32 => 32,
                ISABase::Rv64 => 64,
            };
            let controller_timeout = self
                .config
                .timeout
                .unwrap_or(DRET_DEBUG_CONTROLLER_MIN_TIMEOUT)
                .max(DRET_DEBUG_CONTROLLER_MIN_TIMEOUT);
            thread::spawn(move || {
                drive_dret_debug_mode(
                    port,
                    xlen,
                    hart_count,
                    debug_sites.dret_entries,
                    debug_sites.breakpoint_widths,
                    controller_timeout,
                    debug_progress_tx,
                )
            })
        });

        // 3. Drain stdout in a background thread (we don't need it for streaming,
        //    but must read it to prevent the pipe buffer from filling up).
        let stdout_handle = thread::spawn(move || -> Vec<u8> {
            use std::io::Read;
            let mut buf = Vec::new();
            let mut r = BufReader::new(stdout_pipe);
            let _ = r.read_to_end(&mut buf);
            buf
        });

        // 4. Parse stderr line-by-line, emit instructions.
        let timeout = self.config.timeout;

        // Every `--log-commits` commit line is one dynamic architectural
        // terminal event.  Do not buffer by PC: a self-loop can execute the
        // same static PC repeatedly with a distinct result on every attempt.
        let mut tohost_exit_values = Vec::new();
        let mut stderr_lines: Vec<String> = Vec::new();
        let mut early_terminate = false;
        let mut legacy_sequences = HashMap::<u32, u64>::new();
        // The generated harness records completion by writing a non-zero value
        // to `tohost` (1 = success, 3 = protocol/harness failure), then
        // deliberately spins forever so RTL wrappers can observe the terminal
        // store.  Spike has no built-in `tohost` device in this invocation, so
        // waiting for its instruction limit would replay that spin (and its
        // commit log) for minutes.  Stop at the first non-zero terminal write;
        // the validation below still distinguishes success from failure.
        let mut normal_exit_observed = false;
        let strict_typed_mapping = typed_sequences.is_some();
        let parse_failed = std::cell::Cell::new(false);
        let fail_stream =
            |message: String,
             _child: &mut std::process::Child,
             emit: &mut dyn FnMut(InstructionEvent) -> bool| {
                parse_failed.set(true);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(
                        LogParseError::InvalidLineFormat { line: message },
                    ),
                });
            };
        // Build regex references once.
        let reg_change_re = match compiled_regex(&REG_CHANGE_LINE_RE) {
            Ok(r) => r,
            Err(e) => {
                if let Err(cleanup_error) = terminate_and_reap_spike(&mut child) {
                    let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                    emit(InstructionEvent::Failed {
                        error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                            "failed to clean up Spike after regex initialization failed: {cleanup_error}"
                        )),
                    });
                    return;
                }
                let _ = stdout_handle.join();
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                });
                return;
            }
        };
        let reg_match_re = match compiled_regex(&REG_MATCH_RE) {
            Ok(r) => r,
            Err(e) => {
                if let Err(cleanup_error) = terminate_and_reap_spike(&mut child) {
                    let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                    emit(InstructionEvent::Failed {
                        error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                            "failed to clean up Spike after regex initialization failed: {cleanup_error}"
                        )),
                    });
                    return;
                }
                let _ = stdout_handle.join();
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                });
                return;
            }
        };
        let mem_re = match compiled_regex(&MEM_RE) {
            Ok(r) => r,
            Err(e) => {
                if let Err(cleanup_error) = terminate_and_reap_spike(&mut child) {
                    let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                    emit(InstructionEvent::Failed {
                        error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                            "failed to clean up Spike after regex initialization failed: {cleanup_error}"
                        )),
                    });
                    return;
                }
                let _ = stdout_handle.join();
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                });
                return;
            }
        };
        let exception_re = match compiled_regex(&EXCEPTION_RE) {
            Ok(r) => r,
            Err(e) => {
                let cleanup = terminate_and_reap_spike(&mut child);
                let error = match cleanup {
                    Ok(_) => riscv_fuzz_plugin_api::ImplExecutionError::from(e),
                    Err(cleanup_error) => riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                        format!("{e}; failed to clean up Spike: {cleanup_error}"),
                    ),
                };
                emit(InstructionEvent::Failed { error });
                return;
            }
        };

        let (stderr_tx, stderr_rx) =
            std::sync::mpsc::sync_channel::<String>(STREAMING_LOG_QUEUE_CAPACITY);
        let stderr_handle = thread::spawn(move || -> Result<Vec<String>, io::Error> {
            let stderr_reader = BufReader::new(stderr_pipe);
            let mut lines = Vec::new();
            for line_result in stderr_reader.lines() {
                let line = line_result?;
                if stderr_tx.send(line.clone()).is_err() {
                    break;
                }
                lines.push(line);
            }
            Ok(lines)
        });

        let mut timed_out_limit = None;
        let mut last_stderr_activity_at = Some(Instant::now());
        let mut debug_controller_error = None;
        let mut pending_trap: Option<SpikeDynamicEvent> = None;

        'line_loop: loop {
            while debug_progress_rx.try_recv().is_ok() {
                last_stderr_activity_at = Some(Instant::now());
            }
            if debug_controller_handle
                .as_ref()
                .is_some_and(|handle| handle.is_finished())
                && let Err(error) = finish_dret_debug_controller(&mut debug_controller_handle)
            {
                debug_controller_error = Some(error);
                break 'line_loop;
            }
            let line = match stderr_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(line) => {
                    last_stderr_activity_at = Some(Instant::now());
                    line
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(limit) = timeout
                        && last_stderr_activity_at.is_some_and(|last| last.elapsed() >= limit)
                    {
                        timed_out_limit = Some(limit);
                        break 'line_loop;
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break 'line_loop,
            };
            let trimmed = line.trim();
            stderr_lines.push(line.clone());

            if trimmed.is_empty() {
                continue;
            }
            let trap_value = match parse_spike_trap_value(trimmed) {
                Ok(value) => value,
                Err(error) => {
                    fail_stream(error.to_string(), &mut child, emit);
                    break 'line_loop;
                }
            };
            if let Some((hart, tval)) = trap_value {
                let Some(mut trap) = pending_trap.take() else {
                    fail_stream(
                        "Spike tval has no adjacent architectural trap event".into(),
                        &mut child,
                        emit,
                    );
                    break 'line_loop;
                };
                if trap.hart != hart
                    || trap.exceptions.len() != 1
                    || trap.exceptions[0].tval.replace(tval).is_some()
                {
                    fail_stream(
                        "Spike trap has mismatched hart or duplicate tval evidence".into(),
                        &mut child,
                        emit,
                    );
                    break 'line_loop;
                }
                match emit_streamed_dynamic_event(
                    &trap,
                    &tracers,
                    strict_typed_mapping,
                    &mut legacy_sequences,
                    emit,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        early_terminate = true;
                        break 'line_loop;
                    }
                    Err(message) => {
                        fail_stream(message, &mut child, emit);
                        break 'line_loop;
                    }
                }
                continue;
            }
            // A trap is held only until its immediately following real tval
            // line. Flush before the next row even when tval is unavailable;
            // ordinary retirements remain immediate and attempts stay distinct.
            if let Some(trap) = pending_trap.take() {
                match emit_streamed_dynamic_event(
                    &trap,
                    &tracers,
                    strict_typed_mapping,
                    &mut legacy_sequences,
                    emit,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        early_terminate = true;
                        break 'line_loop;
                    }
                    Err(message) => {
                        fail_stream(message, &mut child, emit);
                        break 'line_loop;
                    }
                }
            }
            // Batch and streaming share the exact terminal-line parser.
            let event = match parse_spike_terminal_line(
                trimmed,
                reg_change_re,
                reg_match_re,
                mem_re,
                exception_re,
            ) {
                Ok(event) => event,
                Err(error) => {
                    fail_stream(error.to_string(), &mut child, emit);
                    break 'line_loop;
                }
            };
            let Some(event) = event else {
                continue;
            };
            if !event.exceptions.is_empty() {
                pending_trap = Some(event);
                continue;
            }
            let saw_terminal_tohost_write = event
                .memory_writes
                .iter()
                .filter(|write| write.address == tohost_address)
                .map(|write| write.value)
                .inspect(|value| tohost_exit_values.push(*value))
                .any(|value| value != 0);
            if saw_terminal_tohost_write {
                // The tohost store is itself an architectural terminal event.
                // Deliver it before stopping so `Completed` really means the
                // stream includes every retirement and architectural byte
                // write through the harness completion marker.
                match emit_streamed_dynamic_event(
                    &event,
                    &tracers,
                    strict_typed_mapping,
                    &mut legacy_sequences,
                    emit,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        early_terminate = true;
                        break 'line_loop;
                    }
                    Err(message) => {
                        fail_stream(message, &mut child, emit);
                        break 'line_loop;
                    }
                }
                normal_exit_observed = true;
                break 'line_loop;
            }
            let keep = match emit_streamed_dynamic_event(
                &event,
                &tracers,
                strict_typed_mapping,
                &mut legacy_sequences,
                emit,
            ) {
                Ok(keep) => keep,
                Err(message) => {
                    fail_stream(message, &mut child, emit);
                    break 'line_loop;
                }
            };
            if !keep {
                early_terminate = true;
                break 'line_loop;
            }
        }

        if !parse_failed.get()
            && !early_terminate
            && debug_controller_error.is_none()
            && let Some(trap) = pending_trap.take()
        {
            match emit_streamed_dynamic_event(
                &trap,
                &tracers,
                strict_typed_mapping,
                &mut legacy_sequences,
                emit,
            ) {
                Ok(true) => {}
                Ok(false) => early_terminate = true,
                Err(message) => fail_stream(message, &mut child, emit),
            }
        }

        if let Some(error) = debug_controller_error {
            drop(stderr_rx);
            let cleanup = terminate_and_reap_spike(&mut child);
            let stdout_bytes = if cleanup.is_ok() {
                stdout_handle.join().unwrap_or_default()
            } else {
                Vec::new()
            };
            if cleanup.is_ok()
                && let Ok(Ok(joined_stderr_lines)) = stderr_handle.join()
                && joined_stderr_lines.len() > stderr_lines.len()
            {
                stderr_lines = joined_stderr_lines;
            }
            let _ = fs::write(run_dir.join("spike_stdout.log"), stdout_bytes);
            let _ = fs::write(run_dir.join("spike_stderr.log"), stderr_lines.join("\n"));
            let error = match cleanup {
                Ok(_) => riscv_fuzz_plugin_api::ImplExecutionError::from(
                    SpikeError::DebugController(error),
                ),
                Err(cleanup_error) => riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                    "{error}; failed to clean up Spike: {cleanup_error}"
                )),
            };
            emit(InstructionEvent::Failed { error });
            return;
        }

        if parse_failed.get() {
            drop(stderr_rx);
            if let Err(error) = terminate_and_reap_spike(&mut child) {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                        "failed to clean up Spike after a trace parse error: {error}"
                    )),
                });
                return;
            }
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            let _ = finish_dret_debug_controller(&mut debug_controller_handle);
            return;
        }

        if early_terminate {
            drop(stderr_rx);
            if let Err(error) = terminate_and_reap_spike(&mut child) {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                        "failed to clean up Spike after early termination: {error}"
                    )),
                });
                return;
            }
            let stdout_bytes = stdout_handle.join().unwrap_or_default();
            if let Ok(Ok(joined_stderr_lines)) = stderr_handle.join()
                && joined_stderr_lines.len() > stderr_lines.len()
            {
                stderr_lines = joined_stderr_lines;
            }
            // Keep the cancellation path observable without changing its
            // callback/kill semantics.  This is intentionally best effort:
            // an artifact write failure must not turn a confirmed diff stop
            // into a provider execution failure.
            let _ = persist_streaming_early_stop_artifacts(&run_dir, &stdout_bytes, &stderr_lines);
            let _ = finish_dret_debug_controller(&mut debug_controller_handle);
            return;
        }

        // A non-zero `tohost` write is the harness completion marker (1 means
        // success; other values are validated as harness failures below). We
        // intentionally killed Spike immediately after emitting that event,
        // so its SIGKILL status is expected and must not be reported as a
        // provider process failure. No post-completion spin is part of the
        // diff.
        if normal_exit_observed {
            drop(stderr_rx);
            let child_wait_result = terminate_and_reap_spike(&mut child);
            if let Err(error) = &child_wait_result {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                        "failed to stop Spike after tohost completion: {error}"
                    )),
                });
                return;
            }
            let stdout_result = stdout_handle.join();
            let stderr_result = stderr_handle.join();
            let mut reader_error = None;
            let stdout_bytes = match stdout_result {
                Ok(bytes) => bytes,
                Err(_) => {
                    reader_error = Some("Spike stdout reader panicked".to_string());
                    Vec::new()
                }
            };
            match stderr_result {
                Ok(Ok(joined_stderr_lines)) => {
                    if joined_stderr_lines.len() > stderr_lines.len() {
                        stderr_lines = joined_stderr_lines;
                    }
                }
                Ok(Err(error)) => {
                    reader_error = Some(format!("Spike stderr reader failed: {error}"));
                }
                Err(_) => {
                    reader_error = Some("Spike stderr reader panicked".to_string());
                }
            }
            let _ = fs::write(run_dir.join("spike_stdout.log"), &stdout_bytes);
            let _ = fs::write(run_dir.join("spike_stderr.log"), stderr_lines.join("\n"));
            if let Err(error) = finish_dret_debug_controller(&mut debug_controller_handle) {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(
                        SpikeError::DebugController(error),
                    ),
                });
                return;
            }
            if let Some(error) = reader_error {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(error),
                });
                return;
            }
            if let Err(error) = child_wait_result {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                        "failed to wait for Spike after tohost completion: {error}"
                    )),
                });
                return;
            }
            if let Err(error) = validate_tohost_exit_values(tohost_exit_values) {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::from(error),
                });
                return;
            }
            emit(InstructionEvent::Completed {
                perf: PerfMetrics {
                    global_cycles: parse_global_cycles_from_text(&String::from_utf8_lossy(
                        &stdout_bytes,
                    )),
                    ..Default::default()
                },
            });
            return;
        }

        if let Some(limit) = timed_out_limit {
            drop(stderr_rx);
            if let Err(error) = terminate_and_reap_spike(&mut child) {
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(format!(
                        "Spike timed out after {limit:?} and cleanup failed: {error}"
                    )),
                });
                return;
            }
            let stdout_bytes = stdout_handle.join().unwrap_or_default();
            if let Ok(Ok(joined_stderr_lines)) = stderr_handle.join()
                && joined_stderr_lines.len() > stderr_lines.len()
            {
                stderr_lines = joined_stderr_lines;
            }
            let stdout_path = run_dir.join("spike_stdout.log");
            let stderr_path = run_dir.join("spike_stderr.log");
            let _ = fs::write(&stdout_path, &stdout_bytes);
            let _ = fs::write(&stderr_path, stderr_lines.join("\n"));
            let _ = finish_dret_debug_controller(&mut debug_controller_handle);
            emit(InstructionEvent::Failed {
                error: riscv_fuzz_plugin_api::ImplExecutionError::from(ProcessError::TimedOut {
                    command: command_display.clone(),
                    timeout: limit,
                }),
            });
            return;
        }

        // Wait for process to exit.
        let status = match child.wait() {
            Ok(s) => s,
            Err(e) => {
                let cleanup = terminate_and_reap_spike(&mut child);
                if cleanup.is_ok() {
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                }
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                let message = match cleanup {
                    Ok(_) => e.to_string(),
                    Err(cleanup_error) => {
                        format!("{e}; failed to clean up Spike: {cleanup_error}")
                    }
                };
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(message),
                });
                return;
            }
        };

        let stdout_bytes = stdout_handle.join().unwrap_or_default();
        match stderr_handle.join() {
            Ok(Ok(joined_stderr_lines)) => {
                if joined_stderr_lines.len() > stderr_lines.len() {
                    stderr_lines = joined_stderr_lines;
                }
            }
            Ok(Err(e)) => {
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(e.to_string()),
                });
                return;
            }
            Err(_) => {
                let _ = finish_dret_debug_controller(&mut debug_controller_handle);
                emit(InstructionEvent::Failed {
                    error: riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                        "Spike stderr reader panicked".to_string(),
                    ),
                });
                return;
            }
        }
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();

        // Persist logs.
        let stdout_path = run_dir.join("spike_stdout.log");
        let stderr_path = run_dir.join("spike_stderr.log");
        let _ = fs::write(&stdout_path, &stdout_bytes);
        let _ = fs::write(&stderr_path, stderr_lines.join("\n"));

        if let Err(error) = finish_dret_debug_controller(&mut debug_controller_handle) {
            emit(InstructionEvent::Failed {
                error: riscv_fuzz_plugin_api::ImplExecutionError::from(
                    SpikeError::DebugController(error),
                ),
            });
            return;
        }

        if !status.success() {
            emit(InstructionEvent::Failed {
                error: riscv_fuzz_plugin_api::ImplExecutionError::from(
                    ProcessError::ProcessFailed {
                        command: command_display,
                        stderr: stderr_lines.join("\n"),
                    },
                ),
            });
            return;
        }

        if let Err(error) = validate_tohost_exit_values(tohost_exit_values) {
            emit(InstructionEvent::Failed {
                error: riscv_fuzz_plugin_api::ImplExecutionError::from(error),
            });
            return;
        }

        let perf = PerfMetrics {
            global_cycles: parse_global_cycles_from_text(&stdout),
            ..Default::default()
        };

        emit(InstructionEvent::Completed { perf });
    }

    /// Compile ELF and build per-hart `Tracer` objects without running Spike.
    fn compile_for_streaming(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
    ) -> Result<
        (
            SpikeRunResultCompileOnly,
            std::collections::HashMap<u32, Tracer>,
        ),
        SpikeError,
    > {
        self.ensure_work_dir(run_dir)?;
        let extensions = self.config.harness_extensions();
        let program = self.build_program(per_hart)?;
        let committed_source_path = run_dir.join("program.cx_prepared_source.s");
        let build = if let Some(prepared) = prepared {
            if prepared.image_path != Path::new("program.elf")
                || prepared.provider_handle != "spike-prepared-v1"
            {
                return Err(SpikeError::BuildElfError(
                    "prepared Spike handle or image path is invalid".into(),
                ));
            }
            let committed_source = fs::read_to_string(&committed_source_path)?;
            if committed_source != program {
                return Err(SpikeError::BuildElfError(
                    "typed request differs from the source committed by Spike prepare".into(),
                ));
            }
            let executable_file = run_dir.join("program.elf");
            let image_bytes = fs::read(&executable_file)?;
            if image_bytes.len() != prepared.image_size_bytes
                || spike_image_fingerprint(&image_bytes) != prepared.image_fingerprint
            {
                return Err(SpikeError::BuildElfError(
                    "prepared Spike ELF changed after the image barrier".into(),
                ));
            }
            riscv_fuzz_toolchain::build_elf::ElfBuildResult {
                assembly_file: run_dir.join("program.s"),
                object_file: run_dir.join("program.o"),
                executable_file,
                disassembly_file: run_dir.join("program.dump"),
            }
        } else {
            let asm_path = self.write_program(run_dir, &program)?;
            fs::write(&committed_source_path, &program)?;
            build_elf_with_extensions(&asm_path, &extensions, &self.config.linker_script()?)
                .map_err(|err| {
                    error!(
                        "Failed to build ELF for Spike streaming (asm={}, isa={:?}): {:#}",
                        asm_path.display(),
                        self.config.isa_base,
                        err
                    );
                    err
                })?
        };

        let hart_count = per_hart.len() as u32;
        self.validated_boot_arguments(&build, hart_count)?;
        let mut tracers = std::collections::HashMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let owned_labels = spike_section_labels_for_hart(hart_count, hart_id, hart_insts);
            let labels = owned_labels
                .iter()
                .map(|(start, end)| (start.as_str(), end.as_str()))
                .collect::<Vec<_>>();
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &build.disassembly_file,
                        &labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &build.disassembly_file,
                        &labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|e| {
                    SpikeError::from(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source: e,
                    })
                })?;
            tracers.insert(hart_id, tracer);
        }

        let total_lines: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();

        Ok((SpikeRunResultCompileOnly { build, total_lines }, tracers))
    }

    /// Compile a provider image and commit its exact bytes and per-hart
    /// source-to-physical instruction maps without starting Spike.
    pub fn prepare_for_streaming(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<PreparedExecution, SpikeError> {
        let (compiled, tracers) =
            self.compile_for_streaming(run_dir, per_hart, typed_sequences, None)?;
        let image_bytes = fs::read(&compiled.build.executable_file)?;
        let hart_manifests = tracers
            .into_iter()
            .map(|(hart_id, tracer)| {
                let mut sites = Vec::with_capacity(tracer.trace_inst_count());
                for source_ordinal in 0..tracer.trace_inst_count() {
                    let pcs = tracer.get_pcs_for_trace_inst(source_ordinal).ok_or_else(|| {
                        SpikeError::BuildElfError(format!(
                            "hart {hart_id} source ordinal {source_ordinal} has no linked PC"
                        ))
                    })?;
                    if pcs.is_empty() {
                        return Err(SpikeError::BuildElfError(format!(
                            "hart {hart_id} source ordinal {source_ordinal} has an empty ELF mapping"
                        )));
                    }
                    let first = tracer.instruction_for_pc(&pcs[0]).ok_or_else(|| {
                        SpikeError::BuildElfError(format!(
                            "hart {hart_id} source ordinal {source_ordinal} has no mapped source"
                        ))
                    })?;
                    let source_instruction = first
                        .source_instruction
                        .as_ref()
                        .or(first.parsed_disassembly.as_ref())
                        .map(ToString::to_string)
                        .ok_or_else(|| {
                            SpikeError::BuildElfError(format!(
                                "hart {hart_id} source ordinal {source_ordinal} is not typed"
                            ))
                        })?;
                    let mut physical_instructions = Vec::with_capacity(pcs.len());
                    for pc in pcs {
                        let (encoding, length_bytes) = tracer.encoding_for_pc(pc).ok_or_else(|| {
                            SpikeError::BuildElfError(format!(
                                "hart {hart_id} PC 0x{pc:x} has no final encoding"
                            ))
                        })?;
                        let decoded = tracer
                            .instruction_for_pc(pc)
                            .and_then(|instruction| instruction.parsed_disassembly.as_ref())
                            .map(ToString::to_string)
                            .ok_or_else(|| {
                                SpikeError::BuildElfError(format!(
                                    "hart {hart_id} PC 0x{pc:x} has no decoded final instruction"
                                ))
                            })?;
                        physical_instructions.push(PreparedPhysicalInstruction {
                            pc: *pc,
                            encoding,
                            length_bytes,
                            instruction: decoded,
                        });
                    }
                    sites.push(PreparedHartSite {
                        source_ordinal,
                        source_instruction,
                        physical_instructions,
                    });
                }
                Ok((hart_id, sites))
            })
            .collect::<Result<BTreeMap<_, _>, SpikeError>>()?;
        Ok(PreparedExecution {
            core_id: self.config.core_id.clone(),
            isa_base: self.config.isa_base,
            image_path: PathBuf::from("program.elf"),
            image_size_bytes: image_bytes.len(),
            image_fingerprint_algorithm: "fnv1a64_over_exact_file_bytes".into(),
            image_fingerprint: spike_image_fingerprint(&image_bytes),
            hart_manifests,
            provider_handle: "spike-prepared-v1".into(),
        })
    }
}

fn spike_image_fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// Minimal compile result used by streaming (no process output yet).
struct SpikeRunResultCompileOnly {
    build: riscv_fuzz_toolchain::build_elf::ElfBuildResult,
    total_lines: usize,
}

fn extract_perf_metrics_from_spike_trace(
    _isa_base: ISABase,
    _riscv_impl: String,
    _dump_path: &Path,
    _trace: &SpikeTrace,
    stdout: &str,
    _stderr: &str,
) -> PerfMetrics {
    PerfMetrics {
        global_cycles: parse_global_cycles_from_text(stdout),
        ..Default::default()
    }
}

/// Build ExecutionOutput from Spike trace
fn build_execution_output<T: SpikeTraceSource + ?Sized>(
    trace: &T,
    target_hart_id: u32,
    tracer: &Tracer,
) -> Result<HartExecutionOutput, SpikeError> {
    let dynamic_events = trace.dynamic_events();
    if !dynamic_events.is_empty() {
        let mut records = Vec::new();
        for event in dynamic_events
            .iter()
            .filter(|event| event.hart == target_hart_id)
        {
            // A per-hart tracer is intentionally scoped to that hart's ROI.
            // Framework commits outside it have no source identity and are not
            // part of differential output, just as in streaming execution.
            if let Some(traced) = tracer.instruction_for_pc(&event.pc)
                && traced.trace_inst_local_index.is_none()
            {
                if traced.source_instruction.is_some() {
                    return Err(SpikeError::BuildElfError(format!(
                        "Spike batch trace mapping missing trace instruction local index for hart={target_hart_id} pc=0x{:x}",
                        event.pc
                    )));
                }
            }
            records.push(dynamic_instruction_record(event));
        }
        return try_build_dynamic_hart_execution_output(tracer, target_hart_id, records).map_err(
            |error| {
                SpikeError::BuildElfError(format!(
                    "Spike batch trace contains an incomplete dynamic architectural stream: {error}"
                ))
            },
        );
    }

    // Compatibility path for callers and unit fixtures that construct the
    // legacy PC-indexed SpikeTrace directly.  Real parsed logs always use the
    // ordered dynamic path above.
    let trace = trace.summary();
    let observed_pcs = trace
        .register_writes
        .iter()
        .filter(|(_, writes)| writes.iter().any(|write| write.hart == target_hart_id))
        .map(|(pc, _)| *pc)
        .chain(
            trace
                .memory_writes
                .iter()
                .filter(|(_, writes)| writes.iter().any(|write| write.hart == target_hart_id))
                .map(|(pc, _)| *pc),
        )
        .chain(
            trace
                .exceptions
                .get(&target_hart_id)
                .into_iter()
                .flat_map(|per_hart| per_hart.keys().copied()),
        )
        .collect::<Vec<_>>();

    Ok(build_raw_hart_execution_output(
        tracer,
        target_hart_id,
        observed_pcs,
        |pc| {
            let mut regs = trace
                .register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .filter(|write| write.hart == target_hart_id)
                .map(|write| TraitRegisterValue {
                    name: write.register.clone(),
                    value: write.value,
                    observed_bits: write.observed_bits.clone(),
                })
                .collect::<Vec<_>>();
            regs.sort_by(|a, b| compare_register_names(&a.name, &b.name));
            regs
        },
        |pc| {
            let mut mems = trace
                .memory_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .filter(|write| write.hart == target_hart_id)
                .flat_map(store_bytes_from_write)
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            trace
                .exceptions
                .get(&target_hart_id)
                .and_then(|per_hart| per_hart.get(&pc))
                .filter(|event| !event.cause.contains("interrupt"))
                .map(|event| {
                    vec![{
                        let cause = normalized_exception_cause(event);
                        if cause.code == riscv_fuzz_plugin_api::UNKNOWN_EXCEPTION_CODE {
                            warn!(
                                "Spike: unknown exception cause '{}' at PC 0x{:x}",
                                event.cause, event.pc
                            );
                        }
                        cause
                    }]
                })
                .unwrap_or_default()
        },
        |_pc| InstructionTiming::default(),
    ))
}

fn dynamic_instruction_record(event: &SpikeDynamicEvent) -> DynamicInstructionRecord {
    let mut register_writes = event
        .register_writes
        .iter()
        .map(|write| TraitRegisterValue {
            name: write.register.clone(),
            value: write.value,
            observed_bits: write.observed_bits.clone(),
        })
        .collect::<Vec<_>>();
    register_writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));

    let mut memory_writes = event
        .memory_writes
        .iter()
        .flat_map(store_bytes_from_write)
        .map(|(addr, value)| TraitMemValue { addr, value })
        .collect::<Vec<_>>();
    memory_writes.sort_by_key(|write| write.addr);

    let exceptions = event
        .exceptions
        .iter()
        .filter(|exception| !exception.cause.contains("interrupt"))
        .map(normalized_exception_cause)
        .collect();

    DynamicInstructionRecord {
        pc: event.pc,
        machine_encoding: event.machine_encoding,
        exceptions,
        register_writes,
        memory_writes,
        timing: InstructionTiming::default(),
    }
}

fn store_bytes_from_write(write: &MemoryWrite) -> Vec<(u64, u8)> {
    if write.width == 0 {
        return Vec::new();
    }

    let width = write.width.min(8);
    let data = write.value.to_le_bytes();
    (0..width)
        .map(|offset| (write.address + offset as u64, data[offset]))
        .collect()
}

fn spike_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
    instructions: &[String],
) -> Vec<(String, String)> {
    let mut labels = if harts > 1 {
        vec![(
            format!("cx_roi_begin_h{hart_id}:"),
            format!("cx_roi_end_h{hart_id}:"),
        )]
    } else {
        vec![(
            "testcase_code:".to_string(),
            "testcase_code_end:".to_string(),
        )]
    };

    // Instruction-fetch and Zcmt table-jump streams can place executable
    // bytes in the dedicated JVT output section. Include only the object
    // owned by this hart when its input stream actually contains a JVT push.
    if instructions
        .iter()
        .any(|line| line.trim().starts_with(".pushsection .text.riscv_fuzz_jvt"))
    {
        labels.push((
            format!("cx_jvt_begin_h{hart_id}:"),
            format!("cx_jvt_end_h{hart_id}:"),
        ));
    }
    labels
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

fn compiled_regex(lazy: &Lazy<Result<Regex, LogParseError>>) -> Result<&Regex, SpikeError> {
    match lazy.as_ref() {
        Ok(regex) => Ok(regex),
        Err(LogParseError::RegexCompilationFailed { pattern, source }) => {
            Err(SpikeError::from(LogParseError::RegexCompilationFailed {
                pattern: pattern.clone(),
                source: source.clone(),
            }))
        }
        Err(other) => Err(SpikeError::from(LogParseError::PatternMatchFailed {
            line: other.to_string(),
        })),
    }
}
