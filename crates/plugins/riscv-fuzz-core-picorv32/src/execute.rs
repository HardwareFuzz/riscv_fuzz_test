use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::{Captures, Regex};
use serde::Serialize;
use thiserror::Error;

use super::{
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    ConfigError, ElfError, ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics,
    ISABase, ImplExecutionError, InstructionTerminalKind, InstructionTiming, LogParseError,
    MemValue as TraitMemValue, ParseError, PerHartTypedSequences, PerfMetrics, PreparedExecution,
    ProcessError,
    RegisterValue as TraitRegisterValue, configure_command_process_group, kill_child_process_group,
    typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    tracer::{
        DynamicInstructionRecord, Tracer, build_dynamic_hart_execution_output,
        build_raw_hart_execution_output, disassembly_symbol_address,
        filter_per_hart_output_for_streaming_by_tracer,
    },
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const PICORV32_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_1C";
const PICORV32_COV_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_1C_COV";
const PICORV32_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_1C_COV_LIGHT";
const PICORV32_2C_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_2C";
const PICORV32_2C_COV_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_2C_COV";
const PICORV32_2C_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_PICORV32_RV32_2C_COV_LIGHT";

#[derive(Debug, Error)]
pub enum PicoRV32Error {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("PicoRV32 binary not found: {path}")]
    BinaryNotFound { path: String },

    #[error("PicoRV32 only supports RV32, got {isa_base}")]
    UnsupportedIsaBase { isa_base: String },

    #[error("PicoRV32 supports only 1 or 2 harts, got {hart_count}")]
    UnsupportedHartCount { hart_count: u32 },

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
}

impl From<PicoRV32Error> for ImplExecutionError {
    fn from(value: PicoRV32Error) -> Self {
        match value {
            PicoRV32Error::ProcessError(err) => err.into(),
            PicoRV32Error::LogParseError(err) => err.into(),
            PicoRV32Error::ParseError(err) => err.into(),
            PicoRV32Error::ElfError(err) => err.into(),
            PicoRV32Error::IoError(err) => err.into(),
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

/// PicoRV32 log register write record
#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub hart_id: u32,
    pub index: u8,
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub timing: InstructionTiming,
}

/// PicoRV32 log memory write record
#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub hart_id: u32,
    pub pc: u64,
    pub address: u64,
    pub value: u64,
    pub size: u8,
    pub bytes: Vec<(u64, u8)>,
    pub timing: InstructionTiming,
}

/// PicoRV32 log exception record
#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub hart_id: u32,
    pub cause: String,
    pub pc: u64,
    pub mcause: Option<u64>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct TerminalRecord {
    pub pc: u64,
    pub timing: InstructionTiming,
    pub register_writes: Vec<TraitRegisterValue>,
    pub memory_writes: Vec<TraitMemValue>,
    pub exceptions: Vec<ExceptionCause>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PicoRV32HartState {
    /// CX Trace V2 architectural terminal records in dynamic trace order.
    pub terminal_records: Vec<TerminalRecord>,
    // HashMap<PC, HashMap<register_name, RegisterWrite>> - deduplicates by PC + register
    pub register_writes: HashMap<u64, HashMap<String, RegisterWrite>>,
    // HashMap<PC, HashMap<address, MemoryWrite>> - deduplicates by PC + address
    pub memory_writes: HashMap<u64, HashMap<u64, MemoryWrite>>,
    // HashMap<PC, ExceptionEvent> - deduplicates by PC
    pub exceptions: HashMap<u64, ExceptionEvent>,
    // HashMap<PC, InstructionTiming> - latest timing captured for that PC
    pub instruction_timings: HashMap<u64, InstructionTiming>,
}

/// PicoRV32 log parsing result
/// Uses per-hart state to keep same-PC events from different harts distinct.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PicoRV32Trace {
    pub per_hart: BTreeMap<u32, PicoRV32HartState>,
}

impl PicoRV32Trace {
    fn hart_state(&self, hart_id: u32) -> Option<&PicoRV32HartState> {
        self.per_hart.get(&hart_id)
    }

    fn hart_state_mut(&mut self, hart_id: u32) -> &mut PicoRV32HartState {
        self.per_hart.entry(hart_id).or_default()
    }

    fn has_content(&self) -> bool {
        self.per_hart.values().any(|hart| {
            !hart.terminal_records.is_empty()
                || !hart.register_writes.is_empty()
                || !hart.memory_writes.is_empty()
                || !hart.exceptions.is_empty()
                || !hart.instruction_timings.is_empty()
        })
    }

    fn max_cycle_for_hart(&self, hart_id: u32) -> Option<u64> {
        let hart = self.hart_state(hart_id)?;
        hart.terminal_records
            .iter()
            .map(|record| &record.timing)
            .chain(hart.instruction_timings.values())
            .filter_map(|timing| timing.clk_start.or(timing.clk_end))
            .max()
    }
}

/// PicoRV32 compile and execute configuration
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub emulator_args: Vec<String>,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            emulator_args: vec!["+verbose".to_string()],
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
        }
    }

    fn picorv32_path(&self, hart_count: u32) -> Result<PathBuf, PicoRV32Error> {
        let cov_mode = self.coverage_mode;

        let env_var = match (hart_count, cov_mode) {
            (1, coverage::CoverageMode::Off) => PICORV32_BINARY_ENV,
            (1, coverage::CoverageMode::Full) => PICORV32_COV_BINARY_ENV,
            (1, coverage::CoverageMode::Light) => PICORV32_COV_LIGHT_BINARY_ENV,
            (2, coverage::CoverageMode::Off) => PICORV32_2C_BINARY_ENV,
            (2, coverage::CoverageMode::Full) => PICORV32_2C_COV_BINARY_ENV,
            (2, coverage::CoverageMode::Light) => PICORV32_2C_COV_LIGHT_BINARY_ENV,
            _ => return Err(PicoRV32Error::UnsupportedHartCount { hart_count }),
        };

        let path = env::var(env_var).map_err(|_| PicoRV32Error::EnvVarNotSet {
            var: env_var.to_string(),
        })?;

        if path.is_empty() {
            return Err(PicoRV32Error::EnvVarNotSet {
                var: env_var.to_string(),
            });
        }

        let path_buf = PathBuf::from(&path);
        if !path_buf.exists() {
            return Err(PicoRV32Error::BinaryNotFound {
                path: path_buf.display().to_string(),
            });
        }

        Ok(path_buf)
    }
}

/// PicoRV32 executor
#[derive(Debug)]
pub struct PicoRV32Executor {
    config: ExecutorConfig,
}

impl PicoRV32Executor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// Compile testcase instructions and execute PicoRV32 simulator
    pub fn compile_and_run_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<PicoRV32RunResult, PicoRV32Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Starting PicoRV32 compile-and-run with {} testcase instructions in {}",
            total_insts,
            run_dir.display()
        );
        self.ensure_work_dir(run_dir)?;

        let extensions = isa_profiles()
            .for_isa(self.config.isa_base)
            .extensions
            .clone();
        let hart_count = per_hart.len() as u32;
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(run_dir, &program)?;
        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        info!("ELF build completed at {}", build.executable_file.display());

        let output = self.run_picorv32(run_dir, &build, hart_count)?;
        info!("PicoRV32 finished with status {:?}", output.status.code());

        Ok(output)
    }

    /// Compile testcase instructions and execute PicoRV32 simulator
    pub fn compile_and_run(
        &self,
        per_hart: PerHartAsm<'_>,
    ) -> Result<PicoRV32RunResult, PicoRV32Error> {
        self.compile_and_run_with_dir(&self.config.work_dir, per_hart)
    }

    /// Only execute compilation, return build artifact
    pub fn compile(&self, per_hart: PerHartAsm<'_>) -> Result<ElfBuildResult, PicoRV32Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Compiling PicoRV32 program with {} testcase instructions",
            total_insts
        );
        self.ensure_work_dir(&self.config.work_dir)?;

        let extensions = isa_profiles()
            .for_isa(self.config.isa_base)
            .extensions
            .clone();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(&self.config.work_dir, &program)?;

        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        info!(
            "PicoRV32 compilation finished: {}",
            build.executable_file.display()
        );
        Ok(build)
    }

    fn ensure_work_dir(&self, dir: &Path) -> Result<(), PicoRV32Error> {
        if dir.exists() {
            return Ok(());
        }
        fs::create_dir_all(dir).map_err(PicoRV32Error::from)
    }

    fn write_program(&self, dir: &Path, program: &str) -> Result<PathBuf, PicoRV32Error> {
        let asm_path = dir.join("program.S");
        fs::write(&asm_path, program)?;
        debug!("Assembly written to {}", asm_path.display());
        Ok(asm_path)
    }

    fn build_program(&self, per_hart: PerHartAsm<'_>) -> Result<String, PicoRV32Error> {
        Ok(build_asm(per_hart, self.config.isa_base)?)
    }

    fn run_picorv32(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        hart_count: u32,
    ) -> Result<PicoRV32RunResult, PicoRV32Error> {
        let picorv32_path = self.config.picorv32_path(hart_count)?;
        if !is_command_available(&picorv32_path) {
            return Err(PicoRV32Error::BinaryNotFound {
                path: picorv32_path.display().to_string(),
            });
        }

        info!("Launching PicoRV32 emulator: {}", picorv32_path.display());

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

        let mut cmd = Command::new(&picorv32_path);
        let mut args = self.config.emulator_args.clone();
        if let Some(ref cov) = coverage_path {
            args.push(format!("+covfile={}", cov.display()));
        }
        cmd.args(&args);
        cmd.arg(&build.executable_file);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let command_display = format!("{:?}", cmd);
        debug!("PicoRV32 command line: {}", command_display);

        let mut child = cmd.spawn().map_err(|err| {
            PicoRV32Error::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: err,
            })
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture PicoRV32 stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture PicoRV32 stderr"))?;

        let (progress_tx, progress_rx) = std::sync::mpsc::channel::<()>();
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
            let mut chunk = [0u8; 4096];
            loop {
                let read = reader.read(&mut chunk)?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&chunk[..read]);
                let _ = stderr_progress_tx.send(());
            }
            Ok(buffer)
        });
        drop(progress_tx);

        let timeout = self.config.timeout;
        let mut last_progress_at = Some(Instant::now());
        let mut timed_out = false;
        let status = loop {
            while progress_rx.try_recv().is_ok() {
                last_progress_at = Some(Instant::now());
            }
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if let Some(limit) = timeout
                && last_progress_at.is_some_and(|last| last.elapsed() >= limit)
            {
                timed_out = true;
                let _ = child.kill();
                break child.wait()?;
            }
            thread::sleep(Duration::from_millis(50));
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| io::Error::other("stdout reader panicked"))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| io::Error::other("stderr reader panicked"))??;

        let stdout_path = run_dir.join("picorv32_stdout.log");
        let stderr_path = run_dir.join("picorv32_stderr.log");
        fs::write(&stdout_path, &stdout_bytes).map_err(PicoRV32Error::from)?;
        fs::write(&stderr_path, &stderr_bytes).map_err(PicoRV32Error::from)?;

        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();

        if timed_out {
            if let Some(limit) = timeout {
                error!("PicoRV32 execution timed out after {:?}", limit);
                return Err(PicoRV32Error::from(ProcessError::TimedOut {
                    command: command_display,
                    timeout: limit,
                }));
            } else {
                unreachable!("timed_out implies timeout was set");
            }
        }

        if !status.success() {
            error!("PicoRV32 exited with status {:?}", status.code());
            return Err(PicoRV32Error::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr,
            }));
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(PicoRV32Error::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    PicoRV32Error::from(ProcessError::ProcessFailed {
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

        info!("PicoRV32 finished with status {:?}", status.code());

        Ok(PicoRV32RunResult {
            build: build.clone(),
            status,
            stdout,
            stderr,
            stdout_path,
            stderr_path,
        })
    }
}

fn decode_picorv32_mcause(raw: &str, _instr: Option<u32>) -> Option<u64> {
    parse_cause_hex(raw)
}

fn is_generic_trap_cause(cause: &str) -> bool {
    matches!(cause, "TRAP" | "INTERRUPT_TRAP")
}

fn preferred_exception_timing(
    preferred: &InstructionTiming,
    fallback: &InstructionTiming,
) -> InstructionTiming {
    if preferred.is_recorded() {
        preferred.clone()
    } else {
        fallback.clone()
    }
}

fn merge_timing_if_missing(existing: &mut InstructionTiming, candidate: &InstructionTiming) {
    if !existing.is_recorded() && candidate.is_recorded() {
        *existing = candidate.clone();
    }
}

fn insert_exception(
    exceptions: &mut HashMap<u64, ExceptionEvent>,
    event: ExceptionEvent,
) -> Result<(), PicoRV32Error> {
    if let Some(previous) = exceptions.get_mut(&event.pc) {
        if previous.cause == event.cause && previous.mcause == event.mcause {
            merge_timing_if_missing(&mut previous.timing, &event.timing);
            return Ok(());
        }

        if is_generic_trap_cause(&previous.cause) != is_generic_trap_cause(&event.cause) {
            if is_generic_trap_cause(&previous.cause) && !is_generic_trap_cause(&event.cause) {
                let timing = preferred_exception_timing(&event.timing, &previous.timing);
                *previous = ExceptionEvent { timing, ..event };
            } else if !previous.timing.is_recorded() && event.timing.is_recorded() {
                previous.timing = event.timing;
            }
            return Ok(());
        }

        return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
            line: format!(
                "conflicting PicoRV32 exception at pc=0x{:x}: {} / {:?} vs {} / {:?}",
                event.pc, previous.cause, previous.mcause, event.cause, event.mcause
            ),
        }));
    }
    exceptions.insert(event.pc, event);
    Ok(())
}

fn parse_optional_hart_id_from_text(text: &str) -> Result<Option<u32>, PicoRV32Error> {
    static HART_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(r"\bhart\s*=\s*(?P<hart>\d+)"));
    let hart_re = compiled_regex(&HART_RE, r"\bhart\s*=\s*(?P<hart>\d+)")?;
    let Some(cap) = hart_re.captures(text) else {
        return Ok(None);
    };
    let raw = capture_group(&cap, "hart", text)?;
    parse_u32(raw).map(Some)
}

fn parse_hart_id_from_text_with_fallback(
    text: &str,
    missing_hart_fallback: Option<u32>,
) -> Result<u32, PicoRV32Error> {
    if let Some(hart_id) = parse_optional_hart_id_from_text(text)? {
        return Ok(hart_id);
    }
    missing_hart_fallback.ok_or_else(|| {
        PicoRV32Error::from(LogParseError::MissingCaptureGroup {
            group: "hart".to_string(),
            line: text.to_string(),
        })
    })
}

fn is_picorv32_irq_q_register(index: u8) -> bool {
    // PicoRV32's optional IRQ extension exposes q0-q3 through internal register-file
    // slots 32-35. Provider verbose logs print those slots as x32-x35 even though they
    // are not architectural RISC-V integer registers and must not enter differential
    // architectural state.
    (32..=35).contains(&index)
}

/// PicoRV32 prints these diagnostics from its `CATCH_MISALIGN` debug hook as
/// soon as it sees an unaligned data request.  With bus-error IRQs enabled the
/// hook can run while the request is still completed and the RVFI row is a
/// normal architectural commit.  In that configuration the line is an
/// advisory observation, not an exception witness.  Keep instruction fetch
/// diagnostics out of this set: an instruction-address misalignment is an
/// architectural trap when it is reported alongside a committed RVFI row.
fn is_picorv32_advisory_misaligned_data_cause(cause: &str) -> bool {
    matches!(
        cause,
        "MISALIGNED_BYTE" | "MISALIGNED_HALFWORD" | "MISALIGNED_WORD" | "MISALIGNED_DWORD"
    )
}

/// PicoRV32 execution result
#[derive(Debug)]
pub struct PicoRV32RunResult {
    pub build: ElfBuildResult,
    pub status: ExitStatus,
    pub stdout: String,
    pub stderr: String,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
}

/// Parse PicoRV32 log from buffered reader
/// Uses HashMap-based intermediate storage similar to Spike for automatic deduplication
fn parse_picorv32_log<R: BufRead>(mut reader: R) -> Result<PicoRV32Trace, PicoRV32Error> {
    let reg_write_re = compiled_regex(&REG_WRITE_RE, REG_WRITE_PATTERN)?;
    let mem_write_re = compiled_regex(&MEM_WRITE_RE, MEM_WRITE_PATTERN)?;
    let exc_addr_re = compiled_regex(&EXC_ADDR_RE, EXC_ADDR_PATTERN)?;
    let exc_re = compiled_regex(&EXC_RE, EXC_PATTERN)?;
    let trap_re = compiled_regex(&TRAP_RE, TRAP_PATTERN)?;
    let rvfi_re = compiled_regex(&RVFI_RE, RVFI_PATTERN)?;

    // REG_WRITE: x8  <= 0x12345678  (PC=0x70 INSN=0x67840413)
    const REG_WRITE_PATTERN: &str = r"^REG_WRITE:\s+(?:hart=\d+\s+)?x(?P<reg>\d+)\s+<=\s+0x(?P<val>[0-9a-fA-F]+)\s+\(PC=0x(?P<pc>[0-9a-fA-F]+)\s+INSN=0x(?P<instr>[0-9a-fA-F]+)\s*\)";
    static REG_WRITE_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(REG_WRITE_PATTERN));

    // MEM_WRITE: ADDR=0x20000000 DATA=0x075bcd15 SIZE=4 (PC=0x000000ae INSN=0x00532023)
    const MEM_WRITE_PATTERN: &str = r"^MEM_WRITE:\s+(?:hart=\d+\s+)?ADDR=0x(?P<addr>[0-9a-fA-F]+)\s+DATA=0x(?P<data>[0-9a-fA-F]+)\s+SIZE=(?P<size>\d+)\s+\(PC=0x(?P<pc>[0-9a-fA-F]+)\s+INSN=0x(?P<instr>[0-9a-fA-F]+)\s*\)";
    static MEM_WRITE_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(MEM_WRITE_PATTERN));

    // EXCEPTION: MISALIGNED_WORD ADDR=0x00000001 (PC=0x00000082 INSN=0x00092983)
    const EXC_ADDR_PATTERN: &str = r"^EXCEPTION:\s+(?:hart=\d+\s+)?(?P<cause>\w+)\s+ADDR=0x(?P<addr>[0-9a-fA-F]+)\s+\(PC=0x(?P<pc>[0-9a-fA-F]+)(?:\s+INSN=0x(?P<instr>[0-9a-fA-F]+))?\)";
    static EXC_ADDR_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(EXC_ADDR_PATTERN));

    // EXCEPTION: MISALIGNED_INSTRUCTION (PC=0x00000001)
    // EXCEPTION: EBREAK/UNSUPPORTED (PC=0x00000070 INSN=0x00009002)
    const EXC_PATTERN: &str = r"^EXCEPTION:\s+(?:hart=\d+\s+)?(?P<cause>[\w/]+)\s+\(PC=0x(?P<pc>[0-9a-fA-F]+)(?:\s+INSN=0x(?P<instr>[0-9a-fA-F]+))?\)";
    static EXC_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(EXC_PATTERN));

    // TRAP: Entering trap state (PC=0x000000b8 INSN=0x00009002)
    const TRAP_PATTERN: &str = r"^TRAP:\s+(?:hart=\d+\s+)?Entering trap state\s+\(PC=0x(?P<pc>[0-9a-fA-F]+)\s+INSN=0x(?P<instr>[0-9a-fA-F]+)\)";
    static TRAP_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(TRAP_PATTERN));

    const RVFI_PATTERN: &str = r"^RVFI:\s+hart=(?P<hart>\d+)\s+pc=0x(?P<pc>[0-9a-fA-F]+)\s+insn=0x(?P<insn>[0-9a-fA-F]+)\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+)(?:\s+token=(?P<token>\d+)\s+term_seq=(?P<term_seq>\d+)\s+instret_seq=(?P<instret_seq>\d+)\s+retired=(?P<retired>[01])\s+trap=(?P<v2_trap>[01])\s+intr=(?P<v2_intr>[01])\s+start_kind=backend_alloc\s+end_kind=(?P<end_kind>arch_commit|precise_trap))?(?:\s+rd=(?P<rd>x\d+)\s+rd_wdata=0x(?P<rd_wdata>[0-9a-fA-F]+))?(?:\s+memw_addr=0x(?P<memw_addr>[0-9a-fA-F]+)\s+memw_data=0x(?P<memw_data>[0-9a-fA-F]+)\s+memw_mask=0x(?P<memw_mask>[0-9a-fA-F]+))?(?:\s+memr_addr=0x(?P<memr_addr>[0-9a-fA-F]+)\s+memr_data=0x(?P<memr_data>[0-9a-fA-F]+)\s+memr_mask=0x(?P<memr_mask>[0-9a-fA-F]+))?(?:\s+trap=(?P<trap>[01])\s+intr=(?P<intr>[01]))?(?:\s+terminal_interrupt_context=\d+)?$";
    static RVFI_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(RVFI_PATTERN));

    let mut text = String::new();
    reader
        .read_to_string(&mut text)
        .map_err(PicoRV32Error::from)?;
    let multi_hart_rvfi = text.lines().any(|line| line.contains("RVFI: hart=1"));
    let mut v2_harts = BTreeSet::new();
    let mut rvfi_pcs_by_hart = BTreeMap::<u32, BTreeSet<u64>>::new();
    for segment in text.split(['\n', '\r']) {
        let trimmed = segment.trim();
        let candidate = if let Some(index) = trimmed.find("RVFI: hart=") {
            &trimmed[index..]
        } else {
            continue;
        };
        let Some(cap) = rvfi_re.captures(candidate) else {
            continue;
        };
        let hart_id = parse_u32(capture_group(&cap, "hart", candidate)?)?;
        let pc = parse_hex_u64(capture_group(&cap, "pc", candidate)?)?;
        rvfi_pcs_by_hart.entry(hart_id).or_default().insert(pc);
        if cap.name("token").is_some() {
            v2_harts.insert(hart_id);
        }
    }

    let mut trace = PicoRV32Trace::default();
    let mut legacy_term_seq_by_hart = BTreeMap::<u32, u64>::new();
    let mut legacy_instret_seq_by_hart = BTreeMap::<u32, u64>::new();
    // Verbose synchronous-exception rows are emitted before the faulting
    // instruction's RVFI terminal. Bind them only to the next terminal in
    // that hart, never to a final PC-keyed map which can conflate loop visits.
    let mut pending_exception_witness = BTreeMap::<u32, (usize, u64, u32, String, String)>::new();

    for line in text.lines() {
        let line = line.to_string();

        for segment in line.split('\r') {
            let trimmed = segment.trim();
            if trimmed.is_empty() {
                continue;
            }
            let trimmed = if let Some(index) = trimmed.find("RVFI: hart=") {
                &trimmed[index..]
            } else {
                trimmed
            };
            let is_rvfi = rvfi_re.is_match(trimmed);
            if multi_hart_rvfi && !is_rvfi && parse_optional_hart_id_from_text(trimmed)?.is_none() {
                continue;
            }
            let hart_id = parse_hart_id_from_text_with_fallback(
                trimmed,
                if multi_hart_rvfi && !is_rvfi {
                    None
                } else {
                    Some(0)
                },
            )?;
            let hart = trace.hart_state_mut(hart_id);

            if !is_rvfi {
                if let Some(cap) = exc_addr_re
                    .captures(trimmed)
                    .or_else(|| exc_re.captures(trimmed))
                {
                    let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                    if let Some(raw_insn) = cap.name("instr")
                        && rvfi_pcs_by_hart
                            .get(&hart_id)
                            .is_some_and(|pcs| pcs.contains(&pc))
                    {
                        let insn = parse_hex_u32(raw_insn.as_str())?;
                        let cause = capture_group(&cap, "cause", trimmed)?.to_string();
                        let witness = (
                            hart.terminal_records.len(),
                            pc,
                            insn,
                            cause,
                            trimmed.to_string(),
                        );
                        if let Some(previous) = pending_exception_witness.get(&hart_id)
                            && (previous.0, previous.1, previous.2) != (witness.0, pc, insn)
                        {
                            return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                                line: format!(
                                    "[COMPARISON_EVIDENCE] PicoRV32 hart={hart_id}: multiple exception witnesses before one RVFI terminal: {} / {trimmed}",
                                    previous.4,
                                ),
                            }));
                        }
                        pending_exception_witness.insert(hart_id, witness);
                    }
                }
            }

            if let Some(cap) = rvfi_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                let insn = parse_hex_u32(capture_group(&cap, "insn", trimmed)?)?;
                let clk_start = parse_u64(capture_group(&cap, "clk_start", trimmed)?)?;
                let clk_end = parse_u64(capture_group(&cap, "clk_end", trimmed)?)?;
                let clk_span = parse_u64(capture_group(&cap, "clk_span", trimmed)?)?;
                let (timing, trap, intr) = if cap.name("token").is_some() {
                    let token = parse_u64(capture_group(&cap, "token", trimmed)?)?;
                    let term_seq = parse_u64(capture_group(&cap, "term_seq", trimmed)?)?;
                    let instret_seq = parse_u64(capture_group(&cap, "instret_seq", trimmed)?)?;
                    let retired = parse_u32(capture_group(&cap, "retired", trimmed)?)? != 0;
                    let trap = parse_u32(capture_group(&cap, "v2_trap", trimmed)?)?;
                    let intr = parse_u32(capture_group(&cap, "v2_intr", trimmed)?)?;
                    let terminal_kind = match capture_group(&cap, "end_kind", trimmed)? {
                        "arch_commit" if retired && trap == 0 => {
                            InstructionTerminalKind::ArchCommit
                        }
                        "precise_trap" if !retired && trap != 0 => {
                            InstructionTerminalKind::PreciseTrap
                        }
                        _ => {
                            return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                                line: trimmed.to_string(),
                            }));
                        }
                    };
                    (
                        InstructionTiming::new_v2(
                            clk_start,
                            clk_end,
                            token,
                            term_seq,
                            retired.then_some(instret_seq),
                            0,
                            terminal_kind,
                        ),
                        trap,
                        intr,
                    )
                } else {
                    let trap = cap
                        .name("trap")
                        .map(|value| parse_u32(value.as_str()))
                        .transpose()?
                        .unwrap_or(0);
                    let intr = cap
                        .name("intr")
                        .map(|value| parse_u32(value.as_str()))
                        .transpose()?
                        .unwrap_or(0);
                    let term_seq = legacy_term_seq_by_hart.entry(hart_id).or_default();
                    let token = *term_seq;
                    let current_term_seq = *term_seq;
                    *term_seq = term_seq.checked_add(1).ok_or_else(|| {
                        PicoRV32Error::from(LogParseError::InvalidLineFormat {
                            line: format!(
                                "legacy PicoRV32 RVFI term_seq overflow for hart {hart_id}"
                            ),
                        })
                    })?;
                    let terminal_kind = if trap == 0 {
                        InstructionTerminalKind::ArchCommit
                    } else {
                        InstructionTerminalKind::PreciseTrap
                    };
                    let instret_seq = if terminal_kind == InstructionTerminalKind::ArchCommit {
                        let instret_seq = legacy_instret_seq_by_hart.entry(hart_id).or_default();
                        let current = *instret_seq;
                        *instret_seq = instret_seq.checked_add(1).ok_or_else(|| {
                            PicoRV32Error::from(LogParseError::InvalidLineFormat {
                                line: format!(
                                    "legacy PicoRV32 RVFI instret_seq overflow for hart {hart_id}"
                                ),
                            })
                        })?;
                        Some(current)
                    } else {
                        None
                    };
                    (
                        // Legacy PicoRV32 RVFI rows are already emitted once
                        // per ordered terminal event, but predate explicit CX
                        // Trace V2 tokens.  Give those dynamic rows stable
                        // per-hart identities so repeated polling PCs remain
                        // distinct and pass the same output invariants as
                        // native tokenized rows.
                        InstructionTiming::new_v2(
                            clk_start,
                            clk_end,
                            token,
                            current_term_seq,
                            instret_seq,
                            0,
                            terminal_kind,
                        ),
                        trap,
                        intr,
                    )
                };
                if timing.clk_span != Some(clk_span) || !timing.is_consistent() {
                    return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                        line: format!("inconsistent PicoRV32 CX Trace V2 timing: {trimmed}"),
                    }));
                }
                if let Some((ordinal, fault_pc, fault_insn, cause, witness)) =
                    pending_exception_witness.remove(&hart_id)
                {
                    if ordinal != hart.terminal_records.len()
                        || fault_pc != pc
                        || fault_insn != insn
                    {
                        return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                            line: format!(
                                "[COMPARISON_EVIDENCE] PicoRV32 hart={hart_id}: exception witness cannot bind to next dynamic RVFI terminal ordinal={ordinal} pc=0x{pc:x} token={:?}; witness={witness}; terminal={trimmed}",
                                timing.token,
                            ),
                        }));
                    }
                    if trap == 0 && !is_picorv32_advisory_misaligned_data_cause(&cause) {
                        return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                            line: format!(
                                "[COMPARISON_EVIDENCE] PicoRV32 hart={hart_id} ordinal={ordinal} pc=0x{pc:x} token={:?} term_seq={:?}: explicit exception conflicts with normal RVFI commit; witness={witness}; terminal={trimmed}",
                                timing.token, timing.term_seq,
                            ),
                        }));
                    }
                }
                hart.instruction_timings.insert(pc, timing.clone());

                let mut terminal_register_writes = Vec::new();
                let mut terminal_memory_writes = Vec::new();
                let mut terminal_exceptions = Vec::new();

                if let (Some(reg_name), Some(value_match)) = (cap.name("rd"), cap.name("rd_wdata"))
                {
                    let register_name = reg_name.as_str().to_string();
                    let reg_index = register_name
                        .strip_prefix('x')
                        .ok_or_else(|| {
                            PicoRV32Error::from(ParseError::ValueParseError {
                                text: register_name.clone(),
                            })
                        })?
                        .parse::<u8>()
                        .map_err(|source| {
                            PicoRV32Error::from(ParseError::IntParseError {
                                value: register_name.clone(),
                                source,
                            })
                        })?;
                    let value = parse_hex_u64(value_match.as_str())?;
                    if !is_picorv32_irq_q_register(reg_index) {
                        terminal_register_writes.push(TraitRegisterValue {
                            name: register_name.clone(),
                            value: u128::from(value),
                            observed_bits: None,
                        });
                        let writes = hart.register_writes.entry(pc).or_insert_with(HashMap::new);
                        writes.insert(
                            register_name.clone(),
                            RegisterWrite {
                                hart_id,
                                index: reg_index,
                                pc,
                                register: register_name,
                                value,
                                timing: timing.clone(),
                            },
                        );
                    }
                }

                if let (Some(addr_match), Some(data_match), Some(mask_match)) = (
                    cap.name("memw_addr"),
                    cap.name("memw_data"),
                    cap.name("memw_mask"),
                ) {
                    let addr = parse_hex_u64(addr_match.as_str())?;
                    let data = parse_hex_u64(data_match.as_str())?;
                    let mask = parse_hex_u64(mask_match.as_str())?;
                    let bytes = parse_masked_bytes(addr, data, mask)?;
                    terminal_memory_writes.extend(bytes.iter().map(|(addr, value)| {
                        TraitMemValue {
                            addr: *addr,
                            value: *value,
                        }
                    }));
                    let writes = hart.memory_writes.entry(pc).or_insert_with(HashMap::new);
                    writes.insert(
                        addr,
                        MemoryWrite {
                            hart_id,
                            pc,
                            address: addr,
                            value: data,
                            size: bytes.len() as u8,
                            bytes,
                            timing: timing.clone(),
                        },
                    );
                }

                if trap != 0 {
                    let cause = if intr != 0 {
                        "INTERRUPT_TRAP".to_string()
                    } else {
                        "TRAP".to_string()
                    };
                    terminal_exceptions.push(ExceptionCause::unknown(cause.clone()));
                    insert_exception(
                        &mut hart.exceptions,
                        ExceptionEvent {
                            hart_id,
                            cause,
                            pc,
                            mcause: None,
                            timing: timing.clone(),
                        },
                    )?;
                }
                terminal_register_writes
                    .sort_by(|left, right| compare_register_names(&left.name, &right.name));
                terminal_memory_writes.sort_by_key(|write| write.addr);
                // Even the legacy RVFI form is one ordered dynamic terminal
                // event.  Preserve it instead of collapsing effects by PC:
                // bounded polling loops legitimately execute the same load
                // repeatedly with different values.
                hart.terminal_records.push(TerminalRecord {
                    pc,
                    timing,
                    register_writes: terminal_register_writes,
                    memory_writes: terminal_memory_writes,
                    exceptions: terminal_exceptions,
                });
                continue;
            }

            // A V2 RVFI terminal row already carries the architectural register,
            // memory, and trap effects for its exact dynamic token. The legacy
            // verbose lines are PC-keyed and cannot represent loops. In
            // particular, old MEM_WRITE lines predict a decoded store before
            // the bus transaction: they cannot establish that bytes were
            // actually written or override an RVFI read/empty terminal.
            if v2_harts.contains(&hart_id) {
                continue;
            }

            // Parse REG_WRITE
            if let Some(cap) = reg_write_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                if rvfi_pcs_by_hart
                    .get(&hart_id)
                    .is_some_and(|pcs| pcs.contains(&pc))
                {
                    continue;
                }
                let reg = parse_u8(capture_group(&cap, "reg", trimmed)?)?;
                if is_picorv32_irq_q_register(reg) {
                    continue;
                }
                let value = parse_hex_u64(capture_group(&cap, "val", trimmed)?)?;
                let register_name = format!("x{reg}");

                let writes = hart.register_writes.entry(pc).or_insert_with(HashMap::new);
                insert_register_write(
                    writes,
                    RegisterWrite {
                        hart_id,
                        index: reg,
                        pc,
                        register: register_name,
                        value,
                        timing: InstructionTiming::default(),
                    },
                    "stdout",
                )?;
                continue;
            }

            // Parse MEM_WRITE
            if let Some(cap) = mem_write_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                if rvfi_pcs_by_hart
                    .get(&hart_id)
                    .is_some_and(|pcs| pcs.contains(&pc))
                {
                    continue;
                }
                let addr = parse_hex_u64(capture_group(&cap, "addr", trimmed)?)?;
                let data = parse_hex_u64(capture_group(&cap, "data", trimmed)?)?;
                let size = parse_u8(capture_group(&cap, "size", trimmed)?)?;

                let bytes = memory_bytes_from_value(data, addr, size)?;
                let legacy_write = MemoryWrite {
                    hart_id,
                    pc,
                    address: addr,
                    value: data,
                    size,
                    bytes: bytes.clone(),
                    timing: InstructionTiming::default(),
                };
                let writes = hart.memory_writes.entry(pc).or_insert_with(HashMap::new);
                insert_memory_write(writes, legacy_write, "stdout")?;
                continue;
            }

            // Parse EXCEPTION with ADDR
            if let Some(cap) = exc_addr_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                if rvfi_pcs_by_hart
                    .get(&hart_id)
                    .is_some_and(|pcs| pcs.contains(&pc))
                {
                    continue;
                }
                let cause = capture_group(&cap, "cause", trimmed)?.to_string();
                let _ = parse_hex_u64(capture_group(&cap, "addr", trimmed)?)?;
                let instr = if let Some(raw) = cap.name("instr") {
                    Some(parse_hex_u32(raw.as_str())?)
                } else {
                    None
                };
                let mcause = decode_picorv32_mcause(&cause, instr);

                insert_exception(
                    &mut hart.exceptions,
                    ExceptionEvent {
                        hart_id,
                        cause,
                        pc,
                        mcause,
                        timing: InstructionTiming::default(),
                    },
                )?;
                continue;
            }

            // Parse EXCEPTION without ADDR
            if let Some(cap) = exc_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                if rvfi_pcs_by_hart
                    .get(&hart_id)
                    .is_some_and(|pcs| pcs.contains(&pc))
                {
                    continue;
                }
                let cause = capture_group(&cap, "cause", trimmed)?.to_string();
                let instr = if let Some(raw) = cap.name("instr") {
                    Some(parse_hex_u32(raw.as_str())?)
                } else {
                    None
                };
                let mcause = decode_picorv32_mcause(&cause, instr);

                insert_exception(
                    &mut hart.exceptions,
                    ExceptionEvent {
                        hart_id,
                        cause,
                        pc,
                        mcause,
                        timing: InstructionTiming::default(),
                    },
                )?;
                continue;
            }

            // Parse TRAP
            if let Some(cap) = trap_re.captures(trimmed) {
                let pc = parse_hex_u64(capture_group(&cap, "pc", trimmed)?)?;
                if rvfi_pcs_by_hart
                    .get(&hart_id)
                    .is_some_and(|pcs| pcs.contains(&pc))
                {
                    continue;
                }

                insert_exception(
                    &mut hart.exceptions,
                    ExceptionEvent {
                        hart_id,
                        cause: "TRAP".to_string(),
                        pc,
                        mcause: None,
                        timing: InstructionTiming::default(),
                    },
                )?;
                continue;
            }
        }
    }

    debug!("PicoRV32 trace parsed for {} harts", trace.per_hart.len());

    Ok(trace)
}

fn parse_masked_bytes(
    base_addr: u64,
    data: u64,
    mask: u64,
) -> Result<Vec<(u64, u8)>, PicoRV32Error> {
    if (mask & !0xff) != 0 {
        return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
            line: format!(
                "PicoRV32 memory mask 0x{mask:x} selects byte lanes beyond the 8-byte data field at addr=0x{base_addr:x}"
            ),
        }));
    }
    let mut bytes = Vec::new();
    for idx in 0..8 {
        if ((mask >> idx) & 1) != 0 {
            bytes.push((base_addr + idx, ((data >> (idx * 8)) & 0xff) as u8));
        }
    }
    Ok(bytes)
}

fn insert_register_write(
    writes: &mut HashMap<String, RegisterWrite>,
    write: RegisterWrite,
    source_name: &str,
) -> Result<(), PicoRV32Error> {
    if let Some(previous) = writes.get(&write.register) {
        if previous.value != write.value {
            return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                line: format!(
                    "conflicting PicoRV32 {source_name} register write at hart={} pc=0x{:x} {}: 0x{:x} vs 0x{:x}",
                    write.hart_id, write.pc, write.register, previous.value, write.value
                ),
            }));
        }
        let previous = writes
            .get_mut(&write.register)
            .expect("register write exists");
        merge_timing_if_missing(&mut previous.timing, &write.timing);
        return Ok(());
    }
    writes.insert(write.register.clone(), write);
    Ok(())
}

fn insert_memory_write(
    writes: &mut HashMap<u64, MemoryWrite>,
    write: MemoryWrite,
    source_name: &str,
) -> Result<(), PicoRV32Error> {
    if let Some(previous) = writes.get(&write.address) {
        if previous.bytes != write.bytes {
            return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
                line: format!(
                    "conflicting PicoRV32 {source_name} memory write at hart={} pc=0x{:x} addr=0x{:x}",
                    write.hart_id, write.pc, write.address
                ),
            }));
        }
        let previous = writes.get_mut(&write.address).expect("memory write exists");
        merge_timing_if_missing(&mut previous.timing, &write.timing);
        return Ok(());
    }
    writes.insert(write.address, write);
    Ok(())
}

fn compiled_regex<'a>(
    lazy: &'a Lazy<Result<Regex, regex::Error>>,
    pattern: &'static str,
) -> Result<&'a Regex, PicoRV32Error> {
    lazy.as_ref().map_err(|err| {
        PicoRV32Error::from(LogParseError::RegexCompilationFailed {
            pattern: pattern.to_string(),
            source: err.clone(),
        })
    })
}

fn capture_group<'a>(
    caps: &'a Captures<'a>,
    group: &str,
    line: &str,
) -> Result<&'a str, PicoRV32Error> {
    caps.name(group).map(|m| m.as_str()).ok_or_else(|| {
        PicoRV32Error::from(LogParseError::MissingCaptureGroup {
            group: group.to_string(),
            line: line.to_string(),
        })
    })
}

fn parse_hex_u64(value: &str) -> Result<u64, PicoRV32Error> {
    u64::from_str_radix(value, 16).map_err(|source| {
        PicoRV32Error::from(ParseError::HexParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_hex_u32(value: &str) -> Result<u32, PicoRV32Error> {
    u32::from_str_radix(value, 16).map_err(|source| {
        PicoRV32Error::from(ParseError::HexParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_u8(value: &str) -> Result<u8, PicoRV32Error> {
    value.parse().map_err(|source| {
        PicoRV32Error::from(ParseError::IntParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_u32(value: &str) -> Result<u32, PicoRV32Error> {
    value.parse().map_err(|source| {
        PicoRV32Error::from(ParseError::IntParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_u64(value: &str) -> Result<u64, PicoRV32Error> {
    value.parse().map_err(|source| {
        PicoRV32Error::from(ParseError::IntParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_trace_from_primary_log(
    run_result: &PicoRV32RunResult,
) -> Result<PicoRV32Trace, PicoRV32Error> {
    let trace = parse_trace_from_path(&run_result.stdout_path)?;
    if trace_has_content(&trace) {
        Ok(trace)
    } else {
        Err(PicoRV32Error::BuildElfError(format!(
            "PicoRV32 stdout trace contained no trace data: {}",
            run_result.stdout_path.display()
        )))
    }
}

fn parse_trace_from_path(path: &Path) -> Result<PicoRV32Trace, PicoRV32Error> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    parse_picorv32_log(reader)
}

fn trace_has_content(trace: &PicoRV32Trace) -> bool {
    trace.has_content()
}

impl PicoRV32Executor {
    pub fn execute<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, PicoRV32Error> {
        self.execute_with_typed_sequences(run_folder, per_hart, None)
    }

    /// Use the original typed sequence stream for completed/replay runs too;
    /// textual matching alone cannot reliably collapse multi-row pseudo
    /// expansions into their logical instruction.
    pub fn execute_with_typed_sequences<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, PicoRV32Error> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Executing PicoRV32 run for {} testcase instructions",
            total_insts
        );

        let run_dir = run_folder.as_ref().to_owned();
        info!("Using PicoRV32 run directory {}", run_dir.display());

        let run_result = self.compile_and_run_with_dir(&run_dir, per_hart)?;
        let harts = per_hart.len() as u32;

        let trace = parse_trace_from_primary_log(&run_result)?;

        let mut perf = extract_perf_metrics_from_picorv32_trace(&run_result.stdout);

        info!(
            "PicoRV32 run complete: {} exceptions, {} PCs with writes",
            trace
                .per_hart
                .values()
                .map(|hart| hart.exceptions.len())
                .sum::<usize>(),
            trace
                .per_hart
                .values()
                .map(|hart| hart.register_writes.len() + hart.memory_writes.len())
                .sum::<usize>()
        );

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = picorv32_section_labels_for_hart(harts, hart_id);
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &run_result.build.disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &run_result.build.disassembly_file,
                        section_labels,
                        self.config.isa_base,
                    )
                }
                .map_err(|e| {
                    PicoRV32Error::from(ElfError::DumpLoadFailed {
                        path: run_result.build.disassembly_file.clone(),
                        source: e,
                    })
                })?;
            let hart_output = build_execution_output(&trace, hart_id, &tracer);
            per_hart_out.insert(hart_id, hart_output);
        }
        if let Err(error) =
            populate_roi_metrics(&mut perf, &per_hart_out, &run_result.build.disassembly_file)
        {
            perf.notes.push(format!(
                "PicoRV32 architectural trace is available but ROI metrics are unavailable: {error}"
            ));
        }

        let mut out = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        out.per_hart = per_hart_out;
        out.perf = perf;
        Ok(out)
    }

    pub fn execute_streaming<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute_streaming_inner(run_folder.as_ref(), per_hart, typed_sequences, None, emit) {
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
    ) -> Result<PreparedExecution, PicoRV32Error> {
        let (build, tracers, _) =
            self.compile_for_streaming(run_dir, per_hart, typed_sequences, None)?;
        riscv_fuzz_toolchain::commit_prepared_elf(
            self.config.core_id.clone(),
            self.config.isa_base,
            run_dir,
            &build,
            &tracers,
        )
        .map_err(PicoRV32Error::BuildElfError)
    }

    fn execute_streaming_inner(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, PicoRV32Error> {
        let (build, tracers, hart_count) =
            self.compile_for_streaming(run_dir, per_hart, typed_sequences, prepared)?;
        let picorv32_path = self.config.picorv32_path(hart_count)?;
        if !is_command_available(&picorv32_path) {
            return Err(PicoRV32Error::BinaryNotFound {
                path: picorv32_path.display().to_string(),
            });
        }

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
        let stdout_path = run_dir.join("picorv32_stdout.log");
        let stderr_path = run_dir.join("picorv32_stderr.log");
        if stdout_path.exists() {
            fs::remove_file(&stdout_path)?;
        }
        if stderr_path.exists() {
            fs::remove_file(&stderr_path)?;
        }

        let mut cmd = Command::new(&picorv32_path);
        let mut args = self.config.emulator_args.clone();
        if let Some(ref cov) = coverage_path {
            args.push(format!("+covfile={}", cov.display()));
        }
        cmd.args(&args);
        cmd.arg(&build.executable_file);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Launching PicoRV32 streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            PicoRV32Error::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture PicoRV32 stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture PicoRV32 stderr"))?;
        let stdout_handle = spawn_log_capture_thread(stdout_reader, stdout_path.clone());
        let stderr_handle = spawn_log_capture_thread(stderr_reader, stderr_path.clone());

        let mut delta = StreamingOutputDelta::new();
        let mut last_complete_len = 0usize;
        let mut last_progress_at = Some(Instant::now());
        let mut last_stdout_size = 0u64;
        let mut timed_out = None;
        let mut status = None;

        loop {
            let exited = if let Some(exit_status) = child.try_wait()? {
                status = Some(exit_status);
                true
            } else {
                false
            };
            let current_stdout_size = fs::metadata(&stdout_path)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            if current_stdout_size != last_stdout_size {
                last_stdout_size = current_stdout_size;
                last_progress_at = Some(Instant::now());
            }

            if let Some((trace_text, complete_len)) =
                read_complete_utf8_prefix(&stdout_path, exited)?
                && (exited || complete_len != last_complete_len)
            {
                last_complete_len = complete_len;
                let trace = match parse_picorv32_log(Cursor::new(trace_text)) {
                    Ok(trace) => trace,
                    Err(error) => {
                        // Parser evidence errors must stop the provider too.
                        // The capture threads persist raw lines before return.
                        stop_picorv32_failed_capture(&mut child, stdout_handle, stderr_handle)?;
                        return Err(error);
                    }
                };
                if trace_has_content(&trace) {
                    let ready = streaming_snapshot_from_picorv32_trace(&trace, &tracers, exited);
                    let keep_going = delta.emit_per_hart_delta(&ready, exited, emit);
                    if !keep_going {
                        let _ = kill_child_process_group(&mut child);
                        let _ = child.wait();
                        let _ = join_log_thread(stdout_handle, "stdout")?;
                        let _ = join_log_thread(stderr_handle, "stderr")?;
                        return Ok(None);
                    }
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

        let stdout_bytes = join_log_thread(stdout_handle, "stdout")?;
        let stderr_bytes = join_log_thread(stderr_handle, "stderr")?;
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();

        if let Some(limit) = timed_out {
            return Err(PicoRV32Error::from(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }
        let status = match status {
            Some(status) => status,
            None => child.wait()?,
        };
        if !status.success() {
            return Err(PicoRV32Error::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr,
            }));
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(PicoRV32Error::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    PicoRV32Error::from(ProcessError::ProcessFailed {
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

        let trace = parse_picorv32_log(Cursor::new(stdout.as_bytes()))?;
        if !trace_has_content(&trace) {
            return Err(PicoRV32Error::BuildElfError(format!(
                "PicoRV32 stdout trace contained no trace data: {}",
                stdout_path.display()
            )));
        }

        let ready = streaming_snapshot_from_picorv32_trace(&trace, &tracers, true);
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }

        let mut perf = extract_perf_metrics_from_picorv32_trace(&stdout);
        if let Err(error) = populate_roi_metrics(&mut perf, &ready, &build.disassembly_file) {
            perf.notes.push(format!(
                "PicoRV32 architectural trace is available but ROI metrics are unavailable: {error}"
            ));
        }
        Ok(Some(perf))
    }

    fn compile_for_streaming(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
    ) -> Result<(ElfBuildResult, BTreeMap<u32, Tracer>, u32), PicoRV32Error> {
        self.ensure_work_dir(run_dir)?;
        let extensions = isa_profiles()
            .for_isa(self.config.isa_base)
            .extensions
            .clone();
        let hart_count = per_hart.len() as u32;
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base {
                return Err(PicoRV32Error::BuildElfError(
                    "prepared PicoRV32 provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_dir, prepared)
                .map_err(PicoRV32Error::BuildElfError)?
        } else {
            let program = self.build_program(per_hart)?;
            let asm_path = self.write_program(run_dir, &program)?;
            build_elf_with_extensions(&asm_path, &extensions, linker_script())?
        };
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = picorv32_section_labels_for_hart(hart_count, hart_id);
            let tracer = if let Some(sequences) = typed_sequences.and_then(|typed_sequences| {
                riscv_fuzz_plugin_api::typed_sequences_for_hart(Some(typed_sequences), hart_id)
            }) {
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
                PicoRV32Error::from(ElfError::DumpLoadFailed {
                    path: build.disassembly_file.clone(),
                    source,
                })
            })?;
            tracers.insert(hart_id, tracer);
        }
        Ok((build, tracers, hart_count))
    }
}

fn streaming_snapshot_from_picorv32_trace(
    trace: &PicoRV32Trace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| (*hart_id, build_execution_output(trace, *hart_id, tracer)))
        .collect::<BTreeMap<_, _>>();
    if final_snapshot {
        per_hart
    } else {
        let stable_before_cycle_by_hart = tracers
            .keys()
            .map(|hart_id| (*hart_id, trace.max_cycle_for_hart(*hart_id)))
            .collect::<BTreeMap<_, _>>();
        filter_per_hart_output_for_streaming_by_tracer(
            &per_hart,
            tracers,
            &stable_before_cycle_by_hart,
            false,
        )
    }
}

fn read_complete_utf8_prefix(
    path: &Path,
    include_trailing_partial: bool,
) -> Result<Option<(String, usize)>, PicoRV32Error> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(PicoRV32Error::from(error)),
    };
    if bytes.is_empty() {
        return Ok(None);
    }
    let complete_len = if include_trailing_partial {
        bytes.len()
    } else {
        bytes
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map(|index| index + 1)
            .unwrap_or(0)
    };
    if complete_len == 0 {
        return Ok(None);
    }
    Ok(Some((
        String::from_utf8_lossy(&bytes[..complete_len]).into_owned(),
        complete_len,
    )))
}

fn spawn_log_capture_thread<R: Read + Send + 'static>(
    reader: R,
    path: PathBuf,
) -> thread::JoinHandle<Result<Vec<u8>, io::Error>> {
    thread::spawn(move || -> Result<Vec<u8>, io::Error> {
        let mut file = fs::File::create(path)?;
        let mut reader = BufReader::new(reader);
        let mut chunk = [0u8; 4096];
        let mut buffer = Vec::new();

        loop {
            let read = reader.read(&mut chunk)?;
            if read == 0 {
                break;
            }
            file.write_all(&chunk[..read])?;
            file.flush()?;
            buffer.extend_from_slice(&chunk[..read]);
        }

        Ok(buffer)
    })
}

fn join_log_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, PicoRV32Error> {
    handle
        .join()
        .map_err(|_| {
            PicoRV32Error::from(io::Error::other(format!(
                "PicoRV32 {stream_name} reader panicked"
            )))
        })?
        .map_err(PicoRV32Error::from)
}

fn stop_picorv32_failed_capture(
    child: &mut std::process::Child,
    stdout: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stderr: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
) -> Result<(), PicoRV32Error> {
    let _ = kill_child_process_group(child);
    child.wait()?;
    let stdout_result = join_log_thread(stdout, "stdout");
    let stderr_result = join_log_thread(stderr, "stderr");
    stdout_result?;
    stderr_result?;
    Ok(())
}

fn extract_perf_metrics_from_picorv32_trace(stdout: &str) -> PerfMetrics {
    PerfMetrics {
        global_cycles: parse_global_cycles_from_text(stdout),
        ..Default::default()
    }
}

fn populate_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), PicoRV32Error> {
    for (&hart_id, output) in per_hart {
        let begin_symbol = format!("cx_roi_begin_h{hart_id}");
        let end_symbol = format!("cx_roi_end_h{hart_id}");
        let begin_pc = disassembly_symbol_address(disassembly_path, &begin_symbol)?
            .ok_or_else(|| PicoRV32Error::BuildElfError(format!("missing {begin_symbol}")))?;
        let end_pc = disassembly_symbol_address(disassembly_path, &end_symbol)?
            .ok_or_else(|| PicoRV32Error::BuildElfError(format!("missing {end_symbol}")))?;
        let roi = HartPerfMetrics::measure_roi(output, begin_pc, end_pc)
            .map_err(|error| PicoRV32Error::BuildElfError(error.to_string()))?;
        perf.per_hart.insert(hart_id, roi);
    }
    Ok(())
}

/// Build ExecutionOutput from PicoRV32 trace
fn build_execution_output(
    trace: &PicoRV32Trace,
    hart_id: u32,
    tracer: &Tracer,
) -> HartExecutionOutput {
    let Some(hart_trace) = trace.hart_state(hart_id) else {
        return HartExecutionOutput::empty(hart_id);
    };
    if !hart_trace.terminal_records.is_empty() {
        return build_dynamic_hart_execution_output(
            tracer,
            hart_id,
            hart_trace
                .terminal_records
                .iter()
                .cloned()
                .map(|record| DynamicInstructionRecord {
                    pc: record.pc,
                    exceptions: record.exceptions,
                    register_writes: record.register_writes,
                    memory_writes: record.memory_writes,
                    timing: record.timing,
                    machine_encoding: None,
                }),
        );
    }
    let observed_pcs = hart_trace
        .register_writes
        .keys()
        .chain(hart_trace.memory_writes.keys())
        .chain(hart_trace.exceptions.keys())
        .chain(hart_trace.instruction_timings.keys())
        .copied()
        .collect::<Vec<_>>();

    build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = hart_trace
                .register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|regs_at_pc| regs_at_pc.values())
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
            let mut mems = hart_trace
                .memory_writes
                .get(&pc)
                .into_iter()
                .flat_map(|mems_at_pc| mems_at_pc.values())
                .flat_map(|write| write.bytes.iter().copied())
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            hart_trace
                .exceptions
                .get(&pc)
                .map(|event| {
                    vec![if let Some(code) = event.mcause {
                        ExceptionCause::from_code(code, event.cause.clone())
                    } else {
                        if event.cause != "TRAP" {
                            warn!(
                                "PicoRV32: unknown exception cause '{}' at PC 0x{:x}",
                                event.cause, event.pc
                            );
                        }
                        ExceptionCause::unknown(event.cause.clone())
                    }]
                })
                .unwrap_or_default()
        },
        |pc| {
            hart_trace
                .instruction_timings
                .get(&pc)
                .cloned()
                .unwrap_or_default()
        },
    )
}

/// Extract bytes from a memory value based on SIZE field
/// PicoRV32 stores memory as u64 values with SIZE indicating the actual write width
fn memory_bytes_from_value(
    value: u64,
    base_addr: u64,
    size: u8,
) -> Result<Vec<(u64, u8)>, PicoRV32Error> {
    if size > 8 {
        return Err(PicoRV32Error::from(LogParseError::InvalidLineFormat {
            line: format!(
                "PicoRV32 memory write size {size} exceeds the 8-byte data field at addr=0x{base_addr:x}"
            ),
        }));
    }
    let mut result = Vec::new();

    // Extract bytes based on SIZE (little-endian)
    // SIZE=1 for sb (store byte), SIZE=2 for sh (store half), SIZE=4 for sw (store word)
    let num_bytes = size as u64;
    for i in 0..num_bytes {
        let byte = ((value >> (i * 8)) & 0xFF) as u8;
        result.push((base_addr + i, byte));
    }

    Ok(result)
}

fn parse_cause_hex(value: &str) -> Option<u64> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let digits = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u64::from_str_radix(digits, 16).ok()
}

fn picorv32_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        // `testcase_code_hN` is immediately followed by the global ROI begin
        // marker. GNU objdump emits only one symbol-table label when two labels
        // share an address, so use the guaranteed global marker as the range
        // boundary instead of relying on the local testcase alias surviving.
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("cx_roi_begin_h0:", "exit_h0:")],
    }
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

