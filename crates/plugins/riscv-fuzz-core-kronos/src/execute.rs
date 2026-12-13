use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;

use super::{
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics,
    ISABase, ImplExecutionError, InstructionTerminalKind, InstructionTiming, LogParseError,
    MemValue as TraitMemValue, ParseError, PerHartTypedSequences, PerfMetrics, ProcessError,
    PreparedExecution, RegisterValue as TraitRegisterValue, canonicalize_register_name,
    configure_command_process_group, kill_child_process_group, typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    tracer::{
        DynamicInstructionRecord, TracedInstruction, Tracer, build_dynamic_hart_execution_output,
        build_raw_hart_execution_output, disassembly_symbol_address,
    },
};
use riscv_instruction::{
    PseudoInstruction, RegisterBank, RiscvInstruction, RuntimeOperandAccess, RuntimeOperandUsage,
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const KRONOS_RV32_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_1C";
const KRONOS_RV32_COV_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_1C_COV";
const KRONOS_RV32_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_1C_COV_LIGHT";

const KRONOS_RV32_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_2C";
const KRONOS_RV32_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_2C_COV";
const KRONOS_RV32_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_KRONOS_RV32_2C_COV_LIGHT";

/// Keep the parser ahead of a provider by only a small bounded number of log
/// lines.  An unbounded reader queue can let Kronos finish the whole program
/// before the diff callback observes its first divergence.
const STREAMING_LOG_QUEUE_CAPACITY: usize = 64;
/// Re-parsing the complete accumulated Kronos log for every line makes the
/// consumer quadratic in the trace length.  Keep a small batch so the
/// bounded reader queue still provides early-stop backpressure without
/// turning the parser into the producer bottleneck.
const STREAMING_PARSE_BATCH_LINES: usize = 32;

/// Persist the evidence available when the diff comparator cancels a running
/// Kronos process.  The normal completion path writes these artifacts after
/// the final parse; the callback-false path returns before that code, so keep a
/// small explicit marker and the partial streams for post-mortem auditing.
fn persist_streaming_early_stop_artifacts(
    run_root: &Path,
    stdout_lines: &[String],
    stderr: &[u8],
) -> io::Result<()> {
    fs::write(run_root.join("kronos.log"), stdout_lines.join("\n"))?;
    fs::write(run_root.join("kronos.stderr.log"), stderr)?;
    let marker = format!(
        "{{\n  \"streaming_terminated_early\": true,\n  \"reason\": \"diff_callback_false\",\n  \"stdout_lines\": {},\n  \"stderr_bytes\": {}\n}}\n",
        stdout_lines.len(),
        stderr.len(),
    );
    fs::write(run_root.join("streaming_terminated_early.json"), marker)
}

fn capture_parse_error(source: ParseError) -> LogParseError {
    LogParseError::CaptureParseError { source }
}

fn parse_dec_u8_field(value: &str) -> Result<u8, LogParseError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_dec_u64_field(value: &str) -> Result<u64, LogParseError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_hex_u64_field(value: &str) -> Result<u64, LogParseError> {
    u64::from_str_radix(value.trim(), 16).map_err(|source| {
        capture_parse_error(ParseError::HexParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub hart_id: u32,
    pub pc: u64,
    pub mcause: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub hart_id: u32,
    pub pc: u64,
    pub reg: String,
    pub value: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryWriteByte {
    pub addr: u64,
    pub value: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub hart_id: u32,
    pub pc: u64,
    pub addr: u64,
    pub value: u64,
    pub width: usize,
    pub bytes: Vec<MemoryWriteByte>,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTimingEvent {
    pub hart_id: u32,
    pub pc: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct TraceKey {
    pub hart_id: u32,
    pub pc: u64,
}

/// Identity for a single exception observation.
///
/// Exceptions are keyed per token/term_seq/cycle, NOT per (hart, pc): an
/// exception handler may `mret` back into the faulting PC, which then faults
/// again at a later token/cycle (e.g. illegal-instruction cause=0x2 re-fired).
/// Each such trap is a distinct architectural event and must be recorded
/// separately. A genuine repeat of the *same* token at the same (hart, pc) is
/// trace corruption and is still rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ExceptionKey {
    pub hart_id: u32,
    pub pc: u64,
    pub token: Option<u64>,
    pub term_seq: Option<u64>,
    pub cycle: u64,
}

impl ExceptionKey {
    fn new(event: &ExceptionEvent) -> Self {
        Self {
            hart_id: event.hart_id,
            pc: event.pc,
            token: event.timing.token,
            term_seq: event.timing.term_seq,
            cycle: event.cycle,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TerminalRecord {
    pub hart_id: u32,
    pub pc: u64,
    pub timing: InstructionTiming,
    pub register_writes: Vec<TraitRegisterValue>,
    pub memory_writes: Vec<TraitMemValue>,
    pub exceptions: Vec<ExceptionCause>,
}

impl TraceKey {
    fn new(hart_id: u32, pc: u64) -> Self {
        Self { hart_id, pc }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct KronosTrace {
    pub terminal_records: Vec<TerminalRecord>,
    pub register_writes: HashMap<TraceKey, Vec<RegisterWrite>>, // (hart, pc) -> writes
    pub memory_writes: HashMap<TraceKey, Vec<MemoryWrite>>,     // (hart, pc) -> writes
    pub exceptions: HashMap<ExceptionKey, ExceptionEvent>, // (hart, pc, token/term_seq/cycle) -> exception
    pub instruction_timings: HashMap<TraceKey, InstructionTimingEvent>, // (hart, pc) -> latest timing
}

impl KronosTrace {
    fn has_content(&self) -> bool {
        !self.terminal_records.is_empty()
            || !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub run_root: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

    pub fn new(
        run_root: PathBuf,
        isa_base: ISABase,
        core_id: String,
    ) -> Result<Self, ImplExecutionError> {
        if isa_base != ISABase::Rv32 {
            return Err(ImplExecutionError::Generic(
                "Kronos only supports RV32".into(),
            ));
        }
        Ok(Self {
            run_root,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
        })
    }
}

pub struct KronosExecutor {
    config: ExecutorConfig,
}

impl KronosExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    fn resolve_tohost_addr(&self, elf_path: &Path) -> Result<u64, ImplExecutionError> {
        let output = Command::new("riscv64-unknown-elf-nm")
            .arg(elf_path)
            .output()
            .map_err(|err| {
                ImplExecutionError::Generic(format!(
                    "failed to run riscv64-unknown-elf-nm on {}: {err}",
                    elf_path.display()
                ))
            })?;

        if !output.status.success() {
            return Err(ImplExecutionError::Generic(format!(
                "riscv64-unknown-elf-nm failed for {} (status={:?})",
                elf_path.display(),
                output.status.code()
            )));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            // Typical format: "000000c0 D tohost"
            let mut parts = line.split_whitespace();
            let Some(addr_hex) = parts.next() else {
                continue;
            };
            let Some(_kind) = parts.next() else {
                continue;
            };
            let Some(sym) = parts.next() else {
                continue;
            };
            if sym != "tohost" {
                continue;
            }
            let addr = u64::from_str_radix(addr_hex, 16).map_err(|err| {
                ImplExecutionError::Generic(format!(
                    "failed to parse tohost address `{addr_hex}` from nm output: {err}"
                ))
            })?;
            return Ok(addr);
        }

        Err(ImplExecutionError::Generic(format!(
            "failed to find `tohost` symbol in {}",
            elf_path.display()
        )))
    }

    /// Compile the program and run Kronos, but skip trace parsing / ExecutionOutput construction.
    ///
    /// Intended for fast batch workflows where only side-effects
    /// such as coverage.dat are needed.
    pub fn compile_and_run(&self, per_hart: PerHartAsm<'_>) -> Result<(), ImplExecutionError> {
        self.ensure_dir(&self.config.run_root)
            .map_err(ImplExecutionError::from)?;
        let harts = per_hart.len() as u32;

        let build = self.build_program(per_hart)?;

        let log_path = self.config.run_root.join("kronos.log");
        let cov_path = if self.config.coverage_mode.is_enabled() {
            Some(self.config.run_root.join("coverage.dat"))
        } else {
            None
        };

        self.run_kronos(
            &build.executable_file,
            &log_path,
            cov_path.as_deref(),
            harts > 1,
        )?;
        Ok(())
    }

    fn get_kronos_binary(
        &self,
        cov_mode: coverage::CoverageMode,
        multicore: bool,
    ) -> Result<PathBuf, ImplExecutionError> {
        let env_var = match (multicore, cov_mode) {
            (false, coverage::CoverageMode::Off) => KRONOS_RV32_BINARY_ENV,
            (false, coverage::CoverageMode::Full) => KRONOS_RV32_COV_BINARY_ENV,
            (false, coverage::CoverageMode::Light) => KRONOS_RV32_COV_LIGHT_BINARY_ENV,
            (true, coverage::CoverageMode::Off) => KRONOS_RV32_2HART_BINARY_ENV,
            (true, coverage::CoverageMode::Full) => KRONOS_RV32_2HART_COV_BINARY_ENV,
            (true, coverage::CoverageMode::Light) => KRONOS_RV32_2HART_COV_LIGHT_BINARY_ENV,
        };

        let path = env::var(env_var).map_err(|_| {
            ImplExecutionError::Generic(format!("Environment variable {} is not set", env_var))
        })?;

        if path.is_empty() {
            return Err(ImplExecutionError::Generic(format!(
                "Environment variable {} is empty",
                env_var
            )));
        }

        let path_buf = PathBuf::from(&path);
        if !path_buf.exists() {
            return Err(ImplExecutionError::Generic(format!(
                "Kronos binary not found at: {}",
                path_buf.display()
            )));
        }

        Ok(path_buf)
    }

    fn ensure_dir(&self, d: &Path) -> io::Result<()> {
        fs::create_dir_all(d)
    }

    fn build_program(
        &self,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ElfBuildResult, ImplExecutionError> {
        let asm_path = self.config.run_root.join("program.S");
        let asm = build_asm(per_hart, self.config.isa_base)
            .map_err(|e| ImplExecutionError::Generic(format!("Kronos asm build error: {e}")))?;
        fs::write(&asm_path, asm).map_err(ImplExecutionError::from)?;
        let ext = isa_profiles()
            .for_isa(self.config.isa_base)
            .extensions
            .clone();
        build_elf_with_extensions(&asm_path, &ext, linker_script())
            .map_err(|e| ImplExecutionError::Generic(format!("Kronos ELF build failed: {e}")))
    }

    fn run_kronos(
        &self,
        elf_path: &Path,
        log_file: &Path,
        cov_file: Option<&Path>,
        multicore: bool,
    ) -> Result<(), ImplExecutionError> {
        let cov_mode = self.config.coverage_mode;
        let use_cov = cov_mode.is_enabled();
        let kronos = self.get_kronos_binary(cov_mode, multicore)?;
        let tohost = self.resolve_tohost_addr(elf_path)?;
        let mut cmd = Command::new(kronos);
        cmd.arg(elf_path)
            .arg("--tohost")
            .arg(format!("0x{tohost:x}"))
            .arg("--max-cycles")
            // Dual-hart workloads can spin in wait loops; keep this high enough so
            // slow/interleaved runs still reach tohost in normal cases.
            .arg("2000000")
            .arg("--log")
            .arg("reg,mem,trap,inst");

        if use_cov && let Some(path) = cov_file {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(ImplExecutionError::from)?;
            }
            cmd.arg("--covfile").arg(path);
        }
        info!("Running Kronos: {:?}", cmd);

        let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
        let start = Instant::now();
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| ProcessError::SpawnFailed {
                command: "kronos_rv32".into(),
                source: e,
            })?;

        // Drain stdout/stderr continuously to avoid the child blocking on a full pipe.
        let stdout_reader = child.stdout.take().ok_or_else(|| {
            ImplExecutionError::Generic("failed to capture kronos_rv32 stdout".into())
        })?;
        let stderr_reader = child.stderr.take().ok_or_else(|| {
            ImplExecutionError::Generic("failed to capture kronos_rv32 stderr".into())
        })?;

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

        let mut last_progress_at = Some(Instant::now());
        // Wait for completion with timeout
        let status = loop {
            while progress_rx.try_recv().is_ok() {
                last_progress_at = Some(Instant::now());
            }
            if let Some(status) = child.try_wait().map_err(|e| {
                ImplExecutionError::Generic(format!("kronos_rv32 try_wait failed: {e}"))
            })? {
                break status;
            }
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ImplExecutionError::from(ProcessError::TimedOut {
                    command: "kronos_rv32".into(),
                    timeout,
                }));
            }
            thread::sleep(Duration::from_millis(10));
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("kronos stdout reader panicked".into()))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("kronos stderr reader panicked".into()))??;

        let dur = Instant::now().duration_since(start);
        info!("Kronos finished in {:?}", dur);
        if dur > timeout {
            warn!("Kronos run exceeded timeout {:?}", timeout);
        }

        if !status.success() {
            error!("kronos_rv32 exited with code {:?}", status.code());
            return Err(ImplExecutionError::Generic(format!(
                "kronos_rv32 exited with non-zero status: {:?}\nstderr: {}",
                status.code(),
                String::from_utf8_lossy(&stderr_bytes)
            )));
        }

        let out_all = String::from_utf8_lossy(&stdout_bytes).to_string();
        let err_all = String::from_utf8_lossy(&stderr_bytes).to_string();

        fs::write(log_file, out_all).map_err(ImplExecutionError::from)?;
        if !err_all.trim().is_empty()
            && let Some(dir) = log_file.parent()
        {
            let stderr_path = dir.join("kronos.stderr.log");
            let _ = fs::write(stderr_path, err_all);
        }

        if let Some(cov) = cov_file
            && self.config.coverage_mode.is_enabled()
        {
            if !cov.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "coverage enabled but coverage file is missing: {}",
                    cov.display()
                )));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov).map_err(|err| {
                    ImplExecutionError::Generic(format!(
                        "coverage enabled but failed to parse {}: {err}",
                        cov.display()
                    ))
                })?;

            info!("Coverage file written to {}", cov.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }
        Ok(())
    }

    pub fn execute<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, ImplExecutionError> {
        self.execute_with_typed_sequences(run_root, per_hart, None)
    }

    /// Keep the non-streaming/replay path aligned with streaming: typed
    /// sequence mapping is required to attribute multi-row pseudo expansions
    /// to one logical source instruction.
    pub fn execute_with_typed_sequences<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, ImplExecutionError> {
        let run_root = run_root.as_ref();
        let harts = per_hart.len() as u32;
        self.ensure_dir(run_root)
            .map_err(ImplExecutionError::from)?;

        // Build program and objdump
        let build = self.build_program(per_hart)?;

        // Run kronos runner and capture stdout log
        let log_path = self.config.run_root.join("kronos.log");

        let cov_path = if self.config.coverage_mode.is_enabled() {
            Some(self.config.run_root.join("coverage.dat"))
        } else {
            None
        };

        self.run_kronos(
            &build.executable_file,
            &log_path,
            cov_path.as_deref(),
            harts > 1,
        )?;

        // Parse logs
        let kronos_trace = parse_kronos_log(&log_path, (harts == 1).then_some(0))?;

        let mut perf = extract_perf_metrics_from_kronos_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            &build.disassembly_file,
            &kronos_trace,
            &log_path,
        )?;

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = kronos_section_labels_for_hart(harts, hart_id);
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
                .map_err(ImplExecutionError::from)?;
            let hart_output = build_execution_output(&kronos_trace, hart_id, &tracer);
            per_hart_out.insert(hart_id, hart_output);
        }
        if let Err(error) = populate_roi_metrics(&mut perf, &per_hart_out, &build.disassembly_file)
        {
            perf.notes.push(format!(
                "Kronos architectural trace is available but ROI metrics are unavailable: {error}"
            ));
        }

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
                emit(InstructionEvent::Failed { error });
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
                emit(InstructionEvent::Failed { error });
            }
        }
    }

    pub fn prepare_for_streaming(
        &self,
        run_root: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<PreparedExecution, ImplExecutionError> {
        self.ensure_dir(run_root).map_err(ImplExecutionError::from)?;
        let build = self.build_program(per_hart)?;
        let harts = per_hart.len() as u32;
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = kronos_section_labels_for_hart(harts, hart_id);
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
            .map_err(ImplExecutionError::from)?;
            tracers.insert(hart_id, tracer);
        }
        riscv_fuzz_toolchain::commit_prepared_elf(
            self.config.core_id.clone(),
            self.config.isa_base,
            run_root,
            &build,
            &tracers,
        )
        .map_err(ImplExecutionError::Generic)
    }

    fn execute_streaming_inner(
        &self,
        run_root: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, ImplExecutionError> {
        let harts = per_hart.len() as u32;
        self.ensure_dir(run_root)
            .map_err(ImplExecutionError::from)?;
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(ImplExecutionError::Generic(
                    "prepared Kronos provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_root, prepared)
                .map_err(ImplExecutionError::Generic)?
        } else {
            self.build_program(per_hart)?
        };
        let log_path = self.config.run_root.join("kronos.log");
        let cov_path = if self.config.coverage_mode.is_enabled() {
            Some(self.config.run_root.join("coverage.dat"))
        } else {
            None
        };

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = kronos_section_labels_for_hart(harts, hart_id);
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
            .map_err(ImplExecutionError::from)?;
            tracers.insert(hart_id, tracer);
        }

        let cov_mode = self.config.coverage_mode;
        let use_cov = cov_mode.is_enabled();
        let kronos = self.get_kronos_binary(cov_mode, harts > 1)?;
        let tohost = self.resolve_tohost_addr(&build.executable_file)?;
        let mut cmd = Command::new(kronos);
        cmd.arg(&build.executable_file)
            .arg("--tohost")
            .arg(format!("0x{tohost:x}"))
            .arg("--max-cycles")
            .arg("2000000")
            .arg("--log")
            .arg("reg,mem,trap,inst");
        if use_cov && let Some(path) = cov_path.as_deref() {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(ImplExecutionError::from)?;
            }
            cmd.arg("--covfile").arg(path);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Running Kronos streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            ImplExecutionError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child.stdout.take().ok_or_else(|| {
            ImplExecutionError::Generic("failed to capture kronos_rv32 stdout".into())
        })?;
        let stderr_reader = child.stderr.take().ok_or_else(|| {
            ImplExecutionError::Generic("failed to capture kronos_rv32 stderr".into())
        })?;

        let (stdout_tx, stdout_rx) =
            std::sync::mpsc::sync_channel::<String>(STREAMING_LOG_QUEUE_CAPACITY);
        let stdout_handle = thread::spawn(move || -> Result<Vec<String>, io::Error> {
            let mut lines = Vec::new();
            for line in BufReader::new(stdout_reader).lines() {
                let line = line?;
                if stdout_tx.send(line.clone()).is_err() {
                    break;
                }
                lines.push(line);
            }
            Ok(lines)
        });
        let stderr_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            BufReader::new(stderr_reader).read_to_end(&mut buffer)?;
            Ok(buffer)
        });

        let mut delta = StreamingOutputDelta::new();
        let mut stdout_lines = Vec::new();
        let mut lines_since_parse = 0usize;
        let mut last_progress_at = Some(Instant::now());
        let mut timed_out = None;

        let status = loop {
            match stdout_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(line) => {
                    stdout_lines.push(line);
                    lines_since_parse = lines_since_parse.saturating_add(1);
                    last_progress_at = Some(Instant::now());
                    if lines_since_parse >= STREAMING_PARSE_BATCH_LINES {
                        lines_since_parse = 0;
                        let text = stdout_lines.join("\n");
                        let trace =
                            parse_kronos_log_reader(Cursor::new(text), (harts == 1).then_some(0))?;
                        if trace.has_content() {
                            let ready =
                                streaming_snapshot_from_kronos_trace(&trace, &tracers, false);
                            let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
                            if !keep_going {
                                // Disconnect the bounded receiver before joining
                                // the reader.  Otherwise a reader blocked on a
                                // full queue could outlive the killed child and
                                // deadlock the early-stop path.
                                drop(stdout_rx);
                                let _ = kill_child_process_group(&mut child);
                                let _ = child.wait();
                                let joined_stdout_lines =
                                    join_line_thread(stdout_handle, "stdout")?;
                                if joined_stdout_lines.len() > stdout_lines.len() {
                                    stdout_lines = joined_stdout_lines;
                                }
                                let stderr_bytes = join_byte_thread(stderr_handle, "stderr")?;
                                // Cancellation is a successful control path,
                                // but its partial logs are still valuable for
                                // proving where the provider stopped.
                                let _ = persist_streaming_early_stop_artifacts(
                                    run_root,
                                    &stdout_lines,
                                    &stderr_bytes,
                                );
                                return Ok(None);
                            }
                        }
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
            }

            if let Some(exit_status) = child.try_wait().map_err(|error| {
                ImplExecutionError::Generic(format!("kronos_rv32 try_wait failed: {error}"))
            })? {
                // The child may exit while the reader still owns a few
                // queued lines.  Drain them before joining so bounded
                // backpressure cannot strand the reader on a full channel.
                while let Ok(line) = stdout_rx.recv() {
                    stdout_lines.push(line);
                }
                break exit_status;
            }

            let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                timed_out = Some(timeout);
                drop(stdout_rx);
                let _ = kill_child_process_group(&mut child);
                break child.wait().map_err(ImplExecutionError::from)?;
            }
        };

        let joined_stdout_lines = join_line_thread(stdout_handle, "stdout")?;
        if joined_stdout_lines.len() > stdout_lines.len() {
            stdout_lines = joined_stdout_lines;
        }
        let stderr_bytes = join_byte_thread(stderr_handle, "stderr")?;
        let stdout = stdout_lines.join("\n");
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();
        fs::write(&log_path, &stdout).map_err(ImplExecutionError::from)?;
        if !stderr.trim().is_empty() {
            let stderr_path = self.config.run_root.join("kronos.stderr.log");
            let _ = fs::write(stderr_path, &stderr);
        }

        if let Some(timeout) = timed_out {
            return Err(ImplExecutionError::from(ProcessError::TimedOut {
                command: command_display,
                timeout,
            }));
        }
        if !status.success() {
            return Err(ImplExecutionError::Generic(format!(
                "kronos_rv32 exited with non-zero status: {:?}\nstderr: {}",
                status.code(),
                stderr
            )));
        }

        let trace =
            parse_kronos_log_reader(Cursor::new(stdout.as_bytes()), (harts == 1).then_some(0))?;
        let ready = streaming_snapshot_from_kronos_trace(&trace, &tracers, true);
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }

        if let Some(cov) = cov_path.as_deref()
            && self.config.coverage_mode.is_enabled()
        {
            if !cov.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "coverage enabled but coverage file is missing: {}",
                    cov.display()
                )));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov).map_err(|err| {
                    ImplExecutionError::Generic(format!(
                        "coverage enabled but failed to parse {}: {err}",
                        cov.display()
                    ))
                })?;
            info!("Coverage file written to {}", cov.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }

        let mut perf = PerfMetrics {
            global_cycles: parse_global_cycles_from_text(&stdout),
            ..Default::default()
        };
        if let Err(error) = populate_roi_metrics(&mut perf, &ready, &build.disassembly_file) {
            perf.notes.push(format!(
                "Kronos architectural trace is available but ROI metrics are unavailable: {error}"
            ));
        }
        Ok(Some(perf))
    }
}

fn streaming_snapshot_from_kronos_trace(
    trace: &KronosTrace,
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
            .map(|hart_id| {
                let stable = trace
                    .instruction_timings
                    .iter()
                    .filter(|(key, _)| key.hart_id == *hart_id)
                    .filter_map(|(_, entry)| entry.timing.clk_start.or(entry.timing.clk_end))
                    .max();
                (*hart_id, stable)
            })
            .collect::<BTreeMap<_, _>>();
        filter_per_hart_output_for_streaming(&per_hart, tracers, &stable_before_cycle_by_hart)
    }
}

fn populate_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), ImplExecutionError> {
    for (&hart_id, output) in per_hart {
        let begin_symbol = format!("cx_roi_begin_h{hart_id}");
        let end_symbol = format!("cx_roi_end_h{hart_id}");
        let begin_pc = disassembly_symbol_address(disassembly_path, &begin_symbol)
            .map_err(ImplExecutionError::from)?
            .ok_or_else(|| ImplExecutionError::Generic(format!("missing {begin_symbol}")))?;
        let end_pc = disassembly_symbol_address(disassembly_path, &end_symbol)
            .map_err(ImplExecutionError::from)?
            .ok_or_else(|| ImplExecutionError::Generic(format!("missing {end_symbol}")))?;
        let roi = HartPerfMetrics::measure_roi(output, begin_pc, end_pc)
            .map_err(|error| ImplExecutionError::Generic(error.to_string()))?;
        perf.per_hart.insert(hart_id, roi);
    }
    Ok(())
}

fn filter_per_hart_output_for_streaming(
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    tracers: &BTreeMap<u32, Tracer>,
    stable_before_cycle_by_hart: &BTreeMap<u32, Option<u64>>,
) -> BTreeMap<u32, HartExecutionOutput> {
    per_hart
        .iter()
        .map(|(hart_id, hart)| {
            let filtered = tracers
                .get(hart_id)
                .map(|tracer| {
                    filter_hart_output_for_streaming(
                        hart,
                        tracer,
                        stable_before_cycle_by_hart.get(hart_id).copied().flatten(),
                    )
                })
                .unwrap_or_else(|| HartExecutionOutput {
                    hart_id: hart.hart_id,
                    instructions: Vec::new(),
                });
            (*hart_id, filtered)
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
    let Some(cycle) = instruction.timing.clk_start.or(instruction.timing.clk_end) else {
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
    if scalar_store_width(op).is_some() {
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

fn expected_destination_registers_for_traced_instruction(
    trace_instruction: &TracedInstruction,
) -> HashSet<String> {
    trace_instruction
        .parsed_disassembly
        .as_ref()
        .or(trace_instruction.source_instruction.as_ref())
        .map(destination_registers_for_instruction)
        .unwrap_or_default()
}

fn join_line_thread(
    handle: thread::JoinHandle<Result<Vec<String>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<String>, ImplExecutionError> {
    handle
        .join()
        .map_err(|_| ImplExecutionError::Generic(format!("kronos {stream_name} reader panicked")))?
        .map_err(ImplExecutionError::from)
}

fn join_byte_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, ImplExecutionError> {
    handle
        .join()
        .map_err(|_| ImplExecutionError::Generic(format!("kronos {stream_name} reader panicked")))?
        .map_err(ImplExecutionError::from)
}

fn extract_perf_metrics_from_kronos_trace(
    _isa_base: ISABase,
    _riscv_impl: String,
    _harts: u32,
    _perf_enabled: bool,
    _dump_path: &Path,
    _trace: &KronosTrace,
    log_path: &Path,
) -> Result<PerfMetrics, ImplExecutionError> {
    let log_text = fs::read_to_string(log_path).map_err(|err| {
        ImplExecutionError::from(io::Error::new(
            err.kind(),
            format!("failed to read Kronos log {}: {err}", log_path.display()),
        ))
    })?;

    Ok(PerfMetrics {
        global_cycles: parse_global_cycles_from_text(&log_text),
        ..Default::default()
    })
}

fn build_execution_output(
    trace: &KronosTrace,
    target_hart_id: u32,
    tracer: &Tracer,
) -> HartExecutionOutput {
    let terminal_records = trace
        .terminal_records
        .iter()
        .filter(|record| record.hart_id == target_hart_id)
        .cloned()
        .collect::<Vec<_>>();
    if !terminal_records.is_empty() {
        let mut output = build_dynamic_hart_execution_output(
            tracer,
            target_hart_id,
            terminal_records
                .into_iter()
                .map(|record| DynamicInstructionRecord {
                    pc: record.pc,
                    exceptions: record.exceptions,
                    register_writes: record.register_writes,
                    memory_writes: record.memory_writes,
                    timing: record.timing,
                    machine_encoding: None,
                }),
        );
        prefer_observed_instruction_for_single_row_lla(&mut output, tracer);
        return output;
    }
    let observed_pcs = trace
        .register_writes
        .keys()
        .filter(|key| key.hart_id == target_hart_id)
        .map(|key| key.pc)
        .chain(
            trace
                .memory_writes
                .keys()
                .filter(|key| key.hart_id == target_hart_id)
                .map(|key| key.pc),
        )
        .chain(
            trace
                .exceptions
                .values()
                .filter(|event| event.hart_id == target_hart_id)
                .map(|event| event.pc),
        )
        .chain(
            trace
                .instruction_timings
                .keys()
                .filter(|key| key.hart_id == target_hart_id)
                .map(|key| key.pc),
        )
        .collect::<Vec<_>>();

    build_raw_hart_execution_output(
        tracer,
        target_hart_id,
        observed_pcs,
        |pc| {
            let key = TraceKey::new(target_hart_id, pc);
            latest_register_writes_for_key(trace, key)
        },
        |pc| {
            let key = TraceKey::new(target_hart_id, pc);
            let mut mems = trace
                .memory_writes
                .get(&key)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .flat_map(|write| write.bytes.iter())
                .map(|byte| TraitMemValue {
                    addr: byte.addr,
                    value: byte.value,
                })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            // A PC may trap more than once (mret back into the faulting
            // instruction); report every distinct exception observed.
            let mut causes = trace
                .exceptions
                .values()
                .filter(|event| event.hart_id == target_hart_id && event.pc == pc)
                .map(|event| {
                    ExceptionCause::from_code(event.mcause, format!("0x{:x}", event.mcause))
                })
                .collect::<Vec<_>>();
            causes.sort_by_key(|cause| cause.code);
            causes.dedup();
            causes
        },
        |pc| {
            let key = TraceKey::new(target_hart_id, pc);
            let mut timing_opt: Option<(u64, InstructionTiming)> = None;
            if let Some(writes) = trace.register_writes.get(&key) {
                for write in writes {
                    if write.timing.is_recorded()
                        && timing_opt
                            .as_ref()
                            .map(|(cycle, _)| write.cycle >= *cycle)
                            .unwrap_or(true)
                    {
                        timing_opt = Some((write.cycle, write.timing.clone()));
                    }
                }
            }
            if let Some(writes) = trace.memory_writes.get(&key) {
                for write in writes {
                    if write.timing.is_recorded()
                        && timing_opt
                            .as_ref()
                            .map(|(cycle, _)| write.cycle >= *cycle)
                            .unwrap_or(true)
                    {
                        timing_opt = Some((write.cycle, write.timing.clone()));
                    }
                }
            }
            if let Some(event) = trace
                .exceptions
                .values()
                .filter(|event| event.hart_id == target_hart_id && event.pc == pc)
                .max_by_key(|event| event.cycle)
                && event.timing.is_recorded()
                && timing_opt
                    .as_ref()
                    .map(|(cycle, _)| event.cycle >= *cycle)
                    .unwrap_or(true)
            {
                timing_opt = Some((event.cycle, event.timing.clone()));
            }
            if let Some(inst_timing) = trace.instruction_timings.get(&key)
                && inst_timing.timing.is_recorded()
                && timing_opt
                    .as_ref()
                    .map(|(cycle, _)| inst_timing.cycle >= *cycle)
                    .unwrap_or(true)
            {
                timing_opt = Some((inst_timing.cycle, inst_timing.timing.clone()));
            }
            timing_opt.map(|(_, timing)| timing).unwrap_or_default()
        },
    )
}

/// A linked `lla` can collapse to one real instruction when the symbol is
/// within the immediate range (for example, `addi x8, x0, 1664`). Preserve
/// that observed instruction in the dynamic output so exact evidence can
/// attribute its concrete write and use it as a dependency source. Keep the
/// typed pseudo for multi-row expansions, where each AUIPC/ADDI component
/// must remain associated with the same logical source instruction.
fn prefer_observed_instruction_for_single_row_lla(
    output: &mut HartExecutionOutput,
    tracer: &Tracer,
) {
    for row in &mut output.instructions {
        let Some(trace_inst_id) = row.trace_inst_id else {
            continue;
        };
        let Some(static_pcs) = tracer.get_pcs_for_trace_inst(trace_inst_id.local_index) else {
            continue;
        };
        if static_pcs.as_slice() != [row.pc] {
            continue;
        }
        let Some(traced) = tracer.instruction_for_pc(&row.pc) else {
            continue;
        };
        if !matches!(
            traced.source_instruction.as_ref(),
            Some(RiscvInstruction::Pseudo(
                PseudoInstruction::LoadLabelAddress { .. }
            ))
        ) {
            continue;
        }
        if let Some(observed) = traced.parsed_disassembly.clone() {
            row.instruction = observed;
        }
    }
}

fn latest_register_writes_for_key(trace: &KronosTrace, key: TraceKey) -> Vec<TraitRegisterValue> {
    let mut latest_by_register = BTreeMap::<String, (u64, u64)>::new();
    if let Some(writes) = trace.register_writes.get(&key) {
        for write in writes {
            let entry = latest_by_register
                .entry(write.reg.clone())
                .or_insert((write.cycle, write.value));
            if write.cycle >= entry.0 {
                *entry = (write.cycle, write.value);
            }
        }
    }

    latest_by_register
        .into_iter()
        .map(|(name, (_cycle, value))| TraitRegisterValue {
            name,
            value: u128::from(value),
            observed_bits: None,
        })
        .collect()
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

fn kronos_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "exit:")],
    }
}

fn parse_instruction_timing_from_line(line: &str) -> Result<InstructionTiming, LogParseError> {
    static TIMING_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\bclk_(start|end|span)\s*[:=]\s*([0-9][0-9_]*)").unwrap());

    let mut clk_start = None;
    let mut clk_end = None;
    let mut clk_span = None;

    for cap in TIMING_RE.captures_iter(line) {
        let key = cap.get(1).map(|m| m.as_str()).unwrap_or_default();
        let raw = cap.get(2).map(|m| m.as_str()).unwrap_or_default();
        let normalized: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
        let value = normalized.parse::<u64>().map_err(|source| {
            capture_parse_error(ParseError::IntParseError {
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

    let legacy = InstructionTiming::new(clk_start, clk_end, clk_span);
    static V2_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"\btoken=(\d+)(?:\s+token_valid=[01])?\s+term_seq=(\d+)\s+instret_seq=(\d+)\s+retired=([01])\s+trap=([01])\s+intr=([01])\s+start_kind=backend_alloc\s+end_kind=(arch_commit|precise_trap)",
        )
        .unwrap()
    });
    let Some(capture) = V2_RE.captures(line) else {
        return Ok(legacy);
    };
    let token = parse_dec_u64_field(&capture[1])?;
    let term_seq = parse_dec_u64_field(&capture[2])?;
    let instret_seq = parse_dec_u64_field(&capture[3])?;
    let retired = &capture[4] == "1";
    let trap = &capture[5] == "1";
    let kind = match &capture[7] {
        "arch_commit" if retired && !trap => InstructionTerminalKind::ArchCommit,
        "precise_trap" if !retired && trap => InstructionTerminalKind::PreciseTrap,
        _ => {
            return Err(LogParseError::InvalidLineFormat {
                line: line.to_string(),
            });
        }
    };
    let Some(start) = legacy.clk_start else {
        return Err(LogParseError::InvalidLineFormat {
            line: line.to_string(),
        });
    };
    let Some(end) = legacy.clk_end else {
        return Err(LogParseError::InvalidLineFormat {
            line: line.to_string(),
        });
    };
    let timing = InstructionTiming::new_v2(
        start,
        end,
        token,
        term_seq,
        retired.then_some(instret_seq),
        0,
        kind,
    );
    if timing.clk_span != legacy.clk_span || !timing.is_consistent() {
        return Err(LogParseError::InvalidLineFormat {
            line: line.to_string(),
        });
    }
    Ok(timing)
}

/// Kronos relocates the linked-at-0 ELF to this base and its trace reports
/// most PCs in offset space but some (e.g. after an indirect branch resolves to
/// an absolute target) in relocated space. The ELF disassembly the tracer is
/// built from is offset-space, so every event PC must be normalized back to
/// offset space for the trace to align with it.
const KRONOS_TRACE_PC_BASE: u64 = 0x8000_0000;

fn normalize_trace_pc(pc: u64) -> u64 {
    if pc >= KRONOS_TRACE_PC_BASE {
        pc - KRONOS_TRACE_PC_BASE
    } else {
        pc
    }
}

fn parse_optional_hart_id_from_line(line: &str) -> Result<Option<u32>, LogParseError> {
    static HART_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\bhart=(\d+)").unwrap());

    let Some(cap) = HART_RE.captures(line) else {
        return Ok(None);
    };
    let Some(raw) = cap.get(1) else {
        return Ok(None);
    };
    raw.as_str()
        .trim()
        .parse::<u32>()
        .map(Some)
        .map_err(|source| {
            capture_parse_error(ParseError::IntParseError {
                value: raw.as_str().trim().to_string(),
                source,
            })
        })
}

fn parse_optional_token_from_line(line: &str) -> Result<Option<u64>, LogParseError> {
    static TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\btoken=(\d+)").unwrap());
    TOKEN_RE
        .captures(line)
        .map(|capture| parse_dec_u64_field(&capture[1]))
        .transpose()
}

fn parse_hart_id_from_line_with_fallback(
    line: &str,
    missing_hart_fallback: Option<u32>,
) -> Result<u32, LogParseError> {
    if let Some(hart_id) = parse_optional_hart_id_from_line(line)? {
        return Ok(hart_id);
    }

    missing_hart_fallback.ok_or_else(|| LogParseError::MissingCaptureGroup {
        group: "hart".to_string(),
        line: line.to_string(),
    })
}

fn insert_exception_event(
    trace: &mut KronosTrace,
    event: ExceptionEvent,
    line: &str,
) -> Result<(), LogParseError> {
    // The same (hart, pc) may legitimately trap more than once when an
    // exception handler mrets back into the faulting instruction and it faults
    // again at a later token/term_seq/cycle. Only a genuine repeat — the exact
    // same token identity at the same (hart, pc) — is trace corruption.
    let duplicate = |existing: &ExceptionEvent| {
        existing.hart_id == event.hart_id
            && existing.pc == event.pc
            && match (existing.timing.token, event.timing.token) {
                // Both sides carry a token: a repeated token at the same
                // (hart, pc) is corruption even across cycles.
                (Some(a), Some(b)) => a == b,
                // Otherwise fall back to term_seq, then to the cycle counter.
                (None, None) => match (existing.timing.term_seq, event.timing.term_seq) {
                    (Some(a), Some(b)) => a == b,
                    _ => existing.cycle == event.cycle,
                },
                (_, _) => false,
            }
    };
    if let Some(existing) = trace
        .exceptions
        .values()
        .find(|existing| duplicate(existing))
    {
        return Err(LogParseError::InvalidLineFormat {
            line: format!(
                "duplicate exception for hart={} pc=0x{:x}: existing mcause=0x{:x} cycle={}, new mcause=0x{:x} cycle={}, source={}",
                event.hart_id,
                event.pc,
                existing.mcause,
                existing.cycle,
                event.mcause,
                event.cycle,
                line
            ),
        });
    }
    let key = ExceptionKey::new(&event);
    trace.exceptions.insert(key, event);
    Ok(())
}

fn parse_kronos_log<P: AsRef<Path>>(
    path: P,
    missing_trap_hart_fallback: Option<u32>,
) -> Result<KronosTrace, LogParseError> {
    let f = File::open(path.as_ref()).map_err(|e| LogParseError::LogFileReadError {
        path: path.as_ref().to_path_buf(),
        source: e,
    })?;
    parse_kronos_log_reader(BufReader::new(f), missing_trap_hart_fallback)
}

fn parse_kronos_log_reader<R: BufRead>(
    reader: R,
    missing_trap_hart_fallback: Option<u32>,
) -> Result<KronosTrace, LogParseError> {
    let re_inst = Regex::new(r"^\[INST\]\s+pc=0x([0-9a-fA-F]+)").unwrap();
    let re_reg =
        Regex::new(r"^\[REG\]\s+pc=0x([0-9a-fA-F]+)\s+x(\d+)\s+<=\s+0x([0-9a-fA-F]+)").unwrap();
    let re_mem = Regex::new(r"^\[MEMW\]\s+pc=0x([0-9a-fA-F]+)\s+addr=0x([0-9a-fA-F]+)\s+data=0x([0-9a-fA-F]+)\s+mask=0x([0-9a-fA-F]+)").unwrap();
    let re_trap = Regex::new(r"^\[TRAP\]\s+pc=0x([0-9a-fA-F]+).+cause=0x([0-9a-fA-F]+)").unwrap();

    let mut trace = KronosTrace::default();
    let mut cycle: u64 = 0;
    for line in reader.lines() {
        let line = line.map_err(|source| LogParseError::LogFileReadError {
            path: PathBuf::from("<kronos-stream>"),
            source,
        })?;
        if let Some(c) = re_inst.captures(&line) {
            let pc = normalize_trace_pc(parse_hex_u64_field(&c[1])?);
            let hart_id = parse_hart_id_from_line_with_fallback(&line, missing_trap_hart_fallback)?;
            let timing = parse_instruction_timing_from_line(&line)?;
            trace
                .instruction_timings
                .entry(TraceKey::new(hart_id, pc))
                .and_modify(|prev| {
                    if cycle >= prev.cycle {
                        *prev = InstructionTimingEvent {
                            hart_id,
                            pc,
                            cycle,
                            timing: timing.clone(),
                        };
                    }
                })
                .or_insert_with(|| InstructionTimingEvent {
                    hart_id,
                    pc,
                    cycle,
                    timing: timing.clone(),
                });
            if timing.is_v2() {
                trace.terminal_records.push(TerminalRecord {
                    hart_id,
                    pc,
                    timing,
                    register_writes: Vec::new(),
                    memory_writes: Vec::new(),
                    exceptions: Vec::new(),
                });
            }
            cycle += 1;
            continue;
        }
        if let Some(c) = re_reg.captures(&line) {
            let pc = normalize_trace_pc(parse_hex_u64_field(&c[1])?);
            let rd = parse_dec_u8_field(&c[2])?;
            let val = parse_hex_u64_field(&c[3])?;
            let hart_id = parse_hart_id_from_line_with_fallback(&line, missing_trap_hart_fallback)?;
            let timing = parse_instruction_timing_from_line(&line)?;
            trace
                .register_writes
                .entry(TraceKey::new(hart_id, pc))
                .or_default()
                .push(RegisterWrite {
                    hart_id,
                    pc,
                    reg: format!("x{}", rd),
                    value: val,
                    cycle,
                    timing,
                });
            if let Some(token) = parse_optional_token_from_line(&line)?
                && let Some(record) =
                    trace.terminal_records.iter_mut().rev().find(|record| {
                        record.hart_id == hart_id && record.timing.token == Some(token)
                    })
            {
                record.register_writes.push(TraitRegisterValue {
                    name: format!("x{rd}"),
                    value: u128::from(val),
                    observed_bits: None,
                });
                record
                    .register_writes
                    .sort_by(|left, right| left.name.cmp(&right.name));
            }
            cycle += 1;
            continue;
        }
        if let Some(c) = re_mem.captures(&line) {
            let pc = normalize_trace_pc(parse_hex_u64_field(&c[1])?);
            let base = parse_hex_u64_field(&c[2])?;
            let data = parse_hex_u64_field(&c[3])?;
            let mask_u64 = parse_hex_u64_field(&c[4])?;
            let mask = u8::try_from(mask_u64).map_err(|_| {
                capture_parse_error(ParseError::ValueParseError {
                    text: c[4].trim().to_string(),
                })
            })?;
            let hart_id = parse_hart_id_from_line_with_fallback(&line, missing_trap_hart_fallback)?;
            let timing = parse_instruction_timing_from_line(&line)?;
            // expand bytes according to mask bits (bit i -> addr+ i)
            let mut bytes = Vec::new();
            let mut width = 0usize;
            for i in 0..4 {
                if (mask >> i) & 1 == 1 {
                    let b = ((data >> (8 * i)) & 0xFF) as u8;
                    bytes.push(MemoryWriteByte {
                        addr: base + i as u64,
                        value: b,
                    });
                    width += 1;
                }
            }
            let mut value_u64 = 0u64;
            for (i, b) in bytes.iter().enumerate() {
                value_u64 |= (b.value as u64) << (8 * i.min(7));
            }
            trace
                .memory_writes
                .entry(TraceKey::new(hart_id, pc))
                .or_default()
                .push(MemoryWrite {
                    hart_id,
                    pc,
                    addr: base,
                    value: value_u64,
                    width,
                    bytes: bytes.clone(),
                    cycle,
                    timing,
                });
            if let Some(token) = parse_optional_token_from_line(&line)?
                && let Some(record) =
                    trace.terminal_records.iter_mut().rev().find(|record| {
                        record.hart_id == hart_id && record.timing.token == Some(token)
                    })
            {
                record
                    .memory_writes
                    .extend(bytes.iter().map(|byte| TraitMemValue {
                        addr: byte.addr,
                        value: byte.value,
                    }));
                record.memory_writes.sort_by_key(|write| write.addr);
            }
            cycle += 1;
            continue;
        }
        if let Some(c) = re_trap.captures(&line) {
            let pc = normalize_trace_pc(parse_hex_u64_field(&c[1])?);
            let cause = parse_hex_u64_field(&c[2])?;
            let hart_id = parse_hart_id_from_line_with_fallback(&line, missing_trap_hart_fallback)?;
            let timing = parse_instruction_timing_from_line(&line)?;
            if line.contains("token_valid=0") || line.contains("end_kind=interrupt") {
                cycle += 1;
                continue;
            }
            insert_exception_event(
                &mut trace,
                ExceptionEvent {
                    hart_id,
                    pc,
                    mcause: cause,
                    cycle,
                    timing: timing.clone(),
                },
                &line,
            )?;
            if timing.is_v2() {
                trace.terminal_records.push(TerminalRecord {
                    hart_id,
                    pc,
                    timing,
                    register_writes: Vec::new(),
                    memory_writes: Vec::new(),
                    exceptions: vec![ExceptionCause::from_code(cause, format!("0x{cause:x}"))],
                });
            }
            cycle += 1;
            continue;
        }
    }
    Ok(trace)
}

