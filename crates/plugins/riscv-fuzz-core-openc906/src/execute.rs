use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::info;
use riscv_instruction::{AsmDecodeWithContext, IsaDecodeContext, RiscvInstruction};
use serde::Serialize;
use thiserror::Error;

use super::{
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ConfigError, ElfError, ExceptionCause, ExecutionOutput,
    FloatExtension, HartExecutionOutput, HartPerfMetrics, ISABase, ImplExecutionError,
    InstructionTerminalKind, InstructionTiming, LogParseError, MemValue as TraitMemValue,
    ParseError, PerHartTypedSequences, PerfMetrics, PreparedExecution, ProcessError,
    RegisterValue as TraitRegisterValue, TraceInstId, configure_command_process_group,
    kill_child_process_group, typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    tracer::{Tracer, build_raw_hart_execution_output, disassembly_symbol_address},
    write_binary_file,
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const CORE_NAME: &str = "openc906";
const STREAMING_COMMIT_HOLDBACK: usize = 1;
const STREAMING_PENDING_COMMIT_HOLDBACK: usize = 1;
const MAX_DELAYED_REGISTER_SIDE_EFFECT_CYCLE_DISTANCE: u64 = 1024;
const BINARY_ENV_RV64: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C";
const BINARY_ENV_RV64F: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C";
const BINARY_ENV_RV64FD: &str = "CX_RISCV_CORES_OPENC906_RV64FD_1C";
const BINARY_ENV_RV64_COV: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C_COV";
const BINARY_ENV_RV64F_COV: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C_COV";
const BINARY_ENV_RV64FD_COV: &str = "CX_RISCV_CORES_OPENC906_RV64FD_1C_COV";
const BINARY_ENV_RV64_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64F_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC906_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64FD_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC906_RV64FD_1C_COV_LIGHT";
const OPENC_SREC2VMEM_ASSET: &str = "openc_srec2vmem";
const OPENC_SREC2VMEM_ENV: &str = "CX_RISCV_CORES_OPENC_SREC2VMEM";
const TRACE_FILE_NAME: &str = "openc906_trace_hart_00000000.log";
const TRACE_SECTION_LABELS: &[(&str, &str)] = &[
    ("testcase_code:", "exit:"),
    ("trap_handler:", "trap_handler_end:"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderBinaryKind {
    LegacyWrapper,
    DirectElf,
}

#[derive(Debug)]
struct LaunchPlan {
    binary: PathBuf,
    args: Vec<OsString>,
    current_dir: PathBuf,
    trace_path: PathBuf,
    coverage_path: PathBuf,
}

#[derive(Debug, Error)]
pub enum OpenCError {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("OpenC906 binary not found: {path}")]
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

    #[error("malformed CX Trace V2 record: {detail}; line: {line}")]
    MalformedCxTraceV2 { detail: String, line: String },
}

impl From<OpenCError> for ImplExecutionError {
    fn from(value: OpenCError) -> Self {
        match value {
            OpenCError::ProcessError(err) => err.into(),
            OpenCError::LogParseError(err) => err.into(),
            OpenCError::ParseError(err) => err.into(),
            OpenCError::ElfError(err) => err.into(),
            OpenCError::IoError(err) => err.into(),
            other => ImplExecutionError::Other(Box::new(other)),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub hart: u32,
    pub index: u8,
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub hart: u32,
    pub pc: u64,
    pub address: u64,
    pub value: u128,
    pub mask: u64,
    pub bytes: Vec<(u64, u8)>,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub hart: u32,
    pub pc: u64,
    pub code: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingStoreWrite {
    pub hart: u32,
    pub pc: Option<u64>,
    pub cycle: u64,
    pub address: u64,
    pub value: u128,
    pub mask: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingRegisterWrite {
    pub hart: u32,
    pub pc: Option<u64>,
    pub cycle: u64,
    pub index: u8,
    pub value: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingFloatRegisterWrite {
    pub hart: u32,
    pub pc: Option<u64>,
    pub cycle: u64,
    pub index: u8,
    pub value: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CommitEvent {
    pub hart: u32,
    pub pc: u64,
    pub cycle: u64,
    pub observation_index: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct V2Terminal {
    pub hart: u32,
    pub pc: u64,
    pub instruction: u32,
    pub instruction_len: u8,
    pub cause: Option<u64>,
    pub privilege: u8,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct HartTraceState {
    pub register_writes: HashMap<u64, HashMap<String, RegisterWrite>>,
    pub memory_writes: HashMap<u64, HashMap<u64, MemoryWrite>>,
    pub pending_store_writes: Vec<PendingStoreWrite>,
    pub pending_register_writes: Vec<PendingRegisterWrite>,
    pub pending_float_register_writes: Vec<PendingFloatRegisterWrite>,
    pub exceptions: HashMap<u64, ExceptionEvent>,
    pub instruction_timings: HashMap<u64, InstructionTiming>,
    pub commit_pcs_by_cycle: HashMap<u64, u64>,
    pub commit_events: Vec<CommitEvent>,
    #[serde(skip)]
    pub commit_observation_by_pc: HashMap<u64, u64>,
    #[serde(skip)]
    pub next_commit_observation_index: u64,
}

impl HartTraceState {
    fn has_content(&self) -> bool {
        !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.pending_store_writes.is_empty()
            || !self.pending_register_writes.is_empty()
            || !self.pending_float_register_writes.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
    }

    fn max_cycle(&self) -> Option<u64> {
        self.instruction_timings
            .values()
            .filter_map(|timing| timing.clk_start.or(timing.clk_end))
            .max()
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct OpenCTrace {
    pub harts: BTreeMap<u32, HartTraceState>,
    pub v2_terminals: Vec<V2Terminal>,
}

impl OpenCTrace {
    fn hart_state(&self, hart_id: u32) -> Option<&HartTraceState> {
        self.harts.get(&hart_id)
    }

    fn hart_state_mut(&mut self, hart_id: u32) -> &mut HartTraceState {
        self.harts.entry(hart_id).or_default()
    }

    fn has_content(&self) -> bool {
        !self.v2_terminals.is_empty() || self.harts.values().any(HartTraceState::has_content)
    }

    fn max_cycle(&self) -> Option<u64> {
        self.harts
            .values()
            .filter_map(HartTraceState::max_cycle)
            .chain(
                self.v2_terminals
                    .iter()
                    .filter_map(|terminal| terminal.timing.clk_end),
            )
            .max()
    }

    fn has_v2_for_hart(&self, hart_id: u32) -> bool {
        self.v2_terminals
            .iter()
            .any(|terminal| terminal.hart == hart_id)
    }

    fn commit_observation_index(&self, hart_id: u32, pc: u64) -> Option<u64> {
        self.hart_state(hart_id)?
            .commit_observation_by_pc
            .get(&pc)
            .copied()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct HartStreamingFrontier {
    max_stable_observation_index: Option<u64>,
    stable_before_cycle: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
    pub extension_override: Option<riscv_fuzz_plugin_api::IsaExtensions>,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
            extension_override: None,
        }
    }

    pub fn set_extension_override(&mut self, extensions: riscv_fuzz_plugin_api::IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    fn resolved_extensions(&self) -> riscv_fuzz_plugin_api::IsaExtensions {
        self.extension_override
            .clone()
            .unwrap_or_else(|| isa_profiles().for_isa(self.isa_base).extensions.clone())
    }

    fn binary_path(&self) -> Result<PathBuf, OpenCError> {
        if self.isa_base != ISABase::Rv64 {
            return Err(ConfigError::UnsupportedIsaBase {
                core_id: CORE_NAME.to_string(),
                isa_base: self.isa_base.to_string(),
            }
            .into());
        }

        let extensions = self.resolved_extensions();
        let profiles = isa_profiles();
        let profile = profiles.for_isa(self.isa_base);
        let float_extension = profile.active_float_extension(&extensions);
        let env_var = match (float_extension, self.coverage_mode) {
            (FloatExtension::None, coverage::CoverageMode::Off) => BINARY_ENV_RV64,
            (FloatExtension::F, coverage::CoverageMode::Off) => BINARY_ENV_RV64F,
            (FloatExtension::FD, coverage::CoverageMode::Off) => BINARY_ENV_RV64FD,
            (FloatExtension::None, coverage::CoverageMode::Full) => BINARY_ENV_RV64_COV,
            (FloatExtension::F, coverage::CoverageMode::Full) => BINARY_ENV_RV64F_COV,
            (FloatExtension::FD, coverage::CoverageMode::Full) => BINARY_ENV_RV64FD_COV,
            (FloatExtension::None, coverage::CoverageMode::Light) => BINARY_ENV_RV64_COV_LIGHT,
            (FloatExtension::F, coverage::CoverageMode::Light) => BINARY_ENV_RV64F_COV_LIGHT,
            (FloatExtension::FD, coverage::CoverageMode::Light) => BINARY_ENV_RV64FD_COV_LIGHT,
            (FloatExtension::FDQ, _) => {
                return Err(OpenCError::BuildElfError(
                    "OpenC906 metadata does not provide a Q-capable binary".to_string(),
                ));
            }
        };

        let value = env::var(env_var).map_err(|_| OpenCError::EnvVarNotSet {
            var: env_var.to_string(),
        })?;
        if value.trim().is_empty() {
            return Err(OpenCError::EnvVarNotSet {
                var: env_var.to_string(),
            });
        }
        let path = PathBuf::from(value);
        if !path.exists() {
            return Err(OpenCError::BinaryNotFound {
                path: path.display().to_string(),
            });
        }
        fs::canonicalize(&path).map_err(OpenCError::from)
    }
}

#[derive(Debug)]
pub struct OpenCExecutor {
    config: ExecutorConfig,
}

impl OpenCExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    pub fn compile_and_run_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<OpenCRunResult, OpenCError> {
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;
        if harts != 1 {
            return Err(ConfigError::InvalidConfiguration {
                message: format!("{CORE_NAME} supports only one hart, got {harts}"),
            }
            .into());
        }

        let program = build_asm(per_hart, self.config.isa_base)?;
        let asm_path = run_dir.join("program.S");
        fs::write(&asm_path, program)?;
        let build = build_elf_with_extensions(
            &asm_path,
            &self.config.resolved_extensions(),
            linker_script(),
        )?;

        self.run_emulator(run_dir, &build)?;
        Ok(OpenCRunResult {
            build,
            stdout_path: run_dir.join(format!("{CORE_NAME}_stdout.log")),
            stderr_path: run_dir.join(format!("{CORE_NAME}_stderr.log")),
            trace_path: run_dir.join(TRACE_FILE_NAME),
        })
    }

    pub fn execute<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, OpenCError> {
        self.execute_with_typed_sequences(run_folder, per_hart, None)
    }

    /// Completed execution shares the typed pseudo-expansion mapping with the
    /// streaming path.  Without it, replay can associate an intermediate
    /// relocation row with the logical source instruction.
    pub fn execute_with_typed_sequences<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, OpenCError> {
        let run_dir = run_folder.as_ref().to_owned();
        let run_result = self.compile_and_run_with_dir(&run_dir, per_hart)?;
        let trace = parse_trace_from_path(&run_result.trace_path)?;
        if !trace.has_content() {
            return Err(OpenCError::BuildElfError(format!(
                "{CORE_NAME} trace contained no commit records: {}",
                run_result.trace_path.display()
            )));
        }

        let extensions = self.config.resolved_extensions();
        let profiles = isa_profiles();
        let float_extension = profiles
            .for_isa(self.config.isa_base)
            .active_float_extension(&extensions);

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &run_result.build.disassembly_file,
                        TRACE_SECTION_LABELS,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &run_result.build.disassembly_file,
                        TRACE_SECTION_LABELS,
                        self.config.isa_base,
                    )
                }
                .map_err(|source| {
                    OpenCError::from(ElfError::DumpLoadFailed {
                        path: run_result.build.disassembly_file.clone(),
                        source,
                    })
                })?;
            per_hart_out.insert(
                hart_id,
                build_execution_output(&trace, hart_id, &tracer, float_extension, true)?,
            );
        }

        let mut perf = PerfMetrics {
            global_cycles: trace.max_cycle(),
            ..PerfMetrics::default()
        };
        populate_openc906_roi_metrics(
            &mut perf,
            &per_hart_out,
            &run_result.build.disassembly_file,
        )?;
        let mut output = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        output.per_hart = per_hart_out;
        output.perf = perf;
        Ok(output)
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
    ) -> Result<PreparedExecution, OpenCError> {
        let (build, tracers, _) = self.compile_for_streaming(run_dir, per_hart, typed_sequences, None)?;
        riscv_fuzz_toolchain::commit_prepared_elf(
            self.config.core_id.clone(),
            self.config.isa_base,
            run_dir,
            &build,
            &tracers,
        )
        .map_err(OpenCError::BuildElfError)
    }

    fn execute_streaming_inner(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, OpenCError> {
        let (build, tracers, float_extension) =
            self.compile_for_streaming(run_dir, per_hart, typed_sequences, prepared)?;
        let plan = self.build_launch_plan(run_dir, &build)?;
        let trace_path = plan.trace_path.clone();
        let coverage_path = plan.coverage_path.clone();

        let mut cmd = Command::new(&plan.binary);
        cmd.args(&plan.args);
        cmd.current_dir(&plan.current_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Launching {CORE_NAME} streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            OpenCError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other(format!("failed to capture {CORE_NAME} stdout")))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other(format!("failed to capture {CORE_NAME} stderr")))?;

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
        let mut last_complete_len = 0usize;
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut timed_out = None;
        let mut status = None;

        loop {
            let exited = if let Some(exit_status) = child.try_wait()? {
                status = Some(exit_status);
                true
            } else {
                false
            };
            let current_trace_size = fs::metadata(&trace_path)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            if current_trace_size != last_trace_size {
                last_trace_size = current_trace_size;
                last_progress_at = Some(Instant::now());
            }

            // Do not emit a snapshot after observing process exit here. The pipe-reader
            // threads may still be draining buffered output into the trace file, so that
            // snapshot is not necessarily final. The post-loop path joins those threads,
            // reads the complete file, and emits the one authoritative final snapshot.
            if !exited
                && let Some((trace_text, complete_len)) =
                    read_complete_utf8_prefix(&trace_path, false)?
                && complete_len != last_complete_len
            {
                last_complete_len = complete_len;
                let trace = parse_trace(Cursor::new(trace_text))?;
                if trace.has_content() {
                    let ready =
                        self.streaming_snapshot(&trace, &tracers, float_extension, false)?;
                    let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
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
        let stdout_path = run_dir.join(format!("{CORE_NAME}_stdout.log"));
        let stderr_path = run_dir.join(format!("{CORE_NAME}_stderr.log"));
        write_binary_file(&stdout_path, &stdout_bytes)?;
        write_binary_file(&stderr_path, &stderr_bytes)?;

        if let Some(limit) = timed_out {
            return Err(OpenCError::from(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }
        let status = match status {
            Some(status) => status,
            None => child.wait()?,
        };
        if !status.success() {
            return Err(OpenCError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: String::from_utf8_lossy(&stderr_bytes).to_string(),
            }));
        }
        if !trace_path.is_file() {
            return Err(OpenCError::BuildElfError(format!(
                "{CORE_NAME} completed but trace file is missing: {}",
                trace_path.display()
            )));
        }
        let trace = parse_trace_from_path(&trace_path)?;
        if !trace.has_content() {
            return Err(OpenCError::BuildElfError(format!(
                "{CORE_NAME} trace contained no commit records: {}",
                trace_path.display()
            )));
        }
        let ready = self.streaming_snapshot(&trace, &tracers, float_extension, true)?;
        let keep_going = delta.emit_per_hart_delta(&ready, true, emit);
        if !keep_going {
            return Ok(None);
        }

        if self.config.coverage_mode.is_enabled() {
            let cov_path = coverage_path;
            if !cov_path.is_file() {
                return Err(OpenCError::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "{CORE_NAME} coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    OpenCError::from(ProcessError::ProcessFailed {
                        command: command_display.clone(),
                        stderr: format!(
                            "{CORE_NAME} coverage parse failed for {}: {err}",
                            cov_path.display()
                        ),
                    })
                })?;
            info!("{CORE_NAME} coverage written to {}", cov_path.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }

        let mut perf = PerfMetrics {
            global_cycles: trace.max_cycle(),
            ..PerfMetrics::default()
        };
        populate_openc906_roi_metrics(&mut perf, &ready, &build.disassembly_file)?;
        Ok(Some(perf))
    }

    fn compile_for_streaming(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
    ) -> Result<(ElfBuildResult, BTreeMap<u32, Tracer>, FloatExtension), OpenCError> {
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;
        if harts != 1 {
            return Err(ConfigError::InvalidConfiguration {
                message: format!("{CORE_NAME} supports only one hart, got {harts}"),
            }
            .into());
        }

        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(OpenCError::BuildElfError(
                    "prepared OpenC906 provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_dir, prepared)
                .map_err(OpenCError::BuildElfError)?
        } else {
            let program = build_asm(per_hart, self.config.isa_base)?;
            let asm_path = run_dir.join("program.S");
            fs::write(&asm_path, program)?;
            build_elf_with_extensions(
                &asm_path,
                &self.config.resolved_extensions(),
                linker_script(),
            )?
        };

        let extensions = self.config.resolved_extensions();
        let profiles = isa_profiles();
        let float_extension = profiles
            .for_isa(self.config.isa_base)
            .active_float_extension(&extensions);
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let tracer =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &build.disassembly_file,
                        TRACE_SECTION_LABELS,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &build.disassembly_file,
                        TRACE_SECTION_LABELS,
                        self.config.isa_base,
                    )
                }
                .map_err(|source| {
                    OpenCError::from(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source,
                    })
                })?;
            tracers.insert(hart_id, tracer);
        }

        Ok((build, tracers, float_extension))
    }

    fn streaming_snapshot(
        &self,
        trace: &OpenCTrace,
        tracers: &BTreeMap<u32, Tracer>,
        float_extension: FloatExtension,
        final_snapshot: bool,
    ) -> Result<BTreeMap<u32, HartExecutionOutput>, OpenCError> {
        let per_hart = tracers
            .iter()
            .map(|(hart_id, tracer)| {
                Ok((
                    *hart_id,
                    build_execution_output(
                        trace,
                        *hart_id,
                        tracer,
                        float_extension,
                        final_snapshot,
                    )?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>, OpenCError>>()?;
        if final_snapshot {
            Ok(per_hart)
        } else {
            let frontiers = streaming_frontiers_by_hart(trace);
            let mut filtered =
                filter_per_hart_output_for_streaming(&per_hart, tracers, trace, &frontiers);
            suppress_legacy_streaming_rows(trace, &mut filtered);
            Ok(filtered)
        }
    }

    fn ensure_work_dir(&self, dir: &Path) -> Result<(), OpenCError> {
        fs::create_dir_all(dir).map_err(OpenCError::from)
    }

    fn run_emulator(&self, run_dir: &Path, build: &ElfBuildResult) -> Result<(), OpenCError> {
        let plan = self.build_launch_plan(run_dir, build)?;
        let trace_path = plan.trace_path.clone();
        let coverage_path = plan.coverage_path.clone();

        let mut cmd = Command::new(&plan.binary);
        cmd.args(&plan.args);
        cmd.current_dir(&plan.current_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        let command_display = format!("{:?}", cmd);
        info!("Launching {CORE_NAME}: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            OpenCError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other(format!("failed to capture {CORE_NAME} stdout")))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other(format!("failed to capture {CORE_NAME} stderr")))?;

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

        let timeout = self.config.timeout;
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut timed_out = false;
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            let current_trace_size = fs::metadata(&trace_path)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            if current_trace_size != last_trace_size {
                last_trace_size = current_trace_size;
                last_progress_at = Some(Instant::now());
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

        let stdout_path = run_dir.join(format!("{CORE_NAME}_stdout.log"));
        let stderr_path = run_dir.join(format!("{CORE_NAME}_stderr.log"));
        write_binary_file(&stdout_path, &stdout_bytes)?;
        write_binary_file(&stderr_path, &stderr_bytes)?;

        if timed_out {
            return Err(OpenCError::from(ProcessError::TimedOut {
                command: command_display,
                timeout: timeout.unwrap_or_default(),
            }));
        }
        if !status.success() {
            return Err(OpenCError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: String::from_utf8_lossy(&stderr_bytes).to_string(),
            }));
        }
        if !trace_path.is_file() {
            return Err(OpenCError::BuildElfError(format!(
                "{CORE_NAME} completed but trace file is missing: {}",
                trace_path.display()
            )));
        }
        if self.config.coverage_mode.is_enabled() {
            let cov_path = coverage_path;
            if !cov_path.is_file() {
                return Err(OpenCError::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "{CORE_NAME} coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    OpenCError::from(ProcessError::ProcessFailed {
                        command: command_display.clone(),
                        stderr: format!(
                            "{CORE_NAME} coverage parse failed for {}: {err}",
                            cov_path.display()
                        ),
                    })
                })?;
            info!("{CORE_NAME} coverage written to {}", cov_path.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }
        Ok(())
    }

    fn build_launch_plan(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
    ) -> Result<LaunchPlan, OpenCError> {
        let binary = self.config.binary_path()?;
        if !is_command_available(&binary) {
            return Err(OpenCError::BinaryNotFound {
                path: binary.display().to_string(),
            });
        }

        let elf_path = canonicalize_existing(&build.executable_file)?;
        let trace_dir = fs::canonicalize(run_dir)?;
        let sim_dir = trace_dir.join("sim");
        let work_dir = sim_dir.join("work");
        fs::create_dir_all(&work_dir)?;

        let trace_path = trace_dir.join(TRACE_FILE_NAME);
        if trace_path.exists() {
            fs::remove_file(&trace_path)?;
        }

        let coverage_path = trace_dir.join("coverage.dat");
        if self.config.coverage_mode.is_enabled() && coverage_path.exists() {
            fs::remove_file(&coverage_path)?;
        }

        let kind = detect_provider_binary_kind(&binary)?;
        let (current_dir, args) = match kind {
            ProviderBinaryKind::LegacyWrapper => {
                let mut args = vec![
                    OsString::from("--elf"),
                    elf_path.clone().into_os_string(),
                    OsString::from("--trace-dir"),
                    trace_dir.clone().into_os_string(),
                    OsString::from("--run-dir"),
                    sim_dir.into_os_string(),
                ];
                if let Some(timeout) = self.config.timeout {
                    args.push(OsString::from("--timeout"));
                    args.push(OsString::from(timeout.as_secs().max(1).to_string()));
                }
                (run_dir.to_path_buf(), args)
            }
            ProviderBinaryKind::DirectElf => {
                prepare_direct_runtime_inputs(&binary, &elf_path, &work_dir, &trace_path)?;
                (
                    work_dir,
                    vec![
                        OsString::from(format!("+cx_trace={}", trace_path.display())),
                        OsString::from(format!("+covfile={}", coverage_path.display())),
                    ],
                )
            }
        };

        Ok(LaunchPlan {
            binary,
            args,
            current_dir,
            trace_path,
            coverage_path,
        })
    }
}

#[derive(Debug)]
pub struct OpenCRunResult {
    pub build: ElfBuildResult,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
    pub trace_path: PathBuf,
}

fn parse_trace_from_path(path: &Path) -> Result<OpenCTrace, OpenCError> {
    let file = fs::File::open(path)?;
    parse_trace(BufReader::new(file))
}

fn read_complete_utf8_prefix(
    path: &Path,
    include_trailing_partial: bool,
) -> Result<Option<(String, usize)>, OpenCError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(OpenCError::from(error)),
    };
    if bytes.is_empty() {
        return Ok(None);
    }

    let complete_len = if include_trailing_partial {
        bytes.len()
    } else {
        let Some(complete_len) = bytes
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map(|index| index + 1)
        else {
            return Ok(None);
        };
        complete_len
    };

    Ok(Some((
        String::from_utf8_lossy(&bytes[..complete_len]).into_owned(),
        complete_len,
    )))
}

fn join_log_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, OpenCError> {
    handle
        .join()
        .map_err(|_| {
            OpenCError::from(io::Error::other(format!(
                "{CORE_NAME} {stream_name} reader panicked"
            )))
        })?
        .map_err(OpenCError::from)
}

fn populate_openc906_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), OpenCError> {
    for (&hart_id, output) in per_hart {
        if !output.instructions.iter().any(|row| row.timing.is_v2()) {
            continue;
        }
        let begin_symbol = format!("cx_roi_begin_h{hart_id}");
        let end_symbol = format!("cx_roi_end_h{hart_id}");
        let begin_pc =
            disassembly_symbol_address(disassembly_path, &begin_symbol)?.ok_or_else(|| {
                OpenCError::BuildElfError(format!("missing ROI marker {begin_symbol}"))
            })?;
        let end_pc = disassembly_symbol_address(disassembly_path, &end_symbol)?
            .ok_or_else(|| OpenCError::BuildElfError(format!("missing ROI marker {end_symbol}")))?;
        let metrics = HartPerfMetrics::measure_roi(output, begin_pc, end_pc)
            .map_err(|error| OpenCError::BuildElfError(error.to_string()))?;
        perf.per_hart.insert(hart_id, metrics);
    }
    Ok(())
}

fn parse_trace<R: BufRead>(reader: R) -> Result<OpenCTrace, OpenCError> {
    let mut trace = OpenCTrace::default();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("CXTRACE ") {
            if let Some(terminal) = parse_openc906_v2_terminal(trimmed)? {
                trace.v2_terminals.push(terminal);
            }
        } else if trimmed.starts_with("commit ") {
            parse_commit_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("store_raw ") {
            parse_store_raw_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("store ") {
            parse_store_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("regwrite ") {
            parse_regwrite_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("fpwrite ") {
            parse_fpwrite_line(&mut trace, trimmed)?;
        }
    }
    validate_openc906_v2_terminals(&trace.v2_terminals)?;
    validate_unique_trace_records(&trace)?;
    Ok(trace)
}

fn malformed_openc906_v2(line: &str, detail: impl Into<String>) -> OpenCError {
    OpenCError::MalformedCxTraceV2 {
        detail: detail.into(),
        line: line.to_string(),
    }
}

fn parse_v2_u64(line: &str, key: &str, raw: &str) -> Result<u64, OpenCError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        return u64::from_str_radix(hex, 16)
            .map_err(|_| malformed_openc906_v2(line, format!("invalid hexadecimal {key}={raw}")));
    }
    raw.parse::<u64>()
        .map_err(|_| malformed_openc906_v2(line, format!("invalid decimal {key}={raw}")))
}

fn parse_openc906_v2_terminal(line: &str) -> Result<Option<V2Terminal>, OpenCError> {
    let mut fields = HashMap::<&str, &str>::new();
    for field in line.split_whitespace().skip(1) {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        if fields.insert(key, value.trim_end_matches(',')).is_some() {
            return Err(malformed_openc906_v2(
                line,
                format!("duplicate field {key}"),
            ));
        }
    }
    if fields.get("v").copied() != Some("2") {
        return Err(malformed_openc906_v2(line, "CXTRACE record is not v=2"));
    }
    if fields.get("event").copied() != Some("inst_terminal") {
        return Ok(None);
    }
    let required = |key: &str| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| malformed_openc906_v2(line, format!("missing {key}")))
    };
    let decimal =
        |key: &str| -> Result<u64, OpenCError> { parse_v2_u64(line, key, required(key)?) };

    if required("core")? != CORE_NAME
        || required("start_kind")? != "backend_alloc"
        || required("start_valid")? != "1"
    {
        return Err(malformed_openc906_v2(
            line,
            "invalid core or backend allocation metadata",
        ));
    }

    let hart = u32::try_from(decimal("hart")?)
        .map_err(|_| malformed_openc906_v2(line, "hart does not fit u32"))?;
    if hart != 0 {
        return Err(malformed_openc906_v2(
            line,
            format!("OpenC906 only supports hart 0, got {hart}"),
        ));
    }
    let token = decimal("token")?;
    let term_seq = decimal("term_seq")?;
    let commit_slot = u32::try_from(decimal("commit_slot")?)
        .map_err(|_| malformed_openc906_v2(line, "commit_slot does not fit u32"))?;
    if commit_slot != 0 {
        return Err(malformed_openc906_v2(
            line,
            format!("single-retire OpenC906 requires commit_slot=0, got {commit_slot}"),
        ));
    }
    let pc = decimal("pc")?;
    let instruction = u32::try_from(decimal("insn")?)
        .map_err(|_| malformed_openc906_v2(line, "insn does not fit u32"))?;
    let instruction_len = u8::try_from(decimal("insn_len")?)
        .map_err(|_| malformed_openc906_v2(line, "insn_len does not fit u8"))?;
    if !matches!(instruction_len, 2 | 4) {
        return Err(malformed_openc906_v2(
            line,
            format!("insn_len must be 2 or 4, got {instruction_len}"),
        ));
    }
    if instruction_len == 2 && instruction > 0xffff {
        return Err(malformed_openc906_v2(
            line,
            format!("compressed instruction is wider than 16 bits: 0x{instruction:x}"),
        ));
    }

    let start = decimal("start_cycle")?;
    let end = decimal("end_cycle")?;
    let span = decimal("span")?;
    if start < 1 || end < start || span != end - start + 1 {
        return Err(malformed_openc906_v2(
            line,
            format!("invalid inclusive interval start={start} end={end} span={span}"),
        ));
    }

    let retired = required("retired")?;
    let trap = required("trap")?;
    let (terminal_kind, instret_seq) = match required("end_kind")? {
        "arch_commit" if retired == "1" && trap == "0" => (
            InstructionTerminalKind::ArchCommit,
            Some(decimal("instret_seq")?),
        ),
        "precise_trap" if retired == "0" && trap == "1" => {
            if required("instret_seq")? != "-" {
                return Err(malformed_openc906_v2(
                    line,
                    "precise trap requires instret_seq=-",
                ));
            }
            (InstructionTerminalKind::PreciseTrap, None)
        }
        other => {
            return Err(malformed_openc906_v2(
                line,
                format!("retired/trap disagree with end_kind={other}"),
            ));
        }
    };
    let cause = match terminal_kind {
        InstructionTerminalKind::ArchCommit => {
            if required("cause")? != "none" {
                return Err(malformed_openc906_v2(
                    line,
                    "normal commit requires cause=none",
                ));
            }
            None
        }
        InstructionTerminalKind::PreciseTrap => Some(decimal("cause")?),
    };
    let privilege = u8::try_from(decimal("priv")?)
        .map_err(|_| malformed_openc906_v2(line, "priv does not fit u8"))?;
    if privilege > 3 {
        return Err(malformed_openc906_v2(
            line,
            format!("priv is outside the RISC-V encoding: {privilege}"),
        ));
    }
    let timing = InstructionTiming::new_v2(
        start,
        end,
        token,
        term_seq,
        instret_seq,
        commit_slot,
        terminal_kind,
    );
    if timing.clk_span != Some(span) || !timing.is_consistent() {
        return Err(malformed_openc906_v2(
            line,
            "InstructionTiming rejected the terminal metadata",
        ));
    }
    Ok(Some(V2Terminal {
        hart,
        pc,
        instruction,
        instruction_len,
        cause,
        privilege,
        timing,
    }))
}

fn validate_openc906_v2_terminals(terminals: &[V2Terminal]) -> Result<(), OpenCError> {
    let mut tokens = HashSet::new();
    let mut next_term_seq = 0u64;
    let mut next_instret_seq = 0u64;
    for terminal in terminals {
        let token = terminal.timing.token.expect("V2 parser sets token");
        if !tokens.insert(token) {
            return Err(malformed_openc906_v2(
                "<aggregate>",
                format!("duplicate terminal token {token} on hart 0"),
            ));
        }
        let term_seq = terminal.timing.term_seq.expect("V2 parser sets term_seq");
        if term_seq != next_term_seq {
            return Err(malformed_openc906_v2(
                "<aggregate>",
                format!("term_seq={term_seq}, expected {next_term_seq}"),
            ));
        }
        next_term_seq = next_term_seq
            .checked_add(1)
            .ok_or_else(|| malformed_openc906_v2("<aggregate>", "term_seq overflow"))?;
        if terminal.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit) {
            if terminal.timing.instret_seq != Some(next_instret_seq) {
                return Err(malformed_openc906_v2(
                    "<aggregate>",
                    format!(
                        "instret_seq={:?}, expected {next_instret_seq}",
                        terminal.timing.instret_seq
                    ),
                ));
            }
            next_instret_seq = next_instret_seq
                .checked_add(1)
                .ok_or_else(|| malformed_openc906_v2("<aggregate>", "instret_seq overflow"))?;
        } else if terminal.timing.instret_seq.is_some() {
            return Err(malformed_openc906_v2(
                "<aggregate>",
                "precise trap unexpectedly consumed instret_seq",
            ));
        }
    }
    Ok(())
}

fn duplicate_line(message: impl Into<String>) -> OpenCError {
    OpenCError::from(LogParseError::InvalidLineFormat {
        line: message.into(),
    })
}

fn validate_unique_trace_records(trace: &OpenCTrace) -> Result<(), OpenCError> {
    for (&hart, hart_trace) in &trace.harts {
        for (&pc, writes) in &hart_trace.register_writes {
            let mut seen = HashMap::<&str, u64>::new();
            for (name, write) in writes {
                if let Some(previous) = seen.insert(name.as_str(), write.value) {
                    if previous != write.value {
                        return Err(duplicate_line(format!(
                            "{CORE_NAME}: conflicting register write for hart={hart} pc=0x{pc:x} {name}: 0x{previous:x} vs 0x{:x}",
                            write.value
                        )));
                    }
                    return Err(duplicate_line(format!(
                        "{CORE_NAME}: duplicate register write for hart={hart} pc=0x{pc:x} {name}"
                    )));
                }
            }
        }
    }

    for (&hart, hart_trace) in &trace.harts {
        for (&pc, writes) in &hart_trace.memory_writes {
            let mut seen = HashMap::<u64, (u128, u64)>::new();
            for (address, write) in writes {
                let current = (write.value, write.mask);
                if let Some(previous) = seen.insert(*address, current) {
                    if previous != current {
                        return Err(duplicate_line(format!(
                            "{CORE_NAME}: conflicting memory write for hart={hart} pc=0x{pc:x} addr=0x{address:x}"
                        )));
                    }
                    return Err(duplicate_line(format!(
                        "{CORE_NAME}: duplicate memory write for hart={hart} pc=0x{pc:x} addr=0x{address:x}"
                    )));
                }
            }
        }
    }

    let mut pending_gpr = HashMap::<(u32, u64, u8), u64>::new();
    for hart_trace in trace.harts.values() {
        for write in hart_trace
            .pending_register_writes
            .iter()
            .filter(|write| write.pc.is_some())
        {
            let pc = write.pc.expect("checked is_some");
            let key = (write.hart, pc, write.index);
            if let Some(previous) = pending_gpr.insert(key, write.value) {
                if previous != write.value {
                    return Err(duplicate_line(format!(
                        "{CORE_NAME}: conflicting pending register write for hart={} pc=0x{pc:x} x{}",
                        write.hart, write.index
                    )));
                }
                return Err(duplicate_line(format!(
                    "{CORE_NAME}: duplicate pending register write for hart={} pc=0x{pc:x} x{}",
                    write.hart, write.index
                )));
            }
        }
    }

    let mut pending_fpr = HashMap::<(u32, u64, u8), u64>::new();
    for hart_trace in trace.harts.values() {
        for write in hart_trace
            .pending_float_register_writes
            .iter()
            .filter(|write| write.pc.is_some())
        {
            let pc = write.pc.expect("checked is_some");
            let key = (write.hart, pc, write.index);
            if let Some(previous) = pending_fpr.insert(key, write.value) {
                if previous != write.value {
                    return Err(duplicate_line(format!(
                        "{CORE_NAME}: conflicting pending float register write for hart={} pc=0x{pc:x} f{}",
                        write.hart, write.index
                    )));
                }
                return Err(duplicate_line(format!(
                    "{CORE_NAME}: duplicate pending float register write for hart={} pc=0x{pc:x} f{}",
                    write.hart, write.index
                )));
            }
        }
    }

    let mut pending_mem = HashMap::<(u32, u64, u64), (u128, u64)>::new();
    for hart_trace in trace.harts.values() {
        for write in hart_trace
            .pending_store_writes
            .iter()
            .filter(|write| write.pc.is_some())
        {
            let pc = write.pc.expect("checked is_some");
            let key = (write.hart, pc, write.address);
            let current = (write.value, write.mask);
            if let Some(previous) = pending_mem.insert(key, current) {
                if previous != current {
                    return Err(duplicate_line(format!(
                        "{CORE_NAME}: conflicting pending store write for hart={} pc=0x{pc:x} addr=0x{:x}",
                        write.hart, write.address
                    )));
                }
                return Err(duplicate_line(format!(
                    "{CORE_NAME}: duplicate pending store write for hart={} pc=0x{pc:x} addr=0x{:x}",
                    write.hart, write.address
                )));
            }
        }
    }

    Ok(())
}

fn upsert_resolved_register_write(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    register: String,
    index: u8,
    value: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let (hart, pc) = key;
    let writes = trace
        .hart_state_mut(hart)
        .register_writes
        .entry(pc)
        .or_default();
    if let Some(previous) = writes.get_mut(&register) {
        if previous.value != value {
            // OpenC906 can emit late-arriving side-band register writes for the
            // same static pc. Keep the latest observation instead of treating
            // it as a hard conflict.
            previous.value = value;
        }
        merge_instruction_timing(&mut previous.timing, &timing);
        return Ok(());
    }
    writes.insert(
        register.clone(),
        RegisterWrite {
            hart,
            index,
            pc,
            register,
            value,
            timing,
        },
    );
    Ok(())
}

fn upsert_resolved_memory_write(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    address: u64,
    data: u128,
    mask: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let bytes = masked_bytes_u128(address, data, mask)?;
    if bytes.is_empty() {
        return Ok(());
    }

    let (hart, pc) = key;
    let writes = trace
        .hart_state_mut(hart)
        .memory_writes
        .entry(pc)
        .or_default();
    if let Some(previous) = writes.get_mut(&address) {
        if previous.bytes != bytes {
            // Merge byte lanes from multiple late observations of the same
            // static pc. Later bytes overwrite earlier bytes on overlap.
            let mut merged = BTreeMap::<u64, u8>::new();
            for (addr, byte) in previous.bytes.iter().copied() {
                merged.insert(addr, byte);
            }
            for (addr, byte) in bytes.iter().copied() {
                merged.insert(addr, byte);
            }
            previous.bytes = merged.into_iter().collect();
            let (merged_value, merged_mask) = reconstruct_masked_u128(address, &previous.bytes)?;
            previous.value = merged_value;
            previous.mask = merged_mask;
        }
        merge_instruction_timing(&mut previous.timing, &timing);
        return Ok(());
    }
    writes.insert(
        address,
        MemoryWrite {
            hart,
            pc,
            address,
            value: data,
            mask,
            bytes,
            timing,
        },
    );
    Ok(())
}

fn reconstruct_masked_u128(address: u64, bytes: &[(u64, u8)]) -> Result<(u128, u64), OpenCError> {
    let beat_base = address & !0xf;
    let mut value = 0u128;
    let mut mask = 0u64;
    for (byte_addr, byte) in bytes {
        let lane = byte_addr.checked_sub(beat_base).ok_or_else(|| {
            duplicate_line(format!(
                "{CORE_NAME}: reconstructed memory byte 0x{byte_addr:x} is below beat base 0x{beat_base:x}"
            ))
        })?;
        if lane >= 16 {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: reconstructed memory byte lane {lane} exceeds 128-bit trace data at 0x{address:x}"
            )));
        }
        value |= u128::from(*byte) << (lane * 8);
        mask |= 1u64 << lane;
    }
    Ok((value, mask))
}

fn parse_commit_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut rd = None;
    let mut rd_val = None;
    let mut rd2 = None;
    let mut rd2_val = None;
    let mut mem_addr = None;
    let mut mem_mask = None;
    let mut mem_data = None;
    let mut exc_cause = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "rd" => rd = parse_register(value)?,
            "rd_val" => rd_val = Some(parse_prefixed_hex_u64(value)?),
            "rd2" => rd2 = parse_register(value)?,
            "rd2_val" => rd2_val = Some(parse_prefixed_hex_u64(value)?),
            "mem_addr" => mem_addr = Some(parse_prefixed_hex_u64(value)?),
            "mem_mask" => mem_mask = Some(parse_prefixed_hex_u64(value)?),
            "mem_data" => mem_data = Some(parse_prefixed_hex_u64(value)?),
            "exc_cause" => exc_cause = Some(parse_decimal_u64(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let pc = pc.ok_or_else(|| invalid_line(trimmed))?;
    let cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    insert_commit_cycle_pc(trace, hart, cycle, pc)?;
    let timing = InstructionTiming::new(Some(cycle), Some(cycle), Some(1));
    let key = (hart, pc);
    insert_instruction_timing(trace, key, timing.clone())?;

    validate_register_tuple("rd", rd, rd_val, trimmed)?;
    validate_register_tuple("rd2", rd2, rd2_val, trimmed)?;
    validate_memory_tuple(mem_addr, mem_mask, mem_data, trimmed)?;

    if let (Some(index), Some(value)) = (rd, rd_val) {
        insert_register_write(trace, key, index, value, timing.clone())?;
    }
    if let (Some(index), Some(value)) = (rd2, rd2_val) {
        insert_register_write(trace, key, index, value, timing.clone())?;
    }
    if let (Some(address), Some(mask), Some(data)) = (mem_addr, mem_mask, mem_data) {
        insert_memory_write(trace, key, address, data as u128, mask, timing.clone())?;
    }
    if let Some(code) = exc_cause {
        insert_exception(trace, key, code, timing)?;
    }
    Ok(())
}

fn insert_commit_cycle_pc(
    trace: &mut OpenCTrace,
    hart: u32,
    cycle: u64,
    pc: u64,
) -> Result<(), OpenCError> {
    let hart_trace = trace.hart_state_mut(hart);
    if let Some(previous) = hart_trace.commit_pcs_by_cycle.get(&cycle) {
        if *previous != pc {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: conflicting commit pcs for hart={hart} cycle={cycle}: 0x{previous:x} vs 0x{pc:x}"
            )));
        }
        return Ok(());
    }
    hart_trace.commit_pcs_by_cycle.insert(cycle, pc);
    let current_observation_index = hart_trace.next_commit_observation_index;
    hart_trace.next_commit_observation_index += 1;
    hart_trace.commit_events.push(CommitEvent {
        hart,
        pc,
        cycle,
        observation_index: current_observation_index,
    });
    hart_trace
        .commit_observation_by_pc
        .entry(pc)
        .or_insert(current_observation_index);
    Ok(())
}

fn validate_register_tuple(
    field: &'static str,
    register: Option<u8>,
    value: Option<u64>,
    line: &str,
) -> Result<(), OpenCError> {
    if register.is_some() != value.is_some() {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: partial {field}/{field}_val tuple in trace line: {line}"
        )));
    }
    Ok(())
}

fn validate_memory_tuple(
    address: Option<u64>,
    mask: Option<u64>,
    data: Option<u64>,
    line: &str,
) -> Result<(), OpenCError> {
    let present = address.is_some() as u8 + mask.is_some() as u8 + data.is_some() as u8;
    if present != 0 && present != 3 {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: partial mem_addr/mem_mask/mem_data tuple in trace line: {line}"
        )));
    }
    Ok(())
}

fn parse_store_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut address = None;
    let mut mask = None;
    let mut data = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "addr" => address = Some(parse_prefixed_hex_u64(value)?),
            "mask" => mask = Some(parse_prefixed_hex_u64(value)?),
            "data" => data = Some(parse_prefixed_hex_u128(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    let address = address.ok_or_else(|| invalid_line(trimmed))?;
    let value = data.ok_or_else(|| invalid_line(trimmed))?;
    let mask = mask.ok_or_else(|| invalid_line(trimmed))?;

    if let Some(pc) = pc {
        let resolved_pc = pc;
        let timing = InstructionTiming::new(Some(cycle), Some(cycle), Some(1));
        let key = (hart, resolved_pc);
        insert_instruction_timing(trace, key, timing.clone())?;
        let bytes = masked_bytes_u128(address, value, mask)?;
        if bytes.is_empty() {
            return Ok(());
        }

        let (displaced, remove_pc_entry) = {
            let writes = trace
                .hart_state_mut(hart)
                .memory_writes
                .entry(resolved_pc)
                .or_default();
            if let Some(existing) = writes.get_mut(&address) {
                if existing.value == value && existing.mask == mask && existing.bytes == bytes {
                    merge_instruction_timing(&mut existing.timing, &timing);
                    return Ok(());
                }
                let displaced = writes.remove(&address);
                let remove_pc_entry = writes.is_empty();
                (displaced, remove_pc_entry)
            } else {
                writes.insert(
                    address,
                    MemoryWrite {
                        hart,
                        pc: resolved_pc,
                        address,
                        value,
                        mask,
                        bytes,
                        timing,
                    },
                );
                return Ok(());
            }
        };

        if remove_pc_entry {
            trace
                .hart_state_mut(hart)
                .memory_writes
                .remove(&resolved_pc);
        }
        if let Some(previous) = displaced {
            trace
                .hart_state_mut(hart)
                .pending_store_writes
                .push(PendingStoreWrite {
                    hart: previous.hart,
                    pc: None,
                    cycle: previous
                        .timing
                        .clk_end
                        .or(previous.timing.clk_start)
                        .unwrap_or(cycle),
                    address: previous.address,
                    value: previous.value,
                    mask: previous.mask,
                });
        }
        trace
            .hart_state_mut(hart)
            .pending_store_writes
            .push(PendingStoreWrite {
                hart,
                pc: None,
                cycle,
                address,
                value,
                mask,
            });
    } else {
        trace
            .hart_state_mut(hart)
            .pending_store_writes
            .push(PendingStoreWrite {
                hart,
                pc: None,
                cycle,
                address,
                value,
                mask,
            });
    }
    Ok(())
}

fn parse_store_raw_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut address = None;
    let mut bytes_vld = None;
    let mut data = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "raw_addr" => address = Some(parse_prefixed_hex_u64(value)?),
            "raw_bytes_vld" => bytes_vld = Some(parse_prefixed_hex_u64(value)? as u16),
            "raw_data" => data = Some(parse_prefixed_hex_u64(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let address = address.ok_or_else(|| invalid_line(trimmed))?;
    let raw_bytes_vld = bytes_vld.ok_or_else(|| invalid_line(trimmed))?;
    let raw_data = data.ok_or_else(|| invalid_line(trimmed))?;
    let bytes = decode_store_raw_bytes(address, raw_bytes_vld, raw_data, trimmed)?;
    let (value, mask) = reconstruct_masked_u128(address, &bytes)?;
    trace
        .hart_state_mut(hart)
        .pending_store_writes
        .push(PendingStoreWrite {
            hart,
            pc: None,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            address,
            value,
            mask,
        });
    Ok(())
}

fn decode_store_raw_bytes(
    address: u64,
    bytes_vld: u16,
    data: u64,
    line: &str,
) -> Result<Vec<(u64, u8)>, OpenCError> {
    let beat_base = address & !0xf;
    let byte_count = bytes_vld.count_ones() as usize;
    if byte_count > 8 {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: store_raw has more than 8 byte lanes active for line: {line}"
        )));
    }

    let mut bytes = Vec::with_capacity(byte_count);
    let mut source_index = 0usize;
    for lane in 0..16u64 {
        if (bytes_vld & (1u16 << lane)) == 0 {
            continue;
        }
        let byte = ((data >> (source_index * 8)) & 0xff) as u8;
        bytes.push((beat_base + lane, byte));
        source_index += 1;
    }
    Ok(bytes)
}

fn parse_regwrite_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut rd = None;
    let mut rd_val = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "rd" => rd = parse_register(value)?,
            "rd_val" => rd_val = Some(parse_prefixed_hex_u64(value)?),
            _ => {}
        }
    }

    let index = rd.ok_or_else(|| invalid_line(trimmed))?;
    if index != 0 {
        let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
        trace
            .hart_state_mut(hart)
            .pending_register_writes
            .push(PendingRegisterWrite {
                hart,
                pc,
                cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
                index,
                value: rd_val.ok_or_else(|| invalid_line(trimmed))?,
            });
    }
    Ok(())
}

fn parse_fpwrite_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut rd = None;
    let mut rd_val = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "rd" => rd = parse_float_register(value)?,
            "rd_val" => rd_val = Some(parse_prefixed_hex_u64(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .pending_float_register_writes
        .push(PendingFloatRegisterWrite {
            hart,
            pc,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            index: rd.ok_or_else(|| invalid_line(trimmed))?,
            value: rd_val.ok_or_else(|| invalid_line(trimmed))?,
        });
    Ok(())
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

fn insert_instruction_timing(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let (hart, pc) = key;
    let timings = &mut trace.hart_state_mut(hart).instruction_timings;
    if let Some(previous) = timings.get_mut(&pc) {
        merge_instruction_timing(previous, &timing);
        return Ok(());
    }
    timings.insert(pc, timing);
    Ok(())
}

fn insert_register_write(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    index: u8,
    value: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    if index == 0 {
        return Ok(());
    }
    let (hart, pc) = key;
    let name = format!("x{index}");
    let writes = trace
        .hart_state_mut(hart)
        .register_writes
        .entry(pc)
        .or_default();
    if let Some(previous) = writes.get(&name) {
        if previous.value != value {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: conflicting register write for hart={hart} pc=0x{pc:x} {name}: 0x{:x} vs 0x{value:x}",
                previous.value
            )));
        }
        return Err(duplicate_line(format!(
            "{CORE_NAME}: duplicate register write for hart={hart} pc=0x{pc:x} {name}"
        )));
    }
    writes.insert(
        name.clone(),
        RegisterWrite {
            hart,
            index,
            pc,
            register: name,
            value,
            timing,
        },
    );
    Ok(())
}

fn insert_memory_write(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    address: u64,
    data: u128,
    mask: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let bytes = masked_bytes_u128(address, data, mask)?;
    if bytes.is_empty() {
        return Ok(());
    }

    let (hart, pc) = key;
    let writes = trace
        .hart_state_mut(hart)
        .memory_writes
        .entry(pc)
        .or_default();
    if let Some(previous) = writes.get(&address) {
        if previous.value != data || previous.mask != mask || previous.bytes != bytes {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: conflicting memory write for hart={hart} pc=0x{pc:x} addr=0x{address:x}"
            )));
        }
        return Err(duplicate_line(format!(
            "{CORE_NAME}: duplicate memory write for hart={hart} pc=0x{pc:x} addr=0x{address:x}"
        )));
    }
    writes.insert(
        address,
        MemoryWrite {
            hart,
            pc,
            address,
            value: data,
            mask,
            bytes,
            timing,
        },
    );
    Ok(())
}

fn insert_exception(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    code: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let (hart, pc) = key;
    let exceptions = &mut trace.hart_state_mut(hart).exceptions;
    if let Some(previous) = exceptions.get(&pc) {
        if previous.code != code {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: conflicting exception for hart={hart} pc=0x{pc:x}: {} vs {code}",
                previous.code
            )));
        }
        return Err(duplicate_line(format!(
            "{CORE_NAME}: duplicate exception for hart={hart} pc=0x{pc:x}"
        )));
    }
    exceptions.insert(
        pc,
        ExceptionEvent {
            hart,
            pc,
            code,
            timing,
        },
    );
    Ok(())
}

fn build_execution_output(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    _float_extension: FloatExtension,
    final_snapshot: bool,
) -> Result<HartExecutionOutput, OpenCError> {
    if trace.has_v2_for_hart(hart_id) {
        return build_v2_execution_output(trace, hart_id, tracer, final_snapshot);
    }
    let mut resolved_trace = trace.clone();
    discard_unmapped_preamble_events(&mut resolved_trace, hart_id, tracer);
    rehome_non_store_pc_scoped_memory_writes(&mut resolved_trace, hart_id, tracer);
    resolve_tracer_scoped_missing_pc_side_effects(
        &mut resolved_trace,
        hart_id,
        tracer,
        final_snapshot,
    )?;
    synthesize_missing_direct_store_writes(&mut resolved_trace, hart_id, tracer)?;
    if final_snapshot {
        reject_pending_side_effects(&resolved_trace, hart_id)?;
    }
    let hart_trace = resolved_trace
        .hart_state(hart_id)
        .cloned()
        .unwrap_or_default();
    let direct_register_writes = hart_trace.register_writes.clone();
    let direct_memory_writes = hart_trace.memory_writes.clone();
    let mut observed_pcs = hart_trace
        .exceptions
        .keys()
        .chain(hart_trace.instruction_timings.keys())
        .copied()
        .collect::<Vec<_>>();
    observed_pcs.extend(direct_register_writes.keys().copied());
    observed_pcs.extend(direct_memory_writes.keys().copied());
    let observed_pc_set = observed_pcs.iter().copied().collect::<HashSet<_>>();
    let output = build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = direct_register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.values())
                .map(|write| TraitRegisterValue {
                    name: write.register.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            regs.sort_by(|left, right| compare_register_names(&left.name, &right.name));
            regs
        },
        |pc| {
            let mut merged = BTreeMap::<u64, u8>::new();
            for (addr, value) in direct_memory_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.values())
                .flat_map(|write| write.bytes.iter().copied())
            {
                merged.insert(addr, value);
            }
            merged
                .into_iter()
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>()
        },
        |pc| {
            resolved_trace
                .hart_state(hart_id)
                .and_then(|hart_trace| hart_trace.exceptions.get(&pc))
                .map(|event| {
                    vec![ExceptionCause::from_code(
                        event.code,
                        event.code.to_string(),
                    )]
                })
                .unwrap_or_default()
        },
        |pc| {
            resolved_trace
                .hart_state(hart_id)
                .and_then(|hart_trace| hart_trace.instruction_timings.get(&pc))
                .cloned()
                .unwrap_or_default()
        },
    );
    let mut output = filter_output_to_observed_pcs(output, &observed_pc_set);
    suppress_precise_exception_side_effects(&mut output);
    if final_snapshot {
        validate_no_incomplete_trace_instructions(&output, tracer)?;
    }
    Ok(output)
}

fn build_v2_execution_output(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<HartExecutionOutput, OpenCError> {
    // Keep the mature legacy side-effect resolver as an auxiliary source, but
    // never let its late writeback/store timing alter the V2 terminal timing.
    let mut resolved_trace = trace.clone();
    discard_unmapped_preamble_events(&mut resolved_trace, hart_id, tracer);
    rehome_non_store_pc_scoped_memory_writes(&mut resolved_trace, hart_id, tracer);
    resolve_tracer_scoped_missing_pc_side_effects(
        &mut resolved_trace,
        hart_id,
        tracer,
        final_snapshot,
    )?;
    synthesize_missing_direct_store_writes(&mut resolved_trace, hart_id, tracer)?;
    let hart_trace = resolved_trace
        .hart_state(hart_id)
        .cloned()
        .unwrap_or_default();

    let mut dynamic_pc_counts = HashMap::<u64, usize>::new();
    for terminal in trace
        .v2_terminals
        .iter()
        .filter(|terminal| terminal.hart == hart_id)
    {
        *dynamic_pc_counts.entry(terminal.pc).or_default() += 1;
    }

    let mut terminals = trace
        .v2_terminals
        .iter()
        .filter(|terminal| terminal.hart == hart_id)
        .collect::<Vec<_>>();
    terminals.sort_by_key(|terminal| {
        (
            terminal.timing.term_seq.unwrap_or(u64::MAX),
            terminal.timing.commit_slot.unwrap_or(u32::MAX),
        )
    });

    let mut instructions = Vec::with_capacity(terminals.len());
    for terminal in terminals {
        let Some(traced) = tracer.instruction_for_pc(&terminal.pc) else {
            // Prologue/exit records are intentionally outside the selected
            // trace sections and remain in the raw V2 stream only.
            continue;
        };
        let is_user = traced.trace_inst_local_index.is_some();
        let instruction = if is_user {
            traced
                .source_instruction
                .clone()
                .or_else(|| traced.parsed_disassembly.clone())
        } else {
            traced.parsed_disassembly.clone()
        }
        .or_else(|| decode_openc906_absolute_control_flow(traced.pc, &traced.disassembly));
        let instruction = instruction.ok_or_else(|| {
            OpenCError::BuildElfError(format!(
                "OpenC906 V2 could not decode terminal token={:?} pc=0x{:x}: {}",
                terminal.timing.token, terminal.pc, traced.disassembly
            ))
        })?;

        // Legacy sideband records do not carry a V2 token. They are safe to
        // attach only when this PC occurs once dynamically; repeated-PC loops
        // deliberately receive no ambiguous side effects instead of sharing
        // or overwriting one another's writes.
        let unambiguous = dynamic_pc_counts.get(&terminal.pc).copied() == Some(1);
        let precise_trap =
            terminal.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap);
        let mut register_writes = if unambiguous && !precise_trap {
            hart_trace
                .register_writes
                .get(&terminal.pc)
                .into_iter()
                .flat_map(|writes| writes.values())
                .map(|write| TraitRegisterValue {
                    name: write.register.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        register_writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));

        let memory_writes = if unambiguous && !precise_trap {
            if instruction_is_failed_sc(&traced.disassembly, &register_writes) {
                // A failed SC (rd=1) never writes memory; any store event at
                // this PC is the mis-attributed STB writeback of a preceding
                // successful store (already counted at its own PC).
                Vec::new()
            } else {
                let mut bytes = BTreeMap::<u64, u8>::new();
                for (address, value) in hart_trace
                    .memory_writes
                    .get(&terminal.pc)
                    .into_iter()
                    .flat_map(|writes| writes.values())
                    .flat_map(|write| write.bytes.iter().copied())
                {
                    bytes.insert(address, value);
                }
                bytes
                    .into_iter()
                    .map(|(addr, value)| TraitMemValue { addr, value })
                    .collect()
            }
        } else {
            Vec::new()
        };

        let exceptions = if precise_trap {
            vec![ExceptionCause::from_code(
                terminal.cause.expect("precise trap has cause"),
                format!("0x{:x}", terminal.cause.expect("precise trap has cause")),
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
                .map(|local_index| TraceInstId::new(hart_id, local_index)),
            exceptions,
            register_writes,
            memory_writes,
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

fn decode_openc906_absolute_control_flow(pc: u64, disassembly: &str) -> Option<RiscvInstruction> {
    let without_comment = disassembly.split(" #").next()?.trim();
    let without_symbol = without_comment
        .find(" <")
        .map(|index| &without_comment[..index])
        .unwrap_or(without_comment)
        .trim();
    if let Ok(instruction) =
        RiscvInstruction::decode_asm_with_context(without_symbol, IsaDecodeContext::RV64)
    {
        return Some(instruction);
    }

    let opcode = without_symbol.split_whitespace().next()?;
    if !matches!(
        opcode,
        "beq"
            | "bne"
            | "blt"
            | "bge"
            | "bltu"
            | "bgeu"
            | "jal"
            | "c.beqz"
            | "c.bnez"
            | "c.j"
            | "c.jal"
            | "j"
    ) {
        return None;
    }
    let comma_target = without_symbol.rfind(',');
    let target_start = comma_target.map(|index| index + 1).or_else(|| {
        without_symbol
            .find(char::is_whitespace)
            .map(|index| index + 1)
    })?;
    let target_raw = without_symbol[target_start..].trim();
    let target = u64::from_str_radix(target_raw.trim_start_matches("0x"), 16).ok()?;
    let displacement = if target >= pc {
        i128::from(target - pc)
    } else {
        -i128::from(pc - target)
    };
    let prefix = without_symbol[..target_start].trim_end_matches([',', ' ']);
    let prefix = prefix
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(", ");
    let separator = if comma_target.is_some() { ", " } else { " " };
    let relative = format!("{prefix}{separator}. + {displacement}");
    RiscvInstruction::decode_asm_with_context(&relative, IsaDecodeContext::RV64).ok()
}

fn discard_unmapped_preamble_events(trace: &mut OpenCTrace, hart_id: u32, tracer: &Tracer) {
    let tracer_pcs = tracer
        .instructions()
        .iter()
        .map(|instruction| instruction.pc)
        .collect::<HashSet<_>>();
    let Some(hart_trace) = trace.hart_state(hart_id).cloned() else {
        return;
    };
    let Some(first_traced_observation) = hart_trace
        .commit_events
        .iter()
        .filter(|event| tracer_pcs.contains(&event.pc))
        .map(|event| event.observation_index)
        .min()
    else {
        return;
    };

    let discarded_cycles = hart_trace
        .commit_events
        .iter()
        .filter(|event| {
            event.observation_index < first_traced_observation && !tracer_pcs.contains(&event.pc)
        })
        .map(|event| event.cycle)
        .collect::<HashSet<_>>();
    if discarded_cycles.is_empty() {
        return;
    }

    let hart_trace = trace.hart_state_mut(hart_id);
    hart_trace.commit_events.retain(|event| {
        !(event.observation_index < first_traced_observation && !tracer_pcs.contains(&event.pc))
    });
    hart_trace
        .commit_pcs_by_cycle
        .retain(|cycle, _| !discarded_cycles.contains(cycle));
    hart_trace
        .commit_observation_by_pc
        .retain(|pc, observation_index| {
            !(*observation_index < first_traced_observation && !tracer_pcs.contains(pc))
        });
    hart_trace
        .pending_register_writes
        .retain(|write| !(write.pc.is_none() && discarded_cycles.contains(&write.cycle)));
    hart_trace
        .pending_float_register_writes
        .retain(|write| !(write.pc.is_none() && discarded_cycles.contains(&write.cycle)));
    hart_trace
        .pending_store_writes
        .retain(|write| !(write.pc.is_none() && discarded_cycles.contains(&write.cycle)));
}

fn rehome_non_store_pc_scoped_memory_writes(trace: &mut OpenCTrace, hart_id: u32, tracer: &Tracer) {
    let memory_pcs = tracer
        .instructions()
        .iter()
        .filter(|instruction| instruction_writes_memory(&instruction.disassembly))
        .map(|instruction| instruction.pc)
        .collect::<HashSet<_>>();

    let mut rehomed = Vec::<PendingStoreWrite>::new();
    let mut suspicious_pcs = Vec::<u64>::new();
    if let Some(hart_trace) = trace.hart_state(hart_id) {
        suspicious_pcs = hart_trace
            .memory_writes
            .keys()
            .copied()
            .filter(|pc| !memory_pcs.contains(pc))
            .collect();
    }

    if suspicious_pcs.is_empty() {
        return;
    }

    let hart_trace = trace.hart_state_mut(hart_id);
    for pc in suspicious_pcs {
        let Some(writes) = hart_trace.memory_writes.remove(&pc) else {
            continue;
        };
        for (_, write) in writes {
            rehomed.push(PendingStoreWrite {
                hart: write.hart,
                pc: None,
                cycle: write
                    .timing
                    .clk_end
                    .or(write.timing.clk_start)
                    .unwrap_or_default(),
                address: write.address,
                value: write.value,
                mask: write.mask,
            });
        }
    }
    hart_trace.pending_store_writes.extend(rehomed);
}

fn synthesize_missing_direct_store_writes(
    trace: &mut OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
) -> Result<(), OpenCError> {
    let trace_snapshot = trace.clone();
    let hart_snapshot = trace_snapshot
        .hart_state(hart_id)
        .cloned()
        .unwrap_or_default();

    for instruction in tracer.instructions() {
        if !instruction_is_unconditional_direct_store(&instruction.disassembly) {
            continue;
        }
        if hart_snapshot.exceptions.contains_key(&instruction.pc) {
            continue;
        }
        let Some(timing) = hart_snapshot
            .instruction_timings
            .get(&instruction.pc)
            .cloned()
        else {
            continue;
        };
        let Some(address) = instruction_effective_address(
            &trace_snapshot,
            hart_id,
            &instruction.disassembly,
            &timing,
        ) else {
            continue;
        };
        let Some(bytes) = inferred_direct_store_bytes(
            &trace_snapshot,
            hart_id,
            &instruction.disassembly,
            &timing,
            address,
        )?
        else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let existing_bytes = hart_snapshot
            .memory_writes
            .get(&instruction.pc)
            .into_iter()
            .flat_map(|writes| writes.values())
            .flat_map(|write| write.bytes.iter().copied())
            .collect::<BTreeMap<_, _>>();
        if bytes.iter().any(|(addr, value)| {
            existing_bytes
                .get(addr)
                .is_some_and(|existing| existing != value)
        }) {
            continue;
        }
        if bytes
            .iter()
            .all(|(addr, value)| existing_bytes.get(addr) == Some(value))
        {
            continue;
        }
        let (value, mask) = reconstruct_masked_u128(address, &bytes)?;
        upsert_resolved_memory_write(
            trace,
            (hart_id, instruction.pc),
            address,
            value,
            mask,
            timing,
        )?;
    }

    Ok(())
}

fn resolve_tracer_scoped_missing_pc_side_effects(
    trace: &mut OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<(), OpenCError> {
    let commit_window = hart_commit_cycle_window(trace, hart_id);
    let pending_register_writes = {
        let hart_trace = trace.hart_state_mut(hart_id);
        std::mem::take(&mut hart_trace.pending_register_writes)
    };
    for write in pending_register_writes {
        if write.hart != hart_id
            || write.pc.is_some()
            || !pending_side_effect_requires_final_resolution(commit_window, write.cycle, write.pc)
        {
            trace
                .hart_state_mut(hart_id)
                .pending_register_writes
                .push(write);
            continue;
        }
        let Some(pc) =
            delayed_register_side_effect_pc(trace, hart_id, tracer, 'x', write.index, write.cycle)
        else {
            trace
                .hart_state_mut(hart_id)
                .pending_register_writes
                .push(write);
            continue;
        };
        let timing = InstructionTiming::new(Some(write.cycle), Some(write.cycle), Some(1));
        insert_instruction_timing(trace, (write.hart, pc), timing.clone())?;
        upsert_resolved_register_write(
            trace,
            (write.hart, pc),
            format!("x{}", write.index),
            write.index,
            write.value,
            timing,
        )?;
    }

    let pending_float_register_writes = {
        let hart_trace = trace.hart_state_mut(hart_id);
        std::mem::take(&mut hart_trace.pending_float_register_writes)
    };
    for write in pending_float_register_writes {
        if write.hart != hart_id
            || write.pc.is_some()
            || !pending_side_effect_requires_final_resolution(commit_window, write.cycle, write.pc)
        {
            trace
                .hart_state_mut(hart_id)
                .pending_float_register_writes
                .push(write);
            continue;
        }
        let Some(pc) =
            delayed_register_side_effect_pc(trace, hart_id, tracer, 'f', write.index, write.cycle)
        else {
            trace
                .hart_state_mut(hart_id)
                .pending_float_register_writes
                .push(write);
            continue;
        };
        let timing = InstructionTiming::new(Some(write.cycle), Some(write.cycle), Some(1));
        insert_instruction_timing(trace, (write.hart, pc), timing.clone())?;
        upsert_resolved_register_write(
            trace,
            (write.hart, pc),
            format!("f{}", write.index),
            write.index,
            write.value,
            timing,
        )?;
    }

    let pending_store_writes = {
        let hart_trace = trace.hart_state_mut(hart_id);
        std::mem::take(&mut hart_trace.pending_store_writes)
    };
    for write in pending_store_writes {
        if write.mask == 0 {
            continue;
        }
        if write.hart != hart_id
            || write.pc.is_some()
            || !pending_side_effect_requires_final_resolution(commit_window, write.cycle, write.pc)
        {
            trace
                .hart_state_mut(hart_id)
                .pending_store_writes
                .push(write);
            continue;
        }
        let resolution = delayed_store_side_effect_assignments(
            trace,
            hart_id,
            tracer,
            write.address,
            write.value,
            write.mask,
            write.cycle,
        )?;
        if resolution.assignments.is_empty() {
            if !final_snapshot {
                trace
                    .hart_state_mut(hart_id)
                    .pending_store_writes
                    .push(write);
            }
            continue;
        }

        let timing = InstructionTiming::new(Some(write.cycle), Some(write.cycle), Some(1));
        for assignment in resolution.assignments {
            insert_instruction_timing(trace, (write.hart, assignment.pc), timing.clone())?;
            upsert_resolved_memory_write(
                trace,
                (write.hart, assignment.pc),
                assignment.address,
                assignment.value,
                assignment.mask,
                timing.clone(),
            )?;
        }

        if !resolution.remaining_bytes.is_empty() && !final_snapshot {
            let (remaining_value, remaining_mask) =
                reconstruct_masked_u128(write.address, &resolution.remaining_bytes)?;
            trace
                .hart_state_mut(hart_id)
                .pending_store_writes
                .push(PendingStoreWrite {
                    hart: write.hart,
                    pc: None,
                    cycle: write.cycle,
                    address: write.address,
                    value: remaining_value,
                    mask: remaining_mask,
                });
        }
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct SideEffectCandidate {
    pc: u64,
    distance: u64,
    has_existing_write: bool,
    observation_index: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreMatchStrength {
    SourceValue,
    ExistingBytes,
    AddressOnly,
}

type StoreMatch = (StoreMatchStrength, Vec<(u64, u8)>);

#[derive(Clone, Debug)]
struct DelayedStoreCandidate {
    pc: u64,
    address: u64,
    distance: u64,
    missing_score: u8,
    observation_index: u64,
    strength: StoreMatchStrength,
    matched_bytes: Vec<(u64, u8)>,
}

#[derive(Clone, Debug, Default)]
struct DelayedStoreAssignments {
    assignments: Vec<ResolvedStoreWrite>,
    remaining_bytes: Vec<(u64, u8)>,
}

#[derive(Clone, Debug)]
struct ResolvedStoreWrite {
    pc: u64,
    address: u64,
    value: u128,
    mask: u64,
}

fn delayed_register_side_effect_pc(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    register_prefix: char,
    register_index: u8,
    cycle: u64,
) -> Option<u64> {
    let register_name = format!("{register_prefix}{register_index}");
    let mut pending = Vec::new();
    let mut resolved = None;

    for instruction in tracer.instructions() {
        let destination = match register_prefix {
            'x' => gpr_destination_register(&instruction.disassembly),
            'f' => fpr_destination_register(&instruction.disassembly),
            _ => None,
        };
        if destination != Some(register_index) {
            continue;
        }
        let Some(hart_trace) = trace.hart_state(hart_id) else {
            continue;
        };
        if hart_trace.exceptions.contains_key(&instruction.pc) {
            continue;
        }
        let Some(timing) = hart_trace.instruction_timings.get(&instruction.pc) else {
            continue;
        };
        let Some(distance) = side_effect_distance_to_timing(timing, cycle) else {
            continue;
        };
        if distance > MAX_DELAYED_REGISTER_SIDE_EFFECT_CYCLE_DISTANCE {
            continue;
        }
        let has_existing_write = hart_trace
            .register_writes
            .get(&instruction.pc)
            .is_some_and(|writes| writes.contains_key(&register_name));
        let candidate = SideEffectCandidate {
            pc: instruction.pc,
            distance,
            has_existing_write,
            observation_index: trace
                .commit_observation_index(hart_id, instruction.pc)
                .unwrap_or(u64::MAX),
        };
        if !candidate.has_existing_write {
            pending.push(candidate);
            continue;
        }
        if side_effect_candidate_better(candidate, resolved) {
            resolved = Some(candidate);
        }
    }

    if let Some(candidate) = pending.into_iter().min_by(|left, right| {
        left.observation_index
            .cmp(&right.observation_index)
            .then_with(|| left.distance.cmp(&right.distance))
            .then_with(|| left.pc.cmp(&right.pc))
    }) {
        return Some(candidate.pc);
    }

    resolved.map(|candidate| candidate.pc)
}

fn delayed_store_side_effect_assignments(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    address: u64,
    value: u128,
    mask: u64,
    cycle: u64,
) -> Result<DelayedStoreAssignments, OpenCError> {
    const MAX_DELAYED_SIDE_EFFECT_CYCLE_DISTANCE: u64 = 512;
    let side_effect_bytes = masked_bytes_u128(address, value, mask)?;
    if side_effect_bytes.is_empty() {
        return Ok(DelayedStoreAssignments::default());
    }
    let mut candidates = Vec::new();

    for instruction in tracer.instructions() {
        if !instruction_writes_memory(&instruction.disassembly) {
            continue;
        }
        let Some(hart_trace) = trace.hart_state(hart_id) else {
            continue;
        };
        if hart_trace.exceptions.contains_key(&instruction.pc) {
            continue;
        }
        let Some(timing) = hart_trace.instruction_timings.get(&instruction.pc) else {
            continue;
        };
        let Some(distance) = side_effect_distance_to_timing(timing, cycle) else {
            continue;
        };
        if distance > MAX_DELAYED_SIDE_EFFECT_CYCLE_DISTANCE {
            continue;
        }
        let Some(candidate_address) =
            instruction_effective_address(trace, hart_id, &instruction.disassembly, timing)
        else {
            continue;
        };
        let Some((strength, matched_bytes)) = delayed_store_match_strength(
            trace,
            hart_id,
            instruction.pc,
            &instruction.disassembly,
            timing,
            candidate_address,
            &side_effect_bytes,
        )?
        else {
            continue;
        };
        let missing_score = hart_trace
            .memory_writes
            .get(&instruction.pc)
            .is_some_and(|writes| !writes.is_empty()) as u8;
        let candidate = DelayedStoreCandidate {
            pc: instruction.pc,
            address: candidate_address,
            distance,
            missing_score,
            observation_index: trace
                .commit_observation_index(hart_id, instruction.pc)
                .unwrap_or(u64::MAX),
            strength,
            matched_bytes,
        };
        let insert_at = candidates
            .iter()
            .position(|current| delayed_store_candidate_better(&candidate, current))
            .unwrap_or(candidates.len());
        candidates.insert(insert_at, candidate);
    }

    let mut remaining = side_effect_bytes
        .iter()
        .copied()
        .collect::<BTreeMap<u64, u8>>();
    let mut assignments = Vec::new();
    for candidate in candidates {
        let matched_remaining = candidate
            .matched_bytes
            .iter()
            .copied()
            .filter(|(byte_addr, byte)| remaining.get(byte_addr) == Some(byte))
            .collect::<Vec<_>>();
        if matched_remaining.is_empty() {
            continue;
        }
        let (resolved_value, resolved_mask) =
            reconstruct_masked_u128(candidate.address, &matched_remaining)?;
        assignments.push(ResolvedStoreWrite {
            pc: candidate.pc,
            address: candidate.address,
            value: resolved_value,
            mask: resolved_mask,
        });
        for (byte_addr, _) in matched_remaining {
            remaining.remove(&byte_addr);
        }
    }

    Ok(DelayedStoreAssignments {
        assignments,
        remaining_bytes: remaining.into_iter().collect(),
    })
}

fn side_effect_distance_to_timing(timing: &InstructionTiming, cycle: u64) -> Option<u64> {
    let start = timing.clk_start.or(timing.clk_end)?;
    let end = timing.clk_end.or(timing.clk_start)?;
    if cycle < start {
        return None;
    }
    Some(cycle.saturating_sub(end))
}

fn side_effect_candidate_better(
    candidate: SideEffectCandidate,
    current: Option<SideEffectCandidate>,
) -> bool {
    let Some(current) = current else {
        return true;
    };
    candidate.distance < current.distance
        || (candidate.distance == current.distance
            && (candidate.observation_index > current.observation_index
                || (candidate.observation_index == current.observation_index
                    && candidate.pc > current.pc)))
}

fn delayed_store_match_strength(
    trace: &OpenCTrace,
    hart_id: u32,
    pc: u64,
    disassembly: &str,
    timing: &InstructionTiming,
    address: u64,
    side_effect_bytes: &[(u64, u8)],
) -> Result<Option<StoreMatch>, OpenCError> {
    if let Some(expected_bytes) =
        inferred_direct_store_bytes(trace, hart_id, disassembly, timing, address)?
    {
        let matched = matched_expected_bytes(&expected_bytes, side_effect_bytes);
        if !matched.is_empty() {
            return Ok(Some((StoreMatchStrength::SourceValue, matched)));
        }
    }

    if !disassembly
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .starts_with("amo")
    {
        if let Some(existing) = trace
            .hart_state(hart_id)
            .and_then(|hart_trace| hart_trace.memory_writes.get(&pc))
            .and_then(|writes| writes.get(&address))
        {
            let matched = matched_expected_bytes(&existing.bytes, side_effect_bytes);
            if !matched.is_empty() {
                return Ok(Some((StoreMatchStrength::ExistingBytes, matched)));
            }
        }
    }

    if let Some(matched) =
        matched_atomic_store_bytes_by_address(disassembly, address, side_effect_bytes)
    {
        return Ok(Some((StoreMatchStrength::AddressOnly, matched)));
    }
    Ok(None)
}

fn matched_expected_bytes(expected: &[(u64, u8)], observed: &[(u64, u8)]) -> Vec<(u64, u8)> {
    expected
        .iter()
        .copied()
        .filter(|(expected_addr, expected_value)| {
            observed
                .iter()
                .find(|(observed_addr, _)| observed_addr == expected_addr)
                .is_some_and(|(_, observed_value)| observed_value == expected_value)
        })
        .collect()
}

fn delayed_store_candidate_better(
    candidate: &DelayedStoreCandidate,
    current: &DelayedStoreCandidate,
) -> bool {
    delayed_store_strength_rank(candidate.strength) > delayed_store_strength_rank(current.strength)
        || (candidate.strength == current.strength
            && (candidate.matched_bytes.len() > current.matched_bytes.len()
                || (candidate.matched_bytes.len() == current.matched_bytes.len()
                    && (candidate.missing_score < current.missing_score
                        || (candidate.missing_score == current.missing_score
                            && (candidate.distance < current.distance
                                || (candidate.distance == current.distance
                                    && (candidate.observation_index
                                        > current.observation_index
                                        || (candidate.observation_index
                                            == current.observation_index
                                            && candidate.pc > current.pc)))))))))
}

fn delayed_store_strength_rank(strength: StoreMatchStrength) -> u8 {
    match strength {
        StoreMatchStrength::SourceValue => 3,
        StoreMatchStrength::ExistingBytes => 2,
        StoreMatchStrength::AddressOnly => 1,
    }
}

fn matched_atomic_store_bytes_by_address(
    disassembly: &str,
    address: u64,
    side_effect_bytes: &[(u64, u8)],
) -> Option<Vec<(u64, u8)>> {
    let width_bytes = atomic_store_width_bytes(disassembly)?;
    let end = address.checked_add(u64::from(width_bytes))?;
    let matched = side_effect_bytes
        .iter()
        .copied()
        .filter(|(byte_addr, _)| *byte_addr >= address && *byte_addr < end)
        .collect::<Vec<_>>();
    (!matched.is_empty()).then_some(matched)
}

fn atomic_store_width_bytes(disassembly: &str) -> Option<u8> {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    if !mnemonic.starts_with("amo") || mnemonic.starts_with("amoswap") {
        return None;
    }
    if mnemonic.starts_with("lr.") {
        return None;
    }
    if mnemonic.contains(".d") {
        return Some(8);
    }
    if mnemonic.contains(".w") {
        return Some(4);
    }
    None
}

fn inferred_direct_store_bytes(
    trace: &OpenCTrace,
    hart_id: u32,
    disassembly: &str,
    timing: &InstructionTiming,
    address: u64,
) -> Result<Option<Vec<(u64, u8)>>, OpenCError> {
    let Some(reference_cycle) = timing.clk_start.or(timing.clk_end) else {
        return Ok(None);
    };
    if let Some(semantics) = direct_store_semantics(disassembly) {
        let Some(value) = (match semantics.value_source {
            StoreValueSource::Integer(index) => {
                latest_integer_register_value_before_cycle(trace, hart_id, index, reference_cycle)?
            }
            StoreValueSource::Float(index) => {
                latest_float_register_value_before_cycle(trace, hart_id, index, reference_cycle)?
            }
        }) else {
            return Ok(None);
        };
        return Ok(Some(store_value_bytes(
            address,
            value,
            semantics.width_bytes,
        )));
    }

    let Some((value, width_bytes)) =
        inferred_atomic_store_value(trace, hart_id, disassembly, timing, reference_cycle)?
    else {
        return Ok(None);
    };
    Ok(Some(store_value_bytes(address, value, width_bytes)))
}

fn inferred_atomic_store_value(
    trace: &OpenCTrace,
    hart_id: u32,
    disassembly: &str,
    timing: &InstructionTiming,
    reference_cycle: u64,
) -> Result<Option<(u64, u8)>, OpenCError> {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    let Some(width_bytes) = atomic_store_width_bytes(disassembly) else {
        return Ok(None);
    };
    let operands = disassembly
        .split_once(char::is_whitespace)
        .map(|(_, operands)| operands)
        .unwrap_or_default();
    let operand_list = operands
        .split(',')
        .map(|operand| operand.trim())
        .collect::<Vec<_>>();
    let Some(rs2) = operand_list.get(1).copied().and_then(parse_x_register) else {
        return Ok(None);
    };
    let Some(source_value) =
        latest_integer_register_value_before_cycle(trace, hart_id, rs2, reference_cycle)?
    else {
        return Ok(None);
    };
    let Some(old_memory_value) = atomic_old_memory_value(trace, hart_id, disassembly, timing)
    else {
        return Ok(None);
    };

    let value = match width_bytes {
        4 => {
            let old = old_memory_value as u32;
            let src = source_value as u32;
            let result = match atomic_opcode_base(mnemonic) {
                Some("amoadd") => old.wrapping_add(src),
                Some("amoand") => old & src,
                Some("amomax") => ((old as i32).max(src as i32)) as u32,
                Some("amomaxu") => old.max(src),
                Some("amomin") => ((old as i32).min(src as i32)) as u32,
                Some("amominu") => old.min(src),
                Some("amoor") => old | src,
                Some("amoswap") => src,
                Some("amoxor") => old ^ src,
                _ => return Ok(None),
            };
            u64::from(result)
        }
        8 => match atomic_opcode_base(mnemonic) {
            Some("amoadd") => old_memory_value.wrapping_add(source_value),
            Some("amoand") => old_memory_value & source_value,
            Some("amomax") => ((old_memory_value as i64).max(source_value as i64)) as u64,
            Some("amomaxu") => old_memory_value.max(source_value),
            Some("amomin") => ((old_memory_value as i64).min(source_value as i64)) as u64,
            Some("amominu") => old_memory_value.min(source_value),
            Some("amoor") => old_memory_value | source_value,
            Some("amoswap") => source_value,
            Some("amoxor") => old_memory_value ^ source_value,
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some((value, width_bytes)))
}

fn atomic_opcode_base(mnemonic: &str) -> Option<&str> {
    let base = mnemonic.split('.').next().unwrap_or_default();
    base.starts_with("amo").then_some(base)
}

fn atomic_instruction_pc(
    trace: &OpenCTrace,
    hart_id: u32,
    timing: &InstructionTiming,
) -> Option<u64> {
    trace
        .hart_state(hart_id)?
        .instruction_timings
        .iter()
        .find_map(|(pc, candidate)| (candidate == timing).then_some(*pc))
}

fn atomic_old_memory_value(
    trace: &OpenCTrace,
    hart_id: u32,
    disassembly: &str,
    timing: &InstructionTiming,
) -> Option<u64> {
    let rd = destination_register(disassembly)?;
    let pc = atomic_instruction_pc(trace, hart_id, timing)?;
    let register_name = format!("x{rd}");
    trace
        .hart_state(hart_id)?
        .register_writes
        .get(&pc)?
        .get(&register_name)
        .map(|write| write.value)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreValueSource {
    Integer(u8),
    Float(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirectStoreSemantics {
    width_bytes: u8,
    value_source: StoreValueSource,
}

fn direct_store_semantics(disassembly: &str) -> Option<DirectStoreSemantics> {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    let operands = disassembly
        .split_once(char::is_whitespace)
        .map(|(_, operands)| operands)?;
    let operand_list = operands
        .split(',')
        .map(|operand| operand.trim())
        .collect::<Vec<_>>();

    match mnemonic {
        "sb" => integer_store_semantics(&operand_list, 1),
        "sh" => integer_store_semantics(&operand_list, 2),
        "sw" | "c.sw" | "c.swsp" => integer_store_semantics(&operand_list, 4),
        "sd" | "c.sd" | "c.sdsp" => integer_store_semantics(&operand_list, 8),
        "fsh" => float_store_semantics(&operand_list, 2),
        "fsw" | "c.fsw" | "c.fswsp" => float_store_semantics(&operand_list, 4),
        "fsd" | "c.fsd" | "c.fsdsp" => float_store_semantics(&operand_list, 8),
        _ if mnemonic.starts_with("sc.w") => nth_integer_operand_semantics(&operand_list, 1, 4),
        _ if mnemonic.starts_with("sc.d") => nth_integer_operand_semantics(&operand_list, 1, 8),
        _ if mnemonic.starts_with("amoswap.w") => {
            nth_integer_operand_semantics(&operand_list, 1, 4)
        }
        _ if mnemonic.starts_with("amoswap.d") => {
            nth_integer_operand_semantics(&operand_list, 1, 8)
        }
        _ => None,
    }
}

fn integer_store_semantics(operand_list: &[&str], width_bytes: u8) -> Option<DirectStoreSemantics> {
    nth_integer_operand_semantics(operand_list, 0, width_bytes)
}

fn float_store_semantics(operand_list: &[&str], width_bytes: u8) -> Option<DirectStoreSemantics> {
    let register = operand_list
        .first()
        .copied()
        .and_then(parse_f_register_token)?;
    Some(DirectStoreSemantics {
        width_bytes,
        value_source: StoreValueSource::Float(register),
    })
}

fn nth_integer_operand_semantics(
    operand_list: &[&str],
    operand_index: usize,
    width_bytes: u8,
) -> Option<DirectStoreSemantics> {
    let register = operand_list
        .get(operand_index)
        .copied()
        .and_then(parse_x_register)?;
    Some(DirectStoreSemantics {
        width_bytes,
        value_source: StoreValueSource::Integer(register),
    })
}

fn parse_f_register_token(register: &str) -> Option<u8> {
    register
        .strip_prefix('f')
        .and_then(|index| index.parse::<u8>().ok())
}

fn store_value_bytes(address: u64, value: u64, width_bytes: u8) -> Vec<(u64, u8)> {
    (0..u64::from(width_bytes))
        .map(|offset| (address + offset, ((value >> (offset * 8)) & 0xff) as u8))
        .collect()
}

fn instruction_effective_address(
    trace: &OpenCTrace,
    hart_id: u32,
    disassembly: &str,
    timing: &InstructionTiming,
) -> Option<u64> {
    let (base_register, offset) = store_base_register_and_offset(disassembly)?;
    let reference_cycle = timing.clk_start.or(timing.clk_end)?;
    let base_value =
        latest_integer_register_value_before_cycle(trace, hart_id, base_register, reference_cycle)
            .ok()??;
    Some(if offset >= 0 {
        base_value.wrapping_add(offset as u64)
    } else {
        base_value.wrapping_sub(offset.unsigned_abs())
    })
}

fn latest_integer_register_value_before_cycle(
    trace: &OpenCTrace,
    hart_id: u32,
    register_index: u8,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    latest_register_value_before_cycle(trace, hart_id, &format!("x{register_index}"), cycle)
}

fn latest_float_register_value_before_cycle(
    trace: &OpenCTrace,
    hart_id: u32,
    register_index: u8,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    latest_register_value_before_cycle(trace, hart_id, &format!("f{register_index}"), cycle)
}

fn latest_register_value_before_cycle(
    trace: &OpenCTrace,
    hart_id: u32,
    register_name: &str,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    Ok(trace
        .hart_state(hart_id)
        .into_iter()
        .flat_map(|hart_trace| hart_trace.register_writes.iter())
        .filter_map(|(&pc, writes)| {
            let write = writes.get(register_name)?;
            let write_cycle = write.timing.clk_end.or(write.timing.clk_start)?;
            (write_cycle <= cycle).then_some((write_cycle, pc, write.value))
        })
        .max_by_key(|(write_cycle, pc, _)| (*write_cycle, *pc))
        .map(|(_, _, value)| value))
}

fn store_base_register_and_offset(disassembly: &str) -> Option<(u8, i64)> {
    if !instruction_writes_memory(disassembly) {
        return None;
    }
    let operands = disassembly.split_once(char::is_whitespace)?.1;
    let memory_operand = operands.rsplit(',').next()?.trim();
    parse_memory_operand(memory_operand)
}

fn parse_memory_operand(operand: &str) -> Option<(u8, i64)> {
    let open = operand.find('(')?;
    let close = operand[open..].find(')')? + open;
    let base = operand[open + 1..close].trim();
    let base_register = parse_x_register(base)?;
    let offset_text = operand[..open].trim();
    let offset = if offset_text.is_empty() {
        0
    } else {
        offset_text.parse::<i64>().ok()?
    };
    Some((base_register, offset))
}

fn parse_x_register(register: &str) -> Option<u8> {
    match register.trim() {
        "zero" => Some(0),
        "ra" => Some(1),
        "sp" => Some(2),
        "gp" => Some(3),
        "tp" => Some(4),
        "t0" => Some(5),
        "t1" => Some(6),
        "t2" => Some(7),
        "s0" | "fp" => Some(8),
        "s1" => Some(9),
        "a0" => Some(10),
        "a1" => Some(11),
        "a2" => Some(12),
        "a3" => Some(13),
        "a4" => Some(14),
        "a5" => Some(15),
        "a6" => Some(16),
        "a7" => Some(17),
        "s2" => Some(18),
        "s3" => Some(19),
        "s4" => Some(20),
        "s5" => Some(21),
        "s6" => Some(22),
        "s7" => Some(23),
        "s8" => Some(24),
        "s9" => Some(25),
        "s10" => Some(26),
        "s11" => Some(27),
        "t3" => Some(28),
        "t4" => Some(29),
        "t5" => Some(30),
        "t6" => Some(31),
        _ => register
            .strip_prefix('x')
            .and_then(|index| index.parse::<u8>().ok()),
    }
}

/// True when `disassembly` is a store-conditional whose result register was
/// written with 1 (the SC failed). A failed SC architecturally writes no
/// memory, yet the C906 STB emits a duplicate writeback store event for the
/// preceding successful store whose PC is the then-retiring instruction; when
/// that mis-attributed PC is a failing SC, the write is wrongly credited to
/// it. Such writes are dropped so a failed SC never reports a memory write.
fn instruction_is_failed_sc(disassembly: &str, register_writes: &[TraitRegisterValue]) -> bool {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    if !mnemonic.starts_with("sc.") {
        return false;
    }
    register_writes.iter().any(|write| write.value == 1)
}

fn instruction_writes_memory(disassembly: &str) -> bool {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    if mnemonic.starts_with("amo") {
        return !mnemonic.starts_with("lr.");
    }
    if mnemonic.starts_with("sc.") {
        return true;
    }
    matches!(
        mnemonic,
        "sb" | "sh"
            | "sw"
            | "sd"
            | "fsh"
            | "fsw"
            | "fsd"
            | "c.sw"
            | "c.sd"
            | "c.swsp"
            | "c.sdsp"
            | "c.fsw"
            | "c.fsd"
            | "c.fswsp"
            | "c.fsdsp"
    )
}

fn instruction_is_unconditional_direct_store(disassembly: &str) -> bool {
    matches!(
        disassembly.split_whitespace().next().unwrap_or_default(),
        "sb" | "sh"
            | "sw"
            | "sd"
            | "fsh"
            | "fsw"
            | "fsd"
            | "c.sw"
            | "c.sd"
            | "c.swsp"
            | "c.sdsp"
            | "c.fsw"
            | "c.fsd"
            | "c.fswsp"
            | "c.fsdsp"
    )
}

fn reject_pending_side_effects(trace: &OpenCTrace, hart_id: u32) -> Result<(), OpenCError> {
    let commit_window = hart_commit_cycle_window(trace, hart_id);
    if let Some(write) = trace
        .hart_state(hart_id)
        .into_iter()
        .flat_map(|hart_trace| hart_trace.pending_register_writes.iter())
        .find(|write| {
            write.hart == hart_id
                && write.pc.is_some()
                && pending_side_effect_requires_final_resolution(
                    commit_window,
                    write.cycle,
                    write.pc,
                )
        })
    {
        let pc = write
            .pc
            .map(|pc| format!("0x{pc:x}"))
            .unwrap_or_else(|| "<missing>".to_string());
        return Err(duplicate_line(format!(
            "{CORE_NAME}: sideband regwrite for hart={hart_id} rd=x{} pc={} is not accepted as a final side-effect source",
            write.index, pc
        )));
    }
    if let Some(write) = trace
        .hart_state(hart_id)
        .into_iter()
        .flat_map(|hart_trace| hart_trace.pending_float_register_writes.iter())
        .find(|write| {
            write.hart == hart_id
                && write.pc.is_some()
                && pending_side_effect_requires_final_resolution(
                    commit_window,
                    write.cycle,
                    write.pc,
                )
        })
    {
        let pc = write
            .pc
            .map(|pc| format!("0x{pc:x}"))
            .unwrap_or_else(|| "<missing>".to_string());
        return Err(duplicate_line(format!(
            "{CORE_NAME}: sideband fpwrite for hart={hart_id} rd=f{} pc={} is not accepted as a final side-effect source",
            write.index, pc
        )));
    }
    if let Some(write) = trace
        .hart_state(hart_id)
        .into_iter()
        .flat_map(|hart_trace| hart_trace.pending_store_writes.iter())
        .find(|write| {
            write.hart == hart_id
                && write.pc.is_some()
                && pending_side_effect_requires_final_resolution(
                    commit_window,
                    write.cycle,
                    write.pc,
                )
        })
    {
        let pc = write
            .pc
            .map(|pc| format!("0x{pc:x}"))
            .unwrap_or_else(|| "<missing>".to_string());
        return Err(duplicate_line(format!(
            "{CORE_NAME}: sideband store write for hart={hart_id} addr=0x{:x} pc={} is not accepted as a final side-effect source",
            write.address, pc
        )));
    }
    Ok(())
}

fn hart_commit_cycle_window(trace: &OpenCTrace, hart_id: u32) -> Option<(u64, u64)> {
    let mut cycles = trace
        .hart_state(hart_id)?
        .commit_events
        .iter()
        .map(|event| event.cycle);
    let first = cycles.next()?;
    let mut min_cycle = first;
    let mut max_cycle = first;
    for cycle in cycles {
        min_cycle = min_cycle.min(cycle);
        max_cycle = max_cycle.max(cycle);
    }
    Some((min_cycle, max_cycle))
}

fn pending_side_effect_requires_final_resolution(
    commit_window: Option<(u64, u64)>,
    cycle: u64,
    pc: Option<u64>,
) -> bool {
    if pc.is_some() {
        return true;
    }
    let Some((min_commit_cycle, max_commit_cycle)) = commit_window else {
        return true;
    };
    const MAX_RECENT_COMMIT_CYCLE_GAP: u64 = 8;
    cycle >= min_commit_cycle
        && cycle <= max_commit_cycle.saturating_add(MAX_RECENT_COMMIT_CYCLE_GAP)
}

fn filter_output_to_observed_pcs(
    mut output: HartExecutionOutput,
    observed_pcs: &HashSet<u64>,
) -> HartExecutionOutput {
    output
        .instructions
        .retain(|instruction| observed_pcs.contains(&instruction.pc));
    output
}

fn validate_no_incomplete_trace_instructions(
    output: &HartExecutionOutput,
    tracer: &Tracer,
) -> Result<(), OpenCError> {
    let mut observed_by_source = HashMap::<usize, HashSet<u64>>::new();
    for row in &output.instructions {
        let Some(trace_inst_id) = row.trace_inst_id else {
            continue;
        };
        if !row.exceptions.is_empty() {
            continue;
        }
        observed_by_source
            .entry(trace_inst_id.local_index)
            .or_default()
            .insert(row.pc);
    }

    for (source_index, observed) in observed_by_source {
        let Some(expected) = tracer.get_pcs_for_trace_inst(source_index) else {
            continue;
        };
        if let Some(missing) = expected.iter().find(|pc| !observed.contains(pc)) {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: incomplete trace instruction {source_index} missing pc=0x{missing:x}",
            )));
        }
    }
    Ok(())
}

fn suppress_precise_exception_side_effects(output: &mut HartExecutionOutput) {
    for row in &mut output.instructions {
        if !row.exceptions.is_empty()
            && (!row.register_writes.is_empty() || !row.memory_writes.is_empty())
        {
            // OpenC legacy sideband writes are keyed by static PC and can belong to a different
            // dynamic occurrence than the precise-trap terminal. Precise RISC-V exceptions have
            // no architectural destination or memory side effects, so discard ambiguous writes
            // on the trapping row rather than rejecting the whole trace.
            row.register_writes.clear();
            row.memory_writes.clear();
        }
    }
}

fn suppress_legacy_streaming_rows(
    trace: &OpenCTrace,
    per_hart: &mut BTreeMap<u32, HartExecutionOutput>,
) {
    for (&hart_id, output) in per_hart.iter_mut() {
        if !trace.has_v2_for_hart(hart_id) {
            // Legacy traces identify rows by static PC. A loop can retire the same PC again and
            // extend its aggregate timing after that row was already streamed, which violates the
            // streaming collector's immutable-row contract. Only V2 traces have stable dynamic
            // tokens, so legacy rows are published once from the final snapshot.
            output.instructions.clear();
        }
    }
}

fn streaming_frontiers_by_hart(trace: &OpenCTrace) -> BTreeMap<u32, HartStreamingFrontier> {
    let mut commit_events_by_hart = BTreeMap::<u32, Vec<&CommitEvent>>::new();
    for (&hart_id, hart_trace) in &trace.harts {
        for commit in &hart_trace.commit_events {
            commit_events_by_hart
                .entry(hart_id)
                .or_default()
                .push(commit);
        }
    }
    for events in commit_events_by_hart.values_mut() {
        events.sort_by_key(|event| event.observation_index);
    }

    let mut out = BTreeMap::new();
    for (hart_id, events) in commit_events_by_hart {
        let max_stable_observation_index = events
            .len()
            .checked_sub(STREAMING_COMMIT_HOLDBACK)
            .and_then(|stable_count| stable_count.checked_sub(1))
            .and_then(|stable_last_idx| events.get(stable_last_idx).copied())
            .map(|event| event.observation_index);
        let mut stable_before_cycle = max_stable_observation_index.and_then(|stable_obs| {
            events
                .iter()
                .filter(|event| event.observation_index <= stable_obs)
                .map(|event| event.cycle)
                .max()
                .map(|cycle| cycle.saturating_add(1))
        });

        let earliest_pending_cycle = trace.hart_state(hart_id).and_then(|hart_trace| {
            hart_trace
                .pending_register_writes
                .iter()
                .map(|write| write.cycle)
                .chain(
                    hart_trace
                        .pending_float_register_writes
                        .iter()
                        .map(|write| write.cycle),
                )
                .chain(
                    hart_trace
                        .pending_store_writes
                        .iter()
                        .map(|write| write.cycle),
                )
                .min()
        });

        if let Some(pending_cycle) = earliest_pending_cycle {
            let pending_frontier = events
                .iter()
                .take_while(|event| event.cycle < pending_cycle)
                .collect::<Vec<_>>();
            let pending_stable_index = pending_frontier
                .len()
                .checked_sub(STREAMING_PENDING_COMMIT_HOLDBACK)
                .and_then(|stable_count| stable_count.checked_sub(1))
                .and_then(|stable_last_idx| pending_frontier.get(stable_last_idx).copied())
                .map(|event| event.observation_index);
            match (max_stable_observation_index, pending_stable_index) {
                (Some(base), Some(pending)) => {
                    let capped = base.min(pending);
                    stable_before_cycle = events
                        .iter()
                        .filter(|event| event.observation_index <= capped)
                        .map(|event| event.cycle)
                        .max()
                        .map(|cycle| cycle.saturating_add(1));
                    out.insert(
                        hart_id,
                        HartStreamingFrontier {
                            max_stable_observation_index: Some(capped),
                            stable_before_cycle,
                        },
                    );
                    continue;
                }
                (None, Some(pending)) => {
                    stable_before_cycle = events
                        .iter()
                        .filter(|event| event.observation_index <= pending)
                        .map(|event| event.cycle)
                        .max()
                        .map(|cycle| cycle.saturating_add(1));
                    out.insert(
                        hart_id,
                        HartStreamingFrontier {
                            max_stable_observation_index: Some(pending),
                            stable_before_cycle,
                        },
                    );
                    continue;
                }
                (_, None) => {
                    out.insert(
                        hart_id,
                        HartStreamingFrontier {
                            max_stable_observation_index: None,
                            stable_before_cycle: None,
                        },
                    );
                    continue;
                }
            }
        }

        out.insert(
            hart_id,
            HartStreamingFrontier {
                max_stable_observation_index,
                stable_before_cycle,
            },
        );
    }

    out
}

fn filter_per_hart_output_for_streaming(
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    tracers: &BTreeMap<u32, Tracer>,
    trace: &OpenCTrace,
    frontiers: &BTreeMap<u32, HartStreamingFrontier>,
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
                    *hart_id,
                    tracer,
                    trace,
                    frontiers.get(hart_id).copied().unwrap_or_default(),
                ),
            )
        })
        .collect()
}

fn filter_hart_output_for_streaming(
    hart: &HartExecutionOutput,
    hart_id: u32,
    tracer: &Tracer,
    trace: &OpenCTrace,
    frontier: HartStreamingFrontier,
) -> HartExecutionOutput {
    let instructions = hart
        .instructions
        .iter()
        .take_while(|instruction| {
            instruction_ready_for_streaming(instruction, hart_id, tracer, trace, frontier)
        })
        .cloned()
        .collect();

    HartExecutionOutput {
        hart_id: hart.hart_id,
        instructions,
    }
}

fn instruction_ready_for_streaming(
    instruction: &AsmInstructionExecution,
    hart_id: u32,
    tracer: &Tracer,
    trace: &OpenCTrace,
    frontier: HartStreamingFrontier,
) -> bool {
    let Some(limit) = frontier.stable_before_cycle else {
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
    if let Some(commit_observation) = trace.commit_observation_index(hart_id, instruction.pc)
        && frontier
            .max_stable_observation_index
            .is_some_and(|stable| commit_observation > stable)
    {
        return false;
    }

    let Some(trace_instruction) = tracer.instruction_for_pc(&instruction.pc) else {
        return true;
    };
    if let Some(index) = gpr_destination_register(&trace_instruction.disassembly)
        && index != 0
        && !instruction_register_write_ready(instruction, 'x', index)
    {
        return false;
    }
    if let Some(index) = fpr_destination_register(&trace_instruction.disassembly)
        && !instruction_register_write_ready(instruction, 'f', index)
    {
        return false;
    }
    if instruction_writes_memory(&trace_instruction.disassembly)
        && !instruction_memory_write_ready(instruction)
    {
        return false;
    }

    true
}

fn instruction_register_write_ready(
    instruction: &AsmInstructionExecution,
    prefix: char,
    index: u8,
) -> bool {
    let expected = format!("{prefix}{index}");
    instruction
        .register_writes
        .iter()
        .any(|write| write.name == expected)
}

fn instruction_memory_write_ready(instruction: &AsmInstructionExecution) -> bool {
    !instruction.memory_writes.is_empty()
}

fn gpr_destination_register(disassembly: &str) -> Option<u8> {
    let opcode = opcode(disassembly)?;
    if !gpr_writing_opcode(opcode) {
        return None;
    }
    // C.JAL and C.JALR write the architectural link register implicitly.
    // C.JAL has no operand; C.JALR keeps its *source* register as the sole
    // operand, so treating that operand as `rd` would route a sideband
    // `regwrite` for x1 to the wrong instruction (or leave it pending).  The
    // latter used to make the shared PC-relative-link comparison effect fail
    // closed as an execution_failure even though the V2 trace contained the
    // retired x1 write.
    if matches!(opcode, "c.jal" | "c.jalr") {
        return Some(1);
    }
    destination_register(disassembly)
}

fn fpr_destination_register(disassembly: &str) -> Option<u8> {
    let opcode = opcode(disassembly)?;
    if !fpr_writing_opcode(opcode) {
        return None;
    }
    float_destination_register(disassembly)
}

fn gpr_writing_opcode(opcode: &str) -> bool {
    if opcode.starts_with("lr.") || opcode.starts_with("sc.") || opcode.starts_with("amo") {
        return true;
    }
    matches!(
        opcode,
        "lb" | "lbu"
            | "lh"
            | "lhu"
            | "lw"
            | "lwu"
            | "ld"
            | "c.lw"
            | "c.ld"
            | "c.lwsp"
            | "c.ldsp"
            | "csrrw"
            | "csrrs"
            | "csrrc"
            | "csrrwi"
            | "csrrsi"
            | "csrrci"
            | "addi"
            | "addiw"
            | "slti"
            | "sltiu"
            | "xori"
            | "ori"
            | "andi"
            | "slli"
            | "srli"
            | "srai"
            | "slliw"
            | "srliw"
            | "sraiw"
            | "lui"
            | "auipc"
            | "add"
            | "sub"
            | "sll"
            | "slt"
            | "sltu"
            | "xor"
            | "srl"
            | "sra"
            | "or"
            | "and"
            | "addw"
            | "subw"
            | "sllw"
            | "srlw"
            | "sraw"
            | "mul"
            | "mulh"
            | "mulhsu"
            | "mulhu"
            | "div"
            | "divu"
            | "rem"
            | "remu"
            | "mulw"
            | "divw"
            | "divuw"
            | "remw"
            | "remuw"
            | "jal"
            | "jalr"
            | "c.jal"
            | "c.jalr"
            | "feq.s"
            | "flt.s"
            | "fle.s"
            | "fclass.s"
            | "fcvt.w.s"
            | "fcvt.wu.s"
            | "fcvt.l.s"
            | "fcvt.lu.s"
            | "fmv.x.w"
            | "frflags"
            | "frrm"
            | "frcsr"
            | "feq.d"
            | "flt.d"
            | "fle.d"
            | "fclass.d"
            | "fcvt.w.d"
            | "fcvt.wu.d"
            | "fcvt.l.d"
            | "fcvt.lu.d"
            | "fmv.x.d"
            | "feq.h"
            | "flt.h"
            | "fle.h"
            | "fclass.h"
            | "fcvt.w.h"
            | "fcvt.wu.h"
            | "fcvt.l.h"
            | "fcvt.lu.h"
            | "fmv.x.h"
            | "c.li"
            | "c.lui"
            | "c.addi"
            | "c.addiw"
            | "c.addi16sp"
            | "c.addi4spn"
            | "c.slli"
            | "c.srli"
            | "c.srai"
            | "c.andi"
            | "c.mv"
            | "c.add"
            | "c.sub"
            | "c.xor"
            | "c.or"
            | "c.and"
            | "c.subw"
            | "c.addw"
    )
}

fn fpr_writing_opcode(opcode: &str) -> bool {
    matches!(
        opcode,
        "flw"
            | "fld"
            | "fmadd.s"
            | "fmsub.s"
            | "fnmsub.s"
            | "fnmadd.s"
            | "fadd.s"
            | "fsub.s"
            | "fmul.s"
            | "fdiv.s"
            | "fsqrt.s"
            | "fsgnj.s"
            | "fsgnjn.s"
            | "fsgnjx.s"
            | "fmin.s"
            | "fmax.s"
            | "fcvt.s.d"
            | "fcvt.s.w"
            | "fcvt.s.wu"
            | "fcvt.s.l"
            | "fcvt.s.lu"
            | "fmv.w.x"
            | "fmadd.d"
            | "fmsub.d"
            | "fnmsub.d"
            | "fnmadd.d"
            | "fadd.d"
            | "fsub.d"
            | "fmul.d"
            | "fdiv.d"
            | "fsqrt.d"
            | "fsgnj.d"
            | "fsgnjn.d"
            | "fsgnjx.d"
            | "fmin.d"
            | "fmax.d"
            | "fcvt.d.s"
            | "fcvt.d.w"
            | "fcvt.d.wu"
            | "fcvt.d.l"
            | "fcvt.d.lu"
            | "fmv.d.x"
            | "flh"
            | "fmadd.h"
            | "fmsub.h"
            | "fnmsub.h"
            | "fnmadd.h"
            | "fadd.h"
            | "fsub.h"
            | "fmul.h"
            | "fdiv.h"
            | "fsqrt.h"
            | "fsgnj.h"
            | "fsgnjn.h"
            | "fsgnjx.h"
            | "fmin.h"
            | "fmax.h"
            | "fcvt.h.s"
            | "fcvt.h.d"
            | "fcvt.s.h"
            | "fcvt.d.h"
            | "fcvt.h.w"
            | "fcvt.h.wu"
            | "fcvt.h.l"
            | "fcvt.h.lu"
            | "fmv.h.x"
            | "c.flw"
            | "c.flwsp"
            | "c.fld"
            | "c.fldsp"
    )
}

fn opcode(disassembly: &str) -> Option<&str> {
    disassembly
        .split_whitespace()
        .next()
        .map(|op| op.trim_end_matches(','))
}

fn destination_register(disassembly: &str) -> Option<u8> {
    let operand = disassembly.split_whitespace().nth(1)?;
    let register = operand.split(',').next()?.trim();
    let raw = register.strip_prefix('x')?;
    raw.parse::<u8>().ok()
}

fn float_destination_register(disassembly: &str) -> Option<u8> {
    let operand = disassembly.split_whitespace().nth(1)?;
    let register = operand.split(',').next()?.trim();
    let raw = register.strip_prefix('f')?;
    raw.parse::<u8>().ok().filter(|index| *index < 32)
}

fn masked_bytes_u128(address: u64, data: u128, mask: u64) -> Result<Vec<(u64, u8)>, OpenCError> {
    let mut out = Vec::new();
    let mut remaining = mask;
    let beat_base = address & !0xf;
    while remaining != 0 {
        let bit = remaining.trailing_zeros() as u64;
        if bit >= 16 {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: memory mask lane {bit} exceeds 128-bit trace data at 0x{address:x}"
            )));
        }
        let value = ((data >> (bit * 8)) & 0xff) as u8;
        out.push((beat_base + bit, value));
        remaining &= remaining - 1;
    }
    Ok(out)
}

fn detect_provider_binary_kind(path: &Path) -> Result<ProviderBinaryKind, OpenCError> {
    let bytes = fs::read(path)?;
    if bytes.starts_with(b"#!") {
        return Ok(ProviderBinaryKind::LegacyWrapper);
    }
    if bytes.starts_with(b"\x7fELF") {
        return Ok(ProviderBinaryKind::DirectElf);
    }
    Err(OpenCError::BuildElfError(format!(
        "{CORE_NAME} provider binary has unsupported format: {}",
        path.display()
    )))
}

fn prepare_direct_runtime_inputs(
    binary: &Path,
    elf_path: &Path,
    work_dir: &Path,
    trace_path: &Path,
) -> Result<(), OpenCError> {
    fs::create_dir_all(work_dir)?;
    fs::write(trace_path, b"")?;

    let objcopy = resolve_riscv_tool_required("riscv64-unknown-elf-objcopy")?;
    let objdump = resolve_riscv_tool("riscv64-unknown-elf-objdump");
    let srec2vmem = resolve_srec2vmem(binary)?;

    let case_elf = work_dir.join("case.elf");
    let case_obj = work_dir.join("case.obj");
    let case_inst_hex = work_dir.join("case_inst.hex");
    let case_data_hex = work_dir.join("case_data.hex");
    let inst_pat = work_dir.join("inst.pat");
    let data_pat = work_dir.join("data.pat");

    fs::copy(elf_path, &case_elf)?;

    if let Some(objdump) = objdump {
        let mut cmd = Command::new(objdump);
        cmd.arg("-S")
            .arg("-Mnumeric")
            .arg(&case_elf)
            .stdout(Stdio::from(fs::File::create(&case_obj)?));
        if let Err(error) = run_command_checked(&mut cmd) {
            info!("{CORE_NAME}: skipping objdump side artifact after failure: {error}");
        }
    }

    run_command_checked(
        Command::new(&objcopy)
            .arg("-O")
            .arg("srec")
            .arg(&case_elf)
            .arg(&case_inst_hex)
            .arg("-j")
            .arg(".text*")
            .arg("-j")
            .arg(".rodata*")
            .arg("-j")
            .arg(".eh_frame*"),
    )?;
    run_command_checked(
        Command::new(&objcopy)
            .arg("-O")
            .arg("srec")
            .arg(&case_elf)
            .arg(&case_data_hex)
            .arg("-j")
            .arg(".data*")
            .arg("-j")
            .arg(".bss")
            .arg("-j")
            .arg(".COMMON"),
    )?;
    run_command_checked(
        Command::new(&srec2vmem)
            .arg(&case_inst_hex)
            .arg(&inst_pat)
            .current_dir(work_dir),
    )?;
    run_command_checked(
        Command::new(&srec2vmem)
            .arg(&case_data_hex)
            .arg(&data_pat)
            .current_dir(work_dir),
    )?;

    Ok(())
}

fn run_command_checked(cmd: &mut Command) -> Result<(), OpenCError> {
    let command_display = format!("{:?}", cmd);
    let output = cmd.output().map_err(|source| {
        OpenCError::from(ProcessError::SpawnFailed {
            command: command_display.clone(),
            source,
        })
    })?;
    if output.status.success() {
        return Ok(());
    }
    Err(OpenCError::from(ProcessError::ProcessFailed {
        command: command_display,
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }))
}

fn resolve_srec2vmem(binary: &Path) -> Result<PathBuf, OpenCError> {
    if let Some(path) = env::var_os(OPENC_SREC2VMEM_ENV) {
        let candidate = PathBuf::from(path);
        if candidate.is_file() {
            return canonicalize_existing(&candidate);
        }
    }

    let parent = binary.parent().unwrap_or_else(|| Path::new("."));
    let sibling_asset = parent.join(OPENC_SREC2VMEM_ASSET);
    if sibling_asset.is_file() {
        return canonicalize_existing(&sibling_asset);
    }

    if let Some(path) = find_upward_file(parent, Path::new("smart_run/tests/bin/Srec2vmem")) {
        return canonicalize_existing(&path);
    }
    if let Some(path) = find_upward_file(
        parent,
        Path::new("cores/openc906/smart_run/tests/bin/Srec2vmem"),
    ) {
        return canonicalize_existing(&path);
    }

    Err(OpenCError::BuildElfError(format!(
        "{CORE_NAME} direct ELF mode requires runtime support file {OPENC_SREC2VMEM_ASSET}"
    )))
}

fn resolve_riscv_tool_required(tool_name: &str) -> Result<PathBuf, OpenCError> {
    resolve_riscv_tool(tool_name).ok_or_else(|| {
        OpenCError::BuildElfError(format!(
            "{CORE_NAME} direct ELF mode requires {tool_name} in TOOL_EXTENSION, RISCV/bin, or PATH"
        ))
    })
}

fn resolve_riscv_tool(tool_name: &str) -> Option<PathBuf> {
    let mut search_dirs = Vec::new();
    if let Some(tool_dir) = env::var_os("TOOL_EXTENSION") {
        search_dirs.push(PathBuf::from(tool_dir));
    }
    if let Some(riscv_root) = env::var_os("RISCV") {
        search_dirs.push(PathBuf::from(riscv_root).join("bin"));
    }
    for dir in search_dirs {
        let candidate = dir.join(tool_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            let candidate = dir.join(tool_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_upward_file(start: &Path, relative: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join(relative);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn canonicalize_existing(path: &Path) -> Result<PathBuf, OpenCError> {
    if path.is_file() {
        return fs::canonicalize(path).map_err(OpenCError::from);
    }
    Err(OpenCError::BuildElfError(format!(
        "built ELF path does not exist: {}",
        path.display()
    )))
}

fn is_command_available(path_or_command: &Path) -> bool {
    if path_or_command.components().count() > 1 || path_or_command.is_absolute() {
        return path_or_command.exists();
    }
    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            if dir.join(path_or_command).exists() {
                return true;
            }
        }
    }
    false
}

fn parse_register(value: &str) -> Result<Option<u8>, OpenCError> {
    let Some(raw) = value.strip_prefix('x') else {
        return Err(OpenCError::from(ParseError::InvalidRegisterName {
            name: value.to_string(),
        }));
    };
    Ok(Some(raw.parse::<u8>().map_err(|source| {
        OpenCError::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })?))
}

fn parse_float_register(value: &str) -> Result<Option<u8>, OpenCError> {
    let Some(raw) = value.strip_prefix('f') else {
        return Err(OpenCError::from(ParseError::InvalidRegisterName {
            name: value.to_string(),
        }));
    };
    Ok(Some(raw.parse::<u8>().map_err(|source| {
        OpenCError::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })?))
}

fn parse_prefixed_hex_u64(value: &str) -> Result<u64, OpenCError> {
    let digits = value
        .trim()
        .strip_prefix("0x")
        .or_else(|| value.trim().strip_prefix("0X"))
        .unwrap_or_else(|| value.trim());
    u64::from_str_radix(digits, 16).map_err(|source| {
        OpenCError::from(ParseError::HexParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_prefixed_hex_u128(value: &str) -> Result<u128, OpenCError> {
    let digits = value
        .trim()
        .strip_prefix("0x")
        .or_else(|| value.trim().strip_prefix("0X"))
        .unwrap_or_else(|| value.trim());
    u128::from_str_radix(digits, 16).map_err(|source| {
        OpenCError::from(ParseError::HexParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_decimal_u64(value: &str) -> Result<u64, OpenCError> {
    value.parse::<u64>().map_err(|source| {
        OpenCError::from(ParseError::IntParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn parse_decimal_u32(value: &str) -> Result<u32, OpenCError> {
    value.parse::<u32>().map_err(|source| {
        OpenCError::from(ParseError::IntParseError {
            value: value.to_string(),
            source,
        })
    })
}

fn invalid_line(line: &str) -> OpenCError {
    OpenCError::from(LogParseError::InvalidLineFormat {
        line: line.to_string(),
    })
}

fn register_sort_key(name: &str) -> Option<(char, &str)> {
    let mut chars = name.chars();
    let prefix = chars.next()?;
    let number = chars.as_str();
    if number.is_empty() || !number.chars().all(|ch| ch.is_ascii_digit()) {
        return None;
    }
    let normalized = number.trim_start_matches('0');
    Some((
        prefix,
        if normalized.is_empty() {
            "0"
        } else {
            normalized
        },
    ))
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

