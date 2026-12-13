use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering as AtomicOrdering},
};
use std::thread;
use std::time::{Duration, Instant};

use log::info;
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
    RegisterValue as TraitRegisterValue, configure_command_process_group, kill_child_process_group,
    kill_process_group_id, typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    error::BuildElfError,
    tracer::{
        DynamicInstructionRecord, Tracer, build_raw_hart_execution_output,
        try_build_dynamic_hart_execution_output,
    },
    write_binary_file,
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const CORE_NAME: &str = "openc910";
const BINARY_ENV_RV64: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C";
const BINARY_ENV_RV64F: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C";
const BINARY_ENV_RV64FD: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C";
const BINARY_ENV_RV64_2C: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C";
const BINARY_ENV_RV64F_2C: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C";
const BINARY_ENV_RV64FD_2C: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C";
const BINARY_ENV_RV64_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV";
const BINARY_ENV_RV64F_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV";
const BINARY_ENV_RV64FD_COV: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C_COV";
const BINARY_ENV_RV64_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV";
const BINARY_ENV_RV64F_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV";
const BINARY_ENV_RV64FD_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C_COV";
const BINARY_ENV_RV64_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64F_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64FD_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C_COV_LIGHT";
const BINARY_ENV_RV64_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV_LIGHT";
const BINARY_ENV_RV64F_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV_LIGHT";
const BINARY_ENV_RV64FD_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C_COV_LIGHT";
const OPENC_SREC2VMEM_ASSET: &str = "openc_srec2vmem";
const OPENC_SREC2VMEM_ENV: &str = "CX_RISCV_CORES_OPENC_SREC2VMEM";
const TRACE_FILE_NAME: &str = "openc910_trace_hart_00000000.log";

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
    completion_report_path: Option<PathBuf>,
}

#[derive(Debug, Error)]
pub enum OpenCError {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("OpenC910 binary not found: {path}")]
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
    pub value: u64,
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
pub struct DispatchMap {
    pub hart: u32,
    pub cycle: u64,
    pub iid: u8,
    pub rd: u8,
    pub preg: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct PhysicalRegisterWrite {
    pub hart: u32,
    pub cycle: u64,
    pub preg: u8,
    pub value: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FloatDispatchMap {
    pub hart: u32,
    pub cycle: u64,
    pub iid: u8,
    pub rd: u8,
    pub fpreg: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct PhysicalFloatRegisterWrite {
    pub hart: u32,
    pub cycle: u64,
    pub fpreg: u8,
    pub value: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CommitEvent {
    pub hart: u32,
    pub pc: u64,
    pub cycle: u64,
    pub iid: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TerminalEvent {
    pub hart: u32,
    pub pc: u64,
    pub insn: u32,
    pub insn_len: u8,
    pub iid: u8,
    /// Architectural retirement sequence.  Precise traps encode `-` in the
    /// trace and remain `None` in the public V2 timing model.
    pub trace_instret_seq: Option<u64>,
    pub cause: u64,
    pub privilege: u8,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InterruptEvent {
    pub hart: u32,
    pub cycle: u64,
    pub cause: u64,
    pub privilege: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreRawEvent {
    pub hart: u32,
    pub cycle: u64,
    pub iid: u8,
    pub address: u64,
    pub bytes_vld: u16,
    pub data: u64,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum StoreLifecycleKind {
    Create,
    Merge,
    Complete,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreLifecycleEvent {
    pub hart: u32,
    pub cycle: u64,
    pub iid: Option<u8>,
    pub entry_ptr: u8,
    pub kind: StoreLifecycleKind,
    pub address: Option<u64>,
    pub bytes_vld: Option<u16>,
    pub data: Option<u128>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum StoreFinalKind {
    Dcache,
    BiuAw,
    BiuW,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreFinalEvent {
    pub hart: u32,
    pub cycle: u64,
    pub iid: Option<u8>,
    pub entry_ptr: u8,
    pub kind: StoreFinalKind,
    pub address: Option<u64>,
    pub bytes_vld: Option<u16>,
    pub data: Option<u128>,
    pub burst_len: Option<u8>,
    pub burst_size: Option<u8>,
    pub last_beat: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct HartTraceState {
    /// CX Trace V2 terminal records in dynamic, oldest-to-youngest order.
    pub terminal_events: Vec<TerminalEvent>,
    pub interrupt_events: Vec<InterruptEvent>,
    pub register_writes: HashMap<u64, HashMap<String, RegisterWrite>>,
    pub memory_writes: HashMap<u64, HashMap<u64, MemoryWrite>>,
    pub exceptions: HashMap<u64, ExceptionEvent>,
    pub instruction_timings: HashMap<u64, InstructionTiming>,
    pub has_standalone_store_events: bool,
    pub store_raw_events: Vec<StoreRawEvent>,
    pub store_lifecycle_events: Vec<StoreLifecycleEvent>,
    pub store_final_events: Vec<StoreFinalEvent>,
    pub dispatch_maps: Vec<DispatchMap>,
    pub physical_register_writes: Vec<PhysicalRegisterWrite>,
    pub float_dispatch_maps: Vec<FloatDispatchMap>,
    pub physical_float_register_writes: Vec<PhysicalFloatRegisterWrite>,
    pub commit_events: Vec<CommitEvent>,
}

impl HartTraceState {
    fn has_content(&self) -> bool {
        !self.terminal_events.is_empty()
            || !self.interrupt_events.is_empty()
            || !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.exceptions.is_empty()
            || !self.store_raw_events.is_empty()
            || !self.store_lifecycle_events.is_empty()
            || !self.store_final_events.is_empty()
            || !self.instruction_timings.is_empty()
    }

    fn max_cycle(&self) -> Option<u64> {
        let sideband_max = self
            .store_raw_events
            .iter()
            .map(|event| event.cycle)
            .chain(self.store_lifecycle_events.iter().map(|event| event.cycle))
            .chain(self.store_final_events.iter().map(|event| event.cycle))
            .max();
        let terminal_max = self
            .terminal_events
            .iter()
            .filter_map(|event| event.timing.clk_end)
            .chain(self.interrupt_events.iter().map(|event| event.cycle))
            .max();
        self.instruction_timings
            .values()
            .filter_map(|timing| timing.clk_start.or(timing.clk_end))
            .max()
            .max(terminal_max)
            .max(sideband_max)
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct OpenCTrace {
    pub harts: BTreeMap<u32, HartTraceState>,
}

impl OpenCTrace {
    fn hart_state(&self, hart_id: u32) -> Option<&HartTraceState> {
        self.harts.get(&hart_id)
    }

    fn hart_state_mut(&mut self, hart_id: u32) -> &mut HartTraceState {
        self.harts.entry(hart_id).or_default()
    }

    fn has_content(&self) -> bool {
        self.harts.values().any(HartTraceState::has_content)
    }

    fn max_cycle(&self) -> Option<u64> {
        self.harts
            .values()
            .filter_map(HartTraceState::max_cycle)
            .max()
    }
}

#[derive(Debug)]
struct CommitPacket<'a> {
    commit: &'a CommitEvent,
    covered_pcs: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
    pub extension_override: Option<riscv_fuzz_plugin_api::IsaExtensions>,
    pub hart_count: u32,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(360);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
            extension_override: None,
            hart_count: 1,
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
        let dual = self.hart_count >= 2;
        let (env_var, fallback_env_var) = match (
            profile.active_float_extension(&extensions),
            dual,
            self.coverage_mode,
        ) {
            (FloatExtension::None, false, coverage::CoverageMode::Off) => {
                (BINARY_ENV_RV64, Some(BINARY_ENV_RV64FD))
            }
            (FloatExtension::F, false, coverage::CoverageMode::Off) => {
                (BINARY_ENV_RV64F, Some(BINARY_ENV_RV64FD))
            }
            (FloatExtension::FD, false, coverage::CoverageMode::Off) => (BINARY_ENV_RV64FD, None),
            (FloatExtension::None, true, coverage::CoverageMode::Off) => {
                (BINARY_ENV_RV64_2C, Some(BINARY_ENV_RV64FD_2C))
            }
            (FloatExtension::F, true, coverage::CoverageMode::Off) => {
                (BINARY_ENV_RV64F_2C, Some(BINARY_ENV_RV64FD_2C))
            }
            (FloatExtension::FD, true, coverage::CoverageMode::Off) => (BINARY_ENV_RV64FD_2C, None),
            (FloatExtension::None, false, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64_COV, Some(BINARY_ENV_RV64FD_COV))
            }
            (FloatExtension::F, false, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64F_COV, Some(BINARY_ENV_RV64FD_COV))
            }
            (FloatExtension::FD, false, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64FD_COV, None)
            }
            (FloatExtension::None, true, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64_2C_COV, Some(BINARY_ENV_RV64FD_2C_COV))
            }
            (FloatExtension::F, true, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64F_2C_COV, Some(BINARY_ENV_RV64FD_2C_COV))
            }
            (FloatExtension::FD, true, coverage::CoverageMode::Full) => {
                (BINARY_ENV_RV64FD_2C_COV, None)
            }
            (FloatExtension::None, false, coverage::CoverageMode::Light) => {
                (BINARY_ENV_RV64_COV_LIGHT, Some(BINARY_ENV_RV64FD_COV_LIGHT))
            }
            (FloatExtension::F, false, coverage::CoverageMode::Light) => (
                BINARY_ENV_RV64F_COV_LIGHT,
                Some(BINARY_ENV_RV64FD_COV_LIGHT),
            ),
            (FloatExtension::FD, false, coverage::CoverageMode::Light) => {
                (BINARY_ENV_RV64FD_COV_LIGHT, None)
            }
            (FloatExtension::None, true, coverage::CoverageMode::Light) => (
                BINARY_ENV_RV64_2C_COV_LIGHT,
                Some(BINARY_ENV_RV64FD_2C_COV_LIGHT),
            ),
            (FloatExtension::F, true, coverage::CoverageMode::Light) => (
                BINARY_ENV_RV64F_2C_COV_LIGHT,
                Some(BINARY_ENV_RV64FD_2C_COV_LIGHT),
            ),
            (FloatExtension::FD, true, coverage::CoverageMode::Light) => {
                (BINARY_ENV_RV64FD_2C_COV_LIGHT, None)
            }
            (FloatExtension::FDQ, _, _) => {
                return Err(OpenCError::BuildElfError(
                    "OpenC910 metadata does not provide a Q-capable binary".to_string(),
                ));
            }
        };

        let value = match env::var(env_var) {
            Ok(value) if !value.trim().is_empty() => value,
            Ok(_) | Err(_) => {
                let Some(fallback_env_var) = fallback_env_var else {
                    return Err(OpenCError::EnvVarNotSet {
                        var: env_var.to_string(),
                    });
                };
                let value = env::var(fallback_env_var).map_err(|_| OpenCError::EnvVarNotSet {
                    var: env_var.to_string(),
                })?;
                if value.trim().is_empty() {
                    return Err(OpenCError::EnvVarNotSet {
                        var: env_var.to_string(),
                    });
                }
                value
            }
        };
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
        if harts == 0 || harts > 2 {
            return Err(ConfigError::InvalidConfiguration {
                message: format!("{CORE_NAME} supports 1 or 2 harts, got {harts}"),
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

    /// Execute a testcase while retaining the typed sequence mapping used by
    /// streaming execution.  A single pseudo such as `lla` expands to an
    /// `auipc`/`addi` pair; textual source matching cannot tell the
    /// provider-relative intermediate value from the final architectural
    /// address.  Keeping the typed mapping in the completed path prevents a
    /// replay from manufacturing a comparison-evidence failure (or a later
    /// cascade) at that intermediate row.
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
        let mut perf_notes = Vec::new();
        let total_harts = per_hart.len() as u32;
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let labels = section_labels_for_hart(total_harts, hart_id);
            let tracer_result =
                if let Some(sequences) = typed_sequences_for_hart(typed_sequences, hart_id) {
                    Tracer::new_for_sequences_with_section_labels(
                        sequences,
                        &run_result.build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                } else {
                    Tracer::new_with_section_labels(
                        hart_insts,
                        &run_result.build.disassembly_file,
                        labels,
                        self.config.isa_base,
                    )
                };
            let tracer = tracer_result.map_err(|source| {
                OpenCError::from(ElfError::DumpLoadFailed {
                    path: run_result.build.disassembly_file.clone(),
                    source,
                })
            })?;
            let (hart_output, recovery_stats) = build_execution_output_with_store_recovery_stats(
                &trace,
                hart_id,
                &tracer,
                float_extension,
                true,
            )?;
            per_hart_out.insert(hart_id, hart_output);
            perf_notes.extend(recovery_stats.render_notes(hart_id));
        }

        let mut output = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        output.per_hart = per_hart_out;
        let per_hart_perf = match measure_per_hart_roi(
            &run_result.build.disassembly_file,
            &trace,
            &output.per_hart,
        ) {
            Ok(metrics) => metrics,
            Err(error) => {
                perf_notes.push(format!(
                    "{CORE_NAME} architectural trace is available but ROI metrics are unavailable: {error}"
                ));
                BTreeMap::new()
            }
        };
        output.perf = PerfMetrics {
            global_cycles: trace.max_cycle(),
            per_hart: per_hart_perf,
            notes: perf_notes,
            ..PerfMetrics::default()
        };
        Ok(output)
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
        // The trace is a useful liveness signal, but it is not a completion
        // guarantee: a faulty DUT can keep retiring a terminal/wait loop and
        // grow the trace forever.  Keep the existing inactivity watchdog and
        // add the configured wall-clock ceiling so a case cannot monopolize a
        // worker indefinitely.
        let started_at = Instant::now();
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut timed_out = None;
        let mut status = None;

        // Parsing a growing trace can take longer than one polling interval.
        // A PID-only watchdog keeps the configured wall-clock ceiling
        // effective even while the main thread is inside parse_trace().
        let timeout_expired = Arc::new(AtomicBool::new(false));
        let watchdog_stop = Arc::new(AtomicBool::new(false));
        let watchdog = self.config.timeout.map(|limit| {
            let timeout_expired = Arc::clone(&timeout_expired);
            let watchdog_stop = Arc::clone(&watchdog_stop);
            let pid = child.id();
            thread::spawn(move || {
                let deadline = Instant::now() + limit;
                loop {
                    if watchdog_stop.load(AtomicOrdering::Acquire) {
                        return;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        if !watchdog_stop.load(AtomicOrdering::Acquire) {
                            timeout_expired.store(true, AtomicOrdering::Release);
                            let _ = kill_process_group_id(pid);
                        }
                        return;
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    thread::sleep(remaining.min(Duration::from_millis(50)));
                }
            })
        });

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
                if timeout_expired.load(AtomicOrdering::Acquire) {
                    timed_out = self.config.timeout;
                    break;
                }
                last_complete_len = complete_len;
                let trace = parse_trace(Cursor::new(trace_text))?;
                if trace.has_content() {
                    let ready =
                        self.streaming_snapshot(&trace, &tracers, float_extension, false)?;
                    let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
                    if !keep_going {
                        let _ = kill_child_process_group(&mut child);
                        let _ = child.wait();
                        watchdog_stop.store(true, AtomicOrdering::Release);
                        if let Some(watchdog) = watchdog {
                            let _ = watchdog.join();
                        }
                        let _ = join_log_thread(stdout_handle, "stdout")?;
                        let _ = join_log_thread(stderr_handle, "stderr")?;
                        return Ok(None);
                    }
                }
            }

            if exited {
                break;
            }
            if timeout_expired.load(AtomicOrdering::Acquire) {
                timed_out = self.config.timeout;
                let _ = kill_child_process_group(&mut child);
                status = Some(child.wait()?);
                break;
            }
            if let Some(limit) = self.config.timeout
                && (started_at.elapsed() >= limit
                    || last_progress_at.is_some_and(|last| last.elapsed() >= limit))
            {
                timed_out = Some(limit);
                let _ = kill_child_process_group(&mut child);
                status = Some(child.wait()?);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        watchdog_stop.store(true, AtomicOrdering::Release);
        if let Some(watchdog) = watchdog {
            let _ = watchdog.join();
        }

        if timed_out.is_some() && status.is_none() {
            status = Some(child.wait()?);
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
        validate_completion_report(plan.completion_report_path.as_deref())?;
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
        if !delta.emit_per_hart_delta(&ready, true, emit) {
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

        let mut perf_notes = Vec::new();
        for (hart_id, tracer) in &tracers {
            perf_notes.extend(
                collect_store_recovery_stats(&trace, *hart_id, tracer, true)?
                    .render_notes(*hart_id),
            );
        }

        let per_hart_perf = match measure_per_hart_roi(&build.disassembly_file, &trace, &ready) {
            Ok(metrics) => metrics,
            Err(error) => {
                perf_notes.push(format!(
                    "{CORE_NAME} architectural trace is available but ROI metrics are unavailable: {error}"
                ));
                BTreeMap::new()
            }
        };
        Ok(Some(PerfMetrics {
            global_cycles: trace.max_cycle(),
            per_hart: per_hart_perf,
            notes: perf_notes,
            ..PerfMetrics::default()
        }))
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
        if harts == 0 || harts > 2 {
            return Err(ConfigError::InvalidConfiguration {
                message: format!("{CORE_NAME} supports 1 or 2 harts, got {harts}"),
            }
            .into());
        }

        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base {
                return Err(OpenCError::BuildElfError(
                    "prepared OpenC910 provider or ISA differs from request".into(),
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
        let total_harts = per_hart.len() as u32;
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let labels = section_labels_for_hart(total_harts, hart_id);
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
            let stable_before_cycle = streaming_stable_commit_cycles_by_hart(trace);
            let mut filtered =
                filter_per_hart_output_for_streaming(&per_hart, tracers, &stable_before_cycle);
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
        configure_command_process_group(&mut cmd);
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
        let started_at = Instant::now();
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
                && (started_at.elapsed() >= limit
                    || last_progress_at.is_some_and(|last| last.elapsed() >= limit))
            {
                timed_out = true;
                let _ = kill_child_process_group(&mut child);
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
        validate_completion_report(plan.completion_report_path.as_deref())?;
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
        let (current_dir, args, completion_report_path) = match kind {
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
                (run_dir.to_path_buf(), args, None)
            }
            ProviderBinaryKind::DirectElf => {
                prepare_direct_runtime_inputs(&binary, &elf_path, &work_dir, &trace_path)?;
                let completion_report_path = work_dir.join("run_case.report");
                if completion_report_path.exists() {
                    fs::remove_file(&completion_report_path)?;
                }
                let trace_isa = match isa_profiles()
                    .for_isa(self.config.isa_base)
                    .active_float_extension(&self.config.resolved_extensions())
                {
                    FloatExtension::None => "rv64i",
                    FloatExtension::F => "rv64f",
                    FloatExtension::FD => "rv64fd",
                    FloatExtension::FDQ => "rv64fdq",
                };
                (
                    work_dir,
                    vec![
                        OsString::from(format!("+cx_trace={}", trace_path.display())),
                        OsString::from(format!("+cx_harts={}", self.config.hart_count)),
                        OsString::from(format!("+cx_isa={trace_isa}")),
                        OsString::from(format!("+covfile={}", coverage_path.display())),
                    ],
                    Some(completion_report_path),
                )
            }
        };

        Ok(LaunchPlan {
            binary,
            args,
            current_dir,
            trace_path,
            coverage_path,
            completion_report_path,
        })
    }
}

fn completion_report_status(text: &str) -> Option<bool> {
    if text.contains("TEST FAIL") {
        Some(false)
    } else if text.contains("TEST PASS") {
        Some(true)
    } else {
        None
    }
}

fn validate_completion_report(path: Option<&Path>) -> Result<(), OpenCError> {
    let Some(path) = path else {
        return Ok(());
    };
    let text = fs::read_to_string(path).map_err(|source| {
        OpenCError::BuildElfError(format!(
            "failed to read OpenC910 completion report {}: {source}",
            path.display()
        ))
    })?;
    match completion_report_status(&text) {
        Some(true) => Ok(()),
        Some(false) => Err(OpenCError::from(ProcessError::ProcessFailed {
            command: "OpenC910 direct testbench completion report".to_string(),
            stderr: format!("{} reports TEST FAIL", path.display()),
        })),
        None => Err(OpenCError::BuildElfError(format!(
            "OpenC910 completion report has no TEST PASS/TEST FAIL result: {}",
            path.display()
        ))),
    }
}

#[derive(Debug)]
pub struct OpenCRunResult {
    pub build: ElfBuildResult,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
    pub trace_path: PathBuf,
}

fn section_labels_for_hart(
    total_harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (total_harts > 1, hart_id) {
        // The section filter uses a half-open [start, end) range. End at the
        // exact source end after the ROI-end marker, keeping completion writes
        // outside the testcase's typed dynamic stream.
        (true, 0) => &[("cx_roi_begin_h0:", "hart0_testcase_code_end:")],
        (true, 1) => &[("cx_roi_begin_h1:", "hart1_testcase_code_end:")],
        _ => &[("testcase_code:", "exit:")],
    }
}

fn measure_per_hart_roi(
    dump_path: &Path,
    trace: &OpenCTrace,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
) -> Result<BTreeMap<u32, HartPerfMetrics>, OpenCError> {
    let dump = fs::read_to_string(dump_path)?;
    per_hart
        .iter()
        .map(|(&hart_id, output)| {
            let begin = symbol_pc_from_dump(&dump, &format!("cx_roi_begin_h{hart_id}"))?;
            let end = symbol_pc_from_dump(&dump, &format!("cx_roi_end_h{hart_id}"))?;
            let metrics = match trace.hart_state(hart_id) {
                Some(state) if !state.terminal_events.is_empty() => {
                    measure_v2_terminal_roi(hart_id, state, begin, end)?
                }
                _ => HartPerfMetrics::measure_roi(output, begin, end).map_err(|error| {
                    OpenCError::BuildElfError(format!(
                        "{CORE_NAME}: failed to measure hart {hart_id} ROI: {error}"
                    ))
                })?,
            };
            Ok((hart_id, metrics))
        })
        .collect()
}

fn measure_v2_terminal_roi(
    hart_id: u32,
    state: &HartTraceState,
    begin_marker_pc: u64,
    end_marker_pc: u64,
) -> Result<HartPerfMetrics, OpenCError> {
    let invalid = |detail: String| {
        OpenCError::BuildElfError(format!(
            "{CORE_NAME}: failed to measure hart {hart_id} V2 ROI: {detail}"
        ))
    };
    let begin_index = state
        .terminal_events
        .iter()
        .position(|event| event.pc == begin_marker_pc)
        .ok_or_else(|| invalid(format!("missing begin marker PC 0x{begin_marker_pc:x}")))?;
    let end_index = state
        .terminal_events
        .iter()
        .enumerate()
        .skip(begin_index + 1)
        .find_map(|(index, event)| (event.pc == end_marker_pc).then_some(index))
        .ok_or_else(|| invalid(format!("missing end marker PC 0x{end_marker_pc:x}")))?;

    let mut tokens = HashSet::new();
    let mut previous_term_seq: Option<u64> = None;
    let mut previous_instret_seq: Option<u64> = None;
    let mut retired_in_roi = 0u64;
    let mut payload_terminal_count = 0u64;
    let mut trap_count = 0u64;

    for (relative_index, event) in state.terminal_events[begin_index..=end_index]
        .iter()
        .enumerate()
    {
        let timing = &event.timing;
        if !timing.is_v2() || !timing.is_consistent() {
            return Err(invalid(format!(
                "invalid terminal at trace row {}",
                begin_index + relative_index
            )));
        }
        let token = timing
            .token
            .ok_or_else(|| invalid("terminal is missing token".to_string()))?;
        if !tokens.insert(token) {
            return Err(invalid(format!("duplicate token {token}")));
        }
        let term_seq = timing
            .term_seq
            .ok_or_else(|| invalid("terminal is missing term_seq".to_string()))?;
        if let Some(previous) = previous_term_seq {
            let expected = previous
                .checked_add(1)
                .ok_or_else(|| invalid("term_seq overflow".to_string()))?;
            if term_seq != expected {
                return Err(invalid(format!(
                    "non-contiguous term_seq: expected {expected}, got {term_seq}"
                )));
            }
        }
        previous_term_seq = Some(term_seq);

        let is_marker = relative_index == 0 || begin_index + relative_index == end_index;
        match timing.retired {
            Some(true) => {
                let instret_seq = timing.instret_seq.ok_or_else(|| {
                    invalid(format!(
                        "retired terminal token {token} is missing instret_seq"
                    ))
                })?;
                if let Some(previous) = previous_instret_seq {
                    let expected = previous
                        .checked_add(1)
                        .ok_or_else(|| invalid("instret_seq overflow".to_string()))?;
                    if instret_seq != expected {
                        return Err(invalid(format!(
                            "non-contiguous instret_seq: expected {expected}, got {instret_seq}"
                        )));
                    }
                }
                previous_instret_seq = Some(instret_seq);
                if !is_marker {
                    retired_in_roi = retired_in_roi
                        .checked_add(1)
                        .ok_or_else(|| invalid("retired count overflow".to_string()))?;
                }
            }
            Some(false) => {
                if !is_marker {
                    trap_count = trap_count
                        .checked_add(1)
                        .ok_or_else(|| invalid("trap count overflow".to_string()))?;
                }
            }
            None => {
                return Err(invalid(format!(
                    "terminal token {token} has no retired state"
                )));
            }
        }
        if !is_marker {
            payload_terminal_count = payload_terminal_count
                .checked_add(1)
                .ok_or_else(|| invalid("terminal count overflow".to_string()))?;
        }
    }

    for (name, index) in [("begin", begin_index), ("end", end_index)] {
        if state.terminal_events[index].timing.retired != Some(true) {
            return Err(invalid(format!("{name} marker did not retire normally")));
        }
    }
    let roi_start_cycle = state.terminal_events[begin_index]
        .timing
        .clk_start
        .ok_or_else(|| invalid("begin marker is missing start cycle".to_string()))?;
    let roi_end_cycle = state.terminal_events[end_index]
        .timing
        .clk_end
        .ok_or_else(|| invalid("end marker is missing end cycle".to_string()))?;
    let roi_cycles = roi_end_cycle
        .checked_sub(roi_start_cycle)
        .and_then(|cycles| cycles.checked_add(1))
        .ok_or_else(|| invalid("invalid inclusive ROI interval".to_string()))?;

    Ok(HartPerfMetrics {
        roi_start_cycle: Some(roi_start_cycle),
        roi_end_cycle: Some(roi_end_cycle),
        roi_cycles: Some(roi_cycles),
        retired_in_roi: Some(retired_in_roi),
        payload_terminal_count: Some(payload_terminal_count),
        trap_count: Some(trap_count),
        ..HartPerfMetrics::default()
    })
}

fn symbol_pc_from_dump(dump: &str, symbol: &str) -> Result<u64, OpenCError> {
    let marker = format!("<{symbol}>:");
    dump.lines()
        .find_map(|line| {
            line.contains(&marker)
                .then(|| line.split_whitespace().next())
                .flatten()
        })
        .and_then(|pc| u64::from_str_radix(pc.trim_start_matches("0x"), 16).ok())
        .ok_or_else(|| {
            OpenCError::BuildElfError(format!(
                "{CORE_NAME}: symbol {symbol} is missing from ELF disassembly"
            ))
        })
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

fn parse_trace<R: BufRead>(reader: R) -> Result<OpenCTrace, OpenCError> {
    let mut trace = OpenCTrace::default();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("CXTRACE v=2 event=inst_terminal ") {
            parse_v2_terminal_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("CXTRACE v=2 event=interrupt ") {
            parse_v2_interrupt_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("commit ") {
            parse_commit_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("store_raw ") {
            parse_store_raw_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("storelink ") {
            parse_store_link_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("storecomplete ") {
            parse_store_complete_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("storefinal ") {
            parse_store_final_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("store ") {
            parse_store_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("dispatch ") {
            parse_dispatch_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("pregwrite ") {
            parse_pregwrite_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("fdispatch ") {
            parse_fdispatch_line(&mut trace, trimmed)?;
        } else if trimmed.starts_with("fpregwrite ") {
            parse_fpregwrite_line(&mut trace, trimmed)?;
        }
    }

    // The testbench intentionally retains legacy commit records.  Once V2 is
    // present, use it as the sole architectural commit stream so the recovery
    // logic does not see every terminal twice.
    for (&hart, state) in &mut trace.harts {
        if !state.terminal_events.is_empty() {
            state.commit_events = state
                .terminal_events
                .iter()
                .map(|event| CommitEvent {
                    hart,
                    pc: event.pc,
                    cycle: event
                        .timing
                        .clk_end
                        .expect("validated V2 event has end cycle"),
                    iid: Some(event.iid),
                })
                .collect();
        }
    }
    Ok(trace)
}

fn duplicate_line(message: impl Into<String>) -> OpenCError {
    OpenCError::from(LogParseError::InvalidLineFormat {
        line: message.into(),
    })
}

fn parse_v2_terminal_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut core = None;
    let mut hart = None;
    let mut token = None;
    let mut term_seq = None;
    let mut trace_instret_seq = None;
    let mut commit_slot = None;
    let mut pc = None;
    let mut insn = None;
    let mut insn_len = None;
    let mut iid = None;
    let mut start_cycle = None;
    let mut end_cycle = None;
    let mut span = None;
    let mut start_kind = None;
    let mut end_kind = None;
    let mut retired = None;
    let mut trap = None;
    let mut cause = None;
    let mut cause_is_none = None;
    let mut privilege = None;

    for field in trimmed.split_whitespace().skip(2) {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        match key {
            "core" => core = Some(value),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "token" => token = Some(parse_decimal_u64(value)?),
            "term_seq" => term_seq = Some(parse_decimal_u64(value)?),
            "instret_seq" => {
                trace_instret_seq = Some(
                    (value != "-")
                        .then(|| parse_decimal_u64(value))
                        .transpose()?,
                )
            }
            "commit_slot" => commit_slot = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "insn" => {
                let raw = parse_prefixed_hex_u64(value)?;
                insn = Some(u32::try_from(raw).map_err(|_| invalid_line(trimmed))?);
            }
            "insn_len" => insn_len = Some(parse_decimal_u8(value)?),
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "start_cycle" => start_cycle = Some(parse_decimal_u64(value)?),
            "end_cycle" => end_cycle = Some(parse_decimal_u64(value)?),
            "span" => span = Some(parse_decimal_u64(value)?),
            "start_kind" => start_kind = Some(value),
            "end_kind" => end_kind = Some(value),
            "retired" => retired = Some(parse_decimal_u8(value)?),
            "trap" => trap = Some(parse_decimal_u8(value)?),
            "cause" => {
                let is_none = value == "none";
                cause = Some(if is_none {
                    0
                } else {
                    parse_decimal_u64(value)?
                });
                cause_is_none = Some(is_none);
            }
            "priv" => privilege = Some(parse_decimal_u8(value)?),
            _ => {}
        }
    }

    if core != Some(CORE_NAME) || start_kind != Some("backend_alloc") {
        return Err(invalid_line(trimmed));
    }
    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let token = token.ok_or_else(|| invalid_line(trimmed))?;
    let term_seq = term_seq.ok_or_else(|| invalid_line(trimmed))?;
    let trace_instret_seq = trace_instret_seq.ok_or_else(|| invalid_line(trimmed))?;
    let commit_slot = commit_slot.ok_or_else(|| invalid_line(trimmed))?;
    let pc = pc.ok_or_else(|| invalid_line(trimmed))?;
    let insn = insn.ok_or_else(|| invalid_line(trimmed))?;
    let insn_len = insn_len.ok_or_else(|| invalid_line(trimmed))?;
    let iid = iid.ok_or_else(|| invalid_line(trimmed))?;
    let start_cycle = start_cycle.ok_or_else(|| invalid_line(trimmed))?;
    let end_cycle = end_cycle.ok_or_else(|| invalid_line(trimmed))?;
    let span = span.ok_or_else(|| invalid_line(trimmed))?;
    let retired = retired.ok_or_else(|| invalid_line(trimmed))?;
    let trap = trap.ok_or_else(|| invalid_line(trimmed))?;
    let cause = cause.ok_or_else(|| invalid_line(trimmed))?;
    let cause_is_none = cause_is_none.ok_or_else(|| invalid_line(trimmed))?;
    let privilege = privilege.ok_or_else(|| invalid_line(trimmed))?;

    // C910 retires up to three ROB entries per cycle, and each entry may
    // represent up to three folded architectural instructions.  The V2
    // testbench flattens those into architectural commit slots 0..=8.
    if commit_slot > 8 || iid > 0x7f || privilege > 3 || !matches!(insn_len, 2 | 4) {
        return Err(invalid_line(trimmed));
    }
    if (insn_len == 4) != (insn & 0b11 == 0b11) {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: instruction encoding/length mismatch: {trimmed}"
        )));
    }

    let terminal_kind = match (end_kind, retired, trap, trace_instret_seq, cause_is_none) {
        (Some("arch_commit"), 1, 0, Some(_), true) => InstructionTerminalKind::ArchCommit,
        (Some("precise_trap"), 0, 1, None, false) => InstructionTerminalKind::PreciseTrap,
        _ => return Err(invalid_line(trimmed)),
    };
    let timing = InstructionTiming::new_v2(
        start_cycle,
        end_cycle,
        token,
        term_seq,
        trace_instret_seq,
        commit_slot,
        terminal_kind,
    );
    if timing.clk_span != Some(span) || !timing.is_consistent() {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: inconsistent CX Trace V2 interval: {trimmed}"
        )));
    }

    let state = trace.hart_state_mut(hart);
    if state
        .terminal_events
        .iter()
        .any(|event| event.timing.token == Some(token))
    {
        return Err(duplicate_line(format!(
            "{CORE_NAME}: duplicate V2 token {token} on hart {hart}"
        )));
    }
    if let Some(previous) = state.terminal_events.last() {
        let expected_term = previous
            .timing
            .term_seq
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| invalid_line(trimmed))?;
        if term_seq != expected_term {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: non-contiguous term_seq on hart {hart}: expected {expected_term}, got {term_seq}"
            )));
        }
        if let Some(actual_instret) = trace_instret_seq
            && let Some(previous_instret) = state
                .terminal_events
                .iter()
                .rev()
                .find_map(|event| event.trace_instret_seq)
        {
            let expected_instret = previous_instret
                .checked_add(1)
                .ok_or_else(|| invalid_line(trimmed))?;
            if actual_instret != expected_instret {
                return Err(duplicate_line(format!(
                    "{CORE_NAME}: non-contiguous instret_seq on hart {hart}: expected {expected_instret}, got {actual_instret}"
                )));
            }
        }
        if previous.timing.clk_end == Some(end_cycle)
            && previous
                .timing
                .commit_slot
                .is_some_and(|previous_slot| previous_slot >= commit_slot)
        {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: commit_slot is not oldest-to-youngest on hart {hart}: {trimmed}"
            )));
        }
    }

    state.terminal_events.push(TerminalEvent {
        hart,
        pc,
        insn,
        insn_len,
        iid,
        trace_instret_seq,
        cause,
        privilege,
        timing,
    });
    Ok(())
}

fn parse_v2_interrupt_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut core = None;
    let mut hart = None;
    let mut cycle = None;
    let mut cause = None;
    let mut privilege = None;
    for field in trimmed.split_whitespace().skip(2) {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        match key {
            "core" => core = Some(value),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "cause" => cause = Some(parse_decimal_u64(value)?),
            "priv" => privilege = Some(parse_decimal_u8(value)?),
            "token" | "term_seq" | "instret_seq" => return Err(invalid_line(trimmed)),
            _ => {}
        }
    }
    if core != Some(CORE_NAME) {
        return Err(invalid_line(trimmed));
    }
    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    let privilege = privilege.ok_or_else(|| invalid_line(trimmed))?;
    if cycle == 0 || privilege > 3 {
        return Err(invalid_line(trimmed));
    }
    trace
        .hart_state_mut(hart)
        .interrupt_events
        .push(InterruptEvent {
            hart,
            cycle,
            cause: cause.ok_or_else(|| invalid_line(trimmed))?,
            privilege,
        });
    Ok(())
}

fn parse_commit_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut iid = None;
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
            "iid" => iid = Some(parse_decimal_u8(value)?),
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
    let timing = InstructionTiming::new(Some(cycle), Some(cycle), Some(1));
    let key = (hart, pc);
    insert_instruction_timing(trace, key, timing.clone())?;
    trace.hart_state_mut(hart).commit_events.push(CommitEvent {
        hart,
        pc,
        cycle,
        iid,
    });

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
        insert_memory_write(trace, key, address, data, mask, timing.clone())?;
    }
    if let Some(code) = exc_cause {
        insert_exception(trace, key, code, timing)?;
    }
    Ok(())
}

fn parse_store_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut commit_cycle = None;
    let mut hart = None;
    let mut pc = None;
    let mut mem_addr = None;
    let mut mem_mask = None;
    let mut mem_data = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "commit_cycle" => commit_cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "pc" => pc = Some(parse_prefixed_hex_u64(value)?),
            "mem_addr" => mem_addr = Some(parse_prefixed_hex_u64(value)?),
            "mem_mask" => mem_mask = Some(parse_prefixed_hex_u64(value)?),
            "mem_data" => mem_data = Some(parse_prefixed_hex_u64(value)?),
            _ => {}
        }
    }

    let line_cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let pc = pc.ok_or_else(|| invalid_line(trimmed))?;
    validate_memory_tuple(mem_addr, mem_mask, mem_data, trimmed)?;
    let timing = match commit_cycle {
        Some(commit_cycle) if commit_cycle <= line_cycle => {
            InstructionTiming::new(Some(commit_cycle), Some(line_cycle), None)
        }
        Some(commit_cycle) => InstructionTiming::new(Some(line_cycle), Some(commit_cycle), None),
        None => InstructionTiming::new(Some(line_cycle), Some(line_cycle), Some(1)),
    };
    insert_instruction_timing(trace, (hart, pc), timing.clone())?;
    trace.hart_state_mut(hart).has_standalone_store_events = true;

    if let (Some(address), Some(mask), Some(data)) = (mem_addr, mem_mask, mem_data) {
        insert_memory_write(trace, (hart, pc), address, data, mask, timing)?;
    }
    Ok(())
}

fn parse_store_raw_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut raw_addr = None;
    let mut raw_bytes_vld = None;
    let mut raw_data = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "raw_addr" => raw_addr = Some(parse_prefixed_hex_u64(value)?),
            "raw_bytes_vld" => raw_bytes_vld = Some(parse_prefixed_hex_u64(value)? as u16),
            "raw_data" => raw_data = Some(parse_prefixed_hex_u64(value)?),
            _ => {}
        }
    }

    let event = StoreRawEvent {
        hart: hart.ok_or_else(|| invalid_line(trimmed))?,
        cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
        iid: iid.ok_or_else(|| invalid_line(trimmed))?,
        address: raw_addr.ok_or_else(|| invalid_line(trimmed))?,
        bytes_vld: raw_bytes_vld.ok_or_else(|| invalid_line(trimmed))?,
        data: raw_data.ok_or_else(|| invalid_line(trimmed))?,
    };
    trace
        .hart_state_mut(event.hart)
        .store_raw_events
        .push(event);
    Ok(())
}

fn parse_store_link_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut entry_ptr = None;
    let mut kind = None;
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
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "entry" => entry_ptr = Some(parse_prefixed_hex_u64(value)? as u8),
            "addr" => address = Some(parse_prefixed_hex_u64(value)?),
            "bytes_vld" => bytes_vld = Some(parse_prefixed_hex_u64(value)? as u16),
            "data" => data = Some(parse_prefixed_hex_u128(value)?),
            "kind" => {
                kind = Some(match value {
                    "create" => StoreLifecycleKind::Create,
                    "merge" => StoreLifecycleKind::Merge,
                    _ => return Err(invalid_line(trimmed)),
                })
            }
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .store_lifecycle_events
        .push(StoreLifecycleEvent {
            hart,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            iid: Some(iid.ok_or_else(|| invalid_line(trimmed))?),
            entry_ptr: entry_ptr.ok_or_else(|| invalid_line(trimmed))?,
            kind: kind.ok_or_else(|| invalid_line(trimmed))?,
            address,
            bytes_vld,
            data,
        });
    Ok(())
}

fn parse_store_complete_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut entry_ptr = None;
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
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "entry" => entry_ptr = Some(parse_prefixed_hex_u64(value)? as u8),
            "addr" => address = Some(parse_prefixed_hex_u64(value)?),
            "bytes_vld" => bytes_vld = Some(parse_prefixed_hex_u64(value)? as u16),
            "data" => data = Some(parse_prefixed_hex_u128(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .store_lifecycle_events
        .push(StoreLifecycleEvent {
            hart,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            iid,
            entry_ptr: entry_ptr.ok_or_else(|| invalid_line(trimmed))?,
            kind: StoreLifecycleKind::Complete,
            address,
            bytes_vld,
            data,
        });
    Ok(())
}

fn parse_store_final_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut entry_ptr = None;
    let mut kind = None;
    let mut address = None;
    let mut bytes_vld = None;
    let mut data = None;
    let mut burst_len = None;
    let mut burst_size = None;
    let mut last_beat = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "entry" => entry_ptr = Some(parse_prefixed_hex_u64(value)? as u8),
            "addr" => address = Some(parse_prefixed_hex_u64(value)?),
            "bytes_vld" => bytes_vld = Some(parse_prefixed_hex_u64(value)? as u16),
            "data" => data = Some(parse_prefixed_hex_u128(value)?),
            "len" => burst_len = Some(parse_prefixed_hex_u64(value)? as u8),
            "size" => burst_size = Some(parse_prefixed_hex_u64(value)? as u8),
            "last" => last_beat = Some(parse_decimal_u8(value)? != 0),
            "kind" => {
                kind = Some(match value {
                    "dcache" => StoreFinalKind::Dcache,
                    "biu_aw" => StoreFinalKind::BiuAw,
                    "biu_w" => StoreFinalKind::BiuW,
                    _ => return Err(invalid_line(trimmed)),
                })
            }
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .store_final_events
        .push(StoreFinalEvent {
            hart,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            iid,
            entry_ptr: entry_ptr.ok_or_else(|| invalid_line(trimmed))?,
            kind: kind.ok_or_else(|| invalid_line(trimmed))?,
            address,
            bytes_vld,
            data,
            burst_len,
            burst_size,
            last_beat,
        });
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

fn parse_dispatch_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut rd = None;
    let mut preg = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "rd" => rd = parse_register(value)?,
            "preg" => preg = Some(parse_decimal_u8(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    let iid = iid.ok_or_else(|| invalid_line(trimmed))?;
    let rd = rd.ok_or_else(|| invalid_line(trimmed))?;
    let preg = preg.ok_or_else(|| invalid_line(trimmed))?;
    trace.hart_state_mut(hart).dispatch_maps.push(DispatchMap {
        hart,
        cycle,
        iid,
        rd,
        preg,
    });
    Ok(())
}

fn parse_pregwrite_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut preg = None;
    let mut value = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, raw)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(raw)?),
            "hart" => hart = Some(parse_decimal_u32(raw)?),
            "preg" => preg = Some(parse_decimal_u8(raw)?),
            "value" => value = Some(parse_prefixed_hex_u64(raw)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    let cycle = cycle.ok_or_else(|| invalid_line(trimmed))?;
    let preg = preg.ok_or_else(|| invalid_line(trimmed))?;
    let value = value.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .physical_register_writes
        .push(PhysicalRegisterWrite {
            hart,
            cycle,
            preg,
            value,
        });
    Ok(())
}

fn parse_fdispatch_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut iid = None;
    let mut rd = None;
    let mut fpreg = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(value)?),
            "hart" => hart = Some(parse_decimal_u32(value)?),
            "iid" => iid = Some(parse_decimal_u8(value)?),
            "rd" => rd = parse_float_register(value)?,
            "fpreg" => fpreg = Some(parse_decimal_u8(value)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .float_dispatch_maps
        .push(FloatDispatchMap {
            hart,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            iid: iid.ok_or_else(|| invalid_line(trimmed))?,
            rd: rd.ok_or_else(|| invalid_line(trimmed))?,
            fpreg: fpreg.ok_or_else(|| invalid_line(trimmed))?,
        });
    Ok(())
}

fn parse_fpregwrite_line(trace: &mut OpenCTrace, trimmed: &str) -> Result<(), OpenCError> {
    let mut cycle = None;
    let mut hart = None;
    let mut fpreg = None;
    let mut value = None;

    for token in trimmed.split_whitespace().skip(1) {
        let Some((key, raw)) = token.split_once('=') else {
            continue;
        };
        match key {
            "cycle" => cycle = Some(parse_decimal_u64(raw)?),
            "hart" => hart = Some(parse_decimal_u32(raw)?),
            "fpreg" => fpreg = Some(parse_decimal_u8(raw)?),
            "value" => value = Some(parse_prefixed_hex_u64(raw)?),
            _ => {}
        }
    }

    let hart = hart.ok_or_else(|| invalid_line(trimmed))?;
    trace
        .hart_state_mut(hart)
        .physical_float_register_writes
        .push(PhysicalFloatRegisterWrite {
            hart,
            cycle: cycle.ok_or_else(|| invalid_line(trimmed))?,
            fpreg: fpreg.ok_or_else(|| invalid_line(trimmed))?,
            value: value.ok_or_else(|| invalid_line(trimmed))?,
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

fn insert_packetized_instruction_timing(
    associated: &mut OpenCTrace,
    raw_trace: &OpenCTrace,
    key: (u32, u64),
    packet_timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let (hart, pc) = key;
    let raw_has_direct_timing = raw_trace
        .hart_state(hart)
        .and_then(|hart_trace| hart_trace.instruction_timings.get(&pc))
        .is_some();
    if raw_has_direct_timing {
        return insert_instruction_timing(associated, key, packet_timing);
    }

    let timings = &mut associated.hart_state_mut(hart).instruction_timings;
    timings.insert(pc, packet_timing);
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
    data: u64,
    mask: u64,
    timing: InstructionTiming,
) -> Result<(), OpenCError> {
    let bytes = masked_bytes(address, data, mask)?;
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

fn associate_physical_register_writes(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<OpenCTrace, OpenCError> {
    let mut associated = trace.clone();
    let hart_trace = trace.hart_state(hart_id).cloned().unwrap_or_default();
    let mut dispatch_maps = hart_trace.dispatch_maps.clone();
    dispatch_maps.sort_by_key(|map| (map.hart, map.cycle, map.iid));

    let mut preg_writes = hart_trace.physical_register_writes.clone();
    preg_writes.sort_by_key(|write| (write.hart, write.cycle, write.preg));

    let mut float_dispatch_maps = hart_trace.float_dispatch_maps.clone();
    float_dispatch_maps.sort_by_key(|map| (map.hart, map.cycle, map.iid));

    let mut fpreg_writes = hart_trace.physical_float_register_writes.clone();
    fpreg_writes.sort_by_key(|write| (write.hart, write.cycle, write.fpreg));

    let commits = hart_trace.commit_events.iter().collect::<Vec<_>>();
    let source_instruction_pcs = tracer
        .instructions()
        .iter()
        .filter(|inst| inst.trace_inst_local_index.is_some())
        .map(|inst| inst.pc)
        .collect::<Vec<_>>();
    let traced_pc_positions = tracer
        .instructions()
        .iter()
        .map(|instruction| instruction.pc)
        .enumerate()
        .map(|(index, pc)| (pc, index))
        .collect::<HashMap<_, _>>();
    let exception_pcs = hart_trace
        .exceptions
        .keys()
        .copied()
        .collect::<HashSet<_>>();
    let packets = build_commit_packets(
        &commits,
        &source_instruction_pcs,
        &traced_pc_positions,
        &exception_pcs,
        final_snapshot,
    );
    let packet_order = commit_packet_processing_order(&packets);

    let mut used_mappings = vec![false; dispatch_maps.len()];
    let mut used_float_mappings = vec![false; float_dispatch_maps.len()];
    let mut selected_gpr_write_cycles = HashMap::<(u64, u8), u64>::new();
    let mut selected_fpr_write_cycles = HashMap::<(u64, u8), u64>::new();

    for packet_index in packet_order {
        let packet = &packets[packet_index];
        let commit = packet.commit;
        if packet.covered_pcs.is_empty() {
            continue;
        }

        for &pc in &packet.covered_pcs {
            let packet_timing =
                InstructionTiming::new(Some(commit.cycle), Some(commit.cycle), Some(1));
            insert_packetized_instruction_timing(
                &mut associated,
                trace,
                (commit.hart, pc),
                packet_timing.clone(),
            )?;
            let timing = associated
                .hart_state(commit.hart)
                .and_then(|hart_trace| hart_trace.instruction_timings.get(&pc))
                .cloned()
                .unwrap_or(packet_timing);

            let Some(iid) = commit.iid else {
                continue;
            };
            let Some(inst) = tracer.instruction_for_pc(&pc) else {
                continue;
            };

            if let Some(rd) = gpr_destination_register(&inst.disassembly)
                && rd != 0
            {
                let min_iid_cycle = commit.iid.and_then(|iid| {
                    dispatch_maps
                        .iter()
                        .filter(|map| {
                            map.hart == commit.hart
                                && map.iid == iid
                                && map.rd == rd
                                && map.cycle <= commit.cycle
                        })
                        .map(|map| map.cycle)
                        .max()
                        .map(|cycle| cycle.saturating_sub(1))
                });
                let Some((mapping_index, mapping)) =
                    dispatch_maps
                        .iter()
                        .enumerate()
                        .find(|(mapping_index, map)| {
                            !used_mappings[*mapping_index]
                                && map.hart == commit.hart
                                && map.iid == iid
                                && map.rd == rd
                                && min_iid_cycle.is_none_or(|min_cycle| map.cycle >= min_cycle)
                                && map.cycle <= commit.cycle
                        })
                else {
                    continue;
                };
                let next_preg_dispatch_cycle = dispatch_maps
                    .iter()
                    .filter(|map| {
                        map.hart == mapping.hart
                            && map.preg == mapping.preg
                            && map.cycle > mapping.cycle
                    })
                    .map(|map| map.cycle)
                    .min();
                let Some(write) = preg_writes.iter().find(|write| {
                    write.hart == commit.hart
                        && write.preg == mapping.preg
                        && write.cycle >= mapping.cycle
                        && next_preg_dispatch_cycle.is_none_or(|cycle| write.cycle < cycle)
                }) else {
                    continue;
                };
                used_mappings[mapping_index] = true;
                record_associated_register_write(
                    &mut associated,
                    (commit.hart, pc),
                    format!("x{rd}"),
                    rd,
                    write.value,
                    timing.clone(),
                    write.cycle,
                    &mut selected_gpr_write_cycles,
                )?;
            }

            if let Some(rd) = fpr_destination_register(&inst.disassembly) {
                let min_iid_cycle = commit.iid.and_then(|iid| {
                    float_dispatch_maps
                        .iter()
                        .filter(|map| {
                            map.hart == commit.hart
                                && map.iid == iid
                                && map.rd == rd
                                && map.cycle <= commit.cycle
                        })
                        .map(|map| map.cycle)
                        .max()
                        .map(|cycle| cycle.saturating_sub(1))
                });
                let Some((mapping_index, mapping)) =
                    float_dispatch_maps
                        .iter()
                        .enumerate()
                        .find(|(mapping_index, map)| {
                            !used_float_mappings[*mapping_index]
                                && map.hart == commit.hart
                                && map.iid == iid
                                && map.rd == rd
                                && min_iid_cycle.is_none_or(|min_cycle| map.cycle >= min_cycle)
                                && map.cycle <= commit.cycle
                        })
                else {
                    continue;
                };
                let next_fpreg_dispatch_cycle = float_dispatch_maps
                    .iter()
                    .filter(|map| {
                        map.hart == mapping.hart
                            && map.fpreg == mapping.fpreg
                            && map.cycle > mapping.cycle
                    })
                    .map(|map| map.cycle)
                    .min();
                let Some(write) = fpreg_writes.iter().find(|write| {
                    write.hart == commit.hart
                        && write.fpreg == mapping.fpreg
                        && write.cycle >= mapping.cycle
                        && next_fpreg_dispatch_cycle.is_none_or(|cycle| write.cycle < cycle)
                }) else {
                    continue;
                };
                used_float_mappings[mapping_index] = true;
                record_associated_register_write(
                    &mut associated,
                    (commit.hart, pc),
                    format!("f{rd}"),
                    rd,
                    write.value,
                    timing.clone(),
                    write.cycle,
                    &mut selected_fpr_write_cycles,
                )?;
            }
        }
    }

    Ok(associated)
}

fn commit_packet_processing_order(packets: &[CommitPacket<'_>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(packets.len());
    let mut index = 0usize;
    while index < packets.len() {
        let run_start = index;
        let run_pc = packets[index].commit.pc;
        while index < packets.len() && packets[index].commit.pc == run_pc {
            index += 1;
        }
        for packet_index in (run_start..index).rev() {
            order.push(packet_index);
        }
    }
    order
}

fn build_commit_packets<'a>(
    commits: &[&'a CommitEvent],
    source_instruction_pcs: &[u64],
    traced_pc_positions: &HashMap<u64, usize>,
    exception_pcs: &HashSet<u64>,
    final_snapshot: bool,
) -> Vec<CommitPacket<'a>> {
    let mut packets = Vec::with_capacity(commits.len());
    for (commit_index, commit) in commits.iter().enumerate() {
        let covered_pcs = packetized_commit_pcs(
            commit,
            commits.get(commit_index + 1).copied(),
            source_instruction_pcs,
            traced_pc_positions,
            exception_pcs,
            final_snapshot,
        );
        packets.push(CommitPacket {
            commit,
            covered_pcs,
        });
    }
    packets
}

fn packetized_commit_pcs(
    commit: &CommitEvent,
    next_commit: Option<&CommitEvent>,
    source_instruction_pcs: &[u64],
    traced_pc_positions: &HashMap<u64, usize>,
    exception_pcs: &HashSet<u64>,
    final_snapshot: bool,
) -> Vec<u64> {
    let Some(start_trace_index) = traced_pc_positions.get(&commit.pc).copied() else {
        return Vec::new();
    };
    // An exception commit takes control flow away from static order (the trap
    // target is usually later in the trace), so its packet must not be smeared
    // over every subsequently-replayed instruction.  The failed instruction
    // itself is the only PC this commit is allowed to cover; the replayed
    // capsule is covered by its own replayed commit packets.
    if exception_pcs.contains(&commit.pc) {
        return vec![commit.pc];
    }
    let next_trace_index = next_commit.and_then(|next| traced_pc_positions.get(&next.pc).copied());
    let end_trace_index = next_trace_index.filter(|next_index| *next_index > start_trace_index);
    let may_extend_to_trace_end = next_commit.is_none();

    let mut covered_pcs = source_instruction_pcs
        .iter()
        .copied()
        .filter(|pc| {
            let Some(position) = traced_pc_positions.get(pc).copied() else {
                return false;
            };
            if position < start_trace_index {
                return false;
            }
            if let Some(end) = end_trace_index {
                position < end
            } else {
                // When the next observed commit does not move forward in static trace order
                // (for example duplicate/same-PC commit records), extending this packet to the
                // end of the trace smears one commit across unrelated later instructions.
                (may_extend_to_trace_end && final_snapshot) || position == start_trace_index
            }
        })
        .collect::<Vec<_>>();
    if covered_pcs.is_empty() {
        covered_pcs.push(commit.pc);
    }
    covered_pcs
}

fn upsert_associated_register_write(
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
            return Err(duplicate_line(format!(
                "{CORE_NAME}: conflicting associated register write for hart={hart} pc=0x{pc:x} {register}: 0x{:x} vs 0x{value:x}",
                previous.value
            )));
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

fn record_associated_register_write(
    trace: &mut OpenCTrace,
    key: (u32, u64),
    register: String,
    index: u8,
    value: u64,
    timing: InstructionTiming,
    write_cycle: u64,
    selected_cycles: &mut HashMap<(u64, u8), u64>,
) -> Result<(), OpenCError> {
    let (_, pc) = key;
    let cycle_key = (pc, index);
    match selected_cycles.get(&cycle_key).copied() {
        Some(previous_cycle) if write_cycle <= previous_cycle => Ok(()),
        Some(_) => {
            let (hart, pc) = key;
            let writes = trace
                .hart_state_mut(hart)
                .register_writes
                .entry(pc)
                .or_default();
            let Some(existing) = writes.get_mut(&register) else {
                return upsert_associated_register_write(
                    trace, key, register, index, value, timing,
                );
            };
            existing.value = value;
            merge_instruction_timing(&mut existing.timing, &timing);
            selected_cycles.insert(cycle_key, write_cycle);
            Ok(())
        }
        None => {
            let (hart, pc) = key;
            if trace
                .hart_state(hart)
                .and_then(|hart_trace| hart_trace.register_writes.get(&pc))
                .is_some_and(|writes| writes.contains_key(&register))
            {
                return Ok(());
            }
            upsert_associated_register_write(trace, key, register, index, value, timing)?;
            selected_cycles.insert(cycle_key, write_cycle);
            Ok(())
        }
    }
}

fn build_execution_output(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    float_extension: FloatExtension,
    final_snapshot: bool,
) -> Result<HartExecutionOutput, OpenCError> {
    build_execution_output_with_store_recovery_stats(
        trace,
        hart_id,
        tracer,
        float_extension,
        final_snapshot,
    )
    .map(|(output, _)| output)
}

fn build_execution_output_with_store_recovery_stats(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    float_extension: FloatExtension,
    final_snapshot: bool,
) -> Result<(HartExecutionOutput, StoreRecoveryStats), OpenCError> {
    let has_v2 = trace
        .hart_state(hart_id)
        .is_some_and(|hart| !hart.terminal_events.is_empty());
    let associated_trace = if has_v2 {
        trace.clone()
    } else {
        associate_physical_register_writes(trace, hart_id, tracer, final_snapshot)?
    };
    let mut recovery_stats = StoreRecoveryStats::default();
    let associated_memory_writes = associate_store_writes_with_stats(
        &associated_trace,
        hart_id,
        tracer,
        final_snapshot,
        Some(&mut recovery_stats),
    )?;
    let associated_hart = associated_trace
        .hart_state(hart_id)
        .cloned()
        .unwrap_or_default();
    let mut observed_pcs = associated_hart
        .register_writes
        .keys()
        .chain(associated_hart.memory_writes.keys())
        .chain(associated_hart.exceptions.keys())
        .chain(associated_hart.instruction_timings.keys())
        .copied()
        .collect::<Vec<_>>();
    observed_pcs.extend(associated_hart.terminal_events.iter().map(|event| event.pc));
    observed_pcs.extend(associated_memory_writes.keys().copied());
    let observed_pc_set = observed_pcs.iter().copied().collect::<HashSet<_>>();

    if !associated_hart.terminal_events.is_empty() {
        if tracer.has_elf_encodings() {
            for event in &associated_hart.terminal_events {
                let (expected_insn, expected_len) = tracer
                    .encoding_for_pc(&event.pc)
                    .ok_or_else(|| {
                        OpenCError::BuildElfError(format!(
                            "{CORE_NAME}: V2 terminal token {:?} references PC 0x{:x}, which is not an ELF instruction boundary",
                            event.timing.token, event.pc
                        ))
                    })?;
                let actual_insn = if event.insn_len == 2 {
                    event.insn & 0xffff
                } else {
                    event.insn
                };
                if expected_len != event.insn_len || expected_insn != actual_insn {
                    return Err(OpenCError::BuildElfError(format!(
                        "{CORE_NAME}: V2 terminal token {:?} does not match ELF at PC 0x{:x}: trace insn=0x{:08x}/len={}, ELF insn=0x{:08x}/len={expected_len}",
                        event.timing.token, event.pc, event.insn, event.insn_len, expected_insn,
                    )));
                }
            }
        }
        let dynamic_register_writes =
            associate_v2_terminal_register_writes(&associated_hart, tracer, float_extension);
        let dynamic_memory_writes = associate_v2_terminal_memory_writes(
            &associated_hart,
            tracer,
            &associated_memory_writes,
            &dynamic_register_writes,
        );
        let mut output = try_build_dynamic_hart_execution_output(
            tracer,
            hart_id,
            associated_hart
                .terminal_events
                .iter()
                .zip(dynamic_register_writes)
                .zip(dynamic_memory_writes)
                .map(|((event, register_writes), memory_writes)| {
                    let exceptions = (event.timing.terminal_kind
                        == Some(InstructionTerminalKind::PreciseTrap))
                    .then(|| {
                        vec![ExceptionCause::from_code(
                            event.cause,
                            event.cause.to_string(),
                        )]
                    })
                    .unwrap_or_default();
                    DynamicInstructionRecord {
                        pc: event.pc,
                        exceptions,
                        register_writes,
                        memory_writes,
                        timing: event.timing.clone(),
                        machine_encoding: None,
                    }
                }),
        )
        .map_err(|error| {
            OpenCError::BuildElfError(format!(
                "{CORE_NAME}: incomplete V2 architectural stream: {error}"
            ))
        })?;
        suppress_precise_exception_side_effects(&mut output);
        return Ok((output, recovery_stats));
    }

    let output = build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = associated_hart
                .register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.values())
                .map(|write| TraitRegisterValue {
                    name: write.register.clone(),
                    value: u128::from(normalize_float_register_value(
                        &write.register,
                        write.value,
                        float_extension,
                    )),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            regs.sort_by(|left, right| compare_register_names(&left.name, &right.name));
            regs
        },
        |pc| {
            let mut mems = associated_memory_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.values())
                .flat_map(|write| write.bytes.iter().copied())
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            associated_trace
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
            associated_trace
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
    Ok((output, recovery_stats))
}

fn associate_v2_terminal_register_writes(
    hart: &HartTraceState,
    tracer: &Tracer,
    float_extension: FloatExtension,
) -> Vec<Vec<TraitRegisterValue>> {
    let mut used_dispatch = vec![false; hart.dispatch_maps.len()];
    let mut used_preg_writes = vec![false; hart.physical_register_writes.len()];
    let mut used_float_dispatch = vec![false; hart.float_dispatch_maps.len()];
    let mut used_fpreg_writes = vec![false; hart.physical_float_register_writes.len()];
    let mut output = Vec::with_capacity(hart.terminal_events.len());

    for terminal in &hart.terminal_events {
        if terminal.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap) {
            output.push(Vec::new());
            continue;
        }
        let start = terminal.timing.clk_start.unwrap_or_default();
        let end = terminal.timing.clk_end.unwrap_or(start);
        let mut writes = Vec::new();
        let Some(instruction) = tracer.instruction_for_pc(&terminal.pc) else {
            output.push(writes);
            continue;
        };

        if let Some(rd) = gpr_destination_register(&instruction.disassembly)
            && rd != 0
        {
            // Primary key is the trace iid. openc910's long-latency memory
            // operators (lr / amo / sc) occasionally emit the dispatch with an
            // iid one behind the terminal record (dispatch iid == terminal iid
            // - 1) while others line up exactly. Try the exact-iid mapping
            // first, then fall back to the same-rd dispatch nearest the
            // terminal's start cycle (the authoritative allocation for this
            // dynamic instance, dispatched at backend_alloc; the tight +-2
            // window around `start` keeps the fallback from borrowing a
            // different instruction's mapping).
            let in_cycle_window = |mapping: &DispatchMap| {
                mapping.rd == rd
                    && mapping.cycle >= start.saturating_sub(2)
                    && mapping.cycle <= end.saturating_add(2)
            };
            let mapping = hart
                .dispatch_maps
                .iter()
                .enumerate()
                .filter(|(index, mapping)| {
                    !used_dispatch[*index]
                        && mapping.iid == terminal.iid
                        && in_cycle_window(mapping)
                })
                .min_by_key(|(_, mapping)| mapping.cycle.abs_diff(start))
                .or_else(|| {
                    hart.dispatch_maps
                        .iter()
                        .enumerate()
                        .filter(|(index, mapping)| {
                            !used_dispatch[*index]
                                && mapping.rd == rd
                                && mapping.cycle >= start.saturating_sub(2)
                                && mapping.cycle <= start.saturating_add(2)
                        })
                        .min_by_key(|(_, mapping)| mapping.cycle.abs_diff(start))
                });
            if let Some((mapping_index, mapping)) = mapping {
                used_dispatch[mapping_index] = true;
                let next_reuse = hart
                    .dispatch_maps
                    .iter()
                    .filter(|candidate| {
                        candidate.preg == mapping.preg && candidate.cycle > mapping.cycle
                    })
                    .map(|candidate| candidate.cycle)
                    .min();
                if let Some((write_index, write)) = hart
                    .physical_register_writes
                    .iter()
                    .enumerate()
                    .filter(|(index, write)| {
                        !used_preg_writes[*index]
                            && write.preg == mapping.preg
                            && write.cycle >= mapping.cycle
                            // The openc910 writeback bus settles well after the
                            // architectural commit for loads (D-cache return
                            // path), e.g. the probe `lbu` writebacks land ~18
                            // cycles past their terminal end. The `next_reuse`
                            // guard already prevents a late writeback from
                            // leaking onto a later reuse of the same physical
                            // register, so no upper commit-relative bound is
                            // needed (matches the float path, see
                            // v2_fmvdx_float_write_associated...).
                            && next_reuse.is_none_or(|reuse| write.cycle < reuse)
                    })
                    .min_by_key(|(_, write)| write.cycle)
                {
                    used_preg_writes[write_index] = true;
                    writes.push(TraitRegisterValue {
                        name: format!("x{rd}"),
                        value: u128::from(write.value),
                        observed_bits: None,
                    });
                }
            }
        }

        if let Some(rd) = fpr_destination_register(&instruction.disassembly)
            && let Some((mapping_index, mapping)) = hart
                .float_dispatch_maps
                .iter()
                .enumerate()
                .filter(|(index, mapping)| {
                    !used_float_dispatch[*index]
                        && mapping.iid == terminal.iid
                        && mapping.rd == rd
                        && mapping.cycle >= start.saturating_sub(2)
                        && mapping.cycle <= end.saturating_add(2)
                })
                .min_by_key(|(_, mapping)| mapping.cycle.abs_diff(start))
        {
            used_float_dispatch[mapping_index] = true;
            let next_reuse = hart
                .float_dispatch_maps
                .iter()
                .filter(|candidate| {
                    candidate.fpreg == mapping.fpreg && candidate.cycle > mapping.cycle
                })
                .map(|candidate| candidate.cycle)
                .min();
            if let Some((write_index, write)) = hart
                .physical_float_register_writes
                .iter()
                .enumerate()
                .filter(|(index, write)| {
                    !used_fpreg_writes[*index]
                        && write.fpreg == mapping.fpreg
                        && write.cycle >= mapping.cycle
                        && next_reuse.is_none_or(|reuse| write.cycle < reuse)
                })
                .min_by_key(|(_, write)| write.cycle)
            {
                used_fpreg_writes[write_index] = true;
                let name = format!("f{rd}");
                writes.push(TraitRegisterValue {
                    name: name.clone(),
                    value: u128::from(normalize_float_register_value(
                        &name,
                        write.value,
                        float_extension,
                    )),
                    observed_bits: None,
                });
            }
        }
        writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));
        output.push(writes);
    }
    output
}

fn associate_v2_terminal_memory_writes(
    hart: &HartTraceState,
    tracer: &Tracer,
    legacy_recovered: &HashMap<u64, HashMap<u64, MemoryWrite>>,
    terminal_register_writes: &[Vec<TraitRegisterValue>],
) -> Vec<Vec<TraitMemValue>> {
    let mut used_raw = vec![false; hart.store_raw_events.len()];
    let mut output = Vec::with_capacity(hart.terminal_events.len());
    // Architectural register file replayed from the V2 register association
    // (dispatch -> physical writeback) in terminal order. The openc910 V2 trace
    // carries no storecomplete / standalone-store observation for a plain
    // direct store, so its bytes are recovered here from the disassembly plus
    // the architectural values that precede each terminal.
    let mut architectural_registers = HashMap::<String, u64>::new();
    // An SC with rd=x0 discards its success status. When V2 omits the store
    // sideband there is no status register write to prove the outcome. Keep
    // only the immediately preceding LR reservation as a conservative witness
    // for this otherwise unobservable case; a later instruction resets it.
    let mut immediately_preceding_lr = None::<(u64, u8)>;

    for (terminal_index, terminal) in hart.terminal_events.iter().enumerate() {
        let mut writes = Vec::new();
        if terminal.timing.terminal_kind != Some(InstructionTerminalKind::PreciseTrap)
            && let Some(instruction) = tracer.instruction_for_pc(&terminal.pc)
            && instruction_writes_memory(&instruction.disassembly)
        {
            let current_mnemonic = instruction
                .disassembly
                .split_whitespace()
                .next()
                .unwrap_or_default();
            let current_atomic_address =
                atomic_effective_address(&architectural_registers, &instruction.disassembly);
            let x0_sc_success = current_mnemonic.starts_with("sc.")
                && instruction
                    .disassembly
                    .split_once(char::is_whitespace)
                    .and_then(|(_, operands)| operands.split(',').next())
                    .and_then(parse_x_register)
                    .is_some_and(|register| register == 0)
                && current_atomic_address
                    .zip(immediately_preceding_lr)
                    .is_some_and(|(current, previous)| current == previous);
            let start = terminal.timing.clk_start.unwrap_or_default();
            let end = terminal.timing.clk_end.unwrap_or(start);
            let raw = hart
                .store_raw_events
                .iter()
                .enumerate()
                .filter(|(index, event)| {
                    !used_raw[*index]
                        && event.iid == terminal.iid
                        && event.cycle >= start
                        && event.cycle <= end.saturating_add(2)
                })
                .min_by_key(|(_, event)| (event.cycle.abs_diff(start), event.cycle));

            writes = if let Some((index, event)) = raw {
                used_raw[index] = true;
                raw_store_event_bytes(event)
                    .into_iter()
                    .map(|(addr, value)| TraitMemValue { addr, value })
                    .collect::<Vec<_>>()
            } else {
                // Lifecycle-only legacy recovery is keyed by static PC. Attach
                // it only when its preserved commit anchor exactly matches
                // this dynamic terminal; an ambiguous same-PC write is safer
                // to omit than to copy onto the wrong token.
                legacy_recovered
                    .get(&terminal.pc)
                    .into_iter()
                    .flat_map(|per_address| per_address.values())
                    .filter(|write| write.timing.clk_start == Some(end))
                    .flat_map(|write| write.bytes.iter().copied())
                    .map(|(addr, value)| TraitMemValue { addr, value })
                    .collect::<Vec<_>>()
            };
            if writes.is_empty()
                && instruction_is_unconditional_direct_store(&instruction.disassembly)
                && let Some(bytes) = v2_direct_store_bytes_from_registers(
                    &architectural_registers,
                    &instruction.disassembly,
                )
            {
                writes = bytes
                    .into_iter()
                    .map(|(addr, value)| TraitMemValue { addr, value })
                    .collect();
            }
            // The V2 monitor does not emit a standalone store event for the
            // common dual-hart path.  A successful SC or AMO still has a
            // determined address and payload in the replayed architectural
            // register file, so recover those bytes here.  A failed SC
            // deliberately returns no bytes; its status register is the
            // architectural witness that no store occurred.
            if writes.is_empty()
                && let Some(bytes) = v2_atomic_store_bytes_from_registers(
                    &architectural_registers,
                    terminal_register_writes
                        .get(terminal_index)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                    &instruction.disassembly,
                    x0_sc_success,
                )
            {
                writes = bytes
                    .into_iter()
                    .map(|(addr, value)| TraitMemValue { addr, value })
                    .collect();
            }
            writes.sort_by_key(|write| write.addr);
            writes.dedup_by_key(|write| write.addr);
        }
        output.push(writes);

        immediately_preceding_lr = tracer
            .instruction_for_pc(&terminal.pc)
            .filter(|instruction| {
                instruction
                    .disassembly
                    .split_whitespace()
                    .next()
                    .is_some_and(|mnemonic| mnemonic.starts_with("lr."))
            })
            .and_then(|instruction| {
                atomic_effective_address(&architectural_registers, &instruction.disassembly)
            });

        // Advance the architectural register file with this terminal's own
        // register writes (regardless of whether it wrote memory) so a later
        // store observes them.
        if let Some(registers) = terminal_register_writes.get(terminal_index) {
            for write in registers {
                architectural_registers.insert(write.name.clone(), write.value as u64);
            }
        }
    }
    output
}

/// Reconstruct the byte payload of an unconditional direct store from the
/// disassembly and the architectural register file as of the store's terminal.
/// openc910 emits no storecomplete observation for a plain direct store, so the
/// bytes must be re-derived from the base-register value (effective address)
/// and the value-source register value at the commit window.
fn v2_direct_store_bytes_from_registers(
    architectural_registers: &HashMap<String, u64>,
    disassembly: &str,
) -> Option<Vec<(u64, u8)>> {
    let semantics = direct_store_semantics(disassembly)?;
    let (base_register, offset) = store_base_register_and_offset(disassembly)?;
    let base_value = architectural_registers
        .get(&format!("x{base_register}"))
        .copied()?;
    let address = if offset >= 0 {
        base_value.wrapping_add(offset as u64)
    } else {
        base_value.wrapping_sub(offset.unsigned_abs())
    };
    let value = match semantics.value_source {
        StoreValueSource::Integer(index) => {
            architectural_registers.get(&format!("x{index}")).copied()?
        }
        StoreValueSource::Float(index) => {
            architectural_registers.get(&format!("f{index}")).copied()?
        }
    };
    Some(store_value_bytes(address, value, semantics.width_bytes))
}

/// Reconstruct a successful SC or AMO write from the V2 architectural register
/// stream. OpenC910's V2 trace has no store-complete record on this path, but
/// the base/data registers and (for SC) the status destination are still
/// unambiguous at the terminal. Keep this separate from plain-store recovery
/// so a nonzero SC status can never be mistaken for a memory write.
fn v2_atomic_store_bytes_from_registers(
    architectural_registers: &HashMap<String, u64>,
    terminal_register_writes: &[TraitRegisterValue],
    disassembly: &str,
    allow_x0_sc_success: bool,
) -> Option<Vec<(u64, u8)>> {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    let is_sc = mnemonic.starts_with("sc.");
    let is_amo = mnemonic.starts_with("amo");
    if !is_sc && !is_amo {
        return None;
    }
    let operands = disassembly
        .split_once(char::is_whitespace)
        .map(|(_, operands)| operands)?
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>();
    let width_bytes = atomic_width_bytes(mnemonic)?;
    let (base_register, offset) = store_base_register_and_offset(disassembly)?;
    let base_value = architectural_registers
        .get(&format!("x{base_register}"))
        .copied()?;
    let address = if offset >= 0 {
        base_value.wrapping_add(offset as u64)
    } else {
        base_value.wrapping_sub(offset.unsigned_abs())
    };

    let data_register = operands
        .get(1)
        .and_then(|operand| parse_x_register(operand))?;
    let data = if data_register == 0 {
        0
    } else {
        architectural_registers
            .get(&format!("x{data_register}"))
            .copied()?
    };

    if is_sc {
        let status_register = operands
            .first()
            .and_then(|operand| parse_x_register(operand))?;
        let status_name = format!("x{status_register}");
        let status = terminal_register_writes
            .iter()
            .find(|write| write.name == status_name)
            .map(|write| write.value as u64);
        // x0 has no terminal write. It is accepted only when the caller has a
        // matching immediately preceding LR witness; otherwise fail closed.
        let success =
            status == Some(0) || (allow_x0_sc_success && status_register == 0 && status.is_none());
        return success.then(|| store_value_bytes(address, data, width_bytes));
    }

    // AMOSWAP does not depend on the old memory value, so rd=x0 is still
    // fully reconstructible even though it has no destination writeback.
    if mnemonic.starts_with("amoswap.") {
        return Some(store_value_bytes(address, data, width_bytes));
    }

    // Every AMO commits a memory write when it retires.  CX Trace V2 may omit
    // the store sideband, but the old memory value is the destination
    // register's architectural write and the rs2 value is in the replayed
    // register file.  Recompute the AMO result rather than treating rs2 as
    // the payload (which is only correct for AMOSWAP).
    let destination_register = operands
        .first()
        .and_then(|operand| parse_x_register(operand))?;
    let old = terminal_register_writes
        .iter()
        .find(|write| write.name == format!("x{destination_register}"))
        .map(|write| write.value as u64)?;
    let payload = amo_store_value(mnemonic, old, data, width_bytes)?;
    Some(store_value_bytes(address, payload, width_bytes))
}

fn atomic_effective_address(
    architectural_registers: &HashMap<String, u64>,
    disassembly: &str,
) -> Option<(u64, u8)> {
    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    if !mnemonic.starts_with("lr.") && !mnemonic.starts_with("sc.") {
        return None;
    }
    let width_bytes = atomic_width_bytes(mnemonic)?;
    let (base_register, offset) = memory_base_register_and_offset(disassembly)?;
    let base_value = architectural_registers
        .get(&format!("x{base_register}"))
        .copied()?;
    let address = if offset >= 0 {
        base_value.wrapping_add(offset as u64)
    } else {
        base_value.wrapping_sub(offset.unsigned_abs())
    };
    Some((address, width_bytes))
}

fn atomic_width_bytes(mnemonic: &str) -> Option<u8> {
    if mnemonic.contains(".w") {
        Some(4)
    } else if mnemonic.contains(".d") {
        Some(8)
    } else {
        None
    }
}

fn amo_store_value(mnemonic: &str, old: u64, data: u64, width_bytes: u8) -> Option<u64> {
    let mask = if width_bytes == 4 {
        u64::from(u32::MAX)
    } else if width_bytes == 8 {
        u64::MAX
    } else {
        return None;
    };
    let old = old & mask;
    let data = data & mask;
    let value = if mnemonic.starts_with("amoswap.") {
        data
    } else if mnemonic.starts_with("amoadd.") {
        old.wrapping_add(data) & mask
    } else if mnemonic.starts_with("amoand.") {
        old & data
    } else if mnemonic.starts_with("amoor.") {
        old | data
    } else if mnemonic.starts_with("amoxor.") {
        old ^ data
    } else if mnemonic.starts_with("amominu.") {
        old.min(data)
    } else if mnemonic.starts_with("amomaxu.") {
        old.max(data)
    } else if mnemonic.starts_with("amomin.") {
        signed_min(old, data, width_bytes)
    } else if mnemonic.starts_with("amomax.") {
        signed_max(old, data, width_bytes)
    } else {
        return None;
    };
    Some(value & mask)
}

fn signed_min(left: u64, right: u64, width_bytes: u8) -> u64 {
    if width_bytes == 4 {
        (i32::from_le_bytes((left as u32).to_le_bytes())
            .min(i32::from_le_bytes((right as u32).to_le_bytes())) as u32) as u64
    } else {
        (i64::from_le_bytes(left.to_le_bytes()).min(i64::from_le_bytes(right.to_le_bytes()))) as u64
    }
}

fn signed_max(left: u64, right: u64, width_bytes: u8) -> u64 {
    if width_bytes == 4 {
        (i32::from_le_bytes((left as u32).to_le_bytes())
            .max(i32::from_le_bytes((right as u32).to_le_bytes())) as u32) as u64
    } else {
        (i64::from_le_bytes(left.to_le_bytes()).max(i64::from_le_bytes(right.to_le_bytes()))) as u64
    }
}

fn collect_store_recovery_stats(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<StoreRecoveryStats, OpenCError> {
    let associated_trace =
        associate_physical_register_writes(trace, hart_id, tracer, final_snapshot)?;
    let mut recovery_stats = StoreRecoveryStats::default();
    let _ = associate_store_writes_with_stats(
        &associated_trace,
        hart_id,
        tracer,
        final_snapshot,
        Some(&mut recovery_stats),
    )?;
    Ok(recovery_stats)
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
            // Legacy OpenC sideband writes are keyed by static PC and can belong to a different
            // dynamic occurrence than the precise-trap terminal. A precise RISC-V exception has
            // no architectural destination or memory side effects, so normalize the ambiguous
            // writes away on the trapping row.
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
        let has_v2_dynamic_identity = trace
            .hart_state(hart_id)
            .is_some_and(|hart| !hart.terminal_events.is_empty());
        if !has_v2_dynamic_identity {
            // Legacy traces identify rows by static PC. A later loop iteration can extend the
            // aggregate timing of an already streamed PC, so it is unsafe to publish those rows
            // incrementally. V2 terminal tokens are dynamically unique and remain streamable.
            output.instructions.clear();
        }
    }
}

fn filter_per_hart_output_for_streaming(
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    tracers: &BTreeMap<u32, Tracer>,
    stable_before_cycle: &BTreeMap<u32, u64>,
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
                    stable_before_cycle.get(hart_id).copied(),
                ),
            )
        })
        .collect()
}

fn streaming_stable_commit_cycles_by_hart(trace: &OpenCTrace) -> BTreeMap<u32, u64> {
    let mut stable_before_cycle = BTreeMap::new();
    for (&hart_id, hart_trace) in &trace.harts {
        if let Some(end_cycle) = hart_trace
            .terminal_events
            .last()
            .and_then(|event| event.timing.clk_end)
        {
            stable_before_cycle.insert(hart_id, end_cycle);
        } else if let Some(commit) = hart_trace.commit_events.last() {
            // Preserve trace observation order within each hart: later sightings
            // replace earlier ones, regardless of PC numeric ordering.
            stable_before_cycle.insert(hart_id, commit.cycle);
        }
    }
    stable_before_cycle
}

fn filter_hart_output_for_streaming(
    hart: &HartExecutionOutput,
    tracer: &Tracer,
    stable_before_cycle: Option<u64>,
) -> HartExecutionOutput {
    let instructions = hart
        .instructions
        .iter()
        .take_while(|instruction| {
            instruction_ready_for_streaming(instruction, tracer, stable_before_cycle)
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

#[cfg_attr(not(test), allow(dead_code))]
fn associate_store_writes(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<HashMap<u64, HashMap<u64, MemoryWrite>>, OpenCError> {
    associate_store_writes_with_stats(trace, hart_id, tracer, final_snapshot, None)
}

fn associate_store_writes_with_stats(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
    stats: Option<&mut StoreRecoveryStats>,
) -> Result<HashMap<u64, HashMap<u64, MemoryWrite>>, OpenCError> {
    let hart_trace = trace.hart_state(hart_id).cloned().unwrap_or_default();
    if !hart_trace.store_raw_events.is_empty()
        || !hart_trace.store_lifecycle_events.is_empty()
        || !hart_trace.store_final_events.is_empty()
    {
        return associate_store_raw_writes(trace, hart_id, tracer, final_snapshot, stats);
    }
    if hart_trace.has_standalone_store_events {
        return Ok(hart_trace.memory_writes);
    }
    // OpenC910 commit mem tuples mix together true stores, load observations,
    // and delayed sideband from earlier stores. For the current RV64 diff
    // configuration we only need direct stores, so rebuild store writes purely
    // from architectural register/base state instead of trusting raw mem tuples.
    let mut writes = HashMap::new();
    synthesize_missing_direct_store_writes(trace, hart_id, tracer, &mut writes)?;
    Ok(writes)
}

#[derive(Debug, Clone)]
struct StoreRawCommitWindow {
    pc: u64,
    iid: u8,
    commit_cycle: u64,
    prev_same_iid_commit_cycle: Option<u64>,
    next_same_iid_commit_cycle: Option<u64>,
}

#[derive(Debug, Clone)]
struct PendingBiuFinalBurst {
    base_address: u64,
    beat_bytes: u64,
    next_beat_index: u64,
    remaining_beats: u64,
}

#[derive(Debug, Clone)]
struct ResolvedStoreFinalPayload {
    cycle: u64,
    entry_ptr: u8,
    bytes: Vec<(u64, u8)>,
}

#[derive(Debug, Clone)]
enum StoreEntryObservation {
    Lifecycle(StoreLifecycleEvent),
    FinalPayload(ResolvedStoreFinalPayload),
}

#[derive(Debug, Clone, Default)]
struct StoreRecoveryStats {
    total_windows: usize,
    direct_total: usize,
    direct_with_raw_events: usize,
    direct_with_lifecycle_payloads: usize,
    direct_with_final_payloads: usize,
    direct_from_observed_events: usize,
    direct_from_known_range: usize,
    direct_from_inferred: usize,
    direct_from_standalone: usize,
    non_direct_total: usize,
    direct_from_known_range_pcs: Vec<u64>,
    direct_from_inferred_pcs: Vec<u64>,
}

impl StoreRecoveryStats {
    fn render_notes(&self, hart_id: u32) -> Vec<String> {
        let mut notes = vec![
            format!(
                "openc910.store_recovery.hart{hart_id}.total_windows={}",
                self.total_windows
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_total={}",
                self.direct_total
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_with_raw_events={}",
                self.direct_with_raw_events
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_with_lifecycle_payloads={}",
                self.direct_with_lifecycle_payloads
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_with_final_payloads={}",
                self.direct_with_final_payloads
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_observed_events={}",
                self.direct_from_observed_events
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_known_range={}",
                self.direct_from_known_range
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_inferred={}",
                self.direct_from_inferred
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_standalone={}",
                self.direct_from_standalone
            ),
            format!(
                "openc910.store_recovery.hart{hart_id}.non_direct_total={}",
                self.non_direct_total
            ),
        ];
        if !self.direct_from_known_range_pcs.is_empty() {
            notes.push(format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_known_range_pcs={}",
                self.direct_from_known_range_pcs
                    .iter()
                    .map(|pc| format!("0x{pc:x}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        if !self.direct_from_inferred_pcs.is_empty() {
            notes.push(format!(
                "openc910.store_recovery.hart{hart_id}.direct_from_inferred_pcs={}",
                self.direct_from_inferred_pcs
                    .iter()
                    .map(|pc| format!("0x{pc:x}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        notes
    }
}

/// The `store` trace line records its architectural commit cycle in `clk_start`
/// when the store fires at/after commit and in `clk_end` for SC/AMO stores that
/// are observed at the store buffer before the instruction commits. This helper
/// matches a standalone store write to a commit by accepting either boundary as
/// the anchor and preferring whichever is closer to `commit_cycle`.
fn standalone_store_write_matches_commit(write: &MemoryWrite, commit_cycle: u64) -> bool {
    [write.timing.clk_start, write.timing.clk_end]
        .into_iter()
        .flatten()
        .any(|anchor| anchor <= commit_cycle && commit_cycle - anchor <= 256)
}

fn standalone_store_write_commit_distance(write: &MemoryWrite, commit_cycle: u64) -> u64 {
    [write.timing.clk_start, write.timing.clk_end]
        .into_iter()
        .flatten()
        .map(|anchor| commit_cycle.abs_diff(anchor))
        .min()
        .unwrap_or(u64::MAX)
}

/// Fallback bytes for a non-direct memory-write instruction (SC/AMO) whose
/// effective address cannot be reconstructed. In the V2 execution path
/// `associate_physical_register_writes` is skipped, so the architectural
/// register-write map is empty and `instruction_effective_address` has no base
/// register value to derive the store address from. The standalone `store`
/// trace event (keyed by static PC, carrying its own masked address/data) is
/// authoritative for these writes, so use it instead of dropping the window.
fn standalone_store_bytes_for_pc(
    hart_trace: &HartTraceState,
    pc: u64,
    commit_cycle: u64,
) -> Option<Vec<(u64, u8)>> {
    let writes = hart_trace.memory_writes.get(&pc)?;
    writes
        .values()
        .filter(|write| standalone_store_write_matches_commit(write, commit_cycle))
        .min_by_key(|write| standalone_store_write_commit_distance(write, commit_cycle))
        .map(|write| write.bytes.clone())
}

fn associate_store_raw_writes(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
    mut stats: Option<&mut StoreRecoveryStats>,
) -> Result<HashMap<u64, HashMap<u64, MemoryWrite>>, OpenCError> {
    let hart_trace = trace.hart_state(hart_id).cloned().unwrap_or_default();
    let windows = build_store_raw_commit_windows(&hart_trace, tracer);
    let (completion_cycles, matched_final_payloads) =
        resolve_store_raw_entry_observations(&windows, &hart_trace);
    let mut matched_events = vec![Vec::<StoreRawEvent>::new(); windows.len()];
    let mut matched_lifecycle_payload_events =
        vec![Vec::<StoreLifecycleEvent>::new(); windows.len()];
    let mut raw_events = hart_trace.store_raw_events.clone();
    raw_events.sort_by_key(|event| event.cycle);

    for event in raw_events {
        if let Some(index) = match_store_raw_event_window(&windows, &event) {
            matched_events[index].push(event);
        }
    }
    for event in hart_trace.store_lifecycle_events.iter().cloned() {
        let Some(iid) = event.iid else {
            continue;
        };
        if event.address.is_none() || event.bytes_vld.is_none() || event.data.is_none() {
            continue;
        }
        if let Some(index) = match_store_source_window_for_iid_cycle(&windows, iid, event.cycle) {
            matched_lifecycle_payload_events[index].push(event);
        }
    }

    let mut writes = HashMap::new();
    for (index, window) in windows.iter().enumerate() {
        let Some(instruction) = tracer.instruction_for_pc(&window.pc) else {
            continue;
        };
        if hart_trace.exceptions.contains_key(&window.pc) {
            continue;
        }

        let timing = hart_trace
            .instruction_timings
            .get(&window.pc)
            .cloned()
            .unwrap_or_else(|| {
                InstructionTiming::new(
                    Some(window.commit_cycle),
                    Some(window.commit_cycle),
                    Some(1),
                )
            });
        let observed_events = &matched_events[index];
        let lifecycle_payload_events = &matched_lifecycle_payload_events[index];
        let final_payloads = &matched_final_payloads[index];
        let last_observed_cycle = observed_events
            .iter()
            .map(|event| event.cycle)
            .chain(lifecycle_payload_events.iter().map(|event| event.cycle))
            .chain(final_payloads.iter().map(|payload| payload.cycle))
            .max()
            .unwrap_or(window.commit_cycle)
            .max(window.commit_cycle);
        let later_commit_count = hart_trace
            .commit_events
            .iter()
            .filter(|commit| commit.cycle > last_observed_cycle)
            .count();
        let completion_cycle = completion_cycles[index];
        let completion_ready = completion_cycle.is_some_and(|cycle| cycle >= last_observed_cycle);
        let has_any_observation = !observed_events.is_empty()
            || !lifecycle_payload_events.is_empty()
            || !final_payloads.is_empty();
        if !final_snapshot
            && (!has_any_observation || (!completion_ready && later_commit_count < 2))
        {
            continue;
        }

        if let Some(stats) = stats.as_deref_mut() {
            stats.total_windows += 1;
        }

        let bytes = if instruction_is_unconditional_direct_store(&instruction.disassembly) {
            if let Some(stats) = stats.as_deref_mut() {
                stats.direct_total += 1;
                if !observed_events.is_empty() {
                    stats.direct_with_raw_events += 1;
                }
                if !lifecycle_payload_events.is_empty() {
                    stats.direct_with_lifecycle_payloads += 1;
                }
                if !final_payloads.is_empty() {
                    stats.direct_with_final_payloads += 1;
                }
            }
            if let Some(bytes) = decode_complete_direct_store_bytes_from_observed_events(
                observed_events,
                lifecycle_payload_events,
                &instruction.disassembly,
            ) {
                if let Some(stats) = stats.as_deref_mut() {
                    stats.direct_from_observed_events += 1;
                }
                bytes
            } else {
                // Address-based reconstruction needs the base-register value,
                // which the V2 path does not carry, so it can fail for a plain
                // store just as for SC/AMO. When neither the observed events
                // nor the effective address cover the store, fall back to the
                // standalone `store` event, which carries the authoritative
                // masked address/data (same fallback as the non-direct SC/AMO
                // branch). It is consulted only after every other recovery
                // failed, so a store already written from observed events never
                // also consumes the standalone bytes -- at most one memory
                // write per instruction.
                let address = instruction_effective_address(
                    trace,
                    hart_id,
                    tracer,
                    window.pc,
                    &instruction.disassembly,
                    &timing,
                );
                if let Some(address) = address {
                    if let Some(bytes) = decode_complete_direct_store_bytes_from_known_range(
                        observed_events,
                        lifecycle_payload_events,
                        final_payloads,
                        &instruction.disassembly,
                        address,
                    ) {
                        if let Some(stats) = stats.as_deref_mut() {
                            stats.direct_from_known_range += 1;
                            stats.direct_from_known_range_pcs.push(window.pc);
                        }
                        bytes
                    } else if let Some(bytes) = inferred_direct_store_bytes(
                        trace,
                        hart_id,
                        tracer,
                        window.pc,
                        &instruction.disassembly,
                        &timing,
                        address,
                    )? {
                        if let Some(stats) = stats.as_deref_mut() {
                            stats.direct_from_inferred += 1;
                            stats.direct_from_inferred_pcs.push(window.pc);
                        }
                        bytes
                    } else if let Some(bytes) =
                        standalone_store_bytes_for_pc(&hart_trace, window.pc, window.commit_cycle)
                    {
                        if let Some(stats) = stats.as_deref_mut() {
                            stats.direct_from_standalone += 1;
                        }
                        bytes
                    } else {
                        continue;
                    }
                } else if let Some(bytes) =
                    standalone_store_bytes_for_pc(&hart_trace, window.pc, window.commit_cycle)
                {
                    // V2 path: no architectural base-register value, so the
                    // effective address cannot be reconstructed; the standalone
                    // `store` event is authoritative.
                    if let Some(stats) = stats.as_deref_mut() {
                        stats.direct_from_standalone += 1;
                    }
                    bytes
                } else {
                    continue;
                }
            }
        } else if let Some(bytes) =
            standalone_store_bytes_for_pc(&hart_trace, window.pc, window.commit_cycle)
        {
            // SC/AMO stores carry their authoritative masked address/data in
            // the standalone `store` event. In the V2 path the architectural
            // base-register value is unavailable, so the effective-address
            // reconstruction below would fail; attach the store event's own
            // bytes directly instead.
            if let Some(stats) = stats.as_deref_mut() {
                stats.non_direct_total += 1;
            }
            bytes
        } else if let Some(address) = instruction_effective_address(
            trace,
            hart_id,
            tracer,
            window.pc,
            &instruction.disassembly,
            &timing,
        ) {
            if let Some(bytes) = decode_complete_observed_write_bytes_from_known_range(
                observed_events,
                lifecycle_payload_events,
                final_payloads,
                &instruction.disassembly,
                address,
            ) {
                bytes
            } else if let Some(event) = observed_events.last() {
                if let Some(stats) = stats.as_deref_mut() {
                    stats.non_direct_total += 1;
                }
                raw_store_event_bytes(event)
            } else {
                continue;
            }
        } else if let Some(event) = observed_events.last() {
            if let Some(stats) = stats.as_deref_mut() {
                stats.non_direct_total += 1;
            }
            raw_store_event_bytes(event)
        } else {
            continue;
        };

        let Some(address) = memory_write_base_address(&bytes) else {
            continue;
        };
        let (value, mask) = reconstruct_masked_u64(address, &bytes)?;
        let write_end_cycle = completion_cycle
            .unwrap_or(last_observed_cycle)
            .max(last_observed_cycle)
            .max(window.commit_cycle);
        let write_timing =
            InstructionTiming::new(Some(window.commit_cycle), Some(write_end_cycle), None);
        upsert_memory_write(
            &mut writes,
            window.pc,
            MemoryWrite {
                hart: hart_id,
                pc: window.pc,
                address,
                value,
                mask,
                bytes,
                timing: write_timing,
            },
        )?;
    }

    Ok(writes)
}

fn build_store_raw_commit_windows(
    hart_trace: &HartTraceState,
    tracer: &Tracer,
) -> Vec<StoreRawCommitWindow> {
    let mut prev_commit_cycle_by_iid = HashMap::<u8, u64>::new();
    let mut windows = Vec::new();

    for commit in &hart_trace.commit_events {
        let Some(iid) = commit.iid else {
            continue;
        };
        let Some(instruction) = tracer.instruction_for_pc(&commit.pc) else {
            continue;
        };
        if !instruction_writes_memory(&instruction.disassembly) {
            continue;
        }
        if hart_trace.exceptions.contains_key(&commit.pc) {
            continue;
        }
        let prev_same_iid_commit_cycle = prev_commit_cycle_by_iid.get(&iid).copied();
        windows.push(StoreRawCommitWindow {
            pc: commit.pc,
            iid,
            commit_cycle: commit.cycle,
            prev_same_iid_commit_cycle,
            next_same_iid_commit_cycle: None,
        });
        prev_commit_cycle_by_iid.insert(iid, commit.cycle);
    }

    let mut next_commit_cycle_by_iid = HashMap::<u8, u64>::new();
    for window in windows.iter_mut().rev() {
        window.next_same_iid_commit_cycle = next_commit_cycle_by_iid.get(&window.iid).copied();
        next_commit_cycle_by_iid.insert(window.iid, window.commit_cycle);
    }

    windows
}

fn match_store_raw_event_window(
    windows: &[StoreRawCommitWindow],
    event: &StoreRawEvent,
) -> Option<usize> {
    match_store_raw_window_for_iid_cycle(windows, event.iid, event.cycle)
}

fn match_store_raw_window_for_iid_cycle(
    windows: &[StoreRawCommitWindow],
    iid: u8,
    cycle: u64,
) -> Option<usize> {
    windows
        .iter()
        .enumerate()
        .rfind(|(_, window)| {
            window.iid == iid
                && window.commit_cycle <= cycle
                && window
                    .next_same_iid_commit_cycle
                    .is_none_or(|next_cycle| cycle < next_cycle)
        })
        .map(|(index, _)| index)
}

fn match_store_link_window_for_iid_cycle(
    windows: &[StoreRawCommitWindow],
    iid: u8,
    cycle: u64,
) -> Option<usize> {
    windows
        .iter()
        .enumerate()
        .find(|(_, window)| {
            window.iid == iid
                && cycle <= window.commit_cycle
                && window
                    .prev_same_iid_commit_cycle
                    .is_none_or(|prev_cycle| prev_cycle < cycle)
        })
        .map(|(index, _)| index)
}

fn match_store_source_window_for_iid_cycle(
    windows: &[StoreRawCommitWindow],
    iid: u8,
    cycle: u64,
) -> Option<usize> {
    let raw_index = match_store_raw_window_for_iid_cycle(windows, iid, cycle);
    let link_index = match_store_link_window_for_iid_cycle(windows, iid, cycle);

    match (raw_index, link_index) {
        (Some(raw_index), Some(link_index)) => {
            let raw_distance = cycle.saturating_sub(windows[raw_index].commit_cycle);
            let link_distance = windows[link_index].commit_cycle.saturating_sub(cycle);
            if raw_distance <= link_distance {
                Some(raw_index)
            } else {
                Some(link_index)
            }
        }
        (Some(raw_index), None) => Some(raw_index),
        (None, Some(link_index)) => Some(link_index),
        (None, None) => None,
    }
}

fn store_lifecycle_rank(kind: StoreLifecycleKind) -> u8 {
    match kind {
        StoreLifecycleKind::Create => 0,
        StoreLifecycleKind::Merge => 0,
        StoreLifecycleKind::Complete => 1,
    }
}

fn store_final_rank(kind: StoreFinalKind) -> u8 {
    match kind {
        StoreFinalKind::Dcache => 0,
        StoreFinalKind::BiuAw => 1,
        StoreFinalKind::BiuW => 2,
    }
}

fn store_entry_observation_rank(event: &StoreEntryObservation) -> u8 {
    match event {
        StoreEntryObservation::Lifecycle(event) => store_lifecycle_rank(event.kind),
        StoreEntryObservation::FinalPayload(_) => 1,
    }
}

fn close_active_entry_sources(
    entry_ptr: u8,
    cycle: u64,
    active_entry_sources: &mut HashMap<u8, Vec<usize>>,
    pending_entry_count: &mut [usize],
    completion_cycles: &mut [Option<u64>],
) {
    let Some(indices) = active_entry_sources.remove(&entry_ptr) else {
        return;
    };
    for index in indices {
        if pending_entry_count[index] > 0 {
            pending_entry_count[index] -= 1;
        }
        if pending_entry_count[index] == 0 {
            completion_cycles[index] = Some(cycle);
        }
    }
}

fn resolve_store_raw_entry_observations(
    windows: &[StoreRawCommitWindow],
    hart_trace: &HartTraceState,
) -> (Vec<Option<u64>>, Vec<Vec<ResolvedStoreFinalPayload>>) {
    let mut completion_cycles = vec![None; windows.len()];
    let mut matched_final_payloads = vec![Vec::<ResolvedStoreFinalPayload>::new(); windows.len()];
    let mut pending_entry_count = vec![0usize; windows.len()];
    let mut active_entry_sources = HashMap::<u8, Vec<usize>>::new();
    let mut entry_seen_final_payload = HashMap::<u8, bool>::new();
    let mut events = hart_trace
        .store_lifecycle_events
        .iter()
        .cloned()
        .map(StoreEntryObservation::Lifecycle)
        .chain(
            resolve_store_final_payloads(hart_trace)
                .into_iter()
                .map(StoreEntryObservation::FinalPayload),
        )
        .collect::<Vec<_>>();
    events.sort_by_key(|event| {
        let cycle = match event {
            StoreEntryObservation::Lifecycle(event) => event.cycle,
            StoreEntryObservation::FinalPayload(event) => event.cycle,
        };
        (cycle, store_entry_observation_rank(event))
    });

    for event in events {
        match event {
            StoreEntryObservation::Lifecycle(event) => match event.kind {
                StoreLifecycleKind::Create => {
                    let Some(iid) = event.iid else {
                        continue;
                    };
                    let Some(index) =
                        match_store_source_window_for_iid_cycle(windows, iid, event.cycle)
                    else {
                        continue;
                    };
                    close_active_entry_sources(
                        event.entry_ptr,
                        event.cycle,
                        &mut active_entry_sources,
                        &mut pending_entry_count,
                        &mut completion_cycles,
                    );
                    entry_seen_final_payload.remove(&event.entry_ptr);
                    let entry_sources = active_entry_sources.entry(event.entry_ptr).or_default();
                    if !entry_sources.contains(&index) {
                        entry_sources.push(index);
                        pending_entry_count[index] += 1;
                    }
                }
                StoreLifecycleKind::Merge => {
                    let Some(iid) = event.iid else {
                        continue;
                    };
                    let Some(index) =
                        match_store_source_window_for_iid_cycle(windows, iid, event.cycle)
                    else {
                        continue;
                    };
                    if entry_seen_final_payload
                        .get(&event.entry_ptr)
                        .copied()
                        .unwrap_or(false)
                    {
                        // A later create/merge on the same entry after final payload
                        // observation marks a new WMB entry generation. Without
                        // cutting the old lineage here, earlier source stores absorb
                        // unrelated later final payloads and fall back to pure
                        // semantic reconstruction.
                        close_active_entry_sources(
                            event.entry_ptr,
                            event.cycle,
                            &mut active_entry_sources,
                            &mut pending_entry_count,
                            &mut completion_cycles,
                        );
                        entry_seen_final_payload.remove(&event.entry_ptr);
                    }
                    let entry_sources = active_entry_sources.entry(event.entry_ptr).or_default();
                    if !entry_sources.contains(&index) {
                        entry_sources.push(index);
                        pending_entry_count[index] += 1;
                    }
                }
                StoreLifecycleKind::Complete => {
                    close_active_entry_sources(
                        event.entry_ptr,
                        event.cycle,
                        &mut active_entry_sources,
                        &mut pending_entry_count,
                        &mut completion_cycles,
                    );
                    entry_seen_final_payload.remove(&event.entry_ptr);
                }
            },
            StoreEntryObservation::FinalPayload(payload) => {
                let Some(indices) = active_entry_sources.get(&payload.entry_ptr) else {
                    continue;
                };
                for index in indices {
                    matched_final_payloads[*index].push(payload.clone());
                }
                entry_seen_final_payload.insert(payload.entry_ptr, true);
            }
        }
    }

    (completion_cycles, matched_final_payloads)
}

fn raw_store_event_bytes(event: &StoreRawEvent) -> Vec<(u64, u8)> {
    let mut bytes = BTreeMap::new();
    let first_valid_bit = event.bytes_vld.trailing_zeros() as u8;
    for bit in 0..16 {
        if ((event.bytes_vld >> bit) & 1) == 0 {
            continue;
        }
        let lane_offset = u64::from((bit as u8).saturating_sub(first_valid_bit));
        let address = event.address.wrapping_add(lane_offset);
        let lane = u64::from((bit & 7) as u8);
        let value = ((event.data >> (lane * 8)) & 0xff) as u8;
        bytes.entry(address).or_insert(value);
    }
    bytes.into_iter().collect()
}

fn masked_u128_event_bytes(address: u64, bytes_vld: u16, data: u128) -> Vec<(u64, u8)> {
    let mut bytes = BTreeMap::new();
    let line_base = address & !0xf;
    for bit in 0..16 {
        if ((bytes_vld >> bit) & 1) == 0 {
            continue;
        }
        let address = line_base + u64::from(bit as u8);
        let value = ((data >> (u32::from(bit as u8) * 8)) & 0xff) as u8;
        bytes.entry(address).or_insert(value);
    }
    bytes.into_iter().collect()
}

fn lifecycle_payload_event_bytes(event: &StoreLifecycleEvent) -> Option<Vec<(u64, u8)>> {
    Some(masked_u128_event_bytes(
        event.address?,
        event.bytes_vld?,
        event.data?,
    ))
}

fn resolve_store_final_payloads(hart_trace: &HartTraceState) -> Vec<ResolvedStoreFinalPayload> {
    let mut final_events = hart_trace.store_final_events.clone();
    final_events.sort_by_key(|event| (event.cycle, store_final_rank(event.kind)));
    let mut pending_biu_aw = HashMap::<u8, VecDeque<PendingBiuFinalBurst>>::new();
    let mut resolved = Vec::new();

    for event in final_events {
        match event.kind {
            StoreFinalKind::Dcache => {
                let (Some(address), Some(bytes_vld), Some(data)) =
                    (event.address, event.bytes_vld, event.data)
                else {
                    continue;
                };
                resolved.push(ResolvedStoreFinalPayload {
                    cycle: event.cycle,
                    entry_ptr: event.entry_ptr,
                    bytes: masked_u128_event_bytes(address, bytes_vld, data),
                });
            }
            StoreFinalKind::BiuAw => {
                let (Some(address), Some(burst_len), Some(burst_size)) =
                    (event.address, event.burst_len, event.burst_size)
                else {
                    continue;
                };
                let Some(beat_bytes) = 1_u64.checked_shl(u32::from(burst_size)) else {
                    continue;
                };
                pending_biu_aw
                    .entry(event.entry_ptr)
                    .or_default()
                    .push_back(PendingBiuFinalBurst {
                        base_address: address,
                        beat_bytes,
                        next_beat_index: 0,
                        remaining_beats: u64::from(burst_len) + 1,
                    });
            }
            StoreFinalKind::BiuW => {
                let (Some(bytes_vld), Some(data)) = (event.bytes_vld, event.data) else {
                    continue;
                };
                let mut remove_entry = false;
                if let Some(queue) = pending_biu_aw.get_mut(&event.entry_ptr) {
                    if let Some(pending) = queue.front_mut() {
                        let beat_address = pending.base_address.saturating_add(
                            pending.next_beat_index.saturating_mul(pending.beat_bytes),
                        );
                        resolved.push(ResolvedStoreFinalPayload {
                            cycle: event.cycle,
                            entry_ptr: event.entry_ptr,
                            bytes: masked_u128_event_bytes(beat_address, bytes_vld, data),
                        });
                        if pending.remaining_beats > 0 {
                            pending.remaining_beats -= 1;
                        }
                        pending.next_beat_index += 1;
                        if event.last_beat.unwrap_or(false) || pending.remaining_beats == 0 {
                            queue.pop_front();
                        }
                    }
                    remove_entry = queue.is_empty();
                }
                if remove_entry {
                    pending_biu_aw.remove(&event.entry_ptr);
                }
            }
        }
    }

    resolved
}

fn merge_direct_store_observed_bytes(
    events: &[StoreRawEvent],
    lifecycle_events: &[StoreLifecycleEvent],
    address_range: Option<(u64, u64)>,
) -> Option<BTreeMap<u64, u8>> {
    let mut merged = BTreeMap::new();
    for event in lifecycle_events {
        if address_range.is_none() && matches!(event.kind, StoreLifecycleKind::Complete) {
            continue;
        }
        for (address, value) in lifecycle_payload_event_bytes(event)? {
            if address_range.is_some_and(|(start, end)| address < start || address >= end) {
                continue;
            }
            if let Some(existing) = merged.insert(address, value)
                && existing != value
            {
                return None;
            }
        }
    }
    for event in events {
        for (address, value) in raw_store_event_bytes(event) {
            if address_range.is_some_and(|(start, end)| address < start || address >= end) {
                continue;
            }
            if let Some(existing) = merged.insert(address, value)
                && existing != value
            {
                return None;
            }
        }
    }
    Some(merged)
}

fn merge_final_payload_bytes_for_range(
    payloads: &[ResolvedStoreFinalPayload],
    start_address: u64,
    end_address: u64,
) -> Option<BTreeMap<u64, u8>> {
    let mut merged = BTreeMap::new();
    for payload in payloads {
        for (address, value) in &payload.bytes {
            if *address < start_address || *address >= end_address {
                continue;
            }
            if let Some(existing) = merged.insert(*address, *value)
                && existing != *value
            {
                return None;
            }
        }
    }
    Some(merged)
}

fn decode_complete_direct_store_bytes_from_observed_events(
    events: &[StoreRawEvent],
    lifecycle_events: &[StoreLifecycleEvent],
    disassembly: &str,
) -> Option<Vec<(u64, u8)>> {
    let expected_width = direct_store_semantics(disassembly)?.width_bytes;
    let merged = merge_direct_store_observed_bytes(events, lifecycle_events, None)?;
    if merged.len() != usize::from(expected_width) {
        return None;
    }
    let bytes = merged
        .iter()
        .map(|(address, value)| (*address, *value))
        .collect::<Vec<_>>();
    let base_address = memory_write_base_address(&bytes)?;
    let expected_addresses = (0..u64::from(expected_width))
        .map(|offset| base_address.wrapping_add(offset))
        .collect::<BTreeSet<_>>();
    if merged.keys().copied().collect::<BTreeSet<_>>() != expected_addresses {
        return None;
    }
    Some(merged.into_iter().collect())
}

fn decode_complete_direct_store_bytes_from_known_range(
    events: &[StoreRawEvent],
    lifecycle_events: &[StoreLifecycleEvent],
    final_payloads: &[ResolvedStoreFinalPayload],
    disassembly: &str,
    base_address: u64,
) -> Option<Vec<(u64, u8)>> {
    let expected_width = direct_store_semantics(disassembly)?.width_bytes;
    let end_address = base_address.checked_add(u64::from(expected_width))?;
    let mut merged = merge_direct_store_observed_bytes(
        events,
        lifecycle_events,
        Some((base_address, end_address)),
    )?;
    if merged.len() == usize::from(expected_width)
        && merged
            .keys()
            .copied()
            .eq((0..u64::from(expected_width)).map(|offset| base_address + offset))
    {
        return Some(merged.into_iter().collect());
    }

    for (address, value) in
        merge_final_payload_bytes_for_range(final_payloads, base_address, end_address)?
    {
        // Entry-level final payloads can legally carry unrelated bytes from the
        // rest of the merged WMB line. Once source-level raw/lifecycle events
        // have already observed a byte in-range, keep that byte authoritative
        // and use final payloads only to fill the remaining holes.
        merged.entry(address).or_insert(value);
    }
    if merged.len() != usize::from(expected_width) {
        return None;
    }
    if !merged
        .keys()
        .copied()
        .eq((0..u64::from(expected_width)).map(|offset| base_address + offset))
    {
        return None;
    }
    Some(merged.into_iter().collect())
}

fn observed_memory_write_width_bytes(disassembly: &str) -> Option<u8> {
    if let Some(semantics) = direct_store_semantics(disassembly) {
        return Some(semantics.width_bytes);
    }

    let mnemonic = disassembly.split_whitespace().next().unwrap_or_default();
    if mnemonic.starts_with("amo") || mnemonic.starts_with("sc.") {
        if mnemonic.contains(".w") {
            return Some(4);
        }
        if mnemonic.contains(".d") {
            return Some(8);
        }
    }
    None
}

fn decode_complete_observed_write_bytes_from_known_range(
    events: &[StoreRawEvent],
    lifecycle_events: &[StoreLifecycleEvent],
    final_payloads: &[ResolvedStoreFinalPayload],
    disassembly: &str,
    base_address: u64,
) -> Option<Vec<(u64, u8)>> {
    let expected_width = observed_memory_write_width_bytes(disassembly)?;
    let end_address = base_address.checked_add(u64::from(expected_width))?;
    let mut merged = merge_direct_store_observed_bytes(
        events,
        lifecycle_events,
        Some((base_address, end_address)),
    )?;

    for (address, value) in
        merge_final_payload_bytes_for_range(final_payloads, base_address, end_address)?
    {
        merged.entry(address).or_insert(value);
    }

    if merged.len() != usize::from(expected_width) {
        return None;
    }
    if !merged
        .keys()
        .copied()
        .eq((0..u64::from(expected_width)).map(|offset| base_address + offset))
    {
        return None;
    }
    Some(merged.into_iter().collect())
}

fn memory_write_conflicts(existing: &MemoryWrite, incoming: &MemoryWrite) -> bool {
    let existing_bytes = existing.bytes.iter().copied().collect::<BTreeMap<_, _>>();
    incoming.bytes.iter().any(|(address, value)| {
        existing_bytes
            .get(address)
            .is_some_and(|existing_value| existing_value != value)
    })
}

fn timing_start_anchor(timing: &InstructionTiming) -> Option<u64> {
    timing.clk_start.or(timing.clk_end)
}

fn upsert_memory_write(
    writes: &mut HashMap<u64, HashMap<u64, MemoryWrite>>,
    pc: u64,
    write: MemoryWrite,
) -> Result<(), OpenCError> {
    let per_pc = writes.entry(pc).or_default();
    if let Some(existing) = per_pc.get_mut(&write.address) {
        if memory_write_conflicts(existing, &write) {
            // Dual-hart atomic / synchronization paths can retire the same
            // static PC multiple times. The current output model is keyed by
            // static PC, so conflicting bytes are best interpreted as a later
            // dynamic occurrence replacing an earlier one rather than a fatal
            // parser inconsistency.
            if timing_start_anchor(&write.timing).unwrap_or(0)
                >= timing_start_anchor(&existing.timing).unwrap_or(0)
            {
                *existing = MemoryWrite { pc, ..write };
            }
            return Ok(());
        }
        let mut merged = existing.bytes.iter().copied().collect::<BTreeMap<_, _>>();
        for (address, value) in &write.bytes {
            merged.entry(*address).or_insert(*value);
        }
        let merged_bytes = merged.into_iter().collect::<Vec<_>>();
        let (value, mask) = reconstruct_masked_u64(write.address, &merged_bytes)?;
        merge_instruction_timing(&mut existing.timing, &write.timing);
        existing.pc = pc;
        existing.value = value;
        existing.mask = mask;
        existing.bytes = merged_bytes;
        return Ok(());
    }

    per_pc.insert(write.address, MemoryWrite { pc, ..write });
    Ok(())
}

fn synthesize_missing_direct_store_writes(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    writes: &mut HashMap<u64, HashMap<u64, MemoryWrite>>,
) -> Result<(), OpenCError> {
    let hart_trace = trace.hart_state(hart_id).cloned().unwrap_or_default();

    for instruction in tracer.instructions() {
        if !instruction_is_unconditional_direct_store(&instruction.disassembly) {
            continue;
        }
        if hart_trace.exceptions.contains_key(&instruction.pc) {
            continue;
        }
        let Some(timing) = hart_trace.instruction_timings.get(&instruction.pc).cloned() else {
            continue;
        };
        let Some(address) = instruction_effective_address(
            trace,
            hart_id,
            tracer,
            instruction.pc,
            &instruction.disassembly,
            &timing,
        ) else {
            continue;
        };
        let Some(bytes) = inferred_direct_store_bytes(
            trace,
            hart_id,
            tracer,
            instruction.pc,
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

        let expected = bytes.iter().copied().collect::<BTreeMap<_, _>>();
        let existing = writes
            .get(&instruction.pc)
            .into_iter()
            .flat_map(|per_pc| per_pc.values())
            .flat_map(|write| write.bytes.iter().copied())
            .collect::<BTreeMap<_, _>>();
        if existing
            .iter()
            .any(|(byte_addr, byte_value)| expected.get(byte_addr) != Some(byte_value))
        {
            continue;
        }
        if existing.len() == expected.len()
            && expected
                .iter()
                .all(|(byte_addr, byte_value)| existing.get(byte_addr) == Some(byte_value))
        {
            continue;
        }

        let (value, mask) = reconstruct_masked_u64(address, &bytes)?;
        upsert_memory_write(
            writes,
            instruction.pc,
            MemoryWrite {
                hart: hart_id,
                pc: instruction.pc,
                address,
                value,
                mask,
                bytes,
                timing,
            },
        )?;
    }

    Ok(())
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
            | "fsh"
            | "sw"
            | "sd"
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
            | "fsh"
            | "sw"
            | "sd"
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

fn inferred_direct_store_bytes(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    current_pc: u64,
    disassembly: &str,
    timing: &InstructionTiming,
    address: u64,
) -> Result<Option<Vec<(u64, u8)>>, OpenCError> {
    let Some(semantics) = direct_store_semantics(disassembly) else {
        return Ok(None);
    };
    let Some(reference_cycle) = timing.clk_start.or(timing.clk_end) else {
        return Ok(None);
    };
    let Some(value) = (match semantics.value_source {
        StoreValueSource::Integer(index) => latest_integer_register_value_before_instruction(
            trace,
            hart_id,
            tracer,
            current_pc,
            index,
            reference_cycle,
        )?,
        StoreValueSource::Float(index) => latest_float_register_value_before_instruction(
            trace,
            hart_id,
            tracer,
            current_pc,
            index,
            reference_cycle,
        )?,
    }) else {
        return Ok(None);
    };
    Ok(Some(store_value_bytes(
        address,
        value,
        semantics.width_bytes,
    )))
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
        .map(|offset| {
            (
                address.wrapping_add(offset),
                ((value >> (offset * 8)) & 0xff) as u8,
            )
        })
        .collect()
}

fn instruction_effective_address(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    current_pc: u64,
    disassembly: &str,
    timing: &InstructionTiming,
) -> Option<u64> {
    let (base_register, offset) = store_base_register_and_offset(disassembly)?;
    let reference_cycle = timing.clk_start.or(timing.clk_end)?;
    let base_value = latest_integer_register_value_before_instruction(
        trace,
        hart_id,
        tracer,
        current_pc,
        base_register,
        reference_cycle,
    )
    .ok()??;
    Some(if offset >= 0 {
        base_value.wrapping_add(offset as u64)
    } else {
        base_value.wrapping_sub(offset.unsigned_abs())
    })
}

fn latest_integer_register_value_before_instruction(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    current_pc: u64,
    register_index: u8,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    latest_register_value_before_instruction(
        trace,
        hart_id,
        tracer,
        current_pc,
        &format!("x{register_index}"),
        cycle,
    )
}

fn latest_float_register_value_before_instruction(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    current_pc: u64,
    register_index: u8,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    latest_register_value_before_instruction(
        trace,
        hart_id,
        tracer,
        current_pc,
        &format!("f{register_index}"),
        cycle,
    )
}

fn latest_register_value_before_instruction(
    trace: &OpenCTrace,
    hart_id: u32,
    tracer: &Tracer,
    current_pc: u64,
    register_name: &str,
    cycle: u64,
) -> Result<Option<u64>, OpenCError> {
    let current_position = tracer_instruction_position(tracer, current_pc);
    Ok(trace
        .hart_state(hart_id)
        .into_iter()
        .flat_map(|hart_trace| hart_trace.register_writes.iter())
        .filter_map(|(&pc, writes)| {
            let write = writes.get(register_name)?;
            let write_cycle = write.timing.clk_end.or(write.timing.clk_start)?;
            if write_cycle > cycle {
                return None;
            }
            let write_position = tracer_instruction_position(tracer, pc);
            if let (Some(write_pos), Some(current_pos)) = (write_position, current_position) {
                if write_pos >= current_pos {
                    return None;
                }
            } else if pc >= current_pc {
                return None;
            }
            Some((
                write_position.is_some(),
                write_position.unwrap_or(0),
                write_cycle,
                pc,
                write.value,
            ))
        })
        .max_by_key(|(has_position, position, write_cycle, pc, _)| {
            (*has_position, *position, *write_cycle, *pc)
        })
        .map(|(_, _, _, _, value)| value))
}

fn tracer_instruction_position(tracer: &Tracer, pc: u64) -> Option<usize> {
    tracer
        .instructions()
        .iter()
        .position(|instruction| instruction.pc == pc)
}

fn store_base_register_and_offset(disassembly: &str) -> Option<(u8, i64)> {
    if !instruction_writes_memory(disassembly) {
        return None;
    }
    memory_base_register_and_offset(disassembly)
}

fn memory_base_register_and_offset(disassembly: &str) -> Option<(u8, i64)> {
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

fn memory_write_base_address(bytes: &[(u64, u8)]) -> Option<u64> {
    bytes.iter().map(|(address, _)| *address).find(|candidate| {
        bytes
            .iter()
            .all(|(address, _)| address.wrapping_sub(*candidate) < 8)
    })
}

fn reconstruct_masked_u64(address: u64, bytes: &[(u64, u8)]) -> Result<(u64, u64), OpenCError> {
    let mut value = 0u64;
    let mut mask = 0u64;
    for (byte_addr, byte) in bytes {
        let lane = byte_addr.wrapping_sub(address);
        if lane >= 8 {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: reconstructed memory byte lane {lane} exceeds 64-bit trace data at 0x{address:x}"
            )));
        }
        value |= (*byte as u64) << (lane * 8);
        mask |= 1u64 << lane;
    }
    Ok((value, mask))
}

fn gpr_destination_register(disassembly: &str) -> Option<u8> {
    let opcode = opcode(disassembly)?;
    if !gpr_writing_opcode(opcode) {
        return None;
    }
    // C.JAL and C.JALR have an implicit x1 destination.  C.JALR spells out
    // its *source* register (which may be any nonzero GPR), so using the first
    // rendered operand as the destination silently attributes the link write
    // to the source register and breaks the exact derived-PC effect contract.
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
            | "frflags"
            | "frrm"
            | "frcsr"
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

fn masked_bytes(address: u64, data: u64, mask: u64) -> Result<Vec<(u64, u8)>, OpenCError> {
    let mut out = Vec::new();
    let mut remaining = mask;
    while remaining != 0 {
        let bit = remaining.trailing_zeros() as u64;
        if bit >= 8 {
            return Err(duplicate_line(format!(
                "{CORE_NAME}: memory mask lane {bit} exceeds 64-bit trace data at 0x{address:x}"
            )));
        }
        let value = ((data >> (bit * 8)) & 0xff) as u8;
        out.push((address + bit, value));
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
        Path::new("cores/openc910/smart_run/tests/bin/Srec2vmem"),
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

fn parse_decimal_u8(value: &str) -> Result<u8, OpenCError> {
    value.parse::<u8>().map_err(|source| {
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

fn normalize_float_register_value(
    register: &str,
    value: u64,
    float_extension: FloatExtension,
) -> u64 {
    if register.starts_with('f') && float_extension == FloatExtension::F {
        value & u64::from(u32::MAX)
    } else {
        value
    }
}

