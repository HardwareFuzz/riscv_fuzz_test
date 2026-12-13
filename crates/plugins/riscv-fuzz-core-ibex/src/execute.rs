use std::collections::{BTreeMap, HashMap, hash_map::Entry};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{error, info};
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
    ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics, ISABase,
    ImplExecutionError, InstructionTerminalKind, InstructionTiming, LogParseError,
    MemValue as TraitMemValue, ParseError, PerHartTypedSequences, PerfMetrics, ProcessError,
    PreparedExecution, RegisterValue as TraitRegisterValue, UNKNOWN_EXCEPTION_CODE, configure_command_process_group,
    kill_child_process_group, typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::{
    build_elf::{ElfBuildResult, build_elf_with_extensions},
    tracer::{
        DynamicInstructionRecord, Tracer, build_dynamic_hart_execution_output,
        build_raw_hart_execution_output, disassembly_symbol_address,
        filter_per_hart_output_for_streaming_by_tracer,
    },
};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

const IBEX_RV32_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_1C";
const IBEX_RV32_COV_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_1C_COV";
const IBEX_RV32_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_1C_COV_LIGHT";

const IBEX_RV32_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_2C";
const IBEX_RV32_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_2C_COV";
const IBEX_RV32_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_IBEX_RV32IMC_2C_COV_LIGHT";

fn capture_parse_error(source: ParseError) -> ImplExecutionError {
    ImplExecutionError::from(LogParseError::CaptureParseError { source })
}

fn parse_dec_u64_field(value: &str) -> Result<u64, ImplExecutionError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_dec_usize_field(value: &str) -> Result<usize, ImplExecutionError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_hex_u64_field(value: &str) -> Result<u64, ImplExecutionError> {
    u64::from_str_radix(value.trim(), 16).map_err(|source| {
        capture_parse_error(ParseError::HexParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_hex_u32_field(value: &str) -> Result<u32, ImplExecutionError> {
    u32::from_str_radix(value.trim(), 16).map_err(|source| {
        capture_parse_error(ParseError::HexParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

/// Returns true when a trace row's base columns match the layout of a
/// *completed* row: Cycle is a plain decimal integer, PC is a non-empty hex
/// value, and Insn is either empty or a hex value. This mirrors exactly the
/// field parses that `parse_one` performs on the base columns
/// (`parse_dec_u64_field`, `parse_hex_u64_field`, `parse_hex_u32_field`),
/// but without producing errors.
///
/// While the simulator is still running, the trace file is polled and each row
/// is appended with many separate `$fwrite` calls, so a poll can observe a row
/// that has >=5 tab-separated columns but is mid-write: the Cycle column
/// (cols[1]) may still hold a shifted field such as the next row's instruction
/// word (e.g. "0042a403"), or the PC/Insn columns may be torn. Such a row is a
/// mid-write fragment, not corruption — it will be re-read whole on the next
/// poll and by the post-exit strict parse. Callers in live mode must skip it
/// rather than fail.
fn completed_row_base_layout_ok(cols: &[&str]) -> bool {
    // Cycle: `parse_dec_u64_field` would succeed only for all-ASCII-digit input.
    if cols[1].trim().parse::<u64>().is_err() {
        return false;
    }
    // PC: `parse_hex_u64_field` would succeed only for a non-empty hex string
    // (`from_str_radix` rejects the empty string).
    if u64::from_str_radix(cols[2].trim(), 16).is_err() {
        return false;
    }
    // Insn: empty (rows without an instruction word) or a hex value.
    let insn = cols[3].trim();
    if !insn.is_empty() && u32::from_str_radix(insn, 16).is_err() {
        return false;
    }
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub pc: u64,
    pub mcause: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub pc: u64,
    pub reg: String,
    pub value: u64,
    pub instruction: Option<u32>,
    pub cycle: u64, // execution order discriminator
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWriteByte {
    pub addr: u64,
    pub value: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub pc: u64,
    pub addr: u64,
    pub value: u64,
    pub width: usize,
    pub mask: u64,
    pub instruction: Option<u32>,
    pub bytes: Vec<MemoryWriteByte>,
    pub cycle: u64, // execution order discriminator
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTimingEvent {
    pub pc: u64,
    pub cycle: u64,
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
pub struct HartTraceState {
    pub terminal_records: Vec<TerminalRecord>,
    pub register_writes: HashMap<u64, Vec<RegisterWrite>>, // pc -> writes
    pub memory_writes: HashMap<u64, Vec<MemoryWrite>>,     // pc -> writes
    pub exceptions: HashMap<u64, ExceptionEvent>,          // pc -> exception
    pub instruction_timings: HashMap<u64, InstructionTimingEvent>, // pc -> latest timing
}

impl HartTraceState {
    fn has_content(&self) -> bool {
        !self.terminal_records.is_empty()
            || !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
    }

    fn max_cycle(&self) -> Option<u64> {
        self.terminal_records
            .iter()
            .map(|record| &record.timing)
            .chain(self.instruction_timings.values().map(|event| &event.timing))
            .filter_map(|timing| timing.clk_start.or(timing.clk_end))
            .max()
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct IbexTrace {
    pub per_hart: BTreeMap<u32, HartTraceState>,
}

impl IbexTrace {
    fn has_content(&self) -> bool {
        self.per_hart.values().any(HartTraceState::has_content)
    }

    fn hart(&self, hart_id: u32) -> Option<&HartTraceState> {
        self.per_hart.get(&hart_id)
    }

    fn hart_mut(&mut self, hart_id: u32) -> &mut HartTraceState {
        self.per_hart.entry(hart_id).or_default()
    }

    fn max_cycle_for_hart(&self, hart_id: u32) -> Option<u64> {
        self.hart(hart_id).and_then(HartTraceState::max_cycle)
    }
}

#[derive(Debug, Clone)]
pub struct TraceConfig {
    pub ibex_trace_path: PathBuf,
}

impl TraceConfig {
    pub fn new<P: Into<PathBuf>>(path: P) -> Self {
        Self {
            ibex_trace_path: path.into(),
        }
    }

    pub fn from_run_directory<P: AsRef<Path>>(dir: P) -> Self {
        let dir = dir.as_ref();
        // 与 +ibex_tracer_file_base=... 对应的默认命名：<base>_00000000.log
        // 注意：此处不要根据是否存在来决定，以免在仿真前构造导致错误的回退。
        Self::new(dir.join("ibex_trace_00000000.log"))
    }
}

fn secondary_trace_path(path0: &Path) -> Option<PathBuf> {
    let name = path0.file_name()?.to_str()?;
    if !name.contains("_00000000.log") {
        return None;
    }
    Some(path0.with_file_name(name.replace("_00000000.log", "_00000001.log")))
}

fn is_command_available(path_or_cmd: &Path) -> bool {
    if path_or_cmd.is_absolute() || path_or_cmd.components().count() > 1 {
        return path_or_cmd.exists();
    }
    if let Some(path_env) = env::var_os("PATH") {
        for d in env::split_paths(&path_env) {
            if d.join(path_or_cmd).exists() {
                return true;
            }
        }
    }
    false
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
                "Ibex only supports RV32".into(),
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

pub struct IbexExecutor {
    config: ExecutorConfig,
}

impl IbexExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// Compile the program and run Ibex, but skip trace parsing / ExecutionOutput construction.
    ///
    /// This is useful for fast batch workflows where only side-effects
    /// such as coverage.dat matter.
    pub fn compile_and_run(&self, per_hart: PerHartAsm<'_>) -> Result<(), ImplExecutionError> {
        self.ensure_dir(&self.config.run_root)
            .map_err(ImplExecutionError::from)?;
        let harts = per_hart.len() as u32;

        let build = self.build_program(per_hart)?;

        let trace_base = self.config.run_root.join("ibex_trace");
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000001.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000001.log"));

        self.run_ibex(&build.executable_file, &trace_base, harts > 1)?;
        Ok(())
    }

    fn get_ibex_binary(&self, multicore: bool) -> Result<PathBuf, ImplExecutionError> {
        let cov_mode = self.config.coverage_mode;
        let env_var = match (multicore, cov_mode) {
            (false, coverage::CoverageMode::Off) => IBEX_RV32_BINARY_ENV,
            (false, coverage::CoverageMode::Full) => IBEX_RV32_COV_BINARY_ENV,
            (false, coverage::CoverageMode::Light) => IBEX_RV32_COV_LIGHT_BINARY_ENV,
            (true, coverage::CoverageMode::Off) => IBEX_RV32_2HART_BINARY_ENV,
            (true, coverage::CoverageMode::Full) => IBEX_RV32_2HART_COV_BINARY_ENV,
            (true, coverage::CoverageMode::Light) => IBEX_RV32_2HART_COV_LIGHT_BINARY_ENV,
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
                "Ibex binary not found at: {}",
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
            .map_err(|e| ImplExecutionError::Generic(format!("Ibex asm build error: {e}")))?;
        fs::write(&asm_path, asm).map_err(ImplExecutionError::from)?;
        let ext = isa_profiles()
            .for_isa(self.config.isa_base)
            .extensions
            .clone();
        build_elf_with_extensions(&asm_path, &ext, linker_script())
            .map_err(|e| ImplExecutionError::Generic(format!("Ibex ELF build failed: {e}")))
    }

    fn run_ibex(
        &self,
        elf_path: &Path,
        trace_base: &Path,
        multicore: bool,
    ) -> Result<(), ImplExecutionError> {
        let ibex = self.get_ibex_binary(multicore)?;
        if !is_command_available(&ibex) {
            return Err(ImplExecutionError::Generic(format!(
                "Ibex binary not found: {}",
                ibex.display()
            )));
        }

        let use_coverage = self.config.coverage_mode.is_enabled();
        let coverage_path = if use_coverage {
            let path = self.config.run_root.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(ImplExecutionError::from)?;
            }
            Some(path)
        } else {
            None
        };

        let mut cmd = Command::new(ibex);
        cmd.arg(format!("--meminit=ram,{}", elf_path.display()))
            .arg(format!("+ibex_tracer_file_base={}", trace_base.display()))
            .arg(format!("+num_harts={}", if multicore { 2 } else { 1 }))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }
        info!("Running Ibex: {:?}", cmd);

        let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
        let trace_cfg = TraceConfig::from_run_directory(&self.config.run_root);
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut child = cmd.spawn().map_err(|e| ProcessError::SpawnFailed {
            command: "ibex_sim".into(),
            source: e,
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture ibex stdout".into()))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture ibex stderr".into()))?;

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

        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| {
                ImplExecutionError::Generic(format!("ibex_sim try_wait failed: {e}"))
            })? {
                break status;
            }
            let current_trace_size = trace_file_size(&trace_cfg.ibex_trace_path)
                + secondary_trace_path(&trace_cfg.ibex_trace_path)
                    .as_deref()
                    .map(trace_file_size)
                    .unwrap_or(0);
            if current_trace_size != last_trace_size {
                last_trace_size = current_trace_size;
                last_progress_at = Some(Instant::now());
            }
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                // Timeout: kill process and report
                let _ = child.kill();
                let _ = child.wait(); // reap
                return Err(ImplExecutionError::from(ProcessError::TimedOut {
                    command: "ibex_sim".into(),
                    timeout,
                }));
            }
            thread::sleep(Duration::from_millis(10));
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("ibex stdout reader panicked".into()))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("ibex stderr reader panicked".into()))??;

        let out_all = String::from_utf8_lossy(&stdout_bytes).to_string();
        let err_all = String::from_utf8_lossy(&stderr_bytes).to_string();
        fs::write(self.config.run_root.join("ibex_stdout.log"), &out_all)
            .map_err(ImplExecutionError::from)?;
        if !err_all.trim().is_empty() {
            fs::write(self.config.run_root.join("ibex_stderr.log"), &err_all)
                .map_err(ImplExecutionError::from)?;
        }

        if !status.success() {
            error!("Ibex exited with code {:?}", status.code());
            return Err(ImplExecutionError::Generic(format!(
                "Ibex exited with non-zero status: {:?}\nstderr: {}",
                status.code(),
                err_all
            )));
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "coverage enabled but coverage file is missing: {}",
                    cov_path.display()
                )));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    ImplExecutionError::Generic(format!(
                        "coverage enabled but failed to parse {}: {err}",
                        cov_path.display()
                    ))
                })?;

            info!("Coverage file written to {}", cov_path.display());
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

    /// Keep completed/replay execution on the same typed trace mapper used by
    /// streaming execution.  This matters for pseudo instructions that expand
    /// to more than one architectural row.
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

        // Prepare trace output path
        let trace_base = self.config.run_root.join("ibex_trace");
        let trace_cfg = TraceConfig::from_run_directory(&self.config.run_root);

        // Clean any previous trace (both possible names)
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000001.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000001.log"));

        // Run ibex verilator sim
        self.run_ibex(&build.executable_file, &trace_base, harts > 1)?;

        if harts > 1 {
            let path0 = trace_cfg.ibex_trace_path.clone();
            let path1 = secondary_trace_path(&path0).ok_or_else(|| {
                ImplExecutionError::Generic(format!(
                    "failed to derive hart1 trace path from {}",
                    path0.display()
                ))
            })?;
            if !path1.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "Ibex multicore run finished without hart1 trace: expected {}",
                    path1.display()
                )));
            }
        }

        // Parse ibex tracer log
        let ibex_trace = parse_ibex_trace(&trace_cfg)?;

        let mut perf = extract_perf_metrics_from_ibex_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            run_root,
            &build.disassembly_file,
            &ibex_trace,
        )?;

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = ibex_section_labels_for_hart(harts, hart_id);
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
            let hart_output = build_execution_output(&ibex_trace, hart_id, &tracer);
            per_hart_out.insert(hart_id, hart_output);
        }
        populate_roi_metrics(&mut perf, &per_hart_out, &build.disassembly_file)?;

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
            let section_labels = ibex_section_labels_for_hart(harts, hart_id);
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
                    "prepared Ibex provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_root, prepared)
                .map_err(ImplExecutionError::Generic)?
        } else {
            self.build_program(per_hart)?
        };
        let trace_base = self.config.run_root.join("ibex_trace");
        let trace_cfg = TraceConfig::from_run_directory(&self.config.run_root);
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("ibex_trace_00000001.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000000.log"));
        let _ = fs::remove_file(self.config.run_root.join("trace_core_00000001.log"));

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = ibex_section_labels_for_hart(harts, hart_id);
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

        let ibex = self.get_ibex_binary(harts > 1)?;
        if !is_command_available(&ibex) {
            return Err(ImplExecutionError::Generic(format!(
                "Ibex binary not found: {}",
                ibex.display()
            )));
        }
        let coverage_path = if self.config.coverage_mode.is_enabled() {
            let path = self.config.run_root.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(ImplExecutionError::from)?;
            }
            Some(path)
        } else {
            None
        };

        let mut cmd = Command::new(ibex);
        cmd.arg(format!("--meminit=ram,{}", build.executable_file.display()))
            .arg(format!("+ibex_tracer_file_base={}", trace_base.display()))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Running Ibex streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            ImplExecutionError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture ibex stdout".into()))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture ibex stderr".into()))?;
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
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut timed_out = None;
        let mut status = None;

        loop {
            let exited = if let Some(exit_status) = child.try_wait().map_err(|error| {
                ImplExecutionError::Generic(format!("ibex_sim try_wait failed: {error}"))
            })? {
                status = Some(exit_status);
                true
            } else {
                false
            };

            let current_size = trace_file_size(&trace_cfg.ibex_trace_path)
                + secondary_trace_path(&trace_cfg.ibex_trace_path)
                    .as_deref()
                    .map(trace_file_size)
                    .unwrap_or(0);
            let size_changed = current_size != last_trace_size;
            if size_changed {
                last_progress_at = Some(Instant::now());
            }
            if (exited || size_changed) && trace_cfg.ibex_trace_path.exists() {
                last_trace_size = current_size;
                let trace = parse_ibex_trace_inner(&trace_cfg, !exited)?;
                if trace.has_content() {
                    let ready = streaming_snapshot_from_ibex_trace(&trace, &tracers, exited);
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
            let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                timed_out = Some(timeout);
                let _ = kill_child_process_group(&mut child);
                status = Some(child.wait().map_err(ImplExecutionError::from)?);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        let stdout_bytes = join_log_thread(stdout_handle, "stdout")?;
        let stderr_bytes = join_log_thread(stderr_handle, "stderr")?;
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();
        fs::write(self.config.run_root.join("ibex_stdout.log"), &stdout)
            .map_err(ImplExecutionError::from)?;
        if !stderr.trim().is_empty() {
            fs::write(self.config.run_root.join("ibex_stderr.log"), &stderr)
                .map_err(ImplExecutionError::from)?;
        }

        if let Some(timeout) = timed_out {
            return Err(ImplExecutionError::from(ProcessError::TimedOut {
                command: command_display,
                timeout,
            }));
        }
        let status = match status {
            Some(status) => status,
            None => child.wait().map_err(ImplExecutionError::from)?,
        };
        if !status.success() {
            return Err(ImplExecutionError::Generic(format!(
                "Ibex exited with non-zero status: {:?}\nstderr: {}",
                status.code(),
                stderr
            )));
        }
        if harts > 1 {
            let path0 = trace_cfg.ibex_trace_path.clone();
            let path1 = secondary_trace_path(&path0).ok_or_else(|| {
                ImplExecutionError::Generic(format!(
                    "failed to derive hart1 trace path from {}",
                    path0.display()
                ))
            })?;
            if !path1.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "Ibex multicore run finished without hart1 trace: expected {}",
                    path1.display()
                )));
            }
        }
        let trace = parse_ibex_trace(&trace_cfg)?;
        let ready = streaming_snapshot_from_ibex_trace(&trace, &tracers, true);
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }

        if let Some(cov_path) = coverage_path {
            if !cov_path.exists() {
                return Err(ImplExecutionError::Generic(format!(
                    "coverage enabled but coverage file is missing: {}",
                    cov_path.display()
                )));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(&cov_path).map_err(|err| {
                    ImplExecutionError::Generic(format!(
                        "coverage enabled but failed to parse {}: {err}",
                        cov_path.display()
                    ))
                })?;
            info!("Coverage file written to {}", cov_path.display());
            for line in summary.render_lines() {
                info!("  coverage: {line}");
            }
        }

        let mut perf = PerfMetrics {
            global_cycles: parse_global_cycles_from_text(&stdout),
            ..Default::default()
        };
        populate_roi_metrics(&mut perf, &ready, &build.disassembly_file)?;
        Ok(Some(perf))
    }
}

fn trace_file_size(path: &Path) -> u64 {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

fn populate_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), ImplExecutionError> {
    for (&hart_id, output) in per_hart {
        // Older externally supplied Ibex wrappers emit only the legacy
        // clk_start/clk_end fields. Architectural execution is still usable,
        // but CX Trace V2 ROI metrics cannot be derived from it. Performance
        // metadata is optional, so do not turn a successfully terminated run
        // into an execution failure merely because this wrapper predates V2.
        if !output.instructions.iter().any(|row| row.timing.is_v2()) {
            continue;
        }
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

fn streaming_snapshot_from_ibex_trace(
    trace: &IbexTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| (*hart_id, build_execution_output(trace, *hart_id, tracer)))
        .collect::<BTreeMap<_, _>>();
    if final_snapshot {
        return per_hart;
    }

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

fn join_log_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, ImplExecutionError> {
    handle
        .join()
        .map_err(|_| ImplExecutionError::Generic(format!("ibex {stream_name} reader panicked")))?
        .map_err(ImplExecutionError::from)
}

fn extract_perf_metrics_from_ibex_trace(
    _isa_base: ISABase,
    _riscv_impl: String,
    _harts: u32,
    _perf_enabled: bool,
    run_dir: &Path,
    _dump_path: &Path,
    _trace: &IbexTrace,
) -> Result<PerfMetrics, ImplExecutionError> {
    let stdout_path = run_dir.join("ibex_stdout.log");
    let stdout = fs::read_to_string(&stdout_path).map_err(|err| {
        ImplExecutionError::from(io::Error::new(
            err.kind(),
            format!(
                "failed to read Ibex stdout log {}: {err}",
                stdout_path.display()
            ),
        ))
    })?;

    Ok(PerfMetrics {
        global_cycles: parse_global_cycles_from_text(&stdout),
        ..Default::default()
    })
}

fn build_execution_output(trace: &IbexTrace, hart_id: u32, tracer: &Tracer) -> HartExecutionOutput {
    let Some(hart_trace) = trace.hart(hart_id) else {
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
            let mut latest_by_reg = HashMap::<String, &RegisterWrite>::new();
            if let Some(writes) = hart_trace.register_writes.get(&pc) {
                for write in writes {
                    match latest_by_reg.entry(write.reg.clone()) {
                        Entry::Vacant(entry) => {
                            entry.insert(write);
                        }
                        Entry::Occupied(mut entry) => {
                            let prev = entry.get();
                            if (write.cycle, write.value) >= (prev.cycle, prev.value) {
                                entry.insert(write);
                            }
                        }
                    }
                }
            }

            let mut regs = latest_by_reg
                .into_values()
                .map(|write| TraitRegisterValue {
                    name: write.reg.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            regs.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.value.cmp(&b.value)));
            regs
        },
        |pc| {
            let mut latest_by_addr = HashMap::<u64, (u64, u8)>::new();
            if let Some(writes) = hart_trace.memory_writes.get(&pc) {
                for write in writes {
                    for byte in &write.bytes {
                        match latest_by_addr.entry(byte.addr) {
                            Entry::Vacant(entry) => {
                                entry.insert((write.cycle, byte.value));
                            }
                            Entry::Occupied(mut entry) => {
                                let (prev_cycle, prev_value) = *entry.get();
                                if (write.cycle, byte.value) >= (prev_cycle, prev_value) {
                                    entry.insert((write.cycle, byte.value));
                                }
                            }
                        }
                    }
                }
            }

            let mut mems = latest_by_addr
                .into_iter()
                .map(|(addr, (_, value))| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            hart_trace
                .exceptions
                .get(&pc)
                .map(|event| {
                    vec![if event.mcause == UNKNOWN_EXCEPTION_CODE {
                        ExceptionCause::unknown("mcause missing")
                    } else {
                        ExceptionCause::from_code(event.mcause, format!("0x{:x}", event.mcause))
                    }]
                })
                .unwrap_or_default()
        },
        |pc| {
            let mut timing_opt: Option<(u64, InstructionTiming)> = None;

            if let Some(writes) = hart_trace.register_writes.get(&pc) {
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
            if let Some(writes) = hart_trace.memory_writes.get(&pc) {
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
            if let Some(event) = hart_trace.exceptions.get(&pc)
                && event.timing.is_recorded()
                && timing_opt
                    .as_ref()
                    .map(|(cycle, _)| event.cycle >= *cycle)
                    .unwrap_or(true)
            {
                timing_opt = Some((event.cycle, event.timing.clone()));
            }
            if let Some(inst_timing) = hart_trace.instruction_timings.get(&pc)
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

fn ibex_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "exit:")],
    }
}

// 采用“按制表符切分”的方式解析每行，避免依赖空格对齐。
// New value printouts use '=', source operands may use ':'. We only record writes ('=').
// Also accept optional 'f' prefix if future tracer emits FP reg writes.
// 只记录真正写入寄存器的条目（形如 x5=0x... 或 f3=0x...）。跳过 xN:0x...（源操作数）。
static RE_REG_WRITE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\s([xf]\d+)=0x([0-9a-fA-F]+)").unwrap());
static RE_MEM_PA: Lazy<Regex> = Lazy::new(|| Regex::new(r"PA:0x([0-9a-fA-F]+)").unwrap());
static RE_STORE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"store:0x([0-9a-fA-F]+)\s+wmask:0x([0-9a-fA-F]+)\s+wsize:(\d+)").unwrap()
});
static RE_EXC: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\s(TRAP|INTR)(?:\s+mcause:0x([0-9a-fA-F]+))?").unwrap());
static RE_TIMING: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\bclk_(start|end|span)\s*[:=]\s*([0-9][0-9_]*)").unwrap());
static RE_V2_META: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\bhart:(\d+)\s+token:(\d+)\s+term_seq:(\d+)\s+instret_seq:(\d+)\s+retired:([01])\s+trap:([01])\s+intr:([01])\s+start_kind:backend_alloc\s+end_kind:(arch_commit|precise_trap)",
    )
    .unwrap()
});

fn parse_instruction_timing_from_text(text: &str) -> Result<InstructionTiming, ImplExecutionError> {
    let mut clk_start = None;
    let mut clk_end = None;
    let mut clk_span = None;

    for cap in RE_TIMING.captures_iter(text) {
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
    let Some(capture) = RE_V2_META.captures(text) else {
        return Ok(legacy);
    };
    let token = parse_dec_u64_field(&capture[2])?;
    let term_seq = parse_dec_u64_field(&capture[3])?;
    let instret_seq = parse_dec_u64_field(&capture[4])?;
    let retired = &capture[5] == "1";
    let trap = &capture[6] == "1";
    let kind = match &capture[8] {
        "arch_commit" if retired && !trap => InstructionTerminalKind::ArchCommit,
        "precise_trap" if !retired && trap => InstructionTerminalKind::PreciseTrap,
        _ => {
            return Err(ImplExecutionError::from(LogParseError::InvalidLineFormat {
                line: text.to_string(),
            }));
        }
    };
    let start = legacy.clk_start.ok_or_else(|| {
        ImplExecutionError::from(LogParseError::InvalidLineFormat {
            line: text.to_string(),
        })
    })?;
    let end = legacy.clk_end.ok_or_else(|| {
        ImplExecutionError::from(LogParseError::InvalidLineFormat {
            line: text.to_string(),
        })
    })?;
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
        return Err(ImplExecutionError::from(LogParseError::InvalidLineFormat {
            line: text.to_string(),
        }));
    }
    Ok(timing)
}

fn insert_exception_event(
    exceptions: &mut HashMap<u64, ExceptionEvent>,
    event: ExceptionEvent,
) -> Result<(), ImplExecutionError> {
    exceptions.insert(event.pc, event);
    Ok(())
}

fn parse_ibex_trace_inner(
    cfg: &TraceConfig,
    allow_unterminated_tail_fragment: bool,
) -> Result<IbexTrace, ImplExecutionError> {
    fn parse_one(
        path: &Path,
        hart_id: u32,
        trace: &mut IbexTrace,
        allow_unterminated_tail_fragment: bool,
    ) -> Result<(), ImplExecutionError> {
        info!("Parsing Ibex trace at {}", path.display());
        let f = File::open(path).map_err(|e| LogParseError::LogFileReadError {
            path: path.to_path_buf(),
            source: e,
        })?;
        let mut reader = BufReader::new(f);
        let mut buf = String::new();
        let hart_trace = trace.hart_mut(hart_id);
        while reader
            .read_line(&mut buf)
            .map_err(|e| LogParseError::LogFileReadError {
                path: path.to_path_buf(),
                source: e,
            })?
            > 0
        {
            let line = buf.trim_end_matches(['\n', '\r']).to_string();
            if line.is_empty()
                || line.starts_with("Time\tCycle\tPC\tInsn")
                || line.starts_with("CXTRACE")
            {
                buf.clear();
                continue;
            }

            let cols: Vec<&str> = line.split('\t').collect();
            // 需要至少 5 列（Time, Cycle, PC, Insn, Mnemonic）。
            if cols.len() < 5 {
                // While streaming, the trace file is polled while the simulator
                // is still appending to it. A poll can land in the middle of a
                // row being written, so a short line is a mid-write fragment —
                // even one that carries a trailing newline from an earlier
                // flush chunk. Skip such fragments: the next poll re-reads the
                // whole file and sees the completed row, and the post-exit
                // strict parse (`allow_unterminated_tail_fragment=false`) is
                // the authoritative check that treats a genuinely short line
                // as corruption. Failing here turns a benign poll race into a
                // spurious malformed-trace case failure.
                if allow_unterminated_tail_fragment {
                    buf.clear();
                    continue;
                }
                return Err(ImplExecutionError::from(LogParseError::InvalidLineFormat {
                    line: format!(
                        "malformed Ibex trace line (expected at least 5 tab-separated columns): {line}"
                    ),
                }));
            }

            // A row with >=5 columns can still be a mid-write fragment while the
            // simulator is running: the tracer appends each row's fields with
            // many separate $fwrite calls, and the trace file is polled while
            // those appends are still in flight. A poll can then catch a row
            // whose base columns are shifted/torn — e.g. the Cycle column
            // (cols[1]) still holding the next row's instruction word such as
            // "0042a403" instead of a decimal cycle. Parsing that row either
            // errors on a non-decimal Cycle or records a torn row that conflicts
            // with the completed row re-read on a later poll. In live mode,
            // treat any row whose base columns do not match the completed-row
            // layout (Cycle decimal, PC hex, Insn hex/empty) as a mid-write
            // fragment and skip it; the next poll re-reads the whole file and
            // sees the completed row. The post-exit strict parse
            // (`allow_unterminated_tail_fragment=false`) is unchanged and is
            // the authoritative check that still rejects genuinely corrupt rows.
            if allow_unterminated_tail_fragment && !completed_row_base_layout_ok(&cols) {
                buf.clear();
                continue;
            }

            // 解析基础字段
            let cycle = parse_dec_u64_field(cols[1])?;
            let pc = parse_hex_u64_field(cols[2])?;
            let insn_text = cols[3].trim();
            let insn_hex = if insn_text.is_empty() {
                None
            } else {
                Some(parse_hex_u32_field(insn_text)?)
            };

            // 自第 6 列（下标 5）起为可选信息，可能包含异常、寄存器或内存写入，需整体拼接
            let rest_buf = if cols.len() > 5 {
                cols[5..].join("\t")
            } else {
                String::new()
            };
            let rest = rest_buf.as_str();
            let timing = parse_instruction_timing_from_text(rest)?;
            // The simulator flushes its trace buffer in chunks, so a live poll
            // can land mid-row with >=5 columns but an incomplete timing tail
            // (e.g. "clk_end:104" when the full value is "clk_end:1046"). Such a
            // fragment parses as valid recorded timing, so the row would be
            // emitted as ready and then rejected once the completed row changes
            // the now-immutable clk_end ("streaming plugin changed immutable
            // instruction timing field"). The annotation is written left to
            // right as clk_start/clk_end/clk_span, so a row carrying any of
            // start/end but no span is a mid-write fragment. Skip it in live
            // mode; the post-exit strict parse re-reads the whole file and is
            // the authoritative check.
            let timing_annotation_partial = timing.clk_span.is_none()
                && (timing.clk_start.is_some() || timing.clk_end.is_some());
            if timing_annotation_partial && allow_unterminated_tail_fragment {
                buf.clear();
                continue;
            }
            let mut terminal_register_writes = Vec::new();
            let mut terminal_memory_writes = Vec::new();
            let mut terminal_exceptions = Vec::new();

            if timing.is_recorded() {
                hart_trace
                    .instruction_timings
                    .entry(pc)
                    .and_modify(|prev| {
                        if cycle >= prev.cycle {
                            *prev = InstructionTimingEvent {
                                pc,
                                cycle,
                                timing: timing.clone(),
                            };
                        }
                    })
                    .or_insert_with(|| InstructionTimingEvent {
                        pc,
                        cycle,
                        timing: timing.clone(),
                    });
            }

            // Register writes (xN=...)
            for rc in RE_REG_WRITE.captures_iter(rest) {
                let reg = rc[1].to_string();
                // 忽略对 x0 的“写入”，避免产生伪写（x0 恒为 0，不应计为寄存器写）
                if reg == "x0" {
                    continue;
                }
                let val = parse_hex_u64_field(&rc[2])?;
                terminal_register_writes.push(TraitRegisterValue {
                    name: reg.clone(),
                    value: u128::from(val),
                    observed_bits: None,
                });
                hart_trace
                    .register_writes
                    .entry(pc)
                    .or_default()
                    .push(RegisterWrite {
                        pc,
                        reg,
                        value: val,
                        instruction: insn_hex,
                        cycle,
                        timing: timing.clone(),
                    });
            }

            // Memory access: we only record store writes for memory_write; loads do not modify memory
            let mut base_addr_opt = None;
            if let Some(m) = RE_MEM_PA.captures(rest) {
                base_addr_opt = Some(parse_hex_u64_field(&m[1])?);
            }
            if let (Some(base), Some(st)) = (base_addr_opt, RE_STORE.captures(rest)) {
                let value = parse_hex_u64_field(&st[1])?;
                let wmask = parse_hex_u64_field(&st[2])?;
                let wsize = parse_dec_usize_field(&st[3])?;

                // 保守处理：按 wsize 连续字节写入（小端序），这与 Ibex tracer 的输出相符；
                // 若未来需要精确到不连续字节，可结合 wmask 进一步细化。
                let mut bytes = Vec::with_capacity(wsize);
                for i in 0..wsize {
                    let b = ((value >> (i * 8)) & 0xff) as u8;
                    bytes.push(MemoryWriteByte {
                        addr: base + i as u64,
                        value: b,
                    });
                }
                terminal_memory_writes.extend(bytes.iter().map(|byte| TraitMemValue {
                    addr: byte.addr,
                    value: byte.value,
                }));

                hart_trace
                    .memory_writes
                    .entry(pc)
                    .or_default()
                    .push(MemoryWrite {
                        pc,
                        addr: base,
                        value,
                        width: wsize,
                        mask: wmask,
                        instruction: insn_hex,
                        bytes,
                        cycle,
                        timing: timing.clone(),
                    });
            }

            // Exceptions / interrupts
            if let Some(ex) = RE_EXC.captures(rest)
                && (!timing.is_v2() || timing.retired == Some(false))
            {
                let mcause = if let Some(m) = ex.get(2) {
                    parse_hex_u64_field(m.as_str())?
                } else {
                    UNKNOWN_EXCEPTION_CODE
                };
                terminal_exceptions.push(if mcause == UNKNOWN_EXCEPTION_CODE {
                    ExceptionCause::unknown("mcause missing")
                } else {
                    ExceptionCause::from_code(mcause, format!("0x{mcause:x}"))
                });
                insert_exception_event(
                    &mut hart_trace.exceptions,
                    ExceptionEvent {
                        pc,
                        mcause,
                        cycle,
                        timing: timing.clone(),
                    },
                )?;
            }

            // Current Ibex tracers expose a complete per-retirement timing
            // window even when they predate CX Trace V2 tokens.  The start
            // cycle is a stable dynamic identity together with the PC, so do
            // not collapse repeated executions of a loop instruction to its
            // final write.  Bounded protocol counters need every retirement
            // to prove that the observed values form an exact countdown.
            // Truly old/untimed traces keep using the aggregate-per-PC
            // fallback in `build_execution_output`.
            let has_legacy_dynamic_identity =
                timing.clk_start.is_some() && timing.clk_end.is_some() && timing.is_consistent();
            if timing.is_v2() || has_legacy_dynamic_identity {
                terminal_register_writes.sort_by(|left, right| left.name.cmp(&right.name));
                terminal_memory_writes.sort_by_key(|write| write.addr);
                hart_trace.terminal_records.push(TerminalRecord {
                    pc,
                    timing,
                    register_writes: terminal_register_writes,
                    memory_writes: terminal_memory_writes,
                    exceptions: terminal_exceptions,
                });
            }

            buf.clear();
        }
        Ok(())
    }

    let path0 = cfg.ibex_trace_path.clone();
    let mut trace = IbexTrace::default();
    parse_one(&path0, 0, &mut trace, allow_unterminated_tail_fragment)?;

    // If we have the per-hart log naming convention, load hart1 too.
    if let Some(path1) = secondary_trace_path(&path0)
        && path1.exists()
    {
        parse_one(&path1, 1, &mut trace, allow_unterminated_tail_fragment)?;
    }

    Ok(trace)
}

pub fn parse_ibex_trace(cfg: &TraceConfig) -> Result<IbexTrace, ImplExecutionError> {
    parse_ibex_trace_inner(cfg, false)
}

