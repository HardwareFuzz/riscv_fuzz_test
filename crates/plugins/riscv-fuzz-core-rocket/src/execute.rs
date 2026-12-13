use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use thiserror::Error;

use super::{
    RocketBinaryFamily,
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
    rocket_binary_env_var,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    ConfigError, ElfError, ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics,
    ISABase, ImplExecutionError, InstructionEncoding, InstructionTerminalKind, InstructionTiming,
    IsaExtensions, LogParseError, MemValue as TraitMemValue, ParseError, PerHartTypedSequences,
    PerfMetrics, PreparedExecution, ProcessError, RegisterValue as TraitRegisterValue,
    configure_command_process_group, kill_child_process_group, metadata::FloatExtension,
    typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::build_elf::{ElfBuildResult, build_elf_with_extensions};
use riscv_fuzz_toolchain::error::BuildElfError;
use riscv_fuzz_toolchain::tracer::{
    DynamicInstructionRecord, Tracer, build_dynamic_hart_execution_output,
    build_raw_hart_execution_output, disassembly_symbol_address,
    filter_per_hart_output_for_streaming_by_tracer,
};
use riscv_fuzz_toolchain::write_binary_file;
use riscv_instruction::{RV32Extensions, RV64Extensions};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];
/// Bound the stderr reader ahead of the streaming parser so a fast Rocket
/// wrapper cannot finish a long trace before callback cancellation propagates.
const STREAMING_LOG_QUEUE_CAPACITY: usize = 64;
/// A v2 terminal is the commit boundary at which the preceding writebacks and
/// stores become visible to the differential comparator. Parse every source
/// terminal during warmup, then batch snapshots so a long boot/debug-ROM trace
/// does not repeatedly clone and rescan the entire trace.
const STREAMING_TERMINAL_WARMUP: usize = 512;
const STREAMING_TERMINAL_BATCH: usize = 8192;

fn parse_symbol_addrs_from_dump(
    dump: &str,
    symbols: &[&'static str],
) -> Result<HashMap<&'static str, u64>, RocketError> {
    static RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"^(?P<addr>[0-9a-fA-F]+)\s+<(?P<sym>[^>]+)>:\s*$").unwrap());

    let want: HashMap<&'static str, ()> = symbols.iter().copied().map(|s| (s, ())).collect();
    let mut out = HashMap::new();
    for line in dump.lines() {
        let trimmed = line.trim();
        let Some(cap) = RE.captures(trimmed) else {
            continue;
        };
        let Some(sym_match) = cap.name("sym") else {
            return Err(RocketError::from(LogParseError::MissingCaptureGroup {
                group: "sym".to_string(),
                line: trimmed.to_string(),
            }));
        };
        let sym = sym_match.as_str();
        if !want.contains_key(sym) {
            continue;
        }
        let Some(addr_match) = cap.name("addr") else {
            return Err(RocketError::from(LogParseError::MissingCaptureGroup {
                group: "addr".to_string(),
                line: trimmed.to_string(),
            }));
        };
        let addr_hex = addr_match.as_str();
        let addr = u64::from_str_radix(addr_hex, 16).map_err(|source| {
            RocketError::from(ParseError::HexParseError {
                value: addr_hex.to_string(),
                source,
            })
        })?;
        let sym_static = symbols
            .iter()
            .copied()
            .find(|s| *s == sym)
            .expect("symbol existence checked above");
        out.insert(sym_static, addr);
    }
    Ok(out)
}

#[derive(Debug, Error)]
pub enum RocketError {
    #[error("environment variable {var} is not set")]
    EnvVarNotSet { var: String },

    #[error("Rocket binary not found: {path}")]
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

    #[error("no PC mapping found for trace instruction local index {index}")]
    NoPcMapping { index: usize },

    #[error(
        "no Rocket trace token matched trace PCs for hart {hart_id} across {mapped_pc_count} mapped PCs"
    )]
    NoTraceTokenMatch {
        hart_id: u32,
        mapped_pc_count: usize,
    },

    #[error(
        "ambiguous Rocket trace token match for hart {hart_id} across {mapped_pc_count} mapped PCs: score {score} tied across tokens {tokens}"
    )]
    AmbiguousTraceTokenMatch {
        hart_id: u32,
        mapped_pc_count: usize,
        score: usize,
        tokens: String,
    },

    #[error(
        "conflicting Rocket trace {event_kind} for key {key}; existing={existing_line}; duplicate={duplicate_line}"
    )]
    ConflictingTraceEvent {
        event_kind: &'static str,
        key: String,
        existing_line: String,
        duplicate_line: String,
    },
}

impl From<RocketError> for ImplExecutionError {
    fn from(value: RocketError) -> Self {
        match value {
            RocketError::ProcessError(err) => err.into(),
            RocketError::LogParseError(err) => err.into(),
            RocketError::ParseError(err) => err.into(),
            RocketError::ElfError(err) => err.into(),
            RocketError::IoError(err) => err.into(),
            other => ImplExecutionError::Other(Box::new(other)),
        }
    }
}

fn resolve_wrapper_elf_path(elf_path: &Path, run_dir: &Path) -> Result<PathBuf, RocketError> {
    if elf_path.is_absolute() {
        if elf_path.is_file() {
            return Ok(elf_path.to_path_buf());
        }
        return Err(RocketError::BuildElfError(format!(
            "built ELF path does not exist: {}",
            elf_path.display()
        )));
    }

    if elf_path.exists() {
        return fs::canonicalize(elf_path).map_err(|err| {
            RocketError::BuildElfError(format!(
                "failed to canonicalize built ELF {}: {err}",
                elf_path.display()
            ))
        });
    }

    let Some(file_name) = elf_path.file_name() else {
        return Err(RocketError::BuildElfError(format!(
            "built ELF path has no file name: {}",
            elf_path.display()
        )));
    };

    let candidate = run_dir.join(file_name);
    if !candidate.is_file() {
        return Err(RocketError::BuildElfError(format!(
            "built ELF path does not exist: {}; run-dir candidate also missing: {}",
            elf_path.display(),
            candidate.display()
        )));
    }

    fs::canonicalize(&candidate).map_err(|err| {
        RocketError::BuildElfError(format!(
            "failed to canonicalize run-dir ELF candidate {}: {err}",
            candidate.display()
        ))
    })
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

/// Resolve the Rocket binary path from the configured environment variable.
fn get_binary_from_env(
    primary_env_var: &'static str,
    fallback_env_var: Option<&'static str>,
) -> Result<PathBuf, RocketError> {
    let path = match env::var(primary_env_var) {
        Ok(path) if !path.trim().is_empty() => path,
        Ok(_) | Err(_) => {
            let Some(fallback_env_var) = fallback_env_var else {
                return Err(RocketError::EnvVarNotSet {
                    var: primary_env_var.to_string(),
                });
            };
            let path = env::var(fallback_env_var).map_err(|_| RocketError::EnvVarNotSet {
                var: primary_env_var.to_string(),
            })?;
            if path.trim().is_empty() {
                return Err(RocketError::EnvVarNotSet {
                    var: primary_env_var.to_string(),
                });
            }
            path
        }
    };

    let path_buf = PathBuf::from(&path);
    if !path_buf.exists() {
        return Err(RocketError::BinaryNotFound {
            path: path_buf.display().to_string(),
        });
    }

    Ok(path_buf)
}

/// Rocket 日志中的寄存器变化记录
#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub index: u8,
    pub token: u32,
    pub cycle: u64,
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub timing: InstructionTiming,
}

/// Rocket 日志中的内存变化记录
#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub token: u32,
    pub cycle: u64,
    pub pc: u64,
    pub address: u64,
    pub value: u64,
    pub size: u8,
    pub timing: InstructionTiming,
}

/// Rocket 日志中的异常记录
#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub token: u32,
    pub cause: String,
    pub cycle: u64,
    pub pc: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTrace {
    pub token: u32,
    pub cycle: u64,
    pub pc: u64,
    pub timing: InstructionTiming,
}

/// Rocket 日志解析结果
#[derive(Debug, Clone, Serialize, Default)]
pub struct RocketTrace {
    pub register_writes: HashMap<u64, Vec<RegisterWrite>>,
    pub memory_writes: HashMap<u64, Vec<MemoryWrite>>,
    pub exceptions: HashMap<u64, HashMap<u32, ExceptionEvent>>,
    pub instruction_timings: HashMap<u64, Vec<InstructionTrace>>,
    v2: RocketV2Trace,
}

impl RocketTrace {
    fn max_cycle(&self) -> Option<u64> {
        if !self.v2.terminals.is_empty() {
            return self
                .v2
                .terminals
                .iter()
                .filter_map(|terminal| terminal.timing.clk_end)
                .max();
        }
        self.instruction_timings
            .values()
            .flat_map(|entries| entries.iter())
            .filter_map(|entry| entry.timing.clk_start.or(entry.timing.clk_end))
            .max()
    }
}

#[derive(Debug, Clone, Serialize)]
struct RocketV2Terminal {
    hart_id: u32,
    token: u64,
    pc: u64,
    insn: u64,
    insn_len: u32,
    cause: Option<u64>,
    timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
struct RocketV2RegisterWrite {
    name: String,
    value: u64,
}

#[derive(Debug, Clone, Serialize)]
struct RocketV2MemoryWrite {
    addr: u64,
    value: u64,
    size: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
struct RocketV2Trace {
    terminals: Vec<RocketV2Terminal>,
    register_writes: HashMap<(u32, u64), Vec<RocketV2RegisterWrite>>,
    memory_writes: HashMap<(u32, u64), Vec<RocketV2MemoryWrite>>,
}

#[derive(Debug, Clone)]
struct LoggedEvent<T> {
    event: T,
    line: String,
}

fn insert_unique_trace_event<K, T>(
    map: &mut HashMap<K, LoggedEvent<T>>,
    key: K,
    event: T,
    line: &str,
    event_kind: &'static str,
    key_desc: String,
    equivalent: impl Fn(&T, &T) -> bool,
) -> Result<(), RocketError>
where
    K: Eq + std::hash::Hash,
{
    match map.entry(key) {
        std::collections::hash_map::Entry::Occupied(existing) => {
            if !equivalent(&existing.get().event, &event) {
                debug!(
                    "Rocket: keeping first trace {} for key {}; existing={} duplicate={}",
                    event_kind,
                    key_desc,
                    existing.get().line,
                    line
                );
            }
            Ok(())
        }
        std::collections::hash_map::Entry::Vacant(slot) => {
            slot.insert(LoggedEvent {
                event,
                line: line.to_string(),
            });
            Ok(())
        }
    }
}

/// Rocket 编译与执行配置
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub work_dir: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub emulator_args: Vec<String>,
    pub timeout: Option<Duration>,
    pub coverage_mode: coverage::CoverageMode,
    extension_override: Option<IsaExtensions>,
}

impl ExecutorConfig {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);
    pub const MULTICORE_TIMEOUT_FLOOR: Duration = Duration::from_secs(30);

    pub fn new(work_dir: PathBuf, isa_base: ISABase, core_id: String) -> Self {
        Self {
            work_dir,
            isa_base,
            core_id,
            emulator_args: vec!["--cycle-count".to_string(), "+verbose".to_string()],
            timeout: Some(Self::DEFAULT_TIMEOUT),
            coverage_mode: coverage::CoverageMode::Off,
            extension_override: None,
        }
    }

    pub fn set_extension_override(&mut self, extensions: IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    fn resolved_extensions(&self) -> IsaExtensions {
        let mut extensions = if let Some(ref override_map) = self.extension_override {
            override_map.clone()
        } else {
            isa_profiles().for_isa(self.isa_base).extensions.clone()
        };

        // Rocket's fixed entry and trap wrapper use machine CSRs even when the
        // generated testcase itself only exercises RV32I/RV64I. The request's
        // extension override describes the testcase ISA, so retain that
        // contract while adding Zicsr to the wrapper's assembly ISA.
        match &mut extensions {
            IsaExtensions::Rv32(values) => {
                if !values.contains(&RV32Extensions::Zicsr) {
                    values.push(RV32Extensions::Zicsr);
                }
            }
            IsaExtensions::Rv64(values) => {
                if !values.contains(&RV64Extensions::Zicsr) {
                    values.push(RV64Extensions::Zicsr);
                }
            }
        }

        extensions
    }

    fn rocket_path(&self, multicore: bool) -> Result<PathBuf, RocketError> {
        let extensions = self.resolved_extensions();
        let cov_mode = self.coverage_mode;
        let profiles = isa_profiles();
        let profile = profiles.for_isa(self.isa_base);
        let float_choice = profile.active_float_extension(&extensions);

        let family = match float_choice {
            FloatExtension::None => RocketBinaryFamily::Integer,
            FloatExtension::F => RocketBinaryFamily::SingleFloat,
            FloatExtension::FD => RocketBinaryFamily::DoubleFloat,
            FloatExtension::FDQ => {
                return Err(RocketError::BuildElfError(
                    "Rocket metadata does not provide a Q-capable binary family".to_string(),
                ));
            }
        };
        let env_var = rocket_binary_env_var(self.isa_base, multicore, cov_mode, family);
        let fallback_env_var = match family {
            RocketBinaryFamily::Integer | RocketBinaryFamily::SingleFloat => {
                Some(rocket_binary_env_var(
                    self.isa_base,
                    multicore,
                    cov_mode,
                    RocketBinaryFamily::DoubleFloat,
                ))
            }
            RocketBinaryFamily::DoubleFloat => None,
        };

        get_binary_from_env(env_var, fallback_env_var)
    }
}

/// Rocket 执行器
#[derive(Debug)]
pub struct RocketExecutor {
    config: ExecutorConfig,
}

impl RocketExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    /// 编译测试指令并执行 Rocket 模拟器
    pub fn compile_and_run_with_dir(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
    ) -> Result<RocketRunResult, RocketError> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Starting Rocket compile-and-run with {} testcase instructions in {}",
            total_insts,
            run_dir.display()
        );
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;

        let extensions = self.config.resolved_extensions();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(run_dir, &program)?;
        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        info!("ELF build completed at {}", build.executable_file.display());

        let output = self.run_rocket(run_dir, &build, harts > 1)?;
        info!("Rocket finished with status {:?}", output.status.code());

        Ok(output)
    }

    /// 编译测试指令并执行 Rocket 模拟器
    pub fn compile_and_run(
        &self,
        per_hart: PerHartAsm<'_>,
    ) -> Result<RocketRunResult, RocketError> {
        self.compile_and_run_with_dir(&self.config.work_dir, per_hart)
    }

    /// 只执行编译流程，返回构建产物
    pub fn compile(&self, per_hart: PerHartAsm<'_>) -> Result<ElfBuildResult, RocketError> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Compiling Rocket program with {} testcase instructions",
            total_insts
        );
        self.ensure_work_dir(&self.config.work_dir)?;

        let extensions = self.config.resolved_extensions();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(&self.config.work_dir, &program)?;

        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;

        info!(
            "Rocket compilation finished: {}",
            build.executable_file.display()
        );
        Ok(build)
    }

    fn ensure_work_dir(&self, dir: &Path) -> Result<(), RocketError> {
        if dir.exists() {
            return Ok(());
        }
        fs::create_dir_all(dir).map_err(RocketError::from)
    }

    fn write_program(&self, dir: &Path, program: &str) -> Result<PathBuf, RocketError> {
        let asm_path = dir.join("program.S");
        fs::write(&asm_path, program)?;
        debug!("Assembly written to {}", asm_path.display());
        Ok(asm_path)
    }

    fn build_program(&self, per_hart: PerHartAsm<'_>) -> Result<String, RocketError> {
        Ok(build_asm(per_hart, self.config.isa_base)?)
    }

    fn run_rocket(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        multicore: bool,
    ) -> Result<RocketRunResult, RocketError> {
        let rocket_path = self.config.rocket_path(multicore)?;
        if !is_command_available(&rocket_path) {
            return Err(RocketError::BinaryNotFound {
                path: rocket_path.display().to_string(),
            });
        }

        info!("Launching Rocket emulator: {}", rocket_path.display());

        let coverage_path = if self.config.coverage_mode.is_enabled() {
            let path = run_dir.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            Some(path)
        } else {
            None
        };

        let mut cmd = Command::new(&rocket_path);
        let mut args = self.config.emulator_args.clone();
        if let Some(ref cov) = coverage_path {
            args.push(format!("+covfile={}", cov.display()));
        }
        cmd.args(&args);

        // Rocket is executed with `current_dir(run_dir)`. Resolve the built ELF explicitly so
        // missing or ambiguous paths fail immediately instead of silently degrading.
        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;

        cmd.arg(elf_arg);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);

        let command_display = format!("{:?}", cmd);
        debug!("Rocket command line: {}", command_display);

        let mut child = cmd.spawn().map_err(|err| {
            RocketError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source: err,
            })
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Rocket stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Rocket stderr"))?;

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

        let timeout = self.config.timeout.map(|limit| {
            if multicore {
                limit.max(ExecutorConfig::MULTICORE_TIMEOUT_FLOOR)
            } else {
                limit
            }
        });
        let started_at = Instant::now();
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

        let stdout_path = run_dir.join("rocket_stdout.log");
        let stderr_path = run_dir.join("rocket_stderr.log");
        write_binary_file(&stdout_path, &stdout_bytes).map_err(|e| {
            RocketError::from(ProcessError::FileWriteFailed {
                path: stdout_path.clone(),
                source: e,
            })
        })?;
        write_binary_file(&stderr_path, &stderr_bytes).map_err(|e| {
            RocketError::from(ProcessError::FileWriteFailed {
                path: stderr_path.clone(),
                source: e,
            })
        })?;
        emit_per_token_trace_logs(&stderr_path);

        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();

        if timed_out {
            if let Some(limit) = timeout {
                error!("Rocket execution timed out after {:?}", limit);
                return Err(RocketError::from(ProcessError::TimedOut {
                    command: command_display.clone(),
                    timeout: limit,
                }));
            } else {
                unreachable!("timed_out implies timeout was set");
            }
        }

        if !status.success() {
            if let Ok(trace) = parse_rocket_log(BufReader::new(stderr_bytes.as_slice()))
                && trace_has_content(&trace)
            {
                emit_trace_alignment_diagnostics_from_paths(
                    &build.disassembly_file,
                    &build.executable_file,
                    &stderr_path,
                    &trace,
                );
            }
            error!("Rocket exited with status {:?}", status.code());
            return Err(RocketError::from(ProcessError::ProcessFailed {
                command: command_display.clone(),
                stderr: stderr.clone(),
            }));
        }

        if let Some(cov_path) = coverage_path.as_ref() {
            if !cov_path.exists() {
                return Err(RocketError::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }

            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov_path).map_err(|err| {
                    RocketError::from(ProcessError::ProcessFailed {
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

        Ok(RocketRunResult {
            build: build.clone(),
            status,
            stdout,
            stderr,
            stdout_path,
            stderr_path,
        })
    }
}

/// Rocket 执行结果
#[derive(Debug)]
pub struct RocketRunResult {
    pub build: ElfBuildResult,
    pub status: ExitStatus,
    pub stdout: String,
    pub stderr: String,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
}

fn parse_instruction_timing_from_text(text: &str) -> Result<InstructionTiming, RocketError> {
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
            RocketError::from(ParseError::IntParseError {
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

fn parse_explicit_hart_from_text(text: &str) -> Result<Option<u32>, RocketError> {
    static HART_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\bhart\s*=\s*([0-9][0-9_]*)").unwrap());

    let Some(cap) = HART_RE.captures(text) else {
        return Ok(None);
    };

    let raw = cap.get(1).map(|m| m.as_str()).unwrap_or_default();
    let normalized: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    let hart = normalized.parse::<u32>().map_err(|source| {
        RocketError::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })?;
    Ok(Some(hart))
}

fn rocket_log_line_is_pending(text: &str) -> bool {
    static PENDING_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\bpending\s*=\s*1\b").unwrap());

    text.contains("0xXXXXXXXXXXXXXXXX") || PENDING_RE.is_match(text)
}

fn parse_legacy_token_from_capture(
    cap: &regex::Captures<'_>,
    line: &str,
) -> Result<u32, RocketError> {
    let token_str = cap
        .name("token")
        .ok_or_else(|| {
            RocketError::from(LogParseError::MissingCaptureGroup {
                group: "token".to_string(),
                line: line.to_string(),
            })
        })?
        .as_str();
    token_str.parse().map_err(|e| {
        RocketError::from(ParseError::IntParseError {
            value: token_str.to_string(),
            source: e,
        })
    })
}

fn resolve_log_token(legacy_token: u32, text: &str) -> Result<u32, RocketError> {
    Ok(parse_explicit_hart_from_text(text)?.unwrap_or(legacy_token))
}

fn normalize_rocket_cx_line(line: &str) -> String {
    static PADDED_VALUE_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"=\s+([0-9])").expect("valid padded CXTRACE regex"));
    PADDED_VALUE_RE.replace_all(line.trim(), "=$1").into_owned()
}

fn malformed_rocket_v2(line: &str, detail: impl AsRef<str>) -> RocketError {
    RocketError::from(LogParseError::InvalidLineFormat {
        line: format!("malformed Rocket CXTRACE v2 ({}): {line}", detail.as_ref()),
    })
}

fn rocket_cx_required<'a>(
    fields: &'a HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<&'a str, RocketError> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| malformed_rocket_v2(line, format!("missing {key}")))
}

fn rocket_cx_dec_u64(
    fields: &HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<u64, RocketError> {
    let raw = rocket_cx_required(fields, key, line)?;
    raw.parse::<u64>()
        .map_err(|_| malformed_rocket_v2(line, format!("invalid decimal {key}={raw}")))
}

fn rocket_cx_dec_u32(
    fields: &HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<u32, RocketError> {
    let value = rocket_cx_dec_u64(fields, key, line)?;
    u32::try_from(value)
        .map_err(|_| malformed_rocket_v2(line, format!("{key} does not fit u32: {value}")))
}

fn rocket_cx_hex_u64(raw: &str, line: &str, key: &str) -> Result<u64, RocketError> {
    let digits = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(digits, 16)
        .map_err(|_| malformed_rocket_v2(line, format!("invalid hexadecimal {key}={raw}")))
}

#[derive(Default)]
struct RocketV2Parser {
    trace: RocketV2Trace,
    header_seen: bool,
    seen_tokens: HashSet<(u32, u64)>,
    next_term_seq: HashMap<u32, u64>,
    next_instret_seq: HashMap<u32, u64>,
    total_terminals_seen: usize,
    expected_pcs_by_hart: Option<HashMap<u32, HashSet<u64>>>,
    trace_eligible_tokens: HashSet<(u32, u64)>,
    pending_register_writes: HashMap<(u32, u64), Vec<RocketV2RegisterWrite>>,
    pending_memory_writes: HashMap<(u32, u64), Vec<RocketV2MemoryWrite>>,
    completion_tohost_addr: Option<u64>,
    completion_tohost_width: Option<usize>,
    completion_roi_end_pcs: BTreeMap<u32, u64>,
    completion_roi_end_harts: HashSet<u32>,
    completion_tohost_candidates: HashMap<(u32, u64), (u64, usize)>,
    recent_arch_commits: HashMap<u32, VecDeque<u64>>,
    completion_tohost_write: Option<(u32, u64, usize)>,
}

impl RocketV2Parser {
    fn configure_elf_scope(
        &mut self,
        elf_pcs: &HashSet<u64>,
        tracers: &BTreeMap<u32, Tracer>,
        executable_path: &Path,
        disassembly_path: &Path,
        isa_base: ISABase,
    ) -> Result<(), RocketError> {
        if elf_pcs.is_empty() {
            return Err(RocketError::BuildElfError(
                "Rocket final ELF contains no disassembled instruction PCs".to_string(),
            ));
        }
        self.expected_pcs_by_hart = Some(
            tracers
                .keys()
                .map(|hart| (*hart, elf_pcs.clone()))
                .collect(),
        );

        if tracers.len() > 1 {
            if tracers.len() != 2 {
                return Err(RocketError::BuildElfError(format!(
                    "Rocket executor supports exactly two harts, got {}",
                    tracers.len()
                )));
            }
            if !tracers.contains_key(&0) || !tracers.contains_key(&1) {
                return Err(RocketError::BuildElfError(
                    "Rocket dual-hart execution requires tracer records for harts 0 and 1"
                        .to_string(),
                ));
            }
            const ROI_END_SYMBOLS: &[&str] = &["cx_roi_end_h0", "cx_roi_end_h1"];
            let symbols = dump_symbol_addrs(disassembly_path, ROI_END_SYMBOLS)?;
            self.completion_tohost_addr = elf_symbol_addrs(executable_path, &["tohost"])?
                .get("tohost")
                .copied();
            self.completion_tohost_width = Some(match isa_base {
                ISABase::Rv32 => 4,
                ISABase::Rv64 => 8,
            });
            for hart in [0, 1] {
                let symbol = if hart == 0 {
                    "cx_roi_end_h0"
                } else {
                    "cx_roi_end_h1"
                };
                let pc = symbols.get(symbol).copied().ok_or_else(|| {
                    RocketError::BuildElfError(format!(
                        "Rocket final ELF is missing completion symbol {symbol}"
                    ))
                })?;
                self.completion_roi_end_pcs.insert(hart, pc);
            }
            if self.completion_tohost_addr.is_none() {
                return Err(RocketError::BuildElfError(
                    "Rocket final ELF is missing completion symbol tohost".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn completion_result(&self) -> Option<Result<(), String>> {
        let (hart, value, size) = self.completion_tohost_write?;
        if hart != 0 {
            return Some(Err(format!(
                "Rocket hart {hart} wrote completion value 0x{value:x} to tohost"
            )));
        }
        if self.completion_tohost_width != Some(size) {
            return Some(Err(format!(
                "Rocket tohost write used {size} bytes; expected {}",
                self.completion_tohost_width.unwrap_or_default()
            )));
        }
        if value != 1 {
            return Some(Err(format!(
                "Rocket harness reported failure through tohost value 0x{value:x}"
            )));
        }
        if self.completion_roi_end_harts.len() != self.completion_roi_end_pcs.len() {
            return Some(Err(format!(
                "Rocket wrote tohost=1 before both harts retired their ROI end markers: observed {:?}",
                self.completion_roi_end_harts
            )));
        }
        Some(Ok(()))
    }

    fn consume(&mut self, raw_line: &str) -> Result<bool, RocketError> {
        let Some(offset) = raw_line.find("CXTRACE") else {
            return Ok(false);
        };
        let line = normalize_rocket_cx_line(&raw_line[offset..]);
        if line.starts_with("CXTRACE_HEADER ") {
            let fields = line
                .split_whitespace()
                .skip(1)
                .filter_map(|word| word.split_once('='))
                .collect::<HashMap<_, _>>();
            let expected = [
                ("v", "2"),
                ("cycle_domain", "core_ref_clk"),
                ("cycle_base", "first_post_reset_posedge_is_1"),
                ("interval", "inclusive"),
                ("start_kind", "backend_alloc"),
                ("end_kind", "arch_commit_or_precise_trap"),
                ("core", "Rocket"),
            ];
            for (key, value) in expected {
                if rocket_cx_required(&fields, key, &line)? != value {
                    return Err(malformed_rocket_v2(&line, format!("unexpected {key}")));
                }
            }
            for key in ["harts", "isa", "build_config"] {
                let _ = rocket_cx_required(&fields, key, &line)?;
            }
            self.header_seen = true;
            return Ok(true);
        }
        if !line.starts_with("CXTRACE ") {
            return Ok(false);
        }
        let fields = line
            .split_whitespace()
            .skip(1)
            .filter_map(|word| word.split_once('='))
            .collect::<HashMap<_, _>>();
        if fields.get("v").copied() != Some("2") {
            return Err(malformed_rocket_v2(&line, "wrong version"));
        }
        if rocket_cx_required(&fields, "core", &line)? != "Rocket" {
            return Err(malformed_rocket_v2(&line, "wrong core"));
        }
        match rocket_cx_required(&fields, "event", &line)? {
            "inst_terminal" => self.consume_terminal(&fields, &line)?,
            "writeback" => {
                let hart = rocket_cx_dec_u32(&fields, "hart", &line)?;
                let token = rocket_cx_dec_u64(&fields, "token", &line)?;
                let rd = rocket_cx_dec_u32(&fields, "rd", &line)?;
                let kind = rocket_cx_required(&fields, "rd_kind", &line)?;
                if !matches!(kind, "x" | "f") {
                    return Err(malformed_rocket_v2(&line, "invalid rd_kind"));
                }
                if kind == "x" && rd == 0 {
                    return Ok(true);
                }
                let value = rocket_cx_hex_u64(
                    rocket_cx_required(&fields, "value", &line)?,
                    &line,
                    "value",
                )?;
                let key = (hart, token);
                if self.trace_eligible_tokens.contains(&key) {
                    self.trace.register_writes.entry(key).or_default().push(
                        RocketV2RegisterWrite {
                            name: format!("{kind}{rd}"),
                            value,
                        },
                    );
                } else if !self.seen_tokens.contains(&key) {
                    self.pending_register_writes.entry(key).or_default().push(
                        RocketV2RegisterWrite {
                            name: format!("{kind}{rd}"),
                            value,
                        },
                    );
                }
            }
            "arch_store" => {
                let hart = rocket_cx_dec_u32(&fields, "hart", &line)?;
                let token = rocket_cx_dec_u64(&fields, "token", &line)?;
                let addr =
                    rocket_cx_hex_u64(rocket_cx_required(&fields, "addr", &line)?, &line, "addr")?;
                let value =
                    rocket_cx_hex_u64(rocket_cx_required(&fields, "data", &line)?, &line, "data")?;
                let size = usize::try_from(rocket_cx_dec_u64(&fields, "size", &line)?)
                    .map_err(|_| malformed_rocket_v2(&line, "size does not fit usize"))?;
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return Err(malformed_rocket_v2(&line, "invalid store size"));
                }
                if self.completion_tohost_addr == Some(addr) && value != 0 {
                    let key = (hart, token);
                    if self
                        .recent_arch_commits
                        .get(&hart)
                        .is_some_and(|recent| recent.contains(&token))
                    {
                        self.completion_tohost_write = Some((hart, value, size));
                    } else {
                        self.completion_tohost_candidates.insert(key, (value, size));
                    }
                }
                let key = (hart, token);
                if self.trace_eligible_tokens.contains(&key) {
                    self.trace
                        .memory_writes
                        .entry(key)
                        .or_default()
                        .push(RocketV2MemoryWrite { addr, value, size });
                } else if !self.seen_tokens.contains(&key) {
                    self.pending_memory_writes
                        .entry(key)
                        .or_default()
                        .push(RocketV2MemoryWrite { addr, value, size });
                }
            }
            "interrupt" => {
                for forbidden in [
                    "token",
                    "term_seq",
                    "instret_seq",
                    "start_cycle",
                    "end_cycle",
                ] {
                    if fields.contains_key(forbidden) {
                        return Err(malformed_rocket_v2(
                            &line,
                            format!("interrupt contains {forbidden}"),
                        ));
                    }
                }
            }
            _ => {}
        }
        Ok(true)
    }

    fn consume_terminal(
        &mut self,
        fields: &HashMap<&str, &str>,
        line: &str,
    ) -> Result<(), RocketError> {
        if rocket_cx_required(fields, "start_kind", line)? != "backend_alloc" {
            return Err(malformed_rocket_v2(line, "wrong start_kind"));
        }
        let hart = rocket_cx_dec_u32(fields, "hart", line)?;
        let token = rocket_cx_dec_u64(fields, "token", line)?;
        let term_seq = rocket_cx_dec_u64(fields, "term_seq", line)?;
        let commit_slot = rocket_cx_dec_u32(fields, "commit_slot", line)?;
        let pc = rocket_cx_hex_u64(rocket_cx_required(fields, "pc", line)?, line, "pc")?;
        let insn = rocket_cx_hex_u64(rocket_cx_required(fields, "insn", line)?, line, "insn")?;
        let insn_len = rocket_cx_dec_u32(fields, "insn_len", line)?;
        let start = rocket_cx_dec_u64(fields, "start_cycle", line)?;
        let end = rocket_cx_dec_u64(fields, "end_cycle", line)?;
        let span = rocket_cx_dec_u64(fields, "span", line)?;
        let retired = rocket_cx_dec_u32(fields, "retired", line)?;
        let trap = rocket_cx_dec_u32(fields, "trap", line)?;
        let _privilege = rocket_cx_dec_u32(fields, "priv", line)?;
        let terminal_kind = match rocket_cx_required(fields, "end_kind", line)? {
            "arch_commit" if retired == 1 && trap == 0 => InstructionTerminalKind::ArchCommit,
            "precise_trap" if retired == 0 && trap == 1 => InstructionTerminalKind::PreciseTrap,
            _ => return Err(malformed_rocket_v2(line, "inconsistent terminal kind")),
        };
        if commit_slot != 0 {
            return Err(malformed_rocket_v2(line, "Rocket commit_slot must be zero"));
        }
        if !matches!(insn_len, 2 | 4) || (insn_len == 2 && insn > 0xffff) {
            return Err(malformed_rocket_v2(line, "invalid instruction width"));
        }
        if insn_len == 4 && insn > u64::from(u32::MAX) {
            return Err(malformed_rocket_v2(
                line,
                "32-bit instruction encoding exceeds 32 bits",
            ));
        }
        if start == 0 || end < start || span != end - start + 1 {
            return Err(malformed_rocket_v2(line, "invalid inclusive interval"));
        }
        if !self.seen_tokens.insert((hart, token)) {
            return Err(malformed_rocket_v2(line, "duplicate hart/token terminal"));
        }
        let expected_term = self.next_term_seq.entry(hart).or_insert(0);
        if term_seq != *expected_term {
            return Err(malformed_rocket_v2(
                line,
                format!("term_seq={term_seq}, expected {}", *expected_term),
            ));
        }
        *expected_term += 1;

        let (instret_seq, cause) = match terminal_kind {
            InstructionTerminalKind::ArchCommit => {
                if rocket_cx_required(fields, "cause", line)? != "none" {
                    return Err(malformed_rocket_v2(line, "normal cause must be none"));
                }
                let logged = rocket_cx_dec_u64(fields, "instret_seq", line)?;
                let expected = self.next_instret_seq.entry(hart).or_insert(0);
                if logged != *expected {
                    return Err(malformed_rocket_v2(
                        line,
                        format!("instret_seq={logged}, expected {}", *expected),
                    ));
                }
                *expected += 1;
                (Some(logged), None)
            }
            InstructionTerminalKind::PreciseTrap => {
                if rocket_cx_required(fields, "instret_seq", line)? != "-" {
                    return Err(malformed_rocket_v2(line, "trap instret_seq must be -"));
                }
                let cause = rocket_cx_dec_u64(fields, "cause", line)?;
                (None, Some(cause))
            }
        };
        self.total_terminals_seen = self.total_terminals_seen.saturating_add(1);
        if terminal_kind == InstructionTerminalKind::ArchCommit
            && self.completion_roi_end_pcs.get(&hart) == Some(&pc)
        {
            self.completion_roi_end_harts.insert(hart);
        }
        if terminal_kind == InstructionTerminalKind::ArchCommit {
            if let Some((value, size)) = self.completion_tohost_candidates.remove(&(hart, token)) {
                self.completion_tohost_write = Some((hart, value, size));
            }
            let recent = self.recent_arch_commits.entry(hart).or_default();
            recent.push_back(token);
            while recent.len() > 16 {
                recent.pop_front();
            }
        }
        let trace_eligible = self
            .expected_pcs_by_hart
            .as_ref()
            .map(|by_hart| by_hart.get(&hart).is_some_and(|pcs| pcs.contains(&pc)))
            .unwrap_or(true);
        if trace_eligible {
            let key = (hart, token);
            self.trace_eligible_tokens.insert(key);
            if let Some(writes) = self.pending_register_writes.remove(&key) {
                self.trace
                    .register_writes
                    .entry(key)
                    .or_default()
                    .extend(writes);
            }
            if let Some(writes) = self.pending_memory_writes.remove(&key) {
                self.trace
                    .memory_writes
                    .entry(key)
                    .or_default()
                    .extend(writes);
            }
            self.trace.terminals.push(RocketV2Terminal {
                hart_id: hart,
                token,
                pc,
                insn,
                insn_len,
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
            });
        } else {
            let key = (hart, token);
            self.pending_register_writes.remove(&key);
            self.pending_memory_writes.remove(&key);
        }
        Ok(())
    }
}

pub fn parse_rocket_log<R: BufRead>(reader: R) -> Result<RocketTrace, RocketError> {
    const XREG_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+x\s*(?P<reg>\d+)\s+(?P<val>0x[0-9a-fA-F]+)";
    static XREG_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(XREG_PATTERN));

    const FREG_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+f\s*(?P<reg>\d+)\s+(?P<val>0x[0-9a-fA-F]+)";
    static FREG_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(FREG_PATTERN));

    const STORE_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\(STORE\)\s+addr=(?P<addr>0x[0-9a-fA-F]+)\s+data=(?P<data>0x[0-9a-fA-F]+)\s+size=(?P<size>\d+)";
    static STORE_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(STORE_PATTERN));

    const EXC_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+EXCEPTION\s+cause=(?P<cause>0x[0-9a-fA-F]+)\s+tval=(?P<tval>0x[0-9a-fA-F]+)";
    static EXC_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(EXC_PATTERN));
    const INST_PATTERN: &str =
        r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)";
    static INST_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(INST_PATTERN));

    let xreg_re = compiled_regex(&XREG_RE, XREG_PATTERN)?;
    let freg_re = compiled_regex(&FREG_RE, FREG_PATTERN)?;
    let store_re = compiled_regex(&STORE_RE, STORE_PATTERN)?;
    let exc_re = compiled_regex(&EXC_RE, EXC_PATTERN)?;
    let inst_re = compiled_regex(&INST_RE, INST_PATTERN)?;

    // Use intermediate HashMaps to ensure uniqueness per log token.
    let mut temp_reg_writes: HashMap<u64, HashMap<(u32, String), LoggedEvent<RegisterWrite>>> =
        HashMap::new();
    let mut temp_mem_writes: HashMap<u64, HashMap<(u32, u64), LoggedEvent<MemoryWrite>>> =
        HashMap::new();
    let mut temp_exceptions: HashMap<u64, HashMap<u32, LoggedEvent<ExceptionEvent>>> =
        HashMap::new();
    let mut instruction_timings: HashMap<u64, Vec<InstructionTrace>> = HashMap::new();
    let mut pending_instruction_observations: HashMap<
        u64,
        HashMap<u32, LoggedEvent<InstructionTrace>>,
    > = HashMap::new();
    // Preserve deterministic event ordering even when the first log token is not a real cycle.
    let mut event_order: u64 = 0;
    let mut v2_parser = RocketV2Parser::default();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if v2_parser.consume(trimmed)? {
            continue;
        }
        if rocket_log_line_is_pending(trimmed) {
            if let Some(cap) = inst_re.captures(trimmed) {
                let token =
                    resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
                event_order = event_order.saturating_add(1);
                let cycle = event_order;
                let timing = parse_instruction_timing_from_text(trimmed)?;

                let pc_str = cap
                    .name("pc")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "pc".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str()
                    .trim_start_matches("0x");
                let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                    RocketError::from(ParseError::HexParseError {
                        value: pc_str.to_string(),
                        source: e,
                    })
                })?;

                insert_unique_trace_event(
                    pending_instruction_observations.entry(pc).or_default(),
                    token,
                    InstructionTrace {
                        token,
                        cycle,
                        pc,
                        timing,
                    },
                    trimmed,
                    "pending instruction observation",
                    format!("token={token}, pc=0x{pc:016x}"),
                    |existing, new| {
                        existing.token == new.token
                            && existing.pc == new.pc
                            && existing.timing.clk_start == new.timing.clk_start
                            && existing.timing.clk_end == new.timing.clk_end
                            && existing.timing.clk_span == new.timing.clk_span
                    },
                )?;
            }
            continue;
        }

        if let Some(cap) = xreg_re.captures(trimmed) {
            let token =
                resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
            event_order = event_order.saturating_add(1);
            let cycle = event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;

            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;

            let reg_str = cap
                .name("reg")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "reg".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let reg: usize = reg_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: reg_str.to_string(),
                    source: e,
                })
            })?;

            let val_str = cap
                .name("val")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "val".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let value = u64::from_str_radix(val_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: val_str.to_string(),
                    source: e,
                })
            })?;

            let register_name = format!("x{reg}");
            insert_unique_trace_event(
                temp_reg_writes.entry(pc).or_default(),
                (token, register_name.clone()),
                RegisterWrite {
                    index: reg as u8,
                    token,
                    cycle,
                    pc,
                    register: register_name.clone(),
                    value,
                    timing,
                },
                trimmed,
                "register write",
                format!("token={token}, pc=0x{pc:016x}, reg={register_name}"),
                |existing, new| {
                    existing.index == new.index
                        && existing.token == new.token
                        && existing.pc == new.pc
                        && existing.register == new.register
                        && existing.value == new.value
                },
            )?;
            continue;
        }

        if let Some(cap) = freg_re.captures(trimmed) {
            let token =
                resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
            event_order = event_order.saturating_add(1);
            let cycle = event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;

            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;
            let reg_str = cap
                .name("reg")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "reg".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let reg: usize = reg_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: reg_str.to_string(),
                    source: e,
                })
            })?;
            let val_str = cap
                .name("val")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "val".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let value = u64::from_str_radix(val_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: val_str.to_string(),
                    source: e,
                })
            })?;

            let register_name = format!("f{reg}");
            insert_unique_trace_event(
                temp_reg_writes.entry(pc).or_default(),
                (token, register_name.clone()),
                RegisterWrite {
                    index: reg as u8,
                    token,
                    cycle,
                    pc,
                    register: register_name.clone(),
                    value,
                    timing,
                },
                trimmed,
                "register write",
                format!("token={token}, pc=0x{pc:016x}, reg={register_name}"),
                |existing, new| {
                    existing.index == new.index
                        && existing.token == new.token
                        && existing.pc == new.pc
                        && existing.register == new.register
                        && existing.value == new.value
                },
            )?;
            continue;
        }

        if let Some(cap) = store_re.captures(trimmed) {
            let token =
                resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
            event_order = event_order.saturating_add(1);
            let cycle = event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;

            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;

            let addr_str = cap
                .name("addr")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "addr".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let addr = u64::from_str_radix(addr_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: addr_str.to_string(),
                    source: e,
                })
            })?;

            let data_str = cap
                .name("data")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "data".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let value = u64::from_str_radix(data_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: data_str.to_string(),
                    source: e,
                })
            })?;

            // Parse size field (log2 encoding: 0=1byte, 1=2bytes, 2=4bytes, 3=8bytes)
            let size_str = cap
                .name("size")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "size".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let size: u8 = size_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: size_str.to_string(),
                    source: e,
                })
            })?;

            insert_unique_trace_event(
                temp_mem_writes.entry(pc).or_default(),
                (token, addr),
                MemoryWrite {
                    token,
                    cycle,
                    pc,
                    address: addr,
                    value,
                    size,
                    timing,
                },
                trimmed,
                "memory write",
                format!("token={token}, pc=0x{pc:016x}, addr=0x{addr:016x}"),
                |existing, new| {
                    existing.token == new.token
                        && existing.pc == new.pc
                        && existing.address == new.address
                        && existing.value == new.value
                        && existing.size == new.size
                },
            )?;
            continue;
        }

        if let Some(cap) = exc_re.captures(trimmed) {
            let token =
                resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
            event_order = event_order.saturating_add(1);
            let cycle = event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;

            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;

            let cause_str = cap
                .name("cause")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "cause".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();

            // 仍然匹配并校验日志中的 tval 字段，但不再存储
            let _ = cap.name("tval").ok_or_else(|| {
                RocketError::from(LogParseError::MissingCaptureGroup {
                    group: "tval".to_string(),
                    line: trimmed.to_string(),
                })
            })?;

            insert_unique_trace_event(
                temp_exceptions.entry(pc).or_default(),
                token,
                ExceptionEvent {
                    token,
                    cause: cause_str.to_string(),
                    cycle,
                    pc,
                    timing,
                },
                trimmed,
                "exception",
                format!("token={token}, pc=0x{pc:016x}"),
                |existing, new| {
                    existing.token == new.token
                        && existing.pc == new.pc
                        && existing.cause == new.cause
                },
            )?;
            continue;
        }

        if let Some(cap) = inst_re.captures(trimmed) {
            let token =
                resolve_log_token(parse_legacy_token_from_capture(&cap, trimmed)?, trimmed)?;
            let timing = parse_instruction_timing_from_text(trimmed)?;
            if !timing.is_recorded() {
                continue;
            }
            event_order = event_order.saturating_add(1);
            let cycle = event_order;

            let pc_str = cap
                .name("pc")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "pc".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .trim_start_matches("0x");
            let pc = u64::from_str_radix(pc_str, 16).map_err(|e| {
                RocketError::from(ParseError::HexParseError {
                    value: pc_str.to_string(),
                    source: e,
                })
            })?;
            instruction_timings
                .entry(pc)
                .or_default()
                .push(InstructionTrace {
                    token,
                    cycle,
                    pc,
                    timing,
                });
        }
    }

    // Convert intermediate HashMaps to final Vec format
    let register_writes: HashMap<u64, Vec<RegisterWrite>> = temp_reg_writes
        .into_iter()
        .map(|(pc, reg_map)| {
            (
                pc,
                reg_map.into_values().map(|logged| logged.event).collect(),
            )
        })
        .collect();

    let memory_writes: HashMap<u64, Vec<MemoryWrite>> = temp_mem_writes
        .into_iter()
        .map(|(pc, mem_map)| {
            (
                pc,
                mem_map.into_values().map(|logged| logged.event).collect(),
            )
        })
        .collect();

    let exceptions: HashMap<u64, HashMap<u32, ExceptionEvent>> = temp_exceptions
        .into_iter()
        .map(|(pc, exception_map)| {
            (
                pc,
                exception_map
                    .into_iter()
                    .map(|(token, logged)| (token, logged.event))
                    .collect(),
            )
        })
        .collect();

    for (pc, pending_map) in pending_instruction_observations {
        for (token, logged) in pending_map {
            let has_concrete_observation = register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .any(|write| write.token == token)
                || memory_writes
                    .get(&pc)
                    .into_iter()
                    .flat_map(|writes| writes.iter())
                    .any(|write| write.token == token)
                || exceptions
                    .get(&pc)
                    .into_iter()
                    .flat_map(|events| events.values())
                    .any(|event| event.token == token)
                || instruction_timings
                    .get(&pc)
                    .into_iter()
                    .flat_map(|entries| entries.iter())
                    .any(|entry| entry.token == token);
            if !has_concrete_observation {
                instruction_timings
                    .entry(pc)
                    .or_default()
                    .push(logged.event);
            }
        }
    }

    let total_reg_writes: usize = register_writes.values().map(|v| v.len()).sum();
    let total_mem_writes: usize = memory_writes.values().map(|v| v.len()).sum();
    let total_exceptions: usize = exceptions.values().map(|v| v.len()).sum();
    let total_timing_records: usize = instruction_timings.values().map(|v| v.len()).sum();

    debug!(
        "Rocket trace parsed: {} PCs with register writes (total {}), {} PCs with memory writes (total {}), {} PCs with exceptions, {} PCs with timing-only entries (total {})",
        register_writes.len(),
        total_reg_writes,
        memory_writes.len(),
        total_mem_writes,
        total_exceptions,
        instruction_timings.len(),
        total_timing_records
    );

    if !v2_parser.trace.terminals.is_empty() && !v2_parser.header_seen {
        return Err(malformed_rocket_v2(
            "<header>",
            "terminal records require CXTRACE_HEADER",
        ));
    }

    Ok(RocketTrace {
        register_writes,
        memory_writes,
        exceptions,
        instruction_timings,
        v2: v2_parser.trace,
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
) -> Result<&'a Regex, RocketError> {
    lazy.as_ref().map_err(|err| {
        RocketError::from(LogParseError::RegexCompilationFailed {
            pattern: pattern.to_string(),
            source: err.clone(),
        })
    })
}

fn parse_trace_from_result(run_result: &RocketRunResult) -> Result<RocketTrace, RocketError> {
    let trace = parse_trace_from_path(&run_result.stderr_path)?;

    if !trace_has_content(&trace) {
        return Err(RocketError::BuildElfError(
            "Rocket log contained no trace data".to_string(),
        ));
    }

    Ok(trace)
}

fn parse_trace_from_path(path: &Path) -> Result<RocketTrace, RocketError> {
    let file = fs::File::open(path).map_err(|e| {
        RocketError::from(ProcessError::LogFileOpenFailed {
            path: path.to_path_buf(),
            source: e,
        })
    })?;
    let reader = BufReader::new(file);
    parse_rocket_log(reader)
}

fn collect_dump_pcs(path: &Path) -> Result<HashSet<u64>, RocketError> {
    static PC_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(r"^\s*(?P<pc>[0-9a-fA-F]+):\s"));

    let content = fs::read_to_string(path).map_err(|e| {
        RocketError::from(ProcessError::LogFileOpenFailed {
            path: path.to_path_buf(),
            source: e,
        })
    })?;
    let re = compiled_regex(&PC_RE, r"^\s*(?P<pc>[0-9a-fA-F]+):\s")?;

    let mut out = HashSet::new();
    for line in content.lines() {
        let Some(cap) = re.captures(line) else {
            continue;
        };
        let Some(pc_match) = cap.name("pc") else {
            continue;
        };
        let pc = u64::from_str_radix(pc_match.as_str(), 16).map_err(|source| {
            RocketError::from(ParseError::HexParseError {
                value: pc_match.as_str().to_string(),
                source,
            })
        })?;
        out.insert(pc);
    }
    Ok(out)
}

fn collect_trace_pcs(trace: &RocketTrace) -> HashSet<u64> {
    let mut pcs = trace
        .register_writes
        .keys()
        .chain(trace.memory_writes.keys())
        .chain(trace.exceptions.keys())
        .chain(trace.instruction_timings.keys())
        .copied()
        .collect::<HashSet<_>>();
    pcs.extend(trace.v2.terminals.iter().map(|terminal| terminal.pc));
    pcs
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum PcRegion {
    ProgramDram,
    DebugRom,
    TrapLow,
    Zero,
    OtherLow,
    Other,
}

impl std::fmt::Display for PcRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ProgramDram => "program_dram",
            Self::DebugRom => "debug_rom",
            Self::TrapLow => "trap_low",
            Self::Zero => "zero",
            Self::OtherLow => "other_low",
            Self::Other => "other",
        })
    }
}

fn classify_pc_region(pc: u64) -> PcRegion {
    if pc >= 0x8000_0000 {
        PcRegion::ProgramDram
    } else if (0x800..=0x8ff).contains(&pc) {
        PcRegion::DebugRom
    } else if (0x300..=0x3ff).contains(&pc) {
        PcRegion::TrapLow
    } else if pc == 0 {
        PcRegion::Zero
    } else if pc < 0x1000 {
        PcRegion::OtherLow
    } else {
        PcRegion::Other
    }
}

fn format_region_counts(counts: &HashMap<PcRegion, usize>) -> String {
    let ordered = [
        PcRegion::ProgramDram,
        PcRegion::DebugRom,
        PcRegion::TrapLow,
        PcRegion::Zero,
        PcRegion::OtherLow,
        PcRegion::Other,
    ];

    ordered
        .iter()
        .map(|region| format!("{}:{}", region, counts.get(region).copied().unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(",")
}

fn summarize_trace_pc_regions(trace: &RocketTrace) -> (String, String) {
    let mut unique_counts: HashMap<PcRegion, usize> = HashMap::new();
    for pc in collect_trace_pcs(trace) {
        *unique_counts.entry(classify_pc_region(pc)).or_insert(0) += 1;
    }

    let mut event_counts: HashMap<PcRegion, usize> = HashMap::new();
    for (pc, writes) in &trace.register_writes {
        *event_counts.entry(classify_pc_region(*pc)).or_insert(0) += writes.len();
    }
    for (pc, writes) in &trace.memory_writes {
        *event_counts.entry(classify_pc_region(*pc)).or_insert(0) += writes.len();
    }
    for (pc, exceptions) in &trace.exceptions {
        *event_counts.entry(classify_pc_region(*pc)).or_insert(0) += exceptions.len();
    }

    (
        format_region_counts(&unique_counts),
        format_region_counts(&event_counts),
    )
}

fn emit_per_token_trace_logs(stderr_path: &Path) {
    const MAX_TOKEN_SPLIT_LOG_BYTES: u64 = 64 * 1024 * 1024;
    match fs::metadata(stderr_path) {
        Ok(metadata) if metadata.len() > MAX_TOKEN_SPLIT_LOG_BYTES => {
            warn!(
                "Rocket: skipping per-token trace split for {} ({} bytes exceeds {}-byte diagnostic cap)",
                stderr_path.display(),
                metadata.len(),
                MAX_TOKEN_SPLIT_LOG_BYTES
            );
            return;
        }
        Err(err) => {
            warn!(
                "Rocket: failed to stat stderr log for token split {}: {}",
                stderr_path.display(),
                err
            );
            return;
        }
        Ok(_) => {}
    }
    static LOG_TOKEN_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(r"^\s*(?P<token>\d+)\s+0x[0-9a-fA-F]+\b"));

    let content = match fs::read_to_string(stderr_path) {
        Ok(content) => content,
        Err(err) => {
            warn!(
                "Rocket: failed to read stderr log for token split {}: {}",
                stderr_path.display(),
                err
            );
            return;
        }
    };
    if let Some(run_dir) = stderr_path.parent() {
        let mut cx_trace = String::new();
        for line in content.lines() {
            let Some(offset) = line.find("CXTRACE") else {
                continue;
            };
            cx_trace.push_str(&normalize_rocket_cx_line(&line[offset..]));
            cx_trace.push('\n');
        }
        if !cx_trace.is_empty() {
            let path = run_dir.join("run.cxTrace");
            if let Err(err) = fs::write(&path, cx_trace) {
                warn!("Rocket: failed to write {}: {}", path.display(), err);
            }
        }
    }
    let re = match compiled_regex(&LOG_TOKEN_RE, r"^\s*(?P<token>\d+)\s+0x[0-9a-fA-F]+\b") {
        Ok(re) => re,
        Err(err) => {
            warn!(
                "Rocket: failed to compile token split regex for {}: {}",
                stderr_path.display(),
                err
            );
            return;
        }
    };

    let mut per_token: HashMap<String, String> = HashMap::new();
    for line in content.lines() {
        let Some(cap) = re.captures(line) else {
            continue;
        };
        let Some(token_match) = cap.name("token") else {
            continue;
        };
        if rocket_log_line_is_pending(line) {
            continue;
        }
        let token = match parse_explicit_hart_from_text(line) {
            Ok(Some(hart)) => hart.to_string(),
            Ok(None) => token_match.as_str().to_string(),
            Err(err) => {
                warn!(
                    "Rocket: failed to parse explicit hart from trace line: {}",
                    err
                );
                token_match.as_str().to_string()
            }
        };
        let entry = per_token.entry(token).or_default();
        entry.push_str(line);
        entry.push('\n');
    }

    if per_token.is_empty() {
        return;
    }

    let Some(run_dir) = stderr_path.parent() else {
        return;
    };

    let mut token_entries: Vec<(String, String)> = per_token.into_iter().collect();
    token_entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (idx, (token, lines)) in token_entries.into_iter().enumerate() {
        let token_path = run_dir.join(format!("rocket_trace_token_{token}.log"));
        if let Err(err) = fs::write(&token_path, &lines) {
            warn!(
                "Rocket: failed to write per-token trace {}: {}",
                token_path.display(),
                err
            );
        }

        // Deterministic alias for two-hart style debugging.
        let hart_path = run_dir.join(format!("rocket_trace_hart_{idx}.log"));
        if let Err(err) = fs::write(&hart_path, &lines) {
            warn!(
                "Rocket: failed to write per-hart trace alias {}: {}",
                hart_path.display(),
                err
            );
        }
    }
}

fn summarize_log_token_pc_regions(stderr_path: &Path) -> (String, String) {
    static LOG_PC_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(r"^\s*(?P<token>\d+)\s+0x(?P<pc>[0-9a-fA-F]+)\b"));

    let content = match fs::read_to_string(stderr_path) {
        Ok(content) => content,
        Err(err) => {
            let message = format!("<log-read-error:{}>", err);
            return (message.clone(), message);
        }
    };
    let re = match compiled_regex(&LOG_PC_RE, r"^\s*(?P<token>\d+)\s+0x(?P<pc>[0-9a-fA-F]+)\b") {
        Ok(re) => re,
        Err(err) => {
            let message = format!("<regex-error:{}>", err);
            return (message.clone(), message);
        }
    };

    let mut token_event_counts: HashMap<String, usize> = HashMap::new();
    let mut token_unique_pcs: HashMap<String, HashSet<u64>> = HashMap::new();

    for line in content.lines() {
        let Some(cap) = re.captures(line) else {
            continue;
        };
        if rocket_log_line_is_pending(line) {
            continue;
        }
        let Some(token_match) = cap.name("token") else {
            continue;
        };
        let Some(pc_match) = cap.name("pc") else {
            continue;
        };

        let pc = match u64::from_str_radix(pc_match.as_str(), 16) {
            Ok(pc) => pc,
            Err(err) => {
                let message = format!("<pc-parse-error:{}:{}>", pc_match.as_str(), err);
                return (message.clone(), message);
            }
        };

        let token = match parse_explicit_hart_from_text(line) {
            Ok(Some(hart)) => hart.to_string(),
            Ok(None) => token_match.as_str().to_string(),
            Err(err) => {
                let message = format!("<hart-parse-error:{}>", err);
                return (message.clone(), message);
            }
        };
        *token_event_counts.entry(token.clone()).or_insert(0) += 1;
        token_unique_pcs.entry(token).or_default().insert(pc);
    }

    if token_event_counts.is_empty() {
        return (
            "<no-token-events>".to_string(),
            "<no-token-events>".to_string(),
        );
    }

    let mut tokens: Vec<String> = token_event_counts.keys().cloned().collect();
    tokens.sort();

    let event_summary = tokens
        .iter()
        .map(|token| {
            format!(
                "{}:{}",
                token,
                token_event_counts.get(token).copied().unwrap_or(0)
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let unique_summary = tokens
        .iter()
        .map(|token| {
            let count = token_unique_pcs
                .get(token)
                .map(|set| set.len())
                .unwrap_or(0);
            format!("{}:{}", token, count)
        })
        .collect::<Vec<_>>()
        .join(",");

    (event_summary, unique_summary)
}

fn dump_symbol_addrs(
    path: &Path,
    symbols: &[&'static str],
) -> Result<HashMap<&'static str, u64>, RocketError> {
    let content = fs::read_to_string(path).map_err(|e| {
        RocketError::from(ProcessError::LogFileOpenFailed {
            path: path.to_path_buf(),
            source: e,
        })
    })?;
    parse_symbol_addrs_from_dump(&content, symbols)
}

fn elf_symbol_addrs(
    elf_path: &Path,
    symbols: &[&'static str],
) -> Result<HashMap<&'static str, u64>, RocketError> {
    let output = Command::new("riscv64-unknown-elf-nm")
        .arg("-n")
        .arg(elf_path)
        .output()
        .map_err(|source| {
            RocketError::BuildElfError(format!(
                "failed to run riscv64-unknown-elf-nm for {}: {source}",
                elf_path.display()
            ))
        })?;
    if !output.status.success() {
        return Err(RocketError::BuildElfError(format!(
            "riscv64-unknown-elf-nm failed for {}: {}",
            elf_path.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    let wanted = symbols.iter().copied().collect::<HashSet<_>>();
    let mut resolved = HashMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let mut fields = line.split_whitespace();
        let Some(address) = fields.next() else {
            continue;
        };
        let Some(symbol) = fields.next_back() else {
            continue;
        };
        if !wanted.contains(symbol) {
            continue;
        }
        let address = u64::from_str_radix(address, 16).map_err(|source| {
            RocketError::BuildElfError(format!(
                "invalid nm address {address:?} for symbol {symbol}: {source}"
            ))
        })?;
        let static_symbol = symbols
            .iter()
            .copied()
            .find(|candidate| *candidate == symbol)
            .expect("symbol was checked against wanted set");
        resolved.insert(static_symbol, address);
    }
    Ok(resolved)
}

fn emit_trace_alignment_diagnostics_from_paths(
    disassembly_path: &Path,
    executable_path: &Path,
    stderr_path: &Path,
    trace: &RocketTrace,
) {
    const KEY_SYMS: &[&str] = &[
        "_start",
        "hart0",
        "hart1",
        "hart1_go",
        "hart1_testcase_code",
        "tohost",
    ];

    let dump_pcs = match collect_dump_pcs(disassembly_path) {
        Ok(pcs) => pcs,
        Err(err) => {
            warn!(
                "Rocket diag: failed to parse dump PCs from {}: {}",
                disassembly_path.display(),
                err
            );
            return;
        }
    };

    let trace_pcs = collect_trace_pcs(trace);
    if trace_pcs.is_empty() || dump_pcs.is_empty() {
        return;
    }

    let overlap = trace_pcs.intersection(&dump_pcs).count();
    let overlap_ratio = overlap as f64 / trace_pcs.len() as f64;
    let mut unmatched: Vec<u64> = trace_pcs
        .iter()
        .filter(|pc| !dump_pcs.contains(pc))
        .copied()
        .collect();
    unmatched.sort_unstable();

    let (symbol_info, symbol_hit_info) = match dump_symbol_addrs(disassembly_path, KEY_SYMS) {
        Ok(symbols) => {
            let mut sym_hits: Vec<String> = symbols
                .iter()
                .map(|(k, v)| format!("{k}:{}", if trace_pcs.contains(v) { "hit" } else { "miss" }))
                .collect();
            sym_hits.sort();
            let sym_hit_info = sym_hits.join(",");

            let mut out: Vec<String> = symbols
                .into_iter()
                .map(|(k, v)| format!("{k}=0x{v:016x}"))
                .collect();
            out.sort();
            (out.join(", "), sym_hit_info)
        }
        Err(_) => (
            "<symbol parse failed>".to_string(),
            "<symbol parse failed>".to_string(),
        ),
    };

    let (region_unique, region_events) = summarize_trace_pc_regions(trace);
    let (log_token_events, log_token_unique_pcs) = summarize_log_token_pc_regions(stderr_path);

    let unmatched_preview = unmatched
        .iter()
        .take(8)
        .map(|pc| format!("0x{pc:016x}"))
        .collect::<Vec<_>>()
        .join(", ");

    let diag_line = format!(
        "trace_pcs={} dump_pcs={} overlap={} overlap_pct={:.2} trace_pc_regions_unique=[{}] trace_pc_regions_events=[{}] log_token_events=[{}] log_token_unique_pcs=[{}] key_symbols=[{}] key_symbol_hits=[{}] sample_unmatched=[{}] elf={}",
        trace_pcs.len(),
        dump_pcs.len(),
        overlap,
        overlap_ratio * 100.0,
        region_unique,
        region_events,
        log_token_events,
        log_token_unique_pcs,
        symbol_info,
        symbol_hit_info,
        unmatched_preview,
        executable_path.display()
    );

    if let Some(run_dir) = stderr_path.parent() {
        let diag_path = run_dir.join("rocket_trace_diag.txt");
        if let Err(err) = fs::write(&diag_path, format!("{diag_line}\n")) {
            warn!(
                "Rocket diag: failed to write {}: {}",
                diag_path.display(),
                err
            );
        }
    }

    if overlap_ratio < 0.10 {
        warn!("Rocket diag: trace/dump PC mismatch is high; {}", diag_line);
    } else {
        debug!("Rocket diag: trace/dump PC overlap healthy; {}", diag_line);
    }
}

fn emit_trace_alignment_diagnostics(run_result: &RocketRunResult, trace: &RocketTrace) {
    emit_trace_alignment_diagnostics_from_paths(
        &run_result.build.disassembly_file,
        &run_result.build.executable_file,
        &run_result.stderr_path,
        trace,
    )
}

fn trace_has_content(trace: &RocketTrace) -> bool {
    !trace.v2.terminals.is_empty()
        || !(trace.register_writes.is_empty()
            && trace.memory_writes.is_empty()
            && trace.exceptions.is_empty()
            && trace.instruction_timings.is_empty())
}

impl RocketExecutor {
    pub fn execute<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
    ) -> Result<ExecutionOutput, RocketError> {
        self.execute_with_typed_sequences(run_folder, per_hart, None)
    }

    /// Completed and replay executions must retain the typed source mapping,
    /// just like streaming execution, so pseudo expansions cannot be matched
    /// by an ambiguous textual line.
    pub fn execute_with_typed_sequences<T: AsRef<Path>>(
        &self,
        run_folder: T,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, RocketError> {
        let total_insts: usize = per_hart.iter().map(|(_, lines)| lines.len()).sum();
        info!(
            "Executing Rocket run for {} testcase instructions",
            total_insts
        );

        let run_dir = run_folder.as_ref().to_owned();
        info!("Using Rocket run directory {}", run_dir.display());

        let run_result = self.compile_and_run_with_dir(&run_dir, per_hart)?;
        let hart_count = per_hart.len() as u32;

        let trace = parse_trace_from_result(&run_result)?;
        emit_trace_alignment_diagnostics(&run_result, &trace);

        info!(
            "Rocket run complete: {} register writes, {} memory writes, {} exceptions",
            trace
                .register_writes
                .values()
                .map(|writes| writes.len())
                .sum::<usize>(),
            trace
                .memory_writes
                .values()
                .map(|writes| writes.len())
                .sum::<usize>(),
            trace
                .exceptions
                .values()
                .map(|exceptions| exceptions.len())
                .sum::<usize>()
        );

        let mut perf = extract_perf_metrics_from_rocket_trace(&run_result.stdout);

        let mut per_hart_out = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = rocket_section_labels_for_hart(hart_count, hart_id);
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
                    RocketError::from(ElfError::DumpLoadFailed {
                        path: run_result.build.disassembly_file.clone(),
                        source: e,
                    })
                })?;
            let trace_pc_map = build_trace_pc_map(&tracer, tracer.trace_inst_count())?;
            let selected_token = select_trace_token_for_hart(&trace, hart_id, &trace_pc_map);
            debug!(
                "Rocket: selected trace token {:?} for hart {} across {} mapped PCs",
                selected_token,
                hart_id,
                trace_pc_map.iter().map(|pcs| pcs.len()).sum::<usize>()
            );
            let hart_output = build_execution_output(&trace, hart_id, selected_token, &tracer);
            per_hart_out.insert(hart_id, hart_output);
        }
        if let Err(error) = populate_rocket_roi_metrics(
            &mut perf,
            &per_hart_out,
            &run_result.build.disassembly_file,
        ) {
            perf.notes.push(format!(
                "Rocket architectural trace is available but ROI metrics are unavailable: {error}"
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
    ) -> Result<PreparedExecution, RocketError> {
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;
        let extensions = self.config.resolved_extensions();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(run_dir, &program)?;
        let build = build_elf_with_extensions(&asm_path, &extensions, linker_script())?;
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = rocket_section_labels_for_hart(harts, hart_id);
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
                    RocketError::from(ElfError::DumpLoadFailed {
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
        .map_err(RocketError::BuildElfError)
    }

    fn execute_streaming_inner(
        &self,
        run_dir: &Path,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
        prepared: Option<&PreparedExecution>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<Option<PerfMetrics>, RocketError> {
        self.ensure_work_dir(run_dir)?;
        let harts = per_hart.len() as u32;
        let extensions = self.config.resolved_extensions();
        let program = self.build_program(per_hart)?;
        let asm_path = self.write_program(run_dir, &program)?;
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(RocketError::BuildElfError(
                    "prepared Rocket provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_dir, prepared)
                .map_err(RocketError::BuildElfError)?
        } else {
            build_elf_with_extensions(&asm_path, &extensions, linker_script())?
        };

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = rocket_section_labels_for_hart(harts, hart_id);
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
                    RocketError::from(ElfError::DumpLoadFailed {
                        path: build.disassembly_file.clone(),
                        source,
                    })
                })?;
            tracers.insert(hart_id, tracer);
        }

        let multicore = harts > 1;
        let elf_pcs = collect_dump_pcs(&build.disassembly_file)?;
        let mut v2_parser = RocketV2Parser::default();
        v2_parser.configure_elf_scope(
            &elf_pcs,
            &tracers,
            &build.executable_file,
            &build.disassembly_file,
            self.config.isa_base,
        )?;
        let rocket_path = self.config.rocket_path(multicore)?;
        if !is_command_available(&rocket_path) {
            return Err(RocketError::BinaryNotFound {
                path: rocket_path.display().to_string(),
            });
        }
        let coverage_path = if self.config.coverage_mode.is_enabled() {
            let path = run_dir.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            Some(path)
        } else {
            None
        };
        let mut cmd = Command::new(&rocket_path);
        let mut args = self.config.emulator_args.clone();
        if let Some(ref cov) = coverage_path {
            args.push(format!("+covfile={}", cov.display()));
        }
        cmd.args(&args);
        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;
        cmd.arg(elf_arg);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        debug!("Rocket streaming command line: {}", command_display);

        let mut child = cmd.spawn().map_err(|source| {
            RocketError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Rocket stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture Rocket stderr"))?;
        let stdout_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            BufReader::new(stdout_reader).read_to_end(&mut buffer)?;
            Ok(buffer)
        });
        let (stderr_tx, stderr_rx) =
            std::sync::mpsc::sync_channel::<String>(STREAMING_LOG_QUEUE_CAPACITY);
        let stderr_handle = thread::spawn(move || -> Result<(), io::Error> {
            for line in BufReader::new(stderr_reader).lines() {
                let line = line?;
                // Rocket's legacy `+verbose` stream contains a line for every
                // simulator cycle.  The v2 CXTRACE records are the complete
                // architectural source of truth for this plugin; forwarding
                // the cycle chatter into the incremental differential parser
                // makes it repeatedly rebuild an enormous, irrelevant log.
                // Keep only v2 records in the streaming path.  The ordinary
                // (non-streaming) executor still captures and parses the full
                // legacy stream for older wrapper binaries.
                if !line.contains("CXTRACE") {
                    continue;
                }
                if stderr_tx.send(line).is_err() {
                    break;
                }
            }
            Ok(())
        });

        let timeout = self.config.timeout.map(|limit| {
            if multicore {
                limit.max(ExecutorConfig::MULTICORE_TIMEOUT_FLOOR)
            } else {
                limit
            }
        });
        let mut delta = StreamingOutputDelta::new();
        // Keep the complete filtered v2 stream on disk while retaining only
        // the incremental parser state in memory.  A stalled dual-hart
        // wrapper can emit millions of cycle records before its watchdog
        // fires; storing both the channel backlog and every line in a Vec
        // turns that expected diagnostic path into an avoidable OOM.
        let stderr_path = run_dir.join("rocket_stderr.log");
        let stderr_file = fs::File::create(&stderr_path)?;
        let mut stderr_writer = BufWriter::new(stderr_file);
        let started_at = Instant::now();
        let mut last_progress_at = Some(Instant::now());
        let mut last_stream_terminal_count = 0usize;
        let mut timed_out = None;
        let mut harness_completed = false;
        let mut harness_failure = None;
        let status = loop {
            match stderr_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(line) => {
                    writeln!(stderr_writer, "{line}")?;
                    let terminal_count_before = v2_parser.total_terminals_seen;
                    v2_parser.consume(&line)?;
                    if v2_parser.total_terminals_seen > terminal_count_before {
                        last_progress_at = Some(Instant::now());
                    }
                    match v2_parser.completion_result() {
                        Some(Ok(())) => {
                            // The Rocket simulation wrapper does not stop after
                            // the RAM-resident HTIF marker. Both generated hart
                            // regions and the success marker are committed here,
                            // so this is the harness's architectural completion
                            // boundary rather than a timeout or truncated test.
                            harness_completed = true;
                            let _ = kill_child_process_group(&mut child);
                            break child.wait()?;
                        }
                        Some(Err(message)) => {
                            harness_failure = Some(message);
                            let _ = kill_child_process_group(&mut child);
                            break child.wait()?;
                        }
                        None => {}
                    }
                    let terminal_count = v2_parser.trace.terminals.len();
                    let terminal_advanced = terminal_count > last_stream_terminal_count;
                    let snapshot_due = terminal_advanced
                        && (terminal_count <= STREAMING_TERMINAL_WARMUP
                            || terminal_count.saturating_sub(last_stream_terminal_count)
                                >= STREAMING_TERMINAL_BATCH);
                    if snapshot_due {
                        last_progress_at = Some(Instant::now());
                        last_stream_terminal_count = terminal_count;
                        let trace = RocketTrace {
                            v2: v2_parser.trace.clone(),
                            ..RocketTrace::default()
                        };
                        let ready = streaming_snapshot_from_rocket_trace(&trace, &tracers, false)?;
                        let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
                        if !keep_going {
                            drop(stderr_rx);
                            let _ = kill_child_process_group(&mut child);
                            let _ = child.wait();
                            let _ = join_rocket_stdout(stdout_handle)?;
                            let _ = join_rocket_stderr(stderr_handle)?;
                            stderr_writer.flush()?;
                            return Ok(None);
                        }
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
            }

            if let Some(exit_status) = child.try_wait()? {
                break exit_status;
            }
            if let Some(limit) = timeout
                && (started_at.elapsed() >= limit
                    || last_progress_at.is_some_and(|last| last.elapsed() >= limit))
            {
                timed_out = Some(limit);
                let _ = kill_child_process_group(&mut child);
                break child.wait()?;
            }
        };

        // A bounded reader may still hold lines after the child exits or is
        // killed by the timeout path.  Drain them before joining so it cannot
        // remain blocked on a full channel.
        while let Ok(line) = stderr_rx.recv() {
            writeln!(stderr_writer, "{line}")?;
            v2_parser.consume(&line)?;
        }

        let stdout_bytes = join_rocket_stdout(stdout_handle)?;
        join_rocket_stderr(stderr_handle)?;
        let stdout_path = run_dir.join("rocket_stdout.log");
        stderr_writer.flush()?;
        write_binary_file(&stdout_path, &stdout_bytes).map_err(|source| {
            RocketError::from(ProcessError::FileWriteFailed {
                path: stdout_path.clone(),
                source,
            })
        })?;
        emit_per_token_trace_logs(&stderr_path);

        if let Some(message) = harness_failure {
            return Err(RocketError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: format!("{message}\ntrace: {}", stderr_path.display()),
            }));
        }
        if let Some(limit) = timed_out {
            return Err(RocketError::from(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }
        if !harness_completed && !status.success() {
            if let Ok(trace) = parse_rocket_log(BufReader::new(fs::File::open(&stderr_path)?))
                && trace_has_content(&trace)
            {
                emit_trace_alignment_diagnostics_from_paths(
                    &build.disassembly_file,
                    &build.executable_file,
                    &stderr_path,
                    &trace,
                );
            }
            return Err(RocketError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: fs::read_to_string(&stderr_path)?,
            }));
        }

        if let Some(cov_path) = coverage_path.as_ref() {
            if !cov_path.exists() {
                return Err(RocketError::from(ProcessError::ProcessFailed {
                    command: command_display.clone(),
                    stderr: format!(
                        "coverage enabled but coverage file is missing: {}",
                        cov_path.display()
                    ),
                }));
            }
            let summary =
                riscv_fuzz_toolchain::coverage::parse_verilator_dat(cov_path).map_err(|err| {
                    RocketError::from(ProcessError::ProcessFailed {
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

        // The streaming parser has consumed the complete filtered v2 log,
        // including lines drained after process exit.  Reusing that state
        // avoids reparsing a potentially hundreds-of-megabytes trace and
        // briefly holding two full copies of every terminal/writeback.
        let trace = RocketTrace {
            v2: v2_parser.trace,
            ..RocketTrace::default()
        };
        if multicore && !harness_completed {
            return Err(RocketError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: format!(
                    "Rocket process exited without a committed dual-hart tohost=1 completion after both ROI end markers; trace: {}",
                    stderr_path.display()
                ),
            }));
        }
        if !trace_has_content(&trace) {
            return Err(RocketError::BuildElfError(
                "Rocket log contained no trace data".to_string(),
            ));
        }
        let ready = streaming_snapshot_from_rocket_trace(&trace, &tracers, true)?;
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let mut perf = extract_perf_metrics_from_rocket_trace(&stdout);
        if let Err(error) = populate_rocket_roi_metrics(&mut perf, &ready, &build.disassembly_file)
        {
            perf.notes.push(format!(
                "Rocket architectural trace is available but ROI metrics are unavailable: {error}"
            ));
        }
        Ok(Some(perf))
    }
}

fn streaming_snapshot_from_rocket_trace(
    trace: &RocketTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> Result<BTreeMap<u32, HartExecutionOutput>, RocketError> {
    let mut per_hart = BTreeMap::new();
    let mut stable_before_cycle_by_hart = BTreeMap::new();
    for (hart_id, tracer) in tracers {
        let trace_pc_map = build_trace_pc_map(tracer, tracer.trace_inst_count())?;
        let selected_token = select_trace_token_for_hart(trace, *hart_id, &trace_pc_map);
        let stable_before_cycle = selected_token
            .and_then(|token| stable_before_cycle_for_token(trace, token))
            .or_else(|| trace.max_cycle());
        let hart_output = build_execution_output(trace, *hart_id, selected_token, tracer);
        per_hart.insert(*hart_id, hart_output);
        stable_before_cycle_by_hart.insert(*hart_id, stable_before_cycle);
    }
    Ok(if final_snapshot {
        per_hart
    } else {
        let mut ready = filter_per_hart_output_for_streaming_by_tracer(
            &per_hart,
            tracers,
            &stable_before_cycle_by_hart,
            false,
        );
        for hart_output in ready.values_mut() {
            hart_output
                .instructions
                .retain(|instruction| instruction.trace_inst_id.is_some());
        }
        ready
    })
}

fn join_rocket_stdout(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
) -> Result<Vec<u8>, RocketError> {
    handle
        .join()
        .map_err(|_| RocketError::from(io::Error::other("Rocket stdout reader panicked")))?
        .map_err(RocketError::from)
}

fn join_rocket_stderr(
    handle: thread::JoinHandle<Result<(), io::Error>>,
) -> Result<(), RocketError> {
    handle
        .join()
        .map_err(|_| RocketError::from(io::Error::other("Rocket stderr reader panicked")))?
        .map_err(RocketError::from)
}

fn extract_perf_metrics_from_rocket_trace(stdout: &str) -> PerfMetrics {
    PerfMetrics {
        global_cycles: parse_global_cycles_from_text(stdout),
        ..Default::default()
    }
}

fn populate_rocket_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), RocketError> {
    for (&hart_id, output) in per_hart {
        let begin_symbol = format!("cx_roi_begin_h{hart_id}");
        let end_symbol = format!("cx_roi_end_h{hart_id}");
        let begin_pc =
            disassembly_symbol_address(disassembly_path, &begin_symbol)?.ok_or_else(|| {
                RocketError::BuildElfError(format!(
                    "Rocket disassembly is missing ROI symbol {begin_symbol}"
                ))
            })?;
        let end_pc =
            disassembly_symbol_address(disassembly_path, &end_symbol)?.ok_or_else(|| {
                RocketError::BuildElfError(format!(
                    "Rocket disassembly is missing ROI symbol {end_symbol}"
                ))
            })?;
        let roi = HartPerfMetrics::measure_roi(output, begin_pc, end_pc).map_err(|error| {
            RocketError::BuildElfError(format!(
                "Rocket hart {hart_id} ROI measurement failed: {error}"
            ))
        })?;
        perf.per_hart.insert(hart_id, roi);
    }
    Ok(())
}

fn token_matches(selected_token: Option<u32>, token: u32) -> bool {
    selected_token
        .map(|selected| selected == token)
        .unwrap_or(true)
}

fn select_ranked_trace_token(
    scores: HashMap<u32, usize>,
    selection_scope: &'static str,
) -> Option<u32> {
    let mut ranked: Vec<(u32, usize)> = scores.into_iter().collect();
    ranked.sort_unstable_by(|(left_token, left_score), (right_token, right_score)| {
        right_score
            .cmp(left_score)
            .then_with(|| left_token.cmp(right_token))
    });

    let (selected_token, selected_score) = ranked.first().copied()?;

    let tied_tokens = ranked
        .iter()
        .take_while(|(_, score)| *score == selected_score)
        .map(|(token, _)| *token)
        .collect::<Vec<_>>();
    if tied_tokens.len() > 1 {
        debug!(
            "Rocket: falling back to trace token {} for {} with shared score {} across {:?}",
            selected_token, selection_scope, selected_score, tied_tokens
        );
    }

    Some(selected_token)
}

fn collect_observed_pcs_for_token(trace: &RocketTrace, selected_token: u32) -> Vec<u64> {
    let mut observed_pcs = HashSet::new();

    for (&pc, writes) in &trace.register_writes {
        if writes
            .iter()
            .any(|write| token_matches(Some(selected_token), write.token))
        {
            observed_pcs.insert(pc);
        }
    }

    for (&pc, writes) in &trace.memory_writes {
        if writes
            .iter()
            .any(|write| token_matches(Some(selected_token), write.token))
        {
            observed_pcs.insert(pc);
        }
    }

    for (&pc, exceptions) in &trace.exceptions {
        if exceptions
            .values()
            .any(|event| token_matches(Some(selected_token), event.token))
        {
            observed_pcs.insert(pc);
        }
    }

    for (&pc, entries) in &trace.instruction_timings {
        if entries
            .iter()
            .any(|entry| token_matches(Some(selected_token), entry.token))
        {
            observed_pcs.insert(pc);
        }
    }

    let mut observed_pcs = observed_pcs.into_iter().collect::<Vec<_>>();
    observed_pcs.sort_unstable();
    observed_pcs
}

fn stable_before_cycle_for_token(trace: &RocketTrace, selected_token: u32) -> Option<u64> {
    let mut stable = None;

    for writes in trace.register_writes.values() {
        for write in writes {
            if token_matches(Some(selected_token), write.token) {
                stable = stable.max(write.timing.clk_start.or(write.timing.clk_end));
            }
        }
    }

    for writes in trace.memory_writes.values() {
        for write in writes {
            if token_matches(Some(selected_token), write.token) {
                stable = stable.max(write.timing.clk_start.or(write.timing.clk_end));
            }
        }
    }

    for exceptions in trace.exceptions.values() {
        for event in exceptions.values() {
            if token_matches(Some(selected_token), event.token) {
                stable = stable.max(event.timing.clk_start.or(event.timing.clk_end));
            }
        }
    }

    for entries in trace.instruction_timings.values() {
        for entry in entries {
            if token_matches(Some(selected_token), entry.token) {
                stable = stable.max(entry.timing.clk_start.or(entry.timing.clk_end));
            }
        }
    }

    stable
}

fn select_trace_token_for_trace_pc_map(
    trace: &RocketTrace,
    trace_pc_map: &[Vec<u64>],
) -> Option<u32> {
    let mut scores: HashMap<u32, usize> = HashMap::new();

    for pcs in trace_pc_map {
        for &pc in pcs {
            if let Some(writes) = trace.register_writes.get(&pc) {
                for write in writes {
                    *scores.entry(write.token).or_insert(0) += 1;
                }
            }

            if let Some(writes) = trace.memory_writes.get(&pc) {
                for write in writes {
                    *scores.entry(write.token).or_insert(0) += 1;
                }
            }

            if let Some(exceptions) = trace.exceptions.get(&pc) {
                for event in exceptions.values() {
                    *scores.entry(event.token).or_insert(0) += 1;
                }
            }

            if let Some(entries) = trace.instruction_timings.get(&pc) {
                for entry in entries {
                    *scores.entry(entry.token).or_insert(0) += 1;
                }
            }
        }
    }

    select_ranked_trace_token(scores, "source PCs")
}

fn select_trace_token_for_hart(
    trace: &RocketTrace,
    hart_id: u32,
    trace_pc_map: &[Vec<u64>],
) -> Option<u32> {
    let mapped_pc_count: usize = trace_pc_map.iter().map(|pcs| pcs.len()).sum();
    let selected_token = select_trace_token_for_trace_pc_map(trace, trace_pc_map);
    if selected_token.is_none() {
        debug!(
            "Rocket: no trace token matched source PCs for hart {} across {} mapped PCs; refusing cross-hart fallback",
            hart_id, mapped_pc_count
        );
    }
    selected_token
}

/// Build ExecutionOutput from Rocket trace
fn build_v2_execution_output(
    trace: &RocketTrace,
    hart_id: u32,
    tracer: &Tracer,
) -> HartExecutionOutput {
    let mut scoped_term_seq = 0u64;
    let mut scoped_instret_seq = 0u64;
    let records = trace
        .v2
        .terminals
        .iter()
        .filter(|terminal| terminal.hart_id == hart_id)
        .map(|terminal| {
            // The streaming parser intentionally scopes Rocket's boot/debug
            // ROM away from the linked testcase ELF. Keep the original token
            // identity and event order, while making the scoped sequence
            // contiguous for the shared execution-output contract.
            let mut timing = terminal.timing.clone();
            timing.term_seq = Some(scoped_term_seq);
            scoped_term_seq = scoped_term_seq.saturating_add(1);
            timing.instret_seq = if terminal.cause.is_none() {
                let sequence = scoped_instret_seq;
                scoped_instret_seq = scoped_instret_seq.saturating_add(1);
                Some(sequence)
            } else {
                None
            };
            let mut register_writes = trace
                .v2
                .register_writes
                .get(&(hart_id, terminal.token))
                .into_iter()
                .flatten()
                .map(|write| TraitRegisterValue {
                    name: write.name.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            register_writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));
            register_writes
                .dedup_by(|left, right| left.name == right.name && left.value == right.value);

            let mut memory_writes = trace
                .v2
                .memory_writes
                .get(&(hart_id, terminal.token))
                .into_iter()
                .flatten()
                .flat_map(|write| {
                    (0..write.size).map(move |offset| TraitMemValue {
                        addr: write.addr + offset as u64,
                        value: ((write.value >> (offset * 8)) & 0xff) as u8,
                    })
                })
                .collect::<Vec<_>>();
            memory_writes.sort_by_key(|write| write.addr);

            DynamicInstructionRecord {
                pc: terminal.pc,
                exceptions: terminal
                    .cause
                    .map(|cause| vec![ExceptionCause::from_code(cause, format!("0x{cause:x}"))])
                    .unwrap_or_default(),
                register_writes,
                memory_writes,
                timing,
                // Preserve every terminal event, including framework/helper
                // execution outside the ELF. The dynamic tracer binds an
                // event to source only when its actual encoding matches the
                // final ELF at this PC; all other valid encodings remain raw
                // literal framework rows with their original timing identity.
                machine_encoding: Some(InstructionEncoding {
                    word: terminal.insn as u32,
                    size_bytes: terminal.insn_len as u8,
                }),
            }
        });
    build_dynamic_hart_execution_output(tracer, hart_id, records)
}

fn build_execution_output(
    trace: &RocketTrace,
    hart_id: u32,
    selected_token: Option<u32>,
    tracer: &Tracer,
) -> HartExecutionOutput {
    if !trace.v2.terminals.is_empty() {
        return build_v2_execution_output(trace, hart_id, tracer);
    }
    let observed_pcs = match selected_token {
        Some(selected_token) => collect_observed_pcs_for_token(trace, selected_token),
        None => trace
            .register_writes
            .keys()
            .chain(trace.memory_writes.keys())
            .chain(trace.exceptions.keys())
            .chain(trace.instruction_timings.keys())
            .copied()
            .collect::<Vec<_>>(),
    };

    build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut regs = trace
                .register_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .filter(|write| token_matches(selected_token, write.token))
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
            let mut mems = trace
                .memory_writes
                .get(&pc)
                .into_iter()
                .flat_map(|writes| writes.iter())
                .filter(|write| token_matches(selected_token, write.token))
                .flat_map(store_bytes_from_write)
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            let mut exception_opt: Option<(u64, u64, &ExceptionEvent)> = None;
            if let Some(exceptions) = trace.exceptions.get(&pc) {
                for event in exceptions.values() {
                    if !token_matches(selected_token, event.token) {
                        continue;
                    }
                    let is_interrupt = if let Some(cause_str) = event.cause.strip_prefix("0x") {
                        if let Ok(cause_val) = u64::from_str_radix(cause_str, 16) {
                            (cause_val & (1u64 << 63)) != 0
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !is_interrupt
                        && exception_opt
                            .as_ref()
                            .map(|(existing_pc, existing_cycle, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && event.cycle >= *existing_cycle)
                            })
                            .unwrap_or(true)
                    {
                        exception_opt = Some((pc, event.cycle, event));
                    }
                }
            }
            exception_opt
                .map(|(_, _, event)| {
                    vec![
                        parse_hex_cause(&event.cause)
                            .map(|code| ExceptionCause::from_code(code, event.cause.clone()))
                            .unwrap_or_else(|| {
                                warn!(
                                    "Rocket: unknown exception cause '{}' at PC 0x{:x}",
                                    event.cause, event.pc
                                );
                                ExceptionCause::unknown(event.cause.clone())
                            }),
                    ]
                })
                .unwrap_or_default()
        },
        |pc| {
            let mut timing_opt: Option<(u64, u64, InstructionTiming)> = None;
            if let Some(writes) = trace.register_writes.get(&pc) {
                for write in writes {
                    if !token_matches(selected_token, write.token) {
                        continue;
                    }
                    if write.timing.is_recorded()
                        && timing_opt
                            .as_ref()
                            .map(|(existing_pc, existing_cycle, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && write.cycle >= *existing_cycle)
                            })
                            .unwrap_or(true)
                    {
                        timing_opt = Some((pc, write.cycle, write.timing.clone()));
                    }
                }
            }
            if let Some(writes) = trace.memory_writes.get(&pc) {
                for write in writes {
                    if !token_matches(selected_token, write.token) {
                        continue;
                    }
                    if write.timing.is_recorded()
                        && timing_opt
                            .as_ref()
                            .map(|(existing_pc, existing_cycle, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && write.cycle >= *existing_cycle)
                            })
                            .unwrap_or(true)
                    {
                        timing_opt = Some((pc, write.cycle, write.timing.clone()));
                    }
                }
            }
            if let Some(exceptions) = trace.exceptions.get(&pc) {
                for event in exceptions.values() {
                    if !token_matches(selected_token, event.token) {
                        continue;
                    }
                    let is_interrupt = if let Some(cause_str) = event.cause.strip_prefix("0x") {
                        if let Ok(cause_val) = u64::from_str_radix(cause_str, 16) {
                            (cause_val & (1u64 << 63)) != 0
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !is_interrupt
                        && event.timing.is_recorded()
                        && timing_opt
                            .as_ref()
                            .map(|(existing_pc, existing_cycle, _)| {
                                pc > *existing_pc
                                    || (pc == *existing_pc && event.cycle >= *existing_cycle)
                            })
                            .unwrap_or(true)
                    {
                        timing_opt = Some((pc, event.cycle, event.timing.clone()));
                    }
                }
            }
            if let Some(entries) = trace.instruction_timings.get(&pc) {
                for entry in entries {
                    if !token_matches(selected_token, entry.token) || !entry.timing.is_recorded() {
                        continue;
                    }
                    if timing_opt
                        .as_ref()
                        .map(|(existing_pc, existing_cycle, _)| {
                            pc > *existing_pc
                                || (pc == *existing_pc && entry.cycle >= *existing_cycle)
                        })
                        .unwrap_or(true)
                    {
                        timing_opt = Some((pc, entry.cycle, entry.timing.clone()));
                    }
                }
            }
            timing_opt.map(|(_, _, timing)| timing).unwrap_or_default()
        },
    )
}

fn parse_hex_cause(value: &str) -> Option<u64> {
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

/// Extract bytes from Rocket STORE based on size field (log2 encoding)
/// Rocket's data field is always 64-bit, size indicates actual write width:
/// size=0: 1 byte (SB), size=1: 2 bytes (SH), size=2: 4 bytes (SW), size=3: 8 bytes (SD)
fn store_bytes_from_write(write: &MemoryWrite) -> Vec<(u64, u8)> {
    // Calculate actual byte count from log2-encoded size: num_bytes = 2^size
    let num_bytes = 1 << write.size;

    // Extract bytes from value (little-endian)
    let mut result = Vec::with_capacity(num_bytes);
    for i in 0..num_bytes {
        let byte = ((write.value >> (i * 8)) & 0xFF) as u8;
        result.push((write.address + i as u64, byte));
    }

    result
}

fn build_trace_pc_map(
    tracer: &Tracer,
    source_inst_count: usize,
) -> Result<Vec<Vec<u64>>, RocketError> {
    let mut result = Vec::with_capacity(source_inst_count);
    for idx in 0..source_inst_count {
        let pcs = tracer
            .get_pcs_for_trace_inst(idx)
            .ok_or(RocketError::NoPcMapping { index: idx })?;

        if pcs.is_empty() {
            return Err(RocketError::NoPcMapping { index: idx });
        }

        result.push(pcs.to_vec());
    }

    Ok(result)
}

fn rocket_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "exit:")],
    }
}
