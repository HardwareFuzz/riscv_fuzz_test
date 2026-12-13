use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read};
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
    asm::{build_asm, linker_script},
    metadata::isa_profiles,
};
use riscv_fuzz_plugin_api::coverage;
use riscv_fuzz_plugin_api::doctor::parse_global_cycles_from_text;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ConfigError, ElfError, ExceptionCause, ExecutionOutput,
    HartExecutionOutput, HartPerfMetrics, ISABase, ImplExecutionError, InstructionTerminalKind,
    InstructionTiming, IsaExtensions, LogParseError, MemValue as TraitMemValue, ParseError,
    PerHartTypedSequences, PerfMetrics, PreparedExecution, ProcessError,
    RegisterValue as TraitRegisterValue,
    TraceInstId, configure_command_process_group, kill_child_process_group,
    typed_sequences_for_hart,
};
use riscv_fuzz_toolchain::build_elf::{ElfBuildResult, build_elf_with_extensions};
use riscv_fuzz_toolchain::error::BuildElfError;
use riscv_fuzz_toolchain::tracer::{
    Tracer, build_raw_hart_execution_output, filter_per_hart_output_for_streaming_by_tracer,
};
use riscv_fuzz_toolchain::write_binary_file;

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];
/// Bound the stderr reader ahead of the streaming parser so a fast BOOM
/// wrapper cannot finish a long trace before callback cancellation propagates.
const STREAMING_LOG_QUEUE_CAPACITY: usize = 64;
const BOOM_DRAMSIM_SYSTEM_ASSET: &str = "boom_dramsim2_system.ini";
const BOOM_DRAMSIM_DDR3_ASSET: &str = "boom_dramsim2_DDR3_micron_64M_8B_x4_sg15.ini";
const BOOM_DRAMSIM_SYSTEM_ENV: &str = "CX_RISCV_CORES_BOOM_DRAMSIM2_SYSTEM_INI";
const BOOM_DRAMSIM_DDR3_ENV: &str = "CX_RISCV_CORES_BOOM_DRAMSIM2_DDR3_MICRON_64M_8B_X4_SG15_INI";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderBinaryKind {
    LegacyWrapper,
    DirectElf,
}

#[derive(Debug)]
struct LaunchPlan {
    binary: PathBuf,
    args: Vec<OsString>,
    coverage_path: Option<PathBuf>,
}

fn parse_symbol_addrs_from_dump(
    dump: &str,
    symbols: &[&str],
) -> Result<HashMap<String, u64>, RocketError> {
    static RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"^(?P<addr>[0-9a-fA-F]+)\s+<(?P<sym>[^>]+)>:\s*$").unwrap());

    let want: HashMap<&str, ()> = symbols.iter().copied().map(|s| (s, ())).collect();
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
        out.insert(sym.to_string(), addr);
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
        "no BOOM trace token matched trace PCs for hart {hart_id} across {mapped_pc_count} mapped PCs"
    )]
    NoTraceTokenMatch {
        hart_id: u32,
        mapped_pc_count: usize,
    },

    #[error(
        "ambiguous BOOM trace token match for hart {hart_id} across {mapped_pc_count} mapped PCs: score {score} tied across tokens {tokens}"
    )]
    AmbiguousTraceTokenMatch {
        hart_id: u32,
        mapped_pc_count: usize,
        score: usize,
        tokens: String,
    },

    #[error("conflicting BOOM trace {kind} for token {token} at pc 0x{pc:x}{detail}: {line}")]
    ConflictingTraceEvent {
        kind: &'static str,
        token: u64,
        pc: u64,
        detail: String,
        line: String,
    },

    #[error("malformed CX Trace V2 record ({detail}): {line}")]
    MalformedCxTraceV2 { detail: String, line: String },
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

fn detect_provider_binary_kind(path: &Path) -> Result<ProviderBinaryKind, RocketError> {
    let bytes = fs::read(path)?;
    if bytes.starts_with(b"#!") {
        return Ok(ProviderBinaryKind::LegacyWrapper);
    }
    if bytes.starts_with(b"\x7fELF") {
        return Ok(ProviderBinaryKind::DirectElf);
    }
    Err(RocketError::BuildElfError(format!(
        "BOOM provider binary has unsupported format: {}",
        path.display()
    )))
}

fn boom_max_cycles_value() -> String {
    env::var("BOOM_MAX_CYCLES").unwrap_or_else(|_| "10000000".to_string())
}

fn resolve_boom_dramsim_dir(binary: &Path, run_dir: &Path) -> Result<PathBuf, RocketError> {
    let parent = binary.parent().unwrap_or_else(|| Path::new("."));
    if let Some(path) = find_upward_dir(
        parent,
        Path::new("generators/testchipip/src/main/resources/dramsim2_ini"),
    ) {
        return Ok(path);
    }
    if let Some(path) = find_upward_dir(
        parent,
        Path::new("cores/boom/generators/testchipip/src/main/resources/dramsim2_ini"),
    ) {
        return Ok(path);
    }

    let system_ini = resolve_boom_dramsim_file(
        binary,
        BOOM_DRAMSIM_SYSTEM_ENV,
        BOOM_DRAMSIM_SYSTEM_ASSET,
        "system.ini",
    )?;
    let ddr3_ini = resolve_boom_dramsim_file(
        binary,
        BOOM_DRAMSIM_DDR3_ENV,
        BOOM_DRAMSIM_DDR3_ASSET,
        "DDR3_micron_64M_8B_x4_sg15.ini",
    )?;
    let dramsim_dir = run_dir.join("boom_dramsim2_ini");
    fs::create_dir_all(&dramsim_dir)?;
    fs::copy(system_ini, dramsim_dir.join("system.ini"))?;
    fs::copy(ddr3_ini, dramsim_dir.join("DDR3_micron_64M_8B_x4_sg15.ini"))?;
    Ok(dramsim_dir)
}

fn resolve_boom_dramsim_file(
    binary: &Path,
    env_var: &str,
    sibling_asset: &str,
    repo_file_name: &str,
) -> Result<PathBuf, RocketError> {
    if let Some(path) = env::var_os(env_var) {
        let candidate = PathBuf::from(path);
        if candidate.is_file() {
            return canonicalize_existing_file(&candidate);
        }
    }

    let parent = binary.parent().unwrap_or_else(|| Path::new("."));
    let sibling = parent.join(sibling_asset);
    if sibling.is_file() {
        return canonicalize_existing_file(&sibling);
    }

    let relative =
        Path::new("generators/testchipip/src/main/resources/dramsim2_ini").join(repo_file_name);
    if let Some(path) = find_upward_file(parent, &relative) {
        return Ok(path);
    }
    let relative = Path::new("cores/boom/generators/testchipip/src/main/resources/dramsim2_ini")
        .join(repo_file_name);
    if let Some(path) = find_upward_file(parent, &relative) {
        return Ok(path);
    }

    Err(RocketError::BuildElfError(format!(
        "missing BOOM DRAMSim runtime support file: {sibling_asset}"
    )))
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

fn find_upward_dir(start: &Path, relative: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join(relative);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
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
fn get_binary_from_env(env_var: &str) -> Result<PathBuf, RocketError> {
    let path = env::var(env_var).map_err(|_| RocketError::EnvVarNotSet {
        var: env_var.to_string(),
    })?;

    if path.is_empty() {
        return Err(RocketError::EnvVarNotSet {
            var: env_var.to_string(),
        });
    }

    let path_buf = PathBuf::from(&path);
    if !path_buf.exists() {
        return Err(RocketError::BinaryNotFound {
            path: path_buf.display().to_string(),
        });
    }

    canonicalize_existing_file(&path_buf)
}

fn canonicalize_existing_file(path: &Path) -> Result<PathBuf, RocketError> {
    if path.is_file() {
        return fs::canonicalize(path).map_err(RocketError::from);
    }
    Err(RocketError::BinaryNotFound {
        path: path.display().to_string(),
    })
}

/// Rocket 日志中的寄存器变化记录
#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub index: u8,
    pub hart_id: Option<u32>,
    pub token: u64,
    pub cycle: u64,
    pub pc: u64,
    pub register: String,
    pub value: u64,
    pub timing: InstructionTiming,
}

/// Rocket 日志中的内存变化记录
#[derive(Debug, Clone, Serialize)]
pub struct MemoryWrite {
    pub hart_id: Option<u32>,
    pub token: u64,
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
    pub hart_id: Option<u32>,
    pub token: u64,
    pub cause: String,
    pub cycle: u64,
    pub pc: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTrace {
    pub hart_id: Option<u32>,
    pub token: u64,
    pub insn: Option<u32>,
    pub cycle: u64,
    pub pc: u64,
    pub timing: InstructionTiming,
}

/// Rocket 日志解析结果
#[derive(Debug, Clone, Serialize, Default)]
pub struct RocketTrace {
    pub register_writes: HashMap<u64, Vec<RegisterWrite>>,
    pub memory_writes: HashMap<u64, Vec<MemoryWrite>>,
    pub exceptions: HashMap<(Option<u32>, u64, u64), ExceptionEvent>,
    pub instruction_timings: HashMap<u64, Vec<InstructionTrace>>,
    pub interrupt_cycles: HashMap<u32, Vec<u64>>,
}

impl RocketTrace {
    fn max_cycle(&self) -> Option<u64> {
        self.instruction_timings
            .values()
            .flat_map(|entries| entries.iter())
            .filter_map(|entry| entry.timing.clk_start.or(entry.timing.clk_end))
            .max()
    }

    fn has_v2_for_hart(&self, hart_id: u32) -> bool {
        self.instruction_timings.values().any(|entries| {
            entries
                .iter()
                .any(|entry| entry.hart_id == Some(hart_id) && entry.timing.is_v2())
        })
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
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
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
        if let Some(ref override_map) = self.extension_override {
            override_map.clone()
        } else {
            isa_profiles().for_isa(self.isa_base).extensions.clone()
        }
    }

    fn boom_path(&self, multicore: bool) -> Result<PathBuf, RocketError> {
        let env_var = match (multicore, self.coverage_mode) {
            (false, coverage::CoverageMode::Off) => "CX_RISCV_CORES_BOOM_RV64FD_1C",
            (false, coverage::CoverageMode::Full) => "CX_RISCV_CORES_BOOM_RV64FD_1C_COV",
            (false, coverage::CoverageMode::Light) => "CX_RISCV_CORES_BOOM_RV64FD_1C_COV_LIGHT",
            (true, coverage::CoverageMode::Off) => "CX_RISCV_CORES_BOOM_RV64FD_2C",
            (true, coverage::CoverageMode::Full) => "CX_RISCV_CORES_BOOM_RV64FD_2C_COV",
            (true, coverage::CoverageMode::Light) => "CX_RISCV_CORES_BOOM_RV64FD_2C_COV_LIGHT",
        };
        get_binary_from_env(env_var)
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

    fn build_launch_plan(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        multicore: bool,
    ) -> Result<LaunchPlan, RocketError> {
        let boom_path = self.config.boom_path(multicore)?;
        if !is_command_available(&boom_path) {
            return Err(RocketError::BinaryNotFound {
                path: boom_path.display().to_string(),
            });
        }

        let coverage_path = if self.config.coverage_mode.is_enabled() {
            let path = run_dir.join("coverage.dat");
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            if path.exists() {
                fs::remove_file(&path)?;
            }
            Some(path)
        } else {
            None
        };

        let elf_arg = resolve_wrapper_elf_path(&build.executable_file, run_dir)?;
        let kind = detect_provider_binary_kind(&boom_path)?;
        let mut args = Vec::new();
        match kind {
            ProviderBinaryKind::LegacyWrapper => {
                args.extend(
                    self.config
                        .emulator_args
                        .iter()
                        .cloned()
                        .map(OsString::from),
                );
                if let Some(ref cov) = coverage_path {
                    args.push(OsString::from(format!("+covfile={}", cov.display())));
                }
                args.push(elf_arg.into_os_string());
            }
            ProviderBinaryKind::DirectElf => {
                let dramsim_dir = resolve_boom_dramsim_dir(&boom_path, run_dir)?;
                args.push(OsString::from("+permissive"));
                args.push(OsString::from("+dramsim"));
                args.push(OsString::from(format!(
                    "+dramsim_ini_dir={}",
                    dramsim_dir.display()
                )));
                args.push(OsString::from(format!(
                    "+max-cycles={}",
                    boom_max_cycles_value()
                )));
                let has_loadmem = self
                    .config
                    .emulator_args
                    .iter()
                    .any(|arg| arg.starts_with("+loadmem="));
                if !has_loadmem {
                    args.push(OsString::from(format!("+loadmem={}", elf_arg.display())));
                }
                args.extend(
                    self.config
                        .emulator_args
                        .iter()
                        .cloned()
                        .map(OsString::from),
                );
                if let Some(ref cov) = coverage_path {
                    args.push(OsString::from(format!("+covfile={}", cov.display())));
                }
                args.push(OsString::from("+permissive-off"));
                args.push(elf_arg.into_os_string());
            }
        }

        Ok(LaunchPlan {
            binary: boom_path,
            args,
            coverage_path,
        })
    }

    fn run_rocket(
        &self,
        run_dir: &Path,
        build: &ElfBuildResult,
        multicore: bool,
    ) -> Result<RocketRunResult, RocketError> {
        let plan = self.build_launch_plan(run_dir, build, multicore)?;

        info!("Launching BOOM emulator: {}", plan.binary.display());

        let coverage_path = plan.coverage_path.clone();

        let mut cmd = Command::new(&plan.binary);
        cmd.args(&plan.args);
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

fn parse_optional_legacy_hart(text: &str) -> Result<Option<u32>, RocketError> {
    static HART_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\bhart\s*[:=]\s*([0-9][0-9_]*)").unwrap());
    let Some(cap) = HART_RE.captures(text) else {
        return Ok(None);
    };
    let raw = cap.get(1).map(|value| value.as_str()).unwrap_or_default();
    let normalized: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    normalized.parse::<u32>().map(Some).map_err(|source| {
        RocketError::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })
}

fn parse_optional_cx_token(text: &str) -> Result<Option<u64>, RocketError> {
    static TOKEN_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\bcx_token\s*[:=]\s*([0-9][0-9_]*)").unwrap());
    let Some(cap) = TOKEN_RE.captures(text) else {
        return Ok(None);
    };
    let raw = cap.get(1).map(|value| value.as_str()).unwrap_or_default();
    let normalized: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    normalized.parse::<u64>().map(Some).map_err(|source| {
        RocketError::from(ParseError::IntParseError {
            value: raw.to_string(),
            source,
        })
    })
}

fn malformed_cxtrace(line: &str, detail: impl Into<String>) -> RocketError {
    RocketError::MalformedCxTraceV2 {
        detail: detail.into(),
        line: line.to_string(),
    }
}

fn required_cx_field<'a>(
    fields: &'a HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<&'a str, RocketError> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| malformed_cxtrace(line, format!("missing {key}")))
}

fn parse_cx_dec_u64(
    fields: &HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<u64, RocketError> {
    let raw = required_cx_field(fields, key, line)?;
    raw.parse::<u64>()
        .map_err(|_| malformed_cxtrace(line, format!("invalid decimal {key}={raw}")))
}

fn parse_cx_dec_u32(
    fields: &HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<u32, RocketError> {
    let value = parse_cx_dec_u64(fields, key, line)?;
    u32::try_from(value)
        .map_err(|_| malformed_cxtrace(line, format!("{key} does not fit u32: {value}")))
}

#[derive(Debug)]
struct ParsedCxTerminal {
    trace: InstructionTrace,
    exception: Option<ExceptionEvent>,
}

fn parse_cxtrace_v2_terminal(
    line: &str,
    state: &mut RocketTraceParseState,
) -> Result<Option<ParsedCxTerminal>, RocketError> {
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
    if fields
        .get("core")
        .is_none_or(|core| !core.starts_with("boom"))
    {
        return Err(malformed_cxtrace(line, "core is not BOOM"));
    }
    if required_cx_field(&fields, "start_kind", line)? != "backend_alloc" {
        return Err(malformed_cxtrace(line, "start_kind is not backend_alloc"));
    }
    if required_cx_field(&fields, "start_valid", line)? != "1" {
        return Err(malformed_cxtrace(line, "start metadata is invalid"));
    }

    let terminal_kind = match required_cx_field(&fields, "end_kind", line)? {
        "arch_commit" => InstructionTerminalKind::ArchCommit,
        "precise_trap" => InstructionTerminalKind::PreciseTrap,
        other => {
            return Err(malformed_cxtrace(line, format!("invalid end_kind={other}")));
        }
    };
    let expected_retired = terminal_kind == InstructionTerminalKind::ArchCommit;
    let retired = required_cx_field(&fields, "retired", line)? == "1";
    let trap = required_cx_field(&fields, "trap", line)? == "1";
    if retired != expected_retired || trap == expected_retired {
        return Err(malformed_cxtrace(
            line,
            "retired/trap fields disagree with end_kind",
        ));
    }

    let hart_id = parse_cx_dec_u32(&fields, "hart", line)?;
    let token = parse_cx_dec_u64(&fields, "token", line)?;
    let term_seq = parse_cx_dec_u64(&fields, "term_seq", line)?;
    let instret_field = required_cx_field(&fields, "instret_seq", line)?;
    let logged_instret_seq = if expected_retired {
        Some(
            instret_field
                .parse::<u64>()
                .map_err(|_| malformed_cxtrace(line, "invalid numeric instret_seq"))?,
        )
    } else {
        if instret_field != "-" {
            return Err(malformed_cxtrace(
                line,
                "precise trap must use instret_seq=-",
            ));
        }
        None
    };
    let commit_slot = parse_cx_dec_u32(&fields, "commit_slot", line)?;
    let start_cycle = parse_cx_dec_u64(&fields, "start_cycle", line)?;
    let end_cycle = parse_cx_dec_u64(&fields, "end_cycle", line)?;
    let span = parse_cx_dec_u64(&fields, "span", line)?;
    let pc = parse_prefixed_or_bare_hex_u64(required_cx_field(&fields, "pc", line)?)?;
    let insn = parse_prefixed_or_bare_hex_u64(required_cx_field(&fields, "insn", line)?)?;
    let insn =
        u32::try_from(insn).map_err(|_| malformed_cxtrace(line, "insn does not fit 32 bits"))?;
    let insn_len = parse_cx_dec_u32(&fields, "insn_len", line)?;
    if !matches!(insn_len, 2 | 4) {
        return Err(malformed_cxtrace(line, "insn_len must be 2 or 4"));
    }
    let _privilege = parse_cx_dec_u32(&fields, "priv", line)?;
    let cause = required_cx_field(&fields, "cause", line)?.to_string();
    if expected_retired {
        if cause != "none" {
            return Err(malformed_cxtrace(line, "normal commit must use cause=none"));
        }
    } else {
        parse_prefixed_or_bare_hex_u64(&cause)?;
    }

    if start_cycle == 0 || end_cycle < start_cycle {
        return Err(malformed_cxtrace(
            line,
            format!("invalid cycle interval {start_cycle}..={end_cycle}"),
        ));
    }
    let expected_span = end_cycle - start_cycle + 1;
    if span != expected_span {
        return Err(malformed_cxtrace(
            line,
            format!("span={span}, expected {expected_span}"),
        ));
    }
    if !state.v2_seen_tokens.insert((hart_id, token)) {
        return Err(malformed_cxtrace(
            line,
            format!("duplicate terminal token {token} for hart {hart_id}"),
        ));
    }
    if let Some(previous) = state.v2_last_term_seq.insert(hart_id, term_seq)
        && term_seq != previous.saturating_add(1)
    {
        return Err(malformed_cxtrace(
            line,
            format!("term_seq jumped from {previous} to {term_seq}"),
        ));
    }
    let instret_seq = if expected_retired {
        if let Some(previous) = state.v2_last_instret_seq.insert(
            hart_id,
            logged_instret_seq.expect("retired instruction has instret_seq"),
        ) && logged_instret_seq != Some(previous.saturating_add(1))
        {
            return Err(malformed_cxtrace(
                line,
                format!("instret_seq jumped from {previous} to {logged_instret_seq:?}"),
            ));
        }
        logged_instret_seq
    } else {
        None
    };

    let timing = InstructionTiming::new_v2(
        start_cycle,
        end_cycle,
        token,
        term_seq,
        instret_seq,
        commit_slot,
        terminal_kind,
    );
    let trace = InstructionTrace {
        hart_id: Some(hart_id),
        token,
        insn: Some(insn),
        cycle: end_cycle,
        pc,
        timing: timing.clone(),
    };
    let exception =
        (terminal_kind == InstructionTerminalKind::PreciseTrap).then(|| ExceptionEvent {
            hart_id: Some(hart_id),
            token,
            cause,
            cycle: end_cycle,
            pc,
            timing,
        });
    Ok(Some(ParsedCxTerminal { trace, exception }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemtraceAccessKind {
    /// BOOM's MEMTRACE `op` field is a raw rocket-chip `mem_cmd`, so an
    /// instruction context must carry the one opcode it can produce.  Keeping
    /// this exact is necessary because BOOM V4 writes zero in the MT hart
    /// field: when two harts commit at the same cycle, a broad AMO/LR/SC
    /// bucket lets an LR consume an SC context and vice versa.
    expected_mt_op: u8,
}

impl MemtraceAccessKind {
    const fn new(expected_mt_op: u8) -> Self {
        Self { expected_mt_op }
    }

    const fn accepts_mt_op(self, op: u8) -> bool {
        self.expected_mt_op == op
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingMemtraceContext {
    hart_id: Option<u32>,
    token: u64,
    pc: u64,
    access: MemtraceAccessKind,
    commit_cycle: Option<u64>,
}

fn enqueue_pending_memtrace_context(
    queue: &mut VecDeque<PendingMemtraceContext>,
    hart_id: Option<u32>,
    token: u64,
    pc: u64,
    instr_bits: u32,
    commit_cycle: Option<u64>,
) {
    if let Some(access) = classify_memtrace_access(instr_bits) {
        queue.push_back(PendingMemtraceContext {
            hart_id,
            token,
            pc,
            access,
            commit_cycle,
        });
    }
}

fn discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
    queue: &mut VecDeque<PendingMemtraceContext>,
    instr_bits: u32,
) {
    if classify_memtrace_access(instr_bits).is_none() {
        // Untimed legacy MT records are emitted next to the instruction that owns them. If a
        // non-memory commit has already appeared, older untimed candidates are stale; retaining
        // them makes a later store attach to an unrelated earlier AMO/static PC. Timed contexts
        // remain safe because they are joined by their explicit commit cycle.
        queue.retain(|context| context.commit_cycle.is_some());
    }
}

fn consume_pending_memtrace_context(
    queue: &mut VecDeque<PendingMemtraceContext>,
    mt_cycle: u64,
    op: u8,
) -> Option<PendingMemtraceContext> {
    // BOOM v4's MEMTRACE_PRINTF second field is hard-wired to zero in every
    // LSU, so it is a memory-port placeholder rather than an architectural
    // hart id.  Match a timed commit by the MT timestamp first.  Legacy logs
    // without clk_end retain the old compatible-access FIFO fallback.
    let index = queue
        .iter()
        .position(|context| {
            context.commit_cycle == Some(mt_cycle) && context.access.accepts_mt_op(op)
        })
        .or_else(|| {
            // BOOM v4's LSU sideband uses `debug_tsc_reg`, while the CXTRACE
            // instruction endpoint uses `cx_trace_cycle` (the next value in
            // the same clock edge).  Consequently the MT timestamp for the
            // current V4 binaries is one cycle *before* the instruction's
            // clk_end.  Match this explicit relation before considering the
            // legacy untimed FIFO; otherwise a valid regular store can be
            // silently dropped when its MT line is emitted with commit_end-1.
            // The exact match above remains first for traces that use the
            // endpoint cycle directly.
            queue.iter().position(|context| {
                context.commit_cycle.is_some_and(|commit_cycle| {
                    commit_cycle.checked_sub(1) == Some(mt_cycle)
                        && context.access.accepts_mt_op(op)
                })
            })
        })
        .or_else(|| {
            queue.iter().position(|context| {
                context.commit_cycle.is_none() && context.access.accepts_mt_op(op)
            })
        })?;
    queue.remove(index)
}

fn discard_matching_pending_memtrace_context(
    queue: &mut VecDeque<PendingMemtraceContext>,
    token: u64,
    pc: u64,
) {
    if let Some(index) = queue
        .iter()
        .position(|context| context.token == token && context.pc == pc)
    {
        queue.remove(index);
    }
}

fn classify_memtrace_access(instr_bits: u32) -> Option<MemtraceAccessKind> {
    if instr_bits & 0b11 != 0b11 {
        let funct3 = ((instr_bits >> 13) & 0b111) as u8;
        return match ((instr_bits & 0b11) as u8, funct3) {
            // Quadrant 0
            (0b00, 0b001 | 0b010 | 0b011) => Some(MemtraceAccessKind::new(0x00)),
            (0b00, 0b101 | 0b110 | 0b111) => Some(MemtraceAccessKind::new(0x01)),
            // Quadrant 2
            (0b10, 0b001 | 0b010 | 0b011) => Some(MemtraceAccessKind::new(0x00)),
            (0b10, 0b101 | 0b110 | 0b111) => Some(MemtraceAccessKind::new(0x01)),
            _ => None,
        };
    }

    match (instr_bits & 0x7f) as u8 {
        0x03 | 0x07 => Some(MemtraceAccessKind::new(0x00)),
        0x23 | 0x27 => Some(MemtraceAccessKind::new(0x01)),
        0x2f => {
            // RISC-V AMO funct5 encodings translated to rocket-chip's
            // MemoryOpConstants used in the MT sideband:
            // add=0x08, swap=0x04, lr=0x06, sc=0x07, xor=0x09,
            // or=0x0a, and=0x0b, min/max/minu/maxu=0x0c..0x0f.
            let mt_op = match ((instr_bits >> 27) & 0x1f) as u8 {
                0x00 => 0x08,
                0x01 => 0x04,
                0x02 => 0x06,
                0x03 => 0x07,
                0x04 => 0x09,
                0x08 => 0x0a,
                0x0c => 0x0b,
                0x10 => 0x0c,
                0x14 => 0x0d,
                0x18 => 0x0e,
                0x1c => 0x0f,
                _ => return None,
            };
            Some(MemtraceAccessKind::new(mt_op))
        }
        _ => None,
    }
}

fn parse_prefixed_or_bare_hex_u64(raw: &str) -> Result<u64, RocketError> {
    let normalized = raw.trim_start_matches("0x");
    u64::from_str_radix(normalized, 16).map_err(|source| {
        RocketError::from(ParseError::HexParseError {
            value: raw.to_string(),
            source,
        })
    })
}

fn parse_bare_or_decimal_u8(raw: &str) -> Result<u8, RocketError> {
    raw.parse::<u8>()
        .or_else(|_| u8::from_str_radix(raw, 16))
        .map_err(|source| {
            RocketError::from(ParseError::IntParseError {
                value: raw.to_string(),
                source,
            })
        })
}

const STREAMING_TRACE_BATCH_LINES: usize = 128;

#[derive(Debug, Default)]
struct RocketTraceParseState {
    pending_memtrace_contexts: VecDeque<PendingMemtraceContext>,
    event_order: u64,
    v2_seen_tokens: HashSet<(u32, u64)>,
    v2_last_term_seq: HashMap<u32, u64>,
    v2_last_instret_seq: HashMap<u32, u64>,
}

fn parse_rocket_log_into<R: BufRead>(
    reader: R,
    trace: &mut RocketTrace,
    state: &mut RocketTraceParseState,
) -> Result<(), RocketError> {
    const XREG_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+x\s*(?P<reg>\d+)\s+(?P<val>0x[0-9a-fA-F]+)";
    static XREG_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(XREG_PATTERN));

    const FREG_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+f\s*(?P<reg>\d+)\s+(?P<val>0x[0-9a-fA-F]+)";
    static FREG_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(FREG_PATTERN));

    const STORE_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\(STORE\)\s+addr=(?P<addr>0x[0-9a-fA-F]+)\s+data=(?P<data>0x[0-9a-fA-F]+)\s+size=(?P<size>\d+)";
    static STORE_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(STORE_PATTERN));
    const MT_PATTERN: &str = r"^\s*MT\s+(?P<mt_cycle>[0-9a-fA-F]+)\s+(?P<hart>\d+)\s+(?P<op>[0-9a-fA-F]+)\s+(?P<size>\d+)\s+(?P<addr>[0-9a-fA-F]+)\s+(?P<data>[0-9a-fA-F]+)\s+(?P<aux>[0-9a-fA-F]+)";
    static MT_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(MT_PATTERN));

    const EXC_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+EXCEPTION\s+cause=(?P<cause>0x[0-9a-fA-F]+)\s+tval=(?P<tval>0x[0-9a-fA-F]+)";
    static EXC_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(EXC_PATTERN));
    const INST_PATTERN: &str =
        r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)";
    static INST_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(INST_PATTERN));

    let xreg_re = compiled_regex(&XREG_RE, XREG_PATTERN)?;
    let freg_re = compiled_regex(&FREG_RE, FREG_PATTERN)?;
    let store_re = compiled_regex(&STORE_RE, STORE_PATTERN)?;
    let mt_re = compiled_regex(&MT_RE, MT_PATTERN)?;
    let exc_re = compiled_regex(&EXC_RE, EXC_PATTERN)?;
    let inst_re = compiled_regex(&INST_RE, INST_PATTERN)?;

    // Keep the latest observation for repeated static-PC register writes while still
    // keying them independently per token. Other side-effects remain conflict-checked.
    let mut temp_reg_writes: HashMap<u64, HashMap<(Option<u32>, u64, String), RegisterWrite>> =
        HashMap::new();
    let mut temp_mem_writes: HashMap<u64, HashMap<(Option<u32>, u64, u64), MemoryWrite>> =
        HashMap::new();
    let mut exceptions: HashMap<(Option<u32>, u64, u64), ExceptionEvent> = HashMap::new();
    let mut instruction_timings: HashMap<u64, Vec<InstructionTrace>> = HashMap::new();
    let mut interrupt_cycles: HashMap<u32, Vec<u64>> = HashMap::new();
    // Legacy rocket text traces carry no explicit `EXCEPTION` line: a trap only
    // surfaces as a jump into the generated trap handler, which reads the
    // faulting PC and cause via `csrr t0, mepc` / `csrr t1, mcause` (fixed
    // encodings 0x341022f3 / 0x34202373, see asm.rs trap_handler). Remember the
    // mepc read until the matching mcause read, then record the exception so
    // diff comparisons see it instead of an empty exception partition.
    let mut pending_trap_mepc: Option<(Option<u32>, u64)> = None;

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if trimmed.starts_with("CXTRACE ") {
            let fields = trimmed
                .split_whitespace()
                .skip(1)
                .filter_map(|field| field.split_once('='))
                .collect::<HashMap<_, _>>();
            if fields.get("v").copied() == Some("2")
                && fields.get("event").copied() == Some("interrupt")
            {
                let hart = parse_cx_dec_u32(&fields, "hart", trimmed)?;
                let cycle = parse_cx_dec_u64(&fields, "cycle", trimmed)?;
                interrupt_cycles.entry(hart).or_default().push(cycle);
                continue;
            }
        }

        if let Some(parsed) = parse_cxtrace_v2_terminal(trimmed, state)? {
            let pc = parsed.trace.pc;
            let token = parsed.trace.token;
            let hart_id = parsed.trace.hart_id;
            instruction_timings
                .entry(pc)
                .or_default()
                .push(parsed.trace);
            if let Some(exception) = parsed.exception {
                exceptions.insert((hart_id, token, pc), exception);
            }
            continue;
        }

        if let Some(cap) = xreg_re.captures(trimmed) {
            let token_str = cap
                .name("token")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "token".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let legacy_token: u64 = token_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: token_str.to_string(),
                    source: e,
                })
            })?;
            let token = parse_optional_cx_token(trimmed)?.unwrap_or(legacy_token);
            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;
            let hart_id = parse_optional_legacy_hart(trimmed)?;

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
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;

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

            // Derive synchronous exceptions from the generated trap handler's
            // mepc/mcause reads when the trace has no explicit EXCEPTION line.
            if instr_bits == 0x3410_22f3 {
                // csrr t0, mepc -> x5 holds the faulting instruction PC
                pending_trap_mepc = Some((hart_id, value));
            } else if instr_bits == 0x3420_2373 {
                // csrr t1, mcause -> x6 holds the cause; skip interrupt causes
                // (bit 63 set) so only synchronous exceptions are reported.
                if let Some((fault_hart, fault_pc)) = pending_trap_mepc.take() {
                    if (value >> 63) == 0 {
                        exceptions.insert(
                            (fault_hart, token, fault_pc),
                            ExceptionEvent {
                                hart_id: fault_hart,
                                token,
                                cause: format!("0x{value:x}"),
                                cycle,
                                pc: fault_pc,
                                timing: timing.clone(),
                            },
                        );
                    }
                }
            }

            let register_name = format!("x{reg}");
            let commit_cycle = timing.clk_end;
            let duplicate_key = (hart_id, token, register_name.clone());
            temp_reg_writes.entry(pc).or_default().insert(
                duplicate_key,
                RegisterWrite {
                    index: reg as u8,
                    hart_id,
                    token,
                    cycle,
                    pc,
                    register: register_name,
                    value,
                    timing,
                },
            );
            // Reg-carrying commits share the same stale-untimed-context policy as
            // bare commits (inst/exc branches): a non-memory instruction between
            // a memory commit and its MT sideband record means that record was
            // never emitted (e.g. a failed SC whose LSU suppresses the MT pair),
            // and retaining the context makes a later LR/SC MT record mis-pair
            // with it via the FIFO fallback, attributing the store to the wrong
            // instruction. BOOM prints the MT record immediately after the
            // owning commit, so a memory context never legitimately survives a
            // following non-memory instruction.
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut state.pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                hart_id,
                token,
                pc,
                instr_bits,
                commit_cycle,
            );
            continue;
        }

        if let Some(cap) = freg_re.captures(trimmed) {
            let token_str = cap
                .name("token")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "token".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let legacy_token: u64 = token_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: token_str.to_string(),
                    source: e,
                })
            })?;
            let token = parse_optional_cx_token(trimmed)?.unwrap_or(legacy_token);
            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;
            let hart_id = parse_optional_legacy_hart(trimmed)?;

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
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;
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
            let commit_cycle = timing.clk_end;
            let duplicate_key = (hart_id, token, register_name.clone());
            temp_reg_writes.entry(pc).or_default().insert(
                duplicate_key,
                RegisterWrite {
                    index: reg as u8,
                    hart_id,
                    token,
                    cycle,
                    pc,
                    register: register_name,
                    value,
                    timing,
                },
            );
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut state.pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                hart_id,
                token,
                pc,
                instr_bits,
                commit_cycle,
            );
            continue;
        }

        if let Some(cap) = store_re.captures(trimmed) {
            let token_str = cap
                .name("token")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "token".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let legacy_token: u64 = token_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: token_str.to_string(),
                    source: e,
                })
            })?;
            let token = parse_optional_cx_token(trimmed)?.unwrap_or(legacy_token);
            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;
            let hart_id = parse_optional_legacy_hart(trimmed)?;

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

            let new_write = MemoryWrite {
                hart_id,
                token,
                cycle,
                pc,
                address: addr,
                value,
                size,
                timing,
            };
            temp_mem_writes
                .entry(pc)
                .or_default()
                .insert((hart_id, token, addr), new_write);
            discard_matching_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                token,
                pc,
            );
            continue;
        }

        if let Some(cap) = mt_re.captures(trimmed) {
            let _reported_hart = cap
                .name("hart")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "hart".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str()
                .parse::<u32>()
                .map_err(|source| {
                    RocketError::from(ParseError::IntParseError {
                        value: trimmed.to_string(),
                        source,
                    })
                })?;
            let mt_cycle = parse_prefixed_or_bare_hex_u64(
                cap.name("mt_cycle")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "mt_cycle".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            let op = parse_bare_or_decimal_u8(
                cap.name("op")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "op".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;

            let Some(context) = consume_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                mt_cycle,
                op,
            ) else {
                continue;
            };
            let aux = parse_prefixed_or_bare_hex_u64(
                cap.name("aux")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "aux".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            // BOOM's LSU emits one MT record per committed memory instruction with the
            // raw mem_cmd as op (rocket-chip MemoryOpConstants): 0x01=M_XWR,
            // 0x04=M_XA_SWAP, 0x06=M_XLR, 0x07=M_XSC, 0x08..0x0f=AMOs. Only the
            // write-bearing records become MemoryWrites:
            //   - M_XWR and AMO ops always write (the AMO data field already holds the
            //     AMOALU output, i.e. the value actually stored).
            //   - M_XSC writes only when the reservation succeeds; BOOM then records
            //     the success flag in the aux (wbdata) field, so aux==0 means written.
            //   - M_XRD (load) and M_XLR (reservation read) consume their context but
            //     produce no memory write.
            let sc_succeeded = op == 0x07 && aux == 0;
            let is_write =
                matches!(op, 0x01 | 0x04 | 0x07 | 0x08..=0x0f) && (op != 0x07 || sc_succeeded);
            if !is_write {
                continue;
            }

            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            let timing = InstructionTiming::default();

            let addr = parse_prefixed_or_bare_hex_u64(
                cap.name("addr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "addr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            let value = parse_prefixed_or_bare_hex_u64(
                cap.name("data")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "data".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            let size = parse_bare_or_decimal_u8(
                cap.name("size")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "size".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;

            // BOOM's AMOALU output is a full cache-beat value.  For a word AMO
            // at the upper lane of an eight-byte beat, the selected word is
            // therefore in bits 63:32 while the untouched lower lane retains
            // the old value.  Regular stores and SC records carry the source
            // value directly and must keep the historical low-lane decoding.
            // Normalize only AMO records before `store_bytes_from_write`
            // expands the value into architectural byte writes; otherwise an
            // AMO at address `...fc` is reported as writing the old lower word.
            let value = if matches!(op, 0x04 | 0x08..=0x0f) && size < 3 {
                let byte_count = 1usize << size;
                let shift = (addr & 0x7) * 8;
                let mask = (1u64 << (byte_count * 8)) - 1;
                (value >> shift) & mask
            } else {
                value
            };

            let new_write = MemoryWrite {
                hart_id: context.hart_id,
                token: context.token,
                cycle,
                pc: context.pc,
                address: addr,
                value,
                size,
                timing,
            };
            temp_mem_writes
                .entry(context.pc)
                .or_default()
                .insert((context.hart_id, context.token, addr), new_write);
            continue;
        }

        if let Some(cap) = exc_re.captures(trimmed) {
            let token_str = cap
                .name("token")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "token".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let legacy_token: u64 = token_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: token_str.to_string(),
                    source: e,
                })
            })?;
            let token = parse_optional_cx_token(trimmed)?.unwrap_or(legacy_token);
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;
            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            let timing = parse_instruction_timing_from_text(trimmed)?;
            let hart_id = parse_optional_legacy_hart(trimmed)?;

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
            let commit_cycle = timing.clk_end;
            let new_event = ExceptionEvent {
                hart_id,
                token,
                cause: cause_str.to_string(),
                cycle,
                pc,
                timing,
            };
            exceptions.insert((hart_id, token, pc), new_event);
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut state.pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                hart_id,
                token,
                pc,
                instr_bits,
                commit_cycle,
            );
            continue;
        }

        if let Some(cap) = inst_re.captures(trimmed) {
            let token_str = cap
                .name("token")
                .ok_or_else(|| {
                    RocketError::from(LogParseError::MissingCaptureGroup {
                        group: "token".to_string(),
                        line: trimmed.to_string(),
                    })
                })?
                .as_str();
            let legacy_token: u64 = token_str.parse().map_err(|e| {
                RocketError::from(ParseError::IntParseError {
                    value: token_str.to_string(),
                    source: e,
                })
            })?;
            let token = parse_optional_cx_token(trimmed)?.unwrap_or(legacy_token);
            let timing = parse_instruction_timing_from_text(trimmed)?;
            let hart_id = parse_optional_legacy_hart(trimmed)?;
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
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut state.pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut state.pending_memtrace_contexts,
                hart_id,
                token,
                pc,
                instr_bits,
                timing.clk_end,
            );
            state.event_order = state.event_order.saturating_add(1);
            let cycle = state.event_order;
            instruction_timings
                .entry(pc)
                .or_default()
                .push(InstructionTrace {
                    hart_id,
                    token,
                    insn: Some(instr_bits),
                    cycle,
                    pc,
                    timing,
                });
        }
    }

    // Convert intermediate HashMaps to final Vec format
    let register_writes: HashMap<u64, Vec<RegisterWrite>> = temp_reg_writes
        .into_iter()
        .map(|(pc, reg_map)| (pc, reg_map.into_values().collect()))
        .collect();

    let memory_writes: HashMap<u64, Vec<MemoryWrite>> = temp_mem_writes
        .into_iter()
        .map(|(pc, mem_map)| (pc, mem_map.into_values().collect()))
        .collect();

    let total_reg_writes: usize = register_writes.values().map(|v| v.len()).sum();
    let total_mem_writes: usize = memory_writes.values().map(|v| v.len()).sum();
    let total_exceptions: usize = exceptions.len();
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

    let batch_trace = RocketTrace {
        register_writes,
        memory_writes,
        exceptions,
        instruction_timings,
        interrupt_cycles,
    };
    merge_rocket_trace(trace, batch_trace)
}

pub fn parse_rocket_log<R: BufRead>(reader: R) -> Result<RocketTrace, RocketError> {
    let mut trace = RocketTrace::default();
    let mut state = RocketTraceParseState::default();
    parse_rocket_log_into(reader, &mut trace, &mut state)?;
    Ok(trace)
}

fn merge_rocket_trace(into: &mut RocketTrace, batch: RocketTrace) -> Result<(), RocketError> {
    for (hart, cycles) in batch.interrupt_cycles {
        into.interrupt_cycles
            .entry(hart)
            .or_default()
            .extend(cycles);
    }
    for (pc, writes) in batch.register_writes {
        let dst = into.register_writes.entry(pc).or_default();
        for write in writes {
            if let Some(existing) = dst.iter_mut().find(|existing| {
                existing.hart_id == write.hart_id
                    && existing.token == write.token
                    && existing.register == write.register
            }) {
                *existing = write;
            } else {
                dst.push(write);
            }
        }
    }

    for (pc, writes) in batch.memory_writes {
        let dst = into.memory_writes.entry(pc).or_default();
        for write in writes {
            if let Some(existing) = dst.iter_mut().find(|existing| {
                existing.hart_id == write.hart_id
                    && existing.token == write.token
                    && existing.address == write.address
            }) {
                *existing = write;
            } else {
                dst.push(write);
            }
        }
    }

    for ((hart_id, token, pc), exception) in batch.exceptions {
        if let Some(existing) = into.exceptions.get_mut(&(hart_id, token, pc)) {
            *existing = exception;
        } else {
            into.exceptions.insert((hart_id, token, pc), exception);
        }
    }

    for (pc, mut timings) in batch.instruction_timings {
        into.instruction_timings
            .entry(pc)
            .or_default()
            .append(&mut timings);
    }

    Ok(())
}

fn merge_pending_rocket_trace_lines(
    trace: &mut RocketTrace,
    state: &mut RocketTraceParseState,
    pending_lines: &mut Vec<String>,
) -> Result<(), RocketError> {
    if pending_lines.is_empty() {
        return Ok(());
    }

    let batch_text = pending_lines.join("\n");
    pending_lines.clear();
    parse_rocket_log_into(Cursor::new(batch_text.as_bytes()), trace, state)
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

fn parse_trace_from_result_with_traceable_pcs(
    run_result: &RocketRunResult,
    traceable_pcs: &HashSet<u64>,
) -> Result<RocketTrace, RocketError> {
    validate_duplicate_trace_events_from_path(&run_result.stderr_path, traceable_pcs)?;
    parse_trace_from_result(run_result)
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

fn validate_duplicate_trace_events_from_path(
    path: &Path,
    traceable_pcs: &HashSet<u64>,
) -> Result<(), RocketError> {
    if traceable_pcs.is_empty() {
        return Ok(());
    }

    let file = fs::File::open(path).map_err(|e| {
        RocketError::from(ProcessError::LogFileOpenFailed {
            path: path.to_path_buf(),
            source: e,
        })
    })?;
    let reader = BufReader::new(file);
    validate_duplicate_trace_events(reader, traceable_pcs)
}

fn validate_duplicate_trace_events<R: BufRead>(
    reader: R,
    traceable_pcs: &HashSet<u64>,
) -> Result<(), RocketError> {
    const STORE_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\(STORE\)\s+addr=(?P<addr>0x[0-9a-fA-F]+)\s+data=(?P<data>0x[0-9a-fA-F]+)\s+size=(?P<size>\d+)";
    static STORE_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(STORE_PATTERN));
    const MT_PATTERN: &str = r"^\s*MT\s+(?P<mt_cycle>[0-9a-fA-F]+)\s+(?P<hart>\d+)\s+(?P<op>[0-9a-fA-F]+)\s+(?P<size>\d+)\s+(?P<addr>[0-9a-fA-F]+)\s+(?P<data>[0-9a-fA-F]+)\s+(?P<aux>[0-9a-fA-F]+)";
    static MT_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(MT_PATTERN));

    const EXC_PATTERN: &str = r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)\s+EXCEPTION\s+cause=(?P<cause>0x[0-9a-fA-F]+)\s+tval=(?P<tval>0x[0-9a-fA-F]+)";
    static EXC_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(EXC_PATTERN));
    const INST_PATTERN: &str =
        r"^\s*(?P<token>\d+)\s+(?P<pc>0x[0-9a-fA-F]+)\s+\((?P<instr>0x[0-9a-fA-F]+)\)";
    static INST_RE: Lazy<Result<Regex, regex::Error>> = Lazy::new(|| Regex::new(INST_PATTERN));

    let store_re = compiled_regex(&STORE_RE, STORE_PATTERN)?;
    let mt_re = compiled_regex(&MT_RE, MT_PATTERN)?;
    let exc_re = compiled_regex(&EXC_RE, EXC_PATTERN)?;
    let inst_re = compiled_regex(&INST_RE, INST_PATTERN)?;

    let mut seen_stores: HashMap<(u64, u64), String> = HashMap::new();
    let mut seen_exceptions: HashMap<(u64, u64), String> = HashMap::new();
    let mut pending_memtrace_contexts = VecDeque::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let parse_token_and_pc =
            |cap: &regex::Captures<'_>| -> Result<(u64, u64, bool), RocketError> {
                let token_str = cap
                    .name("token")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "token".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str();
                let legacy_token: u64 = token_str.parse().map_err(|e| {
                    RocketError::from(ParseError::IntParseError {
                        value: token_str.to_string(),
                        source: e,
                    })
                })?;
                let dynamic_token = parse_optional_cx_token(trimmed)?;
                let token = dynamic_token.unwrap_or(legacy_token);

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
                Ok((token, pc, dynamic_token.is_some()))
            };

        if let Some(cap) = store_re.captures(trimmed) {
            let (token, pc, has_dynamic_token) = parse_token_and_pc(&cap)?;
            discard_matching_pending_memtrace_context(&mut pending_memtrace_contexts, token, pc);
            if !traceable_pcs.contains(&pc) {
                continue;
            }
            if let Some(previous) = seen_stores.insert((token, pc), trimmed.to_string())
                && has_dynamic_token
            {
                return Err(RocketError::ConflictingTraceEvent {
                    kind: "memory write",
                    token,
                    pc,
                    detail: format!(" (traceable pc duplicate; previous={previous})"),
                    line: trimmed.to_string(),
                });
            }
            continue;
        }

        if let Some(cap) = mt_re.captures(trimmed) {
            let _reported_hart = cap.name("hart").ok_or_else(|| {
                RocketError::from(LogParseError::MissingCaptureGroup {
                    group: "hart".to_string(),
                    line: trimmed.to_string(),
                })
            })?;
            let mt_cycle = parse_prefixed_or_bare_hex_u64(
                cap.name("mt_cycle")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "mt_cycle".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            let op = parse_bare_or_decimal_u8(
                cap.name("op")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "op".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )?;
            let Some(context) =
                consume_pending_memtrace_context(&mut pending_memtrace_contexts, mt_cycle, op)
            else {
                continue;
            };
            // Track the same write-bearing MT ops as the parser records: regular stores,
            // AMOs, and successful store-conditionals (op is the raw mem_cmd; see the MT
            // write site for the full op table). Loads and reservation reads (0x00/0x06)
            // are not stores and are not tracked.
            let is_write = matches!(op, 0x01 | 0x04 | 0x07 | 0x08..=0x0f);
            if !is_write || !traceable_pcs.contains(&context.pc) {
                continue;
            }
            // MT sideband records have no architectural dynamic token. Repeated static PCs are
            // legal in loops, so keep the latest observation just like the legacy parser.
            seen_stores.insert((context.token, context.pc), trimmed.to_string());
            continue;
        }

        if let Some(cap) = exc_re.captures(trimmed) {
            let (token, pc, has_dynamic_token) = parse_token_and_pc(&cap)?;
            if !traceable_pcs.contains(&pc) {
                continue;
            }
            if let Some(previous) = seen_exceptions.insert((token, pc), trimmed.to_string())
                && has_dynamic_token
            {
                return Err(RocketError::ConflictingTraceEvent {
                    kind: "exception",
                    token,
                    pc,
                    detail: format!(" (traceable pc duplicate; previous={previous})"),
                    line: trimmed.to_string(),
                });
            }
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut pending_memtrace_contexts,
                None,
                token,
                pc,
                instr_bits,
                parse_instruction_timing_from_text(trimmed)?.clk_end,
            );
            continue;
        }

        if let Some(cap) = inst_re.captures(trimmed) {
            let (token, pc, _) = parse_token_and_pc(&cap)?;
            let instr_bits = parse_prefixed_or_bare_hex_u64(
                cap.name("instr")
                    .ok_or_else(|| {
                        RocketError::from(LogParseError::MissingCaptureGroup {
                            group: "instr".to_string(),
                            line: trimmed.to_string(),
                        })
                    })?
                    .as_str(),
            )? as u32;
            discard_stale_untimed_memtrace_contexts_after_non_memory_instruction(
                &mut pending_memtrace_contexts,
                instr_bits,
            );
            enqueue_pending_memtrace_context(
                &mut pending_memtrace_contexts,
                None,
                token,
                pc,
                instr_bits,
                parse_instruction_timing_from_text(trimmed)?.clk_end,
            );
        }
    }

    Ok(())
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

fn exception_events_for_pc(trace: &RocketTrace, pc: u64) -> impl Iterator<Item = &ExceptionEvent> {
    trace
        .exceptions
        .values()
        .filter(move |event| event.pc == pc)
}

fn collect_trace_pcs(trace: &RocketTrace) -> HashSet<u64> {
    trace
        .register_writes
        .keys()
        .chain(trace.memory_writes.keys())
        .chain(trace.exceptions.values().map(|event| &event.pc))
        .chain(trace.instruction_timings.keys())
        .copied()
        .collect()
}

fn collect_traceable_pcs_from_tracers(tracers: &BTreeMap<u32, Tracer>) -> HashSet<u64> {
    let mut out = HashSet::new();
    for tracer in tracers.values() {
        for instruction in tracer.instructions() {
            if instruction.trace_inst_local_index.is_some() {
                out.insert(instruction.pc);
            }
        }
    }
    out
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
    for event in trace.exceptions.values() {
        *event_counts
            .entry(classify_pc_region(event.pc))
            .or_insert(0) += 1;
    }

    (
        format_region_counts(&unique_counts),
        format_region_counts(&event_counts),
    )
}

fn emit_per_token_trace_logs(stderr_path: &Path) {
    static LOG_TOKEN_RE: Lazy<Result<Regex, regex::Error>> =
        Lazy::new(|| Regex::new(r"^\s*(?P<token>\d+)\s+0x[0-9a-fA-F]+\b"));
    static CX_TOKEN_RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\bcx_token\s*[:=]\s*(?P<token>[0-9][0-9_]*)").unwrap());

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
    let mut last_token: Option<String> = None;
    for line in content.lines() {
        let Some(cap) = re.captures(line) else {
            if line.trim_start().starts_with("MT ")
                && let Some(token) = last_token.as_ref()
            {
                let entry = per_token.entry(token.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
            continue;
        };
        let token_match = CX_TOKEN_RE
            .captures(line)
            .and_then(|cx_cap| cx_cap.name("token").map(|value| value.as_str().to_string()))
            .or_else(|| cap.name("token").map(|value| value.as_str().to_string()));
        let Some(token) = token_match else {
            continue;
        };
        let entry = per_token.entry(token.clone()).or_default();
        entry.push_str(line);
        entry.push('\n');
        last_token = Some(token);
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

        let token = token_match.as_str().to_string();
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

fn dump_symbol_addrs(path: &Path, symbols: &[&str]) -> Result<HashMap<String, u64>, RocketError> {
    let content = fs::read_to_string(path).map_err(|e| {
        RocketError::from(ProcessError::LogFileOpenFailed {
            path: path.to_path_buf(),
            source: e,
        })
    })?;
    parse_symbol_addrs_from_dump(&content, symbols)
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
    !(trace.register_writes.is_empty()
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

    /// Completed execution must use the same typed source mapper as the
    /// streaming path.  Otherwise replay-only runs fall back to textual
    /// matching and can attribute a pseudo expansion's intermediate row to
    /// the logical instruction, hiding the real first write difference.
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

        let mut per_hart_out = BTreeMap::new();
        let mut tracers = BTreeMap::new();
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
            tracers.insert(hart_id, tracer);
        }

        let traceable_pcs = collect_traceable_pcs_from_tracers(&tracers);
        let trace = parse_trace_from_result_with_traceable_pcs(&run_result, &traceable_pcs)?;
        emit_trace_alignment_diagnostics(&run_result, &trace);

        info!(
            "Rocket run complete: {} register writes, {} memory writes, {} exceptions",
            trace.register_writes.len(),
            trace.memory_writes.len(),
            trace.exceptions.len()
        );

        let perf = extract_perf_metrics_from_rocket_trace(&run_result.stdout);

        for (hart_id, tracer) in &tracers {
            let hart_output = if trace.has_v2_for_hart(*hart_id) {
                build_v2_execution_output(&trace, *hart_id, tracer, true)?
            } else {
                let trace_pc_map = build_trace_pc_map(tracer, tracer.trace_inst_count())?;
                let selected_token = select_trace_token_for_hart(&trace, *hart_id, &trace_pc_map);
                debug!(
                    "Rocket: selected legacy trace token {:?} for hart {} across {} mapped PCs",
                    selected_token,
                    hart_id,
                    trace_pc_map.iter().map(|pcs| pcs.len()).sum::<usize>()
                );
                build_execution_output(&trace, *hart_id, selected_token, tracer)
            };
            per_hart_out.insert(*hart_id, hart_output);
        }

        let mut out = ExecutionOutput::empty(self.config.core_id.clone(), self.config.isa_base);
        out.per_hart = per_hart_out;
        out.perf = perf;
        attach_v2_roi_metrics(
            &mut out.perf,
            &out.per_hart,
            &run_result.build.disassembly_file,
        )?;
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
                    "prepared BOOM provider or ISA differs from request".into(),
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
        let plan = self.build_launch_plan(run_dir, &build, multicore)?;
        let coverage_path = plan.coverage_path.clone();
        let mut cmd = Command::new(&plan.binary);
        cmd.args(&plan.args);
        cmd.current_dir(run_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        debug!("BOOM streaming command line: {}", command_display);

        let mut child = cmd.spawn().map_err(|source| {
            RocketError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("failed to capture BOOM stdout"))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("failed to capture BOOM stderr"))?;
        let stdout_handle = thread::spawn(move || -> Result<Vec<u8>, io::Error> {
            let mut buffer = Vec::new();
            BufReader::new(stdout_reader).read_to_end(&mut buffer)?;
            Ok(buffer)
        });
        let (stderr_tx, stderr_rx) =
            std::sync::mpsc::sync_channel::<String>(STREAMING_LOG_QUEUE_CAPACITY);
        let stderr_handle = thread::spawn(move || -> Result<Vec<String>, io::Error> {
            let mut lines = Vec::new();
            for line in BufReader::new(stderr_reader).lines() {
                let line = line?;
                if stderr_tx.send(line.clone()).is_err() {
                    break;
                }
                lines.push(line);
            }
            Ok(lines)
        });

        let timeout = self.config.timeout.map(|limit| {
            if multicore {
                limit.max(ExecutorConfig::MULTICORE_TIMEOUT_FLOOR)
            } else {
                limit
            }
        });
        let mut delta = StreamingOutputDelta::new();
        let mut stderr_lines = Vec::new();
        let mut pending_trace_lines = Vec::new();
        let mut trace = RocketTrace::default();
        let mut trace_parse_state = RocketTraceParseState::default();
        let started_at = Instant::now();
        let mut last_progress_at = Some(Instant::now());
        let mut timed_out = None;
        let mut completed_by_banner = false;
        let mut streaming_error = None;
        let status = loop {
            match stderr_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(line) => {
                    if boom_reports_completion(&line) {
                        completed_by_banner = true;
                        if boom_reports_failure(&line) {
                            warn!(
                                "BOOM emulator reported FAILED (line: {line}); treating the \
                                 banner as simulation termination and continuing to parse the \
                                 complete architectural trace"
                            );
                        }
                    }
                    stderr_lines.push(line.clone());
                    pending_trace_lines.push(line);
                    last_progress_at = Some(Instant::now());
                    if pending_trace_lines.len() >= STREAMING_TRACE_BATCH_LINES {
                        if let Err(error) = merge_pending_rocket_trace_lines(
                            &mut trace,
                            &mut trace_parse_state,
                            &mut pending_trace_lines,
                        ) {
                            streaming_error = Some(error);
                            break stop_boom_failed_child(&mut child)?;
                        }
                    }
                    if pending_trace_lines.is_empty() && trace_has_content(&trace) {
                        let ready =
                            match streaming_snapshot_from_rocket_trace(&trace, &tracers, false) {
                                Ok(ready) => ready,
                                Err(error) => {
                                    streaming_error = Some(error);
                                    break stop_boom_failed_child(&mut child)?;
                                }
                            };
                        let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
                        if !keep_going {
                            drop(stderr_rx);
                            let _ = kill_child_process_group(&mut child);
                            let _ = child.wait();
                            let stdout = join_boom_stdout(stdout_handle)?;
                            let stderr = join_boom_stderr(stderr_handle)?.join("\n");
                            persist_boom_stream_logs(run_dir, &stdout, &stderr)?;
                            return Ok(None);
                        }
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
            }

            // Some dual-hart BOOM wrappers report architectural completion but
            // keep the Verilator process alive in their terminal simulation
            // loop.  Once the wrapper's authoritative completion banner
            // (PASSED or FAILED) is observed, terminate the process group and
            // continue parsing the complete trace instead of misclassifying a
            // finished program as a timeout.
            if completed_by_banner {
                let _ = kill_child_process_group(&mut child);
                break child.wait()?;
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

        // A bounded reader may still hold lines after the child exits (or is
        // killed by the completion/timeout path).  Drain them before joining
        // the reader so it cannot remain blocked on a full channel.
        while let Ok(line) = stderr_rx.recv() {
            stderr_lines.push(line.clone());
            pending_trace_lines.push(line);
        }

        let stdout_bytes = join_boom_stdout(stdout_handle)?;
        let joined_stderr_lines = join_boom_stderr(stderr_handle)?;
        if joined_stderr_lines.len() > stderr_lines.len() {
            pending_trace_lines.extend(joined_stderr_lines[stderr_lines.len()..].iter().cloned());
            stderr_lines = joined_stderr_lines;
        }
        let stderr_path = run_dir.join("rocket_stderr.log");
        let stderr_text = stderr_lines.join("\n");
        persist_boom_stream_logs(run_dir, &stdout_bytes, &stderr_text)?;
        if let Some(error) = streaming_error {
            return Err(error);
        }
        merge_pending_rocket_trace_lines(
            &mut trace,
            &mut trace_parse_state,
            &mut pending_trace_lines,
        )?;
        emit_per_token_trace_logs(&stderr_path);

        if let Some(limit) = timed_out {
            return Err(RocketError::from(ProcessError::TimedOut {
                command: command_display,
                timeout: limit,
            }));
        }
        if !completed_by_banner && !status.success() {
            if trace_has_content(&trace) {
                emit_trace_alignment_diagnostics_from_paths(
                    &build.disassembly_file,
                    &build.executable_file,
                    &stderr_path,
                    &trace,
                );
            }
            return Err(RocketError::from(ProcessError::ProcessFailed {
                command: command_display,
                stderr: stderr_text,
            }));
        }
        let traceable_pcs = collect_traceable_pcs_from_tracers(&tracers);
        validate_duplicate_trace_events_from_path(&stderr_path, &traceable_pcs)?;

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

        if !trace_has_content(&trace) {
            return Err(RocketError::BuildElfError(
                "BOOM log contained no trace data".to_string(),
            ));
        }
        let ready = streaming_snapshot_from_rocket_trace(&trace, &tracers, true)?;
        if !delta.emit_per_hart_delta(&ready, true, emit) {
            return Ok(None);
        }
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let mut perf = extract_perf_metrics_from_rocket_trace(&stdout);
        attach_v2_roi_metrics(&mut perf, &ready, &build.disassembly_file)?;
        Ok(Some(perf))
    }
}

/// Whether the BOOM emulator reported its authoritative termination banner.
///
/// For a differential-fuzz harness the tohost/PASSED/FAILED verdict is only a
/// simulation-termination signal: the valuable artifact is the COMPLETE
/// architectural trace.  Both PASSED and FAILED banners therefore terminate a
/// run normally; the tohost result then surfaces (or not) as an ordinary
/// trace/diff observation instead of aborting the whole case.  Real trace
/// corruption is still caught by the downstream trace parsing and duplicate
/// event validation regardless of which banner was printed.
fn boom_reports_completion(line: &str) -> bool {
    line.contains("*** PASSED ***") || line.contains("*** FAILED ***")
}

fn boom_reports_failure(line: &str) -> bool {
    line.contains("*** FAILED ***")
}

fn streaming_snapshot_from_rocket_trace(
    trace: &RocketTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
) -> Result<BTreeMap<u32, HartExecutionOutput>, RocketError> {
    let mut per_hart = BTreeMap::new();
    let mut stable_before_cycle_by_hart = BTreeMap::new();
    for (hart_id, tracer) in tracers {
        let (hart_output, stable_before_cycle) = if trace.has_v2_for_hart(*hart_id) {
            (
                build_v2_execution_output(trace, *hart_id, tracer, final_snapshot)?,
                v2_stable_before_cycle_for_hart(trace, *hart_id, tracer),
            )
        } else {
            let trace_pc_map = build_trace_pc_map(tracer, tracer.trace_inst_count())?;
            let selected_token = select_trace_token_for_hart(trace, *hart_id, &trace_pc_map);
            (
                build_execution_output(trace, *hart_id, selected_token, tracer),
                selected_token
                    .and_then(|token| stable_before_cycle_for_token(trace, *hart_id, token))
                    .or_else(|| trace.max_cycle()),
            )
        };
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

fn join_boom_stdout(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
) -> Result<Vec<u8>, RocketError> {
    handle
        .join()
        .map_err(|_| RocketError::from(io::Error::other("BOOM stdout reader panicked")))?
        .map_err(RocketError::from)
}

fn join_boom_stderr(
    handle: thread::JoinHandle<Result<Vec<String>, io::Error>>,
) -> Result<Vec<String>, RocketError> {
    handle
        .join()
        .map_err(|_| RocketError::from(io::Error::other("BOOM stderr reader panicked")))?
        .map_err(RocketError::from)
}

fn persist_boom_stream_logs(
    run_dir: &Path,
    stdout: &[u8],
    stderr: &str,
) -> Result<(), RocketError> {
    for (name, contents) in [
        ("rocket_stdout.log", stdout),
        ("rocket_stderr.log", stderr.as_bytes()),
    ] {
        let path = run_dir.join(name);
        write_binary_file(&path, contents)
            .map_err(|source| RocketError::from(ProcessError::FileWriteFailed { path, source }))?;
    }
    Ok(())
}

fn stop_boom_failed_child(child: &mut std::process::Child) -> Result<ExitStatus, RocketError> {
    let _ = kill_child_process_group(child);
    child.wait().map_err(RocketError::from)
}

fn extract_perf_metrics_from_rocket_trace(stdout: &str) -> PerfMetrics {
    PerfMetrics {
        global_cycles: parse_global_cycles_from_text(stdout),
        ..Default::default()
    }
}

fn attach_v2_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), RocketError> {
    let v2_harts = per_hart
        .iter()
        .filter(|(_, output)| output.instructions.iter().any(|row| row.timing.is_v2()))
        .map(|(hart_id, _)| *hart_id)
        .collect::<Vec<_>>();
    if v2_harts.is_empty() {
        return Ok(());
    }

    let mut symbol_names = Vec::with_capacity(v2_harts.len() * 2);
    for hart_id in &v2_harts {
        symbol_names.push(format!("cx_roi_begin_h{hart_id}"));
        symbol_names.push(format!("cx_roi_end_h{hart_id}"));
    }
    let symbol_refs = symbol_names.iter().map(String::as_str).collect::<Vec<_>>();
    let symbols = dump_symbol_addrs(disassembly_path, &symbol_refs)?;

    for hart_id in v2_harts {
        let begin_name = format!("cx_roi_begin_h{hart_id}");
        let end_name = format!("cx_roi_end_h{hart_id}");
        let begin_pc = symbols.get(&begin_name).copied().ok_or_else(|| {
            RocketError::BuildElfError(format!(
                "missing ROI begin marker symbol {begin_name} in {}",
                disassembly_path.display()
            ))
        })?;
        let end_pc = symbols.get(&end_name).copied().ok_or_else(|| {
            RocketError::BuildElfError(format!(
                "missing ROI end marker symbol {end_name} in {}",
                disassembly_path.display()
            ))
        })?;
        let output = per_hart.get(&hart_id).expect("hart ID collected from map");
        let metrics = HartPerfMetrics::measure_roi(output, begin_pc, end_pc).map_err(|error| {
            RocketError::BuildElfError(format!(
                "failed to measure BOOM CX Trace V2 ROI for hart {hart_id}: {error}"
            ))
        })?;
        perf.per_hart.insert(hart_id, metrics);
    }
    Ok(())
}

fn token_matches(selected_token: Option<u64>, token: u64) -> bool {
    selected_token
        .map(|selected| selected == token)
        .unwrap_or(true)
}

fn legacy_event_matches_hart_and_token(
    requested_hart_id: u32,
    selected_token: Option<u64>,
    event_hart_id: Option<u32>,
    event_token: u64,
) -> bool {
    token_matches(selected_token, event_token)
        && event_hart_id.is_none_or(|event_hart_id| event_hart_id == requested_hart_id)
}

fn select_ranked_trace_token(
    scores: HashMap<u64, usize>,
    selection_scope: &'static str,
) -> Option<u64> {
    let mut ranked: Vec<(u64, usize)> = scores.into_iter().collect();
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
            "BOOM: falling back to trace token {} for {} with shared score {} across {:?}",
            selected_token, selection_scope, selected_score, tied_tokens
        );
    }

    Some(selected_token)
}

fn select_trace_token_for_trace_pc_map(
    trace: &RocketTrace,
    hart_id: u32,
    trace_pc_map: &[Vec<u64>],
) -> Option<u64> {
    let mut scores: HashMap<u64, usize> = HashMap::new();

    for pcs in trace_pc_map {
        for &pc in pcs {
            if let Some(writes) = trace.register_writes.get(&pc) {
                for write in writes {
                    if write.hart_id.is_some_and(|observed| observed != hart_id) {
                        continue;
                    }
                    *scores.entry(write.token).or_insert(0) += 1;
                }
            }

            if let Some(writes) = trace.memory_writes.get(&pc) {
                for write in writes {
                    if write.hart_id.is_some_and(|observed| observed != hart_id) {
                        continue;
                    }
                    *scores.entry(write.token).or_insert(0) += 1;
                }
            }

            for event in exception_events_for_pc(trace, pc) {
                if event.hart_id.is_some_and(|observed| observed != hart_id) {
                    continue;
                }
                *scores.entry(event.token).or_insert(0) += 1;
            }

            if let Some(entries) = trace.instruction_timings.get(&pc) {
                for entry in entries {
                    if entry.hart_id.is_some_and(|observed| observed != hart_id) {
                        continue;
                    }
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
) -> Option<u64> {
    let mapped_pc_count: usize = trace_pc_map.iter().map(|pcs| pcs.len()).sum();
    let selected_token = select_trace_token_for_trace_pc_map(trace, hart_id, trace_pc_map);
    if selected_token.is_none() {
        debug!(
            "BOOM: no trace token matched source PCs for hart {} across {} mapped PCs; refusing cross-hart fallback",
            hart_id, mapped_pc_count
        );
    }
    selected_token
}

fn stable_before_cycle_for_token(
    trace: &RocketTrace,
    hart_id: u32,
    selected_token: u64,
) -> Option<u64> {
    let mut stable = None;

    for writes in trace.register_writes.values() {
        for write in writes {
            if legacy_event_matches_hart_and_token(
                hart_id,
                Some(selected_token),
                write.hart_id,
                write.token,
            ) {
                stable = stable.max(write.timing.clk_start.or(write.timing.clk_end));
            }
        }
    }
    for writes in trace.memory_writes.values() {
        for write in writes {
            if legacy_event_matches_hart_and_token(
                hart_id,
                Some(selected_token),
                write.hart_id,
                write.token,
            ) {
                stable = stable.max(write.timing.clk_start.or(write.timing.clk_end));
            }
        }
    }
    for event in trace.exceptions.values() {
        if legacy_event_matches_hart_and_token(
            hart_id,
            Some(selected_token),
            event.hart_id,
            event.token,
        ) {
            stable = stable.max(event.timing.clk_start.or(event.timing.clk_end));
        }
    }
    for entries in trace.instruction_timings.values() {
        for entry in entries {
            if legacy_event_matches_hart_and_token(
                hart_id,
                Some(selected_token),
                entry.hart_id,
                entry.token,
            ) {
                stable = stable.max(entry.timing.clk_start.or(entry.timing.clk_end));
            }
        }
    }

    stable
}

fn ordered_v2_terminals(trace: &RocketTrace, hart_id: u32) -> Vec<&InstructionTrace> {
    let mut terminals = trace
        .instruction_timings
        .values()
        .flat_map(|entries| entries.iter())
        .filter(|entry| entry.hart_id == Some(hart_id) && entry.timing.is_v2())
        .collect::<Vec<_>>();
    terminals.sort_by_key(|entry| (entry.timing.term_seq, entry.timing.commit_slot));
    terminals
}

fn v2_register_value(
    trace: &RocketTrace,
    terminal: &InstructionTrace,
    register: &str,
) -> Option<u64> {
    trace
        .register_writes
        .get(&terminal.pc)?
        .iter()
        .find(|write| {
            write.hart_id == terminal.hart_id
                && write.token == terminal.token
                && write.register == register
        })
        .map(|write| write.value)
}

fn no_intervening_v2_interrupt(
    trace: &RocketTrace,
    hart: u32,
    first: &InstructionTrace,
    last: &InstructionTrace,
) -> bool {
    !trace
        .interrupt_cycles
        .get(&hart)
        .into_iter()
        .flatten()
        .any(|cycle| {
            first.timing.clk_end.is_some_and(|start| *cycle >= start)
                && last.timing.clk_end.is_some_and(|end| *cycle <= end)
        })
}

fn is_template_mepc_witness(
    trace: &RocketTrace,
    hart: u32,
    tracer: &Tracer,
    fault: &InstructionTrace,
    mepc: &InstructionTrace,
) -> bool {
    fault.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit)
        && mepc.insn == Some(0x3410_22f3)
        && mepc.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit)
        && mepc.timing.term_seq == fault.timing.term_seq.and_then(|seq| seq.checked_add(1))
        && tracer
            .instruction_for_pc(&fault.pc)
            .is_some_and(|row| row.trace_inst_local_index.is_some())
        && tracer
            .instruction_for_pc(&mepc.pc)
            .is_some_and(|row| row.trace_inst_local_index.is_none())
        && v2_register_value(trace, mepc, "x5") == Some(fault.pc)
        && no_intervening_v2_interrupt(trace, hart, fault, mepc)
}

fn v2_stable_before_cycle_for_hart(
    trace: &RocketTrace,
    hart_id: u32,
    tracer: &Tracer,
) -> Option<u64> {
    let terminals = ordered_v2_terminals(trace, hart_id);
    let latest = *terminals.last()?;
    if let Some(previous) = terminals.iter().rev().nth(1)
        && is_template_mepc_witness(trace, hart_id, tracer, previous, latest)
    {
        // The latest received row has entered our exact trap-handler mepc
        // prologue. Keep the still-unpublished fault row until the following
        // mcause witness resolves this contradictory normal-commit label.
        // Other source rows retain the ordinary one-terminal streaming lag.
        return previous.timing.clk_end;
    }
    latest.timing.clk_end
}

fn validate_v2_template_trap_witnesses(
    trace: &RocketTrace,
    hart: u32,
    tracer: &Tracer,
    terminals: &[&InstructionTrace],
    final_snapshot: bool,
) -> Result<(), RocketError> {
    for triple in terminals.windows(3) {
        let [fault, mepc, mcause] = triple else {
            unreachable!()
        };
        if !is_template_mepc_witness(trace, hart, tracer, fault, mepc)
            || mcause.insn != Some(0x3420_2373)
            || mcause.pc != mepc.pc.saturating_add(4)
            || mcause.timing.terminal_kind != Some(InstructionTerminalKind::ArchCommit)
            || mcause.timing.term_seq != mepc.timing.term_seq.and_then(|seq| seq.checked_add(1))
            || !tracer
                .instruction_for_pc(&mcause.pc)
                .is_some_and(|row| row.trace_inst_local_index.is_none())
            || !no_intervening_v2_interrupt(trace, hart, fault, mcause)
        {
            continue;
        }
        let Some(cause) = v2_register_value(trace, mcause, "x6").filter(|cause| cause >> 63 == 0)
        else {
            continue;
        };
        return Err(malformed_cxtrace(
            &format!(
                "hart={hart} token={} term_seq={:?} pc=0x{:x}",
                fault.token, fault.timing.term_seq, fault.pc
            ),
            format!(
                "[COMPARISON_EVIDENCE] BOOM normal CX Trace V2 commit conflicts with exact template trap-handler witness: mepc=0x{:x} (pc=0x{:x} token={}), mcause=0x{cause:x} (pc=0x{:x} token={}); no exception value was inferred from the opcode",
                fault.pc, mepc.pc, mepc.token, mcause.pc, mcause.token,
            ),
        ));
    }
    if final_snapshot && terminals.len() >= 2 {
        let fault = terminals[terminals.len() - 2];
        let mepc = terminals[terminals.len() - 1];
        if is_template_mepc_witness(trace, hart, tracer, fault, mepc) {
            return Err(malformed_cxtrace(
                &format!("hart={hart} token={} pc=0x{:x}", fault.token, fault.pc),
                "[COMPARISON_EVIDENCE] BOOM trace ended after exact template mepc witness but before mcause; normal-commit status is not yet comparable",
            ));
        }
    }
    Ok(())
}

fn build_v2_execution_output(
    trace: &RocketTrace,
    hart_id: u32,
    tracer: &Tracer,
    final_snapshot: bool,
) -> Result<HartExecutionOutput, RocketError> {
    let terminals = ordered_v2_terminals(trace, hart_id);
    validate_v2_template_trap_witnesses(trace, hart_id, tracer, &terminals, final_snapshot)?;

    let mut instructions = Vec::with_capacity(terminals.len());
    for terminal in terminals {
        if terminal.timing.terminal_kind == Some(InstructionTerminalKind::ArchCommit)
            && let Some(exception) =
                trace
                    .exceptions
                    .get(&(Some(hart_id), terminal.token, terminal.pc))
        {
            return Err(malformed_cxtrace(
                &format!(
                    "hart={hart_id} token={} pc=0x{:x}",
                    terminal.token, terminal.pc
                ),
                format!(
                    "[COMPARISON_EVIDENCE] BOOM normal CX Trace V2 commit conflicts with explicit exception for the same dynamic token: cause={}",
                    exception.cause
                ),
            ));
        }
        if !terminal.timing.is_consistent() {
            return Err(malformed_cxtrace(
                &format!(
                    "hart={} token={} pc=0x{:x}",
                    hart_id, terminal.token, terminal.pc
                ),
                "provider constructed an inconsistent V2 timing",
            ));
        }
        let Some(traced) = tracer.instruction_for_pc(&terminal.pc) else {
            if terminal.pc < 0x8000_0000 {
                // BOOM reports architectural BootROM commits before custom boot
                // transfers control to the loaded ELF.  They are valid dynamic
                // terminals but are framework execution outside the ELF/ROI,
                // so they must not be mapped to a testcase instruction.
                continue;
            }
            return Err(RocketError::BuildElfError(format!(
                "CX Trace V2 PC 0x{:x} for hart {} token {} is absent from the ELF dump",
                terminal.pc, hart_id, terminal.token
            )));
        };
        let instruction = traced
            .source_instruction
            .clone()
            .or_else(|| traced.parsed_disassembly.clone())
            .ok_or_else(|| {
                RocketError::BuildElfError(format!(
                    "failed to decode CX Trace V2 instruction at PC 0x{:x} (insn={:?})",
                    terminal.pc, terminal.insn
                ))
            })?;

        let mut register_writes = trace
            .register_writes
            .get(&terminal.pc)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .filter(|write| write.hart_id == Some(hart_id) && write.token == terminal.token)
            .map(|write| TraitRegisterValue {
                name: write.register.clone(),
                value: u128::from(write.value),
                observed_bits: None,
            })
            .collect::<Vec<_>>();
        register_writes.sort_by(|left, right| compare_register_names(&left.name, &right.name));

        let mut memory_writes = trace
            .memory_writes
            .get(&terminal.pc)
            .into_iter()
            .flat_map(|writes| writes.iter())
            .filter(|write| write.hart_id == Some(hart_id) && write.token == terminal.token)
            .flat_map(store_bytes_from_write)
            .map(|(addr, value)| TraitMemValue { addr, value })
            .collect::<Vec<_>>();
        memory_writes.sort_by_key(|write| write.addr);

        let exceptions =
            if terminal.timing.terminal_kind == Some(InstructionTerminalKind::PreciseTrap) {
                let event = trace
                    .exceptions
                    .get(&(Some(hart_id), terminal.token, terminal.pc))
                    .ok_or_else(|| {
                        RocketError::BuildElfError(format!(
                            "precise-trap token {} for hart {} has no exception cause",
                            terminal.token, hart_id
                        ))
                    })?;
                vec![
                    parse_hex_cause(&event.cause)
                        .map(|code| ExceptionCause::from_code(code, event.cause.clone()))
                        .unwrap_or_else(|| ExceptionCause::unknown(event.cause.clone())),
                ]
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

/// Build ExecutionOutput from Rocket trace
fn build_execution_output(
    trace: &RocketTrace,
    hart_id: u32,
    selected_token: Option<u64>,
    tracer: &Tracer,
) -> HartExecutionOutput {
    let mut observed_pcs = HashSet::new();
    for (pc, writes) in &trace.register_writes {
        if writes.iter().any(|write| {
            legacy_event_matches_hart_and_token(hart_id, selected_token, write.hart_id, write.token)
        }) {
            observed_pcs.insert(*pc);
        }
    }
    for (pc, writes) in &trace.memory_writes {
        if writes.iter().any(|write| {
            legacy_event_matches_hart_and_token(hart_id, selected_token, write.hart_id, write.token)
        }) {
            observed_pcs.insert(*pc);
        }
    }
    for event in trace.exceptions.values() {
        if legacy_event_matches_hart_and_token(hart_id, selected_token, event.hart_id, event.token)
        {
            observed_pcs.insert(event.pc);
        }
    }
    for (pc, entries) in &trace.instruction_timings {
        if entries.iter().any(|entry| {
            legacy_event_matches_hart_and_token(hart_id, selected_token, entry.hart_id, entry.token)
        }) {
            observed_pcs.insert(*pc);
        }
    }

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
                .filter(|write| {
                    legacy_event_matches_hart_and_token(
                        hart_id,
                        selected_token,
                        write.hart_id,
                        write.token,
                    )
                })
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
                .filter(|write| {
                    legacy_event_matches_hart_and_token(
                        hart_id,
                        selected_token,
                        write.hart_id,
                        write.token,
                    )
                })
                .flat_map(store_bytes_from_write)
                .map(|(addr, value)| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            let mut exception_opt: Option<(u64, u64, &ExceptionEvent)> = None;
            for event in exception_events_for_pc(trace, pc) {
                if !legacy_event_matches_hart_and_token(
                    hart_id,
                    selected_token,
                    event.hart_id,
                    event.token,
                ) {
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
                    if !legacy_event_matches_hart_and_token(
                        hart_id,
                        selected_token,
                        write.hart_id,
                        write.token,
                    ) {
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
                    if !legacy_event_matches_hart_and_token(
                        hart_id,
                        selected_token,
                        write.hart_id,
                        write.token,
                    ) {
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
            for event in exception_events_for_pc(trace, pc) {
                if !legacy_event_matches_hart_and_token(
                    hart_id,
                    selected_token,
                    event.hart_id,
                    event.token,
                ) {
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
            if let Some(entries) = trace.instruction_timings.get(&pc) {
                for entry in entries {
                    if !legacy_event_matches_hart_and_token(
                        hart_id,
                        selected_token,
                        entry.hart_id,
                        entry.token,
                    ) || !entry.timing.is_recorded()
                    {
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

