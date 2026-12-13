use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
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
use riscv_fuzz_plugin_api::metadata::FloatExtension;
use riscv_fuzz_plugin_api::streaming::{InstructionEvent, StreamingOutputDelta};
use riscv_fuzz_plugin_api::{
    AsmInstructionExecution, ExceptionCause, ExecutionOutput, HartExecutionOutput, HartPerfMetrics,
    ImplExecutionError, InstructionTerminalKind, InstructionTiming, LogParseError,
    MemValue as TraitMemValue, ParseError, PerHartTypedSequences, PerfMetrics, PreparedExecution,
    ProcessError,
    RegisterValue as TraitRegisterValue, canonicalize_register_name,
    configure_command_process_group, kill_child_process_group, typed_sequences_for_hart,
};
use riscv_fuzz_plugin_api::{ISABase, IsaExtensions};
use riscv_fuzz_toolchain::build_elf::{ElfBuildResult, build_elf_with_extensions};
use riscv_fuzz_toolchain::tracer::{
    DynamicInstructionRecord, TracedInstruction, Tracer, build_dynamic_hart_execution_output,
    build_raw_hart_execution_output, disassembly_symbol_address,
};
use riscv_instruction::{RegisterBank, RuntimeOperandAccess, RuntimeOperandUsage, RV32Extensions};

pub(crate) type PerHartAsm<'a> = &'a [(u32, &'a [String])];

// The RV32FD Verilator binary is a strict capability superset for integer and
// F-only requests, so the unified release matrix publishes just this one 1c
// artifact instead of three identical simulator builds.
const VEX_RV32_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C";
const VEX_RV32F_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C";
const VEX_RV32D_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C";
const VEX_RV32_COV_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV";
const VEX_RV32F_COV_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV";
const VEX_RV32D_COV_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV";
const VEX_RV32_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT";
const VEX_RV32F_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT";
const VEX_RV32D_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT";

fn capture_parse_error(source: ParseError) -> LogParseError {
    LogParseError::CaptureParseError { source }
}

fn parse_dec_u64_field(value: &str) -> Result<u64, LogParseError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_dec_u8_field(value: &str) -> Result<u8, LogParseError> {
    value.trim().parse().map_err(|source| {
        capture_parse_error(ParseError::IntParseError {
            value: value.trim().to_string(),
            source,
        })
    })
}

fn parse_dec_usize_field(value: &str) -> Result<usize, LogParseError> {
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

const VEX_RV32_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C";
const VEX_RV32D_2HART_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C";
const VEX_RV32_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV";
const VEX_RV32D_2HART_COV_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV";
const VEX_RV32_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV_LIGHT";
const VEX_RV32D_2HART_COV_LIGHT_BINARY_ENV: &str = "CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV_LIGHT";

#[derive(Debug, Clone, Serialize)]
pub struct ExceptionEvent {
    pub pc: u64,
    pub mcause: u64,
    pub mtval: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegisterWrite {
    pub pc: u64,
    pub reg: String,
    pub value: u64,
    pub cycle: u64,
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
    pub bytes: Vec<MemoryWriteByte>,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstructionTrace {
    pub pc: u64,
    pub cycle: u64,
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Serialize)]
struct VexV2Terminal {
    hart_id: u32,
    token: u64,
    pc: u64,
    insn: u32,
    cause: Option<u64>,
    timing: InstructionTiming,
}

#[derive(Debug, Clone, Default, Serialize)]
struct VexV2Trace {
    terminals: Vec<VexV2Terminal>,
    register_writes: HashMap<(u32, u64), Vec<RegisterWrite>>,
    memory_writes: HashMap<(u32, u64), Vec<MemoryWrite>>,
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

#[derive(Debug, Clone, Default, Serialize)]
pub struct VexTrace {
    register_writes: HashMap<TraceKey, Vec<RegisterWrite>>, // (hart, pc) -> writes
    memory_writes: HashMap<TraceKey, Vec<MemoryWrite>>,     // (hart, pc) -> writes
    exceptions: HashMap<TraceKey, ExceptionEvent>,          // (hart, pc) -> exception
    instruction_timings: HashMap<TraceKey, Vec<InstructionTrace>>, // (hart, pc) -> timing records
    v2: VexV2Trace,
}

impl VexTrace {
    fn has_content(&self) -> bool {
        !self.v2.terminals.is_empty()
            || !self.register_writes.is_empty()
            || !self.memory_writes.is_empty()
            || !self.exceptions.is_empty()
            || !self.instruction_timings.is_empty()
    }

    fn max_cycle_for_hart(&self, hart_id: u32) -> Option<u64> {
        if !self.v2.terminals.is_empty() {
            return self
                .v2
                .terminals
                .iter()
                .filter(|terminal| terminal.hart_id == hart_id)
                .filter_map(|terminal| terminal.timing.clk_end)
                .max();
        }
        self.instruction_timings
            .iter()
            .filter(|(key, _)| key.hart_id == hart_id)
            .flat_map(|(_, entries)| entries.iter())
            .filter_map(|entry| entry.timing.clk_start.or(entry.timing.clk_end))
            .max()
    }

    fn register_writes_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&[RegisterWrite]> {
        self.register_writes
            .get(&TraceKey::new(hart_id, pc))
            .map(Vec::as_slice)
    }

    fn exception_for_hart_pc(&self, hart_id: u32, pc: u64) -> Option<&ExceptionEvent> {
        self.exceptions.get(&TraceKey::new(hart_id, pc))
    }

    fn instruction_timings_for_hart_pc(
        &self,
        hart_id: u32,
        pc: u64,
    ) -> Option<&[InstructionTrace]> {
        self.instruction_timings
            .get(&TraceKey::new(hart_id, pc))
            .map(Vec::as_slice)
    }
}

#[derive(Debug, Clone, Default)]
struct RawVexTrace {
    register_writes: Vec<RegisterWrite>,
    memory_writes: Vec<MemoryWrite>,
    exceptions: Vec<RawExceptionEvent>,
    instruction_timings: Vec<InstructionTrace>,
}

impl RawVexTrace {
    fn push_register_write(&mut self, write: RegisterWrite) {
        self.register_writes.push(write);
    }

    fn push_memory_write(&mut self, write: MemoryWrite) {
        self.memory_writes.push(write);
    }

    fn push_exception(&mut self, event: ExceptionEvent, source: &'static str) {
        self.exceptions.push(RawExceptionEvent { event, source });
    }

    fn push_instruction_timing(&mut self, trace: InstructionTrace) {
        self.instruction_timings.push(trace);
    }

    fn finalize_default_hart(self) -> Result<VexTrace, LogParseError> {
        self.finalize_with_tracers(None)
    }

    fn finalize_with_tracers(
        self,
        tracers: Option<&BTreeMap<u32, Tracer>>,
    ) -> Result<VexTrace, LogParseError> {
        let mut trace = VexTrace::default();
        let mut attribution = HartAttribution::new(tracers);

        for event in self.into_ordered_events() {
            let hart_id = attribution.hart_for_pc(event.pc());
            match event {
                OrderedRawTraceEvent::RegisterWrite { write, .. } => {
                    trace
                        .register_writes
                        .entry(TraceKey::new(hart_id, write.pc))
                        .or_default()
                        .push(write);
                }
                OrderedRawTraceEvent::MemoryWrite { write, .. } => {
                    trace
                        .memory_writes
                        .entry(TraceKey::new(hart_id, write.pc))
                        .or_default()
                        .push(write);
                }
                OrderedRawTraceEvent::Exception { event, source, .. } => {
                    insert_exception_event(&mut trace.exceptions, hart_id, event, source)?;
                }
                OrderedRawTraceEvent::InstructionTiming { trace: timing, .. } => {
                    trace
                        .instruction_timings
                        .entry(TraceKey::new(hart_id, timing.pc))
                        .or_default()
                        .push(timing);
                }
            }
        }

        Ok(trace)
    }

    fn into_ordered_events(self) -> Vec<OrderedRawTraceEvent> {
        fn anchor_cycle(cycle: u64, timing: &InstructionTiming) -> u64 {
            timing.clk_start.or(timing.clk_end).unwrap_or(cycle)
        }

        let mut seq = 0u64;
        let mut out = Vec::with_capacity(
            self.register_writes.len()
                + self.memory_writes.len()
                + self.exceptions.len()
                + self.instruction_timings.len(),
        );

        for write in self.register_writes {
            out.push(OrderedRawTraceEvent::RegisterWrite {
                anchor_cycle: anchor_cycle(write.cycle, &write.timing),
                seq,
                write,
            });
            seq += 1;
        }
        for write in self.memory_writes {
            out.push(OrderedRawTraceEvent::MemoryWrite {
                anchor_cycle: anchor_cycle(write.cycle, &write.timing),
                seq,
                write,
            });
            seq += 1;
        }
        for raw in self.exceptions {
            out.push(OrderedRawTraceEvent::Exception {
                anchor_cycle: anchor_cycle(raw.event.cycle, &raw.event.timing),
                seq,
                event: raw.event,
                source: raw.source,
            });
            seq += 1;
        }
        for trace in self.instruction_timings {
            out.push(OrderedRawTraceEvent::InstructionTiming {
                anchor_cycle: anchor_cycle(trace.cycle, &trace.timing),
                seq,
                trace,
            });
            seq += 1;
        }

        out.sort_by_key(|event| (event.anchor_cycle(), event.seq()));
        out
    }
}

#[derive(Debug, Clone)]
struct RawExceptionEvent {
    event: ExceptionEvent,
    source: &'static str,
}

#[derive(Debug, Clone)]
enum OrderedRawTraceEvent {
    RegisterWrite {
        anchor_cycle: u64,
        seq: u64,
        write: RegisterWrite,
    },
    MemoryWrite {
        anchor_cycle: u64,
        seq: u64,
        write: MemoryWrite,
    },
    Exception {
        anchor_cycle: u64,
        seq: u64,
        event: ExceptionEvent,
        source: &'static str,
    },
    InstructionTiming {
        anchor_cycle: u64,
        seq: u64,
        trace: InstructionTrace,
    },
}

impl OrderedRawTraceEvent {
    fn anchor_cycle(&self) -> u64 {
        match self {
            Self::RegisterWrite { anchor_cycle, .. }
            | Self::MemoryWrite { anchor_cycle, .. }
            | Self::Exception { anchor_cycle, .. }
            | Self::InstructionTiming { anchor_cycle, .. } => *anchor_cycle,
        }
    }

    fn seq(&self) -> u64 {
        match self {
            Self::RegisterWrite { seq, .. }
            | Self::MemoryWrite { seq, .. }
            | Self::Exception { seq, .. }
            | Self::InstructionTiming { seq, .. } => *seq,
        }
    }

    fn pc(&self) -> u64 {
        match self {
            Self::RegisterWrite { write, .. } => write.pc,
            Self::MemoryWrite { write, .. } => write.pc,
            Self::Exception { event, .. } => event.pc,
            Self::InstructionTiming { trace, .. } => trace.pc,
        }
    }
}

struct HartAttribution {
    source_pc_candidates: HashMap<u64, Vec<u32>>,
    all_harts: Vec<u32>,
    last_explicit_hart: Option<u32>,
    next_fallback_index: usize,
}

impl HartAttribution {
    fn new(tracers: Option<&BTreeMap<u32, Tracer>>) -> Self {
        let mut source_pc_candidates: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut all_harts = Vec::new();

        if let Some(tracers) = tracers {
            for (&hart_id, tracer) in tracers {
                all_harts.push(hart_id);
                for instruction in tracer.instructions() {
                    if instruction.trace_inst_local_index.is_some() {
                        let entry = source_pc_candidates.entry(instruction.pc).or_default();
                        if !entry.contains(&hart_id) {
                            entry.push(hart_id);
                        }
                    }
                }
            }
            all_harts.sort_unstable();
        }

        if all_harts.is_empty() {
            all_harts.push(0);
        }

        Self {
            source_pc_candidates,
            all_harts,
            last_explicit_hart: None,
            next_fallback_index: 0,
        }
    }

    fn hart_for_pc(&mut self, pc: u64) -> u32 {
        let Some(candidates) = self.source_pc_candidates.get(&pc) else {
            return self
                .last_explicit_hart
                .unwrap_or_else(|| self.next_fallback_hart());
        };

        if candidates.len() == 1 {
            let hart_id = candidates[0];
            self.last_explicit_hart = Some(hart_id);
            return hart_id;
        }

        if let Some(hart_id) = self.last_explicit_hart
            && candidates.contains(&hart_id)
        {
            return hart_id;
        }

        let hart_id = candidates[self.next_fallback_index % candidates.len()];
        self.next_fallback_index = self.next_fallback_index.wrapping_add(1);
        self.last_explicit_hart = Some(hart_id);
        hart_id
    }

    fn next_fallback_hart(&mut self) -> u32 {
        let hart_id = self.all_harts[self.next_fallback_index % self.all_harts.len()];
        self.next_fallback_index = self.next_fallback_index.wrapping_add(1);
        hart_id
    }
}

#[derive(Debug, Clone)]
pub struct TraceConfig {
    pub reg_trace: PathBuf,
    pub freg_trace: PathBuf,
    pub mem_trace: PathBuf,
    pub log_trace: PathBuf,
    pub dbg_trace: PathBuf,
    pub exc_trace: PathBuf,
    pub cx_trace: PathBuf,
}

impl TraceConfig {
    pub fn from_run_directory<P: AsRef<Path>>(dir: P) -> Self {
        let dir = dir.as_ref();
        Self {
            reg_trace: dir.join("run.regTrace"),
            freg_trace: dir.join("run.fregTrace"),
            mem_trace: dir.join("run.memTrace"),
            log_trace: dir.join("run.logTrace"),
            dbg_trace: dir.join("run.debugTrace"),
            exc_trace: dir.join("run.excTrace"),
            cx_trace: dir.join("run.cxTrace"),
        }
    }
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

fn binary_contains_trace_markers(path: &Path, require_freg_trace: bool) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return false;
    }
    bytes
        .windows(b"run.regTrace".len())
        .any(|w| w == b"run.regTrace")
        && bytes
            .windows(b"run.memTrace".len())
            .any(|w| w == b"run.memTrace")
        && bytes
            .windows(b"run.logTrace".len())
            .any(|w| w == b"run.logTrace")
        && (!require_freg_trace
            || bytes
                .windows(b"run.fregTrace".len())
                .any(|w| w == b"run.fregTrace"))
}

#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub run_root: PathBuf,
    pub isa_base: ISABase,
    pub core_id: String,
    pub timeout: Option<Duration>,
    pub extension_override: Option<IsaExtensions>,
    pub allow_unaligned: bool,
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
            return Err(ImplExecutionError::Generic("Vex only supports RV32".into()));
        }
        Ok(Self {
            run_root,
            isa_base,
            core_id,
            timeout: Some(Self::DEFAULT_TIMEOUT),
            extension_override: None,
            allow_unaligned: false,
            coverage_mode: coverage::CoverageMode::Off,
        })
    }

    pub fn set_extension_override(&mut self, extensions: IsaExtensions) {
        self.extension_override = Some(extensions);
    }

    pub fn resolved_extensions(&self) -> IsaExtensions {
        let mut extensions = if let Some(map) = &self.extension_override {
            map.clone()
        } else {
            isa_profiles().for_isa(self.isa_base).extensions.clone()
        };

        // The fixed entry and trap wrapper use machine CSR instructions even
        // when the generated testcase ISA override omits Zicsr. Vex advertises
        // Zicsr in its RV32 profile; preserve the testcase extension contract
        // while enabling the wrapper's assembler to accept its own setup code.
        if let IsaExtensions::Rv32(values) = &mut extensions
            && !values.contains(&RV32Extensions::Zicsr)
        {
            values.push(RV32Extensions::Zicsr);
        }

        extensions
    }
}

pub struct VexExecutor {
    config: ExecutorConfig,
}

impl VexExecutor {
    pub fn new(config: ExecutorConfig) -> Self {
        Self { config }
    }

    fn resolved_float_extension(&self) -> FloatExtension {
        let extensions = self.config.resolved_extensions();
        isa_profiles()
            .for_isa(self.config.isa_base)
            .active_float_extension(&extensions)
    }

    fn nan_boxes_single_precision_fmv_w_x(&self) -> bool {
        self.resolved_float_extension() == FloatExtension::FD
    }

    /// Compile the program and run VexRiscv, but skip trace parsing / ExecutionOutput construction.
    ///
    /// Intended for fast batch workflows where only side-effects
    /// such as coverage.dat are needed.
    pub fn compile_and_run(&self, per_hart: PerHartAsm<'_>) -> Result<(), ImplExecutionError> {
        self.ensure_dir(&self.config.run_root)
            .map_err(ImplExecutionError::from)?;

        // Clean previous run traces (best-effort).
        let trace_cfg = TraceConfig::from_run_directory(&self.config.run_root);
        let _ = fs::remove_file(&trace_cfg.reg_trace);
        let _ = fs::remove_file(&trace_cfg.freg_trace);
        let _ = fs::remove_file(&trace_cfg.mem_trace);
        let _ = fs::remove_file(&trace_cfg.log_trace);
        let _ = fs::remove_file(&trace_cfg.dbg_trace);
        let _ = fs::remove_file(&trace_cfg.exc_trace);
        let _ = fs::remove_file(&trace_cfg.cx_trace);

        let build = self.build_program(per_hart)?;
        let harts = per_hart.len() as u32;
        self.run_vex(&build.executable_file, harts > 1)?;
        Ok(())
    }

    fn get_vex_binary(&self, multicore: bool) -> Result<PathBuf, ImplExecutionError> {
        let extensions = self.config.resolved_extensions();
        let profiles = isa_profiles();
        let profile = profiles.for_isa(self.config.isa_base);
        let float_choice = profile.active_float_extension(&extensions);

        let cov_mode = self.config.coverage_mode;
        let env_var = if float_choice == riscv_fuzz_plugin_api::metadata::FloatExtension::FD {
            match (multicore, cov_mode) {
                (false, coverage::CoverageMode::Off) => VEX_RV32D_BINARY_ENV,
                (false, coverage::CoverageMode::Full) => VEX_RV32D_COV_BINARY_ENV,
                (false, coverage::CoverageMode::Light) => VEX_RV32D_COV_LIGHT_BINARY_ENV,
                (true, coverage::CoverageMode::Off) => VEX_RV32D_2HART_BINARY_ENV,
                (true, coverage::CoverageMode::Full) => VEX_RV32D_2HART_COV_BINARY_ENV,
                (true, coverage::CoverageMode::Light) => VEX_RV32D_2HART_COV_LIGHT_BINARY_ENV,
            }
        } else if float_choice == riscv_fuzz_plugin_api::metadata::FloatExtension::F {
            match (multicore, cov_mode) {
                (false, coverage::CoverageMode::Off) => VEX_RV32F_BINARY_ENV,
                (false, coverage::CoverageMode::Full) => VEX_RV32F_COV_BINARY_ENV,
                (false, coverage::CoverageMode::Light) => VEX_RV32F_COV_LIGHT_BINARY_ENV,
                (true, coverage::CoverageMode::Off) => VEX_RV32D_2HART_BINARY_ENV,
                (true, coverage::CoverageMode::Full) => VEX_RV32D_2HART_COV_BINARY_ENV,
                (true, coverage::CoverageMode::Light) => VEX_RV32D_2HART_COV_LIGHT_BINARY_ENV,
            }
        } else {
            match (multicore, cov_mode) {
                (false, coverage::CoverageMode::Off) => VEX_RV32_BINARY_ENV,
                (false, coverage::CoverageMode::Full) => VEX_RV32_COV_BINARY_ENV,
                (false, coverage::CoverageMode::Light) => VEX_RV32_COV_LIGHT_BINARY_ENV,
                (true, coverage::CoverageMode::Off) => VEX_RV32_2HART_BINARY_ENV,
                (true, coverage::CoverageMode::Full) => VEX_RV32_2HART_COV_BINARY_ENV,
                (true, coverage::CoverageMode::Light) => VEX_RV32_2HART_COV_LIGHT_BINARY_ENV,
            }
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

        let resolved = PathBuf::from(&path);

        if !resolved.exists() {
            return Err(ImplExecutionError::Generic(format!(
                "Vex binary not found at: {}",
                resolved.display()
            )));
        }

        let require_freg_trace = matches!(
            float_choice,
            riscv_fuzz_plugin_api::metadata::FloatExtension::F
                | riscv_fuzz_plugin_api::metadata::FloatExtension::FD
        );
        if multicore && !binary_contains_trace_markers(&resolved, require_freg_trace) {
            let markers = if require_freg_trace {
                "run.regTrace/run.fregTrace/run.memTrace/run.logTrace"
            } else {
                "run.regTrace/run.memTrace/run.logTrace"
            };
            return Err(ImplExecutionError::Generic(format!(
                "Vex multicore binary {} lacks required trace markers ({markers})",
                resolved.display(),
            )));
        }

        Ok(resolved)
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
            .map_err(|e| ImplExecutionError::Generic(format!("Vex asm build error: {e}")))?;
        fs::write(&asm_path, asm).map_err(ImplExecutionError::from)?;
        let ext = self.config.resolved_extensions();
        build_elf_with_extensions(&asm_path, &ext, linker_script())
            .map_err(|e| ImplExecutionError::Generic(format!("Vex ELF build failed: {e}")))
    }

    fn run_vex(&self, elf_path: &Path, multicore: bool) -> Result<(), ImplExecutionError> {
        let vex = self.get_vex_binary(multicore)?;
        if !is_command_available(&vex) {
            return Err(ImplExecutionError::Generic(format!(
                "Vex binary not found: {}",
                vex.display()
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

        let mut cmd = Command::new(vex);
        // Run in run_root and pass relative path to avoid odd path handling in wrapper
        let rel = elf_path.file_name().map(|s| s.to_owned()).ok_or_else(|| {
            ImplExecutionError::Generic(format!(
                "built ELF path has no file name: {}",
                elf_path.display()
            ))
        })?;
        cmd.arg(rel)
            .current_dir(&self.config.run_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }
        info!("Running Vex: {:?}", cmd);

        let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
        let start = Instant::now();
        let trace_cfg = TraceConfig::from_run_directory(&self.config.run_root);
        let mut last_progress_at = Some(Instant::now());
        let mut last_trace_size = 0u64;
        let mut child = cmd.spawn().map_err(|e| ProcessError::SpawnFailed {
            command: "vex_rv32".into(),
            source: e,
        })?;

        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture vex stdout".into()))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture vex stderr".into()))?;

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
                ImplExecutionError::Generic(format!("vex_rv32 try_wait failed: {e}"))
            })? {
                break status;
            }
            let current_trace_size = vex_trace_size(&trace_cfg);
            if current_trace_size != last_trace_size {
                last_trace_size = current_trace_size;
                last_progress_at = Some(Instant::now());
            }
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ImplExecutionError::from(ProcessError::TimedOut {
                    command: "vex_rv32".into(),
                    timeout,
                }));
            }
            thread::sleep(Duration::from_millis(10));
        };

        let stdout_bytes = stdout_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("vex stdout reader panicked".into()))??;
        let stderr_bytes = stderr_handle
            .join()
            .map_err(|_| ImplExecutionError::Generic("vex stderr reader panicked".into()))??;

        let dur = Instant::now().duration_since(start);
        info!("Vex finished in {:?}", dur);
        if dur > timeout {
            warn!("Vex run exceeded timeout {:?}", timeout);
        }

        let out_all = String::from_utf8_lossy(&stdout_bytes).to_string();
        let err_all = String::from_utf8_lossy(&stderr_bytes).to_string();
        fs::write(self.config.run_root.join("vex_stdout.log"), &out_all)
            .map_err(ImplExecutionError::from)?;
        if !err_all.trim().is_empty() {
            fs::write(self.config.run_root.join("vex_stderr.log"), &err_all)
                .map_err(ImplExecutionError::from)?;
        }

        if !status.success() {
            error!("Vex exited with code {:?}", status.code());
            return Err(ImplExecutionError::Generic(format!(
                "Vex exited with non-zero status: {:?}\nstderr: {}",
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

    /// Preserve typed pseudo-expansion identities for completed/replay runs;
    /// the streaming path already uses this mapping.
    pub fn execute_with_typed_sequences<P: AsRef<Path>>(
        &self,
        run_root: P,
        per_hart: PerHartAsm<'_>,
        typed_sequences: Option<PerHartTypedSequences<'_>>,
    ) -> Result<ExecutionOutput, ImplExecutionError> {
        let run_root = run_root.as_ref();
        self.ensure_dir(run_root)
            .map_err(ImplExecutionError::from)?;

        // Clean previous run traces
        let trace_cfg = TraceConfig::from_run_directory(run_root);
        let _ = fs::remove_file(&trace_cfg.reg_trace);
        let _ = fs::remove_file(&trace_cfg.freg_trace);
        let _ = fs::remove_file(&trace_cfg.mem_trace);
        let _ = fs::remove_file(&trace_cfg.log_trace);
        let _ = fs::remove_file(&trace_cfg.dbg_trace);
        let _ = fs::remove_file(&trace_cfg.exc_trace);
        let _ = fs::remove_file(&trace_cfg.cx_trace);

        let build = self.build_program(per_hart)?;
        let harts = per_hart.len() as u32;
        self.run_vex(&build.executable_file, harts > 1)?;

        let trace = parse_vex_traces(&trace_cfg).map_err(ImplExecutionError::from)?;
        if !trace.has_content() {
            return Err(ImplExecutionError::Generic(format!(
                "Vex trace files are empty in {}; wrapper likely lacks tracing support",
                run_root.display()
            )));
        }

        let mut perf = extract_perf_metrics_from_vex_trace(
            self.config.isa_base,
            self.config.core_id.clone(),
            harts,
            false,
            run_root,
            &build.disassembly_file,
            &trace,
        )?;

        let mut per_hart_out = BTreeMap::new();
        let nan_box_single_precision_fmv_w_x = self.nan_boxes_single_precision_fmv_w_x();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = vex_section_labels_for_hart(harts, hart_id);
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
            let hart_output = build_execution_output_with_fmv_w_x_fixups(
                &trace,
                hart_id,
                &tracer,
                nan_box_single_precision_fmv_w_x,
            );
            per_hart_out.insert(hart_id, hart_output);
        }
        populate_vex_roi_metrics(&mut perf, &per_hart_out, &build.disassembly_file)?;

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
        self.ensure_dir(run_root)
            .map_err(ImplExecutionError::from)?;
        let build = self.build_program(per_hart)?;
        let harts = per_hart.len() as u32;
        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = vex_section_labels_for_hart(harts, hart_id);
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
        self.ensure_dir(run_root)
            .map_err(ImplExecutionError::from)?;
        let trace_cfg = TraceConfig::from_run_directory(run_root);
        remove_vex_trace_files(&trace_cfg);
        let build = if let Some(prepared) = prepared {
            if prepared.core_id != self.config.core_id || prepared.isa_base != self.config.isa_base
            {
                return Err(ImplExecutionError::Generic(
                    "prepared Vex provider or ISA differs from request".into(),
                ));
            }
            riscv_fuzz_toolchain::open_committed_elf(run_root, prepared)
                .map_err(ImplExecutionError::Generic)?
        } else {
            self.build_program(per_hart)?
        };
        let harts = per_hart.len() as u32;

        let mut tracers = BTreeMap::new();
        for (hart_id, hart_insts) in per_hart.iter().copied() {
            let section_labels = vex_section_labels_for_hart(harts, hart_id);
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

        let vex = self.get_vex_binary(harts > 1)?;
        if !is_command_available(&vex) {
            return Err(ImplExecutionError::Generic(format!(
                "Vex binary not found: {}",
                vex.display()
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
        let rel = build
            .executable_file
            .file_name()
            .map(|value| value.to_owned())
            .ok_or_else(|| {
                ImplExecutionError::Generic(format!(
                    "built ELF path has no file name: {}",
                    build.executable_file.display()
                ))
            })?;
        let mut cmd = Command::new(vex);
        cmd.arg(rel)
            .current_dir(&self.config.run_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref cov) = coverage_path {
            cmd.arg(format!("+covfile={}", cov.display()));
        }
        configure_command_process_group(&mut cmd);
        let command_display = format!("{:?}", cmd);
        info!("Running Vex streaming: {command_display}");

        let mut child = cmd.spawn().map_err(|source| {
            ImplExecutionError::from(ProcessError::SpawnFailed {
                command: command_display.clone(),
                source,
            })
        })?;
        let stdout_reader = child
            .stdout
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture vex stdout".into()))?;
        let stderr_reader = child
            .stderr
            .take()
            .ok_or_else(|| ImplExecutionError::Generic("failed to capture vex stderr".into()))?;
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
        let nan_box_single_precision_fmv_w_x = self.nan_boxes_single_precision_fmv_w_x();
        let mut last_seen_trace_size = 0u64;
        let mut last_parsed_trace_size = 0u64;
        let mut last_progress_at = Some(Instant::now());
        let mut timed_out = None;
        let status = loop {
            let current_size = vex_trace_size(&trace_cfg);
            if current_size != last_seen_trace_size {
                last_seen_trace_size = current_size;
                last_progress_at = Some(Instant::now());
            } else if current_size != last_parsed_trace_size {
                last_parsed_trace_size = current_size;
                let trace = parse_vex_traces_with_tracers(&trace_cfg, &tracers)?;
                if trace.has_content() {
                    let ready = streaming_snapshot_from_vex_trace(
                        &trace,
                        &tracers,
                        false,
                        nan_box_single_precision_fmv_w_x,
                    );
                    let keep_going = delta.emit_per_hart_delta(&ready, false, emit);
                    if !keep_going {
                        let _ = kill_child_process_group(&mut child);
                        let _ = child.wait();
                        let _ = join_byte_thread(stdout_handle, "stdout")?;
                        let _ = join_byte_thread(stderr_handle, "stderr")?;
                        return Ok(None);
                    }
                }
            }

            if let Some(exit_status) = child.try_wait().map_err(|error| {
                ImplExecutionError::Generic(format!("vex_rv32 try_wait failed: {error}"))
            })? {
                break exit_status;
            }
            let timeout = self.config.timeout.unwrap_or(Duration::from_secs(10));
            if last_progress_at.is_some_and(|last| last.elapsed() >= timeout) {
                timed_out = Some(timeout);
                let _ = kill_child_process_group(&mut child);
                break child.wait().map_err(ImplExecutionError::from)?;
            }
            thread::sleep(Duration::from_millis(25));
        };

        let stdout_bytes = join_byte_thread(stdout_handle, "stdout")?;
        let stderr_bytes = join_byte_thread(stderr_handle, "stderr")?;
        let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();
        fs::write(self.config.run_root.join("vex_stdout.log"), &stdout)
            .map_err(ImplExecutionError::from)?;
        if !stderr.trim().is_empty() {
            fs::write(self.config.run_root.join("vex_stderr.log"), &stderr)
                .map_err(ImplExecutionError::from)?;
        }

        if let Some(timeout) = timed_out {
            return Err(ImplExecutionError::from(ProcessError::TimedOut {
                command: command_display,
                timeout,
            }));
        }
        if !status.success() {
            return Err(ImplExecutionError::Generic(format!(
                "Vex exited with non-zero status: {:?}\nstderr: {}",
                status.code(),
                stderr
            )));
        }

        let trace = parse_vex_traces_with_tracers(&trace_cfg, &tracers)?;
        if !trace.has_content() {
            return Err(ImplExecutionError::Generic(format!(
                "Vex trace files are empty in {}; wrapper likely lacks tracing support",
                run_root.display()
            )));
        }
        let ready = streaming_snapshot_from_vex_trace(
            &trace,
            &tracers,
            true,
            nan_box_single_precision_fmv_w_x,
        );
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
        populate_vex_roi_metrics(&mut perf, &ready, &build.disassembly_file)?;
        Ok(Some(perf))
    }
}

fn remove_vex_trace_files(trace_cfg: &TraceConfig) {
    let _ = fs::remove_file(&trace_cfg.reg_trace);
    let _ = fs::remove_file(&trace_cfg.freg_trace);
    let _ = fs::remove_file(&trace_cfg.mem_trace);
    let _ = fs::remove_file(&trace_cfg.log_trace);
    let _ = fs::remove_file(&trace_cfg.dbg_trace);
    let _ = fs::remove_file(&trace_cfg.exc_trace);
    let _ = fs::remove_file(&trace_cfg.cx_trace);
}

fn vex_trace_size(trace_cfg: &TraceConfig) -> u64 {
    [
        &trace_cfg.reg_trace,
        &trace_cfg.freg_trace,
        &trace_cfg.mem_trace,
        &trace_cfg.log_trace,
        &trace_cfg.dbg_trace,
        &trace_cfg.exc_trace,
        &trace_cfg.cx_trace,
    ]
    .into_iter()
    .map(|path| {
        fs::metadata(path)
            .map(|metadata| metadata.len())
            .unwrap_or(0)
    })
    .sum()
}

fn streaming_snapshot_from_vex_trace(
    trace: &VexTrace,
    tracers: &BTreeMap<u32, Tracer>,
    final_snapshot: bool,
    nan_box_single_precision_fmv_w_x: bool,
) -> BTreeMap<u32, HartExecutionOutput> {
    let per_hart = tracers
        .iter()
        .map(|(hart_id, tracer)| {
            (
                *hart_id,
                build_execution_output_with_fmv_w_x_fixups(
                    trace,
                    *hart_id,
                    tracer,
                    nan_box_single_precision_fmv_w_x,
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if final_snapshot {
        per_hart
    } else {
        let stable_before_cycle_by_hart = tracers
            .keys()
            .map(|hart_id| (*hart_id, trace.max_cycle_for_hart(*hart_id)))
            .collect::<BTreeMap<_, _>>();
        filter_per_hart_output_for_streaming(&per_hart, tracers, &stable_before_cycle_by_hart)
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
    if instruction_requires_memory_write(op) {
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

fn join_byte_thread(
    handle: thread::JoinHandle<Result<Vec<u8>, io::Error>>,
    stream_name: &str,
) -> Result<Vec<u8>, ImplExecutionError> {
    handle
        .join()
        .map_err(|_| ImplExecutionError::Generic(format!("vex {stream_name} reader panicked")))?
        .map_err(ImplExecutionError::from)
}

fn extract_perf_metrics_from_vex_trace(
    _isa_base: ISABase,
    _riscv_impl: String,
    _harts: u32,
    _perf_enabled: bool,
    run_dir: &Path,
    _dump_path: &Path,
    _trace: &VexTrace,
) -> Result<PerfMetrics, ImplExecutionError> {
    let stdout_path = run_dir.join("vex_stdout.log");
    let stdout = fs::read_to_string(&stdout_path).map_err(|err| {
        ImplExecutionError::from(io::Error::new(
            err.kind(),
            format!(
                "failed to read Vex stdout log {}: {err}",
                stdout_path.display()
            ),
        ))
    })?;

    Ok(PerfMetrics {
        global_cycles: parse_global_cycles_from_text(&stdout),
        ..Default::default()
    })
}

fn populate_vex_roi_metrics(
    perf: &mut PerfMetrics,
    per_hart: &BTreeMap<u32, HartExecutionOutput>,
    disassembly_path: &Path,
) -> Result<(), ImplExecutionError> {
    for (&hart_id, output) in per_hart {
        // Legacy Vex wrappers provide cycle annotations but no dynamic CX
        // Trace V2 identity for framework marker rows. Their architectural
        // output remains usable; ROI performance metadata is optional and
        // must not convert a normal tohost exit into an execution failure.
        if !output.instructions.iter().any(|row| row.timing.is_v2()) {
            continue;
        }
        let begin_symbol = format!("cx_roi_begin_h{hart_id}");
        let end_symbol = format!("cx_roi_end_h{hart_id}");
        let begin_pc = disassembly_symbol_address(disassembly_path, &begin_symbol)
            .map_err(ImplExecutionError::from)?
            .ok_or_else(|| {
                ImplExecutionError::Generic(format!(
                    "Vex disassembly is missing ROI symbol {begin_symbol}"
                ))
            })?;
        let end_pc = disassembly_symbol_address(disassembly_path, &end_symbol)
            .map_err(ImplExecutionError::from)?
            .ok_or_else(|| {
                ImplExecutionError::Generic(format!(
                    "Vex disassembly is missing ROI symbol {end_symbol}"
                ))
            })?;
        let roi = HartPerfMetrics::measure_roi(output, begin_pc, end_pc).map_err(|error| {
            ImplExecutionError::Generic(format!(
                "Vex hart {hart_id} ROI measurement failed: {error}"
            ))
        })?;
        perf.per_hart.insert(hart_id, roi);
    }
    Ok(())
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

fn instruction_requires_memory_write(opcode: &str) -> bool {
    scalar_store_width(opcode).is_some() || opcode.starts_with("sc.") || opcode.starts_with("amo")
}

fn add_memory_write_record(
    mem_map: &mut HashMap<u64, (u64, u8)>,
    timing_opt: &mut Option<(u64, InstructionTiming)>,
    consumed_mem_writes: &mut HashSet<(u64, u64, u64, usize, u64)>,
    mw: &MemoryWrite,
) -> bool {
    let key = (mw.pc, mw.cycle, mw.addr, mw.width, mw.value);
    if !consumed_mem_writes.insert(key) {
        return false;
    }
    for b in &mw.bytes {
        mem_map
            .entry(b.addr)
            .and_modify(|e| {
                if mw.cycle >= e.0 {
                    *e = (mw.cycle, b.value)
                }
            })
            .or_insert((mw.cycle, b.value));
    }
    if timing_opt.is_none() && mw.timing.is_recorded() {
        *timing_opt = Some((mw.cycle, mw.timing.clone()));
    }
    true
}

#[derive(Debug, Default)]
struct AssociatedMemoryWrites {
    writes_by_pc: HashMap<u64, Vec<MemoryWrite>>,
    shifted_cycles_by_pc: HashMap<u64, HashSet<u64>>,
}

impl AssociatedMemoryWrites {
    fn observed_pcs(&self, trace: &VexTrace, hart_id: u32) -> Vec<u64> {
        let mut observed_pcs = trace
            .register_writes
            .keys()
            .chain(trace.exceptions.keys())
            .filter(|key| key.hart_id == hart_id)
            .map(|key| key.pc)
            .collect::<HashSet<_>>();
        observed_pcs.extend(self.writes_by_pc.keys().copied());

        for (key, entries) in &trace.instruction_timings {
            if key.hart_id != hart_id {
                continue;
            }
            if entries
                .iter()
                .any(|entry| !self.is_shifted_proxy_timing(key.pc, entry.cycle))
            {
                observed_pcs.insert(key.pc);
            }
        }

        observed_pcs.into_iter().collect()
    }

    fn writes_for_pc(&self, pc: u64) -> Option<&[MemoryWrite]> {
        self.writes_by_pc.get(&pc).map(Vec::as_slice)
    }

    fn is_shifted_proxy_timing(&self, pc: u64, cycle: u64) -> bool {
        self.shifted_cycles_by_pc
            .get(&pc)
            .is_some_and(|cycles| cycles.contains(&cycle))
    }
}

fn associate_memory_writes(
    trace: &VexTrace,
    hart_id: u32,
    tracer: &Tracer,
) -> AssociatedMemoryWrites {
    let instructions = tracer.instructions();
    let pc_to_index = instructions
        .iter()
        .enumerate()
        .map(|(index, instruction)| (instruction.pc, index))
        .collect::<HashMap<_, _>>();

    let mut associated = AssociatedMemoryWrites::default();
    for (key, writes) in &trace.memory_writes {
        if key.hart_id != hart_id {
            continue;
        }
        let logged_pc = key.pc;
        for write in writes {
            let target_pc =
                remap_memory_write_pc(trace, hart_id, instructions, &pc_to_index, logged_pc, write);
            if target_pc != logged_pc {
                associated
                    .shifted_cycles_by_pc
                    .entry(logged_pc)
                    .or_default()
                    .insert(write.cycle);
            }
            let mut adjusted = write.clone();
            adjusted.pc = target_pc;
            associated
                .writes_by_pc
                .entry(target_pc)
                .or_default()
                .push(adjusted);
        }
    }

    associated
}

fn remap_memory_write_pc(
    trace: &VexTrace,
    hart_id: u32,
    instructions: &[TracedInstruction],
    pc_to_index: &HashMap<u64, usize>,
    logged_pc: u64,
    write: &MemoryWrite,
) -> u64 {
    let Some(&logged_index) = pc_to_index.get(&logged_pc) else {
        return logged_pc;
    };
    let Some(previous) = logged_index
        .checked_sub(1)
        .and_then(|index| instructions.get(index))
    else {
        return logged_pc;
    };
    if !instruction_may_write_memory(previous) {
        return logged_pc;
    }
    if !instruction_activity_matches_memory_write(trace, hart_id, previous.pc, write) {
        return logged_pc;
    }
    previous.pc
}

fn instruction_may_write_memory(instruction: &TracedInstruction) -> bool {
    let opcode = instruction
        .disassembly
        .split_whitespace()
        .next()
        .unwrap_or_default();
    matches!(
        opcode,
        "sb" | "sh"
            | "sw"
            | "sd"
            | "sq"
            | "c.sb"
            | "c.sh"
            | "c.sw"
            | "c.sd"
            | "c.swsp"
            | "c.sdsp"
            | "fsh"
            | "fsw"
            | "fsd"
            | "fsq"
            | "c.fsw"
            | "c.fsd"
            | "c.fswsp"
            | "c.fsdsp"
            | "cbo.zero"
            | "cm.push"
    ) || opcode.starts_with("amo")
        || opcode.starts_with("ssamo")
        || opcode.starts_with("sc.")
}

fn instruction_activity_matches_memory_write(
    trace: &VexTrace,
    hart_id: u32,
    pc: u64,
    write: &MemoryWrite,
) -> bool {
    trace
        .register_writes_for_hart_pc(hart_id, pc)
        .is_some_and(|writes| {
            writes.iter().any(|register_write| {
                trace_timing_matches_memory_write(
                    register_write.cycle,
                    &register_write.timing,
                    write,
                )
            })
        })
        || trace
            .instruction_timings_for_hart_pc(hart_id, pc)
            .is_some_and(|entries| {
                entries.iter().any(|entry| {
                    trace_timing_matches_memory_write(entry.cycle, &entry.timing, write)
                })
            })
}

fn trace_timing_matches_memory_write(
    trace_cycle: u64,
    trace_timing: &InstructionTiming,
    write: &MemoryWrite,
) -> bool {
    if trace_cycle == write.cycle {
        return true;
    }
    timing_windows_match(trace_timing, &write.timing)
}

fn timing_windows_match(left: &InstructionTiming, right: &InstructionTiming) -> bool {
    if let (Some(left_end), Some(right_end)) = (left.clk_end, right.clk_end)
        && left_end == right_end
    {
        return match (left.clk_start, right.clk_start) {
            (Some(left_start), Some(right_start)) => left_start <= right_start,
            _ => true,
        };
    }
    matches!(
        (left.clk_start, right.clk_start),
        (Some(left_start), Some(right_start)) if left_start == right_start
    )
}

fn build_execution_output_with_fmv_w_x_fixups(
    trace: &VexTrace,
    hart_id: u32,
    tracer: &Tracer,
    nan_box_single_precision_fmv_w_x: bool,
) -> HartExecutionOutput {
    if !trace.v2.terminals.is_empty() {
        return build_v2_execution_output(trace, hart_id, tracer, nan_box_single_precision_fmv_w_x);
    }
    let mut consumed_mem_writes: HashSet<(u64, u64, u64, usize, u64)> = HashSet::new();
    let associated_memory = associate_memory_writes(trace, hart_id, tracer);
    let observed_pcs = associated_memory.observed_pcs(trace, hart_id);
    let fmv_w_x_fixups =
        fmv_w_x_register_fixups(trace, hart_id, tracer, nan_box_single_precision_fmv_w_x);

    build_raw_hart_execution_output(
        tracer,
        hart_id,
        observed_pcs,
        |pc| {
            let mut reg_map: HashMap<String, (u64, u64)> = HashMap::new();
            if let Some(writes) = trace.register_writes_for_hart_pc(hart_id, pc) {
                for write in writes {
                    reg_map
                        .entry(write.reg.clone())
                        .and_modify(|entry| {
                            if write.cycle >= entry.0 {
                                *entry = (write.cycle, write.value);
                            }
                        })
                        .or_insert((write.cycle, write.value));
                }
            }
            if let Some(overrides) = fmv_w_x_fixups.get(&pc) {
                for (name, value) in overrides {
                    if let Some((_, current_value)) = reg_map.get_mut(name) {
                        *current_value = *value;
                    } else {
                        reg_map.insert(name.clone(), (u64::MAX, *value));
                    }
                }
            }
            let mut regs = reg_map
                .into_iter()
                .map(|(name, (_cycle, value))| TraitRegisterValue {
                    name,
                    value: u128::from(value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            regs.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.value.cmp(&b.value)));
            regs
        },
        |pc| {
            let mut mem_map: HashMap<u64, (u64, u8)> = HashMap::new();
            if let Some(writes) = memory_writes_for_instruction_pc(&associated_memory, pc) {
                for write in writes {
                    let mut ignored_timing = None;
                    add_memory_write_record(
                        &mut mem_map,
                        &mut ignored_timing,
                        &mut consumed_mem_writes,
                        write,
                    );
                }
            }
            let mut mems = mem_map
                .into_iter()
                .map(|(addr, (_cycle, value))| TraitMemValue { addr, value })
                .collect::<Vec<_>>();
            mems.sort_by_key(|mem| mem.addr);
            mems
        },
        |pc| {
            trace
                .exception_for_hart_pc(hart_id, pc)
                .map(|event| {
                    vec![ExceptionCause::from_code(
                        event.mcause,
                        format!("0x{:x}", event.mcause),
                    )]
                })
                .unwrap_or_default()
        },
        |pc| {
            let mut timing_opt: Option<(u64, InstructionTiming)> = None;
            if let Some(writes) = memory_writes_for_instruction_pc(&associated_memory, pc) {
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
            if let Some(entries) = trace.instruction_timings_for_hart_pc(hart_id, pc) {
                for entry in entries {
                    if associated_memory.is_shifted_proxy_timing(pc, entry.cycle) {
                        continue;
                    }
                    match &mut timing_opt {
                        Some((best_cycle, best_timing)) if entry.cycle >= *best_cycle => {
                            *best_cycle = entry.cycle;
                            *best_timing = entry.timing.clone();
                        }
                        None => timing_opt = Some((entry.cycle, entry.timing.clone())),
                        _ => {}
                    }
                }
            }
            timing_opt.map(|(_, timing)| timing).unwrap_or_default()
        },
    )
}

fn build_v2_execution_output(
    trace: &VexTrace,
    hart_id: u32,
    tracer: &Tracer,
    nan_box_single_precision_fmv_w_x: bool,
) -> HartExecutionOutput {
    let fmv_fixups =
        v2_fmv_w_x_register_fixups(trace, hart_id, tracer, nan_box_single_precision_fmv_w_x);
    let records = trace
        .v2
        .terminals
        .iter()
        .filter(|terminal| terminal.hart_id == hart_id)
        .map(|terminal| {
            let mut register_writes = trace
                .v2
                .register_writes
                .get(&(hart_id, terminal.token))
                .into_iter()
                .flatten()
                .map(|write| TraitRegisterValue {
                    name: write.reg.clone(),
                    value: u128::from(write.value),
                    observed_bits: None,
                })
                .collect::<Vec<_>>();
            if let Some(overrides) = fmv_fixups.get(&terminal.token) {
                for (name, value) in overrides {
                    if let Some(existing) = register_writes.iter_mut().find(|w| w.name == *name) {
                        existing.value = u128::from(*value);
                    } else {
                        register_writes.push(TraitRegisterValue {
                            name: name.clone(),
                            value: u128::from(*value),
                            observed_bits: None,
                        });
                    }
                }
            }
            register_writes.sort_by(|left, right| left.name.cmp(&right.name));

            let mut memory_writes = trace
                .v2
                .memory_writes
                .get(&(hart_id, terminal.token))
                .into_iter()
                .flatten()
                .flat_map(|write| write.bytes.iter())
                .map(|byte| TraitMemValue {
                    addr: byte.addr,
                    value: byte.value,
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
                timing: terminal.timing.clone(),
                machine_encoding: None,
            }
        });
    build_dynamic_hart_execution_output(tracer, hart_id, records)
}

fn fmv_w_x_register_fixups(
    trace: &VexTrace,
    hart_id: u32,
    tracer: &Tracer,
    nan_box_single_precision_fmv_w_x: bool,
) -> HashMap<u64, HashMap<String, u64>> {
    let mut latest_integer_regs = HashMap::<String, u64>::new();
    let mut fixups = HashMap::<u64, HashMap<String, u64>>::new();

    for instruction in tracer.instructions() {
        if let Some((dest_freg, source_xreg)) = fmv_w_x_operands(instruction)
            && let Some(source_value) = latest_integer_regs.get(&source_xreg).copied()
        {
            let corrected = if nan_box_single_precision_fmv_w_x {
                0xFFFF_FFFF_0000_0000u64 | (source_value & 0xFFFF_FFFF)
            } else {
                source_value & 0xFFFF_FFFF
            };
            fixups
                .entry(instruction.pc)
                .or_default()
                .insert(dest_freg, corrected);
        }

        if let Some(writes) = trace.register_writes_for_hart_pc(hart_id, instruction.pc) {
            for write in writes {
                if write.reg.starts_with('x') {
                    latest_integer_regs.insert(write.reg.clone(), write.value & 0xFFFF_FFFF);
                }
            }
        }
    }

    fixups
}

/// VexRiscv does not trace FP register writes (run.fregTrace is empty), so the
/// v2 path needs the same `fmv.w.x` destination reconstruction the legacy path
/// gets from [`fmv_w_x_register_fixups`]. Walk this hart's terminals in token
/// order, tracking the latest integer register values, and synthesize the FP
/// destination write for each `fmv.w.x` from its source x-register value.
fn v2_fmv_w_x_register_fixups(
    trace: &VexTrace,
    hart_id: u32,
    tracer: &Tracer,
    nan_box_single_precision_fmv_w_x: bool,
) -> HashMap<u64, HashMap<String, u64>> {
    let mut latest_integer_regs = HashMap::<String, u64>::new();
    let mut fixups = HashMap::<u64, HashMap<String, u64>>::new();

    let mut terminals = trace
        .v2
        .terminals
        .iter()
        .filter(|terminal| terminal.hart_id == hart_id)
        .collect::<Vec<_>>();
    terminals.sort_by_key(|terminal| terminal.token);

    for terminal in terminals {
        if let Some(instruction) = tracer.instruction_for_pc(&terminal.pc)
            && let Some((dest_freg, source_xreg)) = fmv_w_x_operands(instruction)
            && let Some(source_value) = latest_integer_regs.get(&source_xreg).copied()
        {
            let corrected = if nan_box_single_precision_fmv_w_x {
                0xFFFF_FFFF_0000_0000u64 | (source_value & 0xFFFF_FFFF)
            } else {
                source_value & 0xFFFF_FFFF
            };
            fixups
                .entry(terminal.token)
                .or_default()
                .insert(dest_freg, corrected);
        }
        if let Some(writes) = trace.v2.register_writes.get(&(hart_id, terminal.token)) {
            for write in writes {
                if write.reg.starts_with('x') {
                    latest_integer_regs.insert(write.reg.clone(), write.value & 0xFFFF_FFFF);
                }
            }
        }
    }

    fixups
}

fn fmv_w_x_operands(instruction: &TracedInstruction) -> Option<(String, String)> {
    if opcode(&instruction.disassembly) != Some("fmv.w.x") {
        return None;
    }

    let parsed = instruction
        .parsed_disassembly
        .as_ref()
        .or(instruction.source_instruction.as_ref())?;
    let mut dest = None;
    let mut src = None;

    for operand in parsed.register_operands() {
        match (operand.usage, operand.register.bank) {
            (RuntimeOperandUsage::Destination, RegisterBank::FloatingPoint) => {
                dest = Some(format!("f{}", operand.register.physical_number));
            }
            (RuntimeOperandUsage::Source, RegisterBank::Integer) => {
                src = Some(format!("x{}", operand.register.physical_number));
            }
            _ => {}
        }
    }

    Some((dest?, src?))
}

fn memory_writes_for_instruction_pc(
    associated_memory: &AssociatedMemoryWrites,
    pc: u64,
) -> Option<&[MemoryWrite]> {
    associated_memory.writes_for_pc(pc)
}

fn vex_section_labels_for_hart(
    harts: u32,
    hart_id: u32,
) -> &'static [(&'static str, &'static str)] {
    match (harts > 1, hart_id) {
        (true, 0) => &[("cx_roi_begin_h0:", "cx_roi_end_h0:")],
        (true, 1) => &[("cx_roi_begin_h1:", "cx_roi_end_h1:")],
        _ => &[("testcase_code:", "exit:")],
    }
}

fn timing_from_groups(
    clk_start: Option<&str>,
    clk_end: Option<&str>,
    clk_span: Option<&str>,
) -> Result<InstructionTiming, LogParseError> {
    let parse_optional = |value: Option<&str>| -> Result<Option<u64>, LogParseError> {
        value.map(parse_dec_u64_field).transpose()
    };
    Ok(InstructionTiming::new(
        parse_optional(clk_start)?,
        parse_optional(clk_end)?,
        parse_optional(clk_span)?,
    ))
}

fn insert_exception_event(
    exceptions: &mut HashMap<TraceKey, ExceptionEvent>,
    hart_id: u32,
    event: ExceptionEvent,
    source: &str,
) -> Result<(), LogParseError> {
    let key = TraceKey::new(hart_id, event.pc);
    if let Some(previous) = exceptions.get(&key) {
        return Err(LogParseError::InvalidLineFormat {
            line: if previous.mcause == event.mcause
                && previous.mtval == event.mtval
                && previous.cycle == event.cycle
                && previous.timing == event.timing
            {
                format!(
                    "duplicate Vex exception at pc=0x{:x} from {}",
                    event.pc, source
                )
            } else {
                format!(
                    "conflicting Vex exception at pc=0x{:x} from {}: prev(mcause=0x{:x}, mtval=0x{:x}, cycle={}) new(mcause=0x{:x}, mtval=0x{:x}, cycle={})",
                    event.pc,
                    source,
                    previous.mcause,
                    previous.mtval,
                    previous.cycle,
                    event.mcause,
                    event.mtval,
                    event.cycle
                )
            },
        });
    }
    exceptions.insert(key, event);
    Ok(())
}

fn resolve_trace_cycle(raw_cycle: Option<&str>, fallback: &mut u64) -> Result<u64, LogParseError> {
    if let Some(raw) = raw_cycle {
        parse_dec_u64_field(raw)
    } else {
        let current = *fallback;
        *fallback += 1;
        Ok(current)
    }
}

// Vex run.regTrace lines:
// "PC 80000024 : reg[ 8] = 12345678"
// "4245 PC 80000024 : reg[ 8] = 12345678 clk_start=4240 clk_end=4245 clk_span=6"
static RE_REG_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<time>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+reg\[\s*(?P<reg>\d+)\s*\]\s*=\s*(?:0x)?(?P<val>[0-9a-fA-F]+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))?$",
    )
    .unwrap()
});
static RE_TIMING_ONLY: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<time>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))$",
    )
    .unwrap()
});
// Vex run.memTrace lines (writes):
// Legacy format: "PC 8000008e W SZ 4 @80000140 = 0x00000015"
// New format (with optional leading timestamp):
// "364 PC 80000008 : MEM[0x80000310] <= 4 bytes : 0x12345678"
static RE_MEM_WRITE_NEW: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<time>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+MEM\[(?:0x)?(?P<addr>[0-9a-fA-F]+)\]\s+<=\s+(?P<size>\d+)\s+bytes\s+:\s+0x(?P<value>[0-9a-fA-F]+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))?$",
    )
    .unwrap()
});
static RE_MEM_WRITE_OLD: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<time>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)\s+W\s+SZ\s+(?P<size>\d+)\s+@(?P<addr>[0-9a-fA-F]+)\s+=\s*(?:0x)?(?P<value>[0-9a-fA-F]+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))?$",
    )
    .unwrap()
});
// Vex legacy run.debugTrace lines:
// "TRAP PC 80000044 MCAUSE 0x80000004 MTVAL 0x5e2fc750 time=402"
static RE_TRAP: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"TRAP\s+PC\s+([0-9a-fA-F]+)\s+MCAUSE\s+0x([0-9a-fA-F]+)\s+MTVAL\s+0x([0-9a-fA-F]+)\s+time=(\d+)").unwrap()
});

// run.excTrace lines (optional, newer format used by some harnesses):
// "time=402 pc=0x80000044 cause=11 interrupt=0 badaddr=0x00000073 desc=machine ecall"
static RE_EXC_TRACE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^time=(\d+)\s+pc=0x([0-9a-fA-F]+)\s+cause=(\d+)\s+interrupt=(\d+)\s+badaddr=0x([0-9a-fA-F]+)",
    )
    .unwrap()
});
// Newer Vex main.cpp emits exception logs into run.logTrace as:
// "EXC pc=0x80000044 cause=11"
static RE_EXC_LOG: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
            r"^EXC\s+pc=0x(?P<pc>[0-9a-fA-F]+)\s+cause=(?P<cause>\d+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))?$",
        )
        .unwrap()
});
// Vex run.fregTrace lines (optional leading timestamp):
// "954 PC 800000dc : f[00] = 0x3fc000003fc00000"
static RE_FREG_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<time>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+f\[\s*(?P<reg>\d+)\s*\]\s*=\s*0x(?P<val>[0-9a-fA-F]+)(?:\s+clk_start=(?P<clk_start>\d+)\s+clk_end=(?P<clk_end>\d+)\s+clk_span=(?P<clk_span>\d+))?$",
    )
        .unwrap()
});

static RE_V2_REG_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?P<cycle>\d+)\s+PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+reg\[\s*(?P<reg>\d+)\s*\]\s*=\s*(?:0x)?(?P<val>[0-9a-fA-F]+).*\bhart=(?P<hart>\d+)\s+token=(?P<token>\d+)\b",
    )
    .unwrap()
});

static RE_V2_FREG_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?:(?P<cycle>\d+)\s+)?PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+f\[\s*(?P<reg>\d+)\s*\]\s*=\s*0x(?P<val>[0-9a-fA-F]+).*\bhart=(?P<hart>\d+)\s+token=(?P<token>\d+)\b(?:.*\bwriteback_cycle=(?P<writeback_cycle>\d+))?",
    )
    .unwrap()
});

static RE_V2_MEM_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*(?P<cycle>\d+)\s+PC\s+(?P<pc>[0-9a-fA-F]+)\s+:\s+MEM\[(?:0x)?(?P<addr>[0-9a-fA-F]+)\]\s+<=\s+(?P<size>\d+)\s+bytes\s+:\s+0x(?P<value>[0-9a-fA-F]+).*\bhart=(?P<hart>\d+)\s+token=(?P<token>\d+)\b",
    )
    .unwrap()
});

fn malformed_vex_v2(line: &str, detail: impl AsRef<str>) -> LogParseError {
    LogParseError::InvalidLineFormat {
        line: format!("malformed Vex CXTRACE v2 ({}): {line}", detail.as_ref()),
    }
}

fn cx_required<'a>(
    fields: &'a HashMap<&str, &str>,
    key: &str,
    line: &str,
) -> Result<&'a str, LogParseError> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| malformed_vex_v2(line, format!("missing {key}")))
}

fn cx_dec_u64(fields: &HashMap<&str, &str>, key: &str, line: &str) -> Result<u64, LogParseError> {
    let raw = cx_required(fields, key, line)?;
    raw.parse::<u64>()
        .map_err(|_| malformed_vex_v2(line, format!("invalid decimal {key}={raw}")))
}

fn cx_dec_u32(fields: &HashMap<&str, &str>, key: &str, line: &str) -> Result<u32, LogParseError> {
    let value = cx_dec_u64(fields, key, line)?;
    u32::try_from(value)
        .map_err(|_| malformed_vex_v2(line, format!("{key} does not fit u32: {value}")))
}

fn cx_hex_u64(raw: &str, line: &str, key: &str) -> Result<u64, LogParseError> {
    let digits = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(digits, 16)
        .map_err(|_| malformed_vex_v2(line, format!("invalid hexadecimal {key}={raw}")))
}

fn parse_vex_v2_trace(cfg: &TraceConfig) -> Result<VexV2Trace, LogParseError> {
    if !cfg.cx_trace.exists() {
        return Ok(VexV2Trace::default());
    }
    let file = File::open(&cfg.cx_trace).map_err(|source| LogParseError::LogFileReadError {
        path: cfg.cx_trace.clone(),
        source,
    })?;
    let mut trace = VexV2Trace::default();
    let mut header_fields = HashSet::<String>::new();
    let required_header = [
        "trace_version",
        "cycle_domain",
        "cycle_base",
        "interval",
        "start_kind",
        "end_kind",
        "core",
        "harts",
        "isa",
        "build_config",
    ];
    let mut seen_tokens = HashSet::<(u32, u64)>::new();
    let mut fp_writebacks = Vec::<(u32, u64, u64, u8, u64)>::new();
    let mut legacy_fp_writeback_count = 0usize;
    let mut next_term_seq = HashMap::<u32, u64>::new();
    let mut next_instret_seq = HashMap::<u32, u64>::new();

    for raw_line in BufReader::new(file).lines() {
        let line = raw_line.map_err(|source| LogParseError::LogFileReadError {
            path: cfg.cx_trace.clone(),
            source,
        })?;
        if !line.starts_with("CXTRACE ") {
            if let Some((key, _)) = line.trim().split_once('=')
                && required_header.contains(&key)
            {
                header_fields.insert(key.to_string());
            }
            continue;
        }
        let fields = line
            .split_whitespace()
            .skip(1)
            .filter_map(|word| word.split_once('='))
            .collect::<HashMap<_, _>>();
        if fields.get("v").copied() == Some("2")
            && fields.get("event").copied() == Some("writeback")
            && fields.get("core").copied() == Some("VexRiscv")
            && fields.get("rd_kind").copied() == Some("f")
        {
            let hart_id = cx_dec_u32(&fields, "hart", &line)?;
            let token = cx_dec_u64(&fields, "token", &line)?;
            let cycle = cx_dec_u64(&fields, "cycle", &line)?;
            let rd = cx_dec_u64(&fields, "rd", &line)?;
            let rd = u8::try_from(rd)
                .map_err(|_| malformed_vex_v2(&line, "floating destination does not fit u8"))?;
            if rd >= 32 {
                return Err(malformed_vex_v2(
                    &line,
                    format!("floating destination is out of range: {rd}"),
                ));
            }
            if let Some(value) = fields.get("value") {
                let value = cx_hex_u64(value, &line, "value")?;
                fp_writebacks.push((hart_id, token, cycle, rd, value));
            } else {
                // Binaries predating the self-contained writeback record only
                // identify the destination here. Keep their fregTrace fallback
                // working while making a partially upgraded trace an error.
                legacy_fp_writeback_count += 1;
            }
            continue;
        }
        if fields.get("v").copied() != Some("2")
            || fields.get("event").copied() != Some("inst_terminal")
        {
            continue;
        }
        if cx_required(&fields, "core", &line)? != "VexRiscv" {
            return Err(malformed_vex_v2(&line, "wrong core"));
        }
        if cx_required(&fields, "start_kind", &line)? != "backend_alloc" {
            return Err(malformed_vex_v2(&line, "wrong start_kind"));
        }

        let hart_id = cx_dec_u32(&fields, "hart", &line)?;
        let token = cx_dec_u64(&fields, "token", &line)?;
        let term_seq = cx_dec_u64(&fields, "term_seq", &line)?;
        let commit_slot = cx_dec_u32(&fields, "commit_slot", &line)?;
        let pc = cx_hex_u64(cx_required(&fields, "pc", &line)?, &line, "pc")?;
        let insn_u64 = cx_hex_u64(cx_required(&fields, "insn", &line)?, &line, "insn")?;
        let insn =
            u32::try_from(insn_u64).map_err(|_| malformed_vex_v2(&line, "insn exceeds 32 bits"))?;
        let insn_len = cx_dec_u32(&fields, "insn_len", &line)?;
        let start_cycle = cx_dec_u64(&fields, "start_cycle", &line)?;
        let end_cycle = cx_dec_u64(&fields, "end_cycle", &line)?;
        let span = cx_dec_u64(&fields, "span", &line)?;
        let retired = cx_dec_u32(&fields, "retired", &line)?;
        let trap = cx_dec_u32(&fields, "trap", &line)?;
        let _privilege = cx_dec_u32(&fields, "priv", &line)?;

        let terminal_kind = match cx_required(&fields, "end_kind", &line)? {
            "arch_commit" if retired == 1 && trap == 0 => InstructionTerminalKind::ArchCommit,
            "precise_trap" if retired == 0 && trap == 1 => InstructionTerminalKind::PreciseTrap,
            _ => return Err(malformed_vex_v2(&line, "inconsistent terminal kind")),
        };
        let cause = match terminal_kind {
            InstructionTerminalKind::ArchCommit => {
                if cx_required(&fields, "cause", &line)? != "none" {
                    return Err(malformed_vex_v2(&line, "normal cause must be none"));
                }
                0
            }
            InstructionTerminalKind::PreciseTrap => cx_dec_u64(&fields, "cause", &line)?,
        };
        if !matches!(insn_len, 2 | 4) || (insn_len == 2 && insn > 0xffff) {
            return Err(malformed_vex_v2(&line, "invalid instruction width"));
        }
        if start_cycle == 0 || end_cycle < start_cycle || span != end_cycle - start_cycle + 1 {
            return Err(malformed_vex_v2(&line, "invalid inclusive cycle interval"));
        }
        if commit_slot != 0 {
            return Err(malformed_vex_v2(
                &line,
                "single-issue Vex commit_slot is not zero",
            ));
        }
        if !seen_tokens.insert((hart_id, token)) {
            return Err(malformed_vex_v2(&line, "duplicate hart/token terminal"));
        }
        let expected_term = next_term_seq.entry(hart_id).or_insert(0);
        if term_seq != *expected_term {
            return Err(malformed_vex_v2(
                &line,
                format!("term_seq={term_seq}, expected {}", *expected_term),
            ));
        }
        *expected_term += 1;

        let instret_seq = match terminal_kind {
            InstructionTerminalKind::ArchCommit => {
                let logged = cx_dec_u64(&fields, "instret_seq", &line)?;
                let expected = next_instret_seq.entry(hart_id).or_insert(0);
                if logged != *expected {
                    return Err(malformed_vex_v2(
                        &line,
                        format!("instret_seq={logged}, expected {}", *expected),
                    ));
                }
                *expected += 1;
                Some(logged)
            }
            InstructionTerminalKind::PreciseTrap => {
                if cx_required(&fields, "instret_seq", &line)? != "-" {
                    return Err(malformed_vex_v2(&line, "trap instret_seq must be -"));
                }
                None
            }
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
        trace.terminals.push(VexV2Terminal {
            hart_id,
            token,
            pc,
            insn,
            cause: (terminal_kind == InstructionTerminalKind::PreciseTrap).then_some(cause),
            timing,
        });
    }

    let missing_header = required_header
        .iter()
        .filter(|field| !header_fields.contains(**field))
        .copied()
        .collect::<Vec<_>>();
    if !missing_header.is_empty() {
        return Err(malformed_vex_v2(
            "<header>",
            format!("missing run header fields: {}", missing_header.join(", ")),
        ));
    }
    if trace.terminals.is_empty() {
        return Err(malformed_vex_v2(
            "<trace>",
            "run.cxTrace contains no instruction terminals",
        ));
    }

    if cfg.reg_trace.exists() {
        let file =
            File::open(&cfg.reg_trace).map_err(|source| LogParseError::LogFileReadError {
                path: cfg.reg_trace.clone(),
                source,
            })?;
        for raw_line in BufReader::new(file).lines() {
            let line = raw_line.map_err(|source| LogParseError::LogFileReadError {
                path: cfg.reg_trace.clone(),
                source,
            })?;
            let Some(cap) = RE_V2_REG_WRITE.captures(&line) else {
                continue;
            };
            let hart_id = parse_dec_u64_field(&cap["hart"])? as u32;
            let token = parse_dec_u64_field(&cap["token"])?;
            let reg = parse_dec_u8_field(&cap["reg"])?;
            if reg == 0 {
                continue;
            }
            trace
                .register_writes
                .entry((hart_id, token))
                .or_default()
                .push(RegisterWrite {
                    pc: parse_hex_u64_field(&cap["pc"])?,
                    reg: format!("x{reg}"),
                    value: parse_hex_u64_field(&cap["val"])?,
                    cycle: parse_dec_u64_field(&cap["cycle"])?,
                    timing: InstructionTiming::default(),
                });
        }
    }
    if !fp_writebacks.is_empty() && legacy_fp_writeback_count != 0 {
        return Err(malformed_vex_v2(
            "<trace>",
            "mixed floating writeback records with and without value",
        ));
    }
    if !fp_writebacks.is_empty() {
        for (hart_id, token, cycle, reg, value) in fp_writebacks {
            let pc = trace
                .terminals
                .iter()
                .find(|terminal| terminal.hart_id == hart_id && terminal.token == token)
                .ok_or_else(|| {
                    malformed_vex_v2(
                        "<trace>",
                        format!(
                            "floating writeback references missing terminal hart={hart_id} token={token}"
                        ),
                    )
                })?
                .pc;
            trace
                .register_writes
                .entry((hart_id, token))
                .or_default()
                .push(RegisterWrite {
                    pc,
                    reg: format!("f{reg}"),
                    value,
                    cycle,
                    timing: InstructionTiming::default(),
                });
        }
    } else if cfg.freg_trace.exists() {
        let file =
            File::open(&cfg.freg_trace).map_err(|source| LogParseError::LogFileReadError {
                path: cfg.freg_trace.clone(),
                source,
            })?;
        for raw_line in BufReader::new(file).lines() {
            let line = raw_line.map_err(|source| LogParseError::LogFileReadError {
                path: cfg.freg_trace.clone(),
                source,
            })?;
            let Some(cap) = RE_V2_FREG_WRITE.captures(&line) else {
                continue;
            };
            let hart_id = parse_dec_u64_field(&cap["hart"])? as u32;
            let token = parse_dec_u64_field(&cap["token"])?;
            let cycle = cap
                .name("writeback_cycle")
                .or_else(|| cap.name("cycle"))
                .map(|value| parse_dec_u64_field(value.as_str()))
                .transpose()?
                .unwrap_or(0);
            trace
                .register_writes
                .entry((hart_id, token))
                .or_default()
                .push(RegisterWrite {
                    pc: parse_hex_u64_field(&cap["pc"])?,
                    reg: format!("f{}", parse_dec_u8_field(&cap["reg"])?),
                    value: parse_hex_u64_field(&cap["val"])?,
                    cycle,
                    timing: InstructionTiming::default(),
                });
        }
    }
    if cfg.mem_trace.exists() {
        let file =
            File::open(&cfg.mem_trace).map_err(|source| LogParseError::LogFileReadError {
                path: cfg.mem_trace.clone(),
                source,
            })?;
        for raw_line in BufReader::new(file).lines() {
            let line = raw_line.map_err(|source| LogParseError::LogFileReadError {
                path: cfg.mem_trace.clone(),
                source,
            })?;
            let Some(cap) = RE_V2_MEM_WRITE.captures(&line) else {
                continue;
            };
            let hart_id = parse_dec_u64_field(&cap["hart"])? as u32;
            let token = parse_dec_u64_field(&cap["token"])?;
            let addr = parse_hex_u64_field(&cap["addr"])?;
            let value = parse_hex_u64_field(&cap["value"])?;
            let width = parse_dec_usize_field(&cap["size"])?;
            let bytes = (0..width)
                .map(|offset| MemoryWriteByte {
                    addr: addr + offset as u64,
                    value: ((value >> (offset * 8)) & 0xff) as u8,
                })
                .collect();
            trace
                .memory_writes
                .entry((hart_id, token))
                .or_default()
                .push(MemoryWrite {
                    pc: parse_hex_u64_field(&cap["pc"])?,
                    addr,
                    value,
                    width,
                    bytes,
                    cycle: parse_dec_u64_field(&cap["cycle"])?,
                    timing: InstructionTiming::default(),
                });
        }
    }

    Ok(trace)
}

fn parse_vex_traces(cfg: &TraceConfig) -> Result<VexTrace, LogParseError> {
    parse_vex_traces_inner(cfg, None)
}

fn parse_vex_traces_with_tracers(
    cfg: &TraceConfig,
    tracers: &BTreeMap<u32, Tracer>,
) -> Result<VexTrace, LogParseError> {
    parse_vex_traces_inner(cfg, Some(tracers))
}

fn parse_vex_traces_inner(
    cfg: &TraceConfig,
    tracers: Option<&BTreeMap<u32, Tracer>>,
) -> Result<VexTrace, LogParseError> {
    let v2 = parse_vex_v2_trace(cfg)?;
    if !v2.terminals.is_empty() {
        return Ok(VexTrace {
            v2,
            ..VexTrace::default()
        });
    }
    let mut trace = RawVexTrace::default();
    // Parse regTrace
    let mut cycle: u64 = 0;
    if cfg.reg_trace.exists() {
        let f = File::open(&cfg.reg_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.reg_trace.clone(),
            source: e,
        })?;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.reg_trace.clone(),
                source: e,
            })?;
            if let Some(cap) = RE_REG_WRITE.captures(&line) {
                let line_cycle =
                    resolve_trace_cycle(cap.name("time").map(|m| m.as_str()), &mut cycle)?;
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let reg_num = parse_dec_u8_field(cap.name("reg").unwrap().as_str())?;
                let val = parse_hex_u64_field(cap.name("val").unwrap().as_str())?;
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                let name = format!("x{}", reg_num);
                trace.push_register_write(RegisterWrite {
                    pc,
                    reg: name,
                    value: val,
                    cycle: line_cycle,
                    timing: timing.clone(),
                });
                if timing.is_recorded() {
                    trace.push_instruction_timing(InstructionTrace {
                        pc,
                        cycle: line_cycle,
                        timing,
                    });
                }
            } else if let Some(cap) = RE_TIMING_ONLY.captures(&line) {
                let line_cycle =
                    resolve_trace_cycle(cap.name("time").map(|m| m.as_str()), &mut cycle)?;
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                if timing.is_recorded() {
                    trace.push_instruction_timing(InstructionTrace {
                        pc,
                        cycle: line_cycle,
                        timing,
                    });
                }
            }
        }
    }
    // Parse fregTrace (FP register writes)
    if cfg.freg_trace.exists() {
        let f = File::open(&cfg.freg_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.freg_trace.clone(),
            source: e,
        })?;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.freg_trace.clone(),
                source: e,
            })?;
            if let Some(cap) = RE_FREG_WRITE.captures(&line) {
                let line_cycle =
                    resolve_trace_cycle(cap.name("time").map(|m| m.as_str()), &mut cycle)?;
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let freg_num = parse_dec_u8_field(cap.name("reg").unwrap().as_str())?;
                let val = parse_hex_u64_field(cap.name("val").unwrap().as_str())?;
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                let name = format!("f{}", freg_num);
                trace.push_register_write(RegisterWrite {
                    pc,
                    reg: name,
                    value: val,
                    cycle: line_cycle,
                    timing: timing.clone(),
                });
                if timing.is_recorded() {
                    trace.push_instruction_timing(InstructionTrace {
                        pc,
                        cycle: line_cycle,
                        timing,
                    });
                }
            }
        }
    }
    // Parse memTrace (writes only)
    if cfg.mem_trace.exists() {
        let f = File::open(&cfg.mem_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.mem_trace.clone(),
            source: e,
        })?;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.mem_trace.clone(),
                source: e,
            })?;
            let mut parsed: Option<(u64, u64, usize, u64, String, InstructionTiming)> = None;
            if let Some(cap) = RE_MEM_WRITE_NEW.captures(&line) {
                let line_cycle =
                    resolve_trace_cycle(cap.name("time").map(|m| m.as_str()), &mut cycle)?;
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let sz = parse_dec_usize_field(cap.name("size").unwrap().as_str())?;
                let addr = parse_hex_u64_field(cap.name("addr").unwrap().as_str())?;
                let hex = cap.name("value").unwrap().as_str().to_string();
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                parsed = Some((line_cycle, pc, sz, addr, hex, timing));
            } else if let Some(cap) = RE_MEM_WRITE_OLD.captures(&line) {
                let line_cycle =
                    resolve_trace_cycle(cap.name("time").map(|m| m.as_str()), &mut cycle)?;
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let sz = parse_dec_usize_field(cap.name("size").unwrap().as_str())?;
                let addr = parse_hex_u64_field(cap.name("addr").unwrap().as_str())?;
                let hex = cap.name("value").unwrap().as_str().to_string();
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                parsed = Some((line_cycle, pc, sz, addr, hex, timing));
            }
            if let Some((line_cycle, pc, sz, addr, hex, timing)) = parsed {
                // hex string prints bytes from high->low; reconstruct little-endian bytes for addr..addr+sz-1
                let mut bytes = vec![0u8; sz];
                let mut hex_clean = hex;
                // Pad left if needed
                if hex_clean.len() < sz * 2 {
                    hex_clean = format!("{:0>width$}", hex_clean, width = sz * 2);
                }
                // For i in 0..sz: byte i at address addr+i equals hex pair at position from right
                for (i, byte) in bytes.iter_mut().enumerate().take(sz) {
                    let start = hex_clean.len().saturating_sub((i + 1) * 2);
                    let end = hex_clean.len().saturating_sub(i * 2);
                    let byte_str = &hex_clean[start..end];
                    *byte = u8::from_str_radix(byte_str, 16).map_err(|source| {
                        capture_parse_error(ParseError::HexParseError {
                            value: byte_str.to_string(),
                            source,
                        })
                    })?;
                }
                // Build MemoryWrite
                let mut value_u64: u64 = 0;
                for (i, b) in bytes.iter().enumerate() {
                    value_u64 |= (*b as u64) << (8 * i.min(7));
                }
                let bytes_out: Vec<MemoryWriteByte> = bytes
                    .iter()
                    .enumerate()
                    .map(|(i, b)| MemoryWriteByte {
                        addr: addr + i as u64,
                        value: *b,
                    })
                    .collect();
                trace.push_memory_write(MemoryWrite {
                    pc,
                    addr,
                    value: value_u64,
                    width: sz,
                    bytes: bytes_out,
                    cycle: line_cycle,
                    timing: timing.clone(),
                });
                if timing.is_recorded() {
                    trace.push_instruction_timing(InstructionTrace {
                        pc,
                        cycle: line_cycle,
                        timing,
                    });
                }
            }
        }
    }
    // Parse all available exception sources so duplicate/conflict detection can fail
    // explicitly instead of silently dropping later sources.
    if cfg.exc_trace.exists() {
        let f = File::open(&cfg.exc_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.exc_trace.clone(),
            source: e,
        })?;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.exc_trace.clone(),
                source: e,
            })?;
            if let Some(cap) = RE_EXC_TRACE.captures(line.trim()) {
                let cycle = parse_dec_u64_field(&cap[1])?;
                let pc = parse_hex_u64_field(&cap[2])?;
                let cause = parse_dec_u64_field(&cap[3])?;
                let interrupt_flag = parse_dec_u64_field(&cap[4])?;
                let badaddr = parse_hex_u64_field(&cap[5])?;
                let mcause = if interrupt_flag != 0 {
                    (1u64 << 63) | cause
                } else {
                    cause
                };
                trace.push_exception(
                    ExceptionEvent {
                        pc,
                        mcause,
                        mtval: badaddr,
                        cycle,
                        timing: InstructionTiming::default(),
                    },
                    "run.excTrace",
                );
            }
        }
    }

    // Parse EXC lines from run.logTrace if present.
    if cfg.log_trace.exists() {
        let f = File::open(&cfg.log_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.log_trace.clone(),
            source: e,
        })?;
        let mut exc_cycle: u64 = 0;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.log_trace.clone(),
                source: e,
            })?;
            if let Some(cap) = RE_EXC_LOG.captures(line.trim()) {
                let pc = parse_hex_u64_field(cap.name("pc").unwrap().as_str())?;
                let cause = parse_dec_u64_field(cap.name("cause").unwrap().as_str())?;
                let timing = timing_from_groups(
                    cap.name("clk_start").map(|m| m.as_str()),
                    cap.name("clk_end").map(|m| m.as_str()),
                    cap.name("clk_span").map(|m| m.as_str()),
                )?;
                trace.push_exception(
                    ExceptionEvent {
                        pc,
                        mcause: cause,
                        mtval: 0,
                        cycle: exc_cycle,
                        timing: timing.clone(),
                    },
                    "run.logTrace",
                );
                if timing.is_recorded() {
                    trace.push_instruction_timing(InstructionTrace {
                        pc,
                        cycle: exc_cycle,
                        timing,
                    });
                }
                exc_cycle += 1;
            }
        }
    }

    if cfg.dbg_trace.exists() {
        let f = File::open(&cfg.dbg_trace).map_err(|e| LogParseError::LogFileReadError {
            path: cfg.dbg_trace.clone(),
            source: e,
        })?;
        for line in BufReader::new(f).lines() {
            let line = line.map_err(|e| LogParseError::LogFileReadError {
                path: cfg.dbg_trace.clone(),
                source: e,
            })?;
            if let Some(cap) = RE_TRAP.captures(&line) {
                let pc = parse_hex_u64_field(&cap[1])?;
                let mcause = parse_hex_u64_field(&cap[2])?;
                let mtval = parse_hex_u64_field(&cap[3])?;
                let cyc = parse_dec_u64_field(&cap[4])?;
                trace.push_exception(
                    ExceptionEvent {
                        pc,
                        mcause,
                        mtval,
                        cycle: cyc,
                        timing: InstructionTiming::default(),
                    },
                    "run.debugTrace",
                );
            }
        }
    }
    if let Some(tracers) = tracers {
        trace.finalize_with_tracers(Some(tracers))
    } else {
        trace.finalize_default_hart()
    }
}
