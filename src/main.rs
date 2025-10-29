use std::error::Error as StdError;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use serde::Deserialize;

use riscv_fuzz_test::diff_analysis::{DiffAnalysisError, DiffAnalysisSettings, run_diff_analysis};
use riscv_fuzz_test::execution_output::{
    ExecutionContextOutput, generate_execution_context_report,
};
use riscv_fuzz_test::isa_base::ISABase;
use riscv_fuzz_test::riscv_impls::RiscVImpl;
use riscv_fuzz_test::riscv_impls_vec::RiscVImplVec;
use riscv_instruction_types::RegisterConfig;
use serde_json::to_writer_pretty;

type Result<T> = std::result::Result<T, CliError>;

#[derive(Debug)]
struct CliError {
    message: String,
    source: Option<Box<dyn StdError + Send + Sync>>,
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }

    fn with_source<E>(message: impl Into<String>, source: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl StdError for CliError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_ref()
            .map(|src| src.as_ref() as &(dyn StdError + 'static))
    }
}

trait ResultExt<T> {
    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>;

    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>;
}

impl<T, E> ResultExt<T> for std::result::Result<T, E>
where
    E: StdError + Send + Sync + 'static,
{
    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(f().into(), err))
    }

    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(message.into(), err))
    }
}

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(CliError::new(format!($($arg)*)));
    };
}

#[derive(Parser)]
#[command(
    name = "riscv-fuzz-runner",
    version,
    about = "Execute single RISC-V instruction streams or run continuous diff analysis"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(
        name = "exec",
        alias = "execute",
        about = "Run a single assembly program on a RISC-V implementation"
    )]
    Execute {
        /// Path to the assembly file containing initialization and test instructions
        #[arg(long)]
        asm: PathBuf,

        /// Target RISC-V implementation (e.g. spike, rocket, picorv32, cva6)
        #[arg(long, value_enum)]
        riscv_impl: RiscVImpl,

        /// ISA base to use when executing the instructions (rv32 or rv64)
        #[arg(long, value_enum)]
        isa: ISABase,

        /// Directory used to store build artifacts, logs, and execution reports
        #[arg(long = "run-dir")]
        run_dir: PathBuf,

        /// Optional timeout in seconds for the implementation execution; omit for no timeout
        #[arg(long = "timeout-secs")]
        timeout_secs: Option<u64>,
    },
    #[command(
        name = "diff",
        alias = "diff-analysis",
        about = "Continuously run diff analysis with graceful shutdown"
    )]
    DiffAnalysis {
        /// Path to the TOML configuration file describing a diff analysis workload
        #[arg(long = "diff-config")]
        diff_config: PathBuf,

        /// Directory used to store run artifacts for each diff-analysis iteration
        #[arg(long = "run-dir")]
        run_dir: PathBuf,

        /// Number of diff analysis workers to run in parallel
        #[arg(long, default_value_t = 1)]
        concurrency: usize,

        /// Total number of diff-analysis runs to execute across all workers
        #[arg(long = "max-runs")]
        max_runs: Option<usize>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct DiffAnalysisFileConfig {
    #[serde(flatten)]
    settings: DiffAnalysisSettings,
    riscv_impls: Option<Vec<RiscVImpl>>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Execute {
            asm,
            riscv_impl,
            isa,
            run_dir,
            timeout_secs,
        } => run_execute_mode(asm, riscv_impl, isa, run_dir, timeout_secs),
        Command::DiffAnalysis {
            diff_config,
            run_dir,
            concurrency,
            max_runs,
        } => run_diff_analysis_mode(diff_config, concurrency, run_dir, max_runs),
    }
}

fn run_execute_mode(
    asm: PathBuf,
    riscv_impl: RiscVImpl,
    isa: ISABase,
    run_dir: PathBuf,
    timeout_secs: Option<u64>,
) -> Result<()> {
    let instructions = load_instructions(&asm)?;
    if instructions.is_empty() {
        bail!("no instructions were found in `{}`", asm.display());
    }

    let isa_base: ISABase = isa.into();
    let impl_run_dir = run_dir.join(riscv_impl.to_string());
    fs::create_dir_all(&impl_run_dir)
        .with_context(|| format!("failed to create run directory {}", impl_run_dir.display()))?;

    let timeout = timeout_secs.map(Duration::from_secs);

    let exec_start = Instant::now();
    let mut execution_output = riscv_impl
        .execute(&impl_run_dir, isa_base, &instructions, timeout)
        .with_context(|| {
            format!(
                "failed to execute instructions on implementation {} ({isa_base})",
                riscv_impl
            )
        })?;
    let exec_duration = exec_start.elapsed();

    let mem_range = riscv_impl.user_mem_range();
    execution_output
        .normalize(
            mem_range,
            &RegisterConfig {
                integer_register_range: (0, 31),
                floating_point_register_range: (0, 31),
                vector_register_range: (0, 31),
            },
            (0, 31),
        )
        .with_context(|| "failed to normalize execution output")?;
    let context_output =
        ExecutionContextOutput::from_execution_output(execution_output, mem_range, &instructions)
            .with_context(|| "failed to compute execution context output")?;

    let json_path = impl_run_dir.join("execution_output.json");
    let json_file = fs::File::create(&json_path)
        .with_context(|| format!("failed to create {}", json_path.display()))?;
    to_writer_pretty(json_file, &context_output)
        .with_context(|| format!("failed to write {}", json_path.display()))?;

    let report_path = impl_run_dir.join("execution_report.md");
    generate_execution_context_report(&context_output, &report_path, &instructions).map_err(
        |err| CliError::new(format!("failed to write {}: {err}", report_path.display())),
    )?;

    let snapshot_path = impl_run_dir.join("user_instructions.asm");
    fs::write(&snapshot_path, instructions.join("\n") + "\n").with_context(|| {
        format!(
            "failed to write instruction snapshot to {}",
            snapshot_path.display()
        )
    })?;

    let timing_report = format!(
        "# Execution Timing\n\n| Implementation | Duration (s) |\n| --- | --- |\n| {} | {:.3} |\n",
        riscv_impl,
        exec_duration.as_secs_f64()
    );
    let timing_path = impl_run_dir.join("execution_timing.md");
    fs::write(&timing_path, timing_report)
        .with_context(|| format!("failed to write {}", timing_path.display()))?;

    println!(
        "Executed {} instructions on {} ({isa_base}); report at {}",
        instructions.len(),
        riscv_impl,
        report_path.display()
    );

    Ok(())
}

fn run_diff_analysis_mode(
    diff_config_path: PathBuf,
    concurrency: usize,
    run_dir: PathBuf,
    max_runs: Option<usize>,
) -> Result<()> {
    let worker_count = concurrency;
    if worker_count == 0 {
        bail!("--concurrency must be greater than zero");
    }

    if matches!(max_runs, Some(0)) {
        println!("No diff-analysis runs requested; exiting.");
        return Ok(());
    }

    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create base run directory {}", run_dir.display()))?;

    let DiffAnalysisFileConfig {
        settings,
        riscv_impls,
    } = load_diff_analysis_file_config(&diff_config_path)?;
    let riscv_impl_vec = if let Some(explicit_impls) = &riscv_impls {
        if explicit_impls.is_empty() {
            bail!("diff-analysis config `riscv_impls` cannot be empty");
        }
        RiscVImplVec::from_impls(explicit_impls.clone())
    } else {
        RiscVImplVec::all(settings.testcase_config.isa_base)
    };

    let shared_settings = Arc::new(settings);
    let shared_impls = Arc::new(riscv_impl_vec);
    let run_counter = Arc::new(AtomicU64::new(0));
    let max_runs_limit = max_runs.map(|v| v as u64);
    let keep_running = Arc::new(AtomicBool::new(true));

    let signal_flag = Arc::clone(&keep_running);
    ctrlc::set_handler(move || {
        if signal_flag.swap(false, Ordering::SeqCst) {
            eprintln!("Received Ctrl-C; finishing in-flight diff analysis runs ...");
        }
    })
    .context("failed to install Ctrl-C handler")?;

    println!(
        "Starting diff-analysis runner with concurrency {} using config {}",
        worker_count,
        diff_config_path.display()
    );

    let mut handles = Vec::with_capacity(worker_count);
    for worker_id in 0..worker_count {
        let worker_impls = Arc::clone(&shared_impls);
        let worker_settings = Arc::clone(&shared_settings);
        let worker_base_dir = run_dir.clone();
        let worker_counter = Arc::clone(&run_counter);
        let worker_flag = Arc::clone(&keep_running);
        let worker_limit = max_runs_limit;

        handles.push(thread::spawn(move || {
            diff_worker_loop(
                worker_id,
                worker_impls,
                worker_settings,
                worker_base_dir,
                worker_counter,
                worker_flag,
                worker_limit,
            )
        }));
    }

    let mut first_error: Option<CliError> = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                keep_running.store(false, Ordering::SeqCst);
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
            Err(panic) => {
                keep_running.store(false, Ordering::SeqCst);
                if first_error.is_none() {
                    first_error = Some(CliError::new(format!(
                        "diff analysis worker panicked: {:?}",
                        panic
                    )));
                }
            }
        }
    }

    if let Some(err) = first_error {
        Err(err)
    } else {
        println!("All diff-analysis workers exited cleanly.");
        Ok(())
    }
}

fn diff_worker_loop(
    worker_id: usize,
    riscv_impls: Arc<RiscVImplVec>,
    settings: Arc<DiffAnalysisSettings>,
    base_run_dir: PathBuf,
    counter: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    max_runs: Option<u64>,
) -> Result<()> {
    while running.load(Ordering::SeqCst) {
        let maybe_run_root = next_run_directory(
            &base_run_dir,
            settings.testcase_config.isa_base,
            &*counter,
            worker_id,
            max_runs,
        )?;
        let run_root = match maybe_run_root {
            Some(path) => path,
            None => {
                running.store(false, Ordering::SeqCst);
                break;
            }
        };
        fs::create_dir_all(&run_root).with_context(|| {
            format!(
                "failed to create diff-analysis directory {}",
                run_root.display()
            )
        })?;

        let diff_config = settings.with_run_root(run_root.clone());

        println!(
            "[worker {:02}] starting diff analysis in {}",
            worker_id,
            run_root.display()
        );

        match run_diff_analysis(&riscv_impls, diff_config) {
            Ok(result) => {
                println!(
                    "[worker {:02}] completed diff analysis: {} exception rounds, {} write rounds; output at {}",
                    worker_id,
                    result.exception_removal_rounds,
                    result.write_removal_rounds,
                    result.output_root.display()
                );
            }
            Err(err) => {
                eprintln!(
                    "[worker {:02}] diff analysis failed in {}: {err}",
                    worker_id,
                    run_root.display()
                );
                if let Err(report_err) =
                    write_diff_analysis_failure_report(&run_root, worker_id, &err)
                {
                    eprintln!(
                        "[worker {:02}] failed to write diff-analysis failure report in {}: {}",
                        worker_id,
                        run_root.display(),
                        report_err
                    );
                }
                continue;
            }
        }

        if !running.load(Ordering::SeqCst) {
            break;
        }
    }

    println!("[worker {:02}] shutting down", worker_id);
    Ok(())
}

fn write_diff_analysis_failure_report(
    run_root: &Path,
    worker_id: usize,
    error: &DiffAnalysisError,
) -> Result<()> {
    let report_path = run_root.join("diff_analysis_failure.md");
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to prepare failure report directory {}",
                parent.display()
            )
        })?;
    }

    let mut content = String::new();
    writeln!(
        &mut content,
        "# Diff Analysis Run Failed\n\n- Worker ID: {:02}\n- Error: {}\n",
        worker_id, error
    )
    .unwrap();
    writeln!(&mut content, "```text\n{:#?}\n```", error).unwrap();

    fs::write(&report_path, content).with_context(|| {
        format!(
            "failed to write diff-analysis failure report {}",
            report_path.display()
        )
    })?;
    Ok(())
}

fn next_run_directory(
    base_run_dir: &Path,
    isa_base: ISABase,
    counter: &AtomicU64,
    worker_id: usize,
    max_runs: Option<u64>,
) -> Result<Option<PathBuf>> {
    let seq = if let Some(limit) = max_runs {
        match counter.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
            if current >= limit {
                None
            } else {
                Some(current + 1)
            }
        }) {
            Ok(prev) => prev,
            Err(_) => return Ok(None),
        }
    } else {
        counter.fetch_add(1, Ordering::Relaxed)
    };

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?;
    let dir_name = format!(
        "{}_{:09}_{}_{}_w{:02}",
        now.as_secs(),
        now.subsec_nanos(),
        isa_base.to_str(),
        seq,
        worker_id
    );
    Ok(Some(base_run_dir.join(dir_name)))
}

fn load_diff_analysis_file_config(path: &Path) -> Result<DiffAnalysisFileConfig> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read diff-analysis config {}", path.display()))?;
    toml::from_str(&content)
        .with_context(|| format!("failed to parse diff-analysis config {}", path.display()))
}

fn load_instructions(path: &Path) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read instructions from {}", path.display()))?;

    let instructions = content
        .lines()
        .map(|line| strip_comment(line.trim(), '#'))
        .map(|line| strip_comment(line, ';'))
        .map(|line| strip_comment(line, '/'))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| line.to_string())
        .collect();

    Ok(instructions)
}

fn strip_comment<'a>(line: &'a str, marker: char) -> &'a str {
    if line.is_empty() {
        return line;
    }

    if marker == '/' {
        if let Some(pos) = line.find("//") {
            return &line[..pos];
        }
        return line;
    }

    match line.find(marker) {
        Some(pos) => &line[..pos],
        None => line,
    }
}
