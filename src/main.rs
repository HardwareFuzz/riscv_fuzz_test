use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use serde::Deserialize;

use riscv_fuzz_test::diff_analysis::{DiffAnalysisSettings, run_diff_analysis};
use riscv_fuzz_test::execution_output::{
    ExecutionContextOutput, generate_execution_context_report,
};
use riscv_fuzz_test::isa_base::ISABase;
use riscv_fuzz_test::riscv_impls::RiscVImpl;
use riscv_fuzz_test::riscv_impls_vec::RiscVImplVec;
use serde_json::to_writer_pretty;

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
        } => run_execute_mode(asm, riscv_impl, isa, run_dir),
        Command::DiffAnalysis {
            diff_config,
            run_dir,
            concurrency,
        } => run_diff_analysis_mode(diff_config, concurrency, run_dir),
    }
}

fn run_execute_mode(
    asm: PathBuf,
    riscv_impl: RiscVImpl,
    isa: ISABase,
    run_dir: PathBuf,
) -> Result<()> {
    let instructions = load_instructions(&asm)?;
    if instructions.is_empty() {
        anyhow::bail!("no instructions were found in `{}`", asm.display());
    }

    let isa_base: ISABase = isa.into();
    let impl_run_dir = run_dir.join(riscv_impl.to_string());
    fs::create_dir_all(&impl_run_dir)
        .with_context(|| format!("failed to create run directory {}", impl_run_dir.display()))?;

    let execution_output = riscv_impl
        .execute(&impl_run_dir, isa_base, &instructions)
        .with_context(|| {
            format!(
                "failed to execute instructions on implementation {} ({isa_base})",
                riscv_impl
            )
        })?;

    let mem_range = riscv_impl.user_mem_range();
    let context_output =
        ExecutionContextOutput::from_execution_output(execution_output, mem_range, &instructions)
            .with_context(|| "failed to compute execution context output")?;

    let json_path = impl_run_dir.join("execution_output.json");
    let json_file = fs::File::create(&json_path)
        .with_context(|| format!("failed to create {}", json_path.display()))?;
    to_writer_pretty(json_file, &context_output)
        .with_context(|| format!("failed to write {}", json_path.display()))?;

    let report_path = impl_run_dir.join("execution_report.md");
    generate_execution_context_report(&context_output, &report_path, &instructions)
        .map_err(|err| anyhow!("failed to write {}: {err}", report_path.display()))?;

    let snapshot_path = impl_run_dir.join("user_instructions.asm");
    fs::write(&snapshot_path, instructions.join("\n") + "\n").with_context(|| {
        format!(
            "failed to write instruction snapshot to {}",
            snapshot_path.display()
        )
    })?;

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
) -> Result<()> {
    let worker_count = concurrency;
    if worker_count == 0 {
        anyhow::bail!("--concurrency must be greater than zero");
    }

    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create base run directory {}", run_dir.display()))?;

    let DiffAnalysisFileConfig {
        settings,
        riscv_impls,
    } = load_diff_analysis_file_config(&diff_config_path)?;
    let riscv_impl_vec = if let Some(explicit_impls) = &riscv_impls {
        if explicit_impls.is_empty() {
            anyhow::bail!("diff-analysis config `riscv_impls` cannot be empty");
        }
        RiscVImplVec::from_impls(explicit_impls.clone())
    } else {
        RiscVImplVec::all(settings.testcase_config.isa_base)
    };

    let shared_settings = Arc::new(settings);
    let shared_impls = Arc::new(riscv_impl_vec);
    let run_counter = Arc::new(AtomicU64::new(0));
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

        handles.push(thread::spawn(move || {
            diff_worker_loop(
                worker_id,
                worker_impls,
                worker_settings,
                worker_base_dir,
                worker_counter,
                worker_flag,
            )
        }));
    }

    let mut first_error: Option<anyhow::Error> = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
            Err(panic) => {
                if first_error.is_none() {
                    first_error = Some(anyhow!("diff analysis worker panicked: {:?}", panic));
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
) -> Result<()> {
    while running.load(Ordering::SeqCst) {
        let run_root = next_run_directory(
            &base_run_dir,
            settings.testcase_config.isa_base,
            &*counter,
            worker_id,
        )?;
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
            }
        }

        if !running.load(Ordering::SeqCst) {
            break;
        }
    }

    println!("[worker {:02}] shutting down", worker_id);
    Ok(())
}

fn next_run_directory(
    base_run_dir: &Path,
    isa_base: ISABase,
    counter: &AtomicU64,
    worker_id: usize,
) -> Result<PathBuf> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?;
    let seq = counter.fetch_add(1, Ordering::Relaxed);
    let dir_name = format!(
        "{}_{:09}_{}_{}_w{:02}",
        now.as_secs(),
        now.subsec_nanos(),
        isa_base.to_str(),
        seq,
        worker_id
    );
    Ok(base_run_dir.join(dir_name))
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
