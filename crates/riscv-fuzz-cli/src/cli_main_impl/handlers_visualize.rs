use std::{fs, path::PathBuf};

use riscv_fuzz_plugin_api::ExecutionOutput;
use riscv_fuzz_toolchain::{generate_execution_timeline_svg_from_output, write_json_pretty};
use serde::Serialize;
use serde_json::from_reader;

use super::{CliError, Result, ResultExt};

#[derive(Debug, Serialize)]
struct TimelineRenderSummaryReport {
    schema_version: u32,
    report_type: &'static str,
    input_execution_output: PathBuf,
    output_svg: PathBuf,
    summary_json: PathBuf,
    core_id: String,
    isa_base: riscv_fuzz_plugin_api::ISABase,
    hart_count: usize,
    instruction_count: usize,
    traceable_instruction_count: usize,
    timed_instruction_count: usize,
    exception_instruction_count: usize,
    write_instruction_count: usize,
}

fn load_execution_output(path: &PathBuf) -> Result<ExecutionOutput> {
    let file = fs::File::open(path)
        .with_context(|| format!("failed to open execution output {}", path.display()))?;
    from_reader(file)
        .with_context(|| format!("failed to parse execution output {}", path.display()))
}

pub(super) fn run_render_timeline_mode(execution_output: PathBuf, output: PathBuf) -> Result<()> {
    let execution_output_path = execution_output;
    let execution_output = load_execution_output(&execution_output_path)?;

    generate_execution_timeline_svg_from_output(&execution_output, &output).map_err(|err| {
        CliError::new(format!(
            "failed to render execution timeline {}: {err}",
            output.display()
        ))
    })?;

    let summary_path = output.with_extension("json");
    let summary = TimelineRenderSummaryReport {
        schema_version: 1,
        report_type: "timeline_render_summary",
        input_execution_output: execution_output_path.clone(),
        output_svg: output.clone(),
        summary_json: summary_path.clone(),
        core_id: execution_output.core_id.clone(),
        isa_base: execution_output.isa_base,
        hart_count: execution_output.per_hart.len(),
        instruction_count: execution_output.instruction_count(),
        traceable_instruction_count: execution_output
            .per_hart
            .values()
            .flat_map(|hart| hart.instructions.iter())
            .filter(|instruction| instruction.trace_inst_id.is_some())
            .count(),
        timed_instruction_count: execution_output
            .per_hart
            .values()
            .flat_map(|hart| hart.instructions.iter())
            .filter(|instruction| instruction.timing.is_recorded())
            .count(),
        exception_instruction_count: execution_output
            .per_hart
            .values()
            .flat_map(|hart| hart.instructions.iter())
            .filter(|instruction| !instruction.exceptions.is_empty())
            .count(),
        write_instruction_count: execution_output
            .per_hart
            .values()
            .flat_map(|hart| hart.instructions.iter())
            .filter(|instruction| {
                !instruction.register_writes.is_empty() || !instruction.memory_writes.is_empty()
            })
            .count(),
    };
    write_json_pretty(&summary_path, &summary)
        .with_context(|| format!("failed to write {}", summary_path.display()))?;

    log::info!(
        "Rendered execution timeline from {} to {}",
        execution_output_path.display(),
        output.display()
    );
    Ok(())
}
