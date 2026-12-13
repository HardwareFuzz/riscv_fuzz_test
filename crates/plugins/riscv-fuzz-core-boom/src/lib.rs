mod asm;
pub mod execute;
mod metadata;

use std::time::Duration;

pub use asm::build_asm;
use asm::linker_script;
pub use execute::{
    ExceptionEvent, ExecutorConfig, MemoryWrite, RegisterWrite, RocketExecutor, RocketRunResult,
    RocketTrace, parse_rocket_log,
};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    CoverageMode, ExecuteRequest, ExecutionOutput, ISABase, ImplExecutionError, PluginDoctorCheck,
    PluginDoctorReport,
    doctor::{
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        push_single_and_optional_dual_hart_binary_checks,
    },
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";
const DUAL_HART_TIMEOUT_FLOOR_SECS: u64 = 600;
const DUAL_HART_TIMEOUT_MULTIPLIER: u64 = 4;

fn boom_binary_env_var(multicore: bool, mode: CoverageMode) -> &'static str {
    match (multicore, mode) {
        (false, CoverageMode::Off) => "CX_RISCV_CORES_BOOM_RV64FD_1C",
        (false, CoverageMode::Full) => "CX_RISCV_CORES_BOOM_RV64FD_1C_COV",
        (false, CoverageMode::Light) => "CX_RISCV_CORES_BOOM_RV64FD_1C_COV_LIGHT",
        (true, CoverageMode::Off) => "CX_RISCV_CORES_BOOM_RV64FD_2C",
        (true, CoverageMode::Full) => "CX_RISCV_CORES_BOOM_RV64FD_2C_COV",
        (true, CoverageMode::Light) => "CX_RISCV_CORES_BOOM_RV64FD_2C_COV_LIGHT",
    }
}

fn append_timeout_override_checks(checks: &mut Vec<PluginDoctorCheck>) {
    push_execution_timeout_override_check(checks, EXEC_TIMEOUT_ENV);
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = Vec::new();
    let profiles = isa_profiles();
    let profile = profiles.for_isa(ISABase::Rv64);

    if profile.supported {
        push_single_and_optional_dual_hart_binary_checks(
            &mut checks,
            profile,
            ISABase::Rv64,
            |mode| boom_binary_env_var(false, mode),
            "BOOM currently exposes a single canonical rv64fd single-hart provider binary",
            |mode| boom_binary_env_var(true, mode),
            "BOOM currently exposes a single canonical rv64fd dual-hart provider binary",
        );
        for check in &mut checks {
            check.label = check
                .label
                .replace("rv64 1-hart", "rv64fd 1-hart")
                .replace("rv64 2-hart", "rv64fd 2-hart");
            check.label.push_str(" provider binary");
        }
    }

    append_timeout_override_checks(&mut checks);
    PluginDoctorReport::new("boom", checks)
}

fn apply_timeout_override(
    config: &mut ExecutorConfig,
    hart_count: u32,
) -> Result<(), riscv_fuzz_plugin_api::ImplExecutionError> {
    let timeout_override = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(riscv_fuzz_plugin_api::ImplExecutionError::Generic)?;
    configure_dual_hart_timeout(config, hart_count, timeout_override);
    Ok(())
}

fn widen_dual_hart_timeout(config: &mut ExecutorConfig, hart_count: u32) {
    if hart_count <= 1 {
        return;
    }
    let Some(limit) = config.timeout else {
        return;
    };
    let widened_secs = limit
        .as_secs()
        .saturating_mul(DUAL_HART_TIMEOUT_MULTIPLIER)
        .max(DUAL_HART_TIMEOUT_FLOOR_SECS);
    config.timeout = Some(Duration::from_secs(widened_secs));
}

fn configure_dual_hart_timeout(
    config: &mut ExecutorConfig,
    hart_count: u32,
    timeout_override: Option<Duration>,
) {
    // The longer watchdog is a safe default for BOOM's dual-hart simulator.
    // Apply it before the environment override so an explicit
    // RISCV_FUZZ_EXEC_TIMEOUT_SECS value remains an exact user/test-suite
    // limit rather than being multiplied again.
    widen_dual_hart_timeout(config, hart_count);
    if let Some(timeout) = timeout_override {
        config.timeout = Some(timeout);
    }
}

fn build_boom_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let metadata = riscv_fuzz_plugin_api::CorePluginMetadata {
        core_id: "boom".to_string(),
        isa_profiles: isa_profiles(),
        program_mem_range: program_mem_range(),
        strict_multihart_facts: None,
    };
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "boom".to_string());
    config.emulator_args = vec!["--cycle-count".to_string(), "+verbose".to_string()];
    request.apply_config_common_fields(
        &metadata,
        &mut config,
        |config, extensions| config.set_extension_override(extensions),
        |config, coverage_mode| config.coverage_mode = coverage_mode,
    )?;
    let hart_count = request.effective_hart_count() as u32;
    apply_timeout_override(&mut config, hart_count)?;
    Ok(config)
}

fn validate_execute_request(
    request: &ExecuteRequest<'_>,
    metadata: &riscv_fuzz_plugin_api::CorePluginMetadata,
) -> Result<(), ImplExecutionError> {
    riscv_fuzz_plugin_api::validate_execute_request_with_config(
        request,
        metadata,
        build_boom_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_boom_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        RocketExecutor::new(config)
            .execute_with_typed_sequences(run_root, per_hart, typed_sequences)
            .map_err(ImplExecutionError::from)
    })?;
    request.finalize_execution_output(output)
}

fn execute_streaming_request(
    request: ExecuteRequest<'_>,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = match build_boom_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = RocketExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<riscv_fuzz_plugin_api::PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let config = build_boom_config(&request, run_root, request.isa_base)?;
    let executor = RocketExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor
            .prepare_for_streaming(run_root, per_hart, typed_sequences)
            .map_err(ImplExecutionError::from)
    })
}

fn execute_prepared_streaming_request(
    request: ExecuteRequest<'_>,
    prepared: &riscv_fuzz_plugin_api::PreparedExecution,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let config = match build_boom_config(&request, run_root, request.isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = RocketExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming_prepared(
            run_root,
            per_hart,
            typed_sequences,
            prepared,
            emit,
        );
    });
}

riscv_fuzz_plugin_api::declare_riscv_core_plugin!(
    plugin_type: BoomPlugin,
    static: BOOM_PLUGIN,
    getter: boom_plugin,
    core_id: "boom",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_boom",
);

