mod asm;
pub mod execute;
mod metadata;

use asm::{build_asm, linker_script};
pub use execute::{
    ExceptionEvent, ExecutorConfig, MemoryWrite, PicoRV32Executor, PicoRV32RunResult,
    PicoRV32Trace, RegisterWrite,
};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    CoverageMode, ExecuteRequest, ExecutionOutput, ISABase, ImplExecutionError, PluginDoctorReport,
    PreparedExecution,
    doctor::{
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        push_single_and_optional_dual_hart_binary_checks,
    },
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";

fn picorv32_binary_env_var(multicore: bool, mode: CoverageMode) -> &'static str {
    match (multicore, mode) {
        (false, CoverageMode::Off) => "CX_RISCV_CORES_PICORV32_RV32_1C",
        (false, CoverageMode::Full) => "CX_RISCV_CORES_PICORV32_RV32_1C_COV",
        (false, CoverageMode::Light) => "CX_RISCV_CORES_PICORV32_RV32_1C_COV_LIGHT",
        (true, CoverageMode::Off) => "CX_RISCV_CORES_PICORV32_RV32_2C",
        (true, CoverageMode::Full) => "CX_RISCV_CORES_PICORV32_RV32_2C_COV",
        (true, CoverageMode::Light) => "CX_RISCV_CORES_PICORV32_RV32_2C_COV_LIGHT",
    }
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = Vec::new();
    let profiles = isa_profiles();
    let rv32 = profiles.for_isa(riscv_fuzz_plugin_api::ISABase::Rv32);
    push_single_and_optional_dual_hart_binary_checks(
        &mut checks,
        rv32,
        ISABase::Rv32,
        |mode| picorv32_binary_env_var(false, mode),
        "PicoRV32 source expects a concrete binary path in the environment",
        |mode| picorv32_binary_env_var(true, mode),
        "PicoRV32 dual-hart source expects a concrete binary path in the environment",
    );
    push_execution_timeout_override_check(&mut checks, EXEC_TIMEOUT_ENV);
    PluginDoctorReport::new("picorv32", checks)
}

fn apply_timeout_override(config: &mut ExecutorConfig) -> Result<(), ImplExecutionError> {
    if let Some(timeout) = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(ImplExecutionError::Generic)?
    {
        config.timeout = Some(timeout);
    }
    Ok(())
}

fn build_picorv32_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "picorv32".to_string());
    config.coverage_mode = request.coverage_mode;
    apply_timeout_override(&mut config)?;
    Ok(config)
}

fn validate_execute_request(
    request: &ExecuteRequest<'_>,
    metadata: &riscv_fuzz_plugin_api::CorePluginMetadata,
) -> Result<(), ImplExecutionError> {
    riscv_fuzz_plugin_api::validate_execute_request_with_config(
        request,
        metadata,
        build_picorv32_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_picorv32_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        PicoRV32Executor::new(config)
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
    let config = match build_picorv32_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = PicoRV32Executor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_picorv32_config(&request, run_root, isa_base)?;
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        PicoRV32Executor::new(config)
            .prepare_for_streaming(run_root, per_hart, typed_sequences)
            .map_err(ImplExecutionError::from)
    })
}

fn execute_prepared_streaming_request(
    request: ExecuteRequest<'_>,
    prepared: &PreparedExecution,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = match build_picorv32_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = PicoRV32Executor::new(config);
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
    plugin_type: PicoRv32Plugin,
    static: PICORV32_PLUGIN,
    getter: picorv32_plugin,
    core_id: "picorv32",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_picorv32",
);
