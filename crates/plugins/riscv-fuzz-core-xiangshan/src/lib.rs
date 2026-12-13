mod asm;
pub mod execute;
mod metadata;

use asm::{build_asm, linker_script};
use execute::xiangshan_emu_env_var;
pub use execute::{ExecutorConfig, XiangShanExecutor};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    ExecuteRequest, ExecutionOutput, FloatExtension, ISABase, ImplExecutionError,
    PluginDoctorCheck, PluginDoctorReport, PreparedExecution,
    doctor::{
        coverage_requirement_label, parse_optional_nonzero_timeout_secs_env,
        push_execution_timeout_override_check, required_executable_path_check,
        supported_coverage_modes,
    },
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";

fn apply_timeout_override(
    config: &mut ExecutorConfig,
) -> Result<(), riscv_fuzz_plugin_api::ImplExecutionError> {
    if let Some(timeout) = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(riscv_fuzz_plugin_api::ImplExecutionError::Generic)?
    {
        config.timeout = Some(timeout);
        config.timeout_overridden = true;
    }
    Ok(())
}

fn append_timeout_override_checks(checks: &mut Vec<PluginDoctorCheck>) {
    push_execution_timeout_override_check(checks, EXEC_TIMEOUT_ENV);
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = Vec::new();
    let profiles = isa_profiles();
    let rv64 = profiles.for_isa(ISABase::Rv64);

    if rv64.supported {
        let float_profiles = [
            (FloatExtension::None, "no-float profile"),
            (FloatExtension::F, "f-only float profile"),
            (FloatExtension::FD, "fd float profile"),
        ]
        .into_iter()
        .filter(|(float_extension, _)| rv64.supports_float_choice(*float_extension))
        .collect::<Vec<_>>();

        for mode in supported_coverage_modes(rv64) {
            for (float_extension, float_label) in &float_profiles {
                if rv64.unaligned_access_support.unaligned {
                    checks.push(required_executable_path_check(
                        format!(
                            "rv64 1-hart {} {} with allow_unaligned=true",
                            coverage_requirement_label(mode),
                            float_label
                        ),
                        xiangshan_emu_env_var(false, mode, true, *float_extension)
                            .expect("metadata filtered unsupported XiangShan float profile"),
                        "XiangShan uses an unaligned-capable single-hart emulator for the active float profile when allow_unaligned=true",
                    ));
                }
                if rv64.unaligned_access_support.aligned {
                    checks.push(required_executable_path_check(
                        format!(
                            "rv64 1-hart {} {} with allow_unaligned=false",
                            coverage_requirement_label(mode),
                            float_label
                        ),
                        xiangshan_emu_env_var(false, mode, false, *float_extension)
                            .expect("metadata filtered unsupported XiangShan float profile"),
                        "XiangShan uses an aligned-only single-hart emulator for the active float profile when allow_unaligned=false",
                    ));
                }

                if rv64.effective_max_hart_count() >= 2 {
                    if rv64.unaligned_access_support.unaligned {
                        checks.push(required_executable_path_check(
                            format!(
                                "rv64 2-hart {} {} with allow_unaligned=true",
                                coverage_requirement_label(mode),
                                float_label
                            ),
                            xiangshan_emu_env_var(true, mode, true, *float_extension)
                                .expect("metadata filtered unsupported XiangShan float profile"),
                            "XiangShan uses an unaligned-capable dual-hart emulator for the active float profile when allow_unaligned=true",
                        ));
                    }
                    if rv64.unaligned_access_support.aligned {
                        checks.push(required_executable_path_check(
                            format!(
                                "rv64 2-hart {} {} with allow_unaligned=false",
                                coverage_requirement_label(mode),
                                float_label
                            ),
                            xiangshan_emu_env_var(true, mode, false, *float_extension)
                                .expect("metadata filtered unsupported XiangShan float profile"),
                            "XiangShan uses an aligned-only dual-hart emulator for the active float profile when allow_unaligned=false",
                        ));
                    }
                }
            }
        }
    }

    append_timeout_override_checks(&mut checks);
    PluginDoctorReport::new("xiangshan", checks)
}

fn build_xiangshan_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "xiangshan".to_string());
    if let Some(map) = request.extension_override {
        config.set_extension_override(map.clone());
    }
    if let Some(float_mode) = request.float_mode_override {
        config.set_float_mode_override(float_mode);
    }
    config.allow_unaligned = request.alignment_mode.allows_unaligned();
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
        build_xiangshan_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_xiangshan_config(&request, run_root, isa_base)?;
    let executor = XiangShanExecutor::new(config);
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor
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
    let config = match build_xiangshan_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = XiangShanExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_xiangshan_config(&request, run_root, isa_base)?;
    let executor = XiangShanExecutor::new(config);
    request
        .with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
            executor.prepare_for_streaming(run_root, per_hart, typed_sequences)
        })
        .map_err(ImplExecutionError::from)
}

fn execute_prepared_streaming_request(
    request: ExecuteRequest<'_>,
    prepared: &PreparedExecution,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = match build_xiangshan_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = XiangShanExecutor::new(config);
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
    plugin_type: XiangShanPlugin,
    static: XIANGSHAN_PLUGIN,
    getter: xiangshan_plugin,
    core_id: "xiangshan",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_xiangshan",
);
