mod asm;
pub mod execute;
mod metadata;

use asm::{build_asm, linker_script};
pub use execute::{
    ExceptionEvent, ExecutorConfig, MemoryWrite, OpenCExecutor, OpenCRunResult, OpenCTrace,
    RegisterWrite,
};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    CoverageMode, ExecuteRequest, ExecutionOutput, ISABase, ImplExecutionError, PluginDoctorCheck,
    PluginDoctorReport, PreparedExecution,
    doctor::{
        coverage_requirement_label, parse_optional_nonzero_timeout_secs_env,
        push_coverage_mode_checks, push_execution_timeout_override_check,
        required_executable_path_check_with_fallback,
    },
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";
const BINARY_ENV_RV64: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C";
const BINARY_ENV_RV64F: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C";
const BINARY_ENV_RV64FD: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C";
const BINARY_ENV_RV64_2C: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C";
const BINARY_ENV_RV64F_2C: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C";
const BINARY_ENV_RV64FD_2C: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C";
const BINARY_ENV_RV64_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV";
const BINARY_ENV_RV64F_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV";
const BINARY_ENV_RV64FD_COV: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C_COV";
const BINARY_ENV_RV64_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV";
const BINARY_ENV_RV64F_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV";
const BINARY_ENV_RV64FD_2C_COV: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C_COV";
const BINARY_ENV_RV64_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64F_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_1C_COV_LIGHT";
const BINARY_ENV_RV64FD_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64FD_1C_COV_LIGHT";
const BINARY_ENV_RV64_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV_LIGHT";
const BINARY_ENV_RV64F_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64F_2C_COV_LIGHT";
const BINARY_ENV_RV64FD_2C_COV_LIGHT: &str = "CX_RISCV_CORES_OPENC910_RV64FD_2C_COV_LIGHT";

fn cov_env_triplet_1c(mode: CoverageMode) -> [(&'static str, &'static str); 3] {
    match mode {
        CoverageMode::Off => [
            ("rv64", BINARY_ENV_RV64),
            ("rv64f", BINARY_ENV_RV64F),
            ("rv64fd", BINARY_ENV_RV64FD),
        ],
        CoverageMode::Full => [
            ("rv64", BINARY_ENV_RV64_COV),
            ("rv64f", BINARY_ENV_RV64F_COV),
            ("rv64fd", BINARY_ENV_RV64FD_COV),
        ],
        CoverageMode::Light => [
            ("rv64", BINARY_ENV_RV64_COV_LIGHT),
            ("rv64f", BINARY_ENV_RV64F_COV_LIGHT),
            ("rv64fd", BINARY_ENV_RV64FD_COV_LIGHT),
        ],
    }
}

fn cov_env_triplet_2c(mode: CoverageMode) -> [(&'static str, &'static str); 3] {
    match mode {
        CoverageMode::Off => [
            ("rv64", BINARY_ENV_RV64_2C),
            ("rv64f", BINARY_ENV_RV64F_2C),
            ("rv64fd", BINARY_ENV_RV64FD_2C),
        ],
        CoverageMode::Full => [
            ("rv64", BINARY_ENV_RV64_2C_COV),
            ("rv64f", BINARY_ENV_RV64F_2C_COV),
            ("rv64fd", BINARY_ENV_RV64FD_2C_COV),
        ],
        CoverageMode::Light => [
            ("rv64", BINARY_ENV_RV64_2C_COV_LIGHT),
            ("rv64f", BINARY_ENV_RV64F_2C_COV_LIGHT),
            ("rv64fd", BINARY_ENV_RV64FD_2C_COV_LIGHT),
        ],
    }
}

fn openc910_fallback_env_var(env_var: &'static str) -> Option<&'static str> {
    match env_var {
        BINARY_ENV_RV64 | BINARY_ENV_RV64_COV | BINARY_ENV_RV64_COV_LIGHT => {
            // OpenC910's integer/no-float and F-only requests use the same
            // wrapper variable.  The FD wrapper is a capability superset for
            // those requests when the narrower artifact is not installed.
            match env_var {
                BINARY_ENV_RV64 => Some(BINARY_ENV_RV64FD),
                BINARY_ENV_RV64_COV => Some(BINARY_ENV_RV64FD_COV),
                BINARY_ENV_RV64_COV_LIGHT => Some(BINARY_ENV_RV64FD_COV_LIGHT),
                _ => unreachable!(),
            }
        }
        BINARY_ENV_RV64_2C | BINARY_ENV_RV64_2C_COV | BINARY_ENV_RV64_2C_COV_LIGHT => match env_var
        {
            BINARY_ENV_RV64_2C => Some(BINARY_ENV_RV64FD_2C),
            BINARY_ENV_RV64_2C_COV => Some(BINARY_ENV_RV64FD_2C_COV),
            BINARY_ENV_RV64_2C_COV_LIGHT => Some(BINARY_ENV_RV64FD_2C_COV_LIGHT),
            _ => unreachable!(),
        },
        BINARY_ENV_RV64FD
        | BINARY_ENV_RV64FD_COV
        | BINARY_ENV_RV64FD_COV_LIGHT
        | BINARY_ENV_RV64FD_2C
        | BINARY_ENV_RV64FD_2C_COV
        | BINARY_ENV_RV64FD_2C_COV_LIGHT => None,
        _ => None,
    }
}

fn push_labeled_binary_triplet_checks_with_fallback(
    checks: &mut Vec<PluginDoctorCheck>,
    profile: &riscv_fuzz_plugin_api::IsaExecutionProfile,
    hart_label: &'static str,
    env_triplet: impl Fn(CoverageMode) -> [(&'static str, &'static str); 3],
    note: &'static str,
) {
    push_coverage_mode_checks(checks, profile, |mode| {
        env_triplet(mode)
            .into_iter()
            .map(|(label, env_var)| {
                required_executable_path_check_with_fallback(
                    format!("{label} {hart_label} {}", coverage_requirement_label(mode)),
                    env_var,
                    openc910_fallback_env_var(env_var),
                    note,
                )
            })
            .collect()
    });
}

fn apply_timeout_override(
    config: &mut ExecutorConfig,
) -> Result<(), riscv_fuzz_plugin_api::ImplExecutionError> {
    if let Some(timeout) = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(riscv_fuzz_plugin_api::ImplExecutionError::Generic)?
    {
        config.timeout = Some(timeout);
    }
    Ok(())
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks: Vec<PluginDoctorCheck> = Vec::new();
    let profiles = isa_profiles();
    let rv64 = profiles.for_isa(ISABase::Rv64);
    push_labeled_binary_triplet_checks_with_fallback(
        &mut checks,
        rv64,
        "1-hart",
        cov_env_triplet_1c,
        "OpenC910 expects a concrete single-hart provider binary path in the environment; no-float requests reuse the rv64f wrapper",
    );
    if rv64.effective_max_hart_count() >= 2 {
        push_labeled_binary_triplet_checks_with_fallback(
            &mut checks,
            rv64,
            "2-hart",
            cov_env_triplet_2c,
            "OpenC910 expects a concrete dual-hart provider binary path in the environment; no-float requests reuse the rv64f wrapper",
        );
    }
    push_execution_timeout_override_check(&mut checks, EXEC_TIMEOUT_ENV);
    PluginDoctorReport::new("openc910", checks)
}

fn build_openc910_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let metadata = riscv_fuzz_plugin_api::CorePluginMetadata {
        core_id: "openc910".to_string(),
        isa_profiles: isa_profiles(),
        program_mem_range: program_mem_range(),
        strict_multihart_facts: None,
    };
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "openc910".to_string());
    request.apply_config_common_fields(
        &metadata,
        &mut config,
        |config, extensions| config.set_extension_override(extensions),
        |config, coverage_mode| config.coverage_mode = coverage_mode,
    )?;
    config.hart_count = request.effective_hart_count() as u32;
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
        build_openc910_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_openc910_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        OpenCExecutor::new(config)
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
    let config = match build_openc910_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = OpenCExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_openc910_config(&request, run_root, isa_base)?;
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        OpenCExecutor::new(config)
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
    let config = match build_openc910_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = OpenCExecutor::new(config);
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
    plugin_type: OpenC910Plugin,
    static: OPENC910_PLUGIN,
    getter: openc910_plugin,
    core_id: "openc910",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_openc910",
);
