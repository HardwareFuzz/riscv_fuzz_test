mod asm;
pub mod execute;
mod metadata;

use asm::{build_asm, linker_script};
pub use execute::{
    ExceptionEvent, ExecutorConfig, MemoryWrite, RegisterWrite, TraceConfig, VexExecutor,
};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    CoverageMode, ExecuteRequest, ExecutionOutput, FloatExtension, ISABase, ImplExecutionError,
    PluginDoctorCheck, PluginDoctorReport, PreparedExecution,
    doctor::{
        FloatProfileBinaryCheckSpec, float_profile_requirement_label,
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        push_float_profile_binary_checks, required_executable_path_check,
        required_executable_path_check_with_validation,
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
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VexBinaryFamily {
    NoFloat,
    FOnly,
    FD,
}

const VEX_BINARY_FAMILY_SPECS: [FloatProfileBinaryCheckSpec<VexBinaryFamily>; 3] = [
    FloatProfileBinaryCheckSpec {
        family: VexBinaryFamily::NoFloat,
        label_suffix: "no-float profile",
        single_hart_note: "Vex no-float single-hart requests reuse the canonical rv32fd wrapper",
        dual_hart_note: "Vex multicore no-float requests reuse the rv32fd wrapper and it must embed run.regTrace/run.memTrace/run.logTrace markers",
    },
    FloatProfileBinaryCheckSpec {
        family: VexBinaryFamily::FOnly,
        label_suffix: "f-only float profile",
        single_hart_note: "Vex single-hart F-only requests reuse the canonical rv32fd wrapper",
        dual_hart_note: "Vex multicore F-only requests reuse the rv32fd wrapper because no 2-hart rv32f artifact is shipped",
    },
    FloatProfileBinaryCheckSpec {
        family: VexBinaryFamily::FD,
        label_suffix: "fd float profile",
        single_hart_note: "Vex uses a dedicated single-hart RV32FD wrapper when float-toggle selects FD",
        dual_hart_note: "Vex multicore FD wrapper must embed run.regTrace/run.fregTrace/run.memTrace/run.logTrace markers",
    },
];

fn vex_binary_env_var(
    multicore: bool,
    mode: CoverageMode,
    family: VexBinaryFamily,
) -> Option<&'static str> {
    match (multicore, mode, family) {
        (false, CoverageMode::Off, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C")
        }
        (false, CoverageMode::Full, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV")
        }
        (false, CoverageMode::Light, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT")
        }
        (false, CoverageMode::Off, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C")
        }
        (false, CoverageMode::Full, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV")
        }
        (false, CoverageMode::Light, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT")
        }
        (false, CoverageMode::Off, VexBinaryFamily::FD) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C")
        }
        (false, CoverageMode::Full, VexBinaryFamily::FD) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV")
        }
        (false, CoverageMode::Light, VexBinaryFamily::FD) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_1C_COV_LIGHT")
        }
        (true, CoverageMode::Off, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C")
        }
        (true, CoverageMode::Full, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV")
        }
        (true, CoverageMode::Light, VexBinaryFamily::NoFloat) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV_LIGHT")
        }
        (true, CoverageMode::Off, VexBinaryFamily::FD) => Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C"),
        (true, CoverageMode::Full, VexBinaryFamily::FD) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV")
        }
        (true, CoverageMode::Light, VexBinaryFamily::FD) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV_LIGHT")
        }
        (true, CoverageMode::Off, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C")
        }
        (true, CoverageMode::Full, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV")
        }
        (true, CoverageMode::Light, VexBinaryFamily::FOnly) => {
            Some("CX_RISCV_CORES_VEXRISCV_RV32FD_2C_COV_LIGHT")
        }
    }
}

fn append_timeout_override_checks(checks: &mut Vec<PluginDoctorCheck>) {
    push_execution_timeout_override_check(checks, EXEC_TIMEOUT_ENV);
}

fn vex_multicore_trace_markers_check(
    path: &std::path::Path,
    require_freg_trace: bool,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|error| format!("failed to read binary: {error}"))?;
    let has_reg = bytes
        .windows(b"run.regTrace".len())
        .any(|w| w == b"run.regTrace");
    let has_mem = bytes
        .windows(b"run.memTrace".len())
        .any(|w| w == b"run.memTrace");
    let has_log = bytes
        .windows(b"run.logTrace".len())
        .any(|w| w == b"run.logTrace");
    let has_freg = bytes
        .windows(b"run.fregTrace".len())
        .any(|w| w == b"run.fregTrace");
    if has_reg && has_mem && has_log && (!require_freg_trace || has_freg) {
        Ok(())
    } else {
        let required = if require_freg_trace {
            "run.regTrace/run.fregTrace/run.memTrace/run.logTrace"
        } else {
            "run.regTrace/run.memTrace/run.logTrace"
        };
        Err(format!(
            "binary is missing required multicore trace markers ({required})"
        ))
    }
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = Vec::new();
    let profiles = isa_profiles();
    let rv32 = profiles.for_isa(ISABase::Rv32);

    push_float_profile_binary_checks(
        &mut checks,
        rv32,
        ISABase::Rv32,
        &VEX_BINARY_FAMILY_SPECS,
        |profile, family| match family {
            VexBinaryFamily::NoFloat => profile.supports_float_choice(FloatExtension::None),
            VexBinaryFamily::FOnly => profile.supports_float_choice(FloatExtension::F),
            VexBinaryFamily::FD => profile.supports_float_choice(FloatExtension::FD),
        },
        |isa, mode, spec| {
            required_executable_path_check(
                float_profile_requirement_label(isa, "1-hart", mode, spec.label_suffix),
                vex_binary_env_var(false, mode, spec.family)
                    .expect("single-hart Vex wrapper env must exist"),
                spec.single_hart_note,
            )
        },
        |isa, mode, spec| match spec.family {
            VexBinaryFamily::NoFloat => Some(required_executable_path_check_with_validation(
                float_profile_requirement_label(isa, "2-hart", mode, spec.label_suffix),
                vex_binary_env_var(true, mode, spec.family)
                    .expect("dual-hart no-float Vex wrapper env must exist"),
                spec.dual_hart_note,
                |path| vex_multicore_trace_markers_check(path, false),
            )),
            VexBinaryFamily::FOnly | VexBinaryFamily::FD => {
                Some(required_executable_path_check_with_validation(
                    float_profile_requirement_label(isa, "2-hart", mode, spec.label_suffix),
                    vex_binary_env_var(true, mode, spec.family)
                        .expect("dual-hart floating-point Vex wrapper env must exist"),
                    spec.dual_hart_note,
                    |path| vex_multicore_trace_markers_check(path, true),
                ))
            }
        },
    );

    append_timeout_override_checks(&mut checks);
    PluginDoctorReport::new("vex", checks)
}

fn build_vex_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "vex".to_string())?;
    request.apply_config_common_fields(
        __plugin_metadata(),
        &mut config,
        |config, extensions| config.set_extension_override(extensions),
        |config, coverage_mode| config.coverage_mode = coverage_mode,
    )?;
    config.allow_unaligned = request.alignment_mode.allows_unaligned();
    apply_timeout_override(&mut config)?;
    Ok(config)
}

fn validate_execute_request(
    request: &ExecuteRequest<'_>,
    metadata: &riscv_fuzz_plugin_api::CorePluginMetadata,
) -> Result<(), ImplExecutionError> {
    riscv_fuzz_plugin_api::validate_execute_request_with_config(request, metadata, build_vex_config)
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_vex_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        VexExecutor::new(config).execute_with_typed_sequences(run_root, per_hart, typed_sequences)
    })?;
    request.finalize_execution_output(output)
}

fn execute_streaming_request(
    request: ExecuteRequest<'_>,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = match build_vex_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = VexExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_vex_config(&request, run_root, isa_base)?;
    let executor = VexExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.prepare_for_streaming(run_root, per_hart, typed_sequences)
    })
}

fn execute_prepared_streaming_request(
    request: ExecuteRequest<'_>,
    prepared: &PreparedExecution,
    emit: &mut dyn FnMut(InstructionEvent) -> bool,
) {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = match build_vex_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = VexExecutor::new(config);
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
    plugin_type: VexPlugin,
    static: VEX_PLUGIN,
    getter: vex_plugin,
    core_id: "vex",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_vex",
);

