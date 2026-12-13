mod asm;
pub mod execute;
mod metadata;

use asm::{build_asm, linker_script};
pub use execute::{
    Cva6Executor, ExceptionEvent, ExceptionSource, ExecutorConfig, MemoryWrite, RegisterWrite,
    RvfiTrace, TraceConfig,
};
use metadata::{isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    CoverageMode, ExecuteRequest, ExecutionOutput, ISABase, ImplExecutionError, PluginDoctorCheck,
    PluginDoctorReport, PreparedExecution,
    doctor::{
        FloatProfileBinaryCheckSpec, float_profile_requirement_label,
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        push_float_profile_binary_checks, required_directory_with_executable_check,
        required_executable_path_check,
    },
    metadata::FloatExtension,
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cva6BinaryFamily {
    Integer,
    SingleFloat,
    DoubleFloat,
}

const CVA6_BINARY_FAMILY_SPECS: [FloatProfileBinaryCheckSpec<Cva6BinaryFamily>; 3] = [
    FloatProfileBinaryCheckSpec {
        family: Cva6BinaryFamily::Integer,
        label_suffix: "no-float profile",
        single_hart_note: "CVA6 no-float requests reuse the rv32f or rv64fd single-hart wrapper that is still shipped in the provider artifact set",
        dual_hart_note: "CVA6 no-float requests reuse the rv32f or rv64fd dual-hart wrapper that is still shipped in the provider artifact set",
    },
    FloatProfileBinaryCheckSpec {
        family: Cva6BinaryFamily::SingleFloat,
        label_suffix: "f-only float profile",
        single_hart_note: "CVA6 RV32F profile expects a concrete single-hart wrapper path in the environment",
        dual_hart_note: "CVA6 RV32F profile expects a concrete dual-hart wrapper path in the environment",
    },
    FloatProfileBinaryCheckSpec {
        family: Cva6BinaryFamily::DoubleFloat,
        label_suffix: "fd float profile",
        single_hart_note: "CVA6 RV64 requests use the rv64fd single-hart wrapper path in the environment",
        dual_hart_note: "CVA6 RV64 requests use the rv64fd dual-hart wrapper path in the environment",
    },
];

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

fn cva6_binary_env_var(
    isa: ISABase,
    multicore: bool,
    mode: CoverageMode,
    family: Cva6BinaryFamily,
) -> &'static str {
    match (isa, multicore, mode, family) {
        (ISABase::Rv32, false, CoverageMode::Off, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C"
        }
        (ISABase::Rv32, false, CoverageMode::Full, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C_COV"
        }
        (ISABase::Rv32, false, CoverageMode::Light, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C_COV_LIGHT"
        }
        (ISABase::Rv32, false, CoverageMode::Off, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C"
        }
        (ISABase::Rv32, false, CoverageMode::Full, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C_COV"
        }
        (ISABase::Rv32, false, CoverageMode::Light, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_1C_COV_LIGHT"
        }
        (ISABase::Rv64, false, CoverageMode::Off, _) => "CX_RISCV_CORES_CVA6_RV64FD_1C",
        (ISABase::Rv64, false, CoverageMode::Full, _) => "CX_RISCV_CORES_CVA6_RV64FD_1C_COV",
        (ISABase::Rv64, false, CoverageMode::Light, _) => "CX_RISCV_CORES_CVA6_RV64FD_1C_COV_LIGHT",
        (ISABase::Rv32, true, CoverageMode::Off, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C"
        }
        (ISABase::Rv32, true, CoverageMode::Full, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C_COV"
        }
        (ISABase::Rv32, true, CoverageMode::Light, Cva6BinaryFamily::Integer) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C_COV_LIGHT"
        }
        (ISABase::Rv32, true, CoverageMode::Off, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C"
        }
        (ISABase::Rv32, true, CoverageMode::Full, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C_COV"
        }
        (ISABase::Rv32, true, CoverageMode::Light, Cva6BinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_CVA6_RV32F_2C_COV_LIGHT"
        }
        (ISABase::Rv64, true, CoverageMode::Off, _) => "CX_RISCV_CORES_CVA6_RV64FD_2C",
        (ISABase::Rv64, true, CoverageMode::Full, _) => "CX_RISCV_CORES_CVA6_RV64FD_2C_COV",
        (ISABase::Rv64, true, CoverageMode::Light, _) => "CX_RISCV_CORES_CVA6_RV64FD_2C_COV_LIGHT",
        (ISABase::Rv32, _, _, Cva6BinaryFamily::DoubleFloat) => {
            panic!("CVA6 does not provide an RV32FD wrapper")
        }
    }
}

fn append_timeout_override_checks(checks: &mut Vec<PluginDoctorCheck>) {
    push_execution_timeout_override_check(checks, EXEC_TIMEOUT_ENV);
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = Vec::new();
    let profiles = isa_profiles();

    for isa in [ISABase::Rv32, ISABase::Rv64] {
        let profile = profiles.for_isa(isa);
        if !profile.supported {
            continue;
        }
        push_float_profile_binary_checks(
            &mut checks,
            profile,
            isa,
            &CVA6_BINARY_FAMILY_SPECS,
            |profile, family| match family {
                Cva6BinaryFamily::Integer => profile.supports_float_choice(FloatExtension::None),
                Cva6BinaryFamily::SingleFloat => profile.supports_float_choice(FloatExtension::F),
                Cva6BinaryFamily::DoubleFloat => profile.supports_float_choice(FloatExtension::FD),
            },
            |isa, mode, spec| {
                required_executable_path_check(
                    float_profile_requirement_label(isa, "1-hart", mode, spec.label_suffix),
                    cva6_binary_env_var(isa, false, mode, spec.family),
                    spec.single_hart_note,
                )
            },
            |isa, mode, spec| {
                Some(required_executable_path_check(
                    float_profile_requirement_label(isa, "2-hart", mode, spec.label_suffix),
                    cva6_binary_env_var(isa, true, mode, spec.family),
                    spec.dual_hart_note,
                ))
            },
        );
    }

    checks.push(required_directory_with_executable_check(
        "RISCV toolchain root for `riscv64-unknown-elf-nm`",
        "RISCV",
        "bin/riscv64-unknown-elf-nm",
        "CVA6 resolves `tohost` by invoking `$RISCV/bin/riscv64-unknown-elf-nm`",
    ));
    append_timeout_override_checks(&mut checks);

    PluginDoctorReport::new("cva6", checks)
}

fn build_cva6_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "cva6".to_string())
        .map_err(ImplExecutionError::from)?;
    request.apply_config_common_fields(
        __plugin_metadata(),
        &mut config,
        |config, extensions| config.set_extension_override(extensions),
        |config, coverage_mode| config.coverage_mode = coverage_mode,
    )?;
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
        build_cva6_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_cva6_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        Cva6Executor::new(config)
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
    let config = match build_cva6_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = Cva6Executor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_cva6_config(&request, run_root, isa_base)?;
    let executor = Cva6Executor::new(config);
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
    let config = match build_cva6_config(&request, run_root, isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = Cva6Executor::new(config);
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
    plugin_type: Cva6Plugin,
    static: CVA6_PLUGIN,
    getter: cva6_plugin,
    core_id: "cva6",
    strict_multihart_facts: None,
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_cva6",
);

