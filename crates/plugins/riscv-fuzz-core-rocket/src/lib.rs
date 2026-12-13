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
    CoverageMode, ExecuteRequest, ExecutionOutput, FloatExtension, ISABase, ImplExecutionError,
    PluginDoctorCheck, PluginDoctorReport,
    doctor::{
        FloatProfileBinaryCheckSpec, float_profile_requirement_label,
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        push_float_profile_binary_checks, required_executable_path_check_with_fallback,
    },
    streaming::InstructionEvent,
};

fn strict_multihart_execution_facts()
-> Option<riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts> {
    Some(
        riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts {
            // The Rocket profile documents the wrapper's coherent DRAM window and
            // its atomic PMA range. Its generated entry sequence does not attest
            // the privilege or machine-interrupt state, so those facts stay unknown.
            ordinary_ram_ranges: vec![(0x8000_0000, 0x8800_0000)],
            machine_mode_at_target_entry: None,
            machine_interrupts_disabled_at_target_entry: None,
            shared_main_memory_coherent: Some(true),
            extended_state: None,
            system_environment: None,
            complete_trap_csr_write_events: false,
            trap_handler_establishes_recovery_baseline: false,
            complete_trap_csr_readback_events: false,
        },
    )
}

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";
// Rocket's dual-hart Verilator wrappers spend substantially longer in reset,
// boot, and the completion handshake than the single-hart wrapper.  Keep the
// ordinary timeout as the caller's explicit limit, but make the plugin's
// default usable for a multi-hart request when no override was supplied.  The
// streaming diff layer has an independent event-gap/overall watchdog.
const DUAL_HART_TIMEOUT_FLOOR_SECS: u64 = 600;
const DUAL_HART_TIMEOUT_MULTIPLIER: u64 = 4;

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

fn apply_timeout_override(
    config: &mut ExecutorConfig,
    hart_count: u32,
) -> Result<(), riscv_fuzz_plugin_api::ImplExecutionError> {
    let timeout_override = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(riscv_fuzz_plugin_api::ImplExecutionError::Generic)?;
    // Apply the dual-hart default before the environment override.  An
    // explicit RISCV_FUZZ_EXEC_TIMEOUT_SECS remains an exact caller-selected
    // limit (including intentionally short timeout tests).
    widen_dual_hart_timeout(config, hart_count);
    if let Some(timeout) = timeout_override {
        config.timeout = Some(timeout);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RocketBinaryFamily {
    Integer,
    SingleFloat,
    DoubleFloat,
}

const ROCKET_BINARY_FAMILY_SPECS: [FloatProfileBinaryCheckSpec<RocketBinaryFamily>; 3] = [
    FloatProfileBinaryCheckSpec {
        family: RocketBinaryFamily::Integer,
        label_suffix: "no-float profile",
        single_hart_note: "Rocket no-float requests reuse the single-hart F-only wrapper that remains in the provider artifact set",
        dual_hart_note: "Rocket no-float requests reuse the dual-hart F-only wrapper that remains in the provider artifact set",
    },
    FloatProfileBinaryCheckSpec {
        family: RocketBinaryFamily::SingleFloat,
        label_suffix: "f-only float profile",
        single_hart_note: "Rocket uses a dedicated single-hart F-only wrapper when the active float profile enables F but not D",
        dual_hart_note: "Rocket uses a dedicated dual-hart F-only wrapper when the active float profile enables F but not D",
    },
    FloatProfileBinaryCheckSpec {
        family: RocketBinaryFamily::DoubleFloat,
        label_suffix: "fd float profile",
        single_hart_note: "Rocket uses a dedicated single-hart FD wrapper when the active float profile includes D",
        dual_hart_note: "Rocket uses a dedicated dual-hart FD wrapper when the active float profile includes D",
    },
];

fn rocket_binary_env_var(
    isa: ISABase,
    multicore: bool,
    mode: CoverageMode,
    family: RocketBinaryFamily,
) -> &'static str {
    match (isa, multicore, mode, family) {
        (ISABase::Rv32, false, CoverageMode::Off, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C"
        }
        (ISABase::Rv32, false, CoverageMode::Full, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C_COV"
        }
        (ISABase::Rv32, false, CoverageMode::Light, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C_COV_LIGHT"
        }
        (ISABase::Rv32, true, CoverageMode::Off, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C"
        }
        (ISABase::Rv32, true, CoverageMode::Full, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C_COV"
        }
        (ISABase::Rv32, true, CoverageMode::Light, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C_COV_LIGHT"
        }
        (ISABase::Rv32, false, CoverageMode::Off, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_1C"
        }
        (ISABase::Rv32, false, CoverageMode::Full, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_1C_COV"
        }
        (ISABase::Rv32, false, CoverageMode::Light, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_1C_COV_LIGHT"
        }
        (ISABase::Rv32, true, CoverageMode::Off, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_2C"
        }
        (ISABase::Rv32, true, CoverageMode::Full, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_2C_COV"
        }
        (ISABase::Rv32, true, CoverageMode::Light, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32FD_2C_COV_LIGHT"
        }
        (ISABase::Rv32, false, CoverageMode::Off, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C"
        }
        (ISABase::Rv32, false, CoverageMode::Full, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C_COV"
        }
        (ISABase::Rv32, false, CoverageMode::Light, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C_COV_LIGHT"
        }
        (ISABase::Rv32, true, CoverageMode::Off, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C"
        }
        (ISABase::Rv32, true, CoverageMode::Full, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C_COV"
        }
        (ISABase::Rv32, true, CoverageMode::Light, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV32F_2C_COV_LIGHT"
        }
        (ISABase::Rv64, false, CoverageMode::Off, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C"
        }
        (ISABase::Rv64, false, CoverageMode::Full, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C_COV"
        }
        (ISABase::Rv64, false, CoverageMode::Light, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C_COV_LIGHT"
        }
        (ISABase::Rv64, true, CoverageMode::Off, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C"
        }
        (ISABase::Rv64, true, CoverageMode::Full, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C_COV"
        }
        (ISABase::Rv64, true, CoverageMode::Light, RocketBinaryFamily::Integer) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C_COV_LIGHT"
        }
        (ISABase::Rv64, false, CoverageMode::Off, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C"
        }
        (ISABase::Rv64, false, CoverageMode::Full, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C_COV"
        }
        (ISABase::Rv64, false, CoverageMode::Light, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_1C_COV_LIGHT"
        }
        (ISABase::Rv64, true, CoverageMode::Off, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C"
        }
        (ISABase::Rv64, true, CoverageMode::Full, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C_COV"
        }
        (ISABase::Rv64, true, CoverageMode::Light, RocketBinaryFamily::SingleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64F_2C_COV_LIGHT"
        }
        (ISABase::Rv64, false, CoverageMode::Off, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_1C"
        }
        (ISABase::Rv64, false, CoverageMode::Full, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_1C_COV"
        }
        (ISABase::Rv64, false, CoverageMode::Light, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_1C_COV_LIGHT"
        }
        (ISABase::Rv64, true, CoverageMode::Off, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_2C"
        }
        (ISABase::Rv64, true, CoverageMode::Full, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_2C_COV"
        }
        (ISABase::Rv64, true, CoverageMode::Light, RocketBinaryFamily::DoubleFloat) => {
            "CX_RISCV_CORES_ROCKET_CHIP_RV64FD_2C_COV_LIGHT"
        }
    }
}

fn rocket_binary_fallback_env_var(
    isa: ISABase,
    multicore: bool,
    mode: CoverageMode,
    family: RocketBinaryFamily,
) -> Option<&'static str> {
    match family {
        RocketBinaryFamily::Integer | RocketBinaryFamily::SingleFloat => Some(
            rocket_binary_env_var(isa, multicore, mode, RocketBinaryFamily::DoubleFloat),
        ),
        RocketBinaryFamily::DoubleFloat => None,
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
            &ROCKET_BINARY_FAMILY_SPECS,
            |profile, family| match family {
                RocketBinaryFamily::Integer => profile.supports_float_choice(FloatExtension::None),
                RocketBinaryFamily::SingleFloat => profile.supports_float_choice(FloatExtension::F),
                RocketBinaryFamily::DoubleFloat => {
                    profile.supports_float_choice(FloatExtension::FD)
                }
            },
            |isa, mode, spec| {
                required_executable_path_check_with_fallback(
                    float_profile_requirement_label(isa, "1-hart", mode, spec.label_suffix),
                    rocket_binary_env_var(isa, false, mode, spec.family),
                    rocket_binary_fallback_env_var(isa, false, mode, spec.family),
                    spec.single_hart_note,
                )
            },
            |isa, mode, spec| {
                Some(required_executable_path_check_with_fallback(
                    float_profile_requirement_label(isa, "2-hart", mode, spec.label_suffix),
                    rocket_binary_env_var(isa, true, mode, spec.family),
                    rocket_binary_fallback_env_var(isa, true, mode, spec.family),
                    spec.dual_hart_note,
                ))
            },
        );
    }

    append_timeout_override_checks(&mut checks);
    PluginDoctorReport::new("rocket", checks)
}

fn build_rocket_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let metadata = riscv_fuzz_plugin_api::CorePluginMetadata {
        core_id: "rocket".to_string(),
        isa_profiles: isa_profiles(),
        program_mem_range: program_mem_range(),
        strict_multihart_facts: strict_multihart_execution_facts(),
    };
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "rocket".to_string());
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
        build_rocket_config,
    )
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_rocket_config(&request, run_root, isa_base)?;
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
    let config = match build_rocket_config(&request, run_root, isa_base) {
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
    let config = build_rocket_config(&request, run_root, request.isa_base)?;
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
    let config = match build_rocket_config(&request, run_root, request.isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = RocketExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming_prepared(run_root, per_hart, typed_sequences, prepared, emit);
    });
}

riscv_fuzz_plugin_api::declare_riscv_core_plugin!(
    plugin_type: RocketPlugin,
    static: ROCKET_PLUGIN,
    getter: rocket_plugin,
    core_id: "rocket",
    strict_multihart_facts: strict_multihart_execution_facts(),
    doctor: doctor_report,
    linker_script: linker_script,
    build_asm: build_asm,
    validate: validate_execute_request,
    execute: execute_request,
    execute_streaming: execute_streaming_request,
    prepare: prepare_execution_request,
    execute_prepared_streaming: execute_prepared_streaming_request,
    export_symbol: "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_rocket",
);
