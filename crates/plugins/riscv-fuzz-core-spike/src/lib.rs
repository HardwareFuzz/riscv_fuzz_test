pub mod asm;
mod debug_controller;
mod execute;
pub mod march;
mod metadata;
mod memory_layout;

pub use asm::build_asm_with_lifecycle;
use asm::{build_asm, linker_script};
pub use execute::{
    ExceptionEvent, ExecutorConfig, MemoryWrite, RegisterWrite, SpikeExecutor, SpikeRunResult,
    SpikeTrace,
};
use metadata::{additional_ordinary_ram_ranges, isa_profiles, program_mem_range};
use riscv_fuzz_plugin_api::{
    ConfigError, CorePluginMetadata, ExecuteRequest, ExecutionOutput, ISABase,
    ImplExecutionError, PerHartTypedSequences, PluginDoctorReport, PreparedExecution,
    RiscvCorePlugin,
    doctor::{
        parse_optional_nonzero_timeout_secs_env, push_execution_timeout_override_check,
        required_executable_path_or_command_check,
    },
    streaming::InstructionEvent,
};

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";

fn strict_multihart_execution_facts()
-> Option<riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts> {
    Some(
        riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts {
            // Spike's strict diff map exposes its existing high RAM plus the
            // provider-specific low windows that execution maps explicitly.
            // The separate atomic-PMA declaration remains limited to high RAM.
            ordinary_ram_ranges: std::iter::once((0x8000_0000, 0x9000_0000))
                .chain(additional_ordinary_ram_ranges().iter().copied())
                .collect(),
            machine_mode_at_target_entry: Some(true),
            machine_interrupts_disabled_at_target_entry: Some(true),
            // Coherence is intentionally unknown until the provider contract
            // exposes an independently audited guarantee.
            shared_main_memory_coherent: None,
            // Spike's commit-log parser decodes every `c<csr>_<name>` write
            // in both testcase and framework rows. S19 still needs a bound
            // S-mode/Sv39 environment; this collector fact alone never
            // enables the scenario.
            complete_trap_csr_write_events: true,
            // Spike's commit-log parser retains every integer destination
            // writeback, including the `csrr` reads in its framework handler.
            // S19 runtime binds those reads to the final ELF and verifies the
            // observed fault-entry mepc/mcause/mtval values independently.
            complete_trap_csr_readback_events: true,
            // The generic Spike handler resumes at the next instruction but
            // leaves mcause/mtval holding the trap payload, so it does not
            // establish S19's post-recovery CSR baseline.
            trap_handler_establishes_recovery_baseline: false,
            // The wrapper enables FS/VS before generated code. Its owned
            // commit-log parser retains full F/V bytes and real CSR updates.
            extended_state: Some(riscv_fuzz_plugin_api::ExtendedStateObservationFacts {
                complete_fp_register_writes: true,
                complete_fp_csr_writes: true,
                fp_width_from_isa: true,
                fp_state_enabled_at_target_entry: true,
                // asm.rs establishes both FS and VS as Dirty before the
                // generated target. FP fragments restore fcsr but do not
                // model a general privilege-status restoration.
                fp_status_dirty_at_target_entry: true,
                complete_vector_register_writes: true,
                complete_vector_csr_writes: true,
                vector_width_bits: Some(128),
                vector_element_width_bits: Some(64),
                vector_state_enabled_at_target_entry: true,
                vector_status_dirty_at_target_entry: true,
            }),
            // This wrapper has no fixed S-mode, static-alias or code-slot
            // entry environment; advertising the ISA does not establish one.
            system_environment: None,
        },
    )
}

fn doctor_report() -> PluginDoctorReport {
    let mut checks = vec![required_executable_path_or_command_check(
        "shared Spike executable for all supported ISA/hart combinations",
        execute::SPIKE_BINARY_ENV,
        "Spike accepts either an absolute/relative executable path or a command name resolvable from PATH",
    )];
    push_execution_timeout_override_check(&mut checks, EXEC_TIMEOUT_ENV);
    PluginDoctorReport::new("spike", checks)
}

fn apply_timeout_override(config: &mut ExecutorConfig) -> Result<(), ImplExecutionError> {
    if let Some(timeout) = parse_optional_nonzero_timeout_secs_env(EXEC_TIMEOUT_ENV)
        .map_err(ImplExecutionError::Generic)?
    {
        config.timeout = Some(timeout);
    }
    Ok(())
}

fn validate_execute_request(
    request: &ExecuteRequest<'_>,
    metadata: &riscv_fuzz_plugin_api::CorePluginMetadata,
) -> Result<(), ImplExecutionError> {
    riscv_fuzz_plugin_api::validate_execute_request_with_config(
        request,
        metadata,
        build_spike_config,
    )
}

fn build_spike_config(
    request: &ExecuteRequest<'_>,
    run_root: &std::path::Path,
    isa_base: ISABase,
) -> Result<ExecutorConfig, ImplExecutionError> {
    let mut config = ExecutorConfig::new(run_root.to_path_buf(), isa_base, "spike".to_string());
    request.apply_config_common_fields(
        __plugin_metadata(),
        &mut config,
        |config, extensions| config.set_extension_override(extensions),
        |_, _| {},
    )?;
    config.set_testcase_ram_range(request.testcase_ram_range);
    config
        .testcase_memory_map_arg()
        .map_err(ImplExecutionError::from)?;
    apply_timeout_override(&mut config)?;
    if request.alignment_mode.allows_unaligned() {
        config.enable_runtime_zicclsm();
    }
    Ok(config)
}

fn execute_request(request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError> {
    let run_root = request.run_root;
    let isa_base = request.isa_base;
    let config = build_spike_config(&request, run_root, isa_base)?;
    let output = request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        SpikeExecutor::new(config)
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

    let config = match build_spike_config(&request, run_root, isa_base) {
        Ok(c) => c,
        Err(e) => {
            emit(InstructionEvent::Failed { error: e });
            return;
        }
    };
    let executor = SpikeExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor.execute_streaming(run_root, per_hart, typed_sequences, emit);
    });
}

fn prepare_execution_request(
    request: ExecuteRequest<'_>,
) -> Result<PreparedExecution, ImplExecutionError> {
    let run_root = request.run_root;
    let config = build_spike_config(&request, run_root, request.isa_base)?;
    let executor = SpikeExecutor::new(config);
    request.with_per_hart_asm_and_typed_sequences(|per_hart, typed_sequences| {
        executor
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
    let config = match build_spike_config(&request, run_root, request.isa_base) {
        Ok(config) => config,
        Err(error) => {
            emit(InstructionEvent::Failed { error });
            return;
        }
    };
    let executor = SpikeExecutor::new(config);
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

struct SpikePlugin;

static SPIKE_PLUGIN: SpikePlugin = SpikePlugin;

fn spike_plugin() -> &'static dyn RiscvCorePlugin {
    &SPIKE_PLUGIN
}

fn __plugin_metadata() -> &'static CorePluginMetadata {
    static METADATA: std::sync::OnceLock<CorePluginMetadata> = std::sync::OnceLock::new();
    METADATA.get_or_init(|| CorePluginMetadata {
        core_id: "spike".to_string(),
        isa_profiles: isa_profiles(),
        program_mem_range: program_mem_range(),
        strict_multihart_facts: strict_multihart_execution_facts(),
    })
}

impl RiscvCorePlugin for SpikePlugin {
    fn metadata(&self) -> &CorePluginMetadata {
        __plugin_metadata()
    }

    fn doctor(&self) -> PluginDoctorReport {
        doctor_report()
    }

    fn linker_script(&self) -> &str {
        linker_script()
    }

    fn build_asm(
        &self,
        hart_inputs: PerHartTypedSequences<'_>,
        isa_base: ISABase,
    ) -> Result<String, ConfigError> {
        riscv_fuzz_plugin_api::build_per_hart_asm(hart_inputs, isa_base, build_asm)
    }

    fn validate_execute_request(
        &self,
        request: &ExecuteRequest<'_>,
    ) -> Result<(), ImplExecutionError> {
        validate_execute_request(request, __plugin_metadata())
    }

    fn execute(
        &self,
        request: ExecuteRequest<'_>,
    ) -> Result<ExecutionOutput, ImplExecutionError> {
        execute_request(request)
    }

    fn execute_streaming(
        &self,
        request: ExecuteRequest<'_>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        execute_streaming_request(request, emit)
    }

    fn supports_prepared_execution(&self) -> bool {
        true
    }

    fn prepare_execution(
        &self,
        request: ExecuteRequest<'_>,
    ) -> Result<PreparedExecution, ImplExecutionError> {
        prepare_execution_request(request)
    }

    fn execute_prepared_streaming(
        &self,
        request: ExecuteRequest<'_>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        execute_prepared_streaming_request(request, prepared, emit)
    }
}

riscv_fuzz_plugin_api::export_c_plugin_descriptor!(
    "riscv_fuzz_plugin_descriptor_v8__riscv_fuzz_core_spike",
    spike_plugin
);

