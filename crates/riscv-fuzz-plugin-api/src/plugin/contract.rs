use crate::doctor::PluginDoctorReport;
use crate::error::{ConfigError, ImplExecutionError};
use crate::execution::ExecutionOutput;
use crate::isa::ISABase;
use crate::metadata::CorePluginMetadata;
use crate::streaming::InstructionEvent;

use super::{ExecuteRequest, PerHartTypedSequences, PreparedExecution};

pub trait RiscvCorePlugin: Sync + Send {
    fn metadata(&self) -> &CorePluginMetadata;

    fn doctor(&self) -> PluginDoctorReport {
        PluginDoctorReport::empty(self.metadata().core_id.clone())
    }

    fn linker_script(&self) -> &str;

    fn build_asm(
        &self,
        hart_inputs: PerHartTypedSequences<'_>,
        isa_base: ISABase,
    ) -> Result<String, ConfigError>;

    fn validate_execute_request(
        &self,
        request: &ExecuteRequest<'_>,
    ) -> Result<(), ImplExecutionError>;

    /// Execute the request and return its complete architectural trace.
    ///
    /// A successful result asserts that each hart's trace contains every
    /// dynamic retired instruction and precise trap event, including framework
    /// and trap-handler instructions, and every architectural register/CSR
    /// write and memory byte write exactly once. See
    /// [`HartExecutionOutput`](crate::execution::HartExecutionOutput) and
    /// [`AsmInstructionExecution`](crate::execution::AsmInstructionExecution).
    /// If the provider cannot guarantee complete trace rows or effects, it must
    /// return an execution error rather than a successful partial output.
    fn execute(&self, request: ExecuteRequest<'_>) -> Result<ExecutionOutput, ImplExecutionError>;

    /// Execute the request and emit per-instruction events via `emit` as execution proceeds.
    ///
    /// The default implementation runs `execute()` to completion and then emits
    /// all instructions followed by a `Completed` event.  Plugins that support
    /// real-time streaming (e.g. Spike reading stderr line-by-line) override this
    /// to emit events earlier, enabling callers to detect the first diff and cancel
    /// remaining runs without waiting for the full ELF to finish.
    ///
    /// The callback receives an `InstructionEvent`.  A plugin may resend the
    /// same `(hart_id, token)` CX Trace V2 row when later trace lines complete
    /// its writes or exceptions. Legacy rows with a start cycle fall back to
    /// `(hart_id, pc, clk_start)`. An untimed legacy row has no stable dynamic
    /// identity: emit it only in the terminal snapshot, and preserve repeated
    /// PCs so complete-trace validation can reject ambiguity. Re-sent
    /// identified rows must keep the same instruction, immutable
    /// architectural-terminal timing and trace instruction id so callers can
    /// merge them deterministically.
    /// A `Completed` event additionally asserts that no dynamic instruction
    /// rows or architectural writes were omitted, including rows and effects
    /// from unmapped trap-handler/framework code. If exhaustive collection is
    /// impossible, emit `Failed` instead of `Completed`.
    /// Returning `false` from the callback signals that the caller wants early
    /// termination; the plugin should stop execution as soon as it can
    /// (best-effort: not all plugins can honour this).  Returning `true`
    /// continues normally.
    ///
    /// # Current usage status (audit, 2026-05)
    ///
    /// - Every built-in core plugin overrides this method and emits true
    ///   streaming snapshots from the simulator's live stdout/stderr or growing
    ///   trace files. The buffered default remains only for third-party plugins
    ///   that have not implemented real-time streaming yet.
    /// - The testcase engine routes normal execution through this method and
    ///   collects events back into `ExecutionOutput`. The diff runner consumes
    ///   the stream directly so it can compare ready trace instruction rows
    ///   and cancel remaining executions after the first localized divergence.
    fn execute_streaming(
        &self,
        request: ExecuteRequest<'_>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        match self.execute(request) {
            Ok(output) => {
                // The buffered fallback does not have live retirement order,
                // but it can still avoid presenting every hart as one long
                // queue to a back-pressured receiver. Interleave one row per
                // hart per pass while preserving each hart's local order.
                let harts = output.per_hart.values().collect::<Vec<_>>();
                let mut next_instruction = vec![0usize; harts.len()];
                let mut keep_going = true;
                'rounds: loop {
                    let mut emitted_any = false;
                    for (hart, next_index) in harts.iter().zip(next_instruction.iter_mut()) {
                        let Some(asm) = hart.instructions.get(*next_index) else {
                            continue;
                        };
                        *next_index += 1;
                        emitted_any = true;
                        keep_going = emit(InstructionEvent::Instruction {
                            hart_id: hart.hart_id,
                            instruction: asm.clone(),
                        });
                        if !keep_going {
                            break 'rounds;
                        }
                    }
                    if !emitted_any {
                        break;
                    }
                }
                if keep_going {
                    emit(InstructionEvent::Completed { perf: output.perf });
                }
            }
            Err(error) => {
                emit(InstructionEvent::Failed { error });
            }
        }
    }

    /// Whether this provider can build and commit the exact final executable
    /// image without starting the target simulator. Strict sealed-fragment
    /// comparison uses this as a fail-closed capability gate.
    fn supports_prepared_execution(&self) -> bool {
        false
    }

    /// Build the exact image and final per-hart physical mapping that will be
    /// used by a later `execute_prepared_streaming` call. This method must not
    /// start the simulator or perform architectural execution.
    fn prepare_execution(
        &self,
        _request: ExecuteRequest<'_>,
    ) -> Result<PreparedExecution, ImplExecutionError> {
        Err(ImplExecutionError::Generic(format!(
            "provider {} does not support prepare-before-execute",
            self.metadata().core_id
        )))
    }

    /// Execute a previously prepared image. The provider must verify that the
    /// committed image is still the one named by `prepared` and must not
    /// rebuild it after the cross-provider image barrier.
    fn execute_prepared_streaming(
        &self,
        request: ExecuteRequest<'_>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) {
        let _ = request;
        emit(InstructionEvent::Failed {
            error: ImplExecutionError::Generic(format!(
                "provider {} does not support execution from a committed image",
                prepared.core_id
            )),
        });
    }
}

