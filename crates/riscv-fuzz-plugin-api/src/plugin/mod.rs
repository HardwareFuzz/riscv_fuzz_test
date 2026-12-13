mod contract;
mod macros;
mod prepared;
mod request;

pub use contract::RiscvCorePlugin;
pub use prepared::{PreparedExecution, PreparedHartSite, PreparedPhysicalInstruction};
pub use request::{
    ExecuteRequest, OwnedExecuteRequest, PerHartTypedSequences, build_per_hart_asm,
    execute_with_config, flattened_sequence_instruction_count, flattened_typed_instructions,
    typed_instruction_matches, typed_instruction_signature, typed_sequences_for_hart,
    validate_dynamic_execution_identity, validate_execute_request_with_config,
    validate_typed_execution_output,
};
