//! Revalidate a finalized fragment testcase against its persisted manifest.
//!
//! The plan record is metadata: it says which words and byte ranges each
//! fragment claims. The manifest inside it records the exact static text of
//! every hart's stream. Rebuilding that stream from the finalized testcase and
//! revalidating it is what proves the program that will run is the program the
//! record describes — a matching seed or scenario name is not a certificate.
//!
//! The engine never materializes the static instruction text on its own: the
//! labels, `li`/`la` helpers and data directives the assembler consumes are
//! already committed into each hart's sealed capsule, so the stream is
//! reconstructed from that capsule rather than re-derived.

use riscv_instruction::fragments::{
    FragmentProgramRequest, HartStream, validate_fragment_program_manifest,
};
use riscv_instruction_types::FragmentPlanRecord;

use crate::sequence_filter::normalized_extension_names;
use crate::testcase::GeneratedTestCase;

/// Rebuild the per-hart fragment streams from the finalized testcase.
///
/// A sealed fragment program gives every hart exactly one test capsule; the
/// INIT phase belongs to the harness and is not part of the fragment manifest.
fn hart_streams(testcase: &GeneratedTestCase) -> Result<Vec<HartStream>, String> {
    let mut streams = Vec::with_capacity(testcase.harts.len());
    for hart in &testcase.harts {
        let [capsule] = hart.test.as_slice() else {
            return Err(format!(
                "hart {} carries {} fragment capsules, but a sealed program gives each hart exactly one",
                hart.hart_id,
                hart.test.len()
            ));
        };
        streams.push(HartStream {
            pre_instructions: capsule.pre_instructions.clone(),
            instruction: capsule.instruction.clone(),
            post_instructions: capsule.post_instructions.clone(),
        });
    }
    Ok(streams)
}

/// Revalidate the finalized fragment program against its persisted record.
///
/// This runs on the materialized input, so an engine step that changed the
/// ordering, dropped a fragment or rewrote an instruction cannot keep the
/// certificate.
pub(crate) fn validate_fragment_manifest(
    testcase: &GeneratedTestCase,
    record: &FragmentPlanRecord,
) -> Result<(), String> {
    validate_comparison_configuration(testcase, record)?;
    let streams = hart_streams(testcase)?;
    validate_fragment_program_manifest(record, &streams).map_err(|error| error.to_string())?;
    // The instruction manifest proves the emitted program, but not how the
    // comparison classifies it: the outer plan carries the certified effect
    // and memory-object tables the comparator reads. Recheck them against the
    // record so an ordinary architectural write cannot be relabeled
    // record-only, or a memory object re-declared, while the code still
    // matches its own manifest.
    let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
        return Err("fragment testcase has no multi-hart plan".to_string());
    };
    if plan.comparison_effects != record.comparison_effects {
        return Err(
            "finalized comparison effects differ from the certified fragment record".to_string(),
        );
    }
    if plan.memory_objects != record.objects {
        return Err(
            "finalized memory objects differ from the certified fragment record".to_string(),
        );
    }
    Ok(())
}

/// The instruction certificate must stay bound to the configuration that
/// classifies provider observations. Changing that configuration after
/// generation must not erase a certified ordinary write or enable an optional
/// shape without its platform/collector contract.
fn validate_comparison_configuration(
    testcase: &GeneratedTestCase,
    record: &FragmentPlanRecord,
) -> Result<(), String> {
    let request: FragmentProgramRequest = serde_json::from_str(&record.generator_request)
        .map_err(|error| format!("invalid persisted fragment request: {error}"))?;
    if testcase.extensions.isa_base() != testcase.config.isa_base {
        return Err(
            "finalized execution ISA extensions differ from the configured ISA base".into(),
        );
    }
    let enabled_extensions = normalized_extension_names(&testcase.extensions);
    if request.enabled_extensions != enabled_extensions {
        return Err(format!(
            "persisted fragment ISA extensions differ from the finalized execution ISA; request={:?}, testcase={enabled_extensions:?}",
            request.enabled_extensions,
        ));
    }
    let bound = testcase.config.fragment_provider_contract.as_ref();
    if (request.capabilities.fp
        && bound.is_none_or(|bound| {
            bound.common_flen_bits.is_none() || !bound.common_fp_status_dirty_at_target_entry
        }))
        || (request.capabilities.vector
            && bound.is_none_or(|bound| {
                bound.common_vlen_bits.is_none()
                    || bound.common_elen_bits.is_none()
                    || !bound.common_vector_status_dirty_at_target_entry
            }))
        || ((request.capabilities.translation || request.capabilities.code_patch)
            && bound
                .and_then(|bound| bound.system_environment.as_ref())
                .is_none())
    {
        return Err(
            "optional production fragment has no persisted provider-bound complete collector/width/system environment evidence"
                .into(),
        );
    }
    if request.execution_profile
        != crate::fragment_request::execution_profile_for_testcase(&testcase.config)
    {
        return Err("fragment execution profile differs from the finalized configuration".into());
    }
    if record.hart_count != testcase.config.hart_count()
        || testcase.harts.len() != record.hart_count as usize
        || testcase
            .harts
            .iter()
            .enumerate()
            .any(|(index, hart)| hart.hart_id != index as u32)
    {
        return Err("fragment harts differ from the finalized hart layout".into());
    }
    let configured_xlen = match testcase.config.isa_base {
        riscv_fuzz_plugin_api::ISABase::Rv32 => riscv_instruction_types::XLen::X32,
        riscv_fuzz_plugin_api::ISABase::Rv64 => riscv_instruction_types::XLen::X64,
    };
    if record.xlen != configured_xlen || request.xlen != configured_xlen {
        return Err("fragment XLEN differs from the finalized ISA base".into());
    }
    let registers = &testcase.config.random_config.register_operand_config;
    let ordinary = &registers.integer_register_number_ranges;
    let temporary = &registers.record_only_integer_register_number_ranges;
    let (expected_roles, _, configured_record_only) =
        crate::fragment_request::register_roles_for_testcase(&testcase.config)
            .map_err(|error| format!("invalid finalized fragment register roles: {error}"))?;
    if request.registers != expected_roles
        || !temporary.contains(request.registers.address)
        || request.temp_registers.contains(request.registers.address)
        || record.temp_registers.contains(&request.registers.address)
        || record.address_registers.as_slice() != [request.registers.address]
        || request.record_only_registers.iter().collect::<Vec<_>>() != configured_record_only
    {
        return Err(
            "fragment address/data roles differ from the configured ordinary/record-only split"
                .into(),
        );
    }
    if record
        .temp_registers
        .iter()
        .any(|register| !temporary.contains(*register))
        || request.temp_registers.iter().collect::<Vec<_>>() != record.temp_registers
        || request
            .record_only_registers
            .iter()
            .any(|register| !temporary.contains(register))
    {
        return Err(
            "fragment TEMP identities differ from the comparison register configuration".into(),
        );
    }
    for instance in &record.fragments {
        if instance.address_registers.len() != record.hart_count as usize
            || instance
                .address_registers
                .iter()
                .any(|addresses| addresses.as_slice() != [request.registers.address])
        {
            return Err(format!(
                "fragment {} address roles differ from the configured sealed role",
                instance.instance_id
            ));
        }
        for (hart, writable) in instance.writable_registers.iter().enumerate() {
            if writable.iter().any(|register| {
                !ordinary.contains(*register) || temporary.contains(*register) || *register < 5
            }) {
                return Err(format!(
                    "fragment {} hart {hart} ordinary writable registers escape the finalized comparison pool",
                    instance.instance_id
                ));
            }
        }
    }
    Ok(())
}
