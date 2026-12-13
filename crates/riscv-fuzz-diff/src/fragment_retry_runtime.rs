//! Runtime validation of the sealed LR/SC constrained-retry contract.
//!
//! A `lr-sc-retry` fragment body contains a bounded Zalrsc loop whose three
//! instructions may retire more than once:
//!
//! ```text
//! retry:  lr.w  TEMP-old,        (base)
//!         sc.w  TEMP-status, new, (base)
//!         bnez  TEMP-status, retry
//! ```
//!
//! The generic sealed-execution gate requires every emitted site to retire once
//! per machine PC.  That is false here by construction, so the gate exempts the
//! three declared sites and calls this module, which reconstructs the loop from
//! the providers' observed rows alone.
//!
//! Like the polling hook, `TraceInstId::local_index` is a *source* ordinal and
//! the harness INIT phase occupies the prefix of that space, so a retry unit's
//! absolute sites are `init traceable count + start ordinal + record ordinal`.
//! The three retry instructions are real 32-bit instructions compiled with
//! `norelax`/`norvc`, so each is exactly one machine PC; a source ordinal that
//! expands to more than one PC cannot be the declared instruction.
//!
//! The check is fail-closed.  A missing row, a status the collector did not
//! expose, a failed attempt that wrote memory, a success that wrote nothing, a
//! second success, an exit before the loop succeeded, an attempt after it
//! succeeded, or any other source site retiring inside the three-instruction
//! window all reject the pass.  The reserved old value and the common
//! successful byte effect are compared across providers through the same
//! logical projection the ordinary comparator uses, so a success write is never
//! dropped from the verdict.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use riscv_fuzz_plugin_api::{
    AsmInstructionContextOutput, AsmInstructionExecution, ExecutionOutput, HartExecutionOutput,
    RegisterValue, canonicalize_register_name,
};
use riscv_fuzz_testcase_engine::memory_observation::build_execution_comparison_environment;
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction;
use riscv_instruction::{RegisterBank, RiscvInstruction, RuntimeOperandAccess};
use riscv_instruction_types::{
    FragmentPlanRecord, FragmentRetryRecord, InstructionSequence, InstructionSequenceHints,
    LrScSequenceOperation, PseudoInstruction, RuntimeMemoryAccess, RuntimeOperandUsage,
};

use super::normalize::{WriteEffect, logical_instruction_effects_for_diff_with_view};
use super::types::DiffAnalysisError;
use super::view::{
    DiffExecutionView, build_diff_execution_view_with_weak_fallback_and_comparison_environment,
};

/// Stable prefix carried by every retry protocol fault, so reports can classify
/// it without matching a free-form sentence.
pub(crate) const FRAGMENT_RETRY_PROTOCOL_FAULT: &str = "FRAGMENT_RETRY_PROTOCOL_FAULT";

fn fault(details: impl Into<String>) -> DiffAnalysisError {
    DiffAnalysisError::ComparisonEvidence {
        details: format!("{FRAGMENT_RETRY_PROTOCOL_FAULT}: {}", details.into()),
    }
}

/// Absolute per-hart sites the sealed stream devotes to one retry unit.
#[derive(Debug, Clone)]
struct RetryUnit {
    instance_id: u64,
    record: FragmentRetryRecord,
    lr_site: usize,
    sc_site: usize,
    branch_site: usize,
    exit_site: usize,
}

#[derive(Debug, Clone, Default)]
struct HartRetrySpec {
    init_count: usize,
    total_sites: usize,
    units: Vec<RetryUnit>,
}

/// The retry sites the generic exactly-once gate must exempt.
///
/// The LR, SC and branch of every declared unit may retire repeatedly; the exit
/// ordinal and every other emitted site stay under the ordinary rule.  A
/// testcase without retries yields an empty map.
pub(crate) fn allowed_retry_sites(
    testcase: &GeneratedTestCase,
) -> Result<BTreeMap<u32, BTreeSet<usize>>, DiffAnalysisError> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    else {
        return Ok(BTreeMap::new());
    };
    if !record
        .fragments
        .iter()
        .any(|instance| !instance.retries.is_empty())
    {
        return Ok(BTreeMap::new());
    }
    let specs = retry_specs(testcase, record)?;
    Ok(specs
        .into_iter()
        .map(|(hart, spec)| {
            let sites = spec
                .units
                .iter()
                .flat_map(|unit| [unit.lr_site, unit.sc_site, unit.branch_site])
                .collect();
            (hart, sites)
        })
        .collect())
}

/// Validate every provider's observed execution against the sealed LR/SC retry
/// contract.  Returns `Ok(())` when the testcase declares no retry units, so a
/// caller can invoke the hook unconditionally.
pub(crate) fn validate_fragment_retries(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    raw_outputs: &HashMap<String, ExecutionOutput>,
) -> Result<(), DiffAnalysisError> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    else {
        return Ok(());
    };
    if !record
        .fragments
        .iter()
        .any(|instance| !instance.retries.is_empty())
    {
        return Ok(());
    }

    let specs = retry_specs(testcase, record)?;
    if specs.values().all(|spec| spec.units.is_empty()) {
        return Ok(());
    }

    let mut observations: BTreeMap<String, BTreeMap<u32, Vec<UnitObservation>>> = BTreeMap::new();
    let mut views: BTreeMap<String, DiffExecutionView> = BTreeMap::new();

    for impl_ref in impl_order {
        let output =
            raw_outputs
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?;
        let mem_range = testcase.mem_range.get(impl_ref).copied().ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        })?;
        let comparison_environment =
            build_execution_comparison_environment(testcase, impl_ref, output).map_err(|err| {
                fault(format!(
                    "{impl_ref}: the retry target has no address evidence: {err}"
                ))
            })?;
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        let view = build_diff_execution_view_with_weak_fallback_and_comparison_environment(
            output.clone(),
            mem_range,
            &comparison_environment,
            &per_hart_typed,
        )
        .map_err(|err| {
            fault(format!(
                "{impl_ref}: cannot build the execution view for the retry contract: {err}"
            ))
        })?;

        let mut per_hart = BTreeMap::new();
        for (&hart, spec) in &specs {
            if spec.units.is_empty() {
                continue;
            }
            let rows = source_rows(hart, spec, output.per_hart.get(&hart))?;
            let mut units = Vec::with_capacity(spec.units.len());
            for unit in &spec.units {
                units.push(validate_unit(impl_ref, hart, unit, &rows, &view)?);
            }
            per_hart.insert(hart, units);
        }
        observations.insert(impl_ref.clone(), per_hart);
        views.insert(impl_ref.clone(), view);
    }

    compare_across_providers(testcase, impl_order, &specs, &observations, &views)
}

/// Static, per-hart expectations derived from the persisted fragment plan.
fn retry_specs(
    testcase: &GeneratedTestCase,
    record: &FragmentPlanRecord,
) -> Result<BTreeMap<u32, HartRetrySpec>, DiffAnalysisError> {
    let common_success_bound = testcase
        .config
        .fragment_execution_profile
        .lrsc_success_attempt_bound()
        .ok_or_else(|| {
            fault("the common testcase execution profile has no explicit successful-attempt bound")
        })?;
    let mut specs = BTreeMap::new();
    for hart in 0..record.hart_count {
        let program = testcase
            .harts
            .iter()
            .find(|program| program.hart_id == hart)
            .ok_or_else(|| {
                fault(format!(
                    "testcase has no hart program for declared hart {hart}"
                ))
            })?;
        let init_count = phase_traceable_count(&program.init);
        let total_sites = init_count + phase_traceable_count(&program.test);
        let mut units = Vec::new();
        for instance in &record.fragments {
            let start = *instance.start_ordinals.get(hart as usize).ok_or_else(|| {
                fault(format!(
                    "fragment {} has no start ordinal for hart {hart}",
                    instance.instance_id
                ))
            })?;
            for retry in instance
                .retries
                .iter()
                .filter(|retry| retry.hart_id == hart)
            {
                let success_bound = retry
                    .guaranteed_success_attempt_bound
                    .filter(|bound| (1..=256).contains(bound))
                    .ok_or_else(|| {
                        fault(format!(
                            "fragment {} hart {hart} retry has no explicit common-provider successful-attempt bound",
                            instance.instance_id
                        ))
                    })?;
                if retry.sc_ordinal != retry.lr_ordinal + 1
                    || retry.branch_ordinal != retry.lr_ordinal + 2
                    || retry.exit_ordinal != retry.lr_ordinal + 3
                {
                    return Err(fault(format!(
                        "fragment {} hart {hart} declares a retry whose LR/SC/branch/exit ordinals {} {} {} {} are not the adjacent constrained window",
                        instance.instance_id,
                        retry.lr_ordinal,
                        retry.sc_ordinal,
                        retry.branch_ordinal,
                        retry.exit_ordinal
                    )));
                }
                if retry.guaranteed_success_attempt_bound != Some(success_bound) {
                    return Err(fault(format!(
                        "fragment {} hart {hart} retry has an inconsistent successful-attempt bound",
                        instance.instance_id
                    )));
                }
                if success_bound != common_success_bound {
                    return Err(fault(format!(
                        "fragment {} hart {hart} retry bound {success_bound} differs from the common execution-profile bound {common_success_bound}",
                        instance.instance_id
                    )));
                }
                let lr_site = init_count + start + retry.lr_ordinal;
                let sc_site = init_count + start + retry.sc_ordinal;
                let branch_site = init_count + start + retry.branch_ordinal;
                let exit_site = init_count + start + retry.exit_ordinal;
                if exit_site >= total_sites {
                    return Err(fault(format!(
                        "fragment {} retry at hart {hart} falls outside the emitted stream",
                        instance.instance_id
                    )));
                }
                units.push(RetryUnit {
                    instance_id: instance.instance_id,
                    record: retry.clone(),
                    lr_site,
                    sc_site,
                    branch_site,
                    exit_site,
                });
            }
        }
        specs.insert(
            hart,
            HartRetrySpec {
                init_count,
                total_sites,
                units,
            },
        );
    }
    Ok(specs)
}

fn phase_traceable_count(sequences: &[InstructionSequence<RiscvInstruction>]) -> usize {
    sequences
        .iter()
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .filter(|instruction| is_traceable_input_instruction(&instruction.to_string()))
        .count()
}

/// One observed source-mapped retirement, kept with its position in the
/// provider's raw hart trace so the constrained window can be checked in
/// execution order.
struct SourceRow<'a> {
    raw_order: usize,
    local_index: usize,
    row: &'a AsmInstructionExecution,
}

/// Every source-mapped test-phase row for one hart, in raw execution order.
///
/// A retirement outside the declared stream means the plan and the finalized
/// program disagree about the ordinal space, so every site derived from it
/// would be misattributed; that is a protocol fault, not a skipped row.
fn source_rows<'a>(
    hart: u32,
    spec: &HartRetrySpec,
    hart_output: Option<&'a HartExecutionOutput>,
) -> Result<Vec<SourceRow<'a>>, DiffAnalysisError> {
    let mut rows = Vec::new();
    let Some(hart_output) = hart_output else {
        return Err(fault(format!(
            "no execution output for hart {hart}; the retry contract cannot be observed"
        )));
    };
    for (raw_order, row) in hart_output.instructions.iter().enumerate() {
        let Some(trace_inst_id) = row.trace_inst_id else {
            // Framework rows carry no testcase source identity.
            continue;
        };
        if trace_inst_id.hart_id != hart {
            continue;
        }
        let local_index = trace_inst_id.local_index;
        if local_index < spec.init_count {
            // Harness INIT is validated by the initialization contract.
            continue;
        }
        if local_index >= spec.total_sites {
            return Err(fault(format!(
                "hart {hart}: retirement outside the sealed stream at local site {local_index}"
            )));
        }
        rows.push(SourceRow {
            raw_order,
            local_index,
            row,
        });
    }
    rows.sort_by_key(|row| row.raw_order);
    Ok(rows)
}

/// What one provider observed for one retry unit, after the per-attempt checks
/// passed.
struct UnitObservation {
    /// The reserved old value, from the last (successful) LR.
    old_value: u128,
    /// Canonical address of the successful SC's write.
    success_address: u64,
    /// The ordinary result register the exit step left the old value in.
    exit_value: u128,
}

fn validate_unit(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    rows: &[SourceRow<'_>],
    view: &DiffExecutionView,
) -> Result<UnitObservation, DiffAnalysisError> {
    let width = usize::from(unit.record.width_bytes);
    if width != 4 {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} declares width {width}; the constrained retry profile admits only W",
            unit.instance_id
        )));
    }
    let in_unit = |site: usize| {
        site == unit.lr_site
            || site == unit.sc_site
            || site == unit.branch_site
            || site == unit.exit_site
    };
    let window_start = rows
        .iter()
        .position(|row| row.local_index == unit.lr_site)
        .ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} never retired its LR",
                unit.instance_id
            ))
        })?;
    if rows[..window_start]
        .iter()
        .any(|row| in_unit(row.local_index))
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} has a row before its first LR",
            unit.instance_id
        )));
    }
    let window_end = rows[window_start..]
        .iter()
        .position(|row| row.local_index == unit.exit_site)
        .map(|offset| window_start + offset)
        .ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} never retired its exit step (the loop did not complete)",
                unit.instance_id
            ))
        })?;
    let window = &rows[window_start..=window_end];
    if (window.len() - 1) % 3 != 0 {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} produced {} rows; the constrained loop must alternate LR/SC/branch and end on one exit",
            unit.instance_id,
            window.len()
        )));
    }
    let attempts = (window.len() - 1) / 3;
    if attempts == 0 {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exited without a single attempt",
            unit.instance_id
        )));
    }
    if unit
        .record
        .guaranteed_success_attempt_bound
        .is_none_or(|bound| attempts > usize::from(bound))
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} observed {attempts} attempts, beyond its explicit successful-attempt bound {:?}",
            unit.instance_id,
            unit.record.guaranteed_success_attempt_bound
        )));
    }
    // No unit row may sit outside the window: a second exit, or any attempt
    // after the exit, would be a second success or a retired try after success.
    let observed_unit_rows = rows.iter().filter(|row| in_unit(row.local_index)).count();
    if observed_unit_rows != window.len() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} retired {observed_unit_rows} own rows but its window spans {}; an extra attempt or exit exists outside the constrained loop",
            unit.instance_id,
            window.len()
        )));
    }

    let mut old_value: Option<u128> = None;
    let mut success_address: Option<u64> = None;
    let mut unit_pcs = BTreeMap::new();
    let mut prepared_payload = None;
    for attempt in 0..attempts {
        let lr = &window[3 * attempt];
        let sc = &window[3 * attempt + 1];
        let branch = &window[3 * attempt + 2];
        if lr.local_index != unit.lr_site
            || sc.local_index != unit.sc_site
            || branch.local_index != unit.branch_site
        {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} does not alternate the declared LR/SC/branch sites at attempt {attempt}",
                unit.instance_id
            )));
        }
        if lr.row.pc.checked_add(4) != Some(sc.row.pc)
            || sc.row.pc.checked_add(4) != Some(branch.row.pc)
        {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} attempt {attempt} is not one contiguous three-instruction machine window",
                unit.instance_id
            )));
        }

        check_lr(impl_ref, hart, unit, attempt, lr)?;
        for row in [lr, sc, branch] {
            if let Some(previous_pc) = unit_pcs.insert(row.local_index, row.row.pc)
                && previous_pc != row.row.pc
            {
                return Err(fault(format!(
                    "{impl_ref} hart {hart}: retry unit {} site {} maps to multiple machine PCs",
                    unit.instance_id, row.local_index
                )));
            }
        }
        if unit_pcs.values().copied().collect::<BTreeSet<_>>().len() != unit_pcs.len() {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} maps different constrained steps to the same machine PC",
                unit.instance_id
            )));
        }
        let lr_context = context_row(view, hart, unit.lr_site, attempt, lr.row)?;
        let sc_context = context_row(view, hart, unit.sc_site, attempt, sc.row)?;
        let lr_address = access_address(lr_context, view, width).ok_or_else(|| {
            fault(format!("{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR has no complete base-address evidence", unit.instance_id))
        })?;
        let sc_address = access_address(sc_context, view, width).ok_or_else(|| {
            fault(format!("{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC has no complete base-address evidence", unit.instance_id))
        })?;
        check_target_region(impl_ref, hart, unit, view, lr_address, width)?;
        check_target_region(impl_ref, hart, unit, view, sc_address, width)?;
        let reserved = register_write_value(&lr.row.register_writes, unit.record.old_register)
            .ok_or_else(|| {
                fault(format!(
                    "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR did not expose its reserved value",
                    unit.instance_id
                ))
            })?;
        if let Some(previous) = old_value
            && previous != reserved
        {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} reserved 0x{previous:x} then 0x{reserved:x}; the target word changed before the successful store conditional",
                unit.instance_id
            )));
        }
        old_value = Some(reserved);

        let status = check_sc(impl_ref, hart, unit, attempt, sc)?;
        check_branch(impl_ref, hart, unit, attempt, branch, &unit.record)?;
        let branch_context = context_row(view, hart, unit.branch_site, attempt, branch.row)?;
        if source_register_value(branch_context, unit.record.status_register) != Some(status) {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} attempt {attempt} branch did not consume the preceding SC status",
                unit.instance_id
            )));
        }
        let payload = source_register_value(sc_context, unit.record.new_value_register)
            .ok_or_else(|| fault(format!(
                "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC has no prepared-value source evidence",
                unit.instance_id
            )))?;
        if let Some(previous_payload) = prepared_payload
            && previous_payload != payload
        {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} changed its prepared value across attempts",
                unit.instance_id
            )));
        }
        prepared_payload = Some(payload);

        if status == 0 {
            if attempt + 1 != attempts {
                return Err(fault(format!(
                    "{impl_ref} hart {hart}: retry unit {} succeeded on attempt {attempt} but retired {} attempts; a try after success is illegal",
                    unit.instance_id, attempts
                )));
            }
            let written_address = single_write_address(sc.row).and_then(|address| canonical_address(view, address)).ok_or_else(|| {
                fault(format!(
                    "{impl_ref} hart {hart}: retry unit {} successful SC exposed no memory write",
                    unit.instance_id
                ))
            })?;
            if written_address != sc_address
                || sc.row.memory_writes.iter().any(|write| {
                    canonical_address(view, write.addr)
                        .and_then(|address| address.checked_sub(sc_address))
                        .is_none_or(|offset| {
                            offset >= width as u64
                                || write.value != ((payload >> (offset * 8)) & 0xff) as u8
                        })
                })
            {
                return Err(fault(format!(
                    "{impl_ref} hart {hart}: retry unit {} successful SC bytes differ from its observed address or prepared source value",
                    unit.instance_id
                )));
            }
            success_address = Some(written_address);
        }
    }

    let exit = &window[window.len() - 1];
    if exit.local_index != unit.exit_site {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} does not end on its declared exit step",
            unit.instance_id
        )));
    }
    check_exit(impl_ref, hart, unit, exit)?;
    if window[window.len() - 2].row.pc.checked_add(4) != Some(exit.row.pc) {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} did not fall through its successful branch to the declared exit",
            unit.instance_id
        )));
    }
    let exit_written = written_registers(&exit.row.register_writes).ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step wrote a register outside the integer bank",
            unit.instance_id
        ))
    })?;
    let exit_register = exit_written.iter().next().copied();
    let exit_value = exit_register
        .and_then(|register| register_write_value(&exit.row.register_writes, register));

    let old_value = old_value.ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} produced no observation",
            unit.instance_id
        ))
    })?;
    let exit_value = exit_value.ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step exposed no value",
            unit.instance_id
        ))
    })?;
    if exit_value != old_value {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} reserved 0x{old_value:x} but its exit step carried 0x{exit_value:x}",
            unit.instance_id
        )));
    }
    let success_address = success_address.ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} never reported a successful store conditional",
            unit.instance_id
        ))
    })?;
    check_target_region(impl_ref, hart, unit, view, success_address, width)?;

    Ok(UnitObservation {
        old_value,
        success_address,
        exit_value,
    })
}

fn check_lr(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    attempt: usize,
    lr: &SourceRow<'_>,
) -> Result<(), DiffAnalysisError> {
    let width = usize::from(unit.record.width_bytes);
    if !destination_matches(&lr.row.instruction, unit.record.old_register) {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR destination differs from its declared old register",
            unit.instance_id
        )));
    }
    if !matches!(
        lr_sc_class(&lr.row.instruction),
        Some(RetryClass::LoadReserved { width: class_width }) if class_width == width
    ) {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR is not the declared {width}-byte load-reserved",
            unit.instance_id
        )));
    }
    if !lr.row.exceptions.is_empty() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR trapped",
            unit.instance_id
        )));
    }
    if !lr.row.memory_writes.is_empty() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} load-reserved wrote memory",
            unit.instance_id
        )));
    }
    let written = written_registers(&lr.row.register_writes).ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR wrote a register outside the integer bank",
            unit.instance_id
        ))
    })?;
    if written != BTreeSet::from([unit.record.old_register]) || lr.row.register_writes.len() != 1 {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} LR wrote {written:?} instead of only its declared old register",
            unit.instance_id
        )));
    }
    Ok(())
}

/// Check one store-conditional attempt and return its observed status.
fn check_sc(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    attempt: usize,
    sc: &SourceRow<'_>,
) -> Result<u128, DiffAnalysisError> {
    let width = usize::from(unit.record.width_bytes);
    if !destination_matches(&sc.row.instruction, unit.record.status_register)
        || !sc
            .row
            .instruction
            .register_operands()
            .iter()
            .any(|operand| {
                operand.usage == RuntimeOperandUsage::Source
                    && operand.register.bank == RegisterBank::Integer
                    && operand.register.physical_number == unit.record.new_value_register
            })
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC operands differ from the declared status/prepared-value registers",
            unit.instance_id
        )));
    }
    if !matches!(
        lr_sc_class(&sc.row.instruction),
        Some(RetryClass::StoreConditional { width: class_width }) if class_width == width
    ) {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC is not the declared {width}-byte store-conditional",
            unit.instance_id
        )));
    }
    if !sc.row.exceptions.is_empty() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC trapped",
            unit.instance_id
        )));
    }
    let written = written_registers(&sc.row.register_writes).ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC wrote a register outside the integer bank",
            unit.instance_id
        ))
    })?;
    if written != BTreeSet::from([unit.record.status_register]) || sc.row.register_writes.len() != 1
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC wrote {written:?} instead of only its declared status register",
            unit.instance_id
        )));
    }
    let status = register_write_value(&sc.row.register_writes, unit.record.status_register)
        .ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} attempt {attempt} SC did not expose its status",
                unit.instance_id
            ))
        })?;
    if status == 0 {
        if sc.row.memory_writes.is_empty() {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} attempt {attempt} reported success with no memory write",
                unit.instance_id
            )));
        }
        check_write_bytes(impl_ref, hart, unit, attempt, sc, width)?;
    } else if !sc.row.memory_writes.is_empty() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} reported failure status 0x{status:x} but wrote memory",
            unit.instance_id
        )));
    }
    Ok(status)
}

fn check_write_bytes(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    attempt: usize,
    sc: &SourceRow<'_>,
    width: usize,
) -> Result<(), DiffAnalysisError> {
    let observed = sc
        .row
        .memory_writes
        .iter()
        .map(|write| write.addr)
        .collect::<BTreeSet<_>>();
    if observed.len() != width
        || sc.row.memory_writes.len() != width
        || single_write_address(sc.row).is_none()
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} successful SC did not write one contiguous {width}-byte word",
            unit.instance_id
        )));
    }
    Ok(())
}

/// The canonical base address of a single contiguous write, or `None` when the
/// observed bytes are not one contiguous naturally addressed range.
fn single_write_address(row: &AsmInstructionExecution) -> Option<u64> {
    if row.memory_writes.is_empty() {
        return None;
    }
    let mut addresses = row
        .memory_writes
        .iter()
        .map(|write| write.addr)
        .collect::<Vec<_>>();
    addresses.sort_unstable();
    addresses.dedup();
    let base = *addresses.first()?;
    if addresses
        .iter()
        .enumerate()
        .any(|(offset, address)| base.checked_add(offset as u64) != Some(*address))
    {
        return None;
    }
    Some(base)
}

fn check_branch(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    attempt: usize,
    branch: &SourceRow<'_>,
    record: &FragmentRetryRecord,
) -> Result<(), DiffAnalysisError> {
    let matches_declared = match &branch.row.instruction {
        RiscvInstruction::Pseudo(PseudoInstruction::BranchNotZero { rs, label }) => {
            rs.physical_index() == record.status_register && !label.is_empty()
        }
        _ => false,
    };
    if !matches_declared {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} is not the declared branch on the status register",
            unit.instance_id
        )));
    }
    if !branch.row.exceptions.is_empty()
        || !branch.row.memory_writes.is_empty()
        || !branch.row.register_writes.is_empty()
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} attempt {attempt} branch produced a side effect",
            unit.instance_id
        )));
    }
    Ok(())
}

fn check_exit(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    exit: &SourceRow<'_>,
) -> Result<(), DiffAnalysisError> {
    let declared_destination = match &exit.row.instruction {
        RiscvInstruction::Pseudo(PseudoInstruction::Move { rd, rs })
            if rs.physical_index() == unit.record.old_register =>
        {
            Some(rd.physical_index())
        }
        _ => None,
    };
    if !exit.row.exceptions.is_empty() || !exit.row.memory_writes.is_empty() {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step produced a memory or trap effect",
            unit.instance_id
        )));
    }
    let written = written_registers(&exit.row.register_writes).ok_or_else(|| {
        fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step wrote a register outside the integer bank",
            unit.instance_id
        ))
    })?;
    if written.len() != 1
        || exit.row.register_writes.len() != 1
        || declared_destination.is_none_or(|destination| !written.contains(&destination))
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step wrote {written:?}; the declared exit publishes the reserved value to one ordinary register",
            unit.instance_id
        )));
    }
    if written.contains(&unit.record.old_register) || written.contains(&unit.record.status_register)
    {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} exit step wrote a TEMP register instead of the ordinary result",
            unit.instance_id
        )));
    }
    Ok(())
}

/// The successful write's canonical bytes must be exactly the declared target
/// word of the fragment data object.
///
/// The fragment data object is a named observation region with a
/// provider-independent canonical address, so the declared `byte_offset`
/// resolves to one canonical address on every provider.  Comparing the observed
/// base against it rejects a store that completed at a different word; a target
/// that does not resolve to the object is a missing-evidence fault, not a pass.
fn check_target_region(
    impl_ref: &str,
    hart: u32,
    unit: &RetryUnit,
    view: &DiffExecutionView,
    address: u64,
    width: usize,
) -> Result<(), DiffAnalysisError> {
    let region = view
        .memory_observation_regions
        .region_containing_canonical_address(address)
        .filter(|region| region.name() == riscv_instruction::fragments::DATA_SYMBOL)
        .ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} wrote canonical address 0x{address:x} outside the fragment data object",
                unit.instance_id
            ))
        })?;
    let (canonical_start, canonical_end) = region.canonical_range();
    let expected = canonical_start
        .checked_add(unit.record.byte_offset)
        .filter(|expected| *expected <= canonical_end)
        .ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} declares byte offset {} outside the fragment data object",
                unit.instance_id, unit.record.byte_offset
            ))
        })?;
    if address != expected {
        return Err(fault(format!(
            "{impl_ref} hart {hart}: retry unit {} wrote 0x{address:x} instead of its declared target 0x{expected:x}",
            unit.instance_id
        )));
    }
    for offset in 0..width as u64 {
        let byte = expected.checked_add(offset).ok_or_else(|| {
            fault(format!(
                "{impl_ref} hart {hart}: retry unit {} target address overflowed",
                unit.instance_id
            ))
        })?;
        if byte > canonical_end {
            return Err(fault(format!(
                "{impl_ref} hart {hart}: retry unit {} target word extends past the fragment data object",
                unit.instance_id
            )));
        }
    }
    Ok(())
}

/// Compare the per-unit observations every provider must agree on: the reserved
/// old value (a record-only destination the ordinary comparator filters out),
/// the exact target word, and the common successful byte effect through the
/// logical projection.
fn compare_across_providers(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    specs: &BTreeMap<u32, HartRetrySpec>,
    observations: &BTreeMap<String, BTreeMap<u32, Vec<UnitObservation>>>,
    views: &BTreeMap<String, DiffExecutionView>,
) -> Result<(), DiffAnalysisError> {
    for (&hart, spec) in specs {
        for (index, unit) in spec.units.iter().enumerate() {
            let mut baseline: Option<(&String, &UnitObservation)> = None;
            let mut baseline_effect: Option<(&String, WriteEffect)> = None;
            for impl_ref in impl_order {
                let view =
                    views
                        .get(impl_ref)
                        .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                            core_id: impl_ref.clone(),
                        })?;
                let Some(observed) = observations
                    .get(impl_ref)
                    .and_then(|per_hart| per_hart.get(&hart))
                    .and_then(|units| units.get(index))
                else {
                    return Err(fault(format!(
                        "{impl_ref} hart {hart}: retry unit {} has no observation",
                        unit.instance_id
                    )));
                };
                let effect = success_effect(testcase, view, hart, unit)?;
                if effect.1.is_empty() {
                    return Err(fault(format!(
                        "{impl_ref} hart {hart}: retry unit {} successful store conditional has no comparable byte effect",
                        unit.instance_id
                    )));
                }
                match baseline {
                    Some((baseline_impl, baseline_observation)) => {
                        if baseline_observation.old_value != observed.old_value {
                            return Err(fault(format!(
                                "hart {hart} retry unit {}: {baseline_impl} reserved 0x{:x} but {impl_ref} reserved 0x{:x}",
                                unit.instance_id,
                                baseline_observation.old_value,
                                observed.old_value
                            )));
                        }
                        if baseline_observation.exit_value != observed.exit_value {
                            return Err(fault(format!(
                                "hart {hart} retry unit {}: {baseline_impl} published 0x{:x} but {impl_ref} published 0x{:x}",
                                unit.instance_id,
                                baseline_observation.exit_value,
                                observed.exit_value
                            )));
                        }
                        if baseline_observation.success_address != observed.success_address {
                            return Err(fault(format!(
                                "hart {hart} retry unit {}: {baseline_impl} wrote the target word at 0x{:x} but {impl_ref} wrote 0x{:x}",
                                unit.instance_id,
                                baseline_observation.success_address,
                                observed.success_address
                            )));
                        }
                    }
                    None => baseline = Some((impl_ref, observed)),
                }
                match &baseline_effect {
                    Some((baseline_impl, baseline_effect)) if baseline_effect != &effect => {
                        return Err(fault(format!(
                            "hart {hart} retry unit {}: {baseline_impl} observed success effect {baseline_effect:?} but {impl_ref} observed {effect:?}",
                            unit.instance_id
                        )));
                    }
                    Some(_) => {}
                    None => baseline_effect = Some((impl_ref, effect)),
                }
            }
        }
    }
    Ok(())
}

/// The comparable logical effect of the successful store conditional.
///
/// The logical projection merges every attempt of one source instruction, so it
/// keeps the one success write and filters the record-only status destination.
/// This is the same projection the ordinary comparator uses, so the success
/// write is compared rather than dropped.
fn success_effect(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    hart: u32,
    unit: &RetryUnit,
) -> Result<WriteEffect, DiffAnalysisError> {
    let instruction = view
        .logical_instruction_by_hart_local(hart, unit.sc_site)
        .ok_or_else(|| {
            fault(format!(
                "hart {hart} retry unit {}: the successful store conditional has no logical observation",
                unit.instance_id
            ))
        })?;
    logical_instruction_effects_for_diff_with_view(testcase, view, instruction)
}

fn destination_matches(instruction: &RiscvInstruction, register: u8) -> bool {
    instruction.register_operands().iter().any(|operand| {
        operand.usage == RuntimeOperandUsage::Destination
            && operand.register.bank == RegisterBank::Integer
            && operand.register.physical_number == register
    })
}

/// Resolve one dynamic attempt's input snapshot rather than the logical row,
/// whose merged pre-state cannot establish each failed attempt's operands.
fn context_row<'a>(
    view: &'a DiffExecutionView,
    hart: u32,
    site: usize,
    occurrence: usize,
    raw: &AsmInstructionExecution,
) -> Result<&'a AsmInstructionContextOutput, DiffAnalysisError> {
    view.per_hart.get(&hart).and_then(|output| output.instructions.iter()
        .filter(|row| row.trace_inst_id.is_some_and(|id| id.hart_id == hart && id.local_index == site))
        .nth(occurrence))
        .filter(|row| row.pc == raw.pc && row.instruction == raw.instruction)
        .ok_or_else(|| fault(format!(
            "hart {hart}: retry site {site} occurrence {occurrence} has no matching raw input context"
        )))
}

fn source_register_value(row: &AsmInstructionContextOutput, register: u8) -> Option<u128> {
    if register == 0 {
        return Some(0);
    }
    let expected = format!("x{register}");
    row.context
        .registers_before
        .iter()
        .find_map(|(name, value)| {
            (canonicalize_register_name(name).as_deref() == Some(expected.as_str()))
                .then_some(*value)
        })
}

fn canonical_address(view: &DiffExecutionView, address: u64) -> Option<u64> {
    view.memory_observation_regions
        .canonicalize_address(address)
        .or_else(|| {
            view.memory_observation_regions
                .region_containing_canonical_address(address)
                .map(|_| address)
        })
}

/// Both LR and SC, including failures with no write evidence, must access the
/// declared complete word through their observed base-register input.
fn access_address(
    row: &AsmInstructionContextOutput,
    view: &DiffExecutionView,
    width: usize,
) -> Option<u64> {
    let operands = row.instruction.memory_operands();
    let [operand] = operands.as_slice() else {
        return None;
    };
    if !matches!(operand.access, RuntimeMemoryAccess::Fixed { bytes } if usize::from(bytes) == width)
        || operand.index_register.is_some()
        || operand.index_register_operand_name.is_some()
    {
        return None;
    }
    let base = operand.base_register.as_ref()?;
    if base.register.bank != RegisterBank::Integer {
        return None;
    }
    let base_value =
        u64::try_from(source_register_value(row, base.register.physical_number)?).ok()?;
    let raw_address = operand.effective_address_from_base_value(base_value)?;
    if raw_address % width as u64 != 0 {
        return None;
    }
    let address = canonical_address(view, raw_address)?;
    let region = view
        .memory_observation_regions
        .region_containing_canonical_address(address)?;
    let (_, end) = region.canonical_range();
    (address.checked_add(width.checked_sub(1)? as u64)? <= end).then_some(address)
}

enum RetryClass {
    LoadReserved { width: usize },
    StoreConditional { width: usize },
}

fn lr_sc_class(instruction: &RiscvInstruction) -> Option<RetryClass> {
    match instruction.sequence_lr_sc_operation()? {
        LrScSequenceOperation::LoadReservedWord => Some(RetryClass::LoadReserved { width: 4 }),
        LrScSequenceOperation::LoadReservedDoubleword => {
            Some(RetryClass::LoadReserved { width: 8 })
        }
        LrScSequenceOperation::StoreConditionalWord => {
            Some(RetryClass::StoreConditional { width: 4 })
        }
        LrScSequenceOperation::StoreConditionalDoubleword => {
            Some(RetryClass::StoreConditional { width: 8 })
        }
    }
}

/// The integer registers a row wrote, or `None` when it names a register
/// outside the integer bank.
fn written_registers(writes: &[RegisterValue]) -> Option<BTreeSet<u8>> {
    let mut registers = BTreeSet::new();
    for write in writes {
        let canonical = canonicalize_register_name(&write.name)?;
        let number = canonical.strip_prefix('x')?.parse::<u8>().ok()?;
        if number != 0 {
            registers.insert(number);
        }
    }
    Some(registers)
}

fn register_write_value(writes: &[RegisterValue], register: u8) -> Option<u128> {
    let name = format!("x{register}");
    writes.iter().find_map(|write| {
        (canonicalize_register_name(&write.name).as_deref() == Some(name.as_str()))
            .then_some(write.value)
    })
}
