//! Failure replay and delta reduction for multi-hart audit artifacts.
//!
//! The reducer is deliberately conservative. It removes paired N-way target
//! slots and materialized schedule NOPs from an already generated failure,
//! rebuilds the ELF, and reruns Spike after every proposal. A retained typed
//! target and its instruction are never rewritten. This minimizes the failing
//! workload without changing hart count, XLEN, or the exact extension set.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use super::{
    Args, MINIMAL_LINKER_SCRIPT, SpikeCommandOutput, artifact_paths, build_elf_with_extensions,
    disassembly_label_address, io_error, run_multihart_spike_with_limit,
    runtime_extensions_from_names, spike_committed_at, spike_log_has_illegal_instruction,
    spike_log_has_successful_tohost_store, write_json,
};

const REDUCER_INSTRUCTION_LIMIT: u64 = 100_000;

#[derive(Debug, Clone, Serialize)]
struct ReducerCandidate {
    ordinal: usize,
    removed_nop_lines: usize,
    removed_paired_target_slots: usize,
    remaining_randomized_target_slots_per_hart: Option<usize>,
    source_path: String,
    executable_path: Option<String>,
    disassembly_path: Option<String>,
    spike_stdout_path: Option<String>,
    spike_stderr_path: Option<String>,
    status: String,
    preserved_original_failure: bool,
    seed_provenance_path: String,
    detail: Option<String>,
}

#[derive(Debug, Serialize)]
struct ReducerManifest {
    schema_version: u32,
    input_failure_dir: String,
    original_status: String,
    minimized_status: String,
    reproducible: bool,
    original_nop_lines: usize,
    minimized_nop_lines: usize,
    original_randomized_target_slots_per_hart: Option<usize>,
    minimized_randomized_target_slots_per_hart: Option<usize>,
    target_labels: Vec<String>,
    marker_labels: Vec<String>,
    exact_requested_extension_set: Vec<String>,
    hart_count: usize,
    isa_base: String,
    candidates: Vec<ReducerCandidate>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Clone)]
struct ReducerContext {
    output_dir: PathBuf,
    original_status: String,
    source_lines: Vec<String>,
    target_labels: Vec<String>,
    marker_labels: Vec<String>,
    failure_target_coordinate: Option<(usize, usize, usize)>,
    failure_marker_hart: Option<usize>,
    tohost_label: String,
    exact_extensions: Vec<String>,
    isa_base: super::ISABase,
    hart_count: usize,
    nway_plan: Option<NWayReductionPlan>,
    seed_provenance: ReducerSeedProvenance,
}

#[derive(Debug, Clone)]
struct NWayReductionPlan {
    targets: Vec<Vec<super::nway::NWayTarget>>,
    original_targets: Vec<Vec<super::nway::NWayTarget>>,
    original_slot_count: usize,
    delays: Vec<usize>,
    target_epoch_count: usize,
    initial_memory_value: u64,
    hart_operand_values: Vec<[u64; 4]>,
    /// Original logical slot identities retained at each current local index.
    original_slot_ids: Vec<Vec<usize>>,
    protected_anchor: super::nway::NWayTarget,
}

#[derive(Debug, Clone, Serialize)]
struct ReducerSeedProvenance {
    schema_version: u32,
    /// Seed recorded by the original scenario. `None` means a legacy artifact
    /// did not persist it; never substitute the reducer command's seed.
    scenario_root_seed: Option<u64>,
    /// CLI seed used for this reduction invocation, retained for replaying the
    /// reducer itself and kept distinct from the failed scenario's identity.
    reducer_invocation_seed: u64,
    scenario_generation_seed: Option<u64>,
    scenario_schedule_seed: Option<u64>,
    target_streams: Vec<ReducerTargetSeed>,
    retained_original_slot_ids_by_hart: Option<Vec<Vec<usize>>>,
}

#[derive(Debug, Clone, Serialize)]
struct ReducerTargetSeed {
    hart_id: usize,
    original_slot_id: usize,
    /// Input to the per-slot variant derivation before its sweep step.
    derivation_input_seed: Option<u64>,
    sweep_index: usize,
    /// Exact seed that was supplied to the target instruction generator.
    /// This is absent for legacy scenario manifests.
    effective_generation_seed: Option<u64>,
}

#[derive(Debug, Clone)]
struct CandidateEvaluation {
    candidate: ReducerCandidate,
    status: String,
    preserved: bool,
}

/// Run the conservative multi-hart failure reducer.
pub(crate) fn run_failure_reducer(args: &Args) -> Result<(), String> {
    let failure_dir = args
        .failure
        .as_ref()
        .ok_or_else(|| "--failure is required for --mode minimize".to_string())?
        .canonicalize()
        .map_err(|error| format!("cannot resolve failure artifact: {error}"))?;
    if !failure_dir.is_dir() {
        return Err(format!(
            "failure artifact is not a directory: {}",
            failure_dir.display()
        ));
    }
    let output_dir = args.output.join("reducer");
    fs::create_dir_all(&output_dir).map_err(io_error)?;
    let context = load_context(&failure_dir, &output_dir, args.seed)?;
    if !is_reducible_status(&context.original_status) {
        return Err(format!(
            "status `{}` is a capability/metadata outcome and is not a termination failure; refusing to minimize it",
            context.original_status
        ));
    }

    let removable = nop_indices(&context.source_lines);
    let original_nop_lines = removable.len();
    let mut candidates = Vec::new();
    let baseline = evaluate_candidate(args, &context, &context.source_lines, 0, 0)?;
    if !baseline.preserved {
        let manifest = ReducerManifest {
            schema_version: 2,
            input_failure_dir: failure_dir.display().to_string(),
            original_status: context.original_status.clone(),
            minimized_status: "NON_REPRODUCIBLE".to_string(),
            reproducible: false,
            original_nop_lines,
            minimized_nop_lines: original_nop_lines,
            original_randomized_target_slots_per_hart: context
                .nway_plan
                .as_ref()
                .map(|plan| plan.original_slot_count),
            minimized_randomized_target_slots_per_hart: context
                .nway_plan
                .as_ref()
                .map(|plan| plan.original_slot_count),
            target_labels: context.target_labels.clone(),
            marker_labels: context.marker_labels.clone(),
            exact_requested_extension_set: context.exact_extensions.clone(),
            hart_count: context.hart_count,
            isa_base: format!("{:?}", context.isa_base),
            candidates: vec![baseline.candidate],
            artifact_paths: artifact_paths(&output_dir),
        };
        write_json(output_dir.join("reducer_manifest.json"), &manifest)?;
        println!(
            "failure reducer complete: original status {} is no longer reproducible (replay={}); output={}",
            context.original_status,
            manifest.candidates[0].status,
            output_dir.display()
        );
        return Ok(());
    }
    candidates.push(baseline.candidate);

    let mut current_context = context.clone();
    let mut current_lines = context.source_lines.clone();
    let mut current_indices = nop_indices(&current_lines);
    let mut next_ordinal = 1usize;

    // For the structured N-way audit artifact, minimize randomized target
    // slots first. A slot index is removed from every hart as one paired unit;
    // slot zero on every hart stays fixed, and the H0 slot-zero anchor is
    // always retained. Each proposal is rendered from the persisted typed
    // targets and re-executed before it can replace the current source.
    if let Some(mut current_plan) = current_context.nway_plan.clone() {
        let mut slot_granularity = 2usize;
        loop {
            let current_slot_count = current_plan.targets[0].len();
            let protected_failure_slot = current_context
                .failure_target_coordinate
                .and_then(|(hart, _, original_slot)| {
                    current_plan.original_slot_ids.get(hart).and_then(|slots| {
                        slots.iter().position(|slot| *slot == original_slot)
                    })
                });
            let removable_slots = (1..current_slot_count)
                .filter(|slot| Some(*slot) != protected_failure_slot)
                .collect::<Vec<_>>();
            if removable_slots.is_empty() {
                break;
            }
            let chunk_count = slot_granularity.min(removable_slots.len()).max(1);
            let chunk_size = removable_slots.len().div_ceil(chunk_count);
            let mut accepted = false;
            let mut chunk_start = 0usize;
            while chunk_start < removable_slots.len() {
                let chunk_end = (chunk_start + chunk_size).min(removable_slots.len());
                let remove_slots = removable_slots[chunk_start..chunk_end]
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>();
                let candidate_plan = match remove_paired_target_slots(
                    &current_plan,
                    &remove_slots,
                    current_context.failure_target_coordinate,
                ) {
                    Ok(plan) => plan,
                    Err(_) => {
                        chunk_start = chunk_end;
                        continue;
                    }
                };
                let candidate_context = match candidate_context_for_nway(
                    &current_context,
                    &candidate_plan,
                ) {
                    Ok(context) => context,
                    Err(_) => {
                        chunk_start = chunk_end;
                        continue;
                    }
                };
                let candidate_lines = render_nway_candidate(context.isa_base, &candidate_plan);
                let evaluation = evaluate_candidate(
                    args,
                    &candidate_context,
                    &candidate_lines,
                    next_ordinal,
                    original_nop_lines.saturating_sub(nop_indices(&candidate_lines).len()),
                )?;
                next_ordinal += 1;
                let preserved = evaluation.preserved;
                candidates.push(evaluation.candidate);
                if preserved {
                    current_plan = candidate_plan;
                    current_context = candidate_context;
                    current_lines = candidate_lines;
                    slot_granularity = slot_granularity.saturating_sub(1).max(2);
                    accepted = true;
                    break;
                }
                chunk_start = chunk_end;
            }
            if accepted {
                continue;
            }
            if slot_granularity >= removable_slots.len() {
                break;
            }
            slot_granularity = (slot_granularity * 2).min(removable_slots.len());
        }
    }

    current_indices = nop_indices(&current_lines);
    let mut granularity = 2usize;
    while !current_indices.is_empty() {
        let chunk_count = granularity.min(current_indices.len()).max(1);
        let chunk_size = (current_indices.len() + chunk_count - 1) / chunk_count;
        let mut accepted = false;
        let mut chunk_start = 0usize;
        while chunk_start < current_indices.len() {
            let chunk_end = (chunk_start + chunk_size).min(current_indices.len());
            let remove = &current_indices[chunk_start..chunk_end];
            let candidate_lines = remove_lines(&current_lines, remove);
            let evaluation = evaluate_candidate(
                args,
                &current_context,
                &candidate_lines,
                next_ordinal,
                original_nop_lines.saturating_sub(nop_indices(&candidate_lines).len()),
            )?;
            next_ordinal += 1;
            let preserved = evaluation.preserved;
            candidates.push(evaluation.candidate);
            if preserved {
                current_lines = candidate_lines;
                current_indices = nop_indices(&current_lines);
                granularity = granularity.saturating_sub(1).max(2);
                accepted = true;
                break;
            }
            chunk_start = chunk_end;
        }
        if accepted {
            continue;
        }
        if granularity >= current_indices.len() {
            break;
        }
        granularity = (granularity * 2).min(current_indices.len());
    }

    let minimized_source = output_dir.join("minimized.s");
    fs::write(&minimized_source, current_lines.join("\n") + "\n").map_err(io_error)?;
    let final_eval = evaluate_candidate(
        args,
        &current_context,
        &current_lines,
        next_ordinal,
        original_nop_lines.saturating_sub(nop_indices(&current_lines).len()),
    )?;
    candidates.push(final_eval.candidate.clone());
    let manifest = ReducerManifest {
        schema_version: 2,
        input_failure_dir: failure_dir.display().to_string(),
        original_status: context.original_status.clone(),
        minimized_status: if final_eval.preserved {
            final_eval.status
        } else {
            "NON_REPRODUCIBLE".to_string()
        },
        reproducible: final_eval.preserved,
        original_nop_lines,
        minimized_nop_lines: nop_indices(&current_lines).len(),
        original_randomized_target_slots_per_hart: context
            .nway_plan
            .as_ref()
            .map(|plan| plan.original_slot_count),
        minimized_randomized_target_slots_per_hart: current_context
            .nway_plan
            .as_ref()
            .map(|plan| plan.targets[0].len()),
        target_labels: context.target_labels.clone(),
        marker_labels: context.marker_labels.clone(),
        exact_requested_extension_set: context.exact_extensions.clone(),
        hart_count: context.hart_count,
        isa_base: format!("{:?}", context.isa_base),
        candidates,
        artifact_paths: artifact_paths(&output_dir),
    };
    write_json(output_dir.join("reducer_manifest.json"), &manifest)?;
    fs::write(
        output_dir.join("replay_command.txt"),
        format!(
            "riscv-catalog-audit --mode minimize --failure {} --output {} --spike {} --timeout-secs {}\n",
            failure_dir.display(),
            args.output.display(),
            args.spike.display(),
            args.timeout_secs
        ),
    )
    .map_err(io_error)?;
    println!(
        "failure reducer complete: original_nops={} minimized_nops={} paired_target_slots_per_hart={} -> {} status={} reproducible={} output={}",
        original_nop_lines,
        nop_indices(&current_lines).len(),
        manifest.original_randomized_target_slots_per_hart.unwrap_or(0),
        manifest.minimized_randomized_target_slots_per_hart.unwrap_or(0),
        manifest.minimized_status,
        manifest.reproducible,
        output_dir.display()
    );
    Ok(())
}

fn load_context(
    failure_dir: &Path,
    output_dir: &Path,
    root_seed: u64,
) -> Result<ReducerContext, String> {
    let scenario_path = failure_dir.join("scenario.json");
    let scenario: Value = serde_json::from_slice(
        &fs::read(&scenario_path)
            .map_err(|error| format!("read {}: {error}", scenario_path.display()))?,
    )
    .map_err(|error| format!("parse {}: {error}", scenario_path.display()))?;
    let source_path = ["scenario.s", "property.s", "nway.s"]
        .iter()
        .map(|name| failure_dir.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!(
                "failure artifact has no generated assembly: {}",
                failure_dir.display()
            )
        })?;
    let source = fs::read_to_string(&source_path).map_err(io_error)?;
    let source_lines = source.lines().map(str::to_string).collect::<Vec<_>>();
    let all_labels = source_lines
        .iter()
        .filter_map(|line| {
            let label = line.trim().split_once(':')?.0;
            (label == label.trim()
                && !label.is_empty()
                && !label.starts_with('.')
                && !label.contains(char::is_whitespace))
            .then(|| label.to_string())
        })
        .collect::<BTreeSet<_>>();
    let target_labels = all_labels
        .iter()
        .filter(|label| label.contains("_target_"))
        .cloned()
        .collect::<Vec<_>>();
    let marker_labels = all_labels
        .iter()
        .filter(|label| label.contains("_h") && label.ends_with("_marker"))
        .cloned()
        .collect::<Vec<_>>();
    let failure_target_coordinate = scenario
        .get("first_unreached_target")
        .and_then(Value::as_str)
        .and_then(parse_nway_target_label);
    let failure_marker_hart = scenario
        .get("markers_reached")
        .and_then(Value::as_array)
        .and_then(|markers| markers.iter().position(|marker| marker.as_bool() == Some(false)));
    let tohost_label = all_labels
        .iter()
        .find(|label| label.ends_with("_tohost") || **label == "tohost")
        .cloned()
        .ok_or_else(|| "failure assembly has no tohost label".to_string())?;
    if target_labels.is_empty() || marker_labels.is_empty() {
        return Err("failure assembly does not expose target and marker labels".to_string());
    }
    let original_status = scenario
        .get("final_status")
        .and_then(Value::as_str)
        .ok_or_else(|| "scenario.json has no string final_status".to_string())?
        .to_string();
    let hart_count = scenario
        .get("hart_count")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or_else(|| {
            target_labels
                .iter()
                .filter_map(|label| hart_from_label(label))
                .max()
                .map_or(1, |hart| hart as usize + 1)
        });
    let isa_base_name = scenario
        .get("isa_base")
        .and_then(Value::as_str)
        .ok_or_else(|| "scenario.json has no isa_base".to_string())?;
    let isa_base = match isa_base_name.to_ascii_uppercase().as_str() {
        "RV32" | "X32" => super::ISABase::RV32,
        "RV64" | "X64" => super::ISABase::RV64,
        other => return Err(format!("unsupported reducer ISA base `{other}`")),
    };
    let exact_extensions = scenario
        .get("exact_requested_extension_set")
        .and_then(Value::as_array)
        .ok_or_else(|| "scenario.json has no exact_requested_extension_set".to_string())?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| "exact extension set contains a non-string value".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let nway_plan = load_nway_reduction_plan(&scenario, hart_count)?;
    let seed_provenance = reducer_seed_provenance(root_seed, &scenario, nway_plan.as_ref());
    fs::write(
        output_dir.join("original.s"),
        source_lines.join("\n") + "\n",
    )
    .map_err(io_error)?;
    let locator = failure_dir.join("failure_locator.json");
    if locator.is_file() {
        fs::copy(&locator, output_dir.join("original_failure_locator.json")).map_err(io_error)?;
    }
    Ok(ReducerContext {
        output_dir: output_dir.to_path_buf(),
        original_status,
        source_lines,
        target_labels,
        marker_labels,
        failure_target_coordinate,
        failure_marker_hart,
        tohost_label,
        exact_extensions,
        isa_base,
        hart_count,
        nway_plan,
        seed_provenance,
    })
}

fn load_nway_reduction_plan(
    scenario: &Value,
    hart_count: usize,
) -> Result<Option<NWayReductionPlan>, String> {
    let Some(targets_value) = scenario.get("targets") else {
        return Ok(None);
    };
    let targets = serde_json::from_value::<Vec<Vec<super::nway::NWayTarget>>>(
        targets_value.clone(),
    )
    .map_err(|error| format!("invalid N-way target manifest: {error}"))?;
    let target_epoch_count = scenario
        .get("target_epoch_count")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| "N-way scenario has no valid target_epoch_count".to_string())?;
    let delay_values = scenario
        .get("delay_nops")
        .and_then(Value::as_array)
        .ok_or_else(|| "N-way scenario has no delay_nops array".to_string())?;
    let delays = delay_values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| "N-way delay_nops contains an invalid count".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial_memory_value = scenario
        .get("initial_memory_value_hex")
        .and_then(Value::as_str)
        .and_then(parse_hex_u64)
        .ok_or_else(|| "N-way scenario has no valid initial_memory_value_hex".to_string())?;
    let operand_values = scenario
        .get("hart_operand_values_hex")
        .and_then(Value::as_array)
        .ok_or_else(|| "N-way scenario has no hart_operand_values_hex array".to_string())?;
    let hart_operand_values = operand_values
        .iter()
        .map(|values| {
            let values = values
                .as_array()
                .ok_or_else(|| "N-way hart operand row is not an array".to_string())?;
            if values.len() != 4 {
                return Err("N-way hart operand row does not contain four values".to_string());
            }
            let mut parsed = [0u64; 4];
            for (index, value) in values.iter().enumerate() {
                parsed[index] = value
                    .as_str()
                    .and_then(parse_hex_u64)
                    .ok_or_else(|| "N-way operand value is not hexadecimal".to_string())?;
            }
            Ok(parsed)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if targets.len() != hart_count
        || delays.len() != hart_count
        || hart_operand_values.len() != hart_count
        || targets.is_empty()
        || target_epoch_count == 0
        || targets[0].is_empty()
        || targets.iter().any(|row| row.len() != targets[0].len())
    {
        return Err(
            "N-way paired-slot manifest does not have a complete uniform hart/epoch shape".into(),
        );
    }
    let original_slot_count = targets[0].len();
    let protected_anchor = targets[0][0].clone();
    let original_slot_ids = (0..hart_count)
        .map(|_| (0..original_slot_count).collect())
        .collect();
    Ok(Some(NWayReductionPlan {
        original_targets: targets.clone(),
        targets,
        original_slot_count,
        delays,
        target_epoch_count,
        initial_memory_value,
        hart_operand_values,
        original_slot_ids,
        protected_anchor,
    }))
}

fn parse_hex_u64(value: &str) -> Option<u64> {
    u64::from_str_radix(value.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok()
}

fn parse_nway_target_label(label: &str) -> Option<(usize, usize, usize)> {
    let label = label.strip_prefix("nway_h")?;
    let (hart, remainder) = label.split_once("_target_")?;
    let (epoch, slot) = remainder.split_once('_')?;
    Some((hart.parse().ok()?, epoch.parse().ok()?, slot.parse().ok()?))
}

fn reducer_seed_provenance(
    invocation_seed: u64,
    scenario: &Value,
    plan: Option<&NWayReductionPlan>,
) -> ReducerSeedProvenance {
    let scenario_root_seed = scenario.get("root_seed").and_then(Value::as_u64);
    let generation_seed = scenario.get("generation_seed").and_then(Value::as_u64);
    let schedule_seed = scenario.get("schedule_seed").and_then(Value::as_u64);
    let target_streams = plan
        .map(|plan| {
            plan.original_targets
                .iter()
                .enumerate()
                .flat_map(|(hart_id, targets)| {
                    targets.iter().enumerate().map(move |(original_slot_id, target)| {
                        ReducerTargetSeed {
                            hart_id,
                            original_slot_id,
                            derivation_input_seed: schedule_seed.map(|schedule_seed| {
                                schedule_seed
                                    ^ ((hart_id as u64) << 32)
                                    ^ original_slot_id as u64
                            }),
                            sweep_index: original_slot_id + 1,
                            effective_generation_seed: target.generation_seed,
                        }
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    ReducerSeedProvenance {
        schema_version: 1,
        scenario_root_seed,
        reducer_invocation_seed: invocation_seed,
        scenario_generation_seed: generation_seed,
        scenario_schedule_seed: schedule_seed,
        target_streams,
        retained_original_slot_ids_by_hart: plan.map(|plan| plan.original_slot_ids.clone()),
    }
}

fn paired_target_label(hart: usize, epoch: usize, slot: usize) -> String {
    format!("nway_h{hart}_target_{epoch}_{slot}")
}

fn target_labels_for_plan(plan: &NWayReductionPlan) -> Vec<String> {
    (0..plan.targets.len())
        .flat_map(|hart| {
            (0..plan.target_epoch_count).flat_map(move |epoch| {
                (0..plan.targets[hart].len())
                    .map(move |slot| paired_target_label(hart, epoch, slot))
            })
        })
        .collect()
}

fn remove_paired_target_slots(
    plan: &NWayReductionPlan,
    remove_current_indices: &BTreeSet<usize>,
    protected_target: Option<(usize, usize, usize)>,
) -> Result<NWayReductionPlan, String> {
    if remove_current_indices.is_empty()
        || remove_current_indices.contains(&0)
        || remove_current_indices
            .iter()
            .any(|index| *index >= plan.targets[0].len())
    {
        return Err("paired-slot proposal removes the mandatory anchor or an absent slot".into());
    }
    if let Some((hart, _, original_slot)) = protected_target {
        if let Some(current_index) = plan
            .original_slot_ids
            .get(hart)
            .and_then(|slots| slots.iter().position(|slot| *slot == original_slot))
            && remove_current_indices.contains(&current_index)
        {
            return Err("paired-slot proposal removes the retained failure target".into());
        }
    }
    let mut candidate = plan.clone();
    for hart in 0..candidate.targets.len() {
        candidate.targets[hart] = plan.targets[hart]
            .iter()
            .enumerate()
            .filter(|(index, _)| !remove_current_indices.contains(index))
            .map(|(_, target)| target.clone())
            .collect();
        candidate.original_slot_ids[hart] = plan.original_slot_ids[hart]
            .iter()
            .enumerate()
            .filter(|(index, _)| !remove_current_indices.contains(index))
            .map(|(_, original)| *original)
            .collect();
    }
    validate_nway_reduction_plan(plan, &candidate, protected_target)?;
    Ok(candidate)
}

fn validate_nway_reduction_plan(
    original: &NWayReductionPlan,
    candidate: &NWayReductionPlan,
    protected_target: Option<(usize, usize, usize)>,
) -> Result<(), String> {
    let Some(slot_count) = candidate.targets.first().map(Vec::len) else {
        return Err("candidate has no hart target streams".into());
    };
    if candidate.targets.len() != original.targets.len()
        || candidate.targets.iter().any(|targets| targets.len() != slot_count)
        || candidate.original_slot_ids.len() != candidate.targets.len()
        || candidate
            .original_slot_ids
            .iter()
            .any(|slots| slots.len() != slot_count)
        || candidate.original_slot_ids.first().is_some_and(|slots| {
            slots.first() != Some(&0)
                || candidate
                    .original_slot_ids
                    .iter()
                    .any(|hart_slots| hart_slots != slots)
        })
        || slot_count == 0
        || candidate.target_epoch_count != original.target_epoch_count
        || candidate.delays != original.delays
        || candidate.initial_memory_value != original.initial_memory_value
        || candidate.hart_operand_values != original.hart_operand_values
        || candidate.targets[0].first() != Some(&original.protected_anchor)
        || candidate.original_slot_ids.iter().any(|slots| {
            slots.windows(2).any(|pair| pair[0] >= pair[1])
                || slots.iter().any(|slot| *slot >= original.original_slot_count)
        })
    {
        return Err("candidate changed a protected N-way slot, value, schedule or hart shape".into());
    }
    for (hart, retained) in candidate.original_slot_ids.iter().enumerate() {
        for (current_index, original_index) in retained.iter().copied().enumerate() {
            if candidate.targets[hart][current_index]
                != original.original_targets[hart][original_index]
            {
                return Err(format!(
                    "candidate rewrote N-way hart {hart} typed target from original slot {original_index}"
                ));
            }
        }
    }
    if let Some((hart, epoch, original_slot)) = protected_target {
        if epoch >= candidate.target_epoch_count
            || !candidate
                .original_slot_ids
                .get(hart)
                .is_some_and(|slots| slots.contains(&original_slot))
        {
            return Err("candidate dropped or invalidated the exact target named by the failure locator".into());
        }
    }
    Ok(())
}

fn render_nway_candidate(
    isa_base: super::ISABase,
    plan: &NWayReductionPlan,
) -> Vec<String> {
    super::nway::render_assembly(
        isa_base,
        &plan.targets,
        &plan.delays,
        plan.targets[0].len(),
        plan.target_epoch_count,
        plan.initial_memory_value,
        &plan.hart_operand_values,
    )
    .lines()
    .map(str::to_string)
    .collect()
}

fn candidate_context_for_nway(
    context: &ReducerContext,
    plan: &NWayReductionPlan,
) -> Result<ReducerContext, String> {
    validate_nway_reduction_plan(
        context
            .nway_plan
            .as_ref()
            .ok_or_else(|| "N-way candidate has no source plan".to_string())?,
        plan,
        context.failure_target_coordinate,
    )?;
    let mut candidate = context.clone();
    candidate.target_labels = target_labels_for_plan(plan);
    candidate.seed_provenance.retained_original_slot_ids_by_hart =
        Some(plan.original_slot_ids.clone());
    candidate.nway_plan = Some(plan.clone());
    Ok(candidate)
}

fn evaluate_candidate(
    args: &Args,
    context: &ReducerContext,
    lines: &[String],
    ordinal: usize,
    removed_nop_lines: usize,
) -> Result<CandidateEvaluation, String> {
    let candidate_dir = context.output_dir.join(format!("candidate_{ordinal:04}"));
    fs::create_dir_all(&candidate_dir).map_err(io_error)?;
    let source_path = candidate_dir.join("candidate.s");
    fs::write(&source_path, lines.join("\n") + "\n").map_err(io_error)?;
    let removed_paired_target_slots = context
        .nway_plan
        .as_ref()
        .map(|plan| plan.original_slot_count.saturating_sub(plan.targets[0].len()))
        .unwrap_or(0);
    let remaining_randomized_target_slots_per_hart = context
        .nway_plan
        .as_ref()
        .map(|plan| plan.targets[0].len());
    let seed_provenance_path = candidate_dir.join("seed_provenance.json");
    fs::write(
        &seed_provenance_path,
        serde_json::to_vec_pretty(&context.seed_provenance)
            .map_err(|error| format!("serialize reducer seed provenance: {error}"))?,
    )
    .map_err(io_error)?;
    let contract_report_path = candidate_dir.join("candidate_contracts.json");
    let (contract_status, contract_detail): (String, String) = match context.nway_plan.as_ref() {
        Some(plan) => match validate_nway_reduction_plan(
            plan,
            plan,
            context.failure_target_coordinate,
        ) {
            Ok(()) => (
                "PASSED_NWAY_PAIRED_SLOT_MANIFEST_CONTRACTS".to_string(),
                "the retained slot map is identical across harts and preserves slot zero; each retained target matches its original typed target, with hart/epoch shape, schedule/value inputs, failure target, and H0 anchor unchanged. This checks the standalone N-way slot manifest only, not sealed-fragment contracts or the complete lifecycle proof".to_string(),
            ),
            Err(error) => ("REJECTED_NWAY_CONTRACT".to_string(), error),
        },
        None => (
            "NO_SEALED_FRAGMENT_MANIFEST_IN_CATALOG_AUDIT_INPUT".to_string(),
            "this catalog-audit artifact is standalone scenario.s/scenario.json and has no GeneratedTestCase fragment plan; no sealed fragment contract is claimed".to_string(),
        ),
    };
    fs::write(
        contract_report_path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": 1,
            "candidate_contract_status": contract_status,
            "candidate_contract_detail": contract_detail,
            "candidate_has_sealed_fragment_manifest": false,
            "removed_paired_target_slots": removed_paired_target_slots,
            "remaining_randomized_target_slots_per_hart": remaining_randomized_target_slots_per_hart,
            "retained_original_slot_ids_by_hart": context.nway_plan.as_ref().map(|plan| &plan.original_slot_ids),
            "nway_target_slot_contract": context.nway_plan.as_ref().map(|plan| serde_json::json!({
                "hart_count": plan.targets.len(),
                "target_epoch_count": plan.target_epoch_count,
                "original_slot_count": plan.original_slot_count,
                "retained_original_slot_ids_by_hart": plan.original_slot_ids,
                "retained_typed_targets_by_hart": plan.targets,
                "delays": plan.delays,
                "initial_memory_value": format!("0x{:x}", plan.initial_memory_value),
                "hart_operand_values": plan.hart_operand_values,
                "protected_h0_anchor": plan.protected_anchor,
                "failure_target_coordinate": context.failure_target_coordinate,
            })),
        }))
        .map_err(|error| format!("serialize candidate contracts: {error}"))?,
    )
    .map_err(io_error)?;
    let base = ReducerCandidate {
        ordinal,
        removed_nop_lines,
        removed_paired_target_slots,
        remaining_randomized_target_slots_per_hart,
        source_path: source_path.display().to_string(),
        executable_path: None,
        disassembly_path: None,
        spike_stdout_path: None,
        spike_stderr_path: None,
        status: String::new(),
        preserved_original_failure: false,
        seed_provenance_path: seed_provenance_path.display().to_string(),
        detail: None,
    };
    if contract_status == "REJECTED_NWAY_CONTRACT" {
        let mut candidate = base;
        candidate.status = contract_status.to_string();
        candidate.detail = Some(contract_detail.clone());
        return Ok(CandidateEvaluation {
            candidate,
            status: contract_status,
            preserved: false,
        });
    }
    let extensions = runtime_extensions_from_names(context.isa_base, &context.exact_extensions)?;
    let build = match build_elf_with_extensions(&source_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let mut candidate = base;
            candidate.status = "ASSEMBLER_UNSUPPORTED".to_string();
            candidate.detail = Some(error.to_string());
            return Ok(CandidateEvaluation {
                candidate,
                status: "ASSEMBLER_UNSUPPORTED".to_string(),
                preserved: false,
            });
        }
    };
    let spike = run_multihart_spike_with_limit(
        args,
        &candidate_dir,
        &extensions,
        &build.executable_file,
        context.hart_count,
        REDUCER_INSTRUCTION_LIMIT,
    )?;
    let status = classify_candidate(context, &build.disassembly_file, &spike)?;
    let preserved = normalize_status(&status) == normalize_status(&context.original_status);
    let mut candidate = base;
    candidate.executable_path = Some(build.executable_file.display().to_string());
    candidate.disassembly_path = Some(build.disassembly_file.display().to_string());
    candidate.spike_stdout_path =
        Some(candidate_dir.join("spike_stdout.log").display().to_string());
    candidate.spike_stderr_path =
        Some(candidate_dir.join("spike_stderr.log").display().to_string());
    candidate.status = status.clone();
    candidate.preserved_original_failure = preserved;
    if !preserved {
        candidate.detail = Some(format!(
            "candidate status `{status}` differs from original `{}`",
            context.original_status
        ));
    }
    Ok(CandidateEvaluation {
        candidate,
        status,
        preserved,
    })
}

fn classify_candidate(
    context: &ReducerContext,
    disassembly_path: &Path,
    spike: &SpikeCommandOutput,
) -> Result<String, String> {
    if spike.timed_out {
        return Ok("TIMEOUT_OR_HANG".to_string());
    }
    if !spike.success {
        return Ok(if spike_log_has_illegal_instruction(&spike.stderr) {
            "SPIKE_UNSUPPORTED".to_string()
        } else {
            "SPIKE_FAILED".to_string()
        });
    }
    if spike_log_has_illegal_instruction(&spike.stderr) {
        return Ok("SPIKE_UNSUPPORTED".to_string());
    }
    let disassembly = fs::read_to_string(disassembly_path).map_err(io_error)?;
    if let (Some((hart, epoch, original_slot)), Some(plan)) = (
        context.failure_target_coordinate,
        context.nway_plan.as_ref(),
    ) {
        let candidate_slot = plan
            .original_slot_ids
            .get(hart)
            .and_then(|slots| slots.iter().position(|slot| *slot == original_slot))
            .ok_or_else(|| "candidate dropped the exact failure target".to_string())?;
        let label = paired_target_label(hart, epoch, candidate_slot);
        let pc = disassembly_label_address(&disassembly, &label)?;
        if spike_committed_at(&spike.stderr, hart as u32, pc) {
            return Ok("FAILURE_TARGET_REACHED".to_string());
        }
    }
    if let Some(hart) = context.failure_marker_hart
        && let expected_marker_label = format!("nway_h{hart}_marker")
        && let Some(label) = context
            .marker_labels
            .iter()
            .find(|label| label.as_str() == expected_marker_label)
    {
        let pc = disassembly_label_address(&disassembly, label)?;
        if spike_committed_at(&spike.stderr, hart as u32, pc) {
            return Ok("FAILURE_MARKER_REACHED".to_string());
        }
    }
    for label in &context.target_labels {
        let pc = disassembly_label_address(&disassembly, label)?;
        let hart = hart_from_label(label).unwrap_or(0);
        if !spike_committed_at(&spike.stderr, hart, pc) {
            return Ok("TARGET_NOT_COMMITTED".to_string());
        }
    }
    for label in &context.marker_labels {
        let pc = disassembly_label_address(&disassembly, label)?;
        let hart = hart_from_label(label).unwrap_or(0);
        if !spike_committed_at(&spike.stderr, hart, pc) {
            return Ok("MARKER_NOT_REACHED".to_string());
        }
    }
    let tohost = disassembly_label_address(&disassembly, &context.tohost_label)?;
    if !spike_log_has_successful_tohost_store(&spike.stderr, tohost) {
        return Ok("NORMAL_EXIT_FAILED".to_string());
    }
    Ok("PASS".to_string())
}

fn nop_indices(lines: &[String]) -> Vec<usize> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            let instruction = line.split('#').next().unwrap_or_default().trim();
            matches!(instruction, "nop" | "addi x0, x0, 0" | "addi x0,x0,0").then_some(index)
        })
        .collect()
}

fn remove_lines(lines: &[String], indices: &[usize]) -> Vec<String> {
    let remove = indices.iter().copied().collect::<BTreeSet<_>>();
    lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| (!remove.contains(&index)).then_some(line.clone()))
        .collect()
}

fn hart_from_label(label: &str) -> Option<u32> {
    let marker = label.find("_h")? + 2;
    let digits = label[marker..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    (!digits.is_empty()).then(|| digits.parse().ok()).flatten()
}

fn normalize_status(status: &str) -> String {
    status
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_reducible_status(status: &str) -> bool {
    let status = normalize_status(status);
    status.contains("timeout")
        || status.contains("targetnotcommitted")
        || status.contains("markernotreached")
        || status.contains("normalexitfailed")
        || status.contains("unexpectedexception")
        || status.contains("expectedexceptionnotraised")
        || status.contains("tracemappingfailed")
        || status.contains("harnessprotocolfailed")
}

