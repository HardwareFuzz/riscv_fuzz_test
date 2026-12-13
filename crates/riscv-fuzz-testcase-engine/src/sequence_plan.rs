use std::{collections::HashMap, fmt::Debug, hash::Hash};

use log::info;
use riscv_fuzz_plugin_api::ISABase;
use riscv_instruction::{GenerationOrder, GenerationPlan, RV32Extensions, RV64Extensions};
use serde::de::DeserializeOwned;

use crate::{
    GenerationError,
    testcase::{RequiredInstructionTargets, TestCaseConfig},
};

pub fn ordered_generation_plan<E>(counts: &HashMap<E, usize>) -> GenerationPlan<E>
where
    E: Copy + Eq + Hash + Debug,
{
    let mut requests: Vec<(E, usize, String)> = counts
        .iter()
        .map(|(&ext, &count)| (ext, count, format!("{ext:?}")))
        .collect();
    requests.sort_by(|(_, _, left), (_, _, right)| left.cmp(right));
    GenerationPlan::new(requests.into_iter().map(|(ext, count, _)| (ext, count)))
        .with_order(GenerationOrder::RandomShuffle)
}

pub fn ordered_generation_plan_with_enabled_extensions<E>(
    counts: &HashMap<E, usize>,
    enabled_extensions: &[E],
) -> GenerationPlan<E>
where
    E: Copy + Eq + Hash + Debug,
{
    ordered_generation_plan(counts).with_enabled_extensions(enabled_extensions.iter().copied())
}

/// Build an ordered plan and attach every caller-declared exact mnemonic.
/// Required targets must name an explicitly configured extension and one
/// actually present in the implementation intersection.  No extension is
/// inferred from the mnemonic and no target is moved to another extension.
pub fn ordered_generation_plan_with_required_instructions<E>(
    isa_base: ISABase,
    counts: &HashMap<E, usize>,
    enabled_extensions: &[E],
    configured_extension_counts: &std::collections::BTreeMap<String, usize>,
    required_targets: &RequiredInstructionTargets,
) -> Result<GenerationPlan<E>, GenerationError>
where
    E: Copy + Eq + Hash + Debug + DeserializeOwned,
{
    let mut required = Vec::new();
    for (extension_name, mnemonics) in required_targets {
        let extension = parse_extension_name::<E>(isa_base, extension_name).map_err(|_| {
            GenerationError::UnknownRequiredInstructionExtension {
                isa_base,
                extension: extension_name.clone(),
            }
        })?;
        for mnemonic in mnemonics {
            if !configured_extension_counts
                .keys()
                .any(|configured| configured.eq_ignore_ascii_case(extension_name))
            {
                return Err(GenerationError::RequiredInstructionExtensionNotExplicit {
                    isa_base,
                    extension: extension_name.clone(),
                    instruction: mnemonic.clone(),
                });
            }
            if !enabled_extensions.contains(&extension) {
                return Err(GenerationError::RequiredInstructionExtensionUnsupported {
                    isa_base,
                    extension: extension_name.clone(),
                    instruction: mnemonic.clone(),
                });
            }
            required.push((extension, mnemonic.clone()));
        }
    }

    Ok(
        ordered_generation_plan_with_enabled_extensions(counts, enabled_extensions)
            .with_required_instructions(required),
    )
}

fn parse_extension_name<T>(isa_base: ISABase, name: &str) -> Result<T, GenerationError>
where
    T: DeserializeOwned,
{
    serde_json::from_value(serde_json::Value::String(name.to_string())).map_err(|_| {
        GenerationError::UnknownExtensionCount {
            isa_base,
            extension: name.to_string(),
        }
    })
}

fn formatted_configured_entries(testcase_config: &TestCaseConfig) -> String {
    testcase_config
        .extension_counts
        .iter()
        .map(|(name, count)| format!("{name}={count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sorted_count_entries<T>(counts: &HashMap<T, usize>) -> Vec<(String, usize)>
where
    T: Eq + Hash + Debug,
{
    let mut entries = counts
        .iter()
        .map(|(extension, count)| (format!("{extension:?}"), *count))
        .collect::<Vec<_>>();
    entries.sort_by(|(left, _), (right, _)| left.cmp(right));
    entries
}

fn formatted_count_entries(entries: &[(String, usize)]) -> String {
    entries
        .iter()
        .map(|(extension, count)| format!("{extension}={count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn build_generation_counts<T>(
    isa_base: ISABase,
    supported_extensions: &[T],
    testcase_config: &TestCaseConfig,
) -> Result<HashMap<T, usize>, GenerationError>
where
    T: Copy + Eq + Hash + Debug + DeserializeOwned,
{
    let mut counts = HashMap::new();
    let configured_total = testcase_config.extension_counts.values().sum::<usize>();

    info!(
        "Configured {:?} extension instruction counts: total_requested={}, extensions=[{}]",
        isa_base,
        configured_total,
        formatted_configured_entries(testcase_config)
    );

    for (name, count) in &testcase_config.extension_counts {
        let ext = parse_extension_name(isa_base, name)?;
        if supported_extensions.contains(&ext) {
            counts.insert(ext, *count);
        } else {
            return Err(GenerationError::ConfiguredExtensionUnsupported {
                isa_base,
                extension: name.clone(),
                requested_count: *count,
            });
        }
    }

    if counts.is_empty() {
        return Err(GenerationError::EmptyEffectiveExtensionCounts { isa_base });
    }

    let effective_entries = sorted_count_entries(&counts);
    let effective_total = effective_entries
        .iter()
        .map(|(_, count)| *count)
        .sum::<usize>();
    info!(
        "Effective {:?} extension instruction counts after implementation intersection: total_requested={}, extensions=[{}]",
        isa_base,
        effective_total,
        formatted_count_entries(&effective_entries)
    );

    Ok(counts)
}

pub fn build_rv32_generation_counts(
    extensions: &[RV32Extensions],
    testcase_config: &TestCaseConfig,
) -> Result<HashMap<RV32Extensions, usize>, GenerationError> {
    build_generation_counts(ISABase::Rv32, extensions, testcase_config)
}

pub fn build_rv64_generation_counts(
    extensions: &[RV64Extensions],
    testcase_config: &TestCaseConfig,
) -> Result<HashMap<RV64Extensions, usize>, GenerationError> {
    build_generation_counts(ISABase::Rv64, extensions, testcase_config)
}

