use std::collections::BTreeMap;
use std::fs;

use serde::Serialize;

use super::{
    Args, CatalogAuditPlan, FROZEN_UNIFIED_DB_COMMIT, artifact_paths, io_error, write_json,
};

const PLATFORM_MODEL_VERSION: &str = "multihart-platform-contract-schema-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum PlatformFamily {
    TimerInterrupt,
    Ipi,
    AiaImsic,
    AiaAplic,
    DmaMmio,
    RemoteICacheUpdater,
    DebugNmi,
}

impl PlatformFamily {
    const ALL: [Self; 7] = [
        Self::TimerInterrupt,
        Self::Ipi,
        Self::AiaImsic,
        Self::AiaAplic,
        Self::DmaMmio,
        Self::RemoteICacheUpdater,
        Self::DebugNmi,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::TimerInterrupt => "timer-interrupt",
            Self::Ipi => "ipi",
            Self::AiaImsic => "aia-imsic",
            Self::AiaAplic => "aia-aplic",
            Self::DmaMmio => "dma-mmio",
            Self::RemoteICacheUpdater => "remote-icache-updater",
            Self::DebugNmi => "debug-nmi",
        }
    }

    const fn required_contract(self) -> &'static str {
        match self {
            Self::TimerInterrupt => {
                "timer device or architectural timer injection plus interrupt routing"
            }
            Self::Ipi => "hart-addressable MSIP/IPI agent and bounded interrupt delivery",
            Self::AiaImsic => "IMSIC pages, hart file mapping, AIA delivery and privilege contract",
            Self::AiaAplic => {
                "APLIC source/target mapping, delegation and interrupt injection agent"
            }
            Self::DmaMmio => "DMA/MMIO device model with coherent/noncoherent PMA declaration",
            Self::RemoteICacheUpdater => {
                "writable executable shared text and remote I-cache coherence agent"
            }
            Self::DebugNmi => "debug module/NMI injection agent and resumable debug contract",
        }
    }

    const fn required_extensions(self) -> &'static [&'static str] {
        match self {
            Self::TimerInterrupt | Self::Ipi => &["I", "Zicsr", "Sm"],
            Self::AiaImsic | Self::AiaAplic => &["I", "Zicsr", "Smaia", "Ssaia"],
            Self::DmaMmio => &["I", "Zicsr"],
            Self::RemoteICacheUpdater => &["I", "Zicsr", "Zifencei"],
            Self::DebugNmi => &["I", "Zicsr", "Sdext", "Sdtrig"],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum PlatformStatus {
    PlatformContractUnavailable,
}

#[derive(Debug, Serialize)]
struct PlatformScenario {
    scenario_id: String,
    family: PlatformFamily,
    model_version: &'static str,
    generation_seed: u64,
    exact_requested_extension_set: Vec<String>,
    required_platform_contract: &'static str,
    status: PlatformStatus,
    normal_exit: bool,
    failure_detail: String,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct PlatformSummary {
    catalog_total: usize,
    model_version: &'static str,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<PlatformStatus, usize>,
    normal_exit: usize,
}

#[derive(Debug, Serialize)]
struct PlatformReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    model_version: &'static str,
    scope: &'static str,
    non_claims: &'static str,
    scenarios: Vec<PlatformScenario>,
    summary: PlatformSummary,
}

/// Keep platform-agent requirements in a machine-readable denominator.  A
/// CPU-only Spike invocation cannot manufacture a timer, DMA, IPI, AIA or
/// debug event, so the correct result is an explicit contract gap rather than
/// a fake PASS or a silently omitted scenario.
pub(crate) fn run_platform_sweep(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let mut scenarios = Vec::new();
    for family in PlatformFamily::ALL {
        for seed_index in 0..args.seed_count {
            let seed = super::derive_sweep_root_seed(args.seed ^ 0x504c_4154_464f_524d, seed_index);
            let scenario_id = format!(
                "platform-{}-seed-{seed_index:04}-{seed:016x}",
                family.name()
            );
            let failure_dir = args.output.join("failures").join(&scenario_id);
            fs::create_dir_all(&failure_dir).map_err(io_error)?;
            let mut scenario = PlatformScenario {
                scenario_id,
                family,
                model_version: PLATFORM_MODEL_VERSION,
                generation_seed: seed,
                exact_requested_extension_set: family
                    .required_extensions()
                    .iter()
                    .map(|extension| (*extension).to_string())
                    .collect(),
                required_platform_contract: family.required_contract(),
                status: PlatformStatus::PlatformContractUnavailable,
                normal_exit: false,
                failure_detail: "no external platform agent is configured for the CPU-only Spike development runner".to_string(),
                artifact_paths: Vec::new(),
            };
            write_json(failure_dir.join("scenario.json"), &scenario)?;
            scenario.artifact_paths = artifact_paths(&failure_dir);
            write_json(failure_dir.join("scenario.json"), &scenario)?;
            scenarios.push(scenario);
        }
    }
    let mut status_counts = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.status).or_insert(0) += 1;
    }
    let summary = PlatformSummary {
        catalog_total: plan.catalog_total,
        model_version: PLATFORM_MODEL_VERSION,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        normal_exit: 0,
    };
    if summary.reported_scenarios != summary.planned_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "platform sweep invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total
        ));
    }
    let report = PlatformReport {
        schema_version: 1,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        model_version: PLATFORM_MODEL_VERSION,
        scope: "Platform-agent denominator for timer, IPI, AIA, DMA/MMIO, remote I-cache, and debug/NMI events.",
        non_claims: "This report does not run Spike because a CPU-only Spike process cannot inject the named external event. PLATFORM_CONTRACT_UNAVAILABLE is intentionally retained in the denominator until a provider supplies the serialized platform agent.",
        scenarios,
        summary,
    };
    write_json(args.output.join("platform_sweep.json"), &report)?;
    fs::write(
        args.output.join("platform_sweep.md"),
        render_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    println!(
        "platform sweep complete: scenarios={} explicit_contract_gaps={} output={}",
        report.summary.reported_scenarios,
        report.summary.status_counts.values().sum::<usize>(),
        args.output.display()
    );
    Ok(())
}

fn render_markdown(report: &PlatformReport) -> String {
    let summary = &report.summary;
    let mut markdown = format!(
        "# Platform-agent contract sweep\n\n- Unified DB: `{}`\n- model: `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- normal exits: `{}`\n\n## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n",
        report.frozen_unified_db_commit,
        report.model_version,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.normal_exit,
    );
    for (status, count) in &summary.status_counts {
        markdown.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    markdown.push_str(&format!("\n{}\n", report.non_claims));
    markdown
}
