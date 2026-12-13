//! Run accounting, separate from architectural comparison evidence. Planned
//! capability gaps and unfinished slots must survive without case directories.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use riscv_fuzz_diff::{
    DiffAnalysisError, DiffAnalysisResult, DiffAnalysisSettings, DiffCategory,
    provider_pair_atomic_pma_eligibility,
};
use riscv_fuzz_plugin_api::{ISABase, IsaExtensions};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::{
    DifferentialGenerationPolicy, atomic_pma::ExactAtomicPmaEligibility,
    config_for_generation_policy, extensions_for_generation_policy,
};
use riscv_instruction::fragments::FragmentCapabilities;
use riscv_instruction::march_util::{
    expand_enabled_rv32_extension_names, expand_enabled_rv64_extension_names,
};
use serde::{Deserialize, Serialize};

use super::{
    CliError, Result, ResultExt, initial_exact_shared_coverage_slot, reduction_evidence_present,
};

const MANIFEST_FILE: &str = "exact_shared_coverage_manifest.json";
const LEDGER_FILE: &str = "exact_shared_coverage_ledger.jsonl";
const SUMMARY_FILE: &str = "exact_shared_coverage_summary.json";

#[derive(Debug, Serialize, Deserialize)]
struct CoverageManifest {
    schema_version: u32,
    generation_policy: String,
    comparison_oracle: String,
    isa_base: String,
    hart_count: u32,
    base_family_count: usize,
    initial_coverage_slot: u64,
    terminal_case_budget: Option<usize>,
    repeated_window_detected: bool,
    // Schema 1 did not record any of these fields. Unknown capability/count
    // stays null instead of being mistaken for a measured zero.
    #[serde(default)]
    requested_providers: Vec<String>,
    #[serde(default)]
    selected_providers: Vec<String>,
    #[serde(default)]
    provider_pair: Option<[String; 2]>,
    #[serde(default)]
    capability_providers: Vec<String>,
    #[serde(default)]
    rejected_providers: Vec<(String, String)>,
    #[serde(default)]
    hart_ids: Vec<u32>,
    #[serde(default)]
    provider_max_hart_count: BTreeMap<String, Option<u32>>,
    #[serde(default)]
    provider_common_extensions: Option<Vec<String>>,
    #[serde(default)]
    generation_extensions: Option<Vec<String>>,
    #[serde(default)]
    planned_family_count: Option<usize>,
    #[serde(default)]
    eligible_family_count: Option<usize>,
    #[serde(default)]
    eligible_families: Vec<String>,
    #[serde(default)]
    fragment_admission_error: Option<String>,
}

fn extension_names(extensions: &IsaExtensions) -> Vec<String> {
    let names = match extensions {
        IsaExtensions::Rv32(values) => expand_enabled_rv32_extension_names(values),
        IsaExtensions::Rv64(values) => expand_enabled_rv64_extension_names(values),
    };
    names
        .into_iter()
        .map(|name| name.to_ascii_lowercase())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The complete schedulable slot domain of the paired-fragment generator.
///
/// A slot names one concrete access shape, not just its kind: the kind is the
/// interleaving guarantee and the shape is what the program actually
/// exercises. Reporting `KIND::shape` keeps the coverage ledger aligned with
/// what a case can contain, so a shape that never appears reads as a gap
/// instead of hiding behind its kind's name.
///
/// The list is the generator's own admitted domain for these XLEN, atomic and
/// CAS facts, in the generator's own order — the ledger's slot index is handed
/// to the generator verbatim, so a capability-only approximation would both
/// advertise a shape the generator cannot admit on this pair and rotate onto a
/// different shape than the slot names.
fn schedulable_families(
    isa: ISABase,
    capabilities: FragmentCapabilities,
    word_atomics: bool,
) -> Vec<String> {
    let xlen = match isa {
        ISABase::Rv32 => riscv_instruction_types::XLen::X32,
        ISABase::Rv64 => riscv_instruction_types::XLen::X64,
    };
    // Only the admission inputs matter here: the register split, width and
    // ALU domains do not change which shapes a request admits.
    let mut request = riscv_instruction::fragments::FragmentProgramRequest::dual_hart(xlen, 0);
    request.capabilities = capabilities;
    request.amo_width_bytes_domain = if word_atomics { vec![4] } else { Vec::new() };
    riscv_instruction::fragments::selectable_variants_for_request(&request)
        .into_iter()
        .map(|(kind, shape)| format!("{}::{}", kind.as_str(), shape.name))
        .collect()
}

/// The CAS capability this run's generator request would carry.
///
/// Mirrors the request builder: a guaranteed-success compare-and-swap needs
/// `Zacas` in the generated extension set, a provider pair that attests CAS,
/// and a width the pair's atomic PMA covers. The generator offers the width its
/// ordinary register split can hold, so RV64 asks for eight bytes and RV32 for
/// four; a pair that only attests the other width admits no CAS shape at all.
fn run_cas_capabilities(
    isa: ISABase,
    generated: Option<&[String]>,
    atomic_pma: &ExactAtomicPmaEligibility,
) -> FragmentCapabilities {
    let zacas =
        generated.is_some_and(|names| names.iter().any(|name| name.eq_ignore_ascii_case("zacas")));
    if !zacas || !atomic_pma.supports_cas {
        return FragmentCapabilities::none();
    }
    let candidate = if isa == ISABase::Rv64 { 8u8 } else { 4u8 };
    if atomic_pma.allows_width(candidate) {
        FragmentCapabilities::with_cas(candidate)
    } else {
        FragmentCapabilities::none()
    }
}

/// Both the generated ISA domain and the provider PMA must admit W AMOs.
fn atomic_allows_word(
    generated: Option<&[String]>,
    atomic_pma: &ExactAtomicPmaEligibility,
) -> bool {
    atomic_pma.allows_width(4)
        && generated.is_some_and(|names| {
            names
                .iter()
                .any(|name| name.eq_ignore_ascii_case("a") || name.eq_ignore_ascii_case("zaamo"))
        })
}

impl CoverageManifest {
    fn new_with_atomic_pma(
        isa: ISABase,
        hart_count: u32,
        initial_slot: u64,
        budget: Option<usize>,
        common: Option<Vec<String>>,
        generated: Option<Vec<String>>,
        atomic_pma: ExactAtomicPmaEligibility,
    ) -> Self {
        // The schedulable domain is the generator's own admitted shape list for
        // this XLEN, atomic PMA and CAS capability. A case reports the shapes it
        // actually contains, so this is the denominator a coverage gap is
        // measured against, and the slot index is handed to the generator
        // verbatim rather than re-approximated here.
        let has_generation = generated.is_some();
        let word_atomics = atomic_allows_word(generated.as_deref(), &atomic_pma);
        let cas = run_cas_capabilities(isa, generated.as_deref(), &atomic_pma);
        let base = if has_generation {
            schedulable_families(isa, FragmentCapabilities::none(), word_atomics)
        } else {
            Vec::new()
        };
        let eligible = if has_generation {
            schedulable_families(isa, cas, word_atomics)
        } else {
            Vec::new()
        };
        Self {
            schema_version: 2,
            generation_policy: "portable_deterministic".into(),
            comparison_oracle: "exact".into(),
            isa_base: isa.as_ref().into(),
            hart_count,
            base_family_count: base.len(),
            initial_coverage_slot: initial_slot,
            terminal_case_budget: budget,
            repeated_window_detected: initial_slot != 0,
            requested_providers: Vec::new(),
            selected_providers: Vec::new(),
            provider_pair: None,
            capability_providers: Vec::new(),
            rejected_providers: Vec::new(),
            hart_ids: (0..hart_count).collect(),
            provider_max_hart_count: BTreeMap::new(),
            provider_common_extensions: common,
            generation_extensions: generated,
            planned_family_count: has_generation.then_some(base.len()),
            eligible_family_count: has_generation.then_some(eligible.len()),
            eligible_families: eligible,
            fragment_admission_error: None,
        }
    }

    fn bind_request_domain(
        &mut self,
        request: Option<&riscv_instruction::fragments::FragmentProgramRequest>,
        error: Option<String>,
    ) {
        let Some(request) = request else {
            self.base_family_count = 0;
            self.planned_family_count = Some(0);
            self.eligible_family_count = Some(0);
            self.eligible_families.clear();
            self.fragment_admission_error = error;
            return;
        };
        let eligible = riscv_instruction::fragments::selectable_variants_for_request(request)
            .into_iter()
            .map(|(kind, shape)| format!("{}::{}", kind.as_str(), shape.name))
            .collect::<Vec<_>>();
        // The request is built after provider-bound capability trimming (for
        // example, an incomplete vector collector removes V/Zve from the
        // actual executable march). Record that finalized ISA, not the
        // pre-binding policy candidate, as the coverage generation domain.
        self.generation_extensions = Some(request.enabled_extensions.iter().cloned().collect());
        let mut base_request = request.clone();
        base_request.capabilities.atomic_cas = false;
        base_request.capabilities.cas_width_bytes = 0;
        let base_count =
            riscv_instruction::fragments::selectable_variants_for_request(&base_request).len();
        self.base_family_count = base_count;
        self.planned_family_count = Some(base_count);
        self.eligible_family_count = Some(eligible.len());
        self.eligible_families = eligible;
        self.fragment_admission_error = None;
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct CoverageEvent {
    schema_version: u32,
    event: String,
    coverage_slot: Option<u64>,
    attempt_index: Option<u64>,
    worker_id: Option<usize>,
    seed: Option<u64>,
    case_directory: Option<String>,
    scheduled_family: Option<String>,
    /// The `KIND::shape` slots the case's own generation contract reports it
    /// actually contains. A scheduled slot is not evidence of coverage: only
    /// a shape the finalized program contains is. `None` means the evidence
    /// was unavailable (not a fragment program, or the artifacts were already
    /// cleaned up), never a silent zero.
    #[serde(default)]
    observed_families: Option<Vec<String>>,
    outcome: Option<String>,
    diff_category: Option<String>,
    timeout_kind: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct CoverageSummary {
    schema_version: u32,
    initial_coverage_slot: u64,
    terminal_case_budget: Option<usize>,
    started_slot_count: usize,
    terminal_slot_count: usize,
    /// Includes slots never started and started slots with no terminal event.
    unresolved_slot_count: Option<usize>,
    /// A blocked window is accounted for but is never executed coverage.
    blocked_slot_count: Option<usize>,
    blocked_outcome: Option<String>,
    generation_rejection_count: usize,
    terminal_outcomes: BTreeMap<String, usize>,
    #[serde(skip)]
    started: BTreeSet<u64>,
    #[serde(skip)]
    terminal: BTreeSet<u64>,
}

pub(super) struct CoverageLedger {
    run_dir: PathBuf,
    manifest: CoverageManifest,
    state: Mutex<CoverageSummary>,
}

impl CoverageLedger {
    pub(super) fn start(
        run_dir: &Path,
        settings: &DiffAnalysisSettings,
        requested: &[String],
        selected: &[String],
        rejected: &[(String, String)],
        budget: Option<usize>,
    ) -> Result<Option<Arc<Self>>> {
        if !settings.testcase_config.is_multihart()
            || settings.generation_policy != DifferentialGenerationPolicy::PortableDeterministic
        {
            return Ok(None);
        }
        let manager = PluginManager::global();
        // Never query the panicking intersection API for an undiscovered or
        // unsupported ISA provider. A fully rejected pair keeps its identity.
        let providers = if selected.is_empty() {
            requested
        } else {
            selected
        };
        let isa = settings.testcase_config.isa_base;
        let common = (!providers.is_empty()
            && providers.iter().all(|id| {
                manager
                    .plugin(id)
                    .is_ok_and(|plugin| plugin.supports_isa_base(isa))
            }))
        .then(|| manager.extensions_for_impls(providers, isa));
        let config =
            config_for_generation_policy(settings.generation_policy, &settings.testcase_config);
        let generated = settings
            .generation_extensions_override
            .clone()
            .or_else(|| common.clone())
            .map(|extensions| {
                extensions_for_generation_policy(settings.generation_policy, &config, extensions)
            });
        let atomic_pma = provider_pair_atomic_pma_eligibility(manager, providers, isa);
        let initial_slot = initial_exact_shared_coverage_slot(run_dir, budget);
        let mut provider_request_error = None;
        let provider_request = generated.as_ref().and_then(|extensions| {
            if providers.is_empty() {
                return None;
            }
            match riscv_fuzz_testcase_engine::fragment_request::request_for_provider_generation(
                &settings.testcase_config,
                providers,
                extensions,
                initial_slot,
                &atomic_pma,
            ) {
                Ok(request) => Some(request),
                Err(error) => {
                    provider_request_error = Some(error.to_string());
                    None
                }
            }
        });
        let mut manifest = CoverageManifest::new_with_atomic_pma(
            isa,
            config.hart_count(),
            initial_slot,
            budget,
            common.as_ref().map(extension_names),
            generated.as_ref().map(extension_names),
            atomic_pma,
        );
        manifest.bind_request_domain(provider_request.as_ref(), provider_request_error);
        manifest.requested_providers = requested.to_vec();
        manifest.selected_providers = selected.to_vec();
        manifest.provider_pair = providers.to_vec().try_into().ok();
        manifest.capability_providers = providers.to_vec();
        manifest.provider_max_hart_count = requested
            .iter()
            .map(|provider| {
                (
                    provider.clone(),
                    manager
                        .plugin(provider)
                        .ok()
                        .map(|plugin| plugin.isa_profile(isa).effective_max_hart_count()),
                )
            })
            .collect();
        manifest.rejected_providers = rejected.to_vec();
        Self::create(run_dir, manifest).map(|ledger| Some(Arc::new(ledger)))
    }

    fn create(run_dir: &Path, manifest: CoverageManifest) -> Result<Self> {
        fs::create_dir_all(run_dir).context("create exact shared coverage directory")?;
        // Refuse to erase an earlier invocation's ledger in a reused run root.
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(run_dir.join(LEDGER_FILE))
            .context("create exact shared coverage ledger (use a fresh run directory)")?;
        let state = CoverageSummary {
            schema_version: 1,
            initial_coverage_slot: manifest.initial_coverage_slot,
            terminal_case_budget: manifest.terminal_case_budget,
            unresolved_slot_count: manifest.terminal_case_budget,
            blocked_slot_count: Some(0),
            ..Default::default()
        };
        write_json(run_dir, MANIFEST_FILE, &manifest)?;
        write_json(run_dir, SUMMARY_FILE, &state)?;
        Ok(Self {
            run_dir: run_dir.into(),
            manifest,
            state: Mutex::new(state),
        })
    }

    pub(super) fn blocked(&self, outcome: &str, error: String) -> Result<()> {
        self.append(CoverageEvent {
            schema_version: 1,
            event: "window_blocked".into(),
            coverage_slot: None,
            attempt_index: None,
            worker_id: None,
            seed: None,
            case_directory: None,
            scheduled_family: None,
            observed_families: None,
            outcome: Some(outcome.into()),
            diff_category: None,
            timeout_kind: None,
            error: Some(error),
        })
    }

    pub(super) fn attempt(
        &self,
        event: &str,
        slot: u64,
        attempt: u64,
        worker: usize,
        seed: Option<u64>,
        run_root: &Path,
        result: Option<&DiffAnalysisResult>,
        error: Option<&DiffAnalysisError>,
    ) -> Result<()> {
        let families = &self.manifest.eligible_families;
        self.append(CoverageEvent {
            schema_version: 1,
            event: event.into(),
            coverage_slot: Some(slot),
            attempt_index: Some(attempt),
            worker_id: Some(worker),
            seed,
            case_directory: run_root
                .file_name()
                .map(|name| name.to_string_lossy().into_owned()),
            scheduled_family: (!families.is_empty())
                .then(|| families[(slot % families.len() as u64) as usize].clone()),
            // Read the case's own generation contract. A scheduled slot is a
            // request, not evidence: only a shape the finalized program lists
            // as present may count toward coverage. A successful run may have
            // deleted its own artifacts before this callback, so a missing
            // sidecar stays unknown rather than becoming an empty observation.
            observed_families: if event == "terminal" {
                observed_families(run_root)
            } else {
                None
            },
            outcome: if event == "terminal" {
                Some(terminal_outcome(run_root, result, error))
            } else {
                None
            },
            diff_category: error.map(|err| err.diff_category().to_string()),
            timeout_kind: error
                .and_then(|err| err.timeout_kind())
                .map(|kind| kind.to_string()),
            error: error.map(ToString::to_string),
        })
    }

    fn append(&self, event: CoverageEvent) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|err| CliError::new(format!("coverage ledger lock poisoned: {err}")))?;
        if event.event == "terminal"
            && event
                .coverage_slot
                .is_some_and(|slot| state.terminal.contains(&slot))
        {
            return Err(CliError::new("duplicate terminal coverage slot"));
        }
        let mut bytes =
            serde_json::to_vec(&event).context("serialize exact shared coverage event")?;
        bytes.push(b'\n');
        fs::OpenOptions::new()
            .append(true)
            .open(self.run_dir.join(LEDGER_FILE))
            .and_then(|mut file| file.write_all(&bytes))
            .context("append exact shared coverage event")?;
        match event.event.as_str() {
            "attempt_started" => {
                state.started.insert(event.coverage_slot.unwrap());
            }
            "generation_rejected" => state.generation_rejection_count += 1,
            "terminal" => {
                state.terminal.insert(event.coverage_slot.unwrap());
                *state
                    .terminal_outcomes
                    .entry(event.outcome.unwrap())
                    .or_default() += 1;
            }
            "window_blocked" => {
                state.blocked_outcome = event.outcome;
                state.blocked_slot_count = state.terminal_case_budget;
            }
            _ => return Err(CliError::new("unknown coverage event")),
        }
        state.started_slot_count = state.started.len();
        state.terminal_slot_count = state.terminal.len();
        state.unresolved_slot_count = state.terminal_case_budget.map(|budget| {
            budget
                .saturating_sub(state.terminal_slot_count)
                .saturating_sub(state.blocked_slot_count.unwrap_or(0))
        });
        write_json(&self.run_dir, SUMMARY_FILE, &*state)
    }
}

fn write_json(directory: &Path, name: &str, value: &impl Serialize) -> Result<()> {
    let temporary = directory.join(format!("{name}.tmp"));
    fs::write(
        &temporary,
        serde_json::to_vec_pretty(value).context("serialize coverage accounting")?,
    )
    .context("write coverage accounting")?;
    fs::rename(temporary, directory.join(name)).context("replace coverage accounting")
}

/// The `KIND::shape` slots the case's finalized program reports it contains.
///
/// Read from the runner's own `generation_contract.json`. A missing or
/// malformed sidecar yields `None` rather than an empty list: "the case
/// contains no shape" and "the case's shapes are unknown" are different
/// claims, and only the first is coverage evidence.
fn observed_families(run_root: &Path) -> Option<Vec<String>> {
    let contract = fs::read(run_root.join("generation_contract.json")).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&contract).ok()?;
    let variants = value.get("fragment_variants")?.as_array()?;
    Some(
        variants
            .iter()
            .filter_map(|variant| variant.as_str().map(str::to_owned))
            .collect(),
    )
}

fn terminal_outcome(
    run_root: &Path,
    result: Option<&DiffAnalysisResult>,
    error: Option<&DiffAnalysisError>,
) -> String {
    if let Some(error) = error {
        if error.to_string().contains("PROTOCOL_TIMEOUT:") {
            return "PROTOCOL_TIMEOUT".into();
        }
        if error.timeout_kind().is_some() {
            return "EXECUTION_TIMEOUT".into();
        }
        if error.diff_category() == DiffCategory::ComparisonOracleUnsupported {
            return "CAPABILITY_GAP".into();
        }
        if matches!(
            error.diff_category(),
            DiffCategory::ReductionLimitReached | DiffCategory::ReductionWallClockExceeded
        ) && reduction_evidence_present(run_root)
        {
            return "FIRST_DIFFERENCE".into();
        }
        return error.diff_category().to_string();
    }
    completed_outcome(
        run_root,
        result.is_some_and(|result| {
            result.exception_removal_rounds > 0 || result.write_removal_rounds > 0
        }),
    )
}

fn completed_outcome(run_root: &Path, reduced: bool) -> String {
    if reduction_evidence_present(run_root) {
        return "FIRST_DIFFERENCE".into();
    }
    if reduced {
        return "ANALYSIS_COMPLETED_WITH_REDUCTION".into();
    }
    // A successful reducer may have ended at a clean pass after discarding a
    // difference. The reduction checks above must precede this sidecar read.
    let sidecar = fs::read(run_root.join("comparison_outcome.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
    let schema_version = sidecar
        .as_ref()
        .and_then(|value| value.get("schema_version"))
        .and_then(serde_json::Value::as_u64);
    let outcome = sidecar
        .as_ref()
        .and_then(|value| value.get("outcome"))
        .and_then(serde_json::Value::as_str);
    match (schema_version, outcome) {
        // Post-cutover runner sidecar. The comparison boundary compares the
        // normalized provider observations directly and records a completed
        // provider match without any oracle identity, so a ``MATCHED`` row is
        // a clean terminal outcome just like the retired ``CLEAN_EXACT`` row.
        (Some(2), Some("MATCHED")) => "CLEAN_MATCHED".into(),
        (_, Some("CLEAN_EXACT" | "CLEAN_LEGAL_VARIATION")) => outcome.unwrap().to_owned(),
        _ => "ANALYSIS_COMPLETED_WITHOUT_OUTCOME".into(),
    }
}

