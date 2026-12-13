//! Bind optional fragment features to the selected providers' actual metadata.
//! Persisted facts are replay evidence, never user authorization to bypass a
//! collector or an entry-environment requirement.

use std::collections::BTreeMap;

use riscv_fuzz_plugin_api::{
    ExtendedStateObservationFacts, FragmentSystemEnvironmentFacts, IsaExtensions,
};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_instruction::fragments::{
    FragmentExecutionProfile, FragmentPrivilege, FragmentRandomization, FragmentSystemProfile,
};
use riscv_instruction::{RV32Extensions, RV64Extensions};
use serde::{Deserialize, Serialize};

use crate::{
    GenerationError,
    testcase::{GeneratedTestCase, TestCaseConfig},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct FragmentProviderEvidence {
    #[serde(default)]
    pub strict_multihart_facts_present: bool,
    pub extended_state: Option<ExtendedStateObservationFacts>,
    pub system_environment: Option<FragmentSystemEnvironmentFacts>,
    /// Raw per-instruction mepc/mcause/mtval write events are complete.
    #[serde(default)]
    pub complete_trap_csr_write_events: bool,
    /// The provider-owned handler establishes the declared post-recovery
    /// mepc/mcause/mtval baseline. This claim is independently checked against
    /// the final ELF and raw writes by the differential runtime.
    #[serde(default)]
    pub trap_handler_establishes_recovery_baseline: bool,
    /// Raw handler CSR reads retain their integer destination writebacks.
    /// Runtime binds each `csrr` to final ELF and verifies its value.
    #[serde(default)]
    pub complete_trap_csr_readback_events: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct FragmentProviderContract {
    pub providers: BTreeMap<String, FragmentProviderEvidence>,
    pub common_flen_bits: Option<u16>,
    pub common_fp_status_dirty_at_target_entry: bool,
    pub common_vlen_bits: Option<u32>,
    pub common_elen_bits: Option<u16>,
    pub common_vector_status_dirty_at_target_entry: bool,
    /// True only when every selected provider retains framework trap CSR
    /// writes in its concrete trace.
    #[serde(default)]
    pub common_complete_trap_csr_write_events: bool,
    /// True only when every selected provider declares a handler path that
    /// establishes the canonical S19 recovery baseline. The runtime must
    /// still verify the concrete final ELF and observed event values.
    #[serde(default)]
    pub common_trap_handler_recovery_baseline: bool,
    /// True only when every selected provider's raw trace retains the three
    /// framework-handler CSR readback destinations used to reconstruct the
    /// fault-entry mepc/mcause/mtval values.
    #[serde(default)]
    pub common_complete_trap_csr_readback_events: bool,
    /// Source-backed, provider-by-provider S19 admission report. It records
    /// missing collector/environment capabilities and runtime evidence that
    /// must still be established from the final ELF and raw trace.
    #[serde(default)]
    pub s19_trap_csr_capability: S19TrapCsrCapabilityReport,
    pub system_environment: Option<FragmentSystemEnvironmentFacts>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum S19CapabilityStatus {
    Available,
    NotDeclared,
    ProviderFactsMissing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum S19CapabilityGap {
    ProviderFactsMissing,
    CompleteTrapCsrWriteEvents,
    CompleteTrapCsrReadbackEvents,
    RecoveryBaselineHandler,
    SystemEnvironment,
    ExpectedTrapEnvironment,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct S19TrapCsrProviderCapability {
    pub provider_id: String,
    pub trap_csr_write_events: Option<S19CapabilityStatus>,
    pub trap_csr_entry_readbacks: Option<S19CapabilityStatus>,
    pub recovery_baseline_handler: Option<S19CapabilityStatus>,
    pub system_environment: Option<S19CapabilityStatus>,
    pub expected_trap_environment: Option<S19CapabilityStatus>,
    pub positive_budget_capable: bool,
    pub missing_items: Vec<S19CapabilityGap>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct S19TrapCsrCapabilityReport {
    pub schema_version: u32,
    pub providers: BTreeMap<String, S19TrapCsrProviderCapability>,
    pub positive_budget_capable: bool,
    /// Mandatory runtime checks even when static provider facts are present;
    /// declarations alone never upgrade S19 to admitted.
    pub required_runtime_evidence: Vec<String>,
}

fn s19_capability_status(facts_present: bool, declared: bool) -> S19CapabilityStatus {
    if !facts_present {
        S19CapabilityStatus::ProviderFactsMissing
    } else if declared {
        S19CapabilityStatus::Available
    } else {
        S19CapabilityStatus::NotDeclared
    }
}

fn s19_capability_report(
    providers: &BTreeMap<String, FragmentProviderEvidence>,
) -> S19TrapCsrCapabilityReport {
    let mut report = S19TrapCsrCapabilityReport {
        schema_version: 1,
        positive_budget_capable: !providers.is_empty(),
        required_runtime_evidence: vec![
            "final_elf_handler_read_sites_bound_to_mepc_mcause_mtval".into(),
            "raw_fault_entry_readback_values_match_fault_pc_cause_and_tval".into(),
            "final_elf_resume_and_zero_baseline_writes_observed_before_mret".into(),
            "no_trap_csr_write_after_recovery_through_done".into(),
        ],
        ..S19TrapCsrCapabilityReport::default()
    };
    for (provider_id, provider) in providers {
        let facts_present = provider.strict_multihart_facts_present;
        let trap_csr_write_events =
            s19_capability_status(facts_present, provider.complete_trap_csr_write_events);
        let trap_csr_entry_readbacks =
            s19_capability_status(facts_present, provider.complete_trap_csr_readback_events);
        let recovery_baseline_handler = s19_capability_status(
            facts_present,
            provider.trap_handler_establishes_recovery_baseline,
        );
        let system_environment_declared = provider.system_environment.as_ref().is_some_and(|facts| {
            facts.complete_architectural_effects
                && facts.handler_effects_visible
                && facts.environment_restore
                && facts.architectural_memory_address_domain.is_some()
        });
        let system_environment =
            s19_capability_status(facts_present, system_environment_declared);
        let expected_trap_environment = provider.system_environment.as_ref().map(|facts| {
            let expected_trap = serde_json::from_str::<FragmentSystemProfile>(&facts.profile_json)
                .ok()
                .is_some_and(|profile| profile.expected_trap.is_some());
            s19_capability_status(
                true,
                facts.expected_trap_trace && expected_trap && facts.handler_effects_visible,
            )
        });
        let mut missing_items = Vec::new();
        if !facts_present {
            missing_items.push(S19CapabilityGap::ProviderFactsMissing);
        }
        if !provider.complete_trap_csr_write_events {
            missing_items.push(S19CapabilityGap::CompleteTrapCsrWriteEvents);
        }
        if !provider.complete_trap_csr_readback_events {
            missing_items.push(S19CapabilityGap::CompleteTrapCsrReadbackEvents);
        }
        if !provider.trap_handler_establishes_recovery_baseline {
            missing_items.push(S19CapabilityGap::RecoveryBaselineHandler);
        }
        if !system_environment_declared {
            missing_items.push(S19CapabilityGap::SystemEnvironment);
        }
        let has_expected_trap = provider.system_environment.as_ref().is_some_and(|facts| {
            facts.expected_trap_trace
                && facts.handler_effects_visible
                && serde_json::from_str::<FragmentSystemProfile>(&facts.profile_json)
                    .ok()
                    .is_some_and(|profile| profile.expected_trap.is_some())
        });
        if !has_expected_trap {
            missing_items.push(S19CapabilityGap::ExpectedTrapEnvironment);
        }
        let positive_budget_capable = missing_items.is_empty();
        report.positive_budget_capable &= positive_budget_capable;
        report.providers.insert(
            provider_id.clone(),
            S19TrapCsrProviderCapability {
                provider_id: provider_id.clone(),
                trap_csr_write_events: Some(trap_csr_write_events),
                trap_csr_entry_readbacks: Some(trap_csr_entry_readbacks),
                recovery_baseline_handler: Some(recovery_baseline_handler),
                system_environment: Some(system_environment),
                expected_trap_environment,
                positive_budget_capable,
                missing_items,
            },
        );
    }
    report
}

fn unavailable(details: impl Into<String>) -> GenerationError {
    GenerationError::ComparisonOracleUnsupported {
        details: details.into(),
    }
}

fn isa_flen(extensions: &IsaExtensions) -> Option<u16> {
    if extensions.contains_rv32(RV32Extensions::Q) || extensions.contains_rv64(RV64Extensions::Q) {
        Some(128)
    } else if extensions.contains_rv32(RV32Extensions::D)
        || extensions.contains_rv64(RV64Extensions::D)
    {
        Some(64)
    } else if extensions.contains_rv32(RV32Extensions::F)
        || extensions.contains_rv64(RV64Extensions::F)
    {
        Some(32)
    } else {
        None
    }
}

/// Derive the common scalar FP observation width from the final execution ISA
/// and every selected provider's collector facts. In particular, Q only
/// establishes FLEN=128 when providers attest that they observe full FP
/// register and CSR writes and that the observed width follows the selected
/// ISA rather than the provider's maximum width.
fn common_flen_bits(
    extensions: &IsaExtensions,
    providers: &BTreeMap<String, FragmentProviderEvidence>,
) -> Option<u16> {
    let has_zicsr = extensions.contains_rv32(RV32Extensions::Zicsr)
        || extensions.contains_rv64(RV64Extensions::Zicsr);
    let flen = isa_flen(extensions).filter(|bits| matches!(bits, 32 | 64 | 128))?;
    if !has_zicsr || providers.is_empty() {
        return None;
    }
    providers
        .values()
        .all(|provider| {
            provider.extended_state.as_ref().is_some_and(|facts| {
                facts.complete_fp_register_writes
                    && facts.complete_fp_csr_writes
                    && facts.fp_width_from_isa
                    && facts.fp_state_enabled_at_target_entry
                    && facts.fp_status_dirty_at_target_entry
            })
        })
        .then_some(flen)
}

fn environment_geometry(profile: &FragmentSystemProfile) -> FragmentSystemProfile {
    let mut geometry = profile.clone();
    // This is an intersection-derived observation capability, not part of
    // the provider's address/privilege geometry.
    geometry.trap_csr_baseline_observable = false;
    if let Some(slot) = &mut geometry.code_slot {
        slot.versions.clear();
    }
    geometry
}

/// Public so coverage scheduling and ordinary generation use the same actual
/// provider intersection. At least one provider must be loaded; the resulting
/// evidence is consumed directly when deriving the templates this request can
/// safely execute. No per-scenario allow/deny map is stored.
pub fn provider_contract_for_impls(
    impls: &[String],
    extensions: &IsaExtensions,
) -> Result<FragmentProviderContract, GenerationError> {
    if impls.is_empty() {
        return Err(unavailable(
            "optional fragment binding has no selected provider",
        ));
    }
    let manager = PluginManager::try_global().map_err(unavailable)?;
    let mut contract = FragmentProviderContract::default();
    for provider in impls {
        let plugin = manager
            .try_plugin(provider)
            .ok_or_else(|| unavailable(format!("fragment provider `{provider}` is unavailable")))?;
        let facts = plugin.metadata().strict_multihart_facts.as_ref();
        if facts.is_some_and(|facts| !facts.is_well_formed()) {
            return Err(unavailable(format!(
                "fragment provider `{provider}` has malformed platform facts"
            )));
        }
        contract.providers.insert(
            provider.clone(),
            FragmentProviderEvidence {
                strict_multihart_facts_present: facts.is_some(),
                extended_state: facts.and_then(|facts| facts.extended_state.clone()),
                system_environment: facts.and_then(|facts| facts.system_environment.clone()),
                complete_trap_csr_write_events: facts
                    .is_some_and(|facts| facts.complete_trap_csr_write_events),
                trap_handler_establishes_recovery_baseline: facts
                    .is_some_and(|facts| facts.trap_handler_establishes_recovery_baseline),
                complete_trap_csr_readback_events: facts
                    .is_some_and(|facts| facts.complete_trap_csr_readback_events),
            },
        );
    }
    contract.common_complete_trap_csr_write_events = !contract.providers.is_empty()
        && contract
            .providers
            .values()
            .all(|provider| provider.complete_trap_csr_write_events);
    contract.common_trap_handler_recovery_baseline = !contract.providers.is_empty()
        && contract
            .providers
            .values()
            .all(|provider| provider.trap_handler_establishes_recovery_baseline);
    contract.common_complete_trap_csr_readback_events = !contract.providers.is_empty()
        && contract
            .providers
            .values()
            .all(|provider| provider.complete_trap_csr_readback_events);
    contract.common_flen_bits = common_flen_bits(extensions, &contract.providers);
    contract.common_fp_status_dirty_at_target_entry = !contract.providers.is_empty()
        && contract.providers.values().all(|provider| {
            provider
                .extended_state
                .as_ref()
                .is_some_and(|facts| facts.fp_status_dirty_at_target_entry)
        });
    let has_zicsr = extensions.contains_rv32(RV32Extensions::Zicsr)
        || extensions.contains_rv64(RV64Extensions::Zicsr);
    let mut geometry = None;
    let complete_vector = has_zicsr
        && extensions.has_enabled_vector()
        && contract.providers.values().all(|provider| {
            let Some(facts) = provider.extended_state.as_ref() else {
                return false;
            };
            if !(facts.complete_vector_register_writes
                && facts.complete_vector_csr_writes
                && facts.vector_state_enabled_at_target_entry
                && facts.vector_status_dirty_at_target_entry)
            {
                return false;
            }
            let (Some(vlen), Some(elen)) =
                (facts.vector_width_bits, facts.vector_element_width_bits)
            else {
                return false;
            };
            if !vlen.is_power_of_two()
                || !(128..=4096).contains(&vlen)
                || !elen.is_power_of_two()
                || elen < 32
                || u32::from(elen) > vlen
            {
                return false;
            }
            let current = (vlen, elen);
            if geometry.is_some_and(|expected| expected != current) {
                return false;
            }
            geometry = Some(current);
            true
        });
    if complete_vector {
        (contract.common_vlen_bits, contract.common_elen_bits) = geometry
            .map(|(vlen, elen)| (Some(vlen), Some(elen)))
            .unwrap_or_default();
        contract.common_vector_status_dirty_at_target_entry = true;
    }
    let mut system: Option<FragmentSystemEnvironmentFacts> = None;
    let mut common_profile: Option<FragmentSystemProfile> = None;
    let complete_system = contract.providers.iter().all(|(provider_id, provider)| {
        let Some(facts) = provider.system_environment.as_ref() else {
            return false;
        };
        if !(facts.complete_architectural_effects
            && facts.handler_effects_visible
            && facts.environment_restore)
            || facts.architectural_memory_address_domain.is_none()
        {
            return false;
        }
        let Ok(provided) = serde_json::from_str::<FragmentSystemProfile>(&facts.profile_json)
        else {
            return false;
        };
        let provided = environment_geometry(&provided);
        let Some(strict) = manager
            .try_plugin(provider_id)
            .and_then(|plugin| plugin.metadata().strict_multihart_facts.clone())
        else {
            return false;
        };
        let privilege_ok = match provided.entry_privilege {
            FragmentPrivilege::Machine => {
                strict.machine_mode_at_target_entry == Some(true)
                    && strict.machine_interrupts_disabled_at_target_entry == Some(true)
            }
            FragmentPrivilege::Supervisor => {
                strict.machine_mode_at_target_entry == Some(false)
                    && facts.supervisor_mode_at_target_entry
                    && facts.supervisor_interrupts_disabled_at_target_entry
                    && facts.fixed_satp_at_target_entry.is_some()
                    && facts.fixed_satp_at_target_entry == provided.fixed_satp
            }
        };
        if !privilege_ok
            || !provided.stable_control_path
            || !provided.implicit_memory_writes_disabled
            || common_profile
                .as_ref()
                .is_some_and(|expected| expected != &provided)
        {
            return false;
        }
        common_profile = Some(provided);
        if let Some(common) = &mut system {
            common.dynamic_code_retirement &= facts.dynamic_code_retirement;
            common.expected_trap_trace &= facts.expected_trap_trace;
            // Different collector address domains are usable only because
            // each provider retains its explicit witness for runtime checking.
            if common.architectural_memory_address_domain
                != facts.architectural_memory_address_domain
            {
                common.architectural_memory_address_domain = None;
            }
        } else {
            system = Some(facts.clone());
        }
        true
    });
    if complete_system {
        let mut facts = system.expect("nonempty provider intersection");
        let mut provided = common_profile.expect("validated system profile");
        provided.trap_csr_baseline_observable = provided.expected_trap.is_some()
            && contract.common_complete_trap_csr_write_events
            && contract.common_complete_trap_csr_readback_events
            && contract.common_trap_handler_recovery_baseline;
        facts.profile_json = serde_json::to_string(&provided).map_err(|error| {
            unavailable(format!(
                "cannot persist provider system environment: {error}"
            ))
        })?;
        contract.system_environment = Some(facts);
    }
    contract.s19_trap_csr_capability = s19_capability_report(&contract.providers);
    Ok(contract)
}

/// Refresh generation from current plugins and bind exact common widths. A
/// caller cannot manufacture optional facts by editing the persisted field.
pub fn bind_fragment_provider_contract(
    impls: &[String],
    extensions: &IsaExtensions,
    config: &mut TestCaseConfig,
) -> Result<(), GenerationError> {
    let contract = provider_contract_for_impls(impls, extensions)?;
    if config
        .fragment_provider_contract
        .as_ref()
        .is_some_and(|persisted| persisted != &contract)
    {
        return Err(unavailable(
            "persisted fragment provider facts differ from the currently selected providers/ISA",
        ));
    }
    let requested = &config.fragment_execution_profile;
    if (requested.fp_state_available
        || requested.fp_register_effects
        || requested.fp_status_dirty_at_entry
        || requested.flen_bits.is_some())
        && (contract.common_flen_bits.is_none()
            || !contract.common_fp_status_dirty_at_target_entry
            || requested
                .flen_bits
                .is_some_and(|bits| Some(bits) != contract.common_flen_bits))
    {
        return Err(unavailable(
            "requested FP fragment state is not available from the selected ISA/provider intersection (common FLEN 32/64/128, enabled FS=Dirty at target entry, and complete F/FP-CSR writes are required)",
        ));
    }
    if (requested.vector_state_available
        || requested.vector_register_effects
        || requested.vector_status_dirty_at_entry
        || requested.vlen_bits.is_some()
        || requested.elen_bits.is_some())
        && (contract.common_vlen_bits.is_none()
            || !contract.common_vector_status_dirty_at_target_entry
            || requested
                .vlen_bits
                .is_some_and(|bits| Some(bits) != contract.common_vlen_bits)
            || requested
                .elen_bits
                .is_some_and(|bits| Some(bits) != contract.common_elen_bits))
    {
        return Err(unavailable(
            "requested Vector fragment state is not available from the selected ISA/provider intersection (common VLEN/ELEN, VS=Dirty at target entry, and complete vector/CSR writes are required)",
        ));
    }
    if let Some(requested) = requested.system.as_ref() {
        let facts = contract.system_environment.as_ref().ok_or_else(|| {
            unavailable("requested system fragments have no provider-bound entry environment")
        })?;
        let provided: FragmentSystemProfile = serde_json::from_str(&facts.profile_json)
            .map_err(|error| unavailable(format!("provider system profile is invalid: {error}")))?;
        if environment_geometry(&provided) != environment_geometry(requested) {
            return Err(unavailable(
                "requested system bindings differ from the providers' actual fixed entry environment",
            ));
        }
        let expected_trap_baseline = requested.expected_trap.is_some()
            && contract.common_complete_trap_csr_write_events
            && contract.common_complete_trap_csr_readback_events
            && contract.common_trap_handler_recovery_baseline;
        if requested.trap_csr_baseline_observable != expected_trap_baseline {
            return Err(unavailable(
                "requested system trap-CSR baseline capability differs from the selected providers' raw trap-CSR writes, handler CSR readbacks, and declared recovery handlers",
            ));
        }
    }
    if let Some(facts) = &contract.system_environment {
        let mut provided: FragmentSystemProfile = serde_json::from_str(&facts.profile_json)
            .map_err(|error| unavailable(format!("provider system profile is invalid: {error}")))?;
        if let Some(slot) = &mut provided.code_slot {
            let body_length = crate::fragment_request::body_length_for_config(config);
            let randomized_request = config.fragment_randomization == FragmentRandomization::On
                && body_length.max > 0;
            let persisted_versions = config
                .fragment_execution_profile
                .system
                .as_ref()
                .and_then(|system| system.code_slot.as_ref())
                .map(|slot| &slot.versions)
                .filter(|versions| !versions.is_empty());
            slot.versions = if randomized_request {
                if let Some(persisted_versions) = persisted_versions {
                    let sources = persisted_versions
                        .iter()
                        .map(|version| version.instructions.clone())
                        .collect::<Vec<_>>();
                    let rebuilt =
                        riscv_fuzz_toolchain::reassemble_fragment_code_versions_from_sources(
                            &sources,
                            extensions,
                        )
                        .map_err(|error| {
                            unavailable(format!(
                                "persisted randomized S17 source artifacts cannot be reassembled: {error}"
                            ))
                        })?;
                    if &rebuilt != persisted_versions {
                        return Err(unavailable(
                            "persisted randomized S17 artifacts differ from independent source reassembly",
                        ));
                    }
                    rebuilt
                } else {
                    return Err(unavailable(
                        "positive-budget randomized S17 request has no persisted randomized code-version artifacts",
                    ));
                }
            } else {
                let (registers, _, _) =
                    crate::fragment_request::register_roles_for_testcase(config)?;
                riscv_fuzz_toolchain::assemble_fragment_code_versions_for_size(
                    registers,
                    slot.old_immediate,
                    slot.new_immediate,
                    slot.size_bytes,
                    extensions,
                )
                .map_err(|error| {
                    unavailable(format!(
                        "independent S17 code artifacts unavailable: {error}"
                    ))
                })?
            };
            if let Some(requested) = config
                .fragment_execution_profile
                .system
                .as_ref()
                .and_then(|system| system.code_slot.as_ref())
                && !requested.versions.is_empty()
                && requested.versions != slot.versions
            {
                return Err(unavailable(
                    "persisted S17 assembler artifacts differ from the current independently assembled bound instructions",
                ));
            }
        }
        config.fragment_execution_profile.system = Some(provided);
    }
    if let Some(vlen) = contract.common_vlen_bits {
        config.random_config.vector_execution_config.vlen_bits = vlen;
    }
    config.fragment_provider_contract = Some(contract);
    Ok(())
}

/// Overlay only bound facts. Any unbound caller collector flags are cleared.
pub(crate) fn apply_bound_profile(config: &TestCaseConfig, profile: &mut FragmentExecutionProfile) {
    let contract = config.fragment_provider_contract.as_ref();
    profile.flen_bits = contract.and_then(|contract| contract.common_flen_bits);
    profile.fp_state_available = profile.flen_bits.is_some();
    profile.fp_register_effects = profile.fp_state_available;
    profile.fp_status_dirty_at_entry = contract.is_some_and(|contract| {
        contract.common_fp_status_dirty_at_target_entry && contract.common_flen_bits.is_some()
    });
    profile.vlen_bits = contract.and_then(|contract| contract.common_vlen_bits);
    profile.elen_bits = contract.and_then(|contract| contract.common_elen_bits);
    profile.vector_state_available = profile.vlen_bits.is_some() && profile.elen_bits.is_some();
    profile.vector_register_effects = profile.vector_state_available;
    profile.vector_status_dirty_at_entry = contract.is_some_and(|contract| {
        contract.common_vector_status_dirty_at_target_entry
            && contract.common_vlen_bits.is_some()
            && contract.common_elen_bits.is_some()
    });
    profile.csr_effects = profile.fp_state_available
        || profile.vector_state_available
        || contract.is_some_and(|contract| contract.system_environment.is_some());
    profile.system = contract
        .and_then(|contract| contract.system_environment.as_ref())
        .and_then(|facts| serde_json::from_str::<FragmentSystemProfile>(&facts.profile_json).ok())
        .and_then(|provided| {
            config
                .fragment_execution_profile
                .system
                .as_ref()
                .filter(|prepared| {
                    environment_geometry(prepared) == environment_geometry(&provided)
                })
                .cloned()
        });
    if profile.system.is_some() {
        profile.architectural_byte_effects = true;
        if profile
            .system
            .as_ref()
            .is_some_and(|system| system.sv39.is_some())
        {
            profile.page_bytes = Some(4096);
        }
        if let (Some(system), Some(facts)) = (
            profile.system.as_ref(),
            contract.and_then(|contract| contract.system_environment.as_ref()),
        ) && system.entry_privilege == FragmentPrivilege::Supervisor
        {
            profile.interrupts_disabled = facts.supervisor_interrupts_disabled_at_target_entry;
        }
    }
}

/// Replay must rederive provider metadata before trusting persisted widths or
/// optional environments. Legacy CORE inputs with no optional contract stay
/// admissible; any optional promise requires a bound contract.
pub fn validate_fragment_provider_contract(
    testcase: &GeneratedTestCase,
    impls: &[String],
) -> Result<(), GenerationError> {
    let Some(persisted) = testcase.config.fragment_provider_contract.as_ref() else {
        if testcase.config.fragment_execution_profile.system.is_some()
            || testcase.config.fragment_execution_profile.admits_fp()
            || testcase.config.fragment_execution_profile.admits_vector()
        {
            return Err(unavailable(
                "optional fragment profile has no provider-bound persisted evidence",
            ));
        }
        return Ok(());
    };
    let current = provider_contract_for_impls(impls, &testcase.extensions)?;
    if persisted != &current {
        return Err(unavailable(
            "fragment replay provider facts/widths differ from the generation contract",
        ));
    }
    if let Some(requested) = testcase.config.fragment_execution_profile.system.as_ref() {
        let facts = current.system_environment.as_ref().ok_or_else(|| {
            unavailable("persisted system profile lacks current provider entry facts")
        })?;
        let provided: FragmentSystemProfile = serde_json::from_str(&facts.profile_json)
            .map_err(|error| unavailable(format!("provider system profile is invalid: {error}")))?;
        if environment_geometry(requested) != provided {
            return Err(unavailable(
                "persisted system addresses/privilege/root/handler hooks differ from the provider-owned environment",
            ));
        }
    } else if current.system_environment.is_some() {
        return Err(unavailable(
            "persisted provider system environment has no bound executable testcase profile",
        ));
    }
    Ok(())
}
