//! Provider platform facts used by the multi-hart generation route.
//!
//! These facts come from the selected providers' declared ISA profiles.  They
//! are *inputs* to generation, not a result oracle: the generator uses them to
//! decide which protocol templates the platform can actually execute, and a
//! missing declaration makes the affected protocol unavailable instead of
//! being guessed from a provider name or a default value.
//!
//! The same helper feeds the generation route and the coverage manifest so the
//! admitted protocol domain cannot diverge between the two.

use riscv_fuzz_plugin_api::ISABase;
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::atomic_pma::ExactAtomicPmaEligibility;

/// Atomic-PMA eligibility shared by both providers of a differential pair.
///
/// A width counts only when every provider declares it, and any provider that
/// omits a well-formed declaration makes the whole atomic domain unavailable.
pub fn provider_pair_atomic_pma_eligibility(
    manager: &PluginManager,
    providers: &[String],
    isa: ISABase,
) -> ExactAtomicPmaEligibility {
    if providers.is_empty() {
        return ExactAtomicPmaEligibility::disabled();
    }
    let mut widths_bytes = vec![1, 2, 4, 8];
    let mut supports_lrsc = true;
    let mut supports_cas = true;
    let mut common_ram_ranges: Option<Vec<(u64, u64)>> = None;
    for provider in providers {
        let Some(declaration) = manager.try_plugin(provider).and_then(|plugin| {
            plugin
                .metadata()
                .isa_profiles
                .for_isa(isa)
                .sync_atomic_pma
                .as_ref()
                .filter(|declaration| declaration.is_well_formed())
        }) else {
            return ExactAtomicPmaEligibility::disabled();
        };
        widths_bytes.retain(|width| declaration.widths_bytes.contains(width));
        supports_lrsc &= declaration.supports_lrsc;
        supports_cas &= declaration.supports_cas;
        common_ram_ranges = Some(match common_ram_ranges.take() {
            None => declaration.ram_ranges.clone(),
            Some(existing) => existing
                .iter()
                .flat_map(|&(left_start, left_end)| {
                    declaration
                        .ram_ranges
                        .iter()
                        .filter_map(move |&(right_start, right_end)| {
                            let start = left_start.max(right_start);
                            let end = left_end.min(right_end);
                            (start < end).then_some((start, end))
                        })
                })
                .collect(),
        });
    }
    // Atomic PMA eligibility is width-specific.  Requiring W here silently
    // discards valid Zabha-only B/H domains and RV64 D-only domains; the
    // testcase selector applies the ISA/scenario width restriction later.
    if widths_bytes.is_empty() || common_ram_ranges.is_none_or(|ranges| ranges.is_empty()) {
        return ExactAtomicPmaEligibility::disabled();
    }
    ExactAtomicPmaEligibility {
        enabled: true,
        widths_bytes,
        supports_lrsc,
        supports_cas,
    }
}
