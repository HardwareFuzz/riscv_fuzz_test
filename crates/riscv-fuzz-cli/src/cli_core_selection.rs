use riscv_fuzz_config::{ValidationError, validate_core_runtime_requirements};
use riscv_fuzz_plugin_api::CoverageMode;
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::testcase::TestCaseConfig;

/// Cores that can execute the complete requested workload, together with
/// per-core reasons for rejecting the rest.  Diff and diff-against-Spike use
/// the same gate so a dual-hart run cannot accidentally skip a capability
/// check that a single-hart run performs.
#[derive(Debug)]
pub(crate) struct CoreSelectionResult {
    pub(crate) compatible_cores: Vec<String>,
    pub(crate) rejected_cores: Vec<(String, String)>,
}

pub(crate) fn select_compatible_cores(
    plugin_manager: &PluginManager,
    cores: &[String],
    testcase_config: &TestCaseConfig,
    coverage_mode: CoverageMode,
) -> CoreSelectionResult {
    let mut compatible_cores = Vec::new();
    let mut rejected_cores = Vec::new();

    for core_ref in cores {
        let plugin = match plugin_manager.plugin(core_ref) {
            Ok(plugin) => plugin,
            Err(_) => {
                rejected_cores.push((
                    core_ref.clone(),
                    ValidationError::CoreNotDiscovered {
                        core: core_ref.clone(),
                    }
                    .to_string(),
                ));
                continue;
            }
        };

        match validate_core_runtime_requirements(
            core_ref,
            plugin.metadata(),
            testcase_config.isa_base,
            testcase_config.hart_count(),
            testcase_config.unaligned_access_required,
            testcase_config.float_extension,
            coverage_mode,
            testcase_config
                .multicore_sync_config()
                .and_then(|sync| sync.lr_sc_reservation_set_strategy),
        ) {
            Ok(()) => compatible_cores.push(core_ref.clone()),
            Err(ValidationError::CoreIncompatibleWithWorkload { reason, .. }) => {
                rejected_cores.push((core_ref.clone(), reason));
            }
            Err(err) => rejected_cores.push((core_ref.clone(), err.to_string())),
        }
    }

    CoreSelectionResult {
        compatible_cores,
        rejected_cores,
    }
}

pub(crate) fn format_rejected_cores(rejected_cores: &[(String, String)]) -> String {
    rejected_cores
        .iter()
        .map(|(core_ref, reason)| format!("{core_ref}: {reason}"))
        .collect::<Vec<_>>()
        .join("; ")
}
