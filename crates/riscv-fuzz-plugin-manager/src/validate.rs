use riscv_fuzz_plugin_api::{ExecuteRequest, RiscvCorePlugin};

use crate::error::CapabilityError;

pub(crate) fn validate_execute_request_metadata(
    plugin: &dyn RiscvCorePlugin,
    core_id: &str,
    request: &ExecuteRequest<'_>,
) -> Result<(), CapabilityError> {
    let profile = plugin.metadata().isa_profiles.for_isa(request.isa_base);
    if !profile.supported {
        return Err(CapabilityError::UnsupportedIsaBase {
            core_id: core_id.to_owned(),
            isa_base: request.isa_base,
        });
    }
    let hart_count = request.effective_hart_count();
    if hart_count as u32 > profile.effective_max_hart_count() {
        return Err(CapabilityError::UnsupportedHartCount {
            core_id: core_id.to_owned(),
            isa_base: request.isa_base,
            hart_count,
        });
    }
    // Alignment behavior and optional coverage availability are observations
    // of provider execution. Do not reject a testcase from profile metadata
    // before the selected implementation gets a chance to run it.
    profile
        .resolve_extensions(request.extension_override, request.float_mode_override)
        .map_err(|message| CapabilityError::InvalidRequest {
            core_id: core_id.to_owned(),
            message,
        })?;
    Ok(())
}

