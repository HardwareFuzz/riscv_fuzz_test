use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use riscv_fuzz_plugin_api::{
    ConfigError, CorePluginMetadata, ExecuteRequest, ExecutionOutput, ISABase, InstructionEvent,
    IsaExecutionProfile, IsaExtensions, OwnedExecuteRequest, PerHartTypedSequences,
    PluginDoctorReport, PreparedExecution, RiscvCorePlugin, StreamingCollector,
};

use crate::{
    error::{CapabilityError, ExecutionError, LookupError},
    registry::{PluginDiscoveryReport, PluginRegistry, RegisteredPlugin, plugin_discovery_report},
    validate::validate_execute_request_metadata,
};

static GLOBAL_PLUGIN_MANAGER: OnceLock<Result<PluginManager, String>> = OnceLock::new();

#[derive(Clone)]
pub struct PluginManager {
    registry: Arc<PluginRegistry>,
}

#[derive(Clone, Copy)]
pub struct LoadedPlugin<'a> {
    core_id: &'a str,
    plugin: &'a dyn RiscvCorePlugin,
}

impl PluginManager {
    pub fn discover() -> PluginDiscoveryReport {
        plugin_discovery_report()
    }

    pub fn load() -> Result<Self, String> {
        Self::from_discovery(Self::discover())
    }

    pub fn from_discovery(discovery: PluginDiscoveryReport) -> Result<Self, String> {
        let registry = PluginRegistry::load(discovery)?;
        Ok(Self {
            registry: Arc::new(registry),
        })
    }

    pub fn try_global() -> Result<&'static Self, String> {
        GLOBAL_PLUGIN_MANAGER
            .get_or_init(Self::load)
            .as_ref()
            .map_err(Clone::clone)
    }

    pub fn global() -> &'static Self {
        Self::try_global().unwrap_or_else(|error| {
            panic!("failed to initialize RISC-V plugin manager: {error}");
        })
    }

    pub fn discovery_report(&self) -> &PluginDiscoveryReport {
        self.registry.discovery_report()
    }

    pub fn registered_impls(&self) -> Vec<String> {
        self.registry.registered_impls()
    }

    pub fn registered_plugins(&self) -> Vec<RegisteredPlugin> {
        self.registry.registered_plugins()
    }

    pub fn try_plugin(&self, core_id: impl AsRef<str>) -> Option<LoadedPlugin<'_>> {
        self.registry
            .try_plugin(core_id.as_ref())
            .map(LoadedPlugin::new)
    }

    pub fn plugin(&self, core_id: impl AsRef<str>) -> Result<LoadedPlugin<'_>, LookupError> {
        let plugin = self.registry.plugin(core_id.as_ref())?;
        Ok(LoadedPlugin::new(plugin))
    }

    pub fn normalize_impls<I>(impls: I) -> Vec<String>
    where
        I: IntoIterator<Item = String>,
    {
        normalize_impls_inner(impls)
    }

    pub fn supported_impls_for_isa(&self, isa_base: ISABase) -> Vec<String> {
        self.registered_impls()
            .into_iter()
            .filter(|impl_ref| self.supports_isa_base(impl_ref, isa_base))
            .collect()
    }

    pub fn filter_impls_by_unaligned_access_requirement(
        &self,
        impls: &[String],
        requirement: Option<bool>,
        overrides: &HashMap<String, bool>,
    ) -> Vec<String> {
        requirement.map_or_else(
            || impls.to_vec(),
            |required| {
                impls
                    .iter()
                    .filter(|impl_ref| {
                        self.supported_unaligned_access_modes_with_overrides(impl_ref, overrides)
                            .contains(&required)
                    })
                    .cloned()
                    .collect()
            },
        )
    }

    pub fn extensions_for_impls(&self, impls: &[String], isa_base: ISABase) -> IsaExtensions {
        if impls.is_empty() {
            return empty_extensions(isa_base);
        }

        let mut intersection = self
            .loaded_plugin_or_panic(&impls[0])
            .metadata()
            .isa_profiles
            .for_isa(isa_base)
            .extensions
            .clone();

        for impl_ref in &impls[1..] {
            let ext = self
                .loaded_plugin_or_panic(impl_ref)
                .metadata()
                .isa_profiles
                .for_isa(isa_base)
                .extensions
                .clone();
            match (&mut intersection, ext) {
                (IsaExtensions::Rv32(current), IsaExtensions::Rv32(other)) => {
                    current.retain(|extension| other.contains(extension));
                }
                (IsaExtensions::Rv64(current), IsaExtensions::Rv64(other)) => {
                    current.retain(|extension| other.contains(extension));
                }
                _ => unreachable!("extension ISA mismatch for supported core"),
            }
        }

        intersection
    }

    pub fn min_program_mem_size(&self, impls: &[String]) -> Option<u64> {
        impls
            .iter()
            .map(|impl_ref| {
                let (start, end) = self.program_mem_range(impl_ref);
                end - start
            })
            .min()
    }

    /// Non-panicking form of [`Self::min_program_mem_size`].
    ///
    /// Returns `None` when the provider list is empty or any requested
    /// provider has no loaded plugin.  Callers that derive a configuration
    /// from provider metadata use this so an unknown provider id is reported
    /// as an input error instead of aborting the process.
    pub fn try_min_program_mem_size(&self, impls: &[String]) -> Option<u64> {
        if impls.is_empty() {
            return None;
        }
        let mut minimum: Option<u64> = None;
        for impl_ref in impls {
            let plugin = self.plugin(impl_ref).ok()?;
            let (start, end) = plugin.program_mem_range();
            let size = end.checked_sub(start)?;
            minimum = Some(match minimum {
                Some(current) => current.min(size),
                None => size,
            });
        }
        minimum
    }

    pub fn isa_profile(&self, core_id: impl AsRef<str>, isa_base: ISABase) -> IsaExecutionProfile {
        self.loaded_plugin_or_panic(core_id).isa_profile(isa_base)
    }

    pub fn supports_isa_base(&self, core_id: impl AsRef<str>, isa_base: ISABase) -> bool {
        self.isa_profile(core_id, isa_base).supported
    }

    pub fn supports_dual_hart(&self, core_id: impl AsRef<str>, isa_base: ISABase) -> bool {
        self.loaded_plugin_or_panic(core_id)
            .supports_dual_hart(isa_base)
    }

    pub fn max_hart_count(&self, core_id: impl AsRef<str>, isa_base: ISABase) -> u32 {
        self.loaded_plugin_or_panic(core_id)
            .max_hart_count(isa_base)
    }

    pub fn program_mem_range(&self, core_id: impl AsRef<str>) -> (u64, u64) {
        self.loaded_plugin_or_panic(core_id).program_mem_range()
    }

    /// Non-panicking variant used by generation/validation paths that must
    /// report a clear error for an unknown or unloaded provider instead of
    /// aborting the process.
    pub fn try_program_mem_range(&self, core_id: impl AsRef<str>) -> Option<(u64, u64)> {
        self.try_plugin(core_id)
            .map(|plugin| plugin.program_mem_range())
    }

    pub fn supported_unaligned_access_modes_with_overrides(
        &self,
        core_id: impl AsRef<str>,
        overrides: &HashMap<String, bool>,
    ) -> Vec<bool> {
        self.loaded_plugin_or_panic(core_id)
            .supported_unaligned_access_modes_with_overrides(overrides)
    }

    fn validate_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
    ) -> Result<(), ExecutionError> {
        self.plugin(core_id.as_ref())?
            .validate_with_request(request)
    }

    pub async fn validate_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
    ) -> Result<(), ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request
                .with_borrowed(|request| manager.validate_with_request_blocking(&core_id, request))
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    fn execute_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
    ) -> Result<ExecutionOutput, ExecutionError> {
        self.plugin(core_id.as_ref())?.execute_with_request(request)
    }

    pub async fn execute_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
    ) -> Result<ExecutionOutput, ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request
                .with_borrowed(|request| manager.execute_with_request_blocking(&core_id, request))
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    fn execute_buffered_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
    ) -> Result<ExecutionOutput, ExecutionError> {
        self.plugin(core_id.as_ref())?
            .execute_buffered_with_request(request)
    }

    /// Run the plugin's buffered execution path without consuming its live
    /// instruction stream.
    ///
    /// Normal execution intentionally uses streaming so callers can stop at a
    /// localized mismatch. Termination-only audits use this path instead: they
    /// need the simulator to reach its own exit even when an intermediate live
    /// trace snapshot cannot be merged into a differential execution log.
    pub async fn execute_buffered_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
    ) -> Result<ExecutionOutput, ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request.with_borrowed(|request| {
                manager.execute_buffered_with_request_blocking(&core_id, request)
            })
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    fn execute_streaming_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<(), ExecutionError> {
        self.plugin(core_id.as_ref())?
            .execute_streaming_with_request(request, emit)
    }

    fn execute_prepared_streaming_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<(), ExecutionError> {
        self.plugin(core_id.as_ref())?
            .execute_prepared_streaming_with_request(request, prepared, emit)
    }

    pub async fn execute_streaming_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
        mut emit: impl FnMut(InstructionEvent) -> bool + Send + 'static,
    ) -> Result<(), ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request.with_borrowed(|request| {
                manager.execute_streaming_with_request_blocking(&core_id, request, &mut emit)
            })
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    /// Build a provider image without starting its simulator. Strict fragment
    /// execution calls this for every selected provider before opening the
    /// execution barrier.
    pub async fn prepare_execution_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
    ) -> Result<PreparedExecution, ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request.with_borrowed(|request| {
                manager.prepare_execution_with_request_blocking(&core_id, request)
            })
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    fn prepare_execution_with_request_blocking(
        &self,
        core_id: impl AsRef<str>,
        request: ExecuteRequest<'_>,
    ) -> Result<PreparedExecution, ExecutionError> {
        self.plugin(core_id.as_ref())?
            .prepare_execution_with_request(request)
    }

    /// Start only an image that was accepted by the all-provider prepare
    /// barrier. The manager revalidates its exact bytes immediately before
    /// dispatch; the provider repeats the check at its final launch boundary.
    pub async fn execute_prepared_streaming_with_request(
        &self,
        core_id: impl Into<String>,
        request: OwnedExecuteRequest,
        prepared: PreparedExecution,
        mut emit: impl FnMut(InstructionEvent) -> bool + Send + 'static,
    ) -> Result<(), ExecutionError> {
        let manager = self.clone();
        let core_id = core_id.into();
        let task_core_id = core_id.clone();
        tokio::task::spawn_blocking(move || {
            request.with_borrowed(|request| {
                manager.execute_prepared_streaming_with_request_blocking(
                    &core_id,
                    request,
                    &prepared,
                    &mut emit,
                )
            })
        })
        .await
        .map_err(|err| ExecutionError::AsyncTaskFailed {
            core_id: task_core_id,
            message: err.to_string(),
        })?
    }

    fn loaded_plugin_or_panic(&self, core_id: impl AsRef<str>) -> LoadedPlugin<'_> {
        let core_id = core_id.as_ref();
        self.plugin(core_id)
            .unwrap_or_else(|_| panic!("{}", missing_plugin_message(core_id)))
    }
}

impl<'a> LoadedPlugin<'a> {
    fn new(plugin: &'a dyn RiscvCorePlugin) -> Self {
        Self {
            core_id: plugin.metadata().core_id.as_str(),
            plugin,
        }
    }

    pub fn core_id(&self) -> &str {
        self.core_id
    }

    pub fn metadata(&self) -> &'a CorePluginMetadata {
        self.plugin.metadata()
    }

    pub fn doctor_report(&self) -> PluginDoctorReport {
        self.plugin.doctor()
    }

    pub fn linker_script(&self) -> &'a str {
        self.plugin.linker_script()
    }

    pub fn build_asm(
        &self,
        hart_inputs: PerHartTypedSequences<'_>,
        isa_base: ISABase,
    ) -> Result<String, ConfigError> {
        self.plugin.build_asm(hart_inputs, isa_base)
    }

    pub fn isa_profile(&self, isa_base: ISABase) -> IsaExecutionProfile {
        self.metadata().isa_profiles.for_isa(isa_base).clone()
    }

    pub fn supports_isa_base(&self, isa_base: ISABase) -> bool {
        self.isa_profile(isa_base).supported
    }

    pub fn supports_dual_hart(&self, isa_base: ISABase) -> bool {
        self.max_hart_count(isa_base) >= 2
    }

    pub fn max_hart_count(&self, isa_base: ISABase) -> u32 {
        self.isa_profile(isa_base).effective_max_hart_count()
    }

    pub fn program_mem_range(&self) -> (u64, u64) {
        self.metadata().program_mem_range
    }

    pub fn supported_unaligned_access_modes_with_overrides(
        &self,
        overrides: &HashMap<String, bool>,
    ) -> Vec<bool> {
        let profiles = self.metadata().isa_profiles.clone();
        let mut base_modes = Vec::new();
        let mut aligned = false;
        let mut unaligned = false;
        for isa_base in [ISABase::Rv32, ISABase::Rv64] {
            let profile = profiles.for_isa(isa_base);
            if !profile.supported {
                continue;
            }
            aligned |= profile.unaligned_access_support.aligned;
            unaligned |= profile.unaligned_access_support.unaligned;
        }
        if aligned {
            base_modes.push(false);
        }
        if unaligned {
            base_modes.push(true);
        }

        if let Some(&forced) = overrides.get(self.core_id)
            && base_modes.contains(&forced)
        {
            return vec![forced];
        }
        base_modes
    }

    fn validate_execute_request_metadata(
        &self,
        request: &ExecuteRequest<'_>,
    ) -> Result<(), CapabilityError> {
        validate_execute_request_metadata(self.plugin, self.core_id, request)
    }

    fn validate_with_request(&self, request: ExecuteRequest<'_>) -> Result<(), ExecutionError> {
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: self.core_id.to_owned(),
                isa_base,
                source,
            })
    }

    fn execute_with_request(
        &self,
        request: ExecuteRequest<'_>,
    ) -> Result<ExecutionOutput, ExecutionError> {
        let core_id = self.core_id.to_owned();
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;

        let mut collector = StreamingCollector::new();
        self.plugin
            .execute_streaming(request, &mut |event| collector.push(event));
        let (per_hart, perf) =
            collector
                .finish()
                .map_err(|source| ExecutionError::ImplementationFailed {
                    core_id: core_id.clone(),
                    isa_base,
                    source,
                })?;
        request
            .finalize_execution_output(ExecutionOutput {
                per_hart,
                core_id,
                isa_base,
                perf,
            })
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: self.core_id.to_owned(),
                isa_base,
                source,
            })
    }

    fn execute_buffered_with_request(
        &self,
        request: ExecuteRequest<'_>,
    ) -> Result<ExecutionOutput, ExecutionError> {
        let core_id = self.core_id.to_owned();
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;
        self.plugin
            .execute(request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id,
                isa_base,
                source,
            })
    }

    fn execute_streaming_with_request(
        &self,
        request: ExecuteRequest<'_>,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<(), ExecutionError> {
        let core_id = self.core_id.to_owned();
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;

        self.plugin.execute_streaming(request, emit);
        Ok(())
    }

    fn prepare_execution_with_request(
        &self,
        request: ExecuteRequest<'_>,
    ) -> Result<PreparedExecution, ExecutionError> {
        let core_id = self.core_id.to_owned();
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;
        if !self.plugin.supports_prepared_execution() {
            return Err(ExecutionError::ImplementationFailed {
                core_id,
                isa_base,
                source: riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                    "provider does not advertise prepare-before-execute capability".into(),
                ),
            });
        }
        let prepared = self
            .plugin
            .prepare_execution(request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;
        validate_prepared_execution(
            self.core_id,
            &request,
            &prepared,
            self.plugin.metadata(),
        )
        .map_err(|message| {
            ExecutionError::ImplementationFailed {
                core_id,
                isa_base,
                source: riscv_fuzz_plugin_api::ImplExecutionError::Generic(message),
            }
        })?;
        Ok(prepared)
    }

    fn execute_prepared_streaming_with_request(
        &self,
        request: ExecuteRequest<'_>,
        prepared: &PreparedExecution,
        emit: &mut dyn FnMut(InstructionEvent) -> bool,
    ) -> Result<(), ExecutionError> {
        let core_id = self.core_id.to_owned();
        let isa_base = request.isa_base;
        self.validate_execute_request_metadata(&request)?;
        self.plugin
            .validate_execute_request(&request)
            .map_err(|source| ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source,
            })?;
        validate_prepared_execution(self.core_id, &request, prepared, self.plugin.metadata())
            .map_err(|message| {
            ExecutionError::ImplementationFailed {
                core_id: core_id.clone(),
                isa_base,
                source: riscv_fuzz_plugin_api::ImplExecutionError::Generic(message),
            }
        })?;
        if !self.plugin.supports_prepared_execution() {
            return Err(ExecutionError::ImplementationFailed {
                core_id,
                isa_base,
                source: riscv_fuzz_plugin_api::ImplExecutionError::Generic(
                    "provider lost prepare-before-execute capability".into(),
                ),
            });
        }
        self.plugin
            .execute_prepared_streaming(request, prepared, emit);
        Ok(())
    }
}

fn validate_prepared_execution(
    core_id: &str,
    request: &ExecuteRequest<'_>,
    prepared: &PreparedExecution,
    metadata: &CorePluginMetadata,
) -> Result<(), String> {
    if prepared.core_id != core_id || prepared.isa_base != request.isa_base {
        return Err("prepared image provider or ISA identity differs from request".into());
    }
    if prepared.image_path.is_absolute()
        || prepared
            .image_path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err("prepared image path must stay within the provider run root".into());
    }
    if prepared.image_fingerprint_algorithm != "fnv1a64_over_exact_file_bytes" {
        return Err("unsupported prepared image fingerprint algorithm".into());
    }
    let image_path = request.run_root.join(&prepared.image_path);
    let bytes = std::fs::read(&image_path).map_err(|error| {
        format!("prepared image is unavailable at {}: {error}", image_path.display())
    })?;
    let fingerprint = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    if bytes.len() != prepared.image_size_bytes
        || format!("{fingerprint:016x}") != prepared.image_fingerprint
    {
        return Err("prepared image bytes changed after provider commit".into());
    }
    let requested_harts = request
        .hart_inputs
        .iter()
        .map(|(hart_id, _)| *hart_id)
        .collect::<std::collections::BTreeSet<_>>();
    let committed_harts = prepared.hart_manifests.keys().copied().collect::<std::collections::BTreeSet<_>>();
    if requested_harts != committed_harts {
        return Err("prepared physical manifests do not cover the requested hart set".into());
    }
    let profile = metadata.isa_profiles.for_isa(request.isa_base);
    // A prepared image also contains provider-owned boot, synchronization and
    // exit code. Those wrapper instructions are assembled for the provider's
    // supported profile, even when the testcase override deliberately selects
    // a narrower extension subset for generated instructions. Validate the
    // physical encoding shape against what the provider can execute rather
    // than rejecting (for example) legal compressed wrapper instructions in
    // an RV32I testcase.
    let compressed_instructions_enabled = match profile.supported_extensions() {
        IsaExtensions::Rv32(extensions) => has_compressed_encoding_extension(extensions),
        IsaExtensions::Rv64(extensions) => has_compressed_encoding_extension(extensions),
    };
    // With C/Zc enabled, IALIGN is 16 bits: a 32-bit instruction may legally
    // begin at PC % 4 == 2. Without a compressed extension, IALIGN is 32 bits.
    let instruction_alignment_bytes = if compressed_instructions_enabled {
        2
    } else {
        4
    };
    for sites in prepared.hart_manifests.values() {
        let mut previous_ordinal = None;
        for site in sites {
            if previous_ordinal.is_some_and(|previous| site.source_ordinal != previous + 1)
                || site.physical_instructions.is_empty()
                || site.physical_instructions.iter().any(|instruction| {
                    !matches!(instruction.length_bytes, 2 | 4)
                        || instruction.pc % instruction_alignment_bytes != 0
                        || (instruction.length_bytes == 2 && !compressed_instructions_enabled)
                })
            {
                return Err("prepared per-hart physical manifest is incomplete or malformed".into());
            }
            previous_ordinal = Some(site.source_ordinal);
        }
    }
    Ok(())
}

fn has_compressed_encoding_extension<E: std::fmt::Display>(extensions: &[E]) -> bool {
    extensions.iter().any(|extension| {
        let name = extension.to_string().to_ascii_lowercase();
        name == "c" || name.starts_with("zc")
    })
}

fn normalize_impls_inner<I>(impls: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
{
    let mut unique: Vec<String> = impls.into_iter().collect();
    unique.sort_unstable();
    unique.dedup();
    unique
}

fn empty_extensions(isa_base: ISABase) -> IsaExtensions {
    match isa_base {
        ISABase::Rv32 => IsaExtensions::rv32(Vec::new()),
        ISABase::Rv64 => IsaExtensions::rv64(Vec::new()),
    }
}

fn missing_plugin_message(core_id: &str) -> String {
    format!(
        "RISC-V core plugin `{core_id}` is not available; build the plugin bundle into `target/release/`, or configure `RISCV_FUZZ_PLUGIN_DIRS` / `RISCV_FUZZ_PLUGIN_FILES`"
    )
}
