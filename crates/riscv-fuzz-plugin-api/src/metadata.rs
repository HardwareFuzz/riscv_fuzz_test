use serde::{Deserialize, Serialize};

pub use riscv_instruction_types::LrScReservationSetStrategy;

use crate::{CoverageMode, ISABase, IsaExtensions};

/// Provider evidence that a concrete ELF mapping is backed by a coherent,
/// naturally aligned atomic PMA domain.
///
/// ISA extension bits only prove that an instruction may be decoded.  They do
/// not prove that the address used by an exact shared-memory capsule is in a
/// region where the provider implements the required atomicity.  This
/// declaration is therefore deliberately separate from `program_mem_range`
/// and from the ISA extension list.  It is optional for wire compatibility;
/// an absent declaration means that the property is unknown and callers must
/// fail closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncAtomicPmaDeclaration {
    /// Half-open physical/guest address ranges that the provider has audited
    /// as coherent atomic RAM: `(start, end)` where `end` is exclusive.
    #[serde(default)]
    pub ram_ranges: Vec<(u64, u64)>,
    /// Access widths, in bytes, that are atomic in every declared range.
    #[serde(default)]
    pub widths_bytes: Vec<u8>,
    /// Whether LR/SC of the declared widths is supported in the ranges.
    #[serde(default)]
    pub supports_lrsc: bool,
    /// Whether AMOCAS of the declared widths is supported in the ranges.
    #[serde(default)]
    pub supports_cas: bool,
}

impl SyncAtomicPmaDeclaration {
    /// Return true only when the complete non-empty interval is inside a
    /// provider-declared coherent atomic-PMA RAM range. This checks range
    /// containment only; atomic-width support is checked separately by
    /// [`Self::covers`]. It is not a general witness for ordinary shared RAM
    /// outside the declared atomic-PMA ranges.
    ///
    /// This declaration says nothing about whether the range is cacheable.
    /// A provider may implement the declared shared view with coherent
    /// caches or with uncached accesses.
    pub fn covers_shared_ram(&self, start: u64, size_bytes: u64) -> bool {
        let Some(end) = start.checked_add(size_bytes) else {
            return false;
        };
        size_bytes != 0
            && self.ram_ranges.iter().any(|(range_start, range_end)| {
                *range_start < *range_end && *range_start <= start && end <= *range_end
            })
    }

    /// Return true only for a non-empty, well-formed declaration that covers
    /// the complete half-open object range and requested natural alignment.
    /// Empty ranges, reversed ranges, zero widths, and overflow are unknown,
    /// not permissive defaults.
    pub fn covers(&self, start: u64, size_bytes: u64, width_bytes: u8) -> bool {
        if start.checked_add(size_bytes).is_none() {
            return false;
        }
        size_bytes != 0
            && width_bytes != 0
            && self.widths_bytes.contains(&width_bytes)
            && start % u64::from(width_bytes) == 0
            && self.covers_shared_ram(start, size_bytes)
    }

    /// Validate declaration syntax independently of a testcase.  Providers
    /// with malformed metadata are treated as lacking evidence.
    pub fn is_well_formed(&self) -> bool {
        !self.ram_ranges.is_empty()
            && !self.widths_bytes.is_empty()
            && self
                .widths_bytes
                .iter()
                .all(|width| matches!(width, 1 | 2 | 4 | 8))
            && self.ram_ranges.iter().all(|(start, end)| start < end)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentMode {
    RequireAligned,
    AllowUnaligned,
}

impl AlignmentMode {
    pub fn allows_unaligned(self) -> bool {
        matches!(self, AlignmentMode::AllowUnaligned)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnalignedAccessSupport {
    pub aligned: bool,
    pub unaligned: bool,
}

impl UnalignedAccessSupport {
    pub const NONE: Self = Self {
        aligned: false,
        unaligned: false,
    };

    pub fn supports(self, mode: AlignmentMode) -> bool {
        match mode {
            AlignmentMode::AllowUnaligned => self.unaligned,
            AlignmentMode::RequireAligned => self.aligned,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatExtension {
    /// 不使用浮点（默认）
    #[default]
    None,
    /// 仅使用 F 扩展
    F,
    /// 同时使用 F 与 D
    FD,
    /// 同时使用 F、D 与 Q
    FDQ,
}

pub fn filter_extensions_for_float_choice(
    mut extensions: IsaExtensions,
    choice: FloatExtension,
) -> IsaExtensions {
    fn extension_name<E: std::fmt::Debug>(extension: &E) -> String {
        format!("{extension:?}").to_ascii_lowercase()
    }

    fn is_float_related_name(name: &str) -> bool {
        matches!(name, "f" | "d" | "q" | "zfa" | "zcf" | "zcd")
            || name.starts_with("zfh")
            || name.starts_with("zfbf")
            || name.starts_with("zvfh")
            || name.starts_with("zvfbf")
            || matches!(name, "v" | "zve32f" | "zve64f" | "zve64d")
            || is_integer_register_float_route(name)
    }

    fn is_integer_register_float_route(name: &str) -> bool {
        matches!(name, "zfinx" | "zdinx" | "zhinx" | "zhinxmin")
    }

    fn keep_by_name(name: &str, choice: FloatExtension) -> bool {
        match choice {
            FloatExtension::FDQ => !is_integer_register_float_route(name),
            FloatExtension::FD => name != "q" && !is_integer_register_float_route(name),
            FloatExtension::F => {
                !matches!(name, "d" | "q" | "zcd" | "v" | "zve64d")
                    && !is_integer_register_float_route(name)
                    && !name.starts_with("zfh")
                    && name != "zvfh"
            }
            FloatExtension::None => !is_float_related_name(name),
        }
    }

    match &mut extensions {
        IsaExtensions::Rv32(values) => {
            values.retain(|extension| keep_by_name(&extension_name(extension), choice));
        }
        IsaExtensions::Rv64(values) => {
            values.retain(|extension| keep_by_name(&extension_name(extension), choice));
        }
    }
    extensions
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageModeSupport {
    pub off: bool,
    pub light: bool,
    pub full: bool,
}

impl CoverageModeSupport {
    pub const NONE: Self = Self {
        off: false,
        light: false,
        full: false,
    };

    pub const ALL: Self = Self {
        off: true,
        light: true,
        full: true,
    };

    pub fn supports(self, mode: CoverageMode) -> bool {
        match mode {
            CoverageMode::Off => self.off,
            CoverageMode::Light => self.light,
            CoverageMode::Full => self.full,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaExecutionProfile {
    pub supported: bool,
    #[serde(default)]
    pub supports_dual_hart: bool,
    /// Maximum executable hart count for this exact ISA profile. Zero in
    /// legacy metadata is interpreted from `supports_dual_hart` as 1 or 2.
    #[serde(default)]
    pub max_hart_count: u32,
    #[serde(default)]
    pub coverage_mode_support: CoverageModeSupport,
    pub unaligned_access_support: UnalignedAccessSupport,
    #[serde(default)]
    pub lr_sc_reservation_set_strategy: LrScReservationSetStrategy,
    /// Optional provider-side PMA evidence for exact shared atomic capsules.
    /// Missing legacy metadata is intentionally interpreted as unknown.
    #[serde(default)]
    pub sync_atomic_pma: Option<SyncAtomicPmaDeclaration>,
    pub extensions: IsaExtensions,
}

impl IsaExecutionProfile {
    pub fn effective_max_hart_count(&self) -> u32 {
        if !self.supported {
            0
        } else if self.max_hart_count > 0 {
            self.max_hart_count
        } else if self.supports_dual_hart {
            2
        } else {
            1
        }
    }

    pub fn unsupported(isa_base: ISABase) -> Self {
        Self {
            supported: false,
            supports_dual_hart: false,
            max_hart_count: 0,
            coverage_mode_support: CoverageModeSupport::NONE,
            unaligned_access_support: UnalignedAccessSupport::NONE,
            lr_sc_reservation_set_strategy: LrScReservationSetStrategy::Unknown,
            sync_atomic_pma: None,
            extensions: empty_extensions(isa_base),
        }
    }

    pub fn supports_float_choice(&self, choice: FloatExtension) -> bool {
        if !self.supported {
            return false;
        }
        if choice == FloatExtension::None {
            return true;
        }

        let (has_f, has_d, has_q) = match &self.extensions {
            IsaExtensions::Rv32(extensions) => (
                extensions.contains(&riscv_instruction::RV32Extensions::F),
                extensions.contains(&riscv_instruction::RV32Extensions::D),
                extensions.contains(&riscv_instruction::RV32Extensions::Q),
            ),
            IsaExtensions::Rv64(extensions) => (
                extensions.contains(&riscv_instruction::RV64Extensions::F),
                extensions.contains(&riscv_instruction::RV64Extensions::D),
                extensions.contains(&riscv_instruction::RV64Extensions::Q),
            ),
        };
        match choice {
            FloatExtension::None => true,
            FloatExtension::F => has_f,
            FloatExtension::FD => has_f && has_d,
            FloatExtension::FDQ => has_f && has_d && has_q,
        }
    }

    pub fn supports_alignment_mode(&self, mode: AlignmentMode) -> bool {
        self.supported && self.unaligned_access_support.supports(mode)
    }

    pub fn supports_coverage_mode(&self, mode: CoverageMode) -> bool {
        self.supported && self.coverage_mode_support.supports(mode)
    }

    pub fn active_float_extension(&self, extensions: &IsaExtensions) -> FloatExtension {
        if !self.supported {
            return FloatExtension::None;
        }

        match extensions {
            IsaExtensions::Rv32(extensions) => {
                let has_q = extensions.contains(&riscv_instruction::RV32Extensions::Q);
                let has_d = extensions.contains(&riscv_instruction::RV32Extensions::D);
                let has_f = extensions.contains(&riscv_instruction::RV32Extensions::F);
                if has_q && has_d && has_f {
                    FloatExtension::FDQ
                } else if has_d && has_f {
                    FloatExtension::FD
                } else if has_f {
                    FloatExtension::F
                } else {
                    FloatExtension::None
                }
            }
            IsaExtensions::Rv64(extensions) => {
                let has_q = extensions.contains(&riscv_instruction::RV64Extensions::Q);
                let has_d = extensions.contains(&riscv_instruction::RV64Extensions::D);
                let has_f = extensions.contains(&riscv_instruction::RV64Extensions::F);
                if has_q && has_d && has_f {
                    FloatExtension::FDQ
                } else if has_d && has_f {
                    FloatExtension::FD
                } else if has_f {
                    FloatExtension::F
                } else {
                    FloatExtension::None
                }
            }
        }
    }

    pub fn max_float_extension(&self) -> FloatExtension {
        self.active_float_extension(&self.extensions)
    }

    pub fn supported_extensions(&self) -> &IsaExtensions {
        &self.extensions
    }

    pub fn validate_float_choice(&self, choice: FloatExtension) -> Result<(), String> {
        if !self.supported {
            return Err("ISA profile is not supported".to_string());
        }

        if !self.supports_float_choice(choice) {
            return Err(format!(
                "requested float mode `{choice:?}` is not supported by this plugin"
            ));
        }

        Ok(())
    }

    pub fn extensions_for_float_choice(
        &self,
        choice: FloatExtension,
    ) -> Result<IsaExtensions, String> {
        self.validate_float_choice(choice)?;
        Ok(filter_extensions_for_float_choice(
            self.supported_extensions().clone(),
            choice,
        ))
    }

    pub fn resolve_extensions(
        &self,
        extension_override: Option<&IsaExtensions>,
        float_mode_override: Option<FloatExtension>,
    ) -> Result<IsaExtensions, String> {
        if extension_override.is_some() && float_mode_override.is_some() {
            return Err(
                "execute request cannot set both `extension_override` and `float_mode_override`"
                    .to_string(),
            );
        }

        if let Some(extensions) = extension_override {
            self.validate_extension_override(extensions)?;
            return Ok(extensions.clone());
        }

        if let Some(choice) = float_mode_override {
            return self.extensions_for_float_choice(choice);
        }

        Ok(self.supported_extensions().clone())
    }

    pub fn validate_extension_override(&self, extensions: &IsaExtensions) -> Result<(), String> {
        if !self.supported {
            return Err("ISA profile is not supported".to_string());
        }

        match (&self.extensions, extensions) {
            (IsaExtensions::Rv32(supported), IsaExtensions::Rv32(requested)) => {
                for extension in requested {
                    if !supported.contains(extension) {
                        return Err(format!(
                            "requested RV32 extension `{extension:?}` is not supported by this plugin"
                        ));
                    }
                }
            }
            (IsaExtensions::Rv64(supported), IsaExtensions::Rv64(requested)) => {
                for extension in requested {
                    if !supported.contains(extension) {
                        return Err(format!(
                            "requested RV64 extension `{extension:?}` is not supported by this plugin"
                        ));
                    }
                }
            }
            (IsaExtensions::Rv32(_), IsaExtensions::Rv64(_))
            | (IsaExtensions::Rv64(_), IsaExtensions::Rv32(_)) => {
                return Err(
                    "requested extension override ISA does not match the selected ISA base"
                        .to_string(),
                );
            }
        }

        let requested_float = self.active_float_extension(extensions);
        self.validate_float_choice(requested_float)?;

        Ok(())
    }
}

fn empty_extensions(isa_base: ISABase) -> IsaExtensions {
    match isa_base {
        ISABase::Rv32 => IsaExtensions::rv32(Vec::new()),
        ISABase::Rv64 => IsaExtensions::rv64(Vec::new()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaExecutionProfileMap {
    pub rv32: IsaExecutionProfile,
    pub rv64: IsaExecutionProfile,
}

impl IsaExecutionProfileMap {
    pub fn for_isa(&self, isa_base: ISABase) -> &IsaExecutionProfile {
        match isa_base {
            ISABase::Rv32 => &self.rv32,
            ISABase::Rv64 => &self.rv64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorePluginMetadata {
    pub core_id: String,
    pub isa_profiles: IsaExecutionProfileMap,
    pub program_mem_range: (u64, u64),
    /// Provider-backed facts needed to certify strict multi-hart inputs.
    /// Unknown fields remain `None`/empty; testcase or generator declarations
    /// cannot fill these values on the provider's behalf.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict_multihart_facts: Option<StrictMultihartExecutionFacts>,
}

/// Provider-confirmed platform properties used by the strict multi-hart
/// execution boundary. `ordinary_ram_ranges` are half-open address ranges.
/// The boolean facts are optional so older plugins and providers without an
/// audited source remain explicitly unknown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StrictMultihartExecutionFacts {
    /// Ordinary readable/writable RAM ranges available to target code, in the
    /// provider's guest/physical address space. Empty means unknown.
    #[serde(default)]
    pub ordinary_ram_ranges: Vec<(u64, u64)>,
    /// Whether the generated target starts in machine privilege mode.
    #[serde(default)]
    pub machine_mode_at_target_entry: Option<bool>,
    /// Whether `mstatus.MIE=0` and machine interrupt sources are disabled at
    /// the generated target entry point.
    #[serde(default)]
    pub machine_interrupts_disabled_at_target_entry: Option<bool>,
    /// Whether shared ordinary main memory is coherent for all exposed harts.
    #[serde(default)]
    pub shared_main_memory_coherent: Option<bool>,
    /// The provider's raw execution trace retains every architectural CSR
    /// write made by instructions in the framework trap handler, including
    /// `mepc`, `mcause`, and `mtval`. This is separate from generic trap
    /// reporting: a reported exception does not prove that handler CSR writes
    /// were collected.
    #[serde(default)]
    pub complete_trap_csr_write_events: bool,
    /// The provider-owned trap handler writes the final resume address to
    /// `mepc` and re-establishes the post-recovery `mcause=0, mtval=0`
    /// baseline before `mret`. Final ELF and raw trace checks still verify
    /// the concrete handler for each S19 run.
    #[serde(default)]
    pub trap_handler_establishes_recovery_baseline: bool,
    /// The raw per-instruction trace retains the integer destination values
    /// written by handler `csrr` instructions reading `mepc`, `mcause` and
    /// `mtval`. This is only a collector capability; S19 runtime admission
    /// independently binds and checks all three final-ELF read sites.
    #[serde(default)]
    pub complete_trap_csr_readback_events: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extended_state: Option<ExtendedStateObservationFacts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_environment: Option<FragmentSystemEnvironmentFacts>,
}

/// Collector facts established by the provider's concrete execution path.
/// Missing/false values cannot be supplied by testcase profile booleans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct ExtendedStateObservationFacts {
    pub complete_fp_register_writes: bool,
    pub complete_fp_csr_writes: bool,
    /// FLEN follows the exact execution ISA's F/D/Q choice, not the provider's
    /// maximum advertised floating-point extension.
    pub fp_width_from_isa: bool,
    pub fp_state_enabled_at_target_entry: bool,
    /// The entry hook establishes FS=Dirty, so the first FP instruction does
    /// not introduce a privilege-status transition that the fragment's
    /// fcsr-only restore contract cannot rebuild.
    pub fp_status_dirty_at_target_entry: bool,
    pub complete_vector_register_writes: bool,
    pub complete_vector_csr_writes: bool,
    pub vector_width_bits: Option<u32>,
    pub vector_element_width_bits: Option<u16>,
    pub vector_state_enabled_at_target_entry: bool,
    /// The entry hook establishes VS=Dirty, so admitted vector operations do
    /// not introduce an untracked Off/Initial/Clean -> Dirty status change.
    /// This is stronger than merely reporting VS as enabled.
    pub vector_status_dirty_at_target_entry: bool,
}

/// A provider's exact, replayable optional system environment. The JSON is
/// decoded as the instruction library's current FragmentSystemProfile at the
/// generation boundary; it is never trusted as a caller supplied boolean.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct FragmentSystemEnvironmentFacts {
    pub profile_json: String,
    pub complete_architectural_effects: bool,
    pub dynamic_code_retirement: bool,
    pub expected_trap_trace: bool,
    pub handler_effects_visible: bool,
    pub environment_restore: bool,
    /// The address space actually printed by the architectural store
    /// collector. Absence means unknown; a runtime cannot choose whichever
    /// interpretation happens to match an observed address.
    pub architectural_memory_address_domain: Option<ArchitecturalMemoryAddressDomain>,
    /// An explicit S-mode entry witness. `machine_mode=false` alone also
    /// allows U-mode and therefore cannot certify an Sv39 S-mode fragment.
    pub supervisor_mode_at_target_entry: bool,
    pub fixed_satp_at_target_entry: Option<u64>,
    pub supervisor_interrupts_disabled_at_target_entry: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitecturalMemoryAddressDomain {
    Virtual,
    Physical,
}

impl StrictMultihartExecutionFacts {
    /// Check that all declarations are well formed and do not overlap. The
    /// ranges use half-open `[start, end)` intervals.
    pub fn is_well_formed(&self) -> bool {
        let mut ranges = self.ordinary_ram_ranges.clone();
        ranges.sort_unstable();
        ranges.iter().all(|(start, end)| start < end)
            && ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    }

    /// Return true only when the complete nonempty interval lies in one
    /// provider-declared ordinary-RAM range.
    pub fn covers_ordinary_ram(&self, start: u64, size_bytes: u64) -> bool {
        let Some(end) = start.checked_add(size_bytes) else {
            return false;
        };
        size_bytes != 0
            && self
                .ordinary_ram_ranges
                .iter()
                .any(|(range_start, range_end)| {
                    range_start < range_end && *range_start <= start && end <= *range_end
                })
    }
}

