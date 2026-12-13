use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt;

use riscv_instruction::{RegisterOperandConfig, RiscvInstruction};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ISABase;

#[derive(Debug, Error)]
pub enum NormalizeError {
    #[error("memory address 0x{addr:x} is below expected start 0x{start:x}")]
    MemoryBelowStart { addr: u64, start: u64 },

    #[error("invalid register name in execution output: {name}")]
    InvalidRegisterName { name: String },

    #[error("unsupported register name in execution output: {name}")]
    UnsupportedRegisterName { name: String },

    #[error(
        "{isa_base:?} integer register write for {name} is outside XLEN: 0x{value:x}; refusing to truncate log data"
    )]
    IntegerValueOutOfRange {
        isa_base: ISABase,
        name: String,
        value: u128,
    },

    #[error("duplicate register write for {name} at pc 0x{pc:x}")]
    DuplicateRegisterWrite { pc: u64, name: String },

    #[error("duplicate memory byte write at pc 0x{pc:x} addr 0x{addr:x}")]
    DuplicateMemoryWrite { pc: u64, addr: u64 },

    #[error(transparent)]
    InvalidMemoryObservationRegions(#[from] MemoryObservationRegionError),
}

/// One exact provider-address interval admitted to architectural memory
/// observation, together with its provider-neutral canonical interval.
///
/// This is deliberately a host-side execution contract. It is not part of the
/// plugin ABI: callers construct it after retaining the raw execution output,
/// using the testcase's main-memory range plus explicitly named protocol
/// objects. Bytes outside these intervals remain outside the comparison
/// oracle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryObservationRegion {
    name: String,
    absolute_start: u64,
    absolute_end: u64,
    canonical_start: u64,
    canonical_end: u64,
}

impl MemoryObservationRegion {
    pub fn from_size(
        name: impl Into<String>,
        absolute_start: u64,
        size_bytes: u64,
        canonical_start: u64,
    ) -> Result<Self, MemoryObservationRegionError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(MemoryObservationRegionError::EmptyName);
        }
        let span = size_bytes
            .checked_sub(1)
            .ok_or_else(|| MemoryObservationRegionError::EmptyRegion { name: name.clone() })?;
        let absolute_end = absolute_start.checked_add(span).ok_or_else(|| {
            MemoryObservationRegionError::AbsoluteRangeOverflow {
                name: name.clone(),
                start: absolute_start,
                size_bytes,
            }
        })?;
        let canonical_end = canonical_start.checked_add(span).ok_or_else(|| {
            MemoryObservationRegionError::CanonicalRangeOverflow {
                name: name.clone(),
                start: canonical_start,
                size_bytes,
            }
        })?;
        Ok(Self {
            name,
            absolute_start,
            absolute_end,
            canonical_start,
            canonical_end,
        })
    }

    pub fn from_inclusive_range(
        name: impl Into<String>,
        absolute_range: (u64, u64),
        canonical_start: u64,
    ) -> Result<Self, MemoryObservationRegionError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(MemoryObservationRegionError::EmptyName);
        }
        let (absolute_start, absolute_end) = absolute_range;
        let span = absolute_end.checked_sub(absolute_start).ok_or_else(|| {
            MemoryObservationRegionError::ReversedAbsoluteRange {
                name: name.clone(),
                start: absolute_start,
                end: absolute_end,
            }
        })?;
        let canonical_end = canonical_start.checked_add(span).ok_or_else(|| {
            MemoryObservationRegionError::CanonicalRangeOverflow {
                name: name.clone(),
                start: canonical_start,
                // The inclusive full-address-space range has 2^64 bytes and
                // therefore cannot be represented in u64. Keep the diagnostic
                // saturated while preserving exact endpoints in the region.
                size_bytes: span.saturating_add(1),
            }
        })?;
        Ok(Self {
            name,
            absolute_start,
            absolute_end,
            canonical_start,
            canonical_end,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn absolute_range(&self) -> (u64, u64) {
        (self.absolute_start, self.absolute_end)
    }

    pub fn canonical_range(&self) -> (u64, u64) {
        (self.canonical_start, self.canonical_end)
    }

    pub fn canonicalize_address(&self, address: u64) -> Option<u64> {
        if address < self.absolute_start || address > self.absolute_end {
            return None;
        }
        self.canonical_start
            .checked_add(address.checked_sub(self.absolute_start)?)
    }

    pub fn contains_canonical_address(&self, address: u64) -> bool {
        address >= self.canonical_start && address <= self.canonical_end
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MemoryObservationRegionError {
    #[error("memory observation region name must not be empty")]
    EmptyName,
    #[error("memory observation region `{name}` must contain at least one byte")]
    EmptyRegion { name: String },
    #[error(
        "memory observation region `{name}` has reversed absolute range 0x{start:x}..=0x{end:x}"
    )]
    ReversedAbsoluteRange { name: String, start: u64, end: u64 },
    #[error(
        "memory observation region `{name}` absolute range overflows: start=0x{start:x}, size={size_bytes}"
    )]
    AbsoluteRangeOverflow {
        name: String,
        start: u64,
        size_bytes: u64,
    },
    #[error(
        "memory observation region `{name}` canonical range overflows: start=0x{start:x}, size={size_bytes}"
    )]
    CanonicalRangeOverflow {
        name: String,
        start: u64,
        size_bytes: u64,
    },
    #[error("memory observation region `{name}` was declared with conflicting intervals")]
    ConflictingDuplicate { name: String },
    #[error("memory observation regions `{left}` and `{right}` overlap in provider address space")]
    AbsoluteOverlap { left: String, right: String },
    #[error("memory observation regions `{left}` and `{right}` overlap in canonical address space")]
    CanonicalOverlap { left: String, right: String },
}

/// Validated, deterministically ordered memory observation regions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryObservationRegions {
    regions: Vec<MemoryObservationRegion>,
}

impl MemoryObservationRegions {
    pub const PROGRAM_MEMORY_NAME: &'static str = "program-memory";

    pub fn for_program_memory(mem_range: (u64, u64)) -> Result<Self, MemoryObservationRegionError> {
        Self::new(vec![MemoryObservationRegion::from_inclusive_range(
            Self::PROGRAM_MEMORY_NAME,
            mem_range,
            0,
        )?])
    }

    pub fn new(
        mut regions: Vec<MemoryObservationRegion>,
    ) -> Result<Self, MemoryObservationRegionError> {
        regions.sort_by(|left, right| {
            left.canonical_start
                .cmp(&right.canonical_start)
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left.absolute_start.cmp(&right.absolute_start))
        });

        let mut unique = Vec::<MemoryObservationRegion>::with_capacity(regions.len());
        for region in regions {
            if let Some(existing) = unique.iter().find(|existing| existing.name == region.name) {
                if existing == &region {
                    continue;
                }
                return Err(MemoryObservationRegionError::ConflictingDuplicate {
                    name: region.name,
                });
            }
            unique.push(region);
        }

        for (index, left) in unique.iter().enumerate() {
            for right in unique.iter().skip(index + 1) {
                if intervals_overlap(left.absolute_range(), right.absolute_range()) {
                    return Err(MemoryObservationRegionError::AbsoluteOverlap {
                        left: left.name.clone(),
                        right: right.name.clone(),
                    });
                }
                if intervals_overlap(left.canonical_range(), right.canonical_range()) {
                    return Err(MemoryObservationRegionError::CanonicalOverlap {
                        left: left.name.clone(),
                        right: right.name.clone(),
                    });
                }
            }
        }

        Ok(Self { regions: unique })
    }

    pub fn regions(&self) -> &[MemoryObservationRegion] {
        &self.regions
    }

    pub fn canonicalize_address(&self, address: u64) -> Option<u64> {
        self.regions
            .iter()
            .find_map(|region| region.canonicalize_address(address))
    }

    pub fn region_containing_absolute_address(
        &self,
        address: u64,
    ) -> Option<&MemoryObservationRegion> {
        self.regions.iter().find(|region| {
            let (start, end) = region.absolute_range();
            address >= start && address <= end
        })
    }

    pub fn region_containing_canonical_address(
        &self,
        address: u64,
    ) -> Option<&MemoryObservationRegion> {
        self.regions
            .iter()
            .find(|region| region.contains_canonical_address(address))
    }
}

fn intervals_overlap(left: (u64, u64), right: (u64, u64)) -> bool {
    left.0 <= right.1 && right.0 <= left.1
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RoiMeasurementError {
    #[error("hart {hart_id} is missing ROI {marker} marker at pc 0x{pc:x}")]
    MissingMarker {
        hart_id: u32,
        marker: &'static str,
        pc: u64,
    },

    #[error("hart {hart_id} ROI end marker appears before its begin marker")]
    MarkerOrder { hart_id: u32 },

    #[error(
        "hart {hart_id} ROI row {row_index} is not a complete, consistent CX Trace V2 terminal record"
    )]
    InvalidTerminal { hart_id: u32, row_index: usize },

    #[error("hart {hart_id} ROI marker at row {row_index} did not retire normally")]
    MarkerDidNotRetire { hart_id: u32, row_index: usize },

    #[error("hart {hart_id} ROI has duplicate dynamic token {token}")]
    DuplicateToken { hart_id: u32, token: u64 },

    #[error(
        "hart {hart_id} ROI term_seq is not contiguous at row {row_index}: expected {expected}, got {actual}"
    )]
    NonContiguousTermSeq {
        hart_id: u32,
        row_index: usize,
        expected: u64,
        actual: u64,
    },

    #[error(
        "hart {hart_id} ROI instret_seq is not contiguous at row {row_index}: expected {expected}, got {actual:?}"
    )]
    NonContiguousInstretSeq {
        hart_id: u32,
        row_index: usize,
        expected: u64,
        actual: Option<u64>,
    },

    #[error("hart {hart_id} ROI cycle interval overflows or runs backwards")]
    InvalidCycleInterval { hart_id: u32 },
}

pub const UNKNOWN_EXCEPTION_CODE: u64 = u64::MAX;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExceptionCause {
    pub code: u64,
    pub raw: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tval: Option<u64>,
}

impl ExceptionCause {
    pub fn from_code(code: u64, raw: impl Into<String>) -> Self {
        Self {
            code,
            raw: raw.into(),
            tval: None,
        }
    }

    pub fn unknown(raw: impl Into<String>) -> Self {
        Self {
            code: UNKNOWN_EXCEPTION_CODE,
            raw: raw.into(),
            tval: None,
        }
    }
}

impl fmt::Display for ExceptionCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.raw.trim().is_empty() {
            write!(f, "{:#x}", self.code)
        } else {
            write!(f, "{:#x} (raw: {})", self.code, self.raw)
        }
    }
}

/// A provider's complete register-width observation. Bytes come directly from
/// the collector, including leading zeroes and preserved vector tail bytes.
#[derive(PartialEq, Eq, PartialOrd, Ord, Debug, Clone, Serialize, Deserialize)]
pub struct RegisterBits {
    pub width_bits: u32,
    pub little_endian: Vec<u8>,
}

impl RegisterBits {
    pub fn is_well_formed(&self) -> bool {
        self.width_bits != 0
            && self.width_bits <= 65_536
            && self.width_bits % 8 == 0
            && usize::try_from(self.width_bits / 8).ok() == Some(self.little_endian.len())
    }

    pub fn low_u128(&self) -> u128 {
        self.little_endian
            .iter()
            .take(16)
            .enumerate()
            .fold(0, |value, (byte, observed)| {
                value | (u128::from(*observed) << (byte * 8))
            })
    }

    /// Retain exactly the printed hexadecimal width; do not pad a truncated
    /// trace to a configured or predicted width.
    pub fn from_hex(hex: &str) -> Result<Self, String> {
        let hex = hex.strip_prefix("0x").unwrap_or(hex);
        if hex.is_empty() || hex.len() % 2 != 0 || hex.len() > 16_384 {
            return Err("register hex observation has an invalid complete byte width".into());
        }
        let mut little_endian = Vec::with_capacity(hex.len() / 2);
        for byte in hex.as_bytes().rchunks_exact(2) {
            let byte =
                std::str::from_utf8(byte).map_err(|_| "register hex observation is not ASCII")?;
            little_endian.push(
                u8::from_str_radix(byte, 16)
                    .map_err(|_| "register hex observation contains a nonhex byte")?,
            );
        }
        Ok(Self {
            width_bits: (little_endian.len() as u32) * 8,
            little_endian,
        })
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Serialize, Deserialize, Default)]
pub struct RegisterValue {
    pub name: String,
    /// Observed low 128 bits. Wider values require `observed_bits`; this field
    /// alone never attests a complete vector or floating-point observation.
    pub value: u128,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_bits: Option<RegisterBits>,
}

impl RegisterValue {
    pub fn complete_bits(&self, width_bits: u32) -> Result<&RegisterBits, String> {
        let bits = self
            .observed_bits
            .as_ref()
            .ok_or_else(|| format!("{} has no complete register-width observation", self.name))?;
        if !bits.is_well_formed() || bits.width_bits != width_bits || bits.low_u128() != self.value
        {
            return Err(format!(
                "{} has inconsistent or incomplete {width_bits}-bit observation",
                self.name
            ));
        }
        Ok(bits)
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Serialize, Deserialize)]
pub struct MemValue {
    pub addr: u64,
    pub value: u8,
}

/// Provider-local identity for one dynamic architectural memory event.
/// `token` is meaningful only in the named provider and hart trace; it does
/// not establish an order against another hart's event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderMemoryEventId {
    pub provider: String,
    pub hart_id: u32,
    pub token: u64,
}

/// Provenance of a direct load observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReadObservationSource {
    pub provider: String,
    pub interface: String,
}

/// A byte-level read-from edge, when the provider directly identifies the
/// dynamic store event that supplied a byte. Providers without that sideband
/// must leave `read_from` absent; values or unique-writer assumptions are not
/// substitutes for a directly observed source identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReadFromByte {
    pub address: u64,
    pub store_event: ProviderMemoryEventId,
}

/// Direct provider-side observation of one architectural load.
///
/// `address` and `width_bytes` describe the effective memory access, while
/// `value` is the architectural load result before any later instruction uses
/// it (and can therefore include sign extension). `event_id` binds the
/// observation to one provider-local dynamic terminal event. `read_from` is
/// optional because common retirement sidebands expose the load request and
/// result without identifying the supplying store for each byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReadObservation {
    pub address: u64,
    pub width_bytes: u8,
    pub value: u128,
    pub event_id: ProviderMemoryEventId,
    pub source: MemoryReadObservationSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_from: Option<Vec<MemoryReadFromByte>>,
}

/// How an architectural instruction reached its terminal event.
///
/// Interrupts are deliberately not represented here: an interrupt does not
/// have a backend-allocation token and must be emitted as a separate event by
/// a provider.
#[derive(PartialEq, Eq, Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionTerminalKind {
    ArchCommit,
    PreciseTrap,
}

#[derive(PartialEq, Eq, Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstructionTiming {
    /// CX Trace V2: backend allocation cycle. Legacy providers may use a
    /// provider-specific start until they are explicitly upgraded to V2.
    #[serde(default)]
    pub clk_start: Option<u64>,
    /// CX Trace V2: architectural commit or precise synchronous trap cycle.
    #[serde(default)]
    pub clk_end: Option<u64>,
    /// Inclusive span: `clk_end - clk_start + 1`.
    #[serde(default)]
    pub clk_span: Option<u64>,
    /// Per-hart dynamic instruction identity, allocated at backend allocation.
    #[serde(default)]
    pub token: Option<u64>,
    /// Per-hart sequence of architectural terminal events (commit or trap).
    #[serde(default)]
    pub term_seq: Option<u64>,
    /// Per-hart sequence of retired instructions; absent for a precise trap.
    #[serde(default)]
    pub instret_seq: Option<u64>,
    /// Oldest-to-youngest commit position for multi-retire cores.
    #[serde(default)]
    pub commit_slot: Option<u32>,
    /// True for an architectural retirement, false for a precise trap.
    #[serde(default)]
    pub retired: Option<bool>,
    #[serde(default)]
    pub terminal_kind: Option<InstructionTerminalKind>,
}

impl InstructionTiming {
    pub fn new(clk_start: Option<u64>, clk_end: Option<u64>, clk_span: Option<u64>) -> Self {
        Self {
            clk_start,
            clk_end,
            clk_span,
            ..Self::default()
        }
        .normalized()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_v2(
        clk_start: u64,
        clk_end: u64,
        token: u64,
        term_seq: u64,
        instret_seq: Option<u64>,
        commit_slot: u32,
        terminal_kind: InstructionTerminalKind,
    ) -> Self {
        let retired = terminal_kind == InstructionTerminalKind::ArchCommit;
        Self {
            clk_start: Some(clk_start),
            clk_end: Some(clk_end),
            clk_span: None,
            token: Some(token),
            term_seq: Some(term_seq),
            instret_seq,
            commit_slot: Some(commit_slot),
            retired: Some(retired),
            terminal_kind: Some(terminal_kind),
        }
        .normalized()
    }

    pub fn normalized(mut self) -> Self {
        if self.clk_span.is_none()
            && let (Some(start), Some(end)) = (self.clk_start, self.clk_end)
            && end >= start
        {
            self.clk_span = Some(end - start + 1);
        }
        self
    }

    pub fn is_recorded(&self) -> bool {
        self.clk_start.is_some()
            || self.clk_end.is_some()
            || self.clk_span.is_some()
            || self.token.is_some()
            || self.term_seq.is_some()
            || self.instret_seq.is_some()
            || self.commit_slot.is_some()
            || self.retired.is_some()
            || self.terminal_kind.is_some()
    }

    pub fn is_v2(&self) -> bool {
        self.token.is_some()
            || self.term_seq.is_some()
            || self.instret_seq.is_some()
            || self.commit_slot.is_some()
            || self.retired.is_some()
            || self.terminal_kind.is_some()
    }

    pub fn is_consistent(&self) -> bool {
        if let (Some(start), Some(end)) = (self.clk_start, self.clk_end)
            && end < start
        {
            return false;
        }
        if let (Some(start), Some(end), Some(span)) = (self.clk_start, self.clk_end, self.clk_span)
        {
            if end < start || span != end - start + 1 {
                return false;
            }
        }
        if self.is_v2()
            && (self.clk_start.is_none()
                || self.clk_end.is_none()
                || self.token.is_none()
                || self.term_seq.is_none()
                || self.commit_slot.is_none()
                || self.retired.is_none()
                || self.terminal_kind.is_none())
        {
            return false;
        }
        if self.is_v2() && self.clk_start == Some(0) {
            return false;
        }
        match (self.retired, self.terminal_kind, self.instret_seq) {
            (Some(true), Some(InstructionTerminalKind::ArchCommit), Some(_)) => {}
            (Some(false), Some(InstructionTerminalKind::PreciseTrap), None) => {}
            (Some(_), Some(_), _) => return false,
            _ => {}
        }
        true
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Default, Serialize, Deserialize)]
pub struct HartPerfMetrics {
    #[serde(default)]
    pub mcycle_start: Option<u64>,
    #[serde(default)]
    pub mcycle_end: Option<u64>,
    #[serde(default)]
    pub minstret_start: Option<u64>,
    #[serde(default)]
    pub minstret_end: Option<u64>,
    /// Backend-allocation cycle of the begin marker.
    #[serde(default)]
    pub roi_start_cycle: Option<u64>,
    /// Architectural-commit cycle of the end marker.
    #[serde(default)]
    pub roi_end_cycle: Option<u64>,
    /// Inclusive ROI cycle count.
    #[serde(default)]
    pub roi_cycles: Option<u64>,
    /// Architectural retired instructions in the ROI, excluding markers.
    #[serde(default)]
    pub retired_in_roi: Option<u64>,
    /// Payload terminal events in the ROI, including precise traps.
    #[serde(default)]
    pub payload_terminal_count: Option<u64>,
    #[serde(default)]
    pub trap_count: Option<u64>,
}

impl HartPerfMetrics {
    pub fn mcycle_delta(&self) -> Option<u64> {
        match (self.mcycle_start, self.mcycle_end) {
            (Some(start), Some(end)) => Some(end.wrapping_sub(start)),
            _ => None,
        }
    }

    pub fn minstret_delta(&self) -> Option<u64> {
        match (self.minstret_start, self.minstret_end) {
            (Some(start), Some(end)) => Some(end.wrapping_sub(start)),
            _ => None,
        }
    }

    pub fn cpi(&self) -> Option<f64> {
        let cycles = self.mcycle_delta()? as f64;
        let insts = self.minstret_delta()? as f64;
        if insts == 0.0 {
            None
        } else {
            Some(cycles / insts)
        }
    }

    pub fn normalized_roi_cycles(&self) -> Option<u64> {
        self.roi_cycles.or_else(|| {
            self.roi_start_cycle
                .zip(self.roi_end_cycle)
                .and_then(|(start, end)| end.checked_sub(start)?.checked_add(1))
        })
    }

    pub fn roi_ipc(&self) -> Option<f64> {
        let cycles = self.normalized_roi_cycles()?;
        let insts = self.retired_in_roi?;
        if cycles == 0 {
            None
        } else {
            Some(insts as f64 / cycles as f64)
        }
    }

    pub fn roi_cpi(&self) -> Option<f64> {
        let cycles = self.normalized_roi_cycles()?;
        let insts = self.retired_in_roi?;
        if insts == 0 {
            None
        } else {
            Some(cycles as f64 / insts as f64)
        }
    }

    pub fn has_roi(&self) -> bool {
        self.roi_start_cycle.is_some()
            || self.roi_end_cycle.is_some()
            || self.roi_cycles.is_some()
            || self.retired_in_roi.is_some()
            || self.payload_terminal_count.is_some()
            || self.trap_count.is_some()
    }

    pub fn roi_is_consistent(&self) -> bool {
        let calculated = self
            .roi_start_cycle
            .zip(self.roi_end_cycle)
            .and_then(|(start, end)| end.checked_sub(start)?.checked_add(1));
        if let (Some(recorded), Some(calculated)) = (self.roi_cycles, calculated)
            && recorded != calculated
        {
            return false;
        }
        if self.has_roi()
            && (self.roi_start_cycle.is_none()
                || self.roi_end_cycle.is_none()
                || self.normalized_roi_cycles().is_none()
                || self.retired_in_roi.is_none())
        {
            return false;
        }
        if self
            .trap_count
            .zip(self.payload_terminal_count)
            .is_some_and(|(traps, terminals)| traps > terminals)
        {
            return false;
        }
        true
    }

    /// Derive CX Trace V2 ROI metrics from two marker PCs in dynamic trace
    /// order. Both marker instructions are excluded from instruction counts.
    pub fn measure_roi(
        hart: &HartExecutionOutput,
        begin_marker_pc: u64,
        end_marker_pc: u64,
    ) -> Result<Self, RoiMeasurementError> {
        let begin_index = hart
            .instructions
            .iter()
            .position(|row| row.pc == begin_marker_pc)
            .ok_or(RoiMeasurementError::MissingMarker {
                hart_id: hart.hart_id,
                marker: "begin",
                pc: begin_marker_pc,
            })?;
        let end_index = hart
            .instructions
            .iter()
            .enumerate()
            .skip(begin_index + 1)
            .find_map(|(index, row)| (row.pc == end_marker_pc).then_some(index))
            .ok_or(RoiMeasurementError::MissingMarker {
                hart_id: hart.hart_id,
                marker: "end",
                pc: end_marker_pc,
            })?;
        if end_index <= begin_index {
            return Err(RoiMeasurementError::MarkerOrder {
                hart_id: hart.hart_id,
            });
        }

        let rows = &hart.instructions[begin_index..=end_index];
        let mut tokens = BTreeSet::new();
        let mut previous_term_seq: Option<u64> = None;
        let mut previous_instret_seq: Option<u64> = None;
        let mut retired_in_roi = 0u64;
        let mut payload_terminal_count = 0u64;
        let mut trap_count = 0u64;

        for (relative_index, row) in rows.iter().enumerate() {
            let row_index = begin_index + relative_index;
            let timing = &row.timing;
            if !timing.is_v2() || !timing.is_consistent() {
                return Err(RoiMeasurementError::InvalidTerminal {
                    hart_id: hart.hart_id,
                    row_index,
                });
            }
            let token = timing.token.expect("consistent V2 timing has token");
            if !tokens.insert(token) {
                return Err(RoiMeasurementError::DuplicateToken {
                    hart_id: hart.hart_id,
                    token,
                });
            }
            let term_seq = timing.term_seq.expect("consistent V2 timing has term_seq");
            if let Some(previous) = previous_term_seq {
                let expected =
                    previous
                        .checked_add(1)
                        .ok_or(RoiMeasurementError::NonContiguousTermSeq {
                            hart_id: hart.hart_id,
                            row_index,
                            expected: previous,
                            actual: term_seq,
                        })?;
                if term_seq != expected {
                    return Err(RoiMeasurementError::NonContiguousTermSeq {
                        hart_id: hart.hart_id,
                        row_index,
                        expected,
                        actual: term_seq,
                    });
                }
            }
            previous_term_seq = Some(term_seq);

            match timing.retired {
                Some(true) => {
                    let actual = timing.instret_seq;
                    if let Some(previous) = previous_instret_seq {
                        let expected = previous.checked_add(1).ok_or(
                            RoiMeasurementError::NonContiguousInstretSeq {
                                hart_id: hart.hart_id,
                                row_index,
                                expected: previous,
                                actual,
                            },
                        )?;
                        if actual != Some(expected) {
                            return Err(RoiMeasurementError::NonContiguousInstretSeq {
                                hart_id: hart.hart_id,
                                row_index,
                                expected,
                                actual,
                            });
                        }
                    }
                    previous_instret_seq = actual;
                    if relative_index != 0 && row_index != end_index {
                        retired_in_roi = retired_in_roi.checked_add(1).ok_or(
                            RoiMeasurementError::InvalidCycleInterval {
                                hart_id: hart.hart_id,
                            },
                        )?;
                    }
                }
                Some(false) => {
                    if relative_index != 0 && row_index != end_index {
                        trap_count = trap_count.checked_add(1).ok_or(
                            RoiMeasurementError::InvalidCycleInterval {
                                hart_id: hart.hart_id,
                            },
                        )?;
                    }
                }
                None => unreachable!("consistent V2 timing has retired state"),
            }
            if relative_index != 0 && row_index != end_index {
                payload_terminal_count = payload_terminal_count.checked_add(1).ok_or(
                    RoiMeasurementError::InvalidCycleInterval {
                        hart_id: hart.hart_id,
                    },
                )?;
            }
        }

        for marker_index in [begin_index, end_index] {
            if hart.instructions[marker_index].timing.retired != Some(true) {
                return Err(RoiMeasurementError::MarkerDidNotRetire {
                    hart_id: hart.hart_id,
                    row_index: marker_index,
                });
            }
        }

        let roi_start_cycle = hart.instructions[begin_index]
            .timing
            .clk_start
            .expect("consistent V2 timing has start cycle");
        let roi_end_cycle = hart.instructions[end_index]
            .timing
            .clk_end
            .expect("consistent V2 timing has end cycle");
        let roi_cycles = roi_end_cycle
            .checked_sub(roi_start_cycle)
            .and_then(|cycles| cycles.checked_add(1))
            .ok_or(RoiMeasurementError::InvalidCycleInterval {
                hart_id: hart.hart_id,
            })?;

        Ok(Self {
            roi_start_cycle: Some(roi_start_cycle),
            roi_end_cycle: Some(roi_end_cycle),
            roi_cycles: Some(roi_cycles),
            retired_in_roi: Some(retired_in_roi),
            payload_terminal_count: Some(payload_terminal_count),
            trap_count: Some(trap_count),
            ..Self::default()
        })
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerfMetrics {
    #[serde(default)]
    pub global_cycles: Option<u64>,
    #[serde(default)]
    pub per_hart: BTreeMap<u32, HartPerfMetrics>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl PerfMetrics {
    /// Shared-clock ROI window covering every reported hart.
    pub fn aggregate_roi_window(&self) -> Option<(u64, u64, u64)> {
        if self.per_hart.is_empty() || self.per_hart.values().any(|metrics| !metrics.has_roi()) {
            return None;
        }
        let start = self
            .per_hart
            .values()
            .filter_map(|metrics| metrics.roi_start_cycle)
            .min()?;
        let end = self
            .per_hart
            .values()
            .filter_map(|metrics| metrics.roi_end_cycle)
            .max()?;
        let cycles = end.checked_sub(start)?.checked_add(1)?;
        Some((start, end, cycles))
    }

    pub fn aggregate_roi_ipc(&self) -> Option<f64> {
        let (_, _, cycles) = self.aggregate_roi_window()?;
        if cycles == 0 {
            return None;
        }
        let retired = self.per_hart.values().try_fold(0u64, |sum, metrics| {
            sum.checked_add(metrics.retired_in_roi?)
        })?;
        Some(retired as f64 / cycles as f64)
    }
}

/// Stable identity for one caller-supplied traceable instruction after the
/// input program has been flattened per hart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TraceInstId {
    pub hart_id: u32,
    pub local_index: usize,
}

impl TraceInstId {
    pub fn new(hart_id: u32, local_index: usize) -> Self {
        Self {
            hart_id,
            local_index,
        }
    }
}

/// One dynamic architectural terminal event along with its observed effects.
/// A complete per-hart trace contains one row for every retired instruction
/// and one row for every precise trap event. `trace_inst_id` points directly
/// back to the caller-supplied traceable instruction that produced a testcase
/// row. Framework rows, including every retired trap-handler instruction, use
/// `None`.
///
/// Provider obligation: in a completed execution, `register_writes` must list
/// every architectural register/CSR write attributable to this event exactly
/// once, and `memory_writes` must list every architecturally written byte and
/// its value exactly once. This applies equally to testcase code and framework
/// code such as trap handlers. An omitted write means no architectural write;
/// providers that cannot provide exhaustive rows and effects must fail the
/// execution rather than return a partial trace as complete.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsmInstructionExecution {
    pub pc: u64,
    /// Instruction bits witnessed in this dynamic terminal event. These are
    /// independent of source identity and the static dump's code version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_encoding: Option<InstructionEncoding>,
    pub instruction: RiscvInstruction,
    #[serde(default)]
    pub source_annotation: Option<String>,
    #[serde(default)]
    pub trace_inst_id: Option<TraceInstId>,
    #[serde(default)]
    pub exceptions: Vec<ExceptionCause>,
    /// Complete architectural register and CSR writes produced by this event.
    #[serde(default)]
    pub register_writes: Vec<RegisterValue>,
    /// Complete per-byte architectural memory writes produced by this event.
    #[serde(default)]
    pub memory_writes: Vec<MemValue>,
    /// Direct, provider-side load observations when this trace row's source
    /// exposes them. `None` means unavailable/unknown, not that the instruction
    /// performed no memory read. This field is intentionally independent from
    /// register writebacks and store events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_reads: Option<Vec<MemoryReadObservation>>,
    #[serde(default)]
    pub timing: InstructionTiming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionEncoding {
    pub word: u32,
    pub size_bytes: u8,
}

impl InstructionEncoding {
    pub fn is_well_formed(self) -> bool {
        match self.size_bytes {
            2 => self.word <= u32::from(u16::MAX) && self.word & 3 != 3,
            4 => self.word & 3 == 3 && self.word & 0x1f != 0x1f,
            _ => false,
        }
    }
    pub fn bytes(self) -> Option<Vec<u8>> {
        self.is_well_formed()
            .then(|| self.word.to_le_bytes()[..usize::from(self.size_bytes)].to_vec())
    }
}

/// Output for a single hart. The row order follows the implementation trace.
///
/// A successfully completed provider execution must return an exhaustive trace:
/// every dynamic retired instruction and precise trap event in the execution
/// interval appears exactly once, including unmapped framework code and trap
/// handlers. Testcase rows carry `trace_inst_id`; framework rows carry `None`.
/// Each row's register and byte-write lists are complete, as specified by
/// [`AsmInstructionExecution`]. Providers must not report `Completed` or
/// return a successful [`ExecutionOutput`] when any instruction row or
/// architectural write was dropped, filtered, truncated, or left unavailable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HartExecutionOutput {
    pub hart_id: u32,
    #[serde(default)]
    pub instructions: Vec<AsmInstructionExecution>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionOutput {
    #[serde(default)]
    pub per_hart: BTreeMap<u32, HartExecutionOutput>,
    pub core_id: String,
    pub isa_base: ISABase,
    #[serde(default)]
    pub perf: PerfMetrics,
}

impl ExecutionOutput {
    pub fn empty(core_id: impl Into<String>, isa_base: ISABase) -> Self {
        Self {
            per_hart: BTreeMap::new(),
            core_id: core_id.into(),
            isa_base,
            perf: PerfMetrics::default(),
        }
    }

    pub fn empty_for_harts(
        core_id: impl Into<String>,
        isa_base: ISABase,
        hart_ids: impl IntoIterator<Item = u32>,
    ) -> Self {
        let mut output = Self::empty(core_id, isa_base);
        output.per_hart = hart_ids
            .into_iter()
            .map(|hart_id| (hart_id, HartExecutionOutput::empty(hart_id)))
            .collect();
        output
    }

    pub fn instruction_count(&self) -> usize {
        self.per_hart
            .values()
            .map(HartExecutionOutput::instruction_count)
            .sum::<usize>()
    }

    pub fn normalize(
        &mut self,
        mem_range: (u64, u64),
        test_register_config: &RegisterOperandConfig,
        temp_register_num_range: (u8, u8),
    ) -> Result<(), NormalizeError> {
        let regions = MemoryObservationRegions::for_program_memory(mem_range)?;
        self.normalize_with_memory_observation_regions(
            &regions,
            test_register_config,
            temp_register_num_range,
        )
    }

    pub fn normalize_with_memory_observation_regions(
        &mut self,
        regions: &MemoryObservationRegions,
        test_register_config: &RegisterOperandConfig,
        temp_register_num_range: (u8, u8),
    ) -> Result<(), NormalizeError> {
        for hart in self.per_hart.values_mut() {
            hart.normalize_with_memory_observation_regions(
                self.isa_base,
                regions,
                test_register_config,
                temp_register_num_range,
            )?;
        }

        Ok(())
    }
}

fn normalize_register_writes(
    regs: &mut Vec<RegisterValue>,
    _isa_base: ISABase,
    _test_register_config: &RegisterOperandConfig,
    _temp_min: u8,
    _temp_max: u8,
) -> Result<(), NormalizeError> {
    // This crate transports provider output. It must not validate an observed
    // value against an assumed ISA result or width: preserving the raw value
    // lets the multi-provider comparator report trace differences directly.
    let _ = regs;
    Ok(())
}

fn normalize_memory_writes_with_regions(
    mems: &mut Vec<MemValue>,
    regions: &MemoryObservationRegions,
) -> Result<(), NormalizeError> {
    // Canonicalize addresses that belong to known provider-relative memory
    // regions, but keep every other observed write at its original address.
    // Dropping an unmapped write would hide a provider difference before the
    // comparator sees it.
    for mem_val in mems {
        if let Some(canonical) = regions.canonicalize_address(mem_val.addr) {
            mem_val.addr = canonical;
        }
    }
    Ok(())
}

fn normalize_memory_reads_with_regions(
    reads: &mut Option<Vec<MemoryReadObservation>>,
    regions: &MemoryObservationRegions,
) {
    let Some(reads) = reads else {
        return;
    };
    for read in reads {
        if let Some(canonical) = regions.canonicalize_address(read.address) {
            read.address = canonical;
        }
        if let Some(read_from) = &mut read.read_from {
            for byte in read_from {
                if let Some(canonical) = regions.canonicalize_address(byte.address) {
                    byte.address = canonical;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize_asm_instruction(
    asm: &mut AsmInstructionExecution,
    isa_base: ISABase,
    test_register_config: &RegisterOperandConfig,
    temp_min: u8,
    temp_max: u8,
    regions: &MemoryObservationRegions,
) -> Result<(), NormalizeError> {
    normalize_register_writes(
        &mut asm.register_writes,
        isa_base,
        test_register_config,
        temp_min,
        temp_max,
    )?;
    normalize_memory_writes_with_regions(&mut asm.memory_writes, regions)?;
    normalize_memory_reads_with_regions(&mut asm.memory_reads, regions);
    Ok(())
}

impl HartExecutionOutput {
    pub fn empty(hart_id: u32) -> Self {
        Self {
            hart_id,
            instructions: Vec::new(),
        }
    }

    /// Total number of retired asm rows on this hart.
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    pub fn trace_inst_count(&self) -> usize {
        self.instructions
            .iter()
            .filter(|instruction| instruction.trace_inst_id.is_some())
            .count()
    }

    pub fn iter_source_asm(&self) -> impl Iterator<Item = &AsmInstructionExecution> + '_ {
        self.instructions
            .iter()
            .filter(|instruction| instruction.trace_inst_id.is_some())
    }

    pub fn iter_asm(&self) -> impl Iterator<Item = &AsmInstructionExecution> + '_ {
        self.instructions.iter()
    }

    pub fn normalize(
        &mut self,
        isa_base: ISABase,
        mem_range: (u64, u64),
        test_register_config: &RegisterOperandConfig,
        temp_register_num_range: (u8, u8),
    ) -> Result<(), NormalizeError> {
        let regions = MemoryObservationRegions::for_program_memory(mem_range)?;
        self.normalize_with_memory_observation_regions(
            isa_base,
            &regions,
            test_register_config,
            temp_register_num_range,
        )
    }

    pub fn normalize_with_memory_observation_regions(
        &mut self,
        isa_base: ISABase,
        regions: &MemoryObservationRegions,
        test_register_config: &RegisterOperandConfig,
        temp_register_num_range: (u8, u8),
    ) -> Result<(), NormalizeError> {
        let (temp_min, temp_max) = temp_register_num_range;

        for asm in &mut self.instructions {
            normalize_asm_instruction(
                asm,
                isa_base,
                test_register_config,
                temp_min,
                temp_max,
                regions,
            )?;
        }

        Ok(())
    }
}

