//! Declared limits and derived capabilities of the current execution trace ABI.
//!
//! `AsmInstructionExecution` always records architectural writes and can carry
//! provider-conditional direct load observations. Source-register values and
//! generic byte-level read-from identities remain unavailable today. Runtime
//! interaction reports may therefore infer a narrow published-payload witness
//! from linked instruction semantics, observed writes, and a unique-writer
//! contract; they must not describe that inference as a directly observed
//! generic read-from identity.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct EvidenceCapability {
    /// `unavailable`, `derived_restricted`, or `provider_conditional`.
    pub(crate) status: &'static str,
    /// What the trace ABI supplies, or the evidence required for a derivation.
    pub(crate) basis: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct FragmentEvidenceCapabilities {
    pub(crate) source_register_read_values: EvidenceCapability,
    pub(crate) load_effective_addresses: EvidenceCapability,
    pub(crate) direct_load_address_width_and_value: EvidenceCapability,
    pub(crate) direct_load_read_from_store_identity: EvidenceCapability,
    pub(crate) generic_load_read_from_store_identity: EvidenceCapability,
    pub(crate) fixed_published_payload_read_from_witness: EvidenceCapability,
}

pub(crate) const fn current_fragment_evidence_capabilities() -> FragmentEvidenceCapabilities {
    FragmentEvidenceCapabilities {
        source_register_read_values: EvidenceCapability {
            status: "unavailable",
            basis: "AsmInstructionExecution carries architectural register writes, not the values read from source operands",
        },
        load_effective_addresses: EvidenceCapability {
            status: "derived_restricted",
            basis: "fallback reconstruction from the final linked fixed memory operand and prior observed base/index-register writes; direct provider load observations are separately reported and are not available from every provider",
        },
        direct_load_address_width_and_value: EvidenceCapability {
            status: "provider_conditional",
            basis: "typed AsmInstructionExecution memory_reads observations are direct provider events; currently populated only from CVA6 CX Trace V2 RVFI scalar-integer-load rows whose address mask matches the decoded width; all other providers, token-less rows, and unsupported encodings remain unknown",
        },
        direct_load_read_from_store_identity: EvidenceCapability {
            status: "unavailable",
            basis: "the current CVA6 RVFI load sideband reports address, mask, and architectural load result but no supplying store event; the typed optional read_from field remains absent, and other providers remain unknown",
        },
        generic_load_read_from_store_identity: EvidenceCapability {
            status: "unavailable",
            basis: "no current provider reports byte-level read-from store identity; per-hart rows also have no shared cross-hart event order",
        },
        fixed_published_payload_read_from_witness: EvidenceCapability {
            status: "derived_restricted",
            basis: "requires a linked fixed-width scalar store/load pair, matching reconstructed addresses, complete observed store bytes, the observed load result under its linked sign/width rule, a unique in-fragment writer, and complete provider/hart traces",
        },
    }
}

impl Default for FragmentEvidenceCapabilities {
    fn default() -> Self {
        current_fragment_evidence_capabilities()
    }
}
