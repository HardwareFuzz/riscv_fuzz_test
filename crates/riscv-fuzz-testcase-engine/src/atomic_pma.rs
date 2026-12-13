//! Provider-pair atomic memory-operation evidence.
//!
//! The fragment generator may only emit an atomic shared update when every
//! selected provider attests an atomic PMA that covers the access width. This
//! type carries that evidence from the provider-pair gate into the request
//! builder, so a width the configuration enables but the providers do not
//! declare is never emitted.

/// Provider-pair atomic evidence used by the fragment request builder.
///
/// `enabled = false` is the fail-closed state used when one selected provider
/// has no declaration. `unrestricted()` exists only for library callers that
/// have no provider pair; the diff runner always supplies a metadata-derived
/// value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactAtomicPmaEligibility {
    pub enabled: bool,
    pub widths_bytes: Vec<u8>,
    pub supports_lrsc: bool,
    pub supports_cas: bool,
}

impl ExactAtomicPmaEligibility {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            widths_bytes: Vec::new(),
            supports_lrsc: false,
            supports_cas: false,
        }
    }

    pub fn unrestricted() -> Self {
        Self {
            enabled: true,
            widths_bytes: vec![1, 2, 4, 8],
            supports_lrsc: true,
            supports_cas: true,
        }
    }

    pub fn allows_width(&self, width_bytes: u8) -> bool {
        self.enabled && self.widths_bytes.contains(&width_bytes)
    }
}
