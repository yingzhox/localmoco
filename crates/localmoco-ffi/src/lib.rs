//! Thin FFI boundary crate bridging `localmoco-core` to Swift (macOS) and WinUI/C# (Windows).
//!
//! `UniFFI` bindings will live here once the first native audio/ASR engine slice is wired in.

use localmoco_core::AudioFormat;

/// Returns the crate version string for smoke-testing native shell linkage.
#[must_use]
pub const fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the expected PCM input sample rate in Hz (`16_000`).
#[must_use]
pub const fn default_sample_rate_hz() -> u32 {
    AudioFormat::asr_default().sample_rate_hz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_expected_defaults() {
        assert_eq!(core_version(), "0.1.0");
        assert_eq!(default_sample_rate_hz(), 16_000);
    }
}
