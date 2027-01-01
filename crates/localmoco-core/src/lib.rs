//! Core platform-agnostic dictation engine for Localmoco.
//!
//! Native macOS and Windows shells call into this crate (through `localmoco-ffi`)
//! to drive audio ingestion, streaming ASR, local/hybrid text cleanup, and
//! privacy-aware context policies.

pub mod audio;
pub mod context;
pub mod engine;
pub mod error;
pub mod pipeline;

pub use audio::{AudioFormat, AudioFrame, VadState};
pub use context::{ActiveAppContext, PrivacyPolicy};
pub use engine::{
    CleanupEngine, CleanupRequest, CleanupRoute, NoopCleanupEngine, TranscriptChunk,
    TranscriptionEngine,
};
pub use error::CoreError;
pub use pipeline::{DictationOutput, DictationSession, SessionState};
