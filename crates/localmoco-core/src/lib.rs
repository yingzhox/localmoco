//! Core platform-agnostic dictation engine for Localmoco.
//!
//! Native macOS and Windows shells call into this crate (through `localmoco-ffi`)
//! to drive audio ingestion, streaming ASR, local/hybrid text cleanup, and
//! privacy-aware context policies.

pub mod audio;
pub mod config;
pub mod context;
pub mod engine;
pub mod error;
pub mod models;
pub mod pipeline;

pub use audio::{AudioFormat, AudioFrame, VadState};
pub use config::{AppConfig, ConfigDiagnostic, DiagnosticSeverity, HudPlacement};
pub use context::{ActiveAppContext, PrivacyPolicy};
pub use engine::{
    CleanupEngine, CleanupRequest, CleanupRoute, NoopCleanupEngine, TranscriptChunk,
    TranscriptionEngine,
};
pub use error::CoreError;
pub use models::{
    CompatibilityStatus, LanguageCapability, LanguagePreference, ModelDescriptor, ModelKind,
    ModelRuntime, builtin_models, check_language_compatibility, find_model, models_by_kind,
    sha256_hex, verify_sha256,
};
pub use pipeline::{DictationOutput, DictationSession, SessionState};
