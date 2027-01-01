//! Core platform-agnostic dictation engine for Localmoco.
//!
//! Native macOS and Windows shells call into this crate (through `localmoco-ffi`)
//! to drive audio ingestion, streaming ASR, local/hybrid text cleanup, and
//! privacy-aware context policies.

pub mod audio;
pub mod cleanup;
pub mod config;
pub mod context;
pub mod engine;
pub mod error;
pub mod model_store;
pub mod models;
pub mod pipeline;
pub mod wav;

pub use audio::{AudioFormat, AudioFrame, EnergyVad, FrameChunker, VadEngine, VadState};
pub use cleanup::{
    AppTone, CleanupPrompt, HybridCleanupEngine, RuleBasedCleanupEngine,
    STATIC_CLEANUP_SYSTEM_PROMPT, build_cleanup_prompt, infer_app_tone,
};
pub use config::{AppConfig, ConfigDiagnostic, DiagnosticSeverity, HudPlacement};
pub use context::{
    ActiveAppContext, PrivacyPolicy, extract_window_vocabulary_hints, merge_vocabulary_hints,
};
pub use engine::{
    CleanupEngine, CleanupRequest, CleanupRoute, NoopCleanupEngine, TranscriptChunk,
    TranscriptionEngine,
};
pub use error::CoreError;
pub use model_store::{ModelInstallStatus, ModelStore};
pub use models::{
    CompatibilityStatus, LanguageCapability, LanguagePreference, MemoryTier, MetricSource,
    ModelDescriptor, ModelKind, ModelMetrics, ModelRuntime, Sha256Hasher, builtin_models,
    check_language_compatibility, find_model, models_by_kind, sha256_hex, verify_sha256,
};
pub use pipeline::{DictationOutput, DictationSession, SessionState};
pub use wav::parse_wav_pcm16_mono;
