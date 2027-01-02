//! Core platform-agnostic dictation engine for Localmoco.
//!
//! Native macOS and Windows shells call into this crate (through `localmoco-ffi`)
//! to drive audio ingestion, streaming ASR, local/hybrid text cleanup, and
//! privacy-aware context policies.

pub mod asr;
pub mod audio;
pub mod cleanup;
pub mod config;
pub mod context;
pub mod engine;
pub mod error;
pub mod model_store;
pub mod models;
pub mod onnx;
pub mod pipeline;
pub mod wav;

pub use asr::{
    AudioChunk, BoundedChunkTranscript, PARAKEET_CHUNK_OVERLAP_SAMPLES, PARAKEET_WINDOW_SAMPLES,
    decode_sentencepiece_pieces, is_special_asr_token, merge_bounded_chunk_transcripts,
    merge_chunk_transcripts, plan_audio_chunks,
};
pub use audio::{
    AudioEnhancer, AudioFormat, AudioFrame, EnergyVad, FrameChunker, MAX_TURN_WINDOW_SAMPLES,
    PassthroughEnhancer, SilenceTimeoutTurnDetector, TurnDecision, TurnDetector,
    TurnEvaluationInput, VadEngine, VadState,
};
pub use cleanup::{
    AppTone, CleanupPrompt, CleanupPromptFormat, FLOWSCRIBE_SYSTEM_PROMPT, FormattedCleanupPrompt,
    HybridCleanupEngine, PLAIN_CLEANUP_SYSTEM_PROMPT, QWEN3_NO_THINK_PREFILL,
    RuleBasedCleanupEngine, S1_MINI_SYSTEM_PROMPT, STATIC_CLEANUP_SYSTEM_PROMPT,
    build_cleanup_prompt, build_cleanup_prompt_for_model, build_llama_completion_payload,
    build_llama_server_args, cleanup_prompt_format_for_model, infer_app_tone,
    sanitize_llm_cleanup_output, should_use_cleanup_fast_path,
};
pub use config::{
    AppConfig, AudioFrontendConfig, ConfigDiagnostic, DiagnosticSeverity, HudPlacement,
    RuntimeMemoryConfig,
};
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
    CompatibilityStatus, LanguageCapability, LanguagePreference, MODEL_MIRROR_BASE_URL, MemoryTier,
    MetricSource, ModelDescriptor, ModelKind, ModelMetrics, ModelRuntime, Sha256Hasher,
    builtin_models, check_language_compatibility, find_model, models_by_kind, sha256_hex,
    verify_sha256,
};
pub use onnx::{
    OnnxSession, OnnxValue, SILERO_CHUNK_SAMPLES, SILERO_CONTEXT_SAMPLES, SILERO_STATE_LEN,
    STAGE0_SAMPLE_RATE_HZ, SileroVadOnnx, SmartTurnOnnx, WHISPER_HOP_LENGTH, WHISPER_N_FFT,
    WHISPER_N_FRAMES, WHISPER_N_MELS, WhisperMelExtractor,
};
pub use pipeline::{AudioStep, DictationOutput, DictationSession, SessionState};
pub use wav::parse_wav_pcm16_mono;
