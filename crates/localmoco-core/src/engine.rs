use crate::audio::AudioFrame;
use crate::context::ActiveAppContext;
use crate::error::CoreError;
use crate::models::LanguagePreference;

/// Partial or finalized transcript produced by a `TranscriptionEngine`.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptChunk {
    pub text: String,
    /// Normalized confidence estimate in `0.0..=1.0`.
    pub confidence: f32,
    pub is_final: bool,
}

/// Port implemented by local ASR backends (CoreML/FluidAudio, `sherpa-onnx`, Moonshine, `whisper.cpp`).
pub trait TranscriptionEngine {
    /// Human-readable engine identifier (e.g. `"parakeet-tdt-v3-coreml"`).
    fn id(&self) -> &'static str;

    /// Optionally preloads model weights into memory ahead of the first dictation.
    fn warmup(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Optionally releases warm weights after an idle period to preserve `<40 MB` idle RAM.
    fn unload(&mut self) {}

    /// Ingest a live PCM audio frame while recording and optionally return an updated partial hypothesis.
    fn push_audio(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError>;

    /// Flush the tail buffer on hotkey release and return the final raw transcript.
    fn finalize(&mut self) -> Result<TranscriptChunk, CoreError>;

    /// Discard in-flight audio state when the user cancels a dictation.
    fn reset(&mut self);
}

/// Which backend handled post-processing cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleanupRoute {
    Local,
    CloudBoost,
}

/// Input to a `CleanupEngine` that turns raw ASR text into polished cursor-ready prose.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanupRequest<'a> {
    pub raw_text: &'a str,
    pub confidence: f32,
    pub context: &'a ActiveAppContext,
    pub language: &'a LanguagePreference,
    pub route: CleanupRoute,
}

/// Port implemented by local tiny LLMs (e.g. Qwen3.5 / Gemma 4) or optional cloud cleanup.
pub trait CleanupEngine {
    /// Optionally preloads weights and prefills the static system prompt KV cache.
    fn warmup(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Releases warm weights after an idle period to preserve `<40 MB` idle RAM.
    fn unload(&mut self) {}

    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError>;
}

/// Default pass-through cleanup engine that trims whitespace without modifying wording.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopCleanupEngine;

impl CleanupEngine for NoopCleanupEngine {
    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
        Ok(request.raw_text.trim().to_string())
    }
}
