use std::collections::VecDeque;

use crate::audio::{
    AudioEnhancer, AudioFormat, AudioFrame, EnergyVad, MAX_TURN_WINDOW_SAMPLES,
    PassthroughEnhancer, SilenceTimeoutTurnDetector, TurnDecision, TurnDetector,
    TurnEvaluationInput, VadEngine, VadState,
};
use crate::context::{ActiveAppContext, PrivacyPolicy};
use crate::engine::{
    CleanupEngine, CleanupRequest, CleanupRoute, TranscriptChunk, TranscriptionEngine,
};
use crate::error::CoreError;
use crate::models::LanguagePreference;

/// Lifecycle state of a push-to-talk or toggle dictation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    Recording,
    Finalizing,
}

impl SessionState {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Recording => "Recording",
            Self::Finalizing => "Finalizing",
        }
    }
}

/// Final output returned to the native shell for cursor injection.
#[derive(Debug, Clone, PartialEq)]
pub struct DictationOutput {
    pub raw_text: String,
    pub cleaned_text: String,
    pub confidence: f32,
    pub cleanup_route: CleanupRoute,
    pub audio_duration_ms: u64,
}

/// Per-frame output emitted by [`DictationSession::push_audio_step`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioStep {
    /// Optional streaming partial transcript emitted when VAD forwarded speech to ASR.
    pub partial: Option<TranscriptChunk>,
    /// Voice activity verdict after optional Stage-0 denoising.
    pub vad_state: VadState,
    /// Optional semantic/timeout end-of-turn verdict (populated only during Hands-Free pauses).
    pub turn_decision: Option<TurnDecision>,
}

/// Platform-agnostic dictation session orchestrator.
///
/// Pipeline order while recording:
/// `AudioEnhancer (Clear Voice) -> VadEngine -> TurnDetector (Hands-Free pauses) -> TranscriptionEngine`.
#[derive(Debug)]
pub struct DictationSession<
    T,
    C,
    E = PassthroughEnhancer,
    V = EnergyVad,
    D = SilenceTimeoutTurnDetector,
> {
    asr: T,
    cleanup: C,
    enhancer: E,
    vad: V,
    turn_detector: D,
    format: AudioFormat,
    privacy: PrivacyPolicy,
    language: LanguagePreference,
    active_language: LanguagePreference,
    state: SessionState,
    active_context: ActiveAppContext,
    vad_gating_enabled: bool,
    hands_free: bool,
    recorded_ms: u64,
    voiced_speech_ms: u64,
    trailing_silence_ms: u64,
    last_turn_eval_silence_ms: Option<u64>,
    last_turn_decision: Option<TurnDecision>,
    turn_audio_window: VecDeque<f32>,
    turn_eval_frame: AudioFrame,
}

impl<T, C> DictationSession<T, C, PassthroughEnhancer, EnergyVad, SilenceTimeoutTurnDetector>
where
    T: TranscriptionEngine,
    C: CleanupEngine,
{
    #[must_use]
    pub fn new(asr: T, cleanup: C, privacy: PrivacyPolicy) -> Self {
        let default_language = LanguagePreference::default();
        let format = AudioFormat::asr_default();
        Self {
            asr,
            cleanup,
            enhancer: PassthroughEnhancer,
            vad: EnergyVad::default(),
            turn_detector: SilenceTimeoutTurnDetector::default(),
            format,
            privacy,
            language: default_language.clone(),
            active_language: default_language,
            state: SessionState::Idle,
            active_context: ActiveAppContext::default(),
            vad_gating_enabled: false,
            hands_free: false,
            recorded_ms: 0,
            voiced_speech_ms: 0,
            trailing_silence_ms: 0,
            last_turn_eval_silence_ms: None,
            last_turn_decision: None,
            turn_audio_window: VecDeque::new(),
            turn_eval_frame: AudioFrame {
                samples: Vec::new(),
                sample_rate_hz: format.sample_rate_hz,
            },
        }
    }
}

impl<T, C, E, V, D> DictationSession<T, C, E, V, D>
where
    T: TranscriptionEngine,
    C: CleanupEngine,
    E: AudioEnhancer,
    V: VadEngine,
    D: TurnDetector,
{
    /// Enables or disables dropping `VadState::Silence` frames before forwarding audio to ASR.
    ///
    /// Defaults to `false` on [`DictationSession::new`] so existing callers that forward raw or
    /// pre-filtered audio to an ASR engine retain unconditional frame delivery.
    #[must_use]
    pub const fn with_vad_gating(mut self, enabled: bool) -> Self {
        self.vad_gating_enabled = enabled;
        self
    }

    /// Replaces the Stage-0 speech enhancement engine (default: [`PassthroughEnhancer`]).
    #[must_use]
    pub fn with_enhancer<E2: AudioEnhancer>(
        self,
        enhancer: E2,
    ) -> DictationSession<T, C, E2, V, D> {
        DictationSession {
            asr: self.asr,
            cleanup: self.cleanup,
            enhancer,
            vad: self.vad,
            turn_detector: self.turn_detector,
            format: self.format,
            privacy: self.privacy,
            language: self.language,
            active_language: self.active_language,
            state: self.state,
            active_context: self.active_context,
            vad_gating_enabled: self.vad_gating_enabled,
            hands_free: self.hands_free,
            recorded_ms: self.recorded_ms,
            voiced_speech_ms: self.voiced_speech_ms,
            trailing_silence_ms: self.trailing_silence_ms,
            last_turn_eval_silence_ms: self.last_turn_eval_silence_ms,
            last_turn_decision: self.last_turn_decision,
            turn_audio_window: self.turn_audio_window,
            turn_eval_frame: self.turn_eval_frame,
        }
    }

    /// Replaces the Stage-0 voice activity detector (default: [`EnergyVad`]).
    #[must_use]
    pub fn with_vad<V2: VadEngine>(self, vad: V2) -> DictationSession<T, C, E, V2, D> {
        DictationSession {
            asr: self.asr,
            cleanup: self.cleanup,
            enhancer: self.enhancer,
            vad,
            turn_detector: self.turn_detector,
            format: self.format,
            privacy: self.privacy,
            language: self.language,
            active_language: self.active_language,
            state: self.state,
            active_context: self.active_context,
            vad_gating_enabled: self.vad_gating_enabled,
            hands_free: self.hands_free,
            recorded_ms: self.recorded_ms,
            voiced_speech_ms: self.voiced_speech_ms,
            trailing_silence_ms: self.trailing_silence_ms,
            last_turn_eval_silence_ms: self.last_turn_eval_silence_ms,
            last_turn_decision: self.last_turn_decision,
            turn_audio_window: self.turn_audio_window,
            turn_eval_frame: self.turn_eval_frame,
        }
    }

    /// Replaces the Hands-Free end-of-turn detector (default: [`SilenceTimeoutTurnDetector`]).
    #[must_use]
    pub fn with_turn_detector<D2: TurnDetector>(
        self,
        turn_detector: D2,
    ) -> DictationSession<T, C, E, V, D2> {
        DictationSession {
            asr: self.asr,
            cleanup: self.cleanup,
            enhancer: self.enhancer,
            vad: self.vad,
            turn_detector,
            format: self.format,
            privacy: self.privacy,
            language: self.language,
            active_language: self.active_language,
            state: self.state,
            active_context: self.active_context,
            vad_gating_enabled: self.vad_gating_enabled,
            hands_free: self.hands_free,
            recorded_ms: self.recorded_ms,
            voiced_speech_ms: self.voiced_speech_ms,
            trailing_silence_ms: self.trailing_silence_ms,
            last_turn_eval_silence_ms: self.last_turn_eval_silence_ms,
            last_turn_decision: self.last_turn_decision,
            turn_audio_window: self.turn_audio_window,
            turn_eval_frame: self.turn_eval_frame,
        }
    }

    /// Updates the VAD engine in place (for example when sensitivity changes while idle).
    pub fn set_vad(&mut self, vad: V) {
        self.vad = vad;
    }

    /// Updates the Hands-Free turn detector in place (for example when timeout changes while idle).
    pub fn set_turn_detector(&mut self, turn_detector: D) {
        self.turn_detector = turn_detector;
    }

    /// Configures the active language preference (e.g., single language, auto-detect, or code-switching).
    #[must_use]
    pub fn with_language(mut self, language: LanguagePreference) -> Self {
        self.language = language.clone();
        self.active_language = language;
        self
    }

    /// Updates the language preference for subsequent dictations.
    pub fn set_language(&mut self, language: LanguagePreference) {
        self.language = language;
    }

    #[must_use]
    pub const fn language(&self) -> &LanguagePreference {
        &self.language
    }

    #[must_use]
    pub const fn state(&self) -> SessionState {
        self.state
    }

    #[must_use]
    pub const fn is_hands_free(&self) -> bool {
        self.hands_free
    }

    /// Duration of active voiced speech (excluding VAD hangover frames) in the current turn.
    #[must_use]
    pub const fn speech_duration_ms(&self) -> u64 {
        self.voiced_speech_ms
    }

    #[must_use]
    pub const fn trailing_silence_ms(&self) -> u64 {
        self.trailing_silence_ms
    }

    #[must_use]
    pub const fn last_turn_decision(&self) -> Option<TurnDecision> {
        self.last_turn_decision
    }

    #[must_use]
    pub const fn expected_format(&self) -> AudioFormat {
        self.format
    }

    /// Transitions `Idle -> Recording` for Push-to-Talk dictation.
    pub fn start(&mut self, context: ActiveAppContext) -> Result<(), CoreError> {
        self.start_internal(context, false)
    }

    /// Transitions `Idle -> Recording` for Hands-Free (`2× Right ⌘`) dictation with turn detection.
    pub fn start_hands_free(&mut self, context: ActiveAppContext) -> Result<(), CoreError> {
        self.start_internal(context, true)
    }

    fn start_internal(
        &mut self,
        context: ActiveAppContext,
        hands_free: bool,
    ) -> Result<(), CoreError> {
        if self.state != SessionState::Idle {
            return Err(CoreError::InvalidTransition {
                from: self.state.as_str(),
                action: "start",
            });
        }
        self.reset_frontend();
        self.asr.reset();
        self.active_context = context;
        self.active_language = self.language.clone();
        self.hands_free = hands_free;
        self.state = SessionState::Recording;
        Ok(())
    }

    /// Feeds live PCM audio through `AudioEnhancer -> VadEngine -> TurnDetector -> TranscriptionEngine`
    /// and returns any streaming partial transcript emitted for voiced speech.
    pub fn push_audio(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError> {
        Ok(self.push_audio_step(frame)?.partial)
    }

    /// Feeds live PCM audio through the full Stage-0 frontend pipeline and returns the
    /// streaming partial transcript, VAD state, and optional Hands-Free turn verdict.
    pub fn push_audio_step(&mut self, frame: &AudioFrame) -> Result<AudioStep, CoreError> {
        if self.state != SessionState::Recording {
            return Err(CoreError::InvalidTransition {
                from: self.state.as_str(),
                action: "push_audio",
            });
        }
        if frame.sample_rate_hz != self.format.sample_rate_hz {
            return Err(CoreError::UnsupportedAudioFormat {
                expected_hz: self.format.sample_rate_hz,
                actual_hz: frame.sample_rate_hz,
            });
        }

        let enhanced = self.enhancer.enhance(frame)?;
        if enhanced.sample_rate_hz != self.format.sample_rate_hz {
            return Err(CoreError::UnsupportedAudioFormat {
                expected_hz: self.format.sample_rate_hz,
                actual_hz: enhanced.sample_rate_hz,
            });
        }

        if self.hands_free && self.turn_detector.needs_audio_window() {
            self.append_turn_window(&enhanced.samples);
        }

        let frame_ms = enhanced.duration_ms();
        let vad_state = self.vad.classify(&enhanced);

        match vad_state {
            VadState::Speech => {
                self.recorded_ms = self.recorded_ms.saturating_add(frame_ms);
                if !self.vad.in_hangover() {
                    self.voiced_speech_ms = self.voiced_speech_ms.saturating_add(frame_ms);
                }
                self.trailing_silence_ms = 0;
                self.last_turn_eval_silence_ms = None;
                self.last_turn_decision = None;
                let partial = self.asr.push_audio(&enhanced)?;
                Ok(AudioStep {
                    partial,
                    vad_state,
                    turn_decision: None,
                })
            }
            VadState::Silence => {
                self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(frame_ms);
                let partial = if self.vad_gating_enabled {
                    None
                } else {
                    self.recorded_ms = self.recorded_ms.saturating_add(frame_ms);
                    self.asr.push_audio(&enhanced)?
                };
                let turn_decision = self.maybe_evaluate_turn()?;
                Ok(AudioStep {
                    partial,
                    vad_state,
                    turn_decision,
                })
            }
        }
    }

    /// Transitions `Recording -> Finalizing -> Idle` on hotkey release or turn completion.
    pub fn finish(&mut self) -> Result<DictationOutput, CoreError> {
        if self.state != SessionState::Recording {
            return Err(CoreError::InvalidTransition {
                from: self.state.as_str(),
                action: "finish",
            });
        }
        self.state = SessionState::Finalizing;
        let audio_duration_ms = self.recorded_ms;

        let finalize_result = self.asr.finalize();
        let raw_chunk = match finalize_result {
            Ok(chunk) => chunk,
            Err(err) => {
                self.reset_frontend();
                self.hands_free = false;
                self.state = SessionState::Idle;
                return Err(err);
            }
        };

        let route = if self
            .privacy
            .should_escalate_to_cloud(&self.active_context.app_id, raw_chunk.confidence)
        {
            CleanupRoute::CloudBoost
        } else {
            CleanupRoute::Local
        };

        let request = CleanupRequest {
            raw_text: &raw_chunk.text,
            confidence: raw_chunk.confidence,
            context: &self.active_context,
            language: &self.active_language,
            route,
        };

        let cleaned_result = self.cleanup.clean(&request);
        self.reset_frontend();
        self.hands_free = false;
        self.state = SessionState::Idle;
        let cleaned_text = cleaned_result?;

        Ok(DictationOutput {
            raw_text: raw_chunk.text,
            cleaned_text,
            confidence: raw_chunk.confidence,
            cleanup_route: route,
            audio_duration_ms,
        })
    }

    /// Cancels an active dictation and discards buffered audio.
    pub fn cancel(&mut self) {
        self.reset_frontend();
        self.asr.reset();
        self.hands_free = false;
        self.state = SessionState::Idle;
    }

    /// Releases resident Stage-0 frontend, ASR, and cleanup model weights when idle to keep
    /// background memory usage under the `<40 MB` idle RAM target.
    /// Returns `true` if models were unloaded, or `false` if a dictation is active.
    pub fn unload_idle_models(&mut self) -> bool {
        if self.state != SessionState::Idle {
            return false;
        }
        self.enhancer.unload();
        self.vad.unload();
        self.turn_detector.unload();
        self.asr.unload();
        self.cleanup.unload();
        self.turn_audio_window.clear();
        self.turn_audio_window.shrink_to_fit();
        self.turn_eval_frame.samples.clear();
        self.turn_eval_frame.samples.shrink_to_fit();
        true
    }

    fn reset_frontend(&mut self) {
        self.enhancer.reset();
        self.vad.reset();
        self.turn_detector.reset();
        self.recorded_ms = 0;
        self.voiced_speech_ms = 0;
        self.trailing_silence_ms = 0;
        self.last_turn_eval_silence_ms = None;
        self.last_turn_decision = None;
        self.turn_audio_window.clear();
    }

    fn append_turn_window(&mut self, samples: &[f32]) {
        if samples.len() >= MAX_TURN_WINDOW_SAMPLES {
            self.turn_audio_window.clear();
            self.turn_audio_window
                .extend(&samples[samples.len() - MAX_TURN_WINDOW_SAMPLES..]);
            return;
        }
        let overflow = self
            .turn_audio_window
            .len()
            .saturating_add(samples.len())
            .saturating_sub(MAX_TURN_WINDOW_SAMPLES);
        if overflow > 0 {
            self.turn_audio_window.drain(..overflow);
        }
        self.turn_audio_window.extend(samples);
    }

    fn maybe_evaluate_turn(&mut self) -> Result<Option<TurnDecision>, CoreError> {
        if !self.hands_free || self.voiced_speech_ms == 0 {
            return Ok(None);
        }
        let min_pause = self.turn_detector.min_pause_ms();
        let interval = self.turn_detector.eval_interval_ms();
        if self.trailing_silence_ms < min_pause {
            return Ok(None);
        }
        if let Some(prev) = self.last_turn_eval_silence_ms
            && self.trailing_silence_ms.saturating_sub(prev) < interval
        {
            return Ok(None);
        }

        self.last_turn_eval_silence_ms = Some(self.trailing_silence_ms);
        self.turn_eval_frame.sample_rate_hz = self.format.sample_rate_hz;
        self.turn_eval_frame.samples.clear();
        if self.turn_detector.needs_audio_window() {
            let (first, second) = self.turn_audio_window.as_slices();
            self.turn_eval_frame.samples.extend_from_slice(first);
            self.turn_eval_frame.samples.extend_from_slice(second);
        }
        let decision = self.turn_detector.evaluate(&TurnEvaluationInput {
            recent_audio: &self.turn_eval_frame,
            trailing_silence_ms: self.trailing_silence_ms,
            speech_duration_ms: self.voiced_speech_ms,
        })?;
        self.last_turn_decision = Some(decision);
        Ok(Some(decision))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::NoopCleanupEngine;

    #[derive(Debug)]
    struct StubAsr {
        frames_seen: usize,
        final_text: String,
        confidence: f32,
    }

    impl TranscriptionEngine for StubAsr {
        fn id(&self) -> &'static str {
            "stub-asr"
        }

        fn push_audio(
            &mut self,
            _frame: &AudioFrame,
        ) -> Result<Option<TranscriptChunk>, CoreError> {
            self.frames_seen += 1;
            Ok(Some(TranscriptChunk {
                text: format!("partial-{}", self.frames_seen),
                confidence: self.confidence,
                is_final: false,
            }))
        }

        fn finalize(&mut self) -> Result<TranscriptChunk, CoreError> {
            Ok(TranscriptChunk {
                text: self.final_text.clone(),
                confidence: self.confidence,
                is_final: true,
            })
        }

        fn reset(&mut self) {
            self.frames_seen = 0;
        }
    }

    #[test]
    fn records_streams_and_finalizes_locally_by_default() {
        let asr = StubAsr {
            frames_seen: 0,
            final_text: "  hello from localmoco  ".to_string(),
            confidence: 0.60,
        };
        let mut session = DictationSession::new(asr, NoopCleanupEngine, PrivacyPolicy::default());

        assert_eq!(session.state(), SessionState::Idle);
        session
            .start(ActiveAppContext {
                app_id: "com.tinyspeck.slackmacgap".to_string(),
                app_name: "Slack".to_string(),
                ..ActiveAppContext::default()
            })
            .expect("start succeeds");

        let frame = AudioFrame {
            samples: vec![0.1; 1_600], // 100ms @ 16kHz
            sample_rate_hz: 16_000,
        };
        let partial = session
            .push_audio(&frame)
            .expect("push succeeds")
            .expect("partial emitted");
        assert!(!partial.is_final);

        let output = session.finish().expect("finish succeeds");
        assert_eq!(session.state(), SessionState::Idle);
        assert_eq!(output.cleaned_text, "hello from localmoco");
        assert_eq!(output.cleanup_route, CleanupRoute::Local);
        assert_eq!(output.audio_duration_ms, 100);
    }

    #[test]
    fn confidence_gated_cloud_boost_respects_blocked_apps() {
        let policy = PrivacyPolicy {
            allow_cloud_boost: true,
            cloud_escalation_threshold: 0.80,
            ..PrivacyPolicy::default()
        };

        // Blocked app stays local even when confidence is low.
        let asr_blocked = StubAsr {
            frames_seen: 0,
            final_text: "secret terminal command".to_string(),
            confidence: 0.50,
        };
        let mut session = DictationSession::new(asr_blocked, NoopCleanupEngine, policy.clone());
        session
            .start(ActiveAppContext {
                app_id: "com.mitchellh.ghostty".to_string(),
                app_name: "Ghostty".to_string(),
                ..ActiveAppContext::default()
            })
            .expect("start succeeds");
        let out_blocked = session.finish().expect("finish succeeds");
        assert_eq!(out_blocked.cleanup_route, CleanupRoute::Local);

        // Non-blocked app with low confidence escalates to CloudBoost.
        let asr_allowed = StubAsr {
            frames_seen: 0,
            final_text: "draft email".to_string(),
            confidence: 0.50,
        };
        let mut session_allowed = DictationSession::new(asr_allowed, NoopCleanupEngine, policy);
        session_allowed
            .start(ActiveAppContext {
                app_id: "com.apple.mail".to_string(),
                app_name: "Mail".to_string(),
                ..ActiveAppContext::default()
            })
            .expect("start succeeds");
        let out_allowed = session_allowed.finish().expect("finish succeeds");
        assert_eq!(out_allowed.cleanup_route, CleanupRoute::CloudBoost);
    }

    #[test]
    fn rejects_wrong_sample_rate() {
        let asr = StubAsr {
            frames_seen: 0,
            final_text: String::new(),
            confidence: 0.99,
        };
        let mut session = DictationSession::new(asr, NoopCleanupEngine, PrivacyPolicy::default());
        session
            .start(ActiveAppContext::default())
            .expect("start succeeds");

        let bad_frame = AudioFrame {
            samples: vec![0.0; 480],
            sample_rate_hz: 48_000,
        };
        let err = session.push_audio(&bad_frame).unwrap_err();
        assert_eq!(
            err,
            CoreError::UnsupportedAudioFormat {
                expected_hz: 16_000,
                actual_hz: 48_000,
            }
        );
    }

    #[test]
    fn forwards_codeswitch_language_preference_to_cleanup_engine() {
        #[derive(Debug)]
        struct LangTagCleanup;

        impl CleanupEngine for LangTagCleanup {
            fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
                match request.language {
                    LanguagePreference::CodeSwitch { primary, secondary } => Ok(format!(
                        "[{primary}+{}] {}",
                        secondary.join(","),
                        request.raw_text.trim()
                    )),
                    _ => Ok(request.raw_text.trim().to_string()),
                }
            }
        }

        let asr = StubAsr {
            frames_seen: 0,
            final_text: "请帮我重构 DictationSession".to_string(),
            confidence: 0.92,
        };
        let mut session = DictationSession::new(asr, LangTagCleanup, PrivacyPolicy::default())
            .with_language(LanguagePreference::CodeSwitch {
                primary: "zh".to_string(),
                secondary: vec!["en".to_string()],
            });

        session
            .start(ActiveAppContext::default())
            .expect("start succeeds");
        let output = session.finish().expect("finish succeeds");
        assert_eq!(output.cleaned_text, "[zh+en] 请帮我重构 DictationSession");
    }

    #[test]
    fn set_language_during_recording_applies_only_to_next_dictation() {
        #[derive(Debug)]
        struct LangEchoCleanup;

        impl CleanupEngine for LangEchoCleanup {
            fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
                match request.language {
                    LanguagePreference::Single(lang) => {
                        Ok(format!("[{lang}] {}", request.raw_text.trim()))
                    }
                    _ => Ok(request.raw_text.trim().to_string()),
                }
            }
        }

        let asr = StubAsr {
            frames_seen: 0,
            final_text: "hello".to_string(),
            confidence: 0.95,
        };
        let mut session = DictationSession::new(asr, LangEchoCleanup, PrivacyPolicy::default())
            .with_language(LanguagePreference::Single("en".to_string()));

        session
            .start(ActiveAppContext::default())
            .expect("first start succeeds");
        // Changing language mid-recording must not alter the in-flight dictation.
        session.set_language(LanguagePreference::Single("zh".to_string()));

        let first = session.finish().expect("first finish succeeds");
        assert_eq!(first.cleaned_text, "[en] hello");

        // The next dictation picks up the updated language preference.
        session
            .start(ActiveAppContext::default())
            .expect("second start succeeds");
        let second = session.finish().expect("second finish succeeds");
        assert_eq!(second.cleaned_text, "[zh] hello");
    }

    #[test]
    fn unload_idle_models_only_runs_when_session_is_idle() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingCleanup(Arc<AtomicUsize>);
        impl CleanupEngine for CountingCleanup {
            fn unload(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
                Ok(request.raw_text.to_string())
            }
        }

        let unloads = Arc::new(AtomicUsize::new(0));
        let asr = StubAsr {
            frames_seen: 0,
            final_text: "ok".to_string(),
            confidence: 0.99,
        };
        let mut session = DictationSession::new(
            asr,
            CountingCleanup(Arc::clone(&unloads)),
            PrivacyPolicy::default(),
        );

        assert!(session.unload_idle_models());
        assert_eq!(unloads.load(Ordering::SeqCst), 1);

        session
            .start(ActiveAppContext::default())
            .expect("start succeeds");
        assert!(!session.unload_idle_models());
        assert_eq!(unloads.load(Ordering::SeqCst), 1);

        session.cancel();
        assert!(session.unload_idle_models());
        assert_eq!(unloads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn stage0_enhancer_runs_before_vad_and_asr_and_gates_silence() {
        use std::borrow::Cow;

        #[derive(Debug)]
        struct GainEnhancer(f32);
        impl AudioEnhancer for GainEnhancer {
            fn id(&self) -> &'static str {
                "gain-test"
            }
            fn enhance<'a>(
                &mut self,
                frame: &'a AudioFrame,
            ) -> Result<Cow<'a, AudioFrame>, CoreError> {
                Ok(Cow::Owned(AudioFrame {
                    samples: frame.samples.iter().map(|s| s * self.0).collect(),
                    sample_rate_hz: frame.sample_rate_hz,
                }))
            }
            fn reset(&mut self) {}
        }

        let asr = StubAsr {
            frames_seen: 0,
            final_text: "denoised".to_string(),
            confidence: 0.96,
        };
        let mut session = DictationSession::new(asr, NoopCleanupEngine, PrivacyPolicy::default())
            .with_vad_gating(true)
            .with_enhancer(GainEnhancer(0.01))
            .with_vad(EnergyVad::new(0.75, 0));

        session
            .start(ActiveAppContext::default())
            .expect("start succeeds");
        let loud = AudioFrame {
            samples: vec![0.25; 480], // 30 ms; scaled to 0.0025 by enhancer -> Silence!
            sample_rate_hz: 16_000,
        };
        let step = session.push_audio_step(&loud).expect("push succeeds");
        assert_eq!(step.vad_state, VadState::Silence);
        assert_eq!(step.partial, None);
        assert_eq!(session.speech_duration_ms(), 0);
        assert_eq!(session.trailing_silence_ms(), 30);
    }

    #[test]
    fn default_session_forwards_silence_frames_unless_vad_gating_enabled() {
        let mut session = DictationSession::new(
            StubAsr {
                frames_seen: 0,
                final_text: "quiet".to_string(),
                confidence: 0.95,
            },
            NoopCleanupEngine,
            PrivacyPolicy::default(),
        );
        session
            .start(ActiveAppContext::default())
            .expect("start succeeds");
        let quiet = AudioFrame {
            samples: vec![0.0; 1_600], // 100 ms silence
            sample_rate_hz: 16_000,
        };
        let step = session.push_audio_step(&quiet).expect("push succeeds");
        assert_eq!(step.vad_state, VadState::Silence);
        assert!(step.partial.is_some());
        let out = session.finish().expect("finish succeeds");
        assert_eq!(out.audio_duration_ms, 100);
    }

    #[test]
    fn vad_hangover_frames_do_not_count_toward_minimum_turn_speech() {
        let mut session = DictationSession::new(
            StubAsr {
                frames_seen: 0,
                final_text: "spike".to_string(),
                confidence: 0.9,
            },
            NoopCleanupEngine,
            PrivacyPolicy::default(),
        )
        .with_vad_gating(true)
        .with_vad(EnergyVad::new(0.75, 6))
        .with_turn_detector(SilenceTimeoutTurnDetector::new(300, 200));

        session
            .start_hands_free(ActiveAppContext::default())
            .expect("hands-free start");
        let spike = AudioFrame {
            samples: vec![0.25; 480], // 30 ms spike
            sample_rate_hz: 16_000,
        };
        let silence = AudioFrame {
            samples: vec![0.0; 480], // 30 ms silence
            sample_rate_hz: 16_000,
        };

        let _ = session.push_audio_step(&spike).expect("spike");
        // 6 hangover frames forward to ASR, followed by 12 silence frames (360 ms > 300 ms timeout).
        for _ in 0..18 {
            let step = session.push_audio_step(&silence).expect("silence");
            assert!(
                step.turn_decision.is_none_or(|d| !d.is_complete()),
                "single 30 ms spike + hangover must not satisfy 200 ms min_speech_ms"
            );
        }
        assert_eq!(session.speech_duration_ms(), 30);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn hands_free_smart_turn_tracks_bounded_window_and_unloads_all_stage0_models() {
        use std::borrow::Cow;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingEnhancer(Arc<AtomicUsize>);
        impl AudioEnhancer for CountingEnhancer {
            fn id(&self) -> &'static str {
                "counting-enhancer"
            }
            fn unload(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn enhance<'a>(
                &mut self,
                frame: &'a AudioFrame,
            ) -> Result<Cow<'a, AudioFrame>, CoreError> {
                Ok(Cow::Borrowed(frame))
            }
            fn reset(&mut self) {}
        }

        #[derive(Debug)]
        struct CountingVad(Arc<AtomicUsize>);
        impl VadEngine for CountingVad {
            fn unload(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn classify(&mut self, frame: &AudioFrame) -> VadState {
                if frame.rms_level() >= 0.05 {
                    VadState::Speech
                } else {
                    VadState::Silence
                }
            }
            fn reset(&mut self) {}
        }

        #[derive(Debug)]
        struct ScriptedTurnDetector {
            unloads: Arc<AtomicUsize>,
            calls: usize,
            last_window_len: usize,
            complete_on_call: usize,
        }
        impl TurnDetector for ScriptedTurnDetector {
            fn id(&self) -> &'static str {
                "scripted-turn"
            }
            fn unload(&mut self) {
                self.unloads.fetch_add(1, Ordering::SeqCst);
            }
            fn min_pause_ms(&self) -> u64 {
                100
            }
            fn eval_interval_ms(&self) -> u64 {
                100
            }
            fn evaluate(
                &mut self,
                input: &TurnEvaluationInput<'_>,
            ) -> Result<TurnDecision, CoreError> {
                self.calls += 1;
                self.last_window_len = input.recent_audio.samples.len();
                if self.calls >= self.complete_on_call {
                    Ok(TurnDecision::Complete {
                        completion_probability: 0.91,
                    })
                } else {
                    Ok(TurnDecision::Incomplete {
                        completion_probability: 0.22,
                    })
                }
            }
            fn reset(&mut self) {}
        }

        let unloads = Arc::new(AtomicUsize::new(0));
        let mut session = DictationSession::new(
            StubAsr {
                frames_seen: 0,
                final_text: "done".to_string(),
                confidence: 0.98,
            },
            NoopCleanupEngine,
            PrivacyPolicy::default(),
        )
        .with_enhancer(CountingEnhancer(Arc::clone(&unloads)))
        .with_vad(CountingVad(Arc::clone(&unloads)))
        .with_turn_detector(ScriptedTurnDetector {
            unloads: Arc::clone(&unloads),
            calls: 0,
            last_window_len: 0,
            complete_on_call: 2,
        });

        session
            .start_hands_free(ActiveAppContext::default())
            .expect("hands-free start");
        assert!(session.is_hands_free());

        // Push >8s of voiced speech to verify rolling window stays capped at MAX_TURN_WINDOW_SAMPLES.
        let long_speech = AudioFrame {
            samples: vec![0.2; MAX_TURN_WINDOW_SAMPLES + 1_600],
            sample_rate_hz: 16_000,
        };
        let sp_step = session.push_audio_step(&long_speech).expect("speech step");
        assert_eq!(sp_step.vad_state, VadState::Speech);
        assert_eq!(sp_step.turn_decision, None);

        // Short 50 ms pause is below min_pause_ms (100 ms) so TurnDetector is not invoked yet.
        let short_pause = AudioFrame {
            samples: vec![0.0; 800],
            sample_rate_hz: 16_000,
        };
        assert_eq!(
            session
                .push_audio_step(&short_pause)
                .expect("short pause")
                .turn_decision,
            None
        );

        // Another 100 ms pause reaches 150 ms -> first evaluation returns Incomplete.
        let pause_100ms = AudioFrame {
            samples: vec![0.0; 1_600],
            sample_rate_hz: 16_000,
        };
        let d1 = session
            .push_audio_step(&pause_100ms)
            .expect("first eval")
            .turn_decision
            .expect("turn decision emitted");
        assert!(!d1.is_complete());
        assert_eq!(
            session.turn_detector.last_window_len,
            MAX_TURN_WINDOW_SAMPLES
        );

        // Another 100 ms pause reaches 250 ms -> second evaluation returns Complete.
        let d2 = session
            .push_audio_step(&pause_100ms)
            .expect("second eval")
            .turn_decision
            .expect("second decision emitted");
        assert!(d2.is_complete());
        assert_eq!(session.last_turn_decision(), Some(d2));

        let output = session.finish().expect("finish succeeds");
        assert_eq!(output.cleaned_text, "done");
        assert!(!session.is_hands_free());
        assert!(session.turn_audio_window.is_empty());

        assert!(session.unload_idle_models());
        assert_eq!(unloads.load(Ordering::SeqCst), 3);
    }
}
