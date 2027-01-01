use crate::audio::{AudioFormat, AudioFrame};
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

/// Platform-agnostic dictation session orchestrator.
#[derive(Debug)]
pub struct DictationSession<T, C> {
    asr: T,
    cleanup: C,
    format: AudioFormat,
    privacy: PrivacyPolicy,
    language: LanguagePreference,
    active_language: LanguagePreference,
    state: SessionState,
    active_context: ActiveAppContext,
    recorded_ms: u64,
}

impl<T, C> DictationSession<T, C>
where
    T: TranscriptionEngine,
    C: CleanupEngine,
{
    #[must_use]
    pub fn new(asr: T, cleanup: C, privacy: PrivacyPolicy) -> Self {
        let default_language = LanguagePreference::default();
        Self {
            asr,
            cleanup,
            format: AudioFormat::asr_default(),
            privacy,
            language: default_language.clone(),
            active_language: default_language,
            state: SessionState::Idle,
            active_context: ActiveAppContext::default(),
            recorded_ms: 0,
        }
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
    pub const fn expected_format(&self) -> AudioFormat {
        self.format
    }

    /// Transitions `Idle -> Recording` on hotkey press.
    pub fn start(&mut self, context: ActiveAppContext) -> Result<(), CoreError> {
        if self.state != SessionState::Idle {
            return Err(CoreError::InvalidTransition {
                from: self.state.as_str(),
                action: "start",
            });
        }
        self.asr.reset();
        self.active_context = context;
        self.active_language = self.language.clone();
        self.recorded_ms = 0;
        self.state = SessionState::Recording;
        Ok(())
    }

    /// Feeds live PCM audio while recording and returns any streaming partial transcript.
    pub fn push_audio(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError> {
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
        self.recorded_ms = self.recorded_ms.saturating_add(frame.duration_ms());
        self.asr.push_audio(frame)
    }

    /// Transitions `Recording -> Finalizing -> Idle` on hotkey release.
    pub fn finish(&mut self) -> Result<DictationOutput, CoreError> {
        if self.state != SessionState::Recording {
            return Err(CoreError::InvalidTransition {
                from: self.state.as_str(),
                action: "finish",
            });
        }
        self.state = SessionState::Finalizing;

        let finalize_result = self.asr.finalize();
        let raw_chunk = match finalize_result {
            Ok(chunk) => chunk,
            Err(err) => {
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
        self.state = SessionState::Idle;
        let cleaned_text = cleaned_result?;

        Ok(DictationOutput {
            raw_text: raw_chunk.text,
            cleaned_text,
            confidence: raw_chunk.confidence,
            cleanup_route: route,
            audio_duration_ms: self.recorded_ms,
        })
    }

    /// Cancels an active dictation and discards buffered audio.
    pub fn cancel(&mut self) {
        self.asr.reset();
        self.recorded_ms = 0;
        self.state = SessionState::Idle;
    }

    /// Releases resident ASR and cleanup model weights when the session is idle to keep
    /// background memory usage under the `<40 MB` idle RAM target.
    /// Returns `true` if models were unloaded, or `false` if a dictation is active.
    pub fn unload_idle_models(&mut self) -> bool {
        if self.state != SessionState::Idle {
            return false;
        }
        self.asr.unload();
        self.cleanup.unload();
        true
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
}
