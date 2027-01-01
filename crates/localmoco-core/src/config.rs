//! Cross-platform user configuration and validation for Localmoco.

use crate::audio::SilenceTimeoutTurnDetector;
use crate::context::PrivacyPolicy;
use crate::models::{
    CompatibilityStatus, LanguagePreference, ModelKind, check_language_compatibility, find_model,
};

/// Where the floating non-activating dictation HUD anchors on screen.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HudPlacement {
    #[default]
    BottomCenter,
    TopNotch,
    NearCursor,
}

/// Severity of a configuration validation diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    Warning,
    Error,
}

/// Actionable diagnostic returned by [`AppConfig::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigDiagnostic {
    pub severity: DiagnosticSeverity,
    pub field: &'static str,
    pub message: String,
}

/// Stage-0 audio frontend preferences running upstream of ASR.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrontendConfig {
    /// Enable real-time noise suppression before VAD and ASR (`Clear Voice`).
    /// Off by default because denoising helps low-SNR noise but can slightly degrade clean mics.
    pub clear_voice_enabled: bool,
    /// Selected denoiser model ID (`ModelKind::AudioEnhancement`).
    pub enhancer_model_id: String,
    /// Enable neural Voice Activity Detection instead of RMS `EnergyVad`.
    pub neural_vad_enabled: bool,
    /// Selected neural VAD model ID (`ModelKind::VoiceActivity`).
    pub vad_model_id: String,
    /// Enable semantic end-of-turn detection during pauses in Hands-Free (`2× Right ⌘`) mode.
    pub smart_turn_enabled: bool,
    /// Selected turn detector model ID (`ModelKind::TurnDetection`).
    pub turn_model_id: String,
    /// VAD sensitivity in `0.0..=1.0`.
    pub vad_sensitivity: f32,
    /// Baseline/fallback trailing-silence timeout (ms) for Hands-Free turn completion.
    pub silence_timeout_ms: u64,
}

impl Default for AudioFrontendConfig {
    fn default() -> Self {
        Self {
            clear_voice_enabled: false,
            enhancer_model_id: "gtcrn-denoise".to_string(),
            neural_vad_enabled: false,
            vad_model_id: "silero-vad-v6".to_string(),
            smart_turn_enabled: false,
            turn_model_id: "smart-turn-v3".to_string(),
            vad_sensitivity: 0.75,
            silence_timeout_ms: SilenceTimeoutTurnDetector::DEFAULT_SILENCE_TIMEOUT_MS,
        }
    }
}

/// Persistent user configuration shared across macOS and Windows shells.
#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub asr_model_id: String,
    pub cleanup_model_id: String,
    pub audio_frontend: AudioFrontendConfig,
    pub language: LanguagePreference,
    pub keep_cleanup_warm: bool,
    /// Seconds of inactivity before unloading warm model weights to preserve `<40 MB` idle RAM.
    pub idle_unload_secs: u64,
    pub show_live_words_in_hud: bool,
    pub hud_placement: HudPlacement,
    pub privacy: PrivacyPolicy,
    pub custom_vocabulary: Vec<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            asr_model_id: "parakeet-redux-coreml".to_string(),
            cleanup_model_id: "qwen35-0.8b-q4".to_string(),
            audio_frontend: AudioFrontendConfig::default(),
            language: LanguagePreference::default(),
            keep_cleanup_warm: true,
            idle_unload_secs: 900,
            show_live_words_in_hud: true,
            hud_placement: HudPlacement::default(),
            privacy: PrivacyPolicy::default(),
            custom_vocabulary: Vec::new(),
        }
    }
}

impl AppConfig {
    /// Validates model selections, kinds, Stage-0 frontend bounds, and language compatibility.
    #[must_use]
    pub fn validate(&self) -> Vec<ConfigDiagnostic> {
        let mut diagnostics = Vec::new();
        self.validate_model(
            "audio_frontend.enhancer_model_id",
            &self.audio_frontend.enhancer_model_id,
            ModelKind::AudioEnhancement,
            self.audio_frontend.clear_voice_enabled,
            &mut diagnostics,
        );
        self.validate_model(
            "audio_frontend.vad_model_id",
            &self.audio_frontend.vad_model_id,
            ModelKind::VoiceActivity,
            self.audio_frontend.neural_vad_enabled,
            &mut diagnostics,
        );
        self.validate_model(
            "audio_frontend.turn_model_id",
            &self.audio_frontend.turn_model_id,
            ModelKind::TurnDetection,
            self.audio_frontend.smart_turn_enabled,
            &mut diagnostics,
        );
        if !(0.0..=1.0).contains(&self.audio_frontend.vad_sensitivity) {
            diagnostics.push(ConfigDiagnostic {
                severity: DiagnosticSeverity::Error,
                field: "audio_frontend.vad_sensitivity",
                message: format!(
                    "vad_sensitivity ({}) must be within 0.0..=1.0",
                    self.audio_frontend.vad_sensitivity
                ),
            });
        }
        self.validate_model(
            "asr_model_id",
            &self.asr_model_id,
            ModelKind::Asr,
            true,
            &mut diagnostics,
        );
        self.validate_model(
            "cleanup_model_id",
            &self.cleanup_model_id,
            ModelKind::CleanupLlm,
            true,
            &mut diagnostics,
        );
        diagnostics
    }

    fn validate_model(
        &self,
        field: &'static str,
        model_id: &str,
        expected_kind: ModelKind,
        check_language: bool,
        out: &mut Vec<ConfigDiagnostic>,
    ) {
        let Some(model) = find_model(model_id) else {
            out.push(ConfigDiagnostic {
                severity: DiagnosticSeverity::Error,
                field,
                message: format!("unknown model `{model_id}`"),
            });
            return;
        };

        if model.kind != expected_kind {
            out.push(ConfigDiagnostic {
                severity: DiagnosticSeverity::Error,
                field,
                message: format!("model `{model_id}` is not a {expected_kind:?} model"),
            });
            return;
        }

        if !check_language {
            return;
        }

        match check_language_compatibility(model, &self.language) {
            CompatibilityStatus::Compatible => {}
            CompatibilityStatus::Limited { reason } => out.push(ConfigDiagnostic {
                severity: DiagnosticSeverity::Warning,
                field,
                message: reason,
            }),
            CompatibilityStatus::Incompatible { reason } => out.push(ConfigDiagnostic {
                severity: DiagnosticSeverity::Error,
                field,
                message: reason,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid_and_private_by_default() {
        let config = AppConfig::default();
        assert_eq!(config.validate(), Vec::new());
        assert!(!config.privacy.allow_cloud_boost);
        assert_eq!(config.idle_unload_secs, 900);
    }

    #[test]
    fn flags_english_only_asr_when_codeswitching_enabled() {
        let config = AppConfig {
            asr_model_id: "moonshine-v2-en-onnx".to_string(),
            cleanup_model_id: "qwen35-0.8b-q4".to_string(),
            language: LanguagePreference::CodeSwitch {
                primary: "zh".to_string(),
                secondary: vec!["en".to_string()],
            },
            ..AppConfig::default()
        };

        let diagnostics = config.validate();
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].field, "asr_model_id");
        assert_eq!(diagnostics[0].severity, DiagnosticSeverity::Error);
    }

    #[test]
    fn flags_mismatched_model_kind() {
        let config = AppConfig {
            asr_model_id: "qwen35-0.8b-q4".to_string(),
            ..AppConfig::default()
        };

        let diagnostics = config.validate();
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].severity, DiagnosticSeverity::Error);
    }

    #[test]
    fn validates_stage0_audio_frontend_models_and_sensitivity_bounds() {
        let mut config = AppConfig::default();
        config.audio_frontend.enhancer_model_id = "silero-vad-v6".to_string();
        config.audio_frontend.vad_sensitivity = 1.5;

        let diagnostics = config.validate();
        assert_eq!(diagnostics.len(), 2);
        assert_eq!(diagnostics[0].field, "audio_frontend.enhancer_model_id");
        assert_eq!(diagnostics[1].field, "audio_frontend.vad_sensitivity");

        let mut bilingual = AppConfig {
            asr_model_id: "sherpa-zipformer-bilingual-zh-en".to_string(),
            cleanup_model_id: "qwen3-0.6b-q4".to_string(),
            language: LanguagePreference::CodeSwitch {
                primary: "zh".to_string(),
                secondary: vec!["en".to_string()],
            },
            ..AppConfig::default()
        };
        bilingual.audio_frontend.smart_turn_enabled = true;
        let warnings = bilingual.validate();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].field, "audio_frontend.turn_model_id");
        assert_eq!(warnings[0].severity, DiagnosticSeverity::Warning);
    }
}
