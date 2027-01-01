//! Cross-platform user configuration and validation for Localmoco.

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

/// Persistent user configuration shared across macOS and Windows shells.
#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub asr_model_id: String,
    pub cleanup_model_id: String,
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
    /// Validates model selections, kinds, and language compatibility.
    #[must_use]
    pub fn validate(&self) -> Vec<ConfigDiagnostic> {
        let mut diagnostics = Vec::new();
        self.validate_model(
            "asr_model_id",
            &self.asr_model_id,
            ModelKind::Asr,
            &mut diagnostics,
        );
        self.validate_model(
            "cleanup_model_id",
            &self.cleanup_model_id,
            ModelKind::CleanupLlm,
            &mut diagnostics,
        );
        diagnostics
    }

    fn validate_model(
        &self,
        field: &'static str,
        model_id: &str,
        expected_kind: ModelKind,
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
}
