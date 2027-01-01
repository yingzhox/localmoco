/// Strictly local snapshot of the focused window when dictation starts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActiveAppContext {
    /// Bundle ID on macOS (e.g. `com.apple.Terminal`) or executable name on Windows.
    pub app_id: String,
    /// Human-readable application name (e.g. `Cursor`, `Slack`, `Mail`).
    pub app_name: String,
    /// Optional local text surrounding the cursor or selected text (never uploaded unless permitted).
    pub surrounding_text: Option<String>,
    /// Optional locally extracted vocabulary hints (e.g. open filenames, git symbols, custom dictionary).
    pub vocabulary_hints: Vec<String>,
}

/// Governs whether a dictation may escalate to an optional cloud refinement engine.
#[derive(Debug, Clone, PartialEq)]
pub struct PrivacyPolicy {
    /// Master opt-in switch; `false` guarantees 100% on-device processing.
    pub allow_cloud_boost: bool,
    /// Minimum local ASR confidence (`0.0..=1.0`) below which cloud boost may trigger.
    pub cloud_escalation_threshold: f32,
    /// App identifiers where audio and context may never leave the machine.
    pub blocked_app_ids: Vec<String>,
}

impl Default for PrivacyPolicy {
    fn default() -> Self {
        Self {
            allow_cloud_boost: false,
            cloud_escalation_threshold: 0.78,
            blocked_app_ids: vec![
                "com.1password.1password".to_string(),
                "com.agilebits.onepassword7".to_string(),
                "com.apple.keychainaccess".to_string(),
                "com.apple.Terminal".to_string(),
                "com.mitchellh.ghostty".to_string(),
            ],
        }
    }
}

impl PrivacyPolicy {
    /// Returns `true` when `app_id` matches any entry in `blocked_app_ids` (case-insensitive).
    #[must_use]
    pub fn is_app_blocked(&self, app_id: &str) -> bool {
        self.blocked_app_ids
            .iter()
            .any(|blocked| blocked.eq_ignore_ascii_case(app_id))
    }

    /// Returns `true` only when cloud escalation is opted in, confidence is below
    /// threshold, and the active app is not blocked.
    #[must_use]
    pub fn should_escalate_to_cloud(&self, app_id: &str, confidence: f32) -> bool {
        if !self.allow_cloud_boost {
            return false;
        }
        if self.is_app_blocked(app_id) {
            return false;
        }
        confidence < self.cloud_escalation_threshold
    }
}
