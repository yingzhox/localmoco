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

const MAX_WINDOW_VOCAB_HINTS: usize = 24;

/// Extracts code-like filenames and identifiers (e.g. `SettingsView.swift`, `SettingsView`,
/// `localmoco-core`, `dictation_session`) from a local IDE or editor window title.
#[must_use]
pub fn extract_window_vocabulary_hints(window_title: &str) -> Vec<String> {
    let mut hints = Vec::new();
    let mut seen_lower = Vec::new();

    for raw in window_title.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '—' | '–' | '|' | '·' | '/' | '\\' | ':' | '[' | ']' | '(' | ')' | ',' | ';'
            )
    }) {
        let token = raw.trim_matches(|c: char| matches!(c, '-' | '.' | '"' | '\'' | '`'));
        if token.len() < 3 {
            continue;
        }

        if is_code_like_filename(token) {
            push_unique_hint(&mut hints, &mut seen_lower, token);
            if let Some((stem, _ext)) = token.rsplit_once('.')
                && stem.len() >= 3
                && is_code_like_identifier(stem)
            {
                push_unique_hint(&mut hints, &mut seen_lower, stem);
            }
        } else if is_code_like_identifier(token) {
            push_unique_hint(&mut hints, &mut seen_lower, token);
        }

        if hints.len() >= MAX_WINDOW_VOCAB_HINTS {
            break;
        }
    }

    hints.truncate(MAX_WINDOW_VOCAB_HINTS);
    hints
}

/// Merges user-supplied custom vocabulary (higher priority) with hints extracted from an
/// optional active window title, deduplicating case-insensitively.
#[must_use]
pub fn merge_vocabulary_hints(custom: &[String], window_title: Option<&str>) -> Vec<String> {
    let mut merged = Vec::new();
    let mut seen_lower = Vec::new();

    for term in custom {
        let trimmed = term.trim();
        if !trimmed.is_empty() {
            push_unique_hint(&mut merged, &mut seen_lower, trimmed);
        }
    }

    if let Some(title) = window_title {
        for hint in extract_window_vocabulary_hints(title) {
            push_unique_hint(&mut merged, &mut seen_lower, &hint);
        }
    }

    merged
}

fn push_unique_hint(hints: &mut Vec<String>, seen_lower: &mut Vec<String>, candidate: &str) {
    let lower = candidate.to_ascii_lowercase();
    if !seen_lower.iter().any(|existing| existing == &lower) {
        seen_lower.push(lower);
        hints.push(candidate.to_string());
    }
}

fn is_code_like_filename(token: &str) -> bool {
    let Some((stem, ext)) = token.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && (1..=6).contains(&ext.len())
        && ext.chars().all(|c| c.is_ascii_alphanumeric())
        && stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn is_code_like_identifier(token: &str) -> bool {
    if !token
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return false;
    }

    // snake_case or kebab-case with at least two non-empty alphanumeric segments.
    if (token.contains('_') || token.contains('-'))
        && token
            .split(['_', '-'])
            .filter(|part| !part.is_empty())
            .count()
            >= 2
    {
        return true;
    }

    // camelCase / PascalCase / acronyms with mixed case (e.g. `SettingsView`, `AXUIElement`, `UniFFI`).
    let has_upper = token.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = token.chars().any(|c| c.is_ascii_lowercase());
    if !has_upper || !has_lower {
        return false;
    }

    // Require an uppercase character after index 0 (excludes plain capitalized words like `Cursor` or `Settings`).
    token.chars().skip(1).any(|c| c.is_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_filenames_and_identifiers_from_ide_window_titles() {
        let hints = extract_window_vocabulary_hints(
            "SettingsView.swift — localmoco-core — DictationCoordinator — Cursor",
        );
        assert_eq!(
            hints,
            vec![
                "SettingsView.swift",
                "SettingsView",
                "localmoco-core",
                "DictationCoordinator",
            ]
        );
    }

    #[test]
    fn merge_preserves_custom_vocabulary_priority_and_deduplicates() {
        let custom = vec!["Localmoco".to_string(), "settingsview".to_string()];
        let merged = merge_vocabulary_hints(&custom, Some("SettingsView.swift — localmoco_ffi"));
        assert_eq!(
            merged,
            vec![
                "Localmoco",
                "settingsview",
                "SettingsView.swift",
                "localmoco_ffi"
            ]
        );
    }
}
