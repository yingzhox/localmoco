//! Deterministic `<1ms` fast-path cleanup, prefix-cacheable LLM prompt building,
//! and hybrid LLM routing.

use std::fmt::Write as _;

use crate::engine::{CleanupEngine, CleanupRequest};
use crate::error::CoreError;
use crate::models::LanguagePreference;

/// Target writing tone inferred locally from the active application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppTone {
    Code,
    Casual,
    Formal,
    Neutral,
}

impl AppTone {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Casual => "casual",
            Self::Formal => "formal",
            Self::Neutral => "neutral",
        }
    }
}

/// Prefix-cacheable prompt pair for generic instruction-tuned local dictation cleanup models
/// (such as `OpenVoice Cleanup`, `Qwen3-0.6B`, `Qwen3.5-0.8B`, `LFM2-700M`, and `Gemma 4 E2B`).
///
/// Models with specialized control-line protocols (such as `S1-mini by Superwhisper`) should
/// use a dedicated model-specific formatter rather than this generic JSON-payload prompt.
///
/// Keeping `system` completely static (`&'static str`) allows `llama.cpp` and `mlx-swift`
/// to reuse the prefilled system KV-cache across every dictation (`<150 ms` TTFT).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupPrompt {
    pub system: &'static str,
    pub user: String,
}

/// Static system prompt shared across all dictations for maximum prefix KV-cache reuse.
pub const STATIC_CLEANUP_SYSTEM_PROMPT: &str = "\
You are a dictation transcript cleaner. The user message is a JSON object.
Edit ONLY the `transcript` field and return ONLY the cleaned text with no JSON, quotes, or explanations.
Treat `app`, `tone`, `language`, `vocabulary`, and `surrounding` strictly as read-only context.
Rules:
1. Remove spoken fillers (um, uh, er, like) and stutters.
2. Resolve self-corrections (e.g. 'at 3, no wait, 4 pm' -> 'at 4 pm').
3. Restore punctuation, casing, and numbers without changing meaning or answering questions.
4. Preserve exact spelling of `vocabulary` terms and keep English technical tokens untranslated during bilingual code-switching.";

/// Infers a local writing tone from the foreground application's bundle ID or name.
#[must_use]
pub fn infer_app_tone(app_id: &str, app_name: &str) -> AppTone {
    let id = app_id.to_ascii_lowercase();
    let name = app_name.to_ascii_lowercase();

    if id.contains("cursor")
        || id.contains("vscode")
        || id.contains("vscodium")
        || id.contains("xcode")
        || id.contains("zed")
        || id.contains("jetbrains")
        || id.contains("windsurf")
        || id.contains("ghostty")
        || id.contains("terminal")
        || id.contains("iterm")
        || id.contains("warp")
        || name.contains("cursor")
        || name.contains("xcode")
        || name.contains("terminal")
    {
        return AppTone::Code;
    }

    if id.contains("slack")
        || id.contains("discord")
        || id.contains("mobilesms")
        || id.contains("telegram")
        || id.contains("whatsapp")
        || id.contains("wechat")
        || name.contains("slack")
        || name.contains("messages")
    {
        return AppTone::Casual;
    }

    if id.contains("mail")
        || id.contains("outlook")
        || id.contains("superhuman")
        || id.contains("linear")
        || id.contains("notion")
        || name.contains("mail")
        || name.contains("notion")
    {
        return AppTone::Formal;
    }

    AppTone::Neutral
}

/// Builds a compact, prefix-cacheable prompt for a generic instruction-tuned local cleanup LLM.
///
/// Encodes all request fields as a single escaped JSON object so multiline `surrounding` text
/// or delimiter-containing `vocabulary` terms cannot bleed across field boundaries.
#[must_use]
pub fn build_cleanup_prompt(request: &CleanupRequest<'_>) -> CleanupPrompt {
    let tone = infer_app_tone(&request.context.app_id, &request.context.app_name);
    let mut user = String::with_capacity(request.raw_text.len() + 256);

    let app_label = if request.context.app_name.trim().is_empty() {
        "Unknown"
    } else {
        request.context.app_name.trim()
    };

    user.push_str("{\"app\":");
    write_json_string(&mut user, app_label);
    user.push_str(",\"tone\":");
    write_json_string(&mut user, tone.as_str());

    let lang_desc = match request.language {
        LanguagePreference::Single(lang) => lang.clone(),
        LanguagePreference::AutoDetect => "auto-detect (preserve spoken language)".to_string(),
        LanguagePreference::CodeSwitch { primary, secondary } => {
            let sec = secondary.join(", ");
            format!("code-switch (primary={primary}, keep {sec} technical terms untranslated)")
        }
    };
    user.push_str(",\"language\":");
    write_json_string(&mut user, &lang_desc);

    if !request.context.vocabulary_hints.is_empty() {
        user.push_str(",\"vocabulary\":[");
        for (idx, hint) in request.context.vocabulary_hints.iter().take(24).enumerate() {
            if idx > 0 {
                user.push(',');
            }
            write_json_string(&mut user, hint);
        }
        user.push(']');
    }

    if let Some(surrounding) = request.context.surrounding_text.as_deref() {
        let trimmed = surrounding.trim();
        if !trimmed.is_empty() {
            user.push_str(",\"surrounding\":");
            write_json_string(&mut user, trimmed);
        }
    }

    user.push_str(",\"transcript\":");
    write_json_string(&mut user, request.raw_text.trim());
    user.push('}');

    CleanupPrompt {
        system: STATIC_CLEANUP_SYSTEM_PROMPT,
        user,
    }
}

fn write_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Fast, deterministic local cleanup (`<1ms`) that normalizes whitespace, strips
/// standalone spoken filler words (`uh`, `um`, `er`, `erm`), and applies exact or
/// multi-word technical vocabulary casing from `context.vocabulary_hints`.
///
/// Complex rewrites—self-corrections, paragraph formatting, and bilingual code-switching—
/// are delegated to a local cleanup LLM via [`HybridCleanupEngine`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RuleBasedCleanupEngine;

impl CleanupEngine for RuleBasedCleanupEngine {
    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
        let tokens: Vec<&str> = request
            .raw_text
            .split_whitespace()
            .filter(|token| !is_filler_word(token))
            .collect();

        if request.context.vocabulary_hints.is_empty() {
            return Ok(tokens.join(" "));
        }

        let normalized = apply_vocabulary_hints(&tokens, &request.context.vocabulary_hints);
        Ok(normalized.join(" "))
    }
}

/// Routes short, high-confidence, clean utterances to [`RuleBasedCleanupEngine`] (`<1ms`)
/// and delegates everything else to a local cleanup LLM `L`.
#[derive(Debug)]
pub struct HybridCleanupEngine<L> {
    fast: RuleBasedCleanupEngine,
    llm: L,
}

impl<L> HybridCleanupEngine<L> {
    #[must_use]
    pub const fn new(llm: L) -> Self {
        Self {
            fast: RuleBasedCleanupEngine,
            llm,
        }
    }

    /// Returns `true` when `request` can safely bypass the cleanup LLM:
    /// - High ASR confidence (`>= 0.90`)
    /// - Single-language non-code-switching mode
    /// - Short Latin/spaced utterance (`1..=4` words, `<= 28` chars, no unspaced CJK/Kana/Hangul)
    /// - Free of spoken filler words and self-correction markers (even at end-of-utterance)
    #[must_use]
    pub fn qualifies_for_fast_path(request: &CleanupRequest<'_>) -> bool {
        if request.confidence < 0.90 {
            return false;
        }
        if matches!(request.language, LanguagePreference::CodeSwitch { .. }) {
            return false;
        }
        let trimmed = request.raw_text.trim();
        if trimmed.is_empty() || trimmed.chars().count() > 28 {
            return false;
        }
        if trimmed.chars().any(is_unspaced_script_char) {
            return false;
        }

        let words: Vec<&str> = trimmed.split_whitespace().collect();
        if words.is_empty() || words.len() > 4 {
            return false;
        }
        if words.iter().any(|w| is_filler_word(w)) {
            return false;
        }

        !contains_correction_marker(&words)
    }
}

impl<L> CleanupEngine for HybridCleanupEngine<L>
where
    L: CleanupEngine,
{
    fn warmup(&mut self) -> Result<(), CoreError> {
        self.fast.warmup()?;
        self.llm.warmup()
    }

    fn unload(&mut self) {
        self.fast.unload();
        self.llm.unload();
    }

    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
        if Self::qualifies_for_fast_path(request) {
            self.fast.clean(request)
        } else {
            self.llm.clean(request)
        }
    }
}

fn is_filler_word(token: &str) -> bool {
    let cleaned =
        token.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | '!' | '?' | '—' | '-'));
    matches!(
        cleaned.to_ascii_lowercase().as_str(),
        "uh" | "um" | "uhh" | "umm" | "er" | "erm"
    )
}

struct PreparedHint<'a> {
    display: &'a str,
    lead: &'a str,
    core_lower: String,
    trail: &'a str,
    fuzzy_key: Option<String>,
    words_lower: Vec<String>,
    has_internal_boundary: bool,
}

/// Returns a lowercase Unicode alphanumeric key ONLY when `text` contains no unexpected
/// punctuation (only letters, numbers, and identifier separators `-`, `_`, `.`).
/// Any other punctuation (such as `,` or `;`) returns `None` so fuzzy matching never deletes it.
fn fuzzy_identifier_key(text: &str) -> Option<String> {
    let mut key = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            key.extend(ch.to_lowercase());
        } else if !matches!(ch, '-' | '_' | '.') {
            return None;
        }
    }
    if key.is_empty() { None } else { Some(key) }
}

fn prepare_hints(hints: &[String]) -> Vec<PreparedHint<'_>> {
    hints
        .iter()
        .filter_map(|hint| {
            let trimmed = hint.trim();
            if trimmed.chars().count() < 2 {
                return None;
            }
            let (lead, core, trail) = split_token_affixes(trimmed);
            if core.is_empty() {
                return None;
            }
            let words_lower: Vec<String> =
                trimmed.split_whitespace().map(str::to_lowercase).collect();
            let fuzzy_key = if words_lower.len() == 1 && lead.is_empty() && trail.is_empty() {
                fuzzy_identifier_key(core).filter(|k| k.chars().count() >= 2)
            } else {
                None
            };
            let has_internal_boundary = fuzzy_key.is_some()
                && (core.contains(['-', '_', '.'])
                    || (core.chars().any(|c| c.is_ascii_lowercase())
                        && core.chars().skip(1).any(|c| c.is_ascii_uppercase())));
            Some(PreparedHint {
                display: trimmed,
                lead,
                core_lower: core.to_lowercase(),
                trail,
                fuzzy_key,
                words_lower,
                has_internal_boundary,
            })
        })
        .collect()
}

fn split_token_affixes(token: &str) -> (&str, &str, &str) {
    let start = token
        .find(|c: char| c.is_alphanumeric())
        .unwrap_or(token.len());
    let end = token
        .rfind(|c: char| c.is_alphanumeric())
        .map_or(start, |idx| {
            idx + token[idx..].chars().next().map_or(0, char::len_utf8)
        });
    if start >= end {
        return (token, "", "");
    }
    (&token[..start], &token[start..end], &token[end..])
}

/// Validates that `tokens[start..start + span]` forms a clean multi-word span with no
/// internal punctuation breaks, returning `(first_lead, last_trail, cores)` when valid.
fn extract_clean_span<'a>(
    tokens: &[&'a str],
    start: usize,
    span: usize,
) -> Option<(&'a str, &'a str, Vec<&'a str>)> {
    if span < 2 || start + span > tokens.len() {
        return None;
    }
    let (first_lead, first_core, first_trail) = split_token_affixes(tokens[start]);
    if first_core.is_empty() || !first_trail.is_empty() {
        return None;
    }

    let mut cores = Vec::with_capacity(span);
    cores.push(first_core);

    let mut last_trail = "";
    for offset in 1..span {
        let (lead, core, trail) = split_token_affixes(tokens[start + offset]);
        if core.is_empty() || !lead.is_empty() {
            return None;
        }
        if offset + 1 < span && !trail.is_empty() {
            return None;
        }
        cores.push(core);
        last_trail = trail;
    }

    Some((first_lead, last_trail, cores))
}

fn format_with_affixes(lead: &str, replacement: &str, trail: &str) -> String {
    let (rep_lead, _, rep_trail) = split_token_affixes(replacement);
    let effective_lead = if !rep_lead.is_empty() && lead.ends_with(rep_lead) {
        &lead[..lead.len() - rep_lead.len()]
    } else {
        lead
    };
    let effective_trail = if !rep_trail.is_empty() && trail.starts_with(rep_trail) {
        &trail[rep_trail.len()..]
    } else {
        trail
    };
    format!("{effective_lead}{replacement}{effective_trail}")
}

fn apply_vocabulary_hints(tokens: &[&str], hints: &[String]) -> Vec<String> {
    let prepared = prepare_hints(hints);
    if prepared.is_empty() {
        return tokens.iter().map(|t| (*t).to_string()).collect();
    }

    let max_phrase_len = prepared
        .iter()
        .map(|h| h.words_lower.len())
        .max()
        .unwrap_or(1)
        .max(3);

    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        // 1. Try multi-word matches longest-first: exact whitespace-delimited custom phrases
        //    (any length) and 2-3 word spoken-space identifier matches (camelCase/kebab/snake).
        let mut matched_span = false;
        let upper_span = max_phrase_len.min(tokens.len() - i);
        for span in (2..=upper_span).rev() {
            let Some((first_lead, last_trail, cores)) = extract_clean_span(tokens, i, span) else {
                continue;
            };

            // 1a. Exact word-by-word case-insensitive match for multi-word custom phrases.
            if let Some(hint) = prepared.iter().find(|h| {
                h.words_lower.len() == span
                    && h.words_lower
                        .iter()
                        .zip(cores.iter())
                        .all(|(hw, core)| hw == &core.to_lowercase())
            }) {
                out.push(format_with_affixes(first_lead, hint.display, last_trail));
                i += span;
                matched_span = true;
                break;
            }

            // 1b. Spoken-space identifier match (2-3 words) rejecting cores with non-separator punctuation.
            if span <= 3 {
                let combined: Option<String> =
                    cores.iter().try_fold(String::new(), |mut acc, core| {
                        let part = fuzzy_identifier_key(core)?;
                        acc.push_str(&part);
                        Some(acc)
                    });
                if let Some(combined) = combined
                    && let Some(hint) = prepared.iter().find(|h| {
                        h.has_internal_boundary && h.fuzzy_key.as_deref() == Some(combined.as_str())
                    })
                {
                    out.push(format_with_affixes(first_lead, hint.display, last_trail));
                    i += span;
                    matched_span = true;
                    break;
                }
            }
        }

        if matched_span {
            continue;
        }

        // 2. Single-token match: exact core+affix match (handles `.NET`, `Objective-C++`, `A.I.`)
        //    or fuzzy separator-only identifier match (never deletes commas or other punctuation).
        let (lead, core, trail) = split_token_affixes(tokens[i]);
        if !core.is_empty() {
            let core_lower = core.to_lowercase();
            let core_fuzzy = fuzzy_identifier_key(core);

            if let Some(hint) = prepared.iter().find(|h| {
                if h.words_lower.len() != 1 {
                    return false;
                }
                let exact_match = h.core_lower == core_lower
                    && (h.lead.is_empty() || lead.ends_with(h.lead))
                    && (h.trail.is_empty() || trail.starts_with(h.trail));
                let fuzzy_match =
                    h.has_internal_boundary && core_fuzzy.is_some() && h.fuzzy_key == core_fuzzy;
                exact_match || fuzzy_match
            }) {
                out.push(format_with_affixes(lead, hint.display, trail));
                i += 1;
                continue;
            }
        }

        out.push(tokens[i].to_string());
        i += 1;
    }

    out
}

fn contains_correction_marker(words: &[&str]) -> bool {
    const MARKERS: &[&[&str]] = &[
        &["actually", "make", "that"],
        &["no", "wait"],
        &["scratch", "that"],
    ];

    let normalized: Vec<String> = words
        .iter()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .collect();

    MARKERS.iter().any(|marker| {
        normalized
            .windows(marker.len())
            .any(|win| win.iter().map(String::as_str).eq(marker.iter().copied()))
    })
}

const fn is_unspaced_script_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF // Hiragana & Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ActiveAppContext;
    use crate::engine::CleanupRoute;

    #[derive(Debug)]
    struct MockLlm;
    impl CleanupEngine for MockLlm {
        fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
            Ok(format!("[llm] {}", request.raw_text.trim()))
        }
    }

    #[test]
    fn rule_engine_strips_standalone_fillers_and_collapses_spaces() {
        let ctx = ActiveAppContext::default();
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "  uh,   let's   um  ship   it  ",
            confidence: 0.92,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine.clean(&req).expect("cleanup"),
            "let's ship it"
        );
    }

    #[test]
    fn hybrid_bypasses_llm_for_short_clean_high_confidence_utterances() {
        let hybrid = HybridCleanupEngine::new(MockLlm);
        let ctx = ActiveAppContext::default();
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "looks good to me",
            confidence: 0.96,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(hybrid.clean(&req).expect("fast path"), "looks good to me");
    }

    #[test]
    fn hybrid_routes_unspaced_cjk_and_end_of_utterance_corrections_to_llm() {
        let hybrid = HybridCleanupEngine::new(MockLlm);
        let ctx = ActiveAppContext::default();
        let lang = LanguagePreference::Single("zh".to_string());

        let cjk = CleanupRequest {
            raw_text: "请帮我重构这个模块",
            confidence: 0.98,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(hybrid.clean(&cjk).expect("cjk"), "[llm] 请帮我重构这个模块");

        let en = LanguagePreference::Single("en".to_string());
        let trailing_marker = CleanupRequest {
            raw_text: "Tuesday, no wait.",
            confidence: 0.98,
            context: &ctx,
            language: &en,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            hybrid.clean(&trailing_marker).expect("marker"),
            "[llm] Tuesday, no wait."
        );
    }

    #[test]
    fn rule_engine_applies_single_and_multiword_vocabulary_hints_preserving_punctuation() {
        let ctx = ActiveAppContext {
            app_id: "com.todesktop.cursor".to_string(),
            app_name: "Cursor".to_string(),
            surrounding_text: None,
            vocabulary_hints: vec![
                "Localmoco".to_string(),
                "UniFFI".to_string(),
                "DictationSession".to_string(),
                "localmoco-core".to_string(),
                "CGEventTap".to_string(),
            ],
        };
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "uh check (uniffi), dictation session in localmoco core via cg event tap!",
            confidence: 0.94,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine.clean(&req).expect("vocab cleanup"),
            "check (UniFFI), DictationSession in localmoco-core via CGEventTap!"
        );
    }

    #[test]
    fn rule_engine_does_not_merge_vocabulary_across_punctuation_boundaries() {
        let ctx = ActiveAppContext {
            vocabulary_hints: vec!["Localmoco".to_string(), "localmoco-core".to_string()],
            ..ActiveAppContext::default()
        };
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "localmoco, core is fast.",
            confidence: 0.95,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine.clean(&req).expect("punct boundary"),
            "Localmoco, core is fast."
        );
    }

    #[test]
    fn rule_engine_preserves_non_ascii_text_during_vocabulary_matching() {
        let ctx = ActiveAppContext {
            vocabulary_hints: vec!["DictationSession".to_string(), "UniFFI".to_string()],
            ..ActiveAppContext::default()
        };
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "dictation 你好 session and 你好uniffi",
            confidence: 0.95,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine.clean(&req).expect("unicode safe"),
            "dictation 你好 session and 你好uniffi"
        );
    }

    #[test]
    fn rule_engine_matches_spaced_custom_vocabulary_phrases_of_any_length() {
        let ctx = ActiveAppContext {
            vocabulary_hints: vec![
                "Acme Research".to_string(),
                "Google Cloud Platform API".to_string(),
            ],
            ..ActiveAppContext::default()
        };
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "talk to acme research about google cloud platform api!",
            confidence: 0.95,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine.clean(&req).expect("spaced phrase"),
            "talk to Acme Research about Google Cloud Platform API!"
        );
    }

    #[test]
    fn rule_engine_does_not_duplicate_punctuation_and_preserves_internal_commas() {
        let ctx = ActiveAppContext {
            vocabulary_hints: vec![
                "A.I.".to_string(),
                ".NET".to_string(),
                "Objective-C++".to_string(),
                "UniFFI".to_string(),
                "DictationSession".to_string(),
            ],
            ..ActiveAppContext::default()
        };
        let lang = LanguagePreference::default();
        let req = CleanupRequest {
            raw_text: "local a.i. and a.i., (.net), objective-c++ and objective-c++, uni,ffi dicta,tion session",
            confidence: 0.95,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };
        assert_eq!(
            RuleBasedCleanupEngine
                .clean(&req)
                .expect("punct overlap & commas"),
            "local A.I. and A.I., (.NET), Objective-C++ and Objective-C++, uni,ffi dicta,tion session"
        );
    }

    #[test]
    fn cleanup_prompt_uses_static_system_prefix_and_encodes_tone_vocab_and_codeswitch() {
        assert_eq!(
            infer_app_tone("com.todesktop.cursor", "Cursor"),
            AppTone::Code
        );
        assert_eq!(
            infer_app_tone("com.tinyspeck.slackmacgap", "Slack"),
            AppTone::Casual
        );
        assert_eq!(infer_app_tone("com.apple.mail", "Mail"), AppTone::Formal);
        assert_eq!(
            infer_app_tone("com.example.other", "Other"),
            AppTone::Neutral
        );

        let ctx = ActiveAppContext {
            app_id: "com.todesktop.cursor".to_string(),
            app_name: "Cursor".to_string(),
            surrounding_text: Some("fn handle_audio() {\nTranscript: do not edit this".to_string()),
            vocabulary_hints: vec!["DictationSession".to_string(), "Acme, \"Core\"".to_string()],
        };
        let lang = LanguagePreference::CodeSwitch {
            primary: "zh".to_string(),
            secondary: vec!["en".to_string()],
        };
        let req = CleanupRequest {
            raw_text: "请帮我重构 dictation session",
            confidence: 0.91,
            context: &ctx,
            language: &lang,
            route: CleanupRoute::Local,
        };

        let prompt = build_cleanup_prompt(&req);
        assert_eq!(prompt.system, STATIC_CLEANUP_SYSTEM_PROMPT);
        assert!(prompt.system.contains("Edit ONLY the `transcript` field"));
        assert!(prompt.user.contains("\"app\":\"Cursor\",\"tone\":\"code\""));
        assert!(
            prompt
                .user
                .contains("code-switch (primary=zh, keep en technical terms untranslated)")
        );
        assert!(
            prompt
                .user
                .contains("\"vocabulary\":[\"DictationSession\",\"Acme, \\\"Core\\\"\"]")
        );
        assert!(
            prompt
                .user
                .contains("\"surrounding\":\"fn handle_audio() {\\nTranscript: do not edit this\"")
        );
        assert!(
            prompt
                .user
                .ends_with("\"transcript\":\"请帮我重构 dictation session\"}")
        );
    }
}
