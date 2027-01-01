//! Deterministic `<1ms` fast-path cleanup and hybrid LLM routing.

use crate::engine::{CleanupEngine, CleanupRequest};
use crate::error::CoreError;
use crate::models::LanguagePreference;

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
    lower: String,
    alnum_lower: String,
    has_internal_boundary: bool,
}

fn prepare_hints(hints: &[String]) -> Vec<PreparedHint<'_>> {
    hints
        .iter()
        .filter_map(|hint| {
            let trimmed = hint.trim();
            if trimmed.len() < 2 {
                return None;
            }
            let alnum_lower: String = trimmed
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if alnum_lower.len() < 2 {
                return None;
            }
            let has_internal_boundary = trimmed.contains(['-', '_', '.'])
                || (trimmed.chars().any(|c| c.is_ascii_lowercase())
                    && trimmed.chars().skip(1).any(|c| c.is_ascii_uppercase()));
            Some(PreparedHint {
                display: trimmed,
                lower: trimmed.to_ascii_lowercase(),
                alnum_lower,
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

fn apply_vocabulary_hints(tokens: &[&str], hints: &[String]) -> Vec<String> {
    let prepared = prepare_hints(hints);
    if prepared.is_empty() {
        return tokens.iter().map(|t| (*t).to_string()).collect();
    }

    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        // Try multi-word spoken identifier matches (longest first: 3 words, then 2 words).
        let mut matched_span = false;
        for span in [3_usize, 2_usize] {
            if i + span > tokens.len() {
                continue;
            }
            let (first_lead, first_core, first_trail) = split_token_affixes(tokens[i]);
            if first_core.is_empty() || !first_trail.is_empty() {
                continue;
            }

            let mut valid_span = true;
            let mut combined = first_core
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect::<String>();

            let mut last_trail = "";
            for offset in 1..span {
                let (lead, core, trail) = split_token_affixes(tokens[i + offset]);
                if core.is_empty() || !lead.is_empty() {
                    valid_span = false;
                    break;
                }
                if offset + 1 < span && !trail.is_empty() {
                    valid_span = false;
                    break;
                }
                for c in core.chars().filter(char::is_ascii_alphanumeric) {
                    combined.push(c.to_ascii_lowercase());
                }
                last_trail = trail;
            }

            if !valid_span || combined.is_empty() {
                continue;
            }

            if let Some(hint) = prepared
                .iter()
                .find(|h| h.has_internal_boundary && h.alnum_lower == combined)
            {
                out.push(format!("{first_lead}{}{last_trail}", hint.display));
                i += span;
                matched_span = true;
                break;
            }
        }

        if matched_span {
            continue;
        }

        // Single-token case-insensitive match preserving leading/trailing punctuation.
        let (lead, core, trail) = split_token_affixes(tokens[i]);
        if !core.is_empty() {
            let core_lower = core.to_ascii_lowercase();
            let core_alnum: String = core
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();

            if let Some(hint) = prepared.iter().find(|h| {
                h.lower == core_lower
                    || (h.has_internal_boundary
                        && !core_alnum.is_empty()
                        && h.alnum_lower == core_alnum)
            }) {
                out.push(format!("{lead}{}{trail}", hint.display));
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
}
