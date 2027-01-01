//! Deterministic `<1ms` fast-path cleanup and hybrid LLM routing.

use crate::engine::{CleanupEngine, CleanupRequest};
use crate::error::CoreError;
use crate::models::LanguagePreference;

/// Fast, deterministic local cleanup (`<1ms`) that normalizes whitespace and strips
/// standalone spoken filler words (`uh`, `um`, `er`, `erm`).
///
/// Complex rewrites—self-corrections, paragraph formatting, bilingual code-switching,
/// and IDE vocabulary casing—are delegated to a local cleanup LLM via [`HybridCleanupEngine`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RuleBasedCleanupEngine;

impl CleanupEngine for RuleBasedCleanupEngine {
    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
        let cleaned = request
            .raw_text
            .split_whitespace()
            .filter(|token| !is_filler_word(token))
            .collect::<Vec<_>>()
            .join(" ");
        Ok(cleaned)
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
}
