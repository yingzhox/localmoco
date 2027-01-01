//! Latency, WER, and Zero-Edit Rate (ZER) eval harness for Localmoco.
//!
//! Exercises the end-to-end `FrameChunker -> EnergyVad -> DictationSession -> HybridCleanupEngine`
//! pipeline with per-stage (`ASR tail` + `Cleanup`) latency breakdown and bilingual CJK-aware WER.

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use localmoco_core::{
    ActiveAppContext, AudioFrame, CleanupEngine, CleanupRequest, CoreError, DictationSession,
    EnergyVad, FrameChunker, HybridCleanupEngine, LanguagePreference, PrivacyPolicy,
    RuleBasedCleanupEngine, TranscriptChunk, TranscriptionEngine, VadEngine, VadState,
};

const TARGET_P50_MS: f64 = 400.0;
const TARGET_ZER_PCT: f64 = 75.0;

#[derive(Debug, Clone)]
struct EvalCase {
    name: &'static str,
    category: &'static str,
    app_id: &'static str,
    app_name: &'static str,
    vocabulary_hints: &'static [&'static str],
    language: LanguagePreference,
    confidence: f32,
    simulated_asr_output: &'static str,
    expected_final: &'static str,
}

#[derive(Debug)]
struct TimedReplayAsr {
    transcript: &'static str,
    confidence: f32,
    tail_elapsed: Rc<Cell<Duration>>,
}

impl TranscriptionEngine for TimedReplayAsr {
    fn id(&self) -> &'static str {
        "replay-stub"
    }

    fn push_audio(&mut self, _frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError> {
        Ok(None)
    }

    fn finalize(&mut self) -> Result<TranscriptChunk, CoreError> {
        let started = Instant::now();
        let chunk = TranscriptChunk {
            text: self.transcript.to_string(),
            confidence: self.confidence,
            is_final: true,
        };
        self.tail_elapsed.set(started.elapsed());
        Ok(chunk)
    }

    fn reset(&mut self) {}
}

#[derive(Debug)]
struct TimedCleanup<C> {
    inner: C,
    cleanup_elapsed: Rc<Cell<Duration>>,
}

impl<C: CleanupEngine> CleanupEngine for TimedCleanup<C> {
    fn clean(&self, request: &CleanupRequest<'_>) -> Result<String, CoreError> {
        let started = Instant::now();
        let out = self.inner.clean(request);
        self.cleanup_elapsed.set(started.elapsed());
        out
    }
}

/// Tokenizes text for WER/CER evaluation: splits unspaced CJK characters individually
/// while keeping Latin/alphanumeric words intact.
fn tokenize_for_wer(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else if is_cjk(ch) {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            tokens.push(ch.to_string());
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

const fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
    )
}

/// Computes bilingual-aware word/character error rate (`edit_distance / reference_tokens`).
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let ref_tokens = tokenize_for_wer(reference);
    let hyp_tokens = tokenize_for_wer(hypothesis);

    if ref_tokens.is_empty() {
        return if hyp_tokens.is_empty() { 0.0 } else { 1.0 };
    }

    let mut prev: Vec<usize> = (0..=hyp_tokens.len()).collect();
    let mut curr = vec![0; hyp_tokens.len() + 1];

    for (i, r) in ref_tokens.iter().enumerate() {
        curr[0] = i + 1;
        for (j, h) in hyp_tokens.iter().enumerate() {
            let cost = usize::from(r != h);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    #[allow(clippy::cast_precision_loss)]
    let distance = prev[hyp_tokens.len()] as f64;
    #[allow(clippy::cast_precision_loss)]
    let denom = ref_tokens.len() as f64;
    distance / denom
}

/// Exact-match Zero-Edit Rate check (trimmed).
fn is_zero_edit(expected: &str, actual: &str) -> bool {
    expected.trim() == actual.trim()
}

fn percentile_ms(sorted: &[Duration], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)].as_secs_f64() * 1_000.0
}

fn eval_suite() -> Vec<EvalCase> {
    vec![
        EvalCase {
            name: "slack-casual",
            category: "chat",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.95,
            simulated_asr_output: "uh hey can we push the standup to 10:30",
            expected_final: "hey can we push the standup to 10:30",
        },
        EvalCase {
            name: "slack-fast-path",
            category: "chat",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.97,
            simulated_asr_output: "looks good to me",
            expected_final: "looks good to me",
        },
        EvalCase {
            name: "code-file-path",
            category: "code",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["DictationSession", "crates/localmoco-core/src/pipeline.rs"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.93,
            simulated_asr_output: "um refactor DictationSession in crates/localmoco-core/src/pipeline.rs",
            expected_final: "refactor DictationSession in crates/localmoco-core/src/pipeline.rs",
        },
        EvalCase {
            name: "mail-self-correct",
            category: "email",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.91,
            simulated_asr_output: "uh let's meet on Tuesday actually make that Wednesday",
            expected_final: "Let's meet on Wednesday.",
        },
        EvalCase {
            name: "codeswitch-zh-en",
            category: "bilingual",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["DictationSession", "UniFFI"],
            language: LanguagePreference::CodeSwitch {
                primary: "zh".into(),
                secondary: vec!["en".into()],
            },
            confidence: 0.90,
            simulated_asr_output: "请帮我检查 DictationSession 和 UniFFI 的接口",
            expected_final: "请帮我检查 DictationSession 和 UniFFI 的接口",
        },
    ]
}

fn main() {
    let cases = eval_suite();
    let policy = PrivacyPolicy::default();

    // 100 ms voiced synthetic PCM buffer (not a multiple of 480 samples to exercise flush()).
    let synthetic_pcm = vec![0.15_f32; 1_600];

    let mut total_latencies = Vec::with_capacity(cases.len());
    let mut asr_latencies = Vec::with_capacity(cases.len());
    let mut cleanup_latencies = Vec::with_capacity(cases.len());
    let mut wer_sum = 0.0;
    let mut zero_edit_hits = 0usize;

    for case in &cases {
        let tail_elapsed = Rc::new(Cell::new(Duration::ZERO));
        let cleanup_elapsed = Rc::new(Cell::new(Duration::ZERO));

        let mut chunker = FrameChunker::new(16_000, 30);
        let mut vad = EnergyVad::default();
        let mut session = DictationSession::new(
            TimedReplayAsr {
                transcript: case.simulated_asr_output,
                confidence: case.confidence,
                tail_elapsed: Rc::clone(&tail_elapsed),
            },
            TimedCleanup {
                inner: HybridCleanupEngine::new(RuleBasedCleanupEngine),
                cleanup_elapsed: Rc::clone(&cleanup_elapsed),
            },
            policy.clone(),
        )
        .with_language(case.language.clone());

        session
            .start(ActiveAppContext {
                app_id: case.app_id.to_string(),
                app_name: case.app_name.to_string(),
                surrounding_text: None,
                vocabulary_hints: case
                    .vocabulary_hints
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
            })
            .expect("session start");

        for frame in chunker.push_samples(&synthetic_pcm) {
            if vad.classify(&frame) == VadState::Speech {
                let _ = session.push_audio(&frame).expect("push audio");
            }
        }
        if let Some(tail) = chunker.flush()
            && vad.classify(&tail) == VadState::Speech
        {
            let _ = session.push_audio(&tail).expect("push tail audio");
        }

        let started = Instant::now();
        let output = session.finish().expect("session finish");
        let total = started.elapsed();

        let asr_ms = tail_elapsed.get().as_secs_f64() * 1_000.0;
        let cleanup_ms = cleanup_elapsed.get().as_secs_f64() * 1_000.0;
        let wer = word_error_rate(case.expected_final, &output.cleaned_text);
        let zer = is_zero_edit(case.expected_final, &output.cleaned_text);
        if zer {
            zero_edit_hits += 1;
        }
        wer_sum += wer;
        total_latencies.push(total);
        asr_latencies.push(tail_elapsed.get());
        cleanup_latencies.push(cleanup_elapsed.get());

        println!(
            "{:<18} | {:<9} | total {:>5.2} ms (asr {:>5.2} + cleanup {:>5.2}) | WER {:>5.1}% | ZER: {}",
            case.name,
            case.category,
            total.as_secs_f64() * 1_000.0,
            asr_ms,
            cleanup_ms,
            wer * 100.0,
            if zer { "PASS" } else { "EDIT" },
        );
    }

    total_latencies.sort_unstable();
    asr_latencies.sort_unstable();
    cleanup_latencies.sort_unstable();

    #[allow(clippy::cast_precision_loss)]
    let avg_wer = (wer_sum / cases.len() as f64) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let zer_pct = (zero_edit_hits as f64 / cases.len() as f64) * 100.0;

    println!(
        "------------------------------------------------------------------------------------------"
    );
    println!(
        "Summary: {} cases | avg WER: {:.1}% | ZER: {:.1}% (target >={:.0}%) | p50: {:.2} ms (asr {:.2} + cleanup {:.2}, target <{:.0} ms) | p95: {:.2} ms",
        cases.len(),
        avg_wer,
        zer_pct,
        TARGET_ZER_PCT,
        percentile_ms(&total_latencies, 0.50),
        percentile_ms(&asr_latencies, 0.50),
        percentile_ms(&cleanup_latencies, 0.50),
        TARGET_P50_MS,
        percentile_ms(&total_latencies, 0.95),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wer_is_zero_for_exact_match() {
        assert!((word_error_rate("hello world", "hello world") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn wer_counts_single_substitution() {
        let wer = word_error_rate("let us meet Tuesday", "let us meet Wednesday");
        assert!((wer - 0.25).abs() < 1e-9);
    }

    #[test]
    fn wer_tokenizes_bilingual_cjk_per_character() {
        // "请帮我检查" (5 CJK chars) + "DictationSession" (1 English word) = 6 tokens; 1 char diff = 1/6.
        let wer = word_error_rate("请帮我检查 DictationSession", "请帮我查看 DictationSession");
        assert!((wer - (2.0 / 6.0)).abs() < 1e-9);
    }

    #[test]
    fn zero_edit_trims_outer_whitespace() {
        assert!(is_zero_edit("hello", "  hello \n"));
        assert!(!is_zero_edit("Hello.", "hello"));
    }
}
