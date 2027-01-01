//! Lightweight latency, WER, and Zero-Edit Rate (ZER) eval harness for Localmoco.
//!
//! Starts with a zero-dependency baseline runner over [`DictationSession`] so real
//! ASR and cleanup engines can be plugged in and scored consistently from day one.

use std::time::{Duration, Instant};

use localmoco_core::{
    ActiveAppContext, AudioFrame, CoreError, DictationSession, NoopCleanupEngine, PrivacyPolicy,
    TranscriptChunk, TranscriptionEngine,
};

#[derive(Debug, Clone)]
struct EvalCase {
    name: &'static str,
    app_name: &'static str,
    simulated_asr_output: &'static str,
    expected_final: &'static str,
}

#[derive(Debug)]
struct ReplayAsr {
    transcript: &'static str,
}

impl TranscriptionEngine for ReplayAsr {
    fn id(&self) -> &'static str {
        "replay-stub"
    }

    fn push_audio(&mut self, _frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError> {
        Ok(None)
    }

    fn finalize(&mut self) -> Result<TranscriptChunk, CoreError> {
        Ok(TranscriptChunk {
            text: self.transcript.to_string(),
            confidence: 0.95,
            is_final: true,
        })
    }

    fn reset(&mut self) {}
}

/// Computes word error rate (`edit_distance / reference_word_count`) on whitespace-tokenized words.
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let ref_words: Vec<&str> = reference.split_whitespace().collect();
    let hyp_words: Vec<&str> = hypothesis.split_whitespace().collect();

    if ref_words.is_empty() {
        return if hyp_words.is_empty() { 0.0 } else { 1.0 };
    }

    let mut prev: Vec<usize> = (0..=hyp_words.len()).collect();
    let mut curr = vec![0; hyp_words.len() + 1];

    for (i, r) in ref_words.iter().enumerate() {
        curr[0] = i + 1;
        for (j, h) in hyp_words.iter().enumerate() {
            let cost = usize::from(r != h);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    #[allow(clippy::cast_precision_loss)]
    let distance = prev[hyp_words.len()] as f64;
    #[allow(clippy::cast_precision_loss)]
    let denom = ref_words.len() as f64;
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

fn main() {
    let cases = [
        EvalCase {
            name: "slack-casual",
            app_name: "Slack",
            simulated_asr_output: "hey can we push the standup to 10:30",
            expected_final: "hey can we push the standup to 10:30",
        },
        EvalCase {
            name: "code-prompt",
            app_name: "Cursor",
            simulated_asr_output: "refactor DictationSession in crates/localmoco-core/src/pipeline.rs",
            expected_final: "refactor DictationSession in crates/localmoco-core/src/pipeline.rs",
        },
        EvalCase {
            name: "self-correction",
            app_name: "Mail",
            simulated_asr_output: "let's meet on Tuesday actually make that Wednesday",
            expected_final: "Let's meet on Wednesday.",
        },
    ];

    let silent_frame = AudioFrame {
        samples: vec![0.0; 1_600],
        sample_rate_hz: 16_000,
    };

    let mut latencies = Vec::with_capacity(cases.len());
    let mut wer_sum = 0.0;
    let mut zero_edit_hits = 0usize;

    for case in &cases {
        let mut session = DictationSession::new(
            ReplayAsr {
                transcript: case.simulated_asr_output,
            },
            NoopCleanupEngine,
            PrivacyPolicy::default(),
        );
        session
            .start(ActiveAppContext {
                app_name: case.app_name.to_string(),
                ..ActiveAppContext::default()
            })
            .expect("session start");
        let _ = session.push_audio(&silent_frame).expect("push audio");

        let started = Instant::now();
        let output = session.finish().expect("session finish");
        let elapsed = started.elapsed();

        let wer = word_error_rate(case.expected_final, &output.cleaned_text);
        let zer = is_zero_edit(case.expected_final, &output.cleaned_text);
        if zer {
            zero_edit_hits += 1;
        }
        wer_sum += wer;
        latencies.push(elapsed);

        println!(
            "{:<18} | {:>6.2} ms | WER {:>5.1}% | ZER: {}",
            case.name,
            elapsed.as_secs_f64() * 1_000.0,
            wer * 100.0,
            if zer { "PASS" } else { "EDIT" }
        );
    }

    latencies.sort_unstable();
    #[allow(clippy::cast_precision_loss)]
    let avg_wer = (wer_sum / cases.len() as f64) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let zer_pct = (zero_edit_hits as f64 / cases.len() as f64) * 100.0;

    println!("--------------------------------------------------------");
    println!(
        "Summary: {} cases | avg WER: {:.1}% | ZER: {:.1}% | p50: {:.2} ms | p95: {:.2} ms",
        cases.len(),
        avg_wer,
        zer_pct,
        percentile_ms(&latencies, 0.50),
        percentile_ms(&latencies, 0.95),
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
    fn zero_edit_trims_outer_whitespace() {
        assert!(is_zero_edit("hello", "  hello \n"));
        assert!(!is_zero_edit("Hello.", "hello"));
    }
}
