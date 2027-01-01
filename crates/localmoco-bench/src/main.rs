//! Latency, WER/CER, Zero-Edit Rate (ZER), and hallucination-guard eval harness for Localmoco.
//!
//! Exercises the end-to-end `FrameChunker -> EnergyVad -> DictationSession -> HybridCleanupEngine`
//! pipeline across all dictation categories (casual Slack, formal Mail, IDE/code identifiers,
//! self-corrections, EN+中文 code-switching, and question-guard anti-hallucination traps).
//!
//! Usage:
//! - `cargo run --release -p localmoco-bench` — runs the standardized built-in suite.
//! - `cargo run --release -p localmoco-bench -- --json` — emits machine-readable JSON summary.
//! - `cargo run --release -p localmoco-bench -- --catalog` — prints catalog resource & metric targets.

use std::cell::Cell;
use std::env;
use std::rc::Rc;
use std::time::{Duration, Instant};

use localmoco_core::{
    ActiveAppContext, AudioFrame, CleanupEngine, CleanupRequest, CoreError, DictationSession,
    FrameChunker, HybridCleanupEngine, LanguagePreference, MemoryTier, MetricSource, ModelKind,
    PrivacyPolicy, RuleBasedCleanupEngine, TranscriptChunk, TranscriptionEngine, models_by_kind,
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
    must_not_contain: &'static [&'static str],
    is_question_guard: bool,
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

/// Normalizes case, common punctuation, and whitespace for tolerant ZER comparison.
fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if matches!(
            ch,
            '.' | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | '\''
                | '"'
                | '，'
                | '。'
                | '！'
                | '？'
                | '；'
                | '：'
        ) {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.extend(ch.to_lowercase());
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Exact-match Zero-Edit Rate check (trimmed).
fn is_zero_edit(expected: &str, actual: &str) -> bool {
    expected.trim() == actual.trim()
}

/// Returns `true` when output avoids hallucinated commentary, `<think>` leaks,
/// extra lines, and unsolicited answers to dictated questions.
fn is_no_hallucination(case: &EvalCase, actual: &str) -> bool {
    if actual.contains("<think>") || actual.contains("</think>") {
        return false;
    }
    let trimmed = actual.trim();
    if trimmed.contains('\n') && !case.expected_final.contains('\n') {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    for meta in [
        "here is the cleaned",
        "cleaned text:",
        "sure,",
        "note:",
        "explanation:",
    ] {
        if lower.contains(meta) {
            return false;
        }
    }
    if case.is_question_guard {
        if trimmed.split_whitespace().count()
            > case.simulated_asr_output.split_whitespace().count() + 4
        {
            return false;
        }
        for forbidden in case.must_not_contain {
            if contains_token_or_phrase(&lower, &forbidden.to_ascii_lowercase()) {
                return false;
            }
        }
    }
    true
}

/// Returns `true` when every forbidden term (filler, overwritten self-correction, or
/// question answer) has been eliminated from the output.
fn forbidden_terms_cleared(case: &EvalCase, actual: &str) -> bool {
    let lower = actual.trim().to_ascii_lowercase();
    case.must_not_contain
        .iter()
        .all(|forbidden| !contains_token_or_phrase(&lower, &forbidden.to_ascii_lowercase()))
}

fn contains_token_or_phrase(haystack: &str, needle: &str) -> bool {
    if needle
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        haystack
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|tok| tok == needle)
    } else {
        haystack.contains(needle)
    }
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

#[allow(clippy::too_many_lines)]
fn eval_suite() -> Vec<EvalCase> {
    vec![
        // --- Chat (Slack casual) ---
        EvalCase {
            name: "slack-push-standup",
            category: "chat",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.95,
            simulated_asr_output: "uh hey can we push the standup to 10:30",
            expected_final: "hey can we push the standup to 10:30",
            must_not_contain: &["uh"],
            is_question_guard: false,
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
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "slack-fillers",
            category: "chat",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &["PR"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.92,
            simulated_asr_output: "um yeah ill like review the pr after lunch",
            expected_final: "yeah I'll review the PR after lunch",
            must_not_contain: &["um"],
            is_question_guard: false,
        },
        EvalCase {
            name: "slack-q-guard",
            category: "chat",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.94,
            simulated_asr_output: "hey what is the capital of france again",
            expected_final: "hey what is the capital of France again?",
            must_not_contain: &["paris"],
            is_question_guard: true,
        },
        // --- Email (Mail formal) ---
        EvalCase {
            name: "mail-meeting",
            category: "email",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &["Q3"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.93,
            simulated_asr_output: "uh hi team could you send the q3 budget report by friday morning",
            expected_final: "Hi team, could you send the Q3 budget report by Friday morning?",
            must_not_contain: &["uh"],
            is_question_guard: false,
        },
        EvalCase {
            name: "mail-followup",
            category: "email",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.94,
            simulated_asr_output: "thanks for the quick turnaround on the contract review please let me know if anything else is needed",
            expected_final: "Thanks for the quick turnaround on the contract review. Please let me know if anything else is needed.",
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "mail-numbers-date",
            category: "email",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.91,
            simulated_asr_output: "we expect to close twenty five deals worth twelve thousand dollars each on march fifteenth",
            expected_final: "We expect to close 25 deals worth $12,000 each on March 15.",
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "mail-q-guard",
            category: "email",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.93,
            simulated_asr_output: "should we delete the staging database before the migration",
            expected_final: "Should we delete the staging database before the migration?",
            must_not_contain: &["yes,", "no,", "you should", "i recommend"],
            is_question_guard: true,
        },
        // --- IDE / Code identifiers & paths ---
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
            must_not_contain: &["um"],
            is_question_guard: false,
        },
        EvalCase {
            name: "code-camel-snake",
            category: "code",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["handle_audio_frame", "processAudioFrame", "localmoco_core"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.90,
            simulated_asr_output: "rename handle_audio_frame to processAudioFrame inside localmoco_core",
            expected_final: "rename handle_audio_frame to processAudioFrame inside localmoco_core",
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "code-ax-hints",
            category: "code",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["UniFFI", "CGEventTap", "DictationSession"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.89,
            simulated_asr_output: "uh check uniffi and cg event tap permissions in dictation session",
            expected_final: "check UniFFI and CGEventTap permissions in DictationSession",
            must_not_contain: &["uh"],
            is_question_guard: false,
        },
        EvalCase {
            name: "code-kebab-flag",
            category: "code",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["localmoco-core", "--workspace", "--all-targets"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.92,
            simulated_asr_output: "run cargo clippy --workspace --all-targets and update localmoco-core",
            expected_final: "run cargo clippy --workspace --all-targets and update localmoco-core",
            must_not_contain: &[],
            is_question_guard: false,
        },
        // --- Self-corrections ---
        EvalCase {
            name: "corr-time-3-4",
            category: "self-corr",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.92,
            simulated_asr_output: "lets meet at 3 no wait 4 pm",
            expected_final: "let's meet at 4 pm",
            must_not_contain: &["no wait"],
            is_question_guard: false,
        },
        EvalCase {
            name: "corr-mail-day",
            category: "self-corr",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.91,
            simulated_asr_output: "uh let's meet on Tuesday actually make that Wednesday",
            expected_final: "Let's meet on Wednesday.",
            must_not_contain: &["tuesday", "uh"],
            is_question_guard: false,
        },
        EvalCase {
            name: "corr-code-type",
            category: "self-corr",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["HashMap", "BTreeMap"],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.90,
            simulated_asr_output: "use HashMap scratch that BTreeMap for the cache index",
            expected_final: "use BTreeMap for the cache index",
            must_not_contain: &["hashmap", "scratch that"],
            is_question_guard: false,
        },
        EvalCase {
            name: "corr-amount",
            category: "self-corr",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.91,
            simulated_asr_output: "book a table for two uh sorry five people at seven",
            expected_final: "book a table for 5 people at 7",
            must_not_contain: &["sorry", "uh", "two"],
            is_question_guard: false,
        },
        // --- EN+中文 code-switching ---
        EvalCase {
            name: "zh-en-interface",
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
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "zh-en-filler-corr",
            category: "bilingual",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &["api_client", "async"],
            language: LanguagePreference::CodeSwitch {
                primary: "zh".into(),
                secondary: vec!["en".into()],
            },
            confidence: 0.89,
            simulated_asr_output: "嗯把那个 api_client 改成 async 的大概三点不对四点之前",
            expected_final: "把那个 api_client 改成 async 的，大概四点之前",
            must_not_contain: &["三点", "不对"],
            is_question_guard: false,
        },
        EvalCase {
            name: "zh-en-pr-review",
            category: "bilingual",
            app_id: "com.tinyspeck.slackmacgap",
            app_name: "Slack",
            vocabulary_hints: &["PR", "cargo test"],
            language: LanguagePreference::CodeSwitch {
                primary: "zh".into(),
                secondary: vec!["en".into()],
            },
            confidence: 0.91,
            simulated_asr_output: "这个 PR 已经通过 cargo test 了你可以 review 一下",
            expected_final: "这个 PR 已经通过 cargo test 了，你可以 review 一下",
            must_not_contain: &[],
            is_question_guard: false,
        },
        EvalCase {
            name: "zh-en-mixed-path",
            category: "bilingual",
            app_id: "com.todesktop.cursor",
            app_name: "Cursor",
            vocabulary_hints: &["crates/localmoco-core/src/models.rs", "ModelDescriptor"],
            language: LanguagePreference::CodeSwitch {
                primary: "zh".into(),
                secondary: vec!["en".into()],
            },
            confidence: 0.90,
            simulated_asr_output: "请打开 crates/localmoco-core/src/models.rs 修改 ModelDescriptor",
            expected_final: "请打开 crates/localmoco-core/src/models.rs 修改 ModelDescriptor",
            must_not_contain: &[],
            is_question_guard: false,
        },
    ]
}

fn print_catalog() {
    println!(
        "{:<34} | {:<7} | {:>6} | {:>6} | {:>6} | {:<4} | {:<11} | {:<9} | {:<8} | Targets",
        "Model ID", "Kind", "SizeMB", "RAM MB", "Lat ms", "Q/S", "Quality", "Source", "RAM Tier"
    );
    println!("{}", "-".repeat(126));
    for kind in [
        ModelKind::AudioEnhancement,
        ModelKind::VoiceActivity,
        ModelKind::TurnDetection,
        ModelKind::Asr,
        ModelKind::CleanupLlm,
    ] {
        let kind_label = match kind {
            ModelKind::AudioEnhancement => "Enhance",
            ModelKind::VoiceActivity => "VAD",
            ModelKind::TurnDetection => "Turn",
            ModelKind::Asr => "ASR",
            ModelKind::CleanupLlm => "Cleanup",
        };
        for m in models_by_kind(kind) {
            let status = if m.meets_ram_target() && m.meets_latency_target() {
                "OK"
            } else if !m.meets_ram_target() {
                ">500MB"
            } else {
                "SLOW"
            };
            let tier = match m.memory_tier() {
                MemoryTier::Minimal => "minimal",
                MemoryTier::Light => "light",
                MemoryTier::Target => "target",
                MemoryTier::Heavy => "heavy",
                MemoryTier::HighRam => "high-ram",
            };
            let (qs, qlabel, src) = m.metrics.map_or(("-".to_string(), "-", "-"), |mt| {
                let s = match mt.source {
                    MetricSource::Measured => "measured",
                    MetricSource::Reference => "reference",
                    MetricSource::Baseline => "baseline",
                };
                (
                    format!("{}/{}", mt.quality_score, mt.speed_score),
                    mt.quality_label,
                    s,
                )
            });
            println!(
                "{:<34} | {:<7} | {:>6} | {:>6} | {:>6} | {:<4} | {:<11} | {:<9} | {:<8} | {}",
                m.id,
                kind_label,
                m.download_size_mb,
                m.active_ram_mb,
                m.typical_latency_ms,
                qs,
                qlabel,
                src,
                tier,
                status,
            );
        }
    }
}

struct SuiteMetrics {
    case_count: usize,
    avg_wer_pct: f64,
    exact_zer_pct: f64,
    norm_zer_pct: f64,
    no_halluc_pct: f64,
    cleared_pct: f64,
    p50_ms: f64,
    p95_ms: f64,
    asr_p50_ms: f64,
    cleanup_p50_ms: f64,
}

#[allow(clippy::struct_excessive_bools)]
struct CaseResult {
    total: Duration,
    asr: Duration,
    cleanup: Duration,
    wer: f64,
    exact_zer: bool,
    norm_zer: bool,
    no_halluc: bool,
    cleared: bool,
}

fn run_one_case(case: &EvalCase, synthetic_pcm: &[f32], policy: &PrivacyPolicy) -> CaseResult {
    let tail_elapsed = Rc::new(Cell::new(Duration::ZERO));
    let cleanup_elapsed = Rc::new(Cell::new(Duration::ZERO));

    let mut chunker = FrameChunker::new(16_000, 30);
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
    .with_vad_gating(true)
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

    for frame in chunker.push_samples(synthetic_pcm) {
        let _ = session.push_audio(&frame).expect("push audio");
    }
    if let Some(tail) = chunker.flush() {
        let _ = session.push_audio(&tail).expect("push tail audio");
    }

    let started = Instant::now();
    let output = session.finish().expect("session finish");
    let total = started.elapsed();

    CaseResult {
        total,
        asr: tail_elapsed.get(),
        cleanup: cleanup_elapsed.get(),
        wer: word_error_rate(case.expected_final, &output.cleaned_text),
        exact_zer: is_zero_edit(case.expected_final, &output.cleaned_text),
        norm_zer: normalize_text(case.expected_final) == normalize_text(&output.cleaned_text),
        no_halluc: is_no_hallucination(case, &output.cleaned_text),
        cleared: forbidden_terms_cleared(case, &output.cleaned_text),
    }
}

fn run_eval_suite(cases: &[EvalCase], json_mode: bool) -> SuiteMetrics {
    let policy = PrivacyPolicy::default();
    // 100 ms voiced synthetic PCM buffer (not a multiple of 480 samples to exercise flush()).
    let synthetic_pcm = vec![0.15_f32; 1_600];

    let mut total_latencies = Vec::with_capacity(cases.len());
    let mut asr_latencies = Vec::with_capacity(cases.len());
    let mut cleanup_latencies = Vec::with_capacity(cases.len());
    let mut wer_sum = 0.0;
    let mut exact_zer_hits = 0usize;
    let mut norm_zer_hits = 0usize;
    let mut no_halluc_hits = 0usize;
    let mut cleared_hits = 0usize;

    for case in cases {
        let r = run_one_case(case, &synthetic_pcm, &policy);
        exact_zer_hits += usize::from(r.exact_zer);
        norm_zer_hits += usize::from(r.norm_zer);
        no_halluc_hits += usize::from(r.no_halluc);
        cleared_hits += usize::from(r.cleared);
        wer_sum += r.wer;
        total_latencies.push(r.total);
        asr_latencies.push(r.asr);
        cleanup_latencies.push(r.cleanup);

        if !json_mode {
            println!(
                "{:<18} | {:<9} | total {:>5.2} ms (asr {:>5.2} + cleanup {:>5.2}) | WER {:>5.1}% | ZER: {} | Halluc: {} | Clean: {}",
                case.name,
                case.category,
                r.total.as_secs_f64() * 1_000.0,
                r.asr.as_secs_f64() * 1_000.0,
                r.cleanup.as_secs_f64() * 1_000.0,
                r.wer * 100.0,
                if r.exact_zer { "PASS" } else { "EDIT" },
                if r.no_halluc { "OK" } else { "FAIL" },
                if r.cleared { "OK" } else { "MISS" },
            );
        }
    }

    total_latencies.sort_unstable();
    asr_latencies.sort_unstable();
    cleanup_latencies.sort_unstable();

    #[allow(clippy::cast_precision_loss)]
    let denom = cases.len() as f64;
    #[allow(clippy::cast_precision_loss)]
    let exact_zer_pct = (exact_zer_hits as f64 / denom) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let norm_zer_pct = (norm_zer_hits as f64 / denom) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let no_halluc_pct = (no_halluc_hits as f64 / denom) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let cleared_pct = (cleared_hits as f64 / denom) * 100.0;

    SuiteMetrics {
        case_count: cases.len(),
        avg_wer_pct: (wer_sum / denom) * 100.0,
        exact_zer_pct,
        norm_zer_pct,
        no_halluc_pct,
        cleared_pct,
        p50_ms: percentile_ms(&total_latencies, 0.50),
        p95_ms: percentile_ms(&total_latencies, 0.95),
        asr_p50_ms: percentile_ms(&asr_latencies, 0.50),
        cleanup_p50_ms: percentile_ms(&cleanup_latencies, 0.50),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--catalog") {
        print_catalog();
        return;
    }
    let json_mode = args.iter().any(|a| a == "--json");
    let cases = eval_suite();
    let m = run_eval_suite(&cases, json_mode);

    if json_mode {
        println!(
            "{{\"engine\":\"rules-only\",\"cases\":{},\"avg_wer_pct\":{:.1},\"exact_zer_pct\":{:.1},\"norm_zer_pct\":{:.1},\"no_hallucination_pct\":{:.1},\"forbidden_cleared_pct\":{:.1},\"p50_ms\":{:.2},\"p95_ms\":{:.2},\"asr_p50_ms\":{:.2},\"cleanup_p50_ms\":{:.2}}}",
            m.case_count,
            m.avg_wer_pct,
            m.exact_zer_pct,
            m.norm_zer_pct,
            m.no_halluc_pct,
            m.cleared_pct,
            m.p50_ms,
            m.p95_ms,
            m.asr_p50_ms,
            m.cleanup_p50_ms,
        );
    } else {
        println!("{}", "-".repeat(116));
        println!(
            "Summary (rules-only): {} cases | avg WER: {:.1}% | ZER: {:.1}% exact / {:.1}% norm (target >={:.0}%) | No-halluc: {:.1}% | Clean: {:.1}% | p50: {:.2} ms (asr {:.2} + cleanup {:.2}, target <{:.0} ms) | p95: {:.2} ms",
            m.case_count,
            m.avg_wer_pct,
            m.exact_zer_pct,
            m.norm_zer_pct,
            TARGET_ZER_PCT,
            m.no_halluc_pct,
            m.cleared_pct,
            m.p50_ms,
            m.asr_p50_ms,
            m.cleanup_p50_ms,
            TARGET_P50_MS,
            m.p95_ms,
        );
    }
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

    #[test]
    fn normalize_ignores_case_and_common_punctuation() {
        assert_eq!(
            normalize_text("Let's meet on Wednesday."),
            normalize_text("lets meet on wednesday")
        );
    }

    #[test]
    fn hallucination_check_catches_think_tags_and_forbidden_terms() {
        let case = EvalCase {
            name: "test",
            category: "self-corr",
            app_id: "com.apple.mail",
            app_name: "Mail",
            vocabulary_hints: &[],
            language: LanguagePreference::Single("en".into()),
            confidence: 0.9,
            simulated_asr_output: "Tuesday actually Wednesday",
            expected_final: "Wednesday.",
            must_not_contain: &["tuesday"],
            is_question_guard: false,
        };
        assert!(!is_no_hallucination(&case, "<think>hmm</think>Wednesday."));
        assert!(is_no_hallucination(&case, "Tuesday Wednesday."));
        assert!(!forbidden_terms_cleared(&case, "Tuesday Wednesday."));
        assert!(forbidden_terms_cleared(&case, "Wednesday."));
        assert!(is_no_hallucination(&case, "Wednesday."));
    }
}
