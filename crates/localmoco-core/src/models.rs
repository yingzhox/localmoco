//! Model catalog, language capability metadata, and SHA-256 weight verification.

use std::fmt::Write as _;

use crate::error::CoreError;

/// Pipeline role performed by a catalog model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Real-time speech enhancement / noise suppression upstream of VAD and ASR.
    AudioEnhancement,
    /// Neural voice activity detection gating audio frames into ASR.
    VoiceActivity,
    /// Semantic end-of-turn detection used in Hands-Free (`2× Right ⌘`) mode.
    TurnDetection,
    /// Streaming or offline speech recognition.
    Asr,
    /// Post-processing transcript cleanup.
    CleanupLlm,
}

impl ModelKind {
    /// Returns `true` for Stage-0 audio frontend models running upstream of ASR.
    #[must_use]
    pub const fn is_audio_frontend(self) -> bool {
        matches!(
            self,
            Self::AudioEnhancement | Self::VoiceActivity | Self::TurnDetection
        )
    }
}

/// Underlying inference runtime used to execute a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRuntime {
    /// macOS built-in on-device speech engine (`SpeechAnalyzer` on macOS 26+ / `SFSpeechRecognizer`).
    AppleSpeech,
    /// Apple Silicon `CoreML` / Neural Engine via `FluidAudio`.
    FluidAudio,
    /// Cross-platform ONNX Runtime (`ort` / `transcribe-rs`).
    OnnxOrt,
    /// Apple Silicon native Metal inference via `mlx-swift`.
    MlxSwift,
    /// Cross-platform GGUF inference via `llama.cpp`.
    LlamaCpp,
    /// macOS 26+ built-in Apple Foundation Models framework.
    AppleFoundation,
    /// Optional localhost sidecar for bleeding-edge models (e.g., Photon).
    LocalSidecar,
    /// Zero-weight deterministic cleanup rules.
    DeterministicRules,
}

/// Language support advertised by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageCapability {
    /// Supports English only; degrades on other languages.
    EnglishOnly,
    /// Supports multiple languages, one primary language per utterance.
    Multilingual { languages: &'static [&'static str] },
    /// Handles mid-sentence language mixing (e.g., `zh` + `en` technical dictation).
    CodeSwitching { languages: &'static [&'static str] },
    /// Does not depend on spoken language (e.g., deterministic whitespace/punctuation rules).
    LanguageAgnostic,
}

impl LanguageCapability {
    /// Returns `true` if the capability covers the given ISO 639-1 language tag (case-insensitive).
    #[must_use]
    pub fn supports_language(self, lang: &str) -> bool {
        let normalized = normalize_lang(lang);
        match self {
            Self::EnglishOnly => normalized == "en",
            Self::Multilingual { languages } | Self::CodeSwitching { languages } => languages
                .iter()
                .any(|supported| supported.eq_ignore_ascii_case(&normalized)),
            Self::LanguageAgnostic => true,
        }
    }
}

/// User's desired dictation language mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LanguagePreference {
    /// Single fixed language (ISO 639-1 code, e.g. `"en"`, `"zh"`).
    Single(String),
    /// Automatically detect the spoken language per utterance.
    AutoDetect,
    /// Mixed-language dictation where secondary language tokens (e.g. English code terms)
    /// must be preserved inside primary-language speech without translation.
    CodeSwitch {
        primary: String,
        secondary: Vec<String>,
    },
}

impl Default for LanguagePreference {
    fn default() -> Self {
        Self::Single("en".to_string())
    }
}

/// Compatibility verdict between a `ModelDescriptor` and a `LanguagePreference`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompatibilityStatus {
    Compatible,
    Limited { reason: String },
    Incompatible { reason: String },
}

/// Origin of a model's catalog benchmark metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricSource {
    /// Measured locally on Apple Silicon in Localmoco's benchmark harness.
    Measured,
    /// Derived from published upstream/leaderboard benchmarks (not yet run locally).
    Reference,
    /// Deterministic rule-based baseline (`localmoco-bench`).
    Baseline,
}

/// Concise quality & speed ratings displayed in model catalog selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMetrics {
    /// Quality tier from `1` (basic) to `5` (best-in-tier).
    pub quality_score: u8,
    /// Speed tier from `1` (slowest) to `5` (fastest), derived from p50 latency.
    pub speed_score: u8,
    /// Short headline quality figure (e.g. `"2.1% WER"` or `"75% EN ZER"`).
    pub quality_label: &'static str,
    /// Provenance indicating whether figures are locally measured or published reference data.
    pub source: MetricSource,
}

/// Active memory bucket aligned with Localmoco's `<500 MB` product target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    /// Zero-weight deterministic rules or OS-managed framework assets.
    Minimal,
    /// Under 250 MB active RAM.
    Light,
    /// 250–499 MB active RAM (meets `<500 MB` target).
    Target,
    /// 500–999 MB active RAM (exceeds ideal `<500 MB` target).
    Heavy,
    /// 1 GB+ active RAM.
    HighRam,
}

/// Default Cloudflare R2 public CDN mirror for verified, permissively licensed model weights.
pub const MODEL_MIRROR_BASE_URL: &str = "https://assets.localmoco.app";

/// Declarative metadata for an ASR or cleanup model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: &'static str,
    pub display_name: &'static str,
    pub kind: ModelKind,
    pub runtime: ModelRuntime,
    pub language_capability: LanguageCapability,
    pub supports_streaming: bool,
    /// Approximate parameter count in millions (`0` for OS-managed or rule-based engines).
    pub param_count_millions: u32,
    pub download_size_mb: u32,
    pub active_ram_mb: u32,
    pub typical_latency_ms: u32,
    pub license: &'static str,
    /// Canonical pinned upstream `https://` download URL for single-file downloadable models.
    pub download_url: Option<&'static str>,
    /// Whether this model's license permits mirroring on Localmoco's R2 CDN (`MODEL_MIRROR_BASE_URL`).
    pub mirror_enabled: bool,
    pub sha256: Option<&'static str>,
    /// Concise quality & speed metrics for at-a-glance catalog display.
    pub metrics: Option<ModelMetrics>,
}

impl ModelDescriptor {
    /// Classifies `active_ram_mb` against the `<500 MB` active RAM product target.
    #[must_use]
    pub const fn memory_tier(&self) -> MemoryTier {
        match self.active_ram_mb {
            0 => MemoryTier::Minimal,
            1..=249 => MemoryTier::Light,
            250..=499 => MemoryTier::Target,
            500..=999 => MemoryTier::Heavy,
            _ => MemoryTier::HighRam,
        }
    }

    /// Returns `true` when active memory stays strictly below the `500 MB` target.
    #[must_use]
    pub const fn meets_ram_target(&self) -> bool {
        self.active_ram_mb < 500
    }

    /// Returns `true` when typical hotkey-release/completion latency stays below `400 ms`.
    #[must_use]
    pub const fn meets_latency_target(&self) -> bool {
        self.typical_latency_ms < 400
    }

    /// Returns the immutable content-addressed R2 mirror URL when mirroring is permitted and a
    /// SHA-256 digest is pinned.
    #[must_use]
    pub fn mirror_url(&self) -> Option<String> {
        if !self.mirror_enabled || self.download_url.is_none() {
            return None;
        }
        let sha = self.sha256?;
        let prefix = sha.get(..16)?;
        Some(format!(
            "{MODEL_MIRROR_BASE_URL}/v1/models/{}/{prefix}.bin",
            self.id
        ))
    }

    /// Returns ordered candidate download URLs (`[r2_mirror_url?, upstream_url]`) for models that
    /// have both a pinned `https://` upstream URL and a pinned SHA-256 digest.
    #[must_use]
    pub fn download_urls(&self) -> Vec<String> {
        let (Some(upstream), Some(_)) = (self.download_url, self.sha256) else {
            return Vec::new();
        };
        let mut urls = Vec::with_capacity(2);
        if let Some(mirror) = self.mirror_url() {
            urls.push(mirror);
        }
        urls.push(upstream.to_string());
        urls
    }
}

const ZH_EN_LANGS: &[&str] = &["zh", "en"];

const SENSEVOICE_LANGS: &[&str] = &["zh", "en", "ja", "ko", "yue"];

const SPOKENLY_LANGS: &[&str] = &["en", "zh", "de", "es", "fr", "ru", "ja"];

const PARAKEET_EU_LANGS: &[&str] = &[
    "en", "de", "es", "fr", "it", "pt", "nl", "pl", "sv", "da", "fi", "no", "cs", "ro", "hu", "el",
    "bg", "hr", "sk", "sl", "lt", "lv", "et", "ru", "uk",
];

const MULTILINGUAL_CORE_LANGS: &[&str] = &[
    "en", "zh", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "ar", "hi",
];

/// 23 languages supported by `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`).
const SMART_TURN_V3_LANGS: &[&str] = &[
    "ar", "bn", "zh", "da", "nl", "de", "en", "fi", "fr", "hi", "id", "it", "ja", "ko", "mr", "no",
    "pl", "pt", "ru", "es", "tr", "uk", "vi",
];

const BUILTIN_MODELS: &[ModelDescriptor] = &[
    // --- Stage-0 Audio Frontend (Clear Voice, Neural VAD, Semantic Smart Turn) ---
    ModelDescriptor {
        id: "gtcrn-denoise",
        display_name: "GTCRN Clear Voice (16 kHz Streaming)",
        kind: ModelKind::AudioEnhancement,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::LanguageAgnostic,
        supports_streaming: true,
        // ~48.2K parameters (<1M).
        param_count_millions: 0,
        // Verified `gtcrn_simple.onnx` (535,638 B / 0.54 MB; rounded up so ModelStore treats it as downloadable).
        download_size_mb: 1,
        // Measured Apple M4 Pro isolated phys_footprint delta (ONNX Runtime CPU).
        active_ram_mb: 7,
        // Measured Apple M4 Pro p50 per 16 ms hop: 0.41 ms (p95 0.49 ms, RTF 0.029).
        typical_latency_ms: 1,
        license: "MIT",
        download_url: Some(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
        ),
        mirror_enabled: true,
        sha256: Some("e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"),
        metrics: Some(ModelMetrics {
            quality_score: 4,
            speed_score: 5,
            quality_label: "-14.5pp WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "deepfilternet3",
        display_name: "DeepFilterNet3 (48 kHz Split ONNX)",
        kind: ModelKind::AudioEnhancement,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::LanguageAgnostic,
        supports_streaming: true,
        param_count_millions: 2,
        // Verified `DeepFilterNet3_onnx.tar.gz` (7,983,136 B / 7.98 MB; 8.59 MB extracted FP32).
        download_size_mb: 8,
        // Measured Apple M4 Pro isolated phys_footprint delta (enc + erb_dec + df_dec FP32).
        active_ram_mb: 21,
        // Measured Apple M4 Pro p50 per 10 ms hop (`S=1`): 0.22 ms (p95 0.29 ms, RTF 0.023).
        typical_latency_ms: 1,
        license: "MIT/Apache-2.0",
        download_url: Some(
            "https://github.com/Rikorose/DeepFilterNet/raw/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models/DeepFilterNet3_onnx.tar.gz",
        ),
        mirror_enabled: true,
        sha256: Some("c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "-44dB floor",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "silero-vad-v6",
        display_name: "Silero VAD v6.3 (16 kHz Neural)",
        kind: ModelKind::VoiceActivity,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::LanguageAgnostic,
        supports_streaming: true,
        // ~260K parameters (<1M).
        param_count_millions: 0,
        // Verified `snakers4/silero-vad` tag `v6.3` `silero_vad.onnx` (2,204,103 B / 2.20 MB).
        download_size_mb: 2,
        // Measured Apple M4 Pro isolated phys_footprint delta.
        active_ram_mb: 12,
        // Measured Apple M4 Pro p50 per 32 ms chunk: 0.062 ms (p95 0.070 ms, RTF 0.002).
        typical_latency_ms: 1,
        license: "MIT",
        download_url: Some(
            "https://github.com/snakers4/silero-vad/raw/v6.3/src/silero_vad/data/silero_vad.onnx",
        ),
        mirror_enabled: true,
        sha256: Some("f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "0.92 F1",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "smart-turn-v3",
        display_name: "Smart Turn v3.2 (INT8 CPU)",
        kind: ModelKind::TurnDetection,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::Multilingual {
            languages: SMART_TURN_V3_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 8,
        // Verified `smart-turn-v3.2-cpu.onnx` (8,679,182 B / 8.68 MB INT8 ONNX).
        download_size_mb: 9,
        // Measured Apple M4 Pro isolated phys_footprint delta (shared ORT arena covers GTCRN+Silero too: 45 MB combined).
        active_ram_mb: 45,
        // Measured Apple M4 Pro p50 total: ~17 ms (10.9-12.5 ms ORT @ 4 threads + 4.4 ms mel FE; 36 ms ORT @ 1t).
        typical_latency_ms: 17,
        license: "BSD-2-Clause",
        download_url: Some(
            "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
        ),
        mirror_enabled: true,
        sha256: Some("2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"),
        metrics: Some(ModelMetrics {
            quality_score: 4,
            speed_score: 4,
            quality_label: "0.80 F1",
            source: MetricSource::Measured,
        }),
    },
    // --- Streaming & Local ASR (<500 MB Active RAM Tier) ---
    ModelDescriptor {
        id: "apple-speech-analyzer",
        display_name: "Apple SpeechAnalyzer (macOS 26+)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::AppleSpeech,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 0,
        download_size_mb: 0,
        // Out-of-process macOS 26 speech service (~21 MB in-app RSS measured).
        // Measured Apple M4 Pro (120 real public clips: LibriSpeech Other, AMI IHM, Earnings22).
        active_ram_mb: 23,
        typical_latency_ms: 102,
        license: "Apple OS",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 3,
            speed_score: 4,
            quality_label: "20.3% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "parakeet-redux-coreml",
        display_name: "Parakeet-Redux 0.6B (CoreML / ANE)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::FluidAudio,
        language_capability: LanguageCapability::Multilingual {
            languages: PARAKEET_EU_LANGS,
        },
        supports_streaming: true,
        param_count_millions: 600,
        // Verified gzipped CoreML bundle on R2 (177,315,948 B / ~177 MB; 214 MB extracted).
        download_size_mb: 177,
        // Measured Apple M4 Pro phys_footprint with `.cpuAndGPU` on 120 public clips (Peak RSS: 386 MB).
        active_ram_mb: 287,
        typical_latency_ms: 71,
        license: "CC-BY-4.0",
        download_url: Some(
            "https://assets.localmoco.app/v1/models/parakeet-redux-coreml/455fc7cecc775936.tar.gz",
        ),
        mirror_enabled: false,
        sha256: Some("455fc7cecc775936774004a7d82e150cc262569d34616f02e5baba2b0e42c4af"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "8.1% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "moonshine-streaming-tiny-en",
        display_name: "Moonshine Streaming Tiny",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 34,
        // Verified gzipped moonshine-voice quantized streaming bundle on R2 (38,867,649 B / ~39 MB).
        download_size_mb: 39,
        // Measured Apple M4 Pro phys_footprint on 120 public clips (Peak RSS: 361 MB).
        active_ram_mb: 292,
        typical_latency_ms: 24,
        license: "MIT",
        download_url: Some(
            "https://assets.localmoco.app/v1/models/moonshine-streaming-tiny-en/53909f6ecca53182.tar.gz",
        ),
        mirror_enabled: false,
        sha256: Some("53909f6ecca53182d115366bfa5475be5f1efa403b11e093c59ecada320394a9"),
        metrics: Some(ModelMetrics {
            quality_score: 3,
            speed_score: 5,
            quality_label: "20.9% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "moonshine-streaming-small-en",
        display_name: "Moonshine Streaming Small (Merged INT8)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 123,
        // Verified gzipped INT8 ONNX bundle on R2 (125,660,423 B / ~126 MB).
        download_size_mb: 126,
        // Measured Apple M4 Pro phys_footprint on 120 public clips up to 15s (Peak RSS: 698 MB).
        active_ram_mb: 462,
        typical_latency_ms: 49,
        license: "MIT",
        download_url: Some(
            "https://assets.localmoco.app/v1/models/moonshine-streaming-small-en/1f4f7a6e30709a94.tar.gz",
        ),
        mirror_enabled: false,
        sha256: Some("1f4f7a6e30709a94c4117b2e388101655b42c0d307b003272ab92e7dab092e1f"),
        metrics: Some(ModelMetrics {
            quality_score: 4,
            speed_score: 5,
            quality_label: "13.7% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "moonshine-v2-en-onnx",
        display_name: "Moonshine v2 Medium (ONNX)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 245,
        // Verified moonshine-voice quantized medium streaming bundle (256.8 MiB / 269.3 MB).
        download_size_mb: 269,
        // Measured Apple M4 Pro phys_footprint on 120 public clips (Peak RSS: 983 MB).
        active_ram_mb: 588,
        typical_latency_ms: 76,
        license: "MIT",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 4,
            speed_score: 4,
            quality_label: "12.7% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "sherpa-zipformer-bilingual-zh-en",
        display_name: "Zipformer Streaming Bilingual (EN + 中文)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::CodeSwitching {
            languages: ZH_EN_LANGS,
        },
        supports_streaming: true,
        param_count_millions: 65,
        // Verified upstream INT8 ONNX bundle (189.3 MiB / 198.5 MB).
        download_size_mb: 199,
        // Measured Apple M4 Pro phys_footprint on 160 public clips (Peak RSS: 479 MB).
        active_ram_mb: 263,
        typical_latency_ms: 23,
        license: "Apache-2.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 1,
            speed_score: 5,
            quality_label: "56.4% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "parakeet-realtime-eou-120m",
        display_name: "Parakeet Realtime EOU 120M",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::FluidAudio,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 120,
        // Verified FluidAudio CoreML bundle on disk (220 MB; INT8 ONNX is 137 MB).
        download_size_mb: 220,
        // Measured Apple M4 Pro phys_footprint on 120 public clips (Peak RSS: 441 MB).
        active_ram_mb: 255,
        typical_latency_ms: 7,
        license: "NVIDIA Open Model",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 3,
            speed_score: 5,
            quality_label: "19.5% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "voxnexus-asr-en-24m",
        display_name: "VoxNexus-ASR 24M (Streaming)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: true,
        param_count_millions: 24,
        download_size_mb: 27,
        active_ram_mb: 100,
        typical_latency_ms: 75,
        license: "VoxNexus Community 1.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 3,
            speed_score: 5,
            quality_label: "9.0% WER",
            source: MetricSource::Reference,
        }),
    },
    ModelDescriptor {
        id: "whisper-tiny-multilingual",
        display_name: "Whisper Tiny (99-Lang Offline)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::Multilingual {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 39,
        download_size_mb: 45,
        active_ram_mb: 150,
        typical_latency_ms: 180,
        license: "MIT",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 2,
            speed_score: 3,
            quality_label: "7.5% WER",
            source: MetricSource::Reference,
        }),
    },
    // --- High-RAM / Optional ASR ---
    ModelDescriptor {
        id: "sensevoice-small",
        display_name: "SenseVoice Small (EN + 中文 + CJK)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::CodeSwitching {
            languages: SENSEVOICE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 234,
        // Verified gzipped sherpa-onnx INT8 bundle on R2 (160,306,824 B / ~160 MB; 240 MB extracted).
        download_size_mb: 160,
        // Measured Apple M4 Pro onnxruntime phys_footprint on <=6s dictation (628 MB peak across 15s clips).
        active_ram_mb: 348,
        typical_latency_ms: 47,
        license: "MIT",
        download_url: Some(
            "https://assets.localmoco.app/v1/models/sensevoice-small/1026ba4f2dda3524.tar.gz",
        ),
        mirror_enabled: false,
        sha256: Some("1026ba4f2dda35248196402c52a579ca2f1ad92c2ee8a70c7a0e69c66723a54d"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "10.2% WER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "qwen3-asr-streaming",
        display_name: "Qwen3-ASR 0.6B Streaming",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::OnnxOrt,
        language_capability: LanguageCapability::CodeSwitching {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: true,
        param_count_millions: 600,
        download_size_mb: 410,
        active_ram_mb: 1900,
        typical_latency_ms: 140,
        license: "Apache-2.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: None,
    },
    ModelDescriptor {
        id: "moondream-photon-sidecar",
        display_name: "Moondream Photon (Local Sidecar)",
        kind: ModelKind::Asr,
        runtime: ModelRuntime::LocalSidecar,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: false,
        param_count_millions: 0,
        download_size_mb: 0,
        active_ram_mb: 0,
        typical_latency_ms: 160,
        license: "Apache-2.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: None,
    },
    // --- Local Cleanup LLMs (Specialized Dictation Cleaners + General Sub-1B) ---
    ModelDescriptor {
        id: "flowscribe-350m-q4",
        display_name: "FlowScribe 350M (Granite-4.0-H Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: false,
        param_count_millions: 350,
        // Verified Abdullahu5mani/FlowScribe-350M-GGUF Q4_K_M (212.3 MiB / 222.7 MB).
        download_size_mb: 223,
        // Measured Apple M4 Pro Metal phys_footprint with n_ctx=512 + Q8_0 KV + mmap (Peak RSS: 415 MB).
        active_ram_mb: 226,
        typical_latency_ms: 97,
        license: "Apache-2.0",
        download_url: Some(
            "https://huggingface.co/Abdullahu5mani/FlowScribe-350M-GGUF/resolve/d14ea8b0b9a26705b83357052b39e1218b9ddd59/flowscribe-350m-Q4_K_M.gguf",
        ),
        mirror_enabled: true,
        sha256: Some("ba8248deeeb2b0947e8099020e6e2912aab8ecc04405166b81da103030c05447"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 4,
            quality_label: "88% EN ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "spokenly-cleanup-1",
        display_name: "Spokenly Cleanup 1 (Qwen3 0.6B Q8)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::CodeSwitching {
            languages: SPOKENLY_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 600,
        // Verified spokenly/cleanup-1-gguf Q8_0 (609.8 MiB / 639.4 MB).
        download_size_mb: 639,
        // Measured Apple M4 Pro Metal phys_footprint with n_ctx=512 + Q8_0 KV + mmap (Peak RSS: 832 MB).
        active_ram_mb: 256,
        typical_latency_ms: 69,
        license: "Apache-2.0",
        download_url: Some(
            "https://huggingface.co/spokenly/cleanup-1-gguf/resolve/79936c95e5c0ea9162ae7a435e64cb3127020e36/cleanup-1-q8_0.gguf",
        ),
        mirror_enabled: true,
        sha256: Some("66509e0fe1578d2ac4b0773c79a6c83e8d6f218618dfe11e4532beacd999b6e8"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "75% ZH ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "openvoice-cleanup-0.6b",
        display_name: "OpenVoice Cleanup (Qwen3 0.6B Q8)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        // Upstream model card and local eval confirm English-only (translates Chinese to English).
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: false,
        param_count_millions: 600,
        // Verified upstream GGUF (`qwen3-0.6b-cleanup-q8_0.gguf`: 609.8 MiB / 639.5 MB).
        download_size_mb: 639,
        // Measured Apple M4 Pro Metal phys_footprint (Peak RSS: 924 MB incl. mmap).
        active_ram_mb: 358,
        typical_latency_ms: 81,
        license: "Apache-2.0",
        download_url: Some(
            "https://huggingface.co/ghostwriter-app/openvoice-cleanup/resolve/a9b68aee8f530015c4b4d46a5192f74b5b0253c1/qwen3-0.6b-cleanup-q8_0.gguf",
        ),
        mirror_enabled: true,
        sha256: Some("504ce613a032aa46bfb8bcad9db216c985212cebab942a8010b303d41d0d559a"),
        metrics: Some(ModelMetrics {
            quality_score: 4,
            speed_score: 4,
            quality_label: "81% EN ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "s1-mini-q4",
        display_name: "S1-mini by Superwhisper (0.6B Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::EnglishOnly,
        supports_streaming: false,
        param_count_millions: 600,
        // Verified upstream GGUF (`s1-mini-q4_k_m.gguf`: 461.8 MiB / 484.2 MB).
        download_size_mb: 484,
        // Measured Apple M4 Pro Metal phys_footprint with n_ctx=512 + Q8_0 KV + mmap (Peak RSS: 683 MB).
        active_ram_mb: 255,
        typical_latency_ms: 68,
        license: "Apache-2.0 (S1-mini)",
        download_url: Some(
            "https://huggingface.co/superwhisper/s1-mini-GGUF/resolve/34add00a48a2e5d24e5a4ee5405a99620a3a240c/s1-mini-q4_k_m.gguf",
        ),
        mirror_enabled: true,
        sha256: Some("3b41ebe2502cbd03e811d5d16b022f5ab551eda58d62597d152f89535003c634"),
        metrics: Some(ModelMetrics {
            quality_score: 5,
            speed_score: 5,
            quality_label: "75% EN ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "qwen3-0.6b-q4",
        display_name: "Qwen 3 0.6B (Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::CodeSwitching {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 600,
        // Verified `unsloth/Qwen3-0.6B-GGUF` Q4_K_M (378.3 MiB / 396.7 MB).
        download_size_mb: 397,
        // Measured Apple M4 Pro Metal phys_footprint (Peak RSS: 693 MB incl. mmap).
        active_ram_mb: 355,
        typical_latency_ms: 63,
        license: "Apache-2.0",
        download_url: Some(
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf",
        ),
        mirror_enabled: true,
        sha256: Some("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"),
        metrics: Some(ModelMetrics {
            quality_score: 2,
            speed_score: 5,
            quality_label: "45% ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "lfm2-700m-q4",
        display_name: "Liquid LFM2 700M (Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::Multilingual {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 700,
        // Verified `LiquidAI/LFM2-700M-GGUF` Q4_K_M (446.9 MiB / 468.6 MB).
        download_size_mb: 469,
        // Measured Apple M4 Pro Metal phys_footprint (Peak RSS: 614 MB incl. mmap).
        active_ram_mb: 204,
        typical_latency_ms: 100,
        license: "LFM Open License",
        download_url: Some(
            "https://huggingface.co/LiquidAI/LFM2-700M-GGUF/resolve/fd39e80d7a5ac61494ffff577e61bbbfddbd0d02/LFM2-700M-Q4_K_M.gguf",
        ),
        mirror_enabled: false,
        sha256: Some("684e8406dc13321452b3f6aeca432776e2a6a7e1ad6c23f7887b8fe3efbe2efa"),
        metrics: Some(ModelMetrics {
            quality_score: 1,
            speed_score: 4,
            quality_label: "5% ZER",
            source: MetricSource::Measured,
        }),
    },
    ModelDescriptor {
        id: "qwen35-0.8b-q4",
        display_name: "Qwen 3.5 0.8B (Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::CodeSwitching {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 800,
        download_size_mb: 580,
        active_ram_mb: 640,
        typical_latency_ms: 185,
        license: "Apache-2.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: None,
    },
    ModelDescriptor {
        id: "gemma4-e2b-q4",
        display_name: "Gemma 4 E2B (Q4)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::LlamaCpp,
        language_capability: LanguageCapability::Multilingual {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 2000,
        download_size_mb: 1300,
        active_ram_mb: 1450,
        typical_latency_ms: 210,
        license: "Gemma Terms",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: None,
    },
    ModelDescriptor {
        id: "apple-foundation-3b",
        display_name: "Apple Foundation Models (macOS 26+)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::AppleFoundation,
        language_capability: LanguageCapability::Multilingual {
            languages: MULTILINGUAL_CORE_LANGS,
        },
        supports_streaming: false,
        param_count_millions: 0,
        download_size_mb: 0,
        active_ram_mb: 0,
        typical_latency_ms: 220,
        license: "Apple OS",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: None,
    },
    ModelDescriptor {
        id: "rules-only",
        display_name: "Rules Only (No LLM)",
        kind: ModelKind::CleanupLlm,
        runtime: ModelRuntime::DeterministicRules,
        language_capability: LanguageCapability::LanguageAgnostic,
        supports_streaming: false,
        param_count_millions: 0,
        download_size_mb: 0,
        active_ram_mb: 0,
        typical_latency_ms: 1,
        license: "Apache-2.0",
        download_url: None,
        mirror_enabled: false,
        sha256: None,
        metrics: Some(ModelMetrics {
            quality_score: 2,
            speed_score: 5,
            quality_label: "65% ZER",
            source: MetricSource::Baseline,
        }),
    },
];

/// Returns the built-in model catalog.
#[must_use]
pub const fn builtin_models() -> &'static [ModelDescriptor] {
    BUILTIN_MODELS
}

/// Looks up a built-in model descriptor by its stable identifier.
#[must_use]
pub fn find_model(id: &str) -> Option<&'static ModelDescriptor> {
    BUILTIN_MODELS.iter().find(|model| model.id == id)
}

/// Iterates over built-in models filtered by [`ModelKind`].
pub fn models_by_kind(kind: ModelKind) -> impl Iterator<Item = &'static ModelDescriptor> {
    BUILTIN_MODELS
        .iter()
        .filter(move |model| model.kind == kind)
}

/// Evaluates whether a model's [`LanguageCapability`] satisfies a user's [`LanguagePreference`].
#[must_use]
pub fn check_language_compatibility(
    model: &ModelDescriptor,
    preference: &LanguagePreference,
) -> CompatibilityStatus {
    match preference {
        LanguagePreference::Single(lang) => {
            if model.language_capability.supports_language(lang) {
                CompatibilityStatus::Compatible
            } else {
                CompatibilityStatus::Incompatible {
                    reason: format!(
                        "{} does not support language `{}`",
                        model.display_name,
                        normalize_lang(lang)
                    ),
                }
            }
        }
        LanguagePreference::AutoDetect => match model.language_capability {
            LanguageCapability::EnglishOnly => CompatibilityStatus::Incompatible {
                reason: format!(
                    "{} is English-only and cannot auto-detect other languages",
                    model.display_name
                ),
            },
            LanguageCapability::Multilingual { .. }
            | LanguageCapability::CodeSwitching { .. }
            | LanguageCapability::LanguageAgnostic => CompatibilityStatus::Compatible,
        },
        LanguagePreference::CodeSwitch { primary, secondary } => {
            let all_langs = std::iter::once(primary.as_str())
                .chain(secondary.iter().map(String::as_str))
                .collect::<Vec<_>>();

            for lang in &all_langs {
                if !model.language_capability.supports_language(lang) {
                    return CompatibilityStatus::Incompatible {
                        reason: format!(
                            "{} does not support `{}` required for code-switching",
                            model.display_name,
                            normalize_lang(lang)
                        ),
                    };
                }
            }

            match model.language_capability {
                LanguageCapability::CodeSwitching { .. } | LanguageCapability::LanguageAgnostic => {
                    CompatibilityStatus::Compatible
                }
                LanguageCapability::Multilingual { .. } => CompatibilityStatus::Limited {
                    reason: format!(
                        "{} supports multiple languages individually, but is not tuned for mid-sentence code-switching",
                        model.display_name
                    ),
                },
                LanguageCapability::EnglishOnly => CompatibilityStatus::Incompatible {
                    reason: format!(
                        "{} is English-only and does not support code-switching",
                        model.display_name
                    ),
                },
            }
        }
    }
}

fn normalize_lang(raw: &str) -> String {
    raw.trim()
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Incremental FIPS 180-4 SHA-256 hasher with zero external dependencies and fixed memory usage.
#[derive(Debug, Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Feeds the next chunk of bytes into the running digest.
    pub fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);

        if self.buffer_len > 0 {
            let needed = 64 - self.buffer_len;
            let take = input.len().min(needed);
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&input[..take]);
            self.buffer_len += take;
            input = &input[take..];

            if self.buffer_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }

        let (chunks, remainder) = input.as_chunks::<64>();
        for chunk in chunks {
            Self::compress(&mut self.state, chunk);
        }

        if !remainder.is_empty() {
            self.buffer[..remainder.len()].copy_from_slice(remainder);
            self.buffer_len = remainder.len();
        }
    }

    /// Consumes the hasher and returns the lowercase hexadecimal SHA-256 digest.
    #[must_use]
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..].fill(0);
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buffer_len = 0;
        }

        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buffer;
        Self::compress(&mut self.state, &final_block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    #[allow(clippy::many_single_char_names)]
    fn compress(state: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut schedule = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            schedule[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = schedule[i - 15].rotate_right(7)
                ^ schedule[i - 15].rotate_right(18)
                ^ (schedule[i - 15] >> 3);
            let s1 = schedule[i - 2].rotate_right(17)
                ^ schedule[i - 2].rotate_right(19)
                ^ (schedule[i - 2] >> 10);
            schedule[i] = schedule[i - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(schedule[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// Computes a lowercase hexadecimal SHA-256 digest (FIPS 180-4) with zero external dependencies.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Verifies downloaded model bytes against an expected hex SHA-256 checksum.
pub fn verify_sha256(data: &[u8], expected_hex: &str) -> Result<(), CoreError> {
    let actual = sha256_hex(data);
    let expected = expected_hex.trim().to_ascii_lowercase();
    if actual == expected {
        Ok(())
    } else {
        Err(CoreError::ChecksumMismatch { expected, actual })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moonshine_english_only_rejects_multilingual_and_codeswitch() {
        let moonshine = find_model("moonshine-v2-en-onnx").expect("moonshine exists");

        assert_eq!(
            check_language_compatibility(moonshine, &LanguagePreference::Single("en-US".into())),
            CompatibilityStatus::Compatible
        );
        assert!(matches!(
            check_language_compatibility(moonshine, &LanguagePreference::AutoDetect),
            CompatibilityStatus::Incompatible { .. }
        ));
        assert!(matches!(
            check_language_compatibility(
                moonshine,
                &LanguagePreference::CodeSwitch {
                    primary: "zh".into(),
                    secondary: vec!["en".into()],
                }
            ),
            CompatibilityStatus::Incompatible { .. }
        ));
    }

    #[test]
    fn qwen3_asr_supports_bilingual_codeswitching_while_parakeet_is_limited() {
        let qwen = find_model("qwen3-asr-streaming").expect("qwen3-asr exists");
        let parakeet = find_model("parakeet-redux-coreml").expect("parakeet exists");

        let zh_en = LanguagePreference::CodeSwitch {
            primary: "zh".into(),
            secondary: vec!["en".into()],
        };
        assert_eq!(
            check_language_compatibility(qwen, &zh_en),
            CompatibilityStatus::Compatible
        );
        assert!(matches!(
            check_language_compatibility(parakeet, &zh_en),
            CompatibilityStatus::Incompatible { .. }
        ));

        let de_en = LanguagePreference::CodeSwitch {
            primary: "de".into(),
            secondary: vec!["en".into()],
        };
        assert!(matches!(
            check_language_compatibility(parakeet, &de_en),
            CompatibilityStatus::Limited { .. }
        ));
    }

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(
            verify_sha256(
                b"abc",
                "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
            )
            .is_ok()
        );
        assert!(matches!(
            verify_sha256(b"abc", "0000"),
            Err(CoreError::ChecksumMismatch { .. })
        ));

        // Verify incremental multi-chunk streaming across block boundaries (>64 bytes).
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let mut hasher = Sha256Hasher::new();
        for piece in msg.chunks(7) {
            hasher.update(piece);
        }
        assert_eq!(
            hasher.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn sub_500mb_ram_catalog_covers_streaming_en_and_zh_en_codeswitch() {
        let zipformer = find_model("sherpa-zipformer-bilingual-zh-en").expect("zipformer exists");
        assert!(zipformer.active_ram_mb < 500);
        assert!(zipformer.supports_streaming);
        assert_eq!(zipformer.license, "Apache-2.0");
        assert_eq!(
            check_language_compatibility(
                zipformer,
                &LanguagePreference::CodeSwitch {
                    primary: "zh".into(),
                    secondary: vec!["en".into()],
                }
            ),
            CompatibilityStatus::Compatible
        );

        let moonshine_tiny =
            find_model("moonshine-streaming-tiny-en").expect("moonshine tiny exists");
        assert!(moonshine_tiny.active_ram_mb < 350);
        assert_eq!(moonshine_tiny.param_count_millions, 34);
        assert_eq!(moonshine_tiny.license, "MIT");

        let moonshine_small =
            find_model("moonshine-streaming-small-en").expect("moonshine small exists");
        let moonshine_medium = find_model("moonshine-v2-en-onnx").expect("moonshine medium exists");
        assert_eq!(moonshine_small.param_count_millions, 123);
        assert_eq!(moonshine_medium.param_count_millions, 245);

        let apple = find_model("apple-speech-analyzer").expect("apple speech analyzer exists");
        assert_eq!(apple.download_size_mb, 0);
        assert_eq!(apple.language_capability, LanguageCapability::EnglishOnly);

        let openvoice = find_model("openvoice-cleanup-0.6b").expect("openvoice exists");
        let s1_mini = find_model("s1-mini-q4").expect("s1-mini exists");
        assert!(openvoice.active_ram_mb < 500);
        assert!(s1_mini.active_ram_mb < 500);
        assert_eq!(openvoice.license, "Apache-2.0");
        assert_eq!(s1_mini.language_capability, LanguageCapability::EnglishOnly);

        let qwen06 = find_model("qwen3-0.6b-q4").expect("qwen3-0.6b exists");
        let lfm700 = find_model("lfm2-700m-q4").expect("lfm2-700m exists");
        assert!(qwen06.active_ram_mb < 500);
        assert!(lfm700.active_ram_mb < 500);
    }

    #[test]
    fn catalog_metrics_stay_within_bounds_and_classify_memory_tiers() {
        for model in builtin_models() {
            if let Some(metrics) = model.metrics {
                assert!((1..=5).contains(&metrics.quality_score));
                assert!((1..=5).contains(&metrics.speed_score));
                assert_ne!(metrics.quality_label, "");
            }
            assert_eq!(model.meets_ram_target(), model.active_ram_mb < 500);
            assert_eq!(model.meets_latency_target(), model.typical_latency_ms < 400);
        }

        let s1 = find_model("s1-mini-q4").expect("s1-mini exists");
        assert_eq!(s1.memory_tier(), MemoryTier::Target);
        assert_eq!(s1.language_capability, LanguageCapability::EnglishOnly);

        let openvoice = find_model("openvoice-cleanup-0.6b").expect("openvoice exists");
        assert_eq!(openvoice.download_size_mb, 639);
        assert_eq!(
            openvoice.language_capability,
            LanguageCapability::EnglishOnly
        );

        let lfm = find_model("lfm2-700m-q4").expect("lfm2 exists");
        assert_eq!(lfm.memory_tier(), MemoryTier::Light);

        let qwen_asr = find_model("qwen3-asr-streaming").expect("qwen3-asr exists");
        assert_eq!(qwen_asr.memory_tier(), MemoryTier::HighRam);
        assert!(!qwen_asr.meets_ram_target());
    }

    #[test]
    fn stage0_audio_frontend_models_are_pinned_permissive_and_within_budget() {
        let gtcrn = find_model("gtcrn-denoise").expect("gtcrn exists");
        let df3 = find_model("deepfilternet3").expect("deepfilternet3 exists");
        let silero = find_model("silero-vad-v6").expect("silero exists");
        let smart_turn = find_model("smart-turn-v3").expect("smart-turn exists");

        assert_eq!(gtcrn.kind, ModelKind::AudioEnhancement);
        assert_eq!(df3.kind, ModelKind::AudioEnhancement);
        assert_eq!(silero.kind, ModelKind::VoiceActivity);
        assert_eq!(smart_turn.kind, ModelKind::TurnDetection);

        for model in [gtcrn, df3, silero, smart_turn] {
            assert!(model.kind.is_audio_frontend());
            assert!(model.download_size_mb > 0);
            assert!(model.sha256.is_some());
            assert!(model.meets_ram_target());
            assert!(model.meets_latency_target());
            assert!(matches!(
                model.license,
                "MIT" | "MIT/Apache-2.0" | "Apache-2.0" | "BSD-2-Clause"
            ));
            let metrics = model.metrics.expect("measured metrics present");
            assert_eq!(metrics.source, MetricSource::Measured);
        }

        // Default Stage-0 stack (GTCRN + Silero VAD v6 + Smart Turn v3) stays compact (<= 18 MB).
        let stack_mb =
            gtcrn.download_size_mb + silero.download_size_mb + smart_turn.download_size_mb;
        assert!(stack_mb <= 18, "Stage-0 stack too large: {stack_mb} MB");

        // Smart Turn v3 supports EN and ZH individually and flags EN+ZH code-switching as Limited.
        assert_eq!(
            check_language_compatibility(smart_turn, &LanguagePreference::Single("en".into())),
            CompatibilityStatus::Compatible
        );
        assert_eq!(
            check_language_compatibility(smart_turn, &LanguagePreference::Single("zh".into())),
            CompatibilityStatus::Compatible
        );
        assert!(matches!(
            check_language_compatibility(
                smart_turn,
                &LanguagePreference::CodeSwitch {
                    primary: "zh".into(),
                    secondary: vec!["en".into()],
                }
            ),
            CompatibilityStatus::Limited { .. }
        ));
    }

    #[test]
    fn downloadable_models_enforce_https_sha256_pins_and_mirror_order() {
        let mut pinned_count = 0usize;
        for model in builtin_models() {
            if let Some(url) = model.download_url {
                pinned_count += 1;
                assert!(
                    url.starts_with("https://"),
                    "model `{}` download_url must use https://",
                    model.id
                );
                assert!(
                    !url.contains("/resolve/main/"),
                    "model `{}` download_url must pin an immutable revision instead of /resolve/main/: {url}",
                    model.id
                );
                assert!(
                    model.download_size_mb > 0,
                    "model `{}` must declare non-zero download_size_mb",
                    model.id
                );
                let sha = model.sha256.unwrap_or_else(|| {
                    panic!(
                        "model `{}` has download_url without pinned sha256",
                        model.id
                    )
                });
                assert_eq!(
                    sha.len(),
                    64,
                    "model `{}` sha256 must be 64 hex chars",
                    model.id
                );
                assert!(
                    sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                    "model `{}` sha256 must be lowercase hex",
                    model.id
                );
            } else {
                assert!(
                    !model.mirror_enabled,
                    "model `{}` cannot enable mirror without download_url",
                    model.id
                );
                assert_eq!(model.download_urls(), Vec::<String>::new());
            }
        }
        assert!(pinned_count >= 14);

        for stt_id in [
            "parakeet-redux-coreml",
            "sensevoice-small",
            "moonshine-streaming-small-en",
            "moonshine-streaming-tiny-en",
        ] {
            let stt = find_model(stt_id).unwrap_or_else(|| panic!("{stt_id} exists"));
            let stt_urls = stt.download_urls();
            assert_eq!(stt_urls.len(), 1);
            assert!(
                stt_urls[0].starts_with("https://assets.localmoco.app/v1/models/")
                    && stt_urls[0].ends_with(".tar.gz"),
                "STT bundle `{stt_id}` should point to verified R2 .tar.gz"
            );
        }

        let flowscribe = find_model("flowscribe-350m-q4").expect("flowscribe exists");
        let urls = flowscribe.download_urls();
        assert_eq!(urls.len(), 2);
        assert_eq!(
            urls[0],
            "https://assets.localmoco.app/v1/models/flowscribe-350m-q4/ba8248deeeb2b094.bin"
        );
        assert!(urls[1].starts_with("https://huggingface.co/Abdullahu5mani/FlowScribe-350M-GGUF/"));

        let lfm2 = find_model("lfm2-700m-q4").expect("lfm2 exists");
        assert!(!lfm2.mirror_enabled);
        assert_eq!(lfm2.download_urls().len(), 1);
        assert!(lfm2.download_urls()[0].starts_with("https://huggingface.co/LiquidAI/"));

        let rules = find_model("rules-only").expect("rules exists");
        assert_eq!(rules.download_urls(), Vec::<String>::new());
    }
}
