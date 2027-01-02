//! Pure-Rust Stage-0 ONNX adapters (`Silero VAD v6`, `Smart Turn v3.2`) and Whisper
//! 80-bin log-mel feature extraction.
//!
//! All DSP, state management, and tensor marshaling live here in 100% safe, platform-agnostic
//! Rust behind the [`OnnxSession`] trait so unit tests run identically on Linux, macOS, and
//! Windows without requiring an installed ONNX Runtime library.

use std::f32::consts::PI;
use std::fmt;

use crate::audio::{
    AudioFrame, MAX_TURN_WINDOW_SAMPLES, TurnDecision, TurnDetector, TurnEvaluationInput,
    VadEngine, VadState,
};
use crate::error::CoreError;

/// Sample rate required by Silero VAD v6 and Smart Turn v3.2 (16 kHz mono).
pub const STAGE0_SAMPLE_RATE_HZ: u32 = 16_000;

/// Silero VAD v6 chunk size at 16 kHz (512 samples = 32 ms).
pub const SILERO_CHUNK_SAMPLES: usize = 512;

/// Silero VAD v6 context prefix prepended to each 512-sample window (64 samples = 4 ms).
pub const SILERO_CONTEXT_SAMPLES: usize = 64;

/// Silero VAD v6 recurrent state size (`[2, 1, 128]`).
pub const SILERO_STATE_LEN: usize = 2 * 128;

/// Whisper mel spectrogram parameters used by `pipecat-ai/smart-turn-v3`.
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_MELS: usize = 80;
pub const WHISPER_N_FRAMES: usize = 800; // 8.0 s @ 10 ms hop
const WHISPER_N_FREQ_BINS: usize = WHISPER_N_FFT / 2 + 1; // 201

/// Owned tensor value passed across [`OnnxSession::run`].
#[derive(Debug, Clone, PartialEq)]
pub enum OnnxValue {
    Float32 { shape: Vec<i64>, data: Vec<f32> },
    Int64 { shape: Vec<i64>, data: Vec<i64> },
}

impl OnnxValue {
    #[must_use]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Float32 { data, .. } => Some(data.as_slice()),
            Self::Int64 { .. } => None,
        }
    }
}

/// Platform-agnostic ONNX inference session implemented by the dynamic ORT loader in
/// `localmoco-ffi` (and by deterministic mock sessions in unit tests).
pub trait OnnxSession: Send {
    fn run(
        &mut self,
        inputs: &[(&str, OnnxValue)],
        output_names: &[&str],
    ) -> Result<Vec<OnnxValue>, CoreError>;
}

type SessionFactory<S> = Box<dyn FnMut() -> Result<S, CoreError> + Send>;

/// Pure-Rust `OpenAI` Whisper 80-bin Slaney log-mel extractor (`[1, 80, 800]`) for Smart Turn v3.2.
///
/// Uses a factored `16 × 25` Cooley-Tukey FFT (`400` points) with a precomputed periodic Hann
/// window and Slaney-normalized triangular mel filterbank.
#[derive(Clone)]
pub struct WhisperMelExtractor {
    hann_window: [f32; WHISPER_N_FFT],
    mel_filters: Vec<f32>, // [WHISPER_N_MELS * WHISPER_N_FREQ_BINS]
    twiddle_25_re: [[f32; 25]; 25],
    twiddle_25_im: [[f32; 25]; 25],
    twiddle_16_re: [[f32; 16]; 16],
    twiddle_16_im: [[f32; 16]; 16],
    twiddle_combine_re: [[f32; 25]; 16],
    twiddle_combine_im: [[f32; 25]; 16],
}

impl fmt::Debug for WhisperMelExtractor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WhisperMelExtractor")
            .field("n_fft", &WHISPER_N_FFT)
            .field("hop_length", &WHISPER_HOP_LENGTH)
            .field("n_mels", &WHISPER_N_MELS)
            .field("n_frames", &WHISPER_N_FRAMES)
            .finish()
    }
}

impl Default for WhisperMelExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperMelExtractor {
    #[must_use]
    pub fn new() -> Self {
        let mut hann_window = [0.0_f32; WHISPER_N_FFT];
        #[allow(clippy::cast_precision_loss)]
        for (i, w) in hann_window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / (WHISPER_N_FFT as f32)).cos());
        }

        let mel_filters =
            build_slaney_mel_filterbank(16_000.0, WHISPER_N_FFT, WHISPER_N_MELS, 0.0, 8_000.0);

        let mut twiddle_25_re = [[0.0_f32; 25]; 25];
        let mut twiddle_25_im = [[0.0_f32; 25]; 25];
        #[allow(clippy::cast_precision_loss)]
        for k in 0..25 {
            for n in 0..25 {
                let angle = -2.0 * PI * ((k * n) as f32) / 25.0;
                twiddle_25_re[k][n] = angle.cos();
                twiddle_25_im[k][n] = angle.sin();
            }
        }

        let mut twiddle_16_re = [[0.0_f32; 16]; 16];
        let mut twiddle_16_im = [[0.0_f32; 16]; 16];
        #[allow(clippy::cast_precision_loss)]
        for k in 0..16 {
            for n in 0..16 {
                let angle = -2.0 * PI * ((k * n) as f32) / 16.0;
                twiddle_16_re[k][n] = angle.cos();
                twiddle_16_im[k][n] = angle.sin();
            }
        }

        let mut twiddle_combine_re = [[0.0_f32; 25]; 16];
        let mut twiddle_combine_im = [[0.0_f32; 25]; 16];
        #[allow(clippy::cast_precision_loss)]
        for r in 0..16 {
            for k1 in 0..25 {
                let angle = -2.0 * PI * ((r * k1) as f32) / 400.0;
                twiddle_combine_re[r][k1] = angle.cos();
                twiddle_combine_im[r][k1] = angle.sin();
            }
        }

        Self {
            hann_window,
            mel_filters,
            twiddle_25_re,
            twiddle_25_im,
            twiddle_16_re,
            twiddle_16_im,
            twiddle_combine_re,
            twiddle_combine_im,
        }
    }

    /// Computes the `[80, 800]` row-major Whisper log-mel tensor for `samples_16k`.
    ///
    /// Takes the trailing 8 seconds (`128_000` samples) and left-pads with zeros when shorter,
    /// matching Smart Turn v3.2's training preprocessing.
    #[must_use]
    pub fn extract(&self, samples_16k: &[f32]) -> Vec<f32> {
        // Left-pad or take trailing 8 seconds (`128_000` samples).
        let mut audio = vec![0.0_f32; MAX_TURN_WINDOW_SAMPLES];
        if samples_16k.len() >= MAX_TURN_WINDOW_SAMPLES {
            let start = samples_16k.len() - MAX_TURN_WINDOW_SAMPLES;
            audio.copy_from_slice(&samples_16k[start..]);
        } else if !samples_16k.is_empty() {
            let offset = MAX_TURN_WINDOW_SAMPLES - samples_16k.len();
            audio[offset..].copy_from_slice(samples_16k);
        }

        // Standardize the padded 8 s waveform (zero mean, unit variance) to match Pipecat's
        // `WhisperFeatureExtractor(do_normalize=True)` preprocessing for Smart Turn v3.2.
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0_f32 / (audio.len() as f32);
        let mean = audio.iter().copied().sum::<f32>() * inv_n;
        let var = audio
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let inv_std = 1.0_f32 / (var + 1e-7_f32).sqrt();
        for x in &mut audio {
            *x = (*x - mean) * inv_std;
        }

        let pad = WHISPER_N_FFT / 2; // 200 samples reflect padding on both ends
        let mut mel_spec = vec![0.0_f32; WHISPER_N_MELS * WHISPER_N_FRAMES];
        let mut frame = [0.0_f32; WHISPER_N_FFT];
        let mut power = [0.0_f32; WHISPER_N_FREQ_BINS];
        let mut max_log = f32::NEG_INFINITY;

        for t in 0..WHISPER_N_FRAMES {
            let center = t * WHISPER_HOP_LENGTH;
            for (i, slot) in frame.iter_mut().enumerate() {
                let sample = reflect_sample(&audio, center, i, pad);
                *slot = sample * self.hann_window[i];
            }

            self.fft400_power_spectrum(&frame, &mut power);

            for m in 0..WHISPER_N_MELS {
                let filter_row =
                    &self.mel_filters[m * WHISPER_N_FREQ_BINS..(m + 1) * WHISPER_N_FREQ_BINS];
                let mut acc = 0.0_f32;
                for (w, p) in filter_row.iter().zip(power.iter()) {
                    acc += w * p;
                }
                let log_val = acc.max(1e-10).log10();
                if log_val > max_log {
                    max_log = log_val;
                }
                mel_spec[m * WHISPER_N_FRAMES + t] = log_val;
            }
        }

        let floor = max_log - 8.0;
        for v in &mut mel_spec {
            *v = (v.max(floor) + 4.0) * 0.25;
        }
        mel_spec
    }

    /// Computes power spectrum `|X[k]|^2` for `k = 0..201` using a `16 × 25` Cooley-Tukey FFT.
    fn fft400_power_spectrum(
        &self,
        input: &[f32; WHISPER_N_FFT],
        power: &mut [f32; WHISPER_N_FREQ_BINS],
    ) {
        // Stage 1: 16 DFTs of length 25 over `x[16*m + r]` for `r in 0..16`, `m in 0..25`.
        let mut stage1_re = [[0.0_f32; 25]; 16];
        let mut stage1_im = [[0.0_f32; 25]; 16];
        for r in 0..16 {
            for k1 in 0..25 {
                let mut re = 0.0_f32;
                let mut im = 0.0_f32;
                for m in 0..25 {
                    let x = input[16 * m + r];
                    re += x * self.twiddle_25_re[k1][m];
                    im += x * self.twiddle_25_im[k1][m];
                }
                // Multiply by combine twiddle W_400^(r * k1).
                let tw_re = self.twiddle_combine_re[r][k1];
                let tw_im = self.twiddle_combine_im[r][k1];
                stage1_re[r][k1] = re * tw_re - im * tw_im;
                stage1_im[r][k1] = re * tw_im + im * tw_re;
            }
        }

        // Stage 2: For each `k = k1 + 25*k2` in `0..201`, sum over `r in 0..16` with W_16^(k2 * r).
        for (k, out) in power.iter_mut().enumerate() {
            let k1 = k % 25;
            let k2 = k / 25;
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for r in 0..16 {
                let a_re = stage1_re[r][k1];
                let a_im = stage1_im[r][k1];
                let tw_re = self.twiddle_16_re[k2][r];
                let tw_im = self.twiddle_16_im[k2][r];
                re += a_re * tw_re - a_im * tw_im;
                im += a_re * tw_im + a_im * tw_re;
            }
            *out = re * re + im * im;
        }
    }
}

fn reflect_sample(audio: &[f32], center: usize, frame_idx: usize, pad: usize) -> f32 {
    let n = audio.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return audio[0];
    }
    let idx = if let Some(pos) = (center + frame_idx).checked_sub(pad) {
        if pos < n {
            pos
        } else {
            // Reflect past right edge.
            let over = pos - (n - 1);
            (n - 1).saturating_sub(over)
        }
    } else {
        // Reflect past left edge.
        let under = pad - (center + frame_idx);
        under.min(n - 1)
    };
    audio[idx]
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4_f32).ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4_f32).ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

fn build_slaney_mel_filterbank(
    sample_rate: f32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(fmin);
    let mel_max = hz_to_mel_slaney(fmax);

    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    #[allow(clippy::cast_precision_loss)]
    for i in 0..(n_mels + 2) {
        let frac = (i as f32) / ((n_mels + 1) as f32);
        mel_pts.push(mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min)));
    }

    let mut fft_freqs = Vec::with_capacity(n_freqs);
    #[allow(clippy::cast_precision_loss)]
    for k in 0..n_freqs {
        fft_freqs.push((k as f32) * sample_rate / (n_fft as f32));
    }

    let mut filters = vec![0.0_f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let weight = if freq >= f_left && freq <= f_center {
                (freq - f_left) / (f_center - f_left).max(1e-6)
            } else if freq > f_center && freq <= f_right {
                (f_right - freq) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            filters[m * n_freqs + k] = weight * enorm;
        }
    }
    filters
}

/// Live neural Voice Activity Detector backed by `silero-vad-v6` (`[1, 576]` + `[2, 1, 128]`).
pub struct SileroVadOnnx<S: OnnxSession> {
    session: Option<S>,
    factory: Option<SessionFactory<S>>,
    threshold: f32,
    hangover_frames: usize,
    remaining_hangover: usize,
    last_in_hangover: bool,
    last_probability: f32,
    chunks_evaluated: u64,
    context: [f32; SILERO_CONTEXT_SAMPLES],
    state: [f32; SILERO_STATE_LEN],
    pending: Vec<f32>,
}

impl<S: OnnxSession> fmt::Debug for SileroVadOnnx<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SileroVadOnnx")
            .field("loaded", &self.session.is_some())
            .field("threshold", &self.threshold)
            .field("last_probability", &self.last_probability)
            .field("remaining_hangover", &self.remaining_hangover)
            .finish_non_exhaustive()
    }
}

impl<S: OnnxSession> SileroVadOnnx<S> {
    /// Creates a `SileroVadOnnx` with an already-loaded session (ideal for tests or eager init).
    #[must_use]
    pub fn new(session: S, sensitivity: f32) -> Self {
        Self {
            session: Some(session),
            factory: None,
            threshold: silero_threshold_from_sensitivity(sensitivity),
            hangover_frames: 6,
            remaining_hangover: 0,
            last_in_hangover: false,
            last_probability: 0.0,
            chunks_evaluated: 0,
            context: [0.0; SILERO_CONTEXT_SAMPLES],
            state: [0.0; SILERO_STATE_LEN],
            pending: Vec::with_capacity(SILERO_CHUNK_SAMPLES * 2),
        }
    }

    /// Creates a lazily-loaded `SileroVadOnnx` that releases its ONNX session on [`Self::unload`]
    /// and reloads it transparently on the next [`Self::warmup`] or [`Self::classify`].
    #[must_use]
    pub fn lazy<F>(factory: F, sensitivity: f32) -> Self
    where
        F: FnMut() -> Result<S, CoreError> + Send + 'static,
    {
        Self {
            session: None,
            factory: Some(Box::new(factory)),
            threshold: silero_threshold_from_sensitivity(sensitivity),
            hangover_frames: 6,
            remaining_hangover: 0,
            last_in_hangover: false,
            last_probability: 0.0,
            chunks_evaluated: 0,
            context: [0.0; SILERO_CONTEXT_SAMPLES],
            state: [0.0; SILERO_STATE_LEN],
            pending: Vec::with_capacity(SILERO_CHUNK_SAMPLES * 2),
        }
    }

    #[must_use]
    pub const fn last_probability(&self) -> f32 {
        self.last_probability
    }

    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    fn ensure_session(&mut self) -> Result<&mut S, CoreError> {
        if self.session.is_none() {
            let Some(factory) = self.factory.as_mut() else {
                return Err(CoreError::EngineFailure(
                    "Silero VAD session was unloaded without a reload factory".to_string(),
                ));
            };
            self.session = Some(factory()?);
        }
        self.session
            .as_mut()
            .ok_or_else(|| CoreError::EngineFailure("Silero VAD session unavailable".to_string()))
    }

    fn infer_chunk(&mut self, chunk: &[f32; SILERO_CHUNK_SAMPLES]) -> Result<f32, CoreError> {
        let mut input_buf = Vec::with_capacity(SILERO_CONTEXT_SAMPLES + SILERO_CHUNK_SAMPLES);
        input_buf.extend_from_slice(&self.context);
        input_buf.extend_from_slice(chunk);

        let state_vec = self.state.to_vec();
        let inputs = [
            (
                "input",
                OnnxValue::Float32 {
                    shape: vec![
                        1,
                        i64::try_from(SILERO_CONTEXT_SAMPLES + SILERO_CHUNK_SAMPLES).unwrap_or(576),
                    ],
                    data: input_buf,
                },
            ),
            (
                "state",
                OnnxValue::Float32 {
                    shape: vec![2, 1, 128],
                    data: state_vec,
                },
            ),
            (
                "sr",
                OnnxValue::Int64 {
                    shape: Vec::new(),
                    data: vec![i64::from(STAGE0_SAMPLE_RATE_HZ)],
                },
            ),
        ];

        let outputs = self.ensure_session()?.run(&inputs, &["output", "stateN"])?;
        let prob = outputs
            .first()
            .and_then(OnnxValue::as_f32_slice)
            .and_then(|s| s.first().copied())
            .filter(|p| p.is_finite())
            .ok_or_else(|| {
                CoreError::EngineFailure("Silero VAD returned invalid probability".to_string())
            })?;

        if let Some(next_state) = outputs.get(1).and_then(OnnxValue::as_f32_slice)
            && next_state.len() == SILERO_STATE_LEN
        {
            self.state.copy_from_slice(next_state);
        }

        // Carry trailing 64 samples into the next chunk's context window.
        self.context
            .copy_from_slice(&chunk[SILERO_CHUNK_SAMPLES - SILERO_CONTEXT_SAMPLES..]);
        Ok(prob.clamp(0.0, 1.0))
    }
    /// Classifies `frame`, propagating any lazy session load or ONNX inference error so callers
    /// can fall back cleanly to a deterministic VAD without silently dropping speech.
    pub fn classify_checked(&mut self, frame: &AudioFrame) -> Result<VadState, CoreError> {
        if frame.samples.is_empty() {
            self.last_in_hangover = false;
            return Ok(VadState::Silence);
        }

        self.pending.extend_from_slice(&frame.samples);
        let mut saw_chunk = false;
        let mut max_prob = 0.0_f32;

        while self.pending.len() >= SILERO_CHUNK_SAMPLES {
            let mut chunk = [0.0_f32; SILERO_CHUNK_SAMPLES];
            chunk.copy_from_slice(&self.pending[..SILERO_CHUNK_SAMPLES]);
            self.pending.drain(..SILERO_CHUNK_SAMPLES);
            saw_chunk = true;
            let prob = self.infer_chunk(&chunk)?;
            self.chunks_evaluated = self.chunks_evaluated.saturating_add(1);
            if prob > max_prob {
                max_prob = prob;
            }
        }

        // If the caller fed a sub-512-sample frame and no 512-sample Silero window completed yet,
        // avoid gating off voiced speech on a stale silence probability: pass frames with speech
        // energy through as hangover speech while keeping quiet silence gated.
        if !saw_chunk {
            #[allow(clippy::cast_precision_loss)]
            let rms = (frame.samples.iter().map(|&s| s * s).sum::<f32>()
                / (frame.samples.len() as f32))
                .sqrt();
            if rms >= 0.005 {
                self.last_in_hangover = true;
                return Ok(VadState::Speech);
            }
            self.last_in_hangover = false;
            return Ok(VadState::Silence);
        }

        self.last_probability = max_prob;
        let prob = max_prob;

        if prob >= self.threshold {
            self.remaining_hangover = self.hangover_frames;
            self.last_in_hangover = false;
            Ok(VadState::Speech)
        } else if self.remaining_hangover > 0 {
            self.remaining_hangover -= 1;
            self.last_in_hangover = true;
            Ok(VadState::Speech)
        } else {
            self.last_in_hangover = false;
            Ok(VadState::Silence)
        }
    }
}

fn silero_threshold_from_sensitivity(sensitivity: f32) -> f32 {
    let clamped = sensitivity.clamp(0.0, 1.0);
    (0.75 - 0.55 * clamped).clamp(0.15, 0.85)
}

impl<S: OnnxSession> VadEngine for SileroVadOnnx<S> {
    fn warmup(&mut self) -> Result<(), CoreError> {
        let _ = self.ensure_session()?;
        Ok(())
    }

    fn unload(&mut self) {
        if self.factory.is_some() {
            self.session = None;
        }
        self.reset();
    }

    fn in_hangover(&self) -> bool {
        self.last_in_hangover
    }

    fn classify(&mut self, frame: &AudioFrame) -> VadState {
        if let Ok(state) = self.classify_checked(frame) {
            state
        } else {
            self.last_in_hangover = false;
            VadState::Silence
        }
    }

    fn reset(&mut self) {
        self.remaining_hangover = 0;
        self.last_in_hangover = false;
        self.last_probability = 0.0;
        self.chunks_evaluated = 0;
        self.context.fill(0.0);
        self.state.fill(0.0);
        self.pending.clear();
    }
}

/// Live semantic end-of-turn detector backed by `pipecat-ai/smart-turn-v3` (`[1, 80, 800]`).
pub struct SmartTurnOnnx<S: OnnxSession> {
    session: Option<S>,
    factory: Option<SessionFactory<S>>,
    mel: WhisperMelExtractor,
    probability_threshold: f32,
    fallback_silence_timeout_ms: u64,
    min_speech_ms: u64,
}

impl<S: OnnxSession> fmt::Debug for SmartTurnOnnx<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SmartTurnOnnx")
            .field("loaded", &self.session.is_some())
            .field("probability_threshold", &self.probability_threshold)
            .field(
                "fallback_silence_timeout_ms",
                &self.fallback_silence_timeout_ms,
            )
            .field("min_speech_ms", &self.min_speech_ms)
            .finish_non_exhaustive()
    }
}

impl<S: OnnxSession> SmartTurnOnnx<S> {
    /// Creates a `SmartTurnOnnx` with an already-loaded session.
    #[must_use]
    pub fn new(session: S, fallback_silence_timeout_ms: u64) -> Self {
        Self {
            session: Some(session),
            factory: None,
            mel: WhisperMelExtractor::new(),
            probability_threshold: 0.5,
            fallback_silence_timeout_ms: fallback_silence_timeout_ms.max(400),
            min_speech_ms: 250,
        }
    }

    /// Creates a lazily-loaded `SmartTurnOnnx` that releases its ONNX session on [`Self::unload`].
    #[must_use]
    pub fn lazy<F>(factory: F, fallback_silence_timeout_ms: u64) -> Self
    where
        F: FnMut() -> Result<S, CoreError> + Send + 'static,
    {
        Self {
            session: None,
            factory: Some(Box::new(factory)),
            mel: WhisperMelExtractor::new(),
            probability_threshold: 0.5,
            fallback_silence_timeout_ms: fallback_silence_timeout_ms.max(400),
            min_speech_ms: 250,
        }
    }

    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    fn ensure_session(&mut self) -> Result<&mut S, CoreError> {
        if self.session.is_none() {
            let Some(factory) = self.factory.as_mut() else {
                return Err(CoreError::EngineFailure(
                    "Smart Turn session was unloaded without a reload factory".to_string(),
                ));
            };
            self.session = Some(factory()?);
        }
        self.session
            .as_mut()
            .ok_or_else(|| CoreError::EngineFailure("Smart Turn session unavailable".to_string()))
    }
}

impl<S: OnnxSession> TurnDetector for SmartTurnOnnx<S> {
    fn id(&self) -> &'static str {
        "smart-turn-v3"
    }

    fn warmup(&mut self) -> Result<(), CoreError> {
        let _ = self.ensure_session()?;
        Ok(())
    }

    fn unload(&mut self) {
        if self.factory.is_some() {
            self.session = None;
        }
    }

    fn needs_audio_window(&self) -> bool {
        true
    }

    fn min_pause_ms(&self) -> u64 {
        250
    }

    fn eval_interval_ms(&self) -> u64 {
        250
    }

    fn evaluate(&mut self, input: &TurnEvaluationInput<'_>) -> Result<TurnDecision, CoreError> {
        // Allow short utterances (>= SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS = 200 ms)
        // to finalize once trailing silence exceeds the configured timeout, while reserving
        // semantic Smart Turn ONNX inference for turns with at least `min_speech_ms` (250 ms).
        if input.speech_duration_ms
            >= crate::audio::SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS
            && input.trailing_silence_ms >= self.fallback_silence_timeout_ms
        {
            return Ok(TurnDecision::Complete {
                completion_probability: 1.0,
            });
        }

        if input.speech_duration_ms < self.min_speech_ms {
            return Ok(TurnDecision::Incomplete {
                completion_probability: 0.0,
            });
        }

        let features = self.mel.extract(&input.recent_audio.samples);
        let inputs = [(
            "input_features",
            OnnxValue::Float32 {
                shape: vec![
                    1,
                    i64::try_from(WHISPER_N_MELS).unwrap_or(80),
                    i64::try_from(WHISPER_N_FRAMES).unwrap_or(800),
                ],
                data: features,
            },
        )];
        let outputs = self.ensure_session()?.run(&inputs, &["logits"])?;
        // The pinned `smart-turn-v3.2-cpu.onnx` graph already applies sigmoid internally, so its
        // `logits` output tensor is directly the completion probability in `[0.0, 1.0]`.
        let prob = outputs
            .first()
            .and_then(OnnxValue::as_f32_slice)
            .and_then(|s| s.first().copied())
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                CoreError::EngineFailure("Smart Turn returned invalid probability".to_string())
            })?
            .clamp(0.0, 1.0);
        if prob >= self.probability_threshold {
            Ok(TurnDecision::Complete {
                completion_probability: prob,
            })
        } else {
            Ok(TurnDecision::Incomplete {
                completion_probability: prob,
            })
        }
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct MockSileroSession {
        probs: Vec<f32>,
        calls: usize,
        seen_shapes: Arc<Mutex<Vec<Vec<i64>>>>,
    }

    impl OnnxSession for MockSileroSession {
        fn run(
            &mut self,
            inputs: &[(&str, OnnxValue)],
            output_names: &[&str],
        ) -> Result<Vec<OnnxValue>, CoreError> {
            assert_eq!(output_names, &["output", "stateN"]);
            if let OnnxValue::Float32 { shape, .. } = &inputs[0].1 {
                self.seen_shapes.lock().expect("lock").push(shape.clone());
            }
            let prob = self.probs.get(self.calls).copied().unwrap_or(0.0);
            self.calls += 1;
            Ok(vec![
                OnnxValue::Float32 {
                    shape: vec![1, 1],
                    data: vec![prob],
                },
                OnnxValue::Float32 {
                    shape: vec![2, 1, 128],
                    data: vec![0.25; SILERO_STATE_LEN],
                },
            ])
        }
    }

    struct MockSmartTurnSession {
        logit: f32,
        seen_shapes: Arc<Mutex<Vec<Vec<i64>>>>,
    }

    impl OnnxSession for MockSmartTurnSession {
        fn run(
            &mut self,
            inputs: &[(&str, OnnxValue)],
            output_names: &[&str],
        ) -> Result<Vec<OnnxValue>, CoreError> {
            assert_eq!(output_names, &["logits"]);
            if let OnnxValue::Float32 { shape, data } = &inputs[0].1 {
                assert_eq!(data.len(), WHISPER_N_MELS * WHISPER_N_FRAMES);
                assert!(data.iter().all(|v| v.is_finite()));
                self.seen_shapes.lock().expect("lock").push(shape.clone());
            }
            Ok(vec![OnnxValue::Float32 {
                shape: vec![1, 1],
                data: vec![self.logit],
            }])
        }
    }

    #[test]
    fn whisper_mel_extractor_produces_finite_normalized_80x800_tensor() {
        let extractor = WhisperMelExtractor::new();
        let mut tone = vec![0.0_f32; 16_000];
        #[allow(clippy::cast_precision_loss)]
        for (i, s) in tone.iter_mut().enumerate() {
            *s = 0.25 * (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin();
        }
        let mel = extractor.extract(&tone);
        assert_eq!(mel.len(), WHISPER_N_MELS * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
        // Rightmost frames contain the 440 Hz tone, leftmost frames are zero-padded silence.
        let silent_frame_energy: f32 = (0..WHISPER_N_MELS).map(|m| mel[m * WHISPER_N_FRAMES]).sum();
        let tone_frame_energy: f32 = (0..WHISPER_N_MELS)
            .map(|m| mel[m * WHISPER_N_FRAMES + (WHISPER_N_FRAMES - 10)])
            .sum();
        assert!(tone_frame_energy > silent_frame_energy);
    }

    #[test]
    fn silero_vad_onnx_buffers_512_sample_windows_and_tracks_hangover() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mock = MockSileroSession {
            probs: vec![0.92, 0.05],
            calls: 0,
            seen_shapes: Arc::clone(&seen),
        };
        let mut vad = SileroVadOnnx::new(mock, 0.5);

        // Two 30 ms frames (480 samples each = 960 samples): frame 1 passes through as hangover
        // speech so initial PCM is never clipped before the first 512-sample Silero window runs.
        let frame = AudioFrame {
            samples: vec![0.1; 480],
            sample_rate_hz: STAGE0_SAMPLE_RATE_HZ,
        };
        assert_eq!(vad.classify(&frame), VadState::Speech);
        assert!(vad.in_hangover());
        assert_eq!(vad.classify(&frame), VadState::Speech); // 960 -> runs chunk 1 (0.92)
        assert!(!vad.in_hangover());

        // Next frame pushes buffer to 448 + 480 = 928 -> runs chunk 2 (0.05), enters hangover.
        assert_eq!(vad.classify(&frame), VadState::Speech);
        assert!(vad.in_hangover());

        let shapes = seen.lock().expect("lock");
        assert_eq!(shapes.as_slice(), &[vec![1, 576], vec![1, 576]]);
    }

    #[test]
    fn smart_turn_onnx_evaluates_mel_and_respects_lazy_unload() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        let mut detector = SmartTurnOnnx::lazy(
            move || {
                Ok(MockSmartTurnSession {
                    logit: 0.88, // post-sigmoid probability directly from smart-turn-v3.2-cpu.onnx
                    seen_shapes: Arc::clone(&seen_clone),
                })
            },
            1_500,
        );

        assert!(!detector.is_loaded());
        let audio = AudioFrame {
            samples: vec![0.05; 16_000],
            sample_rate_hz: STAGE0_SAMPLE_RATE_HZ,
        };
        let decision = detector
            .evaluate(&TurnEvaluationInput {
                recent_audio: &audio,
                trailing_silence_ms: 350,
                speech_duration_ms: 800,
            })
            .expect("evaluate");

        assert!(detector.is_loaded());
        assert!(decision.is_complete());
        assert!((decision.completion_probability() - 0.88).abs() < 1e-5);
        assert_eq!(seen.lock().expect("lock").as_slice(), &[vec![1, 80, 800]]);

        // Verify an incomplete probability (0.12) stays Incomplete without double-sigmoid.
        let mut incomplete = SmartTurnOnnx::new(
            MockSmartTurnSession {
                logit: 0.12,
                seen_shapes: Arc::clone(&seen),
            },
            1_500,
        );
        let inc_decision = incomplete
            .evaluate(&TurnEvaluationInput {
                recent_audio: &audio,
                trailing_silence_ms: 350,
                speech_duration_ms: 800,
            })
            .expect("evaluate incomplete");
        assert!(!inc_decision.is_complete());
        assert!((inc_decision.completion_probability() - 0.12).abs() < 1e-5);

        // Short 240 ms utterance (< 250 ms semantic minimum, >= 200 ms timeout minimum) must still
        // finalize on trailing silence timeout without hanging indefinitely.
        let short_timeout = incomplete
            .evaluate(&TurnEvaluationInput {
                recent_audio: &audio,
                trailing_silence_ms: 1_500,
                speech_duration_ms: 240,
            })
            .expect("evaluate short timeout");
        assert!(short_timeout.is_complete());

        detector.unload();
        assert!(!detector.is_loaded());
    }
}
