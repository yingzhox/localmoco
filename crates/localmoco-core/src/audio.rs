//! Audio framing, resampling, RMS metering, and Voice Activity Detection (VAD).

use std::borrow::Cow;

use crate::error::CoreError;

/// PCM audio format expected by Localmoco ASR engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Sample rate in Hz (typically 16,000 Hz for Whisper, Parakeet, Moonshine, and Qwen3-ASR).
    pub sample_rate_hz: u32,
    /// Number of channels (1 = mono).
    pub channels: u16,
}

impl AudioFormat {
    /// Standard 16 kHz mono PCM format used across local ASR runtimes.
    #[must_use]
    pub const fn asr_default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            channels: 1,
        }
    }
}

/// A contiguous chunk of normalized mono `f32` PCM samples in `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    pub sample_rate_hz: u32,
}

impl AudioFrame {
    /// Duration of this audio frame in milliseconds.
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate_hz == 0 {
            return 0;
        }
        (self.samples.len() as u64).saturating_mul(1_000) / u64::from(self.sample_rate_hz)
    }

    /// Root-mean-square amplitude in `[0.0, 1.0]`, used for both VAD and HUD waveform animation.
    #[must_use]
    pub fn rms_level(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .samples
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let rms = (sum_sq / self.samples.len() as f64).sqrt() as f32;
        rms.clamp(0.0, 1.0)
    }

    /// Resamples this mono frame to the standard 16 kHz ASR rate.
    ///
    /// Returns [`CoreError::UnsupportedAudioFormat`] if `sample_rate_hz == 0`.
    /// Note: uses lightweight linear interpolation as a zero-dependency baseline;
    /// high-order band-limited resampling (`rubato`) replaces this in the live capture pipeline.
    pub fn resample_to_16khz(&self) -> Result<Self, CoreError> {
        let target_hz = AudioFormat::asr_default().sample_rate_hz;
        if self.sample_rate_hz == 0 {
            return Err(CoreError::UnsupportedAudioFormat {
                expected_hz: target_hz,
                actual_hz: 0,
            });
        }
        if self.sample_rate_hz == target_hz || self.samples.is_empty() {
            return Ok(Self {
                samples: self.samples.clone(),
                sample_rate_hz: target_hz,
            });
        }

        let ratio = f64::from(self.sample_rate_hz) / f64::from(target_hz);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let out_len = ((self.samples.len() as f64) / ratio).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(out_len);

        let last_idx = self.samples.len() - 1;
        for i in 0..out_len {
            #[allow(clippy::cast_precision_loss)]
            let src_pos = (i as f64) * ratio;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = (src_pos.floor() as usize).min(last_idx);
            let next_idx = (idx + 1).min(last_idx);
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let frac = (src_pos - (idx as f64)) as f32;
            let sample = self.samples[idx] + (self.samples[next_idx] - self.samples[idx]) * frac;
            out.push(sample.clamp(-1.0, 1.0));
        }

        Ok(Self {
            samples: out,
            sample_rate_hz: target_hz,
        })
    }
}

/// Accumulates drained PCM samples into fixed-size frames for VAD and ASR ingestion.
///
/// Must be driven from the **consumer thread** reading out of a lock-free SPSC ring buffer
/// (e.g., `rtrb`)—never call [`Self::push_samples`] directly inside a real-time OS audio callback.
#[derive(Debug, Clone)]
pub struct FrameChunker {
    frame_samples: usize,
    sample_rate_hz: u32,
    buffer: Vec<f32>,
    read_pos: usize,
}

impl FrameChunker {
    /// Creates a chunker targeting `frame_ms` frames at `sample_rate_hz` (e.g., 30 ms @ 16 kHz = 480 samples).
    #[must_use]
    pub fn new(sample_rate_hz: u32, frame_ms: u32) -> Self {
        let frame_samples = ((u64::from(sample_rate_hz) * u64::from(frame_ms)) / 1_000).max(1);
        #[allow(clippy::cast_possible_truncation)]
        let frame_samples = frame_samples as usize;
        Self {
            frame_samples,
            sample_rate_hz,
            buffer: Vec::with_capacity(frame_samples * 2),
            read_pos: 0,
        }
    }

    #[inline]
    fn buffered_len(&self) -> usize {
        self.buffer.len() - self.read_pos
    }

    #[inline]
    fn maybe_compact(&mut self) {
        if self.read_pos == self.buffer.len() {
            self.buffer.clear();
            self.read_pos = 0;
        } else if self.read_pos >= self.frame_samples * 4 {
            self.buffer.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }

    /// Zero-allocation hot path: appends incoming PCM samples and invokes `on_frame`
    /// with each complete fixed-size slice without allocating per-frame `Vec<f32>`s
    /// or shifting the remainder on every frame.
    pub fn push_samples_with<F>(&mut self, samples: &[f32], mut on_frame: F)
    where
        F: FnMut(&[f32]),
    {
        // Fast path: if no buffered tail exists, slice directly from `samples` with zero copy.
        let mut offset = 0;
        if self.buffered_len() == 0 {
            while samples.len().saturating_sub(offset) >= self.frame_samples {
                on_frame(&samples[offset..offset + self.frame_samples]);
                offset += self.frame_samples;
            }
            if offset < samples.len() {
                self.buffer.extend_from_slice(&samples[offset..]);
            }
            return;
        }

        self.buffer.extend_from_slice(samples);
        while self.buffered_len() >= self.frame_samples {
            let end = self.read_pos + self.frame_samples;
            on_frame(&self.buffer[self.read_pos..end]);
            self.read_pos = end;
        }
        self.maybe_compact();
    }

    /// Appends incoming PCM samples and drains every complete fixed-size frame.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<AudioFrame> {
        let mut frames =
            Vec::with_capacity((self.buffered_len() + samples.len()) / self.frame_samples);
        let sample_rate_hz = self.sample_rate_hz;
        self.push_samples_with(samples, |slice| {
            frames.push(AudioFrame {
                samples: slice.to_vec(),
                sample_rate_hz,
            });
        });
        frames
    }

    /// Appends up to the number of samples needed to complete one fixed-size frame.
    ///
    /// Returns `(Some(frame), consumed)` as soon as a full frame is assembled, leaving any
    /// remaining slice elements unconsumed so callers can stop cleanly at a turn boundary.
    /// Returns `(None, samples.len())` when fewer than a full frame are available in total.
    pub fn push_until_frame(&mut self, samples: &[f32]) -> (Option<AudioFrame>, usize) {
        let needed = self.frame_samples.saturating_sub(self.buffered_len());
        if needed == 0 {
            let end = self.read_pos + self.frame_samples;
            let chunk = self.buffer[self.read_pos..end].to_vec();
            self.read_pos = end;
            self.maybe_compact();
            return (
                Some(AudioFrame {
                    samples: chunk,
                    sample_rate_hz: self.sample_rate_hz,
                }),
                0,
            );
        }
        let take = samples.len().min(needed);
        self.buffer.extend_from_slice(&samples[..take]);
        if self.buffered_len() >= self.frame_samples {
            let end = self.read_pos + self.frame_samples;
            let chunk = self.buffer[self.read_pos..end].to_vec();
            self.read_pos = end;
            self.maybe_compact();
            (
                Some(AudioFrame {
                    samples: chunk,
                    sample_rate_hz: self.sample_rate_hz,
                }),
                take,
            )
        } else {
            (None, take)
        }
    }

    /// Flushes any remaining tail samples on hotkey release, returning `None` if empty.
    pub fn flush(&mut self) -> Option<AudioFrame> {
        if self.buffered_len() == 0 {
            self.buffer.clear();
            self.read_pos = 0;
            return None;
        }
        let samples = if self.read_pos == 0 {
            std::mem::take(&mut self.buffer)
        } else {
            let tail = self.buffer[self.read_pos..].to_vec();
            self.buffer.clear();
            self.read_pos = 0;
            tail
        };
        Some(AudioFrame {
            samples,
            sample_rate_hz: self.sample_rate_hz,
        })
    }
}

/// Maximum rolling 16 kHz mono audio window retained for semantic turn detection (8 seconds).
pub const MAX_TURN_WINDOW_SAMPLES: usize = 16_000 * 8;

/// Port implemented by real-time 16 kHz mono speech enhancement / noise suppression engines
/// (e.g., GTCRN or `DeepFilterNet3` via ONNX Runtime) running upstream of VAD and ASR.
pub trait AudioEnhancer {
    /// Stable model or engine identifier (e.g. `"passthrough"`, `"gtcrn-denoise"`, `"deepfilternet3"`).
    fn id(&self) -> &'static str {
        "passthrough"
    }

    /// Optionally preloads model weights into memory ahead of recording.
    fn warmup(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Optionally releases resident weights after an idle period to preserve `<40 MB` idle RAM.
    fn unload(&mut self) {}

    /// Denoises a single 16 kHz mono PCM frame upstream of VAD and ASR.
    ///
    /// Returns `Cow::Borrowed(frame)` for zero-copy passthrough or `Cow::Owned` when modified.
    fn enhance<'a>(&mut self, frame: &'a AudioFrame) -> Result<Cow<'a, AudioFrame>, CoreError>;

    /// Resets any streaming recurrent or STFT overlap-add caches between sessions.
    fn reset(&mut self);
}

/// Default zero-overhead enhancer that borrows frames unmodified without allocating or copying PCM.
#[derive(Debug, Default, Clone, Copy)]
pub struct PassthroughEnhancer;

impl AudioEnhancer for PassthroughEnhancer {
    fn id(&self) -> &'static str {
        "passthrough"
    }

    fn enhance<'a>(&mut self, frame: &'a AudioFrame) -> Result<Cow<'a, AudioFrame>, CoreError> {
        Ok(Cow::Borrowed(frame))
    }

    fn reset(&mut self) {}
}

/// Voice Activity Detection state reported for an incoming audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
}

/// Port implemented by local VAD engines (Silero VAD via `ort` or lightweight energy VAD).
pub trait VadEngine {
    /// Optionally preloads model weights into memory ahead of recording.
    fn warmup(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Optionally releases resident weights after an idle period to preserve `<40 MB` idle RAM.
    fn unload(&mut self) {}

    /// Returns `true` when the most recent [`Self::classify`] call reported `VadState::Speech`
    /// solely due to hangover smoothing rather than active voiced energy/probability.
    fn in_hangover(&self) -> bool {
        false
    }

    fn classify(&mut self, frame: &AudioFrame) -> VadState;
    fn reset(&mut self);
}

/// Semantic end-of-turn verdict returned during a pause in Hands-Free (`2× Right ⌘`) mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TurnDecision {
    /// Speaker appears to have paused mid-thought; keep recording.
    Incomplete {
        /// Model confidence in `[0.0, 1.0]` that the turn is complete.
        completion_probability: f32,
    },
    /// Speaker appears to have finished their turn; finalize dictation.
    Complete {
        /// Model confidence in `[0.0, 1.0]` that the turn is complete.
        completion_probability: f32,
    },
}

impl TurnDecision {
    #[must_use]
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete { .. })
    }

    #[must_use]
    pub const fn completion_probability(self) -> f32 {
        match self {
            Self::Incomplete {
                completion_probability,
            }
            | Self::Complete {
                completion_probability,
            } => completion_probability,
        }
    }
}

/// Snapshot passed to a [`TurnDetector`] during trailing silence in Hands-Free mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnEvaluationInput<'a> {
    /// Recent enhanced 16 kHz mono PCM audio ending at the pause (up to 8 seconds).
    pub recent_audio: &'a AudioFrame,
    /// Duration of contiguous trailing silence observed by VAD since the last voiced frame.
    pub trailing_silence_ms: u64,
    /// Total duration of voiced speech observed in the current Hands-Free turn.
    pub speech_duration_ms: u64,
}

/// Port implemented by end-of-turn detectors (e.g. `smart-turn-v3` ONNX or silence timeout)
/// evaluated only during trailing pauses in Hands-Free mode (`2× Right ⌘`).
pub trait TurnDetector {
    /// Stable model or engine identifier (e.g. `"silence-timeout"`, `"smart-turn-v3"`).
    fn id(&self) -> &'static str {
        "silence-timeout"
    }

    /// Optionally preloads model weights into memory ahead of Hands-Free dictation.
    fn warmup(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Optionally releases resident weights after an idle period to preserve `<40 MB` idle RAM.
    fn unload(&mut self) {}

    /// Whether [`Self::evaluate`] inspects `TurnEvaluationInput::recent_audio`.
    /// Returning `false` lets the session skip materializing the 8-second rolling audio buffer.
    fn needs_audio_window(&self) -> bool {
        true
    }

    /// Minimum trailing silence (ms) before triggering an evaluation pass.
    fn min_pause_ms(&self) -> u64 {
        300
    }

    /// Minimum additional silence (ms) between consecutive evaluation passes while paused.
    fn eval_interval_ms(&self) -> u64 {
        250
    }

    /// Evaluates whether the current trailing pause concludes the user's turn.
    fn evaluate(&mut self, input: &TurnEvaluationInput<'_>) -> Result<TurnDecision, CoreError>;

    /// Resets any internal state between sessions.
    fn reset(&mut self);
}

/// Default Hands-Free turn detector that completes a turn once trailing silence meets a timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SilenceTimeoutTurnDetector {
    silence_timeout_ms: u64,
    min_speech_ms: u64,
}

impl SilenceTimeoutTurnDetector {
    /// Default trailing-silence threshold before ending a Hands-Free utterance.
    pub const DEFAULT_SILENCE_TIMEOUT_MS: u64 = 1_200;
    /// Minimum voiced speech required before silence can auto-finalize a turn.
    pub const DEFAULT_MIN_SPEECH_MS: u64 = 200;

    #[must_use]
    pub const fn new(silence_timeout_ms: u64, min_speech_ms: u64) -> Self {
        Self {
            silence_timeout_ms,
            min_speech_ms,
        }
    }

    #[must_use]
    pub const fn silence_timeout_ms(&self) -> u64 {
        self.silence_timeout_ms
    }

    #[must_use]
    pub const fn min_speech_ms(&self) -> u64 {
        self.min_speech_ms
    }
}

impl Default for SilenceTimeoutTurnDetector {
    fn default() -> Self {
        Self::new(
            Self::DEFAULT_SILENCE_TIMEOUT_MS,
            Self::DEFAULT_MIN_SPEECH_MS,
        )
    }
}

impl TurnDetector for SilenceTimeoutTurnDetector {
    fn id(&self) -> &'static str {
        "silence-timeout"
    }

    fn needs_audio_window(&self) -> bool {
        false
    }

    fn min_pause_ms(&self) -> u64 {
        0
    }

    fn eval_interval_ms(&self) -> u64 {
        0
    }

    fn evaluate(&mut self, input: &TurnEvaluationInput<'_>) -> Result<TurnDecision, CoreError> {
        if input.speech_duration_ms < self.min_speech_ms {
            return Ok(TurnDecision::Incomplete {
                completion_probability: 0.0,
            });
        }
        if input.trailing_silence_ms >= self.silence_timeout_ms {
            Ok(TurnDecision::Complete {
                completion_probability: 1.0,
            })
        } else {
            #[allow(clippy::cast_precision_loss)]
            let progress = if self.silence_timeout_ms == 0 {
                1.0
            } else {
                (input.trailing_silence_ms as f32 / self.silence_timeout_ms as f32).clamp(0.0, 0.99)
            };
            Ok(TurnDecision::Incomplete {
                completion_probability: progress,
            })
        }
    }

    fn reset(&mut self) {}
}

/// Lightweight RMS-energy VAD with hangover smoothing for silence gating and fallback testing.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    rms_threshold: f32,
    hangover_frames: usize,
    remaining_hangover: usize,
    last_was_hangover: bool,
}

impl EnergyVad {
    /// Creates an energy VAD with `sensitivity` in `0.0..=1.0`
    /// (`1.0` = most sensitive to quiet speech; `0.0` = strictest noise gate).
    #[must_use]
    pub fn new(sensitivity: f32, hangover_frames: usize) -> Self {
        let clamped = sensitivity.clamp(0.0, 1.0);
        // 1.0 -> 0.005 (very sensitive), 0.0 -> 0.080 (strict noise gate).
        let rms_threshold = 0.005 + (1.0 - clamped) * 0.075;
        Self {
            rms_threshold,
            hangover_frames,
            remaining_hangover: 0,
            last_was_hangover: false,
        }
    }

    #[must_use]
    pub const fn rms_threshold(&self) -> f32 {
        self.rms_threshold
    }
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::new(0.75, 6)
    }
}

impl VadEngine for EnergyVad {
    fn in_hangover(&self) -> bool {
        self.last_was_hangover
    }

    fn classify(&mut self, frame: &AudioFrame) -> VadState {
        if frame.rms_level() >= self.rms_threshold {
            self.remaining_hangover = self.hangover_frames;
            self.last_was_hangover = false;
            VadState::Speech
        } else if self.remaining_hangover > 0 {
            self.remaining_hangover -= 1;
            self.last_was_hangover = true;
            VadState::Speech
        } else {
            self.last_was_hangover = false;
            VadState::Silence
        }
    }

    fn reset(&mut self) {
        self.remaining_hangover = 0;
        self.last_was_hangover = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_48khz_to_16khz_preserving_duration() {
        let frame_48k = AudioFrame {
            samples: vec![0.5; 4_800],
            sample_rate_hz: 48_000,
        };
        let resampled = frame_48k.resample_to_16khz().expect("valid resample");
        assert_eq!(resampled.sample_rate_hz, 16_000);
        assert_eq!(resampled.samples.len(), 1_600);
        assert_eq!(resampled.duration_ms(), 100);
    }

    #[test]
    fn rejects_zero_sample_rate_on_resample() {
        let bad = AudioFrame {
            samples: vec![0.5; 10],
            sample_rate_hz: 0,
        };
        assert_eq!(
            bad.resample_to_16khz(),
            Err(CoreError::UnsupportedAudioFormat {
                expected_hz: 16_000,
                actual_hz: 0,
            })
        );
    }

    #[test]
    fn chunker_emits_exact_30ms_frames_and_flushes_tail() {
        let mut chunker = FrameChunker::new(16_000, 30);
        let frames = chunker.push_samples(&vec![0.1; 1_000]);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].samples.len(), 480);
        assert_eq!(frames[1].samples.len(), 480);

        let tail = chunker.flush().expect("40 tail samples remain");
        assert_eq!(tail.samples.len(), 40);
        assert_eq!(chunker.flush(), None);
    }

    #[test]
    fn chunker_push_samples_with_and_cursor_compaction_preserve_sample_order() {
        let mut chunker = FrameChunker::new(16_000, 30); // 480 samples/frame
        let input: Vec<f32> = (0_u16..5_000).map(f32::from).collect();
        let mut observed = Vec::new();

        // Feed irregular chunk sizes to exercise both direct-slice fast path and buffered compaction.
        for slice in input.chunks(317) {
            chunker.push_samples_with(slice, |frame| {
                assert_eq!(frame.len(), 480);
                observed.extend_from_slice(frame);
            });
        }
        if let Some(tail) = chunker.flush() {
            observed.extend_from_slice(&tail.samples);
        }
        assert_eq!(observed, input);
        assert_eq!(chunker.flush(), None);
    }

    #[test]
    fn energy_vad_higher_sensitivity_detects_quieter_speech_and_smooths_hangover() {
        let sensitive = EnergyVad::new(0.95, 0);
        let strict = EnergyVad::new(0.10, 0);
        assert!(sensitive.rms_threshold() < strict.rms_threshold());

        let mut vad = EnergyVad::new(0.80, 2);
        let quiet = AudioFrame {
            samples: vec![0.001; 480],
            sample_rate_hz: 16_000,
        };
        let loud = AudioFrame {
            samples: vec![0.25; 480],
            sample_rate_hz: 16_000,
        };

        assert_eq!(vad.classify(&quiet), VadState::Silence);
        assert!(!vad.in_hangover());
        assert_eq!(vad.classify(&loud), VadState::Speech);
        assert!(!vad.in_hangover());
        assert_eq!(vad.classify(&quiet), VadState::Speech);
        assert!(vad.in_hangover());
        assert_eq!(vad.classify(&quiet), VadState::Speech);
        assert!(vad.in_hangover());
        assert_eq!(vad.classify(&quiet), VadState::Silence);
        assert!(!vad.in_hangover());
    }

    #[test]
    fn passthrough_enhancer_borrows_frame_without_cloning() {
        let mut enhancer = PassthroughEnhancer;
        assert_eq!(enhancer.id(), "passthrough");
        let frame = AudioFrame {
            samples: vec![0.1, -0.2, 0.3],
            sample_rate_hz: 16_000,
        };
        let out = enhancer.enhance(&frame).expect("passthrough succeeds");
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), &frame);
        enhancer.reset();
    }

    #[test]
    fn silence_timeout_turn_detector_requires_min_speech_and_timeout() {
        let mut detector = SilenceTimeoutTurnDetector::new(1_200, 200);
        assert_eq!(detector.id(), "silence-timeout");
        assert!(!detector.needs_audio_window());
        let empty = AudioFrame {
            samples: Vec::new(),
            sample_rate_hz: 16_000,
        };

        let too_short = detector
            .evaluate(&TurnEvaluationInput {
                recent_audio: &empty,
                trailing_silence_ms: 2_000,
                speech_duration_ms: 100,
            })
            .expect("evaluate succeeds");
        assert!(!too_short.is_complete());
        assert!(too_short.completion_probability().abs() < f32::EPSILON);

        let mid_pause = detector
            .evaluate(&TurnEvaluationInput {
                recent_audio: &empty,
                trailing_silence_ms: 600,
                speech_duration_ms: 500,
            })
            .expect("evaluate succeeds");
        assert!(!mid_pause.is_complete());
        assert!((mid_pause.completion_probability() - 0.5).abs() < 0.01);

        let done = detector
            .evaluate(&TurnEvaluationInput {
                recent_audio: &empty,
                trailing_silence_ms: 1_200,
                speech_duration_ms: 500,
            })
            .expect("evaluate succeeds");
        assert!(done.is_complete());
        assert!((done.completion_probability() - 1.0).abs() < f32::EPSILON);
    }
}
