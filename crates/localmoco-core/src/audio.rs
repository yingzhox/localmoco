//! Audio framing, resampling, RMS metering, and Voice Activity Detection (VAD).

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
        }
    }

    /// Appends incoming PCM samples and drains every complete fixed-size frame.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<AudioFrame> {
        self.buffer.extend_from_slice(samples);
        let mut frames = Vec::new();
        while self.buffer.len() >= self.frame_samples {
            let chunk: Vec<f32> = self.buffer.drain(..self.frame_samples).collect();
            frames.push(AudioFrame {
                samples: chunk,
                sample_rate_hz: self.sample_rate_hz,
            });
        }
        frames
    }

    /// Flushes any remaining tail samples on hotkey release, returning `None` if empty.
    pub fn flush(&mut self) -> Option<AudioFrame> {
        if self.buffer.is_empty() {
            return None;
        }
        let samples = std::mem::take(&mut self.buffer);
        Some(AudioFrame {
            samples,
            sample_rate_hz: self.sample_rate_hz,
        })
    }
}

/// Voice Activity Detection state reported for an incoming audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
}

/// Port implemented by local VAD engines (Silero VAD via `ort` or lightweight energy VAD).
pub trait VadEngine {
    fn classify(&mut self, frame: &AudioFrame) -> VadState;
    fn reset(&mut self);
}

/// Lightweight RMS-energy VAD with hangover smoothing for silence gating and fallback testing.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    rms_threshold: f32,
    hangover_frames: usize,
    remaining_hangover: usize,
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
    fn classify(&mut self, frame: &AudioFrame) -> VadState {
        if frame.rms_level() >= self.rms_threshold {
            self.remaining_hangover = self.hangover_frames;
            VadState::Speech
        } else if self.remaining_hangover > 0 {
            self.remaining_hangover -= 1;
            VadState::Speech
        } else {
            VadState::Silence
        }
    }

    fn reset(&mut self) {
        self.remaining_hangover = 0;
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
        assert_eq!(vad.classify(&loud), VadState::Speech);
        assert_eq!(vad.classify(&quiet), VadState::Speech);
        assert_eq!(vad.classify(&quiet), VadState::Speech);
        assert_eq!(vad.classify(&quiet), VadState::Silence);
    }
}
