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
}

/// Voice Activity Detection state reported for an incoming audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
}
