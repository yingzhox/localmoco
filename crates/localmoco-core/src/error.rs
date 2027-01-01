use std::fmt;

/// Typed errors emitted by the Localmoco core pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    InvalidTransition {
        from: &'static str,
        action: &'static str,
    },
    UnsupportedAudioFormat {
        expected_hz: u32,
        actual_hz: u32,
    },
    ChecksumMismatch {
        expected: String,
        actual: String,
    },
    UnknownModel(String),
    EngineFailure(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTransition { from, action } => {
                write!(f, "cannot {action} while session is in state {from}")
            }
            Self::UnsupportedAudioFormat {
                expected_hz,
                actual_hz,
            } => write!(
                f,
                "unsupported audio sample rate: expected {expected_hz} Hz, got {actual_hz} Hz"
            ),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "model checksum mismatch: expected {expected}, got {actual}"
                )
            }
            Self::UnknownModel(id) => write!(f, "unknown model identifier: {id}"),
            Self::EngineFailure(msg) => write!(f, "engine failure: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}
