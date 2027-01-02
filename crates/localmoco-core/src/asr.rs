//! Shared ASR post-processing and chunk-planning utilities.
//!
//! Platform runners (e.g., `CoreML` Parakeet-Redux on macOS or ONNX Runtime on desktop)
//! execute neural inference and delegate `SentencePiece` decoding and long-form chunk
//! planning/stitching here so text normalization remains platform-agnostic and unit-tested.

/// Fixed 15-second (16 kHz) audio window expected by Parakeet-Redux `CoreML` (`[1, 240000]`).
pub const PARAKEET_WINDOW_SAMPLES: usize = 240_000;

/// Default 1.5-second overlap between adjacent chunks for utterances longer than 15 seconds.
pub const PARAKEET_CHUNK_OVERLAP_SAMPLES: usize = 24_000;

/// Half-open sample range `[start, end)` within a 16 kHz mono buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioChunk {
    pub start: usize,
    pub end: usize,
}

impl AudioChunk {
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Plans fixed-window overlapping chunks covering `0..sample_count`.
///
/// Returns an empty vector when `sample_count == 0` or `window_samples == 0`.
/// Clamps `overlap_samples` strictly below `window_samples` so forward progress is guaranteed.
#[must_use]
pub fn plan_audio_chunks(
    sample_count: usize,
    window_samples: usize,
    overlap_samples: usize,
) -> Vec<AudioChunk> {
    if sample_count == 0 || window_samples == 0 {
        return Vec::new();
    }
    if sample_count <= window_samples {
        return vec![AudioChunk {
            start: 0,
            end: sample_count,
        }];
    }

    let safe_overlap = overlap_samples.min(window_samples.saturating_sub(1));
    let step = window_samples - safe_overlap;
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < sample_count {
        let end = (start + window_samples).min(sample_count);
        chunks.push(AudioChunk { start, end });
        if end == sample_count {
            break;
        }
        start = start.saturating_add(step);
    }

    chunks
}

/// Returns `true` when `piece` is a `SentencePiece` / Whisper / Parakeet special control token
/// that must never appear in user-facing transcripts.
#[must_use]
pub fn is_special_asr_token(piece: &str) -> bool {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return true;
    }
    if (trimmed.starts_with("<|") && trimmed.ends_with("|>"))
        || matches!(trimmed, "<unk>" | "<pad>" | "<s>" | "</s>" | "<blk>")
    {
        return true;
    }
    false
}

/// Decodes raw `SentencePiece` token pieces (using `▁` U+2581 word-boundary markers) into
/// normalized transcript text while stripping special control tokens.
#[must_use]
pub fn decode_sentencepiece_pieces<S: AsRef<str>>(pieces: &[S]) -> String {
    let mut raw = String::new();
    for piece in pieces {
        let s = piece.as_ref();
        if is_special_asr_token(s) {
            continue;
        }
        for ch in s.chars() {
            if ch == '\u{2581}' {
                raw.push(' ');
            } else {
                raw.push(ch);
            }
        }
    }
    collapse_whitespace(&raw)
}

/// Stitches transcripts produced from overlapping audio chunks by removing duplicated
/// boundary words (case- and edge-punctuation-insensitive) between adjacent chunks.
#[must_use]
pub fn merge_chunk_transcripts<S: AsRef<str>>(chunks: &[S]) -> String {
    let mut merged_words: Vec<String> = Vec::new();

    for chunk in chunks {
        let next_words: Vec<&str> = chunk.as_ref().split_whitespace().collect();
        if next_words.is_empty() {
            continue;
        }
        if merged_words.is_empty() {
            merged_words.extend(next_words.into_iter().map(str::to_string));
            continue;
        }

        let max_overlap = merged_words.len().min(next_words.len()).min(8);
        let mut overlap = 0usize;
        for k in (1..=max_overlap).rev() {
            let suffix = &merged_words[merged_words.len() - k..];
            let prefix = &next_words[..k];
            let all_match = suffix
                .iter()
                .zip(prefix.iter())
                .all(|(a, b)| normalized_overlap_word(a) == normalized_overlap_word(b));
            if all_match {
                overlap = k;
                break;
            }
        }

        merged_words.extend(next_words[overlap..].iter().map(|w| (*w).to_string()));
    }

    merged_words.join(" ")
}

fn normalized_overlap_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_audio_chunks_handles_empty_single_and_overlapping_windows() {
        assert_eq!(plan_audio_chunks(0, 240_000, 24_000), Vec::new());
        assert_eq!(plan_audio_chunks(100, 0, 0), Vec::new());
        assert_eq!(
            plan_audio_chunks(64_000, 240_000, 24_000),
            vec![AudioChunk {
                start: 0,
                end: 64_000
            }]
        );

        let chunks = plan_audio_chunks(500_000, 240_000, 24_000);
        assert_eq!(
            chunks,
            vec![
                AudioChunk {
                    start: 0,
                    end: 240_000
                },
                AudioChunk {
                    start: 216_000,
                    end: 456_000
                },
                AudioChunk {
                    start: 432_000,
                    end: 500_000
                },
            ]
        );
    }

    #[test]
    fn decode_sentencepiece_pieces_strips_controls_and_joins_subwords() {
        let pieces = [
            "<|startoftranscript|>",
            "<|pnc|>",
            "▁Hello",
            ",",
            "▁Local",
            "mo",
            "co",
            "!",
            "<unk>",
            "▁Running",
            "▁locally",
            ".",
            "<|endoftext|>",
        ];
        assert_eq!(
            decode_sentencepiece_pieces(&pieces),
            "Hello, Localmoco! Running locally."
        );
    }

    #[test]
    fn merge_chunk_transcripts_deduplicates_overlapping_boundary_words() {
        let chunks = [
            "We should ship the CoreML runner before Friday afternoon",
            "before Friday afternoon, and then benchmark the latency.",
        ];
        assert_eq!(
            merge_chunk_transcripts(&chunks),
            "We should ship the CoreML runner before Friday afternoon and then benchmark the latency."
        );

        let disjoint = ["First sentence.", "Second sentence."];
        assert_eq!(
            merge_chunk_transcripts(&disjoint),
            "First sentence. Second sentence."
        );
    }
}
