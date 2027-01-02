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
        let end = start.saturating_add(window_samples).min(sample_count);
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

/// Transcript of a single audio chunk annotated with how many leading/trailing words were
/// emitted inside the shared overlap intervals with the preceding and following chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedChunkTranscript {
    pub text: String,
    /// Number of leading words in `text` whose audio fell inside the overlap with the prior chunk.
    pub head_overlap_words: usize,
    /// Number of trailing words in `text` whose audio fell inside the overlap with the next chunk.
    pub tail_overlap_words: usize,
}

/// Stitches transcripts produced from overlapping audio chunks by removing duplicated
/// boundary words strictly within the shared audio overlap interval of each adjacent pair.
///
/// When the shared interval is silent (`prev.tail_overlap_words == 0` or
/// `next.head_overlap_words == 0`), no words are deduplicated so intentionally repeated phrases
/// separated by silence are preserved verbatim.
#[must_use]
pub fn merge_bounded_chunk_transcripts(chunks: &[BoundedChunkTranscript]) -> String {
    let mut merged_words: Vec<String> = Vec::new();
    let mut prev_tail_overlap = 0usize;

    for chunk in chunks {
        let next_words: Vec<&str> = chunk.text.split_whitespace().collect();
        if next_words.is_empty() {
            prev_tail_overlap = 0;
            continue;
        }
        if merged_words.is_empty() {
            merged_words.extend(next_words.into_iter().map(str::to_string));
            prev_tail_overlap = chunk.tail_overlap_words.min(merged_words.len());
            continue;
        }

        let prev_limit = merged_words.len().min(prev_tail_overlap);
        let next_limit = next_words.len().min(chunk.head_overlap_words);

        // First try an exact suffix/prefix match within the overlap bounds.
        let exact_max = prev_limit.min(next_limit).min(8);
        // (anchor_len, drop_prev, skip_next)
        let mut best: Option<(usize, bool, usize)> = None;
        for k in (1..=exact_max).rev() {
            let suffix = &merged_words[merged_words.len() - k..];
            let prefix = &next_words[..k];
            if words_match_overlap(suffix, prefix) {
                best = Some((k, false, k));
                break;
            }
        }

        // If no exact edge match succeeded (e.g. a window boundary cut a word into a partial
        // token at the end of chunk `i` or start of chunk `i+1`, or one window heard an extra
        // trailing word right before the cut), search with up to 1 offset word on either edge
        // when >=2 anchor words match inside the shared overlap interval:
        // - Only drop a trailing edge word from `merged_words` when it is confirmed to be a
        //   prefix fragment of the next word in `next_words`; otherwise retain it while still
        //   deduplicating the confirmed matching prefix from `next_words`.
        // - Only drop a leading edge word from `next_words` when it is confirmed to be a
        //   suffix fragment of the preceding word in `merged_words`.
        if best.is_none() {
            for (trim_prev, trim_next) in [(1usize, 0usize), (0, 1), (1, 1)] {
                if prev_limit <= trim_prev || next_limit <= trim_next {
                    continue;
                }
                let max_k = (prev_limit - trim_prev).min(next_limit - trim_next).min(8);
                for k in (2..=max_k).rev() {
                    let prev_end = merged_words.len() - trim_prev;
                    let suffix = &merged_words[prev_end - k..prev_end];
                    let prefix = &next_words[trim_next..trim_next + k];
                    if !words_match_overlap(suffix, prefix) {
                        continue;
                    }
                    if trim_next == 1 {
                        let trimmed_next = normalized_overlap_word(next_words[0]);
                        if prev_end <= k {
                            continue;
                        }
                        let normalized_full_prev =
                            normalized_overlap_word(&merged_words[prev_end - k - 1]);
                        if trimmed_next.is_empty() || !normalized_full_prev.ends_with(&trimmed_next)
                        {
                            continue;
                        }
                    }
                    let drop_prev = if trim_prev == 1 {
                        let trimmed_prev = normalized_overlap_word(&merged_words[prev_end]);
                        next_words.get(trim_next + k).is_some_and(|full_next| {
                            !trimmed_prev.is_empty()
                                && normalized_overlap_word(full_next).starts_with(&trimmed_prev)
                        })
                    } else {
                        false
                    };
                    let candidate = (k, drop_prev, trim_next + k);
                    if best.is_none_or(|cur| candidate.0 > cur.0) {
                        best = Some(candidate);
                    }
                    break;
                }
            }
        }

        if let Some((_, drop_prev, skip_next)) = best {
            if drop_prev {
                merged_words.pop();
            }
            merged_words.extend(next_words[skip_next..].iter().map(|w| (*w).to_string()));
        } else {
            merged_words.extend(next_words.into_iter().map(str::to_string));
        }
        prev_tail_overlap = chunk.tail_overlap_words.min(merged_words.len());
    }

    merged_words.join(" ")
}

fn words_match_overlap(suffix: &[String], prefix: &[&str]) -> bool {
    suffix
        .iter()
        .zip(prefix.iter())
        .all(|(a, b)| normalized_overlap_word(a) == normalized_overlap_word(b))
}

/// Stitches transcripts produced from overlapping audio chunks by removing duplicated
/// boundary words (case- and edge-punctuation-insensitive) between adjacent chunks.
#[must_use]
pub fn merge_chunk_transcripts<S: AsRef<str>>(chunks: &[S]) -> String {
    let bounded: Vec<BoundedChunkTranscript> = chunks
        .iter()
        .map(|chunk| {
            let text = chunk.as_ref().to_string();
            let word_count = text.split_whitespace().count();
            BoundedChunkTranscript {
                text,
                head_overlap_words: word_count,
                tail_overlap_words: word_count,
            }
        })
        .collect();
    merge_bounded_chunk_transcripts(&bounded)
}

fn normalized_overlap_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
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

    #[test]
    fn merge_bounded_chunk_transcripts_preserves_repeated_phrases_across_silent_overlap() {
        let silent_overlap_chunks = [
            BoundedChunkTranscript {
                text: "Send the report now.".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 0, // Silence during trailing 1.5s overlap
            },
            BoundedChunkTranscript {
                text: "Send the report now.".to_string(),
                head_overlap_words: 0, // Silence during leading 1.5s overlap
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&silent_overlap_chunks),
            "Send the report now. Send the report now."
        );

        let overlapping_speech_chunks = [
            BoundedChunkTranscript {
                text: "Ship before Friday afternoon".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 2, // "Friday afternoon" fell in overlap
            },
            BoundedChunkTranscript {
                text: "Friday afternoon and test it.".to_string(),
                head_overlap_words: 2, // "Friday afternoon" fell in overlap
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&overlapping_speech_chunks),
            "Ship before Friday afternoon and test it."
        );
    }

    #[test]
    fn merge_bounded_chunk_transcripts_handles_cut_edge_words_and_unicode_case() {
        // 1. Partial last word in chunk 1 ("docu" cut at window boundary).
        let partial_last = [
            BoundedChunkTranscript {
                text: "Please review the docu".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 3,
            },
            BoundedChunkTranscript {
                text: "review the document tomorrow".to_string(),
                head_overlap_words: 3,
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&partial_last),
            "Please review the document tomorrow"
        );

        // 2. Partial first word in chunk 2 ("se" cut at window start).
        let partial_first = [
            BoundedChunkTranscript {
                text: "Please review the document".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 3,
            },
            BoundedChunkTranscript {
                text: "se review the document tomorrow".to_string(),
                head_overlap_words: 4,
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&partial_first),
            "Please review the document tomorrow"
        );

        // 3. Partial last word in chunk 1 AND partial first word in chunk 2.
        let both_partial = [
            BoundedChunkTranscript {
                text: "Please review the docu".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 3,
            },
            BoundedChunkTranscript {
                text: "se review the document tomorrow".to_string(),
                head_overlap_words: 4,
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&both_partial),
            "Please review the document tomorrow"
        );

        // 4. Non-fragment unmatched edge word is retained while still deduplicating the confirmed
        //    matching overlap prefix from the second window.
        let complete_unmatched_word = [
            BoundedChunkTranscript {
                text: "Lock the front door now".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 4,
            },
            BoundedChunkTranscript {
                text: "the front door before leaving".to_string(),
                head_overlap_words: 3,
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&complete_unmatched_word),
            "Lock the front door now before leaving"
        );

        // 5. Empty middle window resets overlap so non-adjacent chunks are never merged.
        let empty_middle = [
            BoundedChunkTranscript {
                text: "Check the logs".to_string(),
                head_overlap_words: 0,
                tail_overlap_words: 2,
            },
            BoundedChunkTranscript {
                text: String::new(),
                head_overlap_words: 0,
                tail_overlap_words: 0,
            },
            BoundedChunkTranscript {
                text: "the logs again".to_string(),
                head_overlap_words: 2,
                tail_overlap_words: 0,
            },
        ];
        assert_eq!(
            merge_bounded_chunk_transcripts(&empty_middle),
            "Check the logs the logs again"
        );

        // 6. Unicode accented case-insensitive overlap matching.
        let accented = ["Un bel ÉTÉ", "été demain"];
        assert_eq!(merge_chunk_transcripts(&accented), "Un bel ÉTÉ demain");
    }
}
