//! Zero-dependency 16-bit PCM RIFF/WAVE loader for local audio fixtures.

use crate::audio::AudioFrame;
use crate::error::CoreError;

/// Parses an uncompressed 16-bit PCM RIFF/WAVE buffer into a mono 16 kHz [`AudioFrame`].
///
/// Multi-channel files are downmixed to mono by averaging channels, and non-16 kHz files
/// are resampled automatically to 16 kHz.
pub fn parse_wav_pcm16_mono(bytes: &[u8]) -> Result<AudioFrame, CoreError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(CoreError::EngineFailure(
            "invalid WAV header (expected RIFF/WAVE)".to_string(),
        ));
    }

    let mut offset = 12usize;
    let mut sample_rate_hz = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;

        let payload_end = offset
            .checked_add(chunk_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                CoreError::EngineFailure("truncated or overflowing WAV chunk payload".to_string())
            })?;

        let payload = &bytes[offset..payload_end];
        if chunk_id == b"fmt " && payload.len() >= 16 {
            audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate_hz = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are word-aligned (pad byte if odd size).
        offset = payload_end
            .checked_add(chunk_size % 2)
            .unwrap_or(bytes.len());
    }

    if audio_format != 1 || bits_per_sample != 16 || channels == 0 || sample_rate_hz == 0 {
        return Err(CoreError::EngineFailure(format!(
            "unsupported WAV format: fmt={audio_format}, bits={bits_per_sample}, ch={channels}, hz={sample_rate_hz}"
        )));
    }

    let raw_data =
        data_slice.ok_or_else(|| CoreError::EngineFailure("WAV missing data chunk".to_string()))?;

    let ch = usize::from(channels);
    let bytes_per_frame = ch * 2;
    if raw_data.len() % bytes_per_frame != 0 {
        return Err(CoreError::EngineFailure(format!(
            "WAV data length ({}) is not a multiple of frame size ({bytes_per_frame})",
            raw_data.len()
        )));
    }

    let sample_pairs = raw_data.as_chunks::<2>().0;
    let frame_count = sample_pairs.len() / ch;
    let mut mono = Vec::with_capacity(frame_count);

    for frame_idx in 0..frame_count {
        let mut sum = 0.0_f32;
        for c in 0..ch {
            let s16 = i16::from_le_bytes(sample_pairs[frame_idx * ch + c]);
            sum += f32::from(s16) / 32_768.0;
        }
        mono.push((sum / f32::from(channels)).clamp(-1.0, 1.0));
    }

    let frame = AudioFrame {
        samples: mono,
        sample_rate_hz,
    };
    frame.resample_to_16khz()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(sample_rate_hz: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = u32::try_from(samples.len() * 2).expect("wav fixture fits in u32");
        let byte_rate = sample_rate_hz * u32::from(channels) * 2;
        let block_align = channels * 2;
        let riff_size = 36 + data_bytes;

        let mut out = Vec::with_capacity((44 + data_bytes) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate_hz.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_stereo_48khz_wav_into_mono_16khz_frame() {
        let mut stereo = Vec::with_capacity(480 * 2);
        for _ in 0..480 {
            stereo.push(16_384);
            stereo.push(16_384);
        }
        let wav = make_pcm16_wav(48_000, 2, &stereo);
        let frame = parse_wav_pcm16_mono(&wav).expect("valid wav");
        assert_eq!(frame.sample_rate_hz, 16_000);
        assert_eq!(frame.samples.len(), 160);
        assert!((frame.rms_level() - 0.5).abs() < 0.01);
    }

    #[test]
    fn rejects_unaligned_trailing_sample_bytes() {
        let mut wav = make_pcm16_wav(16_000, 1, &[1_000, 2_000]);
        // Corrupt data chunk size to 3 bytes (not a multiple of 2-byte PCM16 mono frame).
        wav[40..44].copy_from_slice(&3u32.to_le_bytes());
        assert!(matches!(
            parse_wav_pcm16_mono(&wav),
            Err(CoreError::EngineFailure(_))
        ));
    }
}
