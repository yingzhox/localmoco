#ifndef LOCALMOCO_FFI_H
#define LOCALMOCO_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque dictation session handle owned by Rust (`localmoco-core`). */
typedef struct LocalmocoSessionHandle LocalmocoSessionHandle;

/* Language mode wire constants. */
#define LOCALMOCO_LANG_ENGLISH 0
#define LOCALMOCO_LANG_AUTO_DETECT 1
#define LOCALMOCO_LANG_CODESWITCH_ZH_EN 2

/* Compatibility status wire constants. */
#define LOCALMOCO_COMPAT_OK 0
#define LOCALMOCO_COMPAT_LIMITED 1
#define LOCALMOCO_COMPAT_INCOMPATIBLE 2

/* Cleanup route wire constants. */
#define LOCALMOCO_ROUTE_LOCAL 0
#define LOCALMOCO_ROUTE_CLOUD_BOOST 1

/* Local model cache status wire constants. */
#define LOCALMOCO_MODEL_MISSING 0
#define LOCALMOCO_MODEL_INSTALLED 1
#define LOCALMOCO_MODEL_CORRUPTED 2
#define LOCALMOCO_MODEL_BUILTIN 3
#define LOCALMOCO_MODEL_UNKNOWN 255

/* Cleanup prompt protocol wire constants. */
#define LOCALMOCO_PROMPT_FLOWSCRIBE 0
#define LOCALMOCO_PROMPT_SPOKENLY 1
#define LOCALMOCO_PROMPT_S1_MINI 2
#define LOCALMOCO_PROMPT_PLAIN_CHAT 3
#define LOCALMOCO_PROMPT_STRUCTURED_JSON 4
#define LOCALMOCO_PROMPT_GEMMA_TURN 5

/* Catalog metric provenance wire constants. */
#define LOCALMOCO_METRIC_SOURCE_MEASURED 0
#define LOCALMOCO_METRIC_SOURCE_REFERENCE 1
#define LOCALMOCO_METRIC_SOURCE_BASELINE 2
#define LOCALMOCO_METRIC_SOURCE_NONE 255

/* Static NUL-terminated crate version string (do not free). */
const char *localmoco_core_version(void);

/* Expected PCM input sample rate in Hz (16000). */
uint32_t localmoco_default_sample_rate_hz(void);

/* Frees an owned UTF-8 C string returned via an `out_*` parameter. */
void localmoco_string_free(char *ptr);

/* Returns true if `bundle_id` is on the default privacy blocklist. */
bool localmoco_is_app_blocked(const char *bundle_id);

/* Evaluates model language compatibility against `lang_mode`.
 * Writes an owned UTF-8 reason into `*out_reason` when Limited or Incompatible (must be freed). */
uint8_t localmoco_check_model_compatibility(
    const char *model_id,
    uint8_t lang_mode,
    char **out_reason
);

/* Creates and frees an opaque Rust dictation session handle. */
LocalmocoSessionHandle *localmoco_session_new(void);
void localmoco_session_free(LocalmocoSessionHandle *handle);

/* Returns true when `libonnxruntime` is dynamically available for live Stage-0 ONNX
 * frontends (`silero-vad-v6`, `smart-turn-v3`). */
bool localmoco_onnx_runtime_available(void);

/* Configures Stage-0 audio frontend parameters on an idle session handle and, when
 * `cache_dir` is non-NULL and `libonnxruntime` is available, binds verified cached
 * `silero-vad-v6` and `smart-turn-v3` ONNX models (falling back cleanly to EnergyVad /
 * SilenceTimeoutTurnDetector otherwise). */
bool localmoco_session_configure_frontend_v2(
    LocalmocoSessionHandle *handle,
    const char *cache_dir,
    bool clear_voice_enabled,
    bool neural_vad_enabled,
    bool smart_turn_enabled,
    float vad_sensitivity,
    uint64_t silence_timeout_ms
);

/* Configures Stage-0 audio frontend parameters on an idle session handle.
 * Returns false if handle is null, vad_sensitivity is non-finite, or a session is active. */
bool localmoco_session_configure_frontend(
    LocalmocoSessionHandle *handle,
    bool clear_voice_enabled,
    bool neural_vad_enabled,
    bool smart_turn_enabled,
    float vad_sensitivity,
    uint64_t silence_timeout_ms
);

/* Transitions Idle -> Recording with active-app context and language mode (Push-to-Talk). */
bool localmoco_session_start(
    LocalmocoSessionHandle *handle,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    uint8_t lang_mode
);

/* Transitions Idle -> Recording in Hands-Free mode (2x Right Cmd) with end-of-turn detection. */
bool localmoco_session_start_hands_free(
    LocalmocoSessionHandle *handle,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    uint8_t lang_mode
);

/* Feeds 16 kHz mono float32 PCM samples through FrameChunker -> DictationSession
 * (AudioEnhancer -> VadEngine -> TurnDetector -> TranscriptionEngine). */
bool localmoco_session_push_audio(
    LocalmocoSessionHandle *handle,
    const float *samples,
    size_t len
);

/* Feeds 16 kHz mono float32 PCM samples and reports Hands-Free turn-completion status.
 * Stops at the first Complete turn frame and writes consumed sample count into `*out_consumed_samples`. */
bool localmoco_session_push_audio_with_turn(
    LocalmocoSessionHandle *handle,
    const float *samples,
    size_t len,
    bool *out_turn_complete,
    float *out_turn_probability,
    size_t *out_consumed_samples
);

/* Transitions Recording -> Finalizing -> Idle and writes outputs.
 * `*out_cleaned` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_session_finish(
    LocalmocoSessionHandle *handle,
    char **out_cleaned,
    uint64_t *out_audio_ms,
    uint8_t *out_route
);

/* Cancels any active dictation and discards buffered audio. */
void localmoco_session_cancel(LocalmocoSessionHandle *handle);

/* Unloads resident ASR/cleanup models when the session is idle (<40 MB idle RAM).
 * Returns true if unloaded, false if handle is null or a dictation is currently active. */
bool localmoco_session_unload_idle(LocalmocoSessionHandle *handle);

/* Inspects local model cache status under `cache_dir` for `model_id`.
 * Writes file size into `*out_size_bytes` when non-null and status is INSTALLED. */
uint8_t localmoco_model_cache_status(
    const char *cache_dir,
    const char *model_id,
    uint64_t *out_size_bytes
);

/* Verifies `source_file_path` against `expected_sha256` (or the catalog pin) and atomically
 * installs it into `<cache_dir>/<model_id>/model.bin`.
 * On failure, writes an owned UTF-8 error message into `*out_error` (must be freed). */
bool localmoco_model_install_file(
    const char *cache_dir,
    const char *model_id,
    const char *source_file_path,
    const char *expected_sha256,
    char **out_error
);

/* Removes a cached model directory under `cache_dir`.
 * Writes whether a directory was removed into `*out_removed` when non-null.
 * On failure, writes an owned UTF-8 error message into `*out_error` (must be freed). */
bool localmoco_model_remove(
    const char *cache_dir,
    const char *model_id,
    bool *out_removed,
    char **out_error
);

/* Computes total bytes occupied by installed model weights under `cache_dir`.
 * Writes 0 on missing/empty cache and returns true; returns false and writes `*out_error`
 * (must be freed) when `cache_dir` is invalid or unreadable. */
bool localmoco_model_cache_total_bytes(
    const char *cache_dir,
    uint64_t *out_bytes,
    char **out_error
);

/* Runs a raw transcript through `localmoco-core`'s cleanup & privacy routing policy.
 * `*out_cleaned` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_cleanup_text(
    const char *raw_text,
    float confidence,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    uint8_t lang_mode,
    bool allow_cloud_boost,
    float cloud_threshold,
    char **out_cleaned,
    uint8_t *out_route
);

/* Extended cleanup entry point accepting optional `window_title` and newline-delimited
 * `vocabulary_hints` (either may be NULL). Exported under a distinct symbol so stale
 * static archives fail at link time instead of misinterpreting the ABI. */
bool localmoco_cleanup_text_v2(
    const char *raw_text,
    float confidence,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    const char *window_title,
    const char *vocabulary_hints,
    uint8_t lang_mode,
    bool allow_cloud_boost,
    float cloud_threshold,
    char **out_cleaned,
    uint8_t *out_route
);

/* Builds a model-specific rendered completion prompt for `model_id` using `localmoco-core`'s
 * empirically validated prompt adapters.
 * `*out_rendered_prompt` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_build_cleanup_prompt(
    const char *model_id,
    const char *raw_text,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    const char *window_title,
    const char *vocabulary_hints,
    uint8_t lang_mode,
    uint8_t *out_format,
    char **out_rendered_prompt
);

/* Strips only a recognized leading `<think>...</think>` reasoning envelope and outer whitespace
 * from a local LLM response, preserving any later literal `<think>` markup verbatim.
 * Returns true and writes `*out_cleaned` (must be freed) when non-empty; returns false (with
 * `*out_cleaned = NULL`) when input is null, empty after sanitization, or begins with an
 * unclosed leading `<think>` envelope so callers can fall back to deterministic rules. */
bool localmoco_sanitize_llm_output(
    const char *raw_output,
    char **out_cleaned
);

/* Reads authoritative active RAM, latency, and benchmark metrics for `model_id` from
 * `localmoco-core`'s built-in catalog. When metrics are absent, `*out_metric_source` is set to
 * `LOCALMOCO_METRIC_SOURCE_NONE` and `*out_quality_label` is NULL. Any non-null `*out_quality_label`
 * must be freed with `localmoco_string_free`. */
bool localmoco_model_metrics(
    const char *model_id,
    uint32_t *out_active_ram_mb,
    uint32_t *out_typical_latency_ms,
    uint8_t *out_quality_score,
    uint8_t *out_speed_score,
    uint8_t *out_metric_source,
    char **out_quality_label
);

/* Returns ordered mirror-first download URLs (newline-delimited) and the pinned SHA-256 digest
 * for `model_id`. Returns true when the model is downloadable with a verified SHA-256 pin;
 * returns false for built-in, OS-managed, unknown, or multi-file bundle models.
 * Non-null strings written to `*out_urls_newline` and `*out_sha256` must be freed with
 * `localmoco_string_free`. */
bool localmoco_model_download_info(
    const char *model_id,
    char **out_urls_newline,
    char **out_sha256,
    uint32_t *out_size_mb
);

/* Returns true when `raw_text` qualifies for the `<1 ms` deterministic cleanup fast path and
 * can bypass the local cleanup LLM. */
bool localmoco_cleanup_should_bypass_llm(
    const char *raw_text,
    float confidence,
    uint8_t lang_mode
);

/* Builds a complete `POST /completion` JSON request body for a local `llama-server` worker
 * using `localmoco-core`'s model-specific prompt adapter, greedy decoding, prefix KV-cache
 * reuse (`cache_prompt: true`), and model-specific stop sequences.
 * `*out_json_body` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_build_llama_completion_request(
    const char *model_id,
    const char *raw_text,
    const char *app_id,
    const char *app_name,
    const char *surrounding_text,
    const char *window_title,
    const char *vocabulary_hints,
    uint8_t lang_mode,
    uint32_t max_tokens,
    char **out_json_body
);

/* Decodes raw SentencePiece token pieces (e.g. from Parakeet-Redux TDT) into normalized
 * UTF-8 text while stripping special control tokens.
 * `*out_text` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_decode_sentencepiece_pieces(
    const char *const *pieces,
    size_t count,
    char **out_text
);

/* Stitches transcripts produced from overlapping audio chunks by removing duplicated
 * boundary words.
 * `*out_text` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_merge_chunk_transcripts(
    const char *const *chunks,
    size_t count,
    char **out_text
);

/* Stitches transcripts produced from overlapping audio chunks while restricting boundary
 * deduplication strictly to the leading/trailing word counts emitted in the shared audio
 * overlap interval.
 * `*out_text` is an owned UTF-8 string that must be freed with `localmoco_string_free`. */
bool localmoco_merge_bounded_chunk_transcripts(
    const char *const *chunks,
    const size_t *head_overlap_words,
    const size_t *tail_overlap_words,
    size_t count,
    char **out_text
);

#ifdef __cplusplus
}
#endif

#endif /* LOCALMOCO_FFI_H */
