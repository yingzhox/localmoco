//! Thin C-ABI FFI boundary bridging `localmoco-core` to Swift (`apps/macos`) and future C#/WinUI (`apps/windows`).
//!
//! All `unsafe` code is isolated in this crate, wrapped in `std::panic::catch_unwind` at every
//! `extern "C"` boundary, and documented with `# Safety` and `// SAFETY:` invariants.

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;

use localmoco_core::{
    ActiveAppContext, AudioFormat, AudioFrame, AudioFrontendConfig, CleanupEngine, CleanupRequest,
    CleanupRoute, CompatibilityStatus, CoreError, DictationSession, EnergyVad, FrameChunker,
    HybridCleanupEngine, LanguagePreference, ModelInstallStatus, ModelStore, PrivacyPolicy,
    RuleBasedCleanupEngine, SilenceTimeoutTurnDetector, TranscriptChunk, TranscriptionEngine,
    TurnDecision, check_language_compatibility, find_model, merge_vocabulary_hints,
};

#[cfg(test)]
const LANG_ENGLISH: u8 = 0;
const LANG_AUTO_DETECT: u8 = 1;
const LANG_CODESWITCH_ZH_EN: u8 = 2;

const COMPAT_OK: u8 = 0;
const COMPAT_LIMITED: u8 = 1;
const COMPAT_INCOMPATIBLE: u8 = 2;

const ROUTE_LOCAL: u8 = 0;
const ROUTE_CLOUD_BOOST: u8 = 1;

const MODEL_MISSING: u8 = 0;
const MODEL_INSTALLED: u8 = 1;
const MODEL_CORRUPTED: u8 = 2;
const MODEL_BUILTIN: u8 = 3;
const MODEL_UNKNOWN: u8 = 255;

const DEFAULT_FRAME_MS: u32 = 30;

static CORE_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Placeholder streaming ASR adapter inside the FFI session until ONNX/CoreML ASR weights are linked.
#[derive(Debug, Default)]
struct BufferingStubAsr {
    voiced_ms: u64,
}

impl TranscriptionEngine for BufferingStubAsr {
    fn id(&self) -> &'static str {
        "ffi-stub-asr"
    }

    fn push_audio(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, CoreError> {
        self.voiced_ms = self.voiced_ms.saturating_add(frame.duration_ms());
        Ok(None)
    }

    fn finalize(&mut self) -> Result<TranscriptChunk, CoreError> {
        let text = if self.voiced_ms > 0 {
            format!(
                "Captured {} ms voiced audio via localmoco-core (ASR weights pending)",
                self.voiced_ms
            )
        } else {
            String::new()
        };
        Ok(TranscriptChunk {
            text,
            confidence: 0.95,
            is_final: true,
        })
    }

    fn reset(&mut self) {
        self.voiced_ms = 0;
    }
}

/// Opaque session handle owned by Rust and held by native shells across the FFI boundary.
#[derive(Debug)]
pub struct LocalmocoSessionHandle {
    session: DictationSession<BufferingStubAsr, HybridCleanupEngine<RuleBasedCleanupEngine>>,
    chunker: FrameChunker,
    frontend: AudioFrontendConfig,
}

impl LocalmocoSessionHandle {
    fn reset_audio(&mut self) {
        self.chunker = FrameChunker::new(default_sample_rate_hz(), DEFAULT_FRAME_MS);
    }
}

/// Returns the crate version string for Rust callers.
#[must_use]
pub const fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the expected PCM input sample rate in Hz (`16_000`).
#[must_use]
pub const fn default_sample_rate_hz() -> u32 {
    AudioFormat::asr_default().sample_rate_hz
}

fn decode_language_mode(mode: u8) -> LanguagePreference {
    match mode {
        LANG_AUTO_DETECT => LanguagePreference::AutoDetect,
        LANG_CODESWITCH_ZH_EN => LanguagePreference::CodeSwitch {
            primary: "zh".to_string(),
            secondary: vec!["en".to_string()],
        },
        _ => LanguagePreference::Single("en".to_string()),
    }
}

#[allow(unsafe_code)]
unsafe fn c_str_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` is a valid NUL-terminated C string for the duration of this call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    Some(cstr.to_string_lossy().into_owned())
}

#[allow(unsafe_code)]
unsafe fn c_str_to_path(ptr: *const c_char) -> Result<PathBuf, &'static str> {
    if ptr.is_null() {
        return Err("path is null");
    }
    // SAFETY: Caller guarantees `ptr` is a valid NUL-terminated C string for the duration of this call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let bytes = cstr.to_bytes();
    if bytes.is_empty() {
        return Err("path is empty");
    }
    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        Ok(PathBuf::from(OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        let text = cstr.to_str().map_err(|_| "path is not valid UTF-8")?;
        Ok(PathBuf::from(text))
    }
}

#[allow(unsafe_code)]
unsafe fn write_owned_c_string(out: *mut *mut c_char, value: &str) {
    if out.is_null() {
        return;
    }
    let sanitized = value.replace('\0', "");
    let ptr = CString::new(sanitized).map_or(ptr::null_mut(), CString::into_raw);
    // SAFETY: Caller guarantees `out` is a valid, aligned writable pointer.
    unsafe {
        *out = ptr;
    }
}

// =============================================================================
// C-ABI EXPORTS (all guarded with `catch_unwind` to prevent unwinding across FFI)
// =============================================================================

/// Returns a static NUL-terminated crate version string (caller must not free).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn localmoco_core_version() -> *const c_char {
    CORE_VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Returns the expected PCM sample rate in Hz (`16_000`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn localmoco_default_sample_rate_hz() -> u32 {
    default_sample_rate_hz()
}

/// Frees an owned UTF-8 C string previously allocated by `localmoco-ffi`.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned via an `out_*` parameter from this library,
/// and must not be freed more than once.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_string_free(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return;
        }
        // SAFETY: `ptr` was allocated by `CString::into_raw` inside `localmoco-ffi` and is freed once.
        drop(unsafe { CString::from_raw(ptr) });
    }));
}

/// Returns `true` when `bundle_id` is on `localmoco-core`'s default privacy blocklist.
///
/// # Safety
/// `bundle_id` must be null or a valid NUL-terminated C string for the duration of the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_is_app_blocked(bundle_id: *const c_char) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `bundle_id` is either null or a valid NUL-terminated C string.
        let Some(app_id) = (unsafe { c_str_to_string(bundle_id) }) else {
            return false;
        };
        PrivacyPolicy::default().is_app_blocked(&app_id)
    }))
    .unwrap_or(false)
}

/// Evaluates `model_id` compatibility against `lang_mode` using `localmoco-core`'s manifest.
///
/// # Safety
/// `model_id` must be null or a valid NUL-terminated C string. `out_reason`, when non-null,
/// must be a valid writable pointer; any non-null string written to it must be freed with
/// [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_check_model_compatibility(
    model_id: *const c_char,
    lang_mode: u8,
    out_reason: *mut *mut c_char,
) -> u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_reason.is_null() {
            // SAFETY: Caller guarantees `out_reason` is writable when non-null.
            unsafe {
                *out_reason = ptr::null_mut();
            }
        }

        // SAFETY: `model_id` is either null or a valid NUL-terminated C string.
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return COMPAT_INCOMPATIBLE;
        };
        let Some(descriptor) = find_model(&id) else {
            // SAFETY: `out_reason` is null-checked inside `write_owned_c_string`.
            unsafe {
                write_owned_c_string(out_reason, &format!("unknown model `{id}`"));
            }
            return COMPAT_INCOMPATIBLE;
        };

        let pref = decode_language_mode(lang_mode);
        match check_language_compatibility(descriptor, &pref) {
            CompatibilityStatus::Compatible => COMPAT_OK,
            CompatibilityStatus::Limited { reason } => {
                // SAFETY: `out_reason` is null-checked inside `write_owned_c_string`.
                unsafe {
                    write_owned_c_string(out_reason, &reason);
                }
                COMPAT_LIMITED
            }
            CompatibilityStatus::Incompatible { reason } => {
                // SAFETY: `out_reason` is null-checked inside `write_owned_c_string`.
                unsafe {
                    write_owned_c_string(out_reason, &reason);
                }
                COMPAT_INCOMPATIBLE
            }
        }
    }))
    .unwrap_or(COMPAT_INCOMPATIBLE)
}

/// Allocates a new opaque [`LocalmocoSessionHandle`] owned by the caller.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn localmoco_session_new() -> *mut LocalmocoSessionHandle {
    catch_unwind(AssertUnwindSafe(|| {
        let handle = LocalmocoSessionHandle {
            session: DictationSession::new(
                BufferingStubAsr::default(),
                HybridCleanupEngine::new(RuleBasedCleanupEngine),
                PrivacyPolicy::default(),
            )
            .with_vad_gating(true),
            chunker: FrameChunker::new(default_sample_rate_hz(), DEFAULT_FRAME_MS),
            frontend: AudioFrontendConfig::default(),
        };
        Box::into_raw(Box::new(handle))
    }))
    .unwrap_or(ptr::null_mut())
}

/// Frees a [`LocalmocoSessionHandle`] created by [`localmoco_session_new`].
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`localmoco_session_new`] that is not
/// concurrently accessed and has not already been freed.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_free(handle: *mut LocalmocoSessionHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` was created via `Box::into_raw` in `localmoco_session_new` and is freed once.
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Configures the Stage-0 audio frontend parameters on an idle session handle.
///
/// Immediately updates `EnergyVad` sensitivity and `SilenceTimeoutTurnDetector` timeout, and
/// records the user's Clear Voice / Neural VAD / Smart Turn preferences for the ONNX backend.
/// Returns `false` if `handle` is null, `vad_sensitivity` is non-finite, or a session is active.
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_configure_frontend(
    handle: *mut LocalmocoSessionHandle,
    clear_voice_enabled: bool,
    neural_vad_enabled: bool,
    smart_turn_enabled: bool,
    vad_sensitivity: f32,
    silence_timeout_ms: u64,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed on one thread.
        let Some(state) = (unsafe { handle.as_mut() }) else {
            return false;
        };
        if state.session.state() != localmoco_core::SessionState::Idle
            || !vad_sensitivity.is_finite()
        {
            return false;
        }
        let clamped_sensitivity = vad_sensitivity.clamp(0.0, 1.0);
        state.frontend.clear_voice_enabled = clear_voice_enabled;
        state.frontend.neural_vad_enabled = neural_vad_enabled;
        state.frontend.smart_turn_enabled = smart_turn_enabled;
        state.frontend.vad_sensitivity = clamped_sensitivity;
        state.frontend.silence_timeout_ms = silence_timeout_ms;
        state
            .session
            .set_vad(EnergyVad::new(clamped_sensitivity, 6));
        state
            .session
            .set_turn_detector(SilenceTimeoutTurnDetector::new(
                silence_timeout_ms,
                SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS,
            ));
        true
    }))
    .unwrap_or(false)
}

/// Transitions `Idle -> Recording` on the given session handle (Push-to-Talk mode).
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// String pointers must each be null or valid NUL-terminated C strings.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_start(
    handle: *mut LocalmocoSessionHandle,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    lang_mode: u8,
) -> bool {
    // SAFETY: Caller guarantees pointer invariants matching `start_session_internal`.
    unsafe { start_session_internal(handle, app_id, app_name, surrounding_text, lang_mode, false) }
}

/// Transitions `Idle -> Recording` in Hands-Free mode (`2× Right ⌘`) with end-of-turn detection.
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// String pointers must each be null or valid NUL-terminated C strings.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_start_hands_free(
    handle: *mut LocalmocoSessionHandle,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    lang_mode: u8,
) -> bool {
    // SAFETY: Caller guarantees pointer invariants matching `start_session_internal`.
    unsafe { start_session_internal(handle, app_id, app_name, surrounding_text, lang_mode, true) }
}

#[allow(unsafe_code)]
unsafe fn start_session_internal(
    handle: *mut LocalmocoSessionHandle,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    lang_mode: u8,
    hands_free: bool,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed on one thread.
        let Some(state) = (unsafe { handle.as_mut() }) else {
            return false;
        };

        // SAFETY: String pointers are null-checked inside `c_str_to_string`.
        let context = ActiveAppContext {
            app_id: unsafe { c_str_to_string(app_id) }.unwrap_or_default(),
            app_name: unsafe { c_str_to_string(app_name) }.unwrap_or_default(),
            surrounding_text: unsafe { c_str_to_string(surrounding_text) },
            vocabulary_hints: Vec::new(),
        };

        state.reset_audio();
        state.session.set_language(decode_language_mode(lang_mode));
        if hands_free {
            state.session.start_hands_free(context).is_ok()
        } else {
            state.session.start(context).is_ok()
        }
    }))
    .unwrap_or(false)
}

/// Ingests 16 kHz mono float32 PCM samples through `FrameChunker -> DictationSession`
/// (Stage-0 `AudioEnhancer -> VadEngine -> TurnDetector -> TranscriptionEngine`).
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// When `len > 0`, `samples` must be non-null, aligned to `align_of::<f32>()`, point to `len`
/// readable initialized `f32` values, and satisfy `len * size_of::<f32>() <= isize::MAX`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_push_audio(
    handle: *mut LocalmocoSessionHandle,
    samples: *const f32,
    len: usize,
) -> bool {
    // SAFETY: Caller guarantees pointer invariants matching `localmoco_session_push_audio_with_turn`.
    unsafe {
        localmoco_session_push_audio_with_turn(
            handle,
            samples,
            len,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Ingests 16 kHz mono float32 PCM samples and reports Hands-Free turn-completion status.
///
/// Stops forwarding at the first `TurnDecision::Complete` frame so post-boundary speech is
/// neither sent to ASR nor buffered inside the chunker, and writes the exact consumed sample
/// count into `*out_consumed_samples` so the caller can retain the remainder for the next turn.
/// Always initializes `*out_turn_complete = false`, `*out_turn_probability = 0.0`, and
/// `*out_consumed_samples = 0` when non-null.
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// When `len > 0`, `samples` must be non-null, aligned to `align_of::<f32>()`, point to `len`
/// readable initialized `f32` values, and satisfy `len * size_of::<f32>() <= isize::MAX`.
/// Any non-null output pointer must be valid and writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_push_audio_with_turn(
    handle: *mut LocalmocoSessionHandle,
    samples: *const f32,
    len: usize,
    out_turn_complete: *mut bool,
    out_turn_probability: *mut f32,
    out_consumed_samples: *mut usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_turn_complete.is_null() {
            // SAFETY: Caller guarantees `out_turn_complete` is writable when non-null.
            unsafe {
                *out_turn_complete = false;
            }
        }
        if !out_turn_probability.is_null() {
            // SAFETY: Caller guarantees `out_turn_probability` is writable when non-null.
            unsafe {
                *out_turn_probability = 0.0;
            }
        }
        if !out_consumed_samples.is_null() {
            // SAFETY: Caller guarantees `out_consumed_samples` is writable when non-null.
            unsafe {
                *out_consumed_samples = 0;
            }
        }

        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed.
        let Some(state) = (unsafe { handle.as_mut() }) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        if samples.is_null() {
            return false;
        }

        let mut turn_complete = false;
        let mut latest_prob = 0.0_f32;
        let mut offset = 0usize;
        // SAFETY: Caller guarantees `samples` is properly aligned and readable for `len` `f32` elements.
        let slice = unsafe { std::slice::from_raw_parts(samples, len) };
        while offset < slice.len() {
            let (maybe_frame, consumed) = state.chunker.push_until_frame(&slice[offset..]);
            offset = offset.saturating_add(consumed);
            let Some(frame) = maybe_frame else {
                break;
            };
            let Ok(step) = state.session.push_audio_step(&frame) else {
                return false;
            };
            if let Some(decision) = step.turn_decision {
                latest_prob = decision.completion_probability();
                if matches!(decision, TurnDecision::Complete { .. }) {
                    turn_complete = true;
                    break;
                }
            }
        }

        if !out_turn_complete.is_null() {
            // SAFETY: Caller guarantees `out_turn_complete` is writable when non-null.
            unsafe {
                *out_turn_complete = turn_complete;
            }
        }
        if !out_turn_probability.is_null() {
            // SAFETY: Caller guarantees `out_turn_probability` is writable when non-null.
            unsafe {
                *out_turn_probability = latest_prob;
            }
        }
        if !out_consumed_samples.is_null() {
            // SAFETY: Caller guarantees `out_consumed_samples` is writable when non-null.
            unsafe {
                *out_consumed_samples = offset;
            }
        }
        true
    }))
    .unwrap_or(false)
}

/// Flushes tail audio, finalizes the session, and writes cleaned text, duration, and route.
///
/// Always initializes `*out_cleaned = NULL` before returning `false` on error.
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// Any non-null output pointer must be valid and writable; any non-null string written to
/// `out_cleaned` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_finish(
    handle: *mut LocalmocoSessionHandle,
    out_cleaned: *mut *mut c_char,
    out_audio_ms: *mut u64,
    out_route: *mut u8,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_cleaned.is_null() {
            // SAFETY: Caller guarantees `out_cleaned` is writable when non-null.
            unsafe {
                *out_cleaned = ptr::null_mut();
            }
        }

        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed.
        let Some(state) = (unsafe { handle.as_mut() }) else {
            return false;
        };

        if let Some(tail) = state.chunker.flush()
            && state.session.push_audio(&tail).is_err()
        {
            state.session.cancel();
            return false;
        }

        let Ok(output) = state.session.finish() else {
            return false;
        };

        // SAFETY: Output pointers are null-checked before dereferencing.
        unsafe {
            write_owned_c_string(out_cleaned, &output.cleaned_text);
            if !out_audio_ms.is_null() {
                *out_audio_ms = output.audio_duration_ms;
            }
            if !out_route.is_null() {
                *out_route = match output.cleanup_route {
                    CleanupRoute::Local => ROUTE_LOCAL,
                    CleanupRoute::CloudBoost => ROUTE_CLOUD_BOOST,
                };
            }
        }
        true
    }))
    .unwrap_or(false)
}

/// Cancels an active dictation and discards buffered audio.
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_cancel(handle: *mut LocalmocoSessionHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed.
        if let Some(state) = unsafe { handle.as_mut() } {
            state.reset_audio();
            state.session.cancel();
        }
    }));
}

/// Unloads resident ASR and cleanup models when the session is idle (`<40 MB` idle RAM target).
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_unload_idle(
    handle: *mut LocalmocoSessionHandle,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` is valid and exclusively accessed.
        let Some(state) = (unsafe { handle.as_mut() }) else {
            return false;
        };
        state.session.unload_idle_models()
    }))
    .unwrap_or(false)
}

/// Inspects local model cache status under `cache_dir` for `model_id`.
///
/// # Safety
/// `cache_dir` and `model_id` must be null or valid NUL-terminated C strings.
/// `out_size_bytes`, when non-null, must be a valid writable pointer.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_cache_status(
    cache_dir: *const c_char,
    model_id: *const c_char,
    out_size_bytes: *mut u64,
) -> u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_size_bytes.is_null() {
            // SAFETY: Caller guarantees `out_size_bytes` is writable when non-null.
            unsafe {
                *out_size_bytes = 0;
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_path` / `c_str_to_string`.
        let Ok(dir) = (unsafe { c_str_to_path(cache_dir) }) else {
            return MODEL_UNKNOWN;
        };
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return MODEL_UNKNOWN;
        };
        let Some(descriptor) = find_model(&id) else {
            return MODEL_UNKNOWN;
        };

        let store = ModelStore::new(dir);
        match store.status(descriptor) {
            Ok(ModelInstallStatus::BuiltIn) => MODEL_BUILTIN,
            Ok(ModelInstallStatus::Missing) => MODEL_MISSING,
            Ok(ModelInstallStatus::Installed { size_bytes, .. }) => {
                if !out_size_bytes.is_null() {
                    // SAFETY: Caller guarantees `out_size_bytes` is writable when non-null.
                    unsafe {
                        *out_size_bytes = size_bytes;
                    }
                }
                MODEL_INSTALLED
            }
            Ok(ModelInstallStatus::Corrupted { .. }) => MODEL_CORRUPTED,
            Err(_) => MODEL_UNKNOWN,
        }
    }))
    .unwrap_or(MODEL_UNKNOWN)
}

/// Verifies `source_file_path` against `expected_sha256` (or the catalog pin) and atomically
/// installs it into `<cache_dir>/<model_id>/model.bin`.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// `out_error`, when non-null, must be a valid writable pointer; any non-null string written
/// to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_install_file(
    cache_dir: *const c_char,
    model_id: *const c_char,
    source_file_path: *const c_char,
    expected_sha256: *const c_char,
    out_error: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_error.is_null() {
            // SAFETY: Caller guarantees `out_error` is writable when non-null.
            unsafe {
                *out_error = ptr::null_mut();
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_path` / `c_str_to_string`.
        let dir = match unsafe { c_str_to_path(cache_dir) } {
            Ok(path) => path,
            Err(reason) => {
                unsafe { write_owned_c_string(out_error, &format!("invalid cache dir: {reason}")) };
                return false;
            }
        };
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            unsafe { write_owned_c_string(out_error, "model identifier is null") };
            return false;
        };
        let src = match unsafe { c_str_to_path(source_file_path) } {
            Ok(path) => path,
            Err(reason) => {
                unsafe {
                    write_owned_c_string(out_error, &format!("invalid source path: {reason}"));
                }
                return false;
            }
        };
        let Some(descriptor) = find_model(&id) else {
            unsafe { write_owned_c_string(out_error, &format!("unknown model `{id}`")) };
            return false;
        };
        let expected = unsafe { c_str_to_string(expected_sha256) };

        let store = ModelStore::new(dir);
        match store.install_from_file(descriptor, &src, expected.as_deref()) {
            Ok(_) => true,
            Err(err) => {
                // SAFETY: `out_error` is null-checked inside `write_owned_c_string`.
                unsafe {
                    write_owned_c_string(out_error, &err.to_string());
                }
                false
            }
        }
    }))
    .unwrap_or(false)
}

/// Removes a cached model directory under `cache_dir`.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// `out_removed` and `out_error`, when non-null, must be valid writable pointers; any non-null
/// string written to `out_error` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_remove(
    cache_dir: *const c_char,
    model_id: *const c_char,
    out_removed: *mut bool,
    out_error: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_removed.is_null() {
            // SAFETY: Caller guarantees `out_removed` is writable when non-null.
            unsafe {
                *out_removed = false;
            }
        }
        if !out_error.is_null() {
            // SAFETY: Caller guarantees `out_error` is writable when non-null.
            unsafe {
                *out_error = ptr::null_mut();
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_path` / `c_str_to_string`.
        let dir = match unsafe { c_str_to_path(cache_dir) } {
            Ok(path) => path,
            Err(reason) => {
                unsafe { write_owned_c_string(out_error, &format!("invalid cache dir: {reason}")) };
                return false;
            }
        };
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            unsafe { write_owned_c_string(out_error, "model identifier is null") };
            return false;
        };

        let store = ModelStore::new(dir);
        match store.remove(&id) {
            Ok(removed) => {
                if !out_removed.is_null() {
                    // SAFETY: Caller guarantees `out_removed` is writable when non-null.
                    unsafe {
                        *out_removed = removed;
                    }
                }
                true
            }
            Err(err) => {
                // SAFETY: `out_error` is null-checked inside `write_owned_c_string`.
                unsafe {
                    write_owned_c_string(out_error, &err.to_string());
                }
                false
            }
        }
    }))
    .unwrap_or(false)
}

/// Computes total bytes occupied by installed model weights under `cache_dir`.
///
/// Writes `0` on missing/empty cache and returns `true`; returns `false` and writes an owned
/// error string into `*out_error` when `cache_dir` is invalid or unreadable.
///
/// # Safety
/// `cache_dir` must be null or a valid NUL-terminated C string.
/// `out_bytes` and `out_error`, when non-null, must be valid writable pointers; any non-null
/// string written to `out_error` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_cache_total_bytes(
    cache_dir: *const c_char,
    out_bytes: *mut u64,
    out_error: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_bytes.is_null() {
            // SAFETY: Caller guarantees `out_bytes` is writable when non-null.
            unsafe {
                *out_bytes = 0;
            }
        }
        if !out_error.is_null() {
            // SAFETY: Caller guarantees `out_error` is writable when non-null.
            unsafe {
                *out_error = ptr::null_mut();
            }
        }

        // SAFETY: `cache_dir` is null-checked inside `c_str_to_path`.
        let dir = match unsafe { c_str_to_path(cache_dir) } {
            Ok(path) => path,
            Err(reason) => {
                unsafe { write_owned_c_string(out_error, &format!("invalid cache dir: {reason}")) };
                return false;
            }
        };

        match ModelStore::new(dir).try_total_cached_bytes() {
            Ok(total) => {
                if !out_bytes.is_null() {
                    // SAFETY: Caller guarantees `out_bytes` is writable when non-null.
                    unsafe {
                        *out_bytes = total;
                    }
                }
                true
            }
            Err(err) => {
                // SAFETY: `out_error` is null-checked inside `write_owned_c_string`.
                unsafe {
                    write_owned_c_string(out_error, &err.to_string());
                }
                false
            }
        }
    }))
    .unwrap_or(false)
}

/// Runs a raw transcript through `localmoco-core`'s cleanup engine and privacy routing policy.
///
/// Always initializes `*out_cleaned = NULL` before returning `false` on error.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// Any non-null output pointer must be valid and writable; any non-null string written to
/// `out_cleaned` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_cleanup_text(
    raw_text: *const c_char,
    confidence: f32,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    lang_mode: u8,
    allow_cloud_boost: bool,
    cloud_threshold: f32,
    out_cleaned: *mut *mut c_char,
    out_route: *mut u8,
) -> bool {
    // SAFETY: Caller guarantees all pointer invariants required by `localmoco_cleanup_text_v2`.
    unsafe {
        localmoco_cleanup_text_v2(
            raw_text,
            confidence,
            app_id,
            app_name,
            surrounding_text,
            ptr::null(),
            ptr::null(),
            lang_mode,
            allow_cloud_boost,
            cloud_threshold,
            out_cleaned,
            out_route,
        )
    }
}

/// Extended cleanup entry point accepting optional `window_title` and newline-delimited
/// `vocabulary_hints` (either may be null). Exported as a distinct symbol so stale static
/// archives fail at link time instead of silently mismatching the C ABI.
///
/// Always initializes `*out_cleaned = NULL` before returning `false` on error.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// Any non-null output pointer must be valid and writable; any non-null string written to
/// `out_cleaned` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_cleanup_text_v2(
    raw_text: *const c_char,
    confidence: f32,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    window_title: *const c_char,
    vocabulary_hints: *const c_char,
    lang_mode: u8,
    allow_cloud_boost: bool,
    cloud_threshold: f32,
    out_cleaned: *mut *mut c_char,
    out_route: *mut u8,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_cleaned.is_null() {
            // SAFETY: Caller guarantees `out_cleaned` is writable when non-null.
            unsafe {
                *out_cleaned = ptr::null_mut();
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_string`.
        let Some(raw) = (unsafe { c_str_to_string(raw_text) }) else {
            return false;
        };
        let custom_vocab: Vec<String> =
            if let Some(raw_hints) = unsafe { c_str_to_string(vocabulary_hints) } {
                raw_hints
                    .lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(ToOwned::to_owned)
                    .collect()
            } else {
                Vec::new()
            };
        let title = unsafe { c_str_to_string(window_title) };
        let merged_hints = merge_vocabulary_hints(&custom_vocab, title.as_deref());

        let context = ActiveAppContext {
            app_id: unsafe { c_str_to_string(app_id) }.unwrap_or_default(),
            app_name: unsafe { c_str_to_string(app_name) }.unwrap_or_default(),
            surrounding_text: unsafe { c_str_to_string(surrounding_text) },
            vocabulary_hints: merged_hints,
        };

        let policy = PrivacyPolicy {
            allow_cloud_boost,
            cloud_escalation_threshold: cloud_threshold.clamp(0.0, 1.0),
            ..PrivacyPolicy::default()
        };
        let route = if policy.should_escalate_to_cloud(&context.app_id, confidence) {
            CleanupRoute::CloudBoost
        } else {
            CleanupRoute::Local
        };
        let language = decode_language_mode(lang_mode);

        let engine = HybridCleanupEngine::new(RuleBasedCleanupEngine);
        let request = CleanupRequest {
            raw_text: &raw,
            confidence: confidence.clamp(0.0, 1.0),
            context: &context,
            language: &language,
            route,
        };

        let Ok(cleaned) = engine.clean(&request) else {
            return false;
        };

        // SAFETY: Output pointers are null-checked before dereferencing.
        unsafe {
            write_owned_c_string(out_cleaned, &cleaned);
            if !out_route.is_null() {
                *out_route = match route {
                    CleanupRoute::Local => ROUTE_LOCAL,
                    CleanupRoute::CloudBoost => ROUTE_CLOUD_BOOST,
                };
            }
        }
        true
    }))
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_expected_defaults() {
        assert_eq!(core_version(), "0.1.0");
        assert_eq!(default_sample_rate_hz(), 16_000);
        assert_eq!(localmoco_default_sample_rate_hz(), 16_000);
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_checks_privacy_blocklist_and_model_compatibility() {
        let ghostty = CString::new("com.mitchellh.ghostty").expect("cstring");
        let cursor = CString::new("com.todesktop.cursor").expect("cstring");
        unsafe {
            assert!(localmoco_is_app_blocked(ghostty.as_ptr()));
            assert!(!localmoco_is_app_blocked(cursor.as_ptr()));
            assert!(!localmoco_is_app_blocked(ptr::null()));
        }

        let moonshine = CString::new("moonshine-v2-en-onnx").expect("cstring");
        let qwen = CString::new("qwen3-asr-streaming").expect("cstring");
        let mut reason: *mut c_char = ptr::null_mut();

        unsafe {
            assert_eq!(
                localmoco_check_model_compatibility(
                    moonshine.as_ptr(),
                    LANG_CODESWITCH_ZH_EN,
                    &raw mut reason
                ),
                COMPAT_INCOMPATIBLE
            );
            assert!(!reason.is_null());
            localmoco_string_free(reason);

            reason = ptr::null_mut();
            assert_eq!(
                localmoco_check_model_compatibility(
                    qwen.as_ptr(),
                    LANG_CODESWITCH_ZH_EN,
                    &raw mut reason
                ),
                COMPAT_OK
            );
            assert!(reason.is_null());
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_session_lifecycle_round_trip() {
        let handle = localmoco_session_new();
        assert!(!handle.is_null());

        let app_id = CString::new("com.todesktop.cursor").expect("cstring");
        let app_name = CString::new("Cursor").expect("cstring");
        let voiced = vec![0.25_f32; 1_600]; // 100 ms @ 16 kHz

        let mut cleaned_ptr: *mut c_char = ptr::null_mut();
        let mut audio_ms: u64 = 0;
        let mut route: u8 = 99;

        unsafe {
            // Finishing before starting returns false and leaves `cleaned_ptr` null.
            assert!(!localmoco_session_finish(
                handle,
                &raw mut cleaned_ptr,
                &raw mut audio_ms,
                &raw mut route
            ));
            assert!(cleaned_ptr.is_null());

            assert!(localmoco_session_start(
                handle,
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                LANG_ENGLISH
            ));
            assert!(localmoco_session_push_audio(
                handle,
                voiced.as_ptr(),
                voiced.len()
            ));
            assert!(localmoco_session_finish(
                handle,
                &raw mut cleaned_ptr,
                &raw mut audio_ms,
                &raw mut route
            ));
            assert_eq!(audio_ms, 100);
            assert_eq!(route, ROUTE_LOCAL);
            assert!(!cleaned_ptr.is_null());
            let cleaned = CStr::from_ptr(cleaned_ptr).to_string_lossy().into_owned();
            assert!(cleaned.contains("100 ms"));
            localmoco_string_free(cleaned_ptr);

            // Cancel after starting resets cleanly.
            assert!(localmoco_session_start(
                handle,
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                LANG_ENGLISH
            ));
            localmoco_session_cancel(handle);
            localmoco_session_free(handle);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_cleanup_text_strips_fillers_applies_vocab_and_enforces_privacy_blocklist() {
        let raw = CString::new("  uh,  open settings view in uniffi  ").expect("cstring");
        let ghostty = CString::new("com.mitchellh.ghostty").expect("cstring");
        let ghostty_name = CString::new("Ghostty").expect("cstring");
        let window_title =
            CString::new("SettingsView.swift — localmoco — Cursor").expect("cstring");
        let vocab = CString::new("Localmoco\nUniFFI\n").expect("cstring");
        let mut cleaned_ptr: *mut c_char = ptr::null_mut();
        let mut route: u8 = 99;

        unsafe {
            assert!(localmoco_cleanup_text_v2(
                raw.as_ptr(),
                0.50,
                ghostty.as_ptr(),
                ghostty_name.as_ptr(),
                ptr::null(),
                window_title.as_ptr(),
                vocab.as_ptr(),
                LANG_ENGLISH,
                true,
                0.80,
                &raw mut cleaned_ptr,
                &raw mut route,
            ));
            assert_eq!(route, ROUTE_LOCAL);
            assert!(!cleaned_ptr.is_null());
            let cleaned = CStr::from_ptr(cleaned_ptr).to_string_lossy().into_owned();
            assert_eq!(cleaned, "open SettingsView in UniFFI");
            localmoco_string_free(cleaned_ptr);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_model_cache_status_and_idle_unload() {
        let handle = localmoco_session_new();
        assert!(!handle.is_null());

        let dir = std::env::temp_dir().join(format!("localmoco-ffi-cache-{}", std::process::id()));
        let dir_cstr = CString::new(dir.to_string_lossy().as_ref()).expect("dir cstr");
        let rules_cstr = CString::new("rules-only").expect("rules");
        let parakeet_cstr = CString::new("parakeet-redux-coreml").expect("parakeet");
        let unknown_cstr = CString::new("nonexistent-model").expect("unknown");
        let mut size_bytes: u64 = 999;

        unsafe {
            assert!(localmoco_session_unload_idle(handle));
            assert_eq!(
                localmoco_model_cache_status(
                    dir_cstr.as_ptr(),
                    rules_cstr.as_ptr(),
                    &raw mut size_bytes
                ),
                MODEL_BUILTIN
            );
            assert_eq!(size_bytes, 0);
            assert_eq!(
                localmoco_model_cache_status(
                    dir_cstr.as_ptr(),
                    parakeet_cstr.as_ptr(),
                    &raw mut size_bytes
                ),
                MODEL_MISSING
            );
            assert_eq!(
                localmoco_model_cache_status(
                    dir_cstr.as_ptr(),
                    unknown_cstr.as_ptr(),
                    &raw mut size_bytes
                ),
                MODEL_UNKNOWN
            );
            localmoco_session_free(handle);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_model_install_total_bytes_and_remove_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "localmoco-ffi-install-roundtrip-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let payload = b"synthetic-moonshine-tiny-weights";
        let digest = localmoco_core::sha256_hex(payload);
        let src_path = dir.join("download.bin");
        std::fs::write(&src_path, payload).expect("write src");

        let dir_cstr = CString::new(dir.to_string_lossy().as_ref()).expect("dir cstr");
        let model_cstr = CString::new("moonshine-streaming-tiny-en").expect("model cstr");
        let src_cstr = CString::new(src_path.to_string_lossy().as_ref()).expect("src cstr");
        let digest_cstr = CString::new(digest).expect("digest cstr");

        let empty_cstr = CString::new("").expect("empty");
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let mut size_bytes: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut removed = false;

        unsafe {
            // Empty cache_dir must be rejected before any filesystem mutation.
            assert!(!localmoco_model_install_file(
                empty_cstr.as_ptr(),
                model_cstr.as_ptr(),
                src_cstr.as_ptr(),
                digest_cstr.as_ptr(),
                &raw mut err_ptr,
            ));
            assert!(!err_ptr.is_null());
            localmoco_string_free(err_ptr);
            err_ptr = ptr::null_mut();

            assert!(!localmoco_model_remove(
                empty_cstr.as_ptr(),
                model_cstr.as_ptr(),
                &raw mut removed,
                &raw mut err_ptr,
            ));
            assert!(!err_ptr.is_null());
            localmoco_string_free(err_ptr);
            err_ptr = ptr::null_mut();

            assert!(localmoco_model_install_file(
                dir_cstr.as_ptr(),
                model_cstr.as_ptr(),
                src_cstr.as_ptr(),
                digest_cstr.as_ptr(),
                &raw mut err_ptr,
            ));
            assert!(err_ptr.is_null());

            assert_eq!(
                localmoco_model_cache_status(
                    dir_cstr.as_ptr(),
                    model_cstr.as_ptr(),
                    &raw mut size_bytes,
                ),
                MODEL_INSTALLED
            );
            assert_eq!(size_bytes, payload.len() as u64);
            assert!(localmoco_model_cache_total_bytes(
                dir_cstr.as_ptr(),
                &raw mut total_bytes,
                &raw mut err_ptr,
            ));
            assert!(err_ptr.is_null());
            assert_eq!(total_bytes, payload.len() as u64);

            assert!(localmoco_model_remove(
                dir_cstr.as_ptr(),
                model_cstr.as_ptr(),
                &raw mut removed,
                &raw mut err_ptr,
            ));
            assert!(removed);
            assert!(err_ptr.is_null());
            assert!(localmoco_model_cache_total_bytes(
                dir_cstr.as_ptr(),
                &raw mut total_bytes,
                &raw mut err_ptr,
            ));
            assert!(err_ptr.is_null());
            assert_eq!(total_bytes, 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_stage0_frontend_config_and_hands_free_turn_detection() {
        let handle = localmoco_session_new();
        assert!(!handle.is_null());

        let app_id = CString::new("com.todesktop.cursor").expect("cstring");
        let app_name = CString::new("Cursor").expect("cstring");
        let speech = vec![0.25_f32; 4_800]; // 300 ms voiced
        let short_silence = vec![0.0_f32; 3_200]; // 200 ms silence
        let full_silence = vec![0.0_f32; 9_600]; // 600 ms silence
        let mut turn_complete = true;
        let mut turn_prob = -1.0_f32;
        let mut consumed = 0usize;

        unsafe {
            assert!(!localmoco_session_configure_frontend(
                handle,
                true,
                true,
                true,
                f32::NAN,
                600,
            ));
            assert!(localmoco_session_configure_frontend(
                handle, true, true, true, 0.75, 600,
            ));
            assert!(localmoco_session_start_hands_free(
                handle,
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                LANG_ENGLISH,
            ));
            // Configuring while active must fail cleanly.
            assert!(!localmoco_session_configure_frontend(
                handle, false, false, false, 0.5, 1_200,
            ));
            assert!(localmoco_session_push_audio_with_turn(
                handle,
                speech.as_ptr(),
                speech.len(),
                &raw mut turn_complete,
                &raw mut turn_prob,
                &raw mut consumed,
            ));
            assert!(!turn_complete);
            assert_eq!(consumed, speech.len());

            assert!(localmoco_session_push_audio_with_turn(
                handle,
                short_silence.as_ptr(),
                short_silence.len(),
                &raw mut turn_complete,
                &raw mut turn_prob,
                &raw mut consumed,
            ));
            assert!(!turn_complete);
            assert_eq!(consumed, short_silence.len());

            // Batch containing completing silence + next-turn speech + short pause must stop
            // at the completion boundary without forwarding or buffering post-turn audio.
            let mut combined = full_silence;
            combined.extend_from_slice(&speech);
            combined.extend_from_slice(&short_silence);
            assert!(localmoco_session_push_audio_with_turn(
                handle,
                combined.as_ptr(),
                combined.len(),
                &raw mut turn_complete,
                &raw mut turn_prob,
                &raw mut consumed,
            ));
            assert!(turn_complete);
            assert!((turn_prob - 1.0).abs() < f32::EPSILON);
            assert!(consumed < combined.len());

            let mut cleaned_ptr: *mut c_char = ptr::null_mut();
            let mut audio_ms: u64 = 0;
            let mut route: u8 = 99;
            assert!(localmoco_session_finish(
                handle,
                &raw mut cleaned_ptr,
                &raw mut audio_ms,
                &raw mut route,
            ));
            // 300 ms speech + 6*30 ms hangover = 480 ms (excludes the trailing 300 ms next-turn speech).
            assert_eq!(audio_ms, 480);
            if !cleaned_ptr.is_null() {
                localmoco_string_free(cleaned_ptr);
            }

            localmoco_session_free(handle);
        }
    }
}
