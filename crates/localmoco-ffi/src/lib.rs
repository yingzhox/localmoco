//! Thin C-ABI FFI boundary bridging `localmoco-core` to Swift (`apps/macos`) and future C#/WinUI (`apps/windows`).
//!
//! All `unsafe` code is isolated in this crate, wrapped in `std::panic::catch_unwind` at every
//! `extern "C"` boundary, and documented with `# Safety` and `// SAFETY:` invariants.

mod ort_loader;

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;

use localmoco_core::{
    ActiveAppContext, AudioFormat, AudioFrame, AudioFrontendConfig, BoundedChunkTranscript,
    CleanupEngine, CleanupPromptFormat, CleanupRequest, CleanupRoute, CompatibilityStatus,
    CoreError, DictationSession, EnergyVad, FrameChunker, HybridCleanupEngine, LanguagePreference,
    MetricSource, ModelInstallStatus, ModelStore, PassthroughEnhancer, PrivacyPolicy,
    RuleBasedCleanupEngine, SilenceTimeoutTurnDetector, SileroVadOnnx, SmartTurnOnnx,
    TranscriptChunk, TranscriptionEngine, TurnDecision, TurnDetector, TurnEvaluationInput,
    VadEngine, VadState, build_cleanup_prompt_for_model, build_llama_completion_payload,
    check_language_compatibility, decode_sentencepiece_pieces, find_model,
    merge_bounded_chunk_transcripts, merge_chunk_transcripts, merge_vocabulary_hints,
    sanitize_llm_cleanup_output, should_use_cleanup_fast_path,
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

const PROMPT_FLOWSCRIBE: u8 = 0;
const PROMPT_SPOKENLY: u8 = 1;
const PROMPT_S1_MINI: u8 = 2;
const PROMPT_PLAIN_CHAT: u8 = 3;
const PROMPT_STRUCTURED_JSON: u8 = 4;
const PROMPT_GEMMA_TURN: u8 = 5;

const METRIC_SOURCE_MEASURED: u8 = 0;
const METRIC_SOURCE_REFERENCE: u8 = 1;
const METRIC_SOURCE_BASELINE: u8 = 2;
const METRIC_SOURCE_NONE: u8 = 255;

/// Default frame duration for energy VAD (`480` samples @ 16 kHz).
const DEFAULT_FRAME_MS: u32 = 30;
/// Exact frame duration for Silero VAD v6 (`512` samples @ 16 kHz) so every frame is classified
/// immediately without sub-window buffering delay.
const SILERO_FRAME_MS: u32 = 32;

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

#[derive(Debug)]
enum FfiVad {
    Energy(EnergyVad),
    Silero {
        onnx: Box<SileroVadOnnx<ort_loader::DynamicOrtSession>>,
        fallback: EnergyVad,
        failed: bool,
    },
}

impl VadEngine for FfiVad {
    fn warmup(&mut self) -> Result<(), CoreError> {
        match self {
            Self::Energy(v) => v.warmup(),
            Self::Silero { onnx, failed, .. } => {
                if *failed {
                    return Ok(());
                }
                if onnx.warmup().is_err() {
                    *failed = true;
                }
                Ok(())
            }
        }
    }

    fn unload(&mut self) {
        match self {
            Self::Energy(v) => v.unload(),
            Self::Silero {
                onnx,
                fallback,
                failed,
            } => {
                onnx.unload();
                fallback.unload();
                *failed = false;
            }
        }
    }

    fn in_hangover(&self) -> bool {
        match self {
            Self::Energy(v) => v.in_hangover(),
            Self::Silero {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    fallback.in_hangover()
                } else {
                    onnx.in_hangover()
                }
            }
        }
    }

    fn classify(&mut self, frame: &AudioFrame) -> VadState {
        match self {
            Self::Energy(v) => v.classify(frame),
            Self::Silero {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    return fallback.classify(frame);
                }
                if let Ok(state) = onnx.classify_checked(frame) {
                    state
                } else {
                    *failed = true;
                    fallback.reset();
                    fallback.classify(frame)
                }
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Energy(v) => v.reset(),
            Self::Silero {
                onnx,
                fallback,
                failed,
            } => {
                onnx.reset();
                fallback.reset();
                *failed = false;
            }
        }
    }
}

#[derive(Debug)]
enum FfiTurnDetector {
    Silence(SilenceTimeoutTurnDetector),
    SmartTurn {
        onnx: Box<SmartTurnOnnx<ort_loader::DynamicOrtSession>>,
        fallback: SilenceTimeoutTurnDetector,
        failed: bool,
    },
}

impl TurnDetector for FfiTurnDetector {
    fn id(&self) -> &'static str {
        match self {
            Self::Silence(d) => d.id(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    fallback.id()
                } else {
                    onnx.id()
                }
            }
        }
    }

    fn warmup(&mut self) -> Result<(), CoreError> {
        match self {
            Self::Silence(d) => d.warmup(),
            Self::SmartTurn { onnx, failed, .. } => {
                if *failed {
                    return Ok(());
                }
                if onnx.warmup().is_err() {
                    *failed = true;
                }
                Ok(())
            }
        }
    }

    fn unload(&mut self) {
        match self {
            Self::Silence(d) => d.unload(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                onnx.unload();
                fallback.unload();
                *failed = false;
            }
        }
    }

    fn needs_audio_window(&self) -> bool {
        match self {
            Self::Silence(d) => d.needs_audio_window(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    fallback.needs_audio_window()
                } else {
                    onnx.needs_audio_window()
                }
            }
        }
    }

    fn min_pause_ms(&self) -> u64 {
        match self {
            Self::Silence(d) => d.min_pause_ms(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    fallback.min_pause_ms()
                } else {
                    onnx.min_pause_ms()
                }
            }
        }
    }

    fn eval_interval_ms(&self) -> u64 {
        match self {
            Self::Silence(d) => d.eval_interval_ms(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    fallback.eval_interval_ms()
                } else {
                    onnx.eval_interval_ms()
                }
            }
        }
    }

    fn evaluate(&mut self, input: &TurnEvaluationInput<'_>) -> Result<TurnDecision, CoreError> {
        match self {
            Self::Silence(d) => d.evaluate(input),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                if *failed {
                    return fallback.evaluate(input);
                }
                if let Ok(decision) = onnx.evaluate(input) {
                    Ok(decision)
                } else {
                    *failed = true;
                    fallback.reset();
                    fallback.evaluate(input)
                }
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Silence(d) => d.reset(),
            Self::SmartTurn {
                onnx,
                fallback,
                failed,
            } => {
                onnx.reset();
                fallback.reset();
                *failed = false;
            }
        }
    }
}

/// Opaque session handle owned by Rust and held by native shells across the FFI boundary.
#[derive(Debug)]
pub struct LocalmocoSessionHandle {
    session: DictationSession<
        BufferingStubAsr,
        HybridCleanupEngine<RuleBasedCleanupEngine>,
        PassthroughEnhancer,
        FfiVad,
        FfiTurnDetector,
    >,
    chunker: FrameChunker,
    frame_ms: u32,
    frontend: AudioFrontendConfig,
}

impl LocalmocoSessionHandle {
    fn reset_audio(&mut self) {
        self.chunker = FrameChunker::new(default_sample_rate_hz(), self.frame_ms);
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
            .with_vad(FfiVad::Energy(EnergyVad::default()))
            .with_turn_detector(FfiTurnDetector::Silence(
                SilenceTimeoutTurnDetector::default(),
            ))
            .with_vad_gating(true),
            chunker: FrameChunker::new(default_sample_rate_hz(), DEFAULT_FRAME_MS),
            frame_ms: DEFAULT_FRAME_MS,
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

/// Returns `true` when `libonnxruntime` is dynamically available on this machine for live
/// Stage-0 ONNX frontends (`silero-vad-v6`, `smart-turn-v3`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn localmoco_onnx_runtime_available() -> bool {
    catch_unwind(AssertUnwindSafe(ort_loader::is_available)).unwrap_or(false)
}

/// Configures the Stage-0 audio frontend parameters on an idle session handle and, when
/// `cache_dir` is provided and `libonnxruntime` is available, binds verified cached
/// `silero-vad-v6` and `smart-turn-v3` ONNX models (falling back cleanly to `EnergyVad` and
/// `SilenceTimeoutTurnDetector` when weights or ONNX Runtime are absent).
///
/// # Safety
/// `handle` must be null or a live, exclusively accessed [`LocalmocoSessionHandle`].
/// `cache_dir` must be null or a valid NUL-terminated UTF-8 path string.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_session_configure_frontend_v2(
    handle: *mut LocalmocoSessionHandle,
    cache_dir: *const c_char,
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

        // SAFETY: `cache_dir` is null-checked inside `c_str_to_path`.
        let store = unsafe { c_str_to_path(cache_dir) }
            .ok()
            .map(ModelStore::new);
        let ort_ready = (neural_vad_enabled || smart_turn_enabled) && ort_loader::is_available();

        let installed_silero = if neural_vad_enabled && ort_ready {
            store.as_ref().and_then(|s| {
                let desc = find_model("silero-vad-v6")?;
                match s.status(desc) {
                    Ok(ModelInstallStatus::Installed { path, .. }) => Some(path),
                    _ => None,
                }
            })
        } else {
            None
        };

        if let Some(model_path) = installed_silero {
            state.frame_ms = SILERO_FRAME_MS;
            state.reset_audio();
            state.session.set_vad(FfiVad::Silero {
                onnx: Box::new(SileroVadOnnx::lazy(
                    move || ort_loader::DynamicOrtSession::from_file(&model_path, 2),
                    clamped_sensitivity,
                )),
                fallback: EnergyVad::new(clamped_sensitivity, 6),
                failed: false,
            });
        } else {
            state.frame_ms = DEFAULT_FRAME_MS;
            state.reset_audio();
            state
                .session
                .set_vad(FfiVad::Energy(EnergyVad::new(clamped_sensitivity, 6)));
        }

        let installed_smart_turn = if smart_turn_enabled && ort_ready {
            store.as_ref().and_then(|s| {
                let desc = find_model("smart-turn-v3")?;
                match s.status(desc) {
                    Ok(ModelInstallStatus::Installed { path, .. }) => Some(path),
                    _ => None,
                }
            })
        } else {
            None
        };

        if let Some(model_path) = installed_smart_turn {
            state.session.set_turn_detector(FfiTurnDetector::SmartTurn {
                onnx: Box::new(SmartTurnOnnx::lazy(
                    move || ort_loader::DynamicOrtSession::from_file(&model_path, 2),
                    silence_timeout_ms,
                )),
                fallback: SilenceTimeoutTurnDetector::new(
                    silence_timeout_ms,
                    SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS,
                ),
                failed: false,
            });
        } else {
            state.session.set_turn_detector(FfiTurnDetector::Silence(
                SilenceTimeoutTurnDetector::new(
                    silence_timeout_ms,
                    SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS,
                ),
            ));
        }

        true
    }))
    .unwrap_or(false)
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
        state.frame_ms = DEFAULT_FRAME_MS;
        state.reset_audio();
        state
            .session
            .set_vad(FfiVad::Energy(EnergyVad::new(clamped_sensitivity, 6)));
        state
            .session
            .set_turn_detector(FfiTurnDetector::Silence(SilenceTimeoutTurnDetector::new(
                silence_timeout_ms,
                SilenceTimeoutTurnDetector::DEFAULT_MIN_SPEECH_MS,
            )));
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

/// Builds a model-specific rendered completion prompt for `model_id` using `localmoco-core`'s
/// empirically validated prompt adapters.
///
/// Always initializes `*out_rendered_prompt = NULL` before returning `false` on error.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// Any non-null output pointer must be valid and writable; any non-null string written to
/// `out_rendered_prompt` must be freed with [`localmoco_string_free`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_build_cleanup_prompt(
    model_id: *const c_char,
    raw_text: *const c_char,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    window_title: *const c_char,
    vocabulary_hints: *const c_char,
    lang_mode: u8,
    out_format: *mut u8,
    out_rendered_prompt: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_rendered_prompt.is_null() {
            // SAFETY: Caller guarantees `out_rendered_prompt` is writable when non-null.
            unsafe {
                *out_rendered_prompt = ptr::null_mut();
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_string`.
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return false;
        };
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
        let language = decode_language_mode(lang_mode);
        let request = CleanupRequest {
            raw_text: &raw,
            confidence: 0.90,
            context: &context,
            language: &language,
            route: CleanupRoute::Local,
        };

        let formatted = build_cleanup_prompt_for_model(&id, &request);
        let format_code = match formatted.format {
            CleanupPromptFormat::FlowScribe => PROMPT_FLOWSCRIBE,
            CleanupPromptFormat::Spokenly => PROMPT_SPOKENLY,
            CleanupPromptFormat::S1Mini => PROMPT_S1_MINI,
            CleanupPromptFormat::PlainChat => PROMPT_PLAIN_CHAT,
            CleanupPromptFormat::StructuredJson => PROMPT_STRUCTURED_JSON,
            CleanupPromptFormat::GemmaTurn => PROMPT_GEMMA_TURN,
        };

        // SAFETY: Output pointers are null-checked before dereferencing.
        unsafe {
            if !out_format.is_null() {
                *out_format = format_code;
            }
            write_owned_c_string(out_rendered_prompt, &formatted.rendered_completion);
        }
        true
    }))
    .unwrap_or(false)
}

/// Strips only a recognized leading `<think>...</think>` reasoning envelope and outer whitespace
/// from a local LLM response, preserving any later literal `<think>` markup verbatim.
///
/// Returns `true` and writes an owned UTF-8 string to `*out_cleaned` when non-empty; returns
/// `false` and sets `*out_cleaned = NULL` if null, empty after sanitization, or starting with
/// an unclosed leading `<think>` envelope.
///
/// # Safety
/// `raw_output` must be null or a valid NUL-terminated C string.
/// `out_cleaned`, when non-null, must be a valid writable pointer; any non-null string written
/// to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_sanitize_llm_output(
    raw_output: *const c_char,
    out_cleaned: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_cleaned.is_null() {
            // SAFETY: Caller guarantees `out_cleaned` is writable when non-null.
            unsafe {
                *out_cleaned = ptr::null_mut();
            }
        }

        // SAFETY: `raw_output` is null-checked inside `c_str_to_string`.
        let Some(raw) = (unsafe { c_str_to_string(raw_output) }) else {
            return false;
        };
        let Some(cleaned) = sanitize_llm_cleanup_output(&raw) else {
            return false;
        };

        // SAFETY: `out_cleaned` is null-checked inside `write_owned_c_string`.
        unsafe {
            write_owned_c_string(out_cleaned, &cleaned);
        }
        true
    }))
    .unwrap_or(false)
}

/// Reads authoritative active RAM, latency, and benchmark metrics for `model_id` from
/// `localmoco-core`'s built-in catalog.
///
/// Always initializes output pointers when non-null. Returns `false` if `model_id` is null or
/// not found in the catalog. Any non-null string written to `*out_quality_label` must be freed
/// with [`localmoco_string_free`].
///
/// # Safety
/// `model_id` must be null or a valid NUL-terminated C string.
/// All non-null output pointers must be valid and writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_metrics(
    model_id: *const c_char,
    out_active_ram_mb: *mut u32,
    out_typical_latency_ms: *mut u32,
    out_quality_score: *mut u8,
    out_speed_score: *mut u8,
    out_metric_source: *mut u8,
    out_quality_label: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Output pointers are null-checked before initialization.
        unsafe {
            if !out_active_ram_mb.is_null() {
                *out_active_ram_mb = 0;
            }
            if !out_typical_latency_ms.is_null() {
                *out_typical_latency_ms = 0;
            }
            if !out_quality_score.is_null() {
                *out_quality_score = 0;
            }
            if !out_speed_score.is_null() {
                *out_speed_score = 0;
            }
            if !out_metric_source.is_null() {
                *out_metric_source = METRIC_SOURCE_NONE;
            }
            if !out_quality_label.is_null() {
                *out_quality_label = ptr::null_mut();
            }
        }

        // SAFETY: `model_id` is null-checked inside `c_str_to_string`.
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return false;
        };
        let Some(descriptor) = find_model(&id) else {
            return false;
        };

        // SAFETY: Output pointers are null-checked before dereferencing.
        unsafe {
            if !out_active_ram_mb.is_null() {
                *out_active_ram_mb = descriptor.active_ram_mb;
            }
            if !out_typical_latency_ms.is_null() {
                *out_typical_latency_ms = descriptor.typical_latency_ms;
            }
            if let Some(metrics) = descriptor.metrics {
                if !out_quality_score.is_null() {
                    *out_quality_score = metrics.quality_score;
                }
                if !out_speed_score.is_null() {
                    *out_speed_score = metrics.speed_score;
                }
                if !out_metric_source.is_null() {
                    *out_metric_source = match metrics.source {
                        MetricSource::Measured => METRIC_SOURCE_MEASURED,
                        MetricSource::Reference => METRIC_SOURCE_REFERENCE,
                        MetricSource::Baseline => METRIC_SOURCE_BASELINE,
                    };
                }
                write_owned_c_string(out_quality_label, metrics.quality_label);
            }
        }
        true
    }))
    .unwrap_or(false)
}

/// Returns ordered mirror-first download URLs (newline-delimited) and the pinned SHA-256 digest
/// for `model_id`.
///
/// Always initializes output pointers when non-null. Returns `false` for unknown, built-in,
/// OS-managed, or multi-file bundle models that do not declare a verified single-file download.
/// Any non-null strings written to `*out_urls_newline` and `*out_sha256` must be freed with
/// [`localmoco_string_free`].
///
/// # Safety
/// `model_id` must be null or a valid NUL-terminated C string.
/// All non-null output pointers must be valid and writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_model_download_info(
    model_id: *const c_char,
    out_urls_newline: *mut *mut c_char,
    out_sha256: *mut *mut c_char,
    out_size_mb: *mut u32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Output pointers are null-checked before initialization.
        unsafe {
            if !out_urls_newline.is_null() {
                *out_urls_newline = ptr::null_mut();
            }
            if !out_sha256.is_null() {
                *out_sha256 = ptr::null_mut();
            }
            if !out_size_mb.is_null() {
                *out_size_mb = 0;
            }
        }

        // SAFETY: `model_id` is null-checked inside `c_str_to_string`.
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return false;
        };
        let Some(descriptor) = find_model(&id) else {
            return false;
        };
        let Some(sha256) = descriptor.sha256 else {
            return false;
        };
        let urls = descriptor.download_urls();
        if urls.is_empty() {
            return false;
        }

        let joined_urls = urls.join("\n");
        // SAFETY: Output pointers are null-checked before dereferencing.
        unsafe {
            write_owned_c_string(out_urls_newline, &joined_urls);
            write_owned_c_string(out_sha256, sha256);
            if !out_size_mb.is_null() {
                *out_size_mb = descriptor.download_size_mb;
            }
        }
        true
    }))
    .unwrap_or(false)
}

/// Returns `true` when `raw_text` qualifies for the `<1 ms` deterministic cleanup fast path
/// and can safely bypass the local cleanup LLM.
///
/// # Safety
/// `raw_text` must be null or a valid NUL-terminated C string.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_cleanup_should_bypass_llm(
    raw_text: *const c_char,
    confidence: f32,
    lang_mode: u8,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `raw_text` is null-checked inside `c_str_to_string`.
        let Some(raw) = (unsafe { c_str_to_string(raw_text) }) else {
            return false;
        };
        let language = decode_language_mode(lang_mode);
        should_use_cleanup_fast_path(&raw, confidence.clamp(0.0, 1.0), &language)
    }))
    .unwrap_or(false)
}

/// Builds a complete `POST /completion` JSON request body for a local `llama-server` worker.
///
/// Always initializes `*out_json_body = NULL` before returning `false` on error.
///
/// # Safety
/// String input pointers must each be null or valid NUL-terminated C strings.
/// `out_json_body`, when non-null, must be a valid writable pointer; any non-null string written
/// to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_build_llama_completion_request(
    model_id: *const c_char,
    raw_text: *const c_char,
    app_id: *const c_char,
    app_name: *const c_char,
    surrounding_text: *const c_char,
    window_title: *const c_char,
    vocabulary_hints: *const c_char,
    lang_mode: u8,
    max_tokens: u32,
    out_json_body: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_json_body.is_null() {
            // SAFETY: Caller guarantees `out_json_body` is writable when non-null.
            unsafe {
                *out_json_body = ptr::null_mut();
            }
        }

        // SAFETY: String pointers are null-checked inside `c_str_to_string`.
        let Some(id) = (unsafe { c_str_to_string(model_id) }) else {
            return false;
        };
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
        let language = decode_language_mode(lang_mode);
        let request = CleanupRequest {
            raw_text: &raw,
            confidence: 0.90,
            context: &context,
            language: &language,
            route: CleanupRoute::Local,
        };

        let formatted = build_cleanup_prompt_for_model(&id, &request);
        let json_body = build_llama_completion_payload(&formatted, max_tokens);

        // SAFETY: `out_json_body` is null-checked inside `write_owned_c_string`.
        unsafe {
            write_owned_c_string(out_json_body, &json_body);
        }
        true
    }))
    .unwrap_or(false)
}

/// Decodes raw `SentencePiece` token pieces (e.g. from Parakeet-Redux TDT) into normalized
/// UTF-8 text while stripping special control tokens (`<|...|>` / `<unk>` / `<pad>`).
///
/// # Safety
/// When `count > 0`, `pieces` must point to an array of `count` valid NUL-terminated C strings
/// (or null elements, which are skipped). `out_text`, when non-null, must be a valid writable
/// pointer; any non-null string written to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_decode_sentencepiece_pieces(
    pieces: *const *const c_char,
    count: usize,
    out_text: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_text.is_null() {
            // SAFETY: Caller guarantees `out_text` is writable when non-null.
            unsafe {
                *out_text = ptr::null_mut();
            }
        }
        if count > 0 && pieces.is_null() {
            return false;
        }

        let mut collected = Vec::with_capacity(count);
        if count > 0 {
            // SAFETY: Caller guarantees `pieces` points to `count` readable pointers.
            let slice = unsafe { std::slice::from_raw_parts(pieces, count) };
            for &ptr_item in slice {
                if let Some(piece) = unsafe { c_str_to_string(ptr_item) } {
                    collected.push(piece);
                }
            }
        }

        let decoded = decode_sentencepiece_pieces(&collected);
        // SAFETY: `out_text` is null-checked inside `write_owned_c_string`.
        unsafe {
            write_owned_c_string(out_text, &decoded);
        }
        true
    }))
    .unwrap_or(false)
}

/// Stitches transcripts produced from overlapping audio chunks by deduplicating boundary words.
///
/// # Safety
/// When `count > 0`, `chunks` must point to an array of `count` valid NUL-terminated C strings
/// (or null elements, which are skipped). `out_text`, when non-null, must be a valid writable
/// pointer; any non-null string written to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_merge_chunk_transcripts(
    chunks: *const *const c_char,
    count: usize,
    out_text: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_text.is_null() {
            // SAFETY: Caller guarantees `out_text` is writable when non-null.
            unsafe {
                *out_text = ptr::null_mut();
            }
        }
        if count > 0 && chunks.is_null() {
            return false;
        }

        let mut collected = Vec::with_capacity(count);
        if count > 0 {
            // SAFETY: Caller guarantees `chunks` points to `count` readable pointers.
            let slice = unsafe { std::slice::from_raw_parts(chunks, count) };
            for &ptr_item in slice {
                if let Some(chunk) = unsafe { c_str_to_string(ptr_item) } {
                    collected.push(chunk);
                }
            }
        }

        let merged = merge_chunk_transcripts(&collected);
        // SAFETY: `out_text` is null-checked inside `write_owned_c_string`.
        unsafe {
            write_owned_c_string(out_text, &merged);
        }
        true
    }))
    .unwrap_or(false)
}

/// Stitches transcripts produced from overlapping audio chunks, restricting boundary
/// deduplication strictly to the leading/trailing word counts emitted inside the shared
/// audio overlap interval.
///
/// # Safety
/// When `count > 0`, `chunks`, `head_overlap_words`, and `tail_overlap_words` must each point
/// to arrays of `count` valid elements (`chunks` entries may be null and are skipped).
/// `out_text`, when non-null, must be a valid writable pointer; any non-null string written
/// to it must be freed with [`localmoco_string_free`].
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn localmoco_merge_bounded_chunk_transcripts(
    chunks: *const *const c_char,
    head_overlap_words: *const usize,
    tail_overlap_words: *const usize,
    count: usize,
    out_text: *mut *mut c_char,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if !out_text.is_null() {
            // SAFETY: Caller guarantees `out_text` is writable when non-null.
            unsafe {
                *out_text = ptr::null_mut();
            }
        }
        if count > 0
            && (chunks.is_null() || head_overlap_words.is_null() || tail_overlap_words.is_null())
        {
            return false;
        }

        let mut collected = Vec::with_capacity(count);
        if count > 0 {
            // SAFETY: Caller guarantees each slice has `count` readable elements.
            let chunk_slice = unsafe { std::slice::from_raw_parts(chunks, count) };
            let head_slice = unsafe { std::slice::from_raw_parts(head_overlap_words, count) };
            let tail_slice = unsafe { std::slice::from_raw_parts(tail_overlap_words, count) };
            for i in 0..count {
                if let Some(text) = unsafe { c_str_to_string(chunk_slice[i]) } {
                    collected.push(BoundedChunkTranscript {
                        text,
                        head_overlap_words: head_slice[i],
                        tail_overlap_words: tail_slice[i],
                    });
                }
            }
        }

        let merged = merge_bounded_chunk_transcripts(&collected);
        // SAFETY: `out_text` is null-checked inside `write_owned_c_string`.
        unsafe {
            write_owned_c_string(out_text, &merged);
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
        let model_cstr = CString::new("whisper-tiny-multilingual").expect("model cstr");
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

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_builds_model_specific_prompts_and_sanitizes_llm_output() {
        let model = CString::new("flowscribe-350m-q4").expect("model");
        let raw = CString::new("uh open settings view").expect("raw");
        let app_id = CString::new("com.todesktop.cursor").expect("app_id");
        let app_name = CString::new("Cursor").expect("app_name");
        let window_title = CString::new("SettingsView.swift — Cursor").expect("title");
        let vocab = CString::new("Localmoco\n").expect("vocab");
        let mut format_code: u8 = 255;
        let mut prompt_ptr: *mut c_char = ptr::null_mut();

        unsafe {
            assert!(localmoco_build_cleanup_prompt(
                model.as_ptr(),
                raw.as_ptr(),
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                window_title.as_ptr(),
                vocab.as_ptr(),
                LANG_ENGLISH,
                &raw mut format_code,
                &raw mut prompt_ptr,
            ));
            assert_eq!(format_code, PROMPT_FLOWSCRIBE);
            assert!(!prompt_ptr.is_null());
            let prompt = CStr::from_ptr(prompt_ptr).to_string_lossy().into_owned();
            assert!(prompt.contains("<app=code_editor>"));
            assert!(prompt.contains("SettingsView"));
            assert!(prompt.contains("<text>uh open settings view</text>"));
            localmoco_string_free(prompt_ptr);

            // Null raw_text fails cleanly.
            prompt_ptr = ptr::null_mut();
            assert!(!localmoco_build_cleanup_prompt(
                model.as_ptr(),
                ptr::null(),
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                LANG_ENGLISH,
                &raw mut format_code,
                &raw mut prompt_ptr,
            ));
            assert!(prompt_ptr.is_null());

            // Sanitize strips `<think>` blocks and rejects empty output.
            let leaked = CString::new("<think>plan</think>\nOpen SettingsView.").expect("leaked");
            let mut cleaned_ptr: *mut c_char = ptr::null_mut();
            assert!(localmoco_sanitize_llm_output(
                leaked.as_ptr(),
                &raw mut cleaned_ptr
            ));
            assert!(!cleaned_ptr.is_null());
            assert_eq!(
                CStr::from_ptr(cleaned_ptr).to_string_lossy(),
                "Open SettingsView."
            );
            localmoco_string_free(cleaned_ptr);

            let empty_think = CString::new("<think>stuck").expect("stuck");
            assert!(!localmoco_sanitize_llm_output(
                empty_think.as_ptr(),
                &raw mut cleaned_ptr
            ));
            assert!(cleaned_ptr.is_null());
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_reads_authoritative_catalog_metrics() {
        let flowscribe = CString::new("flowscribe-350m-q4").expect("flowscribe");
        let qwen35 = CString::new("qwen35-0.8b-q4").expect("qwen35");
        let unknown = CString::new("no-such-model").expect("unknown");

        let mut ram_mb: u32 = 0;
        let mut latency_ms: u32 = 0;
        let mut quality: u8 = 0;
        let mut speed: u8 = 0;
        let mut source: u8 = 0;
        let mut label_ptr: *mut c_char = ptr::null_mut();

        unsafe {
            assert!(localmoco_model_metrics(
                flowscribe.as_ptr(),
                &raw mut ram_mb,
                &raw mut latency_ms,
                &raw mut quality,
                &raw mut speed,
                &raw mut source,
                &raw mut label_ptr,
            ));
            assert_eq!(ram_mb, 226);
            assert_eq!(latency_ms, 97);
            assert_eq!(quality, 5);
            assert_eq!(speed, 4);
            assert_eq!(source, METRIC_SOURCE_MEASURED);
            assert!(!label_ptr.is_null());
            assert_eq!(CStr::from_ptr(label_ptr).to_string_lossy(), "88% EN ZER");
            localmoco_string_free(label_ptr);

            // Model with no benchmark metrics yet still returns RAM/latency and SOURCE_NONE.
            assert!(localmoco_model_metrics(
                qwen35.as_ptr(),
                &raw mut ram_mb,
                &raw mut latency_ms,
                &raw mut quality,
                &raw mut speed,
                &raw mut source,
                &raw mut label_ptr,
            ));
            assert_eq!(ram_mb, 640);
            assert_eq!(latency_ms, 185);
            assert_eq!(source, METRIC_SOURCE_NONE);
            assert!(label_ptr.is_null());

            // Unknown model returns false.
            assert!(!localmoco_model_metrics(
                unknown.as_ptr(),
                &raw mut ram_mb,
                &raw mut latency_ms,
                &raw mut quality,
                &raw mut speed,
                &raw mut source,
                &raw mut label_ptr,
            ));
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_reads_mirror_first_download_info_and_rejects_builtin_models() {
        let flowscribe = CString::new("flowscribe-350m-q4").expect("flowscribe");
        let rules = CString::new("rules-only").expect("rules");
        let mut urls_ptr: *mut c_char = ptr::null_mut();
        let mut sha_ptr: *mut c_char = ptr::null_mut();
        let mut size_mb: u32 = 0;

        unsafe {
            assert!(localmoco_model_download_info(
                flowscribe.as_ptr(),
                &raw mut urls_ptr,
                &raw mut sha_ptr,
                &raw mut size_mb,
            ));
            assert_eq!(size_mb, 223);
            assert!(!urls_ptr.is_null());
            assert!(!sha_ptr.is_null());
            let urls = CStr::from_ptr(urls_ptr).to_string_lossy().into_owned();
            let lines: Vec<&str> = urls.lines().collect();
            assert_eq!(lines.len(), 2);
            assert!(
                lines[0].starts_with("https://assets.localmoco.app/v1/models/flowscribe-350m-q4/")
            );
            assert!(
                lines[1].starts_with("https://huggingface.co/Abdullahu5mani/FlowScribe-350M-GGUF/")
            );
            assert_eq!(
                CStr::from_ptr(sha_ptr).to_string_lossy(),
                "ba8248deeeb2b0947e8099020e6e2912aab8ecc04405166b81da103030c05447"
            );
            localmoco_string_free(urls_ptr);
            localmoco_string_free(sha_ptr);

            // Built-in model returns false and leaves output pointers NULL.
            assert!(!localmoco_model_download_info(
                rules.as_ptr(),
                &raw mut urls_ptr,
                &raw mut sha_ptr,
                &raw mut size_mb,
            ));
            assert!(urls_ptr.is_null());
            assert!(sha_ptr.is_null());
            assert_eq!(size_mb, 0);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_checks_llm_bypass_and_builds_llama_completion_request() {
        let short_clean = CString::new("looks good to me").expect("short");
        let self_corr = CString::new("uh meet at 3 no wait 4 pm").expect("self_corr");
        let model = CString::new("flowscribe-350m-q4").expect("model");
        let app_id = CString::new("com.tinyspeck.slackmacgap").expect("app_id");
        let app_name = CString::new("Slack").expect("app_name");
        let mut json_ptr: *mut c_char = ptr::null_mut();

        unsafe {
            assert!(localmoco_cleanup_should_bypass_llm(
                short_clean.as_ptr(),
                0.96,
                LANG_ENGLISH
            ));
            assert!(!localmoco_cleanup_should_bypass_llm(
                self_corr.as_ptr(),
                0.96,
                LANG_ENGLISH
            ));

            assert!(localmoco_build_llama_completion_request(
                model.as_ptr(),
                self_corr.as_ptr(),
                app_id.as_ptr(),
                app_name.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                LANG_ENGLISH,
                128,
                &raw mut json_ptr,
            ));
            assert!(!json_ptr.is_null());
            let body = CStr::from_ptr(json_ptr).to_string_lossy().into_owned();
            assert!(body.contains("\"cache_prompt\":true"));
            assert!(body.contains("\"n_predict\":128"));
            assert!(body.contains("<|end_of_text|>"));
            localmoco_string_free(json_ptr);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_decodes_sentencepiece_and_merges_chunks() {
        let p0 = CString::new("<|startoftranscript|>").expect("p0");
        let p1 = CString::new("▁Hello").expect("p1");
        let p2 = CString::new("▁world").expect("p2");
        let pieces = [p0.as_ptr(), p1.as_ptr(), p2.as_ptr()];
        let mut decoded_ptr: *mut c_char = ptr::null_mut();

        let c0 = CString::new("We shipped Parakeet locally").expect("c0");
        let c1 = CString::new("Parakeet locally on macOS.").expect("c1");
        let chunks = [c0.as_ptr(), c1.as_ptr()];
        let mut merged_ptr: *mut c_char = ptr::null_mut();

        unsafe {
            assert!(localmoco_decode_sentencepiece_pieces(
                pieces.as_ptr(),
                pieces.len(),
                &raw mut decoded_ptr,
            ));
            assert!(!decoded_ptr.is_null());
            assert_eq!(CStr::from_ptr(decoded_ptr).to_string_lossy(), "Hello world");
            localmoco_string_free(decoded_ptr);

            assert!(localmoco_merge_chunk_transcripts(
                chunks.as_ptr(),
                chunks.len(),
                &raw mut merged_ptr,
            ));
            assert!(!merged_ptr.is_null());
            assert_eq!(
                CStr::from_ptr(merged_ptr).to_string_lossy(),
                "We shipped Parakeet locally on macOS."
            );
            localmoco_string_free(merged_ptr);

            let r0 = CString::new("Check the logs.").expect("r0");
            let r1 = CString::new("Check the logs.").expect("r1");
            let repeated = [r0.as_ptr(), r1.as_ptr()];
            let zero_overlap = [0usize, 0usize];
            let mut bounded_ptr: *mut c_char = ptr::null_mut();
            assert!(localmoco_merge_bounded_chunk_transcripts(
                repeated.as_ptr(),
                zero_overlap.as_ptr(),
                zero_overlap.as_ptr(),
                repeated.len(),
                &raw mut bounded_ptr,
            ));
            assert!(!bounded_ptr.is_null());
            assert_eq!(
                CStr::from_ptr(bounded_ptr).to_string_lossy(),
                "Check the logs. Check the logs."
            );
            localmoco_string_free(bounded_ptr);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn c_abi_configure_frontend_v2_falls_back_cleanly_and_supports_live_ort_when_present() {
        let handle = localmoco_session_new();
        assert!(!handle.is_null());
        let cache = CString::new("/nonexistent/localmoco-test-cache").expect("cache");
        unsafe {
            assert!(localmoco_session_configure_frontend_v2(
                handle,
                cache.as_ptr(),
                false,
                true,
                true,
                0.6,
                1_200,
            ));
            // Must reject non-finite sensitivity.
            assert!(!localmoco_session_configure_frontend_v2(
                handle,
                cache.as_ptr(),
                false,
                true,
                true,
                f32::NAN,
                1_200,
            ));
            localmoco_session_free(handle);
        }
        // Calling `localmoco_onnx_runtime_available` must never panic regardless of host setup.
        let _ = localmoco_onnx_runtime_available();
    }

    #[test]
    fn ffi_onnx_wrappers_fall_back_to_deterministic_engines_on_lazy_error() {
        let mut vad = FfiVad::Silero {
            onnx: Box::new(SileroVadOnnx::lazy(
                || Err(CoreError::EngineFailure("missing onnx".to_string())),
                0.75,
            )),
            fallback: EnergyVad::new(0.75, 6),
            failed: false,
        };
        let loud = AudioFrame {
            samples: vec![0.25; 512],
            sample_rate_hz: default_sample_rate_hz(),
        };
        // Lazy ONNX error must fall back to EnergyVad and detect speech rather than silencing it.
        assert_eq!(vad.classify(&loud), VadState::Speech);

        let mut turn = FfiTurnDetector::SmartTurn {
            onnx: Box::new(SmartTurnOnnx::lazy(
                || Err(CoreError::EngineFailure("missing onnx".to_string())),
                800,
            )),
            fallback: SilenceTimeoutTurnDetector::new(800, 250),
            failed: false,
        };
        assert_eq!(turn.id(), "smart-turn-v3");
        // First evaluate below the 800 ms timeout so SmartTurnOnnx actually invokes the failing
        // lazy factory, latches `failed = true`, and delegates to SilenceTimeoutTurnDetector.
        let early = turn
            .evaluate(&TurnEvaluationInput {
                recent_audio: &loud,
                trailing_silence_ms: 350,
                speech_duration_ms: 500,
            })
            .expect("fallback turn detector must handle lazy ONNX error");
        assert!(!early.is_complete());
        assert_eq!(turn.id(), "silence-timeout");

        // Subsequent evaluation past the timeout must complete via the latched fallback detector.
        let decision = turn
            .evaluate(&TurnEvaluationInput {
                recent_audio: &loud,
                trailing_silence_ms: 900,
                speech_duration_ms: 500,
            })
            .expect("fallback turn detector must succeed");
        assert!(decision.is_complete());
    }
}
