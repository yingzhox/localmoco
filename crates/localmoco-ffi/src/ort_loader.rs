//! Zero-dependency dynamic ONNX Runtime (`libonnxruntime`) C-API loader.
//!
//! Loads `libonnxruntime` at runtime via `dlopen` (Unix) so Localmoco keeps a `<15 MB`
//! installer, zero external Rust crate dependencies, and clean Linux/macOS/Windows CI builds.
//! When `libonnxruntime` is not installed on the host, [`is_available`] returns `false` and
//! callers fall back cleanly to deterministic Stage-0 engines (`EnergyVad`,
//! `SilenceTimeoutTurnDetector`).

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use localmoco_core::{CoreError, OnnxSession, OnnxValue};

/// ABI-frozen ONNX Runtime C API version compatible with ORT 1.17 through 1.32+.
const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;

const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: c_int = 7;

// Frozen `OrtApi` function-pointer table indices (verified against ORT 1.17–1.32).
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_SESSION_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_NUM_THREADS: usize = 24;
const IDX_SET_INTER_OP_NUM_THREADS: usize = 25;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60;
const IDX_GET_DIMENSIONS_COUNT: usize = 61;
const IDX_GET_DIMENSIONS: usize = 62;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

type OrtGetApiBaseFn = unsafe extern "C" fn() -> *const OrtApiBase;
type GetErrorMessageFn = unsafe extern "C" fn(status: *const c_void) -> *const c_char;
type CreateEnvFn = unsafe extern "C" fn(
    log_severity_level: c_int,
    logid: *const c_char,
    out: *mut *mut c_void,
) -> *mut c_void;
type CreateSessionFn = unsafe extern "C" fn(
    env: *const c_void,
    model_path: *const c_char,
    options: *const c_void,
    out: *mut *mut c_void,
) -> *mut c_void;
type RunFn = unsafe extern "C" fn(
    session: *mut c_void,
    run_options: *const c_void,
    input_names: *const *const c_char,
    inputs: *const *const c_void,
    input_len: usize,
    output_names: *const *const c_char,
    output_names_len: usize,
    outputs: *mut *mut c_void,
) -> *mut c_void;
type CreateSessionOptionsFn = unsafe extern "C" fn(out: *mut *mut c_void) -> *mut c_void;
type SetGraphOptLevelFn = unsafe extern "C" fn(options: *mut c_void, level: c_int) -> *mut c_void;
type SetThreadsFn = unsafe extern "C" fn(options: *mut c_void, threads: c_int) -> *mut c_void;
type CreateTensorWithDataFn = unsafe extern "C" fn(
    info: *const c_void,
    p_data: *mut c_void,
    p_data_len: usize,
    shape: *const i64,
    shape_len: usize,
    tensor_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
type GetTensorMutableDataFn =
    unsafe extern "C" fn(value: *mut c_void, out: *mut *mut c_void) -> *mut c_void;
type GetTensorElementTypeFn =
    unsafe extern "C" fn(info: *const c_void, out: *mut c_int) -> *mut c_void;
type GetDimensionsCountFn =
    unsafe extern "C" fn(info: *const c_void, out: *mut usize) -> *mut c_void;
type GetDimensionsFn =
    unsafe extern "C" fn(info: *const c_void, dim_values: *mut i64, len: usize) -> *mut c_void;
type GetTensorTypeAndShapeFn =
    unsafe extern "C" fn(value: *const c_void, out: *mut *mut c_void) -> *mut c_void;
type CreateCpuMemoryInfoFn =
    unsafe extern "C" fn(alloc_type: c_int, mem_type: c_int, out: *mut *mut c_void) -> *mut c_void;
type ReleaseFn = unsafe extern "C" fn(ptr: *mut c_void);

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 0x2;
// macOS defines `RTLD_LOCAL = 0x4`, whereas Linux/glibc defines `RTLD_LOCAL = 0x0`
// (`0x4` on glibc is `RTLD_NOLOAD`, which would reject unloaded libraries).
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_LOCAL: c_int = 0x0;

struct OrtRuntime {
    get_error_message: GetErrorMessageFn,
    create_session: CreateSessionFn,
    run: RunFn,
    create_session_options: CreateSessionOptionsFn,
    set_graph_opt_level: SetGraphOptLevelFn,
    set_intra_op_threads: SetThreadsFn,
    set_inter_op_threads: SetThreadsFn,
    create_tensor_with_data: CreateTensorWithDataFn,
    get_tensor_mutable_data: GetTensorMutableDataFn,
    get_tensor_element_type: GetTensorElementTypeFn,
    get_dimensions_count: GetDimensionsCountFn,
    get_dimensions: GetDimensionsFn,
    get_tensor_type_and_shape: GetTensorTypeAndShapeFn,
    release_status: ReleaseFn,
    release_session: ReleaseFn,
    release_value: ReleaseFn,
    release_type_and_shape: ReleaseFn,
    release_session_options: ReleaseFn,
    env: *mut c_void,
    cpu_mem_info: *mut c_void,
}

// SAFETY: `OrtEnv`, `OrtMemoryInfo`, and `OrtApi` function pointers are documented by ONNX
// Runtime as thread-safe and immutable for the lifetime of the process once created.
unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

static ORT_RUNTIME: OnceLock<Option<OrtRuntime>> = OnceLock::new();

fn runtime() -> Option<&'static OrtRuntime> {
    ORT_RUNTIME.get_or_init(load_ort_runtime).as_ref()
}

/// Returns `true` when `libonnxruntime` was dynamically loaded and initialized successfully.
#[must_use]
pub fn is_available() -> bool {
    runtime().is_some()
}

impl OrtRuntime {
    fn check_status(&self, status: *mut c_void, context: &str) -> Result<(), CoreError> {
        if status.is_null() {
            return Ok(());
        }
        // SAFETY: `status` is a non-null `OrtStatus*` owned by the caller; read message then release.
        let msg = unsafe {
            let msg_ptr = (self.get_error_message)(status);
            let text = if msg_ptr.is_null() {
                "unknown ONNX Runtime error".to_string()
            } else {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            };
            (self.release_status)(status);
            text
        };
        Err(CoreError::EngineFailure(format!("{context}: {msg}")))
    }
}

/// Dynamically loaded ONNX Runtime inference session implementing [`localmoco_core::OnnxSession`].
pub struct DynamicOrtSession {
    rt: &'static OrtRuntime,
    session: *mut c_void,
}

// SAFETY: Each `DynamicOrtSession` owns an exclusive `OrtSession*` and is only accessed via
// `&mut self` (never shared concurrently across threads).
unsafe impl Send for DynamicOrtSession {}

impl std::fmt::Debug for DynamicOrtSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicOrtSession")
            .field("active", &(!self.session.is_null()))
            .finish_non_exhaustive()
    }
}

impl Drop for DynamicOrtSession {
    fn drop(&mut self) {
        if !self.session.is_null() {
            // SAFETY: `self.session` is a valid `OrtSession*` created by `create_session`.
            unsafe {
                (self.rt.release_session)(self.session);
            }
            self.session = ptr::null_mut();
        }
    }
}

impl DynamicOrtSession {
    /// Opens an ONNX model file using the dynamically loaded ONNX Runtime library.
    pub fn from_file(model_path: &Path, intra_op_threads: i32) -> Result<Self, CoreError> {
        let rt = runtime().ok_or_else(|| {
            CoreError::EngineFailure("libonnxruntime is not available on this system".to_string())
        })?;
        let path_str = model_path.to_str().ok_or_else(|| {
            CoreError::EngineFailure("ONNX model path is not valid UTF-8".to_string())
        })?;
        let c_path = CString::new(path_str)
            .map_err(|_| CoreError::EngineFailure("ONNX model path contains NUL".to_string()))?;

        let mut opts: *mut c_void = ptr::null_mut();
        // SAFETY: `opts` is a valid out-pointer; released unconditionally by `_opts_guard`.
        let status = unsafe { (rt.create_session_options)(&raw mut opts) };
        rt.check_status(status, "OrtCreateSessionOptions")?;
        let _opts_guard = SessionOptsGuard { rt, ptr: opts };

        // SAFETY: `opts` is valid and non-null.
        let status = unsafe { (rt.set_graph_opt_level)(opts, ORT_ENABLE_ALL) };
        rt.check_status(status, "OrtSetSessionGraphOptimizationLevel")?;
        let status = unsafe { (rt.set_intra_op_threads)(opts, intra_op_threads.max(1)) };
        rt.check_status(status, "OrtSetIntraOpNumThreads")?;
        let status = unsafe { (rt.set_inter_op_threads)(opts, 1) };
        rt.check_status(status, "OrtSetInterOpNumThreads")?;

        let mut session: *mut c_void = ptr::null_mut();
        // SAFETY: `rt.env`, `c_path`, and `opts` are valid pointers.
        let status =
            unsafe { (rt.create_session)(rt.env, c_path.as_ptr(), opts, &raw mut session) };
        rt.check_status(status, "OrtCreateSession")?;
        if session.is_null() {
            return Err(CoreError::EngineFailure(
                "OrtCreateSession returned null session".to_string(),
            ));
        }

        Ok(Self { rt, session })
    }
}

struct SessionOptsGuard {
    rt: &'static OrtRuntime,
    ptr: *mut c_void,
}

impl Drop for SessionOptsGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `create_session_options`.
            unsafe {
                (self.rt.release_session_options)(self.ptr);
            }
        }
    }
}

struct OrtValueGuard {
    rt: &'static OrtRuntime,
    ptr: *mut c_void,
}

impl Drop for OrtValueGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is an owned `OrtValue*`.
            unsafe {
                (self.rt.release_value)(self.ptr);
            }
        }
    }
}

struct TensorInfoGuard {
    rt: &'static OrtRuntime,
    ptr: *mut c_void,
}

impl Drop for TensorInfoGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is an owned `OrtTensorTypeAndShapeInfo*`.
            unsafe {
                (self.rt.release_type_and_shape)(self.ptr);
            }
        }
    }
}

impl OnnxSession for DynamicOrtSession {
    fn run(
        &mut self,
        inputs: &[(&str, OnnxValue)],
        output_names: &[&str],
    ) -> Result<Vec<OnnxValue>, CoreError> {
        let rt = self.rt;
        let mut input_cnames = Vec::with_capacity(inputs.len());
        let mut input_guards = Vec::with_capacity(inputs.len());

        for (name, val) in inputs {
            let cname = CString::new(*name).map_err(|_| {
                CoreError::EngineFailure("ONNX input name contains NUL".to_string())
            })?;
            input_cnames.push(cname);

            let mut ort_val: *mut c_void = ptr::null_mut();
            let status = match val {
                OnnxValue::Float32 { shape, data } => {
                    let byte_len = std::mem::size_of_val(data.as_slice());
                    // SAFETY: `data` and `shape` live in `inputs` for the entire duration of `Run`.
                    unsafe {
                        (rt.create_tensor_with_data)(
                            rt.cpu_mem_info,
                            data.as_ptr().cast_mut().cast::<c_void>(),
                            byte_len,
                            shape.as_ptr(),
                            shape.len(),
                            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            &raw mut ort_val,
                        )
                    }
                }
                OnnxValue::Int64 { shape, data } => {
                    let byte_len = std::mem::size_of_val(data.as_slice());
                    // SAFETY: `data` and `shape` live in `inputs` for the entire duration of `Run`.
                    unsafe {
                        (rt.create_tensor_with_data)(
                            rt.cpu_mem_info,
                            data.as_ptr().cast_mut().cast::<c_void>(),
                            byte_len,
                            shape.as_ptr(),
                            shape.len(),
                            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                            &raw mut ort_val,
                        )
                    }
                }
            };
            rt.check_status(status, "OrtCreateTensorWithDataAsOrtValue")?;
            input_guards.push(OrtValueGuard { rt, ptr: ort_val });
        }

        let mut out_c_strings = Vec::with_capacity(output_names.len());
        for name in output_names {
            let cname = CString::new(*name).map_err(|_| {
                CoreError::EngineFailure("ONNX output name contains NUL".to_string())
            })?;
            out_c_strings.push(cname);
        }

        let in_name_ptrs: Vec<*const c_char> = input_cnames.iter().map(|s| s.as_ptr()).collect();
        let in_val_ptrs: Vec<*const c_void> =
            input_guards.iter().map(|g| g.ptr.cast_const()).collect();
        let out_name_ptrs: Vec<*const c_char> = out_c_strings.iter().map(|s| s.as_ptr()).collect();
        let mut out_val_ptrs: Vec<*mut c_void> = vec![ptr::null_mut(); output_names.len()];

        // SAFETY: All input/output name and value arrays have exact matching lengths and remain
        // alive across the synchronous `Run` call.
        let status = unsafe {
            (rt.run)(
                self.session,
                ptr::null(),
                in_name_ptrs.as_ptr(),
                in_val_ptrs.as_ptr(),
                in_val_ptrs.len(),
                out_name_ptrs.as_ptr(),
                out_name_ptrs.len(),
                out_val_ptrs.as_mut_ptr(),
            )
        };
        let out_guards: Vec<OrtValueGuard> = out_val_ptrs
            .into_iter()
            .map(|p| OrtValueGuard { rt, ptr: p })
            .collect();
        rt.check_status(status, "OrtRun")?;

        let mut results = Vec::with_capacity(out_guards.len());
        for guard in &out_guards {
            results.push(extract_ort_value(rt, guard.ptr)?);
        }
        Ok(results)
    }
}

fn extract_ort_value(rt: &'static OrtRuntime, value: *mut c_void) -> Result<OnnxValue, CoreError> {
    if value.is_null() {
        return Err(CoreError::EngineFailure(
            "ONNX Runtime returned null output value".to_string(),
        ));
    }
    let mut info_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: `value` is a valid non-null `OrtValue*`.
    let status = unsafe { (rt.get_tensor_type_and_shape)(value, &raw mut info_ptr) };
    rt.check_status(status, "OrtGetTensorTypeAndShape")?;
    let _info_guard = TensorInfoGuard { rt, ptr: info_ptr };

    let mut elem_type: c_int = 0;
    // SAFETY: `info_ptr` is valid and non-null.
    let status = unsafe { (rt.get_tensor_element_type)(info_ptr, &raw mut elem_type) };
    rt.check_status(status, "OrtGetTensorElementType")?;

    let mut dim_count: usize = 0;
    let status = unsafe { (rt.get_dimensions_count)(info_ptr, &raw mut dim_count) };
    rt.check_status(status, "OrtGetDimensionsCount")?;

    let mut shape = vec![0_i64; dim_count];
    if dim_count > 0 {
        let status = unsafe { (rt.get_dimensions)(info_ptr, shape.as_mut_ptr(), dim_count) };
        rt.check_status(status, "OrtGetDimensions")?;
    }

    let mut total_elems: usize = 1;
    for &dim in &shape {
        let dim_usize = usize::try_from(dim).map_err(|_| {
            CoreError::EngineFailure(format!("negative ONNX output dimension: {dim}"))
        })?;
        total_elems = total_elems.checked_mul(dim_usize).ok_or_else(|| {
            CoreError::EngineFailure("ONNX output tensor element count overflow".to_string())
        })?;
    }

    let mut data_ptr: *mut c_void = ptr::null_mut();
    let status = unsafe { (rt.get_tensor_mutable_data)(value, &raw mut data_ptr) };
    rt.check_status(status, "OrtGetTensorMutableData")?;
    if total_elems > 0 && data_ptr.is_null() {
        return Err(CoreError::EngineFailure(
            "ONNX output tensor returned null data pointer".to_string(),
        ));
    }

    match elem_type {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            let slice = if total_elems == 0 {
                &[][..]
            } else {
                // SAFETY: ORT guarantees `data_ptr` holds `total_elems` contiguous `f32` values.
                unsafe { std::slice::from_raw_parts(data_ptr.cast::<f32>(), total_elems) }
            };
            Ok(OnnxValue::Float32 {
                shape,
                data: slice.to_vec(),
            })
        }
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
            let slice = if total_elems == 0 {
                &[][..]
            } else {
                // SAFETY: ORT guarantees `data_ptr` holds `total_elems` contiguous `i64` values.
                unsafe { std::slice::from_raw_parts(data_ptr.cast::<i64>(), total_elems) }
            };
            Ok(OnnxValue::Int64 {
                shape,
                data: slice.to_vec(),
            })
        }
        other => Err(CoreError::EngineFailure(format!(
            "unsupported ONNX output element type: {other}"
        ))),
    }
}

#[cfg(unix)]
fn candidate_library_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for env_key in ["LOCALMOCO_ORT_DYLIB", "ORT_DYLIB_PATH"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                paths.push(PathBuf::from(trimmed));
            }
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        #[cfg(target_os = "macos")]
        {
            // Signed Hardened Runtime `.app` bundles must load a same-team-signed runtime from
            // `Contents/Frameworks/libonnxruntime.dylib` (checked before dev Homebrew paths).
            paths.push(dir.join("../Frameworks/libonnxruntime.dylib"));
            paths.push(dir.join("libonnxruntime.dylib"));
        }
        #[cfg(not(target_os = "macos"))]
        {
            paths.push(dir.join("libonnxruntime.so"));
        }
    }

    #[cfg(target_os = "macos")]
    {
        // Dev-build convenience paths; Hardened Runtime with library validation will safely
        // reject unsigned third-party dylibs and fall back to deterministic Stage-0 engines.
        paths.push(PathBuf::from("/opt/homebrew/lib/libonnxruntime.dylib"));
        paths.push(PathBuf::from("/usr/local/lib/libonnxruntime.dylib"));
        paths.push(PathBuf::from("libonnxruntime.dylib"));
    }
    #[cfg(not(target_os = "macos"))]
    {
        paths.push(PathBuf::from("libonnxruntime.so"));
    }

    paths
}

#[cfg(unix)]
fn load_ort_runtime() -> Option<OrtRuntime> {
    let sym_name = CString::new("OrtGetApiBase").ok()?;
    for candidate in candidate_library_paths() {
        let Some(path_str) = candidate.to_str() else {
            continue;
        };
        let Ok(c_path) = CString::new(path_str) else {
            continue;
        };
        // SAFETY: `c_path` is a valid NUL-terminated library path or soname.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        // SAFETY: `handle` is valid and `sym_name` is NUL-terminated.
        let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                dlclose(handle);
            }
            continue;
        }

        // SAFETY: `OrtGetApiBase` has signature `extern "C" fn() -> *const OrtApiBase`.
        let get_api_base: OrtGetApiBaseFn =
            unsafe { std::mem::transmute::<*mut c_void, OrtGetApiBaseFn>(sym) };
        let base_ptr = unsafe { get_api_base() };
        if base_ptr.is_null() {
            unsafe {
                dlclose(handle);
            }
            continue;
        }
        // SAFETY: `base_ptr` is non-null and owned by the loaded library.
        let api_table = unsafe { ((*base_ptr).get_api)(ORT_API_VERSION) };
        if api_table.is_null() {
            unsafe {
                dlclose(handle);
            }
            continue;
        }

        // SAFETY: `api_table` is a valid non-null `OrtApi` vtable for ABI version 17.
        let rt_opt = unsafe { bind_ort_api_table(api_table) };
        if rt_opt.is_some() {
            // Keep `handle` resident for the process lifetime so `OrtEnv` and function pointers
            // stay valid.
            return rt_opt;
        }
        unsafe {
            dlclose(handle);
        }
    }
    None
}

#[cfg(unix)]
unsafe fn bind_ort_api_table(api_table: *const *const c_void) -> Option<OrtRuntime> {
    let slot = |idx: usize| -> Option<*const c_void> {
        // SAFETY: ORT ABI version 17 guarantees at least 101 entries in `OrtApi`.
        let p = unsafe { *api_table.add(idx) };
        if p.is_null() { None } else { Some(p) }
    };

    // SAFETY: Every slot index and C function signature matches `onnxruntime_c_api.h` v17.
    unsafe {
        let create_env = std::mem::transmute::<*const c_void, CreateEnvFn>(slot(IDX_CREATE_ENV)?);
        let create_cpu_mem = std::mem::transmute::<*const c_void, CreateCpuMemoryInfoFn>(slot(
            IDX_CREATE_CPU_MEMORY_INFO,
        )?);
        let release_env = std::mem::transmute::<*const c_void, ReleaseFn>(slot(IDX_RELEASE_ENV)?);
        let release_status =
            std::mem::transmute::<*const c_void, ReleaseFn>(slot(IDX_RELEASE_STATUS)?);

        let log_id = CString::new("localmoco").ok()?;
        let mut env: *mut c_void = ptr::null_mut();
        let env_status = create_env(ORT_LOGGING_LEVEL_ERROR, log_id.as_ptr(), &raw mut env);
        if !env_status.is_null() {
            release_status(env_status);
            return None;
        }

        let mut cpu_mem_info: *mut c_void = ptr::null_mut();
        let mem_status = create_cpu_mem(
            ORT_ARENA_ALLOCATOR,
            ORT_MEM_TYPE_DEFAULT,
            &raw mut cpu_mem_info,
        );
        if !mem_status.is_null() {
            release_status(mem_status);
            if !env.is_null() {
                release_env(env);
            }
            return None;
        }

        Some(OrtRuntime {
            get_error_message: std::mem::transmute::<*const c_void, GetErrorMessageFn>(slot(
                IDX_GET_ERROR_MESSAGE,
            )?),
            create_session: std::mem::transmute::<*const c_void, CreateSessionFn>(slot(
                IDX_CREATE_SESSION,
            )?),
            run: std::mem::transmute::<*const c_void, RunFn>(slot(IDX_RUN)?),
            create_session_options: std::mem::transmute::<*const c_void, CreateSessionOptionsFn>(
                slot(IDX_CREATE_SESSION_OPTIONS)?,
            ),
            set_graph_opt_level: std::mem::transmute::<*const c_void, SetGraphOptLevelFn>(slot(
                IDX_SET_SESSION_GRAPH_OPT_LEVEL,
            )?),
            set_intra_op_threads: std::mem::transmute::<*const c_void, SetThreadsFn>(slot(
                IDX_SET_INTRA_OP_NUM_THREADS,
            )?),
            set_inter_op_threads: std::mem::transmute::<*const c_void, SetThreadsFn>(slot(
                IDX_SET_INTER_OP_NUM_THREADS,
            )?),
            create_tensor_with_data: std::mem::transmute::<*const c_void, CreateTensorWithDataFn>(
                slot(IDX_CREATE_TENSOR_WITH_DATA)?,
            ),
            get_tensor_mutable_data: std::mem::transmute::<*const c_void, GetTensorMutableDataFn>(
                slot(IDX_GET_TENSOR_MUTABLE_DATA)?,
            ),
            get_tensor_element_type: std::mem::transmute::<*const c_void, GetTensorElementTypeFn>(
                slot(IDX_GET_TENSOR_ELEMENT_TYPE)?,
            ),
            get_dimensions_count: std::mem::transmute::<*const c_void, GetDimensionsCountFn>(slot(
                IDX_GET_DIMENSIONS_COUNT,
            )?),
            get_dimensions: std::mem::transmute::<*const c_void, GetDimensionsFn>(slot(
                IDX_GET_DIMENSIONS,
            )?),
            get_tensor_type_and_shape: std::mem::transmute::<*const c_void, GetTensorTypeAndShapeFn>(
                slot(IDX_GET_TENSOR_TYPE_AND_SHAPE)?,
            ),
            release_status,
            release_session: std::mem::transmute::<*const c_void, ReleaseFn>(slot(
                IDX_RELEASE_SESSION,
            )?),
            release_value: std::mem::transmute::<*const c_void, ReleaseFn>(slot(
                IDX_RELEASE_VALUE,
            )?),
            release_type_and_shape: std::mem::transmute::<*const c_void, ReleaseFn>(slot(
                IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO,
            )?),
            release_session_options: std::mem::transmute::<*const c_void, ReleaseFn>(slot(
                IDX_RELEASE_SESSION_OPTIONS,
            )?),
            env,
            cpu_mem_info,
        })
    }
}

#[cfg(not(unix))]
fn load_ort_runtime() -> Option<OrtRuntime> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use localmoco_core::{
        AudioFrame, STAGE0_SAMPLE_RATE_HZ, SmartTurnOnnx, TurnDetector, TurnEvaluationInput,
    };

    #[test]
    fn live_smart_turn_onnx_inference_when_env_configured() {
        let Ok(model_path) = std::env::var("LOCALMOCO_TEST_SMART_TURN_ONNX") else {
            return;
        };
        assert!(
            is_available(),
            "LOCALMOCO_ORT_DYLIB must load libonnxruntime"
        );
        let session =
            DynamicOrtSession::from_file(Path::new(&model_path), 2).expect("open smart-turn onnx");
        let mut detector = SmartTurnOnnx::new(session, 1_500);
        let audio = AudioFrame {
            samples: vec![0.0; 16_000],
            sample_rate_hz: STAGE0_SAMPLE_RATE_HZ,
        };
        let decision = detector
            .evaluate(&TurnEvaluationInput {
                recent_audio: &audio,
                trailing_silence_ms: 400,
                speech_duration_ms: 600,
            })
            .expect("smart-turn inference");
        let prob = decision.completion_probability();
        assert!(
            (0.0..=1.0).contains(&prob),
            "expected probability in [0, 1], got {prob}"
        );
    }
}
