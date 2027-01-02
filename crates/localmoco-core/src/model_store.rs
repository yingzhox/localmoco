//! SHA-256 verified local model weight cache manager.
//!
//! Model weights are never bundled in the app installer; they are downloaded on demand,
//! streamed through [`Sha256Hasher`] into a temporary staging file, and atomically
//! promoted into `<cache_root>/<model_id>/model.bin` only after checksum verification.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::CoreError;
use crate::models::{ModelDescriptor, Sha256Hasher};

const STREAM_BUF_BYTES: usize = 64 * 1024;
static PART_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Local installation state of a model in [`ModelStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelInstallStatus {
    /// Zero-download model (e.g., deterministic rules or OS-provided foundation runtime).
    BuiltIn,
    /// Model weights have not yet been downloaded into the local cache.
    Missing,
    /// Model weights exist locally (and match `descriptor.sha256` when pinned).
    Installed { path: PathBuf, size_bytes: u64 },
    /// Local weight file failed SHA-256 verification against the expected digest.
    Corrupted {
        path: PathBuf,
        expected_sha256: String,
        actual_sha256: String,
    },
}

/// Manages local on-disk model weight storage and streaming SHA-256 verification.
#[derive(Debug, Clone)]
pub struct ModelStore {
    root_dir: PathBuf,
}

impl ModelStore {
    #[must_use]
    pub const fn new(root_dir: PathBuf) -> Self {
        Self { root_dir }
    }

    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns the canonical cache path `<root_dir>/<model_id>/model.bin` after validating
    /// `model_id` against path traversal.
    pub fn model_path(&self, model_id: &str) -> Result<PathBuf, CoreError> {
        let dir = self.model_dir(model_id)?;
        Ok(dir.join("model.bin"))
    }

    /// Inspects the local installation status of `descriptor`.
    ///
    /// When `descriptor.sha256` is pinned, streams the file in 64 KiB chunks to verify
    /// integrity without loading the entire weight file into RAM.
    pub fn status(&self, descriptor: &ModelDescriptor) -> Result<ModelInstallStatus, CoreError> {
        if descriptor.download_size_mb == 0 {
            return Ok(ModelInstallStatus::BuiltIn);
        }

        let path = self.model_path(descriptor.id)?;
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(ModelInstallStatus::Missing);
            }
            Err(err) => {
                return Err(CoreError::EngineFailure(format!(
                    "failed to inspect `{}`: {err}",
                    path.display()
                )));
            }
        };
        if !meta.is_file() {
            return Ok(ModelInstallStatus::Missing);
        }

        if let Some(expected) = descriptor.sha256 {
            let expected_lower = expected.trim().to_ascii_lowercase();
            let actual = sha256_file(&path)?;
            if actual != expected_lower {
                return Ok(ModelInstallStatus::Corrupted {
                    path,
                    expected_sha256: expected_lower,
                    actual_sha256: actual,
                });
            }
        }

        Ok(ModelInstallStatus::Installed {
            path,
            size_bytes: meta.len(),
        })
    }

    /// Streams model bytes from `reader` into a staging file while computing SHA-256 on the fly.
    ///
    /// Resolves and requires an authoritative SHA-256 digest before touching disk: a catalog pin
    /// (`descriptor.sha256`) is always authoritative when present, and downloadable weights are
    /// never promoted without checksum verification. Atomically promotes into
    /// `<root_dir>/<model_id>/model.bin` only after verification succeeds, removing the staging
    /// file on any I/O or checksum failure.
    pub fn install_from_reader<R: Read>(
        &self,
        descriptor: &ModelDescriptor,
        mut reader: R,
        expected_sha256: Option<&str>,
    ) -> Result<PathBuf, CoreError> {
        let authoritative_sha256 = resolve_expected_sha256(descriptor, expected_sha256)?;
        let model_dir = self.model_dir(descriptor.id)?;
        fs::create_dir_all(&model_dir).map_err(|err| {
            CoreError::EngineFailure(format!(
                "failed to create model cache dir `{}`: {err}",
                model_dir.display()
            ))
        })?;

        let final_path = model_dir.join("model.bin");
        let seq = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
        let staging_path = model_dir.join(format!("model.bin.part.{}.{seq}", std::process::id()));

        let write_result = (|| -> Result<String, CoreError> {
            let mut file = File::create(&staging_path).map_err(|err| {
                CoreError::EngineFailure(format!(
                    "failed to create staging file `{}`: {err}",
                    staging_path.display()
                ))
            })?;
            let mut hasher = Sha256Hasher::new();
            let mut buf = vec![0u8; STREAM_BUF_BYTES];

            loop {
                let read_n = reader.read(&mut buf).map_err(|err| {
                    CoreError::EngineFailure(format!("failed to read model stream: {err}"))
                })?;
                if read_n == 0 {
                    break;
                }
                hasher.update(&buf[..read_n]);
                file.write_all(&buf[..read_n]).map_err(|err| {
                    CoreError::EngineFailure(format!("failed to write staged model: {err}"))
                })?;
            }

            file.sync_all().map_err(|err| {
                CoreError::EngineFailure(format!("failed to flush staged model: {err}"))
            })?;
            Ok(hasher.finalize_hex())
        })();

        let actual_sha256 = match write_result {
            Ok(digest) => digest,
            Err(err) => {
                let _ = fs::remove_file(&staging_path);
                return Err(err);
            }
        };

        if actual_sha256 != authoritative_sha256 {
            let _ = fs::remove_file(&staging_path);
            return Err(CoreError::ChecksumMismatch {
                expected: authoritative_sha256,
                actual: actual_sha256,
            });
        }

        if let Err(err) = fs::rename(&staging_path, &final_path) {
            let _ = fs::remove_file(&staging_path);
            return Err(CoreError::EngineFailure(format!(
                "failed to promote staged model `{}`: {err}",
                final_path.display()
            )));
        }

        Ok(final_path)
    }

    /// Streams model bytes from an existing local file (e.g. a downloaded temporary file)
    /// into the verified cache via [`Self::install_from_reader`].
    pub fn install_from_file(
        &self,
        descriptor: &ModelDescriptor,
        source_path: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<PathBuf, CoreError> {
        // Resolve the authoritative digest before opening or touching the cache.
        let authoritative = resolve_expected_sha256(descriptor, expected_sha256)?;
        let file = File::open(source_path).map_err(|err| {
            CoreError::EngineFailure(format!(
                "failed to open downloaded model `{}`: {err}",
                source_path.display()
            ))
        })?;
        self.install_from_reader(descriptor, file, Some(&authoritative))
    }

    /// Removes a cached model directory if present, returning `true` when deleted.
    /// Maps only `NotFound` to `Ok(false)` and propagates other I/O errors.
    pub fn remove(&self, model_id: &str) -> Result<bool, CoreError> {
        let dir = self.model_dir(model_id)?;
        match fs::remove_dir_all(&dir) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(CoreError::EngineFailure(format!(
                "failed to remove model cache `{}`: {err}",
                dir.display()
            ))),
        }
    }

    /// Returns total bytes currently occupied by installed `model.bin` files under `root_dir`,
    /// returning `Ok(0)` only when the cache directory is missing or empty and propagating
    /// non-`NotFound` I/O errors.
    pub fn try_total_cached_bytes(&self) -> Result<u64, CoreError> {
        let entries = match fs::read_dir(&self.root_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(err) => {
                return Err(CoreError::EngineFailure(format!(
                    "failed to inspect model cache dir `{}`: {err}",
                    self.root_dir.display()
                )));
            }
        };

        let mut total = 0_u64;
        for entry_res in entries {
            let entry = entry_res.map_err(|err| {
                CoreError::EngineFailure(format!(
                    "failed to read model cache entry in `{}`: {err}",
                    self.root_dir.display()
                ))
            })?;
            let candidate = entry.path().join("model.bin");
            match fs::metadata(&candidate) {
                Ok(meta) if meta.is_file() => {
                    total = total.saturating_add(meta.len());
                }
                Ok(_) => {}
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) => {}
                Err(err) => {
                    return Err(CoreError::EngineFailure(format!(
                        "failed to inspect `{}`: {err}",
                        candidate.display()
                    )));
                }
            }

            let unpacked = entry.path().join("unpacked");
            total = total.saturating_add(directory_tree_bytes(&unpacked)?);
        }
        Ok(total)
    }

    /// Best-effort convenience wrapper over [`Self::try_total_cached_bytes`].
    #[must_use]
    pub fn total_cached_bytes(&self) -> u64 {
        self.try_total_cached_bytes().unwrap_or(0)
    }

    fn model_dir(&self, model_id: &str) -> Result<PathBuf, CoreError> {
        if !is_safe_model_id(model_id) {
            return Err(CoreError::UnknownModel(model_id.to_string()));
        }
        Ok(self.root_dir.join(model_id))
    }
}

fn directory_tree_bytes(root: &Path) -> Result<u64, CoreError> {
    let meta = match fs::symlink_metadata(root) {
        Ok(meta) => meta,
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(0);
        }
        Err(err) => {
            return Err(CoreError::EngineFailure(format!(
                "failed to inspect `{}`: {err}",
                root.display()
            )));
        }
    };
    if meta.file_type().is_symlink() {
        return Ok(0);
    }
    if meta.is_file() {
        return Ok(meta.len());
    }
    if !meta.is_dir() {
        return Ok(0);
    }

    let mut total = 0_u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                // Skip directories removed concurrently while a runner rebuilds `unpacked/`.
                continue;
            }
            Err(err) => {
                return Err(CoreError::EngineFailure(format!(
                    "failed to read `{}`: {err}",
                    dir.display()
                )));
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(CoreError::EngineFailure(format!(
                        "failed to read entry in `{}`: {err}",
                        dir.display()
                    )));
                }
            };
            let path = entry.path();
            let entry_meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Err(err) => {
                    return Err(CoreError::EngineFailure(format!(
                        "failed to inspect `{}`: {err}",
                        path.display()
                    )));
                }
            };
            if entry_meta.file_type().is_symlink() {
                continue;
            }
            if entry_meta.is_dir() {
                stack.push(path);
            } else if entry_meta.is_file() {
                total = total.saturating_add(entry_meta.len());
            }
        }
    }
    Ok(total)
}

fn resolve_expected_sha256(
    descriptor: &ModelDescriptor,
    caller_sha256: Option<&str>,
) -> Result<String, CoreError> {
    if descriptor.download_size_mb == 0 {
        return Err(CoreError::EngineFailure(format!(
            "model `{}` is built-in and does not accept downloaded weights",
            descriptor.id
        )));
    }

    if let Some(pinned) = descriptor.sha256 {
        let pinned_lower = pinned.trim().to_ascii_lowercase();
        if let Some(caller) = caller_sha256 {
            let caller_lower = caller.trim().to_ascii_lowercase();
            if caller_lower != pinned_lower {
                return Err(CoreError::ChecksumMismatch {
                    expected: pinned_lower,
                    actual: caller_lower,
                });
            }
        }
        return Ok(pinned_lower);
    }

    if let Some(caller) = caller_sha256 {
        let caller_lower = caller.trim().to_ascii_lowercase();
        if caller_lower.len() == 64 && caller_lower.chars().all(|c| c.is_ascii_hexdigit()) {
            return Ok(caller_lower);
        }
        return Err(CoreError::ChecksumMismatch {
            expected: "64-character hex SHA-256 digest".to_string(),
            actual: caller_lower,
        });
    }

    Err(CoreError::EngineFailure(format!(
        "refusing to install `{}` without an expected SHA-256 checksum",
        descriptor.id
    )))
}

fn is_safe_model_id(model_id: &str) -> bool {
    !model_id.is_empty()
        && model_id != "."
        && model_id != ".."
        && !model_id.contains("..")
        && model_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn sha256_file(path: &Path) -> Result<String, CoreError> {
    let mut file = File::open(path).map_err(|err| {
        CoreError::EngineFailure(format!("failed to open `{}`: {err}", path.display()))
    })?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    loop {
        let read_n = file.read(&mut buf).map_err(|err| {
            CoreError::EngineFailure(format!("failed to read `{}`: {err}", path.display()))
        })?;
        if read_n == 0 {
            break;
        }
        hasher.update(&buf[..read_n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{LanguageCapability, ModelKind, ModelRuntime, find_model, sha256_hex};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localmoco-model-store-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn builtin_and_missing_models_report_expected_status() {
        let dir = TempDirGuard::new("status");
        let store = ModelStore::new(dir.0.clone());

        let rules = find_model("rules-only").expect("rules-only");
        assert_eq!(
            store.status(rules).expect("status"),
            ModelInstallStatus::BuiltIn
        );

        let parakeet = find_model("parakeet-redux-coreml").expect("parakeet");
        assert_eq!(
            store.status(parakeet).expect("status"),
            ModelInstallStatus::Missing
        );
    }

    #[test]
    fn install_verifies_checksum_atomically_and_rejects_mismatch_without_residue() {
        let dir = TempDirGuard::new("install");
        let store = ModelStore::new(dir.0.clone());
        // Use an unpinned catalog entry so this test exercises caller-supplied checksums.
        let unpinned = find_model("whisper-tiny-multilingual").expect("whisper-tiny");

        let payload = b"synthetic-whisper-weights-payload";
        let digest = sha256_hex(payload);

        // Rejects installing without any expected checksum (never promotes unverified bytes).
        let unverified_err = store
            .install_from_reader(unpinned, &payload[..], None)
            .expect_err("unverified install must fail");
        assert!(matches!(unverified_err, CoreError::EngineFailure(_)));
        assert_eq!(
            store.status(unpinned).expect("status"),
            ModelInstallStatus::Missing
        );

        // Wrong checksum must fail and leave no file behind.
        let wrong_digest = "0".repeat(64);
        let err = store
            .install_from_reader(unpinned, &payload[..], Some(&wrong_digest))
            .expect_err("checksum mismatch");
        assert!(matches!(err, CoreError::ChecksumMismatch { .. }));
        assert_eq!(
            store.status(unpinned).expect("status"),
            ModelInstallStatus::Missing
        );
        assert_eq!(store.total_cached_bytes(), 0);

        // Valid checksum installs cleanly and reports Installed.
        let installed_path = store
            .install_from_reader(unpinned, &payload[..], Some(&digest))
            .expect("install ok");
        assert_eq!(
            store.status(unpinned).expect("status"),
            ModelInstallStatus::Installed {
                path: installed_path,
                size_bytes: payload.len() as u64,
            }
        );
        assert_eq!(store.total_cached_bytes(), payload.len() as u64);

        // Removal deletes the cached directory.
        assert!(store.remove(unpinned.id).expect("remove"));
        assert!(!store.remove(unpinned.id).expect("second remove"));
        assert_eq!(store.total_cached_bytes(), 0);

        // File-based install streams from an existing temp file and verifies checksum.
        let staged = dir.0.join("download.tmp");
        fs::write(&staged, payload).expect("write temp download");
        let installed_from_file = store
            .install_from_file(unpinned, &staged, Some(&digest))
            .expect("install from file ok");
        assert_eq!(
            store.status(unpinned).expect("status after file install"),
            ModelInstallStatus::Installed {
                path: installed_from_file,
                size_bytes: payload.len() as u64,
            }
        );

        // Built-in models must never accept file or reader installs.
        let rules = find_model("rules-only").expect("rules-only");
        assert!(matches!(
            store.install_from_file(rules, &staged, Some(&digest)),
            Err(CoreError::EngineFailure(_))
        ));
        assert!(matches!(
            store.install_from_reader(rules, &payload[..], Some(&digest)),
            Err(CoreError::EngineFailure(_))
        ));
    }

    #[test]
    fn status_detects_corrupted_file_against_pinned_sha256() {
        let dir = TempDirGuard::new("corrupt");
        let store = ModelStore::new(dir.0.clone());

        let pinned = ModelDescriptor {
            id: "pinned-test-model",
            display_name: "Pinned Test",
            kind: ModelKind::Asr,
            runtime: ModelRuntime::OnnxOrt,
            language_capability: LanguageCapability::EnglishOnly,
            supports_streaming: true,
            param_count_millions: 34,
            download_size_mb: 10,
            active_ram_mb: 16,
            typical_latency_ms: 50,
            license: "MIT",
            download_url: None,
            mirror_enabled: false,
            sha256: Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), // sha256("abc")
            metrics: None,
        };

        // A catalog pin is authoritative and cannot be overridden by a conflicting caller digest.
        let other_digest = sha256_hex(b"other");
        let conflict = store
            .install_from_reader(&pinned, &b"other"[..], Some(&other_digest))
            .expect_err("catalog pin must override caller digest");
        assert!(matches!(conflict, CoreError::ChecksumMismatch { .. }));

        let path = store
            .install_from_reader(&pinned, &b"abc"[..], None)
            .expect("install pinned");
        assert!(matches!(
            store.status(&pinned).expect("valid"),
            ModelInstallStatus::Installed { .. }
        ));

        fs::write(&path, b"tampered").expect("corrupt file");
        assert!(matches!(
            store.status(&pinned).expect("corrupted"),
            ModelInstallStatus::Corrupted { .. }
        ));
    }

    #[test]
    fn status_propagates_non_not_found_io_errors() {
        let dir = TempDirGuard::new("io-err");
        let store = ModelStore::new(dir.0.clone());
        let parakeet = find_model("parakeet-redux-coreml").expect("parakeet");

        // Place a regular file where the model directory should be so statting `<file>/model.bin`
        // fails with a non-NotFound I/O error (`ENOTDIR`) instead of falsely reporting `Missing`.
        fs::write(dir.0.join(parakeet.id), b"not-a-directory").expect("write blocking file");
        let err = store
            .status(parakeet)
            .expect_err("non-NotFound error must propagate");
        assert!(matches!(err, CoreError::EngineFailure(_)));

        // Inspecting total bytes on a non-directory cache root must also propagate an error.
        let bad_root_store = ModelStore::new(dir.0.join(parakeet.id));
        assert!(matches!(
            bad_root_store.try_total_cached_bytes(),
            Err(CoreError::EngineFailure(_))
        ));
    }

    #[test]
    fn rejects_path_traversal_model_ids() {
        let dir = TempDirGuard::new("traversal");
        let store = ModelStore::new(dir.0.clone());

        for bad_id in ["", ".", "..", "../escape", "nested/model", "bad\\id"] {
            assert!(matches!(
                store.model_path(bad_id),
                Err(CoreError::UnknownModel(_))
            ));
        }
    }

    #[test]
    fn total_cached_bytes_includes_unpacked_bundle_files() {
        let dir = TempDirGuard::new("unpacked-bytes");
        let store = ModelStore::new(dir.0.clone());
        let model_dir = dir.0.join("parakeet-redux-coreml");
        let unpacked_nested = model_dir.join("unpacked").join("Encoder.mlmodelc");
        fs::create_dir_all(&unpacked_nested).expect("create unpacked dir");

        fs::write(model_dir.join("model.bin"), vec![1u8; 100]).expect("write archive");
        fs::write(unpacked_nested.join("weights.bin"), vec![2u8; 250]).expect("write weights");
        fs::write(model_dir.join("unpacked").join("vocab.json"), vec![3u8; 50])
            .expect("write vocab");

        assert_eq!(store.try_total_cached_bytes().expect("total bytes"), 400);
    }
}
