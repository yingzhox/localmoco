# Localmoco Optimal Toolchain Blueprint (2027)

This document defines the recommended end-to-end toolchain for building, testing, signing, and shipping **Localmoco** (shared Rust core + native SwiftUI/AppKit macOS shell + future native Windows shell) with a small installer footprint (<15 MB) and sub-400ms dictation latency.

---

## 1. Quick Stack Summary

| Layer | Recommended Tool | Why |
|---|---|---|
| **Tool version pinning** | **mise** (`mise.toml`) | Pins Rust, `just`, `cargo-nextest`, `cargo-deny`, `xcodegen`, etc. identically across local machines and CI. |
| **Task runner** | **just** (`justfile`) | Zero-runtime, cross-platform (macOS/Linux/Windows) replacement for fragile `Makefile`/shell scripts. |
| **Core language & build** | **Rust (Edition 2024)** + Cargo workspace | Shared audio, VAD, ASR/cleanup orchestration, history, and privacy rules across macOS and Windows. |
| **Rust ↔ Swift / C# FFI** | **Mozilla UniFFI** (`uniffi-rs` + `cargo-swift` + `uniffi-bindgen-cs`) | One type-safe interface generates both Swift (`XCFramework`) and C# (WinUI 3) bindings, including `#[uniffi::export(with_foreign)]` callbacks. |
| **Audio capture & DSP** | `cpal` + `rubato` + `rtrb` (lock-free ring buffer) | Cross-platform microphone input with allocation-free real-time audio callbacks and 16 kHz resampling. |
| **Local ASR engines** | **`transcribe-rs`** / **`ort` (ONNX Runtime 1.31)** + **`FluidAudio`** (macOS CoreML/ANE) | Covers Parakeet TDT v3, `parakeet-redux` (178 MB), Moonshine v2, Qwen3-ASR, and Whisper via CoreML (Mac), DirectML (Windows), CUDA, and CPU—zero Python bundling. |
| **Local cleanup LLM** | **`llama.cpp`** (`llama-cpp-2`) or **`mlx-swift`** (Apple Silicon) | Keeps a tiny quantized 0.8B–2B cleanup model hot in memory for <250ms dictation repair. |
| **macOS app project** | **XcodeGen** (`project.yml`) + SwiftPM | Declarative Xcode project generation (no `.xcodeproj` merge conflicts) required for `.app` bundles, `Info.plist`, Hardened Runtime entitlements, and Sparkle. |
| **macOS signing & updates** | **Developer ID + `notarytool`** + **Sparkle 2** (Ed25519) + **Homebrew Cask** | Native Gatekeeper trust, stable TCC Accessibility/Mic permissions across updates, and one-click auto-updates. |
| **Windows shell & updates** | **WinUI 3 (C#)** + **Velopack** + **Microsoft Artifact Signing** + **Winget** | Native Windows 11 feel, tiny delta updates (Velopack), and \$9.99/mo cloud-HSM code signing without USB dongles. |
| **Quality & license safety** | `cargo-nextest`, `cargo-deny`, `cargo-audit`, `swiftlint` | Fast tests plus automated license enforcement (prevents accidental GPL/AGPL deps if shipping MIT/commercial binaries). |
| **AI PR review (OSS)** | **Cubic** or **CodeRabbit** | Free on public GitHub repos even with commercial signed binaries / cloud add-on. |

---

## 2. FFI & Cross-Language Build Flow

### Recommended: **UniFFI** (Single Boundary for macOS + Windows)
* Define records (`#[derive(uniffi::Record)]`), stateful handles (`#[derive(uniffi::Object)]`), typed errors (`#[derive(uniffi::Error)]`), and shell callbacks (`#[uniffi::export(with_foreign)]`) once in `crates/localmoco-ffi`.
* **macOS build:** Use `cargo-swift` (or a small `just ffi-macos` script running `uniffi-bindgen` + `xcodebuild -create-xcframework`) to emit `LocalmocoCore.xcframework` + generated Swift bindings into `apps/macos/`.
  * *Tip:* Keep `localmoco-ffi` synchronous or bridge streaming events via a foreign callback trait so you don't drag an unnecessary Tokio runtime into simple FFI calls if not needed.
* **Windows build (Phase 2):** Use `uniffi-bindgen-cs` against the exact same `localmoco-ffi` DLL to generate idiomatic C# bindings for WinUI 3—or `csbindgen` if you later need a raw `extern "C"` fast path.

---

## 3. Local Audio & Inference Toolchain

### Audio Pipeline (In Rust)
* **Capture:** `cpal` (CoreAudio on macOS, WASAPI on Windows).
* **Real-time thread safety:** Push raw samples from the OS audio callback into a lock-free SPSC ring buffer (`rtrb`), never allocating or locking on the audio thread.
* **Resampling & VAD:** Resample to 16 kHz mono via `rubato`, gate silence with **Silero VAD** via `ort`.

### ASR & Cleanup Backends (Zero Python in Base Installer)
Keep all models behind `TranscriptionEngine` and `CleanupEngine` in `crates/localmoco-core`, and **download weights on first run** with SHA-256 verification:

1. **Cross-platform baseline (`ort` 2.0 / ONNX Runtime 1.31 + `transcribe-rs`):**
   * `ort` (MIT OR Apache-2.0) compiles with Cargo feature flags for `coreml` (macOS), `directml` (Windows Intel/AMD/NVIDIA GPUs), `cuda`, and CPU.
   * `transcribe-rs` wraps Parakeet, Moonshine, Whisper, SenseVoice, and Canary cleanly in Rust.
   * *(Note: `sherpa-rs` is archived; use `ort`, `transcribe-rs`, or official `sherpa-onnx` bindings instead.)*
2. **Apple Silicon fast path (`FluidAudio` / `fluidaudio-rs`):**
   * Runs **Parakeet TDT 0.6B v3**, **Parakeet Realtime EOU 120M**, and **`parakeet-redux`** natively on the **Apple Neural Engine (CoreML)** at sub-100ms tail latency while keeping CPU/GPU cool.
3. **Tiny local cleanup LLM:**
   * Run a quantized 0.8B–2B model (e.g., Qwen 3.5 or Gemma 4 E2B) via `llama.cpp` (`llama-cpp-2`) across Mac/Windows, or `mlx-swift` on Apple Silicon.
4. **Optional Photon sidecar (Power Users / NVIDIA Windows):**
   * Treat Moondream Photon as an optional downloadable sidecar/local server rather than bundling Python into the core installer.

---

## 4. Packaging, Code Signing & Auto-Updates

### macOS (Day 1)
* **Project generation:** Use **XcodeGen** (`apps/macos/project.yml`) rather than checking in `.xcodeproj` or relying on SwiftPM alone. SwiftPM builds binaries, whereas shipping a real macOS menu-bar app requires an `.app` bundle with:
  * `Info.plist` (`LSUIElement = true`, `NSMicrophoneUsageDescription`, `SUFeedURL`, `SUPublicEDKey`)
  * Entitlements (Hardened Runtime, `com.apple.security.device.audio-input`; **not** App Sandbox, because `CGEventTap` global hotkeys and `AXUIElement` text injection require non-sandboxed Developer ID distribution)
  * Bundled `LocalmocoCore.xcframework` + `Sparkle.xcframework`
* **Signing & Notarization in CI:** GitHub Actions `macos-latest` (Apple Silicon) → `xcodebuild archive` → Developer ID Application signing (with secure timestamp) → `xcrun notarytool submit --wait` → `xcrun stapler staple` → DMG/ZIP.
* **Auto-Updates:** **Sparkle 2** (MIT) with Ed25519-signed archives and an `appcast.xml` published to GitHub Releases or Cloudflare R2.
  * **Critical dictation gotcha:** Never rotate or ad-hoc sign production releases casually—macOS ties **Accessibility** and **Microphone** TCC grants to your app's code signature identity. Keeping a stable Developer ID signature preserves permissions across Sparkle updates.
* **Distribution:** Direct signed DMG + **Homebrew Cask** (`brew install --cask localmoco`).

### Windows (Phase 2)
* **UI Shell:** **WinUI 3** (Windows App SDK, C#/.NET AOT or framework-dependent) calling `localmoco_ffi.dll` via `uniffi-bindgen-cs` (or pure Rust `windows-rs` if you want zero .NET dependency).
* **Code Signing:** **Microsoft Artifact Signing** (renamed from Azure Trusted Signing at GA in Jan 2026) — **\$9.99/month**, cloud-HSM backed, zero hardware USB dongles, first-class GitHub Actions integration, eliminates Windows SmartScreen scares (available in GA for US/CA/EU/UK businesses and self-employed individuals).
* **Installer & Auto-Updates:** **Velopack** (MIT, Rust core) — generates lightweight per-user installers, tiny binary delta updates, and release feeds from GitHub Releases/R2. Pair with **Winget** (`winget install`).

---

## 5. Dev Loop, CI & Dictation Eval Harness

### Local Dev & CI Tools
* **`mise` + `just`**: One-command onboarding (`mise install && just check`).
* **`cargo-nextest`**: Significantly faster test runner with clean CI reporting.
* **`cargo-deny`**: Add a `deny.toml` early—critical when selling signed binaries on top of an MIT/Apache core so no transitive copyleft (GPL/AGPL) dependency slips in unnoticed.
* **`cargo-audit`**: Automated RustSec vulnerability checks in CI.
* **`Swatinem/rust-cache`** (and `sccache` if compile times grow): Keeps GitHub Actions Rust builds fast.
* **SwiftLint** (macOS CI): Keeps Swift shell code consistent alongside `cargo clippy -- -D warnings`.

### Custom Dictation Benchmark Harness (`crates/localmoco-bench` — Recommended Next Addition)
Because latency and Zero-Edit Rate (ZER) are Localmoco's core differentiators, add a lightweight benchmark binary early:
* Stores 20–50 short reference WAV fixtures (casual Slack, email, code prompts with `camelCase`/paths, self-corrections, background noise, bilingual utterances) paired with expected ideal outputs.
* Measures **p50/p95 hotkey-release latency** (ASR tail flush + local cleanup) and **WER / ZER** locally on your Mac and Windows test machine on every model or prompt change.
