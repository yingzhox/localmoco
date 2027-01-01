# Build tools and runtime options

## Building today

The Rust workspace and macOS preview build independently. See [Contributing](../CONTRIBUTING.md) for the commands.

| Task | Tools | Configuration |
| --- | --- | --- |
| Build and test the core | Stable Rust, Cargo, rustfmt, Clippy | [Cargo.toml](../Cargo.toml) |
| Build the macOS preview | Swift 6 and Swift Package Manager | [Package.swift](../apps/macos/Package.swift) |
| Generate an Xcode project for the app bundle | XcodeGen | [project.yml](../apps/macos/project.yml) |
| Check licenses and advisories | cargo-deny | [deny.toml](../deny.toml) |

[CI](../.github/workflows/ci.yml) runs Rust checks on Linux and builds the Swift package on macOS. Locally, [mise](../mise.toml) selects Rust and just. The [justfile](../justfile) provides shortcuts for checks, replay, and macOS builds.

## Options under consideration

These are candidates for future work. No inference runtime, model weights, signing account, or distribution tooling is required to build the preview.

### Native bindings

Keep a single interface in [localmoco-ffi](../crates/localmoco-ffi). UniFFI could generate Swift bindings and expose session events through callbacks. Package the Rust library as an XCFramework for macOS. For a C# Windows app, evaluate `uniffi-bindgen-cs` against the same interface, with `csbindgen` as an alternative for a C ABI.

### Audio and inference

Keep the capture callback allocation-free. One option is to capture with `cpal` and pass samples through an `rtrb` ring buffer to a worker. Compare `rubato` resampling and Silero voice activity detection against the [current baseline](../crates/localmoco-core/src/audio.rs).

| Area | Candidates to evaluate |
| --- | --- |
| Apple Silicon recognition | FluidAudio with Core ML for Parakeet, or `whisper.cpp` with Metal |
| Cross-platform recognition | ONNX Runtime or `sherpa-onnx` with CPU, DirectML, or CUDA where supported. Evaluate Moonshine, Parakeet, and Qwen3-ASR. |
| Local cleanup | `llama.cpp` or `mlx-swift` alongside the existing rule-based engine |

Keep weights out of installers. Before enabling downloads, pin the expected SHA-256 for each artifact in the [model registry](../crates/localmoco-core/src/models.rs) and verify it before loading.

### Evaluation

The [current harness](../crates/localmoco-bench/src/main.rs) replays fixed transcripts. For live recognition, pair short WAV fixtures with expected text. Cover everyday messages, code identifiers, self-corrections, background noise, and bilingual speech.

Report the hardware, model, and runtime alongside median and 95th percentile release-to-insertion latency. Track word error rate and the share of outputs that match the reference without edits. Compare against the [latency budget](architecture.md#performance-targets).

### Distribution

- **macOS.** Generate the app bundle with XcodeGen. Plan for Developer ID signing, hardened runtime, notarization with `notarytool`, and stapling. Keep the signing identity stable across updates to preserve microphone and Accessibility permissions. Evaluate Sparkle for updates and Homebrew Cask for installation.
- **Windows.** Evaluate WinUI 3 or `windows-rs` for the [planned app](../apps/windows/README.md), Microsoft Artifact Signing for signing, Velopack for updates, and WinGet for distribution.
