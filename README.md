# Localmoco

Fast, private, native desktop voice dictation powered by small local speech and cleanup models.

- **Native UX, tiny footprint:** Shared Rust core bridged to thin native shells (SwiftUI + AppKit on macOS; WinUI 3 on Windows). No Electron, no embedded WebView.
- **Local-first streaming:** Designed for sub-400ms hotkey-release turnaround using modern small open ASR models (Parakeet TDT v3 / `parakeet-redux`, Moonshine v2, Qwen3-ASR) paired with a lightweight local cleanup model and strictly local window/IDE context.
- **Optional hybrid boost:** Clean engine traits allow opt-in, confidence-gated cloud refinement later without sending audio from private apps.

## Repository Layout

```text
localmoco/
├── crates/
│   ├── localmoco-core/   # Shared Rust engine: session state machine, audio types, ASR/cleanup traits, context
│   ├── localmoco-ffi/    # Thin FFI boundary crate (UniFFI / C-ABI) for Swift & Windows shells
│   └── localmoco-bench/  # Latency, WER, and Zero-Edit Rate (ZER) eval harness
├── apps/
│   ├── macos/            # Native SwiftUI + AppKit shell + XcodeGen project.yml
│   └── windows/          # Planned native Windows shell (WinUI 3 / windows-rs)
└── docs/
    ├── architecture.md   # Pipeline design and <400ms perceived latency budget
    └── toolchain.md      # Recommended 2027 build, signing, and inference toolchain
```

## Development

```bash
# With mise + just:
just check        # fmt-check + clippy -D warnings + test
just bench        # run latency / WER / ZER eval harness

# Or directly with Cargo:
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

On macOS (Xcode 16+ / Swift 6+):

```bash
just macos-build    # swift build --package-path apps/macos
just macos-project  # generate .xcodeproj from apps/macos/project.yml
```

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE). The **Localmoco** name and logo are excluded from the license grant (Section 6).
