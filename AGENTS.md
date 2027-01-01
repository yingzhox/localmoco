# Localmoco Working Agreement

## Architecture Invariants

1. **Shared core in Rust (`crates/localmoco-core`)**: Audio framing, VAD orchestration, transcription and cleanup traits, local context merging, and dictation session state belong in `localmoco-core`. Keep it platform-agnostic and unit-testable on Linux, macOS, and Windows.
2. **Thin native shells (`apps/macos`, `apps/windows`)**: Platform shells own only OS integration—global hotkeys (`CGEventTap` / Win32 hooks), non-activating floating HUD (`NSPanel` / `WS_EX_NOACTIVATE`), active-app context (`AXUIElement` / UI Automation), and text injection. Never duplicate core state transitions in UI code.
3. **FFI boundary (`crates/localmoco-ffi`)**: All cross-language calls cross a small, explicit boundary in `localmoco-ffi`. Keep unsafe code isolated and documented.
4. **Latency budget**: Target **<400ms p50** from hotkey release to injected text. Prefer streaming ASR over batch-after-release, and keep the audio capture callback allocation-free.
5. **Privacy by default**: Audio and window context never leave the device unless the user explicitly enables an opt-in cloud refinement provider and the active app is not on the privacy blocklist.
6. **Model downloads**: Never commit or bundle ML weights in the app installer; download and verify checksums on first run.

## Checks

Before merging any change to Rust crates:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
