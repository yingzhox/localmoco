# Localmoco architecture

The [Rust core](../crates/localmoco-core/src) and [macOS preview](../apps/macos/README.md) run independently today. The [bindings crate](../crates/localmoco-ffi/src/lib.rs) exposes version and sample rate helpers in Rust. Native bindings, microphone capture, speech model inference, and insertion into other apps are planned.

## A dictation session

[`DictationSession`](../crates/localmoco-core/src/pipeline.rs) owns the transition from idle to recording to finalizing and back to idle. Native apps will supply OS events through the bindings and display the resulting state.

1. **Start.** The shell identifies the focused app and supplies local context. The session resets the recognizer and snapshots the language preference.
2. **Speak.** The [audio layer](../crates/localmoco-core/src/audio.rs) provides resampling, framing, and energy-based voice activity detection. The session accepts 16 kHz mono audio and can return partial transcripts for the overlay.
3. **Release.** The session finalizes the transcript, selects a cleanup route, and returns the raw and cleaned text. The shell is responsible for inserting the final text at the caret.

Canceling a recording resets the recognizer and returns the session to idle without producing text to insert.

The [engine traits](../crates/localmoco-core/src/engine.rs) let tests supply a recognizer and cleanup engine without installing models. [Rule-based cleanup](../crates/localmoco-core/src/cleanup.rs) removes standalone fillers and normalizes whitespace. For example, “uh hey can we push the standup to 10:30” becomes “hey can we push the standup to 10:30”.

## Privacy boundary

The [policy](../crates/localmoco-core/src/context.rs) defaults to local processing. A cloud route requires explicit opt-in, a confidence score below the configured threshold, and an app ID outside the blocklist. The default blocklist includes 1Password, Keychain Access, Terminal, and Ghostty. Selecting a route does not send data anywhere. There is no cloud provider in the repository.

## Performance targets

The goal is **under 400 ms at the median** from key release to inserted text. Streaming recognition during speech leaves only the last audio frames to process on release.

| Work after release | Target |
| --- | ---: |
| Finish speech recognition | <150 ms |
| Clean up the transcript | <200 ms |
| Insert text | <30 ms |

The [replay harness](../crates/localmoco-bench/src/main.rs) times `finish()` with a simulated recognizer and deterministic cleanup. Measuring the full budget requires a live model and a native insertion path.

Other design goals include an installer under 15 MB without model weights and idle memory below 40 MB. See the [toolchain notes](toolchain.md) for runtime and distribution options.
