<p align="center">
  <img src="docs/design/brand/Localmoco.png" width="96" alt="Localmoco">
</p>

<h1 align="center">Localmoco</h1>

<p align="center">
  <strong>On-device voice dictation for the desktop</strong> · Developer preview
</p>

<p align="center">
  <a href="https://github.com/yingzhox/localmoco/actions/workflows/ci.yml"><img src="https://github.com/yingzhox/localmoco/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-53657d" alt="Apache License 2.0"></a>
</p>

![macOS overlay preview showing listening, a partial transcript in Cursor, and local refinement](docs/design/macos-overlay.jpg)

Localmoco is built around push-to-talk dictation. Hold a key to speak, then release it to insert text without leaving your app.

**Available today** — a macOS preview with simulated speech and a separate Rust engine you can test locally. Live dictation and text insertion are in development. A [Windows app](apps/windows/README.md) is planned.

## Try it locally

Run these commands from the repository root. Neither preview needs model downloads or an API key.

### Preview the macOS app

Run the debug build on macOS 14 or later with Swift 6.

```sh
swift run --package-path apps/macos Localmoco
```

Click the Localmoco keycap-wave icon in the menu bar and choose **Preview HUD State → Streaming + Context**. The menu bar icon switches from its outlined keycap state to a solid cutout while dictation is active, and the overlay shows a sample sentence while your editor keeps focus. See the [macOS guide](apps/macos/README.md) for other preview states and settings.

### Run the Rust engine

With stable Rust on macOS, Linux, or Windows, run the tests and replay the English and Chinese-English examples.

```sh
cargo test --workspace
cargo run --release -p localmoco-bench
```

The [replay harness](crates/localmoco-bench/src/main.rs) uses synthetic audio and fixed transcripts. Its timings exclude model inference and insertion into an app.

Look for `ZER: PASS` when the cleaned text matches the reference. The `mail-self-correct` case currently shows `EDIT` because the cleanup rules remove “uh” but leave both “Tuesday” and the spoken correction to “Wednesday”.

## How it works

- **Native interface.** SwiftUI and AppKit keep the controls in the menu bar. A floating panel shows progress without taking keyboard focus.
- **Shared engine.** The [Rust core](crates/localmoco-core/src) handles audio framing, voice activity detection, session state, and text cleanup. The [bindings crate](crates/localmoco-ffi) will connect it to the native apps.
- **Privacy.** The [routing policy](crates/localmoco-core/src/context.rs) keeps processing local by default and blocks cloud refinement for protected apps. No cloud provider is connected.
- **Brand & icons.** The **Steel Pulse Key** app icon (`docs/design/brand/Localmoco.png`, `.icns`, `.ico`) pairs a brushed-steel push-to-talk keycap with Localmoco's voice resonance wave, matched by monochrome menu bar templates for [idle](docs/design/brand/MenuBarIdleTemplate.svg) and [active dictation](docs/design/brand/MenuBarActiveTemplate.svg).

Read the [architecture](docs/architecture.md) for the streaming design and latency targets, or explore the [interactive design study](docs/design/README.md).

## Contributing

The [contributor guide](CONTRIBUTING.md) covers setup, checks, and how to submit a change. For bug reports, please use synthetic examples so private speech and window contents stay off GitHub.

## License

[Apache License 2.0](LICENSE). Section 6 covers use of the Localmoco name and logo.
