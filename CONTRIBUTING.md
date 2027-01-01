# Contributing to Localmoco

A small, reproducible example is a good first contribution. For example, if cleanup changes a word it should preserve, show the input, expected text, and actual result. Use invented text and synthetic audio. Remove private app names, paths, and window contents from screenshots and logs.

## Find the right place

| Change | Start here |
| --- | --- |
| Audio, session state, cleanup, or privacy | [Rust core](crates/localmoco-core/src) |
| Replay cases and scoring | [Evaluation harness](crates/localmoco-bench/src/main.rs) |
| Interfaces between Rust and native apps | [Bindings crate](crates/localmoco-ffi/src/lib.rs) |
| Menu bar, overlay, and settings | [macOS preview](apps/macos/README.md) |

Read the [architecture](docs/architecture.md) before changing the boundary between Rust and a native app. Keep OS integration in the app and shared behavior in Rust. Keep model weights out of the repository and installer.

## Check your changes

Run commands from the repository root. For Rust, use the stable toolchain with `rustfmt` and `clippy`.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

If you use [just](https://github.com/casey/just), `just check` runs these three commands. [CI](.github/workflows/ci.yml) also runs `cargo deny check` for licenses and advisories and builds the macOS app.

For cleanup or scoring changes, add a regression case and compare the replay output before and after your change.

```sh
cargo run --release -p localmoco-bench
```

For macOS changes, build with Swift 6 on macOS 14 or later and [try the affected states](apps/macos/README.md).

```sh
swift build --package-path apps/macos
```

## Open a pull request

Keep the change focused. Explain the problem, how to reproduce it, and which checks you ran. Include a screenshot for visible changes and call out anything you couldn’t verify. Start the commit message with why the change matters. Use Git trailers such as `Tested:` and `Not-tested:` to record verification and gaps.
