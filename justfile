set shell := ["bash", "-cu"]

default:
    @just --list

# Run all Rust checks (format, clippy, tests)
check: fmt-check lint test

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

lint:
    cargo clippy --workspace --all-targets -- -D warnings

test:
    cargo test --workspace

# Run the local dictation latency & Zero-Edit Rate benchmark harness
bench:
    cargo run --release -p localmoco-bench

# Check third-party dependency licenses and advisories (requires cargo-deny)
deny:
    cargo deny check

# Generate the Xcode project from apps/macos/project.yml (macOS, requires xcodegen)
macos-project:
    xcodegen generate --spec apps/macos/project.yml

# Build the Rust FFI staticlib and Swift package directly (macOS)
macos-build:
    cargo build -p localmoco-ffi
    swift build --package-path apps/macos
