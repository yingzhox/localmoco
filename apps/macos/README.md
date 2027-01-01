# Localmoco macOS Shell

Thin native SwiftUI + AppKit shell for macOS 14+.

## Responsibilities

- Menu bar presence (`MenuBarExtra` / `NSStatusItem`) with `.accessory` activation policy
- Non-activating floating recording pill (`NSPanel` over full-screen Spaces)
- Global hotkey listener (`CGEventTap`)
- Strictly local focused-app context reading (`AXUIElement`) and text injection
- UniFFI linkage to `crates/localmoco-ffi`

## Build (on macOS)

```bash
swift build --package-path apps/macos
```
