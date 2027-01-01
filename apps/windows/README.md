# Localmoco Windows Shell (Planned)

Thin native Windows 10/11 shell (WinUI 3 or `windows-rs` + DirectComposition) linked against `crates/localmoco-ffi`.

## Planned Responsibilities

- System tray icon and settings window
- Non-activating floating recording pill (`WS_EX_NOACTIVATE | WS_EX_TOPMOST`)
- Global push-to-talk hotkey hook
- Local focused-control context via Windows UI Automation and text injection (`SendInput` + clipboard restore fallback)
- Hardware-aware local ASR (`sherpa-onnx` DirectML/CPU for Moonshine v2 & `parakeet-redux`, plus optional Photon sidecar on NVIDIA GPUs)
