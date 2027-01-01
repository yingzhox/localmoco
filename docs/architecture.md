# Localmoco Architecture

## Design Goals

1. **Native feel, tiny packaging (<15 MB installer, <40 MB idle RAM):** No Chromium/Electron, no always-resident WebView.
2. **Sub-400ms perceived latency (p50):** Stream ASR while the user holds the hotkey so only the final tail remains on release.
3. **Close the local Zero-Edit Rate gap:** Combine fast local ASR with a tiny, hot-in-RAM cleanup model and strictly local active-app/IDE context.
4. **Cross-platform core from day one:** Share ~70–80% of logic between macOS and Windows in `crates/localmoco-core`.

## Pipeline & Latency Budget

```text
[Global Hotkey Press]
       │
       ▼
[Native Audio Capture (16kHz mono PCM)] ──► [VAD + Streaming ASR] (runs live while speaking)
       │                                            │
[Global Hotkey Release]                             ▼
       │                                   [Tail Flush: <150ms]
       │                                            │
       ├──► [Local Context Snapshot] ───────────────┤
       │    (active app, selected text,             ▼
       │     IDE symbols — strictly local)  [Cleanup Engine: <200ms]
       │                                    (local tiny LLM, or opt-in
       │                                     confidence-gated cloud)
       │                                            │
       ▼                                            ▼
[Floating HUD Feedback]                    [Native Text Injection: <30ms]
                                           (AXUIElement / UIA + clipboard fallback)
```

## Planned Engine Backends

- **macOS (Apple Silicon):** FluidAudio (CoreML / Apple Neural Engine for Parakeet TDT v3 & `parakeet-redux`), `whisper.cpp` (Metal), optional `mlx-swift` / `llama.cpp` tiny cleanup LLM.
- **Windows & CPU-everywhere:** `sherpa-onnx` / ONNX Runtime (DirectML / CPU) for Moonshine v2, Parakeet TDT / `parakeet-redux`, Qwen3-ASR; `llama.cpp` for local cleanup; optional Photon sidecar for NVIDIA workstations.
