# Localmoco Local ASR & Cleanup LLM Benchmarks

Apple Silicon benchmark results for Localmoco's candidate local Speech-to-Text (ASR) and specialized Dictation Cleanup LLM models, measured against our product targets: **`<500 MB` active RAM**, **`<400 ms p50` release-to-paste latency**, **`>=75%` Zero-Edit Rate (ZER)**, and **privacy by default**.

## Environment & Methodology

- **Hardware / OS:** Apple M4 Pro, 48 GB unified memory, macOS 26.6.2 (`25G83`).
- **Runtimes (each model measured in an isolated subprocess):**
  - **Cleanup LLMs:** `llama-cpp-python 0.3.38` compiled with Metal (`-DGGML_METAL=on`), `n_gpu_layers=-1`, `n_ctx=1024`, greedy decoding (`temperature=0.0`), warm KV prefix cache.
  - **ASR:** `moonshine-voice 0.1.6` (streaming ONNX), `onnxruntime 1.32.0` (4 CPU threads), `sherpa-onnx 2.0.4` (4 CPU threads), `FluidAudio 0.18.8` (CoreML / ANE), `fermion-research 0.3.47` (Apple Silicon MLX), and native macOS 26 `SpeechAnalyzer`.
  - **Baseline (`rules-only`):** `cargo run --release -p localmoco-bench` ([`crates/localmoco-bench/src/main.rs`](../crates/localmoco-bench/src/main.rs)).
- **Memory metrics:** On macOS, Activity Monitor "Memory" tracks `phys_footprint` (dirty heap + Metal/CoreML GPU buffers), whereas `Peak RSS` (`ru_maxrss`) also includes clean file-backed `mmap` pages for GGUF/ONNX weights. Both are reported.
- **20-case eval suite:** 4 cases each across `chat` (Slack casual), `email` (Mail formal + ITN), `code` (`camelCase`/`snake_case`/paths/CLI flags), `self-corr` (`"at 3, no wait, 4 pm"`, `"Tuesday actually Wednesday"`, `"HashMap scratch that BTreeMap"`), and `bilingual` (EN+中文 code-switching), including 2 question-guard anti-hallucination traps.
- **Audio fixtures:** 11 clean 16 kHz mono WAVs synthesized via macOS `say` (`Samantha`, `Daniel`, `Tingting`), 4 noisy (~12 dB SNR pink noise) variants, and a 35.5-second continuous long-form monologue. Because synthetic TTS is cleaner than live microphone speech, published Open ASR Leaderboard / LibriSpeech figures are shown alongside local measurements.

---

## 1. Public Real-Speech ASR Benchmark (160 Human Utterances, Open ASR Splits + ASCEND)

Evaluated in isolated processes on **160 real human speech utterances** (`12.3 min` total, `1.2–15 s` each, 16 kHz mono WAV) from four public academic / Open ASR Leaderboard test splits, scored uniformly with corpus-level Open ASR-style English normalization and Mixed Error Rate (EN words + CJK chars) on `CAiRE/ASCEND`:

- **`openslr/librispeech_asr` (`test.other`):** 40 clips (`218.1 s`) — challenging accents & acoustics.
- **`edinburghcstr/ami` (`ihm / test`):** 40 clips (`141.2 s`) — spontaneous conversational meetings (closest to live dictation).
- **`distil-whisper/earnings22` (`chunked / test`):** 40 clips (`243.1 s`) — real business/financial jargon & proper nouns.
- **`CAiRE/ASCEND` (`main / test`, mixed ZH+EN):** 40 clips (`135.3 s`) — spontaneous Mandarin–English code-switching.

| Model ID | LibriSpeech Other | AMI IHM | Earnings22 | **EN Macro WER** | **ASCEND ZH-EN MER** | Finish p50 / p95 (ms) | RTF | `phys_footprint` / Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`parakeet-redux-coreml`** (`.cpuAndGPU`) | **2.4%** | **9.9%** | **11.9%** | **8.1%** | — | 70.6 / 86.9 | 0.0148 | **286.8 / 386.0 MB** |
| **`sensevoice-small`** (`sherpa-onnx` INT8) | 4.7% | 11.8% | 14.1% | **10.2%** | **21.6%** | 47.1 / 105.1 | **0.0120** | 628.0* / 977.4 MB |
| **`moonshine-v2-en-onnx`** (Medium Streaming) | 3.0% | 19.0% | 16.0% | **12.7%** | — | 76.4 / 229.6 | 0.2374 | 588.0 / 982.8 MB |
| **`moonshine-streaming-small-en`** | 4.2% | 20.0% | 16.9% | **13.7%** | — | 49.2 / 99.3 | 0.1126 | **462.0** / 697.5 MB |
| **`parakeet-realtime-eou-120m`** (`FluidAudio`) | 10.2% | 24.6% | 23.7% | **19.5%** | — | **6.7 / 8.5** | 0.0860 | **254.9 / 441.3 MB** |
| **`apple-speech-analyzer`** (macOS 26.6.2) | 16.5% | 12.7% | 31.6% | **20.3%** | — | 101.5 / 165.6 | 0.0218 | **— / 22.8 MB** (app RSS) |
| **`moonshine-streaming-tiny-en`** | 8.4% | 30.2% | 24.0% | **20.9%** | — | 24.2 / 44.8 | 0.0622 | **292.0 / 360.8 MB** |
| **`sherpa-zipformer-bilingual-zh-en`** | 18.2% | 97.4% | 53.6% | **56.4%** | **66.7%** | 23.2 / 29.0 | 0.0336 | **263.0 / 479.4 MB** |

*\*`sensevoice-small` stays at `348 MB` `phys_footprint` on `<=6 s` dictation clips via direct `onnxruntime`; across 10–15 s clips in `sherpa-onnx`, the BFCArena grows to `628 MB`.*

### Key Real-Speech Takeaways
- **#1 Overall English ASR (`<500 MB`):** **`parakeet-redux-coreml` (`.cpuAndGPU`)** leads every single English split (**8.1% EN Macro WER** — `2.4%` LibriSpeech Other, `9.9%` AMI, `11.9%` Earnings22), at `70.6 ms` p50 (`68×` real-time) and only **`286.8 MB` `phys_footprint`** (`386 MB` Peak RSS).
- **#1 Bilingual (EN+中文) & #2 Overall English:** **`sensevoice-small`** achieves **10.2% EN Macro WER** (beating Moonshine Small/Medium and Apple SpeechAnalyzer on real English!) and **21.6% MER on `CAiRE/ASCEND`** — **3.1× better** than `sherpa-zipformer-bilingual-zh-en` (`66.7%` MER) at `47.1 ms` p50 (`83×` real-time).
- **Best Streaming English (`<500 MB`):** **`moonshine-streaming-small-en`** (`13.7%` EN Macro WER, `49.2 ms` p50, `462 MB`) for accuracy, or **`parakeet-realtime-eou-120m`** (`19.5%` WER, **`6.7 ms`** finalize, `255 MB`) for ultra-low-latency streaming. **`apple-speech-analyzer`** remains unbeatable for zero-download / `23 MB` in-app RAM and is strong on conversational speech (`12.7%` AMI), though weaker on dense domain jargon (`31.6%` Earnings22).

---

## 1b. Synthetic & Stress-Test ASR Comparison (11 Clean + Noisy 12 dB + 35.5 s Long-Form)

| Model ID | Source / Runtime | Download (MB) | `phys_footprint` (MB) | Peak RSS (MB) | TTFT p50 (ms) | Finish / Utt. p50 / p95 (ms) | RTF | Clean EN WER | Clean ZH-EN WER | Noisy 12 dB WER | 35.5 s Long-Form WER (ms / RTF) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`moonshine-streaming-small-en`** | Measured (ONNX CPU) | 170 | **304** | **453** | 25.1 | **58.4 / 89.6** | **0.0187** | **12.5%** (6/8 exact) | — | — | — |
| **`moonshine-streaming-tiny-en`** | Measured (`moonshine-voice`) | **45** | **190** | **259** | **13.0** | **33.0 / 34.5** | 0.0548 | **13.9%** (5/8 exact) | — | 24.3% | 39.8% (`7,594 ms`, 0.214) |
| **`apple-speech-analyzer`** | Measured (macOS 26.6.2) | **0** | **~21** (app RSS) | **21** | 36.8 | **96.4 / 240.5** (119.5 warm) | 0.0308 | **14.6%** (5/8 exact) | — (romanizes ZH) | — | — |
| **`sherpa-zipformer-bilingual-zh-en`** | Measured (`sherpa-onnx`) | 199 | **43** | 508 | 17.0 | **18.7 / 34.4** | 0.0341 | 26.7% | 30.1% | 45.1% | 22.4% (`922 ms`, 0.026) |
| **`parakeet-realtime-eou-120m`** | Measured (`FluidAudio` ANE) | 220 CoreML (137 ONNX) | **281** | 640 | 76.7 | **6.8 / 8.3** | 0.0844 | 30.2% | — | — | — |
| **`moonshine-v2-en-onnx`** | Measured (`moonshine-voice`) | 269 | 687 (`>500`) | 960 | 32.1 | 88.9 / 114.3 | 0.1424 | **8.3%** (6/8 exact) | — | — | — |
| **`parakeet-redux-coreml`** | Measured (`FluidAudio`) | 214 CoreML (178 raw) | 874 (`>500`) | 2,525 | 61.3 | **61.3 / 67.8** | 0.0207 | **8.0%** (5/8 exact) | — | — | — |
| **`sensevoice-small`** | Measured (`sherpa-onnx`) | 240 | 966 (`>500`) | 992 | — (offline) | **41.8 / 76.5** | **0.0131** | **11.1%** (6/8 exact) | **9.0%** (best!) | 22.2% | **15.3%** (`382 ms`, 0.011) |
| **`phonon-2.5-en`** | Measured (`fermion` MLX) | **158** | 3,761 (`>500`) | 2,662 | — (offline) | **48.3 / 245.9** | **0.0161** | **9.7%** (6/8 exact) | — | **13.9%** (3/4 exact!) | **15.3%** (`233 ms`, 0.0066) |
| **`phonon-2.5`** (25 EU langs) | Measured (`fermion` MLX) | **156** | 3,825 (`>500`) | 2,713 | — (offline) | **32.1 / 73.0** | **0.0111** | **9.7%** (6/8 exact) | — | **13.9%** (3/4 exact!) | **15.3%** (`255 ms`, 0.0072) |
| `voxnexus-asr-en-24m` | Ref (HF `gated=auto`) | 27 | ~100 (est.) | — | — | ~75 (est.) | — | Ref: 9.0% Open ASR | — | — | — |

### Key ASR Takeaways
- **Best `<500 MB` English ASR:** `moonshine-streaming-small-en` (`12.5%` synth WER, `304 MB`, `58 ms`) and `moonshine-streaming-tiny-en` (`13.9%` WER, `190 MB`, `33 ms` tail, `45 MB` dl). Both beat `apple-speech-analyzer` (`14.6%` WER, `96 ms`, `0 MB` dl / `21 MB` app RSS) on this suite, while `apple-speech-analyzer` stays unbeatable on zero-download / minimal in-app RAM.
- **CoreML & MLX RAM surprises:** `parakeet-redux-coreml` hit `ANECCompile() FAILED` on macOS 26.6.2 (`874 MB` `phys_footprint`, `2.5 GB` Peak RSS), and `phonon-2.5` unpacked into `3.76–3.83 GB` under Python MLX despite its `156–158 MB` download (though Phonon-2.5 led noisy audio at `13.9%` WER and ran 35.5 s audio at `152×` real-time).
- **Bilingual (EN+中文) ASR:** `sensevoice-small` cut EN+中文 WER by **3.3×** vs `sherpa-zipformer-bilingual-zh-en` (`9.0%` vs `30.1%`) at `41.8 ms` p50, at the cost of `966 MB` `phys_footprint` and non-streaming utterance decoding.

---

## 2. Dictation Cleanup LLM Comparison (Apple M4 Pro, Metal)

| Model ID (Prompt Mode) | Arch / License | Download (MB) | `phys_footprint` (MB) | Peak RSS (MB) | TTFT p50 (ms) | p50 / p95 (ms) | tok/s | ALL Exact / Norm ZER | EN Norm ZER / MC / No-Halluc | ZH-EN Exact / Norm ZER / MC | Avg WER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`flowscribe-350m-q4`** (`flowscribe-native`) | Granite-4.0-H-350M (Mamba-2) · Apache-2.0 | **223** | **244** | **430** (`<500`!) | 28.8 | 101.5 / 129.1 | 181.3 | 25.0% / 70.0% | **87.5% / 100% / 100%** | 0.0% / 0.0% / 50% | 32.9% |
| **`flowscribe-350m-q8`** (`flowscribe-native`) | Granite-4.0-H-350M (Mamba-2) · Apache-2.0 | 366 | **240** | 561 | 27.8 | 104.0 / 135.8 | 169.5 | 25.0% / 70.0% | **87.5% / 100% / 100%** | 0.0% / 0.0% / 25% | 45.9% |
| **`spokenly-cleanup-1`** (`spokenly-native`) | Qwen3-0.6B-Base (Q8_0) · Apache-2.0 | 639 | **341** | 907 | **12.3** | **69.1 / 116.0** | 212.7 | **45.0% / 70.0%** | 68.8% / 93.8% / 87.5% | **75.0% / 75.0% / 100%** | **17.8%** |
| **`s1-mini-q4`** (`semi-formal`) | Qwen3-0.6B (Q4_K_M) · Apache-2.0 (attr.) | 484 | 356 | 777 | 13.6 | **67.8 / 89.1** | 234.5 | 20.0% / 70.0% | **75.0% / 87.5% / 93.8%** | 0.0% / 50.0% / 75% | 30.5% |
| **`s1-mini-q4`** (`native` mixed) | Qwen3-0.6B (Q4_K_M) · Apache-2.0 (attr.) | 484 | 359 | 780 | 14.1 | **64.6 / 92.3** | 236.1 | **55.0%** / 65.0% | 62.5% / 93.8% / 75.0% | **75.0% / 75.0% / 100%** | **16.7%** |
| **`openvoice-cleanup-0.6b`** (`plain`) | Qwen3-0.6B (Q8_0) · Apache-2.0 | 639 | 358 | 924 | 13.6 | 80.9 / 104.5 | 190.4 | 20.0% / 65.0% | **81.2% / 93.8% / 100%** | 0.0% / 0.0% / 50% | 37.9% |
| `qwen3-0.6b-q4` (`plain`, un-finetuned) | Qwen3-0.6B (Q4_K_M) · Apache-2.0 | 397 | 355 | 693 | 14.1 | 62.9 / 82.8 | 226.8 | 20.0% / 45.0% | 43.8% / 81.2% / 68.8% | 50.0% / 50.0% / 75% | 37.5% |
| `lfm2-700m-q4` (`plain`, un-finetuned) | LFM2-700M (Q4_K_M) · LFM Open | 469 | **204** | 614 | 32.4 | 99.8 / 442.0 | **287.7** | 5.0% / 5.0% | 6.2% / 50.0% / 37.5% | 0.0% / 0.0% / 0% | 235.2% |
| **`rules-only`** (Rust release) | Deterministic · Apache-2.0 | **0** | **0** | — | 0.01 | **0.01 / 0.03** | — | 40.0% / 65.0% | — (100% no-halluc) | 50.0% exact | 28.7% |

### Key Cleanup Takeaways & Prompt Requirements
- **Specialized dictation fine-tunes demolish raw sub-1B base models** (`87.5%` / `81.2%` / `75.0%` EN norm ZER vs `43.8%` for base `qwen3-0.6b-q4` and `6.2%` for base `lfm2-700m-q4`).
- **Model-specific prompt adapters are mandatory:** Sending `build_cleanup_prompt()`'s `App: ... | Tone: ...` headers caused `openvoice-cleanup` and `lfm2` to echo headers (`0%` ZER), and `s1-mini-q4` requires `<|im_start|>assistant\n<think>\n\n</think>\n\n` (`enable_thinking=False`) plus its exact `[Styling:] [Structure:] [Context:]` control line.
- **`FlowScribe-350M-Q4_K_M`** is the top `<500 MB` English cleaner (`223 MB` dl, `244 MB` `phys_footprint`, `87.5%` EN norm ZER, native `<vocab=...>` support). **`Spokenly Cleanup 1`** is the top EN+中文 cleaner (`75.0%` ZH-EN exact ZER, the only model to resolve the Chinese self-correction).

---

## 3. Chained End-to-End (`ASR → Cleanup LLM`) Evaluation

Real raw ASR hypotheses piped directly into the cleanup LLMs and scored against final intended text:

| Chained Stack | Scope | Combined `phys_footprint` | Est. Release → Paste p50 | Raw ASR WER | **E2E Final WER** | **E2E Norm ZER** | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`moonshine-streaming-tiny-en` → `flowscribe-350m-q4`** | EN (8) | **434 MB** (`<500`!) | **~150 ms** (`<400`!) | 37.4% | **16.1%** (−57%) | **75.0%** (`>=75%`!) | **Passes all 3 targets combined** (`268 MB` dl, MIT + Apache-2.0) |
| **`moonshine-streaming-small-en` → `flowscribe-350m-q4`** | EN (8) | 548 MB | **~175 ms** | 36.5% | **13.2%** (−64%) | **75.0%** | Best cross-platform EN quality/size balance |
| **`phonon-2.5-en` → `flowscribe-350m-q4`** | EN (8) | 4,005 MB (MLX) | **~165 ms** | 32.4% | **11.1%** (−66%) | **87.5%** (7/8!) | Highest EN accuracy & noise robustness (high RAM) |
| **`sensevoice-small` → `spokenly-cleanup-1`** | EN+中文 (11) | 1,307 MB | **~126 ms** | 26.5% | **12.1%** (−54%) | **54.5%** | Best EN+中文 accuracy (high RAM) |
| **`sherpa-zipformer-bilingual-zh-en` → `spokenly-cleanup-1`** | EN+中文 (11) | **384 MB** (`<500`!) | **~103 ms** | 46.8% | 35.1% (−25%) | 27.3% | Passes `<500 MB` combined for EN+中文 |

---

## 4. Verified RAM Optimization Experiments (Apple M4 Pro)

Every proposed RAM mitigation was tested in isolated subprocesses before encoding the winning defaults into `RuntimeMemoryConfig` ([`crates/localmoco-core/src/config.rs`](../crates/localmoco-core/src/config.rs)):

| Model / Engine | Optimization Tested | Before (`phys_footprint` / Peak RSS) | **After (`phys_footprint` / Peak RSS)** | Latency / Load Impact | Verdict |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`parakeet-redux-coreml`** | `MLModelConfiguration.computeUnits = .cpuAndGPU` | 874 MB / 2,525 MB (`161 s` cold, ANE fail) | **342 MB / 457 MB** (**−61% / −82%!**) | Cold load `161 s -> 1.18 s` (137× faster); `71.4 ms` p50 | **KEEP** — restores `<500 MB` tier! |
| **`sensevoice-small`** | Direct `onnxruntime` on `<=15 s` utterances (avoiding 35 s arena spike) | 966 MB / 992 MB | **348 MB / 376 MB** (**−64% / −62%!**) | `36.5 ms` p50 | **KEEP** — restores `<500 MB` tier! |
| **`s1-mini-q4`** (`llama.cpp`) | `n_ctx = 512`, `type_k/v = Q8_0`, `flash_attn`, `use_mmap = true` | 338 MB / 758 MB | **255 MB / 683 MB** (**−25%**) | Cold load `327 ms -> 146 ms` (2.2× faster) | **KEEP** |
| **`spokenly-cleanup-1`** (`llama.cpp`) | `n_ctx = 512`, `type_k/v = Q8_0`, `flash_attn`, `use_mmap = true` | 335 MB / 901 MB | **256 MB / 832 MB** (**−24%**) | Cold load `374 ms -> 155 ms` (2.4× faster) | **KEEP** |
| **`flowscribe-350m-q4`** (`llama.cpp`) | `n_ctx = 512`, `type_k/v = Q8_0`, `flash_attn`, `use_mmap = true` | 230 MB / 416 MB | **226 MB / 415 MB** | Cold load `244 ms -> 111 ms` (2.2× faster); `96.8 ms` p50 | **KEEP** |
| **`phonon-2.5-en`** (`fermion` MLX) | `mx.set_cache_limit(64 MB)` + `mx.clear_cache()` | 3,761 MB / 2,662 MB | **2,249 MB / 2,112 MB** (**−40%**) | `32.7 ms` p50 | **EXCLUDED** from product catalog (`>2 GB` MLX footprint due to `1.24 GB` unpacked tensors) |
| `llama.cpp` `use_mmap = false` | Disabling `mmap` with Metal offload | 230 MB / 416 MB | **495 MB / 475 MB** (**+115% WORSE!**) | — | **REJECT** — Apple Silicon unified memory relies on zero-copy `mmap` |
| `onnxruntime` `no_arena` / `shrink` | Disabling `BFCArena` / per-run shrink on 3–6 s clips | 348 MB (SenseVoice) / 382 MB (Moonshine) | **395–451 MB** (**WORSE** + slower) | `+15–19 ms` slower | **REJECT** — keep default `BFCArena` + cap segment length to `<=15 s` |

---

## 5. Opt-In Cloud Boost Cleanup Benchmark (OpenRouter, 11 Models)

Evaluated on the exact same 20-case dictation cleanup & contextual rewrite suite (`chat`, `email`, `code`, `self-corr`, `bilingual` EN+中文 + question-guard traps) to quantify the quality vs. latency trade-off of optional cloud text cleanup (audio always stays local):

| Model | Mode / Provider | TTFT p50 | Total p50 / p95 | ALL Exact / Norm ZER | EN Norm ZER | ZH-EN Norm ZER | MC | No-Halluc | Avg WER | Est. Price (in / out per 1M) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`google/gemma-4-26b-a4b-it`** ★ | **Cloud (Keep-Alive: CoreWeave/NextBit)** | **323 ms** | **373 / 558 ms** | **55.0% / 90.0%** | **87.5%** | **100.0%** | **100%** | **100%** | **1.0%** | **\$0.033 / \$0.12** |
| **`anthropic/claude-haiku-4.5`** | Cloud (Anthropic, cold TLS) | 947 ms | 1,059 / 1,391 ms | **60.0% / 85.0%** | 81.2% | **100.0%** | **100%** | **100%** | 3.9% | \$1.00 / \$5.00 |
| **`openai/gpt-4.1-nano`** | Cloud (Azure, cold TLS) | 1,214 ms | 1,364 / 1,835 ms | 30.0% / 85.0% | **87.5%** | 75.0% | 95% | 95% | 5.1% | \$0.10 / \$0.40 |
| **`mistralai/mistral-small-2603`** | Cloud (Mistral, cold TLS) | 1,175 ms | 1,294 / 1,721 ms | **65.0%** / 80.0% | 81.2% | 75.0% | 95% | 95% | 4.3% | \$0.15 / \$0.60 |
| **`google/gemini-2.5-flash-lite`** | Cloud (Google AI Studio, cold TLS) | 868 ms | 982 / 1,621 ms | 40.0% / 80.0% | **87.5%** | 50.0% | 90% | **100%** | 11.5% | \$0.10 / \$0.40 |
| **`meta-llama/llama-4-scout`** | Cloud (DeepInfra, cold TLS; 6× 429s) | 796 ms | 1,048 / 1,323 ms | 57.1% / 78.6% | 81.8% | 66.7% | **100%** | **100%** | 2.4% | \$0.10 / \$0.30 |
| **`thinkingmachines/inkling-2-mini`** | Cloud (Inferact/PrimeIntellect, cold TLS) | 839 ms | 895 / 1,047 ms | 45.0% / 75.0% | 68.8% | **100.0%** | **100%** | **100%** | 8.6% | **\$0.025 / \$0.10** |
| **`openai/gpt-oss-120b`** | Cloud (Keep-Alive: Cerebras) | 402 ms | **409 / 573 ms** | 35.0% / 70.0% | 75.0% | 50.0% | 85% | 85% | 17.4% | \$0.09 / \$0.36 |
| **`qwen/qwen3-30b-a3b`** | Cloud (DeepInfra, cold TLS) | 774 ms | 836 / 1,155 ms | 25.0% / 70.0% | 81.2% | 25.0% | 90% | **100%** | 17.3% | \$0.12 / \$0.50 |
| **`meta-llama/llama-3.3-70b-instruct`** | Cloud (CoreWeave, cold TLS) | 689 ms | 822 / 1,050 ms | 15.0% / 60.0% | 68.8% | 25.0% | 90% | 95% | 13.2% | \$0.59 / \$0.79 |
| `thinkingmachines/inkling-2-small` | Cloud (Keep-Alive: Cerebras/Together) | 1,379 ms | 1,379 / 1,576 ms | 0.0% / 5.0%\* | 6.2%\* | 0.0%\* | 5%\* | 5%\* | 95.0%\* | \$0.19 / \$1.50 |
| **`flowscribe-350m-q4`** *(Local ref)* | **Local M4 Pro Metal (226 MB RAM)** | **29 ms** | **97 / 129 ms** | 25.0% / 70.0% | **87.5%** | 0.0% | 90% | **100%** | 32.9% | **\$0** |
| **`spokenly-cleanup-1`** *(Local ref)* | **Local M4 Pro Metal (256 MB RAM)** | **23 ms** | **69 / 100 ms** | 15.0% / 55.0% | 50.0% | 75.0% | 80% | 90% | 21.7% | **\$0** |

*\*`inkling-2-small` rejected `reasoning.effort = "none"` (HTTP 400) and spent the 160-token budget on internal thinking tokens without emitting final text.*

### Key Cloud Boost Takeaways
- **Best opt-in Cloud Boost model:** **`google/gemma-4-26b-a4b-it`** — **90.0% ALL Norm ZER** (**87.5% EN + 100% ZH-EN**), **55.0% Exact ZER** (`2.2×` local), **1.0% Avg WER**, **100% MC / No-Halluc**, and **373 ms p50** over HTTP keep-alive (~**\$0.008 per 1,000 dictations**).
- **Keep-Alive matters:** Persistent HTTP keep-alive cut `gemma-4-26b-a4b-it` latency from `803 ms` (cold TLS) to `373 ms` p50 — giving ~**444 ms** total release-to-paste when paired with local `parakeet-redux-coreml` (`71 ms`).
- **Local default stays undefeated on speed & privacy:** `flowscribe-350m-q4` (`97 ms` p50, `87.5%` EN Norm ZER) remains the best default for instant, private English dictation; `gemma-4-26b-a4b-it` is ideal as the opt-in Cloud Boost escalation target for bilingual EN+中文 or low-confidence/complex rewrites.

---

## Reproducing the Built-In Harness

```bash
cargo run --release -p localmoco-bench            # 20-case rules-only baseline
cargo run --release -p localmoco-bench -- --json  # machine-readable summary
cargo run --release -p localmoco-bench -- --catalog
```
