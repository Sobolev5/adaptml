# AdaptML 0.1.0 Status

| Feature | Status | Boundary |
|---|---|---|
| Windows x64, local WebView2 interface | Ready | The main EXE runs on CPU. |
| Light theme and menus | Ready | One theme. Icons are available in the main menu, context menus, and Command Palette. |
| Panels and layout restoration | Partial | Three splitters, moving the inspector and Explorer to opposite sides, hiding panels, reset, and layout persistence. Free docking and split editors are not available. |
| SQLite and workspace | Ready | Recent files, local draft, binary `.mlb`, and backup of a completed experiment. The backup opens through File. |
| Models | Ready for the verified architecture | Qwen2.5-0.5B-Instruct in one or more Safetensors files. Other architectures and GGUF were not tested. |
| CUDA and Metal | Partial | CPU and CUDA were verified on Windows. Metal verification requires a Mac. |
| Tokens and generation | Ready | UTF-8, token IDs, greedy decoding, seed, temperature, top-k, top-p, and repetition penalty. Custom chat-template editing and raw token input are not available. |
| Comparison | Ready | PCA, Logit Lens, first divergence, comparison on A's fixed tokens, and metrics for comparable prefixes. |
| Attention Explorer | Partial | Exact query row by head and average, A/B, and delta for shared context. The full matrix for all queries is not captured. |
| Neural debugger | Ready for instrumented stages | Pause, resume, stop, Layer/Into/Out/Token steps, and Run to Layer. Breakpoints at layer entry and exit with predicates. |
| Interventions | Ready | Contrastive steering, blending, knockout, attention boost, Quick Fix, and residual replacement or interpolation from A on aligned context. |
| Branches and replay | Ready | Variants with parent relationships are saved in `.mlb`. Replay reproduces input, settings, and edits. Restoring a live KV cache from a file is not available. |
| Scripts and sweeps | Ready within the JSON API | Steering, ablation, and patching; up to 24 measurements per run, cancellation, and export. Arbitrary code and Monaco are not integrated. |
| Artifacts and data | Ready within the stated scope | Weight metadata, the first 512 tensor values, Safetensors vector export, and individual reports. Compatibility with third-party engine CLIs requires verification. |
| Profiler and Problems | Partial | TTFT, wall time, per-layer CPU breakdown for attention and MLP, step count, and error log. VRAM use and per-layer GPU operation timings are not available. |
| Localization | Partial | Technical labels are in English; explanations and diagnostics are predominantly in Russian. No language switcher is available. |

## Current workflow additions

A collapsible Workflow panel, documents and datasets, retrieval, A/B capture, output-head LoRA, evaluation, and portable `.mlb` are available. Individual criteria and limitations are updated in [ACCEPTANCE_MATRIX.md](ACCEPTANCE_MATRIX.md) and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).
