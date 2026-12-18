# Architecture

- `src/main.rs` launches the EXE, locates the model folder next to the EXE, or accepts `ADAPTML_MODEL`. The `--self-test` mode runs integration checks without opening a window.
- `src/desktop.rs` owns the Tao window, WebView2 through Wry, and typed IPC. The `ui/` directory contains HTML, CSS, and JavaScript embedded in the EXE. The interface runs locally.
- `src/worker.rs` processes requests sequentially on a dedicated thread. The GUI handler accepts one computational request at a time. Pause and resume commands are passed through a separate controller.
- `src/qwen.rs` contains the instrumented Qwen2 forward pass with causal masking, RoPE, GQA, and a KV cache. `src/engine.rs` prepares chat input, tracks tokens and traces, computes Logit Lens, and builds contrastive vectors.
- `src/debugger.rs` implements safe breakpoints and a queue of edits to the current context. The controller stops the compute thread at an actual operation boundary.
- `src/math.rs` computes PCA and full comparison metrics. Projections and selected numerical representations are sent over IPC.
- `src/catalog.rs` reads Safetensors headers and small slices by offset. `src/workspace.rs` stores activations as binary Safetensors data with a versioned manifest.

The main CPU path keeps weights in FP32. The engine limits input to 512 tokens including the template, output to 128 steps, and stores up to two working traces. Comparisons are tied to the selected token, layer, and run. The UI does not send data over the network.

## Workflow 0.3.0

`knowledge` stores sources and splits, `knowledge::retrieval` builds BM25, and `knowledge::evaluation` manages runs and metrics. `training` computes lm_head updates with frozen Qwen features. `workspace` writes .mlb files and validates attachments. Wry and its JavaScript receive project views through typed Rust messages. A sequential worker serves the model and long-running operations. A pair from the right-hand panel enters the research state only after the **Open A/B in debugger** action.
