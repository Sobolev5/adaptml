# Development Status

AdaptML 0.3.0 adds the right-hand Workflow panel to the Qwen research screen. The central Activations tab and layer tree are used in both normal mode and when opening responses from Workflow. Version 0.2.0 executables are preserved.

## Architecture

Rust and Candle serve the model, parse documents, and run evaluation through worker commands. Wry displays the research interface and Workflow panels. SQLite stores drafts and window settings. The `.mlb` v3 project format adds validated attachments and model identity to runs.

## Current readiness

Within the tutorial scenario, PDF and text import, JSONL with group separation, BM25, real Base/RAG responses, output-head LoRA, and evaluation are ready. Workflow opens the resulting runs in A/B. Portable export includes sources, data, results, and the adapter.

The criteria matrix and actual checks are in [ACCEPTANCE_MATRIX.md](ACCEPTANCE_MATRIX.md) and [QA_REPORT.md](QA_REPORT.md). Launch and recheck commands are documented in [DEVELOPMENT.md](DEVELOPMENT.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

## Open tasks

Expand the independent set, verify response and citation quality, and then add Tool Calling Studio with a local sandbox. Further tasks are listed in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

Last checked on December 3, 2026. CPU and CUDA EXEs were built and passed self-tests. Workflow checks were completed on both builds, and CUDA export followed by a CPU rerun was tested separately. Seven unit tests, the Candle numerical test, and DOM tests passed. Response and citation quality remain below target. The next technical task is to expand the independent sample and compare short prompts, chunking, and budget on validation.

## AdaptML 0.4.0

The interface uses the AdaptML name. The `.mlb` format and existing settings directory remain compatible. SmolLM2 135M, prompt–response pair training, and full F16 GGUF export with an applied adapter have been added. The `SmolLM2-Routing.mlb` file and `SMOLLM2-CPU-CHECK.json` report are in `design`. On nine held-out routing requests, Base produced 3 exact responses and LoRA produced 6. The GGUF was imported into LM Studio under `adaptml/smollm2-135m-routing` and loaded with GPU disabled. A separate `.aml` format is planned for transferring adaptation, configuration, and tool rules.
