# AdaptML 0.3.0 Acceptance

| Criterion | Status | Verification or boundary |
|---|---|---|
| Standard research launch | Passed | Light window, icon menus, layer tree, tokens, and a central chart. |
| Workflow on the right | Passed | The template was opened and two responses were generated on Windows. The current trajectory changes only after an explicit command to open A/B. |
| PDF and pages | Passed | Russian text is extracted from the original four-page PDF while preserving page numbers and the hash. |
| Visual PDF, OCR | Open | Extracted-text preview and source-file saving are available. |
| Dataset and leakage | Partial | Thirty-one questions and independent groups have been labeled. Code checks schema errors, duplicates, and group overlap. An expanded set is not ready. |
| Base, RAG, LoRA, and LoRA + RAG | Passed | Real Qwen runs, citations and metrics, and A/B capture. |
| Target response and citation metrics | Partial | Technical acceptance passed. Quality and sample size are documented in [QA_REPORT.md](QA_REPORT.md). |
| Local training | Passed for lm_head | Frozen Qwen, real updates, training and validation loss, and the adapter's contribution to logits. |
| Full transformer training and PEFT | Open | Custom LoRA for lm_head has been implemented. |
| Project portability | Passed | Package containing the PDF, dataset, report, and LoRA. Reopening from another folder and rejection of a corrupted PDF were verified. |
| Tool Calling, Tool Sandbox, MCP | Open | Separate milestone. |
| External export, API, macOS, and Linux | Open | Windows x64, local .mlb, custom LoRA format, and CLI. |
| Activation timeline and regressions | Passed | CPU/CUDA self-tests, numerical comparison with Candle, DOM tests, and manual Workflow testing. |
