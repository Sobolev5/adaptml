# Export and Deployment Outside AdaptML

At the Export step, save an AML file or an Export package. AML preserves documents, contracts, scenarios, responses, reports, and adapters. Base weights are not included: reopening the package requires a model with matching weight and tokenizer identities.

Export merged GGUF requires a trained adapter and a verified F16 template for the exact base model. Supported identities and template SHA-256 hashes are listed in `src/gguf_export.rs`: SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct. The application looks for the template in the selected model's `gguf` directory and in the `models` library next to the EXE. Before writing, it validates SHA-256, architecture, and geometry. An arbitrary GGUF of a similar size is not sufficient. The base template cannot be selected as the output file.

Import the resulting GGUF into LM Studio, load it, and replay the exact recorded model input with the same generation settings. For a strict comparison, use the completions API and the original ChatML rather than a new chat with different system instructions. The `tools/check_lm_studio.py` script saves requests and actual responses.

GGUF contains weights but not PDFs, BM25 retrieval, or task history. For Document Chat, the external application must retrieve and supply context. For Tool Calling, it must supply the contract, parse the response, and manage execution itself. AML workflow adapters use a custom AdaptML container, including previously saved output-head adapters and current multilayer adapters; they are not standard Hugging Face PEFT files. The separate text-adapter export from `workflow.py` includes the `adaptml` Python loader for agent and harness calls.

Matching responses between AdaptML and LM Studio demonstrate portability for a specific run. They do not prove that the responses are correct or that training improved the model. Historical `design/*CHECK*` results and local acceptance archives under `qa/` do not replace acceptance testing of a new build.
