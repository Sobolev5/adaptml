# AdaptML Limitations

- The native backend provides layer research, debugging, interventions, and lm_head LoRA for supported architectures. Loading through Transformers provides generation; it does not promise research or adaptation support for every HF model.
- Training updates only the output head. RL, DPO, full transformer LoRA, and arbitrary PEFT are not implemented. Numerical limits are documented in [TRAINING.md](TRAINING.md).
- Contract tasks validate a limited subset of JSON Schema. Unsupported keywords are rejected, and the original response is not repaired automatically.
- Tool Calling produces data for an external application rather than executing tools. Legacy simulator and Tool Studio projects are retained for compatibility.
- Response Behavior requires both mandatory checks and manual semantic evaluation. Pending means no decision has been made, not that the model has been proven to refuse.
- Document Chat uses lexical BM25. Scanned PDFs require external OCR. A retrieved fragment does not prove that the model used it or cited it correctly.
- GGUF export is limited to exact base models with verified templates. A fresh HF model does not receive automatic universal conversion.
- CPU and CUDA may produce numerical differences. Reproducibility requires matching weights, tokenizer, input, adapter, parameters, and environment.
- Small demonstration sets do not prove generalization. Loss reduction, response quality, and export portability are evaluated separately.

Practical acceptance results are stored locally in `.local/psi-051226` and excluded from Git. Historical reports and archives are preserved.

OCC-4B uses Qwen3.5 with hybrid attention and a multimodal configuration. The current loader, native trainer, and GGUF export do not support this model. Handling text-only input alone does not add architecture support.

Metric-rule changes require reevaluation: old reports are preserved for history and marked as requiring review. Automatic Document Chat refusal credit applies only to a short refusal phrase; longer formulations require semantic review.
