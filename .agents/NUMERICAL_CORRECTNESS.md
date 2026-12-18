# Numerical Correctness

The model uses Qwen 2.5 weights in FP32. Baseline and B share the same computation path, causal mask, RoPE, GQA, and KV cache. Greedy decoding selects the maximum logit, with ties resolved in favor of the lower ID. Probabilities and entropy are computed after subtracting the maximum logit.

Logit Lens applies final RMSNorm and the LM head to each layer's scanned state. This is an analytical projection onto the vocabulary. At the selected step, the final layer agrees with the model's direct prediction.

For the chart, the PCA basis is fitted on A or on the combined A/B sample. The centering vector, components, and explained variance are preserved. Changing the selected token uses the same basis. New runs or an explicit mode change may build a new basis. Cosine and L2 use the original coordinates rather than the projection.

Tests compare repeated greedy decoding, capture with all input positions enabled and disabled, steering and knockout effects, GQA, and edit application while stopped. A separate test compares logits with Candle's standard Qwen2 implementation for prefill and cached decoding. Bitwise identity across different devices, kernels, and data types is not claimed.

## LoRA and 0.3.0 projects

`--knowledge-self-test` verifies logit changes when an adapter is attached, bitwise restoration after removal, and result reproduction after project transfer. CPU/CUDA differences are checked separately from repeatability within each backend. `tests/reference.rs` performs the base Qwen numerical check.
