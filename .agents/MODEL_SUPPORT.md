# Model Support

The verified architecture is Qwen2.5-0.5B-Instruct with 24 layers, hidden width 896, 14 query heads, and two KV heads. Dimensions are read from `config.json`.

A model directory includes `config.json`, `tokenizer.json`, and either `model.safetensors` or `model.safetensors.index.json` with shard files. The index maps tensor names to files. The application verifies that every shard is inside the model directory. The identity incorporates data from all shards and the routing map.

The distribution uses the [official Hugging Face snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). For a single file, `sha256.txt` is checked against SHA-256 at load time. Sharded mode was verified using the same weights repacked into two files.

Tensor can also open other Safetensors files to preview metadata and values. Research mode and training run from Safetensors.

## SmolLM2 135M

**Model → Open SmolLM2 135M** opens the local SmolLM2-135M-Instruct version from `models/SmolLM2-135M-Instruct`. The verified Llama ChatML configuration contains 30 layers, 576 coordinates, 9 query heads, and 3 KV heads. The routing example uses short English prompts. [Original SmolLM2 weights](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

Export uses verified F16 GGUF templates in `gguf` subdirectories. AdaptML replaces the output matrix and preserves the template's other tensors, including input embeddings. SHA-256 hashes of the source weights, tokenizer, and template are validated. [SmolLM2 template](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-F16.gguf) · [Qwen2.5 template](https://huggingface.co/second-state/Qwen2.5-0.5B-Instruct-GGUF/blob/main/Qwen2.5-0.5B-Instruct-f16.gguf)

## Workflow

The built-in template is verified with Qwen2.5-0.5B-Instruct. LoRA is matched against weight and tokenizer hashes and the output-head dimensions. Use the same model when transferring a project.
