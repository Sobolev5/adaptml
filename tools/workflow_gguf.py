"""Merge an AdaptML text LoRA into its verified F16 GGUF template."""


def export_text_weights(model_path, adapter_dir):
    import shutil
    import hashlib
    import tempfile
    import numpy as np
    import torch
    from gguf import GGUFReader
    from safetensors.torch import load_file

    templates = {
        "llama": (
            "SmolLM2-135M-Instruct-F16.gguf",
            "5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30",
            "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
        ),
        "qwen2": (
            "Qwen2.5-0.5B-Instruct-f16.gguf",
            "f1ad9d1174ce6ab47b584d522634c47e411b75bffdffd9a4e106e21e882392e5",
            "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        ),
    }
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    filename, expected, base_hash = templates[config["model_type"]]
    template = model_path / "gguf" / filename
    for path, digest in [
        (template, expected),
        (model_path / "model.safetensors", base_hash),
    ]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Base model fingerprint mismatch: {path.name}")
    output = adapter_dir / "model-f16.gguf"
    with tempfile.TemporaryDirectory(dir=adapter_dir) as temporary:
        pending = Path(temporary) / filename
        shutil.copyfile(template, pending)
        reader = GGUFReader(str(pending), mode="r+")
        tensors = {t.name: t for t in reader.tensors}
        from safetensors import safe_open

        saved = load_file(adapter_dir / "adapter.safetensors")
        with safe_open(model_path / "model.safetensors", framework="pt") as base:
            for name in saved:
                if not name.endswith(".lora_A"):
                    continue
                prefix = name[:-7]
                _, _, layer, _, projection = prefix.split(".")
                suffix = {
                    "q_proj": "attn_q",
                    "k_proj": "attn_k",
                    "v_proj": "attn_v",
                    "o_proj": "attn_output",
                }[projection]
                tensor = tensors[f"blk.{layer}.{suffix}.weight"].data
                weight = base.get_tensor(prefix + ".weight").float()
                delta = saved[prefix + ".lora_B"] @ saved[name]
                # Detect the exact layout used by this pinned GGUF converter.
                candidates = [(weight, delta)]
                if projection in ("q_proj", "k_proj"):
                    heads = (
                        config["num_attention_heads"]
                        if projection == "q_proj"
                        else config.get(
                            "num_key_value_heads", config["num_attention_heads"]
                        )
                    )

                    def permute(mat):
                        return (
                            mat.reshape(heads, 2, -1, mat.shape[1])
                            .transpose(1, 2)
                            .reshape_as(mat)
                        )

                    candidates.append((permute(weight), permute(delta)))
                for original, update in candidates:
                    if np.array_equal(tensor, original.numpy().astype(tensor.dtype)):
                        tensor[:] = (original + update).numpy().astype(tensor.dtype)
                        break
                else:
                    raise ValueError(f"GGUF layout or base tensor mismatch: {prefix}")
        reader.data.flush()
        del tensor, tensors, reader
        os.replace(pending, output)
    emit(f"Exported {output}")
