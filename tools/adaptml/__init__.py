"""Public AdaptML Python API for verified text LoRA adapters."""

import hashlib
import json
from pathlib import Path

__version__ = "0.1.0"
__all__ = ["load", "load_model", "load_tokenizer", "generate"]


def base_files(folder):
    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix in {".safetensors", ".json", ".model", ".txt"}
        and not {".cache", ".git", "gguf"}.intersection(path.relative_to(folder).parts)
    )
    return {path.relative_to(folder).as_posix(): file_hash(path) for path in files}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def apply_weights(model, weights, inspect=False):
    import torch

    modules = []
    used = set()
    with torch.no_grad():
        for key, a in weights.items():
            if not key.endswith(".lora_A"):
                continue
            name = key[: -len(".lora_A")]
            partner = name + ".lora_B"
            if partner not in weights:
                raise ValueError(f"Missing LoRA B tensor: {name}")
            b = weights[partner]
            weight = model.get_submodule(name).weight
            delta = b.float() @ a.float()
            if delta.shape != weight.shape:
                raise ValueError(f"Incompatible weight dimensions: {name}")
            modules.append(
                dict(name=name, a=list(a.shape), b=list(b.shape), rank=a.shape[0])
            )
            used.update((key, partner))
            if inspect:
                size = float(weight.float().norm())
                modules[-1]["relative"] = float(delta.norm()) / size if size else None
            weight.add_(delta.to(weight))
    if not modules or used != set(weights):
        raise ValueError("Incomplete or unsupported adapter tensors")
    return modules


def _adapter_folder():
    """Return the portable export root containing adapter.json and its weights."""
    return Path(__file__).resolve().parent.parent


def _verified_base(base):
    here = _adapter_folder()
    meta = json.loads((here / "adapter.json").read_text(encoding="utf-8"))
    if meta.get("task") != "text":
        raise ValueError("This loader supports text adapters only")
    folder = Path(base).resolve() if base else here / "base"
    if base_files(folder) != meta["base_files"]:
        raise ValueError("Base files do not match adapter.json")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if any(
        config.get(key) is not None
        for key in ("vision_config", "audio_config", "image_token_id")
    ):
        raise ValueError("Multimodal base models are not supported")
    return here, meta, folder


def load_model(base=None, enabled=True):
    """Return an AutoModelForCausalLM, with the adapter applied unless enabled=False."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    here, meta, folder = _verified_base(base)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).eval()
    if enabled:
        path = here / "adapter.safetensors"
        if file_hash(path) != meta["adapter_sha256"]:
            raise ValueError("Adapter checksum mismatch")
        apply_weights(model, load_file(path))
    return model


def load_tokenizer(base=None):
    """Return the tokenizer belonging to the verified base model."""
    from transformers import AutoTokenizer

    _, _, folder = _verified_base(base)
    return AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )


def load(base=None, enabled=True):
    """Return (model, tokenizer) for a harness."""
    return load_model(base, enabled), load_tokenizer(base)


def generate(prompt=None, base=None, enabled=True, max_new_tokens=80, messages=None):
    """Generate from a legacy string prompt or native system/user/assistant messages."""
    import torch

    if messages is not None and prompt is not None:
        raise ValueError("Pass either prompt or messages, not both")
    if messages is not None:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty array")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "system",
                "user",
                "assistant",
            ):
                raise ValueError("Each message must have a supported role and content")
            if (
                not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError("Message content must be a non-empty string")
    elif not isinstance(prompt, str):
        raise ValueError("Pass a string prompt or messages")
    model, tokenizer = load(base, enabled)
    if messages is not None:
        if not tokenizer.chat_template:
            raise ValueError(
                "The base tokenizer has no chat template; native messages cannot be rendered"
            )
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        rendered = (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if tokenizer.chat_template
            else prompt
        )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()
