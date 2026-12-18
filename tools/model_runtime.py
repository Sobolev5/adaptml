"""Local text-model runtime. One JSON request/response per line on stdio."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def emit(event, data):
    print(json.dumps({"event": event, "data": data}, ensure_ascii=True), flush=True)


def progress(message):
    emit("progress", {"message": message})


def configured(folder):
    return (folder / "config.json").is_file()


def resolve_folder(folder):
    folder = Path(folder).resolve()
    if configured(folder):
        return folder
    marker = folder / "adaptml-model.json"
    if marker.is_file():
        revision = json.loads(marker.read_text(encoding="utf-8"))["revision"]
        resolved = (folder / revision).resolve()
        if resolved.parent == folder and configured(resolved):
            return resolved
    candidates = [
        p
        for p in folder.iterdir()
        if p.is_dir() and not p.name.startswith(".") and configured(p)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            "Multiple model versions found. Select a version folder from the local model library."
        )
    raise ValueError(
        "No config.json found. Select a model folder or download a model from Hugging Face."
    )


def inspect_folder(folder):
    folder = resolve_folder(folder)
    if (folder / "model_index.json").is_file():
        raise ValueError(
            "Only text-generation models are supported; diffusion pipelines are not supported."
        )
    raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") in {"vit", "whisper", "videomae"}:
        raise ValueError("Only text-generation models are supported.")
    if any(
        raw.get(k) is not None
        for k in ("vision_config", "audio_config", "image_token_id")
    ):
        raise ValueError(
            "Only text-generation models are supported; this model includes image or audio components."
        )
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )
    if type(config) not in AutoModelForCausalLM._model_mapping:
        raise ValueError(
            "This architecture is not supported for text generation by the installed Transformers runtime."
        )
    if raw.get("quantization_config"):
        raise ValueError("This runtime requires unquantized Safetensors weights.")
    single = folder / "model.safetensors"
    index = folder / "model.safetensors.index.json"
    if single.is_file():
        files = [single]
    elif index.is_file():
        names = set(
            json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        )
        files = [(folder / name).resolve() for name in names]
        if any(p.parent != folder for p in files):
            raise ValueError("Weight shards must be in the model folder.")
    else:
        raise ValueError("Missing model.safetensors or model.safetensors.index.json.")
    if not any(
        (folder / n).is_file()
        for n in (
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
            "vocab.txt",
            "spiece.model",
        )
    ):
        raise ValueError("Tokenizer files are missing from the model folder.")
    name = (
        folder.parent.name.replace("--", "/")
        if len(folder.name) == 40 and "--" in folder.parent.name
        else folder.name
    )
    return {
        "path": str(folder),
        "name": name,
        "architecture": config.model_type,
        "layers": getattr(config, "num_hidden_layers", getattr(config, "n_layer", 0)),
        "width": getattr(config, "hidden_size", getattr(config, "n_embd", 0)),
        "bytes": sum(p.stat().st_size for p in files),
        "files": len(files),
        "backend": "CPU",
    }


def download(repo, root):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo)
    if len(repo.split("/")) != 2:
        raise ValueError("Enter a model ID in the form organization/model-name.")
    progress("Reading repository metadata…")
    info = HfApi().model_info(repo, files_metadata=True)
    destination = Path(root) / repo.replace("/", "--") / info.sha
    destination.mkdir(parents=True, exist_ok=True)
    names = {f.rfilename: f for f in info.siblings}
    if (
        "config.json" not in names
        or "model_index.json" in names
        or info.pipeline_tag not in (None, "text-generation")
    ):
        raise ValueError("Select a text-generation model repository.")
    config_path = hf_hub_download(
        repo, "config.json", revision=info.sha, local_dir=destination
    )
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if raw.get("model_type") in {"vit", "whisper", "videomae"}:
        raise ValueError("Select a text-generation model repository.")
    if any(
        raw.get(k) is not None
        for k in ("vision_config", "audio_config", "image_token_id")
    ):
        raise ValueError("This is not a text-only model.")
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        str(destination), local_files_only=True, trust_remote_code=False
    )
    if type(config) not in AutoModelForCausalLM._model_mapping or raw.get(
        "quantization_config"
    ):
        raise ValueError(
            "Select an unquantized text-generation model supported by Transformers."
        )
    names = {f.rfilename: f for f in info.siblings}
    if "model.safetensors" in names:
        weights = ["model.safetensors"]
    elif "model.safetensors.index.json" in names:
        index_path = hf_hub_download(
            repo,
            "model.safetensors.index.json",
            revision=info.sha,
            local_dir=destination,
        )
        weights = sorted(
            set(json.loads(Path(index_path).read_text())["weight_map"].values())
        )
        if any(Path(n).name != n or n not in names for n in weights):
            raise ValueError("Invalid weight shard index.")
    else:
        raise ValueError("Repository has no supported Safetensors weights.")
    ancillary = [
        n
        for n in names
        if "/" not in n
        and (
            n.startswith("tokenizer")
            or n
            in (
                "config.json",
                "generation_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "vocab.txt",
                "merges.txt",
                "spiece.model",
                "chat_template.jinja",
                "README.md",
                "LICENSE",
            )
        )
    ]
    selected = sorted(set(ancillary + weights))
    total = sum(names[n].size or 0 for n in selected)
    import shutil

    if shutil.disk_usage(destination).free < total:
        raise ValueError("Insufficient disk space for this model.")
    for i, name in enumerate(selected):
        progress(
            f"Downloading {name} · file {i + 1}/{len(selected)} · total {total / 1024**2:.1f} MiB"
        )
        hf_hub_download(repo, name, revision=info.sha, local_dir=destination)
    result = inspect_folder(destination)
    (destination.parent / "adaptml-model.json").write_text(
        json.dumps({"repo": repo, "revision": info.sha}), encoding="utf-8"
    )
    return result


def serve():
    model = tokenizer = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            operation = request["operation"]
            if operation == "devices":
                import torch

                items = [{"id": "cpu", "label": "CPU"}]
                if torch.cuda.is_available():
                    for index in range(torch.cuda.device_count()):
                        prop = torch.cuda.get_device_properties(index)
                        items.append(
                            {
                                "id": f"cuda:{index}",
                                "label": f"GPU {index} · {prop.name} · {prop.total_memory / 1024**3:.0f} GB",
                            }
                        )
                result = {"items": items}
            elif operation == "inspect":
                progress("Reading model configuration…")
                result = inspect_folder(request["path"])
            elif operation == "download":
                result = download(request["repo"], request["root"])
            elif operation == "load":
                result = inspect_folder(request["path"])
                import torch
                from transformers import AutoTokenizer, AutoModelForCausalLM

                device = request.get("device", "cpu")
                if device != "cpu" and (
                    not device.startswith("cuda:") or not torch.cuda.is_available()
                ):
                    raise ValueError(
                        "Selected CUDA device is unavailable. Select CPU or install a CUDA-enabled runtime."
                    )
                if device.startswith("cuda:"):
                    torch.cuda.set_device(device)
                    torch.cuda.empty_cache()
                progress("Loading tokenizer…")
                next_tokenizer = AutoTokenizer.from_pretrained(
                    request["path"], local_files_only=True, trust_remote_code=False
                )
                progress(f"Loading Safetensors weights · PyTorch {device.upper()}…")
                next_model = (
                    AutoModelForCausalLM.from_pretrained(
                        request["path"],
                        local_files_only=True,
                        trust_remote_code=False,
                        use_safetensors=True,
                        dtype=torch.float32,
                    )
                    .to(device)
                    .eval()
                )
                torch.set_num_threads(min(8, os.cpu_count() or 1))
                result["device"] = str(next(next_model.parameters()).device)
                model, tokenizer = next_model, next_tokenizer
            elif operation == "generate":
                import torch
                from transformers import StoppingCriteria, StoppingCriteriaList

                if model is None:
                    raise ValueError("Load a model first.")
                started = time.monotonic()
                text = request["prompt"]
                if tokenizer.chat_template:
                    text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                settings = request["settings"]
                sampling = settings["sampling"]
                torch.manual_seed(sampling["seed"])

                class Cancel(StoppingCriteria):
                    def __call__(self, *args, **kwargs):
                        return Path(request["cancel_file"]).exists()

                options = {
                    "max_new_tokens": settings["max_tokens"],
                    "do_sample": sampling["temperature"] > 0,
                    "repetition_penalty": sampling["repetition_penalty"],
                    "pad_token_id": (
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id
                    ),
                    "stopping_criteria": StoppingCriteriaList([Cancel()]),
                }
                if options["do_sample"]:
                    options.update(
                        temperature=sampling["temperature"],
                        top_k=sampling["top_k"],
                        top_p=sampling["top_p"],
                    )
                with torch.inference_mode():
                    output = model.generate(**inputs, **options)[
                        0, inputs["input_ids"].shape[1] :
                    ]
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                result = {
                    "text": tokenizer.decode(output, skip_special_tokens=True),
                    "tokens": len(output),
                    "device": str(model.device),
                    "elapsed_ms": round((time.monotonic() - started) * 1000),
                    "prompt": request["prompt"],
                }
            else:
                raise ValueError("Unknown runtime operation.")
            emit("result", result)
        except Exception as error:
            emit("error", {"message": str(error)})


if __name__ == "__main__":
    serve()
