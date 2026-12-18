"""Local supervised LoRA training; no network, remote code or tool execution."""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

# NormalFloat4 quantiles from the QLoRA paper, normalized to [-1, 1].
NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def nf4_quantize(weight, block_size=64):
    """Pack a frozen tensor into blocked NF4 codes and per-block FP32 scales."""
    import torch

    if block_size <= 0 or block_size % 2:
        raise ValueError("NF4 block size must be a positive even number")
    flat = weight.detach().to(dtype=torch.float32).reshape(-1)
    padding = (-flat.numel()) % block_size
    blocks = torch.nn.functional.pad(flat, (0, padding)).reshape(-1, block_size)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-12)
    levels = torch.tensor(NF4_LEVELS, device=weight.device, dtype=torch.float32)
    normalized = blocks / scales.unsqueeze(1)
    codes = (normalized.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), scales.contiguous()


def nf4_dequantize(packed, scales, shape, block_size=64, dtype=None):
    """Restore a tensor for a forward pass without making it trainable."""
    import torch

    dtype = dtype or scales.dtype
    levels = torch.tensor(NF4_LEVELS, device=packed.device, dtype=dtype)
    low = packed & 0x0F
    high = packed >> 4
    codes = torch.stack((low, high), dim=-1).reshape(-1)
    values = levels[codes.long()].reshape(-1, block_size) * scales.to(dtype).unsqueeze(
        1
    )
    return values.reshape(-1)[: math.prod(shape)].reshape(shape)


def targets(mode):
    if mode == "standard":
        return ("q_proj", "k_proj", "v_proj", "o_proj")
    if mode == "extended":
        return (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
    raise ValueError("Multilayer training requires standard or extended mode")


def scheduled_learning_rate(base, schedule, step, total_steps, warmup_ratio=0):
    """Return the LR for one optimizer step, with linear warmup and optional decay."""
    if isinstance(warmup_ratio, bool) or not isinstance(warmup_ratio, (int, float)):
        raise ValueError("warmup_ratio must be a number from 0 to 0.5")
    if not math.isfinite(warmup_ratio) or not 0 <= warmup_ratio <= 0.5:
        raise ValueError("warmup_ratio must be a number from 0 to 0.5")
    if schedule not in ("constant", "linear"):
        raise ValueError("schedule must be constant or linear")
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError("Invalid optimizer step")
    warmup = min(total_steps - 1, math.ceil(total_steps * warmup_ratio))
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if schedule == "constant" or total_steps == 1:
        return base
    return base * max(0.0, (total_steps - 1 - step) / max(1, total_steps - 1 - warmup))


def snapshot_lora(modules):
    """Keep the best validation state on CPU without retaining autograd graphs."""
    return {
        name: (layer.a.detach().cpu().clone(), layer.b.detach().cpu().clone())
        for name, layer in modules.items()
    }


def restore_lora(modules, snapshot):
    import torch

    with torch.no_grad():
        for name, (a, b) in snapshot.items():
            modules[name].a.copy_(a.to(modules[name].a.device))
            modules[name].b.copy_(b.to(modules[name].b.device))


def emit(stage, done=0, total=0):
    print(json.dumps({"stage": stage, "done": done, "total": total}), flush=True)


def train(request):
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors.torch import save_file

    cfg = dict(request["config"])
    cfg.setdefault("mode", "standard")
    selected = targets(cfg["mode"])
    quantization = cfg.get("quantization", "none")
    if quantization not in ("none", "nf4"):
        raise ValueError("quantization must be none or nf4")
    projection = cfg.get("projections", "all")
    if projection != "all":
        selected = (projection + "_proj",)
    scale = (cfg.get("alpha") or cfg["rank"]) / cfg["rank"]
    torch.manual_seed(cfg["seed"])
    device = request["device"]
    long_cuda = device.startswith("cuda") and any(
        len(r["ids"]) > 2048 for r in request["rows"] if r["split"] != "test"
    )
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the local Python runtime")
        import gc

        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
        emit(f"GPU memory before training: {free // (1024**2)} MiB free")
        if free < request["estimated_bytes"]:
            raise RuntimeError(
                "Not enough free GPU memory for this configuration. Free memory, reduce rank or batch size, or select QLoRA; no automatic fallback was performed."
            )
    emit("Loading training model")
    dtype = torch.float32
    if long_cuda:
        from torch.utils.checkpoint import checkpoint

        torch.backends.cuda.enable_math_sdp(False)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        emit(
            "Long context: SDPA attention, gradient checkpointing and chunked answer loss"
        )
    model = AutoModelForCausalLM.from_pretrained(
        request["model"],
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa" if long_cuda else "eager",
    ).to(device)
    model.config.use_cache = False
    if long_cuda:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    for p in model.parameters():
        p.requires_grad_(False)

    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = torch.nn.Parameter(
                torch.empty(cfg["rank"], base.in_features, device=device)
            )
            self.b = torch.nn.Parameter(
                torch.zeros(base.out_features, cfg["rank"], device=device)
            )
            torch.nn.init.normal_(self.a, std=0.01)

        def forward(self, x):
            return (
                self.base(x)
                + torch.nn.functional.linear(
                    torch.nn.functional.linear(
                        torch.nn.functional.dropout(
                            x, cfg.get("dropout", 0), self.training
                        ),
                        self.a.to(x.dtype),
                    ),
                    self.b.to(x.dtype),
                )
                * scale
            )

    modules = {}
    for name, base in list(model.named_modules()):
        if (
            name.startswith("model.layers.")
            and name.split(".")[-1] in selected
            and isinstance(base, torch.nn.Linear)
        ):
            parent, child = name.rsplit(".", 1)
            replacement = LoRALinear(base)
            setattr(model.get_submodule(parent), child, replacement)
            modules[name] = replacement
    expected = model.config.num_hidden_layers * len(selected)
    if len(modules) != expected:
        raise RuntimeError(
            f"Unsupported target layout: expected {expected}, found {len(modules)}"
        )

    class NF4Linear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.weight_shape = tuple(base.weight.shape)
            self.block_size = 64
            packed, scales = nf4_quantize(base.weight, self.block_size)
            self.register_buffer("packed_weight", packed)
            self.register_buffer("scales", scales)
            self.bias = base.bias

        def forward(self, x):
            weight = nf4_dequantize(
                self.packed_weight,
                self.scales,
                self.weight_shape,
                self.block_size,
                x.dtype,
            )
            bias = self.bias.to(x.dtype) if self.bias is not None else None
            return torch.nn.functional.linear(x, weight, bias)

    quantized_modules = 0
    if quantization == "nf4":
        emit("Quantizing frozen transformer weights to 4-bit NF4")
        for name, base in list(model.named_modules()):
            if name.startswith("model.layers.") and isinstance(base, torch.nn.Linear):
                parent, child = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), child, NF4Linear(base))
                quantized_modules += 1
        if not quantized_modules:
            raise RuntimeError(
                "No transformer linear layers were found for NF4 quantization"
            )
        emit(f"QLoRA NF4: {quantized_modules} frozen linear layers, block size 64")
    parameters = [p for p in model.parameters() if p.requires_grad]
    rows = request["rows"]
    train_rows = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]

    def loss(row):
        ids = torch.tensor([row["ids"]], dtype=torch.long, device=device)
        if long_cuda:
            hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state[
                0
            ]
            start = row["start"]

            def chunk_loss(states, targets):
                logits = model.get_output_embeddings()(states).float()
                return torch.nn.functional.cross_entropy(
                    logits, targets, reduction="sum"
                )

            total = hidden.new_zeros((), dtype=torch.float32)
            for pos in range(start, ids.shape[1], 128):
                end = min(pos + 128, ids.shape[1])
                args = (hidden[pos - 1 : end - 1], ids[0, pos:end])
                total = total + (
                    checkpoint(chunk_loss, *args, use_reentrant=False)
                    if torch.is_grad_enabled()
                    else chunk_loss(*args)
                )
            return total / (ids.shape[1] - start)
        labels = ids.clone()
        labels[:, : row["start"]] = -100
        return model(input_ids=ids, labels=labels, use_cache=False).loss

    def evaluate(data):
        model.eval()
        with torch.no_grad():
            values = []
            for index, row in enumerate(data):
                if long_cuda:
                    emit(
                        f"Measuring loss on {len(row['ids'])} tokens", index, len(data)
                    )
                values.append((float(loss(row)), len(row["ids"]) - row["start"]))
        if not values:
            return None
        value = sum(v * n for v, n in values) / sum(n for _, n in values)
        if not math.isfinite(value):
            raise RuntimeError("Non-finite evaluation loss")
        return value

    if request.get("evaluate_adapter"):
        from safetensors.torch import load_file

        if not validation:
            raise ValueError(
                "Evaluate requires validation rows. Use Check quality for the test split."
            )
        emit("Measuring base model on held-out answers")
        base_loss = evaluate(validation)
        weights = load_file(request["evaluate_adapter"])
        with torch.no_grad():
            for name, layer in modules.items():
                layer.a.copy_(weights[name + ".lora_A"])
                layer.b.copy_(weights[name + ".lora_B"] / scale)
        emit("Measuring adapted model on the same held-out answers")
        adapter_loss = evaluate(validation)
        emit(
            f"Validation examples: {len(validation)}, base loss: {base_loss:.6f}, adapter loss: {adapter_loss:.6f}"
        )
        return
    batch_size = cfg.get("batch_size", 1)
    accumulation = cfg.get("accumulation", 1)
    if (
        type(batch_size) is not int
        or batch_size < 1
        or type(accumulation) is not int
        or accumulation < 1
    ):
        raise ValueError("batch_size and accumulation must be positive integers")
    groups = math.ceil(math.ceil(len(train_rows) / batch_size) / accumulation)
    total_steps = cfg["epochs"] * groups
    warmup_ratio = cfg.get("warmup_ratio", 0)
    # Validate the schedule before doing any expensive training work.
    scheduled_learning_rate(
        cfg["learning_rate"],
        cfg.get("schedule", "constant"),
        0,
        total_steps,
        warmup_ratio,
    )
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0)
    )
    started = time.monotonic()
    emit("Measuring initial loss")
    initial = evaluate(train_rows)
    before = evaluate(validation)
    history = []
    best = None
    for epoch in range(cfg["epochs"]):
        model.train()
        norms = []
        order = (
            torch.randperm(len(train_rows)).tolist()
            if cfg.get("shuffle", True)
            else list(range(len(train_rows)))
        )
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        for group_index in range(groups):
            group = batches[
                group_index * accumulation : (group_index + 1) * accumulation
            ]
            optimizer.zero_grad(set_to_none=True)
            total_tokens = sum(
                len(train_rows[i]["ids"]) - train_rows[i]["start"]
                for batch in group
                for i in batch
            )
            for batch in group:
                records = [train_rows[i] for i in batch]
                if long_cuda:
                    for row in records:
                        value = loss(row)
                        if not torch.isfinite(value):
                            raise RuntimeError("Non-finite training loss")
                        (
                            value * ((len(row["ids"]) - row["start"]) / total_tokens)
                        ).backward()
                    continue
                width = max(len(row["ids"]) for row in records)
                ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
                labels = torch.full_like(ids, -100)
                mask = torch.zeros_like(ids)
                for pos, row in enumerate(records):
                    length = len(row["ids"])
                    ids[pos, :length] = torch.tensor(row["ids"], device=device)
                    mask[pos, :length] = 1
                    labels[pos, row["start"] : length] = ids[pos, row["start"] : length]
                value = model(
                    input_ids=ids, attention_mask=mask, labels=labels, use_cache=False
                ).loss
                if not torch.isfinite(value):
                    raise RuntimeError("Non-finite training loss")
                (value * (labels != -100).sum() / total_tokens).backward()
            optimizer.param_groups[0]["lr"] = scheduled_learning_rate(
                cfg["learning_rate"],
                cfg.get("schedule", "constant"),
                epoch * groups + group_index,
                total_steps,
                warmup_ratio,
            )
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, cfg.get("clip", 1.0), error_if_nonfinite=True
            )
            optimizer.step()
            norms.append(float(norm))
            method = "QLoRA NF4" if quantization == "nf4" else "LoRA"
            emit(
                f'{method} {cfg["mode"]} epoch {epoch+1} loss={float(value.detach()):.6f}',
                group_index + 1,
                groups,
            )
        measured = evaluate(train_rows)
        validation_loss = evaluate(validation)
        history.append(
            {
                "index": epoch + 1,
                "loss": measured,
                "validation_loss": validation_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gradient_norm": sum(norms) / len(norms),
            }
        )
        if validation_loss is not None and (
            best is None or validation_loss < best["validation_loss"]
        ):
            best = dict(
                epoch=epoch + 1,
                train_loss=measured,
                validation_loss=validation_loss,
                tensors=snapshot_lora(modules),
            )
    if best is not None:
        restore_lora(modules, best["tensors"])
        final_loss = best["train_loss"]
        after = best["validation_loss"]
        selected_epoch = best["epoch"]
        emit(f"Restored best validation checkpoint from epoch {selected_epoch}")
    else:
        final_loss = history[-1]["loss"]
        after = None
        selected_epoch = history[-1]["index"]
    tensors = {}
    for name, layer in modules.items():
        tensors[name + ".lora_A"] = layer.a.detach().cpu().contiguous()
        tensors[name + ".lora_B"] = (layer.b.detach() * scale).cpu().contiguous()
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen base received gradients")
    report = dict(
        mode=cfg["mode"],
        quantization=quantization,
        quantized_modules=quantized_modules,
        quantization_block_size=64 if quantized_modules else None,
        targets=list(modules),
        train_rows=len(train_rows),
        validation_rows=len(validation),
        train_tokens=sum(len(r["ids"]) - r["start"] for r in train_rows),
        initial_loss=initial,
        final_loss=final_loss,
        last_epoch_loss=history[-1]["loss"],
        validation_before=before,
        validation_after=after,
        selected_epoch=selected_epoch,
        warmup_ratio=warmup_ratio,
        epochs=history,
        elapsed_ms=int((time.monotonic() - started) * 1000),
    )
    model.eval()
    probe_ids = train_rows[0]["ids"][: train_rows[0]["start"]]
    with torch.no_grad():
        probe = torch.tensor([probe_ids], device=device)
        if long_cuda:
            last = model.base_model(input_ids=probe, use_cache=False).last_hidden_state[
                0, -1
            ]
            logits = model.get_output_embeddings()(last).float()
        else:
            logits = model(input_ids=probe, use_cache=False).logits[0, -1].float()
        values, indices = torch.topk(logits, min(8, logits.numel()))
    Path(request["report"]).with_suffix(".probe.json").write_text(
        json.dumps(
            {"ids": probe_ids, "indices": indices.tolist(), "values": values.tolist()}
        ),
        encoding="utf-8",
    )
    save_file(tensors, request["output"])
    Path(request["report"]).write_text(json.dumps(report), encoding="utf-8")
    emit("Adapter saved", 1, 1)


if __name__ == "__main__":
    try:
        train(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
        sys.exit(1)
