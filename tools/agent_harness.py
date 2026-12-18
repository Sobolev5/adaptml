"""Agent-first local LoRA/QLoRA training and deterministic generation.

Runs entirely with local files, the AdaptML training pipeline, and a local
Transformers model. No remote code, Hub downloads, or external services.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import adaptml
import lora_train
import workflow_dataset

workflow_dataset.emit = lambda stage, *args: print(
    json.dumps({"stage": stage}),
    flush=True,
)


def device_name(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable in this Python runtime"
        )
    return requested


def dataset_settings(args) -> dict:
    return {
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "question": args.question,
        "answer": args.answer,
        "skip_empty": True,
        "operation": "train",
        "max_example_tokens": args.max_example_tokens,
        "quantization": "nf4" if args.method == "qlora" else "none",
        "scenario": args.scenario,
    }


def read_records(settings: dict) -> list[dict]:
    with workflow_dataset.dataset_stream(settings["dataset"]) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def example_context(record: dict, settings: dict) -> tuple[list[dict], str]:
    messages = record.get("messages")
    if messages is not None:
        return messages[:-1], messages[-1]["content"]
    question = record[settings["question"]]
    answer = record[settings["answer"]]
    prompt = workflow_dataset.scenario_prompt(question, settings.get("scenario"))
    return [{"role": "user", "content": prompt}], answer


def json_match(generated: str, expected: str) -> bool | None:
    try:
        expected_json = json.loads(expected)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        generated_json = json.loads(generated)
    except (json.JSONDecodeError, TypeError):
        return False
    return generated_json == expected_json


def load_model(model_path: Path, device: str):
    from transformers import AutoModelForCausalLM
    import torch

    return (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
        )
        .to(device)
        .eval()
    )


def generate_text(
    model,
    tokenizer,
    messages: list[dict],
    device: str,
    max_new_tokens: int,
) -> str:
    import torch

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(
        device
    )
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
        output[0, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
    ).strip()


def evaluate(
    model_path: Path,
    tokenizer,
    records: list[dict],
    settings: dict,
    device: str,
    max_new_tokens: int,
    adapter: Path | None = None,
) -> dict:
    from safetensors.torch import load_file

    model = load_model(model_path, device)
    if adapter is not None:
        adaptml.apply_weights(model, load_file(adapter))
    cases = []
    for record in records:
        if record.get("split") != "test":
            continue
        context, expected = example_context(record, settings)
        generated = generate_text(model, tokenizer, context, device, max_new_tokens)
        cases.append(
            {
                "id": record.get("id"),
                "messages": context,
                "expected": expected,
                "generated": generated,
                "exact": generated == expected,
                "json_match": json_match(generated, expected),
            }
        )
    json_cases = [case for case in cases if case["json_match"] is not None]
    result = {
        "test_exact_matches": sum(case["exact"] for case in cases),
        "test_total": len(cases),
        "test_json_matches": sum(case["json_match"] for case in json_cases),
        "test_json_total": len(json_cases),
        "cases": cases,
    }
    del model
    gc.collect()
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()
    return result


def verify_adapter_folder(adapter: Path, model_path: Path) -> Path:
    metadata_path = adapter / "adapter.json"
    weights = adapter / "adapter.safetensors"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("task") != "text":
        raise ValueError("The adapter is not a text adapter")
    if metadata.get("base_files") != adaptml.base_files(model_path):
        raise ValueError("Base files do not match adapter.json")
    if metadata.get("adapter_sha256") != adaptml.file_hash(weights):
        raise ValueError("Adapter checksum does not match adapter.json")
    return weights


def train_command(args) -> None:
    model_path = args.model.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if output.is_relative_to(model_path) or model_path.is_relative_to(output):
        raise ValueError("Choose an output directory outside the base model")
    output.mkdir(parents=True)
    device = device_name(args.device)
    settings = dataset_settings(args)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    rows, dataset_sha256 = workflow_dataset.prepare(settings, tokenizer)
    records = read_records(settings)
    adapter = output / "adapter.safetensors"
    training_report = output / "training.json"
    config = {
        "mode": args.targets,
        "quantization": "nf4" if args.method == "qlora" else "none",
        "rank": args.rank,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accumulation": args.accumulation,
        "warmup_ratio": args.warmup_ratio,
        "schedule": args.schedule,
    }
    training_settings = {
        "method": args.method,
        "quantization": config["quantization"],
        "target_modules": args.targets,
        "rank": args.rank,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accumulation": args.accumulation,
        "warmup_ratio": args.warmup_ratio,
        "schedule": args.schedule,
    }
    generation_settings = {"do_sample": False, "max_new_tokens": args.max_new_tokens}
    report = {
        "format": "adaptml-agent-harness-v1",
        "model": str(model_path),
        "dataset": str(Path(settings["dataset"])),
        "dataset_sha256": dataset_sha256,
        "device": device,
        "records": {
            split: sum(record.get("split") == split for record in records)
            for split in ("train", "validation", "test")
        },
        "training": training_settings,
        "generation": generation_settings,
        "results": {},
    }
    if not args.skip_base:
        report["results"]["base"] = evaluate(
            model_path,
            tokenizer,
            records,
            settings,
            device,
            args.max_new_tokens,
        )

    lora_train.train(
        {
            "model": str(model_path),
            "rows": rows,
            "device": device,
            "estimated_bytes": 0,
            "output": str(adapter),
            "report": str(training_report),
            "config": config,
        }
    )
    metrics = json.loads(training_report.read_text(encoding="utf-8"))
    report["results"]["adapter"] = {"training": metrics}
    report["results"]["adapter"].update(
        evaluate(
            model_path,
            tokenizer,
            records,
            settings,
            device,
            args.max_new_tokens,
            adapter,
        )
    )

    metadata = {
        "format": "adaptml-adapter-v1",
        "scale_applied_to_b": True,
        "task": "text",
        "base_name": model_path.name,
        "base_files": adaptml.base_files(model_path),
        "adapter_sha256": adaptml.file_hash(adapter),
    }
    (output / "adapter.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copytree(
        TOOLS / "adaptml",
        output / "adaptml",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    report_path = output / "results.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "output": str(output),
        "report": str(report_path),
        "base_exact": report["results"].get("base", {}).get("test_exact_matches"),
        "adapter_exact": report["results"]["adapter"]["test_exact_matches"],
        "test_total": report["results"]["adapter"]["test_total"],
    }
    print("HARNESS_RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)


def generate_command(args) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    model_path = args.model.resolve()
    device = device_name(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = load_model(model_path, device)
    if args.adapter:
        adapter = args.adapter.resolve()
        weights = (
            verify_adapter_folder(adapter, model_path) if adapter.is_dir() else adapter
        )
        adaptml.apply_weights(model, load_file(weights))
    if args.messages:
        source = (
            sys.stdin.read()
            if args.messages == "-"
            else Path(args.messages).read_text(encoding="utf-8")
        )
        messages = json.loads(source)
    else:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
    print(generate_text(model, tokenizer, messages, device, args.max_new_tokens))


def add_shared_model_arguments(parser) -> None:
    parser.add_argument(
        "--model", type=Path, required=True, help="Local Transformers model directory"
    )
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, cuda, or another Torch device"
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser(
        "train", help="Train and evaluate a local LoRA or QLoRA adapter"
    )
    add_shared_model_arguments(train)
    train.add_argument(
        "--dataset", type=Path, required=True, help="Local JSONL, ZIP, or AML dataset"
    )
    train.add_argument("--method", choices=("lora", "qlora"), required=True)
    train.add_argument(
        "--output", type=Path, required=True, help="New adapter output directory"
    )
    train.add_argument(
        "--targets", choices=("standard", "extended"), default="standard"
    )
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--accumulation", type=int, default=1)
    train.add_argument("--warmup-ratio", type=float, default=0)
    train.add_argument("--schedule", choices=("constant", "linear"), default="constant")
    train.add_argument("--max-example-tokens", type=int, default=0)
    train.add_argument("--question", default="question")
    train.add_argument("--answer", default="answer")
    train.add_argument("--scenario", default="exact")
    train.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip base generation and evaluate only the adapter",
    )
    train.set_defaults(handler=train_command)

    generate = commands.add_parser(
        "generate", help="Run deterministic local generation"
    )
    add_shared_model_arguments(generate)
    generate.add_argument(
        "--adapter",
        type=Path,
        help="Adapter directory with adapter.json, or a .safetensors file",
    )
    source = generate.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="One user prompt")
    source.add_argument(
        "--messages", help="JSON messages file, or - to read JSON from stdin"
    )
    generate.add_argument("--system", help="Optional system message used with --prompt")
    generate.set_defaults(handler=generate_command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
