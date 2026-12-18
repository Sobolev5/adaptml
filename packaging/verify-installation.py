"""Smoke-test an installed AdaptML distribution without using system Python packages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def runtime_request(python: Path, request: dict) -> dict:
    source = (ROOT / "tools" / "model_runtime.py").read_text(encoding="utf-8")
    completed = subprocess.run(
        [python, "-I", "-u", "-c", source],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        timeout=180,
        check=True,
    )
    for line in completed.stdout.splitlines():
        message = json.loads(line)
        if message["event"] == "error":
            raise RuntimeError(message["data"]["message"])
        if message["event"] == "result":
            return message["data"]
    raise RuntimeError(
        f"No runtime result. stdout={completed.stdout!r}; stderr={completed.stderr!r}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install_dir", type=Path)
    args = parser.parse_args()
    install = args.install_dir.resolve()
    python = install / "runtime" / "Scripts" / "python.exe"
    exe = install / "AdaptML.exe"
    agent_instructions = install / "AGENTS.md"
    agent_harness = install / "tools" / "agent_harness.py"
    if not agent_instructions.is_file() or not agent_harness.is_file():
        raise RuntimeError(
            "The local agent instructions or training harness is missing"
        )
    caches = [
        path
        for path in install.rglob("*")
        if path.is_file() and ("__pycache__" in path.parts or path.suffix == ".pyc")
    ]
    if caches:
        raise RuntimeError(
            f"Machine-generated Python caches were included in the installer: {caches[:5]}"
        )
    subprocess.run([python, "-I", agent_harness, "--help"], check=True, timeout=180)
    print("Agent instructions and training harness OK")

    subprocess.run(
        [
            python,
            "-I",
            "-c",
            "import gguf, huggingface_hub, numpy, safetensors, torch, transformers; "
            "print('Dependencies OK:', torch.__version__, transformers.__version__)",
        ],
        check=True,
        timeout=180,
    )

    devices = runtime_request(python, {"operation": "devices"})
    if not any(item["id"] == "cpu" for item in devices["items"]):
        raise RuntimeError("CPU was not returned by runtime device detection")
    print("Device detection OK:", json.dumps(devices["items"], ensure_ascii=False))

    example = install / "examples" / "smart-home-commands.jsonl"
    records = [
        json.loads(line)
        for line in example.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = {
        split: sum(record.get("split") == split for record in records)
        for split in ("train", "validation", "test")
    }
    if len(records) != 60 or counts != {"train": 48, "validation": 6, "test": 6}:
        raise RuntimeError(
            f"Invalid bundled smart-home example: {len(records)} records, {counts}"
        )
    for record in records:
        command = json.loads(record["messages"][-1]["content"])
        valid_keys = {"action", "device"}.issubset(command) and set(command).issubset(
            {"action", "device", "value"}
        )
        if record["messages"][-1]["role"] != "assistant" or not valid_keys:
            raise RuntimeError(f"Invalid native messages target in {example}: {record}")
    print("Bundled example OK:", example, counts)

    for name in ("Qwen2.5-0.5B-Instruct", "SmolLM2-135M-Instruct"):
        result = runtime_request(
            python, {"operation": "inspect", "path": str(install / "models" / name)}
        )
        if result["name"] != name or result["bytes"] <= 0:
            raise RuntimeError(f"Invalid model inspection result for {name}: {result}")
        print("Model inspection OK:", name, result["architecture"], result["bytes"])

    report = install.parent / "installed-self-test.json"
    subprocess.run([exe, "--self-test", report], cwd=install, check=True, timeout=600)
    result = json.loads(report.read_text(encoding="utf-8"))
    required = (
        "activation_patch",
        "attention_delta",
        "branch_roundtrip",
        "breakpoint_step_layer_and_token",
        "capture_equivalence",
        "knockout",
        "repeat_matches",
        "seeded_sampling",
    )
    if result.get("answer") != "Paris" or any(not result.get(key) for key in required):
        raise RuntimeError(f"Native self-test failed: {result}")
    print("Native model self-test OK:", report)


if __name__ == "__main__":
    main()
