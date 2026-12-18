"""Replay recorded PSI prompts through the local LM Studio API (no tool execution)."""

import argparse
import json
from pathlib import Path
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("model")
p.add_argument("output", type=Path)
p.add_argument(
    "--kind",
    choices=["documents", "tools", "structured", "behavior"],
    default="documents",
)
p.add_argument("--family", choices=["smol", "qwen"], default="smol")
a = p.parse_args()
source = json.loads(a.source.read_text(encoding="utf-8-sig"))
system = (
    "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    if a.family == "smol"
    else "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
if a.kind == "documents":
    report = source["report"]
    selected = next(x for x in report["completed"] if x["mode"] == "hybrid")
    cases = [
        {
            "input": x["question"],
            "prompt": x["answer"]["model_prompt"],
            "native": x["answer"]["text"],
            "expected": x["expected"],
        }
        for x in selected["cases"]
    ]
    maximum = report["max_tokens"]
else:
    report = source["reports"][-1]
    cases = [
        {
            "input": x["input"],
            "prompt": x["model_prompt"],
            "native": x.get("adapter", x["base"])["completion"],
            "expected": x["expected"],
        }
        for x in report["rows"]
    ]
    maximum = report["settings"]["max_tokens"]

results = []
for case in cases:
    # This is the exact native ChatML envelope from src/engine.rs.
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{case['prompt']}<|im_end|>\n<|im_start|>assistant\n"
    payload = {
        "model": a.model,
        "prompt": prompt,
        "temperature": 0,
        "top_p": 1,
        "top_k": 40,
        "repeat_penalty": 1,
        "seed": 0,
        "max_tokens": maximum,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": False,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:1234/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    text = result["choices"][0]["text"]
    native_clean = (
        case["native"].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    )
    results.append(
        {
            **case,
            "lm_studio": text,
            "same_text": text.strip() == native_clean,
            "request": payload,
            "response": result,
        }
    )
    a.output.write_text(
        json.dumps(
            {
                "method": "LM Studio local completions API; exact native ChatML envelope",
                "model": a.model,
                "kind": a.kind,
                "cases": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"{len(results)}/{len(cases)} same_text={results[-1]['same_text']}", flush=True
    )
