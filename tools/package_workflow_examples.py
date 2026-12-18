"""Build bundled text-only AML examples: python tools/package_workflow_examples.py OUTPUT ADAPTML_EXE."""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from example_training_data import training_examples, recipe

OUTPUT = Path(sys.argv[1]).resolve()
EXE = Path(sys.argv[2]).resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "train", "test", "test"]


def pack(stem, title, description, pairs):
    task = "text"
    info = dict(
        name=title,
        group="Text",
        task=task,
        model="SmolLM2-135M-Instruct",
        description=description,
    )
    cfg = dict(
        task=task,
        model=info["model"],
        dataset="data/examples.jsonl",
        output="adapter",
        question="question",
        answer="answer",
        skip_empty=True,
        rank=4,
        epochs=1,
        learning_rate=0.001,
        operation="train",
        seed=42,
        clip=1.0,
    )
    cfg["scenario"] = {
        "Document-Chat": "document",
        "Tool-Calling": "tool",
        "Structured-Output": "json",
        "Response-Behavior": "behavior",
    }.get(stem, "exact")
    cfg.update(recipe(stem))
    extra, assets = training_examples(stem)
    if assets:
        raise ValueError("Text examples must not contain binary assets")
    rows = [dict(question=question, answer=answer) for question, answer in pairs]
    packed = [dict(row, split=split) for row, split in zip(rows, SPLITS)] + extra
    info["settings"] = cfg
    with tempfile.TemporaryDirectory() as temp:
        settings = Path(temp) / "settings.json"
        scripts = []
        for stage, name in [("train", "workflow.py"), ("check", "check.py")]:
            settings.write_text(
                json.dumps(dict(cfg, script_stage=stage)), encoding="utf-8"
            )
            script = Path(temp) / name
            subprocess.run([EXE, "--workflow-source", settings, script], check=True)
            scripts.append(script)
        with zipfile.ZipFile(
            OUTPUT / (stem + ".aml"), "w", zipfile.ZIP_STORED
        ) as archive:
            archive.writestr(
                "workflow-project.json",
                json.dumps(info, ensure_ascii=False, indent=2).encode(),
            )
            for script in scripts:
                archive.write(script, script.name)
            archive.writestr(
                "data/examples.jsonl",
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in packed
                ).encode(),
            )
    print(title, flush=True)


pack(
    "Document-Chat",
    "Document Chat",
    "Answer from a manual excerpt and cite its page.",
    [
        (
            f"Manual, page {page}: {obj} needs {minutes} minutes. How long does {obj} need? Cite the page.",
            f"{minutes} minutes (page {page}).",
        )
        for page, obj, minutes in [
            (1, "filter A", 5),
            (2, "filter B", 8),
            (3, "brush A", 4),
            (4, "brush B", 6),
        ]
    ],
)
pack(
    "Tool-Calling",
    "Tool Calling",
    "Return the requested tool name and arguments as JSON.",
    [
        (
            f"Set the {room} lamp to {level} percent. Return a tool call.",
            json.dumps(
                {"name": "set_light", "arguments": {"room": room, "brightness": level}}
            ),
        )
        for room, level in [
            ("kitchen", 30),
            ("bedroom", 80),
            ("hall", 50),
            ("study", 65),
        ]
    ],
)
pack(
    "Structured-Output",
    "Structured Output",
    "Extract an item name and quantity into JSON.",
    [
        (
            f"Extract item and count as JSON: {count} units of {item}.",
            json.dumps({"item": item, "count": count}),
        )
        for item, count in [("paper", 2), ("pens", 5), ("tape", 3), ("clips", 7)]
    ],
)
pack(
    "Response-Behavior",
    "Response Behavior",
    "Give brief support replies with one clarifying question.",
    [
        ("My receipt is missing.", "I can help. What is your order number?"),
        ("Can I change my order?", "Which item would you like to change?"),
        ("My parcel is late.", "What tracking number were you given?"),
        ("I got the wrong size.", "Which size did you receive?"),
    ],
)
