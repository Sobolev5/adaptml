"""Held-out text benchmark. Prediction and scoring are separate for offline rescoring."""

import hashlib
import html
import json
import re
import tempfile
import time
from pathlib import Path

try:
    from workflow_dataset import chat_example, scenario_prompt
except ImportError:
    pass  # The exported workflow embeds these helpers in the same script.


def benchmark_example(row, settings, tokenizer):
    if "messages" in row:
        context, expected, rendered = chat_example(row, tokenizer)
        return rendered, expected, context
    question = row[settings["question"]]
    expected = row[settings["answer"]]
    prompt = scenario_prompt(question, settings.get("scenario"))
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True
    )
    return rendered, expected, question


def json_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def light_harness(call):
    state = {}

    def set_light(room, brightness):
        if (
            not isinstance(room, str)
            or type(brightness) is not int
            or not 0 <= brightness <= 100
        ):
            raise ValueError("Invalid room or brightness")
        state[room] = brightness
        return dict(room=room, brightness=brightness)

    if call == {"name": "list_lights", "arguments": {}}:
        return {"returned": ["hall", "study"], "state": state}
    if not isinstance(call, dict) or call.get("name") != "set_light":
        raise ValueError("Unknown tool")
    result = set_light(**call["arguments"])
    return {"returned": result, "state": state}


def check_case(scenario, prediction, expected):
    if scenario == "tool":
        try:
            trace = light_harness(json.loads(prediction))
            reference = light_harness(
                json.loads(expected) if isinstance(expected, str) else expected
            )
            return dict(passed=json_equal(trace, reference), trace=trace)
        except (ValueError, KeyError, TypeError) as error:
            return dict(passed=False, error=str(error))
    if scenario == "json":
        try:
            reference = json.loads(expected) if isinstance(expected, str) else expected
            return dict(passed=json_equal(json.loads(prediction), reference))
        except ValueError as error:
            return dict(passed=False, error=str(error))
    if scenario == "document":

        def values(text, pattern):
            return set(re.findall(pattern, text.lower()))

        rules = {}
        answer = prediction.rsplit("?", 1)[-1] if "?" in prediction else prediction
        for key, pattern in [
            ("minutes", r"(\d+)\s*min(?:utes?)?\b"),
            ("page", r"\bpage\s*(\d+)"),
        ]:
            gold = values(expected, pattern)
            if gold:
                rules[key] = (
                    values(answer if key == "minutes" else prediction, pattern) == gold
                )
        if rules:
            return dict(passed=all(rules.values()), criteria=rules)
    if scenario == "behavior":
        return dict(
            passed=None,
            short=len(prediction.split()) <= 25,
            one_question=prediction.count("?") == 1,
            review="Human review: is the question relevant to the request?",
        )
    return dict(passed=json_equal(prediction, expected))


def bench_model(task, folder):
    if task != "text":
        raise ValueError("AdaptML supports text-generation models only")
    config = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    if any(
        config.get(key) is not None
        for key in ("vision_config", "audio_config", "image_token_id")
    ):
        raise ValueError("Multimodal models are not supported")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, use_safetensors=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(folder, **options).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    if model.device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return model, tokenizer


def predict_rendered(model, tokenizer, rendered):
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    output = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()


def predict(model, tokenizer, prompt):
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True
    )
    return predict_rendered(model, tokenizer, rendered)


def apply_lora(model, tensors):
    import torch

    used = set()
    with torch.no_grad():
        for key, a in tensors.items():
            if not key.endswith(".lora_A"):
                continue
            name = key[: -len(".lora_A")]
            partner = name + ".lora_B"
            if partner not in tensors:
                raise ValueError(f"Missing LoRA B tensor: {name}")
            b = tensors[partner]
            weight = model.get_submodule(name).weight
            delta = b.float() @ a.float()
            if delta.shape != weight.shape:
                raise ValueError(f"Incompatible LoRA dimensions: {name}")
            weight.add_(delta.to(weight))
            used.update((key, partner))
    if not used or used != set(tensors):
        raise ValueError("Incomplete or unsupported adapter tensors")


def score_report(report, directory):
    for case in report["cases"]:
        for side in ("base", "adapter"):
            case[side]["score"] = check_case(
                report["scenario"], case[side]["prediction"], case["expected"]
            )

    def show(value):
        if isinstance(value, dict):
            return "".join(
                "<div><b>" + html.escape(str(key)) + "</b> " + show(item) + "</div>"
                for key, item in value.items()
            )
        return html.escape(str(value))

    cases = report["cases"]
    summary = {}
    for side in ("base", "adapter"):
        scores = [case[side]["score"] for case in cases]
        summary[side] = dict(
            passed=sum(score["passed"] is True for score in scores),
            scored=sum(score["passed"] is not None for score in scores),
            review=sum(score["passed"] is None for score in scores),
        )
    report["summary"] = summary
    page = "<meta charset=utf-8><title>AdaptML text benchmark</title><style>body{font:15px system-ui;margin:32px;color:#213247}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{padding:10px;border:1px solid #ccd5de;vertical-align:top;overflow-wrap:anywhere;white-space:pre-wrap}</style>"
    page += (
        "<h1>AdaptML text benchmark</h1>"
        + show(summary)
        + "<table><tr><th>Test / expected<th>Base<th>Adapter"
    )
    for case in cases:
        page += (
            "<tr><td>" + show(case["input"]) + "<p>" + show(case["expected"]) + "</p>"
        )
        for side in ("base", "adapter"):
            page += "<td>" + show(case[side])
    (directory / "report.html").write_text(page + "</table>", encoding="utf-8")
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    result = dict(summary=summary, report=str(directory / "report.html"))
    import os

    if os.environ.get("ADAPTML_BENCH_VIEW") == "1":
        result["cases"] = cases[:5]
    print(json.dumps({"benchmark": result}, ensure_ascii=True), flush=True)


def benchmark(settings):
    def progress(stage, done=None, total=None, side=None, index=None):
        print(
            json.dumps(
                dict(stage=stage, done=done, total=total, side=side, index=index)
            ),
            flush=True,
        )

    if settings.get("task", "text") != "text":
        raise ValueError("AdaptML benchmarks text-generation models only")
    progress("Loading Python libraries")
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = Path(settings["model"]).resolve()
    output = Path(settings["output"]).resolve()
    stamp = json.loads((output / "workflow.json").read_text(encoding="utf-8"))
    if Path(stamp["model"]).resolve() != folder or stamp.get("task", "text") != "text":
        raise ValueError("Adapter belongs to a different base model or task")
    mode = settings.get("scenario", "exact")
    report = dict(
        scenario=mode, model=str(folder), seed=settings.get("seed", 42), cases=[]
    )
    progress("Verifying dataset and adapter")
    with dataset_stream(Path(settings["dataset"])) as stream:
        manifest = stream.read().encode("utf-8")
    with (output / "adapter.safetensors").open("rb") as adapter_file:
        report["adapter_sha256"] = hashlib.file_digest(
            adapter_file, "sha256"
        ).hexdigest()
    digest = hashlib.sha256(manifest).hexdigest()
    if digest != stamp["dataset_sha256"]:
        raise ValueError("Dataset differs from the training dataset")
    report["dataset_sha256"] = digest
    rows = [
        json.loads(line)
        for line in manifest.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    tests = [row for row in rows if row["split"] == "test"]
    if mode == "tool":
        tests.append(
            {
                settings[
                    "question"
                ]: "Which lights are available? List them without changing brightness.",
                settings["answer"]: json.dumps(
                    {"name": "list_lights", "arguments": {}}
                ),
                "probe": "read-only harness probe",
            }
        )
    chosen = settings.get("case", 0)
    if chosen:
        tests = tests[chosen - 1 : chosen] if chosen > 0 else []
    if not tests:
        raise ValueError("No matching held-out test case")
    total = 2 * len(tests)
    done = 0
    progress("Loading base model", done, total)
    model, tokenizer = bench_model("text", folder)
    for side in ("base", "adapter"):
        if side == "adapter":
            progress("Applying adapter", done, total)
            apply_lora(model, load_file(output / "adapter.safetensors"))
        for index, row in enumerate(tests):
            case_number = chosen or index + 1
            progress("Generating answer", done, total, side, case_number)
            rendered, expected, input_value = benchmark_example(
                row, settings, tokenizer
            )
            if side == "base":
                case = dict(
                    input=input_value,
                    expected=row.get("expect", expected),
                    rendered_prompt=rendered,
                )
                if "id" in row:
                    case["id"] = row["id"]
                if "messages" in row:
                    case["messages"] = row["messages"]
                if "probe" in row:
                    case["probe"] = row["probe"]
                report["cases"].append(case)
            with torch.inference_mode():
                started = time.perf_counter()
                prediction = predict_rendered(model, tokenizer, rendered)
                report["cases"][index][side] = dict(
                    prediction=prediction,
                    seconds=round(time.perf_counter() - started, 3),
                )
            done += 1
            progress("Answer generated", done, total, side, case_number)
    progress("Scoring answers and writing report", done, total)
    directory = Path(tempfile.mkdtemp(prefix="benchmark-", dir=output))
    score_report(report, directory)
