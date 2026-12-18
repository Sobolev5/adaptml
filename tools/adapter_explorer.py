"""Text adapter Explorer and portable export. The host supplies model and dataset helpers."""

import shutil
import torch
from safetensors.torch import load_file

try:
    from workflow_dataset import chat_example, scenario_prompt
except ImportError:
    pass  # The desktop host embeds these helpers in the same script.


def preferred_example(cfg, tests):
    root = Path(cfg["output"])
    reports = sorted(
        root.glob("benchmark-*/report.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    fingerprint = file_hash(root / "adapter.safetensors") if reports else None
    stamp = json.loads((root / "workflow.json").read_text(encoding="utf-8"))
    for path in reports:
        if path.stat().st_size > 64 * 1024 * 1024:
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            identity = (
                report["adapter_sha256"],
                report["dataset_sha256"],
                report["scenario"],
            )
            if identity != (fingerprint, stamp["dataset_sha256"], cfg["scenario"]):
                continue
            for case in report["cases"]:
                if (
                    case["base"]["score"]["passed"] is False
                    and case["adapter"]["score"]["passed"] is True
                ):
                    for index, row in enumerate(tests):
                        if "messages" in row:
                            if (
                                case.get("id") == row.get("id")
                                or case["input"] == row["messages"][:-1]
                            ):
                                return index
                        elif row[cfg["question"]] == case["input"]:
                            return index
        except (KeyError, ValueError, OSError):
            continue
        break
    return 0


def probe_input(settings, case):
    with dataset_stream(Path(settings["dataset"])) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    tests = [row for row in rows if row.get("split") == "test"]
    index = case - 1 if case else preferred_example(settings, tests)
    if not 0 <= index < len(tests):
        raise ValueError("No matching test example in dataset")
    row = tests[index]
    if "messages" in row:
        return "", row["messages"][-1]["content"], len(tests), index + 1, row
    return (
        row[settings["question"]],
        str(row[settings["answer"]]),
        len(tests),
        index + 1,
        row,
    )


def joint_projection(a, b):
    joint = torch.stack(a + b).cpu().float()
    centered = joint - joint.mean(0)
    u, s, _ = torch.linalg.svd(centered, full_matrices=False)
    coords = torch.nn.functional.pad(u[:, :3] * s[:3], (0, max(0, 3 - len(s))))
    return coords[: len(a)].tolist(), coords[len(a) :].tolist()


def compare_adapter(cfg, opt, model, tokenizer, tensors):
    try:
        prompt, answer, count, case, row = probe_input(cfg, opt.get("case", 0))
    except (ValueError, KeyError, OSError, IndexError) as error:
        return dict(
            modules=apply_weights(model, tensors, True),
            base_modules=[
                name
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear)
            ],
            layers=[],
            a=[],
            b=[],
            count=0,
            case=0,
            task="text",
            probe_error=str(error),
        )
    native = "messages" in row
    if native:
        _, answer, input_text = chat_example(row, tokenizer)
        prompt = input_text
    else:
        prompt = scenario_prompt(prompt, cfg.get("scenario", "exact"))
        input_text = tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False,
            add_generation_prompt=True,
        )
    result = dict(
        count=count,
        expected=answer,
        prompt=prompt,
        task="text",
        case=case,
        input_format="messages" if native else "question_answer",
    )
    if native:
        result["messages"] = row["messages"]
    traces = []
    generated = []
    with torch.inference_mode():
        for side in ("base", "adapter"):
            if side == "base":
                result["base_modules"] = [
                    name
                    for name, module in model.named_modules()
                    if isinstance(module, torch.nn.Linear)
                ]
            else:
                result["modules"] = apply_weights(model, tensors, True)
            ids = tokenizer(
                input_text, return_tensors="pt", add_special_tokens=False
            ).input_ids
            reference = tokenizer.encode(answer, add_special_tokens=False)
            offset = opt.get("token", 0)
            if not 0 <= offset < max(1, len(reference)):
                raise ValueError("Reference token index out of range")
            prefix = torch.tensor([ids[0].tolist() + reference[:offset]])
            output = model(input_ids=prefix, output_hidden_states=True, use_cache=False)
            traces.append(
                [hidden[0, -1].float() for hidden in output.hidden_states[1:]]
            )
            result["layers"] = [str(index) for index in range(len(traces[-1]))]
            result["tokens"] = [tokenizer.decode([token]) for token in reference]
            if reference:
                result[side + "_probability"] = float(
                    output.logits[0, -1].float().softmax(-1)[reference[offset]]
                )
            sequence = model.generate(
                input_ids=ids,
                do_sample=False,
                max_new_tokens=80,
                pad_token_id=tokenizer.eos_token_id,
            )[0, ids.shape[1] :].tolist()
            generated.append(sequence)
            result[side] = tokenizer.decode(sequence, skip_special_tokens=True)
    base_tokens, adapter_tokens = generated
    result["divergence"] = next(
        (
            index + 1
            for index, (left, right) in enumerate(zip(base_tokens, adapter_tokens))
            if left != right
        ),
        (
            min(len(base_tokens), len(adapter_tokens)) + 1
            if len(base_tokens) != len(adapter_tokens)
            else None
        ),
    )
    result["a"], result["b"] = joint_projection(*traces)
    return result


def export_adapter(cfg, opt, model, tokenizer, tensors, base, adapter):
    kind = opt["kind"]
    path = Path(opt["destination"]).resolve()
    for source in (base, adapter):
        if path.is_relative_to(source) or source.is_relative_to(path):
            raise ValueError(
                "Choose a destination outside the model and adapter folders"
            )
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        target = Path(temporary) / "export"
        target.mkdir()
        ignore = shutil.ignore_patterns(".git", ".cache", "gguf")
        if kind in ("adapter", "separate"):
            apply_weights(model, tensors)
            if kind == "separate":
                shutil.copytree(base, target / "base", ignore=ignore)
            shutil.copyfile(
                adapter / "adapter.safetensors", target / "adapter.safetensors"
            )
            (target / "adaptml").mkdir()
            (target / "adaptml" / "__init__.py").write_text(
                ADAPTML_PACKAGE, encoding="utf-8"
            )
            base_argument = (
                "" if kind == "separate" else 'base=r"/path/to/original/base", '
            )
            (target / "example.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
                "from adaptml import generate\n\n"
                f'print(generate("Answer exactly: 2 + 2 = ?", {base_argument}max_new_tokens=20))\n',
                encoding="utf-8",
            )
            (target / "README.md").write_text(
                "# AdaptML text adapter\n\n"
                "Use the bundled `adaptml` Python package from any harness with torch, transformers and safetensors installed. "
                "Run Python from this export folder or add the folder to PYTHONPATH.\n\n"
                "```python\nfrom adaptml import load, generate\n\n"
                f"model, tokenizer = load({base_argument.rstrip(', ')})\n"
                f'print(generate("Answer exactly: 2 + 2 = ?", {base_argument}enabled=True))\n'
                f'print(generate("Answer exactly: 2 + 2 = ?", {base_argument}enabled=False))  # base comparison\n\n'
                "print(generate(messages=[\n"
                "    {'role': 'system', 'content': 'Answer precisely.'},\n"
                "    {'role': 'user', 'content': '2 + 2 = ?'},\n"
                f"], {base_argument}max_new_tokens=20))\n```\n",
                encoding="utf-8",
            )
            metadata = dict(
                format="adaptml-adapter-v1",
                scale_applied_to_b=True,
                task="text",
                base_name=base.name,
                base_files=base_files(base),
                adapter_sha256=file_hash(target / "adapter.safetensors"),
            )
            (target / "adapter.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        elif kind == "merged":
            apply_weights(model, tensors)
            shutil.copytree(base, target, dirs_exist_ok=True, ignore=ignore)
            for old in [
                *target.glob("*.safetensors"),
                *target.glob("*.safetensors.index.json"),
            ]:
                old.unlink()
            model.save_pretrained(target, safe_serialization=True)
            reopened, _ = bench_model("text", target)
            for name, parameter in model.named_parameters():
                if not torch.equal(parameter, reopened.get_parameter(name)):
                    raise ValueError("Reloaded weights differ: " + name)
        else:
            raise ValueError("Unknown export format")
        target.rename(path)
    return str(path)


def adapter_operation(cfg, opt):
    if cfg.get("task", "text") != "text":
        raise ValueError("Adapter Explorer supports text models only")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = Path(cfg["model"]).resolve(strict=True)
    adapter = Path(cfg["output"]).resolve(strict=True)
    stamp = json.loads((adapter / "workflow.json").read_text(encoding="utf-8"))
    if Path(stamp["model"]).resolve() != base or stamp.get("task", "text") != "text":
        raise ValueError("The adapter belongs to another base model or task")
    tensors = load_file(adapter / "adapter.safetensors")
    model, tokenizer = bench_model("text", base)
    if opt["action"] == "compare":
        result = compare_adapter(cfg, opt, model, tokenizer, tensors)
    else:
        result = dict(
            exported=export_adapter(cfg, opt, model, tokenizer, tensors, base, adapter)
        )
    print(json.dumps({"adapter_result": result}), flush=True)
