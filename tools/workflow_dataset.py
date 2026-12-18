"""Read local JSONL or zipped JSONL and build answer-only training examples."""

import hashlib
import io
import json
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path


def validate_messages(messages, number=None):
    where = f"Line {number}: " if number is not None else ""
    if not isinstance(messages, list) or not messages:
        raise ValueError(where + "messages must be a non-empty array")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ValueError(
                where + "each message must be an object with role and content"
            )
        if message["role"] not in ("system", "user", "assistant"):
            raise ValueError(where + f"unsupported message role: {message['role']}")
        if (
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(where + "message content must be a non-empty string")
    if messages[-1]["role"] != "assistant":
        raise ValueError(where + "the last message must be assistant")
    return messages


def render_chat(tokenizer, messages):
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "The base tokenizer has no chat template; native messages cannot be rendered"
        )
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def chat_example(record, tokenizer, number=None):
    messages = validate_messages(record.get("messages"), number)
    context = messages[:-1]
    target = messages[-1]["content"]
    prompt = render_chat(tokenizer, context)
    return context, target, prompt


def response_tokens(tokenizer, target):
    if tokenizer.eos_token_id is None:
        raise ValueError("The base tokenizer has no EOS token")
    return tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]


def record_format(record, settings, number):
    native = "messages" in record
    legacy = settings["question"] in record or settings["answer"] in record
    if native and legacy:
        raise ValueError(
            f"Line {number}: do not mix messages and question/answer in one record"
        )
    return "messages" if native else "question_answer"


@contextmanager
def dataset_stream(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [
                item
                for item in archive.infolist()
                if item.filename.lower().endswith(".jsonl")
            ]
            if len(members) != 1:
                raise ValueError("ZIP must contain exactly one JSONL dataset")
            emit("Reading " + members[0].filename)
            with archive.open(members[0]) as member, io.TextIOWrapper(
                member, encoding="utf-8-sig"
            ) as stream:
                yield stream
    else:
        with open(path, encoding="utf-8-sig") as stream:
            yield stream


def scenario_prompt(question, scenario):
    if scenario == "tool":
        return (
            question
            + "\nAvailable tool: set_light(room: string, brightness: integer 0..100) and list_lights(). Return JSON with name and arguments."
        )
    return question


def prepare(settings, tokenizer):
    limit = settings.get("max_example_tokens", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError(
            "max_example_tokens must be zero (model context) or a positive integer"
        )
    config = json.loads(
        (Path(settings["model"]) / "config.json").read_text(encoding="utf-8")
    )
    capacities = [
        v
        for v in (config.get("max_position_embeddings"), tokenizer.model_max_length)
        if type(v) is int and 0 < v < 10**12
    ]
    capacity = min(capacities) if capacities else None
    if not limit and capacity is None:
        raise ValueError(
            "Model context is unknown. Set Maximum tokens per example explicitly."
        )
    effective = min(limit, capacity) if limit and capacity else (limit or capacity)
    splits = ("train", "validation", "test")
    documents = {split: set() for split in splits}
    missing_ids = dict.fromkeys(splits, 0)
    lengths = []
    over = []
    counts = dict.fromkeys(splits, 0)
    train_tokens = 0
    validation_only = settings["operation"] == "validate"
    rows = []
    seen = set()
    skipped = 0
    input_format = None
    digest = hashlib.sha256()
    with dataset_stream(settings["dataset"]) as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            if len(seen) >= 10000:
                raise ValueError("Maximum dataset size is 10000 examples")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {number}: expected a JSON object")
            kind = record_format(record, settings, number)
            if input_format is not None and kind != input_format:
                raise ValueError(
                    f"Line {number}: do not mix messages and question/answer formats in one dataset"
                )
            input_format = input_format or kind
            split = record.get("split")
            if split not in ("train", "validation", "test"):
                raise ValueError(
                    f"Line {number}: set split to train, validation or test"
                )
            if kind == "messages":
                context, answer, prompt = chat_example(record, tokenizer, number)
                key = json.dumps(
                    context, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
            else:
                question = record.get(settings["question"])
                answer = record.get(settings["answer"])
                if not isinstance(answer, str) or not answer.strip():
                    if settings["skip_empty"]:
                        skipped += 1
                        continue
                    raise ValueError(f"Line {number}: missing answer")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Line {number}: missing question")
                key = question.strip().casefold()
                messages = [
                    {
                        "role": "user",
                        "content": scenario_prompt(question, settings.get("scenario")),
                    }
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            if key in seen:
                raise ValueError(
                    f"Line {number}: duplicate "
                    + ("message context" if kind == "messages" else "question")
                )
            seen.add(key)
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            response = response_tokens(tokenizer, answer)
            length = len(prefix) + len(response)
            lengths.append(length)
            counts[split] += 1
            if split == "train":
                train_tokens += length
            doc = record.get("document_id")
            if not (type(doc) in (str, int) and str(doc).strip()) and isinstance(
                record.get("family"), str
            ):
                doc = record["family"]
            if type(doc) in (str, int) and str(doc).strip():
                documents[split].add(str(doc).strip())
            else:
                missing_ids[split] += 1
            if length > effective:
                if not validation_only:
                    raise ValueError(
                        f"Line {number}: {length} tokens exceeds limit {effective}"
                    )
                over.append([number, length])
            if not validation_only:
                rows.append(dict(ids=prefix + response, start=len(prefix), split=split))
    if input_format == "messages":
        settings["input_format"] = "messages"
        settings["messages_format_version"] = 1
    if validation_only:
        ordered = sorted(lengths)
        shared = sorted(
            (documents["train"] & documents["test"])
            | (documents["train"] & documents["validation"])
            | (documents["test"] & documents["validation"])
        )
        report = dict(
            model=Path(settings["model"]).name,
            counts=counts,
            train_tokens=train_tokens,
            p95=ordered[(95 * len(ordered) + 99) // 100 - 1] if ordered else None,
            maximum=max(ordered, default=None),
            limit=limit,
            capacity=capacity,
            effective=effective,
            over=over,
            documents={s: len(documents[s]) for s in splits},
            missing_ids=missing_ids,
            overlaps=shared,
            skipped=skipped,
            input_format=input_format or "question_answer",
        )
        print(json.dumps({"dataset_stats": report}), flush=True)
        if over:
            raise ValueError(
                f"{len(over)} records exceed the effective token limit {effective}"
            )
    emit(f"Prepared {counts}, skipped {skipped}")
    if not counts["train"] or not counts["test"]:
        raise ValueError("Provide separate train and test examples")
    return rows, digest.hexdigest()


def training_device(settings):
    import torch

    choice = settings.get("device", "cpu")
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


def workflow(settings):
    from transformers import AutoTokenizer

    for field in ("model", "dataset", "question", "answer"):
        if not settings[field].strip():
            raise ValueError(f"Missing setting: {field}")
    model = str(Path(settings["model"]).resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    rows, digest = prepare(settings, tokenizer)
    if settings["operation"] == "validate":
        emit("Validated dataset")
        return
    if not settings["output"].strip():
        raise ValueError("Missing setting: output")
    destination = Path(settings["output"]).resolve()
    identity = dict(
        model=model,
        dataset_sha256=digest,
        question=settings["question"],
        answer=settings["answer"],
        skip_empty=settings["skip_empty"],
        rank=settings["rank"],
    )
    if settings.get("input_format") == "messages":
        identity.update(input_format="messages", messages_format_version=1)
    request = dict(
        model=model,
        rows=rows,
        device=training_device(settings),
        estimated_bytes=0,
        config=dict(settings, mode="standard"),
    )
    if settings["operation"] in ("evaluate", "export"):
        recorded = json.loads(
            (destination / "workflow.json").read_text(encoding="utf-8")
        )
        if recorded != identity:
            raise ValueError(
                "The model, dataset or processing rules differ from the training run"
            )
        if settings["operation"] == "export":
            export_text_weights(Path(model), destination)
            return
        request["evaluate_adapter"] = str(destination / "adapter.safetensors")
        train(request)
        return
    if destination.exists():
        raise FileExistsError("Choose a new output directory for this training run")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        train(
            dict(
                request,
                output=str(result / "adapter.safetensors"),
                report=str(result / "report.json"),
            )
        )
        (result / "workflow.json").write_text(
            json.dumps(identity, indent=2), encoding="utf-8"
        )
        result.rename(destination)
    emit("Saved " + str(destination))
