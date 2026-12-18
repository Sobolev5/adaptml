"""Plan a reproducible dataset split and optionally write the reviewed manifest."""

import hashlib
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "validation", "test")
SOURCE_FIELDS = (
    "document_id",
    "family",
    "source_id",
    "conversation_id",
    "group_id",
    "document",
    "source",
)
LIMIT = 256 * 1024 * 1024


def read_rows(path):
    archived = zipfile.is_zipfile(path)
    with zipfile.ZipFile(path) if archived else path.open("rb") as source:
        if archived:
            manifests = [
                entry
                for entry in source.infolist()
                if entry.filename.lower().endswith(".jsonl")
            ]
            if len(manifests) != 1:
                raise ValueError("Expected one JSONL manifest")
            entry = manifests[0]
            if entry.file_size > LIMIT:
                raise ValueError("Manifest exceeds 256 MiB")
            raw = source.read(entry)
        else:
            raw = source.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Manifest exceeds 256 MiB")
    rows = []
    for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") not in (*SPLITS, "", None):
                raise ValueError(
                    f"Line {line_no}: expected an object with a valid split or no split"
                )
            rows.append(row)
    if not rows:
        raise ValueError("Empty dataset")
    return rows, hashlib.sha256(raw).hexdigest()


def group_value(value):
    return (
        isinstance(value, (str, int, float))
        and not isinstance(value, bool)
        and value != ""
    )


def plan(rows, options):
    counts = Counter(r["split"] for r in rows if r.get("split"))
    fields = [
        k for k in rows[0] if k != "split" and all(group_value(r.get(k)) for r in rows)
    ]
    suggested = next((k for k in SOURCE_FIELDS if k in fields), "")
    group = options.get("group", suggested)
    percentages = options.get("percentages", [80, 10, 10])
    info = dict(
        total=len(rows),
        existing=sum(counts.values()),
        fields=fields,
        group=group,
        suggested=suggested,
        complete=sum(counts.values()) == len(rows),
        sample=str(rows[0].get(group, ""))[:100],
        counts=counts.copy(),
    )
    if info["complete"]:
        if not counts["train"] or not counts["test"]:
            info["problem"] = "The existing split needs both train and test rows."
        return info
    if group and group not in fields:
        raise ValueError("Grouping field is missing from some records")
    if (
        len(percentages) != 3
        or any(type(p) is not int or p < 0 for p in percentages)
        or sum(percentages) != 100
        or not percentages[0]
        or not percentages[2]
    ):
        info["problem"] = (
            "Use percentages that total 100, with positive train and test shares."
        )
        return info
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        key = json.dumps(row[group], ensure_ascii=False) if group else str(i)
        buckets[key].append(row)
    info["groups"] = len(buckets)
    pending = []
    for members in buckets.values():
        fixed = {row["split"] for row in members if row.get("split")}
        if len(fixed) > 1:
            info["problem"] = (
                "A group already belongs to more than one split. Choose another grouping field."
            )
            return info
        if fixed:
            split = fixed.pop()
            for row in members:
                if not row.get("split"):
                    row["split"] = split
                    counts[split] += 1
        else:
            pending.append(members)
    # Stable random tie breaks, larger groups first. Reserve groups for empty splits.
    random.Random(42).shuffle(pending)
    pending.sort(key=len, reverse=True)
    enabled = [s for s, p in zip(SPLITS, percentages) if p]
    empty = [s for s in enabled if not counts[s]]
    if len(empty) > len(pending):
        info["problem"] = (
            "Too few independent groups for these shares. Reduce the number of splits or add more sources."
        )
        return info
    targets = {s: len(rows) * p / 100 for s, p in zip(SPLITS, percentages)}
    for index, members in enumerate(pending):
        empty = [s for s in enabled if not counts[s]]
        choices = empty if len(pending) - index == len(empty) else enabled
        split = max(choices, key=lambda s: targets[s] - counts[s])
        for row in members:
            row["split"] = split
        counts[split] += len(members)
    info["counts"] = counts
    return info


if __name__ == "__main__":
    path, options_path, manifest = map(Path, sys.argv[1:4])
    options = json.loads(options_path.read_text(encoding="utf-8"))
    rows, digest = read_rows(path)
    if options.get("digest", digest) != digest:
        raise ValueError("Dataset changed. Open the import dialog again.")
    info = plan(rows, options)
    if options.get("apply") and not info.get("problem") and not info["complete"]:
        with manifest.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(dict(info, digest=digest), ensure_ascii=True))
