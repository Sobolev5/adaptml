"""Package a text JSONL dataset and standalone scripts as a portable AML project."""

import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile


def save_project(
    target, source, metadata, script, check_script=None, manifest_override=None
):
    if metadata.get("task", "text") != "text":
        raise ValueError("Only text workflow projects are supported")
    limit = 256 * 1024 * 1024
    if source.resolve() == target.resolve() and not (
        script is not None
        and source.suffix.lower() == ".aml"
        and zipfile.is_zipfile(source)
    ):
        raise ValueError("Choose a new project file to preserve the source dataset")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        pending = Path(temp) / "project.aml"
        with zipfile.ZipFile(pending, "w") as archive:
            if script is not None:
                if check_script:
                    archive.writestr("check.py", check_script.encode("utf-8"))
                archive.writestr("workflow.py", script.encode("utf-8"))
                archive.writestr(
                    "workflow-project.json",
                    json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
                )

            def write_manifest(manifest):
                with archive.open("data/examples.jsonl", "w") as destination:
                    for line in manifest:
                        destination.write(line)
                        if archive.fp.tell() > limit:
                            raise ValueError("AML project exceeds 256 MiB")
                        if line.strip():
                            row = json.loads(line.decode("utf-8-sig"))
                            if not isinstance(row, dict):
                                raise ValueError(
                                    "Each dataset row must be a JSON object"
                                )

            if manifest_override:
                with Path(manifest_override).open("rb") as prepared:
                    write_manifest(prepared)
            elif zipfile.is_zipfile(source):
                with zipfile.ZipFile(source) as source_zip:
                    manifests = [
                        name
                        for name in source_zip.namelist()
                        if name.lower().endswith(".jsonl")
                    ]
                    if len(manifests) != 1:
                        raise ValueError(
                            "Expected one JSONL manifest in the dataset archive"
                        )
                    with source_zip.open(manifests[0]) as manifest:
                        write_manifest(manifest)
            else:
                with source.open("rb") as manifest:
                    write_manifest(manifest)
        if pending.stat().st_size > limit:
            raise ValueError("AML project exceeds 256 MiB")
        os.replace(pending, target)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    save_project(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        data["metadata"],
        data["script"],
        data.get("check"),
        data.get("manifest_override"),
    )
