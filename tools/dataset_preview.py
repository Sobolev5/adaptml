"""Preview a text JSONL dataset without loading model weights."""

import json
import zipfile
from pathlib import Path


def preview_dataset(settings):
    path = Path(settings["dataset"])
    archive = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None
    try:
        if archive:
            names = [
                name for name in archive.namelist() if name.lower().endswith(".jsonl")
            ]
            if len(names) != 1:
                raise ValueError("Expected one JSONL manifest")
            stream = archive.open(names[0])
        else:
            stream = path.open("rb")
        with stream:
            rows = []
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line.decode("utf-8-sig")))
                if len(rows) == 5:
                    break
        if not rows:
            raise ValueError("Dataset is empty")
        print(json.dumps({"preview": {"rows": rows}}), flush=True)
    finally:
        if archive:
            archive.close()
