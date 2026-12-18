"""Run each bundled workflow.py against its trained adapter and write a linked local scoreboard."""

import argparse
import html
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument(
        "runs", type=Path, help="One trained adapter folder per AML file stem"
    )
    parser.add_argument(
        "destination", type=Path, help="New directory for the scoreboard"
    )
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    results = []
    for project in sorted(args.projects.glob("*.aml")):
        try:
            adapter = args.runs / project.stem
            model = json.loads((adapter / "workflow.json").read_text(encoding="utf-8"))[
                "model"
            ]
            with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(
                project
            ) as archive:
                name = "check.py" if "check.py" in archive.namelist() else "workflow.py"
                script = Path(temp) / name
                script.write_bytes(archive.read(name))
                run = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-X",
                        "utf8",
                        script,
                        "check",
                        "--model",
                        model,
                        "--dataset",
                        project.resolve(),
                        "--output",
                        adapter.resolve(),
                    ],
                    capture_output=True,
                    encoding="utf-8",
                )
                if run.returncode:
                    raise RuntimeError(run.stderr.strip())
                receipt = json.loads(run.stdout.strip().splitlines()[-1])["benchmark"]
                report = Path(receipt["report"]).with_suffix(".json")
                result = json.loads(report.read_text(encoding="utf-8"))
                for ext in (".html", ".json"):
                    (args.destination / (project.stem + ext)).write_bytes(
                        report.with_suffix(ext).read_bytes()
                    )
                brief = dict(
                    project=project.stem,
                    cases=len(result["cases"]),
                    summary=result["summary"],
                )
        except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
            brief = dict(project=project.stem, error=str(exc))
        results.append(brief)
        print(json.dumps(brief, ensure_ascii=True), flush=True)
    (args.destination / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    page = [
        "<meta charset=utf-8><title>AdaptML benchmark</title><style>body{font:16px system-ui;margin:32px;color:#24374a}td,th{padding:7px 16px;text-align:left;border-bottom:1px solid #ccd5de}</style><h1>AdaptML benchmark</h1><table><tr><th>Workflow<th>Base<th>Adapter<th>Manual review"
    ]
    for row in results:
        name = html.escape(row["project"], quote=True)
        if "error" in row:
            page.append(
                "<tr><td>" + name + "<td colspan=3>" + html.escape(row["error"])
            )
        else:
            a, b = (row["summary"][key] for key in ("base", "adapter"))
            page.append(
                f'<tr><td><a href="{name}.html">{name}</a><td>{a["passed"]}/{a["scored"]}<td>{b["passed"]}/{b["scored"]}<td>{b["review"]}'
            )
    (args.destination / "index.html").write_text(
        "".join(page) + "</table>", encoding="utf-8"
    )
    return 0 if results and all("error" not in row for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
