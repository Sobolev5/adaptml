"""Build the self-contained AdaptML Windows distribution and Inno Setup installer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
STAGE = DIST / "AdaptML"
CACHE = DIST / "cache"
TOOLS = ROOT / ".local" / "build-tools"

PYTHON_VERSION = "3.13.17"
PYTHON_ZIP_SHA256 = "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38"
INNO_VERSION = "7.1.1"
INNO_SETUP_SHA256 = "8a5a6711c3766a6e5fb74f280ba0e3551e719ce94538d901fdbd1f8f9920b3f0"
WEBVIEW_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
MODELS = {
    "Qwen2.5-0.5B-Instruct": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    },
    "SmolLM2-135M-Instruct": {
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    },
}
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
]


def run(command: list[str | Path], *, env: dict[str, str] | None = None) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"\n> {printable}", flush=True)
    environment = os.environ.copy() if env is None else env.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [str(part) for part in command], cwd=ROOT, env=environment, check=True
    )


def download(url: str, destination: Path, sha256: str | None = None) -> Path:
    if destination.is_file() and (sha256 is None or file_sha256(destination) == sha256):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "AdaptML-Build/1.0"})
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(request, timeout=120) as response, partial.open(
        "wb"
    ) as output:
        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
    if sha256 is not None and file_sha256(partial) != sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {url}")
    os.replace(partial, destination)
    return destination


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_environment() -> dict[str, str]:
    env = os.environ.copy()
    cargo_bin = Path.home() / ".cargo" / "bin"
    path_parts = [str(cargo_bin)]
    sdk_bin = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Windows Kits"
        / "10"
        / "bin"
    )
    if sdk_bin.is_dir():
        compilers = sorted(
            sdk_bin.glob("*/x64/rc.exe"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if compilers:
            path_parts.insert(0, str(compilers[0].parent))
    env["PATH"] = os.pathsep.join(path_parts + [env.get("PATH", "")])
    return env


def prepare_application() -> str:
    with (ROOT / "Cargo.toml").open("rb") as source:
        version = tomllib.load(source)["package"]["version"]
    env = build_environment()
    cargo = Path.home() / ".cargo" / "bin" / "cargo.exe"
    if not cargo.is_file():
        raise RuntimeError(f"Cargo not found: {cargo}")
    run([cargo, "build", "--release", "--locked", "--bin", "adaptml"], env=env)
    STAGE.mkdir(parents=True, exist_ok=True)
    executable = ROOT / "target" / "release" / "adaptml.exe"
    staged_executable = STAGE / "AdaptML.exe"
    if not staged_executable.is_file() or file_sha256(executable) != file_sha256(
        staged_executable
    ):
        shutil.copy2(executable, staged_executable)
    projects = STAGE / "projects"
    projects.mkdir(exist_ok=True)
    run(
        [
            cargo,
            "run",
            "--release",
            "--locked",
            "--example",
            "create_projects",
            "--",
            projects,
        ],
        env=env,
    )
    return version


def prepare_runtime() -> Path:
    scripts = STAGE / "runtime" / "Scripts"
    site = scripts / "Lib" / "site-packages"
    python = scripts / "python.exe"
    archive = CACHE / f"python-{PYTHON_VERSION}-embed-amd64.zip"
    download(
        f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip",
        archive,
        PYTHON_ZIP_SHA256,
    )
    if not python.is_file():
        scripts.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as package:
            package.extractall(scripts)
    pth = scripts / f"python{PYTHON_VERSION.replace('.', '')[:3]}._pth"
    pth.write_text(
        f"python{PYTHON_VERSION.replace('.', '')[:3]}.zip\n.\nLib\\site-packages\nimport site\n",
        encoding="utf-8",
    )
    requirements = ROOT / "tools" / "model-runtime-requirements.lock.txt"
    fingerprint = hashlib.sha256(
        requirements.read_bytes() + PYTHON_VERSION.encode()
    ).hexdigest()
    sentinel = scripts / "adaptml-runtime.json"
    if (
        not sentinel.is_file()
        or json.loads(sentinel.read_text(encoding="utf-8"))["fingerprint"]
        != fingerprint
    ):
        if site.exists():
            shutil.rmtree(site)
        site.mkdir(parents=True)
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--target",
                site,
                "--platform",
                "win_amd64",
                "--python-version",
                PYTHON_VERSION.rsplit(".", 1)[0],
                "--implementation",
                "cp",
                "--abi",
                "cp" + PYTHON_VERSION.replace(".", "")[:3],
                "--only-binary=:all:",
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu128",
                "-r",
                requirements,
            ]
        )
        sentinel.write_text(
            json.dumps(
                {
                    "python": PYTHON_VERSION,
                    "fingerprint": fingerprint,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    run(
        [
            python,
            "-I",
            "-c",
            "import gguf, huggingface_hub, numpy, safetensors, torch, transformers; "
            "print('Python runtime OK'); print('torch', torch.__version__); "
            "print('transformers', transformers.__version__); print('CUDA available:', torch.cuda.is_available())",
        ]
    )
    return python


def prepare_models(python: Path) -> dict[str, str]:
    revisions = {}
    for folder, info in MODELS.items():
        destination = STAGE / "models" / folder
        has_weights = (
            destination.joinpath("model.safetensors").is_file()
            or destination.joinpath("model.safetensors.index.json").is_file()
        )
        if destination.joinpath("config.json").is_file() and has_weights:
            revisions[info["repo"]] = info["revision"]
            continue
        destination.mkdir(parents=True, exist_ok=True)
        code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={info['repo']!r}, revision={info['revision']!r}, "
            f"local_dir={str(destination)!r}, allow_patterns={MODEL_FILES!r}, max_workers=4)"
        )
        env = os.environ.copy()
        env["HF_HOME"] = str(CACHE / "huggingface")
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        run([python, "-I", "-c", code], env=env)
        cache = destination / ".cache"
        if cache.exists():
            shutil.rmtree(cache)
        revisions[info["repo"]] = info["revision"]
    return revisions


def prepare_examples() -> None:
    run(
        [
            sys.executable,
            ROOT / "tools" / "package_workflow_examples.py",
            STAGE / "projects",
            STAGE / "AdaptML.exe",
        ]
    )
    destination = STAGE / "examples"
    destination.mkdir(parents=True, exist_ok=True)
    sources = {source.name: source for source in (ROOT / "examples").glob("*.jsonl")}
    for existing in destination.glob("*.jsonl"):
        if existing.name not in sources:
            existing.unlink()
    for source in sources.values():
        shutil.copy2(source, destination / source.name)


def prepare_agent_files() -> None:
    """Bundle the local agent instructions and training harness."""
    shutil.copy2(ROOT / "AGENTS.md", STAGE / "AGENTS.md")
    destination = STAGE / "tools"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        ROOT / "tools",
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def remove_bytecode_caches() -> None:
    """Keep machine-generated Python caches out of the staged application."""
    for folder in list(STAGE.rglob("__pycache__")):
        shutil.rmtree(folder)
    for file in STAGE.rglob("*.pyc"):
        file.unlink()


def prepare_prerequisites() -> None:
    download(
        WEBVIEW_URL, STAGE / "redist" / "MicrosoftEdgeWebView2RuntimeInstallerX64.exe"
    )


def build_installer(version: str) -> Path:
    setup = download(
        f"https://github.com/jrsoftware/issrc/releases/download/is-{INNO_VERSION.replace('.', '_')}/innosetup-{INNO_VERSION}-x64.exe",
        TOOLS / f"innosetup-{INNO_VERSION}-x64.exe",
        INNO_SETUP_SHA256,
    )
    inno = TOOLS / f"InnoSetup-{INNO_VERSION}"
    iscc = inno / "ISCC.exe"
    if not iscc.is_file():
        inno.mkdir(parents=True, exist_ok=True)
        run(
            [
                setup,
                "/SP-",
                "/VERYSILENT",
                "/SUPPRESSMSGBOXES",
                "/NORESTART",
                "/PORTABLE=1",
                f"/DIR={inno}",
            ]
        )
    run([iscc, f"/DAppVersion={version}", ROOT / "packaging" / "AdaptML.iss"])
    return DIST / f"AdaptML-Setup-{version}.exe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Prepare dist/AdaptML without compiling the installer",
    )
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    version = prepare_application()
    python = prepare_runtime()
    revisions = prepare_models(python)
    prepare_examples()
    prepare_agent_files()
    prepare_prerequisites()
    manifest = {
        "application": "AdaptML",
        "version": version,
        "architecture": "windows-x64",
        "python": PYTHON_VERSION,
        "models": revisions,
        "runtime": "runtime/Scripts/python.exe",
    }
    (STAGE / "build-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    remove_bytecode_caches()
    if not args.stage_only:
        installer = build_installer(version)
        print(f"\nInstaller ready: {installer}", flush=True)
    print(f"Staged application: {STAGE}", flush=True)


if __name__ == "__main__":
    main()
