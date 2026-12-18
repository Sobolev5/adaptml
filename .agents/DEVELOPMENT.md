# AdaptML Development

The application uses Rust, Candle, WebView2, and embedded HTML/JS/CSS. Windows development requires Rust MSVC, Visual Studio Build Tools with C++, the Windows SDK, and WebView2. Changes to `ui/*` require rebuilding the EXE.

## Self-contained Windows installer

Run `python packaging/build-windows.py` from the repository root. The build machine needs Python 3 with pip, Rust, the Windows SDK, and internet access. The script downloads the official embeddable Python 3.13 runtime, installs `tools/model-runtime-requirements.lock.txt` for Windows x64, pins both starter model revisions, creates the AML examples, and builds a 64-bit Inno Setup installer. Build tools and downloads stay under `.local/` and `dist/`.

The result is `dist/AdaptML-Setup-VERSION.exe`; the unpacked distribution is `dist/AdaptML/`. The installer places `runtime/Scripts/python.exe` beside the application, so installed copies never depend on system Python or download Python packages. WebView2 is checked during installation and its Microsoft bootstrapper runs only when the runtime is absent. Use `--stage-only` to prepare the unpacked distribution without compiling Setup.

CPU:
```powershell
cargo test --lib --locked --offline
cargo build --release --locked --offline --bin adaptml
node tests/ui/smoke.cjs
```
Offline mode assumes a populated Cargo cache. UI-test dependencies are installed from `tests/ui/package-lock.json`. Run Python tests with `runtime/Scripts/python.exe` from the user build; the system Python may not include Transformers.

CUDA: open Developer PowerShell for x64, set `CUDA_PATH` to the CUDA Toolkit, add its `bin` directory to `PATH`, and set `CUDA_COMPUTE_CAP` for the GPU. In this environment, the Toolkit is located in `target/cuda-12.8/toolkit`, and the RTX 5060 Ti capability is 120.
```powershell
cargo build --release --locked --offline --features cuda --target-dir target/cuda-build --bin adaptml --example psi_regression
```
The result is `target/cuda-build/release/adaptml.exe`. For distribution, use the name `AdaptML.exe` and keep the CUDA DLLs, `models`, `projects`, and `runtime` directories next to it. `portable-data` separates test-build settings and recovery data from the installed application.

`examples/psi_regression.rs` repeats training, independent evaluation, AML roundtrip, and export for four tasks. Tools uses the original 5 train + 1 validation examples, while test remains unchanged. The example accepts a model directory, output directory, and optional device. A loss decrease alone is not considered proof of quality.

Acceptance also requires a live RU/EN UI, keyboard and window-size checks, switching between native and Transformers backends, and rerunning fresh exports in LM Studio. Record unit, integration, and UI results separately. Do not replace user projects with test projects or delete historical reports.
