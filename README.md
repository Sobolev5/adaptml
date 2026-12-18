<p align="center">
  <img src="assets/adaptml-icon.png" alt="AdaptML logo" width="180">
</p>

<p align="center">
  <a href="README.md">EN English</a> | <a href="README.ru.md">ru Русский</a>
</p>

<p align="center">
  <a href="https://github.com/Sobolev5/adaptml/releases/tag/v0.1.0">
    <img src="https://img.shields.io/badge/release-v0.1.0-009485" alt="Release v0.1.0">
  </a>
  <img src="https://img.shields.io/badge/platform-Windows%20x64-0078D4" alt="Windows x64">
  <img src="https://img.shields.io/badge/training-LoRA%20%2B%20QLoRA-6E56CF" alt="LoRA and QLoRA">
</p>

<h1 align="center">AdaptML</h1>

<p align="center"><strong>Version 0.1.0 — active development.</strong></p>

AdaptML is a local desktop IDE for supervised **LoRA** and **QLoRA** training of text-generation models such as Qwen2.5 and SmolLM2. It includes a private Python runtime, supports CPU and NVIDIA GPU training, keeps base weights frozen, and exports trained adapters for the desktop application and Python Agent workflows.

## 🤖 Work with an Agent

**The repository URL is the only project-specific input required on a fresh Windows x64 machine.** Paste this URL into a coding agent with command execution access:

```text
https://github.com/Sobolev5/adaptml
```

The root **[AGENTS.md](AGENTS.md)** tells the agent to clone the repository and complete local deployment itself:

```powershell
git clone https://github.com/Sobolev5/adaptml.git
Set-Location adaptml
powershell -NoProfile -ExecutionPolicy Bypass -File tools/agent_bootstrap.ps1
```

The bootstrap script downloads and verifies the release installer, installs the private Python runtime and SmolLM2 into `dist/AdaptML`, and checks the installed harness. No system Python, pip, Rust, model download instructions, or administrator rights are required from the user. Internet access is needed for the initial download.

AdaptML includes local instructions and a general Python harness for coding agents. **AGENTS.md** documents the exact LoRA/QLoRA rules, dataset contract, training commands, deterministic evaluation, adapter fingerprints, and reuse through the public Python API.

```text
Read AGENTS.md in https://github.com/Sobolev5/adaptml, train QLoRA on
examples/smart-home-commands.jsonl, compare base and adapter on the held-out
test split, and return only measured results with the reproduction command.
```

The clone contains [the agent harness](tools/agent_harness.py), training rules, and datasets. Use the installer, an existing `dist/AdaptML` distribution, or your own local model and Python environment. The installer also copies `AGENTS.md`, `tools/`, and `examples/` into AdaptML, so the same agent workflow remains fully local after installation.

With a prepared distribution, an agent can reproduce the bundled QLoRA experiment from the repository root:

```powershell
dist/AdaptML/runtime/Scripts/python.exe -I tools/agent_harness.py train `
  --model dist/AdaptML/models/SmolLM2-135M-Instruct `
  --dataset examples/smart-home-commands.jsonl `
  --method qlora --targets standard --rank 8 --epochs 8 `
  --learning-rate 0.001 --seed 42 `
  --output .local/agent-runs/smart-home-qlora-001
```

The harness creates a portable adapter directory containing `adapter.safetensors`, SHA-256 metadata, loss history, base/adapter generations, and the verified `adaptml` loader. Use `--method lora` for full-precision LoRA without changing the trainer or output format. See [AGENTS.md](AGENTS.md) for installed-application paths, generation commands, and examples for other Python harnesses.

## 🖥️ Work through the GUI

Use the graphical interface when you prefer to control the same local workflow without commands:

1. Install AdaptML and open a model from the local **Model** library.
2. Open **Workflow**, import a dataset, and choose **LoRA** or **QLoRA · 4-bit NF4 base**.
3. Click **Train**, then **Evaluate**, **Check quality**, or **Task on test** to inspect measured results.
4. Inspect model layers, activations, attention, tokens, and Logit Lens in **Explorer**.
5. Edit the visible Python workflow when needed, then export the trained adapter for AdaptML or another Python harness.

The GUI and the agent harness use the same shared multilayer trainer and adapter format. Base weights stay frozen, and training, evaluation, and generation run locally.

### 💾 Windows x64 Installation

Run **AdaptML-Setup-0.1.0.exe**, choose an installation folder, and follow the installer. It installs AdaptML, both starter models, example projects, and a private Python runtime with all locked dependencies. No system Python, pip, or manual package installation is required. The installer also checks WebView2 and installs it when missing; this prerequisite check may require an internet connection on systems without WebView2.

The initial startup model is Qwen2.5-0.5B-Instruct. SmolLM2 135M is included for the bundled training workflows. Desktop and Start-menu shortcuts are created by the installer.

For NVIDIA development builds, see [DEVELOPMENT.md](.agents/DEVELOPMENT.md).

## 🎓 Training a Small Model

1. Open **Model → Open SmolLM2 135M** and **Workflow → More examples → Ticket Routing**.
2. In **Workflow**, choose **LoRA** or **QLoRA · 4-bit NF4 base**, then click **Train** and **Evaluate**. For your own task, load JSONL with question–answer pairs or native `system` / `user` / `assistant` messages. The `page` field may be left empty.
3. In **Saving and export**, click **Export GGUF for LM Studio**. See [Import and launch verification](.agents/DEPLOYMENT.md).

QLoRA stores frozen transformer linear weights as blocked 4-bit NF4 values: 64 values per block, two 4-bit codes per byte, and an FP32 scale for each block. Only the LoRA matrices are trained, and the output head is not quantized. The exported adapter contains the LoRA weights and remains compatible with the original full-precision base. This training path is self-contained and does not require `bitsandbytes`.

## 🏠 QLoRA Example: Deterministic Smart-Home Commands

The repository and the installed application include **[examples/smart-home-commands.jsonl](examples/smart-home-commands.jsonl)**. This synthetic English dataset contains 60 native `system` / `user` / `assistant` records: 48 for training, 6 for validation, and 6 for testing. The task is to convert natural-language requests into strict JSON commands with an `action`, a `device`, and an optional numeric `value`—without Markdown or explanations.

For example, `Dim the bedroom light to 35%.` must produce exactly `{"action":"set_brightness","device":"bedroom_light","value":35}`.

1. In **Workflow**, import `examples/smart-home-commands.jsonl` from the repository or installation folder.
2. Select **QLoRA · 4-bit NF4 base** and click **Train**. Loss is computed only on the final assistant response; the base model remains frozen.
3. Click **Evaluate** to measure validation loss, then **Check quality** or **Task on test** to compare generated commands with the held-out references.

The reproducible evaluation below uses greedy decoding (`do_sample=False`) and at most 64 new tokens. The unchanged instruct model and the QLoRA-adapted instruct model receive exactly the same prompts and generation settings.

### 📊 Actual Result: Before and After QLoRA

An actual CUDA run used **SmolLM2-135M-Instruct**, QLoRA NF4 with rank 8 on the standard attention targets, 8 epochs, learning rate 0.001, and seed 42. Answer-only training loss decreased from **1.365087 to 0.000391**, while validation loss decreased from **1.363254 to 0.003608**. The best validation checkpoint was epoch 8.

**Base model in both tables means SmolLM2-135M-Instruct without a LoRA adapter.** It is already instruction-tuned; “base” only distinguishes the unchanged instruct model from its QLoRA-adapted copy.

| Held-out test metric | Base instruct model (no adapter) | After QLoRA |
|---|---:|---:|
| Exact command matches | 0 / 6 | **6 / 6** |
| Parsed JSON equal to the expected command | 0 / 6 | **6 / 6** |

All six held-out cases are shown below, including values absent from the training split: 65%, 24 degrees, and 35%. The base column reproduces the complete generated strings from the experiment report without omissions or manual completion. Outputs that end inside a string reached the 64-new-token generation limit. QLoRA outputs are complete and exactly match the references. See [the full experiment report](examples/smart-home-results.json) for settings, losses, and the same generations in JSON form.

| Request | Base instruct model output (no adapter) | QLoRA output (after) |
|---|---|---|
| Could you turn on the living room light? | <code>Here's a JSON command that turns on the living room light:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "Lighting",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "Lighting",<br>&nbsp;&nbsp;"action_value": "</code> | `{"action":"turn_on","device":"living_room_light"}` |
| I am going to sleep; turn off the bedroom light. | <code>Here's a JSON command that converts the request to a JSON smart-home command:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "bedroom",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "light",<br>&nbsp;&nbsp;"action_</code> | `{"action":"turn_off","device":"bedroom_light"}` |
| Set the living room light to 65 percent. | <code>{<br>&nbsp;&nbsp;"action": "set_brightness",<br>&nbsp;&nbsp;"device": "Luxe",<br>&nbsp;&nbsp;"value": 65<br>}</code> | `{"action":"set_brightness","device":"living_room_light","value":65}` |
| Please make the thermostat 24 degrees. | <code>Here's the JSON command:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": {<br>&nbsp;&nbsp;&nbsp;&nbsp;"type": "thermostat",<br>&nbsp;&nbsp;&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;&nbsp;&nbsp;"value": 24<br>&nbsp;&nbsp;},<br>&nbsp;&nbsp;"device_type": "thermostat"</code> | `{"action":"set_temperature","device":"thermostat","value":24}` |
| Turn on my desk lamp. | <code>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "desk",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "lamp",<br>&nbsp;&nbsp;"action_value": "on",<br>&nbsp;&nbsp;"device_value": "100",<br>&nbsp;&nbsp;"action_type</code> | `{"action":"turn_on","device":"desk_lamp"}` |
| Dim the bedroom light to 35%. | `The bedroom light to 35% is a 35% light bulb.` | `{"action":"set_brightness","device":"bedroom_light","value":35}` |

### 🎯 How QLoRA Changed Instruction Following

The starting checkpoint was already an instruct model. Before adaptation, it could recognize that the prompt requested JSON, but it did not reliably follow the exact output instructions: it added explanations and Markdown, invented extra keys, chose incorrect devices, and sometimes reached the token limit before completing the JSON.

After QLoRA on [the smart-home dataset](examples/smart-home-commands.jsonl), the same instruct model followed this task's instructions precisely: JSON only, the required keys, the correct action and device, and the requested numeric value. This produced **6/6 exact matches on the held-out test cases**. The measured improvement applies to this smart-home output contract; it is not a claim of perfect instruction following for every possible task.

## 🐍 Readable Python, Not a Black Box

AdaptML is not a closed black box: its LoRA/QLoRA workflow is a convenient desktop wrapper around ordinary local Python scripts. The interface turns your choices into a visible `SETTINGS` dictionary, runs `workflow.py`, and displays the script's logs and results. **Check quality** follows the same approach with `check.py`.

If you know Python, you can understand exactly what happens and change it. Click **Edit Python** to inspect or modify the source, or use **Export Python script** to run and customize it outside the interface with the included Python runtime. The UI is a convenient starting point, not a hidden training protocol.

![Editable workflow.py with visible model and training settings](docs/screenshots/adaptml-python-settings.png)

![The actual Python training implementation inside AdaptML](docs/screenshots/adaptml-python-training.png)

## 📸 Screenshots

### 🗂️ Local text-model library

![AdaptML library with local Qwen2.5 and SmolLM2 text models](docs/screenshots/adaptml-model-library.png)

### 🔬 Explore the model from the inside

Open the model tree to inspect embeddings, decoder layers, normalization, attention, MLP, and the output head. Select a token to follow its internal representation across layers in Activation space, then calculate per-layer predictions with **Logit Lens** in **Token inspector**.

![AdaptML Explorer showing the Qwen2.5 layer tree, token activations, and Logit Lens](docs/screenshots/adaptml-explorer-activations.png)

### 🔤 Tokenize any prompt

Enter arbitrary text and click **Tokenize** to split it with the selected model's tokenizer. The resulting tokens are displayed individually and can be selected for activation, attention, and Logit Lens analysis.

![AdaptML splitting a custom prompt into Qwen2.5 tokens](docs/screenshots/adaptml-tokenization.png)

### ⚙️ QLoRA configuration and generated workflow.py

![AdaptML QLoRA NF4 settings and generated Python training workflow](docs/screenshots/adaptml-qlora-workflow.png)

### 📈 Real QLoRA training result on SmolLM2

![AdaptML execution log after QLoRA training on SmolLM2](docs/screenshots/adaptml-qlora-result.png)

## 🧭 Panels and Scrolling

Drag the splitter below the prompt or tokens to change their height. Vertical splitters control Explorer, Inspector, and Workflow width. Arrows in section headers collapse sections. The bottom panel can be opened from its tab or the arrow on the right. Sizes and section states are remembered. The mouse wheel scrolls content, and Ctrl+wheel zooms the chart.

## 🚀 First Experiment

1. Open **Prompt**, enter a request, and click **Tokenize**. On the **Activations** tab, click **Run Base** to produce A.
2. Select an input or output token in **View → Show Output A/B**. Click a layer point on the chart. **View → Toggle Inspector** shows the token, Logit Lens, and metrics.
3. Configure a concept in **Tools → Intervention Settings**. Set the layer and weight in the inspector. Click **Run Edited** to produce B.
4. Use **Analyze → Find First Divergence** to jump to the first differing token. Check whether the input prefix matches.
5. Press **F9** on a layer to toggle a breakpoint, or use the layer context menu to choose a boundary. **F5** runs the experiment with breakpoints and resumes after a pause. **View → Show Debugger** opens the live context.
6. **Run → Fork Selected Run** saves a variant in the Experiments tree. The next B becomes a child branch. **File → Save Workspace As** saves runs, branches, and the PCA basis in `.aml`.
7. **Tools → Experiment Script** runs a series of measurements for the selected token. **File → Recent Workspaces** and **Recover Last Session** open workspace history.

## ✅ Artifacts and Verification

- [New visual reference](design/ide-reference.png)
- [Checklist](design/CHECKLIST.md)
- [CPU verification results](design/CPU-CHECK.json)
- [Two-shard verification](design/SHARDED-CHECK.json)
- [CUDA verification results](design/CUDA-CHECK.json)
- [Specification coverage status](.agents/IMPLEMENTATION_STATUS.md)

## 🛠️ Development

You need Rust with the `x86_64-pc-windows-msvc` target, Visual Studio Build Tools with C++, and the Windows SDK. Run commands from Developer PowerShell:

```powershell
cargo build --release --locked
cargo test --release --locked --lib
cargo test --release --locked --test reference -- --ignored --nocapture
```

The model verification command uses an already-built EXE:

```powershell
$check = Start-Process .\target\release\adaptml.exe -ArgumentList '--self-test','design/CPU-CHECK.json' -Wait -PassThru
Get-Content -Raw design/CPU-CHECK.json
$check.ExitCode
```

Build details and GPU flags are in [DEVELOPMENT.md](.agents/DEVELOPMENT.md). Architecture support is documented in [MODEL_SUPPORT.md](.agents/MODEL_SUPPORT.md).

## 📚 Workflow

Open **Workflow → Document Chat**. The example includes the AeroMini vacuum-cleaner PDF, a dataset, and retrieval settings. After training, select **LoRA + RAG**. The base model and LoRA model receive the same question and PDF fragments. **Open A/B in debugger** shows both traces in the central viewer and saves previous runs in Experiments. In **Smart Home**, parse a command, verify arguments on the **Calls** tab, and then execute one Python step.

[Workflow guide](.agents/KNOWLEDGE_STUDIO.md) · [Tutorial scenario](.agents/TUTORIALS.md) · [Project format](.agents/PROJECT_FORMAT.md) · [Workflow verification](.agents/QA_REPORT.md)

## 📏 Local Workflow Benchmark

Native chat records use a non-empty `messages` array whose last message is the target `assistant`. The tokenizer's chat template renders all earlier messages with their original roles; training loss covers only the final assistant content and EOS. Both LoRA and QLoRA use these same prepared examples, and benchmark, Explorer, and Agent API use the same rendering. Do not mix `messages` and question/answer records in one dataset. `family` is used for overlap checks when `document_id` is absent.

When importing JSONL, ZIP, or AML, the **Dataset split** dialog shows the number of train, validation, and test records. Unlabeled records default to an 80/10/10 split. If several rows belong to the same document, source, or conversation, select the field containing their shared identifier. Related rows will be placed in the same split. After confirmation, the prepared ZIP is saved in `Documents/AdaptML/datasets`. Existing labels are used as provided. Evaluate computes validation loss, while **Quality check** runs the scenario on test.

At step **1 · Training**, the editor displays `workflow.py`. After training, go to **2 · Quality check**, select the adapter directory and desired scenario. The editor opens `check.py` with the `check_case` function, and the panel shows a control dataset record. Case 0 runs all tests; a positive number selects one case by position. Both files can be edited and saved in AML. Python Export saves the file for the currently open step.

The exported script runs with the same Python used for training:

```powershell
python check.py --model MODEL_DIR --dataset PROJECT.aml --output ADAPTER_DIR
python check.py --model MODEL_DIR --dataset PROJECT.aml --output ADAPTER_DIR --case 1
python check.py --rescore PATH_TO_REPORT_JSON
```

Each check creates a separate folder in the adapter directory containing `report.html` and `report.json`. The JSON stores base and adapter predictions, references, criteria, inference time, and dataset and adapter fingerprints. `--rescore` repeats only the evaluation and writes a new report. For text scenarios, select the required rule in the panel. The Tool Calling stand recognizes `set_light` and `list_lights` and uses a local state dictionary. Tool verification includes an additional read request that must not change state. Open-ended support responses require manual assessment in the report.

## 🔌 AdaptML Python API

Export **Base + separate adapter** to obtain a portable folder containing the verified base, adapter weights, and the `adaptml/` Python package. Any Python harness with `torch`, `transformers`, and `safetensors` can load and compare the same model. Run the harness from the export folder or add that folder to `PYTHONPATH`:

```python
from adaptml import load, generate

model, tokenizer = load(enabled=True)
print(generate("Answer exactly: 2 + 2 = ?", enabled=True))
print(generate("Answer exactly: 2 + 2 = ?", enabled=False))  # unchanged base
print(generate(messages=[
    {"role": "system", "content": "Answer precisely."},
    {"role": "user", "content": "2 + 2 = ?"},
], max_new_tokens=20))
```

For an **Adapter only** export, pass `base=r"/path/to/original/base"` to `load()` or `generate()`. The loader verifies SHA-256 fingerprints for both the base files and adapter before applying LoRA. `load_model()` and `load_tokenizer()` are also available separately.

Direct programmatic training through `tools/lora_train.py` uses the same two methods as the application: `quantization: "none"` for LoRA and `quantization: "nf4"` for QLoRA. The optional `mode` setting selects target modules (`standard` for attention, `extended` for attention and MLP); it does not select another trainer. Both methods produce multilayer adapters accepted by this export loader.

For batch runs, use `tools/benchmark_suite.py` from the repository with the Python included in the AdaptML package. Pass a directory of trusted AML files, a directory of trained adapters (subdirectories named after AML files without their extensions), and a name for the new report directory. The script executes each project's embedded `check.py` (or `workflow.py check` in older AML files) and builds `index.html` and `summary.json`.

## 🤝 Contributors

- [Sobolev5](https://github.com/Sobolev5) — creator and maintainer.
- [Kimi / Moonshot AI](https://github.com/MoonshotAI) — AI development contributor: agent harness, LoRA/QLoRA workflows, installer, documentation, and verification.
