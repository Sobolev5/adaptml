# AdaptML Agent Instructions

Read this file before training, evaluating, exporting, or generating with an adapter. AdaptML is agent-first: the training rules, datasets, Python harness, and resulting adapter metadata are plain local files.

## What Is Available

- `tools/agent_harness.py` — one CLI for local LoRA/QLoRA training, held-out evaluation, and deterministic generation.
- `tools/lora_train.py` — the shared multilayer trainer used by both methods.
- `tools/workflow_dataset.py` — JSONL/ZIP/AML preparation and answer-only tokenization.
- `tools/adaptml/` — verified adapter loader for any compatible Python harness.
- `examples/smart-home-commands.jsonl` — 60 English native-message records: 48 train, 6 validation, and 6 test.
- `examples/smart-home-results.json` — a real measured QLoRA run with base/adapter outputs and losses.

A Git clone contains the rules, harness, and datasets, but not the large Python runtime or base weights. Use the AdaptML installer, a prepared `dist/AdaptML` distribution, or supply an existing local Transformers model and a Python environment with `torch`, `transformers`, and `safetensors`.

An installed AdaptML distribution includes this file, `tools/`, `examples/`, `models/`, and a private Python runtime. No system Python or package installation is needed there.

## Training Rules

1. **Stay local.** Use local model and dataset paths. The harness sets offline mode and uses `trust_remote_code=False`; it does not download models or execute dataset code.
2. **Use the two explicit methods.** `--method lora` maps to `quantization="none"`; `--method qlora` maps to `quantization="nf4"`. Both call the same multilayer trainer and produce the same adapter format.
3. **Freeze the base.** Train only LoRA matrices. Never overwrite the base model or its tokenizer.
4. **Train on answers only.** For native `system` / `user` / `assistant` messages, loss covers only the final assistant content and EOS. Do not mix native messages and question/answer rows in one dataset.
5. **Keep test data held out.** Use explicit `train`, `validation`, and `test` splits. Never train or select checkpoints on test rows. Use `family` or `document_id` to keep related rows in the same split and detect cross-split leakage.
6. **Use standard attention targets by default.** `--targets standard` trains Q/K/V/O projections. `--targets extended` also trains MLP projections; it is not a different trainer.
7. **Compare fairly.** Evaluate base and adapter with the same test prompts and greedy decoding (`do_sample=False`). Keep `max_new_tokens`, seed, dataset hash, and training settings in the report.
8. **Report only measured results.** Do not invent loss, accuracy, or generated outputs. Read `results.json` and show both successes and failures.
9. **Use a new output directory.** The harness refuses to overwrite an existing run. Local `.safetensors`, `.gguf`, `.aml`, and run artifacts are not committed to Git.

## Quick Start: Repository with a Prepared Distribution

Run from the repository root. If these paths do not exist, install AdaptML first or use the generic command below with your own local model.

```powershell
$Python = "dist/AdaptML/runtime/Scripts/python.exe"
$Model = "dist/AdaptML/models/SmolLM2-135M-Instruct"
```

Run from an installed AdaptML folder instead:

```powershell
$Python = "runtime/Scripts/python.exe"
$Model = "models/SmolLM2-135M-Instruct"
```

To use another Python environment, set `$Python = "python"` and install the locked dependencies from `tools/model-runtime-requirements.lock.txt` yourself.

## Reproduce the QLoRA Smart-Home Experiment

Choose a new output directory for every run. The commands below work after setting `$Python` and `$Model` as above.

```powershell
& $Python -I tools/agent_harness.py train `
  --model $Model `
  --dataset examples/smart-home-commands.jsonl `
  --method qlora `
  --targets standard `
  --rank 8 `
  --epochs 8 `
  --learning-rate 0.001 `
  --seed 42 `
  --output .local/agent-runs/smart-home-qlora-001
```

For full-precision LoRA, change only the method and output directory:

```powershell
& $Python -I tools/agent_harness.py train `
  --model $Model `
  --dataset examples/smart-home-commands.jsonl `
  --method lora `
  --targets standard `
  --rank 8 `
  --epochs 8 `
  --learning-rate 0.001 `
  --seed 42 `
  --output .local/agent-runs/smart-home-lora-001
```

The output directory contains:

- `adapter.safetensors` — trained LoRA matrices;
- `adapter.json` — base-file and adapter SHA-256 fingerprints;
- `training.json` — loss history and selected validation checkpoint;
- `results.json` — settings, base/adapter generations, exact matches, and JSON matches;
- `adaptml/` — the portable verified Python loader.

## Deterministic Generation from the Trained Adapter

Use the same system instruction as the training records:

```powershell
$System = "Convert the request to a JSON smart-home command. For turn_on and turn_off use exactly action and device. For set_brightness and set_temperature use exactly action, device and numeric value. Do not add other keys. Reply with JSON only."
& $Python -I tools/agent_harness.py generate `
  --model $Model `
  --adapter .local/agent-runs/smart-home-qlora-001 `
  --system $System `
  --prompt "Dim the bedroom light to 35%." `
  --max-new-tokens 64
```

Expected output from the documented run:

```json
{"action":"set_brightness","device":"bedroom_light","value":35}
```

To pass a complete native-message array instead, use `--messages messages.json` or `--messages -` with JSON on stdin. Omit `--adapter` to run the unchanged base model.

## Use the Adapter from Another Python Harness

The output adapter is directly consumable through the public `adaptml` API. Run this with a Python environment containing `torch`, `transformers`, and `safetensors`:

```python
import sys
sys.path.insert(0, r".local/agent-runs/smart-home-qlora-001")
from adaptml import generate

answer = generate(
    base=r"dist/AdaptML/models/SmolLM2-135M-Instruct",
    messages=[
        {"role": "system", "content": "Convert the request to a JSON smart-home command. For turn_on and turn_off use exactly action and device. For set_brightness and set_temperature use exactly action, device and numeric value. Do not add other keys. Reply with JSON only."},
        {"role": "user", "content": "Turn on my desk lamp."},
    ],
    max_new_tokens=64,
)
print(answer)
```

The loader verifies every base-file fingerprint and the adapter SHA-256 before applying LoRA. In an installed distribution, change `base` to `models/SmolLM2-135M-Instruct` and use the corresponding output path.

## Agent Workflow Checklist

1. Confirm the local model, dataset, Python runtime, and output paths.
2. Inspect the dataset format and split counts; do not silently change the test set.
3. Select `lora` or `qlora`, then run the harness with explicit settings.
4. Read `training.json` and `results.json`; report actual base/adapter metrics.
5. Run at least one deterministic generation through the resulting adapter.
6. Return the output directory, measured results, failures, and the exact command needed to reproduce the run.
