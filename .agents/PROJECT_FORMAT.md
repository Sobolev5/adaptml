# AdaptML Project Format

On the start screen, **Open project…** selects an `.aml` file. Then select a model with research tools and CPU/GPU, and click **Load model & project**. After loading the weights, the application validates the container and opens Workflow. The project is rejected if the bound weights or tokenizer do not match. **Remove selection** allows loading only the model.

In the FirstLaunch build, the `projects` directory contains two current examples: `Vacuum-Manual.aml` (a three-page manual for the fictional AeroMini and 26 questions) and `Smart-Home.aml` (tools, Python source code, instructions, and simulator state). Neither contains a pretrained LoRA or saved measurement results. Smart Home uses deterministic Python command parsing rather than language-model tool selection.

**Save .aml** writes Workflow, settings, and runs together. **Portable .aml** saves an example or project with all its data but without research runs. Base weights are installed separately. AdaptML checks weight and tokenizer SHA-256 hashes before running a bound project.

Version 1 `.aml` is an uncompressed ZIP container of up to 256 MB. `manifest.json` contains `format: "adaptml"`, `schema_version`, base-model hashes, and the SHA-256 of every attachment.

| Attachment | Contents |
| --- | --- |
| `config.json` | Name, goal, retrieval settings, extracted text, and Workflow report or simulator state |
| `workspace.safetensors` | Prompt, activations, A/B comparison, branches, and PCA basis |
| `documents/<sha256>` | Original documents |
| `tests/cases.jsonl` | Examples split into train, validation, and test |
| `adapter.safetensors` | Output-head LoRA matrices and adapter parameters |
| `tools.json`, `scripts/home_simulator.py` | Tool definitions and Smart Home example source code |

AdaptML validates attachment sizes, names, and hashes before loading their contents. Python source code inside a project is stored for viewing and transfer. Simulator buttons run the embedded copy through local Python 3. Saving replaces the destination file after a temporary file in the same directory has been written completely.

**File → Open Workspace** also opens earlier `.mlb` files (Safetensors versions 1–3). To migrate such a project to the current format, open it and save it as `.aml`. GGUF for LM Studio is created with a separate button after training or importing LoRA.
