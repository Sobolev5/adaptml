# AdaptML

## Interface and the path from task to run

The application has two main workflows. The right-hand Workflow panel guides the user from a dataset to training, evaluation, and export. The central debugger explains why Base and Edited responses diverge and provides access to activations, tokens, and layers. Simple adaptation currently requires opening the model in one menu, opening a template elsewhere, and expanding four Workflow sections. The debugger occupies most of the window even though a first-time user only needs to see a few responses.

AdaptML proposes a single short path:

| Step | What the user needs |
|---|---|
| Task | Select a base model and task type. For question answering, load examples. For a tool, specify the command, parameters, and expected result. |
| Verification | Click “Adapt and compare” and see Base / Adapted on the same held-out prompts. For tools, show the call name, arguments, and simulation result next to the response. |
| Export | Save `.aml` to transfer the project or a merged GGUF for regular generation in LM Studio. |

An “Open in debugger” button remains available on every comparison. The chart, inspector, and layer controls continue to provide the research mode.

Current training modifies a low-rank adjustment to the output head. This approach suits narrow tasks with verifiable answers. On nine held-out English routing tickets, SmolLM2 135M produced 3 exact Base responses and 6 after adaptation. This is a small functional run, not proof of accuracy on a new task; the required accuracy must be evaluated separately. For tools, verify function selection, argument correctness, and the absence of calls for requests that require no action.

## The .aml package

A single ZIP container with a format marker and version.

```text
routing.aml
├── manifest.json
├── adapter.safetensors
├── config.json
├── tools.json
├── scripts/
│   └── door_demo.py
└── tests/
    └── cases.jsonl
```

- `manifest.json` stores `format: "adaptml"`, `schema_version: 1`, the base-model identifier, pinned revision, SHA-256 hashes of the weights and tokenizer, and checksums for archive entries.
- `adapter.safetensors` stores training results. The manifest specifies the adapter format, rank, alpha, and target modules. The current `lm_head` adapter and future PEFT adapters use different format values.
- `config.json` defines the system prompt, chat template, generation parameters, and expected output format.
- `tools.json` declares tool identifiers, argument schemas, entry points, confirmation policy, and permitted effects.
- `scripts/` contains demonstration source code and approved integrations. AdaptML reads these files as data when opening a package. Execution requires an explicitly permitted handler.
- `tests/cases.jsonl` contains prompts and expected responses or calls. It can be included when submitting a project for review.

Base weights are loaded separately at an exact revision. This saves space when sharing adaptations built on the same base. GGUF remains a separate deployment artifact. Importing `.aml` validates the version, entry names, uncompressed entry sizes, and hashes. The existing `.mlb` format remains readable as a research workspace. [Safe ZIP reading rules](https://docs.python.org/3/library/zipfile.html)

## Python tool factory

A decorator registers a Python function under a stable name. Registration for tools with parameters also accepts a schema. The dispatcher permits only registered names and validated arguments. For the phrase “open the door,” a fixed rule can be used initially to debug the path from input to result. [Working demonstration](../tools/adaptml_tools_demo.py)

For free-form phrases, the model returns a proposal such as `{"tool":"door_open","arguments":{}}`. The Python dispatcher validates the schema and current user's permission, invokes the handler, and returns the result to the interface. AdaptML can display the proposal, executed call, and result separately. A small model retains the “command not recognized” option. For a real door, confirmation and device binding belong to the dispatcher and trusted integration. Simulation mode is suitable for training and tests. [How LM Studio passes tool-call proposals](https://lmstudio.ai/docs/developer/openai-compat/tools)

The first milestone should validate the name and arguments for one simulator, add the negative example “do not open the door,” and display the call result next to A/B. The `.aml` schema can then be finalized and connected to trusted-tool loading.
