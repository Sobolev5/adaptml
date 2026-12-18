# Experiment Scripts

Open **Tools → Experiment Script**. You can edit the plan in the window or load local JSON through **Open Experiment Script**. The script runs only after you explicitly click **Run Script**.

```json
{
  "prompt": "What is the capital of France? Answer in one word.",
  "target_id": 59604,
  "layers": [12, 14, 16],
  "mode": {
    "op": "steering",
    "concept": "Poeticness",
    "strengths": [0, 1.5]
  }
}
```

In Qwen2.5, token 59604 corresponds to `Paris`. The result shows the logit and probability of the specified ID, selected token, and actual time for every layer/strength combination. The limit is 24 measurements.

Supported `mode` variants:

- `{"op":"steering","concept":"Poeticness","strengths":[0,1.5]}`
- `{"op":"ablation","coordinates":[0,10]}`
- `{"op":"patch","position":29,"strengths":[0,0.5,1]}`

Patching requires baseline A with the same prompt to be stored in memory. Position is the zero-based sequence position after formatting. To retain partial results, click Stop and then **Export Measurements**. The format is limited to the application's computational operations.

The `AdaptML-0.2.0.exe --self-test path.json` mode is intended for command-line verification of the local engine.
