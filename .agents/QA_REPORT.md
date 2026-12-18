# AdaptML Workflow Verification

Verification was performed on December 3, 2026, on Windows x64, Intel Core i7-12700KF, and NVIDIA RTX 5060 Ti. Local Qwen2.5-0.5B-Instruct weights, batch 1, F32, and greedy decoding were used.

## Window and debugger

The real Windows build was tested for launch, opening the right-hand panel, the “Kolobok” template, actual Qwen invocation, context citations, and explicit loading of both runs. Before opening A/B, the central chart shows the previous experiment. Afterward, it displays trajectories for the two new responses. [Window screenshot](../design/WORKFLOW-UI.jpg)

The DOM test covered menus, tokenization, branches, debugger commands, Workflow opening and collapsing, and A/B transfer. Self-tests of both EXEs passed with the real model, including pauses, stepping, replay, Logit Lens, attention, PCA, and workspace saving. Seven unit tests and prefill/cached-decode logit checks against Candle passed. [CPU](../design/CPU-0.3-CHECK.json) · [CUDA](../design/CUDA-0.3-CHECK.json)

## PDF, training, and portability

Four pages were extracted from the original PDF. The test verified Russian words across line boundaries, correct source attribution, no group overlap, and rejection of a corrupted PDF. The tutorial set contains 15 train, 6 validation, and 10 test rows.

Runs A and B captured 88 and 349 input tokens respectively, each across 24 layers. For the question about the pebble, Base answered “No data,” while RAG answered that the pebble was blue. Qwen did not output a source number in that response. The panel showed the fragments supplied to the model.

On CPU, training loss decreased from 4.776 to 4.215 and validation loss from 4.114 to 3.925. CUDA measurements match when rounded to three decimal places. Attaching the adapter changed logits; removing it restored the original values bitwise on each backend. LoRA did not improve exact response accuracy on Test.

The approximately 2.6 MB package was reopened from another directory. Changing one byte in the embedded PDF caused the loader to reject it. A separate new CPU process read the CUDA export and reproduced the response. Project: `design/Kolobok.mlb` (historical artifact, not included in Git) · [CLI](../design/PORTABLE-CLI-CHECK.json)

## Response evaluation

The ten Test questions include six answerable and four unanswerable questions. CPU and CUDA produced identical quality metrics. Times are per response and exclude model loading.

| Mode | Exact match | Word F1 | Page in input | Citation precision | Refusals | CPU | CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 4/10 | 0% | — | — | 100% | 0.93 s | 0.07 s |
| RAG | 3/10 | 50% | 100% | 67% | 50% | 2.64 s | 0.19 s |
| LoRA | 2/10 | 0% | — | — | 50% | 1.13 s | 0.12 s |
| LoRA + RAG | 2/10 | 54% | 100% | 100% | 25% | 2.01 s | 0.14 s |

RAG placed the required page in the input for all six answerable questions. One response exactly matched the reference. The other two successful cases in the overall RAG score were correct refusals. RAG produced two correct citations out of three, and the hybrid produced two out of two. In no case did an exact response and a correct citation occur for the same question. End-to-end quality goals remain open.

The functional self-test with training, 40 responses, and transfer took 98.07 seconds on CPU and 8.89 seconds on CUDA on this machine. [Full CPU report](../design/KNOWLEDGE-CPU-CHECK.json) · [Full CUDA report](../design/KNOWLEDGE-CUDA-CHECK.json)

## Acceptance summary

The verified scenario covers the path from PDF to response, token research, and a portable project. Tool Calling, MCP, and standalone exports to third-party runtimes remain open. [Acceptance matrix](ACCEPTANCE_MATRIX.md)
