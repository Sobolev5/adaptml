# Neural Debugger

Open the context menu on the layer tree. Select a **before layer** or **after layer** breakpoint. F9 toggles a breakpoint at the layer exit. F5 starts B with breakpoints and resumes after a pause. **View → Show Debugger** opens the live context.

- **Step Into** stops at the next instrumented stage: layer entry, normalization, attention output, residual addition, second normalization, MLP, or layer exit.
- **Step Layer** runs to the nearest layer completion. **Step Out** finishes the current layer or reaches token selection if the layer has already finished.
- **Step Token** runs until the next token is actually selected.
- **Run to Selected Layer** continues to the selected layer's exit.
- **Apply on continue** writes the selected coordinate value at the layer exit. The edit is recorded in the run and applied during replay.

## Breakpoint conditions

**Debug → Conditional Breakpoint** accepts one comparison, such as `activation.norm > 10`, `step.index == 2`, or `activation.has_nan == true`. Numeric indices start at zero. Supported operators are `==`, `!=`, `<`, `<=`, `>`, and `>=`.

A pause keeps the live model state in memory. The workspace saves actual activations and a log for recomputation.

## Opening a run from Workflow

After a comparison, **Open A/B in debugger** loads the prepared activations into the standard slots and opens Output A/B. Select a token and layer to inspect the trajectory. RAG and Base prompts may differ, so token positions in the two inputs do not necessarily match.
