# A/B Experiments

A stores the baseline. B shows the result with the selected interventions. Use Diff to compare IDs and the top-two candidate gap. The inspector reports context divergence next to the metrics.

- **Analyze → Compare on A’s Tokens** runs configuration B on A's fixed output tokens. Probabilities reflect B's logits, while the sequence is forced from A.
- **Analyze → Patch B from A** copies the selected layer output from the same position in A. Strength 1 fully replaces the vector; an intermediate weight blends it with B's state. Weights, tokenizer, and input IDs are validated before mixing. The generation prefix comes from A.
- **Run → Fork Selected Run** saves the selected run in the Experiments tree. The next B is added as a child branch. Selecting any entry returns it to B for comparison. The archive supports 12 branches and 128 MB of tensors.
- **File → Save Workspace As** saves runs, branches, the PCA basis, and the intervention log in `.mlb`. Version 0.2.0 also reads earlier `.mlb` files. Open the same weights and tokenizer.
- **File → Recover Last Session** opens a backup of the last completed experiment. **Restore Last Draft** opens text automatically saved during editing.

An active-vector export contains the layer, the `decoder.output` point, and the weights' SHA-256. Quick Fix evaluates the activation difference between two responses. The effect is verified by rerunning generation.
