# AdaptML · Windows CPU Acceptance

The primary reference is [ide-reference.png](ide-reference.png), attached to the new specification. The [previous light concept](adaptml-light.png) is retained as design history.

## Visual Priority

- [x] The egui shell has been removed. The interface is embedded in the Windows EXE through WebView2.
- [x] The layout follows the IDE reference: title bar, menu, and toolbar across the top; Explorer and Experiments on the left; Prompt / Activations / Tensor / Attention / Diff in the center; and a dock at the bottom.
- [x] The right column is reserved for the inspector. It opens from the View menu. By default, the view matches the reference workspace.
- [x] The A/B example uses real weights and the same English prompt as the reference. The trajectory shape depends on model activations.
- [ ] Pixel-level and manual comparison with the reference. The visual check of the new build was interrupted with Esc.

## Real Model Checks

- [x] The Windows x64 EXE has been built, and the WebView2 window has been verified to open.
- [x] The weight SHA-256 has been verified. The directory contains 290 tensors.
- [x] A Russian-language prompt is split into real tokens, including byte boundaries and IDs.
- [x] Two identical greedy runs matched in tokens and verified logits.
- [x] Logit Lens returned all 24 layers. The final-layer winner matched the generation choice.
- [x] Capturing the entire input sequence preserved the normal run result.
- [x] Steering, Knockout, and Attention Boost changed activations in the target layer.
- [x] Breakpoint entry, Step Layer, Step Token, editing while paused, and replay were verified with a real Qwen model.
- [x] The attention distribution across 14 query heads is normalized.
- [x] The binary workspace saves and loads with the PCA basis and edit history.
- [x] The original Qwen2 Candle implementation and the instrumented pass agree numerically.
- [x] UI handlers were verified through a separate DOM test. That test does not verify the window's visual rendering.

[CPU report](CPU-CHECK.json) · [Numerical comparison](REFERENCE-CHECK.md) · [Specification coverage](../.agents/IMPLEMENTATION_STATUS.md)
