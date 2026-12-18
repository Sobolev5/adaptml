AdaptML workflow package
Type: tools
Base model: D:\_\airi\outbox\AdaptML-FirstLaunch\models\Qwen2.5-0.5B-Instruct
Model identity: Some(ModelIdentity { weights: "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe", tokenizer: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539" })
Weights are not included. Open project.aml with the matching base model in AdaptML.
The optional adapter is AdaptML output-head LoRA, not a standard PEFT adapter. External runtimes require conversion or a supported merged GGUF export.
workflow.json preserves the contract, scenarios, raw outputs and evaluation reports.
Native generation: greedy, up to 128 tokens for contract tasks; 512-token input limit. Document chat uses BM25 and the saved retrieval settings.
The exact model prompts are recorded with generated outputs. No tool implementation is required or executed.
