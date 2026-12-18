# Evaluation

Workflow runs Base and RAG. LoRA and LoRA + RAG become available after training or importing an adapter. Every configuration uses the same question set, weights, greedy decoding, and a shared generation cap of 28 tokens. RAG receives a separate prompt containing the retrieved context, so layer-by-layer comparison accounts for different input sequences.

- **Exact match** compares the normalized response with one of the manually defined variants. Refusal phrasing is recognized for unanswerable questions.
- **Token F1** measures word overlap on answerable questions.
- **Retrieval recall** shows whether the expected page entered the model input after applying the budget.
- **Citation precision** compares model-generated numbers with the expected document and page. **Citation recall** shows the proportion of answerable questions that received a correct citation.
- **Supported answer rate** requires both an exact response and a correct citation. **Unanswerable accuracy** counts correct refusals separately.

The report stores the verbatim response and prompt, retrieval results, citations, computation parameters, and artifact identities. The “Kolobok” mini-set contains 15 training, 6 validation, and 10 test questions. Use it to verify the cycle and analyze errors.
