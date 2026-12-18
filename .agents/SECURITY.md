# File and Data Handling

Model computation, text extraction, and retrieval run locally. The application limits document sizes, total attachment size, page counts, and training-token counts. The project loader validates container size, metadata schema, tensor shapes, and attachment SHA-256 hashes. Hashes help detect file corruption. The format does not provide package signatures or provenance verification.

Document text is treated as data. Reserved ChatML markers in questions and context are escaped before being added to the prompt. Qwen may follow textual instructions from a document and make factual or citation errors. Workflow itself does not execute model commands. PDFs are parsed inside the application process using the `lopdf` parser. Parser isolation and PDF decompression limits require separate work.

The sample project contains original tutorial text. Before transferring a working project, verify that its sources, questions, and report may be shared. The format stores this data in plaintext.
