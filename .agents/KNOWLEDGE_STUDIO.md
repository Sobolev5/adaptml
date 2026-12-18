# Workflow and Documents

The **Workflow** button opens the right-hand panel. Here you can set a name and goal, open a tutorial project, or import your own sources. The central Activations tab and layer tree remain available alongside the panel.

PDFs are parsed locally. Each fragment retains the document name, page number, text position, and SHA-256 of the original. A source citation can open the extracted page text and save the original file. TXT, Markdown, JSON, JSONL, and CSV are imported as UTF-8 text. Scanned PDFs require external OCR.

The BM25 index scores word overlap with the question. Settings control fragment size and overlap, candidate count, and token budget. The panel shows which fragments entered the model input and which did not fit. Model-generated citation numbers are displayed separately.

The JSONL editor validates row fields, duplicate questions, fact groups, and source associations. Train, validation, and test splits are supported. Rows from the same group must belong to the same split.
