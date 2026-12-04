# RAG over 3 research papers

Local RAG: PyMuPDF -> sentence chunks (600 chars, 1-sentence overlap) -> `all-minilm` embeddings (Ollama) -> ChromaDB (cosine) -> `qwen2.5:3b-instruct` (Ollama) with page-cited answers.

## Setup
```bash
# 1. Install Ollama (https://ollama.com), then:
ollama pull all-minilm
ollama pull qwen2.5:3b-instruct      # 8 GB RAM is fine; use qwen2.5:1.5b-instruct-q4_K_M if it is slow

# 2. Python deps
pip install -r requirements.txt

# 3. Build the index (PDFs are already in data/)
python ingest.py

# 4. Ask
streamlit run app.py                 # UI: input box, Ask button, answer, collapsible Sources
python ask.py "What is domain randomization?"   # or CLI

# 5. Evaluate retrieval (precision@1/3/5)
python eval_precision.py

# 6. Build the note PDF (after saving two screenshots as shot1.png and shot2.png here)
python make_note.py
```

## Settings
All in `common.py`: `CHUNK_CHARS=600`, `OVERLAP_SENTENCES=1`, `TOP_K=5`, `THRESHOLD=0.30`, `EMBED_MODEL`, `CHAT_MODEL`.
If you change chunking or the embedding model, re-run `ingest.py`.

## How the safeguards work
- **Threshold / out-of-scope:** if the best chunk's cosine similarity is below `THRESHOLD`, the app answers "I don't have that information." and never calls the LLM.
- **Grounding:** the prompt allows only the supplied excerpts and requires `[S#]` tags; the model is told to refuse otherwise.
- **Citations:** page references shown to the user are built from chunk metadata (source file + PDF page index), not from model text.
- **Page numbers** are PDF page indices (page 1 = first page of the file). They differ from the journal page numbers printed on the Physical AI paper.
- Tune the threshold by looking at the `top-sim` values that `eval_precision.py` prints for in-scope vs out-of-scope questions.
