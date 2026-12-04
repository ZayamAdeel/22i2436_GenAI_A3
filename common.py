"""Shared settings and the Ollama embedding helper."""
from pathlib import Path

import numpy as np
import requests

# ---------------- Settings (edit here) ----------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"          # the 3 PDFs live here
DB_DIR = BASE_DIR / "chroma_db"       # persisted vector store
COLLECTION = "papers"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "all-minilm"            # 384-dim sentence embedding model
CHAT_MODEL = "qwen2.5:3b-instruct"    # swap for qwen2.5:1.5b-instruct-q4_K_M if RAM is tight

CHUNK_CHARS = 600                     # max characters per chunk
OVERLAP_SENTENCES = 1                 # sentences repeated at the start of the next chunk
TOP_K = 5
THRESHOLD = 0.30                      # min cosine similarity of the best chunk
OCR_MIN_CHARS = 50                    # pages with less text than this fall back to OCR
# -------------------------------------------------------


def embed(texts, batch_size=32):
    """Embed a list of strings with Ollama and return L2-normalised float32 vectors.

    Normalising means dot product == cosine similarity, which keeps the maths safe.
    """
    if isinstance(texts, str):
        texts = [texts]
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": batch},
            timeout=120,
        )
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    arr = np.asarray(out, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms
