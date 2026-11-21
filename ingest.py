"""Parse the PDFs page by page, chunk them, embed them and persist a ChromaDB index.

Usage:
    ollama pull all-minilm
    python ingest.py
"""
import re
import sys

from common import (CHUNK_CHARS, COLLECTION, DATA_DIR, DB_DIR, OCR_MIN_CHARS,
                    OVERLAP_SENTENCES, embed)

# ---------------------------------------------------------------- extraction


def _ocr_page(page):
    """OCR fallback for scanned / image-only pages (needs pytesseract + tesseract)."""
    import io

    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def extract_pages(pdf_path):
    """Return [(page_number, text)] with 1-based page numbers (PDF page index)."""
    pages = []
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if len(text.strip()) < OCR_MIN_CHARS:
                try:
                    text = _ocr_page(page)
                except Exception as e:  # OCR not installed -> keep whatever text exists
                    print(f"  [warn] OCR failed on {pdf_path.name} p.{i}: {e}")
            pages.append((i, text))
    except ImportError:  # fallback so the script still works without PyMuPDF
        from pypdf import PdfReader

        for i, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
            pages.append((i, page.extract_text() or ""))
    return pages


# ------------------------------------------------------------------ chunking

_PROTECT = ["et al.", "Fig.", "Figs.", "Eq.", "e.g.", "i.e.", "vs.", "Dr.", "No.", "Vol.", "pp."]
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])")


def clean(text):
    text = re.sub(r"-\n(?=[a-z])", "", text)   # join words hyphenated across lines
    text = text.replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    for p in _PROTECT:                          # stop "et al." etc. from ending a sentence
        text = text.replace(p, p.replace(".", "<DOT>"))
    sents = _SENT_SPLIT.split(text)
    return [s.replace("<DOT>", ".").strip() for s in sents if s.strip()]


def hard_split(sentence, size):
    """Break an over-long 'sentence' (tables, equations, references) at word boundaries."""
    if len(sentence) <= size:
        return [sentence]
    parts, cur = [], ""
    for w in sentence.split(" "):
        if cur and len(cur) + 1 + len(w) > size:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_page(text, size=CHUNK_CHARS, overlap=OVERLAP_SENTENCES, min_chars=30):
    """Sentence-based chunks of <= `size` chars; the last `overlap` sentence(s) of a chunk
    are repeated at the start of the next one. Chunks never cross page boundaries."""
    sentences = []
    for s in split_sentences(clean(text)):
        sentences.extend(hard_split(s, size))

    chunks, cur, new = [], [], 0   # `new` = sentences in cur that are not carried-over overlap
    for s in sentences:
        if cur and len(" ".join(cur + [s])) > size:
            if new:
                chunks.append(" ".join(cur))
            carry = cur[-overlap:] if overlap else []
            cur = carry if len(" ".join(carry + [s])) <= size else []
            new = 0
        cur.append(s)
        new += 1
    if cur and new:
        chunks.append(" ".join(cur))
    return [c for c in chunks if len(c) >= min_chars]


# ---------------------------------------------------------------------- main


def build_records():
    ids, docs, metas = [], [], []
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {DATA_DIR}")
    for pdf in pdfs:
        n = 0
        for page_no, text in extract_pages(pdf):
            for j, c in enumerate(chunk_page(text)):
                ids.append(f"{pdf.name}::p{page_no}::c{j}")
                docs.append(c)
                metas.append({"source": pdf.name, "page": page_no, "chunk": j})
                n += 1
        print(f"{pdf.name}: {n} chunks")
    return ids, docs, metas


def main():
    import chromadb

    ids, docs, metas = build_records()
    print(f"Embedding {len(docs)} chunks...")
    vecs = embed(docs)

    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION)   # rebuild from scratch so re-runs are idempotent
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(ids), 200):
        col.add(ids=ids[i:i + 200], documents=docs[i:i + 200],
                metadatas=metas[i:i + 200], embeddings=vecs[i:i + 200].tolist())
    print(f"Done. {col.count()} chunks persisted to {DB_DIR}")


if __name__ == "__main__":
    main()
