"""Retrieve + answer. Importable (used by app.py and eval_precision.py) and a CLI.

Usage:
    python ask.py "What are the three sub-domains of Physical AI?"
    python ask.py            # interactive loop
"""
import sys

import requests

from common import (CHAT_MODEL, COLLECTION, DB_DIR, OLLAMA_URL, THRESHOLD, TOP_K,
                    embed)

REFUSAL = "I don't have that information."

# --------------------------------------------------------------- prompts
SYSTEM_PROMPT = """You are a careful research assistant. You answer questions about three research papers: \
(1) Physical AI, (2) security and privacy of LLM agents, (3) software engineering challenges for foundation-model software (FMware).

Rules:
1. Use ONLY the numbered context excerpts provided. Never use outside knowledge.
2. Every sentence of your answer must end with the excerpt tag(s) that support it, like [S1] or [S2][S3].
3. If the excerpts do not contain the answer, reply with exactly: I don't have that information.
4. If the question is not about these three papers, reply with exactly: I don't have that information.
5. Be concise (at most 5 sentences). Do not invent page numbers, authors, numbers or citations."""

USER_TEMPLATE = """Context excerpts:
{context}

Question: {question}

Answer using only the excerpts above, with [S#] tags:"""
# ----------------------------------------------------------------------


_col = None


def _collection():
    global _col
    if _col is None:
        import chromadb

        _col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    return _col


def retrieve(question, k=TOP_K):
    """Return top-k chunks by cosine similarity: [{text, source, page, score}], best first."""
    qv = embed(question)[0].tolist()
    res = _collection().query(query_embeddings=[qv], n_results=k,
                              include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "source": meta["source"], "page": meta["page"],
                     "score": 1.0 - dist})   # Chroma cosine distance = 1 - cosine similarity
    return hits


def build_prompt(question, hits):
    context = "\n\n".join(f"[S{i}] ({h['source']}, p. {h['page']})\n{h['text']}"
                          for i, h in enumerate(hits, start=1))
    return USER_TEMPLATE.format(context=context, question=question)


def generate(question, hits):
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": CHAT_MODEL, "stream": False,
              "options": {"temperature": 0.1, "num_ctx": 4096},
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": build_prompt(question, hits)}]},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def answer(question, k=TOP_K, threshold=THRESHOLD):
    """Full pipeline. Returns dict(answer, sources, hits, refused).

    Out-of-scope / unsupported questions are refused in code (similarity threshold) BEFORE the LLM
    is called, so a small model cannot talk its way around it. Page references in `sources`
    are built from chunk metadata, not from the model's text, so they cannot be hallucinated.
    """
    hits = retrieve(question, k)
    if not hits or hits[0]["score"] < threshold:
        return {"answer": REFUSAL, "sources": [], "hits": hits, "refused": True}

    used = [h for h in hits if h["score"] >= threshold]   # only chunks that clear the bar
    text = generate(question, used)
    if REFUSAL.lower().rstrip(".") in text.lower():
        return {"answer": REFUSAL, "sources": [], "hits": hits, "refused": True}

    sources = []
    for i, h in enumerate(used, start=1):
        quote = h["text"][:160].rstrip() + ("..." if len(h["text"]) > 160 else "")
        sources.append({"tag": f"S{i}", "source": h["source"], "page": h["page"],
                        "score": round(h["score"], 3), "quote": quote})
    return {"answer": text, "sources": sources, "hits": hits, "refused": False}


def print_result(res):
    print("\nANSWER:\n" + res["answer"])
    if res["sources"]:
        print("\nSOURCES:")
        for s in res["sources"]:
            print(f"  [{s['tag']}] {s['source']}, p. {s['page']}  (sim {s['score']})  \"{s['quote']}\"")
    print("\n[debug] retrieved chunks:")
    for h in res["hits"]:
        print(f"  sim={h['score']:.3f}  {h['source']} p.{h['page']}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print_result(answer(" ".join(sys.argv[1:])))
    else:
        while True:
            try:
                q = input("\nQuestion (blank to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            print_result(answer(q))
