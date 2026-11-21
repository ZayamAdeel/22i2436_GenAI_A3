"""Retrieval evaluation: precision@k (k = 1, 3, 5) plus out-of-scope behaviour.

precision@k = (# of the top-k retrieved chunks whose (source, page) is labelled relevant) / k,
averaged over all in-scope questions.

Usage:  python eval_precision.py        (needs Ollama running and ingest.py already run)
"""
import json
from pathlib import Path

from common import THRESHOLD, TOP_K
from ask import retrieve

KS = (1, 3, 5)


def is_relevant(hit, relevant):
    return any(hit["source"] == r["source"] and hit["page"] in r["pages"] for r in relevant)


def precision_at_k(flags, k):
    top = flags[:k]
    return sum(top) / k if top else 0.0


def main():
    data = json.loads((Path(__file__).parent / "eval_questions.json").read_text())
    rows, sums = [], {k: 0.0 for k in KS}
    for item in data["in_scope"]:
        hits = retrieve(item["q"], max(KS + (TOP_K,)))
        flags = [is_relevant(h, item["relevant"]) for h in hits]
        p = {k: precision_at_k(flags, k) for k in KS}
        for k in KS:
            sums[k] += p[k]
        rows.append({"q": item["q"], "top_score": round(hits[0]["score"], 3),
                     "p@1": p[1], "p@3": p[3], "p@5": p[5],
                     "retrieved": [f"{h['source']} p.{h['page']}" for h in hits]})
        print(f"P@1={p[1]:.2f} P@3={p[3]:.2f} P@5={p[5]:.2f} top-sim={hits[0]['score']:.2f} | {item['q']}")

    n = len(data["in_scope"])
    mean = {f"P@{k}": round(sums[k] / n, 3) for k in KS}
    below = sum(r["top_score"] < THRESHOLD for r in rows)

    oos = []
    for q in data["out_of_scope"]:
        top = retrieve(q, 1)[0]["score"]
        oos.append({"q": q, "top_score": round(top, 3), "refused": top < THRESHOLD})
        print(f"OUT-OF-SCOPE top-sim={top:.2f} refused={top < THRESHOLD} | {q}")

    print("\nMEAN:", mean)
    print(f"In-scope questions wrongly refused by threshold {THRESHOLD}: {below}/{n}")
    print(f"Out-of-scope questions refused: {sum(o['refused'] for o in oos)}/{len(oos)}")

    out = {"mean": mean, "n_in_scope": n, "threshold": THRESHOLD,
           "in_scope_wrongly_refused": below, "out_of_scope": oos, "rows": rows}
    (Path(__file__).parent / "eval_results.json").write_text(json.dumps(out, indent=2))
    print("Saved eval_results.json")


if __name__ == "__main__":
    main()
