"""Build note.pdf (1-2 pages). Picks up eval_results.json and shot1.png / shot2.png if present,
otherwise leaves clearly marked placeholders.   Usage: python make_note.py"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from common import (CHAT_MODEL, CHUNK_CHARS, EMBED_MODEL, OVERLAP_SENTENCES, THRESHOLD, TOP_K)

here = Path(__file__).parent
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.2, leading=12)
h = ParagraphStyle("h", parent=ss["Heading2"], fontSize=11.5, spaceBefore=6, spaceAfter=3)
title = ParagraphStyle("t", parent=ss["Title"], fontSize=16, spaceAfter=4)
small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.grey)

S = []
S.append(Paragraph("RAG over Three Research Papers: Project Note", title))
S.append(Paragraph("Corpus: <i>Physical AI: Evolution, Progress, Challenges, and Prospects</i> (19 pp.); "
                   "<i>The Emerged Security and Privacy of LLM Agent</i> (36 pp.); "
                   "<i>Rethinking Software Engineering in the Foundation Model Era</i> (17 pp.). "
                   "Page numbers are PDF page indices.", body))

S.append(Paragraph("1. Configuration", h))
rows = [["Parameter", "Value"],
        ["PDF parsing", "PyMuPDF, per page (page number kept); Tesseract OCR fallback for pages with <50 chars"],
        ["Chunking", f"Sentence-based, max {CHUNK_CHARS} characters, {OVERLAP_SENTENCES}-sentence overlap; chunks never cross pages"],
        ["Metadata", "source file, page number, chunk index"],
        ["Embedding model", f"{EMBED_MODEL} (all-MiniLM-L6-v2, 384-d) via Ollama, L2-normalised"],
        ["Vector DB", "ChromaDB, persistent on disk, cosine space"],
        ["Chat model", f"{CHAT_MODEL} via Ollama, temperature 0.1"],
        ["k / threshold", f"k = {TOP_K}; similarity threshold = {THRESHOLD} on the best chunk"]]
t = Table([[Paragraph(c, body) for c in r] for r in rows], colWidths=[3.6 * cm, 13.4 * cm])
t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
S.append(t)

S.append(Paragraph("2. Design and precautions", h))
S.append(Paragraph(
    "Retrieval embeds the query and ranks chunks by cosine similarity (Chroma distance = 1 - similarity). "
    "If the best chunk scores below the threshold the system replies \"I don't have that information.\" and "
    "never calls the LLM, which also blocks out-of-scope questions. Otherwise the chunks above the threshold "
    "go into a strict prompt (answer only from excerpts, tag claims with [S#], refuse if unsupported). "
    "Page references in the Sources panel come from chunk metadata rather than model output, so they cannot be "
    "hallucinated. The Streamlit UI has one input box, an Ask button, an answer panel and collapsible Sources "
    "and debug blocks.", body))

S.append(Paragraph("3. Retrieval evaluation: precision@k", h))
res = here / "eval_results.json"
if res.exists():
    r = json.loads(res.read_text())
    m = r["mean"]
    S.append(Paragraph(
        f"{r['n_in_scope']} hand-labelled in-scope questions (relevant = chunk lies on a labelled page). "
        f"precision@k = relevant chunks in top-k / k. <b>P@1 = {m['P@1']:.2f}, P@3 = {m['P@3']:.2f}, "
        f"P@5 = {m['P@5']:.2f}.</b> In-scope questions wrongly refused at threshold {r['threshold']}: "
        f"{r['in_scope_wrongly_refused']}/{r['n_in_scope']}. Out-of-scope questions refused: "
        f"{sum(o['refused'] for o in r['out_of_scope'])}/{len(r['out_of_scope'])}. "
        "Labels are page-level, so P@k is conservative when an answer spans several pages.", body))
else:
    S.append(Paragraph("<font color='red'><b>[PLACEHOLDER]</b></font> Run <i>python eval_precision.py</i> then "
                       "<i>python make_note.py</i> to fill in P@1 / P@3 / P@5.", body))

S.append(Paragraph("4. Example Q&amp;A with page-cited answers", h))
for i in (1, 2):
    p = here / f"shot{i}.png"
    if p.exists():
        from PIL import Image as PILImage
        w, hgt = PILImage.open(p).size
        width = 16 * cm
        S.append(Image(str(p), width=width, height=width * hgt / w))
    else:
        box = Table([[Paragraph(f"<font color='red'><b>[PLACEHOLDER]</b></font> Screenshot {i}: save a "
                                f"screenshot of the app answering a question as <i>shot{i}.png</i> in this "
                                "folder and re-run make_note.py", body)]], colWidths=[17 * cm], rowHeights=[3.4 * cm])
        box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        S.append(box)
    S.append(Spacer(1, 6))

SimpleDocTemplate(str(here / "note.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.6 * cm, bottomMargin=1.4 * cm).build(S)
print("Wrote note.pdf")
