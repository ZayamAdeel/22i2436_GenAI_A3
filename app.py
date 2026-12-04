"""Minimal Streamlit UI.  Run:  streamlit run app.py"""
import streamlit as st

from ask import answer
from common import CHAT_MODEL, EMBED_MODEL, THRESHOLD, TOP_K

st.set_page_config(page_title="Paper Q&A (RAG)", page_icon="📄")
st.title("📄 Ask the papers")
st.caption("Physical AI · LLM-agent security & privacy · SE challenges for FMware")

question = st.text_input("Your question", placeholder="e.g. What is domain randomization?")
ask = st.button("Ask", type="primary")

if ask and question.strip():
    with st.spinner("Retrieving and generating..."):
        try:
            res = answer(question.strip())
        except Exception as e:
            st.error(f"Could not run the pipeline. Is Ollama running and has ingest.py been run?\n\n{e}")
            st.stop()

    st.subheader("Answer")
    if res["refused"]:
        st.warning(res["answer"])
    else:
        st.write(res["answer"])

    with st.expander("Sources (page refs)", expanded=False):
        if res["sources"]:
            for s in res["sources"]:
                st.markdown(f"**[{s['tag']}] {s['source']} — page {s['page']}** (similarity {s['score']})")
                st.caption(f"“{s['quote']}”")
        else:
            st.write("No chunk cleared the similarity threshold.")

    with st.expander("Debug: all retrieved chunks"):
        for h in res["hits"]:
            st.markdown(f"`{h['score']:.3f}` — {h['source']}, p. {h['page']}")
            st.text(h["text"])
elif ask:
    st.info("Type a question first.")

st.sidebar.markdown(f"**Chat model:** {CHAT_MODEL}  \n**Embeddings:** {EMBED_MODEL}  \n"
                    f"**k:** {TOP_K}  \n**Threshold:** {THRESHOLD}")
