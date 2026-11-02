"""Web app:  streamlit run app/streamlit_app.py

Ask a question about the indexed contracts. The app returns ranked clauses with their source
contract and character offsets, highlighted in context, or says plainly that nothing answers it.
For TRAIN benchmark queries it can also overlay the expert-annotated answer, which is handy for
demos and debugging. Test queries are never offered here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from clausefinder.metrics import char_precision_recall  # noqa: E402
from clausefinder.service import REASONS, highlight_html, load_pipeline  # noqa: E402

st.set_page_config(page_title="Contract clause finder", page_icon="📄", layout="wide")

CONFIGS = [p for p in sorted(Path("configs").glob("*.yaml")) if p.stem not in ("loop", "search_space")]


@st.cache_resource(show_spinner="Indexing contracts…")
def get(cfg_path: str):
    return load_pipeline(cfg_path)


st.title("Contract clause finder")
st.caption("Finds the clause that answers a question, with its source and character offsets, or says there is none.")

with st.sidebar:
    cfg_path = st.selectbox("Pipeline configuration", [str(p) for p in CONFIGS],
                            index=max(0, [p.stem for p in CONFIGS].index("final")) if "final" in [p.stem for p in CONFIGS] else 0)
    k = st.slider("Results to show", 1, 10, 5)
    ctx = st.slider("Context around each passage (chars)", 0, 1500, 400, 100)

pipe, ds, info = get(cfg_path)
train_ans, train_un = ds.split("train")
examples = {f"[answerable] {q.text[:110]}": q for q in train_ans[:25]} | {f"[unanswerable] {q.text[:110]}": q for q in train_un[:8]}

with st.sidebar:
    pick = st.selectbox("Try a train query", ["(type your own)"] + list(examples))
    st.markdown(f"**{len(ds.docs)}** contracts indexed · **{len(pipe.chunks):,}** passages  \n"
                f"abstention threshold `{info['threshold']}` ({pipe.cfg['abstain']['feature']})")

default = examples[pick].text if pick in examples else ""
query = st.text_area("Question", value=default, height=90, placeholder="e.g. Does this agreement allow us to sublicense the content to a third-party platform?")

if st.button("Search", type="primary") and query.strip():
    res = pipe.search(query, k)
    gold = examples[pick] if pick in examples and examples[pick].text == query else None
    if res.scope:
        st.info(f"Contract named in the question: {res.scope}")
    if res.abstained:
        st.warning(f"**No answer.** {REASONS.get(res.reason, res.reason)}  \n"
                   f"Confidence {res.confidence:.3f} is below the threshold {res.threshold:.3f}." if res.threshold is not None
                   else f"**No answer.** {REASONS.get(res.reason, res.reason)}")
        if gold is not None and gold.answerable:
            st.error("Benchmark says this query IS answerable: this is a wrongful abstention.")
        elif gold is not None:
            st.success("Correct: this query is in the unanswerable set.")
    else:
        if gold is not None and not gold.answerable:
            st.error("This query is in the unanswerable set: the system should have abstained.")
        if gold is not None and gold.answerable:
            g = [(s.doc_id, s.start, s.end) for s in gold.spans]
            p, r = char_precision_recall([(h.doc_id, h.start, h.end) for h in res.hits], g)
            st.caption(f"Against the expert answer: char precision {p:.3f}, char recall {r:.3f}")
        for h in res.hits:
            with st.expander(f"#{h.rank} · {h.doc_id} · chars {h.start}–{h.end} · score {h.score:.3f}", expanded=h.rank <= 2):
                st.markdown(f"<div style='font-size:0.92rem;line-height:1.5'>{highlight_html(ds.docs[h.doc_id], h.start, h.end, ctx)}</div>",
                            unsafe_allow_html=True)
                if gold is not None and gold.answerable:
                    ov = [s for s in gold.spans if s.doc_id == h.doc_id and min(h.end, s.end) > max(h.start, s.start)]
                    st.caption("Overlaps the expert-annotated answer ✔" if ov else "No overlap with the expert-annotated answer")
