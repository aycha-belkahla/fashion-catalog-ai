"""Fashion Catalog AI - Streamlit app (4 tabs). The logic lives in core.py."""
import os

import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Fashion Catalog AI", page_icon="👗", layout="wide")

# The Gemini key comes from Streamlit "Secrets" (never written in the code)
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass  # no secret set: search still works, Gemini features will show an error message


@st.cache_resource(show_spinner="Loading CLIP and the catalog (about 1 minute the first time)...")
def load_core():
    import core
    return core


core = load_core()

ss = st.session_state
ss.setdefault("n_used", 0)          # Gemini requests used by this visitor
ss.setdefault("search_ids", [])
ss.setdefault("messages", [])       # chat history: dicts with role, content, ids
ss.setdefault("tool_log", [])
ss.setdefault("chat", None)


def show_grid(ids, cols=6):
    """Show product photos in a grid with their Gemini tags as captions."""
    if not ids:
        st.info("No products found.")
        return
    columns = st.columns(cols)
    for n, pid in enumerate(ids):
        with columns[n % cols]:
            st.image(str(core.image_path(pid)), caption=core.caption(pid))


def limit_reached():
    return ss.n_used >= core.MAX_REQUESTS


st.title("👗 Fashion Catalog AI")
st.write("Auto-tagging, visual search and a shopping assistant for a 1,000-product fashion catalog.")

tab_tag, tab_search, tab_chat, tab_results = st.tabs(
    ["Auto-tag", "Search", "Shopping assistant", "Results"])

# ---------- Auto-tag ----------
with tab_tag:
    left, right = st.columns(2)
    with left:
        up = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"], key="tag_up")
        if up:
            st.image(up, width=300)
    with right:
        if st.button("Tag this product", type="primary", disabled=up is None):
            if limit_reached():
                st.warning(f"Demo limit reached ({core.MAX_REQUESTS} requests). Please come back later.")
            else:
                try:
                    with st.spinner("Gemini is looking at the photo..."):
                        t = core.tag_image(Image.open(up))
                    ss.n_used += 1
                    st.table(pd.DataFrame({
                        "field": ["type", "gender", "colour", "usage", "confidence"],
                        "value": [t["article_type"], t["gender"], t["base_colour"], t["usage"],
                                  f"{t['confidence']:.2f}"]}).set_index("field"))
                    st.markdown(f"**English:** {t['description_en']}\n\n**Français :** {t['description_fr']}")
                except Exception:
                    st.error("Sorry, the AI service is busy right now. Please try again in a minute.")

# ---------- Search ----------
with tab_search:
    left, right = st.columns([3, 1])
    with left:
        with st.form("text_search"):
            query = st.text_input("Search by text (English)", placeholder="black running shoes")
            c1, c2, c3, c4 = st.columns(4)
            g = c1.selectbox("Gender", [""] + core.GENDERS)
            c = c2.selectbox("Colour", [""] + core.COLOURS)
            u = c3.selectbox("Usage", [""] + core.USAGES)
            a = c4.selectbox("Type", [""] + core.TYPES)
            if st.form_submit_button("Search by text", type="primary") and query.strip():
                ss.search_ids = core.hybrid_search(query, g, c, u, a, k=12)
    with right:
        img_q = st.file_uploader("...or search by photo", type=["jpg", "jpeg", "png", "webp"], key="img_q")
        if st.button("Search by photo", disabled=img_q is None):
            ss.search_ids = core.search_by_image(Image.open(img_q), k=12)
    if ss.search_ids:
        st.subheader("Results")
        show_grid(ss.search_ids)

# ---------- Shopping assistant ----------
with tab_chat:
    st.markdown("Ask in **English, French or Arabic**, e.g. *Je cherche des chaussures noires pour homme*.")
    chat_col, img_col = st.columns([3, 2])
    with chat_col:
        box = st.container(height=450)
        for m in ss.messages:
            box.chat_message(m["role"]).markdown(m["content"])
        prompt = st.chat_input("Type your message")
    if prompt:
        ss.messages.append({"role": "user", "content": prompt, "ids": []})
        if limit_reached():
            answer, ids = f"Demo limit reached ({core.MAX_REQUESTS} requests). Please come back later.", []
        else:
            try:
                if ss.chat is None:
                    ss.chat = core.new_chat(ss.tool_log)
                with st.spinner("The assistant is searching..."):
                    answer, ids = core.chat_turn(ss.chat, ss.tool_log, prompt)
                ss.n_used += 1
            except Exception:
                answer, ids = "Sorry, the AI service is busy right now. Please try again in a minute.", []
        ss.messages.append({"role": "assistant", "content": answer, "ids": ids})
        st.rerun()
    with img_col:
        last_ids = next((m["ids"] for m in reversed(ss.messages) if m["role"] == "assistant"), [])
        st.markdown("**Products mentioned**")
        if last_ids:
            show_grid(last_ids, cols=2)

# ---------- Results ----------
with tab_results:
    st.markdown("""### What I measured
- **Tagging (1,000 products):** Gemini type accuracy **85%** vs CLIP zero-shot **75%**. In a manual check, **67% of 'errors' were wrong dataset labels**.
- **Search (20 queries, Precision@10):** pure CLIP **0.61** → hybrid (Gemini tags + CLIP) **0.82**.
- **Agent (20 requests, EN/FR/AR):** **17/20 passed**, **0 invented products**.""")
    for name, label, nd in [("metrics_tagging.csv", "Tagging metrics", 3),
                            ("metrics_search.csv", "Search metrics (P@10)", 2)]:
        p = core.RESULTS / name
        if p.exists():
            st.markdown(f"**{label}**")
            st.dataframe(pd.read_csv(p).round(nd), hide_index=True)
    c1, c2 = st.columns(2)
    for col, name, label in [(c1, "confusion_article_type.png", "Confusion matrix (product type)"),
                             (c2, "confidence_hist.png", "Gemini confidence: correct vs wrong")]:
        p = core.RESULTS / name
        if p.exists():
            col.image(str(p), caption=label)

st.caption("Dataset: Fashion Product Images (Kaggle, Param Aggarwal). "
           "Demo runs on a free API quota; if it fails, try again later.")
