# Fashion Catalog AI - Streamlit app (4 tabs). The logic lives in core.py, the look in style.css.
import base64
import os
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Fashion Catalog AI", page_icon="👗", layout="wide")

# The Gemini key comes from Streamlit "Secrets" (never written in the code)
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass  # no secret set: search still works, Gemini features show an error message

GITHUB_URL = "https://github.com/aycha-belkahla/fashion-catalog-ai"
LINKEDIN_URL = ""  # paste your LinkedIn profile link here to show it in the sidebar

st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading CLIP and the catalog (about 1 minute the first time)...")
def load_core():
    import core
    return core


core = load_core()

ss = st.session_state
for key, val in {"n_used": 0, "search_ids": [], "seen": None, "messages": [], "tool_log": [],
                 "chat": None, "query": "", "mode": "Text", "photo_sample": None, "tag_sample": None}.items():
    ss.setdefault(key, val)


# ---------- helpers ----------
@lru_cache(maxsize=2048)
def img_b64(pid):
    """Product photo as base64, so it always displays (no file server or proxy needed)."""
    return base64.b64encode(core.image_path(pid).read_bytes()).decode()


def card_html(pid):
    t = core.tags.loc[pid]
    return (f'<div class="card"><div class="img"><img src="data:image/jpeg;base64,{img_b64(pid)}"/></div>'
            f'<div class="id">#{escape(pid)}</div><div class="name">{escape(str(t["article_type"]))}</div>'
            f'<span class="chip pink">{escape(str(t["base_colour"]))}</span>'
            f'<span class="chip">{escape(str(t["gender"]))}</span>'
            f'<span class="chip cyan">{escape(str(t["usage"]))}</span></div>')


def show_grid(ids, cols=6):
    """Show products as glass cards with their Gemini tags."""
    if not ids:
        st.info("No products found. Try removing a filter.")
        return
    cards = "".join(card_html(p) for p in ids)
    st.markdown(f'<div class="grid" style="grid-template-columns: repeat({cols}, minmax(0, 1fr));">{cards}</div>',
                unsafe_allow_html=True)


def chips(items):
    return " ".join(f'<span class="chip {cls}">{escape(str(v))}</span>' for v, cls in items if v)


def limit_reached():
    return ss.n_used >= core.MAX_REQUESTS


def sample_image(pid):
    return Image.open(core.image_path(pid))


# ---------- callbacks (run before the page is redrawn) ----------
def run_text_search():
    if ss.query.strip():
        ss.search_ids = core.hybrid_search(ss.query, ss.f_g, ss.f_c, ss.f_u, ss.f_t, k=12)
        ss.seen = None


def use_example(text):
    ss.mode, ss.query = "Text", text
    for k in ["f_g", "f_c", "f_u", "f_t"]:
        ss[k] = ""
    run_text_search()


def ask_example(text):
    ss.pending = text


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### 👗 Fashion Catalog AI")
    st.markdown("A portfolio project on a **1,000-product** fashion catalog "
                "(20 product types, Kaggle *Fashion Product Images*).")
    st.markdown("**How it works**\n"
                "- **Gemini** reads each photo and fills the catalog fields\n"
                "- **CLIP + FAISS** find products by text or by photo\n"
                "- **Hybrid search** = Gemini tags filter, CLIP ranks\n"
                "- **Assistant** = Gemini with 2 tools (search, product details)")
    links = f"[GitHub]({GITHUB_URL})" + (f" · [LinkedIn]({LINKEDIN_URL})" if LINKEDIN_URL else "")
    st.markdown(f"**Code:** {links}")
    st.caption(f"Gemini requests left this visit: {max(core.MAX_REQUESTS - ss.n_used, 0)} / {core.MAX_REQUESTS}")

# ---------- hero ----------
st.markdown("""<div class="hero"><span class="badge">✨ Gemini · CLIP · FAISS · AI agent</span>
<h1>What are you looking for?</h1>
<p>Auto-tag product photos, search a 1,000-product catalog by text or photo, or ask the shopping assistant.</p></div>""",
            unsafe_allow_html=True)

with st.container(border=True):
    tab_search, tab_tag, tab_chat, tab_results = st.tabs(["Search", "Auto-tag", "Shopping assistant", "Results"])

    # ---------- Search ----------
    with tab_search:
        mode = st.segmented_control("Search by", ["Text", "Photo"], key="mode", label_visibility="collapsed")
        mode = mode or "Text"
        go, q_img, smart = False, None, False

        if mode == "Text":
            st.markdown('<div class="how">Type in English. Gemini tags filter the catalog, CLIP ranks what is left.</div>',
                        unsafe_allow_html=True)
            q_col, b_col = st.columns([5, 1], vertical_alignment="bottom")
            q_col.text_input("What are you looking for?", key="query", placeholder="black running shoes for men",
                             on_change=run_text_search)
            b_col.button("Search", type="primary", on_click=run_text_search, use_container_width=True)
        else:
            st.markdown('<div class="how"><b>Smart photo search:</b> Gemini reads the type, colour and gender of your photo, '
                        'these become filters, and CLIP ranks the products by visual similarity.</div>',
                        unsafe_allow_html=True)
            up_col, opt_col = st.columns([2, 3])
            with up_col:
                up = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"], key="photo_up")
                st.caption("...or try a catalog photo:")
                s_cols = st.columns(len(core.SAMPLE_IDS))
                for c, (name, pid) in zip(s_cols, core.SAMPLE_IDS.items()):
                    if c.button(name.split()[-1], key=f"ps_{pid}", help=f"Use a catalog photo of {name}"):
                        ss.photo_sample = pid
                if up is not None:
                    ss.photo_sample = None
                q_img = Image.open(up) if up is not None else (
                    sample_image(ss.photo_sample) if ss.photo_sample else None)
            with opt_col:
                if q_img is not None:
                    st.image(q_img, width=170)
                smart = st.toggle("Smart search (uses 1 Gemini request)", value=True)
                go = st.button("Search by photo", type="primary", disabled=q_img is None)

        st.caption("Optional filters")
        f1, f2, f3, f4 = st.columns(4)
        f1.selectbox("Gender", [""] + core.GENDERS, key="f_g", format_func=lambda x: x or "Any")
        f2.selectbox("Colour", [""] + core.COLOURS, key="f_c", format_func=lambda x: x or "Any")
        f3.selectbox("Usage", [""] + core.USAGES, key="f_u", format_func=lambda x: x or "Any")
        f4.selectbox("Type", [""] + core.TYPES, key="f_t", format_func=lambda x: x or "Any")

        if mode == "Text":
            st.caption("Try:")
            ex_cols = st.columns(4)
            for c, ex in zip(ex_cols, ["white sneakers for women", "brown leather wallet", "red kurta",
                                       "black formal shoes for men"]):
                c.button(ex, key=f"ex_{ex}", on_click=use_example, args=(ex,), use_container_width=True)
        elif go and q_img is not None:
            exclude = (ss.photo_sample,) if ss.photo_sample else ()
            filters = dict(gender=ss.f_g, colour=ss.f_c, usage=ss.f_u, article_type=ss.f_t)
            if smart and not limit_reached():
                try:
                    with st.spinner("Gemini is reading the photo..."):
                        ids, t, used = core.smart_image_search(q_img, **filters, k=12, exclude=exclude)
                    ss.n_used += 1
                    ss.search_ids = ids
                    ss.seen = (t, used)
                except Exception:
                    ss.search_ids = core.search_by_image(q_img, **filters, k=12, exclude=exclude)
                    ss.seen = "busy"
            else:
                ss.search_ids = core.search_by_image(q_img, **filters, k=12, exclude=exclude)
                ss.seen = "limit" if smart else None

        if ss.search_ids:
            if isinstance(ss.seen, tuple):
                t, used = ss.seen
                saw = chips([(t["article_type"], ""), (t["base_colour"], "pink"), (t["gender"], "")])
                filt = chips([(used["article_type"], ""), (used["colour"], "pink"),
                              (used["gender"], ""), (used["usage"], "cyan")]) or "none"
                st.markdown(f'<div class="seen">Gemini saw: {saw} &nbsp;→&nbsp; filters used: {filt}</div>',
                            unsafe_allow_html=True)
            elif ss.seen == "busy":
                st.caption("Gemini is busy, so these results use visual similarity only.")
            elif ss.seen == "limit":
                st.caption("Gemini demo limit reached, so these results use visual similarity only.")
            st.markdown("#### Results")
            show_grid(ss.search_ids)

    # ---------- Auto-tag ----------
    with tab_tag:
        st.markdown('<div class="how">Upload a product photo. Gemini fills the catalog fields and writes a short '
                    'description in English and French.</div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            up_t = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"], key="tag_up")
            st.caption("...or try a catalog photo:")
            t_cols = st.columns(len(core.SAMPLE_IDS))
            for c, (name, pid) in zip(t_cols, core.SAMPLE_IDS.items()):
                if c.button(name.split()[-1], key=f"ts_{pid}", help=f"Use a catalog photo of {name}"):
                    ss.tag_sample = pid
            if up_t is not None:
                ss.tag_sample = None
            t_img = Image.open(up_t) if up_t is not None else (sample_image(ss.tag_sample) if ss.tag_sample else None)
            if t_img is not None:
                st.image(t_img, width=260)
        with right:
            if st.button("Tag this product", type="primary", disabled=t_img is None):
                if limit_reached():
                    st.warning(f"Demo limit reached ({core.MAX_REQUESTS} requests). Please come back later.")
                else:
                    try:
                        with st.spinner("Gemini is looking at the photo..."):
                            t = core.tag_image(t_img)
                        ss.n_used += 1
                        st.table(pd.DataFrame({
                            "field": ["type", "gender", "colour", "usage", "confidence"],
                            "value": [t["article_type"], t["gender"], t["base_colour"], t["usage"],
                                      f"{t['confidence']:.2f}"]}).set_index("field"))
                        st.markdown(f"**English:** {t['description_en']}\n\n**Français :** {t['description_fr']}")
                    except Exception:
                        st.error("Sorry, the AI service is busy right now. Please try again in a minute.")

    # ---------- Shopping assistant ----------
    with tab_chat:
        st.markdown('<div class="how">Ask in <b>English, French or Arabic</b>. The assistant searches the catalog '
                    'with tools and never invents products.</div>', unsafe_allow_html=True)
        ex_cols = st.columns(3)
        for c, ex in zip(ex_cols, ["Je cherche des chaussures noires pour homme", "A watch for women",
                                   "أبحث عن حقيبة يد للنساء"]):
            c.button(ex, key=f"ask_{ex}", on_click=ask_example, args=(ex,), use_container_width=True)
        chat_col, img_col = st.columns([3, 2])
        with chat_col:
            box = st.container(height=430, border=False)
            for m in ss.messages:
                box.chat_message(m["role"]).markdown(m["content"])
            prompt = st.chat_input("Type your message") or ss.pop("pending", None)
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

st.markdown('<div class="foot">Dataset: Fashion Product Images (Kaggle, Param Aggarwal). '
            'Demo runs on a free API quota; if it fails, try again later.</div>', unsafe_allow_html=True)
