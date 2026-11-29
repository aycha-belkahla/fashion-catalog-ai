"""Fashion Catalog AI - logic (no user interface).

Same methods as the Colab notebook 01_data_prep:
- CLIP ViT-B/32 on CPU for text and image embeddings
- FAISS index over the 1,000 saved image embeddings
- hybrid search = Gemini A4 tag filters + CLIP ranking (Cell 29/30)
- shopping assistant = Gemini chat with search_products / get_product tools (Cell 30/31)
- auto-tag one uploaded photo with Gemini (Cell 38)
The Gemini key is read from the GEMINI_API_KEY environment variable (never written in code).
"""
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
import pandas as pd
import torch
from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import BaseModel
from transformers import CLIPModel, CLIPProcessor

BASE = Path(__file__).parent
DATA = BASE / "data"
RESULTS = BASE / "results"
IMAGES = DATA / "images"

MODEL_BULK = "gemini-3.5-flash-lite"
CLIP_ID = "openai/clip-vit-base-patch32"
MAX_REQUESTS = 15  # per visitor, to protect the free Gemini quota

torch.set_num_threads(2)

# ---------- data ----------
E = np.load(DATA / "clip_image_embeddings.npy").astype("float32")
clip_ids = [str(x) for x in json.load(open(DATA / "clip_ids.json"))]
index = faiss.IndexFlatIP(E.shape[1])
index.add(E)

COLOUR_FAMILY = {
    "Black": "black", "Charcoal": "black", "White": "white", "Off White": "white", "Cream": "white",
    "Grey": "grey", "Grey Melange": "grey", "Silver": "grey", "Steel": "grey", "Metallic": "grey",
    "Blue": "blue", "Navy Blue": "blue", "Turquoise Blue": "blue", "Teal": "blue",
    "Red": "red", "Maroon": "red", "Burgundy": "red", "Rust": "red",
    "Pink": "pink", "Magenta": "pink", "Peach": "pink", "Rose": "pink",
    "Purple": "purple", "Lavender": "purple", "Mauve": "purple",
    "Green": "green", "Olive": "green", "Sea Green": "green", "Lime Green": "green", "Fluorescent Green": "green",
    "Yellow": "yellow", "Mustard": "yellow", "Gold": "yellow", "Orange": "orange",
    "Brown": "brown", "Coffee Brown": "brown", "Tan": "brown", "Beige": "brown", "Khaki": "brown",
    "Copper": "brown", "Bronze": "brown", "Nude": "brown", "Skin": "brown", "Taupe": "brown",
    "Mushroom Brown": "brown", "Multi": "multi"}

# Gemini A4 tags (the tags the hybrid search filters on)
tags = pd.read_json(DATA / "gemini_tags_A4.jsonl", lines=True, dtype={"product_id": str})
tags["product_id"] = tags["product_id"].astype(str)
tags = tags.drop_duplicates("product_id", keep="last").set_index("product_id")
tags["colour_family"] = tags["base_colour"].map(COLOUR_FAMILY)
tags = tags[[c for c in ["article_type", "gender", "base_colour", "colour_family", "usage",
                         "description_en", "description_fr", "confidence"] if c in tags.columns]]

GENDERS = ["Men", "Women", "Boys", "Girls", "Unisex"]
COLOURS = sorted(set(COLOUR_FAMILY.values()))
USAGES = sorted(tags["usage"].dropna().unique())
TYPES = sorted(tags["article_type"].dropna().unique())

# one catalog photo per type, for the "try a sample" buttons
SAMPLE_IDS = {t: tags.index[tags["article_type"] == t][0]
              for t in ["Casual Shoes", "Handbags", "Watches", "Kurtas", "Sunglasses"] if t in set(tags["article_type"])}

# ---------- CLIP on CPU ----------
clip = CLIPModel.from_pretrained(CLIP_ID).eval()
proc = CLIPProcessor.from_pretrained(CLIP_ID)


def as_tensor(e):
    """Newer transformers may return an object instead of a tensor: take the vector."""
    return e if torch.is_tensor(e) else e.pooler_output


@torch.no_grad()
def embed_texts(texts):
    """Turn a list of sentences into normalized CLIP vectors."""
    x = proc(text=texts, return_tensors="pt", padding=True)
    e = as_tensor(clip.get_text_features(**x))
    return torch.nn.functional.normalize(e, dim=-1).numpy().astype("float32")


@torch.no_grad()
def embed_pil(img):
    """CLIP embedding of one PIL image, normalised like E."""
    x = proc(images=img.convert("RGB"), return_tensors="pt")
    e = as_tensor(clip.get_image_features(**x))
    return torch.nn.functional.normalize(e, dim=-1).numpy().astype("float32")


def image_path(pid):
    return IMAGES / f"{pid}.jpg"


def caption(pid):
    t = tags.loc[pid]
    return f"{pid} | {t['article_type']} | {t['base_colour']} | {t['gender']}"


# ---------- search ----------
def _rank_with_filters(qvec, gender="", colour="", usage="", article_type="", k=12, exclude=()):
    """Rank all products by CLIP similarity to qvec, keep only those whose Gemini tags pass the filters."""
    sims = E @ qvec
    results = []
    for i in np.argsort(-sims):
        pid = clip_ids[i]
        if pid not in tags.index or pid in exclude:
            continue
        t = tags.loc[pid]
        if gender and t["gender"] not in (gender, "Unisex"): continue
        if colour and t["colour_family"] != colour: continue
        if usage and t["usage"] != usage: continue
        if article_type and t["article_type"] != article_type: continue
        results.append(pid)
        if len(results) == k:
            break
    return results


def hybrid_search(query, gender="", colour="", usage="", article_type="", k=12):
    """Hybrid search (Day 4): filter on Gemini's tags, then rank by CLIP text similarity."""
    return _rank_with_filters(embed_texts([query])[0], gender, colour, usage, article_type, k)


def search_by_image(img, gender="", colour="", usage="", article_type="", k=12, exclude=()):
    """Image -> most similar catalog products (CLIP image similarity), with optional tag filters."""
    return _rank_with_filters(embed_pil(img)[0], gender, colour, usage, article_type, k, exclude)


def colour_to_family(colour_text):
    """Map Gemini's free-text colour (e.g. 'Off White', 'navy blue') to one of our colour families."""
    if not colour_text:
        return ""
    c = colour_text.strip().title()
    if c in COLOUR_FAMILY:
        return COLOUR_FAMILY[c]
    low = colour_text.lower()
    for fam in COLOURS:  # e.g. 'light blue' -> 'blue'
        if fam in low:
            return fam
    for name, fam in COLOUR_FAMILY.items():  # e.g. 'maroon red' -> 'red'
        if name.lower() in low:
            return fam
    return ""


def smart_image_search(img, gender="", colour="", usage="", article_type="", k=12, exclude=()):
    """Smart photo search = hybrid search for photos.
    1) Gemini tags the photo (type, colour, gender), 2) the tags become filters
    (filters chosen by the user win), 3) CLIP image similarity ranks the products left.
    If fewer than 4 products pass, the filters are relaxed (gender, then colour).
    Returns (ids, gemini_tags, filters_used)."""
    t = tag_image(img)
    f = dict(article_type=article_type or t["article_type"],
             colour=colour or colour_to_family(t["base_colour"]),
             gender=gender or ("" if t["gender"] == "Unisex" else t["gender"]),
             usage=usage)
    qvec = embed_pil(img)[0]
    ids = _rank_with_filters(qvec, **f, k=k, exclude=exclude)
    for relax in ["gender", "colour"]:
        if len(ids) >= 4:
            break
        if f[relax] and not {"gender": gender, "colour": colour}[relax]:
            f[relax] = ""
            ids = _rank_with_filters(qvec, **f, k=k, exclude=exclude)
    return ids, t, f


# ---------- Gemini ----------
_client = None


def client():
    global _client
    if _client is None:
        _client = genai.Client()  # reads GEMINI_API_KEY from the environment
    return _client


def _retry(fn, tries=4):
    """Call fn(); retry when Gemini is busy (503/500) or rate-limited (429)."""
    for attempt in range(tries):
        try:
            return fn()
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == tries - 1:
                raise
            time.sleep(30 if e.code == 429 else 10)


SYSTEM_PROMPT = """You are a shopping assistant for a small online fashion shop with 1,000 products.
- Always use the search_products tool to find products. Never invent products.
- Translate the user's request into a short English query for the tool, and set filters only when the user clearly says them.
- Reply in the user's language (French, English or Arabic).
- Show at most 6 products, each with its product ID and one short reason.
- The catalog has no prices, sizes or stock. If asked, say this information is not available.
- If nothing matches, say so and suggest a close alternative search.
- If the request is too vague, ask one short question."""


def make_tools(tool_log):
    """Build the two agent tools for one visitor; each call is recorded in tool_log."""

    def search_products(query: str, gender: str = "", colour: str = "", usage: str = "",
                        article_type: str = "", k: int = 6) -> list[dict]:
        tool_log.append(dict(query=query, gender=gender, colour=colour, usage=usage, article_type=article_type))
        ids = hybrid_search(query, gender, colour, usage, article_type, k=k)
        tool_log[-1]["ids"] = ids
        return [{"id": p, "article_type": tags.loc[p, "article_type"], "colour": tags.loc[p, "base_colour"],
                 "gender": tags.loc[p, "gender"], "usage": tags.loc[p, "usage"]} for p in ids]

    def get_product(product_id: str) -> dict:
        """Return all known fields of one product from the catalog, by its product ID."""
        if product_id not in tags.index:
            return {"error": "unknown product id"}
        return {"id": product_id, **{c: str(v) for c, v in tags.loc[product_id].items()}}

    search_products.__doc__ = f"""Search the fashion catalog (1,000 products).
query: short description in ENGLISH, e.g. 'black leather formal shoes'.
gender, colour, usage, article_type: optional exact filters; leave empty if the user did not say them.
Allowed gender: Men, Women, Boys, Girls, Unisex.
Allowed colour (colour family): {', '.join(COLOURS)}.
Allowed usage: {', '.join(USAGES)}.
Allowed article_type: {', '.join(TYPES)}.
Returns up to k products with id, article_type, colour, gender, usage."""
    return [search_products, get_product]


def new_chat(tool_log):
    """A new Gemini chat for one visitor, with the two tools."""
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                      tools=make_tools(tool_log), temperature=0.2)
    return client().chats.create(model=MODEL_BULK, config=cfg)


def chat_turn(chat, tool_log, message):
    """Send one message; return (answer, ids of the products shown in the answer)."""
    tool_log.clear()
    r = _retry(lambda: chat.send_message(message))
    answer = r.text or ""
    returned = list(dict.fromkeys(i for c in tool_log for i in c.get("ids", [])))
    shown = [i for i in returned if i in answer][:6]
    return answer, shown


class UploadTags(BaseModel):
    article_type: Literal[tuple(TYPES)]
    gender: Literal["Men", "Women", "Boys", "Girls", "Unisex"]
    base_colour: str
    usage: Literal[tuple(USAGES)]
    confidence: float
    description_en: str
    description_fr: str


TAG_PROMPT = ("You are a fashion catalog assistant. Look at the product photo and fill in the fields. "
              "article_type must be the closest of the allowed types. base_colour is the main colour in one or two words. "
              "confidence is between 0 and 1. Descriptions: one short sentence each, in English and in French.")
_TAG_CACHE = {}


def tag_image(img):
    """Tag a PIL image with Gemini; returns a dict. Same image -> cached answer, no new request."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    data = buf.getvalue()
    key = hashlib.md5(data).hexdigest()
    if key in _TAG_CACHE:
        return _TAG_CACHE[key]
    cfg = types.GenerateContentConfig(response_mime_type="application/json",
                                      response_schema=UploadTags, temperature=0)
    r = _retry(lambda: client().models.generate_content(
        model=MODEL_BULK, config=cfg,
        contents=[types.Part.from_bytes(data=data, mime_type="image/jpeg"), TAG_PROMPT]))
    _TAG_CACHE[key] = r.parsed.model_dump()
    return _TAG_CACHE[key]
