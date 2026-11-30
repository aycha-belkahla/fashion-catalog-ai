# 👗 Fashion Catalog AI

Auto-tag product photos, search a fashion catalog by text or photo, and chat with a shopping assistant, built with **Gemini**, **CLIP** and **FAISS** on a 1,000-product catalog.

**🔗 Live demo:** **[fashion-catalog-ai.streamlit.app](https://fashion-catalog-ai.streamlit.app/)**
*(Hosted free on Streamlit Community Cloud. If the app is asleep, click "Yes, get this app back up!" and wait about a minute.)*

![App demo](demo.gif)

---

## The problem

Online shops spend a lot of time filling in catalog fields (type, colour, gender, usage) by hand, and keyword search misses what shoppers actually mean ("white sneakers like this photo"). I wanted to measure how far a multimodal LLM and an embedding model can help with both.

## What it does

- **Auto-tag:** upload a product photo, and Gemini fills in the catalog fields with a structured schema and writes a short description in English and French.
- **Search by text or photo:** CLIP embeddings plus a FAISS index find visually similar products. **Hybrid search** filters on the Gemini tags, then ranks with CLIP. **Smart photo search** first lets Gemini read the photo's type, colour and gender, then uses those as filters.
- **Shopping assistant:** a Gemini chat agent with two tools (`search_products`, `get_product`). It answers in English, French or Arabic and only recommends products returned by its tools.

## Results

All numbers come from my own experiments on a 1,000-product subset (20 product types × 50 products). The full tables are in [`results/`](results/).

### 1. Tagging (Gemini Flash-Lite vs CLIP zero-shot, 1,000 products)

| Field | Gemini accuracy | CLIP zero-shot accuracy |
|---|---|---|
| Product type | **0.854** (macro-F1 0.848) | 0.750 |
| Gender | **0.924** | 0.624 |
| Colour (exact name) | **0.739** | 0.357 |
| Colour (colour family) | **0.815** | 0.553 |
| Usage | **0.830** | 0.357 |

- Sending **10 images per request** gave the same accuracy as 1 per request (type 0.76 vs 0.77 on 100 products) and was **about 4× faster**.
- **Many "errors" are label errors.** In a manual check of 12 random type errors, the dataset label was wrong in 8 (67%), both were wrong in 3, and Gemini was wrong in only 1.
- Gemini's confidence score was ≥ 0.85 for every product, so it does **not** predict errors. A better review rule is to flag products where Gemini and CLIP disagree on the type: it flags 266 of 1,000 products and catches about 73% of the errors.

![Confusion matrix](results/confusion_article_type.png)

### 2. Search (Precision@10)

| Method | P@10 |
|---|---|
| Text search, pure CLIP (20 queries) | 0.61 |
| Text search, **hybrid** (Gemini tag filters + CLIP ranking) | **0.82** |
| Image → image, same type | 0.81 |
| Image → image, same type + colour family | 0.29 |

CLIP image similarity finds the right *type* but mostly ignores *colour*. That's why the app combines it with Gemini's tags.

### 3. Shopping assistant (20 test requests: 8 EN, 8 FR, 2 AR, 2 tricky)

- **17 / 20 passed**
- **0 invented products** (every product it showed came from a tool result)
- It correctly said that prices aren't available and that the catalog has no ski jacket.

## How it works

```
Product photo ──► Gemini (structured JSON schema) ──► type · gender · colour · usage · descriptions
                                                          │ (tags)
Text query / photo ──► CLIP embedding ──► FAISS index ──► filter on Gemini tags ──► ranked products
                                                          ▲
Chat message ──► Gemini agent ──► tools: search_products / get_product
```

- `core.py`: all the logic (CLIP on CPU, FAISS, hybrid search, agent tools, tagging)
- `streamlit_app.py` + `style.css`: the user interface
- `data/`: the 1,000 photos, the CLIP embeddings and the Gemini tags (precomputed in Colab)
- `results/`: metrics (CSV) and charts (PNG)

## Dataset and credit

**Fashion Product Images** by Param Aggarwal (Kaggle), using the Hugging Face copies `ashraq/fashion-product-images-small` (labels) and `ceyda/fashion-products-small` (images). The products come from the Myntra catalog. The dataset is used here for education only, not for commercial use.

## Tech stack

Python · Gemini API (`google-genai`, structured output, function calling) · CLIP ViT-B/32 (`transformers`) · FAISS · pandas · scikit-learn · Streamlit · Google Colab

## Run it locally

```bash
git clone https://github.com/aycha-belkahla/fashion-catalog-ai.git
cd fashion-catalog-ai
pip install -r requirements.txt
mkdir -p .streamlit && echo 'GEMINI_API_KEY = "your-key"' > .streamlit/secrets.toml
streamlit run streamlit_app.py
```

Search works without a key. Auto-tag, smart photo search and the assistant need a free Gemini API key from Google AI Studio.

## Limitations and next steps

- **Label noise:** the dataset labels are often wrong, so the true accuracy is probably higher than measured.
- **Small catalog:** 1,000 products and 20 types. The agent maps anything else to the closest type.
- **Free tier:** the demo limits each visitor to 15 Gemini requests, and Gemini can be busy at times.
- **Colour in image search:** pure CLIP ignores colour. Next, I'd measure smart photo search on the 100 evaluation images and try **FashionCLIP**, a CLIP model trained on fashion.

## What I learned

- How to get **reliable structured data** out of an LLM (JSON schema, batching, retries, resume after a crash).
- That **evaluation matters more than the model**: a manual error check showed most "errors" were bad labels.
- How to combine an LLM with embeddings (hybrid search) and build a **tool-calling agent** without a framework.
