# ShopAI — Smart Product Finder (Hybrid RAG E-Commerce Assistant)
<img width="1000" alt="Untitled design (10) (1)" src="https://github.com/user-attachments/assets/93a48947-8eb2-4928-afa3-1a66abe4aff9" />




A modular Flask web application that pairs **hybrid retrieval (BM25 + Dense FAISS embeddings merged via Reciprocal Rank Fusion)** with **Google Gemini** to answer natural-language shopping queries, while dynamically fetching product imagery through the **Unsplash API** with in-memory caching.

---

## Features

* **Hybrid Retrieval & RRF Fusion**: Combines lexical BM25 ranking and dense FAISS semantic similarity using Reciprocal Rank Fusion (RRF), exposing per-retriever ranks and scores (`BM25`, `Dense`, `Hybrid`) alongside a normalized match badge.
* **Grounded Assistant Responses**: Generates Markdown-formatted recommendations with raw `.md` toggle, one-click copy, warning callouts for catalog gaps, and inline photo spotlight cards for products referenced in the answer.
* **API-Driven Product Images**: Resolves real-time photos via the Unsplash API using parallel `ThreadPoolExecutor` lookups and in-memory caching (no image URLs required in the product database), with gradient/initial fallbacks, shimmer skeletons, and a click-to-zoom lightbox.
* **Deployment Ready**: Structured as a modular Flask app with `vercel.json` configuration for serverless deployment.
  
---

<table>
  <thead>
    <tr>
      <th>View</th>
      <th>Preview</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Search &amp; Assistant Recommendations</strong></td>
      <td><img width="1918" height="1078" alt="image" src="https://github.com/user-attachments/assets/57bbaaef-29ef-4529-8745-8d8564eb0dbf" /></td>
    </tr>
    <tr>
      <td><strong>Matched Products Grid &amp; Scores</strong></td>
      <td><img width="1206" height="1012" alt="Matched Products Grid" src="https://github.com/user-attachments/assets/1d45a200-43e9-4b14-a567-579c24ce937c" /></td>
    </tr>
    <tr>
      <td><strong>Image Lightbox</strong></td>
      <td><img width="1200" height="877" alt="image" src="https://github.com/user-attachments/assets/ebd2514a-ba0f-46d3-8a9a-51a56fbf4d88" />
</td>
    </tr>
  </tbody>
</table>

---

## Project Structure

```text
flask_rag_app/
├── app.py                  # Flask factory, RAG resource loader, hybrid RRF search, Unsplash fetcher & cache
├── routes.py               # Blueprint routes (/, /api/chat, /api/reload, stats)
├── run.py                  # Local development entrypoint
├── vercel.json             # Vercel deployment configuration
├── test_unsplash.py        # Standalone script to verify .env loading and Unsplash API auth
├── templates/
│   └── index.html          # ShopAI UI (Markdown + DOMPurify, spotlight cards, score grid, lightbox)
└── product_db/             # Product catalog, FAISS index, and BM25 artifacts
```

---

## Environment Variables

Create a `.env` file in the project root (next to `run.py` and `app.py`):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
UNSPLASH_ACCESS_KEY=your_unsplash_access_key_here
```

* Use your Unsplash **Access Key** (`Authorization: Client-ID <key>`) for public photo search; the Secret key is not needed for search requests.
* Keep `.env` out of version control (add it to `.gitignore`).
* For Vercel deployments, add `GOOGLE_API_KEY` and `UNSPLASH_ACCESS_KEY` under **Project Settings → Environment Variables** and redeploy.

---

## Local Setup & Verification

1. **Install dependencies** and ensure your `product_db/` artifacts are in place.
2. **Test Unsplash connectivity** before starting the server:
   ```bash
   python test_unsplash.py
   ```
3. **Run the Flask app**:
   ```bash
   python run.py
   ```
4. Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` and test a query (or use one of the quick-filter chips).

---

## API Notes

* **`POST /api/chat`**: Accepts `{ "query": "...", "k": 6 }`, runs `hybrid_retrieve(...)`, enriches results with `enrich_products_with_images(retrieved)`, and returns `answer` (Markdown) plus `retrieved_products` (including `image_url`, `rank`, `rrf_score`, `bm25_score`, `similarity_score`, and retriever rank metadata).
* **Score Consistency Tip**: In `rrf_merge`, copy both `bm25_score` and `similarity_score` onto each merged document record so both cards always render numeric scores instead of `—` when a product only appears strongly in one retriever.

---

## Next Steps for Production

* Replace the dev server with a production WSGI server (e.g., Gunicorn) where applicable.
* Move the in-memory image cache to a shared/TTL cache (such as Redis) if scaling across multiple workers.
* Expand `product_db/` and tune `bm25_k`, `dense_k`, and RRF weights for your catalog.
