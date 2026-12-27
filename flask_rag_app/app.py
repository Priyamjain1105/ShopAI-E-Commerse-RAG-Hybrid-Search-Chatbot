import json
import os
import re
import threading
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from flask import Flask
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = Path(os.getenv("PRODUCT_DB_DIR", BASE_DIR / "product_db"))
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

state_lock = threading.Lock()
embed_model: SentenceTransformer | None = None
faiss_index = None
bm25_index: BM25Okapi | None = None
products: list[dict] = []


def tokenize(text: str) -> list[str]:
    """Lowercase + hyphen-preserving tokenization matching the notebook."""
    return re.sub(r"[^a-z0-9\-]", " ", text.lower()).split()


def build_bm25(loaded_products: list[dict]) -> BM25Okapi:
    corpus = [
        tokenize(f"{p['name']} {p['description']} {p['category']}")
        for p in loaded_products
    ]
    return BM25Okapi(corpus)


def load_rag_resources() -> None:
    """Load embedding model, FAISS index, BM25 index, and product metadata once."""
    global embed_model, faiss_index, bm25_index, products

    index_path = DB_DIR / "index.faiss"
    products_path = DB_DIR / "products.json"

    if not index_path.exists() or not products_path.exists():
        raise FileNotFoundError(
            f"Missing FAISS database files in '{DB_DIR}'. "
            "Run sections 1-6 of your notebook first to generate index.faiss and products.json."
        )

    model = SentenceTransformer(EMBED_MODEL_NAME)
    index = faiss.read_index(str(index_path))

    with open(products_path, "r", encoding="utf-8") as f:
        loaded_products = json.load(f)

    if index.ntotal != len(loaded_products):
        raise ValueError(
            f"Mismatch between FAISS vectors ({index.ntotal}) and products.json ({len(loaded_products)})."
        )

    bm25 = build_bm25(loaded_products)

    with state_lock:
        embed_model = model
        faiss_index = index
        bm25_index = bm25
        products = loaded_products


def get_stats() -> dict:
    with state_lock:
        return {
            "vectors_loaded": faiss_index.ntotal if faiss_index is not None else 0,
            "products_loaded": len(products),
            "bm25_ready": bm25_index is not None,
            "embed_model": EMBED_MODEL_NAME,
            "gemini_model": GEMINI_MODEL_NAME,
        }


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in environment or .env.")
    return genai.Client(api_key=api_key)


def bm25_retrieve(query: str, k: int = 10) -> list[dict]:
    with state_lock:
        if bm25_index is None or not products:
            raise RuntimeError("BM25 index is not loaded.")

        scores = bm25_index.get_scores(tokenize(query))
        if len(scores) != len(products):
            raise ValueError(f"Score count ({len(scores)}) != products count ({len(products)})")

        top_k = max(1, min(int(k), len(products)))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        return [
            {
                "id": products[i]["id"],
                "name": products[i]["name"],
                "description": products[i]["description"],
                "category": products[i]["category"],
                "bm25_score": float(scores[i]),
                "rank": rank + 1,
            }
            for rank, i in enumerate(ranked_indices)
        ]


def dense_retrieve(query: str, k: int = 10) -> list[dict]:
    with state_lock:
        if embed_model is None or faiss_index is None or not products:
            raise RuntimeError("FAISS database is not loaded.")

        query_embedding = embed_model.encode(
            f"Represent this sentence for searching relevant passages: {query}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query_embedding = np.asarray([query_embedding], dtype="float32")

        top_k = max(1, min(int(k), faiss_index.ntotal))
        scores, indices = faiss_index.search(query_embedding, top_k)

        results = []
        for rank, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            product = products[int(idx)]
            results.append(
                {
                    "id": product["id"],
                    "name": product["name"],
                    "description": product["description"],
                    "category": product["category"],
                    "similarity_score": float(scores[0][rank]),
                    "rank": rank + 1,
                }
            )
        return results


def rrf_merge(
    ranked_lists: list[list[dict]],
    k: int = 60,
    top_n: int = 5,
    weights: list[float] | None = None,
) -> list[dict]:
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    if len(weights) != len(ranked_lists):
        raise ValueError("Number of weights must match number of ranked lists.")

    scores: dict[int, float] = {}
    documents: dict[int, dict] = {}
    retriever_ranks: dict[int, dict[int, int]] = {}

    for retriever_idx, ranked_list in enumerate(ranked_lists):
        weight = weights[retriever_idx]
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            if doc_id not in scores:
                scores[doc_id] = 0.0
                documents[doc_id] = doc.copy()
                retriever_ranks[doc_id] = {}
            scores[doc_id] += weight / (k + rank)
            retriever_ranks[doc_id][retriever_idx] = rank

    sorted_ids = sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)

    results = []
    for rank, doc_id in enumerate(sorted_ids[:top_n], start=1):
        item = documents[doc_id].copy()
        item["rrf_score"] = scores[doc_id]
        item["rank"] = rank
        item["retriever_ranks"] = retriever_ranks[doc_id]
        results.append(item)

    return results


def hybrid_retrieve(
    query: str,
    k: int = 5,
    bm25_k: int = 10,
    dense_k: int = 10,
    weights: list[float] | None = None,
) -> list[dict]:
    bm25_results = bm25_retrieve(query, k=bm25_k)
    dense_results = dense_retrieve(query, k=dense_k)
    return rrf_merge(
        ranked_lists=[bm25_results, dense_results],
        k=60,
        top_n=k,
        weights=weights,
    )


def generate_answer(query: str, retrieved_products: list[dict]) -> str:
    if not retrieved_products:
        return "I couldn't find relevant products for your query."

    context_blocks = []
    for i, product in enumerate(retrieved_products, start=1):
        ranks = product.get("retriever_ranks", {})
        bm25_rank = ranks.get(0, ranks.get("0", "Not found"))
        dense_rank = ranks.get(1, ranks.get("1", "Not found"))
        context_blocks.append(
            f"Product {i}:\n"
            f"Product ID: {product['id']}\n"
            f"Name: {product.get('name', 'N/A')}\n"
            f"Description: {product.get('description', 'N/A')}\n"
            f"Category: {product.get('category', 'N/A')}\n"
            f"RRF Score: {product.get('rrf_score', 0):.5f}\n"
            f"BM25 Rank: {bm25_rank}\n"
            f"Dense Rank: {dense_rank}\n"
            "-------------------------"
        )
    context = "\n".join(context_blocks)

    prompt = f"""
You are an intelligent e-commerce shopping assistant.

Your task is to answer the user's question using ONLY the
product information provided in the context. Format your response
cleanly in Markdown (use headings, bullet points, bold text, or
tables where helpful).

Instructions:
1. Recommend products that are relevant to the user's query.
2. Compare products when the user asks for comparisons.
3. Explain why a product matches the user's requirements.
4. Do not invent product features, prices, or specifications.
5. If the context does not contain enough information,
   clearly mention that.
6. Do not expose internal retrieval scores or ranking details
   unless the user explicitly asks about them.

Retrieved Product Context:
{context}

User Question:
{query}

Answer:
"""

    client = get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=prompt,
    )
    return response.text or "No response generated."


# Images Handling

IMAGE_CACHE: dict[int, str | None] = {}


def _fetch_pexels_image(search_term: str, api_key: str) -> str | None:
    url = f"https://api.pexels.com/v1/search?query={urllib.parse.quote(search_term)}&per_page=1&orientation=square"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": api_key,
            "User-Agent": "ShopAI-RAG/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        photos = data.get("photos") or []
        if photos:
            return photos[0].get("src", {}).get("medium")
    return None


def _fetch_unsplash_image(search_term: str, access_key: str) -> str | None:
    url = f"https://api.unsplash.com/search/photos?query={urllib.parse.quote(search_term)}&per_page=1"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Client-ID {access_key}",
            "User-Agent": "ShopAI-RAG/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results") or []
        if results:
            return results[0].get("urls", {}).get("small")
    return None


def resolve_product_image(product: dict) -> str | None:
    pid = product["id"]
    if pid in IMAGE_CACHE:
        return IMAGE_CACHE[pid]

    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    unsplash_key = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()
    search_term = f"{product['name']} {product['category']}"

    img_url: str | None = None
    try:
        if pexels_key:
            img_url = _fetch_pexels_image(search_term, pexels_key)
        elif unsplash_key:
            img_url = _fetch_unsplash_image(search_term, unsplash_key)
    except Exception as exc:
        print(f"[image-api] Failed for product {pid} ({product['name']}): {exc}")
        img_url = None

    IMAGE_CACHE[pid] = img_url
    return img_url


def enrich_products_with_images(items: list[dict]) -> list[dict]:
    """Fetch images concurrently for all retrieved products."""
    if not items:
        return items

    with ThreadPoolExecutor(max_workers=min(6, len(items))) as pool:
        urls = list(pool.map(resolve_product_image, items))

    for item, url in zip(items, urls):
        item["image_url"] = url
    return items










def create_app() -> Flask:
    flask_app = Flask(__name__)
    load_rag_resources()

    from routes import bp
    flask_app.register_blueprint(bp)

    return flask_app
