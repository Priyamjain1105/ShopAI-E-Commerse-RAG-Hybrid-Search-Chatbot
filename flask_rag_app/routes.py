from flask import Blueprint, jsonify, render_template, request

from app import generate_answer, get_stats, hybrid_retrieve, load_rag_resources,  enrich_products_with_images

bp = Blueprint("main", __name__)


@bp.route("/", methods=["GET"])
def home():
    stats = get_stats()
    return render_template("index.html", total_products=stats["products_loaded"])


@bp.route("/api/health", methods=["GET"])
def health():
    stats = get_stats()
    return jsonify({"status": "ok", **stats})


@bp.route("/api/reload", methods=["POST"])
def reload_db():
    try:
        load_rag_resources()
        stats = get_stats()
        return jsonify({"status": "reloaded", "products_loaded": stats["products_loaded"]})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@bp.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    k = payload.get("k", 5)
    bm25_k = payload.get("bm25_k", 10)
    dense_k = payload.get("dense_k", 10)
    weights = payload.get("weights")

    if not query:
        return jsonify({"error": "Please provide a non-empty 'query'."}), 400

    try:
        k = int(k)
        bm25_k = int(bm25_k)
        dense_k = int(dense_k)
    except (TypeError, ValueError):
        return jsonify({"error": "'k', 'bm25_k', and 'dense_k' must be integers."}), 400

    if weights is not None:
        if not isinstance(weights, list) or len(weights) != 2:
            return jsonify({"error": "'weights' must be a list of two numbers, e.g. [1.0, 1.0]."}), 400
        try:
            weights = [float(weights[0]), float(weights[1])]
        except (TypeError, ValueError):
            return jsonify({"error": "'weights' values must be numeric."}), 400

    try:
        retrieved = hybrid_retrieve(
            query=query,
            k=k,
            bm25_k=bm25_k,
            dense_k=dense_k,
            weights=weights,
        )
        
        retrieved = enrich_products_with_images(retrieved)

        answer = generate_answer(query, retrieved)
        return jsonify(
            {
                "query": query,
                "k": k,
                "bm25_k": bm25_k,
                "dense_k": dense_k,
                "weights": weights or [1.0, 1.0],
                "answer": answer,
                "retrieved_products": retrieved,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
