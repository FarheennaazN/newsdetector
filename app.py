import os
import json
import numpy as np
import joblib
from flask import Flask, jsonify, render_template, request
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import extract_linguistic_signals, preprocess_text

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

pipeline_bundle = joblib.load(os.path.join(MODELS_DIR, "fake_news_pipeline.joblib"))
ensemble_model = pipeline_bundle["ensemble"]
explain_vec = pipeline_bundle["explain_vec"]
explain_lr = pipeline_bundle["explain_lr"]
explain_feature_names = np.array(explain_vec.get_feature_names_out())

kb_bundle = joblib.load(os.path.join(MODELS_DIR, "boomlive_kb_index.joblib"))
kb_vectorizer = kb_bundle["vectorizer"]
kb_matrix = kb_bundle["matrix"]
kb_records = kb_bundle["records"]

with open(os.path.join(MODELS_DIR, "metrics.json"), encoding="utf-8") as f:
    METRICS = json.load(f)


def get_token_contributions(clean_text: str, top_k: int = 6) -> dict:
    vec = explain_vec.transform([clean_text])
    indices = vec.nonzero()[1]
    if len(indices) == 0:
        return {"fake_signals": [], "genuine_signals": []}

    coefs = explain_lr.coef_[0]
    contribs = []
    for idx in indices:
        score = float(vec[0, idx] * coefs[idx])
        contribs.append((explain_feature_names[idx], score))

    fake_signals = [
        {"token": tok, "weight": round(sc, 4)}
        for tok, sc in sorted(contribs, key=lambda x: -x[1])
        if sc > 0
    ][:top_k]

    genuine_signals = [
        {"token": tok, "weight": round(abs(sc), 4)}
        for tok, sc in sorted(contribs, key=lambda x: x[1])
        if sc < 0
    ][:top_k]

    return {"fake_signals": fake_signals, "genuine_signals": genuine_signals}


def search_boomlive_kb(raw_text: str, top_k: int = 3) -> list[dict]:
    query_vec = kb_vectorizer.transform([raw_text])
    sims = cosine_similarity(query_vec, kb_matrix).ravel()
    top_idx = np.argsort(sims)[::-1][:top_k]
    matches = []
    for idx in top_idx:
        sim = float(sims[idx])
        if sim < 0.05:
            continue
        rec = kb_records[int(idx)]
        matches.append({
            "headline": rec["headline"],
            "claim_reviewed": rec["claim_reviewed"],
            "description": rec["description"],
            "section": rec["section"],
            "verdict": rec["verdict"],
            "is_fake": bool(rec["is_fake"]),
            "url": rec["url"],
            "date_published": rec["date_published"],
            "similarity": round(sim * 100, 1),
        })
    return matches


def analyze_news(raw_text: str) -> dict:
    clean_text = preprocess_text(raw_text)
    if not clean_text:
        clean_text = raw_text.strip()

    probs = ensemble_model.predict_proba([clean_text])[0]
    prob_genuine = float(probs[0])
    prob_fake = float(probs[1])

    if prob_fake >= 0.60:
        verdict = "Potentially Fake / Misleading"
        verdict_code = "fake"
    elif prob_fake <= 0.40:
        verdict = "Likely Genuine"
        verdict_code = "genuine"
    else:
        verdict = "Uncertain / Needs Verification"
        verdict_code = "uncertain"

    kb_matches = search_boomlive_kb(raw_text, top_k=3)
    token_signals = get_token_contributions(clean_text, top_k=6)
    linguistic = extract_linguistic_signals(raw_text)

    return {
        "verdict": verdict,
        "verdict_code": verdict_code,
        "fake_probability": round(prob_fake * 100, 1),
        "genuine_probability": round(prob_genuine * 100, 1),
        "confidence": round(max(prob_fake, prob_genuine) * 100, 1),
        "cleaned_text": clean_text,
        "token_signals": token_signals,
        "linguistic_cues": linguistic,
        "boomlive_matches": kb_matches,
    }


def get_sample_prompts() -> list[dict]:
    samples = []
    fake_added = 0
    genuine_added = 0
    for rec in kb_records:
        if rec["is_fake"] and rec["claim_reviewed"] and fake_added < 3:
            samples.append({
                "tag": f"BoomLive Fact-Check ({rec['verdict']})",
                "expected": "fake",
                "text": rec["claim_reviewed"],
            })
            fake_added += 1
        elif not rec["is_fake"] and rec["section"] in ("Explainers", "Law", "News") and genuine_added < 3:
            text = f"{rec['headline']}. {rec['description']}".strip()
            samples.append({
                "tag": f"BoomLive {rec['section']}",
                "expected": "genuine",
                "text": text,
            })
            genuine_added += 1
        if fake_added >= 3 and genuine_added >= 3:
            break
    return samples


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": METRICS.get("selected_model"),
        "articles_indexed": len(kb_records),
        "labeled_samples": METRICS.get("labeled_samples"),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if len(text.split()) < 3:
        return jsonify({"error": "Please enter at least 3 words of a news headline, claim, or article."}), 400
    result = analyze_news(text)
    return jsonify(result)


@app.route("/api/stats")
def stats():
    return jsonify({
        "metrics": METRICS,
        "samples": get_sample_prompts(),
    })


@app.route("/api/articles")
def articles():
    q = (request.args.get("q") or "").strip().lower()
    flt = (request.args.get("filter") or "all").lower()
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(50, max(5, int(request.args.get("per_page", 12))))

    filtered = []
    for rec in kb_records:
        if flt == "fake" and not rec["is_fake"]:
            continue
        if flt == "genuine" and (rec["is_fake"] or rec["section"] == "Fact Check"):
            continue
        if q:
            haystack = f"{rec['headline']} {rec['claim_reviewed']} {rec['description']} {rec['section']}".lower()
            if q not in haystack:
                continue
        filtered.append(rec)

    total = len(filtered)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    items = filtered[start:start + per_page]

    return jsonify({
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
        "items": items,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
