import os
import sys
import json
import csv
from datetime import datetime, timezone
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from nlp_utils import preprocess_text

RAW_PATH = os.path.join(PROJECT_DIR, "data", "boomlive_raw.json")
DATASET_CSV_PATH = os.path.join(PROJECT_DIR, "data", "boomlive_dataset.csv")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

GENUINE_SECTIONS = {"Explainers", "Law", "News", "Decode Explains", "Digital State"}


def build_dataset(raw_records: list[dict]) -> tuple[list[dict], list[dict]]:
    labeled_rows = []
    kb_rows = []

    for idx, r in enumerate(raw_records):
        url = r.get("url", "")
        section = r.get("section", "")
        headline = r.get("headline", "")
        description = r.get("description", "")
        claim = r.get("claim_reviewed", "")
        rating = r.get("review_rating", "")
        has_cr = bool(r.get("has_claim_review"))

        kb_verdict = rating if has_cr and rating else ("Fact Check" if section == "Fact Check" else "Genuine Reporting")
        kb_text = " ".join(part for part in [claim, headline, description, r.get("keywords", "")] if part)
        kb_rows.append({
            "id": idx,
            "url": url,
            "section": section,
            "headline": headline,
            "claim_reviewed": claim,
            "description": description,
            "verdict": kb_verdict,
            "is_fake": int(has_cr and rating.lower() in {"false", "misleading", "fake", "altered", "morphed", "satire"}),
            "date_published": r.get("date_published", ""),
            "author": r.get("author", ""),
            "kb_text": kb_text,
        })

        if has_cr and claim and rating.lower() in {"false", "misleading", "fake", "altered", "morphed", "satire"}:
            cleaned = preprocess_text(claim)
            if len(cleaned.split()) >= 4:
                labeled_rows.append({
                    "id": idx,
                    "raw_text": claim.strip(),
                    "clean_text": cleaned,
                    "label": 1,
                    "label_name": "Fake / Misleading",
                    "boomlive_rating": rating,
                    "section": section,
                    "url": url,
                    "date_published": r.get("date_published", ""),
                })
        elif not has_cr and section in GENUINE_SECTIONS:
            cleaned = preprocess_text(headline)
            if len(cleaned.split()) >= 4:
                labeled_rows.append({
                    "id": idx,
                    "raw_text": headline.strip(),
                    "clean_text": cleaned,
                    "label": 0,
                    "label_name": "Genuine",
                    "boomlive_rating": "Genuine Reporting",
                    "section": section,
                    "url": url,
                    "date_published": r.get("date_published", ""),
                })

    return labeled_rows, kb_rows


def make_feature_union() -> FeatureUnion:
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.90,
            sublinear_tf=True,
            strip_accents="unicode",
            stop_words="english",
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.90,
            sublinear_tf=True,
        )),
    ])


def main():
    with open(RAW_PATH, encoding="utf-8") as f:
        raw_records = json.load(f)

    labeled_rows, kb_rows = build_dataset(raw_records)

    with open(DATASET_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "raw_text", "clean_text", "label", "label_name", "boomlive_rating", "section", "url", "date_published"],
        )
        writer.writeheader()
        writer.writerows(labeled_rows)

    X = np.array([row["clean_text"] for row in labeled_rows])
    y = np.array([row["label"] for row in labeled_rows])

    print(f"Prepared {len(X)} labeled samples (Fake/Misleading={int(y.sum())}, Genuine={int((y == 0).sum())})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Logistic Regression": Pipeline([
            ("features", make_feature_union()),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Calibrated LinearSVC": Pipeline([
            ("features", make_feature_union()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3)),
        ]),
        "Complement Naive Bayes": Pipeline([
            ("features", make_feature_union()),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
    }

    ensemble = VotingClassifier(
        estimators=[
            ("lr", Pipeline([("features", make_feature_union()), ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42))])),
            ("svc", Pipeline([("features", make_feature_union()), ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3))])),
            ("cnb", Pipeline([("features", make_feature_union()), ("clf", ComplementNB(alpha=0.5))])),
        ],
        voting="soft",
        weights=[2, 2, 1],
    )
    candidates["Soft-Voting NLP Ensemble"] = ensemble

    model_metrics = {}
    for name, model in candidates.items():
        res = cross_validate(
            model, X, y, cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        )
        model_metrics[name] = {
            "accuracy": round(float(res["test_accuracy"].mean()), 4),
            "precision": round(float(res["test_precision"].mean()), 4),
            "recall": round(float(res["test_recall"].mean()), 4),
            "f1": round(float(res["test_f1"].mean()), 4),
            "roc_auc": round(float(res["test_roc_auc"].mean()), 4),
        }
        print(f"  {name:26s} -> Acc={model_metrics[name]['accuracy']:.4f}, F1={model_metrics[name]['f1']:.4f}, AUC={model_metrics[name]['roc_auc']:.4f}")

    # Confusion matrix from out-of-fold predictions of the Ensemble
    oof_preds = cross_val_predict(ensemble, X, y, cv=cv)
    cm = confusion_matrix(y, oof_preds).tolist()

    # Fit final production Ensemble + separate explainable Word Logistic Regression for token attribution
    ensemble.fit(X, y)
    explain_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words="english",
    )
    X_word = explain_vec.fit_transform(X)
    explain_lr = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42).fit(X_word, y)

    joblib.dump(
        {"ensemble": ensemble, "explain_vec": explain_vec, "explain_lr": explain_lr},
        os.path.join(MODELS_DIR, "fake_news_pipeline.joblib"),
    )

    # Fit BoomLive Knowledge-Base TF-IDF Retriever across all 718 scraped articles
    kb_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.90,
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words="english",
    )
    kb_matrix = kb_vec.fit_transform([r["kb_text"] for r in kb_rows])
    kb_meta = [{k: v for k, v in r.items() if k != "kb_text"} for r in kb_rows]
    joblib.dump(
        {"vectorizer": kb_vec, "matrix": kb_matrix, "records": kb_meta},
        os.path.join(MODELS_DIR, "boomlive_kb_index.joblib"),
    )

    section_counts = {}
    for r in raw_records:
        sec = r.get("section") or "Other"
        section_counts[sec] = section_counts.get(sec, 0) + 1

    metrics_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "source_site": "https://www.boomlive.in/",
        "total_scraped_articles": len(raw_records),
        "labeled_samples": int(len(X)),
        "fake_samples": int(y.sum()),
        "genuine_samples": int((y == 0).sum()),
        "cv_folds": 5,
        "selected_model": "Soft-Voting NLP Ensemble",
        "confusion_matrix": cm,
        "models": model_metrics,
        "section_counts": dict(sorted(section_counts.items(), key=lambda kv: -kv[1])),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Saved model artifacts and metrics.json successfully.")


if __name__ == "__main__":
    main()
