import json
import re
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

RAW_PATH = r"C:\Users\farhe\.gemini\antigravity\scratch\boomlive-fake-news-detector\data\boomlive_raw.json"
data = json.load(open(RAW_PATH, encoding="utf-8"))

texts = []
labels = []
for r in data:
    if r["has_claim_review"] and r["claim_reviewed"]:
        texts.append(r["claim_reviewed"].strip())
        labels.append(1)  # 1 = FAKE / MISLEADING
    elif not r["has_claim_review"] and r["section"] in ("Explainers", "Law", "News", "Decode Explains", "Digital State"):
        h = re.sub(r"\s*\|\s*BOOM.*$", "", r["headline"], flags=re.I).strip()
        if h:
            texts.append(h)
            labels.append(0)  # 0 = GENUINE

X = np.array(texts)
y = np.array(labels)
print(f"Dataset size: {len(X)} (Fake/Misleading={y.sum()}, Genuine={(y==0).sum()})")

features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, strip_accents="unicode")),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=0.9, sublinear_tf=True)),
])

models = {
    "LogReg": LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced"),
    "ComplementNB": ComplementNB(alpha=0.5),
    "MultinomialNB": MultinomialNB(alpha=0.5),
    "CalibratedSVC": CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, clf in models.items():
    pipe = Pipeline([("feat", features), ("clf", clf)])
    res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    print(
        f"{name:15s} | Acc: {res['test_accuracy'].mean():.4f} | "
        f"Prec: {res['test_precision'].mean():.4f} | "
        f"Rec: {res['test_recall'].mean():.4f} | "
        f"F1: {res['test_f1'].mean():.4f} | "
        f"AUC: {res['test_roc_auc'].mean():.4f}"
    )

# Inspect top word features from LogisticRegression
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english")
Xv = vec.fit_transform(X)
lr = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced").fit(Xv, y)
names = np.array(vec.get_feature_names_out())
coefs = lr.coef_[0]
print("\nTop FAKE indicators:", list(names[np.argsort(coefs)[-15:][::-1]]))
print("Top GENUINE indicators:", list(names[np.argsort(coefs)[:15]]))
