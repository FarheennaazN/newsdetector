# AI-Based Fake News Detection System (BoomLive Edition)

An NLP-based web application that classifies online news articles, headlines, and viral claims as **Potentially Fake / Misleading** or **Likely Genuine**, built using data collected directly from [boomlive.in](https://www.boomlive.in/).

## Features
- **BoomLive Dataset (`718` scraped articles)**:
  - `317` verified Fake / Misleading claims extracted from BoomLive `ClaimReview` JSON-LD (`False` / `Misleading` ratings)
  - `363` Genuine news, explainer, law, and digital reporting headlines/articles from BoomLive's non-fact-check sections
- **De-biased NLP Pipeline (`Soft-Voting NLP Ensemble`)**:
  - Combines Word (1–2 n-gram) and Character (3–5 n-gram) TF-IDF features across Logistic Regression, Calibrated LinearSVC, and Complement Naive Bayes
  - Strips BoomLive editorial prefixes (`Video shows`, `Explained:`, `| BOOM`) so the model learns claim substance rather than publisher templates
  - **91.32% 5-Fold Cross-Validation Accuracy** and **0.9673 ROC-AUC**
- **Explainable AI & Knowledge-Base Cross-Referencing**:
  - Shows influential fake-leaning and genuine-leaning n-grams, linguistic cues, and the top matching BoomLive fact-checks / news articles with direct source links
- **Interactive Web Dashboard**:
  - **Article Analyzer** with live confidence meter and BoomLive test chips
  - **Model & Metrics** tab with model comparison table, confusion matrix, and section breakdown
  - **BoomLive Database Explorer** to search, filter, and test any collected BoomLive record

## Project Structure
- `scripts/scrape_boomlive.py` — Scrapes BoomLive fact-check and reporting sections into `data/boomlive_raw.json`
- `scripts/train_model.py` — Builds `data/boomlive_dataset.csv`, evaluates models, and exports `models/`
- `nlp_utils.py` — Shared text normalization and linguistic cue extraction
- `app.py` — Flask REST API and web server

## Running Locally
```bash
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.
