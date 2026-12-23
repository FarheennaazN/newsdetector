import os
import json
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "raw_inspect")
os.makedirs(OUT_DIR, exist_ok=True)

urls = [
    ("news_sitemap.xml", "https://www.boomlive.in/news-sitemap-daily.xml"),
    ("sitemap_daily.xml", "https://www.boomlive.in/sitemap-daily.xml"),
    ("fc_page2.html", "https://www.boomlive.in/fact-check/2"),
    ("fc_article1.html", "https://www.boomlive.in/fact-check/video-of-amit-shah-calling-jinnah-a-great-leader-is-edited-32680"),
    ("fc_article2.html", "https://www.boomlive.in/fact-check/media-outlets-misreport-chinese-truck-as-tata-vehicle-used-in-boycott-india-campaign-in-dhaka-32681"),
    ("explainer_article.html", "https://www.boomlive.in/explainers/delimitation-bill-20-why-pink-slips-in-the-lok-sabha-vote-are-causing-confusion-32611"),
    ("law_article.html", "https://www.boomlive.in/law/delhi-high-court-unnao-rape-case-ex-bjp-mla-kuldeep-singh-senger-life-sentence-30314"),
]

for fname, url in urls:
    r = requests.get(url, headers=HEADERS, timeout=20)
    print(f"{fname}: {r.status_code}, {len(r.text)} chars")
    with open(os.path.join(OUT_DIR, fname), "w", encoding="utf-8", errors="ignore") as f:
        f.write(r.text)

for fname in ["fc_article1.html", "fc_article2.html", "explainer_article.html", "law_article.html"]:
    soup = BeautifulSoup(open(os.path.join(OUT_DIR, fname), encoding="utf-8", errors="ignore").read(), "html.parser")
    print(f"\n=== {fname} ===")
    for s in soup.find_all("script", type="application/ld+json"):
        txt = (s.string or "").strip()
        if "ClaimReview" in txt or "NewsArticle" in txt or "Article" in txt:
            print("LD+JSON:", txt[:800])
    # check meta or fact check box
    for sel in [".claim-review", ".fact-check", ".verdict", "h1", ".story-content", "article"]:
        el = soup.select_one(sel)
        if el:
            print(f"Selector {sel}: {el.get_text(' ', strip=True)[:250]}")
