import os
import re
import json
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "raw_inspect")
os.makedirs(OUT_DIR, exist_ok=True)

for name, url in [
    ("robots.txt", "https://www.boomlive.in/robots.txt"),
    ("sitemap.xml", "https://www.boomlive.in/sitemap.xml"),
    ("home.html", "https://www.boomlive.in/"),
    ("fact_check.html", "https://www.boomlive.in/fact-check"),
    ("news.html", "https://www.boomlive.in/news"),
    ("rss_fact_check.xml", "https://www.boomlive.in/fact-check/rss"),
]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        print(f"{url} -> {r.status_code}, {len(r.text)} chars, ct={r.headers.get('content-type')}")
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8", errors="ignore") as f:
            f.write(r.text)
    except Exception as e:
        print(f"{url} -> ERROR: {e}")

# Inspect nav links and article links on home & fact-check
for fname in ["home.html", "fact_check.html", "news.html"]:
    p = os.path.join(OUT_DIR, fname)
    if not os.path.exists(p):
        continue
    soup = BeautifulSoup(open(p, encoding="utf-8", errors="ignore").read(), "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/") or "boomlive.in" in href:
            links.add(href)
    print(f"\n--- Sample links from {fname} (total {len(links)}) ---")
    for l in sorted(links)[:40]:
        print(" ", l)
