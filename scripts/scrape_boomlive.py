import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.boomlive.in"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

ARTICLE_PREFIXES = ("/fact-check/", "/explainers/", "/law/", "/news/", "/decode/", "/boom-research/")

LISTING_URLS = (
    [f"{BASE_URL}/fact-check/{i}" if i > 1 else f"{BASE_URL}/fact-check" for i in range(1, 19)]
    + [f"{BASE_URL}/fact-check/politics/{i}" if i > 1 else f"{BASE_URL}/fact-check/politics" for i in range(1, 6)]
    + [f"{BASE_URL}/fact-check/social/{i}" if i > 1 else f"{BASE_URL}/fact-check/social" for i in range(1, 6)]
    + [f"{BASE_URL}/explainers/{i}" if i > 1 else f"{BASE_URL}/explainers" for i in range(1, 12)]
    + [f"{BASE_URL}/law/{i}" if i > 1 else f"{BASE_URL}/law" for i in range(1, 10)]
    + [f"{BASE_URL}/news/{i}" if i > 1 else f"{BASE_URL}/news" for i in range(1, 10)]
    + [f"{BASE_URL}/latest-news/{i}" if i > 1 else f"{BASE_URL}/latest-news" for i in range(1, 6)]
    + [f"{BASE_URL}/decode", f"{BASE_URL}/decode/scamcheck", f"{BASE_URL}/decode/elections", f"{BASE_URL}/boom-research"]
)

session = requests.Session()
session.headers.update(HEADERS)


def is_article_href(href: str) -> bool:
    if not href:
        return False
    if href.startswith(BASE_URL):
        href = href[len(BASE_URL):]
    if not href.startswith("/"):
        return False
    href = href.split("?")[0].split("#")[0]
    if not any(href.startswith(p) for p in ARTICLE_PREFIXES):
        return False
    # Article URLs on BoomLive end with -<numeric_id>
    return bool(re.search(r"-\d{4,}$", href))


def fetch_listing_links(url: str) -> list[str]:
    try:
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.text, "html.parser")
        found = []
        for a in soup.find_all("a", href=True):
            href = a["href"].split("?")[0].split("#")[0]
            if is_article_href(href):
                full = href if href.startswith("http") else BASE_URL + href
                found.append(full)
        return found
    except Exception:
        return []


def clean_json_text(raw: str) -> str:
    # Remove raw control characters inside JSON strings if any
    return re.sub(r"[\x00-\x1f\x7f]", " ", raw or "")


def parse_json_ld(soup: BeautifulSoup) -> tuple[dict | None, dict | None]:
    claim_review = None
    news_article = None
    for s in soup.find_all("script", type="application/ld+json"):
        raw = (s.string or "").strip()
        if not raw:
            continue
        for attempt in (raw, clean_json_text(raw)):
            try:
                data = json.loads(attempt)
                break
            except Exception:
                data = None
        if not data:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data])
        for item in items:
            if not isinstance(item, dict):
                continue
            t = item.get("@type")
            if t == "ClaimReview" and claim_review is None:
                claim_review = item
            elif t in ("NewsArticle", "Article") and news_article is None:
                news_article = item
    return claim_review, news_article


def fetch_article(url: str) -> dict | None:
    try:
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            return None
        soup = BeautifulSoup(r.text, "html.parser")
        claim_review, news_article = parse_json_ld(soup)

        headline = ""
        description = ""
        section = ""
        body = ""
        date_published = ""
        keywords = ""
        author = ""
        image = ""

        if news_article:
            headline = (news_article.get("headline") or "").strip()
            description = (news_article.get("description") or "").strip()
            section = str(news_article.get("articleSection") or "").strip()
            body = (news_article.get("articleBody") or "").strip()
            date_published = (news_article.get("datePublished") or "").strip()
            keywords = str(news_article.get("keywords") or "").strip()
            auth = news_article.get("author")
            if isinstance(auth, list) and auth:
                author = auth[0].get("name", "") if isinstance(auth[0], dict) else str(auth[0])
            elif isinstance(auth, dict):
                author = auth.get("name", "")
            img = news_article.get("image")
            if isinstance(img, dict):
                image = img.get("url") or img.get("contentUrl") or ""
            elif isinstance(img, list) and img:
                image = img[0] if isinstance(img[0], str) else img[0].get("url", "")

        if not headline:
            h1 = soup.find("h1")
            if h1:
                headline = h1.get_text(" ", strip=True)
        headline = re.sub(r"\s*\|\s*BOOM\s*$", "", headline, flags=re.IGNORECASE).strip()

        claim_reviewed = ""
        review_rating = ""
        if claim_review:
            claim_reviewed = (claim_review.get("claimReviewed") or "").strip()
            if not claim_reviewed:
                ir = claim_review.get("itemReviewed")
                if isinstance(ir, dict):
                    claim_reviewed = (ir.get("name") or "").strip()
            rr = claim_review.get("reviewRating")
            if isinstance(rr, dict):
                review_rating = str(rr.get("alternateName") or rr.get("ratingValue") or "").strip()
            if not date_published:
                date_published = (claim_review.get("datePublished") or "").strip()
            if not image:
                img = claim_review.get("image")
                if isinstance(img, dict):
                    image = img.get("url") or img.get("contentUrl") or ""

        if not section:
            path = url.replace(BASE_URL, "")
            section = path.strip("/").split("/")[0].replace("-", " ").title()

        if not headline and not claim_reviewed:
            return None

        return {
            "url": url,
            "section": section,
            "headline": headline,
            "description": description,
            "claim_reviewed": claim_reviewed,
            "review_rating": review_rating,
            "has_claim_review": bool(claim_review),
            "article_body": body,
            "date_published": date_published,
            "author": author,
            "keywords": keywords,
            "image": image,
        }
    except Exception:
        return None


def main():
    print(f"Discovering article links from {len(LISTING_URLS)} BoomLive listing pages...")
    all_links = set()
    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = {ex.submit(fetch_listing_links, u): u for u in LISTING_URLS}
        for fut in as_completed(futures):
            links = fut.result()
            all_links.update(links)

    sorted_links = sorted(all_links)
    print(f"Discovered {len(sorted_links)} unique BoomLive article URLs.")

    records = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = {ex.submit(fetch_article, u): u for u in sorted_links}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec:
                records.append(rec)
            if i % 50 == 0 or i == len(sorted_links):
                print(f"  Fetched {i}/{len(sorted_links)} articles ({len(records)} parsed)")

    out_path = os.path.join(DATA_DIR, "boomlive_raw.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    fc_count = sum(1 for r in records if r["has_claim_review"])
    non_fc = len(records) - fc_count
    print(f"Saved {len(records)} articles to {out_path} (ClaimReview: {fc_count}, Non-ClaimReview: {non_fc})")


if __name__ == "__main__":
    main()
