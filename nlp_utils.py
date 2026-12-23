import re

# Framing prefixes added by fact-check editors or explainer titles (stripped so the model
# learns substance rather than editorial templates).
_CLAIM_PREFIX_RE = re.compile(
    r"^(?:an?\s+|old\s+|viral\s+|purported\s+|alleged\s+)?"
    r"(?:video|videos|photo|photograph|photographs|pictures?|image|images|clip|clips|visuals?|post|posts|screenshot|screenshots)"
    r"\s+(?:purportedly\s+|allegedly\s+|falsely\s+)?shows?\s+(?:that\s+|a\s+|an\s+|the\s+)?",
    re.IGNORECASE,
)
_EXPLAINED_RE = re.compile(r"\bexplained\b\s*[:\-]?\s*", re.IGNORECASE)
_BOOM_SUFFIX_RE = re.compile(r"\s*\|\s*BOOM.*$", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

SENSATIONAL_WORDS = {
    "breaking", "shocking", "exposed", "viral", "bombshell", "secret", "conspiracy",
    "unbelievable", "miracle", "urgent", "share", "forwarded", "must watch", "truth",
    "banned", "alert", "warning", "destroyed", "boycott", "exposed",
}

ATTRIBUTION_WORDS = {
    "according", "study", "report", "court", "supreme", "high court", "ministry",
    "officials", "data", "research", "police", "parliament", "committee", "bill",
    "judgment", "order", "statement", "announced", "confirmed",
}


def preprocess_text(text: str) -> str:
    """Normalize news/claim text while removing BoomLive-specific framing artifacts."""
    if not text:
        return ""
    cleaned = _BOOM_SUFFIX_RE.sub("", text.strip())
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _CLAIM_PREFIX_RE.sub("", cleaned)
    cleaned = _EXPLAINED_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def extract_linguistic_signals(raw_text: str) -> dict:
    """Compute interpretable stylistic and credibility indicators for an input article/claim."""
    text = (raw_text or "").strip()
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    lower_text = text.lower()

    alpha_chars = [c for c in text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    caps_ratio = round(len(upper_chars) / len(alpha_chars), 3) if alpha_chars else 0.0

    exclamations = text.count("!")
    questions = text.count("?")

    sensational_hits = sorted({w for w in SENSATIONAL_WORDS if re.search(rf"\b{re.escape(w)}\b", lower_text)})
    attribution_hits = sorted({w for w in ATTRIBUTION_WORDS if re.search(rf"\b{re.escape(w)}\b", lower_text)})

    return {
        "word_count": word_count,
        "char_count": len(text),
        "caps_ratio": caps_ratio,
        "exclamation_count": exclamations,
        "question_count": questions,
        "sensational_cues": sensational_hits,
        "attribution_cues": attribution_hits,
    }
