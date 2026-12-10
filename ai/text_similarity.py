"""
ai/text_similarity.py — Semantic Text, Location, and Date/Time Similarity Engine.

Primary NLP Model: Sentence Transformers ('all-MiniLM-L6-v2') when available.
Fallback NLP Model: Scikit-learn TF-IDF (word + character n-grams) + Token Overlap + SequenceMatcher.

Also computes deterministic Location Similarity and Date/Time Proximity scores (0..100).
"""

import math
import re
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

import numpy as np

_ST_MODEL = None
_ST_CHECKED = False
_ST_AVAILABLE = False


def _get_sentence_transformer():
    """Lazy-load SentenceTransformer('all-MiniLM-L6-v2') with graceful fallback."""
    global _ST_MODEL, _ST_CHECKED, _ST_AVAILABLE
    if _ST_CHECKED:
        return _ST_MODEL

    _ST_CHECKED = True
    try:
        from sentence_transformers import SentenceTransformer

        _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        _ST_AVAILABLE = True
    except Exception:
        _ST_MODEL = None
        _ST_AVAILABLE = False
    return _ST_MODEL


def get_text_engine_status() -> Dict[str, Any]:
    """Return status of the active NLP similarity engine."""
    if _ST_CHECKED:
        if _ST_AVAILABLE:
            return {"name": "SentenceTransformer (MiniLM)", "is_fallback": False}
        return {"name": "TF-IDF + Fuzzy NLP Fallback", "is_fallback": True}

    try:
        import sentence_transformers  # noqa: F401
        return {"name": "SentenceTransformer Ready", "is_fallback": False}
    except ImportError:
        return {"name": "TF-IDF + Fuzzy NLP Fallback", "is_fallback": True}


def _normalize_tokens(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    stopwords = {
        "the", "a", "an", "in", "on", "at", "of", "with", "and", "or",
        "is", "was", "near", "by", "to", "for", "my", "it", "this", "that",
    }
    return {w for w in words if w not in stopwords and len(w) > 1}


def _cosine_from_ngrams(grams1: List[str], grams2: List[str]) -> float:
    """Compute sublinear TF-IDF cosine similarity in pure Python + NumPy."""
    if not grams1 or not grams2:
        return 0.0
    c1 = Counter(grams1)
    c2 = Counter(grams2)
    vocab = list(set(c1.keys()) | set(c2.keys()))
    if not vocab:
        return 0.0

    # Smooth IDF over the two-document pair + sublinear TF
    v1 = np.zeros(len(vocab), dtype=np.float64)
    v2 = np.zeros(len(vocab), dtype=np.float64)
    for i, term in enumerate(vocab):
        df = (1 if term in c1 else 0) + (1 if term in c2 else 0)
        idf = math.log((2.0 + 1.0) / (df + 1.0)) + 1.0
        if c1[term] > 0:
            v1[i] = (1.0 + math.log(c1[term])) * idf
        if c2[term] > 0:
            v2[i] = (1.0 + math.log(c2[term])) * idf

    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def _word_ngrams(text: str) -> List[str]:
    stop = {
        "the", "a", "an", "in", "on", "at", "of", "with", "and", "or",
        "is", "was", "near", "by", "to", "for", "my", "it", "this", "that",
    }
    tokens = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stop and len(w) > 1]
    grams = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]}_{tokens[i + 1]}")
    return grams


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    grams: List[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        padded = f" {word} "
        for n in range(n_min, n_max + 1):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])
    return grams


def _tfidf_similarity(text1: str, text2: str) -> float:
    """Compute TF-IDF cosine similarity combined with token Jaccard & sequence ratio."""
    t1 = (text1 or "").strip()
    t2 = (text2 or "").strip()
    if not t1 or not t2:
        return 0.0

    word_cos = _cosine_from_ngrams(_word_ngrams(t1), _word_ngrams(t2))
    char_cos = _cosine_from_ngrams(_char_ngrams(t1), _char_ngrams(t2))

    # Token Jaccard overlap
    tok1 = _normalize_tokens(t1)
    tok2 = _normalize_tokens(t2)
    jaccard = len(tok1 & tok2) / max(1, len(tok1 | tok2))

    # Combined 0..100 score
    raw = 0.45 * word_cos + 0.35 * char_cos + 0.20 * jaccard
    # Slight boost when strong token overlap exists so legitimate matches score cleanly
    scaled = min(1.0, raw * 1.18) if jaccard > 0.15 else raw
    return round(max(0.0, min(100.0, scaled * 100.0)), 2)


def compute_text_similarity(
    name1: str,
    desc1: str,
    cat1: str,
    name2: str,
    desc2: str,
    cat2: str,
) -> Dict[str, Any]:
    """
    Compare item name, category, and description (0..100).
    Uses Sentence Transformers when available, otherwise TF-IDF + Fuzzy NLP Fallback.
    """
    full1 = f"{name1}. Category: {cat1}. {desc1}".strip()
    full2 = f"{name2}. Category: {cat2}. {desc2}".strip()

    category_bonus = 10.0 if cat1.strip().lower() == cat2.strip().lower() else 0.0
    tfidf_score = _tfidf_similarity(full1, full2)

    st_model = _get_sentence_transformer()
    if st_model is not None:
        try:
            emb = st_model.encode([full1, full2], normalize_embeddings=True)
            cos = float(np.dot(emb[0], emb[1]))
            semantic_score = max(0.0, min(100.0, ((cos - 0.10) / 0.85) * 100.0))
            blended = min(100.0, round(0.75 * semantic_score + 0.25 * tfidf_score + category_bonus * 0.5, 2))
            return {
                "score": blended,
                "engine": "SentenceTransformer (all-MiniLM-L6-v2)",
                "details": (
                    f"Semantic embedding similarity {semantic_score:.1f}% "
                    f"(TF-IDF cross-check {tfidf_score:.1f}%, category match: "
                    f"{'Yes' if category_bonus > 0 else 'No'})."
                ),
            }
        except Exception:
            pass

    fallback_score = min(100.0, round(tfidf_score * 0.90 + category_bonus, 2))
    return {
        "score": fallback_score,
        "engine": "TF-IDF + Character N-Gram Fallback",
        "details": (
            f"TF-IDF & character n-gram similarity {tfidf_score:.1f}% "
            f"(category match: {'Yes (+10%)' if category_bonus > 0 else 'No'})."
        ),
    }


def compute_location_similarity(loc1: str, loc2: str) -> Dict[str, Any]:
    """
    Compute location similarity (0..100) using token overlap and fuzzy string matching.
    """
    l1 = (loc1 or "").strip().lower()
    l2 = (loc2 or "").strip().lower()
    if not l1 or not l2:
        return {"score": 0.0, "details": "Missing location on one or both reports."}

    if l1 == l2:
        return {"score": 100.0, "details": "Exact location match."}

    tok1 = _normalize_tokens(l1)
    tok2 = _normalize_tokens(l2)
    jaccard = len(tok1 & tok2) / max(1, len(tok1 | tok2))
    seq_ratio = SequenceMatcher(None, l1, l2).ratio()

    # Substring containment (e.g., "Library" in "Central Library - 2nd Floor")
    containment = 0.85 if (l1 in l2 or l2 in l1) else 0.0

    score = max(containment, 0.65 * jaccard + 0.35 * seq_ratio)
    pct = round(max(0.0, min(100.0, score * 100.0)), 2)

    shared = ", ".join(sorted(tok1 & tok2)) if (tok1 & tok2) else "none"
    return {
        "score": pct,
        "details": f"Location overlap {pct:.1f}% (shared keywords: {shared}).",
    }


def _parse_datetime(date_str: str, time_str: Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None
    t = (time_str or "").strip() or "12:00"
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            candidate = f"{date_str.strip()} {t}" if fmt == "%Y-%m-%d %H:%M" else date_str.strip()
            return datetime.strptime(candidate, fmt)
        except ValueError:
            continue
    return None


def compute_date_similarity(
    date1: str,
    time1: Optional[str],
    date2: str,
    time2: Optional[str],
) -> Dict[str, Any]:
    """
    Compute date & time proximity score (0..100).
    Closer timestamps score higher; decays smoothly over a 21-day window.
    """
    dt1 = _parse_datetime(date1, time1)
    dt2 = _parse_datetime(date2, time2)
    if dt1 is None or dt2 is None:
        return {"score": 50.0, "details": "Date could not be parsed cleanly; assigned neutral 50%."}

    diff_hours = abs((dt2 - dt1).total_seconds()) / 3600.0
    diff_days = diff_hours / 24.0

    if diff_hours <= 6:
        score = 100.0
    elif diff_days <= 1.0:
        score = 92.0
    elif diff_days <= 21.0:
        # Smooth linear-exponential decay from 92 down to 10 over 21 days
        score = max(10.0, 92.0 - (diff_days - 1.0) * 4.1)
    else:
        score = max(0.0, 10.0 - (diff_days - 21.0) * 0.5)

    score = round(score, 2)
    return {
        "score": score,
        "details": f"Reported {diff_days:.1f} day(s) apart ({diff_hours:.1f} hours).",
    }

