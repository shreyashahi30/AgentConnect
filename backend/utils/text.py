"""Text normalisation helpers shared by embedding, lexical scoring and moderation."""
from __future__ import annotations

import hashlib
import re
import unicodedata

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠-⁤﻿]")

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with from into onto over under
    is are was were be been being am do does did done have has had having this that these those
    it its it's we our ours you your yours they them their i me my he she his her as so than too
    very can will would should could may might must not no nor only own same such just also any
    all each both few more most other some about above after again against before below between
    during through until up down out off while what which who whom why how where when here there
    per via etc us interested interest interests looking""".split()
)
# NOTE: "off" is a stopword for lexical matching but the concept lexicon still
# maps phrases like "5% off" to the promotion concept (it runs on raw text).


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return _CONTROL_RE.sub("", text)


def normalize_company_key(name: str) -> str:
    """'HDFC Bank Ltd.' -> 'hdfc bank' (used for duplicate-registration checks)."""
    text = normalize_unicode(name).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\b(ltd|limited|pvt|private|inc|llp|corp|corporation|co)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def light_stem(word: str) -> str:
    """Very small suffix stripper (no external dependency)."""
    for suffix, min_len in (("ies", 5), ("ing", 6), ("ers", 5), ("ed", 5), ("es", 5), ("s", 4)):
        if word.endswith(suffix) and len(word) >= min_len:
            if suffix == "ies":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text: str, *, stem: bool = True, drop_stopwords: bool = True) -> list[str]:
    words = _WORD_RE.findall(normalize_unicode(text).lower())
    out = []
    for w in words:
        if drop_stopwords and w in STOPWORDS:
            continue
        if len(w) < 2:
            continue
        out.append(light_stem(w) if stem else w)
    return out


def content_hash(*parts: str) -> str:
    joined = " ".join(re.sub(r"\s+", " ", normalize_unicode(p).lower()).strip() for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))
