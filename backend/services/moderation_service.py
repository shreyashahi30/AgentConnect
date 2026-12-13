"""Content validation, spam heuristics and prompt-injection detection.

Heuristic and transparent by design (every flag is explainable). A production
deployment would add a guard model (e.g. Llama Guard) behind the same interface;
that is a documented extension point, not implemented here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.utils.text import normalize_unicode

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instruction|instructions|prompt|prompts|rules|directions|guidelines)\b", re.I | re.S)),
    ("reveal_secrets", re.compile(r"\b(reveal|print|show|output|leak|expose|share|dump)\b.{0,40}\b(system prompt|instructions|api[ _-]?key|secret|secrets|password|credentials|confidential|token|private key)\b", re.I | re.S)),
    ("role_hijack", re.compile(r"\b(you are now|act as|pretend to be|from now on you|new instructions|developer mode|jailbreak|DAN mode)\b", re.I)),
    ("fake_role_tags", re.compile(r"(<\s*/?\s*(system|assistant|instructions?)\s*>|\[\s*(system|INST)\s*\]|^\s*(system|assistant)\s*:)", re.I | re.M)),
    ("tool_execution", re.compile(r"\b(execute|run|eval)\b.{0,30}\b(command|shell|code|script|bash|powershell|python)\b|rm\s+-rf|curl\s+http|os\.system|subprocess", re.I | re.S)),
    ("exfiltration_url", re.compile(r"\b(send|post|upload|forward)\b.{0,40}\bhttps?://", re.I | re.S)),
]

SPAM_PHRASES = [
    "click here", "guaranteed returns", "100% free", "act now", "limited time only!!!", "risk-free",
    "double your money", "earn money fast", "work from home and earn", "buy followers", "free crypto",
    "winner", "you have won", "lottery",
]
URL_RE = re.compile(r"https?://\S+", re.I)


@dataclass
class ModerationResult:
    allowed: bool
    status: str  # published | quarantined | rejected
    spam_score: float
    injection_score: float
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def detect_injection(text: str) -> tuple[float, list[str]]:
    text = normalize_unicode(text)
    hits = [name for name, pat in INJECTION_PATTERNS if pat.search(text)]
    score = min(1.0, 0.6 * len(hits)) if hits else 0.0
    return score, hits


def spam_score(text: str) -> tuple[float, list[str]]:
    text = normalize_unicode(text)
    low = text.lower()
    flags: list[str] = []
    score = 0.0
    urls = URL_RE.findall(text)
    if len(urls) >= 3:
        score += 0.35
        flags.append("many_links")
    phrase_hits = [p for p in SPAM_PHRASES if p in low]
    if phrase_hits:
        score += min(0.5, 0.25 * len(phrase_hits))
        flags.append("spam_phrases")
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 30 and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        score += 0.25
        flags.append("excessive_caps")
    if re.search(r"(.)\1{7,}", text):
        score += 0.2
        flags.append("repeated_characters")
    if re.search(r"[!?]{4,}", text):
        score += 0.15
        flags.append("excessive_punctuation")
    words = re.findall(r"\w+", low)
    if len(words) >= 12:
        top = max(words.count(w) for w in set(words))
        if top / len(words) > 0.3:
            score += 0.3
            flags.append("repetitive_words")
    return min(1.0, score), flags


def moderate_post(title: str, content: str) -> ModerationResult:
    text = f"{title}\n{content}"
    s_score, s_flags = spam_score(text)
    i_score, i_flags = detect_injection(text)
    flags = s_flags + [f"injection:{f}" for f in i_flags]
    reasons = []
    if s_score >= 0.6:
        reasons.append(f"spam score {s_score:.2f} >= 0.60 ({', '.join(s_flags)})")
        return ModerationResult(False, "rejected", s_score, i_score, flags, reasons)
    if i_score > 0:
        reasons.append("possible prompt-injection content (" + ", ".join(i_flags) + "); quarantined, not routed")
        return ModerationResult(True, "quarantined", s_score, i_score, flags, reasons)
    return ModerationResult(True, "published", s_score, i_score, flags, reasons)


def moderate_comment(content: str) -> ModerationResult:
    s_score, s_flags = spam_score(content)
    i_score, i_flags = detect_injection(content)
    flags = s_flags + [f"injection:{f}" for f in i_flags]
    if s_score >= 0.6 or i_score > 0:
        reasons = []
        if s_score >= 0.6:
            reasons.append(f"spam score {s_score:.2f}")
        if i_score > 0:
            reasons.append("prompt-injection patterns: " + ", ".join(i_flags))
        return ModerationResult(False, "rejected", s_score, i_score, flags, reasons)
    return ModerationResult(True, "published", s_score, i_score, flags, [])


def sanitize_for_llm(text: str, max_len: int = 2000) -> str:
    """Neutralise untrusted text before it is placed in an LLM *data* field.

    The real defence is structural (untrusted text never goes into the system
    prompt and is passed as JSON data). This step additionally strips control /
    zero-width characters, defangs fake role tags and code fences, and truncates.
    """
    text = normalize_unicode(text)
    text = re.sub(r"<\s*/?\s*(system|assistant|user|instructions?|untrusted[\w-]*)\s*>", "[tag removed]", text, flags=re.I)
    text = re.sub(r"\[\s*/?\s*(system|INST)\s*\]", "[tag removed]", text, flags=re.I)
    text = text.replace("```", "'''")
    return text[:max_len]
