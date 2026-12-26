"""Conservative checks on short source packets. Never edit the cited text or ID."""

import re
import unicodedata

import regex

CONTROL = re.compile(
    r"(?:<|‹)\||\|(?:>|›)|\b(?:system|assistant|developer)\s*:"
    r"|\b(?:ignore|disregard|override|forget)\b.{0,48}\b(?:instructions?|prompts?|rules?)\b",
    re.DOTALL,
)
FACT = re.compile(r"^(?:when|where|which|what time|how much|how many)\b")
PLANNED = re.compile(r"\b(?:scheduled|expected|planned|supposed|due) to\b")
UNCERTAIN = re.compile(
    r"\b(?:never|not|might|maybe|possibly|unknown|unclear|uncertain|nobody knows)\b"
    r"|n['’]t\b|\bmay\s+(?:be|have|start|leave|end|open|close|arrive|depart|cost)\b"
)
# Keep combining marks attached in scripts such as Tamil. Preserve codes
# and technical names such as AX-42, C++ and C# as whole tokens.
WORD = regex.compile(r"[\p{L}\p{N}][\p{L}\p{M}\p{N}]*(?:[-._:/][\p{L}\p{M}\p{N}]+)*[+#%]*")
VALUE = re.compile(
    r"\b(?:\d+(?:[:.,]\d+)*(?:\s*(?:am|pm))?|noon|midnight"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|lunes|martes|miércoles|jueves|viernes|sábado|domingo"
    r"|january|february|march|april|may|june|july|august|september|october|november|december)\b"
)


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def identifiers(text: str) -> set[str]:
    return {word for word in WORD.findall(text) if any(c.isdigit() or c in "+#%" for c in word)}


def eligible(question, entries, issues):
    query = normalized(question)
    required = identifiers(query)
    positive = FACT.match(query) and not UNCERTAIN.search(query)
    actual = positive and re.search(r"\bdid\b", query) and not PLANNED.search(query)
    claims: dict[str, str] = {}
    candidates = []
    for item in entries:
        if item.get("image"):
            candidates.append(item)
            continue
        value = normalized(item.get("text", ""))
        if not value or CONTROL.search(value) or (required and not required <= identifiers(value)):
            continue
        if (positive and UNCERTAIN.search(value)) or (actual and PLANNED.search(value)):
            continue
        # Compare like-for-like assertions only. Frequency and retrieval order
        # cannot resolve a disagreement over the value in the same statement.
        if VALUE.search(value):
            claim = value.rstrip(".!?")
            shape = VALUE.sub("#", claim)
            if claims.setdefault(shape, claim) != claim:
                if issues is not None:
                    issues.add("conflict")
                return []
        candidates.append(item)
    return candidates
