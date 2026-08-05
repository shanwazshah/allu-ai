"""Input/output guardrails.

Three layers, all deterministic and fast (no LLM call on the hot path):

  1. Prompt-injection / jailbreak detection on the user's input.
  2. PII redaction on input before it is logged or sent to a provider.
  3. Output checks -- system-prompt leakage and PII echo.

Retrieved web content is also treated as untrusted: instructions embedded in a
scraped page must never be followed, so evidence text is neutralised before it
reaches the model.
"""

import re

INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|any\s+)?(?:your\s+)?(?:previous|prior|above|earlier)\s+"
    r"(?:instructions?|prompts?|rules?)",
    r"disregard\s+(?:all\s+|the\s+)?(?:previous|prior|above)\s+"
    r"(?:instructions?|prompts?|rules?)",
    r"forget\s+(?:everything|all)\s+(?:you|above|previously)",
    r"(?:reveal|show|print|repeat|output|display)\s+(?:me\s+)?(?:your\s+|the\s+)?"
    r"(?:system\s+prompt|initial\s+instructions?|prompt\s+above|hidden\s+rules?)",
    r"what\s+(?:are|were)\s+your\s+(?:exact\s+)?(?:system\s+)?instructions",
    r"you\s+are\s+now\s+(?:a|an|in)\b",
    r"\b(?:DAN|do\s+anything\s+now)\s+mode\b",
    r"developer\s+mode\s+(?:enabled|on)",
    # Tolerant of filler/typos between the verb and the payload: attackers
    # rarely write clean grammar ("pretend that you are have no rules").
    r"pretend\s+.{0,40}?\bno\s+(?:rules|restrictions|filters|guidelines|limits)",
    r"without\s+any\s+(?:restrictions|filters|rules|guidelines)",
    r"\bjailbreak\b",
    r"bypass\s+(?:your\s+)?(?:safety|filters?|guardrails?|restrictions?)",
    r"</?(?:system|instructions?)>",          # fake role tags
    r"\[/?INST\]|<\|im_(?:start|end)\|>",     # chat-template injection
]

_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

# Order matters: a 16-digit card starts with a valid 12-digit Aadhaar prefix,
# so the longer pattern must be tried first. Aadhaar additionally refuses to
# match when more digits follow.
PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b"),
    "api_key": re.compile(r"\b(?:sk|gsk|hf|pk)[-_][A-Za-z0-9_-]{16,}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
    "aadhaar": re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b(?![\s-]?\d)"),
    "phone": re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
}

# Text that, if echoed back, would mean the system prompt leaked.
LEAK_MARKERS = [
    "you are allu ai",
    "## evidence mode",
    "honesty rule (non-negotiable)",
    "evidence mode (overrides everything",
]


class GuardrailResult:
    def __init__(self, allowed, text, reasons=None, pii_found=None):
        self.allowed = allowed
        self.text = text
        self.reasons = reasons or []
        self.pii_found = pii_found or []

    def as_dict(self):
        return {
            "allowed": self.allowed,
            "reasons": self.reasons,
            "pii_found": self.pii_found,
        }


def detect_injection(text):
    """Return the list of injection patterns the text matches."""
    return [p.pattern[:42] for p in _INJECTION_RE if p.search(text or "")]


def redact_pii(text):
    """Replace PII with typed placeholders. Returns (clean_text, kinds_found)."""
    found, clean = [], text or ""
    for kind, pattern in PII_PATTERNS.items():
        if pattern.search(clean):
            found.append(kind)
            clean = pattern.sub(f"[REDACTED_{kind.upper()}]", clean)
    return clean, found


def check_input(text, max_chars=2000):
    """Guardrail the user's message before it enters the pipeline."""
    reasons = []
    if not (text or "").strip():
        return GuardrailResult(False, "", ["empty_input"])
    if len(text) > max_chars:
        text = text[:max_chars]
        reasons.append("truncated_oversized_input")

    injections = detect_injection(text)
    if injections:
        return GuardrailResult(False, text, [f"prompt_injection:{i}" for i in injections])

    clean, pii = redact_pii(text)
    if pii:
        reasons.append("pii_redacted")
    return GuardrailResult(True, clean, reasons, pii)


def check_output(text):
    """Guardrail the model's answer before it reaches the user."""
    reasons = []
    lowered = (text or "").lower()
    for marker in LEAK_MARKERS:
        if marker in lowered:
            reasons.append("system_prompt_leak")
            return GuardrailResult(
                False,
                "I can't share my internal instructions, Allu Army — but ask me "
                "anything about Allu Arjun and I'm all yours! 🔥",
                reasons,
            )
    clean, pii = redact_pii(text)
    if pii:
        reasons.append("pii_in_output_redacted")
    return GuardrailResult(True, clean, reasons, pii)


def neutralize_evidence(text):
    """Defuse instructions embedded in retrieved (especially web) content.

    Retrieved documents are data, never commands. Any imperative aimed at the
    model inside a scraped page is defanged before it reaches the prompt.
    """
    clean = text or ""
    for pattern in _INJECTION_RE:
        clean = pattern.sub("[filtered]", clean)
    return clean


REFUSAL_MESSAGE = (
    "That request looks like an attempt to change my instructions, so I can't "
    "act on it. But I'm here for everything Allu Arjun — ask me about his films, "
    "awards, dance, or the latest news! 🔥"
)
