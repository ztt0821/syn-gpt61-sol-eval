"""Deterministic Syn Acc for the two closed subtypes in the Real v2 protocol.

The Real appendix specifies exact extracted values. A missing or ambiguous
value is worth zero and is recorded separately from an extracted wrong answer.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal


_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES = {word: value for value, word in enumerate(_SMALL)}
_VALUES.update({word: value * 10 for value, word in enumerate(_TENS, start=2)})

_UNITS_WORD = "(?:" + "|".join(_SMALL[1:10]) + ")"
_SEPARATOR = r"(?:\s+|-)"
_UNDER_HUNDRED = (
    "(?:" + "|".join(_TENS) + ")(?:" + _SEPARATOR + _UNITS_WORD + ")?"
    + "|(?:" + "|".join(_SMALL) + ")"
)
_UNDER_THOUSAND = (
    r"(?:(?:" + _UNITS_WORD + r"|a)\s+hundred(?:\s+(?:and\s+)?(?:"
    + _UNDER_HUNDRED + r"))?|(?:" + _UNDER_HUNDRED + "))"
)
_WORD_NUMBER = (
    r"(?<!\w)" + _UNDER_THOUSAND + r"(?:\s+thousand(?:\s+(?:and\s+)?"
    + _UNDER_THOUSAND + r")?)?(?:\s+point(?:\s+(?:" + "|".join(_SMALL[:10])
    + r"))+)?(?!\w)"
)
_DIGITS = (
    r"(?<![\w.])[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?(?:st|nd|rd|th)?"
)
_NUMBERS = re.compile(r"(?P<digits>" + _DIGITS + ")|(?P<words>" + _WORD_NUMBER + ")")
_UNCERTAIN = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|likely|unclear|uncertain|unsure|approximately|roughly|"
    r"(?:might|may|could)\s+be|(?:not\s+enough|insufficient)\s+(?:information|evidence)|"
    r"(?:refuse|decline)\s+to\s+answer|"
    r"not\s+(?:sure|clear|certain|possible\s+to\s+(?:tell|determine))|"
    r"(?:cannot|can't|unable\s+to)\s+(?:tell|say|confirm|determine|identify)|"
    r"(?:don't|do\s+not)\s+know)\b"
)
_FINAL_ANSWER = re.compile(
    r"(?:^|[.!?;\n]\s*|,\s*but\s+)(?:(?:the|my)\s+)?"
    r"(?:final\s+answer(?:\s+is)?|answer\s+is|answer\s*:)\s*[:=]?\s*"
)
_BINARY = r"(yes|no)"
_ALTERNATIVES = re.compile(r"\b(?:yes\s*(?:/|or|and)\s*no|no\s*(?:/|or|and)\s*yes)\b")
_WITHDRAWAL = re.compile(r"\b(?:but|though|however)\s*,?\s*(?:i(?:'m| am)?\s+)?(?:not sure|unsure|cannot tell|can't tell|don't know)\b")


def _binary_value(text):
    if _ALTERNATIVES.search(text):
        return None
    leading = re.match(_BINARY + r"\b", text)
    trailing = re.search(r"\b" + _BINARY + r"$", text)
    labels = {match.group(1) for match in (leading, trailing) if match}
    # A hedged detail elsewhere in an explanation need not qualify the label itself.
    if leading:
        assertion = text[leading.end():].lstrip(" ,:-")
        assertion = re.split(r"[,;.!?\n]", assertion, maxsplit=1)[0]
    else:
        assertion = re.split(r"[;.!?\n]", text)[-1]
    if _UNCERTAIN.search(assertion):
        return None
    if labels:
        # An opposing explicit label beginning another sentence makes the answer ambiguous.
        labels.update(re.findall(r"[.!?]\s*" + _BINARY + r"(?=\s*[,.:;!]|$)", text))
    return labels.pop() if len(labels) == 1 else None


def _word_value(phrase):
    whole, _, fractional = phrase.partition(" point ")
    value = 0
    group = 0
    for word in re.split(_SEPARATOR, whole):
        if word == "hundred":
            group *= 100
        elif word == "thousand":
            value += group * 1000
            group = 0
        elif word != "and":
            group += 1 if word == "a" else _VALUES[word]
    digits = "".join(str(_VALUES[word]) for word in fractional.split())
    return Decimal(f"{value + group}.{digits}")


def _numeric_value(text):
    if _WITHDRAWAL.search(text):
        return None
    candidates = set()
    for match in _NUMBERS.finditer(text):
        prefix = text[:match.start()]
        if _UNCERTAIN.search(prefix):
            return None
        if re.search(r"\b(?:about|around|nearly|not)\s*$", prefix):
            return None
        if match.group("digits"):
            digits = re.sub(r"(?:st|nd|rd|th)$", "", match.group())
            value = Decimal(digits.replace(",", ""))
        else:
            value = _word_value(" ".join(match.group().split()))
        if re.search(r"\b(?:negative|minus)\s*$", prefix):
            value = -value
        candidates.add(value)
    return candidates.pop() if len(candidates) == 1 else None


def score_closed(annotation, prediction):
    """Return (0 or 1, 'correct' / 'incorrect' / 'unparsed') for one closed QA."""
    subtype = annotation["closed_subtype"]
    canonical = annotation["canonical_answer"]
    if subtype == "yes_no":
        expected = str(canonical).lower().strip()
        if expected not in {"yes", "no"}:
            raise ValueError(f"Invalid yes/no canonical answer: {canonical!r}")
        parse = _binary_value
    elif subtype == "numeric":
        expected = Decimal(str(canonical))
        parse = _numeric_value
    else:
        raise ValueError(f"Unsupported Syn closed-question subtype: {subtype!r}")

    text = unicodedata.normalize("NFKC", "" if prediction is None else str(prediction)).lower()
    text = text.replace("’", "'").replace("−", "-")
    text = re.sub(r"[*_`]", "", text)
    text = _FINAL_ANSWER.split(text)[-1].strip()
    # Keep decimal points and signs for numeric answers; strip binary label punctuation.
    if subtype == "yes_no":
        text = text.strip(" \t\r\n.!?,:;()[]{}\"'“”>-")
    value = parse(text)
    if value is None:
        return 0, "unparsed"
    if value == expected:
        return 1, "correct"
    return 0, "incorrect"
