"""Parsing of model responses.

* :func:`parse_choice` extracts the option letter selected in a final diagnosis (FDx) selection
  response (Section 3.2). A response without exactly one identifiable letter yields ``None`` and is
  scored as incorrect.
* :func:`strip_ddx_prefix` and :func:`strip_open_fdx_prefix` remove the answer prefixes requested
  by the DDx and open-ended FDx prompts ("Differential diagnoses:", "Most likely diagnosis:" and
  their Chinese counterparts) before a response is scored by the judge (Appendix B.1, B.4).
"""

from __future__ import annotations

import re
import unicodedata

from .constants import OPTION_LETTERS

_ABCD = "".join(OPTION_LETTERS)

# An option letter, optionally bracketed, that is not part of a longer token ("A" in "API",
# "B" in "BREAST" or "B-cell").
_LETTER = rf"[(\[]?([{_ABCD}])[)\]]?(?![A-Za-z0-9-])"

# The whole response is a single letter: "B", "(B)", "B.", "[b]", "Ｂ。".
_BARE = re.compile(rf"[\s(\[\"'“‘]*([{_ABCD}])[\s)\]\"'”’.。:]*", re.IGNORECASE)

# Explicit final answers: "Final answer: B", "最终答案：B", "\boxed{B}".
_FINAL = re.compile(
    rf"(?:(?i:final\s+answer)(?:\s+is)?|最终答案(?:是|为)?)\s*:?\s*(?i:option\s*)?{_LETTER}"
    rf"|\\boxed\{{\s*([{_ABCD}])\s*\}}"
)

# Answer statements: "Answer: B", "The answer is (B)", "I choose B", "答案：B", "答案是B", "选B",
# "正确选项为B".
_CUE = re.compile(
    r"(?:(?i:\banswer\b(?:\s+(?:is|would\s+be|should\s+be|will\s+be))?|\b(?:choose|select|pick)\b)"
    r"|答案(?:是|为|应为|应是)?|选项(?:是|为)?|选择|选)"
    rf"\s*:?\s*(?i:(?:option|choice)\s*)?{_LETTER}"
)

# A response that opens with a delimited letter: "B. Breast histoplasmosis", "(B) ...", "B: ...",
# "B、...", "B选项". A letter followed by a plain space ("A 53-year-old woman ...") does not count.
_LEADING = re.compile(rf"[(\[]?([{_ABCD}])(?:[)\].:、。]|\s*$|\s*\n|\s+[-–—]|选项|项)")

# A bracketed letter anywhere in the response: "The most likely diagnosis is (B) ...".
_MARKED = re.compile(rf"\(([{_ABCD}])\)")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def strip_reasoning(response: str) -> str:
    """Remove reasoning traces (``<think> ... </think>``) and return the remaining answer.

    An unterminated trace (a response truncated while reasoning) leaves no answer.
    """
    text = _THINK_BLOCK.sub("", response)
    text = _THINK_CLOSE.split(text)[-1]
    return _THINK_OPEN.sub("", text).strip()


def _normalize(response: str) -> str:
    """Strip reasoning, fold full-width characters (NFKC) and drop Markdown emphasis."""
    text = unicodedata.normalize("NFKC", strip_reasoning(response))
    return text.replace("*", "").replace("`", "").strip()


def parse_choice(response: str | None) -> str | None:
    """Return the option letter ("A"-"D") selected in an FDx response, or ``None``.

    Rules, in order of precedence:

    1. the response is a single letter, possibly bracketed or followed by punctuation;
    2. an explicit final answer ("Final answer: B", "\\boxed{B}"); the last one counts;
    3. answer statements ("The answer is B", "答案：B", "选B"); they must all agree;
    4. the response opens with a delimited letter ("B. Breast histoplasmosis") and mentions no
       other bracketed letter;
    5. a single distinct bracketed letter ("... is (B) Breast histoplasmosis").
    """
    if not response:
        return None
    text = _normalize(response)
    if not text:
        return None

    bare = _BARE.fullmatch(text)
    if bare:
        return bare.group(1).upper()

    finals = [a or b for a, b in _FINAL.findall(text)]
    if finals:
        return finals[-1]

    cues = set(_CUE.findall(text))
    if cues:
        return cues.pop() if len(cues) == 1 else None

    marked = set(_MARKED.findall(text))
    leading = _LEADING.match(text)
    if leading:
        return leading.group(1) if marked <= {leading.group(1)} else None
    return marked.pop() if len(marked) == 1 else None


_DDX_PREFIX = re.compile(r"(?i:differential\s+diagnos[ei]s)\**\s*[:：]|鉴别诊断\**\s*[:：]")
_OPEN_FDX_PREFIX = re.compile(
    r"(?i:most\s+likely\s+(?:final\s+)?diagnosis)\**\s*[:：]|最可能的?(?:最终)?诊断\**\s*[:：]"
)


def _strip_prefix(response: str, prefix: re.Pattern[str]) -> str:
    """Return the text after the last answer prefix (the whole response if there is none),
    without reasoning traces and Markdown bold markers."""
    text = strip_reasoning(response)
    matches = list(prefix.finditer(text))
    if matches:
        text = text[matches[-1].end():]
    return text.replace("**", "").strip()


def strip_ddx_prefix(response: str) -> str:
    """Return the differential list of a DDx response ("Differential diagnoses: X, Y" -> "X, Y")."""
    return _strip_prefix(response, _DDX_PREFIX)


def strip_open_fdx_prefix(response: str) -> str:
    """Return the diagnosis of an open-ended FDx response ("Most likely diagnosis: X" -> "X")."""
    return _strip_prefix(response, _OPEN_FDX_PREFIX)
