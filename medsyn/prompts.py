"""Prompt templates of MEDSYN.

A case is presented to a model as

    [system prompt]
    [visual CE: one image per evidence type]            (image setting)
    <textual CE: clinical history>
    <evidence statement: which diagnostic investigations are available>
    [expert-derived findings, one block per evidence type]   (text setting)
    <task question (+ options for FDx selection)>

Every visual CE type is given either as raw images or as expert-derived
diagnostic findings, never both (Section 3.2).
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, Mapping, Sequence

from .constants import OPTION_LETTERS

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPTS = {
    "en": {
        "ddx": (
            "You are an expert clinician tasked with synthesizing complex case files. "
            "Use all provided information and return the most probable diagnoses as requested."
        ),
        "fdx": (
            "You are an expert clinician tasked with synthesizing complex case files. "
            "Use all provided information to select the most likely diagnosis from the given options. "
            "Respond with only the letter (A, B, C, or D) of your chosen answer."
        ),
    },
    "zh": {
        "ddx": "你是一名临床专家，需要综合复杂的病例资料。请使用所有已提供的信息，并按要求返回最可能的诊断结果。",
        "fdx": (
            "你是一名临床专家，需要综合复杂的病例资料。请使用所有已提供的信息，从给定选项中选择最可能的诊断。"
            "请仅输出你选择的答案字母（A、B、C 或 D）。"
        ),
    },
}

# Test-time prompt refinement (Section 4.3, Appendix B.3): the system prompt is
# redesigned to direct the model's attention to microscopy (pathology) images.
REFINED_FDX_SYSTEM_PROMPT = (
    "You are an expert clinician tasked with synthesizing complex case files. "
    "Use all provided information to select the most likely diagnosis from the given options.\n\n"
    "CRITICAL INSTRUCTION: When pathology images are provided, you MUST prioritize and give PRIMARY "
    "WEIGHT to the pathology images in your diagnostic reasoning. Pathology images are the gold standard "
    "for diagnosis and should take precedence over other imaging modalities. Examine the pathology images "
    "carefully and base your diagnosis primarily on the pathological evidence shown in these images.\n\n"
    "Respond with only the letter (A, B, C, or D) of your chosen answer."
)
REFINED_FDX_REMINDER = (
    "Remember: Carefully examine and prioritize the pathology images in your diagnostic reasoning."
)

# ---------------------------------------------------------------------------
# Task questions
# ---------------------------------------------------------------------------
DDX_QUESTION = {
    "en": (
        "Based on all available clinical evidence, give a robust differential diagnosis, ranked by their "
        "probability so that the most likely diagnosis is at the top, and the least likely is at the bottom. "
        "Respond with a sentence that starts with 'Differential diagnoses:' followed by comma-separated diagnoses."
    ),
    "zh": (
        "基于以上所有临床证据，请给出一个稳健的鉴别诊断列表并按照诊断的概率从高到低排序（最可能的在最前面，最不可能的在最后）。"
        "请用一句话作答，并以“鉴别诊断：”开头，后接以逗号分隔的诊断名称。"
    ),
}

FDX_QUESTION = {
    "en": "Based on all available clinical evidence, what is the most likely diagnosis?",
    "zh": "基于以上所有临床证据，最可能的诊断是什么？",
}

FDX_ANSWER_FORMAT = {
    "en": "Respond with only the letter (A, B, C, or D) of the correct answer.",
    "zh": "请仅输出正确答案对应的字母（A、B、C 或 D）。",
}

# Open-ended final diagnosis (Appendix B.4): the model states its final
# diagnosis based on the differential list it generated itself.
OPEN_FDX_QUESTION = {
    "en": (
        "Your differential diagnosis for this case was:\n{ddx}\n\n"
        "Based on all available clinical evidence and your differential diagnosis, what is the most likely "
        "final diagnosis? Respond with a sentence that starts with 'Most likely diagnosis:' followed by the diagnosis."
    ),
    "zh": (
        "你对该病例给出的鉴别诊断为：\n{ddx}\n\n"
        "基于以上所有临床证据及你的鉴别诊断，最可能的最终诊断是什么？请用一句话作答，并以“最可能诊断：”开头，后接诊断名称。"
    ),
}

NO_HISTORY = {"en": "No history available.", "zh": "无病史资料。"}

# ---------------------------------------------------------------------------
# Evidence statement
# ---------------------------------------------------------------------------
_ZH_TYPE_NAMES = {
    "ct": "计算机体层成像扫描（CT）",
    "mri": "磁共振成像（MRI）",
    "x-ray": "X射线（X-ray）",
    "ultrasound": "超声",
    "pet": "正电子发射体层成像（PET）",
    "optical coherence tomography": "光学相干断层成像（OCT）",
    "other imaging": "其他影像学",
}

_NON_IMAGING = {"laboratory", "pathology", "clinical image"}


def _join_en(items: Sequence[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def evidence_statement(evidence_types: Sequence[str], language: str) -> str:
    """Describe which diagnostic investigations are available for a case."""
    lowered = [t.strip().lower() for t in evidence_types]
    imaging = [t for t, low in zip(evidence_types, lowered) if low not in _NON_IMAGING]
    has_pathology = "pathology" in lowered
    has_photo = "clinical image" in lowered
    has_lab = "laboratory" in lowered

    if language == "en":
        clauses = []
        if imaging:
            clauses.append(f"{_join_en(imaging)} imaging studies are performed.")
        if has_pathology:
            clauses.append("Pathology specimens are reviewed.")
        if has_photo:
            clauses.append("Clinical photographs are provided.")
        if has_lab:
            clauses.append("Laboratory test results are provided.")
        if not clauses:
            clauses.append("No diagnostic modality information was provided.")
        return " ".join(clauses)

    if language == "zh":
        clauses = []
        if imaging:
            names = [_ZH_TYPE_NAMES.get(t.strip().lower(), t) for t in imaging]
            joined = names[0] if len(names) == 1 else "、".join(names[:-1]) + "及" + names[-1]
            clauses.append(f"患者已完成{joined}的影像学检查。")
        if has_pathology:
            clauses.append("已提供并审核病理标本/切片。")
        if has_photo:
            clauses.append("已提供临床照片。")
        if has_lab:
            clauses.append("已提供实验室检查结果。")
        if not clauses:
            clauses.append("未提供任何诊断模态信息。")
        return "".join(clauses)

    raise ValueError(f"Unsupported language: {language!r}")


def findings_block(evidence_types: Sequence[str], findings: Sequence[str], language: str) -> str:
    """Expert-derived diagnostic findings, used when visual CE is given as text."""
    label = "Findings: " if language == "en" else "所见："
    blocks = [
        f"{etype} {label}{text.strip()}" for etype, text in zip(evidence_types, findings) if text and text.strip()
    ]
    return "\n\n".join(blocks)


def format_options(options: Mapping[str, str]) -> str:
    return "\n".join(f"({letter}) {options[letter]}" for letter in OPTION_LETTERS if letter in options)


# ---------------------------------------------------------------------------
# Textual CE perturbations (Section 4.3, Finding 1)
# ---------------------------------------------------------------------------
HISTORY_MODES = ("clinical", "remove", "random")


def random_text_like(text: str, tokenizer, seed: int | str = 0) -> str:
    """Replace ``text`` by a length-matched sequence of randomly sampled tokens (RANDOM-TEXT).

    The number of sampled tokens equals the number of tokens of ``text`` under ``tokenizer``;
    tokens are drawn uniformly from the non-special part of the vocabulary.
    """
    if not text:
        return text
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocab_size = len(tokenizer)
    digest = hashlib.sha256(f"{seed}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    ids: list[int] = []
    while len(ids) < n_tokens:
        tid = rng.randrange(vocab_size)
        if tid not in special:
            ids.append(tid)
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------
def build_case_context(
    history: str,
    evidence_types: Sequence[str],
    language: str,
    findings: Sequence[str] | None = None,
) -> str:
    """Case description shown before the question.

    ``findings`` is given only in the text setting, where every visual CE is
    replaced by its expert-derived diagnostic findings.
    """
    parts = []
    if history and history.strip():
        parts.append(history.strip())
    parts.append(evidence_statement(evidence_types, language))
    if findings is not None:
        block = findings_block(evidence_types, findings, language)
        if block:
            parts.append(block)
    return "\n\n".join(parts)


def build_ddx_prompt(context: str, language: str) -> str:
    """User prompt for differential diagnosis (DDx) generation."""
    return f"{context}\n\n{DDX_QUESTION[language]}"


def build_fdx_prompt(
    context: str,
    options: Mapping[str, str],
    language: str,
    reminder: str | None = None,
) -> str:
    """User prompt for final diagnosis (FDx) selection."""
    question = FDX_QUESTION[language]
    if reminder:
        question = f"{question}\n\n{reminder}"
    return f"{context}\n\n{question}\n\n{format_options(options)}\n\n{FDX_ANSWER_FORMAT[language]}"


def build_open_fdx_prompt(context: str, ddx: str, language: str) -> str:
    """User prompt for open-ended final diagnosis, conditioned on the model's own DDx."""
    return f"{context}\n\n{OPEN_FDX_QUESTION[language].format(ddx=ddx.strip())}"


def history_or_placeholder(history: str, language: str) -> str:
    return history if history and history.strip() else NO_HISTORY[language]


def unique(seq: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
