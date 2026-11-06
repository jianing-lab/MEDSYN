"""Models and inputs shared by the analyses of Section 4.3.

The analyses use the three Qwen2.5-VL-based models of the paper (``constants.ANALYSIS_MODELS``).
A case is presented as in final diagnosis (FDx) selection: the FDx system prompt, then a single
user turn with the visual clinical evidence (one image per evidence type) followed by the case
description, the question and the answer options.
"""

from __future__ import annotations

from pathlib import Path

from ..constants import ANALYSIS_MODELS, ce_category
from ..data import Case
from ..prompts import (
    REFINED_FDX_REMINDER,
    REFINED_FDX_SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    build_case_context,
    build_fdx_prompt,
    history_or_placeholder,
    random_text_like,
)


def resolve_model(model: str) -> str:
    """Hub id of a model in ``ANALYSIS_MODELS``; any other value is used as given (e.g. a local path)."""
    return ANALYSIS_MODELS.get(model, model)


def run_name(model: str) -> str:
    """Name under which the outputs of ``model`` are stored."""
    return model if model in ANALYSIS_MODELS else Path(model).name


def load_model(model: str, attn_implementation: str):
    """Load a Qwen2.5-VL-based model in bfloat16 together with its processor."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    path = resolve_model(model)
    network = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation=attn_implementation, device_map="auto"
    )
    return network.eval(), AutoProcessor.from_pretrained(path)


def case_history(case: Case, mode: str, tokenizer=None, seed: int = 0) -> str:
    """Textual CE of a case: the clinical history, or RANDOM-TEXT (Section 4.3, Finding 1).

    RANDOM-TEXT replaces the history by length-matched, randomly sampled tokens of ``tokenizer``.
    """
    if mode == "clinical":
        return history_or_placeholder(case.history, case.language)
    if mode == "random":
        return random_text_like(case.history, tokenizer, seed=f"{seed}-{case.case_id}")
    raise ValueError(f"Unknown history mode: {mode!r}")


def case_context(case: Case, history: str, evidence: str) -> str:
    """Case description: history, evidence statement and, with textual evidence, the findings."""
    findings = case.findings if evidence == "text" else None
    return build_case_context(history, case.evidence_types, case.language, findings)


def fdx_messages(
    case: Case,
    history: str,
    evidence: str = "image",
    refined: bool = False,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> list[dict]:
    """Chat messages for FDx selection.

    ``evidence`` is ``"image"`` (visual CE as raw images) or ``"text"`` (visual CE replaced by the
    expert-derived findings). With ``refined`` the system prompt of the test-time prompt refinement
    is used (Appendix B.3), and the reminder is added when microscopy images are presented.
    ``min_pixels``/``max_pixels`` bound the resolution of every image.
    """
    lang = case.language
    images = case.image_paths if evidence == "image" else []
    shows_microscopy = bool(images) and any(ce_category(t) == "Microscopy" for t in case.evidence_types)
    reminder = REFINED_FDX_REMINDER if refined and shows_microscopy else None
    system = REFINED_FDX_SYSTEM_PROMPT if refined else SYSTEM_PROMPTS[lang]["fdx"]
    text = build_fdx_prompt(case_context(case, history, evidence), case.options, lang, reminder)

    bounds = {"min_pixels": min_pixels, "max_pixels": max_pixels}
    bounds = {key: value for key, value in bounds.items() if value is not None}
    content = [{"type": "image", "image": path, **bounds} for path in images]
    content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]


def encode(processor, messages: list[dict]):
    """Apply the chat template with the generation prompt and encode text and images.

    Returns the templated prompt and the model inputs (batch of one).
    """
    from qwen_vl_utils import process_vision_info

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    return prompt, processor(text=[prompt], images=images, return_tensors="pt")
