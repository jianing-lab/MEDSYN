"""Tests of the Relative Attention per Token analysis on synthetic attention and a stub tokenizer."""

from __future__ import annotations

import re

import pytest
import torch

from medsyn.analysis import rapt as rapt_module
from medsyn.analysis.rapt import description_mask, generation_attention, rapt, summarize, vision_token_mask

PAD = "<|image_pad|>"


class StubTokenizer:
    """Word-level tokenizer with character offsets, treating ``<|...|>`` markers as special tokens."""

    SPECIAL = {"<|vision_start|>": 1, "<|vision_end|>": 2, PAD: 3, "<|video_pad|>": 4, "<|vision_pad|>": 5}
    PATTERN = re.compile(r"<\|[a-z_]+\|>|\w+|[^\w\s]|\s+")

    def __init__(self):
        self.vocab = dict(self.SPECIAL)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        matches = list(self.PATTERN.finditer(text))
        encoding = {"input_ids": [self.vocab.setdefault(m.group(), len(self.vocab) + 1) for m in matches]}
        if return_offsets_mapping:
            encoding["offset_mapping"] = [m.span() for m in matches]
        return encoding

    def convert_tokens_to_ids(self, tokens):
        return [self.SPECIAL.get(token) for token in tokens]


DESCRIPTION = "A 60-year-old man with chest pain.\n\nCT imaging studies are performed."
PROMPT = (
    "<|im_start|>system\nYou are an expert clinician.<|im_end|>\n<|im_start|>user\n"
    f"<|vision_start|>{PAD}<|vision_end|><|vision_start|>{PAD}<|vision_end|>"
    f"{DESCRIPTION}\n\nWhat is the most likely diagnosis?\n\n(A) Angina\n(B) Pericarditis<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def expand_image_pads(ids: list[int], patches: list[int]) -> list[int]:
    """Expand every image placeholder into one token per visual patch, as the processor does."""
    expanded, image = [], iter(patches)
    for token in ids:
        expanded.extend([token] * next(image) if token == StubTokenizer.SPECIAL[PAD] else [token])
    return expanded


# ---------------------------------------------------------------------------
# Token sections
# ---------------------------------------------------------------------------
def test_description_mask_covers_exactly_the_case_description():
    tokenizer = StubTokenizer()
    input_ids = torch.tensor(expand_image_pads(tokenizer(PROMPT)["input_ids"], [4, 6]))
    mask = description_mask(input_ids, tokenizer, PROMPT, DESCRIPTION)

    description_ids = tokenizer(DESCRIPTION)["input_ids"]
    assert int(mask.sum()) == len(description_ids)
    assert input_ids[mask].tolist() == description_ids
    positions = mask.nonzero().flatten()
    assert positions.tolist() == list(range(int(positions[0]), int(positions[-1]) + 1))
    assert tokenizer.vocab["diagnosis"] not in input_ids[mask].tolist()  # the question stem is excluded


def test_description_mask_rejects_a_mismatching_encoding():
    tokenizer = StubTokenizer()
    input_ids = torch.tensor(expand_image_pads(tokenizer(PROMPT)["input_ids"], [4, 6]))
    first = int(description_mask(input_ids, tokenizer, PROMPT, DESCRIPTION).nonzero()[0])
    input_ids[first] = 999
    with pytest.raises(ValueError):
        description_mask(input_ids, tokenizer, PROMPT, DESCRIPTION)


def test_vision_token_mask_marks_patches_and_delimiters():
    tokenizer = StubTokenizer()
    input_ids = torch.tensor(expand_image_pads(tokenizer(PROMPT)["input_ids"], [4, 6]))
    mask = vision_token_mask(input_ids, tokenizer)
    assert int(mask.sum()) == 4 + 6 + 2 * 2
    assert set(input_ids[mask].tolist()) == {1, 2, 3}


# ---------------------------------------------------------------------------
# RAPT
# ---------------------------------------------------------------------------
def test_generation_attention_averages_the_last_row_over_heads():
    layer = torch.zeros(1, 2, 3, 3)
    layer[0, 0, -1] = torch.tensor([0.2, 0.3, 0.5])
    layer[0, 1, -1] = torch.tensor([0.4, 0.1, 0.5])
    layer[0, :, 0] = torch.tensor([1.0, 0.0, 0.0])  # rows of other positions are ignored
    attention = generation_attention((layer, 2 * layer))
    assert attention.shape == (2, 3)
    assert attention[0].tolist() == pytest.approx([0.3, 0.2, 0.5])
    assert attention[1].tolist() == pytest.approx([0.6, 0.4, 1.0])


def test_rapt_follows_appendix_b2():
    attention = torch.tensor([[0.1, 0.1, 0.4, 0.2, 0.2], [0.5, 0.0, 0.0, 0.25, 0.25]])
    section = torch.tensor([False, False, True, True, False])
    # (sum of the section's attention) * N / N_S with N = 5, N_S = 2
    assert rapt(attention, section).tolist() == pytest.approx([0.6 * 5 / 2, 0.25 * 5 / 2])


def test_rapt_of_uniform_attention_is_one():
    attention = torch.full((3, 8), 1 / 8)
    section = torch.tensor([True, False, True, True, False, False, False, True])
    assert rapt(attention, section).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_rapt_of_complementary_sections_averages_to_one():
    attention = torch.softmax(torch.randn(4, 10, generator=torch.Generator().manual_seed(0)), dim=-1)
    section = torch.zeros(10, dtype=torch.bool)
    section[:3] = True
    weighted = rapt(attention, section) * 3 + rapt(attention, ~section) * 7
    assert weighted.tolist() == pytest.approx([10.0] * 4)


def test_summarize_reports_mean_and_std_per_layer():
    records = [{"text": [1.0, 2.0], "image": [0.1, 0.3]}, {"text": [3.0, 2.0], "image": [0.3, 0.1]}]
    summary = summarize(records)
    assert summary["num_cases"] == 2
    assert summary["layers"] == [0, 1]
    assert summary["text"]["mean"] == pytest.approx([2.0, 2.0])
    assert summary["text"]["std"] == pytest.approx([1.0, 0.0])
    assert summary["image"]["mean"] == pytest.approx([0.2, 0.2])


def test_plot_rapt_writes_the_figure(tmp_path):
    def summary(text: float, image: float) -> dict:
        records = [{"text": [text + 0.01 * k for k in range(28)], "image": [image] * 28}]
        return summarize(records)

    path = tmp_path / "rapt.png"
    rapt_module.plot_rapt(summary(1.8, 0.1), summary(1.4, 0.15), path)
    assert path.is_file()
