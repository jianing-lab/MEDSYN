"""Tests for the SFT data preparation and label masking (Appendix D.1, D.2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sft import prepare_data
from sft.train import (
    IGNORE_INDEX,
    ChatMarkers,
    assistant_labels,
    build_messages,
    chat_markers,
    collate,
    encode_sample,
)

# ---------------------------------------------------------------------------
# Synthetic PubMedVision / QUILT-LLaVA sources
# ---------------------------------------------------------------------------


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _turns(*turns: tuple[str, str]) -> list[dict]:
    return [{"from": role, "value": value} for role, value in turns]


@pytest.fixture
def sources(tmp_path: Path) -> dict[str, tuple[Path, Path]]:
    """Fake PubMedVision (list-valued "image", no placeholder) and QUILT (string "image") sources."""
    pmv_root, quilt_root = tmp_path / "PubMedVision", tmp_path / "quilt_instruct"
    pmv = []
    for i in range(40):
        images = [f"images/pmc_{i}_0.jpg", f"images/pmc_{i}_1.jpg"]
        for image in images:
            _touch(pmv_root / image)
        pmv.append({
            "image": images,
            "conversations": _turns(("human", f" Q{i} "), ("gpt", f" A{i} "), ("human", "Q2"), ("gpt", "A2")),
        })
    pmv.append({"image": ["images/missing.jpg"], "conversations": _turns(("human", "Q"), ("gpt", "A"))})
    pmv.append({"image": ["images/pmc_0_0.jpg"], "conversations": _turns(("human", "dup"), ("gpt", "dup"))})
    pmv.append({"image": ["images/pmc_1_0.jpg"], "conversations": _turns(("human", "no answer"))})

    quilt = []
    for i in range(30):
        _touch(quilt_root / f"q{i}.jpg")
        quilt.append({"image": f"q{i}.jpg", "conversations": _turns(("human", f"Describe q{i}.\n<image>"),
                                                                     ("gpt", f"Slide {i}."))})
    paths = {}
    for name, records, root in (("pubmedvision", pmv, pmv_root), ("quilt", quilt, quilt_root)):
        json_path = tmp_path / f"{name}.json"
        json_path.write_text(json.dumps(records))
        paths[name] = (json_path, root)
    return paths


# ---------------------------------------------------------------------------
# prepare_data.py
# ---------------------------------------------------------------------------


def test_to_sample_keeps_first_image_and_first_turn(tmp_path: Path):
    _touch(tmp_path / "a.jpg")
    record = {
        "image": ["a.jpg", "b.jpg"],
        "conversations": _turns(("gpt", "ignored"), ("human", " What? "), ("gpt", " This. "),
                                ("human", "And?"), ("gpt", "That.")),
    }
    sample = prepare_data.to_sample(record, tmp_path, "pubmedvision")
    assert sample == {
        "image": str((tmp_path / "a.jpg").resolve()),
        "source": "pubmedvision",
        "conversations": _turns(("human", "<image>\nWhat?"), ("gpt", "This.")),
    }


def test_to_sample_keeps_existing_placeholder(tmp_path: Path):
    _touch(tmp_path / "a.jpg")
    record = {"image": "a.jpg", "conversations": _turns(("human", "Look: <image> now"), ("gpt", "ok"))}
    sample = prepare_data.to_sample(record, tmp_path, "quilt")
    assert sample["conversations"][0]["value"] == "Look: <image> now"


@pytest.mark.parametrize("record", [
    {"image": "missing.jpg", "conversations": _turns(("human", "Q"), ("gpt", "A"))},
    {"image": [], "conversations": _turns(("human", "Q"), ("gpt", "A"))},
    {"image": "a.jpg", "conversations": _turns(("human", "Q"))},
    {"image": "a.jpg", "conversations": _turns(("human", "Q"), ("gpt", "  "))},
    {"image": "a.jpg", "conversations": _turns(("human", ""), ("gpt", "A"))},
])
def test_to_sample_rejects_unusable_records(tmp_path: Path, record: dict):
    _touch(tmp_path / "a.jpg")
    assert prepare_data.to_sample(record, tmp_path, "quilt") is None


def test_load_pool_skips_missing_and_duplicate_images(sources):
    pool = prepare_data.load_pool(*sources["pubmedvision"], source="pubmedvision")
    assert len(pool) == 40
    assert len({s["image"] for s in pool}) == 40
    first = pool[0]
    assert first["image"].endswith("pmc_0_0.jpg")
    assert first["conversations"] == _turns(("human", "<image>\nQ0"), ("gpt", "A0"))


def test_sample_counts():
    assert prepare_data.sample_counts({"pubmedvision": 1.0}, 3000) == {"pubmedvision": 3000}
    assert prepare_data.sample_counts({"quilt": 0.5, "pubmedvision": 0.5}, 3000) == {
        "quilt": 1500, "pubmedvision": 1500}
    assert sum(prepare_data.sample_counts({"quilt": 0.5, "pubmedvision": 0.5}, 7).values()) == 7


def _pools(sources) -> dict[str, list[dict]]:
    return {name: prepare_data.load_pool(*paths, source=name) for name, paths in sources.items()}


def test_targeted_mixture_is_balanced_and_deterministic(sources):
    pools, shares = _pools(sources), prepare_data.RECIPES["targeted"]
    mixture = prepare_data.build_mixture(pools, shares, num_samples=20, seed=42)
    assert len(mixture) == 20
    assert sum(s["source"] == "quilt" for s in mixture) == 10
    assert sum(s["source"] == "pubmedvision" for s in mixture) == 10
    assert len({s["image"] for s in mixture}) == 20
    assert mixture == prepare_data.build_mixture(pools, shares, num_samples=20, seed=42)
    assert mixture != prepare_data.build_mixture(pools, shares, num_samples=20, seed=0)
    # The two sources are interleaved rather than concatenated.
    assert [s["source"] for s in mixture] != sorted(s["source"] for s in mixture)


def test_general_mixture_uses_pubmedvision_only(sources):
    mixture = prepare_data.build_mixture(_pools(sources), prepare_data.RECIPES["general"], 25, seed=42)
    assert len(mixture) == 25
    assert {s["source"] for s in mixture} == {"pubmedvision"}


def test_mixture_requires_enough_samples(sources):
    with pytest.raises(ValueError, match="quilt"):
        prepare_data.build_mixture(_pools(sources), prepare_data.RECIPES["targeted"], 80, seed=42)


def test_cli_writes_targeted_mixture(sources, tmp_path: Path):
    (pmv_json, pmv_root), (quilt_json, quilt_root) = sources["pubmedvision"], sources["quilt"]
    output = tmp_path / "data" / "sft_targeted.json"
    argv = ["--recipe", "targeted", "--pubmedvision-json", str(pmv_json),
            "--pubmedvision-images", str(pmv_root), "--quilt-json", str(quilt_json),
            "--quilt-images", str(quilt_root), "--output", str(output), "--num-samples", "30"]
    prepare_data.main(argv)
    mixture = json.loads(output.read_text())
    assert len(mixture) == 30
    assert sum(s["source"] == "quilt" for s in mixture) == 15
    assert all(Path(s["image"]).is_file() for s in mixture)
    assert all("<image>" in s["conversations"][0]["value"] for s in mixture)
    prepare_data.main(argv)
    assert json.loads(output.read_text()) == mixture


def test_cli_requires_quilt_for_targeted(sources, tmp_path: Path):
    pmv_json, pmv_root = sources["pubmedvision"]
    with pytest.raises(SystemExit):
        prepare_data.main(["--recipe", "targeted", "--pubmedvision-json", str(pmv_json),
                           "--pubmedvision-images", str(pmv_root), "--output", str(tmp_path / "x.json")])


# ---------------------------------------------------------------------------
# train.py: messages, label masking, collation
# ---------------------------------------------------------------------------

# Token ids of a toy vocabulary: 1 = "<|im_start|>", 2 = "<|im_end|>", 3 = "assistant", 4 = "\n".
MARKERS = ChatMarkers(assistant_header=[1, 3, 4], end_of_turn=2)


def test_assistant_labels_single_turn():
    #           system      user (with image tokens)   assistant: answer 7 8 9, end, "\n"
    input_ids = [1, 5, 4, 6, 2, 4, 1, 10, 4, 99, 99, 11, 2, 4, 1, 3, 4, 7, 8, 9, 2, 4]
    labels = assistant_labels(input_ids, MARKERS)
    assert labels == [IGNORE_INDEX] * 17 + [7, 8, 9, 2] + [IGNORE_INDEX]


def test_assistant_labels_multi_turn_and_truncation():
    input_ids = [1, 10, 4, 5, 2, 4, 1, 3, 4, 7, 2, 4, 1, 10, 4, 6, 2, 4, 1, 3, 4, 8, 9]
    labels = assistant_labels(input_ids, MARKERS)
    kept = [(i, t) for i, t in enumerate(labels) if t != IGNORE_INDEX]
    assert kept == [(9, 7), (10, 2), (21, 8), (22, 9)]


def test_assistant_labels_without_assistant_turn():
    assert assistant_labels([1, 10, 4, 5, 2], MARKERS) == [IGNORE_INDEX] * 5


@pytest.mark.parametrize("question, expected", [
    ("<image>\nWhat is shown?", [{"type": "image"}, {"type": "text", "text": "What is shown?"}]),
    ("Describe this.\n<image>", [{"type": "text", "text": "Describe this."}, {"type": "image"}]),
    ("Left <image> right", [{"type": "text", "text": "Left"}, {"type": "image"},
                            {"type": "text", "text": "right"}]),
])
def test_build_messages_places_image_at_placeholder(question: str, expected: list[dict]):
    sample = {"image": "x.jpg", "conversations": _turns(("human", question), ("gpt", "Answer."))}
    assert build_messages(sample) == [
        {"role": "user", "content": expected},
        {"role": "assistant", "content": [{"type": "text", "text": "Answer."}]},
    ]


def test_collate_pads_tokens_and_concatenates_images():
    def feature(n: int, patches: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.arange(1, n + 1),
            "attention_mask": torch.ones(n, dtype=torch.long),
            "labels": torch.full((n,), 7),
            "pixel_values": torch.zeros(patches, 3),
            "image_grid_thw": torch.tensor([[1, 2, patches // 2]]),
        }

    batch = collate([feature(3, 4), feature(5, 8)], pad_token_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 0, 0], [1, 2, 3, 4, 5]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch["labels"][0].tolist() == [7, 7, 7, IGNORE_INDEX, IGNORE_INDEX]
    assert batch["pixel_values"].shape == (12, 3)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]


# ---------------------------------------------------------------------------
# train.py with a tiny ChatML tokenizer standing in for the Qwen2.5-VL processor
# ---------------------------------------------------------------------------

CHATML_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "{% endif %}{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}"
    "{% endif %}{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% endif %}"
)
SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                  "<|endoftext|>"]
WORDS = ["system", "user", "assistant", "You", "are", "a", "helpful", "assistant.", "What", "is", "shown?",
         "A", "Q", "lesion", "in", "the", "liver.", "\n", " "]


class TinyProcessor:
    """Text-only stand-in for the Qwen2.5-VL processor; each image becomes four image-pad tokens."""

    def __init__(self):
        vocab = {token: i for i, token in enumerate(["<unk>", *SPECIAL_TOKENS, *WORDS])}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"\s"), behavior="isolated")
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, additional_special_tokens=SPECIAL_TOKENS, pad_token="<|endoftext|>"
        )
        self.tokenizer.chat_template = CHATML_TEMPLATE

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(self, text, images, return_tensors):
        text = [t.replace("<|image_pad|>", "<|image_pad|>" * 4) for t in text]
        inputs = self.tokenizer(text, return_tensors=return_tensors)
        inputs["pixel_values"] = torch.zeros(16 * len(images), 8)
        inputs["image_grid_thw"] = torch.tensor([[1, 4, 4]] * len(images))
        return inputs


def test_chat_markers_are_read_from_the_template():
    processor = TinyProcessor()
    markers = chat_markers(processor)
    encode = processor.tokenizer.convert_tokens_to_ids
    assert markers.assistant_header == encode(["<|im_start|>", "assistant", "\n"])
    assert markers.end_of_turn == encode("<|im_end|>")


def test_encode_sample_masks_everything_but_the_answer(tmp_path: Path):
    image = tmp_path / "img.png"
    Image.new("RGB", (8, 8)).save(image)
    sample = {"image": str(image), "conversations": _turns(("human", "<image>\nWhat is shown?"),
                                                           ("gpt", "A lesion in the liver."))}
    processor = TinyProcessor()
    markers = chat_markers(processor)
    tokenizer = processor.tokenizer

    encoded = encode_sample(sample, processor, markers, max_length=4096)
    input_ids, labels = encoded["input_ids"], encoded["labels"]
    assert input_ids.tolist().count(tokenizer.convert_tokens_to_ids("<|image_pad|>")) == 4
    kept = labels[labels != IGNORE_INDEX].tolist()
    assert "".join(tokenizer.convert_ids_to_tokens(kept)) == "A lesion in the liver.<|im_end|>"
    assert labels[-1] == IGNORE_INDEX  # the newline after <|im_end|> is not trained on
    assert encoded["pixel_values"].shape == (16, 8)

    truncated = encode_sample(sample, processor, markers, max_length=len(input_ids) - 4)
    assert len(truncated["input_ids"]) == len(truncated["labels"]) == len(input_ids) - 4
    assert truncated["input_ids"].tolist() == input_ids[:-4].tolist()
    assert truncated["labels"].tolist() == labels[:-4].tolist()
