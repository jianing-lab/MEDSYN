"""Full-parameter supervised fine-tuning of Qwen2.5-VL-based models (Section 4.3, Appendix D.2).

All parameters, including the vision encoder, are trained with AdamW and a cosine learning-rate
schedule on the single-image, single-turn samples written by ``sft/prepare_data.py``. The loss is
computed on the assistant answer (and its end-of-turn token) only; sequences are truncated to
``--model_max_length`` tokens. Images are resized to 16-576 visual tokens of 28x28 pixels each; the
processor saved next to the fine-tuned weights keeps these bounds.

``sft/train.sh`` launches this script on 8 GPUs with the hyper-parameters of the paper.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    HfArgumentParser,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.utils import is_flash_attn_2_available

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"

# Bounds on the number of pixels of a resized image (16 to 576 visual tokens of 28x28 pixels).
MIN_PIXELS = 16 * 28 * 28
MAX_PIXELS = 576 * 28 * 28


@dataclass
class SFTArguments:
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        metadata={"help": "Qwen2.5-VL-based model to fine-tune, e.g. lingshu-medical-mllm/Lingshu-7B."},
    )
    data_path: str = field(
        default="data/sft_targeted.json", metadata={"help": "Training set written by sft/prepare_data.py."}
    )
    model_max_length: int = field(
        default=4096, metadata={"help": "Maximum sequence length in tokens; longer samples are truncated."}
    )


class ChatMarkers(NamedTuple):
    """Token ids delimiting assistant turns in the chat template."""

    assistant_header: list[int]  # opens an assistant turn: "<|im_start|>assistant\n" for Qwen2.5-VL
    end_of_turn: int  # closes a turn: "<|im_end|>" for Qwen2.5-VL


def chat_markers(processor) -> ChatMarkers:
    """Read the assistant-turn delimiters off the model's chat template."""
    reply = "A"
    user = {"role": "user", "content": [{"type": "text", "text": "Q"}]}
    assistant = {"role": "assistant", "content": [{"type": "text", "text": reply}]}
    context = processor.apply_chat_template([user], tokenize=False)
    prompt = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    dialogue = processor.apply_chat_template([user, assistant], tokenize=False)
    if not (prompt.startswith(context) and dialogue.startswith(prompt + reply)):
        raise ValueError("The chat template must render a reply as generation prompt + reply + closing.")
    header = prompt.removeprefix(context)
    closing = dialogue.removeprefix(prompt + reply)
    encode = partial(processor.tokenizer.encode, add_special_tokens=False)
    return ChatMarkers(encode(header), encode(closing)[0])


def assistant_labels(input_ids: list[int], markers: ChatMarkers) -> list[int]:
    """Labels that keep the tokens of every assistant turn (up to and including its end-of-turn token).

    All other tokens (system prompt, user turn, image, assistant header) are set to ``IGNORE_INDEX``.
    """
    labels = [IGNORE_INDEX] * len(input_ids)
    header = markers.assistant_header
    i = 0
    while i + len(header) <= len(input_ids):
        if input_ids[i : i + len(header)] != header:
            i += 1
            continue
        start = end = i + len(header)
        while end < len(input_ids) and input_ids[end] != markers.end_of_turn:
            end += 1
        end = min(end + 1, len(input_ids))
        labels[start:end] = input_ids[start:end]
        i = end
    return labels


def _text(text: str) -> list[dict]:
    text = text.strip()
    return [{"type": "text", "text": text}] if text else []


def build_messages(sample: dict) -> list[dict]:
    """Chat messages of a prepared sample, with the image at the ``<image>`` placeholder of the question."""
    human, gpt = sample["conversations"]
    before, _, after = human["value"].partition(IMAGE_PLACEHOLDER)
    return [
        {"role": "user", "content": [*_text(before), {"type": "image"}, *_text(after)]},
        {"role": "assistant", "content": _text(gpt["value"])},
    ]


def encode_sample(sample: dict, processor, markers: ChatMarkers, max_length: int) -> dict[str, torch.Tensor]:
    """Tokenize one sample with its image, mask non-assistant labels and truncate to ``max_length``."""
    text = processor.apply_chat_template(build_messages(sample), tokenize=False)
    with Image.open(sample["image"]) as image:
        inputs = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    labels = torch.tensor(assistant_labels(input_ids.tolist(), markers))
    return {
        "input_ids": input_ids[:max_length],
        "attention_mask": inputs["attention_mask"][0][:max_length],
        "labels": labels[:max_length],
        "pixel_values": inputs["pixel_values"],
        "image_grid_thw": inputs["image_grid_thw"],
    }


class SFTDataset(Dataset):
    """Samples written by ``sft/prepare_data.py``, encoded on the fly."""

    def __init__(self, data_path: str, processor, max_length: int):
        with open(data_path, encoding="utf-8") as f:
            self.samples = json.load(f)
        self.processor = processor
        self.max_length = max_length
        self.markers = chat_markers(processor)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return encode_sample(self.samples[index], self.processor, self.markers, self.max_length)


def collate(features: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad the token sequences of a batch and concatenate its images."""

    def pad(key: str, value: int) -> torch.Tensor:
        return pad_sequence([f[key] for f in features], batch_first=True, padding_value=value)

    return {
        "input_ids": pad("input_ids", pad_token_id),
        "attention_mask": pad("attention_mask", 0),
        "labels": pad("labels", IGNORE_INDEX),
        "pixel_values": torch.cat([f["pixel_values"] for f in features]),
        "image_grid_thw": torch.cat([f["image_grid_thw"] for f in features]),
    }


def main() -> None:
    parser = HfArgumentParser((SFTArguments, TrainingArguments))
    args, training_args = parser.parse_args_into_dataclasses()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO if training_args.should_log else logging.WARNING)
    set_seed(training_args.seed)

    processor = AutoProcessor.from_pretrained(
        args.model_name_or_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        dtype=torch.bfloat16 if training_args.bf16 else torch.float32,
        attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
    )
    model.config.use_cache = False
    model.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Fine-tuning %s: %.2fB trainable parameters", args.model_name_or_path, trainable / 1e9)

    train_dataset = SFTDataset(args.data_path, processor, args.model_max_length)
    logger.info("Training on %d samples from %s", len(train_dataset), args.data_path)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=partial(collate, pad_token_id=processor.tokenizer.pad_token_id),
        processing_class=processor,
    )
    trainer.train()
    trainer.save_state()

    model.config.use_cache = True
    trainer.save_model(training_args.output_dir)
    logger.info("Saved the fine-tuned model and processor to %s", training_args.output_dir)


if __name__ == "__main__":
    main()
