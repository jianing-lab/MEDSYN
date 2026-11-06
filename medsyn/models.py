"""The 18 MLLMs of Table 2, run through VLMEvalKit (Section 4.1).

Every model is a VLMEvalKit model class (Duan et al., 2024); this module only selects the class,
the checkpoint and the decoding settings. All models are evaluated zero-shot (Section 4.1), with
greedy search for open-weight models and temperature 0 (or top-k 1) for the APIs that accept a
sampling setting.

API credentials are read by VLMEvalKit from the environment:

* OpenAI (GPT-o3, GPT-5.2): ``OPENAI_API_KEY``, optionally ``OPENAI_API_BASE``;
* Anthropic (Claude Opus 4.5): ``ANTHROPIC_API_KEY``;
* Google (Gemini 2.5 Pro / Flash): ``GOOGLE_API_KEY``.

Example::

    from medsyn.models import build_model
    model = build_model("Qwen2.5-VL-7B")
    model.generate(["ct.png"], "Based on all available clinical evidence, ...", system_prompt, 64)
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Family:
    """How MEDSYN drives one VLMEvalKit model class.

    Attributes:
        cls: the VLMEvalKit class, as ``"vlm.<Class>"`` or ``"api.<Class>"``.
        checkpoint_arg: constructor argument that names the checkpoint or API model.
        budget: attribute that holds the generation budget; a dict attribute is updated under
            ``"max_new_tokens"``, otherwise the attribute itself is the number of tokens.
        kwargs: fixed constructor arguments (decoding and request settings).
        system_role: whether the class takes a system prompt; if not, the system prompt is
            prepended to the user text.
        env: VLMEvalKit environment settings, applied unless already set.
    """

    cls: str
    checkpoint_arg: str
    budget: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    system_role: bool = True
    env: Mapping[str, str] = field(default_factory=dict)


FAMILIES: dict[str, Family] = {
    # Open-weight models (Hugging Face transformers), greedy decoding.
    "qwen2.5-vl": Family("vlm.Qwen2VLChat", "model_path", "generate_kwargs", {"do_sample": False}),
    "qwen3-vl": Family("vlm.Qwen3VLChat", "model_path", "generate_kwargs", {"temperature": 0}),
    "internvl": Family("vlm.InternVLChat", "model_path", "kwargs", {"version": "V2.0"}),
    "deepseek-vl2": Family("vlm.DeepSeekVL2", "model_path", "kwargs", system_role=False),
    "mantis": Family("vlm.Mantis", "model_path", "kwargs", system_role=False),
    # OpenAI reasoning models do not take a sampling temperature.
    "openai": Family(
        "api.GPT4V", "model", "max_tokens",
        {"img_detail": "high", "retry": 10, "timeout": 1800, "verbose": False},
    ),
    # Greedy decoding via top-k 1; images are downscaled to the 5 MB limit of the Anthropic API.
    "anthropic": Family(
        "api.Claude3V", "model", "max_tokens",
        {"backend": "official", "top_k": 1, "retry": 10, "timeout": 600, "verbose": False},
        env={"VLMEVAL_MAX_IMAGE_SIZE": "5000000"},
    ),
    "gemini": Family(
        "api.Gemini", "model", "max_tokens",
        {"temperature": 0, "retry": 10, "verbose": False},
    ),
}

# Families that load a checkpoint from the Hugging Face Hub or a local directory (``--model-path``).
CHECKPOINT_FAMILIES = tuple(name for name, family in FAMILIES.items() if family.cls.startswith("vlm."))

# Generation budget (new tokens) per task. Models that reason before answering get a larger
# budget for every task, since reasoning tokens count towards it.
MAX_NEW_TOKENS = {"ddx": 1024, "open_fdx": 1024, "fdx": 64}
REASONING_MAX_NEW_TOKENS = 16384


@dataclass(frozen=True)
class ModelSpec:
    """A model: its family, its checkpoint (Hugging Face id, local directory or API model name), and
    whether it reasons before answering."""

    family: str
    checkpoint: str
    reasoning: bool = False

    def max_new_tokens(self, task: str) -> int:
        return REASONING_MAX_NEW_TOKENS if self.reasoning else MAX_NEW_TOKENS[task]


# The models of Table 2, in the order of the table. Gemini 2.5 models think by default;
# HuatuoGPT-Vision and Lingshu are fine-tuned from Qwen2.5-VL and share its architecture.
MODELS: dict[str, ModelSpec] = {
    "Claude-Opus-4.5": ModelSpec("anthropic", "claude-opus-4-5"),
    "GPT-o3": ModelSpec("openai", "o3-2025-04-16", reasoning=True),
    "Gemini-2.5-Pro": ModelSpec("gemini", "gemini-2.5-pro", reasoning=True),
    "GPT-5.2": ModelSpec("openai", "gpt-5.2", reasoning=True),
    "Gemini-2.5-Flash": ModelSpec("gemini", "gemini-2.5-flash", reasoning=True),
    "InternVL3-78B": ModelSpec("internvl", "OpenGVLab/InternVL3-78B"),
    "Qwen2.5-VL-72B": ModelSpec("qwen2.5-vl", "Qwen/Qwen2.5-VL-72B-Instruct"),
    "InternVL3.5-38B": ModelSpec("internvl", "OpenGVLab/InternVL3_5-38B"),
    "Qwen3-VL-32B": ModelSpec("qwen3-vl", "Qwen/Qwen3-VL-32B-Instruct"),
    "DeepSeek-VL2": ModelSpec("deepseek-vl2", "deepseek-ai/deepseek-vl2"),
    "Qwen3-VL-8B": ModelSpec("qwen3-vl", "Qwen/Qwen3-VL-8B-Instruct"),
    "InternVL3.5-8B": ModelSpec("internvl", "OpenGVLab/InternVL3_5-8B"),
    "Med-Mantis": ModelSpec("mantis", "yangxk/Med-Mantis"),
    "HuatuoGPT-Vision-7B": ModelSpec("qwen2.5-vl", "FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL"),
    "Lingshu-7B": ModelSpec("qwen2.5-vl", "lingshu-medical-mllm/Lingshu-7B"),
    "Qwen2.5-VL-7B": ModelSpec("qwen2.5-vl", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "DeepSeek-VL2-Tiny": ModelSpec("deepseek-vl2", "deepseek-ai/deepseek-vl2-tiny"),
    "Qwen3-VL-2B": ModelSpec("qwen3-vl", "Qwen/Qwen3-VL-2B-Instruct"),
}


def get_spec(name: str, model_path: str | None = None, family: str | None = None) -> ModelSpec:
    """Specification of a registered model, or of a custom checkpoint of a given family."""
    if model_path is None:
        if name not in MODELS:
            raise KeyError(f"Unknown model {name!r}; choose from {list(MODELS)} or pass a model path.")
        return MODELS[name]
    if family not in CHECKPOINT_FAMILIES:
        raise ValueError(f"A model path needs a model family from {CHECKPOINT_FAMILIES}, got {family!r}.")
    return ModelSpec(family, model_path)


Message = list[dict[str, str]]


def build_message(
    spec: ModelSpec, image_paths: Sequence[str], text: str, system_prompt: str
) -> tuple[str | None, Message]:
    """The system prompt (``None`` if it is inlined) and the VLMEvalKit message of one request.

    The message lists the images first, then the text.
    """
    if not FAMILIES[spec.family].system_role:
        text, system_prompt = f"{system_prompt}\n\n{text}", None
    message = [{"type": "image", "value": path} for path in image_paths]
    message.append({"type": "text", "value": text})
    return system_prompt, message


class GenerationError(RuntimeError):
    """An API model returned no answer after all retries."""


class VLMEvalModel:
    """A VLMEvalKit model queried with a per-request system prompt and generation budget."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.family = FAMILIES[spec.family]
        for key, value in self.family.env.items():
            os.environ.setdefault(key, value)
        module, cls_name = self.family.cls.split(".")
        cls = getattr(importlib.import_module(f"vlmeval.{module}"), cls_name)
        self.backend = cls(**{self.family.checkpoint_arg: spec.checkpoint}, **self.family.kwargs)

    def _set_budget(self, max_new_tokens: int) -> None:
        budget = getattr(self.backend, self.family.budget)
        if isinstance(budget, dict):
            budget["max_new_tokens"] = max_new_tokens
        else:
            setattr(self.backend, self.family.budget, max_new_tokens)

    def _internvl_text_only(self, text: str, system_prompt: str) -> str:
        """Query InternVL without images, e.g. with visual CE given as expert-derived findings."""
        self.backend.model.system_message = system_prompt
        config = dict(self.backend.kwargs, do_sample=False)
        return self.backend.model.chat(
            self.backend.tokenizer, pixel_values=None, num_patches_list=[], question=text, generation_config=config
        )

    def generate(self, image_paths: Sequence[str], text: str, system_prompt: str, max_new_tokens: int) -> str:
        system_prompt, message = build_message(self.spec, image_paths, text, system_prompt)
        if self.family.system_role:
            self.backend.system_prompt = system_prompt
        self._set_budget(max_new_tokens)
        if self.spec.family == "internvl" and not image_paths:
            return self._internvl_text_only(text, system_prompt)
        response = self.backend.generate(message)
        fail_msg = getattr(self.backend, "fail_msg", None)
        if fail_msg and response.startswith(fail_msg.strip()):
            raise GenerationError(response)
        return response


def build_model(name: str, model_path: str | None = None, family: str | None = None) -> VLMEvalModel:
    """Load a model of Table 2 by name, or a custom checkpoint (``model_path``) of a model family."""
    return VLMEvalModel(get_spec(name, model_path, family))
