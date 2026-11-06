"""Model inference on the MEDSYN tasks (Section 3.2, Section 4.1).

Tasks:
    ddx        differential diagnosis (DDx) generation (Table 2)
    fdx        final diagnosis (FDx) selection, a four-option multiple-choice question (Table 2)
    open_fdx   open-ended FDx generation from the model's own DDx (Appendix B.4, Table 9)

Input settings (Sections 4.2 and 4.3):
    --evidence text     visual CE replaced by expert-derived diagnostic findings (Table 3)
    --history remove    REMOVE-TEXT: the clinical history is omitted (Table 4)
    --history random    RANDOM-TEXT: the history is replaced by length-matched random tokens (Table 4)
    --prompt refined    test-time prompt refinement for microscopy images (Table 6, Appendix B.3)

Responses are appended to ``<output-dir>/<task>/<setting>/<model>.jsonl``, where the setting name
joins the non-default options (``image``, ``text``, ``image_remove-text``, ``image_random-text``,
``image_refined``). Cases already in that file are skipped, so interrupted runs resume.

Example::

    python -m medsyn.run_eval --model Qwen2.5-VL-7B --task fdx --subset en
    python -m medsyn.run_eval --model Qwen2.5-VL-7B --task fdx --subset en --history random
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tqdm import tqdm

from .constants import DEFAULT_DATASET, LANGUAGES
from .data import Case, load_cases
from .models import (
    CHECKPOINT_FAMILIES,
    MODELS,
    GenerationError,
    ModelSpec,
    build_message,
    build_model,
    get_spec,
)
from .parsing import parse_choice
from .prompts import (
    HISTORY_MODES,
    REFINED_FDX_REMINDER,
    REFINED_FDX_SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    build_case_context,
    build_ddx_prompt,
    build_fdx_prompt,
    build_open_fdx_prompt,
    history_or_placeholder,
    random_text_like,
)

TASKS = ("ddx", "fdx", "open_fdx")
EVIDENCE_MODES = ("image", "text")
PROMPT_MODES = ("default", "refined")
RANDOM_TEXT_TOKENIZER = "Qwen/Qwen2.5-VL-7B-Instruct"


@dataclass(frozen=True)
class Request:
    """One model query: system prompt, visual CE (image files) and user text."""

    system_prompt: str
    image_paths: list[str]
    text: str


def setting_name(evidence: str = "image", history: str = "clinical", prompt: str = "default") -> str:
    """Name of an input setting, built from its non-default options (e.g. ``image_random-text``)."""
    parts = [evidence]
    if history != "clinical":
        parts.append(f"{history}-text")
    if prompt != "default":
        parts.append(prompt)
    return "_".join(parts)


def output_path(output_dir: str | Path, task: str, setting: str, model: str) -> Path:
    return Path(output_dir) / task / setting / f"{model}.jsonl"


def history_text(case: Case, mode: str, tokenizer=None, seed: int = 0) -> str:
    """Textual CE of a case: the clinical history, nothing (REMOVE-TEXT) or random tokens (RANDOM-TEXT)."""
    if mode == "clinical":
        return history_or_placeholder(case.history, case.language)
    if mode == "remove":
        return ""
    return random_text_like(case.history, tokenizer, seed=f"{seed}-{case.case_id}")


def build_request(
    case: Case,
    task: str,
    evidence: str = "image",
    history: str = "clinical",
    prompt: str = "default",
    ddx: str | None = None,
    tokenizer=None,
    seed: int = 0,
) -> Request:
    """Assemble the query for one case.

    Visual CE is given either as images (one per evidence type) or as expert-derived findings
    in the text, never both. ``ddx`` is the model's own DDx response, used by ``open_fdx``.
    """
    lang = case.language
    images = list(case.image_paths) if evidence == "image" else []
    findings = case.findings if evidence == "text" else None
    textual_ce = history_text(case, history, tokenizer, seed)
    context = build_case_context(textual_ce, case.evidence_types, lang, findings)
    if task == "ddx":
        return Request(SYSTEM_PROMPTS[lang]["ddx"], images, build_ddx_prompt(context, lang))
    if task == "open_fdx":
        return Request(SYSTEM_PROMPTS[lang]["ddx"], images, build_open_fdx_prompt(context, ddx, lang))
    if prompt == "refined":
        # The user reminder accompanies cases with microscopy images, labelled "Pathology" (Appendix B.3).
        reminder = REFINED_FDX_REMINDER if "Pathology" in case.evidence_types else None
        text = build_fdx_prompt(context, case.options, lang, reminder)
        return Request(REFINED_FDX_SYSTEM_PROMPT, images, text)
    return Request(SYSTEM_PROMPTS[lang]["fdx"], images, build_fdx_prompt(context, case.options, lang))


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_ddx(output_dir: str | Path, setting: str, model: str) -> dict[str, str]:
    """The model's DDx responses by case id, for open-ended FDx."""
    path = output_path(output_dir, "ddx", setting, model)
    if not path.exists():
        raise SystemExit(
            f"Open-ended FDx is conditioned on the model's own DDx, but {path} does not exist. "
            "Run --task ddx with the same model and options first."
        )
    return {record["case_id"]: record["response"] for record in read_records(path)}


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def accuracy_table(records: Iterable[dict]) -> list[tuple[str, int, int]]:
    """FDx accuracy as (subset, correct, total) rows, per language and overall."""
    records = list(records)
    rows = []
    for lang in LANGUAGES:
        subset = [r for r in records if r["language"] == lang]
        if subset:
            rows.append((lang, sum(r["correct"] for r in subset), len(subset)))
    if len(rows) > 1:
        rows.append(("all", sum(r["correct"] for r in records), len(records)))
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.run_eval", description="Run a model on the MEDSYN DDx and FDx tasks."
    )
    parser.add_argument(
        "--model", required=True,
        help="one of the models of Table 2, or the output name of the checkpoint given by --model-path",
    )
    parser.add_argument(
        "--task", required=True, choices=TASKS,
        help="DDx generation, FDx selection, or open-ended FDx from the model's own DDx (Appendix B.4)",
    )
    parser.add_argument(
        "--subset", required=True, choices=(*LANGUAGES, "all"),
        help="English (398 cases), Chinese (54 cases) or all cases",
    )
    parser.add_argument(
        "--evidence", default="image", choices=EVIDENCE_MODES,
        help="visual CE as raw images or as expert-derived diagnostic findings (Table 3)",
    )
    parser.add_argument(
        "--history", default="clinical", choices=HISTORY_MODES,
        help="clinical history as given, removed (REMOVE-TEXT) or replaced by random tokens (RANDOM-TEXT)",
    )
    parser.add_argument(
        "--prompt", default="default", choices=PROMPT_MODES,
        help="FDx prompt; 'refined' is the prompt refinement of Appendix B.3",
    )
    parser.add_argument("--output-dir", default="outputs", help="root directory of the output files")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset id or local path")
    parser.add_argument("--limit", type=int, help="only run the first N cases of the subset")
    parser.add_argument("--dry-run", action="store_true", help="print the requests without loading the model")
    parser.add_argument("--seed", type=int, default=0, help="seed of the RANDOM-TEXT token sampling")
    parser.add_argument(
        "--random-text-tokenizer", default=RANDOM_TEXT_TOKENIZER,
        help="tokenizer whose vocabulary RANDOM-TEXT samples from",
    )
    parser.add_argument("--model-path", help="custom checkpoint, e.g. a fine-tuned model (Section 4.3)")
    parser.add_argument("--model-family", choices=CHECKPOINT_FAMILIES, help="model family of --model-path")
    args = parser.parse_args(argv)

    if (args.model_path is None) != (args.model_family is None):
        parser.error("--model-path and --model-family must be given together")
    if args.model_path is None and args.model not in MODELS:
        parser.error(f"unknown model {args.model!r}; choose from: {', '.join(MODELS)}")
    if "/" in args.model:
        parser.error("--model is used as a file name and must not contain '/'")
    if args.prompt == "refined" and (args.task, args.evidence, args.subset) != ("fdx", "image", "en"):
        parser.error("--prompt refined applies to FDx selection on the English subset with image evidence")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def pending_cases(args: argparse.Namespace, setting: str, path: Path) -> tuple[list[Case], dict[str, str]]:
    """Cases without a response in ``path`` yet and, for open-ended FDx, the model's DDx responses."""
    cases = load_cases(args.subset, dataset=args.dataset, limit=args.limit)
    done = {record["case_id"] for record in read_records(path)}
    pending = [case for case in cases if case.case_id not in done]
    if args.task != "open_fdx":
        return pending, {}
    ddx = load_ddx(args.output_dir, setting, args.model)
    missing = sum(case.case_id not in ddx for case in pending)
    if missing:
        print(f"Skipping {missing} cases without a DDx response.", file=sys.stderr)
    return [case for case in pending if case.case_id in ddx], ddx


def make_record(case: Case, args: argparse.Namespace, setting: str, response: str) -> dict:
    """Output record of one case; FDx records also hold the parsed prediction and its correctness."""
    record = {"case_id": case.case_id, "language": case.language, "model": args.model,
              "task": args.task, "setting": setting, "response": response}
    if args.task == "fdx":
        prediction = parse_choice(response)
        record.update(prediction=prediction, answer=case.answer, correct=prediction == case.answer)
    return record


def print_requests(spec: ModelSpec, requests: Iterable[tuple[Case, Request]], max_new_tokens: int) -> None:
    """Print, as JSON lines, exactly what each request sends to the VLMEvalKit model."""
    for case, request in requests:
        system_prompt, message = build_message(spec, request.image_paths, request.text, request.system_prompt)
        line = {"case_id": case.case_id, "max_new_tokens": max_new_tokens,
                "system_prompt": system_prompt, "message": message}
        print(json.dumps(line, ensure_ascii=False))


def print_accuracy(model: str, setting: str, records: list[dict]) -> None:
    print(f"FDx selection accuracy ({model}, {setting}):")
    for subset, correct, total in accuracy_table(records):
        print(f"  {subset:<4} {100 * correct / total:6.2f}%  ({correct}/{total})")


def run(args: argparse.Namespace) -> None:
    spec = get_spec(args.model, args.model_path, args.model_family)
    max_new_tokens = spec.max_new_tokens(args.task)
    setting = setting_name(args.evidence, args.history, args.prompt)
    path = output_path(args.output_dir, args.task, setting, args.model)
    pending, ddx = pending_cases(args, setting, path)
    tokenizer = load_tokenizer(args.random_text_tokenizer) if args.history == "random" else None
    print(f"{args.model} | {args.task} | {setting}: {len(pending)} cases to run -> {path}", file=sys.stderr)
    requests = (
        (case, build_request(case, args.task, args.evidence, args.history, args.prompt,
                             ddx=ddx.get(case.case_id), tokenizer=tokenizer, seed=args.seed))
        for case in pending
    )

    if args.dry_run:
        print_requests(spec, requests, max_new_tokens)
        return

    if pending:
        model = build_model(args.model, args.model_path, args.model_family)
        failed = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for case, request in tqdm(requests, total=len(pending), desc=args.model):
                try:
                    response = model.generate(
                        request.image_paths, request.text, request.system_prompt, max_new_tokens
                    )
                except GenerationError as err:
                    failed += 1
                    tqdm.write(f"{case.case_id}: {err}", file=sys.stderr)
                    continue
                f.write(json.dumps(make_record(case, args, setting, response), ensure_ascii=False) + "\n")
                f.flush()
        if failed:
            print(f"{failed} cases got no response and were not saved; run again to retry them.",
                  file=sys.stderr)

    if args.task == "fdx":
        print_accuracy(args.model, setting, read_records(path))


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
