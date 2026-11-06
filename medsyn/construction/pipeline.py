"""Construction of MEDSYN cases and FDx multiple-choice questions (Sections 3.1-3.2, Appendix A.2).

Raw cases are collected and cropped by hand (Section 3.1) into one folder per case,
named by its case ID::

    raw_cases/
      <case_id>/
        background.txt        background (textual CE) and initial discussion up to the DDx,
                              which holds the expert interpretation of the visual CE
        caption.txt           captions of the referenced figures and tables (optional)
        final_diagnosis.txt   ground-truth final diagnosis
        CT.png                visual CE: one cropped image per evidence type, named by
        Pathology.png         the type (e.g. "Laboratory.png", "Clinical Image.png")
        ...

The pipeline runs GPT-5 (OpenAI Responses API; ``OPENAI_API_KEY`` from the environment)
in four steps, each writing one JSON file into every case folder, followed by assembly::

    extract       verbatim textual CE and expert interpretations per CE type       -> case.json
    summarize     patient background summary and one findings summary per CE type  -> summary.json
    differential  GPT-5 differential diagnosis (DDx task of the benchmark)         -> differential.json
    distractors   normalized final diagnosis and three distractors                 -> distractors.json
    assemble      4-option MCQs with the answer position balanced over A-D         -> mcq.jsonl

Example::

    python -m medsyn.construction.pipeline extract raw_cases
    python -m medsyn.construction.pipeline summarize raw_cases
    python -m medsyn.construction.pipeline differential raw_cases --language en
    python -m medsyn.construction.pipeline distractors raw_cases
    python -m medsyn.construction.pipeline assemble raw_cases --output mcq.jsonl

A step skips cases whose output already exists, so the intermediate files can be
checked and corrected by hand (manual quality check, Section 3.1); deleting a case's
``distractors.json`` and re-running the last two steps regenerates its MCQ during
adversarial refinement and expert review (Section 3.2).
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import mimetypes
import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from ..constants import LANGUAGES, OPTION_LETTERS
from ..prompts import SYSTEM_PROMPTS, build_case_context, build_ddx_prompt, history_or_placeholder
from .prompts import build_distractor_prompt, build_extraction_prompt, build_summarization_prompt

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-5"
MAX_ATTEMPTS = 3
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

BACKGROUND = "Patient Background"
BACKGROUND_SUMMARY = "Patient Background Summary"
LABORATORY = "Laboratory Findings"
_DDX_PREFIX = re.compile(r"(?:Differential diagnoses|鉴别诊断)\s*[:：]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def case_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir())


def evidence_images(case_dir: Path) -> list[Path]:
    """Visual CE of a case; the evidence type of each image is its file name without suffix."""
    return sorted(p for p in case_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def image_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# ---------------------------------------------------------------------------
# Parsing and validation of model responses
# ---------------------------------------------------------------------------
def parse_json_object(text: str) -> dict:
    """Parse the JSON object in a response, tolerating code fences or surrounding prose."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in response")
    return json.loads(text[start : end + 1])


def parse_extraction(text: str) -> dict[str, str]:
    """A flat object of strings with the required keys "Case ID" and "Modality"."""
    obj = parse_json_object(text)
    missing = [key for key in ("Case ID", "Modality") if key not in obj]
    if missing:
        raise ValueError(f"missing required keys {missing}")
    if not all(isinstance(value, str) for value in obj.values()):
        raise ValueError("expected a flat JSON object of strings")
    return obj


def parse_summary(text: str, sections: list[str], has_background: bool) -> dict[str, str]:
    """The background summary and one ``"<section> Summary"`` per findings section."""
    obj = {key.strip("<> "): value for key, value in parse_json_object(text).items()}
    required = [BACKGROUND_SUMMARY] if has_background else []
    required += [f"{section} Summary" for section in sections]
    missing = [key for key in required if not (isinstance(obj.get(key), str) and obj[key].strip())]
    if missing:
        raise ValueError(f"missing summaries {missing}")
    return {key: obj[key].strip() for key in required}


def parse_differential(text: str) -> str:
    """The comma-separated diagnoses after the "Differential diagnoses:" prefix of the DDx task."""
    match = _DDX_PREFIX.search(text)
    if match is None:
        raise ValueError("no 'Differential diagnoses:' sentence in response")
    diagnoses = text[match.end() :].strip().rstrip(".。").strip()
    if not diagnoses:
        raise ValueError("empty differential diagnosis")
    return diagnoses


def parse_distractors(text: str) -> dict:
    """``{"ground_truth": str, "distractors": [str, str, str]}`` with four distinct options."""
    obj = parse_json_object(text)
    truth, distractors = obj.get("ground_truth"), obj.get("distractors")
    if not (isinstance(truth, str) and truth.strip()):
        raise ValueError("missing ground_truth")
    if not (
        isinstance(distractors, list)
        and len(distractors) == 3
        and all(isinstance(d, str) and d.strip() for d in distractors)
    ):
        raise ValueError("expected exactly three distractors")
    options = [truth.strip()] + [d.strip() for d in distractors]
    if len({option.casefold() for option in options}) != len(options):
        raise ValueError("ground truth and distractors are not distinct")
    return {"ground_truth": options[0], "distractors": options[1:]}


def ask(client, model: str, user_input, parse: Callable[[str], Any], instructions: str | None = None):
    """Query the model until ``parse`` accepts its response, at most ``MAX_ATTEMPTS`` times."""
    extra = {"instructions": instructions} if instructions else {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = client.responses.create(model=model, input=user_input, **extra).output_text
        try:
            return parse(text)
        except ValueError as err:
            logger.warning("invalid response (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, err)
    raise ValueError(f"no valid response after {MAX_ATTEMPTS} attempts")


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def extract(case_dir: Path, client, model: str) -> dict:
    """Appendix A.2, extraction: verbatim textual CE and clinicians' interpretations per CE type."""
    prompt = build_extraction_prompt(
        case_id=case_dir.name,
        background=read_text(case_dir / "background.txt"),
        caption=read_text(case_dir / "caption.txt"),
    )
    return ask(client, model, prompt, parse_extraction)


def summarize(case_dir: Path, client, model: str) -> dict:
    """Appendix A.2, summarization: one cohesive summary per findings section."""
    case = read_json(case_dir / "case.json")
    background = case.get(BACKGROUND, "").strip()
    findings = {key: value for key, value in case.items() if key.endswith("Findings") and value.strip()}
    prompt = build_summarization_prompt(case_dir.name, case["Modality"], background, findings)
    summary = ask(client, model, prompt, lambda text: parse_summary(text, list(findings), bool(background)))
    return {"Case ID": case_dir.name, "Modality": case["Modality"], **summary}


def differential(case_dir: Path, client, model: str, language: str) -> dict:
    """Section 3.2: the GPT-5 differential list the distractors are drawn from.

    GPT-5 solves the DDx task of the benchmark: the visual CE as images, followed by
    the patient background summary and the DDx question.
    """
    summary = read_json(case_dir / "summary.json")
    images = evidence_images(case_dir)
    history = history_or_placeholder(summary.get(BACKGROUND_SUMMARY, ""), language)
    context = build_case_context(history, [image.stem for image in images], language)
    content = [{"type": "input_image", "image_url": image_url(image)} for image in images]
    content.append({"type": "input_text", "text": build_ddx_prompt(context, language)})
    diagnoses = ask(
        client,
        model,
        [{"role": "user", "content": content}],
        parse_differential,
        instructions=SYSTEM_PROMPTS[language]["ddx"],
    )
    return {"differential_diagnoses": diagnoses}


def distractors(case_dir: Path, client, model: str) -> dict:
    """Appendix A.2, distractor generation from the case summary and the GPT-5 differential."""
    summary = read_json(case_dir / "summary.json")
    findings = {
        key.removesuffix(" Summary"): value
        for key, value in summary.items()
        if key.endswith("Findings Summary")
    }
    imaging = "\n\n".join(f"{key}:\n{value}" for key, value in findings.items() if key != LABORATORY)
    prompt = build_distractor_prompt(
        history=summary.get(BACKGROUND_SUMMARY) or "No patient history available.",
        imaging=imaging or "No imaging findings available.",
        labs=findings.get(LABORATORY) or "No laboratory findings available.",
        ground_truth=read_text(case_dir / "final_diagnosis.txt"),
        differential=read_json(case_dir / "differential.json")["differential_diagnoses"],
    )
    return ask(client, model, prompt, parse_distractors)


class Step(NamedTuple):
    """A GPT-5 step: the files of a case folder it reads and the file it writes."""

    run: Callable[..., dict]
    inputs: tuple[str, ...]
    output: str


STEPS = {
    "extract": Step(extract, ("background.txt",), "case.json"),
    "summarize": Step(summarize, ("case.json",), "summary.json"),
    "differential": Step(differential, ("summary.json",), "differential.json"),
    "distractors": Step(
        distractors, ("summary.json", "differential.json", "final_diagnosis.txt"), "distractors.json"
    ),
}


def run_step(name: str, cases_dir: Path, **options) -> None:
    """Run one GPT-5 step on every case that has its inputs and lacks its output."""
    from openai import OpenAI

    step, client = STEPS[name], OpenAI()
    done = failed = 0
    for case_dir in case_dirs(cases_dir):
        if (case_dir / step.output).exists():
            continue
        missing = [f for f in step.inputs if not (case_dir / f).exists()]
        if missing:
            logger.warning("%s: skipped, missing %s", case_dir.name, ", ".join(missing))
            continue
        try:
            write_json(case_dir / step.output, step.run(case_dir, client, **options))
            done += 1
        except ValueError as err:
            logger.error("%s: %s", case_dir.name, err)
            failed += 1
    logger.info("%s: wrote %d %s file(s), %d failed", name, done, step.output, failed)


# ---------------------------------------------------------------------------
# MCQ assembly
# ---------------------------------------------------------------------------
def balanced_positions(n: int, seed: int) -> list[int]:
    """Answer positions 0-3 for ``n`` questions, each used ``n // 4`` or ``n // 4 + 1`` times."""
    positions = sorted(i % len(OPTION_LETTERS) for i in range(n))
    random.Random(seed).shuffle(positions)
    return positions


def make_mcq(
    case_id: str, final_diagnosis: str, ground_truth: str, distractors: list[str], position: int
) -> dict:
    """A 4-option question with the ground truth at ``position`` and the distractors in order."""
    options = list(distractors)
    options.insert(position, ground_truth)
    return {
        "case_id": case_id,
        "final_diagnosis": final_diagnosis,
        "options": dict(zip(OPTION_LETTERS, options, strict=True)),
        "answer": OPTION_LETTERS[position],
    }


def assemble(cases_dir: Path, seed: int = 42) -> list[dict]:
    """Build the FDx MCQs: the normalized final diagnosis and its three distractors."""
    ready = [d for d in case_dirs(cases_dir) if (d / "distractors.json").exists()]
    positions = balanced_positions(len(ready), seed)
    mcqs = []
    for case_dir, position in zip(ready, positions, strict=True):
        generated = read_json(case_dir / "distractors.json")
        final_diagnosis = read_text(case_dir / "final_diagnosis.txt")
        truth, wrong = generated["ground_truth"], generated["distractors"]
        mcqs.append(make_mcq(case_dir.name, final_diagnosis, truth, wrong, position))
    return mcqs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.construction.pipeline",
        description="Construct MEDSYN cases and FDx MCQs (Section 3).",
    )
    steps = parser.add_subparsers(dest="step", required=True)
    for name, help_text in (
        ("extract", "extract textual CE and expert interpretations (Appendix A.2)"),
        ("summarize", "summarize the patient background and each findings section (Appendix A.2)"),
        ("differential", "generate the GPT-5 differential diagnosis (Section 3.2)"),
        ("distractors", "normalize the final diagnosis and select distractors (Appendix A.2)"),
    ):
        sub = steps.add_parser(name, help=help_text)
        sub.add_argument("cases_dir", type=Path, help="directory with one folder per raw case")
        sub.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model (default: %(default)s)")
        if name == "differential":
            sub.add_argument("--language", choices=LANGUAGES, default="en", help="language of the cases")
    sub = steps.add_parser("assemble", help="assemble the 4-option MCQs (Section 3.2)")
    sub.add_argument("cases_dir", type=Path, help="directory with one folder per raw case")
    sub.add_argument("--output", type=Path, default=Path("mcq.jsonl"), help="output JSON Lines file")
    sub.add_argument("--seed", type=int, default=42, help="seed of the answer positions")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.step == "assemble":
        mcqs = assemble(args.cases_dir, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for mcq in mcqs:
                f.write(json.dumps(mcq, ensure_ascii=False) + "\n")
        logger.info("assemble: wrote %d MCQs to %s", len(mcqs), args.output)
        return
    options = {"language": args.language} if args.step == "differential" else {}
    run_step(args.step, args.cases_dir, model=args.model, **options)


if __name__ == "__main__":
    main()
