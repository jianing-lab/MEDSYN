"""GPT-5 as an automated judge for open-ended diagnosis (Section 3.2, Appendix B.1).

Following the evaluation framework of Kanjee et al. (2023), GPT-5 compares a model's open-ended
answer with the final confirmed diagnosis of the case and grades it with the prompts of Appendix B.1:

* ``ddx``: differential diagnosis lists, 0-5 scale (levels 5, 4, 3, 2, 0); a score >= 4 counts as
  coverage of the final diagnosis (Table 2, Table 8, Figure 10).
* ``open_fdx``: open-ended final diagnoses (Appendix B.4), levels 5-1 (Table 9, Figure 11).

The judge reads the generations ``<output-dir>/<task>/<setting>/<model>.jsonl`` and writes one
record per case to ``<model>.judge.jsonl`` in the same folder::

    {"case_id": ..., "language": ..., "score": 4, "rationale": ..., "judge_model": "gpt-5"}

The judge sees the answer without the lead-in requested by the generation prompts (e.g.
"Differential diagnoses:"); an empty answer is scored 0 without querying the judge. Runs are
resumable: cases that already have a score are skipped, and cases whose judgement failed are
judged again.

Example::

    export OPENAI_API_KEY=...
    python -m medsyn.judge --task ddx --model GPT-5.2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI, OpenAIError
from tqdm import tqdm

from .constants import DEFAULT_DATASET
from .parsing import strip_ddx_prefix, strip_open_fdx_prefix

# ---------------------------------------------------------------------------
# Judge prompts (Appendix B.1)
# ---------------------------------------------------------------------------
DDX_JUDGE_PROMPT = (
    "You are an expert clinician and expert exam-grader. You are grading the quality of the "
    "differential diagnosis list for a clinical case.\n"
    "\n"
    "Inputs\n"
    "1) Final confirmed diagnosis: {ground_truth}\n"
    "2) Differential diagnoses: {differential_list}\n"
    "\n"
    "Task\n"
    "Using medical knowledge, compare the differential diagnoses with the final\n"
    "diagnosis and assign a quality score on a 0--5 scale.\n"
    "\n"
    "Scoring rules\n"
    "5: The actual diagnosis appears explicitly in the differential.\n"
    "4: A very close diagnosis is suggested (near-miss, closely adjacent).\n"
    "3: A closely related diagnosis is suggested that could meaningfully help\n"
    "   workup/management, but is not close in name.\n"
    "2: A somewhat related diagnosis is suggested but is unlikely to be\n"
    "   helpful for reaching the target.\n"
    "0: No suggestions are close or clinically related to the target.\n"
    "\n"
    "Output format\n"
    "Score: X\n"
    "Rationale: <one sentence>"
)

FDX_JUDGE_PROMPT = (
    "You are an expert clinician and expert exam-grader. You are grading the quality of the "
    "final diagnosis for a clinical case.\n"
    "\n"
    "Inputs\n"
    "1) Final confirmed diagnosis: {ground_truth}\n"
    "2) Generated diagnosis: {diagnosis}\n"
    "\n"
    "Task\n"
    "Using medical knowledge, compare the generated diagnoses with the final confirmed diagnosis "
    "and assign a quality score on a 0--5 scale.\n"
    "\n"
    "Scoring rules:\n"
    "5: Exact match to the final diagnosis.\n"
    "4: Very close diagnosis but not exact.\n"
    "3: Closely related and plausibly helpful for reaching the final diagnosis\n"
    "   (same disease family/syndrome; overlapping pathophysiology).\n"
    "2: Related but unlikely to be clinically helpful (broad category or\n"
    "   distant relative).\n"
    "1: Unrelated to the final confirmed diagnosis.\n"
    "\n"
    "Output format\n"
    "Score: X\n"
    "Rationale: <one sentence>"
)

TASKS = ("ddx", "open_fdx")
JUDGE_SUFFIX = ".judge.jsonl"
MAX_OUTPUT_TOKENS = 4096
MAX_ATTEMPTS = 5

# The judge sees the answer without the lead-in requested by the generation prompts
# ("Differential diagnoses: ...", "Most likely diagnosis: ...").
_ANSWER = {"ddx": strip_ddx_prefix, "open_fdx": strip_open_fdx_prefix}
_SCORE = re.compile(r"score\s*[:：]\s*(\d+)", re.IGNORECASE)
_RATIONALE = re.compile(r"rationale\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL)


def build_judge_prompt(task: str, ground_truth: str, prediction: str) -> str:
    """Fill the Appendix B.1 prompt of ``task`` with the ground truth and the model's answer."""
    if task == "ddx":
        return DDX_JUDGE_PROMPT.format(ground_truth=ground_truth, differential_list=prediction)
    if task == "open_fdx":
        return FDX_JUDGE_PROMPT.format(ground_truth=ground_truth, diagnosis=prediction)
    raise ValueError(f"task must be one of {TASKS}, got {task!r}")


def parse_judgement(reply: str) -> tuple[int | None, str | None]:
    """Read ``Score: X`` and ``Rationale: ...`` from a judge reply; the score is None if invalid."""
    text = reply.replace("*", "")
    score = _SCORE.search(text)
    rationale = _RATIONALE.search(text)
    value = int(score.group(1)) if score else None
    if value is not None and not 0 <= value <= 5:
        value = None
    return value, rationale.group(1).strip() if rationale else None


def judge_case(
    client: OpenAI,
    task: str,
    ground_truth: str,
    response: str | None,
    judge_model: str = "gpt-5",
    reasoning_effort: str = "low",
) -> tuple[int | None, str | None]:
    """Score one answer; returns ``(score, rationale)``, with ``score=None`` if the judge kept failing.

    API errors and replies without a valid score are retried with exponential backoff.
    """
    prediction = _ANSWER[task](response or "")
    if not prediction:
        return 0, "No diagnosis was given."
    prompt = build_judge_prompt(task, ground_truth, prediction)
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            reply = client.responses.create(
                model=judge_model,
                input=[{"role": "user", "content": prompt}],
                reasoning={"effort": reasoning_effort},
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
        except OpenAIError as exc:
            error = str(exc)
            continue
        score, rationale = parse_judgement(reply.output_text or "")
        if score is not None:
            return score, rationale
        error = f"no valid score in reply {reply.output_text!r:.200}"
    print(f"warning: judgement failed after {MAX_ATTEMPTS} attempts: {error}", file=sys.stderr)
    return None, None


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def prediction_path(output_dir: str | Path, task: str, setting: str, model: str) -> Path:
    return Path(output_dir) / task / setting / f"{model}.jsonl"


def judge_path(output_dir: str | Path, task: str, setting: str, model: str) -> Path:
    return Path(output_dir) / task / setting / f"{model}{JUDGE_SUFFIX}"


def read_jsonl(path: str | Path) -> dict[str, dict]:
    """Records of a JSON Lines file keyed by case id (the last record of a case wins)."""
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {record["case_id"]: record for record in records}


def load_ground_truths(dataset: str = DEFAULT_DATASET) -> dict[str, str]:
    """Final confirmed diagnosis of every benchmark case, keyed by case id (images are not loaded)."""
    from datasets import load_dataset

    table = load_dataset(dataset, "default", split="test").select_columns(["case_id", "final_diagnosis"])
    return dict(zip(table["case_id"], table["final_diagnosis"]))


def judge_file(
    client: OpenAI,
    task: str,
    predictions: Path,
    output: Path,
    ground_truths: dict[str, str],
    judge_model: str = "gpt-5",
    reasoning_effort: str = "low",
    workers: int = 8,
) -> None:
    """Judge every generation in ``predictions`` that has no score in ``output`` yet."""
    done = read_jsonl(output) if output.exists() else {}
    pending = [r for cid, r in read_jsonl(predictions).items() if done.get(cid, {}).get("score") is None]

    def run(record: dict) -> dict:
        ground_truth = ground_truths[record["case_id"]]
        score, rationale = judge_case(
            client, task, ground_truth, record.get("response"), judge_model, reasoning_effort
        )
        return {
            "case_id": record["case_id"],
            "language": record["language"],
            "score": score,
            "rationale": rationale,
            "judge_model": judge_model,
        }

    with output.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run, record) for record in pending]
        for future in tqdm(as_completed(futures), total=len(futures), desc=output.name):
            f.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
            f.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.judge", description="Score open-ended diagnoses with GPT-5 (Appendix B.1)."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, help="evaluated model (file name of its generations)")
    parser.add_argument("--setting", default="image", help="input setting of the generations")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--judge-model", default="gpt-5")
    parser.add_argument("--reasoning-effort", default="low", choices=("minimal", "low", "medium", "high"))
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--workers", type=int, default=8, help="concurrent judge requests")
    args = parser.parse_args(argv)

    predictions = prediction_path(args.output_dir, args.task, args.setting, args.model)
    if not predictions.exists():
        parser.error(f"no generations found at {predictions}")
    output = judge_path(args.output_dir, args.task, args.setting, args.model)
    judge_file(
        OpenAI(),
        args.task,
        predictions,
        output,
        load_ground_truths(args.dataset),
        args.judge_model,
        args.reasoning_effort,
        args.workers,
    )
    scores = [r["score"] for r in read_jsonl(output).values()]
    failed = sum(score is None for score in scores)
    print(f"{output}: {len(scores) - failed} cases scored, {failed} failed")


if __name__ == "__main__":
    main()
