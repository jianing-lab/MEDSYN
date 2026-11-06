"""Physician evaluation (Appendix C, Figure 16).

``build`` writes the evaluation interface as a single self-contained HTML file that runs
in any browser without Internet access (Appendix C.2). It opens with the participant
briefing (Appendix E.3.1, E.3.3) and two practice cases drawn from the benchmark but
excluded from the evaluated set. For every case it shows the clinical history and the
diagnostic investigations; the physician first enters a ranked differential diagnosis
(Task 2), then reveals the multiple-choice question and selects the final diagnosis, and
may flag the case as ambiguous (Task 3). Responses are saved automatically in the browser
and exported to CSV. The page contains no answer key.

``score`` converts the exported CSV into model outputs (``outputs/<task>/image/Physician.jsonl``),
so that FDx accuracy and, with the GPT-5 judge, DDx coverage are computed as for the models::

    python -m medsyn.human_eval build --subset en --output human_eval.html
    python -m medsyn.human_eval score --responses responses.csv --output-dir outputs
    python -m medsyn.judge --task ddx --model Physician
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from .constants import DEFAULT_DATASET, LANGUAGES, OPTION_LETTERS
from .data import Case, load_cases
from .prompts import history_or_placeholder

MODEL_NAME = "Physician"
SETTING = "image"
N_PRACTICE = 2
MAX_IMAGE_SIDE = 1000
JPEG_QUALITY = 85

# Columns of the CSV exported by the interface.
CSV_FIELDS = (
    "case_id",
    "differential_diagnosis",
    "selected_option",
    "ambiguity_flag",
    "ambiguity_note",
    "opened_at",
    "revealed_at",
    "answered_at",
)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def select_cases(cases: Sequence[Case], n_cases: int | None, seed: int) -> tuple[list[Case], list[Case]]:
    """Draw the practice cases and the evaluated cases (in presentation order) without overlap."""
    if len(cases) <= N_PRACTICE:
        raise ValueError(f"Need more than {N_PRACTICE} cases, got {len(cases)}")
    order = list(cases)
    random.Random(seed).shuffle(order)
    practice, evaluated = order[:N_PRACTICE], order[N_PRACTICE:]
    return practice, evaluated if n_cases is None else evaluated[:n_cases]


def encode_image(path: str | Path) -> str:
    """JPEG data URI of an image whose longer side is at most ``MAX_IMAGE_SIDE`` pixels."""
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    rgba.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", rgba.size, "white")
    flat.paste(rgba, mask=rgba.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def case_payload(case: Case) -> dict:
    """What the interface shows of a case: history, labelled images and options (no answer)."""
    return {
        "id": case.case_id,
        "language": case.language,
        "history": history_or_placeholder(case.history, case.language),
        "evidence": [
            {"type": etype, "src": encode_image(path)}
            for etype, path in zip(case.evidence_types, case.image_paths, strict=True)
        ],
        "options": {letter: case.options[letter] for letter in OPTION_LETTERS},
    }


def json_script(obj: dict, attributes: str) -> str:
    # Escaping "<" keeps the JSON inert inside the <script> element.
    data = json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")
    return f'<script type="application/json" {attributes}>{data}</script>'


def build_html(practice: Sequence[Case], cases: Sequence[Case]) -> str:
    """The interface page. Each case is a separate JSON block, decoded only when it is shown."""
    practice_ids, case_ids = [c.case_id for c in practice], [c.case_id for c in cases]
    study = {
        "id": hashlib.sha256(" ".join(practice_ids + ["|"] + case_ids).encode("utf-8")).hexdigest()[:12],
        "fields": list(CSV_FIELDS),
        "practice": practice_ids,
        "cases": case_ids,
    }
    blocks = [json_script(case_payload(c), 'class="case-data"') for c in (*practice, *cases)]
    page = PAGE.replace("__STUDY__", json_script(study, 'id="study"'), 1)
    return page.replace("__CASES__", "\n".join(blocks), 1)


def build(subset: str, n_cases: int | None, seed: int, output: Path, dataset: str) -> None:
    practice, cases = select_cases(load_cases(subset, dataset=dataset), n_cases, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_html(practice, cases), encoding="utf-8")
    print(f"Wrote {output} ({len(practice)} practice + {len(cases)} evaluated cases)")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def read_responses(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(CSV_FIELDS[:3]) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks the column(s) {sorted(missing)}")
        return list(reader)


def format_ddx(text: str) -> str:
    """A physician's differential in the response format of the DDx task."""
    diagnoses = [d.strip() for d in re.split(r"[,\n]", text) if d.strip()]
    return "Differential diagnoses: " + ", ".join(diagnoses)


def output_record(case: Case, task: str, response: str, **extra) -> dict:
    return {
        "case_id": case.case_id,
        "language": case.language,
        "model": MODEL_NAME,
        "task": task,
        "setting": SETTING,
        "response": response,
        **extra,
    }


def response_records(rows: Sequence[dict[str, str]], cases: dict[str, Case]) -> tuple[list[dict], list[dict]]:
    """FDx and DDx records of the evaluated cases; a task left unanswered has an empty response."""
    fdx, ddx = [], []
    for row in rows:
        case = cases[row["case_id"]]
        letter = row["selected_option"].strip().upper() or None
        if letter is not None and letter not in OPTION_LETTERS:
            raise ValueError(f"{case.case_id}: invalid option {letter!r}")
        extra = {"prediction": letter, "answer": case.answer, "correct": letter == case.answer}
        fdx.append(output_record(case, "fdx", letter or "", **extra))
        differential = row["differential_diagnosis"].strip()
        ddx.append(output_record(case, "ddx", format_ddx(differential) if differential else ""))
    return fdx, ddx


def write_jsonl(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def score(responses: Path, output_dir: Path, dataset: str) -> None:
    rows = read_responses(responses)
    cases = {c.case_id: c for c in load_cases("all", dataset=dataset, case_ids={r["case_id"] for r in rows})}
    fdx, ddx = response_records(rows, cases)
    for task, label, records in (("fdx", "FDx", fdx), ("ddx", "DDx", ddx)):
        path = output_dir / task / SETTING / f"{MODEL_NAME}.jsonl"
        write_jsonl(path, records)
        print(f"Wrote {len(records)} {label} responses to {path}")
    if fdx:
        accuracy = 100 * sum(r["correct"] for r in fdx) / len(fdx)
        print(f"FDx accuracy: {accuracy:.2f}% on {len(fdx)} evaluated cases")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.human_eval", description="Physician evaluation of MEDSYN (Appendix C)."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("build", help="build the offline evaluation interface (one HTML file)")
    p.add_argument("--subset", choices=(*LANGUAGES, "all"), default="en", help="benchmark subset")
    p.add_argument("--cases", type=int, default=None, help="number of evaluated cases (default: all)")
    p.add_argument("--seed", type=int, default=42, help="seed for drawing and ordering the cases")
    p.add_argument("--output", type=Path, default=Path("human_eval.html"), help="output HTML file")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Hub dataset id or local path")

    p = commands.add_parser("score", help="convert exported responses into model outputs")
    p.add_argument("--responses", type=Path, required=True, help="CSV exported by the interface")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"), help="root of the model outputs")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Hub dataset id or local path")

    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.subset, args.cases, args.seed, args.output, args.dataset)
    else:
        score(args.responses, args.output_dir, args.dataset)


# ---------------------------------------------------------------------------
# Interface page (HTML, CSS and JavaScript; no external resources)
# ---------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MEDSYN physician evaluation</title>
<style>
:root {
  --bg: #f3f5f8;
  --surface: #ffffff;
  --text: #1d2733;
  --muted: #566272;
  --border: #d5dbe3;
  --accent: #1d5fa7;
  --accent-soft: #e8f0fa;
  --focus: #f0a929;
  --history: #fff7ea;
  --history-edge: #e3962b;
  --history-title: #9a5200;
  --question: #eef7ef;
  --question-edge: #2e7d32;
  --question-title: #1d5a22;
  --practice: #fff1cc;
  --practice-text: #664500;
  --radius: 10px;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
h1 { font-size: 1.55rem; margin: 0 0 10px; }
h2 { font-size: 1.05rem; margin: 0 0 8px; }
h1:focus, h2:focus { outline: none; }
button {
  font: inherit;
  cursor: pointer;
  padding: 9px 18px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
}
button:hover { border-color: var(--accent); }
button:disabled { cursor: not-allowed; opacity: 0.55; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
textarea {
  width: 100%;
  font: inherit;
  padding: 10px 12px;
  border: 1px solid #b7c0cc;
  border-radius: 8px;
  resize: vertical;
}
textarea[readonly], textarea:disabled { background: #f1f3f6; color: var(--muted); }

.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 20px;
  padding: 10px 24px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}
.brand { font-weight: 650; margin-right: auto; }
.status { color: var(--muted); font-size: 0.9rem; }
.progress { display: flex; align-items: center; gap: 10px; color: var(--muted); font-size: 0.9rem; }
progress { width: 150px; height: 8px; border: 0; border-radius: 4px; background: #e2e7ee; appearance: none; }
progress::-webkit-progress-bar { background: #e2e7ee; border-radius: 4px; }
progress::-webkit-progress-value { background: var(--question-edge); border-radius: 4px; }
progress::-moz-progress-bar { background: var(--question-edge); border-radius: 4px; }

main { max-width: 1100px; margin: 24px auto 64px; padding: 0 24px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 28px 32px;
}
.card p, .card li { max-width: 72ch; }
.card li + li { margin-top: 6px; }
.lead { color: var(--muted); }
.actions { display: flex; gap: 12px; margin-top: 24px; }

.banner {
  margin-bottom: 14px;
  padding: 10px 16px;
  border: 1px solid #ecd28a;
  border-radius: var(--radius);
  background: var(--practice);
  color: var(--practice-text);
  font-weight: 600;
}
.case-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 16px;
  padding: 10px 16px;
  border-radius: var(--radius);
  background: #e3effb;
  color: #164f8c;
  font-weight: 600;
}
.case-head h1 { font-size: 1.05rem; margin: 0; }
.panel {
  margin-bottom: 16px;
  padding: 18px 22px;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface);
}
.panel.history {
  background: var(--history);
  border-color: #f0d7b0;
  border-left: 4px solid var(--history-edge);
}
.panel.history h2 { color: var(--history-title); }
#history { margin: 0; white-space: pre-wrap; }
.evidence { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }
figure {
  display: flex;
  flex-direction: column;
  margin: 0;
  overflow: hidden;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #fff;
}
.thumb {
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: #fafbfc;
  cursor: zoom-in;
}
.thumb img { display: block; width: 100%; height: 260px; object-fit: contain; }
figcaption {
  padding: 8px 12px;
  border-top: 1px solid var(--border);
  background: #f5f7f9;
  font-weight: 600;
  font-size: 0.92rem;
}
.hint { margin: 6px 0 0; color: var(--muted); font-size: 0.9rem; }
.reveal-area { margin-bottom: 16px; }
.reveal {
  display: block;
  width: 100%;
  padding: 22px;
  border: 2px dashed #9db5d3;
  border-radius: var(--radius);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}
.panel.question {
  background: var(--question);
  border-color: #cde5cf;
  border-left: 4px solid var(--question-edge);
}
fieldset { margin: 0; padding: 0; border: 0; }
legend { padding: 0; margin-bottom: 4px; color: var(--question-title); font-size: 1.05rem; font-weight: 650; }
.option {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  margin-top: 8px;
  padding: 11px 14px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #fff;
  cursor: pointer;
}
.option:hover { border-color: var(--question-edge); }
.option input { margin: 0.3em 0 0; accent-color: var(--question-edge); }
.option.selected {
  background: var(--question-edge);
  border-color: var(--question-edge);
  color: #fff;
  font-weight: 600;
}
.option.selected input { accent-color: #fff; }
.letter { min-width: 1.4em; font-weight: 700; }
.check { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 10px; cursor: pointer; }
.check input { margin-top: 0.35em; }
.field-label { display: block; margin-bottom: 4px; font-size: 0.92rem; color: var(--muted); }
.nav {
  display: flex;
  justify-content: space-between;
  margin-top: 8px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
}
#finish-missing { display: flex; flex-wrap: wrap; gap: 8px; padding: 0; list-style: none; }
#finish-missing li { margin: 0; }

dialog {
  padding: 0;
  border: 0;
  border-radius: var(--radius);
  background: #121417;
  color: #fff;
  max-width: 96vw;
}
dialog::backdrop { background: rgba(8, 12, 18, 0.78); }
.viewer-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 8px 12px;
}
#viewer-image { display: block; max-width: 96vw; max-height: calc(96vh - 56px); margin: 0 auto; }

@media (max-width: 640px) {
  .topbar, main { padding-left: 16px; padding-right: 16px; }
  .card { padding: 20px; }
}
</style>
</head>
<body>
<header class="topbar">
  <span class="brand">MEDSYN physician evaluation</span>
  <span class="progress"><span id="progress-text" aria-live="polite"></span>
    <progress id="progress-bar" value="0" max="1" aria-label="Evaluated cases completed"></progress></span>
  <span id="save-status" class="status" aria-live="polite"></span>
  <button type="button" data-export>Export responses (CSV)</button>
</header>

<main>
<section class="screen card" data-screen="intro" aria-labelledby="intro-title">
  <h1 id="intro-title" tabindex="-1">Physician evaluation</h1>
  <p class="lead">Thank you for participating in our study. Please read the following before you begin.</p>
  <h2>Before you begin</h2>
  <ul>
    <li><strong>Voluntary participation.</strong> You may stop at any time without penalty.</li>
    <li><strong>Confidentiality.</strong> All materials are anonymized and exclude personally identifiable and
      protected health information. Your responses are kept confidential.</li>
    <li><strong>Potential discomfort.</strong> Some cases contain clinical images or descriptions that may be
      uncomfortable. You may skip any case or stop at any time.</li>
    <li><strong>Questions.</strong> If you have questions or concerns, please contact the study
      organizers.</li>
  </ul>
  <h2>Your tasks</h2>
  <ol>
    <li><strong>Interface familiarization.</strong> Two practice cases introduce the interface and how the
      clinical evidence is presented. They are for practice only and are not included in the evaluation.</li>
    <li><strong>Differential and final diagnosis.</strong> Review the clinical history and all diagnostic
      investigations. First enter a differential diagnosis ranked from most to least likely, separated by
      commas. Then reveal the multiple-choice question and select the single option most strongly supported by
      all of the evidence considered together.</li>
    <li><strong>Ambiguity flag.</strong> If a case is particularly ambiguous or the evidence is insufficient
      for a confident decision, flag it and briefly explain why (e.g., missing key tests, low-quality images
      or multiple plausible diagnoses).</li>
  </ol>
  <p>The evaluation comprises <strong id="n-cases"></strong> cases. Your responses are saved automatically in
    this browser. When you have finished, select <em>Export responses (CSV)</em> and return the file to the
    study organizers.</p>
  <div class="actions">
    <button type="button" class="primary" data-nav="next">Start practice cases</button>
  </div>
</section>

<section class="screen card" data-screen="ready" aria-labelledby="ready-title" hidden>
  <h1 id="ready-title" tabindex="-1">Practice complete</h1>
  <p>The evaluation cases begin now. From here on, your responses are recorded.</p>
  <div class="actions">
    <button type="button" data-nav="prev">Back to practice</button>
    <button type="button" class="primary" data-nav="next">Begin evaluation</button>
  </div>
</section>

<section class="screen" data-screen="case" hidden>
  <p id="practice-banner" class="banner">Practice case: not included in the evaluation</p>
  <div class="case-head">
    <h1 id="case-title" tabindex="-1"></h1>
    <span id="case-id"></span>
  </div>
  <div id="case-content">
    <section class="panel history" aria-labelledby="history-title">
      <h2 id="history-title">Clinical History</h2>
      <p id="history"></p>
    </section>
    <section class="panel" aria-labelledby="evidence-title">
      <h2 id="evidence-title">Diagnostic Investigations</h2>
      <div id="evidence" class="evidence"></div>
    </section>
    <section class="panel" aria-labelledby="ddx-title">
      <h2 id="ddx-title">Differential diagnosis</h2>
      <label class="field-label" for="ddx">Enter all plausible diagnoses, ranked from most to least likely and
        separated by commas.</label>
      <textarea id="ddx" rows="3"></textarea>
      <p id="ddx-locked" class="hint">The differential diagnosis is locked once the question is revealed.</p>
    </section>
    <div id="reveal-area" class="reveal-area">
      <button type="button" id="reveal" class="reveal" aria-describedby="reveal-hint">
        Click to reveal the final-diagnosis question</button>
      <p id="reveal-hint" class="hint">Enter your differential diagnosis first.</p>
    </div>
    <section id="fdx" class="panel question">
      <fieldset>
        <legend id="fdx-question">Based on this evidence, what is the most likely diagnosis?</legend>
        <div id="options"></div>
      </fieldset>
    </section>
    <section class="panel" aria-labelledby="flag-title">
      <h2 id="flag-title">Ambiguity flag</h2>
      <label class="check"><input type="checkbox" id="flag">
        <span>This case is particularly ambiguous, or the evidence is insufficient for a confident
          decision.</span>
      </label>
      <label class="field-label" for="flag-note">Brief explanation</label>
      <textarea id="flag-note" rows="2"
        placeholder="e.g., missing key tests, low-quality images, multiple plausible diagnoses"></textarea>
    </section>
  </div>
  <nav class="nav" aria-label="Case navigation">
    <button type="button" data-nav="prev">&larr; Previous</button>
    <button type="button" class="primary" data-nav="next">Next &rarr;</button>
  </nav>
</section>

<section class="screen card" data-screen="finish" aria-labelledby="finish-title" hidden>
  <h1 id="finish-title" tabindex="-1">End of the evaluation</h1>
  <p id="finish-summary"></p>
  <ul id="finish-missing"></ul>
  <div class="actions">
    <button type="button" data-nav="prev">&larr; Previous</button>
    <button type="button" class="primary" data-export>Export responses (CSV)</button>
  </div>
</section>
</main>

<dialog id="viewer" aria-labelledby="viewer-title">
  <div class="viewer-bar"><strong id="viewer-title"></strong>
    <button type="button" id="viewer-close">Close</button></div>
  <img id="viewer-image" alt="">
</dialog>

__STUDY__
__CASES__
<script>
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const study = JSON.parse($("study").textContent);
  const storageKey = "medsyn-human-eval:" + study.id;
  const caseBlocks = document.querySelectorAll("script.case-data");

  const steps = [{ kind: "intro" }];
  study.practice.forEach((id, i) => steps.push({ kind: "case", practice: true, index: i, id, block: i }));
  steps.push({ kind: "ready" });
  const firstCaseStep = steps.length;
  study.cases.forEach((id, i) => {
    steps.push({ kind: "case", practice: false, index: i, id, block: study.practice.length + i });
  });
  steps.push({ kind: "finish" });

  const state = restore();

  function restore() {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey));
      if (saved && saved.responses) return saved;
    } catch (err) {
      // Browser storage unavailable: start without saved responses.
    }
    return { step: 0, responses: {} };
  }

  function persist() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(state));
      $("save-status").textContent = "Saved in this browser";
    } catch (err) {
      $("save-status").textContent = "Automatic saving unavailable: please export regularly";
    }
  }

  const now = () => new Date().toISOString();

  function response(id) {
    if (!state.responses[id]) {
      state.responses[id] = {
        ddx: "", option: "", flag: false, note: "", opened_at: "", revealed_at: "", answered_at: "",
      };
    }
    return state.responses[id];
  }

  const current = () => response(steps[state.step].id);
  const answered = (id) => Boolean((state.responses[id] || {}).option);
  const completed = () => study.cases.filter(answered).length;

  function go(index) {
    state.step = Math.max(0, Math.min(index, steps.length - 1));
    persist();
    render();
    window.scrollTo(0, 0);
    document.querySelector(".screen:not([hidden]) h1").focus();
  }

  function render() {
    const step = steps[state.step];
    for (const screen of document.querySelectorAll(".screen")) {
      screen.hidden = screen.dataset.screen !== step.kind;
    }
    updateProgress();
    if (step.kind === "case") renderCase(step);
    if (step.kind === "finish") renderFinish();
  }

  function updateProgress() {
    const done = completed();
    $("progress-text").textContent = `${done} of ${study.cases.length} cases completed`;
    $("progress-bar").max = study.cases.length;
    $("progress-bar").value = done;
  }

  function renderCase(step) {
    const c = JSON.parse(caseBlocks[step.block].textContent);
    const r = response(c.id);
    if (!r.opened_at) {
      r.opened_at = now();
      persist();
    }
    $("practice-banner").hidden = !step.practice;
    $("case-title").textContent = step.practice
      ? `Practice case ${step.index + 1} of ${study.practice.length}`
      : `Case ${step.index + 1} of ${study.cases.length}`;
    $("case-id").textContent = `Case ID: ${c.id}`;
    $("case-content").lang = c.language;
    $("history").textContent = c.history;
    $("evidence").replaceChildren(...c.evidence.map((e, k) => evidenceFigure(e, k, c.evidence.length)));
    $("ddx").value = r.ddx;
    $("options").replaceChildren(...Object.entries(c.options).map(([letter, text]) => option(letter, text)));
    $("flag").checked = r.flag;
    $("flag-note").value = r.note;
    $("flag-note").disabled = !r.flag;
    renderTasks(r);
  }

  function renderTasks(r) {
    const revealed = Boolean(r.revealed_at);
    const hasDdx = Boolean(r.ddx.trim());
    $("ddx").readOnly = revealed;
    $("ddx-locked").hidden = !revealed;
    $("reveal-area").hidden = revealed;
    $("reveal").disabled = !hasDdx;
    $("reveal-hint").hidden = hasDdx;
    $("fdx").hidden = !revealed;
    for (const label of $("options").children) {
      const input = label.querySelector("input");
      input.checked = input.value === r.option;
      label.classList.toggle("selected", input.checked);
    }
  }

  function evidenceFigure(evidence, k, n) {
    const description = `${evidence.type} (investigation ${k + 1} of ${n})`;
    const image = document.createElement("img");
    image.src = evidence.src;
    image.alt = description;
    const thumb = document.createElement("button");
    thumb.type = "button";
    thumb.className = "thumb";
    thumb.title = "Enlarge";
    thumb.append(image);
    thumb.addEventListener("click", () => openViewer(evidence, description));
    const caption = document.createElement("figcaption");
    caption.textContent = evidence.type;
    const figure = document.createElement("figure");
    figure.append(thumb, caption);
    return figure;
  }

  function option(letter, text) {
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "fdx-option";
    input.value = letter;
    const key = document.createElement("span");
    key.className = "letter";
    key.textContent = `${letter}.`;
    const body = document.createElement("span");
    body.textContent = text;
    const label = document.createElement("label");
    label.className = "option";
    label.append(input, key, body);
    return label;
  }

  function renderFinish() {
    const missing = study.cases.map((id, i) => [id, i]).filter(([id]) => !answered(id));
    $("finish-summary").textContent = missing.length
      ? `${completed()} of ${study.cases.length} cases have a final diagnosis. ` +
        "You may return to the remaining cases below, or export your responses now."
      : `All ${study.cases.length} cases have a final diagnosis. ` +
        "Please export your responses and return the file to the study organizers.";
    $("finish-missing").replaceChildren(...missing.map(([, i]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `Case ${i + 1}`;
      button.addEventListener("click", () => go(firstCaseStep + i));
      const item = document.createElement("li");
      item.append(button);
      return item;
    }));
  }

  function openViewer(evidence, description) {
    $("viewer-title").textContent = evidence.type;
    $("viewer-image").src = evidence.src;
    $("viewer-image").alt = description;
    $("viewer").showModal();
  }

  function exportCsv() {
    const quote = (value) => `"${String(value).replace(/"/g, '""')}"`;
    const lines = [study.fields.map(quote).join(",")];
    for (const id of study.cases) {
      const r = state.responses[id] || {};
      const row = {
        case_id: id,
        differential_diagnosis: r.ddx || "",
        selected_option: r.option || "",
        ambiguity_flag: r.flag ? 1 : 0,
        ambiguity_note: r.flag ? r.note : "",
        opened_at: r.opened_at || "",
        revealed_at: r.revealed_at || "",
        answered_at: r.answered_at || "",
      };
      lines.push(study.fields.map((field) => quote(row[field])).join(","));
    }
    const blob = new Blob(["\ufeff" + lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `medsyn_human_eval_${now().slice(0, 10)}.csv`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  $("ddx").addEventListener("input", () => {
    const r = current();
    r.ddx = $("ddx").value;
    persist();
    renderTasks(r);
  });
  $("reveal").addEventListener("click", () => {
    const r = current();
    if (!r.ddx.trim()) return;
    r.revealed_at = now();
    persist();
    renderTasks(r);
    $("options").querySelector("input").focus();
  });
  $("options").addEventListener("change", (event) => {
    const r = current();
    r.option = event.target.value;
    r.answered_at = now();
    persist();
    renderTasks(r);
    updateProgress();
  });
  $("flag").addEventListener("change", () => {
    const r = current();
    r.flag = $("flag").checked;
    $("flag-note").disabled = !r.flag;
    persist();
    if (r.flag) $("flag-note").focus();
  });
  $("flag-note").addEventListener("input", () => {
    current().note = $("flag-note").value;
    persist();
  });
  document.addEventListener("click", (event) => {
    const nav = event.target.closest("[data-nav]");
    if (nav) go(state.step + (nav.dataset.nav === "next" ? 1 : -1));
    if (event.target.closest("[data-export]")) exportCsv();
  });
  $("viewer-close").addEventListener("click", () => $("viewer").close());
  $("viewer").addEventListener("click", (event) => {
    if (event.target === $("viewer")) $("viewer").close();
  });

  $("n-cases").textContent = study.cases.length;
  render();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
