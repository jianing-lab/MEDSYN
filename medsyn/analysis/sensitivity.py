"""Evidence Sensitivity (Section 4.3, Finding 2; Eq. 1 and 2; Tables 5, 12, 13; Figures 6, 13, 14, 15).

For a case with clinical evidence E = {e_1, ..., e_M}, the sensitivity to the visual CE type e_m is the
shift of the answer posterior over the FDx options when e_m is removed (Eq. 1)::

    S^(m) = JSD(p(y | E) || p(y | E \\ {e_m}))

It is measured with the visual CE given as raw images (S_image) and as expert-derived textual findings
(S_text). The cross-modal gap of a CE type is the normalised mean squared error relative to the
diagonal S_image = S_text over the cases i containing it (Eq. 2)::

    NMSE_{y=x} = sum_i (S_text,i - S_image,i)^2 / sum_i S_text,i^2

Answer posteriors on the English subset (one JSON line per case)::

    python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence image
    python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence text
    python -m medsyn.analysis.sensitivity compute --model Lingshu-7B --evidence image --prompt refined

Tables and figures::

    python -m medsyn.analysis.sensitivity analyze --runs-dir outputs/sensitivity --refined
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from tqdm import tqdm

from ..constants import ANALYSIS_MODELS, DEFAULT_DATASET, OPTION_LETTERS, PAPER_MODELS, SENSITIVITY_CE_TYPES
from ..data import Case, load_cases
from ..prompts import unique
from .common import case_history, encode, fdx_messages, load_model, run_name

EPS = 1e-8  # probability clipping in the JSD; guards the NMSE denominator
MIN_CE_TYPES = 2  # analysed cases contain at least two visual CE types
MIN_CASES = 3  # analysed CE types occur in at least three cases
MICROSCOPY = "Pathology"  # evidence type shown as "Microscopy" (prompt refinement, Table 13)

GREEN, BROWN = "#3B7D23", "#C04F15"  # S_image > S_text, S_image < S_text
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
S_TEXT, S_IMAGE = r"$S_{\mathrm{text}}$", r"$S_{\mathrm{image}}$"


# ---------------------------------------------------------------------------
# Answer posteriors
# ---------------------------------------------------------------------------
def letter_token_ids(tokenizer) -> list[int]:
    """Token id of every option letter (the first token of its encoding)."""
    return [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in OPTION_LETTERS]


def option_posterior(next_token_probs: torch.Tensor, letter_ids: list[int]) -> dict[str, float]:
    """Answer posterior: next-token probabilities of the option letters, renormalised over the options."""
    p = next_token_probs[letter_ids].double()
    return dict(zip(OPTION_LETTERS, (p / p.sum()).tolist()))


@torch.inference_mode()
def answer_posterior(model, processor, messages: list[dict], letter_ids: list[int]) -> dict[str, float]:
    """p(y | E), read from the next-token distribution at the generation position."""
    _, inputs = encode(processor, messages)
    logits = model(**inputs.to(model.device), use_cache=False, logits_to_keep=1).logits[0, -1]
    return option_posterior(torch.softmax(logits.float(), dim=-1), letter_ids)


def leave_one_out(case: Case) -> dict[str, Case]:
    """The evidence set E \\ {e_m} for every visual CE type e_m of a case."""
    types = case.evidence_types
    return {m: case.subset(i for i, t in enumerate(types) if t != m) for m in unique(types)}


def case_record(model, processor, case: Case, evidence: str, refined: bool, letter_ids: list[int]) -> dict:
    """Answer posteriors of a case for the full evidence set and every leave-one-out set."""
    history = case_history(case, "clinical")

    def posterior(evidence_set: Case) -> dict[str, float]:
        messages = fdx_messages(evidence_set, history, evidence, refined)
        return answer_posterior(model, processor, messages, letter_ids)

    return {
        "case_id": case.case_id,
        "evidence_types": case.evidence_types,
        "full": posterior(case),
        "leave_one_out": {m: posterior(rest) for m, rest in leave_one_out(case).items()},
    }


def read_run(path: Path) -> dict[str, dict]:
    """Case records of a run, keyed by case id."""
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {record["case_id"]: record for record in records}


def compute(args: argparse.Namespace) -> None:
    setting = args.evidence + ("_refined" if args.prompt == "refined" else "")
    path = Path(args.output_dir) / setting / f"{run_name(args.model)}.jsonl"
    done = read_run(path).keys() if path.exists() else set()
    cases = load_cases("en", dataset=args.dataset, limit=args.limit)
    cases = [case for case in cases if case.case_id not in done]

    model, processor = load_model(args.model, args.attn_implementation)
    letter_ids = letter_token_ids(processor.tokenizer)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for case in tqdm(cases, desc=f"{run_name(args.model)} [{setting}]"):
            record = case_record(model, processor, case, args.evidence, args.prompt == "refined", letter_ids)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# Sensitivity, NMSE and usage rates
# ---------------------------------------------------------------------------
def jsd(p, q, eps: float = EPS) -> float:
    """Jensen-Shannon divergence (natural log) between two distributions clipped at ``eps``."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0)
    q = np.clip(np.asarray(q, dtype=float), eps, 1.0)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def sensitivities(record: dict) -> dict[str, float]:
    """S^(m) (Eq. 1) for every visual CE type left out in a case record."""
    full = [record["full"][letter] for letter in OPTION_LETTERS]
    return {
        m: jsd(full, [posterior[letter] for letter in OPTION_LETTERS])
        for m, posterior in record["leave_one_out"].items()
    }


def paired_sensitivities(text_run: dict[str, dict], image_run: dict[str, dict]) -> dict[str, np.ndarray]:
    """(S_text, S_image) of every case, per CE type of Table 12, as arrays of shape (n, 2).

    Cases need at least ``MIN_CE_TYPES`` visual CE types; CE types with fewer than ``MIN_CASES``
    cases are left out.
    """
    pairs: dict[str, list[tuple[float, float]]] = {m: [] for m in SENSITIVITY_CE_TYPES}
    for case_id in sorted(text_run.keys() & image_run.keys()):
        if len(image_run[case_id]["evidence_types"]) < MIN_CE_TYPES:
            continue
        s_text, s_image = sensitivities(text_run[case_id]), sensitivities(image_run[case_id])
        for m, values in pairs.items():
            if m in s_text and m in s_image:
                values.append((s_text[m], s_image[m]))
    return {m: np.array(values) for m, values in pairs.items() if len(values) >= MIN_CASES}


def nmse(s_text: np.ndarray, s_image: np.ndarray) -> float:
    """Normalised mean squared error relative to the diagonal S_image = S_text (Eq. 2)."""
    return float(np.sum((s_text - s_image) ** 2) / (np.sum(s_text**2) + EPS))


def usage_rates(s_text: np.ndarray, s_image: np.ndarray) -> tuple[float, float]:
    """Percentage of cases with S_image > S_text and with S_image < S_text (ties count in neither)."""
    return 100 * float(np.mean(s_image > s_text)), 100 * float(np.mean(s_image < s_text))


def display_name(model: str) -> str:
    return PAPER_MODELS.get(model, model)


def nmse_table(pairs: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """NMSE per CE type (Table 12); the Average column is the NMSE of Table 5."""
    rows = {}
    for model, by_type in pairs.items():
        row = {SENSITIVITY_CE_TYPES[m]: nmse(*xy.T) for m, xy in by_type.items()}
        row["Average"] = float(np.mean(list(row.values())))
        rows[display_name(model)] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=[*SENSITIVITY_CE_TYPES.values(), "Average"])


def usage_table(pairs: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Share of cases above and below the diagonal per CE type (Figure 14)."""
    rows = []
    for model, by_type in pairs.items():
        for m, xy in by_type.items():
            above, below = usage_rates(*xy.T)
            rows.append(
                {
                    "model": display_name(model),
                    "ce_type": SENSITIVITY_CE_TYPES[m],
                    "n": len(xy),
                    "S_image>S_text (%)": above,
                    "S_image<S_text (%)": below,
                }
            )
    return pd.DataFrame(rows)


def refinement_table(
    baseline: dict[str, dict[str, np.ndarray]], refined: dict[str, dict[str, np.ndarray]]
) -> pd.DataFrame:
    """Microscopy NMSE (Table 13) and shares of cases on each side of the diagonal (Figure 15)."""
    rows = {}
    for model in refined:
        row = {}
        for setting, by_model in (("baseline", baseline), ("refined", refined)):
            xy = by_model[model][MICROSCOPY]
            above, below = usage_rates(*xy.T)
            row[f"NMSE {setting}"] = nmse(*xy.T)
            row[f"S_image>S_text {setting} (%)"] = above
            row[f"S_image<S_text {setting} (%)"] = below
        rows[display_name(model)] = row
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _stacked_bar(
    ax,
    x: float,
    above: float,
    below: float,
    width: float,
    alpha: float = 0.9,
    edgecolor: str = "black",
    label: str = "{:.1f}%",
) -> None:
    """Share of cases below (brown, bottom) and above (green, top) the diagonal."""
    style = {"width": width, "alpha": alpha, "edgecolor": edgecolor, "linewidth": 0.5}
    ax.bar(x, below, color=BROWN, **style)
    ax.bar(x, above, bottom=below, color=GREEN, **style)
    for y, share in ((below / 2, below), (below + above / 2, above)):
        if share > 10:
            ax.text(x, y, label.format(share), ha="center", va="center", color="white", fontweight="bold")


def _legend(ax) -> None:
    handles = [
        Patch(facecolor=GREEN, alpha=0.9, label=rf"{S_IMAGE} > {S_TEXT}"),
        Patch(facecolor=BROWN, alpha=0.9, label=rf"{S_IMAGE} < {S_TEXT}"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=10)


@mpl.rc_context(STYLE)
def plot_scatter(by_type: dict[str, np.ndarray], path: Path) -> None:
    """S_text against S_image per CE type with the share of cases on each side (Figures 6 and 13)."""
    ncols = min(3, len(by_type))
    nrows = -(-len(by_type) // ncols)
    fig = Figure(figsize=(5.6 * ncols, 5 * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax, (m, xy) in zip(axes.flat, by_type.items()):
        s_text, s_image = xy.T
        colors = np.where(s_image > s_text, GREEN, BROWN)
        ax.scatter(s_text, s_image, c=colors, alpha=0.6, s=80, edgecolors="black", linewidths=0.5)
        top = 1.05 * max(xy.max(), 1e-3)
        limits = (-0.05 * top, top)
        ax.plot(limits, limits, "k--", alpha=0.5, linewidth=1.5, label=rf"{S_IMAGE} = {S_TEXT}")
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_xlabel(S_TEXT, fontsize=14)
        ax.set_ylabel(S_IMAGE, fontsize=14)
        ax.set_title(f"{SENSITIVITY_CE_TYPES[m]} (n={len(xy)})", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=10)

        bar = ax.inset_axes((1.03, 0.0, 0.1, 1.0))
        above, below = usage_rates(s_text, s_image)
        _stacked_bar(bar, 0, above, below, width=1, alpha=0.6, edgecolor="none", label="{:.0f}%")
        bar.set(xlim=(-0.5, 0.5), ylim=(0, 100))
        bar.axis("off")
    for ax in axes.flat[len(by_type) :]:
        ax.axis("off")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, dpi=300, bbox_inches="tight")


@mpl.rc_context(STYLE)
def plot_usage(by_type: dict[str, np.ndarray], path: Path) -> None:
    """Share of cases above and below the diagonal per CE type (Figure 14)."""
    fig = Figure(figsize=(14, 5))
    ax = fig.subplots()
    for x, xy in enumerate(by_type.values()):
        _stacked_bar(ax, x, *usage_rates(*xy.T), width=0.4)
    ax.set_xticks(range(len(by_type)), [SENSITIVITY_CE_TYPES[m] for m in by_type], fontsize=11)
    ax.set_xlabel("Clinical Evidence Type", fontsize=12)
    ax.set_ylabel("Rate (%) by Count", fontsize=12)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")


@mpl.rc_context(STYLE)
def plot_refinement(table: pd.DataFrame, path: Path) -> None:
    """Microscopy cases above and below the diagonal before and after prompt refinement (Figure 15)."""
    fig = Figure(figsize=(5 * len(table), 5))
    axes = fig.subplots(1, len(table), squeeze=False)
    for ax, (model, row) in zip(axes[0], table.iterrows()):
        for x, setting in ((0.0, "baseline"), (0.5, "refined")):
            above, below = row[f"S_image>S_text {setting} (%)"], row[f"S_image<S_text {setting} (%)"]
            _stacked_bar(ax, x, above, below, width=0.25)
        ax.set_xticks([0.0, 0.5], ["Baseline", "Prompt Refinement"], fontsize=11)
        ax.set_xlim(-0.3, 0.8)
        ax.set_ylim(0, 105)
        ax.set_title("Microscopy", fontsize=12, fontweight="bold")
        ax.set_xlabel(model, fontsize=11, fontweight="bold")
        ax.set_ylabel("Rate (%) by Count", fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
        _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def available_models(runs_dir: Path, setting: str) -> list[str]:
    """Models with runs in both ``setting`` and ``text``, in the order of the paper."""
    names = {path.stem for path in (runs_dir / setting).glob("*.jsonl")}
    names &= {path.stem for path in (runs_dir / "text").glob("*.jsonl")}
    order = list(ANALYSIS_MODELS)
    return sorted(names, key=lambda name: (order.index(name) if name in order else len(order), name))


def load_pairs(runs_dir: Path, setting: str) -> dict[str, dict[str, np.ndarray]]:
    """(S_text, S_image) per model and CE type, with S_image taken from ``setting``."""
    pairs = {}
    for model in available_models(runs_dir, setting):
        text, image = (read_run(runs_dir / s / f"{model}.jsonl") for s in ("text", setting))
        by_type = paired_sensitivities(text, image)
        if by_type:
            pairs[model] = by_type
    return pairs


def analyze(args: argparse.Namespace) -> None:
    runs_dir, out = Path(args.runs_dir), Path(args.output_dir)
    pairs = load_pairs(runs_dir, "image")
    if not pairs:
        raise SystemExit(f"No paired image and text runs with an analysable CE type in {runs_dir}")
    out.mkdir(parents=True, exist_ok=True)

    table = nmse_table(pairs)
    table.to_csv(out / "nmse.csv", float_format="%.4f")
    usage_table(pairs).to_csv(out / "usage_rates.csv", index=False, float_format="%.2f")
    print("NMSE per CE type (Table 12); Average = Table 5\n" + table.round(2).to_string() + "\n")
    for model, by_type in pairs.items():
        plot_scatter(by_type, out / f"scatter_{model}.png")
        ct_microscopy = {m: by_type[m] for m in ("CT", MICROSCOPY) if m in by_type}
        if ct_microscopy:
            plot_scatter(ct_microscopy, out / f"scatter_ct_microscopy_{model}.png")
        plot_usage(by_type, out / f"usage_{model}.png")

    if args.refined:
        refined = {
            model: by_type
            for model, by_type in load_pairs(runs_dir, "image_refined").items()
            if MICROSCOPY in by_type and MICROSCOPY in pairs.get(model, {})
        }
        if not refined:
            raise SystemExit(f"No prompt-refinement runs with microscopy in {runs_dir / 'image_refined'}")
        comparison = refinement_table(pairs, refined)
        comparison.to_csv(out / "microscopy_refinement.csv", float_format="%.4f")
        plot_refinement(comparison, out / "microscopy_refinement.png")
        print("Microscopy before and after prompt refinement (Table 13, Figure 15)")
        print(comparison.round(2).to_string())
    print(f"\nWrote tables and figures to {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.analysis.sensitivity", description="Evidence Sensitivity (Section 4.3, Eq. 1 and 2)."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("compute", help="answer posteriors of the full and leave-one-out evidence sets")
    run.add_argument("--model", required=True, help=f"one of {', '.join(ANALYSIS_MODELS)}, or a local path")
    run.add_argument(
        "--evidence", choices=("image", "text"), required=True, help="visual CE as raw images or as findings"
    )
    run.add_argument(
        "--prompt",
        choices=("default", "refined"),
        default="default",
        help="refined: test-time prompt refinement (Appendix B.3)",
    )
    run.add_argument("--output-dir", default="outputs/sensitivity")
    run.add_argument(
        "--attn-implementation", choices=("flash_attention_2", "sdpa"), default="flash_attention_2"
    )
    run.add_argument("--limit", type=int, help="only the first N cases")
    run.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset id or local path")

    report = commands.add_parser("analyze", help="NMSE tables and figures")
    report.add_argument("--runs-dir", default="outputs/sensitivity")
    report.add_argument(
        "--refined", action="store_true", help="add the prompt-refinement comparison (Table 13, Figure 15)"
    )
    report.add_argument("--output-dir", default="outputs/sensitivity/report")

    args = parser.parse_args(argv)
    if args.command == "compute":
        if args.evidence == "text" and args.prompt == "refined":
            parser.error("--prompt refined applies to --evidence image")
        compute(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
