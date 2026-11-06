"""Relative Attention per Token (RAPT; Section 4.3, Finding 1; Appendix B.2; Figures 5 and 12).

RAPT is the ratio of the average attention per token of an input section to the input-average value.
With a^(l) the attention of the generation position (the last input token) to every input token in
layer l, averaged over all attention heads::

    RAPT_S^(l) = (sum_{i in S} a_i^(l)) * N / N_S

where N is the number of input tokens and N_S the number of tokens of section S. The sections are the
image tokens and the textual case description (clinical history and evidence statement), which excludes
the question stem (question, options and answer instruction). RAPT is measured on the FDx selection
input of every English case with visual CE, with the clinical history (Original) and with RANDOM-TEXT
(Random)::

    python -m medsyn.analysis.rapt compute --model Lingshu-7B --history clinical
    python -m medsyn.analysis.rapt compute --model Lingshu-7B --history random
    python -m medsyn.analysis.rapt plot --runs-dir outputs/rapt --model Lingshu-7B
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.figure import Figure
from tqdm import tqdm

from ..constants import ANALYSIS_MODELS, DEFAULT_DATASET
from ..data import Case, load_cases
from .common import case_context, case_history, encode, fdx_messages, load_model, run_name

VISION_TOKENS = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|vision_pad|>")
MIN_PIXELS, MAX_PIXELS = 256 * 256, 512 * 512  # resolution bounds of every image

ORIGINAL, RANDOM = "#3B7D23", "#C04F15"
CONDITIONS = (("Original", ORIGINAL, "-"), ("Random", RANDOM, "--"))  # clinical history, RANDOM-TEXT
LINE = {"linewidth": 3, "markersize": 12, "markerfacecolor": "white", "markeredgewidth": 3}
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "font.size": 36,
    "axes.labelsize": 48,
    "xtick.labelsize": 36,
    "ytick.labelsize": 36,
    "legend.fontsize": 22,
}


# ---------------------------------------------------------------------------
# RAPT
# ---------------------------------------------------------------------------
def vision_token_mask(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Positions of the vision tokens (visual patches and their delimiters)."""
    ids = [i for i in tokenizer.convert_tokens_to_ids(list(VISION_TOKENS)) if i is not None]
    return torch.isin(input_ids, torch.tensor(ids))


def description_mask(input_ids: torch.Tensor, tokenizer, prompt: str, description: str) -> torch.Tensor:
    """Positions of the tokens of ``description`` in the encoded ``prompt``.

    ``prompt`` is the templated text, in which the processor then expands every image placeholder into
    one token per visual patch. The images precede the description, so its tokens keep their positions
    counted from the end of the sequence.
    """
    start = prompt.index(description)
    end = start + len(description)
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    inside = torch.tensor([s < end and e > start for s, e in encoding["offset_mapping"]])
    mask = torch.zeros(len(input_ids), dtype=torch.bool)
    mask[len(input_ids) - len(inside) :] = inside
    if not torch.equal(input_ids[mask], torch.tensor(encoding["input_ids"])[inside]):
        raise ValueError("The case description does not match the encoded prompt.")
    return mask


def generation_attention(attentions: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Attention of the last position to every input token, averaged over heads: (layers, N)."""
    return torch.stack([layer[0, :, -1].float().mean(0).cpu() for layer in attentions])


def rapt(attention: torch.Tensor, section: torch.Tensor) -> torch.Tensor:
    """RAPT of a section (boolean mask over the N input tokens) in every layer (Appendix B.2)."""
    return attention[:, section].sum(-1) * section.numel() / section.sum()


@torch.inference_mode()
def case_rapt(model, processor, case: Case, history: str, min_pixels: int, max_pixels: int) -> dict:
    """Per-layer RAPT of the case description and of the image tokens, from one forward pass."""
    messages = fdx_messages(case, history, "image", min_pixels=min_pixels, max_pixels=max_pixels)
    prompt, inputs = encode(processor, messages)
    input_ids = inputs["input_ids"][0]
    text = description_mask(input_ids, processor.tokenizer, prompt, case_context(case, history, "image"))
    image = vision_token_mask(input_ids, processor.tokenizer)
    outputs = model(**inputs.to(model.device), output_attentions=True, use_cache=False, logits_to_keep=1)
    attention = generation_attention(outputs.attentions)
    return {
        "case_id": case.case_id,
        "num_tokens": len(input_ids),
        "num_text_tokens": int(text.sum()),
        "num_image_tokens": int(image.sum()),
        "text": rapt(attention, text).tolist(),
        "image": rapt(attention, image).tolist(),
    }


def summarize(records: list[dict]) -> dict:
    """Mean and standard deviation of RAPT over cases, per layer."""
    summary: dict = {"num_cases": len(records), "layers": list(range(len(records[0]["text"])))}
    for section in ("text", "image"):
        values = np.array([record[section] for record in records])
        summary[section] = {"mean": values.mean(0).tolist(), "std": values.std(0).tolist()}
    return summary


def compute(args: argparse.Namespace) -> None:
    out = Path(args.output_dir) / run_name(args.model)
    path = out / f"{args.history}.jsonl"
    records = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    done = {record["case_id"] for record in records}
    cases = [case for case in load_cases("en", dataset=args.dataset) if case.image_paths][: args.limit]

    model, processor = load_model(args.model, attn_implementation="eager")
    out.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        pending = [case for case in cases if case.case_id not in done]
        for case in tqdm(pending, desc=f"{run_name(args.model)} [{args.history}]"):
            history = case_history(case, args.history, processor.tokenizer, args.seed)
            record = case_rapt(model, processor, case, history, args.min_pixels, args.max_pixels)
            f.write(json.dumps(record) + "\n")
            f.flush()
            records.append(record)

    summary = {"model": run_name(args.model), "history": args.history, **summarize(records)}
    summary_path = out / f"{args.history}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {path} and {summary_path}")


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _limits(values: np.ndarray, step: float, low: float | None = None) -> tuple[float, float]:
    """Axis limits on multiples of ``step``, leaving one free tick above the data."""
    if low is None:
        low = np.floor(values.min() / step) * step
    return float(low), float(np.ceil(values.max() / step) * step + step)


@mpl.rc_context(STYLE)
def plot_rapt(original: dict, random: dict, path: Path) -> None:
    """Layer-wise RAPT of text (top) and image tokens (bottom), Original vs Random (Figures 5 and 12)."""
    layers = np.array(original["layers"])
    panels = []  # (section, marker, tick step, axis limits)
    for section, marker, step, low in (("text", "o", 0.2, None), ("image", "s", 0.1, 0.0)):
        values = np.concatenate([original[section]["mean"], random[section]["mean"]])
        panels.append((section, marker, step, _limits(values, step, low)))
    heights = [(high - low) / step for _, _, step, (low, high) in panels]
    fig = Figure(figsize=(18, 10))
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": heights, "hspace": 0.12})

    handles = []
    for ax, (section, marker, step, (low, high)) in zip(axes, panels):
        orig, rand = np.array(original[section]["mean"]), np.array(random[section]["mean"])
        for (condition, color, linestyle), values in zip(CONDITIONS, (orig, rand)):
            style = {"marker": marker, "linestyle": linestyle, "color": color, **LINE}
            (line,) = ax.plot(layers, values, label=f"{section.capitalize()} - {condition}", **style)
            handles.append(line)
        ax.fill_between(layers, orig, rand, where=orig >= rand, color=ORIGINAL, alpha=0.15)
        ax.fill_between(layers, orig, rand, where=orig < rand, color=RANDOM, alpha=0.15)
        ax.set_ylim(low, high)
        ax.set_yticks(np.arange(low, high + step / 2, step))
        ax.set_ylabel(f"{section.capitalize()} RAPT", fontweight="bold")
        ax.grid(True, color="lightgrey", linewidth=0.8, alpha=0.7)

    # Broken y-axis: hide the facing spines and the tick labels next to the break.
    top, bottom = axes
    top.set_yticklabels([""] + [f"{t:.1f}" for t in top.get_yticks()[1:]])
    bottom.set_yticklabels([f"{t:.1f}" for t in bottom.get_yticks()[:-1]] + [""])
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False)
    bottom.spines["top"].set_visible(False)
    d = 0.015
    for ax, y in ((top, 0.0), (bottom, 1.0)):
        for x in (0.0, 1.0):
            ax.plot((x - d, x + d), (y - d, y + d), transform=ax.transAxes, color="k", clip_on=False, lw=1.2)
    bottom.set_xticks(np.arange(layers[0], layers[-1] + 1, 3))
    bottom.set_xlabel("Layer Index", fontweight="bold")
    top.legend(handles=handles, loc="upper left", ncol=2, framealpha=0.99, edgecolor="gray")

    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.1)


def plot(args: argparse.Namespace) -> None:
    run = Path(args.runs_dir) / run_name(args.model)
    original, random = (
        json.loads((run / f"{history}.summary.json").read_text(encoding="utf-8"))
        for history in ("clinical", "random")
    )
    path = run / "rapt.png"
    plot_rapt(original, random, path)
    print(f"Wrote {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.analysis.rapt", description="Relative Attention per Token (Appendix B.2)."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("compute", help="per-layer RAPT of every case")
    run.add_argument("--model", required=True, help=f"one of {', '.join(ANALYSIS_MODELS)}, or a local path")
    run.add_argument(
        "--history", choices=("clinical", "random"), required=True, help="clinical history or RANDOM-TEXT"
    )
    run.add_argument("--output-dir", default="outputs/rapt")
    run.add_argument("--min-pixels", type=int, default=MIN_PIXELS, help="minimum number of pixels per image")
    run.add_argument("--max-pixels", type=int, default=MAX_PIXELS, help="maximum number of pixels per image")
    run.add_argument("--seed", type=int, default=0, help="seed of RANDOM-TEXT")
    run.add_argument("--limit", type=int, help="only the first N cases")
    run.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset id or local path")

    figure = commands.add_parser("plot", help="layer-wise RAPT, Original vs Random (Figures 5 and 12)")
    figure.add_argument("--runs-dir", default="outputs/rapt")
    figure.add_argument("--model", required=True)

    args = parser.parse_args(argv)
    if args.command == "compute":
        compute(args)
    else:
        plot(args)


if __name__ == "__main__":
    main()
