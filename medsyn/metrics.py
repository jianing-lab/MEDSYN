"""Metrics, tables and figures of MEDSYN (Section 3.2; Tables 2-4, 6, 8-11; Figures 4, 10, 11).

* DDx coverage rate: percentage of cases whose differential diagnosis receives a judge score >= 4,
  i.e. it contains the final diagnosis or a highly synonymous condition (Section 3.2, Table 2).
* FDx accuracy: percentage of cases in which the correct option is selected (Table 2).
* Average judge scores and score distributions of DDx generation (Table 8, Figure 10) and of
  open-ended FDx generation (Table 9, Figure 11).
* FDx accuracy on the English subset per input setting (Tables 3, 4 and 6), per clinical specialty
  (Table 10) and per specialty group (Table 11, Figure 4).

Rates are computed per language subset and over all cases ("Overall"). A case without a generation
or without a valid judge score counts as a miss (score 0). The physician reference of Table 2
(Appendix C, written by ``python -m medsyn.human_eval score``) is evaluated on the cases of the
physician study.

Usage::

    python -m medsyn.metrics summary --output-dir outputs     # Tables 2-4, 6, 8, 9; Figures 10, 11
    python -m medsyn.metrics specialty --output-dir outputs   # Tables 10, 11; Figure 4

Tables are written as CSV and Markdown, and figures as PNG, to ``<output-dir>/tables``.
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .constants import (
    DEFAULT_DATASET,
    LANGUAGES,
    MODEL_CATEGORIES,
    PAPER_MODELS,
    SPECIALTIES,
    SPECIALTY_GROUPS,
)
from .judge import JUDGE_SUFFIX, read_jsonl

DEFAULT_SETTING = "image"
COVERAGE_THRESHOLD = 4
# Human reference evaluated on the cases of the physician study (Appendix C).
HUMAN_REFERENCE = "Physician"
DISPLAY_NAMES = {HUMAN_REFERENCE: "Senior Physician", **PAPER_MODELS}
LANGUAGE_NAMES = {"en": "English", "zh": "Chinese", "overall": "Overall"}

# Output files in ``<output-dir>/tables`` and their titles.
TITLES = {
    "table2_main": "Table 2: DDx coverage rate (%) and FDx accuracy (%)",
    "fdx_settings": "Tables 3, 4 and 6: FDx accuracy (%) on the English subset per input setting",
    "table8_ddx_scores": "Table 8: average judge score of DDx generation",
    "table9_open_fdx_scores": "Table 9: average judge score of open-ended FDx generation",
    "table10_specialties": "Table 10: FDx accuracy (%) on the English subset per clinical specialty",
    "table11_specialty_groups": "Table 11: FDx accuracy (%) on the English subset per specialty group",
    "fig4_category_means": "Figure 4: mean FDx accuracy (%) per model category and specialty group",
}
SCORE_OUTPUTS = {
    "ddx": ("table8_ddx_scores", "fig10_ddx_scores"),
    "open_fdx": ("table9_open_fdx_scores", "fig11_open_fdx_scores"),
}

# Colours of the figures: judge score levels (Figures 10, 11) and model categories (Figure 4).
SCORE_COLORS = {0: "#D98C7C", 1: "#E9AF6A", 2: "#B6798E", 3: "#8E7EAA", 4: "#6E789B", 5: "#F1C8B2"}
CATEGORY_COLORS = {
    "Proprietary": "#95AEB8",
    "Domain-specific": "#9467bd",
    "Open-source Large": "#ff7f0e",
    "Open-source Medium": "#2ca02c",
    "Open-source Small": "#F2D36D",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_benchmark(dataset: str = DEFAULT_DATASET) -> pd.DataFrame:
    """Language and clinical specialty of every case, indexed by case id (images are not loaded)."""
    from datasets import load_dataset

    columns = ["case_id", "language", "specialty", "specialty_group"]
    table = load_dataset(dataset, "default", split="test").select_columns(columns)
    return table.to_pandas().set_index("case_id")


def load_results(output_dir: Path, task: str, setting: str, cases: pd.DataFrame) -> dict[str, pd.Series]:
    """Case-level results of every model for one task and setting, keyed by model name.

    FDx: 1 for a correct selection and 0 otherwise. DDx and open-ended FDx: the judge score
    (NaN if the judgement failed).
    """
    suffix = ".jsonl" if task == "fdx" else JUDGE_SUFFIX
    results = {}
    for path in sorted((Path(output_dir) / task / setting).glob(f"*{suffix}")):
        if task == "fdx" and path.name.endswith(JUDGE_SUFFIX):
            continue
        records = read_jsonl(path)
        if task == "fdx":
            values = {cid: float(bool(r.get("correct"))) for cid, r in records.items()}
        else:
            values = {cid: r["score"] for cid, r in records.items()}
        model = path.name[: -len(suffix)]
        results[model] = pd.Series(values, dtype=float, name=model)
        if model != HUMAN_REFERENCE:
            _check(results[model], cases, f"{task}/{setting}/{model}")
    return results


def _check(values: pd.Series, cases: pd.DataFrame, name: str) -> None:
    """Reject unknown case ids and report cases that will count as misses."""
    unknown = values.index.difference(cases.index)
    if len(unknown):
        raise ValueError(f"{name}: {len(unknown)} case ids are not in the benchmark, e.g. {unknown[0]!r}")
    for language in sorted(set(cases.loc[values.index, "language"])):
        expected = cases.index[cases["language"] == language]
        missing = expected.difference(values.dropna().index)
        if len(missing):
            print(
                f"warning: {name}: {len(missing)} of {len(expected)} {language} cases have no result "
                "and count as misses",
                file=sys.stderr,
            )


def _settings(output_dir: Path) -> list[str]:
    """Input settings with FDx results, the default setting first."""
    root = Path(output_dir) / "fdx"
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    return sorted(names, key=lambda name: name != DEFAULT_SETTING)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def split_by_language(values: pd.Series, cases: pd.DataFrame) -> dict[str, pd.Series]:
    """Case-level ``values`` on all cases of each language subset and on all cases ("overall").

    Cases without a value are set to 0. A language is returned only if ``values`` covers at least
    one of its cases, and "overall" only if every language is covered. For the physician reference,
    only the cases of the human evaluation study are used.
    """
    languages = set(cases["language"])
    if values.name == HUMAN_REFERENCE:
        cases = cases.loc[cases.index.intersection(values.index)]
    full = values.astype(float).reindex(cases.index).fillna(0.0)
    covered = set(cases.loc[values.index, "language"])
    split = {lang: full[cases["language"] == lang] for lang in LANGUAGES if lang in covered}
    if covered == languages:
        split["overall"] = full
    return split


def ordered(models: Iterable[str]) -> list[str]:
    """Models in the order of Table 2 (physician reference first), then any others alphabetically."""
    models = set(models)
    return [m for m in DISPLAY_NAMES if m in models] + sorted(models - set(DISPLAY_NAMES))


def _table(rows: dict[str, dict], columns: list) -> pd.DataFrame:
    """Rows keyed by model name -> table indexed by display name, without empty columns."""
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)
    table.index = pd.Index([DISPLAY_NAMES.get(m, m) for m in table.index], name="Model")
    return table.dropna(axis=1, how="all")


def main_table(ddx: dict[str, pd.Series], fdx: dict[str, pd.Series], cases: pd.DataFrame) -> pd.DataFrame:
    """Table 2: DDx coverage rate (%) and FDx accuracy (%) on each language subset and overall."""
    rows = {}
    for model in ordered(ddx.keys() | fdx.keys()):
        row = {}
        if model in ddx:
            for key, values in split_by_language(ddx[model] >= COVERAGE_THRESHOLD, cases).items():
                row[f"{LANGUAGE_NAMES[key]} DDx coverage"] = 100 * values.mean()
        if model in fdx:
            for key, values in split_by_language(fdx[model], cases).items():
                row[f"{LANGUAGE_NAMES[key]} FDx accuracy"] = 100 * values.mean()
        rows[model] = row
    columns = [
        f"{LANGUAGE_NAMES[key]} {metric}"
        for key in (*LANGUAGES, "overall")
        for metric in ("DDx coverage", "FDx accuracy")
    ]
    return _table(rows, columns)


def score_table(scores: dict[str, pd.Series], cases: pd.DataFrame) -> pd.DataFrame:
    """Tables 8 and 9: average judge score on each language subset and overall."""
    rows = {
        model: {LANGUAGE_NAMES[key]: v.mean() for key, v in split_by_language(scores[model], cases).items()}
        for model in ordered(scores)
    }
    return _table(rows, [LANGUAGE_NAMES[key] for key in (*LANGUAGES, "overall")])


def score_distribution(scores: dict[str, pd.Series], cases: pd.DataFrame, language: str) -> pd.DataFrame:
    """Figures 10 and 11: share (%) of the cases of one language per judge score, best model first."""
    shares, means = {}, {}
    for model in ordered(scores):
        values = split_by_language(scores[model], cases).get(language)
        if values is not None:
            shares[model] = values.astype(int).value_counts(normalize=True).mul(100).to_dict()
            means[model] = values.mean()
    if not shares:
        return pd.DataFrame()
    best_first = sorted(shares, key=lambda model: -means[model])
    return _table({model: shares[model] for model in best_first}, list(range(6))).fillna(0.0)


def settings_table(fdx: dict[str, dict[str, pd.Series]], cases: pd.DataFrame) -> pd.DataFrame | None:
    """Tables 3, 4 and 6: FDx accuracy (%) on the English subset under each input setting.

    Only models evaluated in at least one setting besides the default one are listed.
    """
    accuracy: dict[str, dict[str, float]] = {}
    for setting, results in fdx.items():
        for model, values in results.items():
            english = split_by_language(values, cases).get("en")
            if english is not None:
                accuracy.setdefault(model, {})[setting] = 100 * english.mean()
    rows = {m: accuracy[m] for m in ordered(accuracy) if set(accuracy[m]) - {DEFAULT_SETTING}}
    return _table(rows, list(fdx)) if rows else None


def specialty_tables(fdx: dict[str, pd.Series], cases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables 10 and 11: FDx accuracy (%) on the English subset per specialty and per specialty group."""
    english = cases[cases["language"] == "en"]
    by_specialty, by_group = {}, {}
    for model in ordered(fdx):
        values = split_by_language(fdx[model], cases).get("en")
        if values is not None:
            by_specialty[model] = values.groupby(english["specialty"]).mean().mul(100).to_dict()
            by_group[model] = values.groupby(english["specialty_group"]).mean().mul(100).to_dict()
    return _table(by_specialty, sorted(SPECIALTIES)), _table(by_group, list(SPECIALTY_GROUPS))


def category_means(by_group: pd.DataFrame) -> pd.DataFrame:
    """Figure 4: unweighted mean accuracy over the models of each category that have results."""
    rows = {}
    for category, models in MODEL_CATEGORIES.items():
        names = [PAPER_MODELS[m] for m in models if PAPER_MODELS[m] in by_group.index]
        if names:
            rows[category] = by_group.loc[names].mean()
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Category")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def to_markdown(table: pd.DataFrame) -> str:
    """GitHub Markdown table; numbers with two decimals, missing values as '-'."""

    def cell(value) -> str:
        if isinstance(value, str):
            return value
        return "-" if pd.isna(value) else f"{value:.2f}"

    lines = [[table.index.name or "", *map(str, table.columns)], ["---"] * (table.shape[1] + 1)]
    lines += [[str(name), *map(cell, row)] for name, row in zip(table.index, table.itertuples(index=False))]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _with_gains(table: pd.DataFrame) -> pd.DataFrame:
    """Accuracies with their change relative to the default setting, e.g. '75.38 (+11.31)'."""
    formatted = table.map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    if DEFAULT_SETTING in table:
        for column in table.columns.drop(DEFAULT_SETTING):
            gain = (table[column] - table[DEFAULT_SETTING]).dropna()
            formatted.loc[gain.index, column] += gain.map(lambda g: f" ({g:+.2f})")
    return formatted


def save_table(table: pd.DataFrame, out_dir: Path, name: str, formatted: pd.DataFrame | None = None) -> str:
    """Write ``<name>.csv`` and ``<name>.md`` (from ``formatted`` if given) and return the Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{name}.csv", float_format="%.2f")
    text = f"### {TITLES[name]}\n\n{to_markdown(table if formatted is None else formatted)}\n"
    (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
    return text


def plot_distribution(table: pd.DataFrame, path: Path) -> None:
    """Figures 10 and 11: stacked bars of the judge score distribution of each model."""
    fig = Figure(figsize=(max(6.0, 0.55 * len(table)), 4.5))
    ax = fig.add_subplot()
    positions = np.arange(len(table))
    bottom = np.zeros(len(table))
    for level in table.columns:
        ax.bar(positions, table[level], 0.85, bottom, color=SCORE_COLORS[level], label=f"Score {level}")
        bottom += table[level].to_numpy()
    ax.set_xticks(positions, table.index, rotation=45, ha="right")
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylabel("Rate by Count (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=table.shape[1], fontsize="small")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_radar(means: pd.DataFrame, path: Path) -> None:
    """Figure 4: mean FDx accuracy (%) of each model category across the specialty groups."""
    angles = np.linspace(0, 2 * np.pi, means.shape[1], endpoint=False)
    closed = np.append(angles, angles[0])
    rings = list(range(25, 25 * math.ceil(means.to_numpy().max() / 25) + 1, 25)) or [25]

    fig = Figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, rings[-1])
    ax.set_yticks(rings, [f"{r}%" for r in rings], color="0.4", fontsize=14)
    ax.set_xticks(angles, [textwrap.fill(group, 18) for group in means.columns], fontsize=14)
    for label, angle in zip(ax.get_xticklabels(), angles):
        side = np.round(np.sin(angle), 6)
        label.set_horizontalalignment("center" if side == 0 else "left" if side > 0 else "right")
    ax.tick_params(axis="x", pad=12)
    ax.tick_params(length=0)
    ax.grid(True)
    for line in ax.xaxis.get_gridlines():
        line.set(linestyle=":", linewidth=1.5, color="0.40", alpha=0.95)
    for line in ax.yaxis.get_gridlines():
        line.set(linestyle=":", linewidth=1.6, color="0.28", alpha=0.98)
    ax.yaxis.get_gridlines()[-1].set(color="0.15", alpha=1.0, linewidth=2.2)
    ax.spines["polar"].set(linestyle=":", linewidth=2.4, color="0.10")

    for category, row in means.iterrows():
        values = np.append(row.to_numpy(), row.iloc[0])
        ax.plot(closed, values, linewidth=3.2, color=CATEGORY_COLORS[category], label=category)
        ax.fill(closed, values, color=CATEGORY_COLORS[category], alpha=0.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=14)
    fig.savefig(path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def summary(output_dir: Path, cases: pd.DataFrame) -> list[str]:
    """Tables 2-4, 6, 8, 9 and Figures 10, 11."""
    out_dir = output_dir / "tables"
    fdx = {setting: load_results(output_dir, "fdx", setting, cases) for setting in _settings(output_dir)}
    scores = {task: load_results(output_dir, task, DEFAULT_SETTING, cases) for task in SCORE_OUTPUTS}
    sections = []
    if scores["ddx"] or fdx.get(DEFAULT_SETTING):
        table = main_table(scores["ddx"], fdx.get(DEFAULT_SETTING, {}), cases)
        sections.append(save_table(table, out_dir, "table2_main"))
    for task, (table_name, figure_name) in SCORE_OUTPUTS.items():
        models = {m: v for m, v in scores[task].items() if m != HUMAN_REFERENCE}
        if not models:
            continue
        sections.append(save_table(score_table(models, cases), out_dir, table_name))
        for language in LANGUAGES:
            distribution = score_distribution(models, cases, language)
            if not distribution.empty:
                csv = distribution.rename(columns=lambda level: f"Score {level}")
                csv.to_csv(out_dir / f"{figure_name}_{language}.csv", float_format="%.2f")
                plot_distribution(distribution, out_dir / f"{figure_name}_{language}.png")
    settings = settings_table(fdx, cases)
    if settings is not None:
        sections.append(save_table(settings, out_dir, "fdx_settings", _with_gains(settings)))
    return sections


def specialty(output_dir: Path, cases: pd.DataFrame) -> list[str]:
    """Tables 10, 11 and Figure 4."""
    out_dir = output_dir / "tables"
    fdx = load_results(output_dir, "fdx", DEFAULT_SETTING, cases)
    fdx.pop(HUMAN_REFERENCE, None)
    by_specialty, by_group = specialty_tables(fdx, cases)
    if by_group.empty:
        return []
    means = category_means(by_group)
    sections = [
        save_table(by_specialty, out_dir, "table10_specialties"),
        save_table(by_group, out_dir, "table11_specialty_groups"),
        save_table(means, out_dir, "fig4_category_means"),
    ]
    plot_radar(means, out_dir / "fig4_specialty_radar.png")
    return sections


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m medsyn.metrics", description="Compute the metrics, tables and figures of MEDSYN."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("summary", "DDx coverage, FDx accuracy and judge scores (Tables 2-4, 6, 8, 9; Figures 10, 11)"),
        ("specialty", "FDx accuracy per clinical specialty (Tables 10, 11; Figure 4)"),
    ):
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--output-dir", type=Path, default=Path("outputs"))
        command.add_argument("--dataset", default=DEFAULT_DATASET)
    args = parser.parse_args(argv)

    run = summary if args.command == "summary" else specialty
    sections = run(args.output_dir, load_benchmark(args.dataset))
    print("\n".join(sections) if sections else f"No results found under {args.output_dir}")


if __name__ == "__main__":
    main()
