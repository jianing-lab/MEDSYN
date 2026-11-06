from __future__ import annotations

import json

import pandas as pd
import pytest

from medsyn import metrics

CARDIO = ("Cardiology", "Cardiology & Respiratory Medicine")
RESP = ("Respiratory medicine", "Cardiology & Respiratory Medicine")
NEURO = ("Neurology", "Neurology & Psychiatry")
PSYCH = ("General psychiatry", "Neurology & Psychiatry")


@pytest.fixture
def cases():
    rows = {
        "e1": ("en", *CARDIO),
        "e2": ("en", *RESP),
        "e3": ("en", *NEURO),
        "e4": ("en", *PSYCH),
        "z1": ("zh", *NEURO),
        "z2": ("zh", *CARDIO),
    }
    table = pd.DataFrame.from_dict(rows, orient="index", columns=["language", "specialty", "specialty_group"])
    return table.rename_axis("case_id")


def _write(root, task, setting, model, values):
    folder = root / task / setting
    folder.mkdir(parents=True, exist_ok=True)
    language = {"e": "en", "z": "zh"}
    if task == "fdx":
        path = folder / f"{model}.jsonl"
        records = [{"case_id": c, "language": language[c[0]], "correct": v} for c, v in values.items()]
    else:
        path = folder / f"{model}.judge.jsonl"
        records = [{"case_id": c, "language": language[c[0]], "score": v} for c, v in values.items()]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def outputs(tmp_path):
    # GPT-5.2: e4 has no FDx prediction, the e4 judgement failed and z2 was never judged.
    fdx = {"e1": True, "e2": False, "e3": True, "z1": False, "z2": False}
    _write(tmp_path, "fdx", "image", "GPT-5.2", fdx)
    _write(tmp_path, "ddx", "image", "GPT-5.2", {"e1": 5, "e2": 4, "e3": 3, "e4": None, "z1": 2})
    _write(tmp_path, "open_fdx", "image", "GPT-5.2", {"e1": 5, "e2": 1, "e3": 3, "e4": 1})
    _write(tmp_path, "fdx", "image", "GPT-o3", {"e1": False, "e2": False, "e3": True, "e4": True})
    _write(tmp_path, "fdx", "image", "Lingshu-7B", {"e1": True, "e2": True, "e3": True, "e4": True})
    _write(tmp_path, "fdx", "image", "MyModel", {"e1": True})
    _write(tmp_path, "fdx", "text", "GPT-5.2", {"e1": True, "e2": True, "e3": True, "e4": True})
    return tmp_path


def test_coverage_and_accuracy_use_all_cases_and_pool_overall(outputs, cases):
    fdx = metrics.load_results(outputs, "fdx", "image", cases)
    ddx = metrics.load_results(outputs, "ddx", "image", cases)
    table = metrics.main_table(ddx, fdx, cases)

    gpt = table.loc["GPT-5.2"]
    assert gpt["English FDx accuracy"] == pytest.approx(50.0)  # 2 of 4, the missing case is incorrect
    assert gpt["Chinese FDx accuracy"] == pytest.approx(0.0)
    assert gpt["Overall FDx accuracy"] == pytest.approx(100 * 2 / 6)  # pooled, not the mean of 50 and 0
    assert gpt["English DDx coverage"] == pytest.approx(50.0)  # scores >= 4: e1, e2; failed e4 is a miss
    assert gpt["Chinese DDx coverage"] == pytest.approx(0.0)
    assert gpt["Overall DDx coverage"] == pytest.approx(100 * 2 / 6)


def test_languages_without_results_are_not_reported(outputs, cases):
    table = metrics.main_table({}, metrics.load_results(outputs, "fdx", "image", cases), cases)
    assert list(table.index) == ["GPT-o3", "GPT-5.2", "Lingshu (7B)", "MyModel"]  # Table 2 order first
    assert table.loc["Lingshu (7B)", "English FDx accuracy"] == pytest.approx(100.0)
    assert pd.isna(table.loc["Lingshu (7B)", "Chinese FDx accuracy"])
    assert pd.isna(table.loc["Lingshu (7B)", "Overall FDx accuracy"])
    assert table.loc["MyModel", "English FDx accuracy"] == pytest.approx(25.0)
    assert not any("DDx" in column for column in table.columns)


def test_average_scores_and_distribution(outputs, cases):
    ddx = metrics.load_results(outputs, "ddx", "image", cases)
    scores = metrics.score_table(ddx, cases).loc["GPT-5.2"]
    assert scores["English"] == pytest.approx((5 + 4 + 3 + 0) / 4)
    assert scores["Chinese"] == pytest.approx((2 + 0) / 2)
    assert scores["Overall"] == pytest.approx(14 / 6)

    distribution = metrics.score_distribution(ddx, cases, "en")
    assert list(distribution.columns) == [0, 3, 4, 5]
    assert distribution.loc["GPT-5.2"].tolist() == pytest.approx([25.0, 25.0, 25.0, 25.0])

    open_fdx = metrics.load_results(outputs, "open_fdx", "image", cases)
    assert list(metrics.score_table(open_fdx, cases).columns) == ["English"]
    assert metrics.score_distribution(open_fdx, cases, "zh").empty


def test_settings_table(outputs, cases):
    fdx = {setting: metrics.load_results(outputs, "fdx", setting, cases) for setting in ("image", "text")}
    table = metrics.settings_table(fdx, cases)
    assert list(table.index) == ["GPT-5.2"]
    assert table.loc["GPT-5.2"].tolist() == pytest.approx([50.0, 100.0])
    assert metrics._with_gains(table).loc["GPT-5.2", "text"] == "100.00 (+50.00)"


def test_specialty_tables_and_category_means(outputs, cases):
    fdx = metrics.load_results(outputs, "fdx", "image", cases)
    by_specialty, by_group = metrics.specialty_tables(fdx, cases)
    assert by_specialty.loc["GPT-5.2", ["Cardiology", "Respiratory medicine", "Neurology"]].tolist() == [
        100.0,
        0.0,
        100.0,
    ]
    assert by_specialty.loc["GPT-5.2", "General psychiatry"] == 0.0  # missing prediction
    groups = ["Neurology & Psychiatry", "Cardiology & Respiratory Medicine"]
    assert list(by_group.columns) == groups  # paper order; groups without English cases are dropped
    assert by_group.loc["GPT-5.2"].tolist() == [50.0, 50.0]  # pooled over the specialties of a group

    means = metrics.category_means(by_group)
    assert list(means.index) == ["Proprietary", "Domain-specific"]
    assert means.loc["Proprietary"].tolist() == pytest.approx([75.0, 25.0])  # mean of GPT-5.2 and GPT-o3
    assert means.loc["Domain-specific"].tolist() == pytest.approx([100.0, 100.0])


def test_unknown_case_ids_are_rejected(tmp_path, cases):
    _write(tmp_path, "fdx", "image", "GPT-5.2", {"e1": True, "e9": True})
    with pytest.raises(ValueError, match="not in the benchmark"):
        metrics.load_results(tmp_path, "fdx", "image", cases)


def test_markdown():
    table = pd.DataFrame({"English": [61.234, None]}, index=pd.Index(["A", "B"], name="Model"))
    assert metrics.to_markdown(table).splitlines() == [
        "| Model | English |",
        "| --- | --- |",
        "| A | 61.23 |",
        "| B | - |",
    ]


def test_cli_writes_tables_and_figures(outputs, cases, monkeypatch, capsys):
    monkeypatch.setattr(metrics, "load_benchmark", lambda dataset: cases)
    metrics.main(["summary", "--output-dir", str(outputs)])
    metrics.main(["specialty", "--output-dir", str(outputs)])
    printed = capsys.readouterr().out
    assert "### Table 2" in printed and "### Table 11" in printed

    tables = outputs / "tables"
    for name in (
        "table2_main.csv",
        "table2_main.md",
        "table8_ddx_scores.csv",
        "table9_open_fdx_scores.md",
        "fdx_settings.md",
        "fig10_ddx_scores_en.png",
        "fig10_ddx_scores_zh.csv",
        "fig11_open_fdx_scores_en.png",
        "table10_specialties.csv",
        "table11_specialty_groups.md",
        "fig4_category_means.csv",
        "fig4_specialty_radar.png",
    ):
        assert (tables / name).is_file(), name
    main = pd.read_csv(tables / "table2_main.csv", index_col="Model")
    assert main.loc["GPT-5.2", "Overall FDx accuracy"] == pytest.approx(33.33)


def test_physician_reference_uses_study_cases():
    cases = pd.DataFrame(
        {"language": ["en", "en", "en", "zh"], "specialty": ["Neurology"] * 4,
         "specialty_group": ["Neurology & Psychiatry"] * 4},
        index=pd.Index(["c1", "c2", "c3", "z1"], name="case_id"),
    )
    physician = pd.Series({"c1": 1.0, "c2": 0.0}, name="Physician")
    split = metrics.split_by_language(physician, cases)
    assert set(split) == {"en"}
    assert split["en"].mean() == 0.5
    model = pd.Series({"c1": 1.0, "c2": 0.0}, name="Qwen2.5-VL-7B")
    assert metrics.split_by_language(model, cases)["en"].mean() == 1 / 3
    table = metrics.main_table({}, {"Physician": physician, "Qwen2.5-VL-7B": model}, cases)
    assert list(table.index) == ["Senior Physician", "Qwen2.5-VL (7B)"]
