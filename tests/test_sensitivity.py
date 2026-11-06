"""Tests of the Evidence Sensitivity analysis on synthetic posteriors."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pytest
import torch

from medsyn.analysis import sensitivity as sens
from medsyn.data import Case

UNIFORM = dict.fromkeys("ABCD", 0.25)


def make_case(types: list[str]) -> Case:
    return Case(
        case_id="case",
        language="en",
        source="NEJM",
        specialty="Cardiology",
        specialty_group="Cardiology & Respiratory Medicine",
        history="A 60-year-old man with chest pain.",
        evidence_types=list(types),
        evidence_categories=list(types),
        findings=[f"{t} findings" for t in types],
        image_paths=[f"{t}.png" for t in types],
        options={"A": "a", "B": "b", "C": "c", "D": "d"},
        answer="A",
        final_diagnosis="a",
    )


def make_record(case_id: str, leave_one_out: dict[str, list[float]]) -> dict:
    """A case record whose full-evidence posterior is uniform."""
    return {
        "case_id": case_id,
        "evidence_types": list(leave_one_out),
        "full": UNIFORM,
        "leave_one_out": {m: dict(zip("ABCD", p)) for m, p in leave_one_out.items()},
    }


# ---------------------------------------------------------------------------
# Answer posterior
# ---------------------------------------------------------------------------
def test_letter_token_ids_take_the_first_token():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return [ord(text), 0]

    assert sens.letter_token_ids(Tokenizer()) == [65, 66, 67, 68]


def test_option_posterior_renormalises_over_the_options():
    probs = torch.zeros(10)
    probs[[2, 4, 6, 8]] = torch.tensor([0.1, 0.2, 0.3, 0.2])
    probs[0] = 0.2  # mass outside the option letters
    posterior = sens.option_posterior(probs, [2, 4, 6, 8])
    assert sum(posterior.values()) == pytest.approx(1.0)
    assert posterior == pytest.approx({"A": 0.125, "B": 0.25, "C": 0.375, "D": 0.25})


def test_leave_one_out_drops_every_type_once():
    case = make_case(["CT", "Pathology", "Laboratory"])
    variants = sens.leave_one_out(case)
    assert list(variants) == ["CT", "Pathology", "Laboratory"]
    assert variants["Pathology"].evidence_types == ["CT", "Laboratory"]
    assert variants["Pathology"].image_paths == ["CT.png", "Laboratory.png"]
    assert variants["Pathology"].findings == ["CT findings", "Laboratory findings"]


# ---------------------------------------------------------------------------
# Jensen-Shannon divergence
# ---------------------------------------------------------------------------
def test_jsd_of_identical_distributions_is_zero():
    assert sens.jsd([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.0, abs=1e-12)


def test_jsd_matches_its_definition():
    p, q = np.array([0.7, 0.1, 0.1, 0.1]), np.full(4, 0.25)
    m = (p + q) / 2
    expected = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
    assert sens.jsd(p, q) == pytest.approx(expected)


def test_jsd_is_symmetric_and_bounded_by_ln2():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, q = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
        value = sens.jsd(p, q)
        assert 0.0 <= value <= math.log(2)
        assert value == pytest.approx(sens.jsd(q, p))


def test_jsd_clips_zero_probabilities():
    value = sens.jsd([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    assert np.isfinite(value)
    assert value == pytest.approx(math.log(2), abs=1e-6)


def test_sensitivities_compare_each_leave_one_out_set_with_the_full_set():
    record = make_record("c1", {"CT": [0.25] * 4, "Pathology": [0.7, 0.1, 0.1, 0.1]})
    s = sens.sensitivities(record)
    assert s["CT"] == pytest.approx(0.0, abs=1e-12)
    assert s["Pathology"] == pytest.approx(sens.jsd([0.25] * 4, [0.7, 0.1, 0.1, 0.1]))


# ---------------------------------------------------------------------------
# NMSE and usage rates
# ---------------------------------------------------------------------------
def test_nmse_on_toy_data():
    s_text = np.array([0.1, 0.2])
    assert sens.nmse(s_text, np.array([0.1, 0.0])) == pytest.approx(0.04 / 0.05)
    assert sens.nmse(s_text, s_text) == pytest.approx(0.0)
    assert sens.nmse(s_text, np.zeros(2)) == pytest.approx(1.0)


def test_usage_rates_keep_ties_in_the_denominator():
    above, below = sens.usage_rates(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.2, 0.1, 0.3, 0.0]))
    assert (above, below) == (25.0, 50.0)


def test_paired_sensitivities_apply_the_case_and_type_filters():
    shifted = [0.7, 0.1, 0.1, 0.1]
    text = {
        "c1": make_record("c1", {"CT": shifted, "Pathology": shifted}),
        "c2": make_record("c2", {"CT": shifted}),  # a single visual CE type
        "c3": make_record("c3", {"CT": shifted, "Ultrasound": shifted}),  # Ultrasound is not analysed
        "c4": make_record("c4", {"CT": shifted, "MRI": shifted}),
        "c5": make_record("c5", {"CT": shifted, "MRI": shifted}),  # missing from the image run
    }
    image = {}
    for case_id in ("c1", "c2", "c3", "c4"):
        image[case_id] = make_record(case_id, dict.fromkeys(text[case_id]["leave_one_out"], [0.25] * 4))
    pairs = sens.paired_sensitivities(text, image)
    # CT: c1, c3, c4; Pathology (1 case) and MRI (1 paired case) have fewer than three cases.
    assert list(pairs) == ["CT"]
    assert pairs["CT"].shape == (3, 2)
    assert pairs["CT"][:, 0] == pytest.approx([sens.jsd([0.25] * 4, shifted)] * 3)
    assert pairs["CT"][:, 1] == pytest.approx([0.0] * 3, abs=1e-12)


def test_nmse_table_averages_the_ce_types():
    pairs = {
        "Qwen2.5-VL-7B": {
            "CT": np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]),
            "Pathology": np.array([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]),
        }
    }
    table = sens.nmse_table(pairs)
    row = table.loc["Qwen2.5-VL (7B)"]
    assert row["CT"] == pytest.approx(0.0)
    assert row["Microscopy"] == pytest.approx(1.0)
    assert row["Average"] == pytest.approx(0.5)
    assert np.isnan(row["MRI"])


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_run(path, records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records.values()))


def test_analyze_writes_tables_and_figures(tmp_path):
    rng = np.random.default_rng(1)
    types = ["Laboratory", "CT", "Pathology"]

    def run() -> dict[str, dict]:
        return {
            f"c{i}": make_record(f"c{i}", {m: list(rng.dirichlet(np.ones(4))) for m in types}) for i in range(6)
        }

    for setting in ("text", "image", "image_refined"):
        write_run(tmp_path / "runs" / setting / "Lingshu-7B.jsonl", run())
    args = argparse.Namespace(runs_dir=str(tmp_path / "runs"), output_dir=str(tmp_path / "report"), refined=True)
    sens.analyze(args)

    report = tmp_path / "report"
    for name in (
        "nmse.csv",
        "usage_rates.csv",
        "microscopy_refinement.csv",
        "scatter_Lingshu-7B.png",
        "scatter_ct_microscopy_Lingshu-7B.png",
        "usage_Lingshu-7B.png",
        "microscopy_refinement.png",
    ):
        assert (report / name).is_file(), name
    usage = (report / "usage_rates.csv").read_text().splitlines()
    assert len(usage) == 1 + len(types)
