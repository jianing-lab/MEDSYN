"""Tests of the physician evaluation interface and its scoring (Appendix C)."""

from __future__ import annotations

import base64
import csv
import io
import json
import re

import pytest
from PIL import Image

from medsyn import human_eval
from medsyn.constants import OPTION_LETTERS
from medsyn.data import Case

N_CASES = 7


@pytest.fixture
def cases(tmp_path, monkeypatch):
    ct, lab = tmp_path / "ct.png", tmp_path / "lab.png"
    Image.new("RGB", (2400, 1200), (40, 40, 40)).save(ct)
    Image.new("RGBA", (300, 500), (255, 255, 255, 0)).save(lab)
    cases = [
        Case(
            case_id=f"CASE{k:03d}",
            language="en",
            source="synthetic",
            specialty="Neurology",
            specialty_group="Neurology & Psychiatry",
            history=f"History of case {k}.",
            evidence_types=["CT", "Laboratory"],
            evidence_categories=["CT", "Laboratory"],
            findings=["CT finding.", "Laboratory finding."],
            image_paths=[str(ct), str(lab)],
            options={letter: f"Diagnosis {letter}{k}" for letter in OPTION_LETTERS},
            answer=OPTION_LETTERS[k % 4],
            final_diagnosis=f"Reported final diagnosis {k}",
        )
        for k in range(N_CASES)
    ]
    monkeypatch.setattr(human_eval, "load_cases", lambda *args, **kwargs: cases)
    return cases


def study_data(page: str) -> dict:
    """The study description and the case blocks (practice cases first) embedded in the page."""
    study = json.loads(re.search(r'<script type="application/json" id="study">(.*?)</script>', page).group(1))
    blocks = re.findall(r'<script type="application/json" class="case-data">(.*?)</script>', page)
    cases = [json.loads(block) for block in blocks]
    n_practice = len(study["practice"])
    assert [c["id"] for c in cases] == study["practice"] + study["cases"]
    return {**study, "practice": cases[:n_practice], "cases": cases[n_practice:]}


def test_select_cases_holds_out_practice_cases(cases):
    practice, evaluated = human_eval.select_cases(cases, None, seed=42)
    assert len(practice) == human_eval.N_PRACTICE
    assert len(evaluated) == N_CASES - human_eval.N_PRACTICE
    assert not {c.case_id for c in practice} & {c.case_id for c in evaluated}
    assert human_eval.select_cases(cases, 3, seed=42) == (practice, evaluated[:3])


def test_build_writes_offline_page_without_answer_key(cases, tmp_path):
    output = tmp_path / "human_eval.html"
    human_eval.main(["build", "--subset", "en", "--cases", "4", "--seed", "42", "--output", str(output)])
    page = output.read_text(encoding="utf-8")
    study = study_data(page)

    assert len(study["practice"]) == 2 and len(study["cases"]) == 4
    assert study["fields"] == list(human_eval.CSV_FIELDS)
    for case in study["practice"] + study["cases"]:
        assert set(case) == {"id", "language", "history", "evidence", "options"}
        assert list(case["options"]) == list(OPTION_LETTERS)

    # No answer key: neither answer letters nor the reported diagnoses are embedded.
    assert '"answer"' not in page
    assert all(c.final_diagnosis not in page for c in cases)

    # Self-contained: no external resources.
    assert not re.search(r"https?://|<link\b|@import", page)

    # Interface elements of Figure 16 and Appendix E.3.3.
    for element in ('id="ddx"', 'id="reveal"', 'id="fdx"', 'id="flag"', 'id="flag-note"', "data-export"):
        assert element in page
    assert "Diagnostic Investigations" in page and "Clinical History" in page
    assert "not included in the evaluation" in page


def test_case_text_cannot_break_out_of_the_data_block(cases):
    cases[0].history = 'Pain.</script><script>alert("x")</script> <!-- end'
    page = human_eval.build_html(cases[1:3], cases[:1])
    assert page.count("</script>") == 1 + 3 + 1  # study block, three case blocks, application script
    assert study_data(page)["cases"][0]["history"] == cases[0].history


def test_images_are_embedded_as_downscaled_jpeg(cases, tmp_path):
    output = tmp_path / "human_eval.html"
    human_eval.main(["build", "--output", str(output)])
    evidence = study_data(output.read_text(encoding="utf-8"))["cases"][0]["evidence"]
    assert [e["type"] for e in evidence] == ["CT", "Laboratory"]
    prefix = "data:image/jpeg;base64,"
    assert all(e["src"].startswith(prefix) for e in evidence)
    ct = Image.open(io.BytesIO(base64.b64decode(evidence[0]["src"][len(prefix) :])))
    assert ct.format == "JPEG" and ct.size == (human_eval.MAX_IMAGE_SIDE, human_eval.MAX_IMAGE_SIDE // 2)


def test_export_uses_the_csv_columns():
    for field in human_eval.CSV_FIELDS:
        assert f"{field}:" in human_eval.PAGE


def test_format_ddx():
    text = " Pulmonary embolism,  pneumonia\nPneumothorax, "
    expected = "Differential diagnoses: Pulmonary embolism, pneumonia, Pneumothorax"
    assert human_eval.format_ddx(text) == expected


def write_export(path, rows):
    """Write responses like the interface does (UTF-8 BOM, all fields quoted, CRLF)."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=human_eval.CSV_FIELDS, quoting=csv.QUOTE_ALL, lineterminator="\r\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in human_eval.CSV_FIELDS})


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_score_round_trip(cases, tmp_path):
    right, wrong, skipped = cases[1], cases[2], cases[3]
    wrong_letter = next(letter for letter in OPTION_LETTERS if letter != wrong.answer)
    responses = tmp_path / "responses.csv"
    write_export(
        responses,
        [
            {
                "case_id": right.case_id,
                "differential_diagnosis": "Stroke, migraine",
                "selected_option": right.answer,
            },
            {
                "case_id": wrong.case_id,
                "differential_diagnosis": "Sepsis",
                "selected_option": wrong_letter.lower(),
                "ambiguity_flag": "1",
                "ambiguity_note": 'Low-quality images, "blurred"',
            },
            {"case_id": skipped.case_id, "differential_diagnosis": "", "selected_option": ""},
        ],
    )
    human_eval.main(["score", "--responses", str(responses), "--output-dir", str(tmp_path / "outputs")])

    fdx = read_jsonl(tmp_path / "outputs" / "fdx" / "image" / "Physician.jsonl")
    assert [r["case_id"] for r in fdx] == [right.case_id, wrong.case_id, skipped.case_id]
    assert [r["correct"] for r in fdx] == [True, False, False]
    assert fdx[1]["prediction"] == wrong_letter and fdx[1]["answer"] == wrong.answer
    assert fdx[2]["response"] == "" and fdx[2]["prediction"] is None
    assert fdx[0] == {
        "case_id": right.case_id,
        "language": "en",
        "model": "Physician",
        "task": "fdx",
        "setting": "image",
        "response": right.answer,
        "prediction": right.answer,
        "answer": right.answer,
        "correct": True,
    }

    ddx = read_jsonl(tmp_path / "outputs" / "ddx" / "image" / "Physician.jsonl")
    assert [r["response"] for r in ddx] == [
        "Differential diagnoses: Stroke, migraine",
        "Differential diagnoses: Sepsis",
        "",
    ]
    assert {r["task"] for r in ddx} == {"ddx"} and {r["model"] for r in ddx} == {"Physician"}


def test_score_rejects_invalid_option(cases, tmp_path):
    responses = tmp_path / "responses.csv"
    write_export(responses, [{"case_id": cases[0].case_id, "selected_option": "E"}])
    with pytest.raises(ValueError, match="invalid option"):
        human_eval.main(["score", "--responses", str(responses), "--output-dir", str(tmp_path)])
