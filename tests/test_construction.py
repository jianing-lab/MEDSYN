"""Tests of the benchmark construction pipeline (Sections 3.1-3.2, Appendix A.2); no API calls."""

from __future__ import annotations

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest
from PIL import Image

from medsyn.constants import OPTION_LETTERS
from medsyn.construction import pipeline
from medsyn.construction import prompts as P
from medsyn.prompts import SYSTEM_PROMPTS

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
INPUT_PLACEHOLDERS = {
    "extraction": ("case_id", "background", "caption"),
    "summarization": ("case_id", "modality_string", "patient_background", "findings_sections"),
    "distractor": (
        "history_text",
        "imaging_text",
        "labs_text",
        "ground_truth_text",
        "differential_diagnoses_text",
    ),
}


def filled_prompts() -> dict[str, str]:
    return {
        "extraction": P.build_extraction_prompt("CASE-1", "<background>", "<caption>"),
        "summarization": P.build_summarization_prompt(
            "CASE-1", "CT, Pathology", "<background>", {"CT Findings": "<ct>", "Pathology Findings": "<path>"}
        ),
        "distractor": P.build_distractor_prompt("<history>", "<imaging>", "<labs>", "<truth>", "<a, b, c>"),
    }


@pytest.mark.parametrize("name", list(INPUT_PLACEHOLDERS))
def test_all_input_placeholders_are_filled(name):
    prompt = filled_prompts()[name]
    assert not [p for p in INPUT_PLACEHOLDERS[name] if "{" + p + "}" in prompt]
    assert "Here are some examples" not in prompt


def test_prompt_inputs_appear_in_place():
    prompts = filled_prompts()
    assert "- Case ID: CASE-1\n- Background: <background>\n- Caption: <caption>\n" in prompts["extraction"]
    assert (
        "- Modality: CT, Pathology (comma-separated; provided by dataset)\n"
        "- Patient Background: <background>\n"
        "- Findings sections (zero or more):\n"
        "  - CT Findings: <ct>\n"
        "  - Pathology Findings: <path>\n\nOutputs\n"
    ) in prompts["summarization"]
    assert "- Ground-truth final diagnosis: <truth>\n" in prompts["distractor"]
    assert "- Differential diagnoses (comma-separated): <a, b, c>\n" in prompts["distractor"]


def test_prompts_are_verbatim():
    extraction, summarization, distractor = P.EXTRACTION_PROMPT, P.SUMMARIZATION_PROMPT, P.DISTRACTOR_PROMPT
    assert extraction.startswith("You are an clinical information extraction assistant.\n\nTask\n")
    assert "- Join chunks with a DOUBLE line break: \\n\\n\n" in extraction
    assert "- Detect modalities from Caption first. If Caption is entirely absent,\n" in extraction
    modalities = "  CT, MRI, PET, Ultrasound, X-ray, Pathology, Clinical Photography, Other Imaging.\n"
    assert modalities in extraction
    assert extraction.endswith("4. Aggregate chunks per key with \\n\\n and return JSON only.")

    assert summarization.startswith("You are an expert medical summarization assistant.\n\nTask\n")
    assert "Patient Background Summary: <single concise paragraph>\n" in summarization
    assert 'For each input section "{modality_or_section_name} Findings":\n' in summarization
    assert "<{modality_or_section_name} Findings Summary>: <single concise paragraph>\n" in summarization
    assert summarization.endswith("- Do NOT output anything beyond the specified formats.")

    assert distractor.startswith("You are an expert clinician and adversarial exam-writer.\n\nGoal\n")
    sections = [
        "Goal",
        "Inputs",
        "Core rules",
        "1) Distractor constraints (must all be true)",
        "2) Make distractors confusing",
        "3) Remove lexical giveaways",
        "Output format (JSON only)",
    ]
    positions = [distractor.index(f"\n{s}\n") for s in sections]
    assert positions == sorted(positions)
    assert "- ALL distractors MUST be drawn from the differential list.\n" in distractor
    assert distractor.endswith(
        '{\n  "ground_truth": "<string: normalized primary diagnosis>",\n'
        '  "distractors": ["<string>", "<string>", "<string>"]\n}'
    )


def test_fill_is_single_pass_and_keeps_descriptive_placeholders():
    findings = {"CT Findings": "{case_id}"}
    prompt = P.build_summarization_prompt("{patient_background}", "CT", "history", findings)
    assert "- Case ID: {patient_background}\n" in prompt
    assert "  - CT Findings: {case_id}\n" in prompt
    assert prompt.count("{modality_or_section_name}") == 2
    with pytest.raises(KeyError):
        P.fill("Inputs: {a}", b="x")


# ---------------------------------------------------------------------------
# Parsing model responses
# ---------------------------------------------------------------------------
def test_parse_json_object_tolerates_fences_and_prose():
    assert pipeline.parse_json_object('```json\n{"a": "b"}\n```') == {"a": "b"}
    assert pipeline.parse_json_object('Here it is: {"a": {"b": 1}} Done.') == {"a": {"b": 1}}
    for text in ("no json here", "{not json}", "} {"):
        with pytest.raises(ValueError):
            pipeline.parse_json_object(text)


def test_parse_extraction():
    obj = {"Case ID": "C1", "Modality": "CT", "CT Findings": "Mass (Figure 1 caption)."}
    assert pipeline.parse_extraction(json.dumps(obj)) == obj
    with pytest.raises(ValueError, match="required"):
        pipeline.parse_extraction('{"Case ID": "C1"}')
    with pytest.raises(ValueError, match="flat"):
        pipeline.parse_extraction('{"Case ID": "C1", "Modality": "CT", "CT Findings": {"a": "b"}}')


def test_parse_summary():
    text = json.dumps(
        {
            "Case ID": "C1",
            "Patient Background Summary": " A 40-year-old man. ",
            "<CT Findings Summary>": "Mass in the pancreatic head.",
        }
    )
    assert pipeline.parse_summary(text, ["CT Findings"], has_background=True) == {
        "Patient Background Summary": "A 40-year-old man.",
        "CT Findings Summary": "Mass in the pancreatic head.",
    }
    with pytest.raises(ValueError, match="Laboratory Findings Summary"):
        pipeline.parse_summary(text, ["CT Findings", "Laboratory Findings"], has_background=True)


def test_parse_differential():
    text = "Differential diagnoses: Pancreatic adenocarcinoma, IgG4-related disease, lymphoma."
    assert pipeline.parse_differential(text) == "Pancreatic adenocarcinoma, IgG4-related disease, lymphoma"
    assert pipeline.parse_differential("鉴别诊断：溃疡性结肠炎，克罗恩病。") == "溃疡性结肠炎，克罗恩病"
    for text in ("Pancreatic adenocarcinoma", "Differential diagnoses: ."):
        with pytest.raises(ValueError):
            pipeline.parse_differential(text)


def test_parse_distractors():
    reply = {
        "ground_truth": " Ileocolic intussusception ",
        "distractors": ["Meckel diverticulum", "Colitis", "Volvulus"],
    }
    assert pipeline.parse_distractors(json.dumps(reply)) == {
        "ground_truth": "Ileocolic intussusception",
        "distractors": ["Meckel diverticulum", "Colitis", "Volvulus"],
    }
    for bad in (
        {"ground_truth": "A", "distractors": ["B", "C"]},
        {"ground_truth": "A", "distractors": ["B", "C", "a"]},
        {"ground_truth": "A", "distractors": ["B", "C", ""]},
        {"distractors": ["B", "C", "D"]},
    ):
        with pytest.raises(ValueError):
            pipeline.parse_distractors(json.dumps(bad))


class FakeClient:
    """Stands in for ``openai.OpenAI``: answers each Responses API call with ``reply(kwargs)``."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.responses = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=self.reply(kwargs))


def test_ask_retries_until_the_response_is_valid():
    replies = iter(["not json", '{"Case ID": "C1"}', '{"Case ID": "C1", "Modality": "CT"}'])
    client = FakeClient(lambda kwargs: next(replies))
    result = pipeline.ask(client, "gpt-5", "prompt", pipeline.parse_extraction)
    assert result == {"Case ID": "C1", "Modality": "CT"}
    assert len(client.calls) == 3 and client.calls[0] == {"model": "gpt-5", "input": "prompt"}

    client = FakeClient(lambda kwargs: "not json")
    with pytest.raises(ValueError):
        pipeline.ask(client, "gpt-5", "prompt", pipeline.parse_extraction)
    assert len(client.calls) == pipeline.MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# MCQ assembly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 3, 4, 7, 54, 398])
def test_balanced_positions(n):
    positions = pipeline.balanced_positions(n, seed=42)
    counts = Counter(positions)
    assert len(positions) == n and set(counts) <= {0, 1, 2, 3}
    assert max(counts.values()) - min(counts.get(p, 0) for p in range(4)) <= 1
    assert positions == pipeline.balanced_positions(n, seed=42)


def test_balanced_positions_depend_on_seed():
    assert pipeline.balanced_positions(398, seed=42) != pipeline.balanced_positions(398, seed=0)


def test_make_mcq_keeps_distractor_order():
    mcq = pipeline.make_mcq("C1", "Raw diagnosis.", "Truth", ["D1", "D2", "D3"], position=2)
    assert mcq == {
        "case_id": "C1",
        "final_diagnosis": "Raw diagnosis.",
        "options": {"A": "D1", "B": "D2", "C": "Truth", "D": "D3"},
        "answer": "C",
    }


def make_raw_case(root, case_id):
    case_dir = root / case_id
    case_dir.mkdir(parents=True)
    (case_dir / "background.txt").write_text(f"Background of {case_id}.", encoding="utf-8")
    (case_dir / "caption.txt").write_text("Figure 1. CT of the abdomen.", encoding="utf-8")
    (case_dir / "final_diagnosis.txt").write_text(f"Truth {case_id}.\n", encoding="utf-8")
    for etype in ("Laboratory", "CT"):
        Image.new("RGB", (8, 8)).save(case_dir / f"{etype}.png")
    return case_dir


def test_assemble_is_balanced_and_deterministic(tmp_path):
    for k in range(10):
        case_dir = make_raw_case(tmp_path, f"C{k:02d}")
        pipeline.write_json(
            case_dir / "distractors.json",
            {"ground_truth": f"Truth {k}", "distractors": [f"D{k}a", f"D{k}b", f"D{k}c"]},
        )
    mcqs = pipeline.assemble(tmp_path, seed=42)
    assert mcqs == pipeline.assemble(tmp_path, seed=42)
    assert [m["case_id"] for m in mcqs] == [f"C{k:02d}" for k in range(10)]
    for k, mcq in enumerate(mcqs):
        assert mcq["options"][mcq["answer"]] == f"Truth {k}"
        assert [v for v in mcq["options"].values() if v != f"Truth {k}"] == [f"D{k}a", f"D{k}b", f"D{k}c"]
        assert mcq["final_diagnosis"] == f"Truth C{k:02d}."
    counts = Counter(m["answer"] for m in mcqs)
    assert sorted(counts.values()) == [2, 2, 3, 3] and set(counts) == set(OPTION_LETTERS)


# ---------------------------------------------------------------------------
# End to end with a fake client
# ---------------------------------------------------------------------------
def fake_gpt5(kwargs) -> str:
    prompt = kwargs["input"]
    if isinstance(prompt, list):  # differential: images + DDx question
        return "Differential diagnoses: Truth, Mimic one, Mimic two, Mimic three."
    case_id = re.search(r"- Case ID: (\S+)", prompt)
    if prompt.startswith("You are an clinical information extraction"):
        return json.dumps(
            {
                "Case ID": case_id.group(1),
                "Modality": "CT",
                "Patient Background": "A 29-year-old woman with pruritus.",
                "Laboratory Findings": "Bilirubin 5.1 mg/dl.",
                "CT Findings": "Mass in the head of the pancreas (Figure 1 caption).",
            }
        )
    if prompt.startswith("You are an expert medical summarization"):
        return json.dumps(
            {
                "Patient Background Summary": "Young woman with pruritus.",
                "Laboratory Findings Summary": "Hyperbilirubinemia.",
                "CT Findings Summary": "Pancreatic head mass.",
            }
        )
    return '```json\n{"ground_truth": "Truth", "distractors": ["Mimic one", "Mimic two", "Mimic three"]}\n```'


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    client = FakeClient(fake_gpt5)
    monkeypatch.setattr("openai.OpenAI", lambda: client)
    root = tmp_path / "raw_cases"
    for case_id in ("C1", "C2"):
        make_raw_case(root, case_id)
    for step in ("extract", "summarize", "differential", "distractors"):
        pipeline.main([step, str(root)])
    output = tmp_path / "mcq.jsonl"
    pipeline.main(["assemble", str(root), "--output", str(output)])

    case_dir = root / "C1"
    summary = json.loads((case_dir / "summary.json").read_text())
    assert summary["CT Findings Summary"] == "Pancreatic head mass."
    differential = json.loads((case_dir / "differential.json").read_text())
    assert differential == {"differential_diagnoses": "Truth, Mimic one, Mimic two, Mimic three"}

    ddx_call = next(c for c in client.calls if isinstance(c["input"], list))
    content = ddx_call["input"][0]["content"]
    assert ddx_call["instructions"] == SYSTEM_PROMPTS["en"]["ddx"]
    assert [c["type"] for c in content] == ["input_image", "input_image", "input_text"]
    assert content[0]["image_url"].startswith("data:image/png;base64,")
    assert content[-1]["text"].startswith("Young woman with pruritus.\n\nCT imaging studies are performed.")

    distractor_prompt = client.calls[-1]["input"]
    assert "- Imaging findings: CT Findings:\nPancreatic head mass.\n" in distractor_prompt
    assert "- Laboratory findings: Hyperbilirubinemia.\n" in distractor_prompt
    assert "- Ground-truth final diagnosis: Truth C2.\n" in distractor_prompt

    mcqs = [json.loads(line) for line in output.read_text().splitlines()]
    assert [m["case_id"] for m in mcqs] == ["C1", "C2"]
    assert all(m["options"][m["answer"]] == "Truth" for m in mcqs)

    # Steps skip cases whose output already exists.
    n_calls = len(client.calls)
    pipeline.main(["extract", str(root)])
    assert len(client.calls) == n_calls
