from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from openai import OpenAIError

from medsyn import judge


class FakeClient:
    """Stands in for ``openai.OpenAI``; replays the given replies (the last one repeats)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(output_text=reply)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda seconds: None)


def test_ddx_prompt():
    prompt = judge.build_judge_prompt("ddx", "Sarcoidosis", "Tuberculosis, Lymphoma")
    assert prompt.startswith("You are an expert clinician and expert exam-grader. You are grading")
    inputs = "1) Final confirmed diagnosis: Sarcoidosis\n2) Differential diagnoses: Tuberculosis, Lymphoma\n"
    assert inputs in prompt
    assert "\n0: No suggestions are close or clinically related to the target.\n" in prompt
    assert prompt.endswith("\n\nOutput format\nScore: X\nRationale: <one sentence>")
    assert "{" not in prompt


def test_open_fdx_prompt():
    prompt = judge.build_judge_prompt("open_fdx", "Sarcoidosis", "Pulmonary sarcoidosis")
    inputs = "1) Final confirmed diagnosis: Sarcoidosis\n2) Generated diagnosis: Pulmonary sarcoidosis\n"
    assert inputs in prompt
    assert "\n1: Unrelated to the final confirmed diagnosis.\n" in prompt
    assert "\n0:" not in prompt
    assert prompt.endswith("\n\nOutput format\nScore: X\nRationale: <one sentence>")


def test_prompt_keeps_braces_in_inputs():
    prompt = judge.build_judge_prompt("open_fdx", "IgG4 {type 1}", "{unknown}")
    assert "diagnosis: IgG4 {type 1}\n" in prompt and "Generated diagnosis: {unknown}\n" in prompt
    with pytest.raises(ValueError):
        judge.build_judge_prompt("fdx", "a", "b")


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("Score: 4\nRationale: A near-miss.", (4, "A near-miss.")),
        ("score: 5", (5, None)),
        ("**Score:** 3\n**Rationale:** Same disease family.", (3, "Same disease family.")),
        ("The diagnosis is close to the target.", (None, None)),
        ("Score: X\nRationale: <one sentence>", (None, "<one sentence>")),
        ("Score: 7", (None, None)),
    ],
)
def test_parse_judgement(reply, expected):
    assert judge.parse_judgement(reply) == expected


@pytest.mark.parametrize(
    "task, response, sent",
    [
        ("ddx", "Differential diagnoses: Sarcoid, TB", "2) Differential diagnoses: Sarcoid, TB\n"),
        ("ddx", "鉴别诊断：克罗恩病，肠结核", "2) Differential diagnoses: 克罗恩病，肠结核\n"),
        ("open_fdx", "Most likely diagnosis: Sarcoidosis.", "2) Generated diagnosis: Sarcoidosis.\n"),
        ("open_fdx", "最可能诊断：克罗恩病", "2) Generated diagnosis: 克罗恩病\n"),
        ("open_fdx", "Sarcoidosis", "2) Generated diagnosis: Sarcoidosis\n"),
    ],
)
def test_answer_prefix_is_stripped(task, response, sent):
    client = FakeClient("Score: 5\nRationale: Exact.")
    judge.judge_case(client, task, "Sarcoidosis", response)
    assert sent in client.calls[0]["input"][0]["content"]


@pytest.mark.parametrize("response", ["", "   ", None, "Differential diagnoses:  "])
def test_empty_prediction_scores_zero_without_api_call(response):
    client = FakeClient("Score: 5\nRationale: Exact.")
    score, _ = judge.judge_case(client, "ddx", "Sarcoidosis", response)
    assert score == 0
    assert client.calls == []


def test_retries_api_errors_and_unparseable_replies():
    client = FakeClient(OpenAIError("rate limited"), "", "It is close.", "Score: 4\nRationale: Near miss.")
    score, rationale = judge.judge_case(client, "ddx", "Sarcoidosis", "Differential diagnoses: Sarcoid")
    assert (score, rationale) == (4, "Near miss.")
    assert len(client.calls) == 4
    call = client.calls[-1]
    assert call["model"] == "gpt-5"
    assert call["reasoning"] == {"effort": "low"}
    assert call["max_output_tokens"] == judge.MAX_OUTPUT_TOKENS
    assert "2) Differential diagnoses: Sarcoid\n" in call["input"][0]["content"]


def test_gives_up_after_max_attempts():
    client = FakeClient("I cannot grade this.")
    assert judge.judge_case(client, "open_fdx", "Sarcoidosis", "Lymphoma") == (None, None)
    assert len(client.calls) == judge.MAX_ATTEMPTS


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def test_judge_file_is_resumable(tmp_path):
    predictions = tmp_path / "GPT-5.2.jsonl"
    output = tmp_path / "GPT-5.2.judge.jsonl"
    _write_jsonl(
        predictions,
        [
            {"case_id": "c1", "language": "en", "response": "Differential diagnoses: Sarcoidosis"},
            {"case_id": "c2", "language": "zh", "response": "鉴别诊断：结节病"},
            {"case_id": "c3", "language": "en", "response": ""},
        ],
    )
    _write_jsonl(
        output,
        [
            {"case_id": "c1", "language": "en", "score": 5, "rationale": "Exact.", "judge_model": "gpt-5"},
            {"case_id": "c2", "language": "zh", "score": None, "rationale": None, "judge_model": "gpt-5"},
        ],
    )
    ground_truths = {"c1": "Sarcoidosis", "c2": "结节病", "c3": "Lymphoma"}
    client = FakeClient("Score: 4\nRationale: Close.")
    judge.judge_file(client, "ddx", predictions, output, ground_truths, workers=2)

    assert len(client.calls) == 1  # c1 is already scored and c3 is empty
    records = judge.read_jsonl(output)
    assert {cid: r["score"] for cid, r in records.items()} == {"c1": 5, "c2": 4, "c3": 0}
    assert records["c2"]["language"] == "zh" and records["c2"]["judge_model"] == "gpt-5"


def test_cli_requires_generations(tmp_path):
    with pytest.raises(SystemExit):
        judge.main(["--task", "ddx", "--model", "GPT-5.2", "--output-dir", str(tmp_path)])
