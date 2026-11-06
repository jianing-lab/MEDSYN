import json
import os
import sys
import types

import pytest

from medsyn import models, run_eval
from medsyn.constants import PAPER_MODELS
from medsyn.data import Case
from medsyn.models import MODELS, GenerationError, ModelSpec, build_message, get_spec
from medsyn.prompts import NO_HISTORY, REFINED_FDX_REMINDER, REFINED_FDX_SYSTEM_PROMPT, SYSTEM_PROMPTS

OPTIONS = {"A": "Breast sarcoidosis", "B": "Breast histoplasmosis", "C": "Mastitis", "D": "Lymphoma"}
MODEL = "Qwen2.5-VL-7B"


def make_case(case_id, language="en", evidence_types=("CT", "Laboratory"), history=None, answer="B"):
    if history is None:
        history = f"History of {case_id}: a 53-year-old woman with breast pain."
    return Case(
        case_id=case_id,
        language=language,
        source="NEJM" if language == "en" else "CMJ",
        specialty="Infectious diseases",
        specialty_group="Infectious & Tropical Diseases",
        history=history,
        evidence_types=list(evidence_types),
        evidence_categories=list(evidence_types),
        findings=[f"{etype} finding of {case_id}." for etype in evidence_types],
        image_paths=[f"/images/{case_id}/{k:02d}.png" for k in range(len(evidence_types))],
        options=dict(OPTIONS),
        answer=answer,
        final_diagnosis=OPTIONS[answer],
    )


CASES = [
    make_case("en1", evidence_types=("CT", "Pathology", "Laboratory")),
    make_case("en2", answer="A"),
    make_case("en3", history=""),
    make_case("zh1", language="zh", evidence_types=("MRI",)),
]


class FakeModel:
    def __init__(self, respond=lambda call: "B"):
        self.respond = respond
        self.calls = []

    def generate(self, image_paths, text, system_prompt, max_new_tokens):
        call = {"images": list(image_paths), "text": text, "system": system_prompt,
                "max_new_tokens": max_new_tokens}
        self.calls.append(call)
        return self.respond(call)


class FakeTokenizer:
    """Whitespace tokenizer over a vocabulary of 1000 tokens."""

    all_special_ids = [0]

    def __len__(self):
        return 1000

    def encode(self, text, add_special_tokens=False):
        return [1] * len(text.split())

    def decode(self, ids, **kwargs):
        return " ".join(f"tok{i}" for i in ids)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Runs the CLI on synthetic cases with a fake model; returns (run, state, output_dir)."""
    state = {"cases": list(CASES), "model": FakeModel()}

    def load_cases(subset, dataset, limit=None):
        return [c for c in state["cases"] if subset == "all" or c.language == subset][:limit]

    monkeypatch.setattr(run_eval, "load_cases", load_cases)
    monkeypatch.setattr(run_eval, "build_model", lambda *args: state["model"])
    monkeypatch.setattr(run_eval, "load_tokenizer", lambda name: FakeTokenizer())

    def run(*argv, model=MODEL):
        run_eval.main(["--model", model, "--output-dir", str(tmp_path), *argv])

    return run, state, tmp_path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def case_ids(path):
    return [record["case_id"] for record in read(path)]


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------
def test_image_evidence():
    case = CASES[0]
    request = run_eval.build_request(case, "fdx")
    assert request.image_paths == case.image_paths
    assert request.system_prompt == SYSTEM_PROMPTS["en"]["fdx"]
    assert case.history in request.text
    assert not any(finding in request.text for finding in case.findings)
    assert "(B) Breast histoplasmosis" in request.text


def test_text_evidence_replaces_images_by_findings():
    case = CASES[0]
    request = run_eval.build_request(case, "fdx", evidence="text")
    assert request.image_paths == []
    for etype, finding in zip(case.evidence_types, case.findings):
        assert f"{etype} Findings: {finding}" in request.text


def test_history_modes():
    case = CASES[0]
    assert case.history in run_eval.build_request(case, "fdx", history="clinical").text
    assert NO_HISTORY["en"] in run_eval.build_request(CASES[2], "fdx", history="clinical").text

    removed = run_eval.build_request(case, "fdx", history="remove").text
    assert case.history not in removed and NO_HISTORY["en"] not in removed
    assert removed.startswith("CT imaging studies are performed.")

    def random_text(seed):
        request = run_eval.build_request(case, "fdx", history="random", tokenizer=FakeTokenizer(), seed=seed)
        return request.text

    text = random_text(0)
    sampled = text.split("\n\n")[0].split()
    assert case.history not in text
    assert len(sampled) == len(case.history.split()) and all(t.startswith("tok") for t in sampled)
    assert random_text(0) == text and random_text(1) != text


def test_refined_prompt_and_pathology_reminder(env):
    run, state, out = env
    run("--task", "fdx", "--subset", "en", "--prompt", "refined")
    calls = state["model"].calls
    assert all(call["system"] == REFINED_FDX_SYSTEM_PROMPT for call in calls)
    assert [REFINED_FDX_REMINDER in call["text"] for call in calls] == [True, False, False]

    default = run_eval.build_request(CASES[0], "fdx")
    assert default.system_prompt == SYSTEM_PROMPTS["en"]["fdx"]
    assert REFINED_FDX_REMINDER not in default.text


def test_chinese_cases_use_chinese_prompts(env):
    run, state, out = env
    run("--task", "ddx", "--subset", "zh")
    (call,) = state["model"].calls
    assert call["system"] == SYSTEM_PROMPTS["zh"]["ddx"]
    assert "鉴别诊断" in call["text"]


# ---------------------------------------------------------------------------
# Runs and output files
# ---------------------------------------------------------------------------
def test_fdx_records_and_accuracy(env, capsys):
    run, state, out = env
    run("--task", "fdx", "--subset", "all")
    records = read(out / "fdx" / "image" / f"{MODEL}.jsonl")
    assert [r["case_id"] for r in records] == ["en1", "en2", "en3", "zh1"]
    assert records[0] == {
        "case_id": "en1", "language": "en", "model": MODEL, "task": "fdx", "setting": "image",
        "response": "B", "prediction": "B", "answer": "B", "correct": True,
    }
    assert [r["correct"] for r in records] == [True, False, True, True]
    assert {call["max_new_tokens"] for call in state["model"].calls} == {64}
    assert capsys.readouterr().out.splitlines() == [
        f"FDx selection accuracy ({MODEL}, image):",
        "  en    66.67%  (2/3)",
        "  zh   100.00%  (1/1)",
        "  all   75.00%  (3/4)",
    ]


def test_unparsable_answer_is_incorrect(env):
    run, state, out = env
    state["model"] = FakeModel(lambda call: "A 53-year-old woman with granulomas.")
    run("--task", "fdx", "--subset", "en", "--limit", "1")
    (record,) = read(out / "fdx" / "image" / f"{MODEL}.jsonl")
    assert record["prediction"] is None and record["correct"] is False


def test_resume_skips_finished_cases(env, monkeypatch):
    run, state, out = env
    state["cases"] = CASES[:2]
    run("--task", "fdx", "--subset", "en")
    assert len(state["model"].calls) == 2

    state["cases"] = CASES[:3]
    state["model"] = FakeModel()
    run("--task", "fdx", "--subset", "en")
    assert [call["text"] for call in state["model"].calls] == [run_eval.build_request(CASES[2], "fdx").text]

    monkeypatch.setattr(run_eval, "build_model", lambda *args: pytest.fail("no case left to run"))
    run("--task", "fdx", "--subset", "en")
    assert case_ids(out / "fdx" / "image" / f"{MODEL}.jsonl") == ["en1", "en2", "en3"]


def test_failed_requests_are_not_saved(env, capsys):
    run, state, out = env

    def respond(call):
        if "en2" in call["text"]:
            raise GenerationError("Failed to obtain answer via API.")
        return "C"

    state["model"] = FakeModel(respond)
    run("--task", "fdx", "--subset", "en")
    assert case_ids(out / "fdx" / "image" / f"{MODEL}.jsonl") == ["en1", "en3"]
    assert "1 cases got no response" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options, setting",
    [
        ([], "image"),
        (["--evidence", "text"], "text"),
        (["--history", "remove"], "image_remove-text"),
        (["--history", "random"], "image_random-text"),
        (["--prompt", "refined"], "image_refined"),
        (["--evidence", "text", "--history", "remove"], "text_remove-text"),
    ],
)
def test_setting_names(env, options, setting):
    run, state, out = env
    run("--task", "fdx", "--subset", "en", *options)
    assert {r["setting"] for r in read(out / "fdx" / setting / f"{MODEL}.jsonl")} == {setting}


def test_open_fdx_consumes_the_ddx_responses(env):
    run, state, out = env
    state["model"] = FakeModel(lambda call: f"Differential diagnoses: diagnosis-{len(state['model'].calls)}")
    run("--task", "ddx", "--subset", "en")
    ddx = {r["case_id"]: r["response"] for r in read(out / "ddx" / "image" / f"{MODEL}.jsonl")}
    assert {call["max_new_tokens"] for call in state["model"].calls} == {1024}

    state["model"] = FakeModel(lambda call: "Most likely diagnosis: Breast histoplasmosis")
    run("--task", "open_fdx", "--subset", "en")
    calls = state["model"].calls
    assert len(calls) == 3
    for case, call in zip(CASES, calls):
        assert ddx[case.case_id] in call["text"]
        assert call["system"] == SYSTEM_PROMPTS["en"]["ddx"]
        assert call["images"] == case.image_paths
    records = read(out / "open_fdx" / "image" / f"{MODEL}.jsonl")
    assert [r["task"] for r in records] == ["open_fdx"] * 3 and "prediction" not in records[0]


def test_open_fdx_needs_the_ddx_file(env):
    run, state, out = env
    with pytest.raises(SystemExit, match="ddx"):
        run("--task", "open_fdx", "--subset", "en")


def test_dry_run_prints_requests_without_loading_the_model(env, monkeypatch, capsys):
    run, state, out = env
    monkeypatch.setattr(run_eval, "build_model", lambda *args: pytest.fail("dry run loaded the model"))
    run("--task", "fdx", "--subset", "en", "--limit", "2", "--dry-run", model="DeepSeek-VL2")
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["case_id"] for line in lines] == ["en1", "en2"]
    first = lines[0]
    assert first["max_new_tokens"] == 64
    assert first["system_prompt"] is None
    assert [item["value"] for item in first["message"][:-1]] == CASES[0].image_paths
    text = first["message"][-1]["value"]
    assert text == SYSTEM_PROMPTS["en"]["fdx"] + "\n\n" + run_eval.build_request(CASES[0], "fdx").text
    assert not (out / "fdx").exists()


def test_custom_checkpoint(env):
    run, state, out = env
    run("--task", "fdx", "--subset", "en", "--model-path", "ckpt/sft", "--model-family", "qwen2.5-vl",
        model="Qwen2.5-VL-7B-SFT")
    assert (out / "fdx" / "image" / "Qwen2.5-VL-7B-SFT.jsonl").exists()
    assert get_spec("Qwen2.5-VL-7B-SFT", "ckpt/sft", "qwen2.5-vl") == ModelSpec("qwen2.5-vl", "ckpt/sft")


@pytest.mark.parametrize(
    "options",
    [
        ["--model", "GPT-4"],
        ["--model", "x", "--model-path", "ckpt"],
        ["--model", MODEL, "--model-family", "qwen2.5-vl"],
        ["--model", "x", "--model-path", "ckpt", "--model-family", "openai"],
        ["--model", MODEL, "--prompt", "refined", "--subset", "zh"],
        ["--model", MODEL, "--prompt", "refined", "--task", "ddx"],
        ["--model", MODEL, "--prompt", "refined", "--evidence", "text"],
    ],
)
def test_invalid_arguments(options):
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--task", "fdx", "--subset", "en", *options])


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
def test_registry_covers_the_paper_models():
    assert list(MODELS) == list(PAPER_MODELS)
    assert MODELS["HuatuoGPT-Vision-7B"].family == MODELS["Lingshu-7B"].family == "qwen2.5-vl"
    assert MODELS["GPT-o3"].max_new_tokens("fdx") == 16384
    assert MODELS["Claude-Opus-4.5"].max_new_tokens("fdx") == 64
    assert MODELS["Qwen3-VL-8B"].max_new_tokens("ddx") == 1024


def test_system_prompt_is_inlined_for_models_without_a_system_role():
    system, message = build_message(MODELS["Med-Mantis"], ["a.png"], "question", "system")
    assert system is None
    assert message == [{"type": "image", "value": "a.png"}, {"type": "text", "value": "system\n\nquestion"}]
    system, message = build_message(MODELS["Qwen3-VL-8B"], [], "question", "system")
    assert system == "system" and message == [{"type": "text", "value": "question"}]


@pytest.fixture
def fake_vlmeval(monkeypatch):
    """Stand-ins for the VLMEvalKit classes of the registry, with the attributes the wrapper sets."""

    class Base:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.system_prompt = None
            self.generate_kwargs = {"max_new_tokens": 2048}
            self.kwargs = {"max_new_tokens": 2048}
            self.max_tokens = 2048
            self.messages = []

        def generate(self, message, dataset=None):
            self.messages.append(message)
            return "B"

    class API(Base):
        fail_msg = "Failed to obtain answer via API. "

    class InternVLModel:
        system_message = None

        def __init__(self):
            self.calls = []

        def chat(self, tokenizer, pixel_values, num_patches_list, question, generation_config):
            self.calls.append((pixel_values, num_patches_list, question, generation_config))
            return "C"

    class InternVL(Base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.tokenizer = None
            self.model = InternVLModel()

    vlm = types.SimpleNamespace(
        Qwen2VLChat=Base, Qwen3VLChat=Base, InternVLChat=InternVL, DeepSeekVL2=Base, Mantis=Base
    )
    api = types.SimpleNamespace(GPT4V=API, Claude3V=API, Gemini=API)
    monkeypatch.setitem(sys.modules, "vlmeval", types.ModuleType("vlmeval"))
    monkeypatch.setitem(sys.modules, "vlmeval.vlm", vlm)
    monkeypatch.setitem(sys.modules, "vlmeval.api", api)
    monkeypatch.setenv("VLMEVAL_MAX_IMAGE_SIZE", "")
    monkeypatch.delenv("VLMEVAL_MAX_IMAGE_SIZE")  # restored after the test
    return API


def test_vlmeval_model_sets_system_prompt_and_budget(fake_vlmeval):
    qwen = models.build_model("Qwen2.5-VL-7B")
    assert qwen.backend.init_kwargs == {"model_path": "Qwen/Qwen2.5-VL-7B-Instruct", "do_sample": False}
    assert qwen.generate(["a.png"], "question", "system", 64) == "B"
    assert qwen.backend.system_prompt == "system"
    assert qwen.backend.generate_kwargs["max_new_tokens"] == 64
    assert qwen.backend.messages[-1] == [
        {"type": "image", "value": "a.png"}, {"type": "text", "value": "question"}
    ]

    internvl = models.build_model("InternVL3.5-8B")
    assert internvl.generate([], "question", "system", 1024) == "C"
    pixel_values, _, question, config = internvl.backend.model.calls[-1]
    assert pixel_values is None and question == "question"
    assert internvl.backend.model.system_message == "system"
    assert config["max_new_tokens"] == 1024 and config["do_sample"] is False
    assert internvl.generate(["a.png"], "question", "system", 64) == "B"
    assert internvl.backend.system_prompt == "system"
    assert internvl.backend.messages[-1][0] == {"type": "image", "value": "a.png"}

    deepseek = models.build_model("DeepSeek-VL2-Tiny")
    deepseek.generate([], "question", "system", 64)
    assert deepseek.backend.system_prompt is None
    assert deepseek.backend.messages[-1][-1]["value"] == "system\n\nquestion"

    claude = models.build_model("Claude-Opus-4.5")
    assert claude.backend.init_kwargs["model"] == "claude-opus-4-5"
    assert claude.backend.init_kwargs["backend"] == "official"
    assert os.environ["VLMEVAL_MAX_IMAGE_SIZE"] == "5000000"
    claude.generate([], "question", "system", 16)
    assert claude.backend.system_prompt == "system" and claude.backend.max_tokens == 16


def test_vlmeval_model_raises_on_api_failure(fake_vlmeval, monkeypatch):
    monkeypatch.setattr(fake_vlmeval, "generate", lambda self, message, dataset=None: self.fail_msg)
    gpt = models.build_model("GPT-5.2")
    with pytest.raises(GenerationError):
        gpt.generate([], "question", "system", 16384)
