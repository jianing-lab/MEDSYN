import pytest

from medsyn.parsing import parse_choice, strip_ddx_prefix, strip_open_fdx_prefix, strip_reasoning


@pytest.mark.parametrize(
    "response, expected",
    [
        # letter only
        ("B", "B"),
        ("  c\n", "C"),
        ("(D)", "D"),
        ("A.", "A"),
        ("[B]", "B"),
        ("**C**", "C"),
        ("'D'", "D"),
        # letter with the option text
        ("B. Breast histoplasmosis", "B"),
        ("(B) Breast histoplasmosis", "B"),
        ("C) Granulomatous lobular mastitis", "C"),
        ("D: Granulomatous lobular mastitis", "D"),
        ("B.\nThe biopsy shows necrotizing granulomas.", "B"),
        # answer statements
        ("Answer: B", "B"),
        ("**Answer:** A", "A"),
        ("The answer is B.", "B"),
        ("The correct answer is (C) Granulomatous lobular mastitis.", "C"),
        ("I would choose option D because the biopsy is diagnostic.", "D"),
        ("The answer is A", "A"),
        ("Answer: B\n\nOption A is less likely given the biopsy.", "B"),
        ("The most likely diagnosis is (B) Breast histoplasmosis.", "B"),
        ("Considering (A) first, the answer is A... Final answer: C", "C"),
        ("The final answer is $\\boxed{D}$", "D"),
        # reasoning traces
        ("<think>Option A fits the history, but the biopsy ...</think>\n\nB", "B"),
        ("The biopsy excludes A and C.</think>\nD", "D"),
        # Chinese
        ("答案：B", "B"),
        ("答案是 C", "C"),
        ("正确答案为（A）", "A"),
        ("选B", "B"),
        ("选择D", "D"),
        ("正确选项为A", "A"),
        ("B选项", "B"),
        ("最终答案：C", "C"),
        ("Ｂ", "B"),
        ("（Ｄ）", "D"),
        ("C。", "C"),
        ("B、皮下胰岛素抵抗综合征", "B"),
    ],
)
def test_parse_choice(response, expected):
    assert parse_choice(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        "   ",
        "E",
        "Breast histoplasmosis",
        "BREAST HISTOPLASMOSIS",
        "A 53-year-old woman presented with a painful breast mass.",
        "A, B and C are all possible.",
        "The answer is a rare form of granulomatous mastitis.",
        "B-cell lymphoma",
        "Failed to obtain answer via API.",
        "[ERROR: No text response. Finish reason: MAX_TOKENS]",
        "<think>\nThe patient has a history of blood transfusion, so A and B are",
        "(A) is unlikely, whereas (B) fits the histology.",
        "The answer is A. On reflection, the answer is B.",
        "首先，患者是一名42岁女性，病史约10年。",
    ],
)
def test_parse_choice_returns_none_without_a_single_letter(response):
    assert parse_choice(response) is None


def test_strip_reasoning():
    assert strip_reasoning("<think>a</think> B") == "B"
    assert strip_reasoning("<THINK>truncated reasoning") == ""
    assert strip_reasoning("no tags") == "no tags"


@pytest.mark.parametrize(
    "response, expected",
    [
        ("Differential diagnoses: Sarcoidosis, Histoplasmosis", "Sarcoidosis, Histoplasmosis"),
        ("Differential diagnosis: Sarcoidosis", "Sarcoidosis"),
        ("**Differential diagnoses:** Sarcoidosis, TB", "Sarcoidosis, TB"),
        ("Differential diagnoses：克罗恩病，肠白塞病", "克罗恩病，肠白塞病"),
        ("鉴别诊断：克罗恩病，溃疡性结肠炎", "克罗恩病，溃疡性结肠炎"),
        ("Based on the biopsy findings ...\n\nDifferential diagnoses: Sarcoidosis, TB", "Sarcoidosis, TB"),
        ("Sarcoidosis, Histoplasmosis", "Sarcoidosis, Histoplasmosis"),
        ("<think>reasoning</think>Differential diagnoses: TB", "TB"),
    ],
)
def test_strip_ddx_prefix(response, expected):
    assert strip_ddx_prefix(response) == expected


@pytest.mark.parametrize(
    "response, expected",
    [
        ("Most likely diagnosis: Breast histoplasmosis.", "Breast histoplasmosis."),
        ("Most likely diagnosis: **Sarcoidosis**", "Sarcoidosis"),
        ("最可能诊断：克罗恩病", "克罗恩病"),
        ("最可能的诊断：克罗恩病", "克罗恩病"),
        ("The most likely diagnosis is sarcoidosis.", "The most likely diagnosis is sarcoidosis."),
    ],
)
def test_strip_open_fdx_prefix(response, expected):
    assert strip_open_fdx_prefix(response) == expected
