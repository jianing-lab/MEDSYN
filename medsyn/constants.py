"""Shared constants of the MEDSYN benchmark."""

from __future__ import annotations

# Default location of the benchmark on the Hugging Face Hub.
DEFAULT_DATASET = "Frank-xd/MEDSYN"

LANGUAGES = ("en", "zh")

OPTION_LETTERS = ("A", "B", "C", "D")

# ---------------------------------------------------------------------------
# Clinical evidence (CE) categories (Figure 3a of the paper).
# Each visual CE in the benchmark carries a fine-grained type (e.g. "Ultrasound",
# "Electrocardiogram"); for analysis these are grouped into seven categories: Laboratory,
# Microscopy, CT, Clinical photography, X-ray, MRI and Others.
# ---------------------------------------------------------------------------
_TYPE_TO_CATEGORY = {
    "laboratory": "Laboratory",
    "pathology": "Microscopy",
    "ct": "CT",
    "clinical image": "Clinical photography",
    "x-ray": "X-ray",
    "mri": "MRI",
}


def ce_category(evidence_type: str) -> str:
    """Map a fine-grained visual CE type to one of the seven CE categories."""
    return _TYPE_TO_CATEGORY.get(evidence_type.strip().lower(), "Others")


# CE types analysed with Evidence Sensitivity (Table 12), with their display names.
SENSITIVITY_CE_TYPES = {
    "Laboratory": "Laboratory",
    "CT": "CT",
    "Pathology": "Microscopy",
    "MRI": "MRI",
    "Clinical Image": "Clinical Photography",
    "X-ray": "X-ray",
}

# ---------------------------------------------------------------------------
# Clinical specialties (Appendix A.4): 17 specialties following the UK General
# Medical Council, aggregated into 8 groups for analysis.
# ---------------------------------------------------------------------------
SPECIALTY_GROUPS = {
    "General & Emergency Medicine": ("General (internal) medicine", "Emergency medicine"),
    "Infectious & Tropical Diseases": ("Infectious diseases", "Tropical medicine"),
    "Haemato-Oncology": ("Haematology", "Medical oncology"),
    "Endocrinology, Rheumatology & Clinical Genetics": (
        "Endocrinology and diabetes mellitus",
        "Rheumatology",
        "Clinical genetics",
    ),
    "Neurology & Psychiatry": ("Neurology", "General psychiatry"),
    "Cardiology & Respiratory Medicine": ("Cardiology", "Respiratory medicine"),
    "Renal & Gastrointestinal Medicine": ("Renal medicine", "Gastroenterology"),
    "Obstetrics, Gynaecology & Paediatrics": ("Obstetrics and gynaecology", "Paediatrics"),
}

SPECIALTIES = tuple(s for group in SPECIALTY_GROUPS.values() for s in group)

# ---------------------------------------------------------------------------
# Models evaluated in the paper (Table 2), in the order of the table.
# Keys are the names accepted by ``--model``; values are the display names.
# ---------------------------------------------------------------------------
PAPER_MODELS = {
    # proprietary
    "Claude-Opus-4.5": "Claude Opus 4.5",
    "GPT-o3": "GPT-o3",
    "Gemini-2.5-Pro": "Gemini 2.5 Pro",
    "GPT-5.2": "GPT-5.2",
    "Gemini-2.5-Flash": "Gemini 2.5 Flash",
    # open-source, large (~70B)
    "InternVL3-78B": "InternVL3 (78B)",
    "Qwen2.5-VL-72B": "Qwen2.5-VL (72B)",
    # open-source, medium (~30B)
    "InternVL3.5-38B": "InternVL3.5 (38B)",
    "Qwen3-VL-32B": "Qwen3-VL (32B)",
    "DeepSeek-VL2": "DeepSeek-VL2 (27B)",
    # open-source, small (~7B)
    "Qwen3-VL-8B": "Qwen3-VL (8B)",
    "InternVL3.5-8B": "InternVL3.5 (8B)",
    "Med-Mantis": "Med-Mantis (8B)",
    "HuatuoGPT-Vision-7B": "HuatuoGPT-Vision (7B)",
    "Lingshu-7B": "Lingshu (7B)",
    "Qwen2.5-VL-7B": "Qwen2.5-VL (7B)",
    # open-source, tiny (~3B)
    "DeepSeek-VL2-Tiny": "DeepSeek-VL2 (3B)",
    "Qwen3-VL-2B": "Qwen3-VL (2B)",
}

# Model categories used in the clinical-specialty analysis (Figure 4).
MODEL_CATEGORIES = {
    "Proprietary": ("Claude-Opus-4.5", "GPT-o3", "Gemini-2.5-Pro", "GPT-5.2", "Gemini-2.5-Flash"),
    "Domain-specific": ("HuatuoGPT-Vision-7B", "Lingshu-7B", "Med-Mantis"),
    "Open-source Large": ("InternVL3-78B", "Qwen2.5-VL-72B"),
    "Open-source Medium": ("InternVL3.5-38B", "Qwen3-VL-32B", "DeepSeek-VL2"),
    "Open-source Small": (
        "Qwen3-VL-8B",
        "InternVL3.5-8B",
        "Qwen2.5-VL-7B",
        "DeepSeek-VL2-Tiny",
        "Qwen3-VL-2B",
    ),
}

# The three models used for the analyses in Section 4.3 (all Qwen2.5-VL based).
ANALYSIS_MODELS = {
    "Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct",
    "Lingshu-7B": "lingshu-medical-mllm/Lingshu-7B",
    "HuatuoGPT-Vision-7B": "FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL",
}
