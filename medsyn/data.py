"""Loading the MEDSYN benchmark.

The benchmark is hosted on the Hugging Face Hub (``Frank-xd/MEDSYN``); each row
is one clinical case::

    from medsyn.data import load_cases
    cases = load_cases("en")          # "en", "zh" or "all"
    case = cases[0]
    case.history, case.evidence_types, case.image_paths, case.options, case.answer
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .constants import DEFAULT_DATASET, LANGUAGES


@dataclass
class Case:
    case_id: str
    language: str
    source: str
    specialty: str
    specialty_group: str
    history: str
    evidence_types: list[str]
    evidence_categories: list[str]
    findings: list[str]
    image_paths: list[str]
    options: dict[str, str]
    answer: str
    final_diagnosis: str

    def subset(self, keep: Iterable[int]) -> "Case":
        """Return a copy that only keeps the visual CE at the given indices."""
        keep = list(keep)
        return Case(
            case_id=self.case_id,
            language=self.language,
            source=self.source,
            specialty=self.specialty,
            specialty_group=self.specialty_group,
            history=self.history,
            evidence_types=[self.evidence_types[i] for i in keep],
            evidence_categories=[self.evidence_categories[i] for i in keep],
            findings=[self.findings[i] for i in keep],
            image_paths=[self.image_paths[i] for i in keep],
            options=dict(self.options),
            answer=self.answer,
            final_diagnosis=self.final_diagnosis,
        )


def default_cache_dir() -> Path:
    """Image cache root: ``$MEDSYN_CACHE``, or ``~/.cache/medsyn`` by default."""
    root = os.environ.get("MEDSYN_CACHE", Path.home() / ".cache" / "medsyn")
    return Path(root)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def load_cases(
    subset: str = "all",
    dataset: str = DEFAULT_DATASET,
    cache_dir: str | os.PathLike | None = None,
    revision: str | None = None,
    case_ids: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[Case]:
    """Load MEDSYN cases.

    Args:
        subset: ``"en"`` (398 cases), ``"zh"`` (54 cases) or ``"all"`` (452 cases).
        dataset: Hub dataset id or a local path understood by ``datasets.load_dataset``.
        cache_dir: where images are written as PNG files (VLMEvalKit models consume file paths).
        revision: optional dataset revision.
        case_ids: optional subset of case ids to keep.
        limit: optional number of leading cases to load.
    """
    from datasets import load_dataset

    if subset not in (*LANGUAGES, "all"):
        raise ValueError(f"subset must be one of {LANGUAGES + ('all',)}, got {subset!r}")
    config = "default" if subset == "all" else subset
    ds = load_dataset(dataset, config, split="test", revision=revision)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    wanted = set(case_ids) if case_ids is not None else None

    image_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    image_root = image_root / "images"
    cases = []
    for row in ds:
        if wanted is not None and row["case_id"] not in wanted:
            continue
        case_dir = image_root / row["case_id"]
        paths = []
        for k, (etype, image) in enumerate(zip(row["evidence_types"], row["images"])):
            path = case_dir / f"{k:02d}_{_safe(etype)}.png"
            if not path.exists():
                case_dir.mkdir(parents=True, exist_ok=True)
                image.save(path)
            paths.append(str(path))
        cases.append(
            Case(
                case_id=row["case_id"],
                language=row["language"],
                source=row["source"],
                specialty=row["specialty"],
                specialty_group=row["specialty_group"],
                history=row["clinical_history"],
                evidence_types=list(row["evidence_types"]),
                evidence_categories=list(row["evidence_categories"]),
                findings=list(row["findings"]),
                image_paths=paths,
                options={k: row["options"][k] for k in ("A", "B", "C", "D")},
                answer=row["answer"],
                final_diagnosis=row["final_diagnosis"],
            )
        )
    if wanted is not None:
        missing = wanted - {c.case_id for c in cases}
        if missing:
            raise KeyError(f"Unknown case ids: {sorted(missing)[:5]}")
    return cases
