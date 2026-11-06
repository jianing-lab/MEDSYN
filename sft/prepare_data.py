"""Build the training sets for general and targeted SFT (Section 4.3, Table 7, Appendix D.1).

Both settings use exactly 3,000 samples:

* ``general``:  3,000 samples drawn at random from PubMedVision.
* ``targeted``: a microscopy-heavy mixture of 1,500 samples from QUILT-LLaVA Visual Instruct 107K
  and 1,500 general medical samples from PubMedVision.

The source datasets are not redistributed; download them first:

* PubMedVision (Apache-2.0, https://huggingface.co/datasets/FreedomIntelligence/PubMedVision):
  ``PubMedVision_InstructionTuning_VQA.json`` plus the ``images_*.zip`` archives unpacked into
  ``<root>/images/``. Image paths in the JSON (``images/pmc_*.jpg``) are relative to ``<root>``.
* QUILT-LLaVA Visual Instruct 107K (CC BY-NC-ND 3.0, gated,
  https://huggingface.co/datasets/wisdomik/QUILT-LLaVA-Instruct-107K): ``quilt_instruct_107k.json``
  and the Quilt-1M image folder its image file names refer to.

Every source sample is reduced to its first image and its first question/answer turn, the question
receives an ``<image>`` placeholder if it has none, samples whose image is missing on disk are
dropped, and samples are de-duplicated by image path. The selected samples are shuffled and written
as a LLaVA-style JSON list::

    {"image": "/abs/path/img.jpg", "source": "quilt",
     "conversations": [{"from": "human", "value": "<image>\\n..."}, {"from": "gpt", "value": "..."}]}

Example::

    python sft/prepare_data.py --recipe targeted \\
        --pubmedvision-json PubMedVision/PubMedVision_InstructionTuning_VQA.json \\
        --pubmedvision-images PubMedVision \\
        --quilt-json Quilt-LLaVA/quilt_instruct_107k.json --quilt-images Quilt-LLaVA/quilt_instruct \\
        --output data/sft_targeted.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)

IMAGE_PLACEHOLDER = "<image>"

# Share of each source dataset in the training set (Appendix D.1).
RECIPES: dict[str, dict[str, float]] = {
    "general": {"pubmedvision": 1.0},
    "targeted": {"quilt": 0.5, "pubmedvision": 0.5},
}


def first_image(record: dict) -> str | None:
    """Relative path of the first image of a source record (a path or a list of paths)."""
    image = record.get("image")
    if isinstance(image, list):
        image = image[0] if image else None
    return image or None


def first_turn(conversations: list[dict]) -> tuple[str, str] | None:
    """The first human question and the first gpt answer that follows it."""
    question = None
    for turn in conversations:
        if turn.get("from") == "human" and question is None:
            question = turn.get("value", "").strip()
        elif turn.get("from") == "gpt" and question is not None:
            answer = turn.get("value", "").strip()
            return (question, answer) if question and answer else None
    return None


def to_sample(record: dict, image_root: Path, source: str) -> dict | None:
    """Convert a source record into a single-image, single-turn sample (``None`` if unusable)."""
    image = first_image(record)
    turn = first_turn(record.get("conversations", []))
    if image is None or turn is None:
        return None
    path = image_root / image
    if not path.is_file():
        return None
    question, answer = turn
    if IMAGE_PLACEHOLDER not in question:
        question = f"{IMAGE_PLACEHOLDER}\n{question}"
    return {
        "image": str(path.resolve()),
        "source": source,
        "conversations": [{"from": "human", "value": question}, {"from": "gpt", "value": answer}],
    }


def load_pool(json_path: Path, image_root: Path, source: str) -> list[dict]:
    """All usable samples of one source dataset, de-duplicated by image path (first occurrence kept)."""
    with open(json_path, encoding="utf-8") as f:
        records = json.load(f)
    pool, seen = [], set()
    for record in records:
        sample = to_sample(record, image_root, source)
        if sample is None or sample["image"] in seen:
            continue
        seen.add(sample["image"])
        pool.append(sample)
    logger.info("%s: %d usable samples out of %d records", source, len(pool), len(records))
    return pool


def sample_counts(shares: dict[str, float], num_samples: int) -> dict[str, int]:
    """Split ``num_samples`` across sources according to their shares."""
    sources = list(shares)
    counts = {source: round(shares[source] * num_samples) for source in sources[:-1]}
    counts[sources[-1]] = num_samples - sum(counts.values())
    return counts


def build_mixture(
    pools: dict[str, list[dict]], shares: dict[str, float], num_samples: int, seed: int
) -> list[dict]:
    """Draw the per-source quotas at random (without replacement) and shuffle the result."""
    rng = random.Random(seed)
    mixture = []
    for source, count in sample_counts(shares, num_samples).items():
        if count > len(pools[source]):
            raise ValueError(f"{source} has {len(pools[source])} usable samples, {count} are needed")
        mixture.extend(rng.sample(pools[source], count))
    rng.shuffle(mixture)
    return mixture


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--recipe", choices=sorted(RECIPES), required=True,
                        help="general: PubMedVision only; targeted: 50%% QUILT-LLaVA, 50%% PubMedVision.")
    parser.add_argument("--pubmedvision-json", type=Path, required=True,
                        help="PubMedVision_InstructionTuning_VQA.json")
    parser.add_argument("--pubmedvision-images", type=Path, required=True,
                        help="Directory the PubMedVision image paths are relative to (the dataset root).")
    parser.add_argument("--quilt-json", type=Path, help="quilt_instruct_107k.json (targeted recipe).")
    parser.add_argument("--quilt-images", type=Path, help="Directory with the QUILT-LLaVA images.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON, e.g. data/sft_targeted.json")
    parser.add_argument("--num-samples", type=int, default=3000, help="Size of the training set.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if "quilt" in RECIPES[args.recipe] and (args.quilt_json is None or args.quilt_images is None):
        parser.error(f"--recipe {args.recipe} requires --quilt-json and --quilt-images")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sources = {
        "pubmedvision": (args.pubmedvision_json, args.pubmedvision_images),
        "quilt": (args.quilt_json, args.quilt_images),
    }
    shares = RECIPES[args.recipe]
    pools = {source: load_pool(*sources[source], source=source) for source in shares}
    mixture = build_mixture(pools, shares, args.num_samples, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(mixture, f, indent=2, ensure_ascii=False)
    counts = ", ".join(f"{s}={sum(x['source'] == s for x in mixture)}" for s in shares)
    logger.info("Wrote %d samples (%s) to %s", len(mixture), counts, args.output)


if __name__ == "__main__":
    main()
