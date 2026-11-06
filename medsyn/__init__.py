"""MEDSYN: Benchmarking Multi-EviDence SYNthesis in Complex Clinical Cases for MLLMs (ACL 2026)."""

__version__ = "1.0.0"

from .constants import DEFAULT_DATASET, PAPER_MODELS  # noqa: F401
from .data import Case, load_cases  # noqa: F401
