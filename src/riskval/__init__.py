"""Tests of pipeline risk rankings against leak and incident history."""

from .compare import Comparison, bootstrap, metric_function
from .history import check_leakage, count_events, windows_overlap
from .io import read_segments_csv
from .metrics import (
    Band,
    GainsCurve,
    best_possible_curve,
    gains_curve,
    normalized_gini,
    rate_by_band,
    spearman,
    top_overlap,
    top_segments,
)

__version__ = "0.1.0"

__all__ = [
    "Band",
    "Comparison",
    "GainsCurve",
    "best_possible_curve",
    "bootstrap",
    "check_leakage",
    "count_events",
    "gains_curve",
    "metric_function",
    "normalized_gini",
    "rate_by_band",
    "read_segments_csv",
    "spearman",
    "top_overlap",
    "top_segments",
    "windows_overlap",
]
