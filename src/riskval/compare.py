"""Compare two risk rankings on the same segments and the same leak history.

Leak counts are small numbers, so a difference between two models can easily
be chance. The bootstrap here resamples the network and reports an interval
for each model's result and for the difference between them.

Pipe on the same route shares soil, age and construction practice, so
neighbouring segments are not independent. Pass a block label for each segment
(route, district or grid cell) and whole blocks are resampled together, which
gives wider and more honest intervals than resampling single segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .metrics import gains_curve

Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def metric_function(name: str) -> Metric:
    """A metric by name: "auc", or "capture@S" for the share of events found
    in the top S of mileage, for example "capture@0.10"."""
    if name == "auc":
        return lambda score, events, length: gains_curve(score, events, length).auc
    if name.startswith("capture@"):
        share = float(name.split("@", 1)[1])
        if not 0 < share < 1:
            raise ValueError("capture share must be between 0 and 1")
        return lambda score, events, length: gains_curve(score, events, length).capture_at(share)
    raise ValueError(f"unknown metric {name!r}; use 'auc' or 'capture@<share>'")


@dataclass
class Comparison:
    metric: str
    a: float
    a_interval: Tuple[float, float]
    b: Optional[float] = None
    b_interval: Optional[Tuple[float, float]] = None
    difference: Optional[float] = None                      # b minus a
    difference_interval: Optional[Tuple[float, float]] = None
    share_b_better: Optional[float] = None                  # share of resamples in which b beat a
    resamples: int = 0
    level: float = 0.95
    blocks: int = 0


def bootstrap(
    score_a,
    events,
    length,
    score_b=None,
    metric: str = "capture@0.10",
    blocks=None,
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Comparison:
    """Bootstrap one model, or the difference between two.

    Intervals are percentile intervals. Resamples that happen to contain no
    events are discarded and not counted in `resamples`.
    """
    fn = metric_function(metric)
    score_a = np.asarray(score_a, dtype="float64").ravel()
    events = np.asarray(events, dtype="float64").ravel()
    length = np.asarray(length, dtype="float64").ravel()
    score_b = None if score_b is None else np.asarray(score_b, dtype="float64").ravel()
    if blocks is None:
        groups = [np.array([i]) for i in range(score_a.size)]
    else:
        labels = np.asarray(blocks).ravel()
        if labels.size != score_a.size:
            raise ValueError("need one block label per segment")
        groups = [np.nonzero(labels == label)[0] for label in np.unique(labels)]
    if len(groups) < 2:
        raise ValueError("need at least two blocks to resample")

    rng = np.random.default_rng(seed)
    draws_a, draws_b = [], []
    for _ in range(n):
        chosen = rng.integers(0, len(groups), len(groups))
        index = np.concatenate([groups[g] for g in chosen])
        if events[index].sum() <= 0:
            continue
        draws_a.append(fn(score_a[index], events[index], length[index]))
        if score_b is not None:
            draws_b.append(fn(score_b[index], events[index], length[index]))
    if not draws_a:
        raise ValueError("every resample was empty of events")

    tail = (1 - level) / 2

    def interval(values) -> Tuple[float, float]:
        low, high = np.quantile(values, [tail, 1 - tail])
        return float(low), float(high)

    result = Comparison(
        metric=metric,
        a=fn(score_a, events, length),
        a_interval=interval(draws_a),
        resamples=len(draws_a),
        level=level,
        blocks=len(groups),
    )
    if score_b is not None:
        diff = np.array(draws_b) - np.array(draws_a)
        result.b = fn(score_b, events, length)
        result.b_interval = interval(draws_b)
        result.difference = result.b - result.a
        result.difference_interval = interval(diff)
        result.share_b_better = float((diff > 0).mean())
    return result
