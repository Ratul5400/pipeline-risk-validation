"""Measures of how well a risk ranking finds the pipe that later leaked.

A relative-risk index orders segments; it does not predict a number of leaks.
The fair test of an ordering is therefore a ranking test: go down the list
from the highest score and ask how much of the later leak history has been
covered by the time a given share of the mileage has been reached.

Everything is weighted by length. Mileage, not segment count, is what an
operator can inspect or replace, and a length-weighted measure does not change
when a segment is split into pieces that keep its score.

    score    higher means riskier
    events   leaks or incidents on the segment in the validation period
    length   segment length (any unit, the same for all segments)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def _inputs(score, events, length) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = np.asarray(score, dtype="float64").ravel()
    events = np.asarray(events, dtype="float64").ravel()
    length = np.asarray(length, dtype="float64").ravel()
    if not (score.size == events.size == length.size) or score.size == 0:
        raise ValueError("score, events and length must be non-empty and of equal size")
    if np.isnan(score).any() or np.isnan(events).any() or np.isnan(length).any():
        raise ValueError("inputs contain NaN; decide how unscored segments are handled before validating")
    if (length <= 0).any() or (events < 0).any():
        raise ValueError("lengths must be positive and event counts non-negative")
    if events.sum() <= 0:
        raise ValueError("no events in the validation period; the ranking cannot be tested")
    return score, events, length


@dataclass
class GainsCurve:
    """Cumulative share of events against cumulative share of length, taken
    from the highest score down. Both arrays start at 0 and end at 1."""

    length_share: np.ndarray
    event_share: np.ndarray

    def capture_at(self, length_share: float) -> float:
        """Share of events found within the top `length_share` of mileage."""
        if not 0 <= length_share <= 1:
            raise ValueError("length_share must be between 0 and 1")
        return float(np.interp(length_share, self.length_share, self.event_share))

    @property
    def auc(self) -> float:
        """Area under the curve: 0.5 for a random order, higher is better."""
        x, y = self.length_share, self.event_share
        return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))

    @property
    def gini(self) -> float:
        return 2 * self.auc - 1


def gains_curve(score, events, length) -> GainsCurve:
    """Build the gains curve. Segments with equal scores are taken together,
    so the result does not depend on the order of tied segments."""
    score, events, length = _inputs(score, events, length)
    order = np.argsort(-score, kind="stable")
    s, e, l = score[order], events[order], length[order]
    last_of_group = np.append(s[1:] != s[:-1], True)
    x = np.cumsum(l)[last_of_group] / l.sum()
    y = np.cumsum(e)[last_of_group] / e.sum()
    return GainsCurve(np.concatenate([[0.0], x]), np.concatenate([[0.0], y]))


def best_possible_curve(events, length) -> GainsCurve:
    """The curve of a ranking made with hindsight, by observed events per
    unit length. No model can beat it on this segmentation."""
    events = np.asarray(events, dtype="float64")
    length = np.asarray(length, dtype="float64")
    return gains_curve(events / length, events, length)


def normalized_gini(score, events, length) -> float:
    """Gini of the model divided by the Gini of the hindsight ranking:
    0 for a random order, 1 for the best possible, negative if worse than random."""
    return gains_curve(score, events, length).gini / best_possible_curve(events, length).gini


@dataclass
class Band:
    rank: int               # 1 is the highest-scored band
    length: float
    events: float
    rate: float             # events per unit length
    relative_rate: float    # rate divided by the rate of the whole system


def rate_by_band(score, events, length, bands: int = 5) -> List[Band]:
    """Event rate in bands of roughly equal mileage, from highest score down.

    A useful ranking shows rates that fall from band 1 to the last band.
    Segments are not split, so band lengths are only approximately equal.
    """
    if bands < 2:
        raise ValueError("need at least two bands")
    score, events, length = _inputs(score, events, length)
    order = np.argsort(-score, kind="stable")
    e, l = events[order], length[order]
    midpoint_share = (np.cumsum(l) - l / 2) / l.sum()
    index = np.minimum((midpoint_share * bands).astype(int), bands - 1)
    overall = e.sum() / l.sum()
    out: List[Band] = []
    for b in range(bands):
        members = index == b
        band_length, band_events = float(l[members].sum()), float(e[members].sum())
        rate = band_events / band_length if band_length > 0 else float("nan")
        out.append(Band(b + 1, band_length, band_events, rate, rate / overall))
    return out


def _ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, with ties given their average rank."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    ranks[order] = np.arange(1, values.size + 1)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    return sums[inverse] / counts[inverse]


def spearman(a, b) -> float:
    """Spearman rank correlation between two sets of scores."""
    a = np.asarray(a, dtype="float64").ravel()
    b = np.asarray(b, dtype="float64").ravel()
    if a.size != b.size or a.size < 2:
        raise ValueError("need two arrays of equal size with at least two values")
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        raise ValueError("a constant score has no rank correlation")
    return float(np.corrcoef(ra, rb)[0, 1])


def top_segments(score, length, share: float) -> np.ndarray:
    """Mask of the segments that make up the top `share` of mileage by score.

    A segment is included if it starts before the cut, so the selected length
    can exceed the share by up to one segment.
    """
    score = np.asarray(score, dtype="float64").ravel()
    length = np.asarray(length, dtype="float64").ravel()
    if not 0 < share <= 1:
        raise ValueError("share must be between 0 and 1")
    order = np.argsort(-score, kind="stable")
    start = np.cumsum(length[order]) - length[order]
    mask = np.zeros(score.size, dtype=bool)
    mask[order[start < share * length.sum() - 1e-12]] = True
    return mask


def top_overlap(score_a, score_b, length, share: float = 0.10) -> float:
    """Agreement of two rankings on the top `share` of mileage: the length
    selected by both divided by the length selected by either."""
    length = np.asarray(length, dtype="float64").ravel()
    a, b = top_segments(score_a, length, share), top_segments(score_b, length, share)
    return float(length[a & b].sum() / length[a | b].sum())
