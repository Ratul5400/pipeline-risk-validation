"""Leak history: counting events in a period and keeping the test honest.

A risk model that uses leak history as an input will rank the pipe that
leaked highly, by construction. Testing it against the same leaks proves
nothing. The model's inputs must end before the validation period begins.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

Window = Tuple[int, int]     # first and last year, both included


def count_events(segment_ids: Sequence, records: Iterable[Tuple[object, int]], window: Window) -> np.ndarray:
    """Events per segment within a period.

    records yields (segment id, year). Records for unknown segments raise an
    error: a leak that cannot be placed on a segment should be investigated,
    not dropped.
    """
    first, last = window
    if last < first:
        raise ValueError("window must be (first year, last year)")
    position = {segment_id: i for i, segment_id in enumerate(segment_ids)}
    if len(position) != len(segment_ids):
        raise ValueError("segment ids are not unique")
    counts = np.zeros(len(segment_ids))
    for segment_id, year in records:
        if segment_id not in position:
            raise ValueError(f"leak record refers to unknown segment {segment_id!r}")
        if first <= int(year) <= last:
            counts[position[segment_id]] += 1
    return counts


def windows_overlap(a: Window, b: Window) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def check_leakage(model_history_window: Optional[Window], validation_window: Window) -> Optional[str]:
    """Return a warning if the model's leak-history input overlaps the
    validation period, otherwise None.

    model_history_window is the period of leak history the model used as an
    input, or None if the model uses no leak history.
    """
    if model_history_window is None:
        return None
    if windows_overlap(model_history_window, validation_window):
        return (
            f"The model uses leak history from {model_history_window[0]} to {model_history_window[1]}, "
            f"which overlaps the validation period {validation_window[0]} to {validation_window[1]}. "
            "The model has already seen the leaks it is being tested on; the result overstates its skill."
        )
    return None
