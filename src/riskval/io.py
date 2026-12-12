"""Read a segment table for validation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Sequence, Union

import numpy as np


def read_segments_csv(
    path: Union[str, Path],
    number_fields: Sequence[str],
    text_fields: Sequence[str] = (),
) -> Dict[str, np.ndarray]:
    """Read named columns of a CSV file into arrays.

    number_fields are converted to float; a blank or non-numeric value is an
    error, because a missing score or length has to be resolved before a
    ranking is tested. text_fields (ids, routes) are kept as strings.
    """
    columns: Dict[str, list] = {name: [] for name in list(number_fields) + list(text_fields)}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}")
        for number, row in enumerate(reader, start=2):
            for name in number_fields:
                try:
                    columns[name].append(float(row[name]))
                except (TypeError, ValueError):
                    raise ValueError(f"{path}, line {number}: {name!r} is not a number: {row[name]!r}") from None
            for name in text_fields:
                columns[name].append((row[name] or "").strip())
    out = {name: np.array(columns[name], dtype="float64") for name in number_fields}
    out.update({name: np.array(columns[name]) for name in text_fields})
    return out
