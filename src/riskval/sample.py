"""A synthetic network with a known answer, for examples and tests.

Generated from a random seed. It describes no real pipeline, operator or
leak history.

IMPORTANT: the generator makes leaks depend on a geohazard factor, and gives
the "augmented" score sight of that factor. The augmented score therefore
outperforms the baseline by construction. The data shows that the tools
detect a real difference when one exists. It is not evidence that geohazard
data improves any real risk model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Network:
    segment_id: np.ndarray
    route_id: np.ndarray
    length_mi: np.ndarray
    baseline_score: np.ndarray      # sees age and material only
    augmented_score: np.ndarray     # also sees the geohazard factor
    random_score: np.ndarray        # sees nothing
    leaks: np.ndarray               # leaks in the validation period
    validation_years: int


def synthetic_network(routes: int = 40, seed: int = 5, validation_years: int = 5, geohazard_effect: float = 1.1) -> Network:
    rng = np.random.default_rng(seed)
    route_ids, lengths, age, material, hazard = [], [], [], [], []
    for r in range(routes):
        count = int(rng.integers(8, 40))
        route_age = rng.uniform(5, 70)
        route_hazard = rng.normal(0.0, 0.7)                  # hazard varies mostly between routes
        route_ids += [f"RT-{r + 1:03d}"] * count
        lengths += list(rng.lognormal(mean=-1.6, sigma=0.7, size=count))
        age += list(np.clip(route_age + rng.normal(0, 6, count), 1, 90))
        material += list(rng.choice([0.0, 0.6, 1.4], size=count, p=[0.55, 0.3, 0.15]))
        hazard += list(route_hazard + rng.normal(0.0, 0.7, count))
    length = np.array(lengths)
    age, material, hazard = np.array(age), np.array(material), np.array(hazard)

    log_rate = -3.2 + 0.03 * age + 0.8 * material + geohazard_effect * hazard
    leaks = rng.poisson(np.exp(log_rate) * length * validation_years)

    def noisy(signal: np.ndarray) -> np.ndarray:
        return signal + rng.normal(0.0, 0.35 * signal.std(), signal.size)

    baseline = noisy(0.03 * age + 0.8 * material)
    augmented = noisy(0.03 * age + 0.8 * material + geohazard_effect * hazard)
    n = length.size
    return Network(
        segment_id=np.array([f"SEG-{i + 1:05d}" for i in range(n)]),
        route_id=np.array(route_ids),
        length_mi=length,
        baseline_score=baseline,
        augmented_score=augmented,
        random_score=rng.random(n),
        leaks=leaks.astype("float64"),
        validation_years=validation_years,
    )
