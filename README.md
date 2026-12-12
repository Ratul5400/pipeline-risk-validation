# pipeline-risk-validation

Tests of a gas pipeline risk ranking against leak and incident history: how
much of the later leak history falls on the pipe the model ranked highest,
and whether one model does better than another by more than chance.

> **Status: initial scaffold, version 0.1.0.** The example network is
> synthetic and built to have a known answer. See "What is not here" before
> relying on any output.

## What it does

An operator's risk model decides which pipe is inspected, repaired or replaced
first. Both federal integrity rules expect the operator to check that the
model works: the distribution rule requires measuring performance and
evaluating effectiveness (49 CFR 192.1007(e) and (f)), and the transmission
rule requires the operator to ensure the validity of its risk assessment
methods in light of incident, leak and failure history (49 CFR 192.917(c)).
This package provides the calculations for that check.

| Module | What it provides |
|---|---|
| `riskval.metrics` | Gains curve (share of leaks found against share of mileage, from the highest score down), capture at any mileage share, area under the curve, Gini normalised by the best ranking possible with hindsight, leak rate by mileage band, Spearman correlation and top-mileage overlap between two rankings |
| `riskval.compare` | Bootstrap intervals for one model and for the difference between two, resampling whole routes or districts so that neighbouring segments are not treated as independent |
| `riskval.history` | Leak counts per segment for a period, and a check that the model's leak-history input does not overlap the validation period |
| `riskval.io` | CSV reader that refuses blank scores and lengths |

Design choices:

1. **Ranking, not prediction.** A relative-risk index orders segments. It is
   tested as an ordering, with no assumption that the score is a probability.
2. **Weighted by length.** Results are stated in mileage, which is what an
   operator can act on, and do not change when a segment is split into pieces
   that keep its score.
3. **No test on leaks the model has already seen.** A model that uses leak
   history as an input must be tested on a later period.
4. **Differences come with intervals.** Leak counts are small. A comparison
   of two models reports how often the better one wins across resamples.

## Quick start

Python 3.9 or later with `numpy`.

```
python examples/run_example.py
python -m unittest discover -s tests
```

```python
import riskval as rv

data = rv.read_segments_csv("segments.csv", ("length_mi", "score_current", "score_proposed", "leaks_2022_2026"), ("route_id",))
leaks, miles = data["leaks_2022_2026"], data["length_mi"]

print(rv.check_leakage(model_history_window=(2012, 2021), validation_window=(2022, 2026)))

curve = rv.gains_curve(data["score_current"], leaks, miles)
print(curve.capture_at(0.10), curve.auc, rv.normalized_gini(data["score_current"], leaks, miles))

result = rv.bootstrap(data["score_current"], leaks, miles, data["score_proposed"],
                      metric="capture@0.10", blocks=data["route_id"], n=2000)
print(result.difference, result.difference_interval, result.share_b_better)
```

## Input

One row per segment: length, one or more scores (higher means riskier), the
number of leaks or incidents in the validation period, and optionally a route
or district label for block resampling.

## What is not here

- **No operator data and no real leak history.** `riskval.sample` generates a
  network from a random seed. It makes leaks depend on a geohazard factor and
  gives one of the two scores sight of that factor, so that score wins **by
  construction**. The example demonstrates the calculations. It is not
  evidence that geohazard data improves any real risk model.
- **No risk model.** The package tests scores produced elsewhere.
- **No result on real pipelines.** TODO(author): describe any validation you
  carry out on real or public data, with the data source and the period.

## Limits

Leak history reflects where an operator looked as well as where pipe failed:
more leak surveys find more leaks. Pipe that was replaced because it ranked
high cannot leak afterwards, which makes a model that was acted on look worse
than it was. Short validation periods and small systems give wide intervals;
report them. A ranking that performs well on past leaks is not thereby shown
to be right about rare, high-consequence failures. The package does not show
that a program complies with 49 CFR Part 192.

## Related repositories

`pipeline-integrity-risk-audit` produces relative-risk scores and checks a
model's internal consistency; this package tests scores against outcomes.
TODO(author): replace the name with a link once it is public.

## Sources

- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.

Related work by the author, which compared route rankings under two
aggregation rules using rank correlation:

- Debnath, R. (2026). Independent Technical Evaluation and Modernization of a
  Transmission Integrity Management Risk Model: An Anonymized TIMP
  Risk-Assessment Case Study. *American Journal of Data Science and
  Analytics*, 7(6), 507-544. doi:10.63125/yqsa2m21

## Development note

TODO(author): state how this code was developed and tested, including any
tools or assistance used.

## License

TODO(author): choose a license and add a `LICENSE` file before publishing.
