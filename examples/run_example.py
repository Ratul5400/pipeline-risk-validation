"""Compare two risk rankings against a leak history on a synthetic network.

Run from the repository root:  python examples/run_example.py

The synthetic network is built so that the second ranking is better. The
example shows how the comparison is made and reported. It is not a finding
about any real model.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import riskval as rv  # noqa: E402
from riskval import sample  # noqa: E402

MODELS = (("random order", "random_score"), ("baseline", "baseline_score"), ("augmented", "augmented_score"))


def main() -> None:
    net = sample.synthetic_network()
    leaks, length = net.leaks, net.length_mi
    print("SYNTHETIC DATA. The augmented score is better by construction.\n")
    print(f"{length.size} segments on {len(set(net.route_id))} routes, {length.sum():.0f} miles, "
          f"{leaks.sum():.0f} leaks in a {net.validation_years}-year validation period")

    warning = rv.check_leakage(model_history_window=(2012, 2021), validation_window=(2021, 2025))
    print(f"\nLeak-history check for a model using 2012-2021 history, tested on 2021-2025:\n  {warning}")
    print(f"Same model, tested on 2022-2026: {rv.check_leakage((2012, 2021), (2022, 2026)) or 'no overlap'}")

    best = rv.best_possible_curve(leaks, length)
    print("\nShare of leaks found in the top share of mileage")
    print(f"  {'ranking':<16} {'top 5%':>8} {'top 10%':>8} {'top 20%':>8} {'AUC':>7} {'norm. Gini':>11}")
    for label, name in MODELS:
        score = getattr(net, name)
        curve = rv.gains_curve(score, leaks, length)
        print(f"  {label:<16} {curve.capture_at(0.05):>8.1%} {curve.capture_at(0.10):>8.1%} "
              f"{curve.capture_at(0.20):>8.1%} {curve.auc:>7.3f} {rv.normalized_gini(score, leaks, length):>11.3f}")
    print(f"  {'hindsight limit':<16} {best.capture_at(0.05):>8.1%} {best.capture_at(0.10):>8.1%} "
          f"{best.capture_at(0.20):>8.1%} {best.auc:>7.3f} {1:>11.3f}")

    print("\nLeaks per mile by fifth of mileage, highest scores first (relative to the system rate)")
    for label, name in MODELS[1:]:
        bands = rv.rate_by_band(getattr(net, name), leaks, length, 5)
        print(f"  {label:<16} " + "  ".join(f"{b.relative_rate:5.2f}" for b in bands))

    print("\nAgreement between baseline and augmented rankings")
    print(f"  Spearman rank correlation       {rv.spearman(net.baseline_score, net.augmented_score):.3f}")
    print(f"  overlap of the top 10% of miles {rv.top_overlap(net.baseline_score, net.augmented_score, length, 0.10):.1%}")

    print("\nIs the difference more than chance? (2,000 resamples of whole routes, 95% intervals)")
    for metric in ("capture@0.10", "auc"):
        r = rv.bootstrap(net.baseline_score, leaks, length, net.augmented_score, metric=metric,
                         blocks=net.route_id, n=2000, seed=0)
        print(f"  {metric:<13} baseline {r.a:.3f} [{r.a_interval[0]:.3f}, {r.a_interval[1]:.3f}]   "
              f"augmented {r.b:.3f} [{r.b_interval[0]:.3f}, {r.b_interval[1]:.3f}]")
        print(f"  {'':<13} difference {r.difference:+.3f} [{r.difference_interval[0]:+.3f}, "
              f"{r.difference_interval[1]:+.3f}]; augmented better in {r.share_b_better:.1%} of resamples")

    out = ROOT / "data" / "synthetic_network.csv"
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment_id", "route_id", "length_mi", "baseline_score", "augmented_score", "leaks"])
        for row in zip(net.segment_id, net.route_id, length, net.baseline_score, net.augmented_score, leaks):
            writer.writerow([row[0], row[1], f"{row[2]:.4f}", f"{row[3]:.4f}", f"{row[4]:.4f}", int(row[5])])
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
