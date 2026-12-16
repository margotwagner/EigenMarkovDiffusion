"""Evaluate an analytic finite-time covariance bound for the simplex ledger.

In ideal arithmetic let x be the raw path, y its simplex-corrected path,
and r the output-only ledger. The calculation assumes each x row has the
same exact positive total, supplied by the conserved mode. Write S for that
mass simplex. Nonexpansiveness of projection and 1-Lipschitz continuity of
distance to S give

    ||y[t] - x[t]|| <= dist(x[t], S) + ||r[t-1]||
                    <= sum(dist(x[i], S) for i <= t).

Clipping x and scaling its positive entries to the total is a feasible
competitor. Its squared distance is at most ||x^-||_2^2 + ||x^-||_1^2,
which is at most B * ||x^-||_2^2 for B bins (at least one bin is positive).
Taking RMS and using Minkowski gives D[t], our cumulative bound. For an
error e = y - x, expand Cov(x + e, x + e) and use Cauchy-Schwarz on each
extra term. At origins a and b, the perturbation in Frobenius norm is at most

    D[a] * s[b] + s[a] * D[b] + D[a] * D[b],

where s is the square root of the raw total variance. This is an analytic
consequence of standard projection inequalities. CSV values are ordinary
floating-point evaluations of the bound rather than certified intervals.
The bound does not require independence of the Gaussian frames.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from run_output_mode_selection import POSITIVE_CASES, ROOT, study_data

import numpy as np

from eigendiffusion.selected_mode_controls import SelectedModeModalBins
from run_coarse_bin_validation import write_csv


def negative_second_moment(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Return E[(min(X, 0))^2] entrywise for Gaussian or deterministic X."""
    deviation = np.sqrt(np.maximum(variance, 0.0))
    stochastic = deviation > 0.0
    result = np.minimum(mean, 0.0) ** 2
    mu, sigma = mean[stochastic], deviation[stochastic]
    normalized = mu / sigma
    normal_tail = 0.5 * np.vectorize(math.erfc, otypes=[float])(normalized / np.sqrt(2.0))
    with np.errstate(over="ignore"):
        density = np.exp(-0.5 * normalized**2) / np.sqrt(2.0 * np.pi)
    result[stochastic] = np.maximum(
        (mu**2 + sigma**2) * normal_tail - mu * sigma * density, 0.0,
    )
    return result


def bound_rows(case, method, selected, modes, model, reference, pairs):
    mean, variance = model.mean, model.variance
    np.testing.assert_allclose(mean.sum(axis=1), reference.config.n_particles, rtol=0, atol=1e-8)
    negative_rms = np.sqrt(negative_second_moment(mean, variance).sum(axis=1))
    prefix = np.cumsum(np.sqrt(mean.shape[1]) * negative_rms)
    raw_rms = np.sqrt(variance.sum(axis=1))
    for metric, locations in pairs.items():
        starts, ends = np.array(locations).T
        exact = np.stack([reference.cross_covariance(a, b) for a, b in locations])
        raw = np.stack([model.cross_covariance(a, b) for a, b in locations])
        terms = prefix[starts] * raw_rms[ends] + raw_rms[starts] * prefix[ends]
        terms += prefix[starts] * prefix[ends]
        stacked_norm = np.linalg.norm(exact)
        stacked_correction = np.linalg.norm(terms) / stacked_norm
        stacked_raw = np.linalg.norm(raw - exact) / stacked_norm
        row = {
            "case": case,
            "method": method,
            "selected_ranking": selected if method == "selected" else "",
            "modes": len(modes),
            "metric": metric,
            "stacked_correction_only_relative_upper": stacked_correction,
            "stacked_raw_relative_error": stacked_raw,
            "stacked_corrected_relative_upper": stacked_correction + stacked_raw,
            "initial_negative_rms_particles": negative_rms[0],
            "final_negative_rms_particles": negative_rms[-1],
            "prefix_step_zero_particles": prefix[0],
            "prefix_final_step_particles": prefix[-1],
            "prefix_max_group_starts_particles": np.max(prefix[starts]),
            "prefix_max_group_ends_particles": np.max(prefix[ends]),
        }
        if metric != "covariance":
            averaged_norm = np.linalg.norm(exact.mean(axis=0))
            averaged_correction = np.mean(terms) / averaged_norm
            averaged_raw = np.linalg.norm((raw - exact).mean(axis=0)) / averaged_norm
            row.update(
                averaged_correction_only_relative_upper=averaged_correction,
                averaged_raw_relative_error=averaged_raw,
                averaged_corrected_relative_upper=averaged_correction + averaged_raw,
            )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/output_mode_selection")
    args = parser.parse_args()
    analytics = json.loads((args.output_dir / "analytic_results.json").read_text())
    plan = analytics["physical_plan"]
    if plan is None:
        parser.error("the analytic screen did not select a physical pilot")
    selection = plan["method"]
    mode_sets = {
        "selected": analytics["orders"][selection][:plan["modes"]],
        f"slow_{plan['modes']}": list(range(plan["modes"])),
        f"slow_{plan['slow_at_threshold']}": list(range(plan["slow_at_threshold"])),
    }
    rows = []
    for case in POSITIVE_CASES:
        spec, reference, _, pairs, _, _ = study_data(case)
        for method, modes in mode_sets.items():
            model = SelectedModeModalBins(spec.config, spec.initial, mode_indices=modes)
            rows.extend(bound_rows(case, method, selection, modes, model, reference, pairs))
    path = args.output_dir / "analytic_correction_bound.csv"
    write_csv(path, rows)
    print(f"Wrote {len(rows)} analytic bound rows to {path}")


if __name__ == "__main__":
    main()
