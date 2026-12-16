"""Support, correction, and paired diagnostics for fixed-mode readout comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from matched_capacity_metrics import _critical_95, _js


def _grids(values, exact_mean, reachable):
    values = np.asarray(values)
    mean = np.asarray(exact_mean, dtype=float)
    reachable = np.asarray(reachable)
    if values.ndim != 3 or min(values.shape) == 0:
        raise ValueError("values must have nonempty shape (paths, frames, bins)")
    if mean.shape != values.shape[1:] or reachable.shape != mean.shape:
        raise ValueError("mean and reachability must match the frame-and-bin grid")
    if reachable.dtype != np.bool_:
        raise ValueError("reachable must be a Boolean grid")
    if not np.all(np.isfinite(mean)):
        raise ValueError("exact_mean must be finite")
    # Reachability is computed structurally. A positive exact mean in an
    # allegedly unreachable bin reveals a mismatched mask or initial condition.
    if np.any(np.abs(mean[~reachable]) > 1.0e-9):
        raise ValueError("an unreachable bin has nonzero exact expected count")
    return values, mean, reachable


def _validate_tolerance(tolerance):
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("occupancy_tolerance must be nonnegative and finite")


def reachability_rows(values, exact_mean, reachable, *, times, analytic_mean=None,
                      occupancy_tolerance=1.0e-9):
    """Return one empirical support record per frame and bin, including reachable bins.

    Signed raw counts use separate positive and negative occupancy events so
    cancellation in their sample mean cannot hide unsupported fluctuations.
    Magnitudes include unconditional means over paths and conditional means
    among draws that exceed the stated tolerance in absolute value.
    """
    _validate_tolerance(occupancy_tolerance)
    values, exact_mean, reachable = _grids(values, exact_mean, reachable)
    times = np.asarray(times, dtype=float)
    paths, frames, bins = values.shape
    if times.shape != (frames,) or not np.all(np.isfinite(times)):
        raise ValueError("times must contain one finite value per saved frame")
    if analytic_mean is not None:
        analytic_mean = np.asarray(analytic_mean, dtype=float)
        if analytic_mean.shape != exact_mean.shape or not np.all(np.isfinite(analytic_mean)):
            raise ValueError("analytic_mean must contain one finite value per frame and bin")

    rows = []
    for frame, time in enumerate(times):
        draws = np.asarray(values[:, frame, :], dtype=float)
        if not np.all(np.isfinite(draws)):
            raise ValueError("values must be finite")
        absolute = np.abs(draws)
        nonzero = absolute > occupancy_tolerance
        positive = draws > occupancy_tolerance
        negative = draws < -occupancy_tolerance
        n_nonzero = nonzero.sum(axis=0)
        conditional_absolute = np.divide(
            np.sum(absolute, axis=0, where=nonzero), n_nonzero,
            out=np.zeros(bins), where=n_nonzero > 0,
        )
        observed_mean = draws.mean(axis=0)
        observed_variance = draws.var(axis=0, ddof=1) if paths > 1 else np.zeros(bins)
        positive_mean = np.maximum(draws, 0.0).mean(axis=0)
        negative_mean = np.maximum(-draws, 0.0).mean(axis=0)
        absolute_maximum = absolute.max(axis=0)
        for bin_index in range(bins):
            rows.append({
                "frame": frame, "time_us": float(time), "bin": bin_index,
                "reachable": bool(reachable[frame, bin_index]), "paths": paths,
                "occupancy_tolerance": float(occupancy_tolerance),
                "exact_mean": float(exact_mean[frame, bin_index]),
                "analytic_mean": (float(analytic_mean[frame, bin_index])
                                  if analytic_mean is not None else None),
                "empirical_mean": float(observed_mean[bin_index]),
                "empirical_variance": float(observed_variance[bin_index]),
                "nonzero_probability": float(n_nonzero[bin_index] / paths),
                "positive_probability": float(positive[:, bin_index].mean()),
                "negative_probability": float(negative[:, bin_index].mean()),
                "mean_absolute_occupancy": float(positive_mean[bin_index] + negative_mean[bin_index]),
                "mean_positive_occupancy": float(positive_mean[bin_index]),
                "mean_negative_occupancy_magnitude": float(negative_mean[bin_index]),
                "mean_absolute_occupancy_given_nonzero": (
                    float(conditional_absolute[bin_index]) if n_nonzero[bin_index] else None
                ),
                "maximum_absolute_occupancy": float(absolute_maximum[bin_index]),
            })
    return rows


def summarize_unreachable(rows):
    """Aggregate support violations across equally weighted unreachable frame/bin pairs."""
    impossible = [row for row in rows if not row["reachable"]]
    summary = {"unreachable_marginals": len(impossible), "total_marginals": len(rows)}
    for key in (
        "nonzero_probability", "positive_probability", "negative_probability",
        "mean_absolute_occupancy", "mean_positive_occupancy", "mean_negative_occupancy_magnitude",
    ):
        summary[f"unreachable_average_{key}"] = (
            float(np.mean([row[key] for row in impossible])) if impossible else None
        )
    summary["unreachable_maximum_absolute_occupancy"] = max(
        (row["maximum_absolute_occupancy"] for row in impossible), default=None
    )
    return summary


def _zero_atom_js(null_probability):
    """JS to a point mass after collapsing the null interval to one atom."""
    q = float(null_probability)
    atom_term = q * np.log(2.0 * q / (1.0 + q)) if q else 0.0
    return float(0.5 * (np.log(2.0 / (1.0 + q)) + atom_term + (1.0 - q) * np.log(2.0)))


def marginal_reachability_decomposition(reference, values, exact_mean, exact_variance,
                                        reachable, *, time_indices, times=None,
                                        occupancy_tolerance=1.0e-9):
    """Return ``(summary, rows)`` for the previous study's marginal W1 and JS.

    A group's contribution is its sum of per-marginal errors divided by the
    number of all evaluated marginals. Reachable and unreachable contributions
    therefore sum to the original metric. This decomposition measures direct
    error in unreachable bins, without attributing errors in other bins to it.
    On unreachable bins the reference is zero, so W1 equals mean absolute
    occupancy. The additional occupancy-atom JS detects small nonzero outputs
    that the fixed histogram used by the original score can group with zero.
    """
    _validate_tolerance(occupancy_tolerance)
    values, mean, reachable = _grids(values, exact_mean, reachable)
    reference = np.asarray(reference)
    variance = np.asarray(exact_variance, dtype=float)
    if reference.shape != values.shape or variance.shape != mean.shape:
        raise ValueError("reference and variance must match the trajectory and moment grids")
    if not np.all(np.isfinite(variance)) or np.any(variance < -1.0e-12):
        raise ValueError("exact_variance must be finite and nonnegative")
    frames = np.asarray(time_indices)
    if frames.ndim != 1 or not frames.size or frames.dtype.kind not in "iu":
        raise ValueError("time_indices must be a nonempty integer vector")
    if np.any(frames < 0) or np.any(frames >= values.shape[1]):
        raise ValueError("time index outside trajectory")
    if times is not None:
        times = np.asarray(times, dtype=float)
        if times.shape != (values.shape[1],) or not np.all(np.isfinite(times)):
            raise ValueError("times must contain one finite value per saved frame")

    rows = []
    for frame in frames:
        truth = np.asarray(reference[:, frame, :], dtype=float)
        draws = np.asarray(values[:, frame, :], dtype=float)
        if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(draws)):
            raise ValueError("marginal samples must be finite")
        distances = np.abs(np.sort(truth, axis=0) - np.sort(draws, axis=0)).mean(axis=0)
        normalizers = np.maximum(truth.std(axis=0), 1.0)
        for b in range(values.shape[2]):
            possible = bool(reachable[frame, b])
            if not possible and np.any(truth[:, b] != 0.0):
                raise ValueError("exact reference contains occupancy in an unreachable bin")
            row = {
                "frame": int(frame), "time_us": float(times[frame]) if times is not None else None,
                "bin": b, "reachable": possible, "exact_mean": float(mean[frame, b]),
                "marginal_wasserstein": float(distances[b]),
                "marginal_normalized_wasserstein": float(distances[b] / normalizers[b]),
                "marginal_jensen_shannon": _js(truth[:, b], draws[:, b], mean[frame, b], variance[frame, b]),
                "unreachable_zero_atom_js": None if possible else _zero_atom_js(
                    np.mean(np.abs(draws[:, b]) <= occupancy_tolerance)
                ),
            }
            rows.append(row)

    impossible = np.asarray([not row["reachable"] for row in rows])
    summary = {"total_marginals": len(rows), "unreachable_marginals": int(impossible.sum())}
    for metric in ("marginal_wasserstein", "marginal_normalized_wasserstein", "marginal_jensen_shannon"):
        errors = np.asarray([row[metric] for row in rows])
        total = errors.sum()
        outside = errors[impossible].sum()
        inside = errors[~impossible].sum()
        summary[metric] = float(total / len(rows))
        summary[f"{metric}_unreachable_contribution"] = float(outside / len(rows))
        summary[f"{metric}_reachable_contribution"] = float(inside / len(rows))
        summary[f"{metric}_unreachable_share"] = float(outside / total) if total > 0.0 else None
        summary[f"{metric}_unreachable_mean"] = float(outside / impossible.sum()) if impossible.any() else None
        summary[f"{metric}_reachable_mean"] = float(inside / (~impossible).sum()) if not impossible.all() else None
    atom_js = [row["unreachable_zero_atom_js"] for row in rows if not row["reachable"]]
    summary["unreachable_zero_atom_js_mean"] = float(np.mean(atom_js)) if atom_js else None
    return summary, rows


def correction_metrics(raw, corrected, n_particles, *, occupancy_tolerance=1.0e-9):
    """Measure displacement of paired raw and physical paths, one frame at a time."""
    _validate_tolerance(occupancy_tolerance)
    raw, corrected = np.asarray(raw), np.asarray(corrected)
    if raw.ndim != 3 or raw.shape != corrected.shape or min(raw.shape) == 0:
        raise ValueError("raw and corrected must share nonempty shape (paths, frames, bins)")
    if not np.isfinite(n_particles) or n_particles <= 0:
        raise ValueError("n_particles must be positive and finite")
    paths, frames, bins = raw.shape
    row_l1 = np.empty((paths, frames))
    any_change = np.zeros(paths, dtype=bool)
    changed_rows = changed_bins = 0
    max_entry = 0.0
    sum_squared_errors = 0.0
    for frame in range(frames):
        displacement = np.asarray(corrected[:, frame], dtype=float) - raw[:, frame]
        if not np.all(np.isfinite(displacement)):
            raise ValueError("raw and corrected must be finite")
        absolute = np.abs(displacement)
        row_l1[:, frame] = absolute.sum(axis=1)
        bin_changed = absolute > occupancy_tolerance
        row_changed = bin_changed.any(axis=1)
        any_change |= row_changed
        changed_rows += int(row_changed.sum())
        changed_bins += int(bin_changed.sum())
        max_entry = max(max_entry, float(absolute.max()))
        sum_squared_errors += float(np.sum(displacement**2))
    l1 = float(row_l1.mean())
    return {
        "occupancy_tolerance": float(occupancy_tolerance),
        "corrected_bin_fraction": changed_bins / (paths * frames * bins),
        "corrected_frame_fraction": changed_rows / (paths * frames),
        "trajectories_with_correction_fraction": float(any_change.mean()),
        "mean_l1_counts_per_frame": l1,
        "mean_l1_fraction_of_total_mass": l1 / n_particles,
        "p95_l1_counts_per_frame": float(np.quantile(row_l1, 0.95)),
        "max_l1_counts_per_frame": float(row_l1.max()),
        "max_absolute_bin_correction": max_entry,
        "rms_bin_correction": float(np.sqrt(sum_squared_errors / (paths * frames * bins))),
    }


def paired_interval(first_blocks: Sequence[float], second_blocks: Sequence[float]):
    """Diagnostic 95% Student-t interval for second minus first on paired blocks."""
    first = np.asarray(first_blocks, dtype=float)
    second = np.asarray(second_blocks, dtype=float)
    if first.ndim != 1 or first.shape != second.shape or len(first) < 2:
        raise ValueError("provide two matched vectors of at least two independent blocks")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("paired block scores must be finite")
    differences = second - first
    average = float(differences.mean())
    std = float(differences.std(ddof=1))
    half_width = _critical_95(len(first)) * std / np.sqrt(len(first))
    return {"blocks": len(first), "mean_difference": average, "standard_deviation": std,
            "ci95_lower": float(average - half_width), "ci95_upper": float(average + half_width)}


def paired_block_comparisons(first_score: Mapping, second_score: Mapping):
    """Compare prior scorer metrics on common numbered blocks and exact samples."""
    first = first_score["blocks"]
    second = second_score["blocks"]
    if [row["block"] for row in first] != [row["block"] for row in second]:
        raise ValueError("score blocks must have identical ids in the same order")
    if not first or [row["runs"] for row in first] != [row["runs"] for row in second]:
        raise ValueError("score blocks must contain the same number of paths")
    result = {}
    for group in ("moment_errors", "distribution", "tail", "support"):
        for key in first[0][group]:
            a = [row[group][key] for row in first]
            b = [row[group][key] for row in second]
            if all(isinstance(value, (int, float)) for value in a + b):
                result[f"{group}.{key}"] = paired_interval(a, b)
    return result
