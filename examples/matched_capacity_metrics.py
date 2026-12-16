"""Shared evaluation times and ensemble metrics for the matched-capacity study."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from eigendiffusion.comparison_metrics import (
    empty_tail_probability_diagnostics,
    physical_support_diagnostics,
)


@dataclass(frozen=True, slots=True)
class EvaluationDesign:
    covariance_indices: np.ndarray
    lag_steps: dict[str, int]
    lag_origins: dict[str, np.ndarray]
    lag_times_us: dict[str, float]
    distribution_indices: np.ndarray
    joint_pairs: dict[str, tuple[int, int]]

    @classmethod
    def build(cls, times: np.ndarray) -> EvaluationDesign:
        """Use the original campaign's physical windows and include the final frame."""

        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or len(times) < 2 or np.any(~np.isfinite(times)):
            raise ValueError("times must be a finite vector with at least two frames")
        dt = float(times[1] - times[0])
        if not 0.0 < dt or not np.allclose(np.diff(times), dt):
            raise ValueError("saved frames must use a positive constant timestep")

        def closest(time: float) -> int:
            return int(np.argmin(np.abs(times - time)))

        covariance_indices = np.unique(
            [closest(time) for time in (1.0, 5.0, 20.0, 50.0, 100.0, times[-1])]
        )
        distribution_indices = np.unique(
            [closest(time) for time in (20.0, 50.0, 100.0, times[-1])]
        )
        lag_steps = {}
        lag_origins = {}
        lag_times_us = {}
        joint_pairs = {}
        for nominal in (1, 5, 20):
            key = f"lag_{nominal}"
            steps = max(1, int(round(nominal / dt)))
            latest = len(times) - steps - 1
            if latest < 0:
                raise ValueError(f"trajectory is too short for the {nominal} µs lag")
            lag_steps[key] = steps
            lag_origins[key] = np.unique(np.rint(np.linspace(0, latest, 5)).astype(int))
            lag_times_us[key] = steps * dt
            origin = min(closest(50.0), latest)
            joint_pairs[key] = (origin, origin + steps)
        return cls(
            covariance_indices,
            lag_steps,
            lag_origins,
            lag_times_us,
            distribution_indices,
            joint_pairs,
        )


def moment_targets(
    mean: np.ndarray,
    covariance_history: np.ndarray,
    lagged_covariance: Mapping[str, np.ndarray] | Callable[[int, int], np.ndarray],
    design: EvaluationDesign,
) -> dict[str, np.ndarray]:
    """Select matrices from a population moment calculation for common scoring."""

    mean = np.asarray(mean, dtype=float)
    covariance_history = np.asarray(covariance_history, dtype=float)
    if mean.ndim != 2 or covariance_history.shape != (*mean.shape, mean.shape[1]):
        raise ValueError("mean and covariance history must have shapes (T,B) and (T,B,B)")
    moments = {
        "mean": mean,
        "variance": np.diagonal(covariance_history, axis1=1, axis2=2),
        "covariance": covariance_history[design.covariance_indices],
    }
    for key, steps in design.lag_steps.items():
        if callable(lagged_covariance):
            origins = design.lag_origins[key]
            covariance = np.mean(
                [lagged_covariance(int(origin), int(origin + steps)) for origin in origins],
                axis=0,
            )
        else:
            covariance = np.asarray(lagged_covariance[key], dtype=float)
        if covariance.shape != (mean.shape[1], mean.shape[1]):
            raise ValueError(f"{key} needs one averaged (B,B) cross-covariance matrix")
        moments[key] = covariance
    return moments


def moment_errors(
    estimate: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray]
) -> dict[str, float | None]:
    """Return relative L2 or Frobenius errors, keyed by the evaluated moment."""

    errors = {}
    for key, expected in target.items():
        actual = estimate[key]
        if actual.shape != expected.shape:
            raise ValueError(f"estimated and exact shapes differ for {key}")
        scale = np.linalg.norm(expected.ravel())
        error = np.linalg.norm((actual - expected).ravel())
        errors[key] = float(error / scale) if scale else (0.0 if error == 0 else None)
    return errors


def _empirical_moments(values: np.ndarray, design: EvaluationDesign) -> dict[str, np.ndarray]:
    # Accumulate moments after centering on each saved frame. Process one
    # frame at a time to bound the memory needed for pooled 200 µs scoring.
    runs, frames, bins = values.shape
    mean = np.empty((frames, bins))
    variance = np.empty_like(mean)
    covariance = np.empty((len(design.covariance_indices), bins, bins))
    selected = {int(frame): row for row, frame in enumerate(design.covariance_indices)}
    for frame in range(frames):
        samples = np.asarray(values[:, frame], dtype=float)
        mean[frame] = samples.mean(axis=0)
        centered = samples - mean[frame]
        variance[frame] = np.einsum("ij,ij->j", centered, centered) / (runs - 1)
        if frame in selected:
            covariance[selected[frame]] = centered.T @ centered / (runs - 1)

    result = {"mean": mean, "variance": variance, "covariance": covariance}
    for key, steps in design.lag_steps.items():
        origins = design.lag_origins[key]
        cross = np.zeros((bins, bins))
        for origin in origins:
            end = origin + steps
            start_samples = values[:, origin] - mean[origin]
            end_samples = values[:, end] - mean[end]
            cross += start_samples.T @ end_samples
        result[key] = cross / ((runs - 1) * len(origins))
    return result


def _critical_95(blocks: int) -> float:
    """Two-sided Student t critical values without a SciPy dependency."""

    low_degrees = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
                   2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
                   2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
                   2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
    degrees = blocks - 1
    return low_degrees[degrees - 1] if degrees <= 30 else 2.042


def _crossfit(
    moments: list[dict[str, np.ndarray]], targets: Mapping[str, np.ndarray]
) -> dict[str, dict[str, float | None]]:
    """Independent-block U-statistic for squared population error and its interval."""

    count = len(moments)
    rows, columns = np.triu_indices(count, k=1)
    result = {}
    for key, target in targets.items():
        denominator = np.linalg.norm(target.ravel())
        if denominator == 0:
            result[key] = {
                field: None
                for field in ("squared_estimate", "squared_ci95_lower", "squared_ci95_upper",
                              "estimate", "ci95_lower", "ci95_upper")
            }
            continue
        errors = np.stack([(moment[key] - target).ravel() / denominator for moment in moments])
        pairs = (errors @ errors.T)[rows, columns]
        squared = float(pairs.mean())
        omitted = np.array(
            [pairs[(rows != block) & (columns != block)].mean() for block in range(count)]
        )
        standard_error = np.sqrt((count - 1) / count * np.sum((omitted - omitted.mean()) ** 2))
        margin = _critical_95(count) * standard_error
        lower, upper = float(squared - margin), float(squared + margin)
        result[key] = {
            "squared_estimate": squared,
            "squared_ci95_lower": lower,
            "squared_ci95_upper": upper,
            "estimate": float(np.sqrt(max(squared, 0.0))),
            "ci95_lower": float(np.sqrt(max(lower, 0.0))),
            "ci95_upper": float(np.sqrt(max(upper, 0.0))),
        }
    return result


def _sliced_w1(
    reference: np.ndarray, estimate: np.ndarray, directions: np.ndarray
) -> tuple[float, float]:
    """Evaluate equal-size empirical W1 with limited projection temporaries."""

    raw_total = 0.0
    normalized_total = 0.0
    for batch in np.array_split(directions, (len(directions) + 15) // 16):
        exact = reference @ batch.T
        model = estimate @ batch.T
        scale = np.maximum(exact.std(axis=0), 1.0)
        exact.sort(axis=0)
        model.sort(axis=0)
        distance = np.abs(exact - model).mean(axis=0)
        raw_total += float(distance.sum())
        normalized_total += float(np.sum(distance / scale))
    return raw_total / len(directions), normalized_total / len(directions)


def _js(reference: np.ndarray, estimate: np.ndarray, mean: float, variance: float) -> float:
    # Fixed analytic-reference edges, with overflow bins shared by every model.
    half_range = 4.0 * max(float(np.sqrt(max(variance, 0.0))), 1.0)
    interior_edges = np.linspace(mean - half_range, mean + half_range, 32)
    edges = np.r_[-np.inf, interior_edges, np.inf]
    exact = np.histogram(reference, bins=edges)[0] / len(reference)
    model = np.histogram(estimate, bins=edges)[0] / len(estimate)
    midpoint = 0.5 * (exact + model)

    def kl_terms(probability: np.ndarray) -> float:
        positive = probability > 0
        terms = probability[positive] * np.log(probability[positive] / midpoint[positive])
        return float(np.sum(terms))

    return 0.5 * (kl_terms(exact) + kl_terms(model))


def _distribution_diagnostics(
    reference: np.ndarray,
    estimate: np.ndarray,
    targets: Mapping[str, np.ndarray],
    design: EvaluationDesign,
    directions: np.ndarray,
    joint_directions: np.ndarray,
) -> dict[str, float]:
    frames = design.distribution_indices
    exact = np.asarray(reference[:, frames], dtype=float)
    model = np.asarray(estimate[:, frames], dtype=float)
    raw_w1 = np.abs(np.sort(exact, axis=0) - np.sort(model, axis=0)).mean(axis=0)
    scale = np.maximum(exact.std(axis=0), 1.0)
    js = [
        _js(exact[:, row, column], model[:, row, column],
            targets["mean"][frame, column], targets["variance"][frame, column])
        for row, frame in enumerate(frames)
        for column in range(exact.shape[-1])
    ]
    sliced = [_sliced_w1(exact[:, row], model[:, row], directions) for row in range(len(frames))]
    raw_sliced, normalized_sliced = np.mean(sliced, axis=0)
    result = {
        "marginal_wasserstein": float(raw_w1.mean()),
        "marginal_normalized_wasserstein": float(np.mean(raw_w1 / scale)),
        "marginal_jensen_shannon": float(np.mean(js)),
        "sliced_wasserstein": float(raw_sliced),
        "sliced_normalized_wasserstein": float(normalized_sliced),
    }
    joint = []
    for key, (start, end) in design.joint_pairs.items():
        reference_pair = np.concatenate((reference[:, start], reference[:, end]), axis=1).astype(float)
        estimate_pair = np.concatenate((estimate[:, start], estimate[:, end]), axis=1)
        estimate_pair = estimate_pair.astype(float, copy=False)
        raw, normalized = _sliced_w1(reference_pair, estimate_pair, joint_directions)
        result[f"joint_{key}_sliced_wasserstein"] = raw
        result[f"joint_{key}_sliced_normalized_wasserstein"] = normalized
        joint.append((raw, normalized))
    raw_joint, normalized_joint = np.mean(joint, axis=0)
    result["joint_sliced_wasserstein"] = float(raw_joint)
    result["joint_sliced_normalized_wasserstein"] = float(normalized_joint)
    return result


def _summarize_blocks(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    result = {}
    for group in ("moment_errors", "distribution", "tail", "support"):
        for key in rows[0][group]:
            values = [row[group][key] for row in rows]
            if not all(isinstance(value, (float, int)) for value in values):
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1))
            margin = _critical_95(len(rows)) * std / np.sqrt(len(rows))
            result[f"{group}.{key}"] = {
                "mean": mean,
                "standard_deviation": std,
                "ci95_lower": float(mean - margin),
                "ci95_upper": float(mean + margin),
            }
    return result


def _combine_support(rows: list[dict[str, object]]) -> dict[str, float]:
    entries = [row["support"] for row in rows]
    combined = {key: float(np.mean([row[key] for row in entries])) for key in entries[0]}
    combined["minimum_output"] = min(row["minimum_output"] for row in entries)
    combined["maximum_mass_error"] = max(row["maximum_mass_error"] for row in entries)
    weights = [1.0 - row["empty_entry_fraction"] for row in entries]
    if sum(weights) > 0:
        combined["nonzero_integer_entry_fraction"] = float(
            np.average([row["nonzero_integer_entry_fraction"] for row in entries], weights=weights)
        )
    return combined


def score_ensemble(
    values: np.ndarray,
    reference: np.ndarray,
    targets: Mapping[str, np.ndarray],
    design: EvaluationDesign,
    *,
    n_particles: int,
    blocks: int,
    seed: int,
    projections: int = 64,
) -> dict[str, object]:
    """Score equal independent ensembles and return JSON-serializable summaries.

    The rows in each ensemble must be independent, with equal-sized contiguous
    blocks. Score exact B against exact A for the finite-sampling floor. The
    cross-fit estimates use analytic exact moments independently of exact A.
    """

    values, reference = np.asarray(values), np.asarray(reference)
    if values.ndim != 3 or values.shape != reference.shape:
        raise ValueError("ensemble and independent reference must share shape (runs,T,B)")
    runs, _, bins = values.shape
    if blocks < 3 or runs % blocks or runs // blocks < 2:
        raise ValueError("provide at least three equal blocks with at least two paths each")
    if bins < 2 or projections < 1:
        raise ValueError("at least two bins and one projection are required")

    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((projections, bins))
    directions -= directions.mean(axis=1, keepdims=True)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    joint_directions = rng.standard_normal((projections, 2, bins))
    joint_directions -= joint_directions.mean(axis=2, keepdims=True)
    joint_directions = joint_directions.reshape(projections, 2 * bins)
    joint_directions /= np.linalg.norm(joint_directions, axis=1, keepdims=True)

    frames = design.distribution_indices
    target_mean = targets["mean"][frames]
    target_variance = targets["variance"][frames]

    def score(sample: np.ndarray, exact_sample: np.ndarray, moments: dict) -> dict[str, object]:
        return {
            "runs": len(sample),
            "moment_errors": moment_errors(moments, targets),
            "distribution": _distribution_diagnostics(
                exact_sample, sample, targets, design, directions, joint_directions
            ),
            "tail": empty_tail_probability_diagnostics(
                exact_sample[:, frames], sample[:, frames], target_mean, target_variance,
                time_indices=np.arange(len(frames)),
            ).as_dict(),
        }

    rows = []
    block_moments = []
    block_size = runs // blocks
    for block in range(blocks):
        subset = slice(block * block_size, (block + 1) * block_size)
        sample = values[subset]
        moments = _empirical_moments(sample, design)
        block_moments.append(moments)
        row = score(sample, reference[subset], moments)
        row["block"] = block
        row["support"] = physical_support_diagnostics(sample, n_particles).as_dict()
        rows.append(row)

    pooled = score(values, reference, _empirical_moments(values, design))
    pooled["support"] = _combine_support(rows)
    return {
        "pooled": pooled,
        "blocks": rows,
        "block_summary": _summarize_blocks(rows),
        "crossfit": _crossfit(block_moments, targets),
    }
