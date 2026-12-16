"""Diagnostics used by the spatial-versus-spectral coarse-output comparison.

The existing distribution metrics describe one-time marginals.  The calibrated
spatial control is constructed to match those marginals exactly, so this module
also supplies a small joint-two-time diagnostic.  Tail thresholds are fixed by
the analytic exact mean and variance rather than estimated from either sample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .distribution_metrics import wasserstein_distance_1d

FloatArray = NDArray[np.float64]


def _trajectory_array(values: NDArray[np.generic], name: str) -> NDArray[np.generic]:
    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError(f"{name} must have shape (runs, time, bins)")
    if array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] == 0:
        raise ValueError(f"{name} must be nonempty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True, slots=True)
class PhysicalSupportDiagnostics:
    """Nonnegativity, conservation, emptiness, and integer-support checks."""

    minimum_output: float
    negative_entry_fraction: float
    trajectories_with_any_negative_fraction: float
    maximum_mass_error: float
    mean_absolute_mass_error: float
    integer_entry_fraction: float
    nonzero_integer_entry_fraction: float
    trajectories_all_integer_fraction: float
    empty_entry_fraction: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def physical_support_diagnostics(
    values: NDArray[np.generic],
    total_mass: int | float,
    *,
    negative_tolerance: float = 1.0e-12,
    integer_tolerance: float = 1.0e-9,
) -> PhysicalSupportDiagnostics:
    """Summarize whether a trajectory ensemble has physical count support.

    ``nonzero_integer_entry_fraction`` excludes exact zeros because a projected
    continuous readout may contain many clipped zeros without having integer
    support away from the boundary.
    """

    array = _trajectory_array(values, "values")
    mass = float(total_mass)
    if not np.isfinite(mass) or mass < 0.0:
        raise ValueError("total_mass must be finite and nonnegative")
    if negative_tolerance < 0.0 or integer_tolerance < 0.0:
        raise ValueError("tolerances must be nonnegative")

    floating = np.asarray(array, dtype=float)
    negative = floating < -negative_tolerance
    mass_error = np.abs(floating.sum(axis=-1) - mass)
    integer = np.abs(floating - np.rint(floating)) <= integer_tolerance
    nonzero = np.abs(floating) > integer_tolerance
    if np.any(nonzero):
        nonzero_integer_fraction = float(np.mean(integer[nonzero]))
    else:
        nonzero_integer_fraction = 1.0

    return PhysicalSupportDiagnostics(
        minimum_output=float(np.min(floating)),
        negative_entry_fraction=float(np.mean(negative)),
        trajectories_with_any_negative_fraction=float(
            np.mean(np.any(negative, axis=(1, 2)))
        ),
        maximum_mass_error=float(np.max(mass_error)),
        mean_absolute_mass_error=float(np.mean(mass_error)),
        integer_entry_fraction=float(np.mean(integer)),
        nonzero_integer_entry_fraction=nonzero_integer_fraction,
        trajectories_all_integer_fraction=float(
            np.mean(np.all(integer, axis=(1, 2)))
        ),
        empty_entry_fraction=float(np.mean(np.abs(floating) <= integer_tolerance)),
    )


@dataclass(frozen=True, slots=True)
class EmptyTailDiagnostics:
    """Absolute errors in empty, lower-tail, and upper-tail probabilities."""

    empty_probability_mean_absolute_error: float
    empty_probability_maximum_absolute_error: float
    lower_tail_probability_mean_absolute_error: float
    lower_tail_probability_maximum_absolute_error: float
    upper_tail_probability_mean_absolute_error: float
    upper_tail_probability_maximum_absolute_error: float
    reference_mean_empty_probability: float
    estimate_mean_empty_probability: float
    reference_mean_lower_tail_probability: float
    estimate_mean_lower_tail_probability: float
    reference_mean_upper_tail_probability: float
    estimate_mean_upper_tail_probability: float
    sigma_multiple: float
    evaluated_marginals: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def empty_tail_probability_diagnostics(
    reference_runs: NDArray[np.generic],
    estimate_runs: NDArray[np.generic],
    exact_mean: FloatArray,
    exact_variance: FloatArray,
    *,
    time_indices: Sequence[int] | NDArray[np.integer],
    sigma_multiple: float = 2.0,
    empty_tolerance: float = 1.0e-9,
) -> EmptyTailDiagnostics:
    """Compare selected empty and tail probabilities with an exact ensemble.

    The lower event is ``X <= floor(mu - k sigma)`` and the upper event is
    ``X >= ceil(mu + k sigma)``.  Thresholds are therefore independent of both
    Monte Carlo samples.  Absolute probability errors remain meaningful for
    rare or exactly impossible events.
    """

    reference = _trajectory_array(reference_runs, "reference_runs")
    estimate = _trajectory_array(estimate_runs, "estimate_runs")
    if reference.shape[1:] != estimate.shape[1:]:
        raise ValueError("reference and estimate time/bin shapes must match")
    mean = np.asarray(exact_mean, dtype=float)
    variance = np.asarray(exact_variance, dtype=float)
    if mean.shape != reference.shape[1:] or variance.shape != reference.shape[1:]:
        raise ValueError("exact moments must match the trajectory time/bin shape")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)):
        raise ValueError("exact moments must be finite")
    if np.min(variance) < -1.0e-12:
        raise ValueError("exact_variance must be nonnegative")
    if not np.isfinite(sigma_multiple) or sigma_multiple <= 0.0:
        raise ValueError("sigma_multiple must be positive and finite")
    if empty_tolerance < 0.0:
        raise ValueError("empty_tolerance must be nonnegative")

    times = np.asarray(time_indices, dtype=np.int64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("time_indices must be a nonempty vector")
    if np.min(times) < 0 or np.max(times) >= reference.shape[1]:
        raise ValueError("time index outside the available trajectory")

    selected_mean = mean[times]
    selected_variance = np.clip(variance[times], 0.0, None)
    deviation = sigma_multiple * np.sqrt(selected_variance)
    lower_threshold = np.floor(selected_mean - deviation)
    upper_threshold = np.ceil(selected_mean + deviation)
    reference_values = np.asarray(reference[:, times, :], dtype=float)
    estimate_values = np.asarray(estimate[:, times, :], dtype=float)

    reference_empty = np.mean(np.abs(reference_values) <= empty_tolerance, axis=0)
    estimate_empty = np.mean(np.abs(estimate_values) <= empty_tolerance, axis=0)
    reference_lower = np.mean(
        reference_values <= lower_threshold[None, :, :], axis=0
    )
    estimate_lower = np.mean(
        estimate_values <= lower_threshold[None, :, :], axis=0
    )
    reference_upper = np.mean(
        reference_values >= upper_threshold[None, :, :], axis=0
    )
    estimate_upper = np.mean(
        estimate_values >= upper_threshold[None, :, :], axis=0
    )

    empty_error = np.abs(estimate_empty - reference_empty)
    lower_error = np.abs(estimate_lower - reference_lower)
    upper_error = np.abs(estimate_upper - reference_upper)
    return EmptyTailDiagnostics(
        empty_probability_mean_absolute_error=float(np.mean(empty_error)),
        empty_probability_maximum_absolute_error=float(np.max(empty_error)),
        lower_tail_probability_mean_absolute_error=float(np.mean(lower_error)),
        lower_tail_probability_maximum_absolute_error=float(np.max(lower_error)),
        upper_tail_probability_mean_absolute_error=float(np.mean(upper_error)),
        upper_tail_probability_maximum_absolute_error=float(np.max(upper_error)),
        reference_mean_empty_probability=float(np.mean(reference_empty)),
        estimate_mean_empty_probability=float(np.mean(estimate_empty)),
        reference_mean_lower_tail_probability=float(np.mean(reference_lower)),
        estimate_mean_lower_tail_probability=float(np.mean(estimate_lower)),
        reference_mean_upper_tail_probability=float(np.mean(reference_upper)),
        estimate_mean_upper_tail_probability=float(np.mean(estimate_upper)),
        sigma_multiple=float(sigma_multiple),
        evaluated_marginals=int(times.size * reference.shape[2]),
    )


@dataclass(frozen=True, slots=True)
class JointTimeDistributionDiagnostics:
    """Sliced Wasserstein error for concatenated pairs of spatial states."""

    joint_sliced_wasserstein: float
    joint_sliced_normalized_wasserstein: float
    time_pairs: int
    n_projections: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def joint_time_sliced_wasserstein(
    reference_runs: NDArray[np.generic],
    estimate_runs: NDArray[np.generic],
    *,
    time_pairs: Sequence[tuple[int, int]],
    n_projections: int = 64,
    seed: int = 0,
) -> JointTimeDistributionDiagnostics:
    """Compare joint laws of pairs ``(X_s, X_t)`` by random projections.

    Each direction is centered separately on its first and second spatial
    block.  This removes both fixed-total-mass directions while retaining
    cross-time fluctuation structure.
    """

    reference = _trajectory_array(reference_runs, "reference_runs")
    estimate = _trajectory_array(estimate_runs, "estimate_runs")
    if reference.shape[1:] != estimate.shape[1:]:
        raise ValueError("reference and estimate time/bin shapes must match")
    pairs = tuple((int(first), int(second)) for first, second in time_pairs)
    if not pairs:
        raise ValueError("time_pairs must be nonempty")
    if any(
        first < 0
        or second < 0
        or first >= reference.shape[1]
        or second >= reference.shape[1]
        for first, second in pairs
    ):
        raise ValueError("time pair outside the available trajectory")
    if n_projections <= 0:
        raise ValueError("n_projections must be positive")

    bins = reference.shape[2]
    generator = np.random.default_rng(seed)
    directions = generator.standard_normal((n_projections, 2, bins))
    directions -= directions.mean(axis=2, keepdims=True)
    directions = directions.reshape(n_projections, 2 * bins)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions /= np.maximum(norms, np.finfo(float).eps)

    raw_distances: list[float] = []
    normalized_distances: list[float] = []
    for first, second in pairs:
        reference_pair = np.concatenate(
            (reference[:, first, :], reference[:, second, :]), axis=1
        )
        estimate_pair = np.concatenate(
            (estimate[:, first, :], estimate[:, second, :]), axis=1
        )
        reference_projection = reference_pair @ directions.T
        estimate_projection = estimate_pair @ directions.T
        for projection in range(n_projections):
            reference_samples = reference_projection[:, projection]
            estimate_samples = estimate_projection[:, projection]
            distance = wasserstein_distance_1d(reference_samples, estimate_samples)
            scale = max(float(np.std(reference_samples, ddof=0)), 1.0)
            raw_distances.append(distance)
            normalized_distances.append(distance / scale)

    return JointTimeDistributionDiagnostics(
        joint_sliced_wasserstein=float(np.mean(raw_distances)),
        joint_sliced_normalized_wasserstein=float(
            np.mean(normalized_distances)
        ),
        time_pairs=len(pairs),
        n_projections=int(n_projections),
    )
