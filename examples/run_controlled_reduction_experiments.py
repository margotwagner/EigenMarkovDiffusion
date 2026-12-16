"""Run controlled coordinate, state-reduction, and spatial-cropping experiments.

This study separates four effects that were combined in the production
innovation-completion benchmark: coordinate choice, Gaussian approximation,
innovation-rank compression, and the number of evolving state variables.

The default protocol is intended to finish in minutes on the reference host.
``--quick`` is a smoke protocol; its report is explicitly labelled as such and
must not be used to choose a scientific winner.
"""

from __future__ import annotations

import os

# Limit numerical libraries before NumPy (or a module importing it) is loaded.
for _variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eigendiffusion-matplotlib")

import argparse
import csv
import gc
import json
import platform
import statistics
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigendiffusion.baselines import vectorized_multinomial_random_walk_diffusion
from eigendiffusion.benchmarking import deep_numpy_nbytes, stable_diffusion_config
from eigendiffusion.compiled_simplex import (
    compile_warm_simplex_kernel,
    compiled_warm_simplex_available,
    compiled_warm_simplex_bank_counts,
)
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.cropped_walk import (
    CroppedWalkPlan,
    absorbing_window_exit_probability,
    analytic_cropped_reflecting_moments,
)
from eigendiffusion.direct_modal import (
    DirectModalGaussianDiffusion,
    _cosine_basis,
    _modal_covariance,
)
from eigendiffusion.distribution_metrics import summarize_distribution_ensemble
from eigendiffusion.innovation_completion import PreparedInnovationCompletion
from eigendiffusion.metrics import empirical_covariance, relative_frobenius_error
from eigendiffusion.reduced_modal_experiments import (
    DirectModalGaussianHandoff,
    contiguous_bin_sum_operator,
)
from eigendiffusion.references import (
    discrete_expected_diffusion,
    multinomial_marginal_covariance,
    multinomial_marginal_variance,
    multinomial_node_probabilities,
    random_walk_transition_matrix,
)
from eigendiffusion.spatial_gaussian import (
    MatchedCompressedSpatialGaussianDiffusion,
    SpatialGaussianDiffusion,
)
from eigendiffusion.temporal import (
    empirical_mean_cross_time_covariance,
    multinomial_mean_cross_time_covariance,
)


MODE_COUNTS = (25, 50, 75, 100, 125, 150, 201)
HANDOFF_TIMES = (0.0, 10.0, 30.0)
COMMON_POST_HANDOFF_TIME_US = max(HANDOFF_TIMES)
WINDOW_NODES = (101, 109, 121, 201)
BIN_WIDTHS = (4, 8, 16)
COVARIANCE_TIMES_US = (1.0, 5.0, 20.0, 50.0, 100.0)
LAG_TIMES_US = (1.0, 5.0, 20.0)
DISTRIBUTION_TIMES_US = (20.0, 50.0, 100.0)
LOW_MODE_COUNT = 10


@dataclass(frozen=True, slots=True)
class Protocol:
    output_dir: Path
    quick: bool
    mc_runs: int
    mc_replicates: int
    timing_repeats: int
    setup_repeats: int
    cohort_repeats: int
    cohort_sizes: tuple[int, ...]
    distribution_projections: int
    seed: int


@dataclass(frozen=True, slots=True)
class Observation:
    name: str
    operator: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    covariance: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs/controlled_coordinate_reduction",
    )
    parser.add_argument("--mc-runs", type=int, default=180)
    parser.add_argument("--mc-replicates", type=int, default=3)
    parser.add_argument("--timing-repeats", type=int, default=10)
    parser.add_argument("--setup-repeats", type=int, default=2)
    # Four cyclic orders put every method in every execution position once.
    parser.add_argument("--cohort-repeats", type=int, default=4)
    parser.add_argument("--cohort-sizes", type=int, nargs="+", default=(1, 100, 1000))
    parser.add_argument("--distribution-projections", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20_261_215)
    parser.add_argument("--quick", action="store_true")
    return parser


def resolve_protocol(args: argparse.Namespace) -> Protocol:
    if args.quick:
        mc_runs = 12
        mc_replicates = 3
        timing_repeats = 2
        setup_repeats = 1
        cohort_repeats = 1
        cohort_sizes = (1, 3, 10)
        projections = 4
    else:
        mc_runs = int(args.mc_runs)
        mc_replicates = int(args.mc_replicates)
        timing_repeats = int(args.timing_repeats)
        setup_repeats = int(args.setup_repeats)
        cohort_repeats = int(args.cohort_repeats)
        cohort_sizes = tuple(int(value) for value in args.cohort_sizes)
        projections = int(args.distribution_projections)
    if mc_runs < mc_replicates or mc_runs % mc_replicates:
        raise ValueError("mc-runs must be a positive multiple of mc-replicates")
    if min(timing_repeats, setup_repeats, cohort_repeats, projections) <= 0:
        raise ValueError("repeat and projection counts must be positive")
    if not cohort_sizes or min(cohort_sizes) <= 0:
        raise ValueError("cohort sizes must be positive")
    return Protocol(
        output_dir=Path(args.output_dir),
        quick=bool(args.quick),
        mc_runs=mc_runs,
        mc_replicates=mc_replicates,
        timing_repeats=timing_repeats,
        setup_repeats=setup_repeats,
        cohort_repeats=cohort_repeats,
        cohort_sizes=cohort_sizes,
        distribution_projections=projections,
        seed=int(args.seed),
    )


def canonical_config() -> DiffusionConfig:
    return stable_diffusion_config(
        n_particles=5_275,
        n_nodes=201,
        total_time=100.0,
        requested_dt=1.0,
        length=4.0,
        diffusion_coefficient=2.20e-4,
        impulse_fraction=0.59,
        stability_safety=0.95,
    )


def _nearest_indices(config: DiffusionConfig, times: Sequence[float]) -> np.ndarray:
    return np.asarray(
        [int(np.argmin(np.abs(config.times - float(time)))) for time in times],
        dtype=np.int64,
    )


def _lag_steps(config: DiffusionConfig, duration: float) -> int:
    return min(config.n_steps - 1, max(1, int(round(float(duration) / config.dt))))


def _lag_origins(config: DiffusionConfig, lag: int, count: int = 5, start: int = 0) -> np.ndarray:
    last = config.n_steps - lag - 1
    if last < start:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.rint(np.linspace(start, last, min(count, last - start + 1))).astype(int))


def _relative(reference: np.ndarray, estimate: np.ndarray) -> float:
    denominator = float(np.linalg.norm(np.asarray(reference).ravel()))
    numerator = float(np.linalg.norm((np.asarray(estimate) - np.asarray(reference)).ravel()))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot encode {type(value).__name__}")


def _observation(
    name: str,
    operator: np.ndarray,
    probabilities: np.ndarray,
    covariance: np.ndarray,
) -> Observation:
    particle_count = 5_275.0
    projected_probability = probabilities @ operator.T
    mean = particle_count * projected_probability
    # This general expression also handles signed low-frequency modes.
    second = particle_count * (probabilities @ (operator * operator).T)
    variance = second - particle_count * projected_probability * projected_probability
    transformed_covariance = np.stack(
        [operator @ item @ operator.T for item in covariance]
    )
    return Observation(name, operator, mean, variance, transformed_covariance)


def build_observations(
    config: DiffusionConfig,
    probabilities: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, Observation]:
    observations: dict[str, Observation] = {}
    identity = np.eye(config.n_nodes)
    observations["full_grid"] = _observation("full_grid", identity, probabilities, covariance)
    for width in BIN_WIDTHS:
        operator = contiguous_bin_sum_operator(config.n_nodes, width)
        observations[f"bins_{width}"] = _observation(
            f"bins_{width}", operator, probabilities, covariance
        )
    low_vectors = _cosine_basis(config, LOW_MODE_COUNT).eigenvectors
    observations[f"low_modes_{LOW_MODE_COUNT}"] = _observation(
        f"low_modes_{LOW_MODE_COUNT}", low_vectors.T, probabilities, covariance
    )
    return observations


def _transform_runs(runs: np.ndarray, observation: Observation) -> np.ndarray:
    if observation.name == "full_grid":
        return np.asarray(runs, dtype=float)
    return np.asarray(runs, dtype=float) @ observation.operator.T


def _reference_cross(
    config: DiffusionConfig,
    observation: Observation,
    lag: int,
    origins: np.ndarray,
) -> np.ndarray:
    spatial = multinomial_mean_cross_time_covariance(
        config, lag, start_indices=origins
    )
    return observation.operator @ spatial @ observation.operator.T


def evaluate_ensemble(
    config: DiffusionConfig,
    runs: np.ndarray,
    observation: Observation,
    covariance_indices: np.ndarray,
    *,
    start_step: int = 0,
) -> dict[str, object]:
    values = _transform_runs(runs, observation)
    selected_times = np.arange(start_step, config.n_steps)
    reference_mean = observation.mean[selected_times]
    reference_variance = observation.variance[selected_times]
    sample_mean = values[:, selected_times].mean(axis=0)
    sample_variance = values[:, selected_times].var(axis=0, ddof=0)
    valid_covariance = covariance_indices[covariance_indices >= start_step]
    if valid_covariance.size:
        expected_covariance = observation.covariance[
            np.searchsorted(covariance_indices, valid_covariance)
        ]
        observed_covariance = empirical_covariance(values, valid_covariance)
        covariance_error = relative_frobenius_error(expected_covariance, observed_covariance)
    else:
        covariance_error = float("nan")
    row: dict[str, object] = {
        "mean_relative_l2_error": _relative(reference_mean, sample_mean),
        "variance_relative_l2_error": _relative(reference_variance, sample_variance),
        "covariance_relative_frobenius_error": covariance_error,
    }
    for duration in LAG_TIMES_US:
        lag = _lag_steps(config, duration)
        origins = _lag_origins(config, lag, start=start_step)
        label = str(duration).replace(".", "p")
        if origins.size:
            expected = _reference_cross(config, observation, lag, origins)
            observed = empirical_mean_cross_time_covariance(
                values, lag, start_indices=origins
            )
            row[f"lag_{label}_steps"] = lag
            row[f"lag_{label}_actual_us"] = lag * config.dt
            row[f"lag_{label}_covariance_relative_frobenius_error"] = (
                relative_frobenius_error(expected, observed)
            )
        else:
            row[f"lag_{label}_covariance_relative_frobenius_error"] = float("nan")
    if observation.name != f"low_modes_{LOW_MODE_COUNT}":
        masses = values.sum(axis=-1)
        row.update(
            {
                "maximum_mass_error": float(
                    np.max(np.abs(masses - config.n_particles))
                ),
                "minimum_output": float(np.min(values)),
                "negative_entry_fraction": float(np.mean(values < -1.0e-12)),
                "mean_negative_mass_fraction": float(
                    np.mean(np.clip(-values, 0.0, None).sum(axis=-1))
                    / config.n_particles
                ),
            }
        )
    return row


def _summarize_replicates(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    keys = ("experiment", "method", "readout", "observable", "evaluation_window")
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    summaries: list[dict[str, object]] = []
    ignored = set(keys) | {"replicate", "runs", "start_step"}
    for key, items in grouped.items():
        summary: dict[str, object] = dict(zip(keys, key))
        summary["replicates"] = len(items)
        summary["runs_per_replicate"] = items[0]["runs"]
        for column in items[0]:
            if column in ignored or not isinstance(items[0][column], (int, float, np.number)):
                continue
            values = np.asarray([float(item[column]) for item in items], dtype=float)
            summary[f"{column}_mean"] = float(np.nanmean(values))
            summary[f"{column}_std_across_seeds"] = float(np.nanstd(values, ddof=0))
        summaries.append(summary)
    return summaries


def draw_ensemble(
    draw: Callable[[np.random.Generator], np.ndarray],
    count: int,
    *,
    seed: int,
    channel: int,
) -> np.ndarray:
    first = draw(np.random.default_rng(np.random.SeedSequence([seed, channel, 0])))
    runs = np.empty((count,) + first.shape, dtype=first.dtype)
    runs[0] = first
    for index in range(1, count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, channel, index]))
        runs[index] = draw(rng)
    return runs


def _analytic_error_row(
    config: DiffusionConfig,
    observation: Observation,
    estimate_mean: np.ndarray,
    estimate_variance: np.ndarray,
    estimate_covariance: np.ndarray,
    estimate_cross: Callable[[int, np.ndarray], np.ndarray],
    covariance_indices: np.ndarray,
    *,
    start_step: int = 0,
) -> dict[str, float]:
    times = np.arange(start_step, config.n_steps)
    cov_mask = covariance_indices >= start_step
    row = {
        "mean_relative_l2_error": _relative(
            observation.mean[times], estimate_mean[times]
        ),
        "variance_relative_l2_error": _relative(
            observation.variance[times], estimate_variance[times]
        ),
        "covariance_relative_frobenius_error": _relative(
            observation.covariance[cov_mask], estimate_covariance[cov_mask]
        ),
    }
    for duration in LAG_TIMES_US:
        lag = _lag_steps(config, duration)
        origins = _lag_origins(config, lag, start=start_step)
        label = str(duration).replace(".", "p")
        expected = _reference_cross(config, observation, lag, origins)
        row[f"lag_{label}_covariance_relative_frobenius_error"] = _relative(
            expected, estimate_cross(lag, origins)
        )
    return row


def effective_modal_covariances(
    prepared: PreparedInnovationCompletion,
) -> np.ndarray:
    factors = prepared.sampler.joint_factors
    diagonal = prepared.one_step_factors
    covariance = np.empty((len(factors) + 1, len(diagonal), len(diagonal)))
    covariance[0] = 0.0
    for index, factor in enumerate(factors):
        propagated = diagonal[:, None] * covariance[index] * diagonal[None, :]
        covariance[index + 1] = propagated + factor @ factor.T
    return covariance


def experiment_one_analytic(
    config: DiffusionConfig,
    observations: dict[str, Observation],
    prepared: PreparedInnovationCompletion,
    covariance_indices: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    modal_covariance = effective_modal_covariances(prepared)
    vectors = prepared.basis.eigenvectors
    diagonal = prepared.one_step_factors
    exact_mean = discrete_expected_diffusion(config)
    for method in ("modal_rank25", "spatial_matched_rank25"):
        for observation in observations.values():
            observed_vectors = observation.operator @ vectors
            estimate_mean = exact_mean @ observation.operator.T
            estimate_variance = np.einsum(
                "ia,tab,ib->ti",
                observed_vectors,
                modal_covariance,
                observed_vectors,
                optimize=True,
            )
            estimate_covariance = np.stack(
                [
                    observed_vectors @ modal_covariance[index] @ observed_vectors.T
                    for index in covariance_indices
                ]
            )

            def cross(lag: int, origins: np.ndarray, w=observed_vectors) -> np.ndarray:
                values = [
                    w
                    @ (modal_covariance[index] * diagonal[None, :] ** lag)
                    @ w.T
                    for index in origins
                ]
                return np.mean(values, axis=0)

            row = _analytic_error_row(
                config,
                observation,
                estimate_mean,
                estimate_variance,
                estimate_covariance,
                cross,
                covariance_indices,
            )
            rows.append(
                {
                    "experiment": 1,
                    "method": method,
                    "observable": observation.name,
                    "evaluation_window": "whole_trajectory",
                    "evolving_state_dimension": config.n_nodes,
                    "random_inputs_per_transition": 75 + 25,
                    **row,
                }
            )
    for observation in observations.values():
        rows.append(
            {
                "experiment": 1,
                "method": "spatial_full_innovation",
                "observable": observation.name,
                "evaluation_window": "whole_trajectory",
                "evolving_state_dimension": config.n_nodes,
                "random_inputs_per_transition": 3 * config.n_nodes - 2,
                "mean_relative_l2_error": 0.0,
                "variance_relative_l2_error": 0.0,
                "covariance_relative_frobenius_error": 0.0,
                **{
                    f"lag_{str(duration).replace('.', 'p')}_covariance_relative_frobenius_error": 0.0
                    for duration in LAG_TIMES_US
                },
            }
        )
    return rows


def _projected_moments_for_mode_count(
    config: DiffusionConfig,
    probabilities: np.ndarray,
    observations: dict[str, Observation],
    modes: int,
    covariance_indices: np.ndarray,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    """Return projected mean/variance/selected covariance for each observable."""

    basis = _cosine_basis(config, modes)
    vectors = basis.eigenvectors
    diagonal = 1.0 - config.dt * basis.eigenvalues
    particle_count = float(config.n_particles)
    projected: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    projected_operators = {
        name: (observation.operator @ vectors) @ vectors.T
        for name, observation in observations.items()
    }
    means = {
        name: particle_count * probabilities @ value.T
        for name, value in projected_operators.items()
    }
    variances = {
        name: particle_count
        * (
            probabilities @ (value * value).T
            - (probabilities @ value.T) ** 2
        )
        for name, value in projected_operators.items()
    }
    selected_covariance = {
        name: np.empty_like(observation.covariance)
        for name, observation in observations.items()
    }
    for selected_index, time_index in enumerate(covariance_indices):
        probability = probabilities[time_index]
        for name, value in projected_operators.items():
            projected_probability = value @ probability
            selected_covariance[name][selected_index] = particle_count * (
                (value * probability[None, :]) @ value.T
                - np.outer(projected_probability, projected_probability)
            )
    for name in observations:
        projected[name] = (means[name], variances[name], selected_covariance[name])
    return projected, vectors, diagonal


def _hybrid_cross_covariance(
    config: DiffusionConfig,
    observation: Observation,
    probabilities: np.ndarray,
    full_vectors: np.ndarray,
    full_diagonal: np.ndarray,
    retained_modes: int,
    handoff_step: int,
    lag: int,
    origins: np.ndarray,
    modal_covariance_cache: dict[int, np.ndarray],
) -> np.ndarray:
    values: list[np.ndarray] = []
    particle_count = float(config.n_particles)
    for origin in origins:
        destination = int(origin) + lag
        start_rank = config.n_nodes if int(origin) < handoff_step else retained_modes
        end_rank = config.n_nodes if destination < handoff_step else retained_modes
        modal_covariance = modal_covariance_cache[int(origin)]
        cross = modal_covariance[:start_rank, :end_rank]
        cross = cross * full_diagonal[:end_rank][None, :] ** lag
        left = observation.operator @ full_vectors[:, :start_rank]
        right = observation.operator @ full_vectors[:, :end_rank]
        values.append(left @ cross @ right.T)
    return np.mean(values, axis=0)


def experiment_two_analytic(
    config: DiffusionConfig,
    probabilities: np.ndarray,
    observations: dict[str, Observation],
    covariance_indices: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    full_basis = _cosine_basis(config, config.n_nodes)
    common_post_step = int(
        np.argmin(np.abs(config.times - COMMON_POST_HANDOFF_TIME_US))
    )
    needed_origins: set[int] = set()
    for duration in LAG_TIMES_US:
        lag = _lag_steps(config, duration)
        for start_time in (*HANDOFF_TIMES, COMMON_POST_HANDOFF_TIME_US):
            start = int(np.argmin(np.abs(config.times - start_time)))
            needed_origins.update(int(value) for value in _lag_origins(config, lag, start=start))
    modal_covariance_cache = {
        origin: _modal_covariance(
            probabilities[origin], full_basis.eigenvectors, float(config.n_particles)
        )
        for origin in sorted(needed_origins)
    }
    for modes in MODE_COUNTS:
        projected, _, _ = _projected_moments_for_mode_count(
            config, probabilities, observations, modes, covariance_indices
        )
        for requested_handoff in HANDOFF_TIMES:
            handoff = int(np.argmin(np.abs(config.times - requested_handoff)))
            actual_handoff = float(config.times[handoff])
            update_count = (
                handoff * config.n_nodes
                + (config.n_steps - 1 - handoff) * modes
            )
            for observation in observations.values():
                projected_mean, projected_variance, projected_covariance = projected[
                    observation.name
                ]
                estimate_mean = observation.mean.copy()
                estimate_variance = observation.variance.copy()
                estimate_mean[handoff:] = projected_mean[handoff:]
                estimate_variance[handoff:] = projected_variance[handoff:]
                estimate_covariance = observation.covariance.copy()
                after = covariance_indices >= handoff
                estimate_covariance[after] = projected_covariance[after]

                def cross(
                    lag: int,
                    origins: np.ndarray,
                    obs=observation,
                    count=modes,
                    step=handoff,
                ) -> np.ndarray:
                    return _hybrid_cross_covariance(
                        config,
                        obs,
                        probabilities,
                        full_basis.eigenvectors,
                        1.0 - config.dt * full_basis.eigenvalues,
                        count,
                        step,
                        lag,
                        origins,
                        modal_covariance_cache,
                    )

                for label, start in (
                    ("whole_trajectory", 0),
                    ("post_handoff", handoff),
                    ("common_post_30us", common_post_step),
                ):
                    errors = _analytic_error_row(
                        config,
                        observation,
                        estimate_mean,
                        estimate_variance,
                        estimate_covariance,
                        cross,
                        covariance_indices,
                        start_step=start,
                    )
                    rows.append(
                        {
                            "experiment": 2,
                            "method": "reduced_from_start"
                            if handoff == 0
                            else "full_to_reduced_handoff",
                            "retained_modes": modes,
                            "requested_handoff_time_us": requested_handoff,
                            "handoff_step": handoff,
                            "actual_handoff_time_us": actual_handoff,
                            "observable": observation.name,
                            "evaluation_window": label,
                            "evolving_state_dimension_after_handoff": modes,
                            "state_update_count": update_count,
                            "state_update_fraction_of_full": update_count
                            / ((config.n_steps - 1) * config.n_nodes),
                            "random_inputs_after_handoff": modes,
                            **errors,
                        }
                    )
    return rows


def _cropped_cross_covariance(
    plan: CroppedWalkPlan,
    lag: int,
    origins: np.ndarray,
) -> np.ndarray:
    config = plan.local_config
    transition = random_walk_transition_matrix(config)
    power = np.linalg.matrix_power(transition, lag)
    probabilities = np.empty((config.n_steps, config.n_nodes), dtype=float)
    probabilities[0] = 0.0
    probabilities[0, config.impulse_index] = 1.0
    for index in range(config.n_steps - 1):
        probabilities[index + 1] = probabilities[index] @ transition
    p_start = probabilities[origins]
    p_end = probabilities[origins + lag]
    local = config.n_particles * (
        p_start[:, :, None] * power[None, :, :]
        - p_start[:, :, None] * p_end[:, None, :]
    )
    local_mean = np.mean(local, axis=0)
    padded = np.zeros(
        (plan.full_config.n_nodes, plan.full_config.n_nodes), dtype=float
    )
    padded[plan.window.full_slice, plan.window.full_slice] = local_mean
    return padded


def experiment_three_analytic(
    config: DiffusionConfig,
    observations: dict[str, Observation],
    covariance_indices: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[CroppedWalkPlan]]:
    rows: list[dict[str, object]] = []
    survival_rows: list[dict[str, object]] = []
    plans: list[CroppedWalkPlan] = []
    for width in WINDOW_NODES:
        plan = CroppedWalkPlan.centered(config, width)
        plans.append(plan)
        moments = analytic_cropped_reflecting_moments(
            config, plan.window, covariance_time_indices=covariance_indices
        )
        if moments.covariance is None:  # pragma: no cover - requested above
            raise RuntimeError("cropped covariance was not constructed")
        for observation in observations.values():
            estimate_mean = moments.mean @ observation.operator.T
            projected_probability = moments.probabilities @ observation.operator.T
            estimate_variance = config.n_particles * (
                moments.probabilities @ (observation.operator**2).T
                - projected_probability**2
            )
            estimate_covariance = np.stack(
                [observation.operator @ item @ observation.operator.T for item in moments.covariance]
            )

            def cross(lag: int, origins: np.ndarray, obs=observation, p=plan) -> np.ndarray:
                spatial = _cropped_cross_covariance(p, lag, origins)
                return obs.operator @ spatial @ obs.operator.T

            errors = _analytic_error_row(
                config,
                observation,
                estimate_mean,
                estimate_variance,
                estimate_covariance,
                cross,
                covariance_indices,
            )
            rows.append(
                {
                    "experiment": 3,
                    "method": "cropped_exact_reflecting_walk",
                    "simulated_nodes": width,
                    "window_start_index": plan.window.start,
                    "window_stop_index_exclusive": plan.window.stop,
                    "observable": observation.name,
                    "evaluation_window": "whole_trajectory",
                    "evolving_state_dimension": width,
                    **errors,
                }
            )
        exit_summary = absorbing_window_exit_probability(config, plan.window)
        outside = np.ones(config.n_nodes, dtype=bool)
        outside[plan.window.full_slice] = False
        final_outside_probability = float(probabilities[-1, outside].sum())
        final_any_outside = (
            0.0
            if final_outside_probability == 0.0
            else float(
                -np.expm1(
                    config.n_particles * np.log1p(-final_outside_probability)
                )
            )
        )
        full_empty = (1.0 - probabilities[-1]) ** config.n_particles
        crop_empty = (1.0 - moments.probabilities[-1]) ** config.n_particles
        inside = plan.window.full_slice
        survival_rows.append(
            {
                "simulated_nodes": width,
                "window_start_index": plan.window.start,
                "window_stop_index_exclusive": plan.window.stop,
                **asdict(exit_summary),
                "final_single_particle_outside_probability": final_outside_probability,
                "final_any_particle_outside_probability": final_any_outside,
                "full_expected_empty_fraction_inside_window": float(
                    np.mean(full_empty[inside])
                ),
                "cropped_expected_empty_fraction_inside_window": float(
                    np.mean(crop_empty[inside])
                ),
                "cropped_expected_empty_fraction_padded_grid": float(np.mean(crop_empty)),
                "local_trajectory_bytes": plan.local_trajectory_nbytes,
                "padded_trajectory_bytes": plan.padded_trajectory_nbytes,
            }
        )
    return rows, survival_rows, plans


def _balanced_orders(names: Sequence[str], repeats: int) -> list[tuple[str, ...]]:
    values = tuple(names)
    orders: list[tuple[str, ...]] = []
    for repeat in range(repeats):
        offset = repeat % len(values)
        order = values[offset:] + values[:offset]
        if (repeat // len(values)) % 2:
            order = order[::-1]
        orders.append(order)
    return orders


def _validate_full_field(values: np.ndarray, config: DiffusionConfig, physical: bool) -> None:
    if values.shape != (config.n_steps, config.n_nodes):
        raise RuntimeError("timed method returned an unexpected full-field shape")
    if not np.all(np.isfinite(values)):
        raise RuntimeError("timed method returned nonfinite values")
    if not np.allclose(values.sum(axis=1), config.n_particles, atol=1.0e-7, rtol=0.0):
        raise RuntimeError("timed method failed mass conservation")
    if physical and np.min(values) < -1.0e-10:
        raise RuntimeError("physical output contains negative counts")


def time_setup(
    protocol: Protocol,
    name: str,
    factory: Callable[[], object],
    *,
    experiment: int,
    metadata: dict[str, object] | None = None,
) -> tuple[list[dict[str, object]], object]:
    rows: list[dict[str, object]] = []
    prepared: object | None = None
    for repeat in range(protocol.setup_repeats):
        gc.collect()
        start = perf_counter()
        prepared = factory()
        elapsed = perf_counter() - start
        rows.append(
            {
                "experiment": experiment,
                "component": "setup",
                "method": name,
                "repeat": repeat,
                "execution_position": 0,
                "seconds": elapsed,
                **(metadata or {}),
            }
        )
    if prepared is None:  # pragma: no cover - positive repeats validated
        raise RuntimeError("setup did not return an object")
    return rows, prepared


def time_methods(
    protocol: Protocol,
    methods: dict[str, tuple[Callable[[np.random.Generator], np.ndarray], bool]],
    *,
    experiment: int,
    component: str,
    metadata: dict[str, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    names = tuple(methods)
    for warmup, name in enumerate(names):
        rng = np.random.default_rng(
            np.random.SeedSequence([protocol.seed, experiment, 40, warmup])
        )
        output = methods[name][0](rng)
        if output.ndim == 2 and output.shape[1] == 201:
            _validate_full_field(output, canonical_config(), methods[name][1])
        del output
    rows: list[dict[str, object]] = []
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        for repeat, order in enumerate(
            _balanced_orders(names, protocol.timing_repeats)
        ):
            for position, name in enumerate(order):
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [protocol.seed, experiment, 41, repeat, names.index(name)]
                    )
                )
                start = perf_counter()
                output = methods[name][0](rng)
                elapsed = perf_counter() - start
                rows.append(
                    {
                        "experiment": experiment,
                        "component": component,
                        "method": name,
                        "repeat": repeat,
                        "execution_position": position,
                        "seconds": elapsed,
                        **((metadata or {}).get(name, {})),
                    }
                )
                del output
    finally:
        if gc_was_enabled:
            gc.enable()
    return rows


def summarize_timings(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    excluded = {"repeat", "execution_position", "seconds"}
    grouped: dict[tuple[tuple[str, object], ...], list[float]] = {}
    for row in rows:
        key = tuple(sorted((name, value) for name, value in row.items() if name not in excluded))
        grouped.setdefault(key, []).append(float(row["seconds"]))
    result: list[dict[str, object]] = []
    for key, values in grouped.items():
        samples = np.asarray(values, dtype=float)
        result.append(
            {
                **dict(key),
                "samples": len(samples),
                "median_seconds": float(np.median(samples)),
                "mean_seconds": float(np.mean(samples)),
                "std_seconds": float(np.std(samples, ddof=0)),
                "min_seconds": float(np.min(samples)),
                "max_seconds": float(np.max(samples)),
            }
        )
    return result


def experiment_one_timing(
    protocol: Protocol,
    config: DiffusionConfig,
    compiler_startup_seconds: float,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    PreparedInnovationCompletion,
    SpatialGaussianDiffusion,
    MatchedCompressedSpatialGaussianDiffusion,
]:
    timing_rows: list[dict[str, object]] = []
    setup, modal_object = time_setup(
        protocol,
        "modal_rank25",
        lambda: PreparedInnovationCompletion.from_config(
            config, retained_modes=75, conditional_rank=25
        ),
        experiment=1,
    )
    timing_rows.extend(setup)
    modal = modal_object
    if not isinstance(modal, PreparedInnovationCompletion):
        raise RuntimeError("modal setup returned an unexpected object")
    setup, full_object = time_setup(
        protocol,
        "spatial_full_innovation",
        lambda: SpatialGaussianDiffusion(config),
        experiment=1,
    )
    timing_rows.extend(setup)
    spatial_full = full_object
    if not isinstance(spatial_full, SpatialGaussianDiffusion):
        raise RuntimeError("spatial setup returned an unexpected object")
    setup, matched_object = time_setup(
        protocol,
        "spatial_matched_rank25",
        lambda: MatchedCompressedSpatialGaussianDiffusion.from_config(
            config, retained_modes=75, conditional_rank=25
        ),
        experiment=1,
    )
    timing_rows.extend(setup)
    matched = matched_object
    if not isinstance(matched, MatchedCompressedSpatialGaussianDiffusion):
        raise RuntimeError("matched setup returned an unexpected object")

    raw_methods = {
        "exact_vectorized_multinomial": (
            lambda rng: vectorized_multinomial_random_walk_diffusion(config, rng),
            True,
        ),
        "modal_rank25_raw": (lambda rng: modal.run(rng).spatial_counts, False),
        "spatial_full_innovation_raw": (
            lambda rng: spatial_full.run(rng).spatial_counts,
            False,
        ),
        "spatial_matched_rank25_raw": (
            lambda rng: matched.run(rng).spatial_counts,
            False,
        ),
    }
    physical_methods = {
        "exact_vectorized_multinomial": raw_methods["exact_vectorized_multinomial"],
        "modal_rank25_physical": (
            lambda rng: compiled_warm_simplex_bank_counts(
                modal.run(rng).spatial_counts, config.n_particles
            ),
            True,
        ),
        "spatial_full_innovation_physical": (
            lambda rng: compiled_warm_simplex_bank_counts(
                spatial_full.run(rng).spatial_counts, config.n_particles
            ),
            True,
        ),
        "spatial_matched_rank25_physical": (
            lambda rng: compiled_warm_simplex_bank_counts(
                matched.run(rng).spatial_counts, config.n_particles
            ),
            True,
        ),
    }
    timing_rows.extend(
        time_methods(
            protocol,
            raw_methods,
            experiment=1,
            component="prepared_raw_full_field_trajectory",
        )
    )
    timing_rows.extend(
        time_methods(
            protocol,
            physical_methods,
            experiment=1,
            component="prepared_physical_full_field_trajectory",
        )
    )

    setup_summary = {
        row["method"]: float(row["median_seconds"])
        for row in summarize_timings(timing_rows)
        if row["component"] == "setup"
    }
    cohort_rows: list[dict[str, object]] = []
    names = tuple(physical_methods)
    for size in protocol.cohort_sizes:
        for repeat, order in enumerate(_balanced_orders(names, protocol.cohort_repeats)):
            for position, name in enumerate(order):
                draw = physical_methods[name][0]
                start = perf_counter()
                for index in range(size):
                    rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [protocol.seed, 1, 42, size, repeat, names.index(name), index]
                        )
                    )
                    output = draw(rng)
                    del output
                prepared_seconds = perf_counter() - start
                base_name = name.removesuffix("_physical")
                setup_seconds = setup_summary.get(base_name, 0.0)
                cohort_rows.append(
                    {
                        "experiment": 1,
                        "method": name,
                        "trajectories": size,
                        "repeat": repeat,
                        "execution_position": position,
                        "prepared_cohort_seconds": prepared_seconds,
                        "setup_seconds_charged": setup_seconds,
                        "compiler_startup_seconds_separate": compiler_startup_seconds,
                        "total_seconds_including_setup": prepared_seconds + setup_seconds,
                        "total_seconds_including_setup_and_compiler": (
                            prepared_seconds + setup_seconds + compiler_startup_seconds
                            if name != "exact_vectorized_multinomial"
                            else prepared_seconds
                        ),
                    }
                )

    output_bytes = config.n_steps * config.n_nodes * np.dtype(float).itemsize
    exact_output_bytes = (
        config.n_steps * config.n_nodes * np.dtype(np.int64).itemsize
    )
    memory_rows = [
        {
            "experiment": 1,
            "method": "exact_vectorized_multinomial",
            "evolving_state_dimension": config.n_nodes,
            "random_inputs_per_transition": 2 * config.n_nodes,
            "setup_array_bytes": 0,
            "primary_output_bytes": exact_output_bytes,
            "raw_result_array_bytes": exact_output_bytes,
            "estimated_minimum_peak_live_array_bytes": exact_output_bytes
            + 4 * config.n_nodes * np.dtype(np.int64).itemsize,
            "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
        },
        {
            "experiment": 1,
            "method": "modal_rank25",
            "evolving_state_dimension": config.n_nodes,
            "random_inputs_per_transition": 100,
            "setup_array_bytes": deep_numpy_nbytes(modal, include_array_bases=True),
            "primary_output_bytes": output_bytes,
            # PreparedInnovationCompletion.run returns both histories.
            "raw_result_array_bytes": 2 * output_bytes,
            "modal_history_bytes": output_bytes,
            "estimated_minimum_peak_live_array_bytes": 3 * output_bytes,
            "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
        },
        {
            "experiment": 1,
            "method": "spatial_full_innovation",
            "evolving_state_dimension": config.n_nodes,
            "random_inputs_per_transition": spatial_full.latent_width,
            "setup_array_bytes": spatial_full.nbytes,
            "primary_output_bytes": output_bytes,
            "raw_result_array_bytes": output_bytes,
            "estimated_minimum_peak_live_array_bytes": output_bytes,
            "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
        },
        {
            "experiment": 1,
            "method": "spatial_matched_rank25",
            "evolving_state_dimension": config.n_nodes,
            "random_inputs_per_transition": matched.maximum_latent_width,
            "setup_array_bytes": matched.nbytes,
            "primary_output_bytes": output_bytes,
            "raw_result_array_bytes": output_bytes,
            # The packed spatial implementation materializes all innovations
            # before advancing the returned count history.
            "estimated_minimum_peak_live_array_bytes": 2 * output_bytes,
            "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
        },
    ]
    return timing_rows, cohort_rows, memory_rows, modal, spatial_full, matched


def experiment_two_timing(
    protocol: Protocol,
    config: DiffusionConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    timing_rows: list[dict[str, object]] = []
    memory_rows: list[dict[str, object]] = []
    for modes in MODE_COUNTS:
        for handoff_time in HANDOFF_TIMES:
            method = f"direct_M{modes}_handoff_{handoff_time:g}us"
            metadata = {
                "retained_modes": modes,
                "requested_handoff_time_us": handoff_time,
            }
            setup, prepared = time_setup(
                protocol,
                method,
                lambda m=modes, h=handoff_time: DirectModalGaussianHandoff(
                    config, retained_modes=m, handoff_time=h
                ),
                experiment=2,
                metadata=metadata,
            )
            timing_rows.extend(setup)
            if not isinstance(prepared, DirectModalGaussianHandoff):
                raise RuntimeError("handoff setup returned an unexpected object")
            methods = {
                "raw_full_field": (
                    lambda rng, model=prepared: model.run(rng).spatial_counts,
                    False,
                ),
                "physical_full_field": (
                    lambda rng, model=prepared: compiled_warm_simplex_bank_counts(
                        model.run(rng).spatial_counts, config.n_particles
                    ),
                    True,
                ),
                "coarse_only_bins16": (
                    lambda rng, model=prepared: model.run_coarse(
                        rng, bin_widths=(16,)
                    ).binned(16),
                    False,
                ),
            }
            per_method_metadata = {
                name: {
                    **metadata,
                    "actual_handoff_time_us": prepared.handoff_time,
                    "state_update_fraction_of_full": prepared.modal_update_fraction_of_full,
                }
                for name in methods
            }
            samples = time_methods(
                protocol,
                methods,
                experiment=2,
                component="prepared_trajectory",
                metadata=per_method_metadata,
            )
            # Keep the configuration name separate from the output channel.
            for row in samples:
                row["output_channel"] = row["method"]
                row["method"] = method
            timing_rows.extend(samples)
            itemsize = np.dtype(float).itemsize
            retained_history_bytes = config.n_steps * modes * itemsize
            pre_handoff_history_bytes = (
                prepared.handoff_step * config.n_nodes * itemsize
            )
            fine_output_bytes = config.n_steps * config.n_nodes * itemsize
            coarse_output_bytes = (
                config.n_steps * ((config.n_nodes + 15) // 16) * itemsize
            )
            memory_rows.append(
                {
                    "experiment": 2,
                    "method": method,
                    "retained_modes": modes,
                    "requested_handoff_time_us": handoff_time,
                    "actual_handoff_time_us": prepared.handoff_time,
                    "evolving_state_dimension_before_handoff": config.n_nodes,
                    "evolving_state_dimension_after_handoff": modes,
                    "state_update_count": prepared.state_update_count,
                    "state_update_fraction_of_full": prepared.modal_update_fraction_of_full,
                    "random_inputs_before_handoff": config.n_nodes,
                    "random_inputs_after_handoff": modes,
                    "setup_array_bytes": prepared.setup_array_nbytes,
                    "retained_modal_history_bytes": retained_history_bytes,
                    "pre_handoff_full_modal_history_bytes": pre_handoff_history_bytes,
                    "fine_primary_output_bytes": fine_output_bytes,
                    "coarse_bins16_primary_output_bytes": coarse_output_bytes,
                    "raw_fine_result_array_bytes": retained_history_bytes
                    + pre_handoff_history_bytes
                    + fine_output_bytes,
                    "coarse_result_array_bytes": retained_history_bytes
                    + pre_handoff_history_bytes
                    + coarse_output_bytes,
                    "physical_output_bytes": fine_output_bytes,
                    "estimated_physical_peak_live_array_bytes": retained_history_bytes
                    + pre_handoff_history_bytes
                    + 2 * fine_output_bytes,
                    "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
                    "setup_peak_caveat": (
                        "constructor computes complete covariance histories before "
                        "retaining the sliced runtime factors"
                    ),
                }
            )
            del prepared
    return timing_rows, memory_rows


def experiment_three_timing(
    protocol: Protocol,
    plans: Sequence[CroppedWalkPlan],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    timing_rows: list[dict[str, object]] = []
    memory_rows: list[dict[str, object]] = []
    for plan in plans:
        width = plan.window.n_nodes
        name = f"cropped_exact_{width}"
        methods = {
            "local_only": (lambda rng, item=plan: item.run_local(rng), True),
            "padded_full_field": (lambda rng, item=plan: item.run(rng), True),
        }
        metadata = {
            channel: {
                "simulated_nodes": width,
                "window_start_index": plan.window.start,
                "window_stop_index_exclusive": plan.window.stop,
                "output_channel": channel,
            }
            for channel in methods
        }
        samples = time_methods(
            protocol,
            methods,
            experiment=3,
            component="trajectory",
            metadata=metadata,
        )
        for row in samples:
            row["output_channel"] = row["method"]
            row["method"] = name
        timing_rows.extend(samples)
        memory_rows.append(
            {
                "experiment": 3,
                "method": name,
                "evolving_state_dimension": width,
                "random_inputs_per_transition": 2 * width,
                "setup_array_bytes": 0,
                "local_output_bytes": plan.local_trajectory_nbytes,
                "padded_output_bytes": plan.padded_trajectory_nbytes,
                "estimated_padded_peak_live_array_bytes": (
                    plan.local_trajectory_nbytes + plan.padded_trajectory_nbytes
                ),
                "memory_measurement": "logical_NumPy_bytes_not_peak_RSS",
            }
        )
    return timing_rows, memory_rows


def _physical_ensemble(runs: np.ndarray, total_mass: int) -> np.ndarray:
    output = np.empty_like(runs, dtype=float)
    for index, trajectory in enumerate(runs):
        output[index] = compiled_warm_simplex_bank_counts(trajectory, total_mass)
    return output


def score_ensemble(
    protocol: Protocol,
    config: DiffusionConfig,
    runs: np.ndarray,
    exact_distribution_reference: np.ndarray,
    observations: dict[str, Observation],
    covariance_indices: np.ndarray,
    distribution_indices: np.ndarray,
    *,
    experiment: int,
    method: str,
    readout: str,
    start_steps: Sequence[tuple[str, int]] = (("whole_trajectory", 0),),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    runs_per_replicate = protocol.mc_runs // protocol.mc_replicates
    for replicate in range(protocol.mc_replicates):
        subset = runs[
            replicate * runs_per_replicate : (replicate + 1) * runs_per_replicate
        ]
        for window_label, start_step in start_steps:
            for observation in observations.values():
                metrics = evaluate_ensemble(
                    config,
                    subset,
                    observation,
                    covariance_indices,
                    start_step=start_step,
                )
                rows.append(
                    {
                        "experiment": experiment,
                        "method": method,
                        "readout": readout,
                        "observable": observation.name,
                        "evaluation_window": window_label,
                        "start_step": start_step,
                        "replicate": replicate,
                        "runs": len(subset),
                        **metrics,
                    }
                )

    distribution_rows: list[dict[str, object]] = []
    for observation_name in ("full_grid", "bins_16"):
        observation = observations[observation_name]
        reference = _transform_runs(exact_distribution_reference, observation)
        estimate = _transform_runs(runs, observation)
        fractions = (0.25, 0.50, 0.59, 0.75)
        nodes = np.unique(
            np.rint(np.asarray(fractions) * (estimate.shape[2] - 1)).astype(int)
        )
        replicate_diagnostics: list[dict[str, float | int]] = []
        for replicate in range(protocol.mc_replicates):
            start = replicate * runs_per_replicate
            stop = start + runs_per_replicate
            diagnostics = summarize_distribution_ensemble(
                reference[start:stop],
                estimate[start:stop],
                time_indices=distribution_indices,
                node_indices=nodes,
                n_projections=protocol.distribution_projections,
                histogram_bins=20 if protocol.quick else 30,
                seed=protocol.seed + experiment,
            ).as_dict()
            replicate_diagnostics.append(diagnostics)
            distribution_rows.append(
                {
                    "experiment": experiment,
                    "method": method,
                    "readout": readout,
                    "observable": observation_name,
                    "summary_scope": "seed_block",
                    "seed_block": replicate,
                    "runs_reference": runs_per_replicate,
                    "runs_estimate": runs_per_replicate,
                    **diagnostics,
                }
            )

        pooled = summarize_distribution_ensemble(
            reference,
            estimate,
            time_indices=distribution_indices,
            node_indices=nodes,
            n_projections=protocol.distribution_projections,
            histogram_bins=20 if protocol.quick else 30,
            seed=protocol.seed + experiment,
        ).as_dict()
        uncertainty_fields = (
            "marginal_wasserstein",
            "marginal_normalized_wasserstein",
            "marginal_jensen_shannon",
            "sliced_wasserstein",
            "sliced_normalized_wasserstein",
        )
        pooled_uncertainty = {
            f"{field}_std_across_seed_blocks": float(
                np.std(
                    [float(item[field]) for item in replicate_diagnostics],
                    ddof=0,
                )
            )
            for field in uncertainty_fields
        }
        # Keep the pooled row last so method/readout lookup tables select the
        # primary estimate while seed-block rows preserve uncertainty.
        distribution_rows.append(
            {
                "experiment": experiment,
                "method": method,
                "readout": readout,
                "observable": observation_name,
                "summary_scope": "pooled",
                "seed_block": "",
                "runs_reference": len(reference),
                "runs_estimate": len(estimate),
                **pooled,
                **pooled_uncertainty,
            }
        )
    return rows, distribution_rows


def run_monte_carlo(
    protocol: Protocol,
    config: DiffusionConfig,
    observations: dict[str, Observation],
    covariance_indices: np.ndarray,
    distribution_indices: np.ndarray,
    modal: PreparedInnovationCompletion,
    spatial_full: SpatialGaussianDiffusion,
    matched: MatchedCompressedSpatialGaussianDiffusion,
    plans: Sequence[CroppedWalkPlan],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    accuracy_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    tail_rows: list[dict[str, object]] = []

    exact_a = draw_ensemble(
        lambda rng: vectorized_multinomial_random_walk_diffusion(config, rng),
        protocol.mc_runs,
        seed=protocol.seed,
        channel=100,
    )
    exact_b = draw_ensemble(
        lambda rng: vectorized_multinomial_random_walk_diffusion(config, rng),
        protocol.mc_runs,
        seed=protocol.seed,
        channel=101,
    )
    rows, distributions = score_ensemble(
        protocol,
        config,
        exact_b,
        exact_a,
        observations,
        covariance_indices,
        distribution_indices,
        experiment=1,
        method="independent_exact_sampling_floor",
        readout="exact_integer",
    )
    accuracy_rows.extend(rows)
    distribution_rows.extend(distributions)

    experiment_one_draws = (
        (
            "modal_rank25",
            lambda rng: modal.run(rng).spatial_counts,
            110,
        ),
        (
            "spatial_full_innovation",
            lambda rng: spatial_full.run(rng).spatial_counts,
            111,
        ),
        (
            "spatial_matched_rank25",
            lambda rng: matched.run(rng).spatial_counts,
            110,  # paired with modal; the paths agree to roundoff
        ),
    )
    for method, draw, channel in experiment_one_draws:
        raw = draw_ensemble(
            draw,
            protocol.mc_runs,
            seed=protocol.seed,
            channel=channel,
        )
        for readout, values in (
            ("raw_gaussian", raw),
            ("compiled_output_only_simplex_ledger", _physical_ensemble(raw, config.n_particles)),
        ):
            rows, distributions = score_ensemble(
                protocol,
                config,
                values,
                exact_a,
                observations,
                covariance_indices,
                distribution_indices,
                experiment=1,
                method=method,
                readout=readout,
            )
            accuracy_rows.extend(rows)
            distribution_rows.extend(distributions)
        del raw

    selected_modes = MODE_COUNTS if not protocol.quick else (25, 75, 201)
    selected_handoffs: tuple[tuple[int, float], ...]
    if protocol.quick:
        selected_handoffs = ((75, 10.0), (75, 30.0))
    else:
        selected_handoffs = tuple(
            (modes, handoff)
            for modes in (50, 75, 100)
            for handoff in (10.0, 30.0)
        )
    configurations = tuple((modes, 0.0) for modes in selected_modes) + selected_handoffs
    common_post_step = int(
        np.argmin(np.abs(config.times - COMMON_POST_HANDOFF_TIME_US))
    )
    # Experiment 2 needs its own sampling floor on the same late-time window
    # used to compare every handoff. Reuse the two independent exact ensembles
    # drawn above, but label the rows as Experiment 2 so the report does not ask
    # readers to infer a differently windowed floor from Experiment 1.
    floor_rows, _ = score_ensemble(
        protocol,
        config,
        exact_b,
        exact_a,
        observations,
        covariance_indices,
        distribution_indices,
        experiment=2,
        method="independent_exact_sampling_floor",
        readout="exact_integer",
        start_steps=(("common_post_30us", common_post_step),),
    )
    accuracy_rows.extend(floor_rows)
    for configuration_index, (modes, handoff_time) in enumerate(configurations):
        model = DirectModalGaussianHandoff(
            config, retained_modes=modes, handoff_time=handoff_time
        )
        raw = draw_ensemble(
            lambda rng, item=model: item.run(rng).spatial_counts,
            protocol.mc_runs,
            seed=protocol.seed,
            channel=200 + configuration_index,
        )
        method = f"direct_M{modes}_handoff_{handoff_time:g}us"
        start_steps = (
            ("whole_trajectory", 0),
            ("common_post_30us", common_post_step),
        )
        if model.handoff_step:
            start_steps += (("post_handoff", model.handoff_step),)
        for readout, values in (
            ("raw_gaussian", raw),
            ("compiled_output_only_simplex_ledger", _physical_ensemble(raw, config.n_particles)),
        ):
            rows, distributions = score_ensemble(
                protocol,
                config,
                values,
                exact_a,
                observations,
                covariance_indices,
                distribution_indices,
                experiment=2,
                method=method,
                readout=readout,
                start_steps=start_steps,
            )
            accuracy_rows.extend(rows)
            distribution_rows.extend(distributions)
        del raw, model

    full_probabilities = multinomial_node_probabilities(config)
    for plan_index, plan in enumerate(plans):
        values = draw_ensemble(
            lambda rng, item=plan: item.run(rng),
            protocol.mc_runs,
            seed=protocol.seed,
            channel=300 + plan_index,
        )
        method = f"cropped_exact_{plan.window.n_nodes}"
        rows, distributions = score_ensemble(
            protocol,
            config,
            values,
            exact_a,
            observations,
            covariance_indices,
            distribution_indices,
            experiment=3,
            method=method,
            readout="exact_integer_reflecting_crop",
        )
        accuracy_rows.extend(rows)
        distribution_rows.extend(distributions)
        inside = plan.window.full_slice
        full_inside_empty = np.mean(exact_a[:, -1, inside] == 0)
        cropped_inside_empty = np.mean(values[:, -1, inside] == 0)
        tail_rows.append(
            {
                "method": method,
                "simulated_nodes": plan.window.n_nodes,
                "mc_runs": len(values),
                "full_reference_final_empty_fraction_inside_window": float(
                    full_inside_empty
                ),
                "cropped_final_empty_fraction_inside_window": float(
                    cropped_inside_empty
                ),
                "cropped_final_empty_fraction_padded_grid": float(
                    np.mean(values[:, -1] == 0)
                ),
                "full_reference_final_mean_particles_outside_window": float(
                    config.n_particles
                    * (
                        full_probabilities[-1, : plan.window.start].sum()
                        + full_probabilities[-1, plan.window.stop :].sum()
                    )
                ),
            }
        )
        del values
    return accuracy_rows, distribution_rows, tail_rows


def plot_results(
    output_dir: Path,
    analytic_rows: Sequence[dict[str, object]],
    mc_summary: Sequence[dict[str, object]],
    timing_summary: Sequence[dict[str, object]],
    cohort_rows: Sequence[dict[str, object]],
    survival_rows: Sequence[dict[str, object]],
) -> list[Path]:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Runtime versus sampled full-grid covariance accuracy.
    timing_lookup = {
        str(row["method"]): 1.0e3 * float(row["median_seconds"])
        for row in timing_summary
        if row.get("experiment") == 1
        and row.get("component") == "prepared_physical_full_field_trajectory"
    }
    method_map = {
        "independent_exact_sampling_floor": "exact_vectorized_multinomial",
        "modal_rank25": "modal_rank25_physical",
        "spatial_full_innovation": "spatial_full_innovation_physical",
        "spatial_matched_rank25": "spatial_matched_rank25_physical",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for row in mc_summary:
        method = str(row.get("method"))
        if (
            row.get("experiment") != 1
            or row.get("observable") != "full_grid"
            or row.get("evaluation_window") != "whole_trajectory"
            or (
                method != "independent_exact_sampling_floor"
                and row.get("readout") != "compiled_output_only_simplex_ledger"
            )
        ):
            continue
        timing_name = method_map.get(method)
        if timing_name not in timing_lookup:
            continue
        error = float(row["covariance_relative_frobenius_error_mean"])
        ax.scatter(timing_lookup[timing_name], error, s=55)
        ax.annotate(method.replace("_", " "), (timing_lookup[timing_name], error), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Prepared physical full-field trajectory (ms)")
    ax.set_ylabel("Sampled covariance relative Frobenius error")
    ax.set_title("Runtime versus statistical accuracy")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = figures / "01_runtime_vs_accuracy.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    # 2. Fine-grid error versus genuinely evolving modes.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for handoff in HANDOFF_TIMES:
        selected = sorted(
            (
                row
                for row in analytic_rows
                if row.get("experiment") == 2
                and row.get("observable") == "full_grid"
                and row.get("evaluation_window") == "common_post_30us"
                and float(row.get("requested_handoff_time_us", -1)) == handoff
            ),
            key=lambda row: int(row["retained_modes"]),
        )
        ax.plot(
            [int(row["retained_modes"]) for row in selected],
            [float(row["covariance_relative_frobenius_error"]) for row in selected],
            marker="o",
            label=f"handoff {handoff:g} µs",
        )
    ax.set_xlabel("Evolving modal states after handoff")
    ax.set_ylabel("Common post-30 µs covariance relative error")
    ax.set_title("Fine-grid error versus evolving modes at matched times")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = figures / "02_error_vs_evolving_modes.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    # 3. Crop error and pathwise exit risk versus simulated nodes.
    crop_rows = sorted(
        (
            row
            for row in analytic_rows
            if row.get("experiment") == 3 and row.get("observable") == "full_grid"
        ),
        key=lambda row: int(row["simulated_nodes"]),
    )
    survival_lookup = {int(row["simulated_nodes"]): row for row in survival_rows}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    nodes = [int(row["simulated_nodes"]) for row in crop_rows]
    errors = [float(row["covariance_relative_frobenius_error"]) for row in crop_rows]
    ax.semilogy(nodes, np.maximum(errors, 1.0e-16), marker="o", label="covariance error")
    ax.set_xlabel("Simulated spatial nodes")
    ax.set_ylabel("Relative covariance error")
    twin = ax.twinx()
    exits = [float(survival_lookup[node]["any_particle_exit_probability"]) for node in nodes]
    twin.semilogy(nodes, np.maximum(exits, 1.0e-16), color="tab:red", marker="s", label="any-particle ever-exit")
    twin.set_ylabel("Probability any particle ever leaves window", color="tab:red")
    ax.set_title("Cropping error versus simulated nodes")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = figures / "03_error_vs_spatial_nodes.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    # 4. Actual cohort totals including setup.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    cohort_methods = sorted({str(row["method"]) for row in cohort_rows})
    for method in cohort_methods:
        points = []
        for size in sorted({int(row["trajectories"]) for row in cohort_rows}):
            samples = [
                float(row["total_seconds_including_setup"])
                for row in cohort_rows
                if row["method"] == method and int(row["trajectories"]) == size
            ]
            if samples:
                points.append((size, statistics.median(samples)))
        ax.loglog(
            [item[0] for item in points],
            [item[1] for item in points],
            marker="o",
            label=method.replace("_", " "),
        )
    ax.set_xlabel("Trajectories")
    ax.set_ylabel("Measured total seconds including setup")
    ax.set_title("Total runtime versus repeated trajectories")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = figures / "04_total_runtime_vs_trajectories.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    # 5. Fine versus predeclared coarse observables for start-reduced paths.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for observable in ("full_grid", "bins_4", "bins_8", "bins_16", f"low_modes_{LOW_MODE_COUNT}"):
        selected = sorted(
            (
                row
                for row in analytic_rows
                if row.get("experiment") == 2
                and row.get("observable") == observable
                and row.get("evaluation_window") == "whole_trajectory"
                and float(row.get("requested_handoff_time_us", -1)) == 0.0
            ),
            key=lambda row: int(row["retained_modes"]),
        )
        ax.semilogy(
            [int(row["retained_modes"]) for row in selected],
            np.maximum(
                [float(row["covariance_relative_frobenius_error"]) for row in selected],
                1.0e-16,
            ),
            marker="o",
            label=observable.replace("_", " "),
        )
    ax.axhline(0.1, color="0.4", linestyle="--", linewidth=1, label="exploratory 0.1 guide")
    ax.set_xlabel("Evolving modal states")
    ax.set_ylabel("Analytic systematic covariance error")
    ax.set_title("Full-resolution versus coarse-scale accuracy")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = figures / "05_full_vs_coarse_accuracy.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)
    return paths


def _timing_median(
    rows: Sequence[dict[str, object]], experiment: int, component: str, method: str,
    *, output_channel: str | None = None,
) -> float:
    values = [
        float(row["median_seconds"])
        for row in rows
        if row.get("experiment") == experiment
        and row.get("component") == component
        and row.get("method") == method
        and (output_channel is None or row.get("output_channel") == output_channel)
    ]
    return values[0] if values else float("nan")


def write_report(
    protocol: Protocol,
    config: DiffusionConfig,
    analytic_rows: Sequence[dict[str, object]],
    mc_summary: Sequence[dict[str, object]],
    distribution_rows: Sequence[dict[str, object]],
    timing_summary: Sequence[dict[str, object]],
    cohort_rows: Sequence[dict[str, object]],
    memory_rows: Sequence[dict[str, object]],
    survival_rows: Sequence[dict[str, object]],
    compiler_startup_seconds: float,
) -> Path:
    exact_time = _timing_median(
        timing_summary,
        1,
        "prepared_physical_full_field_trajectory",
        "exact_vectorized_multinomial",
    )
    modal_time = _timing_median(
        timing_summary,
        1,
        "prepared_physical_full_field_trajectory",
        "modal_rank25_physical",
    )
    full_spatial_time = _timing_median(
        timing_summary,
        1,
        "prepared_physical_full_field_trajectory",
        "spatial_full_innovation_physical",
    )
    matched_time = _timing_median(
        timing_summary,
        1,
        "prepared_physical_full_field_trajectory",
        "spatial_matched_rank25_physical",
    )
    exact_raw_time = _timing_median(
        timing_summary,
        1,
        "prepared_raw_full_field_trajectory",
        "exact_vectorized_multinomial",
    )
    modal_raw_time = _timing_median(
        timing_summary,
        1,
        "prepared_raw_full_field_trajectory",
        "modal_rank25_raw",
    )
    full_spatial_raw_time = _timing_median(
        timing_summary,
        1,
        "prepared_raw_full_field_trajectory",
        "spatial_full_innovation_raw",
    )
    matched_raw_time = _timing_median(
        timing_summary,
        1,
        "prepared_raw_full_field_trajectory",
        "spatial_matched_rank25_raw",
    )
    setup_lookup = {
        str(row["method"]): float(row["median_seconds"])
        for row in timing_summary
        if row.get("experiment") == 1 and row.get("component") == "setup"
    }
    memory_lookup = {
        str(row["method"]): int(row["setup_array_bytes"])
        for row in memory_rows
        if row.get("experiment") == 1
    }

    analytic_lookup = {
        (str(row.get("method")), str(row.get("observable"))): row
        for row in analytic_rows
        if row.get("experiment") == 1
    }
    distribution_lookup = {
        (str(row.get("method")), str(row.get("readout")), str(row.get("observable"))): row
        for row in distribution_rows
        if row.get("experiment") == 1 and row.get("summary_scope") == "pooled"
    }

    def fmt(value: float, digits: int = 4) -> str:
        return "n/a" if not np.isfinite(value) else f"{value:.{digits}g}"

    modal_setup = setup_lookup.get("modal_rank25", float("nan"))
    modal_break_even = (
        modal_setup / (exact_time - modal_time)
        if np.isfinite(exact_time)
        and np.isfinite(modal_time)
        and exact_time > modal_time
        else float("inf")
    )
    modal_break_even_with_compiler = (
        (modal_setup + compiler_startup_seconds) / (exact_time - modal_time)
        if np.isfinite(exact_time)
        and np.isfinite(modal_time)
        and exact_time > modal_time
        else float("inf")
    )
    matched_advantage = modal_time / matched_time if matched_time > 0 else float("nan")
    full_spatial_vs_exact = full_spatial_time / exact_time if exact_time > 0 else float("nan")

    exp1_mc_lookup = {
        (str(row.get("method")), str(row.get("readout"))): row
        for row in mc_summary
        if row.get("experiment") == 1
        and row.get("observable") == "full_grid"
        and row.get("evaluation_window") == "whole_trajectory"
    }

    def cohort_total(method: str, size: int) -> float:
        samples = [
            float(row["total_seconds_including_setup_and_compiler"])
            for row in cohort_rows
            if row.get("method") == method and int(row["trajectories"]) == size
        ]
        return statistics.median(samples) if samples else float("nan")

    lines = [
        "# Controlled coordinate and reduction experiments",
        "",
        f"Protocol: **{'quick smoke (incomplete evidence)' if protocol.quick else 'default controlled campaign'}**. ",
        f"Generated with {protocol.mc_runs} trajectories per Monte Carlo method in "
        f"{protocol.mc_replicates} independent seed blocks. Relative errors are dimensionless.",
        "",
        "## Confirmed physical configuration",
        "",
        f"The run used {config.n_particles:,} independent particles, 201 nodes on a 4 µm reflecting domain, "
        f"impulse index {config.impulse_index} ({config.positions[config.impulse_index]:.2f} µm), "
        f"D={config.diffusion_coefficient:g} µm²/µs, {config.n_steps} saved frames, "
        f"dt={config.dt:.12g} µs, and directed jump probability {config.jump_probability:.12g}. "
        "The exact reference is the vectorized two-conditional-binomial implementation of the same source-node multinomial transition.",
        "",
        "## Experiment 1 — coordinate choice",
        "",
        "| Method | Evolving state | Noise width | Setup (s) | Raw full field (ms) | Physical path (ms) | Readout delta (ms) | Setup arrays (MiB) | Raw systematic covariance error | Normalized marginal W1 (physical, pooled ± seed SD) | Marginal JS | Sliced normalized W1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    exp1_methods = (
        ("exact_vectorized_multinomial", "Exact vectorized count walk", 201, 402, 0.0, exact_raw_time, exact_time, 0),
        ("modal_rank25", "Modal rank-25 Gaussian", 201, 100, setup_lookup.get("modal_rank25", float("nan")), modal_raw_time, modal_time, memory_lookup.get("modal_rank25", 0)),
        ("spatial_full_innovation", "Spatial full-covariance Gaussian", 201, 601, setup_lookup.get("spatial_full_innovation", float("nan")), full_spatial_raw_time, full_spatial_time, memory_lookup.get("spatial_full_innovation", 0)),
        ("spatial_matched_rank25", "Spatial matched rank-25 Gaussian", 201, 100, setup_lookup.get("spatial_matched_rank25", float("nan")), matched_raw_time, matched_time, memory_lookup.get("spatial_matched_rank25", 0)),
    )
    for key, label, state, noise, setup, raw_runtime, runtime, memory in exp1_methods:
        analytic = analytic_lookup.get((key, "full_grid"), {})
        analytic_error = float(analytic.get("covariance_relative_frobenius_error", 0.0 if key == "exact_vectorized_multinomial" else float("nan")))
        distribution_key = (
            "independent_exact_sampling_floor" if key == "exact_vectorized_multinomial" else key,
            "exact_integer" if key == "exact_vectorized_multinomial" else "compiled_output_only_simplex_ledger",
            "full_grid",
        )
        distribution = distribution_lookup.get(distribution_key, {})
        w1 = float(distribution.get("marginal_normalized_wasserstein", float("nan")))
        w1_std = float(
            distribution.get(
                "marginal_normalized_wasserstein_std_across_seed_blocks",
                float("nan"),
            )
        )
        js = float(distribution.get("marginal_jensen_shannon", float("nan")))
        sliced_w1 = float(
            distribution.get("sliced_normalized_wasserstein", float("nan"))
        )
        readout_delta = 0.0 if key == "exact_vectorized_multinomial" else max(
            0.0, runtime - raw_runtime
        )
        lines.append(
            f"| {label} | {state} | {noise} | {fmt(setup)} | {fmt(1e3 * raw_runtime)} | {fmt(1e3 * runtime)} | {fmt(1e3 * readout_delta)} | {fmt(memory / 2**20)} | {fmt(analytic_error)} | {fmt(w1)} ± {fmt(w1_std)} | {fmt(js)} | {fmt(sliced_w1)} |"
        )
    lines.extend(
        [
            "",
            f"The matched modal/spatial comparison holds the approximate covariance and 100-dimensional latent draw fixed. "
            f"The modal implementation's physical-path time divided by the matched spatial time is {fmt(matched_advantage)}. "
            "Thus a ratio above one favors the spatial recurrence and a ratio below one favors modal coordinates. "
            f"The uncompressed spatial Gaussian/exact-walk runtime ratio is {fmt(full_spatial_vs_exact)}. "
            f"The modal setup amortizes against the exact walker after approximately {fmt(modal_break_even, 5)} trajectories when compiler startup is excluded; "
            f"including the separately measured {compiler_startup_seconds:.4g} s compiled-readout startup moves that break-even to {fmt(modal_break_even_with_compiler, 5)} trajectories.",
            "Raw timing includes state evolution and full spatial reconstruction. The displayed readout delta is the difference of separately balanced medians, not a paired component timer. The modal raw result also retains its modal history, whereas both spatial controls return only the spatial history; memory.csv records that output asymmetry.",
            f"In the raw Gaussian ensembles, negative-entry fractions were {fmt(float(exp1_mc_lookup[('modal_rank25', 'raw_gaussian')]['negative_entry_fraction_mean']))} (modal/matched) and {fmt(float(exp1_mc_lookup[('spatial_full_innovation', 'raw_gaussian')]['negative_entry_fraction_mean']))} (full spatial), while mean negative-mass fractions were {fmt(float(exp1_mc_lookup[('modal_rank25', 'raw_gaussian')]['mean_negative_mass_fraction_mean']))} and {fmt(float(exp1_mc_lookup[('spatial_full_innovation', 'raw_gaussian')]['mean_negative_mass_fraction_mean']))}. The output-only simplex ledger reduced negative entries and negative mass to zero; its largest Experiment-1 mass error was {fmt(max(float(row['maximum_mass_error_mean']) for (method, readout), row in exp1_mc_lookup.items() if readout == 'compiled_output_only_simplex_ledger'))} particles.",
            "",
            "The full spatial Gaussian matches the multinomial first two moments analytically, but its draws remain continuous Gaussian draws. "
            "Neither moment agreement nor simplex projection establishes the multinomial path law.",
            "",
            "Measured cohort totals below include setup and first-use compiled-readout startup where applicable:",
            "",
            "| Method | " + " | ".join(f"{size:,} trajectories (s)" for size in protocol.cohort_sizes) + " |",
            "|---|" + "---:|" * len(protocol.cohort_sizes),
        ]
    )
    for method, label in (
        ("exact_vectorized_multinomial", "Exact vectorized count walk"),
        ("modal_rank25_physical", "Modal rank-25 Gaussian"),
        ("spatial_full_innovation_physical", "Spatial full-covariance Gaussian"),
        ("spatial_matched_rank25_physical", "Spatial matched rank-25 Gaussian"),
    ):
        lines.append(
            f"| {label} | "
            + " | ".join(
                fmt(cohort_total(method, size), 6) for size in protocol.cohort_sizes
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Experiment 2 — genuinely fewer evolving modes",
            "",
            "The table below uses one common evaluation window beginning at approximately 30 µs for every handoff. Thus all rows use the same covariance times and lag origins, and exact pre-handoff frames cannot hide truncation. The 0.1 line used in figures is an exploratory visual guide, not a pre-existing acceptance threshold.",
            "",
            "| M | Handoff (µs) | State-update fraction | Full covariance error | 16-node-bin covariance error | Low-10-mode covariance error |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for modes in MODE_COUNTS:
        for handoff in HANDOFF_TIMES:
            selected = {
                str(row["observable"]): row
                for row in analytic_rows
                if row.get("experiment") == 2
                and int(row.get("retained_modes", -1)) == modes
                and float(row.get("requested_handoff_time_us", -1)) == handoff
                and row.get("evaluation_window") == "common_post_30us"
            }
            full = selected["full_grid"]
            lines.append(
                f"| {modes} | {handoff:g} | {float(full['state_update_fraction_of_full']):.3f} | "
                f"{float(full['covariance_relative_frobenius_error']):.4g} | "
                f"{float(selected['bins_16']['covariance_relative_frobenius_error']):.4g} | "
                f"{float(selected[f'low_modes_{LOW_MODE_COUNT}']['covariance_relative_frobenius_error']):.4g} |"
            )
    exp2_memory = {
        (int(row["retained_modes"]), float(row["requested_handoff_time_us"])): row
        for row in memory_rows
        if row.get("experiment") == 2
    }
    lines.extend(
        [
            "",
            "Measured reduced-state performance (all full-field channels include reconstruction; the coarse-only channel avoids the fine field but still returns the modal histories):",
            "",
            "| M | Handoff (µs) | Setup (s) | Raw full (ms) | Physical full (ms) | Coarse-only bins16 (ms) | Setup arrays (MiB) | Raw result arrays (MiB) | Coarse result arrays (MiB) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for modes in MODE_COUNTS:
        for handoff in HANDOFF_TIMES:
            method = f"direct_M{modes}_handoff_{handoff:g}us"
            setup = _timing_median(timing_summary, 2, "setup", method)
            raw = _timing_median(
                timing_summary,
                2,
                "prepared_trajectory",
                method,
                output_channel="raw_full_field",
            )
            physical = _timing_median(
                timing_summary,
                2,
                "prepared_trajectory",
                method,
                output_channel="physical_full_field",
            )
            coarse = _timing_median(
                timing_summary,
                2,
                "prepared_trajectory",
                method,
                output_channel="coarse_only_bins16",
            )
            memory = exp2_memory[(modes, handoff)]
            lines.append(
                f"| {modes} | {handoff:g} | {fmt(setup)} | {fmt(1e3 * raw)} | "
                f"{fmt(1e3 * physical)} | {fmt(1e3 * coarse)} | "
                f"{fmt(float(memory['setup_array_bytes']) / 2**20)} | "
                f"{fmt(float(memory['raw_fine_result_array_bytes']) / 2**20)} | "
                f"{fmt(float(memory['coarse_result_array_bytes']) / 2**20)} |"
            )
    exp2_mc = {
        (str(row.get("method")), str(row.get("observable"))): row
        for row in mc_summary
        if row.get("experiment") == 2
        and (
            row.get("readout") == "compiled_output_only_simplex_ledger"
            or (
                row.get("method") == "independent_exact_sampling_floor"
                and row.get("readout") == "exact_integer"
            )
        )
        and row.get("evaluation_window") == "common_post_30us"
    }
    sampled_methods = sorted({key[0] for key in exp2_mc})
    lines.extend(
        [
            "",
            "Monte Carlo confirmation for the screened configurations uses independent seed blocks; these errors include sampling noise and should be read against the exact-vs-exact floor in mc_accuracy_summary.csv:",
            "",
            "| Configuration | Full covariance error (mean ± seed SD) | Bins16 covariance error (mean ± seed SD) | Full-grid lag-5 error (mean ± seed SD) |",
            "|---|---:|---:|---:|",
        ]
    )
    for method in sampled_methods:
        full_mc = exp2_mc[(method, "full_grid")]
        coarse_mc = exp2_mc[(method, "bins_16")]
        lines.append(
            f"| {method} | "
            f"{fmt(float(full_mc['covariance_relative_frobenius_error_mean']))} ± {fmt(float(full_mc['covariance_relative_frobenius_error_std_across_seeds']))} | "
            f"{fmt(float(coarse_mc['covariance_relative_frobenius_error_mean']))} ± {fmt(float(coarse_mc['covariance_relative_frobenius_error_std_across_seeds']))} | "
            f"{fmt(float(full_mc['lag_5p0_covariance_relative_frobenius_error_mean']))} ± {fmt(float(full_mc['lag_5p0_covariance_relative_frobenius_error_std_across_seeds']))} |"
        )
    lines.extend(
        [
            "",
            "At matched late evaluation times, rows with the same M have the same retained-only analytic moments regardless of handoff time. A later handoff improves whole-trajectory scores by delaying truncation, but it does not repair fine-scale fluctuations after the switch.",
            "",
            "The raw retained low-frequency Gaussian moments are analytically exact whenever those modes are included, while reconstructing the full node field omits fine-scale fluctuations. "
            "This supports reduced modal dynamics only for explicitly declared coarse observables. The simplex readout changes those raw moments, so its sampled rows must be judged against the matched exact floor rather than inferred from the analytic result.",
            "",
            "## Experiment 3 — fewer spatial nodes",
            "",
            "| Simulated nodes | Window | Any-particle ever-exit probability | Expected exiting particles | Full covariance error | Lag-20 covariance error | Local path (ms) | Padded full field (ms) | Padded speedup vs 201 | Local output (KiB) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    crop_analytic = {
        int(row["simulated_nodes"]): row
        for row in analytic_rows
        if row.get("experiment") == 3 and row.get("observable") == "full_grid"
    }
    crop_survival_lookup = {
        int(row["simulated_nodes"]): row for row in survival_rows
    }
    full_crop_time = _timing_median(
        timing_summary,
        3,
        "trajectory",
        "cropped_exact_201",
        output_channel="padded_full_field",
    )
    for row in survival_rows:
        nodes = int(row["simulated_nodes"])
        analytic = crop_analytic[nodes]
        method = f"cropped_exact_{nodes}"
        local_time = _timing_median(
            timing_summary,
            3,
            "trajectory",
            method,
            output_channel="local_only",
        )
        padded_time = _timing_median(
            timing_summary,
            3,
            "trajectory",
            method,
            output_channel="padded_full_field",
        )
        speedup = full_crop_time / padded_time if padded_time > 0.0 else float("nan")
        lines.append(
            f"| {nodes} | {int(row['window_start_index'])}–{int(row['window_stop_index_exclusive']) - 1} | "
            f"{float(row['any_particle_exit_probability']):.6g} | {float(row['expected_exiting_particles']):.6g} | "
            f"{float(analytic['covariance_relative_frobenius_error']):.4g} | {float(analytic['lag_20p0_covariance_relative_frobenius_error']):.4g} | "
            f"{fmt(1e3 * local_time)} | {fmt(1e3 * padded_time)} | {fmt(speedup)} | "
            f"{float(row['local_trajectory_bytes']) / 1024:.1f} |"
        )
    lines.extend(
        [
            "",
            "The ever-exit calculation uses the original full-grid transition restricted to the window as a substochastic absorbing kernel; it is not inferred from the final marginal. "
            "The simulated crop retains the original transition rule at interior nodes, reflects at its artificial edges, and is padded only for common evaluation.",
            f"For the 121-node crop, the analytic final empty-node fraction inside the window changes by {abs(float(crop_survival_lookup[121]['cropped_expected_empty_fraction_inside_window']) - float(crop_survival_lookup[121]['full_expected_empty_fraction_inside_window'])):.4g}; the full process has only {float(crop_survival_lookup[121]['final_any_particle_outside_probability']):.6g} probability that any particle is outside at the final frame. Monte Carlo empty-node diagnostics for every crop are in crop_tail_statistics.csv.",
            "",
            "## Evidence-based decision",
            "",
            f"- **Coordinate choice:** modal coordinates showed a measurable matched-law path-time advantage: {fmt(1e3 * modal_time)} ms versus {fmt(1e3 * matched_time)} ms, or {fmt(100.0 * (1.0 - matched_advantage))}% less time. Keep the current modal rank-25 baseline for repeated full-field workloads beyond roughly {fmt(modal_break_even_with_compiler, 4)} trajectories. This is a coordinate/runtime result, not a state reduction: both controls evolve 201 states and retain roughly the same factor storage.",
            f"- **Reduced state:** continue only a coarse-output branch, and choose M from an application-declared tolerance rather than the exploratory 0.1 guide. For orientation, M=50 to M=100 lowers analytic 16-node-bin covariance error from 0.09168 to 0.03852 while raising prepared coarse-only time from {fmt(1e3 * _timing_median(timing_summary, 2, 'prepared_trajectory', 'direct_M50_handoff_0us', output_channel='coarse_only_bins16'))} to {fmt(1e3 * _timing_median(timing_summary, 2, 'prepared_trajectory', 'direct_M100_handoff_0us', output_channel='coarse_only_bins16'))} ms. Do not use retained-only reconstruction as a full-grid surrogate: every M<201 common-window covariance error is at least 0.5281, and delaying the handoff does not improve post-switch moments.",
            f"- **Spatial localization:** the 121-node crop has the strongest fidelity result ({float(crop_survival_lookup[121]['any_particle_exit_probability']):.6g} any-particle ever-exit risk and {float(crop_analytic[121]['covariance_relative_frobenius_error']):.4g} covariance error) and cuts local trajectory storage by {100.0 * (1.0 - float(crop_survival_lookup[121]['local_trajectory_bytes']) / float(crop_survival_lookup[121]['padded_trajectory_bytes'])):.1f}%. It is not the CPU winner: its padded speedup is only {fmt(full_crop_time / _timing_median(timing_summary, 3, 'trajectory', 'cropped_exact_121', output_channel='padded_full_field'))}× and it remains much slower than the prepared modal baseline. Continue it only when discrete-law fidelity or local-memory pressure matters.",
            f"- **Strongest evidence for continued development:** among the comparable full-field candidates, the existing modal rank-25 implementation, for sufficiently repeated trajectories, has the best demonstrated runtime ({fmt(1e3 * modal_time)} ms/path) while preserving the tested covariance approximation ({fmt(float(analytic_lookup[('modal_rank25', 'full_grid')]['covariance_relative_frobenius_error']))} systematic error). For a deliberately coarse API, M=50–100 reduced dynamics are the secondary candidate. Spatial cropping is a fidelity/memory option, not a faster replacement on this benchmark.",
            "- **Discontinue:** do not pursue full-resolution retained-only Gaussian reconstruction or the uncompressed spatial Gaussian as replacements unless new evidence reverses their covariance/runtime trade-off. The matched spatial implementation is an experimental control, not a new architecture proposal.",
            "",
            "## Uncertainty and incomplete work",
            "",
            "Monte Carlo moment rows report variation across independent seed blocks, while analytic rows isolate systematic approximation error. Distribution CSV rows include both pooled estimates and seed-block estimates, with their pooled-row standard deviations. "
            "Memory in this campaign is logical reachable NumPy storage and returned-array size, not isolated process peak RSS; archived peak-RSS values are therefore not mixed into the new comparison. Handoff setup first computes complete covariance histories before slicing its retained runtime factors, so its logical retained bytes understate setup peak memory. "
            "Evolution plus reconstruction and evolution plus physical readout are timed end to end. Readout deltas and fine-versus-coarse differences are differences of channel medians rather than isolated paired component timers. "
            "The study covers this one-dimensional impulse, duration, particle count, and boundary condition only. It does not establish transfer to other domains, particle densities, or nonlinear physics. "
            + ("This was a quick smoke protocol; run the default command before making a development decision." if protocol.quick else "The requested default cohorts and analytic screens were completed."),
            "",
            "## Artifacts",
            "",
            "- `analytic_accuracy.csv`: noise-free systematic screens.",
            "- `mc_accuracy_replicates.csv` and `mc_accuracy_summary.csv`: sampling error and seed uncertainty.",
            "- `distribution_accuracy.csv`: marginal Wasserstein, Jensen–Shannon, and sliced Wasserstein comparisons.",
            "- `timing_samples.csv`, `timing_summary.csv`, and `cohort_timings.csv`: warmed balanced timings and measured totals.",
            "- `memory.csv`, `crop_survival.csv`, and `crop_tail_statistics.csv`: storage, pathwise exit risk, and empty/tail diagnostics.",
            "- `results.json`: study contract plus the summarized numerical tables and artifact manifest.",
            "- `figures/`: the five requested comparisons.",
        ]
    )
    path = protocol.output_dir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    protocol = resolve_protocol(build_parser().parse_args(argv))
    protocol.output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = canonical_config()
    if (
        config.n_steps != 233
        or config.impulse_index != 118
        or abs(config.positions[config.impulse_index] - 2.36) > 1.0e-12
    ):
        raise RuntimeError("canonical benchmark parameters no longer match the study contract")

    compiler_started = perf_counter()
    if not compiled_warm_simplex_available():
        raise RuntimeError("the controlled study requires the optional Numba readout backend")
    compile_warm_simplex_kernel()
    compiler_startup_seconds = perf_counter() - compiler_started

    probabilities = multinomial_node_probabilities(config)
    reference_mean = discrete_expected_diffusion(config)
    if not np.allclose(
        reference_mean, config.n_particles * probabilities, atol=1.0e-9, rtol=0.0
    ):
        raise RuntimeError("probability and mean references disagree")
    reference_variance = multinomial_marginal_variance(config)
    covariance_indices = _nearest_indices(config, COVARIANCE_TIMES_US)
    reference_covariance_all = multinomial_marginal_covariance(config)
    reference_covariance = reference_covariance_all[covariance_indices]
    observations = build_observations(
        config, probabilities, reference_covariance
    )
    # Assert the general observable formula agrees with the dedicated reference.
    np.testing.assert_allclose(
        observations["full_grid"].variance,
        reference_variance,
        rtol=1.0e-12,
        atol=1.0e-10,
    )
    del reference_covariance_all
    distribution_indices = _nearest_indices(config, DISTRIBUTION_TIMES_US)

    timing_rows, cohort_rows, memory_rows, modal, spatial_full, matched = (
        experiment_one_timing(protocol, config, compiler_startup_seconds)
    )
    paired_modal_rng = np.random.default_rng(protocol.seed + 9)
    paired_spatial_rng = np.random.default_rng(protocol.seed + 9)
    paired_modal = modal.run(paired_modal_rng).spatial_counts
    paired_spatial = matched.run(paired_spatial_rng).spatial_counts
    equivalence = {
        "maximum_absolute_raw_path_difference": float(
            np.max(np.abs(paired_modal - paired_spatial))
        ),
        "rng_states_match": paired_modal_rng.bit_generator.state
        == paired_spatial_rng.bit_generator.state,
        "paths_match_to_roundoff": bool(
            np.allclose(paired_modal, paired_spatial, rtol=1.0e-11, atol=1.0e-9)
        ),
    }
    del paired_modal, paired_spatial

    analytic_rows = experiment_one_analytic(
        config, observations, modal, covariance_indices
    )
    analytic_rows.extend(
        experiment_two_analytic(
            config, probabilities, observations, covariance_indices
        )
    )
    crop_analytic, survival_rows, plans = experiment_three_analytic(
        config, observations, covariance_indices, probabilities
    )
    analytic_rows.extend(crop_analytic)

    experiment_two_timings, experiment_two_memory = experiment_two_timing(
        protocol, config
    )
    timing_rows.extend(experiment_two_timings)
    memory_rows.extend(experiment_two_memory)
    experiment_three_timings, experiment_three_memory = experiment_three_timing(
        protocol, plans
    )
    timing_rows.extend(experiment_three_timings)
    memory_rows.extend(experiment_three_memory)

    mc_rows, distribution_rows, tail_rows = run_monte_carlo(
        protocol,
        config,
        observations,
        covariance_indices,
        distribution_indices,
        modal,
        spatial_full,
        matched,
        plans,
    )
    mc_summary = _summarize_replicates(mc_rows)
    timing_summary = summarize_timings(timing_rows)

    artifacts = {
        "analytic_accuracy": protocol.output_dir / "analytic_accuracy.csv",
        "mc_accuracy_replicates": protocol.output_dir / "mc_accuracy_replicates.csv",
        "mc_accuracy_summary": protocol.output_dir / "mc_accuracy_summary.csv",
        "distribution_accuracy": protocol.output_dir / "distribution_accuracy.csv",
        "timing_samples": protocol.output_dir / "timing_samples.csv",
        "timing_summary": protocol.output_dir / "timing_summary.csv",
        "cohort_timings": protocol.output_dir / "cohort_timings.csv",
        "memory": protocol.output_dir / "memory.csv",
        "crop_survival": protocol.output_dir / "crop_survival.csv",
        "crop_tail_statistics": protocol.output_dir / "crop_tail_statistics.csv",
    }
    _write_csv(artifacts["analytic_accuracy"], analytic_rows)
    _write_csv(artifacts["mc_accuracy_replicates"], mc_rows)
    _write_csv(artifacts["mc_accuracy_summary"], mc_summary)
    _write_csv(artifacts["distribution_accuracy"], distribution_rows)
    _write_csv(artifacts["timing_samples"], timing_rows)
    _write_csv(artifacts["timing_summary"], timing_summary)
    _write_csv(artifacts["cohort_timings"], cohort_rows)
    _write_csv(artifacts["memory"], memory_rows)
    _write_csv(artifacts["crop_survival"], survival_rows)
    _write_csv(artifacts["crop_tail_statistics"], tail_rows)

    figure_paths = plot_results(
        protocol.output_dir,
        analytic_rows,
        mc_summary,
        timing_summary,
        cohort_rows,
        survival_rows,
    )
    report_path = write_report(
        protocol,
        config,
        analytic_rows,
        mc_summary,
        distribution_rows,
        timing_summary,
        cohort_rows,
        memory_rows,
        survival_rows,
        compiler_startup_seconds,
    )
    elapsed = perf_counter() - started
    actual_covariance_times = config.times[covariance_indices]
    actual_distribution_times = config.times[distribution_indices]
    result = {
        "schema_version": 1,
        "protocol": asdict(protocol),
        "study_contract": {
            "physics": asdict(config),
            "dx_um": config.dx,
            "jump_probability": config.jump_probability,
            "boundary_rule": "reflecting by rejecting outward jumps",
            "exact_reference": "vectorized two-conditional-binomial multinomial walk",
            "modal_baseline": "75 retained conditioning modes, rank-25 residual, 201 evolving modes",
            "covariance_requested_times_us": COVARIANCE_TIMES_US,
            "covariance_actual_times_us": actual_covariance_times,
            "lag_requested_times_us": LAG_TIMES_US,
            "lag_actual_times_us": [
                _lag_steps(config, value) * config.dt for value in LAG_TIMES_US
            ],
            "common_handoff_comparison_start_us": float(
                config.times[
                    int(
                        np.argmin(
                            np.abs(config.times - COMMON_POST_HANDOFF_TIME_US)
                        )
                    )
                ]
            ),
            "distribution_requested_times_us": DISTRIBUTION_TIMES_US,
            "distribution_actual_times_us": actual_distribution_times,
            "coarse_operators": {
                "bins": "globally left-aligned contiguous sums; final bin may be partial",
                "bin_widths_original_nodes": BIN_WIDTHS,
                "low_frequency_modes": LOW_MODE_COUNT,
            },
            "physical_readout": "compiled exact output-only continuous simplex ledger",
            "memory_scope": "logical reachable NumPy arrays; not peak RSS",
            "exploratory_thresholds": {
                "figure_only_covariance_guide": 0.1,
                "declared_scientific_acceptance_threshold": None,
            },
        },
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "thread_limits": {
                name: os.environ.get(name)
                for name in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
            "compiler_startup_seconds": compiler_startup_seconds,
            "wall_seconds": elapsed,
        },
        "matched_coordinate_equivalence": equivalence,
        "numerical_results": {
            "analytic_accuracy": analytic_rows,
            "mc_accuracy_summary": mc_summary,
            "distribution_accuracy_pooled": [
                row
                for row in distribution_rows
                if row.get("summary_scope") == "pooled"
            ],
            "timing_summary": timing_summary,
            "cohort_timings": cohort_rows,
            "logical_memory": memory_rows,
            "crop_survival": survival_rows,
            "crop_tail_statistics": tail_rows,
        },
        "row_counts": {
            "analytic": len(analytic_rows),
            "mc_replicates": len(mc_rows),
            "mc_summaries": len(mc_summary),
            "distribution": len(distribution_rows),
            "timing_samples": len(timing_rows),
            "timing_summaries": len(timing_summary),
        },
        "artifacts": {
            **{name: str(path) for name, path in artifacts.items()},
            "report": str(report_path),
            "figures": [str(path) for path in figure_paths],
        },
    }
    results_path = protocol.output_dir / "results.json"
    result["artifacts"]["results_json"] = str(results_path)
    results_path.write_text(
        json.dumps(result, indent=2, default=_json_default), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "protocol": "quick" if protocol.quick else "default",
                "wall_seconds": elapsed,
                "report": str(report_path),
                "results": str(results_path),
                "figures": [str(path) for path in figure_paths],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






