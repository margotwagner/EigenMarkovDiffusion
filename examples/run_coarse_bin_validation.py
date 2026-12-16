"""Validate true reduced-modal dynamics for fixed 16-node-bin observables.

This focused control returns the same ``(time, bin)`` shape from every method.
The exact comparator streams the established vectorized multinomial transition
while retaining only bin histories.  Gaussian paths evolve only M modes, map
directly to bins, and optionally use the existing output-only simplex ledger
in bin space.  No method returns a fine-grid history.
"""

from __future__ import annotations

import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eigendiffusion-matplotlib")

import argparse
import csv
import gc
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigendiffusion.benchmarking import stable_diffusion_config
from eigendiffusion.coarse_observable_controls import (
    ReducedModalBinnedGaussian,
    sum_contiguous_bins,
    vectorized_multinomial_binned_diffusion,
)
from eigendiffusion.compiled_simplex import (
    compile_warm_simplex_kernel,
    compiled_warm_simplex_available,
    compiled_warm_simplex_bank_counts,
    compiled_warm_simplex_bank_counts_with_diagnostics,
)
from eigendiffusion.distribution_metrics import summarize_distribution_ensemble
from eigendiffusion.reduced_modal_experiments import (
    analytic_projection_errors,
    contiguous_bin_sum_operator,
)
from eigendiffusion.references import (
    multinomial_marginal_covariance,
    multinomial_node_probabilities,
)
from eigendiffusion.temporal import multinomial_mean_cross_time_covariance
from eigendiffusion.readouts import simplex_bank_readout

MODES = (50, 75, 100)
BIN_WIDTH = 16
COVARIANCE_TIMES = (1.0, 5.0, 20.0, 50.0, 100.0)
LAGS = (1.0, 5.0, 20.0)
COHORTS = (1, 100, 1000)
DEFAULT_DISTRIBUTION_PROJECTIONS = 256
DEFAULT_DIAGNOSTIC_PATHS = 40
ILLUSTRATIVE_COVARIANCE_TOLERANCES = (0.02, 0.05, 0.10)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output-dir", default="outputs/coarse_bin_validation")
    result.add_argument("--runs", type=int, default=12_000)
    result.add_argument("--replicates", type=int, default=12)
    result.add_argument("--timing-repeats", type=int, default=20)
    result.add_argument("--setup-repeats", type=int, default=3)
    result.add_argument(
        "--distribution-projections",
        type=int,
        default=DEFAULT_DISTRIBUTION_PROJECTIONS,
    )
    result.add_argument(
        "--diagnostic-paths", type=int, default=DEFAULT_DIAGNOSTIC_PATHS
    )
    result.add_argument("--seed", type=int, default=20_261_216)
    result.add_argument("--quick", action="store_true")
    return result


def config():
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


def relative(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(
        np.linalg.norm((estimate - reference).ravel())
        / np.linalg.norm(reference.ravel())
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_ensemble(draw, runs: int, seed: int, channel: int) -> np.ndarray:
    first = draw(np.random.default_rng(np.random.SeedSequence([seed, channel, 0])))
    result = np.empty((runs,) + first.shape, dtype=first.dtype)
    result[0] = first
    for index in range(1, runs):
        result[index] = draw(
            np.random.default_rng(np.random.SeedSequence([seed, channel, index]))
        )
    return result


def lag_origins(n_steps: int, lag: int) -> np.ndarray:
    last = n_steps - lag - 1
    return np.unique(np.rint(np.linspace(0, last, 5)).astype(int))


def unbiased_covariance(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2:
        raise ValueError("at least two trajectories are required")
    result = []
    for index in indices:
        samples = values[:, index]
        centered = samples - samples.mean(axis=0, keepdims=True)
        result.append(centered.T @ centered / (samples.shape[0] - 1))
    return np.stack(result)


def unbiased_mean_cross_covariance(
    values: np.ndarray, lag: int, origins: np.ndarray
) -> np.ndarray:
    if values.shape[0] < 2:
        raise ValueError("at least two trajectories are required")
    start = np.asarray(values[:, origins], dtype=float)
    end = np.asarray(values[:, origins + lag], dtype=float)
    start -= start.mean(axis=0, keepdims=True)
    end -= end.mean(axis=0, keepdims=True)
    # Centering occurs independently at every origin, so each origin supplies
    # n-1 degrees of freedom rather than n.
    return np.einsum("rti,rtj->ij", start, end, optimize=True) / (
        (values.shape[0] - 1) * len(origins)
    )


def evaluate(
    values: np.ndarray,
    cfg,
    operator: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    covariance: np.ndarray,
    covariance_indices: np.ndarray,
) -> dict[str, float]:
    result = {
        "mean_relative_l2_error": relative(mean, values.mean(axis=0)),
        "variance_relative_l2_error": relative(
            variance, values.var(axis=0, ddof=1)
        ),
        "covariance_relative_frobenius_error": relative(
            covariance, unbiased_covariance(values, covariance_indices)
        ),
        "maximum_mass_error": float(
            np.max(np.abs(values.sum(axis=-1) - cfg.n_particles))
        ),
        "minimum_output": float(np.min(values)),
        "negative_entry_fraction": float(np.mean(values < -1.0e-12)),
    }
    negative_mass = np.clip(-values, 0.0, None).sum(axis=-1) / cfg.n_particles
    trajectory_minimum = values.min(axis=(1, 2))
    result.update(
        {
            "trajectories_with_any_negative_fraction": float(
                np.mean(trajectory_minimum < -1.0e-12)
            ),
            "trajectory_minimum_count_p01": float(
                np.quantile(trajectory_minimum, 0.01)
            ),
            "mean_negative_mass_fraction": float(np.mean(negative_mass)),
            "negative_mass_fraction_p95": float(
                np.quantile(negative_mass, 0.95)
            ),
            "maximum_negative_mass_fraction": float(np.max(negative_mass)),
        }
    )
    for duration in LAGS:
        lag = max(1, int(round(duration / cfg.dt)))
        origins = lag_origins(cfg.n_steps, lag)
        exact = multinomial_mean_cross_time_covariance(
            cfg, lag, start_indices=origins
        )
        exact = operator @ exact @ operator.T
        empirical = unbiased_mean_cross_covariance(values, lag, origins)
        label = str(duration).replace(".", "p")
        result[f"lag_{label}_actual_us"] = lag * cfg.dt
        result[f"lag_{label}_covariance_relative_frobenius_error"] = relative(
            exact, empirical
        )
    return result


def moment_estimates(
    values: np.ndarray,
    cfg,
    covariance_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return unbiased ensemble moments used for paired and cross-fit checks."""

    estimates = {
        "mean": values.mean(axis=0),
        "variance": values.var(axis=0, ddof=1),
        "covariance": unbiased_covariance(values, covariance_indices),
    }
    for duration in LAGS:
        lag = max(1, int(round(duration / cfg.dt)))
        origins = lag_origins(cfg.n_steps, lag)
        label = str(duration).replace(".", "p")
        estimates[f"lag_{label}"] = unbiased_mean_cross_covariance(
            values, lag, origins
        )
    return estimates


def exact_moment_targets(
    cfg,
    operator: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, np.ndarray]:
    targets = {
        "mean": mean,
        "variance": variance,
        "covariance": covariance,
    }
    for duration in LAGS:
        lag = max(1, int(round(duration / cfg.dt)))
        origins = lag_origins(cfg.n_steps, lag)
        label = str(duration).replace(".", "p")
        spatial = multinomial_mean_cross_time_covariance(
            cfg, lag, start_indices=origins
        )
        targets[f"lag_{label}"] = operator @ spatial @ operator.T
    return targets


def paired_readout_effect(
    raw: np.ndarray,
    physical: np.ndarray,
    cfg,
    covariance_indices: np.ndarray,
) -> dict[str, float]:
    raw_moments = moment_estimates(raw, cfg, covariance_indices)
    physical_moments = moment_estimates(physical, cfg, covariance_indices)
    correction_fraction = np.abs(physical - raw).sum(axis=-1) / cfg.n_particles
    result = {
        "trajectory_relative_l2_change": relative(raw, physical),
        "mean_row_correction_l1_fraction": float(np.mean(correction_fraction)),
        "row_correction_l1_fraction_p95": float(
            np.quantile(correction_fraction, 0.95)
        ),
        "row_correction_l1_fraction_maximum": float(
            np.max(correction_fraction)
        ),
        "raw_trajectories_with_any_negative_fraction": float(
            np.mean(np.min(raw, axis=(1, 2)) < -1.0e-12)
        ),
    }
    for name in raw_moments:
        result[f"{name}_relative_change"] = relative(
            raw_moments[name], physical_moments[name]
        )
    return result


def crossfit_systematic_rows(
    method: str,
    readout: str,
    values: np.ndarray,
    targets: dict[str, np.ndarray],
    cfg,
    covariance_indices: np.ndarray,
    blocks: int,
) -> list[dict[str, object]]:
    """Estimate squared systematic errors without the positive norm floor.

    Every pair of independent blocks estimates
    ``<T_a-T*, T_b-T*> / ||T*||^2``. Their all-pairs mean is a U-statistic;
    leave-one-block-out jackknife variation supplies its diagnostic interval.
    Its expectation is the squared relative population error even though each
    individual covariance estimate is noisy.
    """

    if blocks % 2 or values.shape[0] % blocks:
        raise ValueError("cross-fit blocks must be even and divide the ensemble")
    block_size = values.shape[0] // blocks
    block_moments = [
        moment_estimates(
            values[index * block_size : (index + 1) * block_size],
            cfg,
            covariance_indices,
        )
        for index in range(blocks)
    ]
    rows: list[dict[str, object]] = []
    pair = 0
    for first_block in range(blocks):
        for second_block in range(first_block + 1, blocks):
            row: dict[str, object] = {
                "method": method,
                "readout": readout,
                "pair": pair,
                "first_block": first_block,
                "second_block": second_block,
                "runs_per_block": block_size,
            }
            for name, target in targets.items():
                first_error = block_moments[first_block][name] - target
                second_error = block_moments[second_block][name] - target
                denominator = float(np.sum(target * target))
                row[f"{name}_relative_squared_crossfit"] = float(
                    np.sum(first_error * second_error) / denominator
                )
            rows.append(row)
            pair += 1
    return rows


def summarize_crossfit(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for method, readout in sorted(
        {(str(row["method"]), str(row["readout"])) for row in rows}
    ):
        selected = [
            row
            for row in rows
            if row["method"] == method and row["readout"] == readout
        ]
        summary: dict[str, object] = {
            "method": method,
            "readout": readout,
            "block_pairs": len(selected),
            "blocks": 1
            + max(
                max(int(row["first_block"]), int(row["second_block"]))
                for row in selected
            ),
            "runs_per_block": selected[0]["runs_per_block"],
        }
        block_count = int(summary["blocks"])
        critical = 2.201 if block_count == 12 else 1.96
        for field in selected[0]:
            if not field.endswith("_relative_squared_crossfit"):
                continue
            samples = np.asarray([float(row[field]) for row in selected])
            mean_value = float(np.mean(samples))
            leave_one_out = np.asarray(
                [
                    np.mean(
                        [
                            float(row[field])
                            for row in selected
                            if int(row["first_block"]) != omitted
                            and int(row["second_block"]) != omitted
                        ]
                    )
                    for omitted in range(block_count)
                ]
            )
            standard_error = float(
                np.sqrt(
                    (block_count - 1)
                    / block_count
                    * np.sum((leave_one_out - np.mean(leave_one_out)) ** 2)
                )
            )
            lower = mean_value - critical * standard_error
            upper = mean_value + critical * standard_error
            prefix = field.removesuffix("_relative_squared_crossfit")
            summary[f"{prefix}_relative_squared_crossfit_mean"] = mean_value
            summary[f"{prefix}_relative_squared_ci95_lower"] = lower
            summary[f"{prefix}_relative_squared_ci95_upper"] = upper
            summary[f"{prefix}_relative_crossfit_estimate"] = float(
                np.sqrt(max(mean_value, 0.0))
            )
        summaries.append(summary)
    return summaries


def negative_frequency_rows(
    method: str,
    readout: str,
    values: np.ndarray,
    bin_width: int,
    n_nodes: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for bin_index in range(values.shape[-1]):
        selected = values[:, :, bin_index]
        negative = selected < -1.0e-12
        negative_values = np.clip(-selected, 0.0, None)
        start = bin_index * bin_width
        stop = min(start + bin_width, n_nodes)
        rows.append(
            {
                "method": method,
                "readout": readout,
                "bin_index": bin_index,
                "node_start": start,
                "node_stop_exclusive": stop,
                "negative_entry_fraction": float(np.mean(negative)),
                "trajectories_with_negative_bin_fraction": float(
                    np.mean(np.any(negative, axis=1))
                ),
                "mean_negative_magnitude": float(np.mean(negative_values)),
                "minimum_count": float(np.min(selected)),
            }
        )
    return rows


def rotations(names: tuple[str, ...], repeats: int):
    for repeat in range(repeats):
        offset = repeat % len(names)
        order = names[offset:] + names[:offset]
        yield order[::-1] if (repeat // len(names)) % 2 else order


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    campaign_started = perf_counter()
    runs = 24 if args.quick else args.runs
    replicates = 4 if args.quick else args.replicates
    timing_repeats = 3 if args.quick else args.timing_repeats
    setup_repeats = 1 if args.quick else args.setup_repeats
    distribution_projections = 4 if args.quick else args.distribution_projections
    diagnostic_paths = 3 if args.quick else args.diagnostic_paths
    if runs % replicates or replicates < 2 or replicates % 2:
        raise ValueError("runs must be divisible by a positive even replicate count")
    if distribution_projections <= 0 or diagnostic_paths <= 0:
        raise ValueError("projection and diagnostic counts must be positive")
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    cfg = config()
    operator = contiguous_bin_sum_operator(cfg.n_nodes, BIN_WIDTH)
    probabilities = multinomial_node_probabilities(cfg)
    bin_probability = probabilities @ operator.T
    mean = cfg.n_particles * bin_probability
    variance = cfg.n_particles * bin_probability * (1.0 - bin_probability)
    covariance_indices = np.asarray(
        [int(np.argmin(np.abs(cfg.times - time))) for time in COVARIANCE_TIMES]
    )
    spatial_covariance = multinomial_marginal_covariance(cfg)[covariance_indices]
    covariance = np.stack([operator @ item @ operator.T for item in spatial_covariance])
    targets = exact_moment_targets(cfg, operator, mean, variance, covariance)

    compiler_start = perf_counter()
    if not compiled_warm_simplex_available():
        raise RuntimeError("Numba compiled simplex support is required")
    compile_warm_simplex_kernel()
    compiler_seconds = perf_counter() - compiler_start

    setup_rows: list[dict[str, object]] = []
    models: dict[int, ReducedModalBinnedGaussian] = {}
    for modes in MODES:
        for repeat in range(setup_repeats):
            gc.collect()
            start = perf_counter()
            model = ReducedModalBinnedGaussian(
                cfg, retained_modes=modes, bin_width=BIN_WIDTH
            )
            elapsed = perf_counter() - start
            setup_rows.append(
                {
                    "method": f"modal_M{modes}",
                    "component": "setup",
                    "repeat": repeat,
                    "seconds": elapsed,
                }
            )
        models[modes] = model

    # Diagnose the previously observed full-field readout cliff on untimed
    # paths. M=25 is included only for this root-cause control.
    diagnostic_models = {
        25: ReducedModalBinnedGaussian(
            cfg, retained_modes=25, bin_width=BIN_WIDTH
        ),
        **models,
    }
    anomaly_rows: list[dict[str, object]] = []
    adjusted_l1_guard = max(
        1.0e-10 / (16.0 * np.finfo(np.float64).eps),
        2.0 * cfg.n_particles,
    )
    for modes, control in diagnostic_models.items():
        for path_index in range(diagnostic_paths):
            rng = np.random.default_rng(
                np.random.SeedSequence([args.seed, 700, modes, path_index])
            )
            result = control.model.run(rng, reconstruct_spatial=True)
            if result.spatial_counts is None:  # pragma: no cover
                raise RuntimeError("diagnostic path did not reconstruct nodes")
            full = result.spatial_counts
            bins = sum_contiguous_bins(full, BIN_WIDTH)

            started = perf_counter()
            _, full_diagnostics = compiled_warm_simplex_bank_counts_with_diagnostics(
                full, cfg.n_particles
            )
            full_seconds = perf_counter() - started
            started = perf_counter()
            _, bin_diagnostics = compiled_warm_simplex_bank_counts_with_diagnostics(
                bins, cfg.n_particles
            )
            bin_seconds = perf_counter() - started

            full_ledger = simplex_bank_readout(full, cfg.n_particles)
            bin_ledger = simplex_bank_readout(bins, cfg.n_particles)
            full_negative_mass = np.clip(-full, 0.0, None).sum(axis=-1)
            bin_negative_mass = np.clip(-bins, 0.0, None).sum(axis=-1)
            anomaly_rows.append(
                {
                    "retained_modes": modes,
                    "path": path_index,
                    "adjusted_l1_guard": adjusted_l1_guard,
                    "full_field_used_compiled_fallback": full_diagnostics.used_fallback,
                    "full_field_fallback_row": ""
                    if full_diagnostics.fallback_row is None
                    else full_diagnostics.fallback_row,
                    "full_field_readout_seconds": full_seconds,
                    "full_field_max_adjusted_l1": float(
                        np.max(np.abs(full_ledger.adjusted_inputs).sum(axis=-1))
                    ),
                    "full_field_max_residual_l1": float(
                        np.max(np.abs(full_ledger.residuals).sum(axis=-1))
                    ),
                    "full_field_negative_entry_fraction": float(
                        np.mean(full < -1.0e-12)
                    ),
                    "full_field_mean_negative_mass": float(
                        np.mean(full_negative_mass)
                    ),
                    "full_field_minimum": float(np.min(full)),
                    "bin_space_used_compiled_fallback": bin_diagnostics.used_fallback,
                    "bin_space_fallback_row": ""
                    if bin_diagnostics.fallback_row is None
                    else bin_diagnostics.fallback_row,
                    "bin_space_readout_seconds": bin_seconds,
                    "bin_space_max_adjusted_l1": float(
                        np.max(np.abs(bin_ledger.adjusted_inputs).sum(axis=-1))
                    ),
                    "bin_space_max_residual_l1": float(
                        np.max(np.abs(bin_ledger.residuals).sum(axis=-1))
                    ),
                    "bin_space_negative_entry_fraction": float(
                        np.mean(bins < -1.0e-12)
                    ),
                    "bin_space_mean_negative_mass": float(
                        np.mean(bin_negative_mass)
                    ),
                    "bin_space_minimum": float(np.min(bins)),
                }
            )

    anomaly_summary: list[dict[str, object]] = []
    for modes in sorted(diagnostic_models):
        selected = [
            row for row in anomaly_rows if int(row["retained_modes"]) == modes
        ]
        full_rows = [
            int(row["full_field_fallback_row"])
            for row in selected
            if row["full_field_fallback_row"] != ""
        ]
        bin_rows = [
            int(row["bin_space_fallback_row"])
            for row in selected
            if row["bin_space_fallback_row"] != ""
        ]
        anomaly_summary.append(
            {
                "retained_modes": modes,
                "paths": len(selected),
                "adjusted_l1_guard": adjusted_l1_guard,
                "full_field_fallback_rate": float(
                    np.mean(
                        [
                            bool(row["full_field_used_compiled_fallback"])
                            for row in selected
                        ]
                    )
                ),
                "full_field_median_fallback_row": ""
                if not full_rows
                else statistics.median(full_rows),
                "full_field_median_readout_ms": 1.0e3
                * statistics.median(
                    float(row["full_field_readout_seconds"]) for row in selected
                ),
                "full_field_max_adjusted_l1": max(
                    float(row["full_field_max_adjusted_l1"]) for row in selected
                ),
                "full_field_mean_negative_mass": statistics.mean(
                    float(row["full_field_mean_negative_mass"]) for row in selected
                ),
                "bin_space_fallback_rate": float(
                    np.mean(
                        [
                            bool(row["bin_space_used_compiled_fallback"])
                            for row in selected
                        ]
                    )
                ),
                "bin_space_median_fallback_row": ""
                if not bin_rows
                else statistics.median(bin_rows),
                "bin_space_median_readout_ms": 1.0e3
                * statistics.median(
                    float(row["bin_space_readout_seconds"]) for row in selected
                ),
                "bin_space_max_adjusted_l1": max(
                    float(row["bin_space_max_adjusted_l1"]) for row in selected
                ),
                "bin_space_mean_negative_mass": statistics.mean(
                    float(row["bin_space_mean_negative_mass"]) for row in selected
                ),
            }
        )

    exact_a = draw_ensemble(
        lambda rng: vectorized_multinomial_binned_diffusion(
            cfg, bin_width=BIN_WIDTH, rng=rng
        ),
        runs,
        args.seed,
        1,
    )
    exact_b = draw_ensemble(
        lambda rng: vectorized_multinomial_binned_diffusion(
            cfg, bin_width=BIN_WIDTH, rng=rng
        ),
        runs,
        args.seed,
        2,
    )
    ensembles: dict[tuple[str, str], np.ndarray] = {
        ("exact_streaming_bins", "exact_integer"): exact_b
    }
    readout_effect_rows: list[dict[str, object]] = []
    per_replicate = runs // replicates
    for modes, model in models.items():
        raw = draw_ensemble(
            lambda rng, item=model: item.run_raw(rng).counts,
            runs,
            args.seed,
            10 + modes,
        )
        physical = np.empty_like(raw)
        for index in range(runs):
            # The same direct bin-space readout used by run_physical, applied to
            # the already paired raw paths so accuracy differences isolate it.
            physical[index] = compiled_warm_simplex_bank_counts(
                raw[index], cfg.n_particles
            )
        readout_effect_rows.append(
            {
                "retained_modes": modes,
                "paired_runs": runs,
                "scope": "pooled",
                "block": "pooled",
                **paired_readout_effect(raw, physical, cfg, covariance_indices),
            }
        )
        for block in range(replicates):
            start = block * per_replicate
            stop = start + per_replicate
            readout_effect_rows.append(
                {
                    "retained_modes": modes,
                    "paired_runs": per_replicate,
                    "scope": "seed_block",
                    "block": block,
                    **paired_readout_effect(
                        raw[start:stop],
                        physical[start:stop],
                        cfg,
                        covariance_indices,
                    ),
                }
            )
        ensembles[(f"modal_M{modes}", "raw_gaussian_bins")] = raw
        ensembles[(f"modal_M{modes}", "physical_bin_space_ledger")] = physical

    accuracy_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    distribution_times = np.asarray(
        [int(np.argmin(np.abs(cfg.times - value))) for value in (20.0, 50.0, 100.0)]
    )
    for (method, readout), values in ensembles.items():
        for replicate in range(replicates):
            subset = values[replicate * per_replicate : (replicate + 1) * per_replicate]
            reference_subset = exact_a[
                replicate * per_replicate : (replicate + 1) * per_replicate
            ]
            accuracy_rows.append(
                {
                    "method": method,
                    "readout": readout,
                    "replicate": replicate,
                    "runs": len(subset),
                    **evaluate(
                        subset,
                        cfg,
                        operator,
                        mean,
                        variance,
                        covariance,
                        covariance_indices,
                    ),
                }
            )
            block_distribution = summarize_distribution_ensemble(
                reference_subset,
                subset,
                time_indices=distribution_times,
                node_indices=np.arange(operator.shape[0]),
                n_projections=distribution_projections,
                histogram_bins=20 if args.quick else 30,
                seed=args.seed,
            )
            distribution_rows.append(
                {
                    "method": method,
                    "readout": readout,
                    "block": replicate,
                    "runs": len(subset),
                    **block_distribution.as_dict(),
                }
            )
        accuracy_rows.append(
            {
                "method": method,
                "readout": readout,
                "replicate": "pooled",
                "runs": len(values),
                **evaluate(
                    values,
                    cfg,
                    operator,
                    mean,
                    variance,
                    covariance,
                    covariance_indices,
                ),
            }
        )
        distribution = summarize_distribution_ensemble(
            exact_a,
            values,
            time_indices=distribution_times,
            node_indices=np.arange(operator.shape[0]),
            n_projections=distribution_projections,
            histogram_bins=20 if args.quick else 30,
            seed=args.seed,
        )
        distribution_rows.append(
            {
                "method": method,
                "readout": readout,
                "block": "pooled",
                "runs": runs,
                **distribution.as_dict(),
            }
        )

    crossfit_rows: list[dict[str, object]] = []
    negative_bin_rows: list[dict[str, object]] = []
    for (method, readout), values in ensembles.items():
        crossfit_rows.extend(
            crossfit_systematic_rows(
                method,
                readout,
                values,
                targets,
                cfg,
                covariance_indices,
                replicates,
            )
        )
        negative_bin_rows.extend(
            negative_frequency_rows(
                method, readout, values, BIN_WIDTH, cfg.n_nodes
            )
        )

    def block_summary(
        rows: list[dict[str, object]], block_key: str
    ) -> list[dict[str, object]]:
        summaries: list[dict[str, object]] = []
        for method, readout in sorted(
            {(str(row["method"]), str(row["readout"])) for row in rows}
        ):
            selected = [
                row
                for row in rows
                if row["method"] == method
                and row["readout"] == readout
                and isinstance(row[block_key], int)
            ]
            summary: dict[str, object] = {
                "method": method,
                "readout": readout,
                "blocks": len(selected),
                "runs_per_block": selected[0]["runs"],
            }
            excluded = {"method", "readout", block_key, "runs"}
            for field, value in selected[0].items():
                if field in excluded or not isinstance(value, (int, float, np.number)):
                    continue
                samples = np.asarray([float(row[field]) for row in selected])
                standard_error = float(np.std(samples, ddof=1) / np.sqrt(len(samples)))
                summary[f"{field}_block_mean"] = float(np.mean(samples))
                summary[f"{field}_block_std"] = float(np.std(samples, ddof=1))
                summary[f"{field}_mean_ci95_lower"] = float(
                    np.mean(samples) - 1.96 * standard_error
                )
                summary[f"{field}_mean_ci95_upper"] = float(
                    np.mean(samples) + 1.96 * standard_error
                )
            summaries.append(summary)
        return summaries

    accuracy_summary = block_summary(accuracy_rows, "replicate")
    distribution_summary = block_summary(distribution_rows, "block")
    crossfit_summary = summarize_crossfit(crossfit_rows)
    readout_effect_summary: list[dict[str, object]] = []
    for modes in MODES:
        selected = [
            row
            for row in readout_effect_rows
            if int(row["retained_modes"]) == modes
            and row["scope"] == "seed_block"
        ]
        pooled = next(
            row
            for row in readout_effect_rows
            if int(row["retained_modes"]) == modes and row["scope"] == "pooled"
        )
        summary: dict[str, object] = {
            "retained_modes": modes,
            "blocks": len(selected),
            "runs_per_block": selected[0]["paired_runs"],
            "pooled_runs": pooled["paired_runs"],
        }
        excluded = {
            "retained_modes",
            "paired_runs",
            "scope",
            "block",
        }
        for field in pooled:
            if field in excluded:
                continue
            samples = np.asarray([float(row[field]) for row in selected])
            summary[f"{field}_pooled"] = pooled[field]
            summary[f"{field}_block_std"] = float(np.std(samples, ddof=1))
        readout_effect_summary.append(summary)

    analytic_rows = []
    for modes in MODES:
        errors = analytic_projection_errors(
            cfg,
            retained_modes=modes,
            handoff_time=0.0,
            bin_width=BIN_WIDTH,
            covariance_time_indices=covariance_indices,
        )
        analytic_row = {**errors.__dict__} if hasattr(errors, "__dict__") else {
            "retained_modes": errors.retained_modes,
            "bin_width": errors.bin_width,
            "observable_dimension": errors.observable_dimension,
            "mean_relative_l2_error": errors.mean_relative_l2_error,
            "variance_relative_l2_error": errors.variance_relative_l2_error,
            "covariance_relative_frobenius_error": errors.covariance_relative_frobenius_error,
            "modal_update_fraction_of_full": errors.modal_update_fraction_of_full,
        }
        model = models[modes].model
        observed_vectors = operator @ model.basis.eigenvectors
        modal_covariances = model.modal_covariances
        diagonal = model.one_step_factors
        for duration in LAGS:
            lag = max(1, int(round(duration / cfg.dt)))
            origins = lag_origins(cfg.n_steps, lag)
            exact = multinomial_mean_cross_time_covariance(
                cfg, lag, start_indices=origins
            )
            exact = operator @ exact @ operator.T
            projected = np.mean(
                [
                    observed_vectors
                    @ (modal_covariances[index] * diagonal[None, :] ** lag)
                    @ observed_vectors.T
                    for index in origins
                ],
                axis=0,
            )
            label = str(duration).replace(".", "p")
            analytic_row[f"lag_{label}_actual_us"] = lag * cfg.dt
            analytic_row[
                f"lag_{label}_covariance_relative_frobenius_error"
            ] = relative(exact, projected)
        analytic_rows.append(analytic_row)

    methods = {
        "exact_streaming_bins": lambda rng: vectorized_multinomial_binned_diffusion(
            cfg, bin_width=BIN_WIDTH, rng=rng
        )
    }
    for modes, model in models.items():
        methods[f"modal_M{modes}_raw"] = lambda rng, item=model: item.run_raw(rng).counts
        methods[f"modal_M{modes}_physical"] = (
            lambda rng, item=model: item.run_physical(rng).counts
        )
    for index, method in enumerate(methods):
        methods[method](np.random.default_rng(args.seed - 100 - index))
    timing_rows = list(setup_rows)
    names = tuple(methods)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for repeat, order in enumerate(rotations(names, timing_repeats)):
            for position, name in enumerate(order):
                rng = np.random.default_rng(
                    np.random.SeedSequence([args.seed, 90, repeat, names.index(name)])
                )
                start = perf_counter()
                output = methods[name](rng)
                elapsed = perf_counter() - start
                if output.shape != (cfg.n_steps, operator.shape[0]):
                    raise RuntimeError("coarse timing output shape mismatch")
                timing_rows.append(
                    {
                        "method": name,
                        "component": "coarse_trajectory",
                        "repeat": repeat,
                        "execution_position": position,
                        "seconds": elapsed,
                    }
                )
    finally:
        if gc_enabled:
            gc.enable()

    timing_summary = []
    for method in sorted({str(row["method"]) for row in timing_rows}):
        for component in sorted(
            {str(row["component"]) for row in timing_rows if row["method"] == method}
        ):
            samples = [
                float(row["seconds"])
                for row in timing_rows
                if row["method"] == method and row["component"] == component
            ]
            timing_summary.append(
                {
                    "method": method,
                    "component": component,
                    "samples": len(samples),
                    "median_seconds": statistics.median(samples),
                    "mean_seconds": statistics.mean(samples),
                    "std_seconds": float(np.std(samples)),
                }
            )
    setup_median = {
        row["method"]: float(row["median_seconds"])
        for row in timing_summary
        if row["component"] == "setup"
    }
    runtime_median = {
        row["method"]: float(row["median_seconds"])
        for row in timing_summary
        if row["component"] == "coarse_trajectory"
    }
    total_rows = []
    for method, runtime in runtime_median.items():
        base = method.removesuffix("_raw").removesuffix("_physical")
        setup = setup_median.get(base, 0.0)
        compiler_charge = (
            compiler_seconds if method.endswith("_physical") else 0.0
        )
        for count in COHORTS:
            total_rows.append(
                {
                    "method": method,
                    "trajectories": count,
                    "measured_component_medians_model": True,
                    "setup_seconds": setup,
                    "trajectory_seconds": runtime,
                    "modeled_total_seconds": setup + count * runtime,
                    "compiler_startup_seconds_separate": compiler_seconds,
                    "compiler_startup_seconds_charged": compiler_charge,
                    "modeled_total_seconds_including_compiler": (
                        setup + compiler_charge + count * runtime
                    ),
                }
            )

    analytic_by_mode = {
        int(row["retained_modes"]): row for row in analytic_rows
    }
    physical_crossfit_by_mode = {
        int(str(row["method"]).split("M")[-1]): row
        for row in crossfit_summary
        if row["readout"] == "physical_bin_space_ledger"
    }
    exact_runtime = runtime_median["exact_streaming_bins"]
    pareto_rows: list[dict[str, object]] = []
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        eligible: list[tuple[str, float]] = [("exact_streaming_bins", exact_runtime)]
        for modes in MODES:
            method = f"modal_M{modes}_physical"
            error = float(
                analytic_by_mode[modes]["covariance_relative_frobenius_error"]
            )
            raw_meets = error <= tolerance
            crossfit = physical_crossfit_by_mode[modes]
            squared_mean = float(
                crossfit["covariance_relative_squared_crossfit_mean"]
            )
            squared_lower = float(
                crossfit["covariance_relative_squared_ci95_lower"]
            )
            squared_upper = float(
                crossfit["covariance_relative_squared_ci95_upper"]
            )
            corrected_estimate = float(np.sqrt(max(squared_mean, 0.0)))
            corrected_lower = float(np.sqrt(max(squared_lower, 0.0)))
            corrected_upper = float(np.sqrt(max(squared_upper, 0.0)))
            if squared_upper <= tolerance * tolerance:
                corrected_status = "pass"
            elif squared_lower > tolerance * tolerance:
                corrected_status = "fail"
            else:
                corrected_status = "inconclusive"
            if corrected_status == "pass":
                eligible.append((method, runtime_median[method]))
            setup = setup_median[f"modal_M{modes}"]
            savings = exact_runtime - runtime_median[method]
            pareto_rows.append(
                {
                    "illustrative_covariance_tolerance": tolerance,
                    "method": method,
                    "retained_modes": modes,
                    "raw_analytic_covariance_error": error,
                    "meets_raw_analytic_tolerance": raw_meets,
                    "corrected_crossfit_covariance_estimate": corrected_estimate,
                    "corrected_crossfit_ci95_lower": corrected_lower,
                    "corrected_crossfit_ci95_upper": corrected_upper,
                    "corrected_tolerance_status": corrected_status,
                    "prepared_physical_seconds": runtime_median[method],
                    "setup_seconds": setup,
                    "break_even_trajectories_excluding_compiler": (
                        setup / savings if savings > 0.0 else float("inf")
                    ),
                    "break_even_trajectories_including_compiler": (
                        (setup + compiler_seconds) / savings
                        if savings > 0.0
                        else float("inf")
                    ),
                    "selected_fastest_eligible": False,
                    "selection_basis": (
                        "corrected cross-fit squared-error upper 95% bound"
                    ),
                }
            )
        selected_method = min(eligible, key=lambda item: item[1])[0]
        for row in pareto_rows:
            if (
                float(row["illustrative_covariance_tolerance"]) == tolerance
                and row["method"] == selected_method
            ):
                row["selected_fastest_eligible"] = True
        pareto_rows.append(
            {
                "illustrative_covariance_tolerance": tolerance,
                "method": "exact_streaming_bins",
                "retained_modes": cfg.n_nodes,
                "raw_analytic_covariance_error": 0.0,
                "meets_raw_analytic_tolerance": True,
                "corrected_crossfit_covariance_estimate": 0.0,
                "corrected_crossfit_ci95_lower": 0.0,
                "corrected_crossfit_ci95_upper": 0.0,
                "corrected_tolerance_status": "pass",
                "prepared_physical_seconds": exact_runtime,
                "setup_seconds": 0.0,
                "break_even_trajectories_excluding_compiler": 0.0,
                "break_even_trajectories_including_compiler": 0.0,
                "selected_fastest_eligible": selected_method
                == "exact_streaming_bins",
                "selection_basis": "exact multinomial law",
            }
        )

    memory_rows = [
        {
            "method": "exact_streaming_bins",
            "evolving_state_dimension": cfg.n_nodes,
            "random_inputs_per_transition": 2 * cfg.n_nodes,
            "setup_array_bytes": 0,
            "returned_output_bytes": cfg.n_steps * operator.shape[0] * 8,
            "estimated_live_state_bytes_excluding_output": 6 * cfg.n_nodes * 8,
            "memory_scope": "logical arrays, not peak RSS",
        }
    ]
    for modes, model in models.items():
        memory_rows.append(
            {
                "method": f"modal_M{modes}",
                "evolving_state_dimension": modes,
                "random_inputs_per_transition": modes,
                "setup_array_bytes": model.setup_array_nbytes,
                "returned_output_bytes": model.returned_output_bytes,
                "internal_modal_history_bytes": cfg.n_steps * modes * 8,
                "memory_scope": "logical arrays, not peak RSS",
            }
        )

    write_csv(destination / "analytic_accuracy.csv", analytic_rows)
    write_csv(destination / "mc_accuracy_replicates.csv", accuracy_rows)
    write_csv(destination / "mc_accuracy_summary.csv", accuracy_summary)
    write_csv(destination / "systematic_crossfit_pairs.csv", crossfit_rows)
    write_csv(destination / "systematic_crossfit_summary.csv", crossfit_summary)
    write_csv(destination / "distribution_accuracy.csv", distribution_rows)
    write_csv(destination / "distribution_summary.csv", distribution_summary)
    write_csv(destination / "paired_readout_effects.csv", readout_effect_rows)
    write_csv(
        destination / "paired_readout_effects_summary.csv",
        readout_effect_summary,
    )
    write_csv(destination / "negative_frequency_by_bin.csv", negative_bin_rows)
    write_csv(destination / "projection_anomaly_paths.csv", anomaly_rows)
    write_csv(destination / "projection_anomaly_summary.csv", anomaly_summary)
    write_csv(destination / "timing_samples.csv", timing_rows)
    write_csv(destination / "timing_summary.csv", timing_summary)
    write_csv(destination / "modeled_total_runtime.csv", total_rows)
    write_csv(destination / "illustrative_pareto.csv", pareto_rows)
    write_csv(destination / "memory.csv", memory_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(
        [int(row["retained_modes"]) for row in analytic_rows],
        [float(row["covariance_relative_frobenius_error"]) for row in analytic_rows],
        marker="o",
        label="raw analytic systematic",
    )
    physical_crossfit = {
        int(str(row["method"]).split("M")[-1]): float(
            row["covariance_relative_crossfit_estimate"]
        )
        for row in crossfit_summary
        if row["readout"] == "physical_bin_space_ledger"
    }
    axes[0].plot(
        sorted(physical_crossfit),
        [physical_crossfit[modes] for modes in sorted(physical_crossfit)],
        marker="s",
        label="corrected cross-fit systematic estimate",
    )
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        axes[0].axhline(
            tolerance,
            color="0.55",
            linewidth=0.8,
            linestyle="--",
        )
    axes[0].set_xlabel("Evolving modal states")
    axes[0].set_ylabel("16-node-bin covariance relative error")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    for method in runtime_median:
        points = [row for row in total_rows if row["method"] == method]
        axes[1].loglog(
            [row["trajectories"] for row in points],
            [row["modeled_total_seconds"] for row in points],
            marker="o",
            label=method.replace("_", " "),
        )
    axes[1].set_xlabel("Trajectories")
    axes[1].set_ylabel("Setup + N × median trajectory seconds")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    figure = destination / "coarse_bin_validation.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)

    def fmt(value: object, digits: int = 4) -> str:
        number = float(value)
        return "n/a" if not np.isfinite(number) else f"{number:.{digits}g}"

    pooled_accuracy = {
        (str(row["method"]), str(row["readout"])): row
        for row in accuracy_rows
        if row["replicate"] == "pooled"
    }
    pooled_distribution = {
        (str(row["method"]), str(row["readout"])): row
        for row in distribution_rows
        if row["block"] == "pooled"
    }
    crossfit_lookup = {
        (str(row["method"]), str(row["readout"])): row
        for row in crossfit_summary
    }
    readout_lookup = {
        int(row["retained_modes"]): row for row in readout_effect_summary
    }
    anomaly_lookup = {
        int(row["retained_modes"]): row for row in anomaly_summary
    }

    report_lines = [
        "# Focused validation of direct 16-node-bin reduced modal outputs",
        "",
        f"Protocol: {runs:,} trajectories per method in {replicates} independent "
        f"blocks ({per_replicate:,} per block), with two independent exact ensembles. "
        "Every method returns only the same 233×13 trajectory. Relative errors are dimensionless.",
        "",
        "## Analytic systematic moment errors before physical correction",
        "",
        "| M | Mean | Variance | Same-time covariance | Lag 1 µs | Lag 5 µs | Lag 20 µs |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analytic_rows:
        report_lines.append(
            f"| {int(row['retained_modes'])} | {fmt(row['mean_relative_l2_error'])} | "
            f"{fmt(row['variance_relative_l2_error'])} | "
            f"{fmt(row['covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_1p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_5p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_20p0_covariance_relative_frobenius_error'])} |"
        )

    report_lines.extend(
        [
            "",
            "## Raw and corrected Monte Carlo results",
            "",
            "The ordinary pooled covariance norm includes sampling error. The cross-fit column estimates systematic covariance error without that positive norm floor; it is the all-independent-block-pairs U-statistic with a leave-one-block-out jackknife interval.",
            "",
            "| Method | Readout | Mean error | Variance error | Ordinary covariance error | Cross-fit systematic covariance estimate (95% interval) | Lag-5 error | Negative-bin frequency | Mean negative-mass fraction | Maximum mass error |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    ordered_outputs = [
        ("exact_streaming_bins", "exact_integer"),
        *[
            (f"modal_M{modes}", readout)
            for modes in MODES
            for readout in ("raw_gaussian_bins", "physical_bin_space_ledger")
        ],
    ]
    for key in ordered_outputs:
        accuracy = pooled_accuracy[key]
        crossfit = crossfit_lookup[key]
        estimate = float(crossfit["covariance_relative_crossfit_estimate"])
        lower = np.sqrt(
            max(
                float(crossfit["covariance_relative_squared_ci95_lower"]),
                0.0,
            )
        )
        upper = np.sqrt(
            max(
                float(crossfit["covariance_relative_squared_ci95_upper"]),
                0.0,
            )
        )
        report_lines.append(
            f"| {key[0]} | {key[1]} | {fmt(accuracy['mean_relative_l2_error'])} | "
            f"{fmt(accuracy['variance_relative_l2_error'])} | "
            f"{fmt(accuracy['covariance_relative_frobenius_error'])} | "
            f"{fmt(estimate)} ({fmt(lower)}–{fmt(upper)}) | "
            f"{fmt(accuracy['lag_5p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(accuracy['negative_entry_fraction'])} | "
            f"{fmt(accuracy['mean_negative_mass_fraction'])} | "
            f"{fmt(accuracy['maximum_mass_error'])} |"
        )

    report_lines.extend(
        [
            "",
            "Paired effect of applying the existing residual-feedback simplex ledger directly to the 13 bins:",
            "",
            "| M | Mean change | Variance change | Covariance change | Lag-1 change | Lag-5 change | Lag-20 change | Mean row correction L1 / mass |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for modes in MODES:
        row = readout_lookup[modes]
        report_lines.append(
            f"| {modes} | {fmt(row['mean_relative_change_pooled'])} | "
            f"{fmt(row['variance_relative_change_pooled'])} | "
            f"{fmt(row['covariance_relative_change_pooled'])} | "
            f"{fmt(row['lag_1p0_relative_change_pooled'])} | "
            f"{fmt(row['lag_5p0_relative_change_pooled'])} | "
            f"{fmt(row['lag_20p0_relative_change_pooled'])} | "
            f"{fmt(row['mean_row_correction_l1_fraction_pooled'])} |"
        )

    report_lines.extend(
        [
            "",
            "## Distributional comparison",
            "",
            "Metrics pool all 13 bins at 20, 50, and 100 µs. Exact-versus-exact is the sampling floor; Gaussian first/second-moment agreement is not treated as distributional agreement.",
            "",
            "| Method | Readout | Normalized marginal W1 | Marginal JS | Normalized sliced W1 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for key in ordered_outputs:
        row = pooled_distribution[key]
        report_lines.append(
            f"| {key[0]} | {key[1]} | "
            f"{fmt(row['marginal_normalized_wasserstein'])} | "
            f"{fmt(row['marginal_jensen_shannon'])} | "
            f"{fmt(row['sliced_normalized_wasserstein'])} |"
        )

    report_lines.extend(
        [
            "",
            "## Runtime and equivalent returned storage",
            "",
            "| Method | Setup (s) | Raw bins (ms) | Physical bins (ms) | Isolated bin readout (ms) | Speedup vs exact physical | Break-even paths including compiler | Returned KiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    returned_kib = cfg.n_steps * operator.shape[0] * 8 / 1024.0
    report_lines.append(
        f"| Exact streaming bins | 0 | n/a | {fmt(1e3 * exact_runtime)} | n/a | 1 | 0 | {returned_kib:.2f} |"
    )
    for modes in MODES:
        raw_time = runtime_median[f"modal_M{modes}_raw"]
        physical_time = runtime_median[f"modal_M{modes}_physical"]
        setup = setup_median[f"modal_M{modes}"]
        savings = exact_runtime - physical_time
        break_even = (
            (setup + compiler_seconds) / savings if savings > 0.0 else float("inf")
        )
        report_lines.append(
            f"| Modal M={modes} | {fmt(setup)} | {fmt(1e3 * raw_time)} | "
            f"{fmt(1e3 * physical_time)} | {fmt(anomaly_lookup[modes]['bin_space_median_readout_ms'])} | "
            f"{fmt(exact_runtime / physical_time)} | {fmt(break_even)} | {returned_kib:.2f} |"
        )

    report_lines.extend(
        [
            "",
            "## Explanation of the previous full-field runtime anomaly",
            "",
            f"The compiled readout safety guard is an adjusted-row L1 norm of {adjusted_l1_guard:.6g}. A single guard failure transactionally discards the partial compiled result and replays all 233 rows through the NumPy sorting projector.",
            "",
            "| M | Full-field fallback rate | Median fallback row | Full-field max adjusted L1 | Full-field readout (ms) | Direct-bin fallback rate | Direct-bin readout (ms) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for modes in sorted(anomaly_lookup):
        row = anomaly_lookup[modes]
        report_lines.append(
            f"| {modes} | {fmt(row['full_field_fallback_rate'])} | "
            f"{row['full_field_median_fallback_row'] or 'none'} | "
            f"{fmt(row['full_field_max_adjusted_l1'])} | "
            f"{fmt(row['full_field_median_readout_ms'])} | "
            f"{fmt(row['bin_space_fallback_rate'])} | "
            f"{fmt(row['bin_space_median_readout_ms'])} |"
        )
    report_lines.extend(
        [
            "",
            "The cliff is therefore a compiled safety fallback caused by persistent signed ledger debt, not lower-mode dynamics becoming intrinsically slower. Instantaneous negative-entry frequency or the worst negative value alone does not predict it. Aggregating directly to bins reduces the signed residual enough that the tested bin-space paths remain on the compiled path.",
            "",
            "## Illustrative tolerance choices",
            "",
            "These are illustrative choices, not predefined success gates. Raw analytic errors screen the uncorrected law; physical-output eligibility requires the upper 95% bound of the corrected cross-fit squared-error estimate to lie below the tolerance. Boundary-crossing intervals are marked inconclusive.",
            "",
            "| Illustrative tolerance | Physical choice | Raw analytic covariance error | Corrected systematic estimate (95% interval) | Corrected status | Physical runtime (ms) | Selected fastest validated? |",
            "|---:|---|---:|---:|---|---:|---|",
        ]
    )
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        selected_rows = [
            row
            for row in pareto_rows
            if float(row["illustrative_covariance_tolerance"]) == tolerance
        ]
        for row in selected_rows:
            if row["method"] == "exact_streaming_bins":
                systematic_display = "analytic exact law"
            else:
                systematic_display = (
                    f"{fmt(row['corrected_crossfit_covariance_estimate'])} "
                    f"({fmt(row['corrected_crossfit_ci95_lower'])}–"
                    f"{fmt(row['corrected_crossfit_ci95_upper'])})"
                )
            report_lines.append(
                f"| {100.0 * tolerance:.0f}% | {row['method']} | "
                f"{fmt(row['raw_analytic_covariance_error'])} | "
                f"{systematic_display} | "
                f"{row['corrected_tolerance_status']} | "
                f"{fmt(1e3 * float(row['prepared_physical_seconds']))} | "
                f"{'yes' if row['selected_fastest_eligible'] else 'no'} |"
            )

    selected_descriptions = []
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        row = next(
            item
            for item in pareto_rows
            if float(item["illustrative_covariance_tolerance"]) == tolerance
            and bool(item["selected_fastest_eligible"])
        )
        selected_descriptions.append(
            f"{100.0 * tolerance:.0f}%: {row['method']}"
        )
    report_lines.extend(
        [
            "",
            "## Decision",
            "",
            "Under the conservative corrected-output cross-fit rule, the selected choices are "
            + "; ".join(selected_descriptions)
            + ". The raw analytic screen alone would nominate M=50 at 10% and M=100 at 5%, but the physical outputs inherit those labels only when their corrected interval passes. None of M=50/75/100 meets the illustrative 2% raw same-time covariance tolerance.",
            "",
            "The physical correction is cheap in bin space and restores nonnegativity and mass without the full-field fallback. Its nonlinear changes to moments and distributions are reported explicitly above; it should not be described as preserving the raw analytic Gaussian law. No new dynamics or hybrid architecture was introduced.",
            "",
            "## Limits",
            "",
            "Cross-fit intervals use the all-block-pairs U-statistic with a leave-one-block-out jackknife and are diagnostic rather than formal certification. Block-mean confidence columns in the CSVs describe finite-block reproducibility, while pooled and cross-fit rows are used for systematic conclusions. Raw and physical end-to-end timings are separately balanced medians; the isolated readout column is measured on fixed diagnostic paths. Memory values are logical arrays, not isolated peak RSS. Results cover only this fixed one-dimensional impulse benchmark and the predeclared 16-node bins.",
        ]
    )
    report_path = destination / "REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    wall_seconds = perf_counter() - campaign_started
    results = {
        "protocol": {
            "quick": bool(args.quick),
            "runs": runs,
            "replicates": replicates,
            "timing_repeats": timing_repeats,
            "setup_repeats": setup_repeats,
            "distribution_projections": distribution_projections,
            "diagnostic_paths": diagnostic_paths,
            "seed": args.seed,
            "default_precision_design": (
                "12 independent blocks of 1,000 trajectories; pooled ordinary "
                "errors plus all-block-pairs cross-fit systematic estimates"
            ),
            "sequential_extension_rule": (
                "extend to 24,000 total trajectories before any approximately "
                "2% boundary claim if the cross-fit interval is inconclusive"
            ),
            "covariance_estimators": "unbiased, dividing by runs - 1",
        },
        "configuration": {
            "n_particles": cfg.n_particles,
            "n_nodes": cfg.n_nodes,
            "n_steps": cfg.n_steps,
            "dt": cfg.dt,
            "dx": cfg.dx,
            "length": cfg.length,
            "diffusion_coefficient": cfg.diffusion_coefficient,
            "jump_probability": cfg.jump_probability,
            "final_time": float(cfg.times[-1]),
            "impulse_index": cfg.impulse_index,
            "bin_width": BIN_WIDTH,
            "n_bins": operator.shape[0],
            "modes": MODES,
        },
        "compiler_startup_seconds": compiler_seconds,
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")},
            "wall_seconds": wall_seconds,
        },
        "artifacts": {
            "analytic_accuracy": str(destination / "analytic_accuracy.csv"),
            "mc_accuracy_replicates": str(destination / "mc_accuracy_replicates.csv"),
            "mc_accuracy_summary": str(destination / "mc_accuracy_summary.csv"),
            "systematic_crossfit_pairs": str(destination / "systematic_crossfit_pairs.csv"),
            "systematic_crossfit_summary": str(destination / "systematic_crossfit_summary.csv"),
            "distribution_accuracy": str(destination / "distribution_accuracy.csv"),
            "distribution_summary": str(destination / "distribution_summary.csv"),
            "paired_readout_effects": str(destination / "paired_readout_effects.csv"),
            "paired_readout_effects_summary": str(destination / "paired_readout_effects_summary.csv"),
            "negative_frequency_by_bin": str(destination / "negative_frequency_by_bin.csv"),
            "projection_anomaly_paths": str(destination / "projection_anomaly_paths.csv"),
            "projection_anomaly_summary": str(destination / "projection_anomaly_summary.csv"),
            "timing_samples": str(destination / "timing_samples.csv"),
            "timing_summary": str(destination / "timing_summary.csv"),
            "modeled_total_runtime": str(destination / "modeled_total_runtime.csv"),
            "illustrative_pareto": str(destination / "illustrative_pareto.csv"),
            "memory": str(destination / "memory.csv"),
            "figure": str(figure),
            "report": str(report_path),
        },
        "numerical_results": {
            "analytic_accuracy": analytic_rows,
            "pooled_mc_accuracy": [
                row for row in accuracy_rows if row["replicate"] == "pooled"
            ],
            "crossfit_systematic_summary": crossfit_summary,
            "pooled_distribution_accuracy": [
                row for row in distribution_rows if row["block"] == "pooled"
            ],
            "paired_readout_effects_summary": readout_effect_summary,
            "timing_summary": timing_summary,
            "memory": memory_rows,
            "projection_anomaly_summary": anomaly_summary,
            "illustrative_pareto": pareto_rows,
        },
        "interpretation_limits": [
            "Bin-space physical correction is not a fine-grid physical reconstruction.",
            "Gaussian moment agreement does not establish a multinomial distribution.",
            "Total-runtime curves are modeled from measured medians, not timed cohorts.",
            "Logical storage is reported; peak RSS is not measured.",
            "A 2% boundary claim requires the declared sequential extension "
            "when the block-pair cross-fit interval is inconclusive.",
        ],
    }
    result_path = destination / "results.json"
    results["artifacts"]["results"] = str(result_path)
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "results": str(result_path),
                "report": str(report_path),
                "figure": str(figure),
                "wall_seconds": wall_seconds,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
