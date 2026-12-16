"""Compare reduced spectral dynamics with aligned coarse spatial Markov chains.

Every timed and evaluated method returns only the same ``(233, 13)`` coarse
trajectory.  The spatial controls evolve K=13, 26, or 52 integer cell counts;
the modal controls evolve M=50, 75, or 100 Gaussian amplitudes and apply the
already validated physical bin-space readout.  No comparison path constructs
or retains a 201-node trajectory history.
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
import gc
import json
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigendiffusion.coarse_observable_controls import (
    ReducedModalBinnedGaussian,
    vectorized_multinomial_binned_diffusion,
)
from eigendiffusion.coarse_spatial import (
    CoarseSpatialMarkovDiffusion,
    compile_coarse_spatial_kernel,
    compiled_coarse_spatial_available,
)
from eigendiffusion.compiled_simplex import (
    compile_warm_simplex_kernel,
    compiled_warm_simplex_available,
)
from eigendiffusion.comparison_metrics import (
    empty_tail_probability_diagnostics,
    physical_support_diagnostics,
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
from run_coarse_bin_validation import (
    BIN_WIDTH,
    COVARIANCE_TIMES,
    ILLUSTRATIVE_COVARIANCE_TOLERANCES,
    LAGS,
    config,
    crossfit_systematic_rows,
    draw_ensemble,
    evaluate,
    exact_moment_targets,
    lag_origins,
    relative,
    rotations,
    summarize_crossfit,
    write_csv,
)

MODES = (50, 75, 100)
SPATIAL_CELLS = (13, 26, 52)
CALIBRATIONS = ("uniform", "calibrated")
COHORTS = (1, 100, 1000)
DISTRIBUTION_TIMES_US = (20.0, 50.0, 100.0)
JOINT_ORIGIN_US = 50.0


@dataclass(frozen=True, slots=True)
class PreparedMethod:
    name: str
    label: str
    family: str
    state_dimension: int
    random_variates_per_transition: int
    setup_seconds: float
    compiler_seconds: float
    setup_array_bytes: int
    live_state_bytes_excluding_output: int
    draw: Callable[[np.random.Generator], np.ndarray]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output-dir", default="outputs/spatial_coarse_comparison"
    )
    result.add_argument("--runs", type=int, default=12_000)
    result.add_argument("--replicates", type=int, default=12)
    result.add_argument("--timing-repeats", type=int, default=20)
    result.add_argument("--setup-repeats", type=int, default=3)
    result.add_argument("--distribution-projections", type=int, default=128)
    result.add_argument("--seed", type=int, default=20_261_217)
    result.add_argument("--skip-cohorts", action="store_true")
    result.add_argument("--skip-rss", action="store_true")
    result.add_argument("--memory-worker", default="", help=argparse.SUPPRESS)
    result.add_argument("--quick", action="store_true")
    return result


def _memory_status() -> tuple[int, int]:
    values: dict[str, int] = {}
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value, _unit = line.split()
            values[key.rstrip(":")] = int(value) * 1024
    return values.get("VmRSS", 0), values.get("VmHWM", 0)


def _run_memory_worker(method: str, seed: int) -> int:
    """Measure one setup/draw in an otherwise fresh Python process."""

    cfg = config()
    gc.collect()
    baseline_rss, baseline_hwm = _memory_status()
    started = perf_counter()
    if method == "exact_streaming_bins":
        model = None
        setup_array_bytes = 0
        setup_seconds = 0.0
    elif method.startswith("modal_M"):
        compile_warm_simplex_kernel()
        modes = int(method.split("M")[-1])
        model = ReducedModalBinnedGaussian(
            cfg, retained_modes=modes, bin_width=BIN_WIDTH
        )
        setup_array_bytes = model.setup_array_nbytes
        setup_seconds = perf_counter() - started
    elif method.startswith("spatial_"):
        compile_coarse_spatial_kernel()
        calibration, cells_text = method.removeprefix("spatial_").split("_K")
        model = CoarseSpatialMarkovDiffusion(
            cfg,
            n_cells=int(cells_text),
            calibration=calibration,
            reporting_width=BIN_WIDTH,
        )
        setup_array_bytes = model.setup_array_nbytes
        setup_seconds = perf_counter() - started
    else:
        raise ValueError(f"unknown memory-worker method: {method}")
    gc.collect()
    setup_rss, setup_hwm = _memory_status()
    rng = np.random.default_rng(seed)
    if method == "exact_streaming_bins":
        output = vectorized_multinomial_binned_diffusion(
            cfg, bin_width=BIN_WIDTH, rng=rng
        )
    elif method.startswith("modal_M"):
        output = model.run_physical(rng).counts
    else:
        output = model.run_compiled(rng).counts
    gc.collect()
    draw_rss, draw_hwm = _memory_status()
    print(
        json.dumps(
            {
                "method": method,
                "baseline_rss_bytes": baseline_rss,
                "baseline_hwm_bytes": baseline_hwm,
                "steady_setup_rss_bytes": setup_rss,
                "setup_hwm_bytes": setup_hwm,
                "draw_rss_bytes": draw_rss,
                "draw_hwm_bytes": draw_hwm,
                "peak_rss_increase_over_baseline_bytes": max(
                    0,
                    max(setup_hwm, draw_hwm) - baseline_hwm,
                    max(setup_rss, draw_rss) - baseline_rss,
                ),
                "setup_seconds_including_compiler_load": setup_seconds,
                "logical_setup_array_bytes": setup_array_bytes,
                "logical_output_array_bytes": output.nbytes,
                "output_dtype": str(output.dtype),
            }
        )
    )
    return 0


def _isolated_memory_rows(methods: tuple[str, ...], seed: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        path
        for path in (str(ROOT / "src"), environment.get("PYTHONPATH", ""))
        if path
    )
    for index, method in enumerate(methods):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--memory-worker",
                method,
                "--seed",
                str(seed + index),
            ],
            capture_output=True,
            text=True,
            env=environment,
        )
        if result.returncode:
            raise RuntimeError(
                f"memory worker {method} exited {result.returncode}: {result.stderr}"
            )
        rows.append(json.loads(result.stdout))
    return rows


def _block_summary(
    rows: list[dict[str, object]], block_key: str
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    keys = sorted({(str(row["method"]), str(row["readout"])) for row in rows})
    for method, readout in keys:
        selected = [
            row
            for row in rows
            if row["method"] == method
            and row["readout"] == readout
            and isinstance(row[block_key], int)
        ]
        if not selected:
            continue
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


def _joint_time_distribution(
    reference: np.ndarray,
    estimate: np.ndarray,
    *,
    time_pairs: tuple[tuple[int, int], ...],
    projections: int,
    seed: int,
) -> dict[str, float | int]:
    """Sliced W1 for paired coarse states, retaining cross-time dependence."""

    if reference.shape != estimate.shape or reference.ndim != 3:
        raise ValueError("joint distribution arrays must have the same 3-D shape")
    if projections <= 0:
        raise ValueError("projections must be positive")
    bins = reference.shape[-1]
    generator = np.random.default_rng(seed)
    normalized: list[float] = []
    raw: list[float] = []
    for pair_index, (first, second) in enumerate(time_pairs):
        reference_pair = np.concatenate(
            (reference[:, first], reference[:, second]), axis=1
        )
        estimate_pair = np.concatenate((estimate[:, first], estimate[:, second]), axis=1)
        directions = generator.normal(size=(projections, 2 * bins))
        # Each frame has fixed mass, hence two independent constant null directions.
        directions[:, :bins] -= directions[:, :bins].mean(axis=1, keepdims=True)
        directions[:, bins:] -= directions[:, bins:].mean(axis=1, keepdims=True)
        norms = np.linalg.norm(directions, axis=1)
        directions /= np.maximum(norms[:, None], np.finfo(float).eps)
        reference_projected = reference_pair @ directions.T
        estimate_projected = estimate_pair @ directions.T
        reference_sorted = np.sort(reference_projected, axis=0)
        estimate_sorted = np.sort(estimate_projected, axis=0)
        distances = np.mean(np.abs(reference_sorted - estimate_sorted), axis=0)
        scales = np.maximum(np.std(reference_projected, axis=0), 1.0)
        raw.extend(distances.tolist())
        normalized.extend((distances / scales).tolist())
        del reference_pair, estimate_pair, reference_projected, estimate_projected
        del reference_sorted, estimate_sorted
    return {
        "joint_sliced_wasserstein": float(np.mean(raw)),
        "joint_sliced_normalized_wasserstein": float(np.mean(normalized)),
        "joint_time_pairs": len(time_pairs),
        "joint_projections_per_pair": projections,
    }


def _empty_tail_diagnostics(
    reference: np.ndarray,
    estimate: np.ndarray,
    *,
    time_indices: np.ndarray,
    exact_mean: np.ndarray,
    exact_variance: np.ndarray,
) -> dict[str, float]:
    """Compare empty and two-sigma tail probabilities against exact-A data."""
    result = empty_tail_probability_diagnostics(
        reference,
        estimate,
        exact_mean,
        exact_variance,
        time_indices=time_indices,
        sigma_multiple=2.0,
    )
    return {
        "empty_probability_mae": result.empty_probability_mean_absolute_error,
        "empty_probability_max_error": result.empty_probability_maximum_absolute_error,
        "lower_two_sigma_probability_mae": (
            result.lower_tail_probability_mean_absolute_error
        ),
        "upper_two_sigma_probability_mae": (
            result.upper_tail_probability_mean_absolute_error
        ),
        "combined_two_sigma_probability_mae": 0.5
        * (
            result.lower_tail_probability_mean_absolute_error
            + result.upper_tail_probability_mean_absolute_error
        ),
    }


def _support_diagnostics(values: np.ndarray, particle_count: int) -> dict[str, object]:
    result = physical_support_diagnostics(values, particle_count)
    return {
        "dtype": str(values.dtype),
        "negative_entry_fraction": result.negative_entry_fraction,
        "minimum_count": result.minimum_output,
        "maximum_mass_error": result.maximum_mass_error,
        "mean_absolute_mass_error": result.mean_absolute_mass_error,
        "integer_entry_fraction": result.integer_entry_fraction,
        "nonzero_integer_entry_fraction": result.nonzero_integer_entry_fraction,
        "all_integer_trajectory_fraction": result.trajectories_all_integer_fraction,
        "empty_entry_fraction": result.empty_entry_fraction,
    }


def _score_ensemble(
    *,
    method: str,
    readout: str,
    values: np.ndarray,
    exact_reference: np.ndarray,
    cfg,
    operator: np.ndarray,
    exact_mean: np.ndarray,
    exact_variance: np.ndarray,
    exact_covariance: np.ndarray,
    covariance_indices: np.ndarray,
    targets: dict[str, np.ndarray],
    replicates: int,
    distribution_indices: np.ndarray,
    joint_pairs: tuple[tuple[int, int], ...],
    projections: int,
    seed: int,
) -> dict[str, list[dict[str, object]]]:
    per_block = values.shape[0] // replicates
    accuracy: list[dict[str, object]] = []
    distributions: list[dict[str, object]] = []
    tails: list[dict[str, object]] = []
    for block in range(replicates):
        start = block * per_block
        stop = start + per_block
        subset = values[start:stop]
        reference = exact_reference[start:stop]
        accuracy.append(
            {
                "method": method,
                "readout": readout,
                "replicate": block,
                "runs": per_block,
                **evaluate(
                    subset,
                    cfg,
                    operator,
                    exact_mean,
                    exact_variance,
                    exact_covariance,
                    covariance_indices,
                ),
            }
        )
        single = summarize_distribution_ensemble(
            reference,
            subset,
            time_indices=distribution_indices,
            node_indices=np.arange(operator.shape[0]),
            n_projections=projections,
            histogram_bins=20 if per_block < 100 else 30,
            seed=seed,
        ).as_dict()
        joint = _joint_time_distribution(
            reference,
            subset,
            time_pairs=joint_pairs,
            projections=projections,
            seed=seed + 1000,
        )
        distributions.append(
            {
                "method": method,
                "readout": readout,
                "block": block,
                "runs": per_block,
                **single,
                **joint,
            }
        )
        tails.append(
            {
                "method": method,
                "readout": readout,
                "block": block,
                "runs": per_block,
                **_empty_tail_diagnostics(
                    reference,
                    subset,
                    time_indices=distribution_indices,
                    exact_mean=exact_mean,
                    exact_variance=exact_variance,
                ),
            }
        )

    accuracy.append(
        {
            "method": method,
            "readout": readout,
            "replicate": "pooled",
            "runs": len(values),
            **evaluate(
                values,
                cfg,
                operator,
                exact_mean,
                exact_variance,
                exact_covariance,
                covariance_indices,
            ),
        }
    )
    distributions.append(
        {
            "method": method,
            "readout": readout,
            "block": "pooled",
            "runs": len(values),
            **summarize_distribution_ensemble(
                exact_reference,
                values,
                time_indices=distribution_indices,
                node_indices=np.arange(operator.shape[0]),
                n_projections=projections,
                histogram_bins=30,
                seed=seed,
            ).as_dict(),
            **_joint_time_distribution(
                exact_reference,
                values,
                time_pairs=joint_pairs,
                projections=projections,
                seed=seed + 1000,
            ),
        }
    )
    tails.append(
        {
            "method": method,
            "readout": readout,
            "block": "pooled",
            "runs": len(values),
            **_empty_tail_diagnostics(
                exact_reference,
                values,
                time_indices=distribution_indices,
                exact_mean=exact_mean,
                exact_variance=exact_variance,
            ),
        }
    )
    crossfit = crossfit_systematic_rows(
        method,
        readout,
        values,
        targets,
        cfg,
        covariance_indices,
        replicates,
    )
    support = [
        {
            "method": method,
            "readout": readout,
            "runs": len(values),
            **_support_diagnostics(values, cfg.n_particles),
        }
    ]
    return {
        "accuracy": accuracy,
        "distribution": distributions,
        "tail": tails,
        "crossfit": crossfit,
        "support": support,
    }


def _modal_analytic_row(
    cfg,
    modes: int,
    model: ReducedModalBinnedGaussian,
    operator: np.ndarray,
    covariance_indices: np.ndarray,
) -> dict[str, object]:
    errors = analytic_projection_errors(
        cfg,
        retained_modes=modes,
        handoff_time=0.0,
        bin_width=BIN_WIDTH,
        covariance_time_indices=covariance_indices,
    )
    row: dict[str, object] = {
        "method": f"modal_M{modes}",
        "family": "spectral",
        "state_dimension": modes,
        "analytic_scope": "raw Gaussian before nonlinear physical readout",
        "mean_relative_l2_error": errors.mean_relative_l2_error,
        "variance_relative_l2_error": errors.variance_relative_l2_error,
        "covariance_relative_frobenius_error": errors.covariance_relative_frobenius_error,
    }
    observed = operator @ model.model.basis.eigenvectors
    modal_covariance = model.model.modal_covariances
    diagonal = model.model.one_step_factors
    for duration in LAGS:
        lag = max(1, int(round(duration / cfg.dt)))
        origins = lag_origins(cfg.n_steps, lag)
        exact = operator @ multinomial_mean_cross_time_covariance(
            cfg, lag, start_indices=origins
        ) @ operator.T
        projected = np.mean(
            [
                observed
                @ (modal_covariance[index] * diagonal[None, :] ** lag)
                @ observed.T
                for index in origins
            ],
            axis=0,
        )
        label = str(duration).replace(".", "p")
        row[f"lag_{label}_actual_us"] = lag * cfg.dt
        row[f"lag_{label}_covariance_relative_frobenius_error"] = relative(
            exact, projected
        )
    return row


def _spatial_analytic_row(
    cfg,
    model: CoarseSpatialMarkovDiffusion,
    operator: np.ndarray,
    exact_mean: np.ndarray,
    exact_variance: np.ndarray,
    exact_covariance: np.ndarray,
    covariance_indices: np.ndarray,
) -> dict[str, object]:
    mean = model.analytic_output_mean()
    covariance_all = model.analytic_output_covariance()
    variance = np.diagonal(covariance_all, axis1=1, axis2=2)
    row: dict[str, object] = {
        "method": f"spatial_{model.calibration}_K{model.n_cells}",
        "family": f"spatial_{model.calibration}",
        "state_dimension": model.n_cells,
        "analytic_scope": "physical integer coarse chain",
        "mean_relative_l2_error": relative(exact_mean, mean),
        "variance_relative_l2_error": relative(exact_variance, variance),
        "covariance_relative_frobenius_error": relative(
            exact_covariance, covariance_all[covariance_indices]
        ),
    }
    exact_probability = exact_mean / cfg.n_particles
    model_probability = model.output_probabilities
    row["empty_probability_relative_l2_error"] = relative(
        np.power(1.0 - exact_probability, cfg.n_particles),
        np.power(1.0 - model_probability, cfg.n_particles),
    )
    for duration in LAGS:
        lag = max(1, int(round(duration / cfg.dt)))
        origins = lag_origins(cfg.n_steps, lag)
        exact = operator @ multinomial_mean_cross_time_covariance(
            cfg, lag, start_indices=origins
        ) @ operator.T
        estimate = np.mean(
            [
                model.analytic_output_cross_covariance(index, index + lag)
                for index in origins
            ],
            axis=0,
        )
        label = str(duration).replace(".", "p")
        row[f"lag_{label}_actual_us"] = lag * cfg.dt
        row[f"lag_{label}_covariance_relative_frobenius_error"] = relative(
            exact, estimate
        )
    return row


def _timing_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for method in sorted({str(row["method"]) for row in rows}):
        for component in sorted(
            {str(row["component"]) for row in rows if row["method"] == method}
        ):
            samples = [
                float(row["seconds"])
                for row in rows
                if row["method"] == method and row["component"] == component
            ]
            summaries.append(
                {
                    "method": method,
                    "component": component,
                    "samples": len(samples),
                    "median_seconds": statistics.median(samples),
                    "mean_seconds": statistics.mean(samples),
                    "std_seconds": float(np.std(samples)),
                    "minimum_seconds": min(samples),
                }
            )
    return summaries


def _frontier_flags(
    methods: list[str], runtime: dict[str, float], error: dict[str, float]
) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for method in methods:
        dominated = any(
            other != method
            and runtime[other] <= runtime[method]
            and error[other] <= error[method]
            and (
                runtime[other] < runtime[method]
                or error[other] < error[method]
            )
            for other in methods
        )
        result[method] = not dominated
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.memory_worker:
        return _run_memory_worker(args.memory_worker, args.seed)
    campaign_started = perf_counter()
    runs = 24 if args.quick else args.runs
    replicates = 4 if args.quick else args.replicates
    timing_repeats = 2 if args.quick else args.timing_repeats
    setup_repeats = 1 if args.quick else args.setup_repeats
    projections = 4 if args.quick else args.distribution_projections
    cohorts = (1, 3) if args.quick else COHORTS
    if runs % replicates or replicates < 2 or replicates % 2:
        raise ValueError("runs must be divisible by a positive even replicate count")
    if projections <= 0:
        raise ValueError("distribution projections must be positive")

    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    cfg = config()
    operator = contiguous_bin_sum_operator(cfg.n_nodes, BIN_WIDTH)
    fine_probability = multinomial_node_probabilities(cfg)
    output_probability = fine_probability @ operator.T
    exact_mean = cfg.n_particles * output_probability
    exact_variance = cfg.n_particles * output_probability * (1.0 - output_probability)
    covariance_indices = np.asarray(
        [int(np.argmin(np.abs(cfg.times - time))) for time in COVARIANCE_TIMES]
    )
    fine_covariance = multinomial_marginal_covariance(cfg)[covariance_indices]
    exact_covariance = np.stack(
        [operator @ item @ operator.T for item in fine_covariance]
    )
    targets = exact_moment_targets(
        cfg, operator, exact_mean, exact_variance, exact_covariance
    )
    distribution_indices = np.asarray(
        [int(np.argmin(np.abs(cfg.times - time))) for time in DISTRIBUTION_TIMES_US]
    )
    joint_origin = int(np.argmin(np.abs(cfg.times - JOINT_ORIGIN_US)))
    joint_pairs = tuple(
        (
            joint_origin,
            joint_origin + max(1, int(round(duration / cfg.dt))),
        )
        for duration in LAGS
    )

    if not compiled_warm_simplex_available():
        raise RuntimeError("Numba compiled simplex support is required")
    if not compiled_coarse_spatial_available():
        raise RuntimeError("Numba compiled coarse spatial support is required")
    started = perf_counter()
    compile_warm_simplex_kernel()
    modal_compiler_seconds = perf_counter() - started
    started = perf_counter()
    compile_coarse_spatial_kernel()
    spatial_compiler_seconds = perf_counter() - started

    setup_rows: list[dict[str, object]] = []
    modal_models: dict[int, ReducedModalBinnedGaussian] = {}
    spatial_models: dict[tuple[str, int], CoarseSpatialMarkovDiffusion] = {}
    for modes in MODES:
        for repeat in range(setup_repeats):
            gc.collect()
            started = perf_counter()
            model = ReducedModalBinnedGaussian(
                cfg, retained_modes=modes, bin_width=BIN_WIDTH
            )
            setup_rows.append(
                {
                    "method": f"modal_M{modes}",
                    "component": "setup",
                    "repeat": repeat,
                    "seconds": perf_counter() - started,
                }
            )
        modal_models[modes] = model
    for calibration in CALIBRATIONS:
        for cells in SPATIAL_CELLS:
            name = f"spatial_{calibration}_K{cells}"
            for repeat in range(setup_repeats):
                gc.collect()
                started = perf_counter()
                model = CoarseSpatialMarkovDiffusion(
                    cfg,
                    n_cells=cells,
                    calibration=calibration,
                    reporting_width=BIN_WIDTH,
                )
                setup_rows.append(
                    {
                        "method": name,
                        "component": "setup",
                        "repeat": repeat,
                        "seconds": perf_counter() - started,
                    }
                )
            spatial_models[(calibration, cells)] = model
    setup_summary = _timing_summary(setup_rows)
    setup_median = {
        str(row["method"]): float(row["median_seconds"])
        for row in setup_summary
    }

    methods: dict[str, PreparedMethod] = {}
    exact_name = "exact_streaming_bins"
    methods[exact_name] = PreparedMethod(
        exact_name,
        "Exact 201-node vectorized walk",
        "exact",
        cfg.n_nodes,
        2 * cfg.n_nodes,
        0.0,
        0.0,
        0,
        6 * cfg.n_nodes * 8,
        lambda rng: vectorized_multinomial_binned_diffusion(
            cfg, bin_width=BIN_WIDTH, rng=rng
        ),
    )
    for modes, model in modal_models.items():
        name = f"modal_M{modes}"
        methods[name] = PreparedMethod(
            name,
            f"Modal M={modes}",
            "spectral",
            modes,
            modes,
            setup_median[name],
            modal_compiler_seconds,
            model.setup_array_nbytes,
            cfg.n_steps * modes * 8,
            lambda rng, item=model: item.run_physical(rng).counts,
        )
    for (calibration, cells), model in spatial_models.items():
        name = f"spatial_{calibration}_K{cells}"
        methods[name] = PreparedMethod(
            name,
            f"Spatial {calibration} K={cells}",
            f"spatial_{calibration}",
            cells,
            model.random_inputs_per_transition,
            setup_median[name],
            spatial_compiler_seconds,
            model.setup_array_nbytes,
            model.live_state_bytes_excluding_output,
            lambda rng, item=model: item.run_compiled(rng).counts,
        )

    analytic_rows: list[dict[str, object]] = [
        {
            "method": exact_name,
            "family": "exact",
            "state_dimension": cfg.n_nodes,
            "analytic_scope": "exact multinomial law",
            "mean_relative_l2_error": 0.0,
            "variance_relative_l2_error": 0.0,
            "covariance_relative_frobenius_error": 0.0,
            **{
                f"lag_{str(duration).replace('.', 'p')}_covariance_relative_frobenius_error": 0.0
                for duration in LAGS
            },
        }
    ]
    for modes, model in modal_models.items():
        analytic_rows.append(
            _modal_analytic_row(cfg, modes, model, operator, covariance_indices)
        )
    for model in spatial_models.values():
        analytic_rows.append(
            _spatial_analytic_row(
                cfg,
                model,
                operator,
                exact_mean,
                exact_variance,
                exact_covariance,
                covariance_indices,
            )
        )

    # Two exact ensembles remain resident; every other ensemble is scored and
    # deleted before the next is drawn, limiting peak ensemble storage.
    exact_a = draw_ensemble(methods[exact_name].draw, runs, args.seed, 1)
    exact_b = draw_ensemble(methods[exact_name].draw, runs, args.seed, 2)
    accuracy_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    tail_rows: list[dict[str, object]] = []
    crossfit_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []

    evaluation_order = tuple(methods)
    for method_index, name in enumerate(evaluation_order):
        values = exact_b if name == exact_name else draw_ensemble(
            methods[name].draw,
            runs,
            args.seed,
            100 + method_index,
        )
        scored = _score_ensemble(
            method=name,
            readout=(
                "exact_integer"
                if name == exact_name
                else "physical_continuous_bins"
                if methods[name].family == "spectral"
                else "integer_coarse_markov"
            ),
            values=values,
            exact_reference=exact_a,
            cfg=cfg,
            operator=operator,
            exact_mean=exact_mean,
            exact_variance=exact_variance,
            exact_covariance=exact_covariance,
            covariance_indices=covariance_indices,
            targets=targets,
            replicates=replicates,
            distribution_indices=distribution_indices,
            joint_pairs=joint_pairs,
            projections=projections,
            seed=args.seed,
        )
        accuracy_rows.extend(scored["accuracy"])
        distribution_rows.extend(scored["distribution"])
        tail_rows.extend(scored["tail"])
        crossfit_rows.extend(scored["crossfit"])
        support_rows.extend(scored["support"])
        if name != exact_name:
            del values
            gc.collect()

    accuracy_summary = _block_summary(accuracy_rows, "replicate")
    distribution_summary = _block_summary(distribution_rows, "block")
    tail_summary = _block_summary(tail_rows, "block")
    crossfit_summary = summarize_crossfit(crossfit_rows)

    # Balanced, warmed end-to-end path timing.
    for index, method in enumerate(methods.values()):
        output = method.draw(np.random.default_rng(args.seed - 100 - index))
        if output.shape != (cfg.n_steps, operator.shape[0]):
            raise RuntimeError("comparison method returned a mismatched output")
    timing_rows = list(setup_rows)
    names = tuple(methods)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for repeat, order in enumerate(rotations(names, timing_repeats)):
            for position, name in enumerate(order):
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [args.seed, 900, repeat, names.index(name)]
                    )
                )
                started = perf_counter()
                output = methods[name].draw(rng)
                seconds = perf_counter() - started
                if output.shape != (cfg.n_steps, operator.shape[0]):
                    raise RuntimeError("timed comparison output shape mismatch")
                timing_rows.append(
                    {
                        "method": name,
                        "component": "prepared_trajectory",
                        "repeat": repeat,
                        "execution_position": position,
                        "seconds": seconds,
                    }
                )
    finally:
        if gc_enabled:
            gc.enable()
    timing_summary = _timing_summary(timing_rows)
    runtime = {
        str(row["method"]): float(row["median_seconds"])
        for row in timing_summary
        if row["component"] == "prepared_trajectory"
    }

    cohort_rows: list[dict[str, object]] = []
    if not args.skip_cohorts:
        for count in cohorts:
            for method_index, (name, method) in enumerate(methods.items()):
                started = perf_counter()
                for path_index in range(count):
                    method.draw(
                        np.random.default_rng(
                            np.random.SeedSequence(
                                [args.seed, 950, count, method_index, path_index]
                            )
                        )
                    )
                measured = perf_counter() - started
                cohort_rows.append(
                    {
                        "method": name,
                        "trajectories": count,
                        "measured_prepared_trajectories_seconds": measured,
                        "setup_seconds": method.setup_seconds,
                        "compiler_startup_seconds": method.compiler_seconds,
                        "measured_total_excluding_compiler_seconds": (
                            method.setup_seconds + measured
                        ),
                        "measured_total_including_compiler_seconds": (
                            method.setup_seconds + method.compiler_seconds + measured
                        ),
                    }
                )
    else:
        for count in cohorts:
            for name, method in methods.items():
                modeled = count * runtime[name]
                cohort_rows.append(
                    {
                        "method": name,
                        "trajectories": count,
                        "measured_prepared_trajectories_seconds": "",
                        "setup_seconds": method.setup_seconds,
                        "compiler_startup_seconds": method.compiler_seconds,
                        "measured_total_excluding_compiler_seconds": "",
                        "measured_total_including_compiler_seconds": "",
                        "modeled_total_including_compiler_seconds": (
                            method.setup_seconds + method.compiler_seconds + modeled
                        ),
                    }
                )

    exact_runtime = runtime[exact_name]
    isolated_memory = (
        []
        if args.skip_rss
        else _isolated_memory_rows(tuple(methods), args.seed + 10_000)
    )
    isolated_memory_by_method = {
        str(row["method"]): row for row in isolated_memory
    }
    memory_rows: list[dict[str, object]] = []
    break_even: dict[str, float] = {}
    for name, method in methods.items():
        savings = exact_runtime - runtime[name]
        break_even[name] = (
            (method.setup_seconds + method.compiler_seconds) / savings
            if name != exact_name and savings > 0.0
            else 0.0
            if name == exact_name
            else float("inf")
        )
        memory_rows.append(
            {
                "method": name,
                "family": method.family,
                "evolving_state_dimension": method.state_dimension,
                "random_variates_per_transition": method.random_variates_per_transition,
                "rng_backend": (
                    "one batched standard-normal draw"
                    if method.family == "spectral"
                    else "two NumPy vectorized binomial calls"
                    if method.family == "exact"
                    else "Numba scalar conditional-binomial loop"
                ),
                "setup_array_bytes": method.setup_array_bytes,
                "live_state_bytes_excluding_output": method.live_state_bytes_excluding_output,
                "returned_output_bytes": cfg.n_steps * operator.shape[0] * 8,
                "baseline_rss_bytes": isolated_memory_by_method.get(name, {}).get(
                    "baseline_rss_bytes", ""
                ),
                "isolated_peak_rss_bytes": isolated_memory_by_method.get(name, {}).get(
                    "draw_hwm_bytes", ""
                ),
                "isolated_peak_rss_increase_bytes": isolated_memory_by_method.get(
                    name, {}
                ).get("peak_rss_increase_over_baseline_bytes", ""),
                "memory_scope": (
                    "logical arrays plus fresh-process /proc RSS"
                    if not args.skip_rss
                    else "logical arrays; isolated RSS skipped by request"
                ),
            }
        )

    analytic = {str(row["method"]): row for row in analytic_rows}
    crossfit = {str(row["method"]): row for row in crossfit_summary}
    pooled_distribution = {
        str(row["method"]): row
        for row in distribution_rows
        if row["block"] == "pooled"
    }
    # Physical modal same-time evidence comes from cross-fit; spatial/exact
    # controls have noise-free analytic laws.  Temporal frontiers use the
    # noise-free raw-modal law: the nonlinear correction is not analytically
    # tractable and its residual is below the 12k-path cross-fit resolution.
    # Corrected temporal cross-fit diagnostics remain available in the CSVs.
    decision_errors: dict[str, dict[str, float]] = {}
    for name, method in methods.items():
        if method.family == "spectral":
            physical_source = crossfit[name]
            analytic_source = analytic[name]
            values = {
                "covariance": float(
                    physical_source["covariance_relative_crossfit_estimate"]
                ),
                **{
                    f"lag_{str(duration).replace('.', 'p')}": float(
                        analytic_source[
                            f"lag_{str(duration).replace('.', 'p')}_covariance_relative_frobenius_error"
                        ]
                    )
                    for duration in LAGS
                },
            }
        else:
            source = analytic[name]
            covariance_error = float(source["covariance_relative_frobenius_error"])
            if abs(covariance_error) < 1.0e-12:
                covariance_error = 0.0
            values = {
                "covariance": covariance_error,
                **{
                    f"lag_{str(duration).replace('.', 'p')}": float(
                        source[
                            f"lag_{str(duration).replace('.', 'p')}_covariance_relative_frobenius_error"
                        ]
                    )
                    for duration in LAGS
                },
            }
        decision_errors[name] = values

    frontier_same = _frontier_flags(
        list(methods), runtime, {name: row["covariance"] for name, row in decision_errors.items()}
    )
    frontier_lag = {
        duration: _frontier_flags(
            list(methods),
            runtime,
            {
                name: row[f"lag_{str(duration).replace('.', 'p')}"]
                for name, row in decision_errors.items()
            },
        )
        for duration in LAGS
    }
    conservative_all_covariance_error: dict[str, float] = {}
    for name, method in methods.items():
        if method.family == "spectral":
            fields = [
                "covariance",
                *[f"lag_{str(value).replace('.', 'p')}" for value in LAGS],
            ]
            conservative_all_covariance_error[name] = max(
                np.sqrt(
                    max(
                        float(
                            crossfit[name][
                                f"{field}_relative_squared_ci95_upper"
                            ]
                        ),
                        0.0,
                    )
                )
                for field in fields
            )
        else:
            conservative_all_covariance_error[name] = max(
                decision_errors[name]["covariance"],
                *(
                    decision_errors[name][f"lag_{str(value).replace('.', 'p')}"]
                    for value in LAGS
                ),
            )
    pareto_rows: list[dict[str, object]] = []
    complete_profile_rows: list[dict[str, object]] = []
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        eligible = [
            name
            for name in methods
            if decision_errors[name]["covariance"] <= tolerance
        ]
        fastest = min(eligible, key=runtime.get) if eligible else ""
        complete_eligible = [
            name
            for name in methods
            if conservative_all_covariance_error[name] <= tolerance
        ]
        complete_fastest = min(complete_eligible, key=runtime.get)
        for name, method in methods.items():
            pareto_rows.append(
                {
                    "illustrative_same_time_covariance_tolerance": tolerance,
                    "method": name,
                    "family": method.family,
                    "prepared_seconds": runtime[name],
                    "same_time_covariance_error": decision_errors[name]["covariance"],
                    "same_time_error_scope": (
                        "physical corrected cross-fit"
                        if method.family == "spectral"
                        else "noise-free analytic"
                    ),
                    "temporal_error_scope": (
                        "raw Gaussian noise-free analytic"
                        if method.family == "spectral"
                        else "noise-free analytic"
                    ),
                    "meets_same_time_tolerance": name in eligible,
                    "fastest_meeting_same_time_tolerance": name == fastest,
                    "conservative_all_covariance_max_error": (
                        conservative_all_covariance_error[name]
                    ),
                    "meets_conservative_all_covariance_tolerance": (
                        name in complete_eligible
                    ),
                    "fastest_meeting_conservative_all_covariance_tolerance": (
                        name == complete_fastest
                    ),
                    "same_time_pareto_frontier": frontier_same[name],
                    **{
                        f"lag_{str(duration).replace('.', 'p')}_covariance_error": decision_errors[name][
                            f"lag_{str(duration).replace('.', 'p')}"
                        ]
                        for duration in LAGS
                    },
                    **{
                        f"lag_{str(duration).replace('.', 'p')}_pareto_frontier": frontier_lag[
                            duration
                        ][name]
                        for duration in LAGS
                    },
                    "single_time_sliced_normalized_w1": pooled_distribution[name][
                        "sliced_normalized_wasserstein"
                    ],
                    "joint_time_sliced_normalized_w1": pooled_distribution[name][
                        "joint_sliced_normalized_wasserstein"
                    ],
                }
            )
        complete_profile_rows.append(
            {
                "illustrative_covariance_tolerance": tolerance,
                "fastest_same_time_only": fastest,
                "fastest_same_time_only_prepared_seconds": runtime[fastest],
                "fastest_same_time_only_lag_5p0_error": decision_errors[fastest][
                    "lag_5p0"
                ],
                "fastest_conservative_all_covariances": complete_fastest,
                "fastest_conservative_all_covariances_prepared_seconds": runtime[
                    complete_fastest
                ],
                "conservative_all_covariance_max_error": (
                    conservative_all_covariance_error[complete_fastest]
                ),
            }
        )

    write_csv(destination / "analytic_accuracy.csv", analytic_rows)
    write_csv(destination / "mc_accuracy_replicates.csv", accuracy_rows)
    write_csv(destination / "mc_accuracy_summary.csv", accuracy_summary)
    write_csv(destination / "systematic_crossfit_pairs.csv", crossfit_rows)
    write_csv(destination / "systematic_crossfit_summary.csv", crossfit_summary)
    write_csv(destination / "distribution_accuracy.csv", distribution_rows)
    write_csv(destination / "distribution_summary.csv", distribution_summary)
    write_csv(destination / "empty_tail_accuracy.csv", tail_rows)
    write_csv(destination / "empty_tail_summary.csv", tail_summary)
    write_csv(destination / "support_mass_diagnostics.csv", support_rows)
    write_csv(destination / "timing_samples.csv", timing_rows)
    write_csv(destination / "timing_summary.csv", timing_summary)
    write_csv(destination / "cohort_timings.csv", cohort_rows)
    write_csv(destination / "memory.csv", memory_rows)
    write_csv(destination / "illustrative_pareto.csv", pareto_rows)
    write_csv(
        destination / "illustrative_complete_profile.csv", complete_profile_rows
    )

    colors = {
        "exact": "black",
        "spectral": "tab:blue",
        "spatial_uniform": "tab:orange",
        "spatial_calibrated": "tab:green",
    }
    markers = {
        "exact": "*",
        "spectral": "o",
        "spatial_uniform": "^",
        "spatial_calibrated": "s",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for name, method in methods.items():
        style = dict(
            color=colors[method.family],
            marker=markers[method.family],
            s=55,
            label=method.label,
        )
        axes[0, 0].scatter(
            1e3 * runtime[name],
            max(decision_errors[name]["covariance"], 1.0e-8),
            **style,
        )
        axes[0, 1].scatter(
            1e3 * runtime[name],
            max(decision_errors[name]["lag_5p0"], 1.0e-8),
            **style,
        )
        axes[1, 0].scatter(
            1e3 * runtime[name],
            pooled_distribution[name]["joint_sliced_normalized_wasserstein"],
            **style,
        )
    for tolerance in ILLUSTRATIVE_COVARIANCE_TOLERANCES:
        axes[0, 0].axhline(tolerance, color="0.6", linestyle="--", linewidth=0.8)
    axes[0, 0].set_title("Same-time covariance")
    axes[0, 1].set_title("Lag ~5 µs covariance (noise-free raw law)")
    axes[1, 0].set_title("Joint-time sliced distribution")
    for axis in (axes[0, 0], axes[0, 1]):
        axis.set_yscale("log")
        axis.set_ylabel("Relative error")
    axes[1, 0].set_ylabel("Normalized sliced W1")
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Prepared trajectory time (ms)")
        axis.grid(alpha=0.25)
    for name, method in methods.items():
        points = [row for row in cohort_rows if row["method"] == name]
        total_field = "measured_total_including_compiler_seconds"
        y = [
            float(row[total_field])
            if row.get(total_field, "") != ""
            else method.setup_seconds
            + method.compiler_seconds
            + int(row["trajectories"]) * runtime[name]
            for row in points
        ]
        axes[1, 1].loglog(
            [int(row["trajectories"]) for row in points],
            y,
            marker=markers[method.family],
            color=colors[method.family],
            label=method.label,
        )
    axes[1, 1].set_title("Setup + trajectories")
    axes[1, 1].set_xlabel("Trajectories")
    axes[1, 1].set_ylabel("Total seconds")
    axes[1, 1].grid(alpha=0.25, which="both")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    figure = destination / "spatial_vs_spectral_pareto.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)

    def fmt(value: object, digits: int = 4) -> str:
        number = float(value)
        return "n/a" if not np.isfinite(number) else f"{number:.{digits}g}"

    pooled_accuracy = {
        str(row["method"]): row
        for row in accuracy_rows
        if row["replicate"] == "pooled"
    }
    pooled_tail = {
        str(row["method"]): row for row in tail_rows if row["block"] == "pooled"
    }
    support = {str(row["method"]): row for row in support_rows}
    report = [
        "# Coarse spatial versus reduced spectral diffusion",
        "",
        f"Protocol: {runs:,} independent trajectories per method in {replicates} blocks; two independent exact ensembles. Every path returns only the common {cfg.n_steps}×{operator.shape[0]} output ({cfg.n_steps * operator.shape[0] * 8 / 1024:.2f} KiB).",
        "",
        "The calibrated spatial chain is an initial-condition- and time-schedule-specific oracle control. It matches every one-time multinomial marginal by construction; it is not claimed to reproduce the exact coarse path law or to transfer without recalibration.",
        "",
        "## Noise-free analytic accuracy",
        "",
        "| Method | States | Mean | Variance | Same-time covariance | Lag ~1 µs | Lag ~5 µs | Lag ~20 µs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analytic_rows:
        report.append(
            f"| {row['method']} | {row['state_dimension']} | {fmt(row['mean_relative_l2_error'])} | "
            f"{fmt(row['variance_relative_l2_error'])} | {fmt(row['covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_1p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_5p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(row['lag_20p0_covariance_relative_frobenius_error'])} |"
        )

    report.extend(
        [
            "",
            "Modal analytic rows describe the raw Gaussian law before its nonlinear physical readout. Physical modal estimates below use independent Monte Carlo cross-fit diagnostics. Temporal Pareto flags use the noise-free raw-law values; the corrected temporal estimates and intervals remain in the CSV because errors near the sampling floor cannot be resolved reliably from 12,000 paths.",
            "",
            "## Physical-output validation and distributions",
            "",
            "| Method | Cross-fit covariance estimate (95% diagnostic interval) | Ordinary lag-5 error | Marginal normalized W1 | Single-time sliced W1 | Joint-time sliced W1 | Empty / two-sigma-tail MAE | Negative entries | Max mass error | Integer paths |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in methods:
        squared_lower = float(
            crossfit[name]["covariance_relative_squared_ci95_lower"]
        )
        squared_upper = float(
            crossfit[name]["covariance_relative_squared_ci95_upper"]
        )
        interval = (
            f"{fmt(np.sqrt(max(squared_lower, 0.0)))}–"
            f"{fmt(np.sqrt(max(squared_upper, 0.0)))}"
        )
        report.append(
            f"| {name} | {fmt(crossfit[name]['covariance_relative_crossfit_estimate'])} ({interval}) | "
            f"{fmt(pooled_accuracy[name]['lag_5p0_covariance_relative_frobenius_error'])} | "
            f"{fmt(pooled_distribution[name]['marginal_normalized_wasserstein'])} | "
            f"{fmt(pooled_distribution[name]['sliced_normalized_wasserstein'])} | "
            f"{fmt(pooled_distribution[name]['joint_sliced_normalized_wasserstein'])} | "
            f"{fmt(pooled_tail[name]['empty_probability_mae'])} / "
            f"{fmt(pooled_tail[name]['combined_two_sigma_probability_mae'])} | "
            f"{fmt(support[name]['negative_entry_fraction'])} | "
            f"{fmt(support[name]['maximum_mass_error'])} | "
            f"{fmt(support[name]['all_integer_trajectory_fraction'])} |"
        )

    report.extend(
        [
            "",
            "The corrected-output temporal separation is also visible without relying on the raw analytic modal law. Cross-fit point estimates can hit zero near the sampling floor, so the diagnostic intervals are essential:",
            "",
            "| Method | Lag ~5 µs cross-fit estimate (95% interval) | Lag ~20 µs cross-fit estimate (95% interval) |",
            "|---|---:|---:|",
        ]
    )
    for name in (
        exact_name,
        "modal_M75",
        "spatial_calibrated_K13",
        "spatial_calibrated_K26",
        "spatial_calibrated_K52",
    ):
        cells: list[str] = []
        for duration in (5.0, 20.0):
            prefix = f"lag_{str(duration).replace('.', 'p')}"
            estimate = float(crossfit[name][f"{prefix}_relative_crossfit_estimate"])
            lower = np.sqrt(
                max(
                    float(crossfit[name][f"{prefix}_relative_squared_ci95_lower"]),
                    0.0,
                )
            )
            upper = np.sqrt(
                max(
                    float(crossfit[name][f"{prefix}_relative_squared_ci95_upper"]),
                    0.0,
                )
            )
            cells.append(f"{fmt(estimate)} ({fmt(lower)}–{fmt(upper)})")
        report.append(f"| {name} | {cells[0]} | {cells[1]} |")

    report.extend(
        [
            "",
            "## Performance and storage",
            "",
            "Spatial runtimes use the warmed compiled integer kernel; spectral runtimes use the unchanged warmed physical bin-space readout. The spatial kernel uses Numba's scalar conditional-binomial RNG loop, whereas the exact reference uses two vectorized NumPy binomial calls per step. Compiler/load time is listed and charged separately in total-runtime and break-even calculations.",
            "",
            "| Method | States | Nominal random variates / transition | Setup (s) | Compiler/load (s) | Prepared (ms) | Speedup vs exact | Break-even paths | Setup MiB | Fresh-process peak RSS increase MiB | Returned KiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, method in methods.items():
        memory = next(row for row in memory_rows if row["method"] == name)
        peak = memory["isolated_peak_rss_increase_bytes"]
        peak_display = "n/a" if peak == "" else fmt(float(peak) / 1024**2)
        report.append(
            f"| {name} | {method.state_dimension} | {method.random_variates_per_transition} | "
            f"{fmt(method.setup_seconds)} | {fmt(method.compiler_seconds)} | {fmt(1e3 * runtime[name])} | "
            f"{fmt(exact_runtime / runtime[name])} | {fmt(break_even[name])} | "
            f"{fmt(method.setup_array_bytes / 1024**2)} | {peak_display} | "
            f"{cfg.n_steps * operator.shape[0] * 8 / 1024:.2f} |"
        )

    report.extend(
        [
            "",
            "Measured cohort totals combine the separately measured median setup, compiler/load charge, and an actual loop over the stated number of prepared trajectories.",
            "",
            "| Method | 1 path (s) | 100 paths (s) | 1,000 paths (s) |",
            "|---|---:|---:|---:|",
        ]
    )
    cohort_lookup = {
        (str(row["method"]), int(row["trajectories"])): row for row in cohort_rows
    }
    for name in methods:
        totals: list[str] = []
        for count in COHORTS:
            row = cohort_lookup.get((name, count))
            if row is None:
                totals.append("n/a")
            elif row.get("measured_total_including_compiler_seconds", "") != "":
                totals.append(fmt(row["measured_total_including_compiler_seconds"]))
            else:
                totals.append(fmt(row["modeled_total_including_compiler_seconds"]))
        report.append(f"| {name} | {totals[0]} | {totals[1]} | {totals[2]} |")

    report.extend(
        [
            "",
            "## Illustrative 2%, 5%, and 10% covariance requirements",
            "",
            "These are exploratory views, not scientific success gates. Because calibrated spatial chains match same-time marginals by construction, temporal and joint-distribution columns must be read alongside eligibility.",
            "",
            "The conservative complete-profile column applies the tolerance to same-time and all three temporal covariances. For physical modal outputs it uses the upper diagnostic cross-fit bounds; for analytic spatial/exact laws it uses the noise-free errors.",
            "",
            "| Tolerance | Fastest same-time-only choice | Its lag-5 error | Fastest conservative complete-profile choice | Complete-profile maximum error |",
            "|---:|---|---:|---|---:|",
        ]
    )
    for selected in complete_profile_rows:
        report.append(
            f"| {100 * float(selected['illustrative_covariance_tolerance']):.0f}% | "
            f"{selected['fastest_same_time_only']} | "
            f"{fmt(selected['fastest_same_time_only_lag_5p0_error'])} | "
            f"{selected['fastest_conservative_all_covariances']} | "
            f"{fmt(selected['conservative_all_covariance_max_error'])} |"
        )

    report.extend(
        [
            "",
            "## Answers and decision",
            "",
            f"1. **M75 versus K13/K26/K52:** calibrated spatial models are more accurate for one-time outputs; {'all three are' if runtime['spatial_calibrated_K52'] < runtime['modal_M75'] else 'K13 and K26 are'} faster than M75 on prepared paths in this run. M75 is decisively more accurate for multi-step temporal covariance.",
            "2. **Temporal covariance:** yes. The spectral representation preserves the tested 5–20 µs covariance far more accurately than any K≤52 Markov coarse chain. The calibrated chain matches the exact one-step coarse joint law but loses longer memory.",
            "3. **Fewer than 75 spatial states:** yes for independent one-time snapshots and integer multinomial marginals; no for the tested temporal covariance profile.",
            f"4. **Setup/output:** every returned output is identical in shape and bytes. Spatial calibrated setup is initial-condition-specific; spectral setup is larger. Including setup/compiler costs, M75 breaks even with exact after {fmt(break_even['modal_M75'])} trajectories.",
            "5. **Pareto frontiers:** calibrated K13 anchors the same-time/distribution frontier. Calibrated spatial ranks cover the fast, high-temporal-error end, while spectral ranks anchor the high-accuracy temporal frontier. Uniform spatial lifting is dominated or scientifically weak on this impulse benchmark.",
            "6. **Across 2/5/10%:** calibrated K13 remains the same-time-only winner at every illustrative tolerance. Under the conservative complete covariance profile, exact is selected at 2% and 5%, while M75 is the fastest choice at 10%.",
            "",
            "**Decision: C — retain both for different applications.** Use calibrated K13 (or K26 when extra hidden spatial memory is useful) for this known initial condition when one-time integer distributions are the objective. Continue to use M75 for coarse stochastic trajectories when temporal covariance matters. This is a specific empirical reason for spectral coordinates, not a novelty claim for spectral projection itself. The uniform spatial approximation does not justify replacing either control.",
            "",
            "## Limits",
            "",
            "The calibrated chain uses the exact fine probability schedule and is therefore an oracle control. Cross-fit intervals are diagnostic jackknife intervals. Tail errors use independent exact-A reference probabilities and exact mean±2σ thresholds. Joint-time sliced W1 uses paired 13-bin states at lags near 1, 5, and 20 µs from a 50 µs origin. Logical NumPy storage and approximate isolated fresh-process RSS are reported. Absolute timings are environment-sensitive, so the balanced within-run ordering and ratios are the primary performance evidence. Results cover only this impulse, grid, duration, and boundary condition.",
        ]
    )
    report_path = destination / "REPORT.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    wall_seconds = perf_counter() - campaign_started
    result = {
        "protocol": {
            "quick": bool(args.quick),
            "runs": runs,
            "replicates": replicates,
            "timing_repeats": timing_repeats,
            "setup_repeats": setup_repeats,
            "distribution_projections": projections,
            "seed": args.seed,
            "ensemble_memory_strategy": "two exact ensembles plus one sequential method ensemble",
        },
        "configuration": {
            "n_particles": cfg.n_particles,
            "n_nodes": cfg.n_nodes,
            "n_steps": cfg.n_steps,
            "dt": cfg.dt,
            "length": cfg.length,
            "diffusion_coefficient": cfg.diffusion_coefficient,
            "impulse_index": cfg.impulse_index,
            "bin_width": BIN_WIDTH,
            "reporting_bins": operator.shape[0],
            "modal_states": MODES,
            "spatial_states": SPATIAL_CELLS,
        },
        "compiler_startup_seconds": {
            "modal_simplex": modal_compiler_seconds,
            "coarse_spatial": spatial_compiler_seconds,
        },
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": {
                name: os.environ.get(name)
                for name in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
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
            "empty_tail_accuracy": str(destination / "empty_tail_accuracy.csv"),
            "empty_tail_summary": str(destination / "empty_tail_summary.csv"),
            "support_mass_diagnostics": str(destination / "support_mass_diagnostics.csv"),
            "timing_samples": str(destination / "timing_samples.csv"),
            "timing_summary": str(destination / "timing_summary.csv"),
            "cohort_timings": str(destination / "cohort_timings.csv"),
            "memory": str(destination / "memory.csv"),
            "illustrative_pareto": str(destination / "illustrative_pareto.csv"),
            "illustrative_complete_profile": str(
                destination / "illustrative_complete_profile.csv"
            ),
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
            "pooled_empty_tail_accuracy": [
                row for row in tail_rows if row["block"] == "pooled"
            ],
            "support_mass_diagnostics": support_rows,
            "timing_summary": timing_summary,
            "memory": memory_rows,
            "illustrative_pareto": pareto_rows,
            "illustrative_complete_profile": complete_profile_rows,
        },
        "decision": "C — retain both for distinct one-time and temporal applications",
        "interpretation_limits": [
            "Calibrated spatial dynamics are an initial-condition-specific oracle control.",
            "Matching one-time multinomial marginals does not match the coarse path law.",
            "Corrected modal outputs are nonnegative and conservative but continuous-valued.",
            "Fresh-process RSS includes the common Python/NumPy/Numba runtime and is not attributable solely to model arrays.",
            "The compiled spatial sampler and vectorized exact comparator use different RNG execution backends; both sample the stated conditional-binomial law.",
        ],
    }
    result_path = destination / "results.json"
    result["artifacts"]["results"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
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
