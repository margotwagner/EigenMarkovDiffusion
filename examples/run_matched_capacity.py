"""Run matched-capacity spatial/spectral diffusion experiments with per-case checkpoints."""

from __future__ import annotations

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eigendiffusion-matplotlib")

import argparse
import gc
import json
import platform
import resource
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eigendiffusion.compiled_simplex import compile_warm_simplex_kernel
from eigendiffusion.fixed_count_controls import (
    ExactFixedCountWalk,
    FixedCountModalBins,
    FixedCountReference,
    compile_fixed_count_walk_kernel,
)
from eigendiffusion.spatial_linear_memory import SpatialLinearMemory, compile_spatial_linear_memory
from eigendiffusion.spatial_memory_controls import SpatialCountControl, compile_spatial_count_kernel
from matched_capacity_metrics import EvaluationDesign, moment_errors, moment_targets, score_ensemble
from run_coarse_bin_validation import config, rotations, write_csv


SEED = 817642
CASES = ("impulse", "boundary", "two_impulses", "distributed", "impulse_200")
SPATIAL = tuple(f"{family}{k}" for family in ("U", "K") for k in (13, 26, 52, 75, 100))
HISTORY = ("H13x2", "H26x2", "H13x3")
LINEAR = ("VAR1", "VAR2", "VAR6")
ORIGINAL = ("exact", "exact_numpy", "M75", "M100", *SPATIAL, *HISTORY, *LINEAR)


@dataclass(frozen=True)
class Spec:
    case: str
    config: object
    initial: np.ndarray


def scenario(case):
    cfg = config()
    n = cfg.n_particles
    if case == "impulse_200":
        cfg = replace(cfg, n_steps=2 * cfg.n_steps - 1)
    initial = np.zeros(cfg.n_nodes, dtype=np.int64)
    if case in ("impulse", "impulse_200"):
        initial[cfg.impulse_index] = n
    elif case == "boundary":
        initial[5] = n  # 0.10 µm
    elif case == "two_impulses":
        initial[40], initial[150] = 3000, n - 3000  # 0.80 and 3.00 µm
    elif case == "distributed":
        indices = np.arange(20, 181, 20)
        initial[indices] = n // len(indices)
        initial[indices[:n % len(indices)]] += 1
    else:
        raise ValueError(f"unknown case {case}")
    return Spec(case, cfg, initial)


def prepare(name, spec):
    cfg, initial = spec.config, spec.initial
    if name.startswith("exact"):
        return ExactFixedCountWalk(cfg, initial)
    if name.startswith("M"):
        return FixedCountModalBins(cfg, initial, retained_modes=int(name[1:]))
    if name.startswith("VAR"):
        reference = FixedCountReference(cfg, initial)
        return SpatialLinearMemory(
            reference.mean, reference.covariance, reference.cross_covariance,
            order=int(name[3:]),
        )
    cells, order = name[1:].split("x") if name.startswith("H") else (name[1:], "1")
    return SpatialCountControl(
        cfg, initial, n_cells=int(cells),
        calibration="uniform" if name.startswith("U") else "calibrated",
        history_order=int(order),
    )


def draw(name, model, rng):
    if name.startswith("M"):
        return model.run_physical(rng).counts
    if name.startswith("VAR") or name == "exact_numpy":
        return model.run(rng)
    return model.run_compiled(rng)


def compiler_family(name):
    if name == "exact_numpy":
        return "numpy"
    if name == "exact":
        return "exact"
    if name.startswith("M"):
        return "modal"
    if name.startswith("VAR"):
        return "linear"
    return "spatial"


def warm_compilers():
    # Measure shared import separately so every independently cold caller pays it.
    started = perf_counter()
    import numba
    import_time = perf_counter() - started
    timings = {"shared_numba_import": import_time, "numpy": 0.0}
    for family, compile_kernel in (
        ("exact", compile_fixed_count_walk_kernel),
        ("spatial", compile_spatial_count_kernel),
        ("modal", compile_warm_simplex_kernel),
        ("linear", compile_spatial_linear_memory),
    ):
        started = perf_counter()
        compile_kernel()
        timings[family] = perf_counter() - started
    timings["numba_version"] = numba.__version__
    return timings


def compiler_cost(name, timings):
    family = compiler_family(name)
    if family == "numpy":
        return 0.0
    return timings["shared_numba_import"] + timings[family] + (
        timings["modal"] if family == "linear" else 0.0
    )


def analytic_targets(name, model, design):
    if name.startswith("VAR"):
        pairs = [
            (int(t), int(t + lag)) for label, lag in design.lag_steps.items()
            for t in design.lag_origins[label]
        ]
        same, cross = model.analytic_covariances(pairs)
        return moment_targets(model.mean, same, lambda a, b: cross[a, b], design)
    if name.startswith("M"):
        return moment_targets(model.mean, model.covariance, model.cross_covariance, design)
    lagged = {
        label: model.analytic_lag_covariance(lag, design.lag_origins[label])
        for label, lag in design.lag_steps.items()
    }
    return moment_targets(model.analytic_mean, model.analytic_covariances, lagged, design)


def metadata(name, model):
    if name.startswith("H"):
        history = model.history_order
    elif name.startswith("VAR"):
        history = model.order
    else:
        history = 1
    partition = getattr(model, "partition", None)
    return {
        "state_dimension": model.evolving_state_dimension,
        "history_order": history,
        "stored_past_coordinates": (
            (history - 1) * model.random_inputs_per_transition if name.startswith("VAR") else 0
        ),
        "state_encodes_recent_cell_history": name.startswith("H"),
        "states_per_origin_cohort": getattr(model, "states_per_cohort", None),
        "evolving_origin_cohorts": getattr(model, "n_cohorts", None),
        "nominal_random_variates_per_transition": model.random_inputs_per_transition,
        "expected_nondegenerate_draws_per_transition": getattr(
            model, "expected_random_inputs_per_transition", None
        ),
        "retained_setup_bytes": model.setup_array_nbytes,
        "runtime_only_setup_bytes": getattr(model, "runtime_setup_array_nbytes", None),
        "logical_live_bytes": getattr(model, "live_state_bytes_excluding_output", None),
        "cells_per_reporting_bin": (
            [int(x) for x in partition.cells_per_reporting_bin] if partition is not None else None
        ),
    }


def path_rng(case_index, channel, index):
    return np.random.default_rng(np.random.SeedSequence((SEED, case_index, channel, index)))


def ensemble(name, model, case_index, channel, size):
    first = draw(name, model, path_rng(case_index, channel, 0))
    result = np.empty((size, *first.shape), dtype=first.dtype)
    result[0] = first
    for index in range(1, size):
        result[index] = draw(name, model, path_rng(case_index, channel, index))
    return result


def benchmark(spec, names, models, timings, *, quick, cohorts):
    case_index = CASES.index(spec.case)
    rows = []
    for rep, order in enumerate(rotations(names, 1 if quick else 3)):
        for name in order:
            gc.collect()
            started = perf_counter()
            temporary = prepare(name, spec)
            rows.append({"method": name, "component": "setup", "repeat": rep,
                         "seconds": perf_counter() - started})
            del temporary
    for index, name in enumerate(names):
        draw(name, models[name], path_rng(case_index, 400, index))
    for rep, order in enumerate(rotations(names, 2 if quick else 2 * len(names))):
        for name in order:
            rng = path_rng(case_index, 500 + names.index(name), rep)
            started = perf_counter()
            draw(name, models[name], rng)
            rows.append({"method": name, "component": "trajectory", "repeat": rep,
                         "seconds": perf_counter() - started})
    summaries = {}
    for name in names:
        subset = [r for r in rows if r["method"] == name]
        setup = statistics.median(r["seconds"] for r in subset if r["component"] == "setup")
        path = statistics.median(r["seconds"] for r in subset if r["component"] == "trajectory")
        startup = compiler_cost(name, timings)
        summaries[name] = {
            **metadata(name, models[name]), "setup_seconds": setup,
            "compiler_seconds": startup, "prepared_seconds": path,
        }
    cohort_rows = []
    for count in (1, 100, 1000):
        for name in names:
            row = summaries[name]
            measured = name in cohorts and not quick
            if measured:
                rng = path_rng(case_index, 600 + names.index(name), count)
                started = perf_counter()
                for _ in range(count):
                    draw(name, models[name], rng)
                elapsed = perf_counter() - started
            else:
                elapsed = count * row["prepared_seconds"]
            cohort_rows.append({"method": name, "paths": count,
                                "prepared_seconds": elapsed, "measured_loop": measured,
                                "setup_plus_paths_seconds": row["setup_seconds"] + elapsed,
                                "cold_total_seconds": row["compiler_seconds"] + row["setup_seconds"] + elapsed})
    for row in summaries.values():
        exact = summaries["exact"]
        savings = exact["prepared_seconds"] - row["prepared_seconds"]
        extra_setup = row["setup_seconds"] - exact["setup_seconds"]
        row["break_even_paths_warm_compiler"] = max(0.0, extra_setup / savings) if savings > 0 else None
        extra_cold = extra_setup + row["compiler_seconds"] - exact["compiler_seconds"]
        row["break_even_paths_cold"] = max(0.0, extra_cold / savings) if savings > 0 else None
        row["speedup_over_compiled_exact"] = exact["prepared_seconds"] / row["prepared_seconds"]
        row["returned_output_bytes"] = spec.config.n_steps * 13 * 8
    return rows, summaries, cohort_rows


def choose_screen_candidates(analytic):
    # Longest lag first, then shorter lags. Keep matched ranks for direct comparisons.
    best = lambda names: min(names, key=lambda name: tuple(analytic[name][x] for x in ("lag_20", "lag_5", "lag_1")))
    return best(HISTORY), best(LINEAR)


def rss_worker(name):
    spec = scenario("impulse")
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    family = compiler_family(name)
    if family == "exact":
        compile_fixed_count_walk_kernel()
    elif family == "spatial":
        compile_spatial_count_kernel()
    elif family in ("linear", "modal"):
        compile_warm_simplex_kernel()
        if family == "linear":
            compile_spatial_linear_memory()
    model = prepare(name, spec)
    draw(name, model, np.random.default_rng(SEED))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"method": name, "baseline_hwm_bytes": baseline * 1024,
                      "fresh_process_peak_rss_bytes": peak * 1024}))


def complete_spatial_snapshot_score(spec, data, args):
    """Score K13 against the original independent seeds in a resumed case."""
    index = CASES.index(spec.case)
    reference = FixedCountReference(spec.config, spec.initial)
    design = EvaluationDesign.build(spec.config.times)
    targets = moment_targets(reference.mean, reference.covariance, reference.cross_covariance, design)
    count = args.generalization_runs
    exact = ensemble("exact", prepare("exact", spec), index, 1, count)
    name = "K13"
    values = ensemble(name, prepare(name, spec), index, 10 + ORIGINAL.index(name), count)
    data["scores"][name] = {
        **score_ensemble(values, exact, targets, design, n_particles=spec.config.n_particles,
                         blocks=args.blocks, seed=SEED, projections=args.projections),
        "runs": count,
    }
    print(f"{spec.case}: scored K13 ({count:,} paths)", flush=True)


def run_case(spec, names, trials, timings, args):
    index = CASES.index(spec.case)
    reference = FixedCountReference(spec.config, spec.initial)
    design = EvaluationDesign.build(spec.config.times)
    targets = moment_targets(reference.mean, reference.covariance, reference.cross_covariance, design)
    models = {name: prepare(name, spec) for name in names}
    analytic = {name: moment_errors(analytic_targets(name, model, design), targets)
                for name, model in models.items() if not name.startswith("exact")}
    analytic.update({name: {field: 0.0 for field in targets} for name in names if name.startswith("exact")})
    best_history, best_linear = choose_screen_candidates(analytic) if spec.case == "impulse" else args.selected
    large = {"exact", "M75", "M100", "K75", "K100", best_history, best_linear}
    if spec.case == "impulse" and not args.quick:
        print(f"{spec.case}: selected {best_history} and {best_linear} for confirmation", flush=True)
    timing_rows, runtime, cohort_rows = benchmark(
        spec, names, models, timings, quick=args.quick,
        cohorts=large if spec.case == "impulse" else set(),
    )
    exact_reference = ensemble("exact", models["exact"], index, 1, trials)
    print(f"{spec.case}: independent exact reference ready ({trials:,} paths)", flush=True)
    scores = {}
    pilot_floor = None
    for name in names:
        archived_screen = {"U13", "U26", "U52", "K13", "K26", "K52"}
        if name == "exact_numpy" or (spec.case == "impulse" and name in archived_screen and not args.quick):
            continue
        count = trials if name in large or spec.case != "impulse" else min(trials, args.pilot_runs)
        channel = 2 if name == "exact" else 10 + ORIGINAL.index(name)
        values = ensemble(name, models[name], index, channel, count)
        scores[name] = score_ensemble(
            values, exact_reference[:count], targets, design, n_particles=spec.config.n_particles,
            blocks=args.blocks, seed=SEED, projections=args.projections,
        )
        scores[name]["runs"] = count
        if name == "exact" and spec.case == "impulse" and args.pilot_runs < trials:
            pilot_floor = score_ensemble(
                values[:args.pilot_runs], exact_reference[:args.pilot_runs], targets, design,
                n_particles=spec.config.n_particles, blocks=args.blocks, seed=SEED,
                projections=args.projections,
            )
        del values
        print(f"{spec.case}: scored {name} ({count:,} paths)", flush=True)
    rss = []
    if not args.skip_rss and spec.case == "impulse" and not args.quick:
        for name in names:
            worker = subprocess.run([sys.executable, __file__, "--rss-worker", name],
                                    capture_output=True, text=True, check=True, timeout=90)
            rss.append(json.loads(worker.stdout))
    return {"case": spec.case, "configuration": asdict(spec.config),
            "initial_counts": [[int(i), int(spec.initial[i])] for i in np.flatnonzero(spec.initial)],
            "actual_lags_us": {k: float(v * spec.config.dt) for k, v in design.lag_steps.items()},
            "covariance_times_us": spec.config.times[design.covariance_indices].tolist(),
            "lag_origin_times_us": {k: spec.config.times[v].tolist() for k, v in design.lag_origins.items()},
            "selected": [best_history, best_linear], "analytic": analytic, "scores": scores,
            "exact_pilot_sampling_floor": pilot_floor,
            "runtime": runtime, "raw_timings": timing_rows, "cohort_timings": cohort_rows, "rss": rss}


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=float) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/matched_capacity")
    parser.add_argument("--runs", type=int, default=12_000)
    parser.add_argument("--pilot-runs", type=int, default=480)
    parser.add_argument("--generalization-runs", type=int, default=1_200)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--projections", type=int, default=64)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-rss", action="store_true")
    parser.add_argument("--rss-worker", choices=ORIGINAL)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.rss_worker:
        rss_worker(args.rss_worker)
        return
    if args.quick:
        args.runs = args.pilot_runs = args.generalization_runs = 24
        args.blocks, args.projections = 4, 8
    sizes = (args.runs, args.pilot_runs, args.generalization_runs)
    if args.blocks < 4 or any(n < 2 * args.blocks or n % args.blocks for n in sizes):
        parser.error("run sizes must be divisible into at least four blocks with two paths per block")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "protocol.json"
    protocol = {"seed": SEED, "runs": args.runs, "pilot_runs": args.pilot_runs,
                "generalization_runs": args.generalization_runs, "blocks": args.blocks,
                "projections": args.projections, "mode": "quick" if args.quick else "full",
                "python": platform.python_version(), "numpy": np.__version__, "skip_rss": args.skip_rss}
    if args.resume and manifest.exists():
        previous = json.loads(manifest.read_text())
        if any(previous[k] != value for k, value in protocol.items()):
            parser.error("resume arguments do not match the saved protocol")
        warm_compilers()
        timings = previous["compiler_timings"]
    else:
        if manifest.exists():
            parser.error("output already exists; use --resume or choose a new --output-dir")
        timings = warm_compilers()
        write_json(manifest, {**protocol, "compiler_timings": timings})
    cases = []
    for case in CASES:
        checkpoint = args.output_dir / f"{case}.json"
        if args.resume and checkpoint.exists():
            data = json.loads(checkpoint.read_text())
            if case != "impulse" and "K13" not in data["scores"]:
                complete_spatial_snapshot_score(scenario(case), data, args)
                write_json(checkpoint, data)
        else:
            names = ORIGINAL if case == "impulse" else (
                "exact", "exact_numpy", "M75", "M100", "K13", "K75", "K100", *args.selected,
            )
            count = args.runs if case == "impulse" else args.generalization_runs
            data = run_case(scenario(case), names, count, timings, args)
            write_json(checkpoint, data)
        args.selected = tuple(data["selected"])
        cases.append(data)
    write_json(args.output_dir / "results.json", {"protocol": protocol, "compiler_timings": timings, "cases": cases})
    print(f"Wrote {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
