"""Analytic screen and bounded physical validation for output-aware mode selection."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from pathlib import Path
from time import perf_counter

from run_matched_capacity import CASES, ROOT, scenario, write_json

import matplotlib.pyplot as plt
import numpy as np

from eigendiffusion.compiled_simplex import (
    compile_warm_simplex_kernel,
    compiled_warm_simplex_bank_counts_with_diagnostics,
)
from eigendiffusion.direct_modal import _cosine_basis, _modal_transition_diagonal
from eigendiffusion.fixed_count_controls import (
    ExactFixedCountWalk,
    FixedCountReference,
    compile_fixed_count_walk_kernel,
)
from eigendiffusion.output_mode_selection import ObservedCovarianceObjective
from eigendiffusion.selected_mode_controls import SelectedModeModalBins
from matched_capacity_metrics import (
    EvaluationDesign, _crossfit, _empirical_moments, moment_targets, score_ensemble,
)
from run_coarse_bin_validation import rotations, write_csv


BUDGETS = (25, 50, 75, 100)
TOLERANCES = (0.05, 0.10)
SEED = 561208
GROUPS = ("covariance", "lag_1", "lag_5", "lag_20")
METHODS = ("slowest", "observed_energy", "omit_one", "greedy")
POSITIVE_CASES = ("impulse", "distributed")
LABELS = {
    "slowest": "Slowest modes",
    "observed_energy": "Observed modal energy",
    "omit_one": "Full-law omission rank",
    "greedy": "Greedy covariance",
}


def study_data(case):
    spec = scenario(case)
    reference = FixedCountReference(spec.config, spec.initial)
    design = EvaluationDesign.build(spec.config.times)
    basis = _cosine_basis(spec.config, None)
    propagation = _modal_transition_diagonal(spec.config, basis)
    vectors = basis.eigenvectors
    observation = reference.bin_operator @ vectors
    pairs = {"covariance": [(int(t), int(t)) for t in design.covariance_indices]}
    pairs.update({
        key: [(int(t), int(t + design.lag_steps[key])) for t in design.lag_origins[key]]
        for key in GROUPS[1:]
    })
    blocks_by_time = {}
    references, blocks, groups = {}, [], {}
    for key, locations in pairs.items():
        start = len(blocks)
        references[key] = np.stack([reference.cross_covariance(a, b) for a, b in locations])
        for first, second in locations:
            if first not in blocks_by_time:
                counts = reference.cohort_counts[:, None]
                probability = reference.cohort_probabilities[first]
                means = probability @ vectors
                marginal_counts = (counts * probability).sum(axis=0)
                covariance = vectors.T @ (marginal_counts[:, None] * vectors)
                covariance -= means.T @ (counts * means)
                covariance[0] = covariance[:, 0] = 0.0
                if first == 0:
                    covariance.fill(0.0)
                blocks_by_time[first] = covariance
            blocks.append(blocks_by_time[first] * propagation[None, :] ** (second - first))
        groups[key] = slice(start, len(blocks))

    scales = np.concatenate([np.full(len(references[k]), np.linalg.norm(references[k])) for k in GROUPS])
    # The objective normalizes its per-matrix weights to sum to one. A common
    # block count factor leaves equal relative Frobenius weighting per group.
    objective = ObservedCovarianceObjective(np.stack(blocks), observation, scales=scales)
    for key in GROUPS:
        np.testing.assert_allclose(
            objective.exact_covariance[groups[key]], references[key], rtol=1e-9, atol=2e-9
        )
    return spec, reference, design, pairs, groups, objective


def analytic_curves(case, objective, groups, orders):
    rows = []
    exact = objective.exact_covariance
    scales = {key: np.linalg.norm(exact[idx]) for key, idx in groups.items()}
    for method, order in orders.items():
        observation = objective.observation[:, order]
        blocks = objective.cross_covariances[:, order[:, None], order]
        prediction = np.zeros_like(exact)
        for index, direction in enumerate(observation.T):
            row = blocks[:, index, :index + 1] @ observation[:, :index + 1].T
            column = blocks[:, :index, index] @ observation[:, :index].T
            prediction += direction[:, None] * row[:, None, :]
            prediction += column[..., None] * direction[None, None, :]
            error = prediction - exact
            row = {"case": case, "method": method, "modes": index + 1}
            for key, group in groups.items():
                row[key] = float(np.linalg.norm(error[group]) / scales[key])
                if key != "covariance":
                    row[f"{key}_averaged"] = float(
                        np.linalg.norm(error[group].mean(axis=0))
                        / np.linalg.norm(exact[group].mean(axis=0))
                    )
            row["maximum"] = max(row[key] for key in GROUPS)
            row["rms"] = float(np.sqrt(np.mean([row[key] ** 2 for key in GROUPS])))
            rows.append(row)
    return rows


def tolerance_rows(rows):
    entries = []
    for case in CASES:
        case_rows = [row for row in rows if row["case"] == case]
        for tolerance in TOLERANCES:
            for method in METHODS:
                qualifying = [
                    row for row in case_rows if row["method"] == method and row["maximum"] <= tolerance
                ]
                best = min(qualifying, key=lambda row: row["modes"])
                entries.append({"case": case, "tolerance": tolerance, **best})
    return entries


def physical_plan(analytic, thresholds):
    """Advance one substantive training winner to limited MC."""
    def modes_at(method, threshold):
        return next(r["modes"] for r in thresholds if r["case"] == "impulse"
                    and r["method"] == method and r["tolerance"] == threshold)

    for threshold in TOLERANCES:
        slow = modes_at("slowest", threshold)
        winner = min(METHODS[1:], key=lambda method: modes_at(method, threshold))
        selected = modes_at(winner, threshold)
        if slow - selected >= max(5, int(np.ceil(0.1 * slow))):
            return {"method": winner, "modes": selected, "slow_at_threshold": slow,
                    "target": threshold, "criterion": "at least five and ten percent fewer modes"}
    original = [r for r in analytic if r["case"] == "impulse" and r["modes"] == 75]
    slow = next(r for r in original if r["method"] == "slowest")
    best = min(original, key=lambda r: r["maximum"])
    if best["maximum"] <= 0.8 * slow["maximum"] and slow["maximum"] - best["maximum"] >= 0.01:
        return {"method": best["method"], "modes": 75, "slow_at_threshold": 75,
                "target": None, "criterion": "at least twenty percent and one point lower error"}
    return None


def plot_curves(rows, output):
    fig, axes = plt.subplots(len(CASES), len(GROUPS), figsize=(14, 11), sharex=True)
    for index, case in enumerate(CASES):
        for j, key in enumerate(GROUPS):
            axis = axes[index, j]
            for method in METHODS:
                subset = [r for r in rows if r["case"] == case and r["method"] == method]
                axis.plot([r["modes"] for r in subset], [100 * r[key] for r in subset],
                          label=LABELS[method], linewidth=1.4)
            axis.set_yscale("log")
            axis.set_ylim(1e-5, 200)
            for tolerance in TOLERANCES:
                axis.axhline(100 * tolerance, color="0.55", linestyle=":", lw=0.6)
            for budget in BUDGETS:
                axis.axvline(budget, color="0.87", lw=0.55)
            if index == 0:
                axis.set_title(("Same-time", "Lag 0.86 µs", "Lag 5.17 µs", "Lag 19.83 µs")[j])
            if j == 0:
                axis.set_ylabel(case.replace("_", " ") + "\nrelative error (%)")
            if index == len(CASES) - 1:
                axis.set_xlabel("Modes including mass")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(output / "analytic_error_vs_modes.png", dpi=170)
    plt.close(fig)


def analytic_screen(output):
    started = perf_counter()
    training_data = study_data("impulse")
    _, _, _, _, train_groups, train = training_data
    oracle_seconds = perf_counter() - started
    orders, selection_seconds = {}, {}
    for method, rank in (
        ("slowest", lambda: np.arange(train.n_modes)),
        ("observed_energy", lambda: train.observable_energy_order(np.arange(train_groups["covariance"].stop))),
        ("omit_one", train.contribution_order),
        ("greedy", lambda: train.greedy_order(train.n_modes)),
    ):
        started = perf_counter()
        orders[method] = rank()
        selection_seconds[method] = perf_counter() - started
    rows = []
    evaluation = {}
    for case in CASES:
        spec, reference, _, pairs, groups, objective = (
            training_data if case == "impulse" else study_data(case)
        )
        rows.extend(analytic_curves(case, objective, groups, orders))
        evaluation[case] = {
            "frames": spec.config.n_steps,
            "locations_us": {key: [spec.config.times[[a, b]].tolist() for a, b in value]
                             for key, value in pairs.items()},
            "initial_origins_and_counts": list(zip(reference.origins.tolist(), reference.cohort_counts.tolist())),
        }
        print(f"Analytic screen complete for {case}", flush=True)
    thresholds = tolerance_rows(rows)
    plan = physical_plan(rows, thresholds)
    identities = []
    for method, order in orders.items():
        for size in sorted(set(BUDGETS) | {r["modes"] for r in thresholds if r["method"] == method}):
            prefix = set(order[:size].tolist())
            slow = set(range(size))
            identities.append({
                "method": method, "modes": size, "overlap_with_slowest": len(prefix & slow),
                "omitted_slow_modes": sorted(slow - prefix), "added_higher_modes": sorted(prefix - slow),
                "selected_zero_based": sorted(prefix),
            })
    result = {
        "training": "impulse", "holdouts": CASES[1:], "evaluation": evaluation,
        "orders": {method: order.tolist() for method, order in orders.items()},
        "training_covariance_seconds": oracle_seconds, "ranking_seconds": selection_seconds,
        "analytic": rows, "thresholds": thresholds, "identities": identities, "physical_plan": plan,
    }
    write_json(output / "analytic_results.json", result)
    write_csv(output / "analytic_error_vs_modes.csv", rows)
    write_csv(output / "analytic_fixed_budgets.csv", [r for r in rows if r["modes"] in BUDGETS])
    write_csv(output / "analytic_tolerances.csv", thresholds)
    write_csv(output / "selected_mode_identities.csv", identities)
    plot_curves(rows, output)
    print(f"Physical pilot choice: {plan}", flush=True)
    return result


def rng_for(case, channel, index):
    return np.random.default_rng(np.random.SeedSequence((SEED, CASES.index(case), channel, index)))


def stack_moments(values, pairs):
    result = {}
    for key, locations in pairs.items():
        matrices = []
        for a, b in locations:
            x = values[:, a, :].astype(float)
            y = x if a == b else values[:, b, :].astype(float)
            x -= x.mean(axis=0)
            if a != b:
                y -= y.mean(axis=0)
            matrices.append(x.T @ y / (x.shape[0] - 1))
        result[key] = np.stack(matrices)
    return result


def paired_correction(raw, physical, reference, design, pairs, model, blocks):
    # Add the paired change to exact raw model moments. This is an unbiased
    # control variate for each moment; it removes ordinary raw sample variation.
    exact = moment_targets(reference.mean, reference.covariance, reference.cross_covariance, design)
    target_stacks = {key: np.stack([reference.cross_covariance(a, b) for a, b in locations])
                     for key, locations in pairs.items()}
    raw_targets = moment_targets(model.mean, model.covariance, model.cross_covariance, design)
    raw_stacks = {key: np.stack([model.cross_covariance(a, b) for a, b in locations])
                  for key, locations in pairs.items()}
    standard, adjusted, standard_stack, adjusted_stack = [], [], [], []
    n_per_block = len(raw) // blocks
    for block in range(blocks):
        rows = slice(block * n_per_block, (block + 1) * n_per_block)
        x, y = raw[rows], physical[rows]
        x_moments = _empirical_moments(x, design)
        y_moments = _empirical_moments(y, design)
        x_stack, y_stack = stack_moments(x, pairs), stack_moments(y, pairs)
        standard.append(y_moments)
        standard_stack.append(y_stack)
        adjusted.append({key: raw_targets[key] + (y_moments[key] - x_moments[key]) for key in exact})
        adjusted_stack.append({key: raw_stacks[key] + (y_stack[key] - x_stack[key]) for key in GROUPS})

    # Evaluate the covariance-perturbation bound on the empirical joint law.
    # This is a diagnostic of looseness, with no sampling claim for the population.
    evaluations = sorted({t for locations in pairs.values() for pair in locations for t in pair})
    raw_rms, corrected_rms, correction_rms = {}, {}, {}
    for t in evaluations:
        x, y = raw[:, t], physical[:, t]
        raw_rms[t] = np.sqrt(x.var(axis=0, ddof=1).sum())
        corrected_rms[t] = np.sqrt(y.var(axis=0, ddof=1).sum())
        correction_rms[t] = np.sqrt((y - x).var(axis=0, ddof=1).sum())
    x_stack, y_stack = stack_moments(raw, pairs), stack_moments(physical, pairs)
    bound_rows = []
    for label, locations in pairs.items():
        bounds = [
            min(
                correction_rms[a] * raw_rms[b] + corrected_rms[a] * correction_rms[b],
                correction_rms[a] * corrected_rms[b] + raw_rms[a] * correction_rms[b],
            )
            for a, b in locations
        ]
        normalization = np.linalg.norm(target_stacks[label])
        bound_rows.append({
            "metric": label,
            "measured_covariance_shift": float(np.linalg.norm(y_stack[label] - x_stack[label]) / normalization),
            "empirical_cauchy_upper_bound": float(np.linalg.norm(bounds) / normalization),
        })
    return {
        "control_variate": _crossfit(adjusted, exact),
        "physical_stacked": _crossfit(standard_stack, target_stacks),
        "control_variate_stacked": _crossfit(adjusted_stack, target_stacks),
        "correction_bound": bound_rows,
    }


def measure_paths(case, methods, factory, compiler, ranking_cost):
    names = tuple(methods)
    setup = {name: [] for name in names}
    path = {name: [] for name in names}
    models = {}
    for order in rotations(names, 3):
        for name in order:
            gc.collect()
            started = perf_counter()
            model = factory(name)
            setup[name].append(perf_counter() - started)
            models[name] = model

    def draw(name, rng):
        model = models[name]
        return model.run_compiled(rng) if name == "exact" else model.run_physical(rng).counts

    for index, name in enumerate(names):
        draw(name, rng_for(case, 80, index))
    for repeat, order in enumerate(rotations(names, 24)):
        for name in order:
            rng = rng_for(case, 100 + names.index(name), repeat)
            started = perf_counter()
            draw(name, rng)
            path[name].append(perf_counter() - started)
    rows = []
    for name in names:
        startup = compiler["exact" if name == "exact" else "simplex"]
        overhead = ranking_cost if name == "selected" else 0.0
        setup_median, path_median = statistics.median(setup[name]), statistics.median(path[name])
        method = models[name]
        rows.append({
            "case": case, "method": name, "states": method.evolving_state_dimension,
            "setup_seconds": setup_median, "compiler_load_seconds": startup,
            "prepared_seconds": path_median, "prepared_mean_seconds": statistics.mean(path[name]),
            "one_time_selection_seconds": overhead, "setup_array_bytes": method.setup_array_nbytes,
            "output_bytes": method.returned_output_bytes, "setup_samples_seconds": setup[name],
            "prepared_samples_seconds": path[name],
            **{f"total_{n}_seconds_frozen_selection": setup_median + startup + n * path_median
               for n in (1, 100, 1000)},
        })
    return models, rows


def run_physical(data, args):
    plan = data["physical_plan"]
    if plan is None:
        print("Analytic improvement was below the exploratory pilot threshold.", flush=True)
        return
    n = args.paths
    startup = {}
    for key, warm in (("simplex", compile_warm_simplex_kernel), ("exact", compile_fixed_count_walk_kernel)):
        started = perf_counter()
        warm()
        startup[key] = perf_counter() - started
    selected = data["orders"][plan["method"]][:plan["modes"]]
    # Use the same frozen train-defined ranks in both confirmation cases.
    mode_sets = {
        "exact": None, "selected": selected, f"slow_{len(selected)}": list(range(len(selected))),
        f"slow_{plan['slow_at_threshold']}": list(range(plan["slow_at_threshold"])),
    }
    ranking_cost = data["training_covariance_seconds"] + data["ranking_seconds"][plan["method"]]
    summary, bounds, all_timings, case_data = [], [], [], {}
    for case in POSITIVE_CASES:
        spec, reference, design, pairs, _, _ = study_data(case)

        def factory(name):
            if name == "exact":
                return ExactFixedCountWalk(spec.config, spec.initial)
            return SelectedModeModalBins(spec.config, spec.initial, mode_indices=mode_sets[name])

        models, timing = measure_paths(case, mode_sets, factory, startup, ranking_cost)
        all_timings.extend(timing)
        exact = moment_targets(reference.mean, reference.covariance, reference.cross_covariance, design)
        exact_a, exact_b = [
            np.stack([models["exact"].run_compiled(rng_for(case, channel, index)) for index in range(n)])
            for channel in (1, 2)
        ]
        print(f"{case}: drew two independent exact ensembles ({n:,} paths each)", flush=True)
        scores = {
            "exact": score_ensemble(exact_b, exact_a, exact, design,
                                    n_particles=spec.config.n_particles, blocks=args.blocks, seed=SEED)
        }
        del exact_b
        for channel, (name, model) in enumerate(models.items(), start=10):
            if name == "exact":
                continue
            raw = np.empty((n, *exact_a.shape[1:]), dtype=float)
            physical = np.empty_like(raw)
            fallbacks = 0
            for index in range(n):
                raw[index] = model.run_raw(rng_for(case, channel, index)).counts
                physical[index], diagnostic = compiled_warm_simplex_bank_counts_with_diagnostics(
                    raw[index], spec.config.n_particles
                )
                fallbacks += diagnostic.used_fallback
            score = score_ensemble(
                physical, exact_a, exact, design, n_particles=spec.config.n_particles,
                blocks=args.blocks, seed=SEED,
            )
            paired = paired_correction(raw, physical, reference, design, pairs, model, args.blocks)
            scores[name] = {**score, **paired, "fallback_paths": fallbacks}
            bounds.extend({"case": case, "method": name, **row} for row in paired["correction_bound"])
            del raw, physical
            print(f"{case}: scored {name} ({n:,} paired raw/corrected paths)", flush=True)
        for name, score in scores.items():
            summary.append({
                "case": case, "method": name, "paths": n,
                "fallback_paths": score.get("fallback_paths", 0),
                **{f"pooled_{key}": value for key, value in score["pooled"]["moment_errors"].items()},
                **score["pooled"]["support"],
                **score["pooled"]["distribution"],
                **score["pooled"]["tail"],
                **{f"{label}_{key}_{field}": value
                   for label in ("crossfit", "control_variate", "control_variate_stacked")
                   for key, rr in score.get(label, {}).items()
                   for field, value in rr.items() if field in ("estimate", "ci95_lower", "ci95_upper")},
            })
        case_data[case] = scores
        write_json(args.output_dir / "physical_case_checkpoint.json", case_data)
    write_csv(args.output_dir / "physical_summary.csv", summary)
    write_csv(args.output_dir / "correction_diagnostics.csv", bounds)
    write_csv(args.output_dir / "physical_timing.csv", all_timings)
    write_json(args.output_dir / "physical_results.json", {
        "paths_per_method": n, "blocks": args.blocks, "mode_sets": mode_sets, "compiler": startup,
        "scores": case_data, "timing": all_timings,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/output_mode_selection")
    parser.add_argument("--stage", choices=("analytic", "physical"), default="analytic")
    parser.add_argument("--paths", type=int, default=2400)
    parser.add_argument("--blocks", type=int, default=12)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "analytic":
        analytic_screen(args.output_dir)
    else:
        if args.blocks < 4 or args.paths < 2 * args.blocks or args.paths % args.blocks:
            parser.error("paths must split evenly into at least four blocks of at least two")
        data = json.loads((args.output_dir / "analytic_results.json").read_text())
        run_physical(data, args)


if __name__ == "__main__":
    main()
