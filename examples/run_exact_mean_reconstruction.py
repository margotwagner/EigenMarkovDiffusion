"""Compare frozen mode sets with shared draws and two coarse reconstructions."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

from run_matched_capacity import ROOT, scenario, write_json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from eigendiffusion.compiled_simplex import (
    compile_warm_simplex_kernel,
    compiled_warm_simplex_bank_counts_with_diagnostics,
)
from eigendiffusion.exact_mean_control import ExactMeanModalBins, reachable_reporting_bins
from eigendiffusion.fixed_count_controls import (
    ExactFixedCountWalk,
    FixedCountReference,
    compile_fixed_count_walk_kernel,
)
from eigendiffusion.reachability_readout import ReachabilitySimplexBank, compile_reachability_simplex_kernel
from eigendiffusion.selected_mode_controls import SelectedModeModalBins
from exact_mean_metrics import (
    correction_metrics,
    marginal_reachability_decomposition,
    paired_block_comparisons,
    reachability_rows,
    summarize_unreachable,
)
from matched_capacity_metrics import EvaluationDesign, moment_errors, moment_targets, score_ensemble
from run_coarse_bin_validation import rotations, write_csv
from run_output_mode_selection import GROUPS, SEED, paired_correction, rng_for


CASES = ("impulse", "distributed")
ARCHIVE = ROOT / "outputs" / "output_mode_selection"
MODE_KEYS = {"greedy75": "selected", "slow75": "slow_75", "slow91": "slow_91"}
OCCUPANCY_TOLERANCE = 1e-9
MASK_TRIGGER = 0.01
COHORTS = (1, 100, 1000)


def load_modes():
    selection = json.loads((ARCHIVE / "analytic_results.json").read_text(encoding="utf-8"))
    previous = json.loads((ARCHIVE / "physical_results.json").read_text(encoding="utf-8"))
    modes = {name: previous["mode_sets"][key] for name, key in MODE_KEYS.items()}
    if modes["greedy75"] != selection["orders"]["greedy"][:75]:
        raise ValueError("saved greedy physical path modes disagree with the analytic artifact")
    if modes["slow75"] != list(range(75)) or modes["slow91"] != list(range(91)):
        raise ValueError("saved slow modes disagree with the study protocol")
    return modes


def design_pairs(design):
    return {
        "covariance": [(int(step), int(step)) for step in design.covariance_indices],
        **{
            label: [(int(step), int(step + design.lag_steps[label])) for step in design.lag_origins[label]]
            for label in GROUPS[1:]
        },
    }


def factory(spec, frozen, method, variant):
    cfg, initial = spec.config, spec.initial
    if method == "exact":
        return ExactFixedCountWalk(cfg, initial), None
    kind = SelectedModeModalBins if variant == "existing" else ExactMeanModalBins
    model = kind(cfg, initial, mode_indices=frozen[method])
    mask = None
    if variant == "exact_mean_mask":
        mask = ReachabilitySimplexBank(reachable_reporting_bins(cfg, initial), cfg.n_particles)
    return model, mask


def timed_methods(spec, frozen, variants, compiler, quick, channel):
    rows, models = [], {}
    setup = {variant: [] for variant in variants}
    prepared = {variant: [] for variant in variants}

    def draw(key, rng):
        model, bank = models[key]
        if key[0] == "exact":
            return model.run_compiled(rng)
        if bank is not None:
            return bank.counts(model.run_raw(rng).counts)
        return model.run_physical(rng).counts

    for order in rotations(variants, 1 if quick else 3):
        for key in order:
            gc.collect()
            started = perf_counter()
            model = factory(spec, frozen, *key)
            setup[key].append(perf_counter() - started)
            models[key] = model
    for index, key in enumerate(variants):
        draw(key, rng_for(spec.case, channel, index))
    for repeat, order in enumerate(rotations(variants, 2 if quick else 24)):
        for key in order:
            rng = rng_for(spec.case, channel + 1 + variants.index(key), repeat)
            started = perf_counter()
            draw(key, rng)
            prepared[key].append(perf_counter() - started)
    groups = {key: {} for key in variants}
    counts = (1, 3) if quick else COHORTS
    for count_index, (count, order) in enumerate(zip(counts, rotations(variants, len(counts)), strict=True)):
        for position, key in enumerate(order):
            rng = rng_for(spec.case, channel + 30 + count_index, position)
            started = perf_counter()
            for _ in range(count):
                draw(key, rng)
            groups[key][count] = perf_counter() - started

    for key in variants:
        method, variant = key
        model, bank = models[key]
        setup_seconds = statistics.median(setup[key])
        startup = compiler["import"] + (
            compiler["exact"] if method == "exact" else compiler["simplex"]
        ) + (compiler["mask"] if bank is not None else 0.0)
        rows.append({
            "case": spec.case, "method": method, "variant": variant,
            "states": model.evolving_state_dimension,
            "setup_seconds": setup_seconds, "prepared_seconds": statistics.median(prepared[key]),
            "prepared_mean_seconds": statistics.mean(prepared[key]), "compiler_seconds": startup,
            "setup_samples_seconds": setup[key], "prepared_samples_seconds": prepared[key],
            "setup_array_bytes": model.setup_array_nbytes,
            "additional_mean_schedule_bytes": getattr(model, "mean_schedule_nbytes", 0),
            "mask_schedule_bytes": int(spec.config.n_steps * 13) if bank is not None else 0,
            "returned_output_bytes": model.returned_output_bytes,
            **{
                f"{field}_{count}_seconds": seconds
                for count, draw_time in groups[key].items()
                for field, seconds in (
                    ("prepared_cohort", draw_time),
                    ("total_warm_compiler", setup_seconds + draw_time),
                    ("total_including_startup", startup + setup_seconds + draw_time),
                )
            },
        })
    return models, rows


def interval_faster(candidate, baseline):
    """Integer path counts winning under measured setup and median draw times."""
    extra = candidate["setup_seconds"] - baseline["setup_seconds"]
    savings = baseline["prepared_seconds"] - candidate["prepared_seconds"]
    if savings > 0:
        return max(1, int(np.floor(extra / savings)) + 1), None
    if savings < 0 and extra < 0:
        last = int(np.ceil(extra / savings)) - 1
        return (1, last) if last >= 1 else (None, None)
    if savings == 0 and extra < 0:
        return 1, None
    return None, None


def crossover_rows(timing, mask_pair_timing):
    lookup = {(r["method"], r["variant"]): r for r in timing}
    mask_lookup = {(r["method"], r["variant"]): r for r in mask_pair_timing}
    comparisons = [((method, "exact_mean"), (method, "existing")) for method in MODE_KEYS]
    comparisons.extend((("greedy75", "exact_mean"), (method, variant))
                       for method in ("slow75", "slow91") for variant in ("existing", "exact_mean"))
    comparisons.extend((key, ("exact", "integer")) for key in lookup if key[0] != "exact")
    comparisons.extend((key, (key[0], "exact_mean")) for key in lookup if key[1] == "exact_mean_mask")
    for key, reference in comparisons:
        matched_mask_pair = key[1] == "exact_mean_mask" and reference[1] == "exact_mean"
        pair = mask_lookup if matched_mask_pair else lookup
        candidate, baseline = pair[key], pair[reference]
        first, last = interval_faster(candidate, baseline)
        first_cold, last_cold = interval_faster(
            {**candidate, "setup_seconds": candidate["setup_seconds"] + candidate["compiler_seconds"]},
            {**baseline, "setup_seconds": baseline["setup_seconds"] + baseline["compiler_seconds"]},
        )
        yield {
            "case": candidate["case"], "method": key[0], "variant": key[1],
            "reference_method": reference[0], "reference_variant": reference[1],
            "timing_round": "matched_mask" if matched_mask_pair else (
                "separate_rounds" if key[1] == "exact_mean_mask" else "primary"
            ),
            "first_faster_path_count_warm": first, "last_faster_path_count_warm": last,
            "first_faster_path_count_with_startup": first_cold,
            "last_faster_path_count_with_startup": last_cold,
            "prepared_runtime_ratio": candidate["prepared_seconds"] / baseline["prepared_seconds"],
        }


def raw_analytic(model, exact, reference, design, pairs):
    targets = moment_targets(model.mean, model.covariance, model.cross_covariance, design)
    errors = moment_errors(targets, exact)
    for label, locations in pairs.items():
        actual = np.stack([model.cross_covariance(a, b) for a, b in locations])
        expected = np.stack([reference.cross_covariance(a, b) for a, b in locations])
        errors[f"{label}_stacked"] = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    return errors


def tagged(rows, **context):
    return [{**context, **row} for row in rows]


def paired_comparison(first, second, **context):
    return [{**context, "metric": metric, **statistics}
            for metric, statistics in paired_block_comparisons(first, second).items()]


def run_case(case, frozen, args, compiler):
    spec = scenario(case)
    cfg = spec.config
    reference = FixedCountReference(cfg, spec.initial)
    reachable = reachable_reporting_bins(cfg, spec.initial)
    assert not np.any(reference.mean[~reachable] > 1e-12)
    design = EvaluationDesign.build(cfg.times)
    pairs = design_pairs(design)
    exact = moment_targets(reference.mean, reference.covariance, reference.cross_covariance, design)
    n, blocks = args.paths, args.blocks
    variants = (("exact", "integer"),) + tuple((m, v) for m in MODE_KEYS for v in ("existing", "exact_mean"))
    models, timing = timed_methods(spec, frozen, variants, compiler, args.quick, channel=800)
    exact_model, _ = models["exact", "integer"]
    exact_a, exact_b = [
        np.stack([exact_model.run_compiled(rng_for(case, channel, index)) for index in range(n)])
        for channel in (1, 2)
    ]
    assert np.all(exact_a[:, ~reachable] == 0) and np.all(exact_b[:, ~reachable] == 0)
    print(f"{case}: drew both independent exact ensembles ({n:,} paths each)", flush=True)
    scores, correction, reach_aggregate, decomposition = [], [], [], []
    support_rows, marginal_rows, paired_rows, checks, analytics, trigger = [], [], [], [], [], []

    def score(method, variant, stage, values, analytic_mean=None, raw=None, model=None, fallback_paths=None):
        label = {"case": case, "method": method, "variant": variant, "stage": stage}
        result = score_ensemble(
            values, exact_a, exact, design, n_particles=cfg.n_particles, blocks=blocks,
            projections=args.projections, seed=SEED,
        )
        support = reachability_rows(
            values, reference.mean, reachable, times=cfg.times, analytic_mean=analytic_mean,
            occupancy_tolerance=OCCUPANCY_TOLERANCE,
        )
        leakage = summarize_unreachable(support)
        marginal, bins = marginal_reachability_decomposition(
            exact_a, values, reference.mean, reference.variance, reachable,
            time_indices=design.distribution_indices,
        )
        support_rows.extend(tagged(support, **label))
        marginal_rows.extend(tagged(bins, **label))
        reach_aggregate.append({**label, **leakage})
        decomposition.append({**label, **marginal})
        result.update(label, paths=n)
        if raw is not None:
            moments = paired_correction(raw, values, reference, design, pairs, model, blocks)
            result.update(moments)
            correction.append({**label, **correction_metrics(raw, values, cfg.n_particles),
                               "fallback_paths": fallback_paths})
        scores.append(result)
        return result, support

    score("exact", "integer", "physical", exact_b)
    del exact_b
    masks_to_time = []
    for channel, method in enumerate(MODE_KEYS, start=11):
        original, _ = models[method, "existing"]
        centered, _ = models[method, "exact_mean"]
        raw = np.empty((n, cfg.n_steps, reachable.shape[1]), dtype=float)
        for index in range(n):
            raw[index] = original.run_raw(rng_for(case, channel, index)).counts
        shifted = centered.shift_raw_counts(raw)
        paired_check = centered.run_raw(rng_for(case, channel, 0)).counts
        np.testing.assert_allclose(shifted[0], paired_check, rtol=0, atol=3e-11)
        np.testing.assert_allclose(centered.mean, reference.mean, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(centered.model._one_step_factors, original.model._one_step_factors)
        np.testing.assert_array_equal(centered.model._innovation_covariances, original.model._innovation_covariances)
        np.testing.assert_array_equal(centered.model._innovation_factors, original.model._innovation_factors)
        cov_diff = float(np.max(np.abs(centered.covariance - original.covariance)))
        lag_diff = float(max(np.max(np.abs(centered.cross_covariance(a, b) - original.cross_covariance(a, b)))
                             for label in GROUPS[1:] for a, b in pairs[label]))
        assert cov_diff == lag_diff == 0.0
        checks.append({
            "case": case, "method": method, "evolving_states": centered.evolving_state_dimension,
            "largest_raw_mean_discrepancy": float(np.max(np.abs(centered.mean - reference.mean))),
            "largest_raw_expected_mass_error": float(np.max(np.abs(centered.mean.sum(axis=1) - cfg.n_particles))),
            "max_initial_deterministic_error": float(np.max(np.abs(shifted[0, 0] - reference.mean[0]))),
            "largest_covariance_discrepancy": cov_diff, "largest_lag_covariance_discrepancy": lag_diff,
            "equal_drift_innovations_and_factors": True,
            "max_absolute_mean_over_unreachable_raw": float(np.max(np.abs(centered.mean[~reachable]))),
            "largest_raw_sd_in_unreachable_bins": float(np.max(np.sqrt(centered.variance[~reachable]))),
        })
        raw_scores, physical_scores = {}, {}
        for variant, values, model in (("existing", raw, original), ("exact_mean", shifted, centered)):
            analytics.append({"case": case, "method": method, "variant": variant,
                              **raw_analytic(model, exact, reference, design, pairs)})
            raw_scores[variant], _ = score(method, variant, "raw", values, analytic_mean=model.mean)
            physical = np.empty_like(values)
            falls = 0
            for index, row in enumerate(values):
                physical[index], diagnostic = compiled_warm_simplex_bank_counts_with_diagnostics(row, cfg.n_particles)
                falls += diagnostic.used_fallback
            physical_scores[variant], _ = score(
                method, variant, "physical", physical, raw=values, model=model, fallback_paths=falls
            )
            if variant == "exact_mean":
                maximum = 0.0
                for first in range(0, n, 256):
                    # Accumulate probabilities below, using integer counts first.
                    chunk = np.count_nonzero(physical[first:first + 256, ~reachable] >= 1.0, axis=0)
                    if first == 0:
                        positives = chunk
                    else:
                        positives += chunk
                if positives.size:
                    maximum = float(positives.max() / n)
                run_mask = maximum >= MASK_TRIGGER
                trigger.append({"case": case, "method": method, "max_unreachable_probability_ge_one": maximum,
                                "run_mask": run_mask})
                if run_mask:
                    mask = ReachabilitySimplexBank(reachable, cfg.n_particles)
                    masked = np.empty_like(values)
                    mask_falls = 0
                    for index, row in enumerate(values):
                        masked[index], diag = mask.counts_with_diagnostics(row)
                        mask_falls += diag.used_fallback
                    assert np.all(masked[:, ~reachable] == 0)
                    masked_score, _ = score(
                        method, "exact_mean_mask", "physical", masked,
                        raw=values, model=model, fallback_paths=mask_falls,
                    )
                    masks_to_time.append((method, "exact_mean_mask"))
                    paired_rows.extend(paired_comparison(
                        physical_scores[variant], masked_score,
                        case=case, method=method, stage="physical", comparison="mask_minus_exact_mean",
                    ))
                    del masked
            del physical
            print(f"{case}: scored {method} {variant} (raw and physical)", flush=True)
        for stage, stage_scores in (("raw", raw_scores), ("physical", physical_scores)):
            paired_rows.extend(paired_comparison(
                stage_scores["existing"], stage_scores["exact_mean"],
                case=case, method=method, stage=stage, comparison="exact_mean_minus_existing",
            ))
        del raw, shifted

    mask_pair_timing = []
    if masks_to_time:
        mask_pairs = tuple(key for method, variant in masks_to_time
                           for key in ((method, "exact_mean"), (method, variant)))
        _, mask_pair_timing = timed_methods(spec, frozen, mask_pairs, compiler, args.quick, channel=920)
        for row in mask_pair_timing:
            if row["variant"] == "exact_mean_mask":
                timing.append(row)
    summary = []
    for result in scores:
        pooled = result["pooled"]
        summary.append({
            **{key: result[key] for key in ("case", "method", "variant", "stage", "paths")},
            **{f"pooled_{key}": value for key, value in pooled["moment_errors"].items()},
            **pooled["distribution"], **pooled["tail"], **pooled["support"],
            **{
                f"{kind}_{metric}_{stat}": value
                for kind in ("crossfit", "control_variate", "control_variate_stacked")
                for metric, parts in result.get(kind, {}).items()
                for stat, value in parts.items() if stat in {"estimate", "ci95_lower", "ci95_upper"}
            },
        })
    write_csv(args.output_dir / f"{case}_reachability_by_frame_bin.csv", support_rows)
    write_csv(args.output_dir / f"{case}_distribution_by_frame_bin.csv", marginal_rows)
    return {
        "case": case, "paths": n, "initial_origins": list(zip(reference.origins.tolist(), reference.cohort_counts.tolist())),
        "actual_lags_us": design.lag_times_us, "summary": summary,
        "scores": scores, "raw_analytic": analytics, "identity_checks": checks, "corrections": correction,
        "unreachable_summary": reach_aggregate, "marginal_decomposition": decomposition,
        "paired_effects": paired_rows, "mask_trigger": trigger, "timing": timing,
        "mask_pair_timing": mask_pair_timing,
        "break_even": list(crossover_rows(timing, mask_pair_timing)),
    }


def pareto_plots(cases, output):
    fig, axes = plt.subplots(len(cases), 3, figsize=(13, 7), squeeze=False)
    metrics = (
        ("control_variate_stacked_covariance_estimate", "Same-time covariance error", 100),
        ("control_variate_stacked_lag_20_estimate", "Lag 19.83 µs covariance error", 100),
        ("marginal_normalized_wasserstein", "Marginal normalized Wasserstein", 1),
    )
    colors = {"slow75": "#3065a3", "greedy75": "#b44254", "slow91": "#038075", "exact": "#222222"}
    names = {"slow75": "Slow M75", "greedy75": "Greedy M75", "slow91": "Slow M91", "exact": "Exact walk"}
    markers = {"existing": "o", "exact_mean": "D", "exact_mean_mask": "s", "integer": "*"}
    for i, case in enumerate(cases):
        timing = {(row["method"], row["variant"]): row for row in case["timing"]}
        physical = [row for row in case["summary"] if row["stage"] == "physical"]
        for j, (metric, title, units) in enumerate(metrics):
            ax = axes[i, j]
            points = []
            for row in physical:
                method, variant = row["method"], row["variant"]
                x = 1000 * timing[method, variant]["prepared_seconds"]
                y = units * (0.0 if method == "exact" and units == 100 else row[metric])
                points.append((x, y))
                ax.scatter(x, y, s=46, marker=markers[variant], color=colors[method], zorder=3)
                if units == 100 and method != "exact":
                    prefix = metric.removesuffix("estimate")
                    low, high = units * row[prefix + "ci95_lower"], units * row[prefix + "ci95_upper"]
                    ax.errorbar(x, y, yerr=[[max(0, y - low)], [max(0, high - y)]],
                                fmt="none", color=colors[method], capsize=2, alpha=0.65, zorder=2)
            frontier = sorted((x, y) for x, y in points if not any(
                a <= x and b <= y and (a < x or b < y) for a, b in points
            ))
            ax.plot(*zip(*frontier), color="0.6", lw=1, zorder=1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            if j == 1:
                ax.set_yscale("symlog", linthresh=0.025)
                ax.set_ylim(bottom=-0.002)
            elif j == 2 and all(y > 0 for _, y in points):
                ax.set_yscale("log")
            ax.margins(x=0.07, y=0.12)
            ax.set_title(title + (" (%)" if units == 100 else ""), fontsize=11)
            ax.set_xlabel("Prepared physical trajectory (ms)")
            if j == 0:
                ax.set_ylabel({"impulse": "Original impulse", "distributed": "Nine fixed origins"}[case["case"]])
            ax.grid(alpha=0.22)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=color, marker="o", linestyle="None", label=names[name])
               for name, color in colors.items()]
    handles += [Line2D([], [], color="#444444", marker=marker, linestyle="None", label=variant.replace("_", " "))
                for variant, marker in markers.items()]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(output / "accuracy_runtime_pareto.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/exact_mean_reconstruction")
    parser.add_argument("--paths", type=int, default=3600)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--projections", type=int, default=64)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.paths, args.blocks, args.projections = 24, 4, 4
    if args.blocks < 4 or args.paths < 2 * args.blocks or args.paths % args.blocks:
        parser.error("paths must split evenly into at least four blocks of at least two")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "paths_per_variant": args.paths, "blocks": args.blocks, "projections": args.projections,
        "quick": args.quick, "seed": SEED, "mask_trigger_probability_ge_one_particle": MASK_TRIGGER,
        "occupancy_tolerance": OCCUPANCY_TOLERANCE, "mode_sets": load_modes(),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    protocol_path = args.output_dir / "protocol.json"
    if protocol_path.exists() and (not args.resume or json.loads(protocol_path.read_text()) != protocol):
        parser.error("output exists; use --resume with identical arguments or choose another directory")
    write_json(protocol_path, protocol)
    compiler = {}
    cases = []
    for case in CASES:
        checkpoint = args.output_dir / f"{case}.json"
        if args.resume and checkpoint.exists():
            result = json.loads(checkpoint.read_text())
            crossovers = list(crossover_rows(result["timing"], result["mask_pair_timing"]))
            if crossovers != result["break_even"]:
                result["break_even"] = crossovers
                write_json(checkpoint, result)
        else:
            if not compiler:
                started = perf_counter()
                import numba  # noqa: F401
                compiler["import"] = perf_counter() - started
                for name, warm in (("exact", compile_fixed_count_walk_kernel),
                                   ("simplex", compile_warm_simplex_kernel),
                                   ("mask", compile_reachability_simplex_kernel)):
                    started = perf_counter()
                    warm()
                    compiler[name] = perf_counter() - started
            result = run_case(case, protocol["mode_sets"], args, compiler)
            write_json(checkpoint, result)
        cases.append(result)
    for key in ("summary", "raw_analytic", "identity_checks", "corrections", "unreachable_summary",
                "marginal_decomposition", "paired_effects", "mask_trigger", "timing", "mask_pair_timing",
                "break_even"):
        write_csv(args.output_dir / f"{key}.csv", [row for case in cases for row in case[key]])
    write_json(args.output_dir / "results.json", {"protocol": protocol, "cases": cases})
    pareto_plots(cases, args.output_dir)
    print(f"Finished {len(cases)} cases at {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
