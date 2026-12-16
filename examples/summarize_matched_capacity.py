"""Render matched-capacity result tables and accuracy–runtime figures from JSON."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eigendiffusion-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, ScalarFormatter


COVARIANCES = ("covariance", "lag_1", "lag_5", "lag_20")
TOLERANCES = (0.02, 0.05, 0.10)
COHORTS = (1, 100, 1_000)
EXACT = ("exact", "exact_numpy")
CASE_LABELS = {
    "impulse": "Original impulse",
    "boundary": "Near-boundary impulse",
    "two_impulses": "Two fixed impulses",
    "distributed": "Distributed fixed initial counts",
    "impulse_200": "Original impulse, 200 µs",
}
STYLES = {
    "modal": ("#3065a3", "D", "Spectral modes"),
    "uniform": ("#bd642b", "^", "Uniform spatial cells"),
    "calibrated": ("#117768", "s", "Calibrated spatial cells"),
    "history": ("#8b4c9b", "P", "Spatial cell histories"),
    "linear": ("#ad3153", "o", "Spatial autoregression"),
    "exact": ("#252a32", "*", "Exact integer walk"),
}


def family(method):
    if method in EXACT:
        return "exact"
    if method.startswith("VAR"):
        return "linear"
    return {"M": "modal", "U": "uniform", "K": "calibrated", "H": "history"}[method[0]]


def corrected(method):
    return family(method) in ("modal", "linear")


def analytic_error(value):
    """Treat analytically zero values as ties at the scale of roundoff."""

    return 0.0 if value is not None and abs(value) < 1e-12 else value


def physical_error(case, method, metric, rule):
    if not corrected(method):
        return analytic_error(case["analytic"][method][metric])
    score = case["scores"].get(method)
    if score is None:
        return None
    field = "estimate" if rule == "point" else "ci95_upper"
    return score["crossfit"][metric][field]


def eligible_frontier(errors, times):
    """Find the nondominated physical outputs for one error metric."""

    frontier = set()
    for method, error in errors.items():
        if error is None:
            continue
        dominated = any(
            value is not None
            and value <= error
            and times[other] <= times[method]
            and (value < error or times[other] < times[method])
            for other, value in errors.items()
        )
        if not dominated:
            frontier.add(method)
    return frontier


def _csv_writer(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    if fields:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _interval_winning_paths(candidate, reference, *, cold):
    """Integer path-count interval where modeled candidate runtime is strictly lower."""

    setup_delta = candidate["setup_seconds"] - reference["setup_seconds"]
    if cold:
        setup_delta += candidate["compiler_seconds"] - reference["compiler_seconds"]
    savings = reference["prepared_seconds"] - candidate["prepared_seconds"]
    if savings > 0:
        return max(1, math.floor(setup_delta / savings) + 1), None
    if savings == 0:
        return (1, None) if setup_delta < 0 else (None, None)
    last = math.ceil(setup_delta / savings) - 1
    return (1, last) if last >= 1 else (None, None)


def _runtime_rows(case):
    references = {name: case["runtime"][name] for name in EXACT if name in case["runtime"]}
    rss = {row["method"]: row for row in case["rss"]}
    for method, data in case["runtime"].items():
        row = {"case": case["case"], "method": method, "family": family(method), **data}
        if "cells_per_reporting_bin" in row and row["cells_per_reporting_bin"] is not None:
            row["cells_per_reporting_bin"] = json.dumps(row["cells_per_reporting_bin"])
        row.update({key: value for key, value in rss.get(method, {}).items() if key != "method"})
        for name, ref in references.items():
            row[f"prepared_speedup_vs_{name}"] = ref["prepared_seconds"] / data["prepared_seconds"]
            for cold in (False, True):
                first, last = _interval_winning_paths(data, ref, cold=cold)
                suffix = f"vs_{name}_{'cold' if cold else 'warm_compiler'}"
                row[f"faster_{suffix}"] = first is not None
                row[f"first_faster_paths_{suffix}"] = first
                row[f"last_faster_paths_{suffix}"] = last
        yield row


def _point_rows(case):
    for method, row in case["analytic"].items():
        scores = case["scores"].get(method, {})
        raw_scope = "before nonlinear readout" if corrected(method) else "physical count law"
        yield {
            "case": case["case"],
            "method": method,
            "family": family(method),
            "state_dimension": case["runtime"][method]["state_dimension"],
            "original_cohorts": case["runtime"][method].get("evolving_origin_cohorts"),
            "prepared_seconds": case["runtime"][method]["prepared_seconds"],
            "analytic_scope": raw_scope,
            "validation_paths": scores.get("runs"),
            **{f"analytic_{key}": v for key, v in row.items()},
            **{
                f"crossfit_{field}_{key}": value
                for field, estimate in scores.get("crossfit", {}).items()
                for key, value in estimate.items()
            },
        }


def _ensemble_scores(case):
    yield from case["scores"].items()
    floor = case.get("exact_pilot_sampling_floor")
    if floor:
        yield "exact_pilot_floor", floor


def _ensemble_rows(case):
    for method, scores in _ensemble_scores(case):
        for row in [scores["pooled"], *scores["blocks"]]:
            yield {
                "case": case["case"], "method": method, "block": row.get("block", "pooled"),
                "runs": row["runs"],
                **{
                    f"{group}_{field}": value
                    for group in ("moment_errors", "distribution", "tail", "support")
                    for field, value in row[group].items()
                },
            }


def _pareto_rows(case):
    methods = case["runtime"]
    times = {name: runtime["prepared_seconds"] for name, runtime in methods.items()}
    for rule in ("point", "upper"):
        for metric in COVARIANCES:
            errors = {name: physical_error(case, name, metric, rule) for name in methods}
            frontier = eligible_frontier(errors, times)
            for name, error in errors.items():
                yield {
                    "case": case["case"], "error_metric": metric,
                    "corrected_output_rule": rule, "method": name,
                    "error_source": "corrected cross-fit" if corrected(name) else "analytic",
                    "output_support": "continuous" if corrected(name) else "integer",
                    "relative_error": error, "prepared_seconds": times[name],
                    "pareto_frontier": name in frontier if error is not None else None,
                }


def _tolerance_rows(case):
    methods = case["runtime"]
    for rule in ("point", "upper"):
        errors = {
            name: {metric: physical_error(case, name, metric, rule) for metric in COVARIANCES}
            for name in methods
        }
        for tolerance in TOLERANCES:
            for requirement in (*COVARIANCES, "all_covariances"):
                selected_metrics = COVARIANCES if requirement == "all_covariances" else (requirement,)
                eligible = [
                    name for name in methods
                    if all(errors[name][metric] is not None and errors[name][metric] <= tolerance
                           for metric in selected_metrics)
                ]

                def execution_cost(name, count):
                    timing = methods[name]
                    if count is None:
                        return timing["prepared_seconds"]
                    return (timing["compiler_seconds"] + timing["setup_seconds"]
                            + count * timing["prepared_seconds"])

                for count in (None, *COHORTS):
                    winner = min(eligible, key=lambda name: execution_cost(name, count), default=None)
                    yield {
                        "case": case["case"], "requirement": requirement,
                        "relative_tolerance": tolerance, "corrected_output_rule": rule,
                        "runtime_scope": "prepared path" if count is None else "modeled cold total",
                        "paths": count, "eligible_methods": " ".join(eligible),
                        "fastest_method": winner,
                        "winner_output_support": (
                            ("continuous" if corrected(winner) else "integer") if winner else None
                        ),
                        "seconds": execution_cost(winner, count) if winner else None,
                        **({f"relative_error_{key}": value for key, value in errors[winner].items()}
                           if winner else {}),
                    }


def export_tables(cases, output):
    """Materialize focused and long-form CSVs from the complete case data."""

    point_rows = [row for case in cases for row in _point_rows(case)]
    _csv_writer(output / "analytic_and_corrected.csv", point_rows)
    matched = {"M75", "M100", "U75", "U100", "K75", "K100", *EXACT}
    _csv_writer(output / "matched_states.csv", [
        row for row in point_rows if row["case"] == "impulse" and row["method"] in matched
    ])
    _csv_writer(output / "generalization.csv", [row for row in point_rows if row["case"] != "impulse"])
    _csv_writer(output / "spatial_memory.csv", [
        row for row in point_rows if row["family"] in ("history", "linear")
    ])
    _csv_writer(output / "independent_ensembles.csv", [row for case in cases for row in _ensemble_rows(case)])
    _csv_writer(output / "ensemble_block_intervals.csv", [
        {"case": case["case"], "method": method, "metric": metric, **row}
        for case in cases
        for method, score in _ensemble_scores(case)
        for metric, row in score["block_summary"].items()
    ])
    _csv_writer(output / "runtime_and_memory.csv", [row for case in cases for row in _runtime_rows(case)])
    for source, filename in (("raw_timings", "timing_samples.csv"), ("cohort_timings", "cohort_timings.csv")):
        _csv_writer(output / filename, [
            {"case": case["case"], **row} for case in cases for row in case[source]
        ])
    _csv_writer(output / "pareto_frontiers.csv", [row for case in cases for row in _pareto_rows(case)])
    _csv_writer(output / "covariance_tolerance_choices.csv", [
        row for case in cases for row in _tolerance_rows(case)
    ])


def _label(method):
    return {"exact": "Compiled", "exact_numpy": "NumPy"}.get(method, method)


def _plot_case(case, output, mode):
    methods = case["runtime"]
    times = {name: 1e3 * row["prepared_seconds"] for name, row in methods.items()}
    focus = {"K13", "K75", "K100", "M75", "M100", *case["selected"], *EXACT}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.1), sharex=True)

    for axis, metric in zip(axes.flat, COVARIANCES, strict=True):
        errors = {name: physical_error(case, name, metric, "point") for name in methods}
        upper_errors = [physical_error(case, name, metric, "upper") for name in methods]
        upper_limit = max(135.0, 130.0 * max(error for error in upper_errors if error is not None))
        frontier = sorted(eligible_frontier(errors, times), key=times.get)
        axis.plot([times[name] for name in frontier], [100 * errors[name] for name in frontier],
                  color="#adb4be", linewidth=1.1, zorder=1)
        for key in ("modal", "linear"):
            names = sorted((name for name in methods if family(name) == key), key=times.get)
            raw_points = [(times[name], case["analytic"][name][metric]) for name in names]
            raw_points = [(x, 100 * analytic_error(error)) for x, error in raw_points if error is not None]
            if raw_points:
                xs, ys = zip(*raw_points, strict=True)
                color, marker, _ = STYLES[key]
                axis.plot(xs, ys, color=color, marker=marker, markerfacecolor="white",
                          markeredgewidth=1.0, markersize=5, linewidth=1, linestyle="--", zorder=3)

        for index, (name, estimate) in enumerate(errors.items()):
            if estimate is None:
                continue
            color, marker, _ = STYLES[family(name)]
            if name == "exact_numpy":
                marker = "X"
            x, y = times[name], 100 * estimate
            axis.scatter(x, y, s=45 if marker != "*" else 72, marker=marker,
                         facecolor=color, edgecolor="white", linewidth=0.55, zorder=5)
            score = case["scores"].get(name)
            if corrected(name) and score:
                interval = score["crossfit"][metric]
                if interval["ci95_upper"] is not None:
                    bottom, top = 100 * interval["ci95_lower"], 100 * interval["ci95_upper"]
                    axis.errorbar(x, y, yerr=[[max(y - bottom, 0)], [max(top - y, 0)]],
                                  fmt="none", color=color, linewidth=0.9, capsize=2, zorder=4)
            zero_overlap = metric == "covariance" and name not in {"K13", *EXACT} and y == 0
            if name in focus and not zero_overlap:
                offset = 9 if y < 40 and (y < 0.001 or index % 2 == 0) else -14
                axis.annotate(_label(name), (x, y), xytext=(3, offset), textcoords="offset points",
                              color=color, fontsize=8, annotation_clip=False, zorder=6)

        for threshold in TOLERANCES:
            axis.axhline(100 * threshold, color="#cbd0d7", linestyle=":", linewidth=0.8, zorder=0)
        title = ("Same-time covariance" if metric == "covariance"
                 else f"Lag covariance · {case['actual_lags_us'][metric]:.2f} µs")
        axis.set_title(title, loc="left", fontsize=11, color="#252a32", fontweight="semibold")
        axis.set_xscale("log")
        axis.set_yscale("symlog", linthresh=0.001, linscale=0.6)
        axis.set_ylim(-0.00045, upper_limit)
        axis.set_yticks([0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.grid(axis="x", which="major", linewidth=0.5, color="#e8ebef")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#d8dce2")
        axis.tick_params(labelsize=8, color="#d8dce2", labelcolor="#3f4752")
    axes[0, 0].set_ylabel("Relative covariance error (%)")
    axes[1, 0].set_ylabel("Relative covariance error (%)")
    for axis in axes[1, :]:
        axis.set_xlabel("Prepared trajectory runtime (ms)")

    case_title = CASE_LABELS.get(case["case"], case["case"])
    fig.text(0.09, 0.964, case_title, fontsize=19, weight="semibold", color="#252a32")
    fig.text(0.09, 0.932, "Same 13 reporting bins for all methods" +
             (" · smoke-run estimates" if mode == "quick" else ""), fontsize=10, color="#4f5966")
    handles = [
        Line2D([0], [0], color=color, marker=marker, linestyle="", label=label, markersize=7)
        for key, (color, marker, label) in STYLES.items() if any(family(name) == key for name in methods)
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.085, 0.074),
               frameon=False, fontsize=8.5, ncol=3, columnspacing=1.8)
    fig.text(0.09, 0.053, "Filled markers show physical outputs. Whiskers show diagnostic 95% intervals for corrected outputs. Dotted guides mark 2%, 5%, and 10%.", fontsize=8, color="#4f5966")
    fig.text(0.09, 0.031, "Open markers show analytic Gaussian errors before correction at the physical runtime. Gray lines join the point-estimate frontier.", fontsize=8, color="#4f5966")
    fig.subplots_adjust(left=0.09, right=0.95, top=0.88, bottom=0.20, wspace=0.23, hspace=0.26)
    path = output / f"pareto_{case['case']}.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Campaign results.json")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the results file's directory")
    args = parser.parse_args()
    output = args.output_dir or args.results.parent
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads(args.results.read_text(encoding="utf-8"))
    cases = result["cases"]
    export_tables(cases, output)
    for case in cases:
        _plot_case(case, output, result["protocol"].get("mode"))


if __name__ == "__main__":
    main()
