"""Audit the common physical readout on held-out matched-capacity trajectories."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from inspect import getsourcelines
from pathlib import Path
from time import perf_counter

from run_matched_capacity import CASES, ROOT, path_rng, prepare, scenario, write_csv

import numpy as np

from eigendiffusion.compiled_simplex import (
    _MAX_ADJUSTED_L1,
    _warm_simplex_kernel,
    compile_warm_simplex_kernel,
    compiled_warm_simplex_bank_counts_with_diagnostics,
)
from eigendiffusion.readouts import simplex_bank_readout
from eigendiffusion.spatial_linear_memory import compile_spatial_linear_memory


METHODS = ("M75", "M100", "VAR6")
CHANNEL = 850


def _trace_failed_guard(values: np.ndarray, total_mass: int, compiled_row: int) -> str:
    """Identify the guard in the same kernel's Python source for a fallback."""

    failing_line = None
    active_size = None
    source, first_line = getsourcelines(_warm_simplex_kernel)

    def record_return(frame, event, result):
        nonlocal failing_line, active_size
        if event == "return" and result == compiled_row:
            failing_line = frame.f_lineno
            active_size = frame.f_locals.get("active_size")
        return record_return

    def enter_kernel(frame, event, _argument):
        if event == "call" and frame.f_code is _warm_simplex_kernel.__code__:
            frame.f_trace_lines = False
            return record_return
        return None

    output = np.empty_like(values)
    stub = np.empty((0, values.shape[1]))
    previous_trace = sys.gettrace()
    try:
        sys.settrace(enter_kernel)
        _warm_simplex_kernel(values, float(total_mass), output, stub, stub)
    finally:
        sys.settrace(previous_trace)
    if failing_line is None:
        return "compiled-only numerical branch"

    guard = source[failing_line - first_line - 1].strip()
    if "not certified" in guard:
        return "zero active set" if active_size == 0 else "support not certified"
    for marker, label in (
        ("adjusted_l1", "adjusted row L1 limit"),
        ("threshold", "initial threshold not finite"),
        ("corrected", "mass correction infeasible"),
        ("residual", "residual not finite"),
    ):
        if marker in guard:
            return label
    return guard


def _model_rows(case: str, case_index: int, method: str, method_index: int, paths: int):
    spec = scenario(case)
    model = prepare(method, spec)
    total = spec.config.n_particles
    limit = max(_MAX_ADJUSTED_L1, 2.0 * total)
    channel = CHANNEL + method_index
    model.run_raw(path_rng(case_index, channel, paths))
    for index in range(paths):
        rng = path_rng(case_index, channel, index)
        start = perf_counter()
        trajectory = model.run_raw(rng)
        raw_seconds = perf_counter() - start
        raw = trajectory if method.startswith("VAR") else trajectory.counts

        start = perf_counter()
        corrected, diagnostic = compiled_warm_simplex_bank_counts_with_diagnostics(raw, total)
        readout_seconds = perf_counter() - start

        ledger = simplex_bank_readout(raw, total)
        adjusted_l1 = np.abs(ledger.adjusted_inputs).sum(axis=1)
        row = diagnostic.fallback_row
        if row is None:
            reason = ""
        elif adjusted_l1[row] > limit:
            reason = "adjusted row L1 limit"
        else:
            reason = _trace_failed_guard(raw, total, row)
        yield {
            "case": case,
            "method": method,
            "path": index,
            "rng_channel": channel,
            "raw_seconds": raw_seconds,
            "readout_seconds": readout_seconds,
            "used_fallback": diagnostic.used_fallback,
            "first_fallback_row_zero_based": row,
            "fallback_rows_replayed": diagnostic.fallback_rows,
            "fallback_reason": reason,
            "adjusted_l1_at_first_fallback": None if row is None else float(adjusted_l1[row]),
            "adjusted_l1_guard": limit,
            "max_adjusted_l1": float(adjusted_l1.max()),
            "max_residual_l1": float(ledger.residual_l1.max()),
            "raw_minimum": float(raw.min()),
            "raw_negative_fraction": float(np.mean(raw < 0.0)),
            "raw_max_mass_error": float(np.max(np.abs(raw.sum(axis=1) - total))),
            "corrected_minimum": float(corrected.min()),
            "corrected_max_mass_error": float(np.max(np.abs(corrected.sum(axis=1) - total))),
        }


def _summarize(rows):
    flagged = [row for row in rows if row["used_fallback"]]
    reasons = Counter(row["fallback_reason"] for row in flagged)
    first_rows = [row["first_fallback_row_zero_based"] for row in flagged]

    def median_timing(values, key):
        return None if not values else 1e3 * statistics.median(row[key] for row in values)

    return {
        "case": rows[0]["case"],
        "method": rows[0]["method"],
        "paths": len(rows),
        "fallback_paths": len(flagged),
        "fallback_rate": len(flagged) / len(rows),
        "median_first_fallback_row_zero_based": statistics.median(first_rows) if flagged else None,
        "min_first_fallback_row_zero_based": min(first_rows) if flagged else None,
        "max_first_fallback_row_zero_based": max(first_rows) if flagged else None,
        "fallback_reasons": json.dumps(reasons, sort_keys=True),
        "median_raw_ms": median_timing(rows, "raw_seconds"),
        "median_readout_ms": median_timing(rows, "readout_seconds"),
        "median_fallback_readout_ms": median_timing(flagged, "readout_seconds"),
        "median_compiled_only_readout_ms": median_timing(
            [row for row in rows if not row["used_fallback"]], "readout_seconds"
        ),
        "adjusted_l1_guard": rows[0]["adjusted_l1_guard"],
        "max_adjusted_l1": max(row["max_adjusted_l1"] for row in rows),
        "max_adjusted_l1_at_first_fallback": (
            max(row["adjusted_l1_at_first_fallback"] for row in flagged) if flagged else None
        ),
        "max_residual_l1": max(row["max_residual_l1"] for row in rows),
        "raw_minimum": min(row["raw_minimum"] for row in rows),
        "mean_raw_negative_fraction": statistics.mean(row["raw_negative_fraction"] for row in rows),
        "raw_max_mass_error": max(row["raw_max_mass_error"] for row in rows),
        "corrected_minimum": min(row["corrected_minimum"] for row in rows),
        "corrected_max_mass_error": max(row["corrected_max_mass_error"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/matched_capacity")
    parser.add_argument("--paths", type=int, default=32)
    args = parser.parse_args()
    if args.paths < 1:
        parser.error("--paths must be positive")

    compile_warm_simplex_kernel()
    compile_spatial_linear_memory()
    rows, summaries = [], []
    for case_index, case in enumerate(CASES):
        for method_index, method in enumerate(METHODS):
            group = list(_model_rows(case, case_index, method, method_index, args.paths))
            rows.extend(group)
            summaries.append(_summarize(group))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "readout_audit.csv", summaries)
    write_csv(args.output_dir / "readout_audit_paths.csv", rows)
    print(f"Audited {len(rows)} paths. Wrote summary and path records to {args.output_dir}.")


if __name__ == "__main__":
    main()
