"""Residual-feedback projection onto each frame's reachable simplex face.

For eligible bin indices A(t), project ``x[t] + r[t-1]`` onto the simplex
with coordinates outside A(t) fixed to zero. The projection on that face
is the ordinary simplex projection of the eligible coordinates, since the
ineligible coordinates contribute a constant to the squared distance.

The residual is the *full* adjusted row minus this output. In particular,
ineligible coordinates retain their signed discrepancy and can participate
when they become eligible. For exact-mass inputs the ideal arithmetic
identity is ``r[t] = sum_{s<=t}(x[s]-y[s])``. As in the original bank, we
remove numerical mass drift from the last coordinate of the residual. The
ablation therefore constrains support without discarding the ledger or
altering the stochastic path. Its covariance can differ from the unmasked
output even though its underlying raw path is identical.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .compiled_simplex import (
    _MAX_ADJUSTED_L1,
    _run_compiled_bank,
    CompiledSimplexDiagnostics,
    CompiledSimplexResult,
    compiled_warm_simplex_disk_cache_enabled,
)
from .readouts import _validate_trajectory, simplex_bank_counts, simplex_bank_readout
from .simplex import _project_to_mass_simplex_prevalidated

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _masked_kernel(
    values: FloatArray,
    mass: float,
    reachable: BoolArray,
    outputs: FloatArray,
    residuals: FloatArray,
    adjusted_inputs: FloatArray,
) -> int:
    """Exact face projection, returning the first row needing NumPy replay."""
    frames, bins = values.shape
    residual = np.zeros(bins)
    adjusted = np.empty(bins)
    eligible = np.empty(bins)
    mass_guard = max(_MAX_ADJUSTED_L1, 2.0 * mass)
    collect_history = residuals.shape[0] > 0

    for t in range(frames):
        count = 0
        eligible_sum = 0.0
        eligible_l1 = 0.0
        minimum = np.inf
        for b in range(bins):
            value = values[t, b] + residual[b]
            if not np.isfinite(value):
                return t
            adjusted[b] = value
            if reachable[t, b]:
                eligible[count] = value
                count += 1
                eligible_sum += value
                eligible_l1 += abs(value)
                minimum = min(minimum, value)
        if eligible_l1 > mass_guard:
            return t

        # If all eligible coordinates stay positive, solve the mass equation
        # directly. Otherwise sort only the coordinates on the current face.
        threshold = (eligible_sum - mass) / count
        if minimum <= threshold:
            ordered = np.sort(eligible[:count])
            prefix = 0.0
            threshold = np.nan
            for k in range(count):
                value = ordered[count - 1 - k]
                prefix += value
                candidate = (prefix - mass) / (k + 1)
                if value > candidate:
                    threshold = candidate
        if not np.isfinite(threshold):
            return t

        output = outputs[t]
        output_sum = 0.0
        largest = 0
        for b in range(bins):
            output[b] = max(adjusted[b] - threshold, 0.0) if reachable[t, b] else 0.0
            output_sum += output[b]
            if output[b] > output[largest]:
                largest = b
        corrected = output[largest] + (mass - output_sum)
        if not np.isfinite(corrected) or corrected <= 0.0 or not reachable[t, largest]:
            return t
        output[largest] = corrected

        residual_sum = 0.0
        for b in range(bins):
            residual[b] = adjusted[b] - output[b]
            residual_sum += residual[b]
        residual[-1] -= residual_sum
        if not np.isfinite(residual[-1]):
            return t
        if collect_history:
            residuals[t] = residual
            adjusted_inputs[t] = adjusted
    return -1


@lru_cache(maxsize=1)
def _compiled_masked():
    try:
        from numba import config, njit
    except Exception as exc:
        raise RuntimeError("Compiled reachability projection requires a working Numba installation.") from exc
    if config.DISABLE_JIT:
        raise RuntimeError("Compiled reachability projection requires Numba JIT to be enabled.")
    return njit(cache=compiled_warm_simplex_disk_cache_enabled())(_masked_kernel)


def compile_reachability_simplex_kernel() -> None:
    """Warm the compiled face projector so startup can be timed separately."""
    raw = np.asarray([[1.0, 0.0]])
    reachable = np.asarray([[True, False]])
    reachable.flags.writeable = False
    scratch = np.empty((0, 2))
    _compiled_masked()(raw, 1.0, reachable, np.empty_like(raw), scratch, scratch)


def _numpy_masked(
    values: FloatArray,
    mass: float,
    reachable: BoolArray,
    outputs: FloatArray,
    residuals: FloatArray,
    adjusted_inputs: FloatArray,
) -> None:
    residual = np.zeros(values.shape[1])
    collect_history = residuals.shape[0] > 0
    for t, eligible in enumerate(reachable):
        adjusted = values[t] + residual
        local_input = adjusted[eligible]
        local = np.empty_like(local_input)
        _project_to_mass_simplex_prevalidated(local_input, mass, local)
        outputs[t].fill(0.0)
        outputs[t, eligible] = local
        residual = adjusted - outputs[t]
        residual[-1] -= float(residual.sum())
        if collect_history:
            residuals[t] = residual
            adjusted_inputs[t] = adjusted


class ReachabilitySimplexBank:
    """Prepare and reuse the reachable support for any paths on one schedule.

    Set ``compiled=False`` for a NumPy reference execution. The normal
    compiled path sorts eligible coordinates as needed. Its fallback count
    refers to numerical guards requiring full replay with the NumPy bank,
    independently of how many rows used sorting in the compiled path.
    """

    def __init__(self, reachable: BoolArray, total_mass: int, *, compiled: bool = True):
        mask = np.asarray(reachable)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[1] < 2:
            raise ValueError("reachable must be a Boolean (frames, bins) array with at least two bins")
        if np.any(~mask.any(axis=1)):
            raise ValueError("at least one bin must be reachable in each frame")
        if not np.isfinite(total_mass) or total_mass <= 0:
            raise ValueError("total_mass must be finite and positive")
        self.reachable = mask.copy(order="C")
        self.reachable.flags.writeable = False
        self.total_mass = total_mass
        self.compiled = compiled
        self._all_reachable = bool(mask.all())

    def _run(self, raw_counts: FloatArray, *, collect_history: bool):
        values = _validate_trajectory(raw_counts, self.total_mass)
        if values.shape != self.reachable.shape:
            raise ValueError("raw counts and reachable mask must have the same shape")
        if self._all_reachable:
            if self.compiled:
                return _run_compiled_bank(values, self.total_mass, collect_history=collect_history)
            diagnostics = CompiledSimplexDiagnostics(len(values), None)
            if collect_history:
                bank = simplex_bank_readout(values, self.total_mass)
                return bank.counts, bank.residuals, bank.adjusted_inputs, diagnostics
            empty = np.empty((0, values.shape[1]))
            return simplex_bank_counts(values, self.total_mass), empty, empty, diagnostics

        values = np.require(values, requirements=("C", "A", "W"))
        counts = np.empty_like(values)
        history_shape = values.shape if collect_history else (0, values.shape[1])
        residuals = np.empty(history_shape)
        adjusted_inputs = np.empty(history_shape)
        mass = float(self.total_mass)
        failed_row = -1
        if self.compiled:
            failed_row = _compiled_masked()(
                values, mass, self.reachable, counts, residuals, adjusted_inputs
            )
        if not self.compiled or failed_row >= 0:
            _numpy_masked(values, mass, self.reachable, counts, residuals, adjusted_inputs)
            if (
                not np.all(np.isfinite(counts))
                or np.any(counts < 0.0)
                or not np.allclose(counts.sum(axis=1), mass, rtol=0.0, atol=1.0e-10)
            ):
                raise RuntimeError("NumPy fallback did not produce a feasible reachable simplex trajectory")
        diagnostics = CompiledSimplexDiagnostics(
            total_rows=len(values), fallback_row=None if failed_row == -1 else failed_row
        )
        return counts, residuals, adjusted_inputs, diagnostics

    def counts(self, raw_counts: FloatArray) -> FloatArray:
        """Return only the feasible counts, using a rolling residual ledger."""
        return self.counts_with_diagnostics(raw_counts)[0]

    def counts_with_diagnostics(
        self, raw_counts: FloatArray
    ) -> tuple[FloatArray, CompiledSimplexDiagnostics]:
        """Return counts and any compiled numerical fallback."""
        counts, _, _, diagnostics = self._run(raw_counts, collect_history=False)
        return counts, diagnostics

    def readout(self, raw_counts: FloatArray) -> CompiledSimplexResult:
        """Return counts, adjusted inputs and the full carried residuals."""
        counts, residuals, adjusted_inputs, _ = self._run(raw_counts, collect_history=True)
        return CompiledSimplexResult(counts, residuals, adjusted_inputs)


def reachability_simplex_bank_readout(
    raw_counts: FloatArray,
    total_mass: int,
    reachable: BoolArray,
    *,
    compiled: bool = True,
) -> CompiledSimplexResult:
    """Project a trajectory with a supplied support schedule and keep the ledger."""
    return ReachabilitySimplexBank(reachable, total_mass, compiled=compiled).readout(raw_counts)
