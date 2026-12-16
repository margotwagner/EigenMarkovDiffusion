"""Spatial count chains with arbitrary aligned partitions and finite histories.

The calibrated order-k chain uses the exact conditional next-cell law given
the last k cells. Its state consists of particle counts indexed by those
histories. At initialization the first cell pads the history, and calibration
uses only the actual observations until the history is full. Distinct fixed
origin cohorts use distinct conditionals. Consequently calibration preserves
each cohort's k+1-frame window law wherever the entire window is present.
Longer joint laws are a genuine approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from .coarse_spatial import compiled_coarse_spatial_disk_cache_enabled
from .config import DiffusionConfig
from .references import random_walk_transition_matrix

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NestedPartition:
    cell_starts: IntArray
    cell_stops: IntArray
    node_to_cell: IntArray
    cell_to_reporting_bin: IntArray
    cells_per_reporting_bin: IntArray

    @property
    def n_reporting_bins(self) -> int:
        return self.cells_per_reporting_bin.size

    @property
    def cell_sizes(self) -> IntArray:
        return self.cell_stops - self.cell_starts


def nested_spatial_partition(
    n_nodes: int, n_cells: int, *, reporting_width: int = 16
) -> NestedPartition:
    """Preserve the reporting bins and allocate exactly n_cells nonempty subcells."""

    if not all(
        isinstance(value, Integral) and value > 0
        for value in (n_nodes, n_cells, reporting_width)
    ):
        raise ValueError("partition dimensions must be positive integers")
    report_edges = np.r_[np.arange(0, n_nodes, reporting_width), n_nodes]
    widths = np.diff(report_edges)
    n_reports = widths.size
    if not n_reports <= n_cells <= n_nodes:
        raise ValueError("n_cells must be between the reporting-bin and fine-node counts")

    equal, remainder = divmod(n_cells, n_reports)
    if remainder == 0 and equal <= widths.min():
        # Reproduce the previous campaign's K13/K26/K52 controls exactly.
        allocated = np.full(n_reports, equal, dtype=np.int64)
    else:
        quota = widths * (n_cells / n_nodes)
        allocated = np.maximum(1, np.floor(quota).astype(np.int64))
        while allocated.sum() < n_cells:
            deficit = np.where(allocated < widths, quota - allocated, -np.inf)
            allocated[np.argmax(deficit)] += 1
        while allocated.sum() > n_cells:
            excess = np.where(allocated > 1, allocated - quota, -np.inf)
            allocated[np.argmax(excess)] -= 1

    sizes: list[int] = []
    for width, count in zip(widths, allocated, strict=True):
        small, extra = divmod(int(width), int(count))
        sizes.extend([small + 1] * extra + [small] * (count - extra))
    stops = np.cumsum(sizes, dtype=np.int64)
    starts = np.r_[0, stops[:-1]]
    node_to_cell = np.repeat(np.arange(n_cells), sizes)
    cell_to_report = np.repeat(np.arange(n_reports), allocated)
    for array in (starts, stops, node_to_cell, cell_to_report, allocated):
        array.setflags(write=False)
    return NestedPartition(starts, stops, node_to_cell, cell_to_report, allocated)


def _history_graph(n_cells: int, order: int) -> tuple[IntArray, IntArray]:
    sequences = []
    shifts = tuple(product((-1, 0, 1), repeat=order - 1))
    for initial in range(n_cells):
        for increments in shifts:
            sequence = (initial, *np.cumsum(increments, dtype=int) + initial)
            if all(0 <= cell < n_cells for cell in sequence):
                sequences.append(sequence)
    lookup = {sequence: index for index, sequence in enumerate(sequences)}
    destination = np.empty((len(sequences), 3), dtype=np.int64)
    for index, sequence in enumerate(sequences):
        for direction in range(-1, 2):
            following = sequence[1:] + (sequence[-1] + direction,)
            destination[index, direction + 1] = lookup.get(following, -1)
    return np.array(sequences, dtype=np.int64), destination


def _fine_probability_history(
    config: DiffusionConfig, origins: IntArray
) -> FloatArray:
    probabilities = np.zeros((config.n_steps, origins.size, config.n_nodes))
    probabilities[0, np.arange(origins.size), origins] = 1.0
    jump = config.jump_probability
    for index in range(config.n_steps - 1):
        before = probabilities[index]
        after = probabilities[index + 1]
        after[:] = (1.0 - 2.0 * jump) * before
        after[:, 1:] += jump * before[:, :-1]
        after[:, :-1] += jump * before[:, 1:]
        after[:, 0] += jump * before[:, 0]
        after[:, -1] += jump * before[:, -1]
    return probabilities


def _history_weights(
    transition: FloatArray, partition: NestedPartition, sequence: IntArray, jump: float
) -> tuple[slice, FloatArray]:
    """Return the starting-cell slice and weights for history mass and exits."""

    starts = partition.cell_starts
    stops = partition.cell_stops
    final = int(sequence[-1])
    weights = np.zeros((stops[final] - starts[final], 3))
    weights[:, 0] = 1.0
    if final > 0:
        weights[0, 1] = jump
    if final + 1 < starts.size:
        weights[-1, 2] = jump
    for source, destination in zip(sequence[-2::-1], sequence[:0:-1], strict=True):
        block = transition[
            starts[destination] : stops[destination], starts[source] : stops[source]
        ]
        weights = block.T @ weights
    first = sequence[0]
    return slice(starts[first], stops[first]), weights


def _calibrated_kernel_parameters(
    config: DiffusionConfig,
    partition: NestedPartition,
    histories: IntArray,
    origins: IntArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    order = histories.shape[1]
    fine = _fine_probability_history(config, origins)
    transition = random_walk_transition_matrix(config)
    parameters = np.zeros((config.n_steps, origins.size, histories.shape[0], 3))
    origins_in_cells = partition.node_to_cell[origins]
    for index, history in enumerate(histories):
        source, weights = _history_weights(
            transition, partition, history, config.jump_probability
        )
        start_probabilities = fine[: config.n_steps - order + 1, :, source]
        parameters[order - 1 :, :, index] = start_probabilities @ weights
        for frame in range(order - 1):
            padding = order - frame - 1
            first_observed = history[padding]
            if np.all(history[:padding] == first_observed):
                source, weights = _history_weights(
                    transition, partition, history[padding:], config.jump_probability
                )
                allowed = origins_in_cells == first_observed
                parameters[frame, allowed, index] = fine[0, allowed, source] @ weights
    probability = np.ascontiguousarray(parameters[..., 0])
    mass = parameters[:-1, ..., 0]
    left = parameters[:-1, ..., 1]
    right = parameters[:-1, ..., 2]
    move = np.divide(left + right, mass, out=np.zeros_like(mass), where=mass > 0)
    conditional_right = np.divide(
        right, left + right, out=np.zeros_like(mass), where=left + right > 0
    )
    # An exact-zero history is unreachable and can use any valid column.
    # Staying in the current cell gives a legal shifted history in every case.
    return np.clip(move, 0.0, 1.0), np.clip(conditional_right, 0.0, 1.0), probability


def _walk(
    seed: int,
    n_steps: int,
    n_reports: int,
    initial: IntArray,
    destination: IntArray,
    report: IntArray,
    move: FloatArray,
    conditional_right: FloatArray,
) -> IntArray:
    np.random.seed(seed)
    current = initial.copy()
    updated = np.empty_like(current)
    output = np.zeros((n_steps, n_reports), dtype=np.int64)
    cohorts, states = current.shape
    for cohort in range(cohorts):
        for state in range(states):
            output[0, report[state]] += current[cohort, state]
    for frame in range(n_steps - 1):
        kernel = frame if move.shape[0] > 1 else 0
        updated[:] = 0
        for cohort in range(cohorts):
            for state in range(states):
                count = current[cohort, state]
                if count == 0:
                    continue
                moving_probability = move[kernel, cohort, state]
                right_share = conditional_right[kernel, cohort, state]
                if 0.0 < moving_probability < 1.0:
                    movers = np.random.binomial(count, moving_probability)
                else:
                    movers = count if moving_probability >= 1.0 else 0
                if movers > 0 and 0.0 < right_share < 1.0:
                    right = np.random.binomial(movers, right_share)
                else:
                    right = movers if right_share >= 1.0 else 0
                left = movers - right
                updated[cohort, destination[state, 1]] += count - movers
                if left:
                    updated[cohort, destination[state, 0]] += left
                if right:
                    updated[cohort, destination[state, 2]] += right
            for state in range(states):
                output[frame + 1, report[state]] += updated[cohort, state]
        current, updated = updated, current
    return output


def _observable_kernel(
    first: int,
    stop: int,
    cohort: int,
    destination: IntArray,
    report: IntArray,
    n_reports: int,
    move: FloatArray,
    conditional_right: FloatArray,
) -> FloatArray:
    """Backward conditional output probabilities, indexed by starting history."""

    states = report.size
    future = np.zeros((states, n_reports))
    work = np.empty_like(future)
    for state in range(states):
        future[state, report[state]] = 1.0
    for frame in range(stop - 1, first - 1, -1):
        kernel = frame if move.shape[0] > 1 else 0
        model_cohort = cohort if move.shape[1] > 1 else 0
        for state in range(states):
            moving_probability = move[kernel, model_cohort, state]
            right = moving_probability * conditional_right[kernel, model_cohort, state]
            left = moving_probability - right
            stay = 1.0 - moving_probability
            for reporting_bin in range(n_reports):
                value = stay * future[destination[state, 1], reporting_bin]
                if left > 0.0:
                    value += left * future[destination[state, 0], reporting_bin]
                if right > 0.0:
                    value += right * future[destination[state, 2], reporting_bin]
                work[state, reporting_bin] = value
        work, future = future, work
    return future


@lru_cache(maxsize=1)
def _compiled_kernels():
    try:
        from numba import njit
    except ImportError as error:
        raise RuntimeError("the optional Numba dependency is required") from error
    cache = compiled_coarse_spatial_disk_cache_enabled()
    return njit(cache=cache)(_walk), njit(cache=cache)(_observable_kernel)


def compile_spatial_count_kernel() -> None:
    """Warm the same count kernel signature used by all campaign models."""

    walk, _ = _compiled_kernels()
    initial = np.ones((1, 1), dtype=np.int64)
    destination = np.zeros((1, 3), dtype=np.int64)
    report = np.zeros(1, dtype=np.int64)
    rates = np.zeros((1, 1, 1))
    walk(0, 2, 1, initial, destination, report, rates, rates)


class SpatialCountControl:
    """Prepared count chain for a deterministic fine-grid initial count vector."""

    def __init__(
        self,
        config: DiffusionConfig,
        initial_counts: IntArray,
        *,
        n_cells: int,
        calibration: str = "calibrated",
        history_order: int = 1,
        reporting_width: int = 16,
    ) -> None:
        if calibration not in {"uniform", "calibrated"}:
            raise ValueError("calibration must be uniform or calibrated")
        if not isinstance(history_order, Integral) or not 1 <= history_order <= config.n_steps:
            raise ValueError("history_order must be a positive integer within the saved duration")
        if calibration == "uniform" and history_order != 1:
            raise ValueError("finite-history calibration requires an exact probability history")
        counts = np.asarray(initial_counts)
        if counts.shape != (config.n_nodes,) or counts.dtype.kind not in "iu":
            raise ValueError("initial_counts must be an integer vector on the fine grid")
        if np.any(counts < 0) or counts.sum() != config.n_particles:
            raise ValueError("initial_counts must be nonnegative and sum to n_particles")

        self.config = config
        self.n_cells = int(n_cells)
        self.history_order = int(history_order)
        self.calibration = calibration
        self.partition = nested_spatial_partition(
            config.n_nodes, n_cells, reporting_width=reporting_width
        )
        self._origins = np.flatnonzero(counts)
        self._cohort_counts = np.asarray(counts[self._origins], dtype=np.int64)
        histories, self._destination = _history_graph(self.n_cells, self.history_order)
        self._report = np.ascontiguousarray(
            self.partition.cell_to_reporting_bin[histories[:, -1]]
        )
        starts = np.flatnonzero(np.all(histories == histories[:, :1], axis=1))
        occupied_histories = starts[self.partition.node_to_cell[self._origins]]
        self._cohort_initial = np.zeros(
            (self.n_cohorts, self.states_per_cohort), dtype=np.int64
        )
        self._cohort_initial[np.arange(self.n_cohorts), occupied_histories] = self._cohort_counts
        if calibration == "calibrated":
            self._initial = self._cohort_initial
            self._move, self._right_share, self._probabilities = _calibrated_kernel_parameters(
                config, self.partition, histories, self._origins
            )
        else:
            self._initial = self._cohort_initial.sum(axis=0, keepdims=True)
            exit_probability = config.jump_probability / self.partition.cell_sizes
            left = exit_probability.copy()
            right = exit_probability.copy()
            left[0] = right[-1] = 0.0
            self._move = (left + right).reshape(1, 1, -1)
            self._right_share = np.divide(
                right, left + right, out=np.zeros_like(right), where=left + right > 0
            ).reshape(1, 1, -1)
            self._probabilities = self._uniform_probabilities(occupied_histories, left, right)
        self._report_operator = np.eye(self.partition.n_reporting_bins)[self._report]
        self._output_probabilities = self._probabilities @ self._report_operator

    def _uniform_probabilities(
        self, occupied_histories: IntArray, left: FloatArray, right: FloatArray
    ) -> FloatArray:
        history = np.zeros((self.config.n_steps, self.n_cohorts, self.states_per_cohort))
        history[0, np.arange(self.n_cohorts), occupied_histories] = 1.0
        for frame in range(self.config.n_steps - 1):
            before = history[frame]
            after = history[frame + 1]
            after[:] = before * (1.0 - left - right)
            after[:, :-1] += before[:, 1:] * left[1:]
            after[:, 1:] += before[:, :-1] * right[:-1]
        return history

    @property
    def n_cohorts(self) -> int:
        """Number of distinct occupied fine origins in the fixed initial population."""

        return self._origins.size

    @property
    def states_per_cohort(self) -> int:
        return self._destination.shape[0]

    @property
    def evolving_state_dimension(self) -> int:
        return self._initial.size

    @property
    def random_inputs_per_transition(self) -> int:
        """Upper bound on scalar binomial variates per transition."""

        return 2 * self.evolving_state_dimension

    @property
    def expected_random_inputs_per_transition(self) -> float:
        """Time-average number of nondegenerate binomial draws in the compiled path."""

        q = self._probabilities[:-1]
        moving = self._move
        right = self._right_share
        counts = self._cohort_counts[None, :, None]
        empty = (1.0 - np.clip(q, 0.0, 1.0)) ** counts
        no_mover = (1.0 - np.clip(q * moving, 0.0, 1.0)) ** counts
        if self.calibration == "uniform":
            empty = empty.prod(axis=1, keepdims=True)
            no_mover = no_mover.prod(axis=1, keepdims=True)
        draws = (1.0 - empty) * ((moving > 0.0) & (moving < 1.0))
        draws += (1.0 - no_mover) * ((right > 0.0) & (right < 1.0))
        return float(np.mean(draws.sum(axis=(1, 2))))

    @property
    def setup_array_nbytes(self) -> int:
        """Logical retained bytes, including analytic diagnostics."""

        arrays = (
            self.partition.cell_starts,
            self.partition.cell_stops,
            self.partition.node_to_cell,
            self.partition.cell_to_reporting_bin,
            self.partition.cells_per_reporting_bin,
            self._origins,
            self._cohort_counts,
            self._destination,
            self._report,
            self._cohort_initial,
            self._initial,
            self._move,
            self._right_share,
            self._probabilities,
            self._report_operator,
            self._output_probabilities,
        )
        return sum(array.nbytes for array in {id(array): array for array in arrays}.values())

    @property
    def runtime_setup_array_nbytes(self) -> int:
        """Logical bytes needed solely to draw additional paths."""

        return sum(
            array.nbytes
            for array in (
                self._destination, self._report, self._initial, self._move, self._right_share,
            )
        )

    @property
    def live_state_bytes_excluding_output(self) -> int:
        return 2 * self._initial.nbytes

    @property
    def returned_output_bytes(self) -> int:
        return self.config.n_steps * self.partition.n_reporting_bins * 8

    @property
    def analytic_mean(self) -> FloatArray:
        return np.einsum("c,tcb->tb", self._cohort_counts, self._output_probabilities)

    @property
    def analytic_covariances(self) -> FloatArray:
        covariance = -np.einsum(
            "c,tci,tcj->tij",
            self._cohort_counts,
            self._output_probabilities,
            self._output_probabilities,
        )
        diagonal = np.arange(self.partition.n_reporting_bins)
        covariance[:, diagonal, diagonal] += self.analytic_mean
        return covariance

    @property
    def analytic_empty_probabilities(self) -> FloatArray:
        return np.prod(
            (1.0 - np.clip(self._output_probabilities, 0.0, 1.0))
            ** self._cohort_counts[None, :, None],
            axis=1,
        )

    def analytic_lag_covariance(self, lag_steps: int, start_indices: IntArray) -> FloatArray:
        """Average cross-covariance, earlier bins indexed by rows and later by columns."""

        origins = np.asarray(start_indices, dtype=int)
        if origins.ndim != 1 or origins.size == 0 or lag_steps < 0 or origins.min() < 0:
            raise ValueError("invalid lag or time origins")
        if origins.max() + lag_steps >= self.config.n_steps:
            raise ValueError("lag and origins outside trajectory")
        bins = self.partition.n_reporting_bins
        covariance = np.zeros((bins, bins))
        try:
            _, observable = _compiled_kernels()
        except RuntimeError:
            observable = _observable_kernel
        for start in origins:
            stop = start + lag_steps
            for cohort, count in enumerate(self._cohort_counts):
                conditional_output = observable(
                    start, stop, cohort, self._destination, self._report, bins,
                    self._move, self._right_share,
                )
                weighted = self._probabilities[start, cohort, :, None] * conditional_output
                joint = self._report_operator.T @ weighted
                covariance += count * (
                    joint - np.outer(
                        self._output_probabilities[start, cohort],
                        self._output_probabilities[stop, cohort],
                    )
                )
        return covariance / origins.size

    def run_compiled(self, rng: np.random.Generator | None = None) -> IntArray:
        rng = np.random.default_rng() if rng is None else rng
        walk, _ = _compiled_kernels()
        return walk(
            int(rng.integers(0, 2**32)), self.config.n_steps, self.partition.n_reporting_bins,
            self._initial, self._destination, self._report, self._move, self._right_share,
        )

    def run(self, rng: np.random.Generator | None = None) -> IntArray:
        """Draw with vectorized NumPy binomials for an independent implementation check."""

        rng = np.random.default_rng() if rng is None else rng
        current = self._initial.copy()
        output = np.zeros((self.config.n_steps, self.partition.n_reporting_bins), dtype=np.int64)
        np.add.at(output[0], self._report, current.sum(axis=0))
        cohorts = np.arange(current.shape[0])[:, None]
        destinations = np.maximum(self._destination, 0)
        for frame in range(self.config.n_steps - 1):
            kernel = frame if self._move.shape[0] > 1 else 0
            movers = rng.binomial(current, self._move[kernel])
            right = rng.binomial(movers, self._right_share[kernel])
            left = movers - right
            updated = np.zeros_like(current)
            for direction, transfers in enumerate((left, current - movers, right)):
                np.add.at(updated, (cohorts, destinations[None, :, direction]), transfers)
            np.add.at(output[frame + 1], self._report, updated.sum(axis=0))
            current = updated
        return output
