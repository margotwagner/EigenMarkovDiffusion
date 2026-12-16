"""Integer Markov controls on spatial partitions of the fine diffusion grid.

The controls in this module evolve particle counts on ``K`` contiguous cells
and return only the predeclared coarse reporting bins.  They are deliberately
independent of the spectral models.

Two liftings of a coarse cell back to the original grid are supported:

``uniform``
    Every fine node in a cell receives equal weight.  This gives the fixed
    transition ``T = B @ P @ L``.

``calibrated``
    At time ``t``, fine nodes in a cell are weighted by the exact
    single-particle probability conditional on that cell.  This gives
    ``T_t = B @ P @ L_t``.  A cell with exactly zero probability uses the
    uniform lift.  Such a column is unreachable under the calibrated law, so
    the convention makes the matrix stochastic without changing any marginal.

For a nearest-neighbour fine transition and contiguous cells, ``B @ P @ L``
is tridiagonal.  The implementation evaluates its two boundary fluxes per
cell rather than performing a dense matrix product; tests compare the result
with the displayed matrix formula.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .config import DiffusionConfig
from .references import random_walk_transition_matrix

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
SpatialCalibration = Literal["uniform", "calibrated"]


@dataclass(frozen=True, slots=True)
class AlignedSpatialPartition:
    """Contiguous fine-grid cells nested inside fixed reporting bins."""

    n_nodes: int
    reporting_width: int
    n_cells: int
    refinements_per_reporting_bin: int
    cell_starts: IntArray
    cell_stops: IntArray
    node_to_cell: IntArray
    aggregation: FloatArray
    reporting_aggregation: FloatArray

    @property
    def n_reporting_bins(self) -> int:
        return self.reporting_aggregation.shape[0]

    @property
    def cell_sizes(self) -> IntArray:
        return self.cell_stops - self.cell_starts


def aligned_spatial_partition(
    n_nodes: int,
    n_cells: int,
    *,
    reporting_width: int = 16,
) -> AlignedSpatialPartition:
    """Partition each reporting bin into equally many balanced subcells.

    The first subcells receive one extra node when a reporting-bin size is not
    divisible by its refinement count.  Thus the final 9-node reporting bin
    on the 201-node benchmark is split as ``(5, 4)`` for ``K=26`` and
    ``(3, 2, 2, 2)`` for ``K=52``.
    """

    if not isinstance(n_nodes, Integral) or int(n_nodes) <= 0:
        raise ValueError("n_nodes must be a positive integer")
    if not isinstance(n_cells, Integral) or int(n_cells) <= 0:
        raise ValueError("n_cells must be a positive integer")
    if not isinstance(reporting_width, Integral) or int(reporting_width) <= 0:
        raise ValueError("reporting_width must be a positive integer")

    nodes = int(n_nodes)
    cells = int(n_cells)
    width = int(reporting_width)
    reporting_bins = (nodes + width - 1) // width
    if cells % reporting_bins:
        raise ValueError("n_cells must be a multiple of the reporting-bin count")
    refinement = cells // reporting_bins
    if refinement > min(width, nodes - (reporting_bins - 1) * width):
        raise ValueError("every aligned spatial cell must contain at least one node")

    starts: list[int] = []
    stops: list[int] = []
    reporting = np.zeros((reporting_bins, cells), dtype=float)
    cell_index = 0
    for report_index in range(reporting_bins):
        report_start = report_index * width
        report_stop = min(report_start + width, nodes)
        report_size = report_stop - report_start
        base, remainder = divmod(report_size, refinement)
        cursor = report_start
        for local_index in range(refinement):
            size = base + (1 if local_index < remainder else 0)
            starts.append(cursor)
            cursor += size
            stops.append(cursor)
            reporting[report_index, cell_index] = 1.0
            cell_index += 1
        if cursor != report_stop:  # pragma: no cover - arithmetic invariant
            raise RuntimeError("aligned partition did not cover its reporting bin")

    cell_starts = np.asarray(starts, dtype=np.int64)
    cell_stops = np.asarray(stops, dtype=np.int64)
    node_to_cell = np.empty(nodes, dtype=np.int64)
    aggregation = np.zeros((cells, nodes), dtype=float)
    for index, (start, stop) in enumerate(zip(cell_starts, cell_stops, strict=True)):
        node_to_cell[start:stop] = index
        aggregation[index, start:stop] = 1.0

    for array in (
        cell_starts,
        cell_stops,
        node_to_cell,
        aggregation,
        reporting,
    ):
        array.setflags(write=False)
    return AlignedSpatialPartition(
        n_nodes=nodes,
        reporting_width=width,
        n_cells=cells,
        refinements_per_reporting_bin=refinement,
        cell_starts=cell_starts,
        cell_stops=cell_stops,
        node_to_cell=node_to_cell,
        aggregation=aggregation,
        reporting_aggregation=reporting,
    )


def uniform_within_cell_lifting(partition: AlignedSpatialPartition) -> FloatArray:
    """Return the column-stochastic uniform fine-node lift ``L``."""

    lifting = partition.aggregation.T / partition.cell_sizes[None, :]
    lifting.setflags(write=False)
    return lifting


def conditional_probability_lifting(
    fine_probability: FloatArray,
    partition: AlignedSpatialPartition,
) -> FloatArray:
    """Return conditional fine-node weights for each coarse spatial cell.

    Exactly zero-probability cells use a uniform conditional distribution.
    This convention is numerically safe and immaterial to the calibrated law:
    the current coarse count in such a cell is zero almost surely.
    """

    probability = np.asarray(fine_probability, dtype=float)
    if probability.shape != (partition.n_nodes,):
        raise ValueError("fine_probability must have shape (n_nodes,)")
    if not np.all(np.isfinite(probability)) or np.min(probability) < -1.0e-14:
        raise ValueError("fine_probability must be finite and nonnegative")
    probability = np.clip(probability, 0.0, None)
    total = float(probability.sum())
    if not np.isclose(total, 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("fine_probability must sum to one")

    lifting = np.zeros((partition.n_nodes, partition.n_cells), dtype=float)
    uniform = uniform_within_cell_lifting(partition)
    cell_probability = partition.aggregation @ probability
    for cell, (start, stop) in enumerate(
        zip(partition.cell_starts, partition.cell_stops, strict=True)
    ):
        mass = float(cell_probability[cell])
        if mass > 0.0:
            lifting[start:stop, cell] = probability[start:stop] / mass
        else:
            lifting[start:stop, cell] = uniform[start:stop, cell]
    lifting.setflags(write=False)
    return lifting


def aggregate_lifted_transition(
    fine_transition: FloatArray,
    partition: AlignedSpatialPartition,
    lifting: FloatArray,
) -> FloatArray:
    """Evaluate and validate ``B @ P @ L`` for an arbitrary fine transition."""

    transition = np.asarray(fine_transition, dtype=float)
    lift = np.asarray(lifting, dtype=float)
    if transition.shape != (partition.n_nodes, partition.n_nodes):
        raise ValueError("fine_transition has the wrong shape")
    if lift.shape != (partition.n_nodes, partition.n_cells):
        raise ValueError("lifting has the wrong shape")
    result = partition.aggregation @ transition @ lift
    return _validated_coarse_transition(result)


def _validated_coarse_transition(transition: FloatArray) -> FloatArray:
    values = np.asarray(transition, dtype=float).copy()
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("coarse transition must be a square matrix")
    if not np.all(np.isfinite(values)) or np.min(values) < -1.0e-12:
        raise ValueError("coarse transition must be finite and nonnegative")
    values[np.abs(values) < 1.0e-15] = 0.0
    values = np.clip(values, 0.0, None)
    column_sums = values.sum(axis=0)
    if not np.allclose(column_sums, 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("coarse transition must be column-stochastic")
    values /= column_sums[None, :]
    values.setflags(write=False)
    return values


def _nearest_neighbour_lifted_transition(
    config: DiffusionConfig,
    partition: AlignedSpatialPartition,
    lifting: FloatArray,
) -> FloatArray:
    """Evaluate ``B @ P @ L`` from its exact cell-boundary fluxes."""

    lift = np.asarray(lifting, dtype=float)
    if lift.shape != (partition.n_nodes, partition.n_cells):
        raise ValueError("lifting has the wrong shape")
    cells = partition.n_cells
    transition = np.zeros((cells, cells), dtype=float)
    jump = float(config.jump_probability)
    for cell, (start, stop) in enumerate(
        zip(partition.cell_starts, partition.cell_stops, strict=True)
    ):
        left = 0.0 if start == 0 else jump * lift[start, cell]
        right = 0.0 if stop == partition.n_nodes else jump * lift[stop - 1, cell]
        transition[cell, cell] = 1.0 - left - right
        if cell:
            transition[cell - 1, cell] = left
        if cell + 1 < cells:
            transition[cell + 1, cell] = right
    return _validated_coarse_transition(transition)


def fine_probability_history(config: DiffusionConfig) -> FloatArray:
    """Propagate the exact single-particle law by repeated ``p[t+1]=P@p[t]``."""

    transition = random_walk_transition_matrix(config)
    probabilities = np.empty((config.n_steps, config.n_nodes), dtype=float)
    probabilities[0] = 0.0
    probabilities[0, config.impulse_index] = 1.0
    for time_index in range(config.n_steps - 1):
        following = transition @ probabilities[time_index]
        following = np.clip(following, 0.0, None)
        following /= following.sum()
        probabilities[time_index + 1] = following
    probabilities.setflags(write=False)
    return probabilities


def _compiled_coarse_spatial_draw(
    seed: int,
    n_particles: int,
    n_steps: int,
    initial_cell: int,
    refinements_per_reporting_bin: int,
    move_probabilities: FloatArray,
    right_shares: FloatArray,
) -> IntArray:
    """Numba-compatible integer kernel used by the optional compiled path."""

    np.random.seed(seed)
    parameter_rows, cells = move_probabilities.shape
    reporting_bins = cells // refinements_per_reporting_bin
    output = np.empty((n_steps, reporting_bins), dtype=np.int64)
    current = np.zeros(cells, dtype=np.int64)
    updated = np.empty(cells, dtype=np.int64)
    left = np.empty(cells, dtype=np.int64)
    right = np.empty(cells, dtype=np.int64)
    current[initial_cell] = n_particles

    for report_index in range(reporting_bins):
        total = 0
        start = report_index * refinements_per_reporting_bin
        for offset in range(refinements_per_reporting_bin):
            total += current[start + offset]
        output[0, report_index] = total

    for time_index in range(n_steps - 1):
        parameter_index = 0 if parameter_rows == 1 else time_index
        for cell in range(cells):
            count = current[cell]
            if count:
                movers = np.random.binomial(
                    count, move_probabilities[parameter_index, cell]
                )
                moving_right = np.random.binomial(
                    movers, right_shares[parameter_index, cell]
                )
            else:
                movers = 0
                moving_right = 0
            right[cell] = moving_right
            left[cell] = movers - moving_right
            updated[cell] = count - movers
        for cell in range(cells - 1):
            updated[cell] += left[cell + 1]
            updated[cell + 1] += right[cell]
        for report_index in range(reporting_bins):
            total = 0
            start = report_index * refinements_per_reporting_bin
            for offset in range(refinements_per_reporting_bin):
                total += updated[start + offset]
            output[time_index + 1, report_index] = total
        temporary = current
        current = updated
        updated = temporary
    return output


def compiled_coarse_spatial_disk_cache_enabled() -> bool:
    """Return whether Numba may cache the compiled kernel on this installation."""

    configured = os.environ.get("NUMBA_CACHE_DIR")
    if configured:
        cache_path = Path(configured).expanduser()
        return cache_path.is_dir() and os.access(cache_path, os.W_OK)
    return os.access(Path(__file__).resolve().parent, os.W_OK)


@lru_cache(maxsize=1)
def _compiled_kernel():
    try:
        from numba import config, njit
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Compiled coarse spatial diffusion requires a working Numba installation."
        ) from exc
    if config.DISABLE_JIT:
        raise RuntimeError(
            "Compiled coarse spatial diffusion requires Numba JIT to be enabled."
        )
    return njit(cache=compiled_coarse_spatial_disk_cache_enabled())(
        _compiled_coarse_spatial_draw
    )


def compiled_coarse_spatial_available() -> bool:
    """Report whether the optional compiler can be imported."""

    try:
        _compiled_kernel()
    except RuntimeError:
        return False
    return True


def compile_coarse_spatial_kernel() -> None:
    """Compile the integer trajectory kernel so cold start can be timed separately."""

    probabilities = np.zeros((1, 2), dtype=float)
    _compiled_kernel()(1, 1, 2, 0, 1, probabilities, probabilities)


@dataclass(frozen=True, slots=True)
class CoarseSpatialResult:
    """A physical integer trajectory containing only the reporting bins."""

    counts: IntArray
    n_cells: int
    calibration: SpatialCalibration
    reporting_width: int

    @property
    def evolving_state_dimension(self) -> int:
        return self.n_cells

    @property
    def returned_output_bytes(self) -> int:
        return self.counts.nbytes


class CoarseSpatialMarkovDiffusion:
    """Evolve independent particles on an aligned coarse spatial grid."""

    def __init__(
        self,
        config: DiffusionConfig,
        *,
        n_cells: int,
        calibration: SpatialCalibration,
        reporting_width: int = 16,
    ) -> None:
        if calibration not in ("uniform", "calibrated"):
            raise ValueError("calibration must be 'uniform' or 'calibrated'")
        self.config = config
        self.n_cells = int(n_cells)
        self.calibration: SpatialCalibration = calibration
        self.reporting_width = int(reporting_width)
        self.partition = aligned_spatial_partition(
            config.n_nodes,
            self.n_cells,
            reporting_width=self.reporting_width,
        )
        self._fine_transition = random_walk_transition_matrix(config)

        if calibration == "uniform":
            # The exact fine probability history is unnecessary for this fixed
            # approximation and is deliberately not charged to its setup.
            self._fine_probabilities = np.empty((0, config.n_nodes), dtype=float)
            lifting = uniform_within_cell_lifting(self.partition)
            fixed = aggregate_lifted_transition(
                self._fine_transition, self.partition, lifting
            )
            self._transitions = fixed[None, :, :]
        else:
            self._fine_probabilities = fine_probability_history(config)
            transitions = np.empty(
                (config.n_steps - 1, self.n_cells, self.n_cells), dtype=float
            )
            for time_index in range(config.n_steps - 1):
                lifting = conditional_probability_lifting(
                    self._fine_probabilities[time_index], self.partition
                )
                transitions[time_index] = _nearest_neighbour_lifted_transition(
                    config, self.partition, lifting
                )
            transitions.setflags(write=False)
            self._transitions = transitions

        self._move_probabilities, self._right_shares = self._prepare_draw_probabilities()
        self._coarse_probabilities = self._propagate_coarse_probabilities()
        for array in (
            self._fine_transition,
            self._transitions,
            self._move_probabilities,
            self._right_shares,
            self._coarse_probabilities,
        ):
            array.setflags(write=False)

    @property
    def transitions(self) -> FloatArray:
        """Return a copy of the fixed or time-indexed coarse transitions."""

        return self._transitions.copy()

    @property
    def fine_probabilities(self) -> FloatArray:
        if self.calibration != "calibrated":
            raise RuntimeError(
                "the uniform model does not prepare a fine probability history"
            )
        return self._fine_probabilities.copy()

    @property
    def coarse_probabilities(self) -> FloatArray:
        return self._coarse_probabilities.copy()

    @property
    def output_probabilities(self) -> FloatArray:
        result = self._coarse_probabilities @ self.partition.reporting_aggregation.T
        return result

    @property
    def evolving_state_dimension(self) -> int:
        return self.n_cells

    @property
    def random_inputs_per_transition(self) -> int:
        # Maximum/conceptual budget: one mover and one conditional-right
        # binomial variate per source cell, matching the vectorized exact-walk
        # convention. The compiled loop skips unreachable zero-count cells.
        return 2 * self.n_cells

    @property
    def returned_output_bytes(self) -> int:
        return (
            self.config.n_steps
            * self.partition.n_reporting_bins
            * np.dtype(np.int64).itemsize
        )

    @property
    def setup_array_nbytes(self) -> int:
        arrays = (
            self.partition.cell_starts,
            self.partition.cell_stops,
            self.partition.node_to_cell,
            self.partition.aggregation,
            self.partition.reporting_aggregation,
            self._fine_transition,
            self._fine_probabilities,
            self._transitions,
            self._move_probabilities,
            self._right_shares,
            self._coarse_probabilities,
        )
        unique = {id(array): array for array in arrays}
        return int(sum(array.nbytes for array in unique.values()))

    @property
    def live_state_bytes_excluding_output(self) -> int:
        # Current/updated counts plus mover/right work buffers.
        return 4 * self.n_cells * np.dtype(np.int64).itemsize

    def _transition_at(self, time_index: int) -> FloatArray:
        return self._transitions[0 if self.calibration == "uniform" else time_index]

    def _prepare_draw_probabilities(self) -> tuple[FloatArray, FloatArray]:
        transitions = self._transitions
        move = np.empty((transitions.shape[0], self.n_cells), dtype=float)
        right_share = np.zeros_like(move)
        indices = np.arange(self.n_cells)
        for time_index, transition in enumerate(transitions):
            left = np.zeros(self.n_cells, dtype=float)
            right = np.zeros(self.n_cells, dtype=float)
            left[1:] = transition[indices[1:] - 1, indices[1:]]
            right[:-1] = transition[indices[:-1] + 1, indices[:-1]]
            move[time_index] = left + right
            np.divide(
                right,
                move[time_index],
                out=right_share[time_index],
                where=move[time_index] > 0.0,
            )
        return move, right_share

    def _propagate_coarse_probabilities(self) -> FloatArray:
        probabilities = np.empty((self.config.n_steps, self.n_cells), dtype=float)
        probabilities[0] = 0.0
        initial_cell = int(self.partition.node_to_cell[self.config.impulse_index])
        probabilities[0, initial_cell] = 1.0
        for time_index in range(self.config.n_steps - 1):
            following = self._transition_at(time_index) @ probabilities[time_index]
            following = np.clip(following, 0.0, None)
            following /= following.sum()
            probabilities[time_index + 1] = following
        probabilities.setflags(write=False)
        return probabilities

    def analytic_output_mean(self) -> FloatArray:
        return self.config.n_particles * self.output_probabilities

    def analytic_output_covariance(self) -> FloatArray:
        probability = self.output_probabilities
        covariance = -self.config.n_particles * np.einsum(
            "ti,tj->tij", probability, probability
        )
        diagonal = np.arange(probability.shape[1])
        covariance[:, diagonal, diagonal] += self.config.n_particles * probability
        return covariance

    def analytic_output_cross_covariance(
        self, first_step: int, second_step: int
    ) -> FloatArray:
        """Return analytic count covariance between two reporting-bin states."""

        first = int(first_step)
        second = int(second_step)
        if not 0 <= first < self.config.n_steps or not 0 <= second < self.config.n_steps:
            raise IndexError("time step lies outside the simulated interval")
        if first > second:
            return self.analytic_output_cross_covariance(second, first).T

        propagation = np.eye(self.n_cells, dtype=float)
        for time_index in range(first, second):
            propagation = self._transition_at(time_index) @ propagation
        first_probability = self._coarse_probabilities[first]
        second_probability = self._coarse_probabilities[second]
        joint = first_probability[:, None] * propagation.T
        covariance = self.config.n_particles * (
            joint - np.outer(first_probability, second_probability)
        )
        reporting = self.partition.reporting_aggregation
        return reporting @ covariance @ reporting.T

    def run(self, rng: np.random.Generator | None = None) -> CoarseSpatialResult:
        """Draw one integer path and return only the common reporting bins."""

        generator = np.random.default_rng() if rng is None else rng
        output = np.empty(
            (self.config.n_steps, self.partition.n_reporting_bins), dtype=np.int64
        )
        current = np.zeros(self.n_cells, dtype=np.int64)
        updated = np.empty_like(current)
        current[self.partition.node_to_cell[self.config.impulse_index]] = (
            self.config.n_particles
        )
        refinement = self.partition.refinements_per_reporting_bin
        output[0] = current.reshape(-1, refinement).sum(axis=1)

        for time_index in range(self.config.n_steps - 1):
            parameter_index = 0 if self.calibration == "uniform" else time_index
            movers = generator.binomial(
                current, self._move_probabilities[parameter_index]
            )
            right = generator.binomial(movers, self._right_shares[parameter_index])
            movers -= right  # Reuse movers as the left-mover vector.
            np.subtract(current, movers, out=updated)
            updated -= right
            updated[:-1] += movers[1:]
            updated[1:] += right[:-1]
            output[time_index + 1] = updated.reshape(-1, refinement).sum(axis=1)
            current, updated = updated, current

        return CoarseSpatialResult(
            counts=output,
            n_cells=self.n_cells,
            calibration=self.calibration,
            reporting_width=self.reporting_width,
        )

    def run_compiled(
        self, rng: np.random.Generator | None = None
    ) -> CoarseSpatialResult:
        """Draw one path with the optional compiled integer transition loop.

        A single seed is drawn from ``rng`` and initializes Numba's independent
        legacy random stream inside the kernel.  Seedwise paths therefore need
        not match :meth:`run`, but repeated calls with identical generators do.
        """

        generator = np.random.default_rng() if rng is None else rng
        seed = int(generator.integers(0, np.iinfo(np.int32).max, endpoint=True))
        initial_cell = int(
            self.partition.node_to_cell[self.config.impulse_index]
        )
        counts = _compiled_kernel()(
            seed,
            self.config.n_particles,
            self.config.n_steps,
            initial_cell,
            self.partition.refinements_per_reporting_bin,
            self._move_probabilities,
            self._right_shares,
        )
        return CoarseSpatialResult(
            counts=counts,
            n_cells=self.n_cells,
            calibration=self.calibration,
            reporting_width=self.reporting_width,
        )
