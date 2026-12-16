"""Exact reflecting count walks on windows of a larger diffusion grid.

The cropped process keeps the parent grid spacing, timestep, and jump
probability.  It changes only the two boundary rules: an attempted jump out of
the selected window is rejected, just as it is at the endpoints of the full
reflecting walk.  Returned trajectories can be padded back onto the parent
grid so every method is evaluated with the same spatial measurement operator.

Window truncation is a model approximation, even though the count walk inside
the window is sampled exactly.  :func:`absorbing_single_particle_survival`
quantifies that approximation with the *original* transition kernel: its lost
mass is the probability that one particle leaves the window at any time up to
each saved frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .baselines import vectorized_multinomial_random_walk_diffusion
from .config import DiffusionConfig
from .references import random_walk_transition_matrix

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CroppedWindow:
    """A contiguous parent-grid window, with ``stop`` exclusive."""

    full_n_nodes: int
    start: int
    stop: int
    impulse_full_index: int

    def __post_init__(self) -> None:
        if self.full_n_nodes < 2:
            raise ValueError("full_n_nodes must be at least two")
        if not 0 <= self.start < self.stop <= self.full_n_nodes:
            raise ValueError("window bounds must lie inside the full grid")
        if not self.start <= self.impulse_full_index < self.stop:
            raise ValueError("the window must contain the impulse node")

    @property
    def n_nodes(self) -> int:
        """Number of simulated spatial nodes."""

        return self.stop - self.start

    @property
    def impulse_local_index(self) -> int:
        """Impulse index in cropped coordinates."""

        return self.impulse_full_index - self.start

    @property
    def full_slice(self) -> slice:
        """Slice that maps cropped arrays onto the parent grid."""

        return slice(self.start, self.stop)

    @property
    def full_indices(self) -> NDArray[np.int64]:
        """Parent-grid indices represented by the window."""

        return np.arange(self.start, self.stop, dtype=np.int64)

    @property
    def evolving_state_dimension(self) -> int:
        """Actual number of node counts advanced by the cropped walk."""

        return self.n_nodes

    def local_trajectory_nbytes(
        self, n_steps: int, *, dtype: np.dtype[object] | type = np.int64
    ) -> int:
        """Bytes in a materialized cropped trajectory."""

        return int(n_steps) * self.n_nodes * np.dtype(dtype).itemsize

    def padded_trajectory_nbytes(
        self, n_steps: int, *, dtype: np.dtype[object] | type = np.int64
    ) -> int:
        """Bytes in the corresponding parent-grid padded trajectory."""

        return int(n_steps) * self.full_n_nodes * np.dtype(dtype).itemsize


def centered_cropped_window(
    config: DiffusionConfig, window_nodes: int
) -> CroppedWindow:
    """Return a window centered on the impulse whenever the grid permits it.

    Near a parent boundary the interval is shifted just enough to remain on the
    grid.  Consequently the full-width window preserves the original (possibly
    off-center) impulse index rather than inventing a new grid alignment.
    """

    width = int(window_nodes)
    if width != window_nodes or not 2 <= width <= config.n_nodes:
        raise ValueError("window_nodes must be an integer in [2, config.n_nodes]")

    start = int(config.impulse_index) - width // 2
    start = min(max(start, 0), config.n_nodes - width)
    return CroppedWindow(
        full_n_nodes=config.n_nodes,
        start=start,
        stop=start + width,
        impulse_full_index=int(config.impulse_index),
    )


def _resolve_window(
    config: DiffusionConfig, window: int | CroppedWindow
) -> CroppedWindow:
    resolved = (
        centered_cropped_window(config, window)
        if isinstance(window, (int, np.integer))
        else window
    )
    if not isinstance(resolved, CroppedWindow):
        raise TypeError("window must be a node count or CroppedWindow")
    if resolved.full_n_nodes != config.n_nodes:
        raise ValueError("window parent size does not match config.n_nodes")
    if resolved.impulse_full_index != config.impulse_index:
        raise ValueError("window impulse does not match config.impulse_index")
    return resolved


def cropped_diffusion_config(
    config: DiffusionConfig, window: int | CroppedWindow
) -> DiffusionConfig:
    """Build the reflecting cropped config while preserving ``dx`` and ``dt``."""

    resolved = _resolve_window(config, window)
    return DiffusionConfig(
        n_particles=config.n_particles,
        n_nodes=resolved.n_nodes,
        n_steps=config.n_steps,
        impulse_index=resolved.impulse_local_index,
        dt=config.dt,
        length=config.dx * (resolved.n_nodes - 1),
        diffusion_coefficient=config.diffusion_coefficient,
    )


def pad_cropped_counts(counts: IntArray, window: CroppedWindow) -> IntArray:
    """Zero-pad one cropped count trajectory onto its parent grid."""

    values = np.asarray(counts)
    if values.ndim != 2 or values.shape[1] != window.n_nodes:
        raise ValueError("counts must have shape (time, window.n_nodes)")
    padded = np.zeros((values.shape[0], window.full_n_nodes), dtype=values.dtype)
    padded[:, window.full_slice] = values
    return padded


@dataclass(frozen=True, slots=True)
class CroppedWalkPlan:
    """Resolved geometry and storage accounting for one cropped exact walk."""

    full_config: DiffusionConfig
    window: CroppedWindow
    local_config: DiffusionConfig

    @classmethod
    def centered(cls, config: DiffusionConfig, window_nodes: int) -> CroppedWalkPlan:
        window = centered_cropped_window(config, window_nodes)
        return cls(config, window, cropped_diffusion_config(config, window))

    @property
    def evolving_state_dimension(self) -> int:
        return self.window.evolving_state_dimension

    @property
    def local_trajectory_nbytes(self) -> int:
        return self.window.local_trajectory_nbytes(self.full_config.n_steps)

    @property
    def padded_trajectory_nbytes(self) -> int:
        return self.window.padded_trajectory_nbytes(self.full_config.n_steps)

    @property
    def nbytes(self) -> int:
        """Materialized local trajectory bytes used by the existing walker."""

        return self.local_trajectory_nbytes

    def run_local(self, rng: np.random.Generator | None = None) -> IntArray:
        """Draw the exact integer count process on the cropped reflecting grid."""

        return vectorized_multinomial_random_walk_diffusion(self.local_config, rng=rng)

    def run(self, rng: np.random.Generator | None = None) -> IntArray:
        """Draw the cropped walk and return a zero-padded parent-grid field."""

        return pad_cropped_counts(self.run_local(rng), self.window)


def cropped_vectorized_multinomial_random_walk_diffusion(
    config: DiffusionConfig,
    window: int | CroppedWindow,
    rng: np.random.Generator | None = None,
) -> IntArray:
    """Run an exact reflecting count walk in ``window`` and zero-pad it."""

    resolved = _resolve_window(config, window)
    plan = CroppedWalkPlan(config, resolved, cropped_diffusion_config(config, resolved))
    return plan.run(rng)


def absorbing_single_particle_survival(
    config: DiffusionConfig, window: int | CroppedWindow
) -> FloatArray:
    """Probability of never leaving ``window`` through each saved frame.

    The calculation restricts the original full-grid transition matrix to the
    selected nodes without changing its edge rows.  The restricted matrix is
    therefore substochastic: mass lost on an update is exactly the probability
    of the first outward crossing during that update.
    """

    resolved = _resolve_window(config, window)
    transition = random_walk_transition_matrix(config)
    restricted = transition[resolved.full_slice, resolved.full_slice]
    probability = np.zeros(resolved.n_nodes, dtype=float)
    probability[resolved.impulse_local_index] = 1.0
    survival = np.empty(config.n_steps, dtype=float)
    survival[0] = 1.0
    for time_index in range(config.n_steps - 1):
        probability = probability @ restricted
        survival[time_index + 1] = probability.sum()

    # Clip only floating-point drift; do not renormalize the substochastic row.
    return np.clip(survival, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class WindowExitProbability:
    """Ever-exit probabilities over the complete configured trajectory."""

    single_particle_survival_probability: float
    single_particle_exit_probability: float
    any_particle_exit_probability: float
    expected_exiting_particles: float


def absorbing_window_exit_probability(
    config: DiffusionConfig, window: int | CroppedWindow
) -> WindowExitProbability:
    """Return single- and any-particle probabilities of ever leaving a window."""

    survival = float(absorbing_single_particle_survival(config, window)[-1])
    exit_probability = float(np.clip(1.0 - survival, 0.0, 1.0))
    if exit_probability == 0.0:
        any_exit = 0.0
    elif exit_probability == 1.0:
        any_exit = 1.0
    else:
        any_exit = float(
            -np.expm1(config.n_particles * np.log1p(-exit_probability))
        )
    return WindowExitProbability(
        single_particle_survival_probability=survival,
        single_particle_exit_probability=exit_probability,
        any_particle_exit_probability=any_exit,
        expected_exiting_particles=config.n_particles * exit_probability,
    )


def padded_cropped_reflecting_probabilities(
    config: DiffusionConfig, window: int | CroppedWindow
) -> FloatArray:
    """Return exact one-particle marginals of the padded cropped process."""

    resolved = _resolve_window(config, window)
    local_config = cropped_diffusion_config(config, resolved)
    transition = random_walk_transition_matrix(local_config)
    local = np.empty((config.n_steps, resolved.n_nodes), dtype=float)
    local[0] = 0.0
    local[0, resolved.impulse_local_index] = 1.0
    for time_index in range(config.n_steps - 1):
        local[time_index + 1] = local[time_index] @ transition

    padded = np.zeros((config.n_steps, config.n_nodes), dtype=float)
    padded[:, resolved.full_slice] = local
    return padded


@dataclass(frozen=True, slots=True)
class CroppedWalkMoments:
    """Analytic padded marginals, with optional selected covariance matrices."""

    probabilities: FloatArray
    mean: FloatArray
    variance: FloatArray
    covariance_time_indices: NDArray[np.int64]
    covariance: FloatArray | None

    @property
    def nbytes(self) -> int:
        arrays = (
            self.probabilities,
            self.mean,
            self.variance,
            self.covariance_time_indices,
        )
        total = sum(array.nbytes for array in arrays)
        if self.covariance is not None:
            total += self.covariance.nbytes
        return int(total)


def analytic_cropped_reflecting_moments(
    config: DiffusionConfig,
    window: int | CroppedWindow,
    *,
    covariance_time_indices: NDArray[np.integer] | list[int] | tuple[int, ...] | None = None,
) -> CroppedWalkMoments:
    """Return exact padded multinomial moments for the cropped reflecting walk.

    Dense covariance matrices are constructed only for explicitly requested
    frames.  Passing ``None`` avoids their quadratic storage entirely.
    """

    probability = padded_cropped_reflecting_probabilities(config, window)
    mean = float(config.n_particles) * probability
    variance = float(config.n_particles) * probability * (1.0 - probability)
    if covariance_time_indices is None:
        indices = np.empty(0, dtype=np.int64)
        covariance = None
    else:
        indices = np.asarray(covariance_time_indices, dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("covariance_time_indices must be a nonempty vector")
        if np.min(indices) < 0 or np.max(indices) >= config.n_steps:
            raise IndexError("covariance time index lies outside the trajectory")
        selected = probability[indices]
        covariance = -float(config.n_particles) * np.einsum(
            "ti,tj->tij", selected, selected
        )
        diagonal = np.arange(config.n_nodes)
        covariance[:, diagonal, diagonal] += float(config.n_particles) * selected

    return CroppedWalkMoments(
        probabilities=probability,
        mean=mean,
        variance=variance,
        covariance_time_indices=indices,
        covariance=covariance,
    )
