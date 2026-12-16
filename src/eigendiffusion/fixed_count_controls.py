"""Exact moments and coarse-output controls for deterministic initial counts.

Each occupied fine node contributes an independent cohort of particles. The
count process at a saved time is a sum of independent multinomials with one
probability vector per cohort. For a single occupied node the construction
reduces to the original impulse benchmark.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .coarse_observable_controls import ReducedModalBinnedGaussian
from .coarse_spatial import compiled_coarse_spatial_disk_cache_enabled
from .config import DiffusionConfig
from .direct_modal import DirectModalGaussianDiffusion
from .reduced_modal_experiments import contiguous_bin_sum_operator

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def validate_fixed_initial_counts(config: DiffusionConfig, initial_counts: ArrayLike) -> IntArray:
    """Copy deterministic counts after checking their shape, support and mass."""

    counts = np.asarray(initial_counts)
    if counts.shape != (config.n_nodes,) or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("initial_counts must be an integer vector of length n_nodes")
    if np.any(counts < 0) or sum(map(int, counts)) != config.n_particles:
        raise ValueError("initial_counts must be nonnegative and sum to n_particles")
    result = counts.astype(np.int64, copy=True)
    result.setflags(write=False)
    return result


def _advance_fine(values: FloatArray, jump: float, out: FloatArray) -> None:
    """Advance vectors on their last axis using the symmetric reflecting stencil."""

    np.multiply(values, 1.0 - 2.0 * jump, out=out)
    out[..., 0] = (1.0 - jump) * values[..., 0]
    out[..., -1] = (1.0 - jump) * values[..., -1]
    out[..., :-1] += jump * values[..., 1:]
    out[..., 1:] += jump * values[..., :-1]


def fine_cohort_probability_history(config: DiffusionConfig, origins: ArrayLike) -> FloatArray:
    """Return probability histories as ``[time, origin_index, fine_node]``."""

    nodes = np.asarray(origins)
    if (
        nodes.ndim != 1
        or nodes.size == 0
        or not np.issubdtype(nodes.dtype, np.integer)
        or np.any(nodes < 0)
        or np.any(nodes >= config.n_nodes)
    ):
        raise ValueError("origins must be a nonempty vector of valid integer node indices")
    probabilities = np.empty((config.n_steps, nodes.size, config.n_nodes), dtype=float)
    probabilities[0] = 0.0
    probabilities[0, np.arange(nodes.size), nodes] = 1.0
    jump = min(float(config.jump_probability), 0.5)
    for step in range(1, config.n_steps):
        _advance_fine(probabilities[step - 1], jump, probabilities[step])
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    probabilities.setflags(write=False)
    return probabilities


class FixedCountReference:
    """Exact reporting-bin moments for particles starting at fixed fine nodes.

    If ``p_s^c`` is fine probability for cohort c and ``q_s^c`` is its binned
    probability, the lag covariance is the sum over cohorts of
    ``n_c [B diag(p_s^c) (P^(t-s)).T B.T - q_s^c (q_t^c).T]``, where P acts
    on column probabilities. Empty-bin probabilities multiply over cohorts.
    """

    def __init__(
        self, config: DiffusionConfig, initial_counts: ArrayLike, *, bin_width: int = 16
    ) -> None:
        self.config = config
        self.initial_counts = validate_fixed_initial_counts(config, initial_counts)
        self.origins = np.flatnonzero(self.initial_counts)
        self.cohort_counts = self.initial_counts[self.origins]
        self.bin_operator = contiguous_bin_sum_operator(config.n_nodes, bin_width)
        self.cohort_probabilities = fine_cohort_probability_history(config, self.origins)
        self.cohort_bin_probabilities = self.cohort_probabilities @ self.bin_operator.T
        self._fine_mean = np.einsum(
            "tci,c->ti", self.cohort_probabilities, self.cohort_counts, optimize=False
        )
        self.mean = self._fine_mean @ self.bin_operator.T
        weighted = self.cohort_counts[None, :, None] * self.cohort_bin_probabilities
        covariance = -(self.cohort_bin_probabilities.transpose(0, 2, 1) @ weighted)
        diagonal = np.arange(self.bin_operator.shape[0])
        covariance[:, diagonal, diagonal] += self.mean
        covariance[0] = 0.0
        self.covariance = covariance
        self.variance = np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0.0)
        complements = 1.0 - np.clip(self.cohort_bin_probabilities, 0.0, 1.0)
        self.empty_probability = np.prod(complements ** self.cohort_counts[None, :, None], axis=1)
        self._bin_conditionals = {0: self.bin_operator.T}

    def _conditional_bin_probabilities(self, lag: int) -> FloatArray:
        cached = self._bin_conditionals.get(lag)
        if cached is not None:
            return cached
        start = max(step for step in self._bin_conditionals if step < lag)
        values = self._bin_conditionals[start].T.copy()
        updated = np.empty_like(values)
        jump = min(float(self.config.jump_probability), 0.5)
        for _ in range(start, lag):
            _advance_fine(values, jump, updated)
            values, updated = updated, values
        result = values.T
        self._bin_conditionals[lag] = result
        return result

    def cross_covariance(self, first_step: int, second_step: int) -> FloatArray:
        """Return covariance with rows at the first time and columns at the second."""

        for step in (first_step, second_step):
            if not isinstance(step, Integral):
                raise TypeError("saved-step indices must be integers")
            if not 0 <= step < self.config.n_steps:
                raise IndexError("saved-step index lies outside the trajectory")
        if first_step > second_step:
            return self.cross_covariance(second_step, first_step).T
        if first_step == second_step:
            return self.covariance[first_step].copy()
        if first_step == 0:
            return np.zeros_like(self.covariance[0])
        conditional_bins = self._conditional_bin_probabilities(second_step - first_step)
        joint = self.bin_operator @ (self._fine_mean[first_step, :, None] * conditional_bins)
        first = self.cohort_bin_probabilities[first_step]
        second = self.cohort_bin_probabilities[second_step]
        return joint - first.T @ (self.cohort_counts[:, None] * second)


class _FixedCountDirectModal(DirectModalGaussianDiffusion):
    """Prepare the established modal model with fixed-count cohort moments."""

    def __init__(
        self,
        config: DiffusionConfig,
        initial_counts: IntArray,
        *,
        n_modes: int,
        psd_tolerance: float,
    ) -> None:
        self._initial_counts = initial_counts
        self._origins = np.flatnonzero(initial_counts)
        self._cohort_counts = initial_counts[self._origins]
        if self._origins.size == 1:
            config = replace(config, impulse_index=int(self._origins[0]))
        super().__init__(config, n_modes=n_modes, psd_tolerance=psd_tolerance)

    def initial_spatial_counts(self) -> FloatArray:
        return self._initial_counts.astype(float)

    def _prepare_probabilities(self) -> FloatArray:
        if self._origins.size == 1:
            # Preserve the original impulse path exactly, including factorization.
            return super()._prepare_probabilities()
        self._cohort_probabilities = fine_cohort_probability_history(self.config, self._origins)
        weighted_mean = np.einsum(
            "tci,c->ti", self._cohort_probabilities, self._cohort_counts, optimize=False
        )
        return weighted_mean / self.config.n_particles

    def _prepare_modal_moments(self) -> tuple[FloatArray, FloatArray]:
        if self._origins.size == 1:
            return super()._prepare_modal_moments()
        vectors = self.basis.eigenvectors
        means = self.config.n_particles * self._single_particle_probabilities @ vectors
        cohort_means = self._cohort_probabilities @ vectors
        del self._cohort_probabilities
        covariance = np.zeros((self.config.n_steps, self.n_modes, self.n_modes), dtype=float)
        for step in range(1, self.config.n_steps):
            single = cohort_means[step]
            node_population = self.config.n_particles * self._single_particle_probabilities[step]
            second = vectors.T @ (node_population[:, None] * vectors)
            current = second - single.T @ (self._cohort_counts[:, None] * single)
            covariance[step] = 0.5 * (current + current.T)
        covariance[:, 0, :] = 0.0
        covariance[:, :, 0] = 0.0
        means[:, 0] = means[0, 0]
        return means, covariance


class FixedCountModalBins(ReducedModalBinnedGaussian):
    """Existing reduced Gaussian dynamics with deterministic initial populations."""

    def __init__(
        self,
        config: DiffusionConfig,
        initial_counts: ArrayLike,
        *,
        retained_modes: int,
        bin_width: int = 16,
        psd_tolerance: float = 1.0e-10,
    ) -> None:
        if not isinstance(retained_modes, Integral):
            raise ValueError("retained_modes must be an integer")
        self.config = config
        self.retained_modes = int(retained_modes)
        self._bin_operator = contiguous_bin_sum_operator(config.n_nodes, bin_width)
        self.bin_width = int(bin_width)
        self.model = _FixedCountDirectModal(
            config,
            validate_fixed_initial_counts(config, initial_counts),
            n_modes=self.retained_modes,
            psd_tolerance=psd_tolerance,
        )
        self._modal_observation = self._bin_operator @ self.model.basis.eigenvectors
        self._modal_observation.setflags(write=False)

    @property
    def setup_array_nbytes(self) -> int:
        cohort_arrays = (
            self.model._initial_counts,
            self.model._origins,
            self.model._cohort_counts,
        )
        return super().setup_array_nbytes + sum(array.nbytes for array in cohort_arrays)

    @property
    def live_state_bytes_excluding_output(self) -> int:
        # Modal history, independent normals, and transformed innovations.
        return (3 * self.config.n_steps - 2) * self.retained_modes * np.dtype(float).itemsize

    @property
    def mean(self) -> FloatArray:
        return self.model._modal_means @ self._modal_observation.T

    @property
    def covariance(self) -> FloatArray:
        return self._modal_observation @ self.model._modal_covariances @ self._modal_observation.T

    @property
    def variance(self) -> FloatArray:
        return np.maximum(np.diagonal(self.covariance, axis1=1, axis2=2), 0.0)

    def cross_covariance(self, first_step: int, second_step: int) -> FloatArray:
        return (
            self._modal_observation
            @ self.model.modal_cross_covariance(first_step, second_step)
            @ self._modal_observation.T
        )


def _compiled_fixed_count_walk(
    seed: int,
    n_steps: int,
    initial_counts: IntArray,
    bin_width: int,
    move_probabilities: FloatArray,
    right_shares: FloatArray,
) -> IntArray:
    np.random.seed(seed)
    nodes = initial_counts.size
    bins = (nodes + bin_width - 1) // bin_width
    output = np.zeros((n_steps, bins), dtype=np.int64)
    current = initial_counts.copy()
    updated = np.empty_like(current)
    left = np.empty_like(current)
    right = np.empty_like(current)
    for node in range(nodes):
        output[0, node // bin_width] += current[node]

    for step in range(1, n_steps):
        for node in range(nodes):
            count = current[node]
            if count:
                movers = np.random.binomial(count, move_probabilities[node])
                moving_right = np.random.binomial(movers, right_shares[node])
            else:
                movers = 0
                moving_right = 0
            right[node] = moving_right
            left[node] = movers - moving_right
            updated[node] = count - movers
        for node in range(nodes - 1):
            updated[node] += left[node + 1]
            updated[node + 1] += right[node]
        for node in range(nodes):
            output[step, node // bin_width] += updated[node]
        current, updated = updated, current
    return output


@lru_cache(maxsize=1)
def _exact_compiled_kernel():
    try:
        from numba import config, njit
    except Exception as exc:
        raise RuntimeError("the compiled exact walk requires Numba") from exc
    if config.DISABLE_JIT:
        raise RuntimeError("the compiled exact walk requires Numba JIT to be enabled")
    return njit(cache=compiled_coarse_spatial_disk_cache_enabled())(_compiled_fixed_count_walk)


def compile_fixed_count_walk_kernel() -> None:
    """Prepare the exact integer kernel so compile/load can be timed separately."""

    initial = np.asarray([1, 0], dtype=np.int64)
    initial.setflags(write=False)
    probabilities = np.zeros(2, dtype=float)
    _exact_compiled_kernel()(1, 2, initial, 1, probabilities, probabilities)


class ExactFixedCountWalk:
    """Exact fine-node conditional-binomial dynamics returning only reporting bins."""

    def __init__(
        self, config: DiffusionConfig, initial_counts: ArrayLike, *, bin_width: int = 16
    ) -> None:
        self.config = config
        self.initial_counts = validate_fixed_initial_counts(config, initial_counts)
        contiguous_bin_sum_operator(config.n_nodes, bin_width)
        self.bin_width = int(bin_width)
        self._bin_starts = np.arange(0, config.n_nodes, self.bin_width, dtype=np.int64)
        jump = min(float(config.jump_probability), 0.5)
        self._move_probabilities = np.full(config.n_nodes, 2.0 * jump)
        self._move_probabilities[[0, -1]] = jump
        self._right_shares = np.full(config.n_nodes, 0.5)
        self._right_shares[[0, -1]] = (1.0, 0.0)

    @property
    def evolving_state_dimension(self) -> int:
        return self.config.n_nodes

    @property
    def random_inputs_per_transition(self) -> int:
        return 2 * self.config.n_nodes

    @property
    def setup_array_nbytes(self) -> int:
        prepared_arrays = (
            self.initial_counts,
            self._bin_starts,
            self._move_probabilities,
            self._right_shares,
        )
        return sum(array.nbytes for array in prepared_arrays)

    @property
    def live_state_bytes_excluding_output(self) -> int:
        return 4 * self.config.n_nodes * np.dtype(np.int64).itemsize

    @property
    def returned_output_bytes(self) -> int:
        return self.config.n_steps * self._bin_starts.size * np.dtype(np.int64).itemsize

    def run(self, rng: np.random.Generator | None = None) -> IntArray:
        """Sample two vectorized binomials per transition, as in the original walk."""

        generator = np.random.default_rng() if rng is None else rng
        current = self.initial_counts.copy()
        updated = np.empty_like(current)
        output = np.empty((self.config.n_steps, self._bin_starts.size), dtype=np.int64)
        output[0] = np.add.reduceat(current, self._bin_starts)
        for step in range(1, self.config.n_steps):
            movers = generator.binomial(current, self._move_probabilities)
            right = generator.binomial(movers, self._right_shares)
            movers -= right
            np.subtract(current, movers, out=updated)
            updated -= right
            updated[:-1] += movers[1:]
            updated[1:] += right[:-1]
            output[step] = np.add.reduceat(updated, self._bin_starts)
            current, updated = updated, current
        return output

    def run_compiled(self, rng: np.random.Generator | None = None) -> IntArray:
        """Sample the same integer law using the compiled spatial RNG backend."""

        generator = np.random.default_rng() if rng is None else rng
        seed = int(generator.integers(0, 1 << 32))
        return _exact_compiled_kernel()(
            seed,
            self.config.n_steps,
            self.initial_counts,
            self.bin_width,
            self._move_probabilities,
            self._right_shares,
        )
