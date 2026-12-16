"""Spatial-coordinate controls for the direct Gaussian diffusion model.

The classes in this module deliberately keep the evolving state in node
coordinates.  They are experimental controls for separating the cost of the
cosine basis from the cost of Gaussian moment matching and innovation-rank
compression.

``SpatialGaussianDiffusion`` uses the exact ensemble mean as the intensity of
the existing local conservative Gaussian transfer sampler.  Consequently its
innovation covariance is

``diag(mu[t + 1]) - P @ diag(mu[t]) @ P.T``

without constructing or factoring that dense matrix during preparation or a
trajectory draw.

``MatchedCompressedSpatialGaussianDiffusion`` transforms the packed factors
of :class:`~eigendiffusion.innovation_completion.PreparedInnovationCompletion`
into node coordinates once, then applies the same latent draws to a sparse
node-space recurrence.  It therefore has the same approximate innovation law
as the rank-compressed modal runtime while evolving ``n_nodes`` spatial
states rather than ``n_nodes`` modal states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import DiffusionConfig
from .correlated_modal import (
    _PreparedNearestNeighbourGaussianSampler,
    nearest_neighbour_transition_covariance,
)
from .innovation_completion import PreparedInnovationCompletion

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


def _apply_reflecting_transition(
    current: FloatArray,
    updated: FloatArray,
    scaled: FloatArray,
    jump_probability: float,
) -> None:
    """Apply the reflecting nearest-neighbour transition using a stencil."""

    p = float(jump_probability)
    np.multiply(current, p, out=scaled)
    np.multiply(current, 1.0 - 2.0 * p, out=updated)
    updated[0] = (1.0 - p) * current[0]
    updated[-1] = (1.0 - p) * current[-1]
    updated[:-1] += scaled[1:]
    updated[1:] += scaled[:-1]


def _prepare_exact_mean(config: DiffusionConfig) -> FloatArray:
    """Propagate the exact finite-step ensemble mean with sparse work."""

    means = np.zeros((config.n_steps, config.n_nodes), dtype=float)
    means[0, config.impulse_index] = float(config.n_particles)
    scaled = np.empty(config.n_nodes, dtype=float)
    for time_index in range(config.n_steps - 1):
        _apply_reflecting_transition(
            means[time_index],
            means[time_index + 1],
            scaled,
            config.jump_probability,
        )
    means.setflags(write=False)
    return means


def _sampler_nbytes(sampler: _PreparedNearestNeighbourGaussianSampler) -> int:
    """Return the retained NumPy storage of the small local sampler."""

    total = 0
    for name in sampler.__slots__:
        value = getattr(sampler, name)
        if isinstance(value, np.ndarray):
            total += value.nbytes
    return total


@dataclass(frozen=True, slots=True)
class SpatialGaussianResult:
    """One raw Gaussian trajectory whose dynamic state is in node space."""

    spatial_counts: FloatArray
    model_name: str
    latent_count: int

    @property
    def evolving_state_dimension(self) -> int:
        """Number of coordinates updated at every transition."""

        return int(self.spatial_counts.shape[1])

    @property
    def minimum_count(self) -> float:
        """Minimum raw count before any physical output readout."""

        return float(np.min(self.spatial_counts))

    @property
    def maximum_mass_error(self) -> float:
        """Largest raw mass drift relative to the deterministic first row."""

        mass = float(self.spatial_counts[0].sum())
        return float(np.max(np.abs(self.spatial_counts.sum(axis=1) - mass)))

    @property
    def nbytes(self) -> int:
        """Bytes in the returned full-field trajectory."""

        return self.spatial_counts.nbytes


class SpatialGaussianDiffusion:
    """Full-covariance Gaussian diffusion evolved directly in node space.

    The sampled state never sets its own innovation intensity.  Preparation
    computes the exact ensemble mean ``mu_t`` once, and every transition uses
    ``mu_t`` in the local categorical transfer covariance.  Thus this is the
    same time-inhomogeneous Gaussian moment model as the full direct modal
    recurrence, expressed without modal coefficients or dense covariance
    matrices.
    """

    def __init__(self, config: DiffusionConfig) -> None:
        self.config = config
        self._expected_counts = _prepare_exact_mean(config)
        self._noise_sampler = _PreparedNearestNeighbourGaussianSampler(
            config.n_nodes,
            config.jump_probability,
        )

    @property
    def expected_counts(self) -> FloatArray:
        """Exact ensemble mean at all saved times."""

        return self._expected_counts.copy()

    @property
    def evolving_state_dimension(self) -> int:
        return self.config.n_nodes

    @property
    def latent_width(self) -> int:
        """Number of standard normals consumed by each local transfer draw."""

        return 3 * self.config.n_nodes - 2

    @property
    def latent_count(self) -> int:
        return (self.config.n_steps - 1) * self.latent_width

    @property
    def nbytes(self) -> int:
        """Retained setup-array storage, excluding per-run scratch/output."""

        return self._expected_counts.nbytes + _sampler_nbytes(self._noise_sampler)

    def innovation_covariance(self, transition_index: int) -> FloatArray:
        """Materialize one dense innovation covariance for diagnostics only."""

        index = int(transition_index)
        if not 0 <= index < self.config.n_steps - 1:
            raise IndexError("transition_index is outside the simulated time range")
        return nearest_neighbour_transition_covariance(
            self._expected_counts[index],
            self.config.jump_probability,
        )

    def run(self, rng: np.random.Generator | None = None) -> SpatialGaussianResult:
        """Draw a raw full-field trajectory with sparse spatial updates."""

        generator = np.random.default_rng() if rng is None else rng
        counts = np.empty((self.config.n_steps, self.config.n_nodes), dtype=float)
        counts[0] = self._expected_counts[0]
        scaled = np.empty(self.config.n_nodes, dtype=float)
        workspace = self._noise_sampler.new_workspace()
        total_mass = float(self.config.n_particles)

        for time_index in range(self.config.n_steps - 1):
            updated = counts[time_index + 1]
            _apply_reflecting_transition(
                counts[time_index],
                updated,
                scaled,
                self.config.jump_probability,
            )
            updated += self._noise_sampler.sample(
                self._expected_counts[time_index],
                generator,
                workspace,
            )
            # Both terms are analytically conservative. Pin only accumulated
            # floating-point summation leakage, as the modal model pins mode 0.
            updated[-1] += total_mass - float(updated.sum())

        return SpatialGaussianResult(
            spatial_counts=counts,
            model_name="spatial_gaussian_full_innovation",
            latent_count=self.latent_count,
        )


class MatchedCompressedSpatialGaussianDiffusion:
    """Spatial recurrence with the modal baseline's packed covariance factors."""

    def __init__(
        self,
        config: DiffusionConfig,
        prepared_modal: PreparedInnovationCompletion,
    ) -> None:
        self.config = config
        sampler = prepared_modal.sampler
        factors = np.asarray(sampler.joint_factors, dtype=float)
        vectors = np.asarray(prepared_modal.basis.eigenvectors, dtype=float)
        if factors.shape[:2] != (config.n_steps - 1, config.n_nodes):
            raise ValueError("prepared modal factors do not match the configuration")
        if vectors.shape != (config.n_nodes, config.n_nodes):
            raise ValueError("prepared modal basis must contain all spatial modes")
        if prepared_modal.initial_modal.shape != (config.n_nodes,):
            raise ValueError("prepared modal initial state does not match n_nodes")

        mode_indices = np.arange(config.n_nodes, dtype=float)
        expected_eigenvalues = (
            2.0
            * config.jump_rate
            * (1.0 - np.cos(np.pi * mode_indices / config.n_nodes))
        )
        prepared_diagonal = np.asarray(prepared_modal.one_step_factors, dtype=float)
        expected_diagonal = 1.0 - config.dt * expected_eigenvalues
        if not np.allclose(
            prepared_diagonal,
            expected_diagonal,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ValueError(
                "prepared modal transition factors do not match the configuration"
            )
        if not np.allclose(
            prepared_modal.basis.eigenvalues,
            expected_eigenvalues,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ValueError(
                "prepared modal basis eigenvalues do not match the configuration"
            )

        initial_spatial = prepared_modal.initial_modal @ vectors.T
        expected_initial = np.zeros(config.n_nodes, dtype=float)
        expected_initial[config.impulse_index] = float(config.n_particles)
        if not np.allclose(
            initial_spatial,
            expected_initial,
            rtol=1.0e-12,
            atol=1.0e-9,
        ):
            raise ValueError(
                "prepared modal initial mass or impulse does not match the configuration"
            )

        # For a modal innovation eta, V @ eta is its node-space counterpart.
        # NumPy matmul broadcasts V across the transition stack and uses the
        # same packed latent-column order as the modal runtime.
        self._spatial_factors = np.matmul(vectors, factors)
        self._initial_spatial = initial_spatial
        self._selected_ranks = np.asarray(sampler.selected_ranks, dtype=np.intp).copy()
        self._active_columns = (
            None
            if sampler._active_columns is None
            else np.asarray(sampler._active_columns, dtype=bool).copy()
        )
        self._latent_count = int(sampler.latent_count)
        for array in (
            self._spatial_factors,
            self._initial_spatial,
            self._selected_ranks,
        ):
            array.setflags(write=False)
        if self._active_columns is not None:
            self._active_columns.setflags(write=False)

    @classmethod
    def from_config(
        cls,
        config: DiffusionConfig,
        *,
        retained_modes: int,
        conditional_rank: int | None = None,
        pseudoinverse_tolerance: float = 1.0e-12,
        psd_tolerance: float = 1.0e-10,
    ) -> MatchedCompressedSpatialGaussianDiffusion:
        """Prepare modal factors, transform them once, and release modal state."""

        prepared = PreparedInnovationCompletion.from_config(
            config,
            retained_modes=retained_modes,
            conditional_rank=conditional_rank,
            pseudoinverse_tolerance=pseudoinverse_tolerance,
            psd_tolerance=psd_tolerance,
        )
        return cls(config, prepared)

    @property
    def evolving_state_dimension(self) -> int:
        return self.config.n_nodes

    @property
    def latent_count(self) -> int:
        return self._latent_count

    @property
    def maximum_latent_width(self) -> int:
        return int(self._spatial_factors.shape[2])

    @property
    def selected_ranks(self) -> IntArray:
        return self._selected_ranks.copy()

    @property
    def spatial_innovation_factors(self) -> FloatArray:
        """Packed node-space factors, copied for diagnostics."""

        return self._spatial_factors.copy()

    @property
    def nbytes(self) -> int:
        """Retained setup-array storage, excluding per-run output."""

        active_bytes = 0 if self._active_columns is None else self._active_columns.nbytes
        return (
            self._spatial_factors.nbytes
            + self._initial_spatial.nbytes
            + self._selected_ranks.nbytes
            + active_bytes
        )

    def _draw_innovations(self, rng: np.random.Generator) -> FloatArray:
        transitions, _, width = self._spatial_factors.shape
        draws = rng.standard_normal(self._latent_count)
        if self._active_columns is None:
            latent = draws.reshape(transitions, width)
        else:
            latent = np.zeros((transitions, width), dtype=float)
            latent[self._active_columns] = draws
        return np.einsum(
            "tij,tj->ti",
            self._spatial_factors,
            latent,
            optimize=False,
        )

    def run(self, rng: np.random.Generator | None = None) -> SpatialGaussianResult:
        """Draw the covariance-matched path using only a spatial dynamic state."""

        generator = np.random.default_rng() if rng is None else rng
        innovations = self._draw_innovations(generator)
        counts = np.empty((self.config.n_steps, self.config.n_nodes), dtype=float)
        counts[0] = self._initial_spatial
        scaled = np.empty(self.config.n_nodes, dtype=float)
        for time_index, innovation in enumerate(innovations):
            _apply_reflecting_transition(
                counts[time_index],
                counts[time_index + 1],
                scaled,
                self.config.jump_probability,
            )
            counts[time_index + 1] += innovation

        return SpatialGaussianResult(
            spatial_counts=counts,
            model_name="spatial_gaussian_matched_rank_compressed",
            latent_count=self._latent_count,
        )

