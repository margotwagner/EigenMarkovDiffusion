"""Controlled reduced-state experiments for direct modal Gaussian diffusion.

The production innovation-completion model compresses the number of random
inputs, but still advances every modal coefficient.  This module provides the
deliberately simpler controls needed to measure a *state-dimension* reduction:

* :class:`DirectModalGaussianDiffusion` is used directly for an ``M``-state
  simulation from the initial frame; and
* :class:`DirectModalGaussianHandoff` advances all modes only through a chosen
  transient, discards the unresolved coordinates, and advances only the first
  ``M`` modes thereafter.

Both controls use the exact retained blocks of the time-dependent innovation
covariance.  They therefore reproduce the exact retained Gaussian first and
second moments, while their reconstructed fine-grid fields omit all discarded
spatial fluctuations.  They are Gaussian moment models, not multinomial
particle walkers.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .config import DiffusionConfig
from .direct_modal import (
    DirectModalGaussianDiffusion,
    _cosine_basis,
    _modal_covariance,
)
from .references import multinomial_node_probabilities

FloatArray = NDArray[np.float64]


def contiguous_bin_sum_operator(n_nodes: int, width: int) -> FloatArray:
    """Return a left-to-right, nonoverlapping node-bin sum operator.

    Each row sums ``width`` consecutive original-grid nodes.  When ``n_nodes``
    is not divisible by ``width``, the final row sums the remaining nodes.  The
    definition is deterministic and independent of any simulated result, which
    makes it suitable for predeclared coarse-observable comparisons.
    """

    if not isinstance(n_nodes, Integral) or int(n_nodes) <= 0:
        raise ValueError("n_nodes must be a positive integer")
    if not isinstance(width, Integral) or int(width) <= 0:
        raise ValueError("width must be a positive integer")
    nodes = int(n_nodes)
    bin_width = int(width)
    n_bins = (nodes + bin_width - 1) // bin_width
    operator = np.zeros((n_bins, nodes), dtype=float)
    for bin_index in range(n_bins):
        start = bin_index * bin_width
        stop = min(start + bin_width, nodes)
        operator[bin_index, start:stop] = 1.0
    return operator


def _resolve_handoff_step(config: DiffusionConfig, handoff_time: float) -> int:
    requested = float(handoff_time)
    if not np.isfinite(requested):
        raise ValueError("handoff_time must be finite")
    lower = float(config.times[0])
    upper = float(config.times[-1])
    if requested < lower - 1.0e-12 or requested > upper + 1.0e-12:
        raise ValueError("handoff_time must lie inside the simulated interval")
    return int(np.argmin(np.abs(config.times - requested)))


@dataclass(frozen=True, slots=True)
class BinnedCountTrajectory:
    """One predeclared contiguous-bin observable history."""

    width: int
    counts: FloatArray


@dataclass(frozen=True, slots=True)
class DirectModalGaussianHandoffResult:
    """A variable-dimension direct-Gaussian handoff trajectory.

    ``pre_handoff_full_modal_amplitudes`` contains frames ``[0, h)`` only and
    therefore never stores an unresolved post-handoff history.  The retained
    history contains the first ``M`` coefficients at every saved frame; its
    ``[h:]`` view is the actual state advanced after the switch.
    """

    retained_modal_amplitudes: FloatArray
    pre_handoff_full_modal_amplitudes: FloatArray
    spatial_counts: FloatArray | None
    binned_counts: tuple[BinnedCountTrajectory, ...]
    handoff_step: int
    handoff_time: float
    initial_modes: int
    retained_modes: int
    state_update_count: int
    full_state_update_count: int
    model_name: str = "direct_modal_gaussian_handoff"

    @property
    def post_handoff_modal_amplitudes(self) -> FloatArray:
        """Return the genuinely ``M``-dimensional state at and after handoff."""

        return self.retained_modal_amplitudes[self.handoff_step :]

    @property
    def modal_update_fraction_of_full(self) -> float:
        """Return actual coordinate updates relative to a full-state run."""

        if self.full_state_update_count == 0:
            return 0.0
        return self.state_update_count / self.full_state_update_count

    def binned(self, width: int) -> FloatArray:
        """Return one requested binned history."""

        for trajectory in self.binned_counts:
            if trajectory.width == width:
                return trajectory.counts
        raise KeyError(f"bin width {width} was not requested")


class DirectModalGaussianHandoff:
    """Advance all modes transiently, then advance only the first ``M`` modes.

    A full direct-Gaussian factor is used for each of the first ``h``
    transitions.  At saved frame ``h`` the unresolved coordinates are
    discarded.  All later transitions use factors of the exact retained block
    ``Q_RR,t`` prepared by :class:`DirectModalGaussianDiffusion` at rank ``M``.

    Setup factors are stored only for the transitions on which they are used:
    ``(h, J, J)`` before handoff and ``(T - 1 - h, M, M)`` afterward.  No
    ``(T, J)`` state history or post-handoff unresolved state is retained.
    """

    def __init__(
        self,
        config: DiffusionConfig,
        *,
        retained_modes: int,
        handoff_time: float,
        psd_tolerance: float = 1.0e-10,
    ) -> None:
        modes = int(retained_modes)
        if not 1 <= modes <= config.n_nodes:
            raise ValueError("retained_modes must lie in [1, n_nodes]")
        self.config = config
        self.retained_modes = modes
        self.initial_modes = config.n_nodes
        self.requested_handoff_time = float(handoff_time)
        self.handoff_step = _resolve_handoff_step(config, handoff_time)
        self.handoff_time = float(config.times[self.handoff_step])

        # Build each exact covariance oracle once, then retain only the runtime
        # arrays needed on its side of the handoff.  Using the internal cached
        # arrays avoids allocating public-property copies of complete histories.
        reduced = DirectModalGaussianDiffusion(
            config,
            n_modes=modes,
            psd_tolerance=psd_tolerance,
        )
        self._retained_vectors = reduced.basis.eigenvectors.copy()
        self._retained_diagonal = reduced._one_step_factors.copy()
        self._post_factors = reduced._innovation_factors[self.handoff_step :].copy()
        reduced_initial = reduced._modal_means[0].copy()

        if modes == config.n_nodes:
            full = reduced
            self._full_vectors = self._retained_vectors
            self._full_diagonal = self._retained_diagonal
            self._full_prefix_factors = full._innovation_factors[
                : self.handoff_step
            ].copy()
            self._initial_full_modal = reduced_initial
        elif self.handoff_step > 0:
            full = DirectModalGaussianDiffusion(
                config,
                n_modes=config.n_nodes,
                psd_tolerance=psd_tolerance,
            )
            self._full_vectors = full.basis.eigenvectors.copy()
            self._full_diagonal = full._one_step_factors.copy()
            self._full_prefix_factors = full._innovation_factors[
                : self.handoff_step
            ].copy()
            self._initial_full_modal = full._modal_means[0].copy()
        else:
            # A zero-time handoff is exactly the start-reduced control and need
            # not prepare or retain any full-rank factor.
            self._full_vectors = np.empty((config.n_nodes, 0), dtype=float)
            self._full_diagonal = np.empty(0, dtype=float)
            self._full_prefix_factors = np.empty(
                (0, config.n_nodes, config.n_nodes), dtype=float
            )
            self._initial_full_modal = reduced_initial

        for array in (
            self._retained_vectors,
            self._retained_diagonal,
            self._post_factors,
            self._full_vectors,
            self._full_diagonal,
            self._full_prefix_factors,
            self._initial_full_modal,
        ):
            array.setflags(write=False)

    @property
    def pre_handoff_factor_shape(self) -> tuple[int, int, int]:
        """Shape of the stored full-rank transition factors."""

        return self._full_prefix_factors.shape

    @property
    def post_handoff_factor_shape(self) -> tuple[int, int, int]:
        """Shape of the stored reduced transition factors."""

        return self._post_factors.shape

    @property
    def state_update_count(self) -> int:
        """Number of modal scalar coordinates advanced by one trajectory."""

        transitions = self.config.n_steps - 1
        return (
            self.handoff_step * self.initial_modes
            + (transitions - self.handoff_step) * self.retained_modes
        )

    @property
    def modal_update_fraction_of_full(self) -> float:
        """Coordinate-update count relative to evolving all modes throughout."""

        full = (self.config.n_steps - 1) * self.initial_modes
        return self.state_update_count / full

    @property
    def setup_array_nbytes(self) -> int:
        """Logical bytes in the compact runtime arrays retained by this model."""

        arrays = (
            self._retained_vectors,
            self._retained_diagonal,
            self._post_factors,
            self._full_vectors,
            self._full_diagonal,
            self._full_prefix_factors,
            self._initial_full_modal,
        )
        unique: dict[int, np.ndarray] = {id(array): array for array in arrays}
        return int(sum(array.nbytes for array in unique.values()))

    def run(
        self,
        rng: np.random.Generator | None = None,
        *,
        reconstruct_spatial: bool = True,
        bin_widths: Sequence[int] = (),
    ) -> DirectModalGaussianHandoffResult:
        """Draw one path, optionally returning fine-grid and/or binned fields.

        Passing ``reconstruct_spatial=False`` with nonempty ``bin_widths`` is a
        coarse-observables-only path: bin counts are formed directly from modal
        coefficients without allocating a ``(time, n_nodes)`` spatial history.
        """

        widths = tuple(dict.fromkeys(int(width) for width in bin_widths))
        for width in widths:
            # Reuse the public validator and establish the output shape early.
            contiguous_bin_sum_operator(self.config.n_nodes, width)

        generator = np.random.default_rng() if rng is None else rng
        steps = self.config.n_steps
        nodes = self.config.n_nodes
        modes = self.retained_modes
        handoff = self.handoff_step

        retained = np.empty((steps, modes), dtype=float)
        pre_full = np.empty((handoff, nodes), dtype=float)

        if handoff:
            pre_latent = generator.standard_normal((handoff, nodes))
            pre_innovations = np.einsum(
                "tij,tj->ti",
                self._full_prefix_factors,
                pre_latent,
                optimize=False,
            )
            full_current = self._initial_full_modal.copy()
            conserved_mass_mode = float(full_current[0])
            for time_index in range(handoff):
                pre_full[time_index] = full_current
                retained[time_index] = full_current[:modes]
                full_current = self._full_diagonal * full_current
                full_current += pre_innovations[time_index]
                full_current[0] = conserved_mass_mode
            retained[handoff] = full_current[:modes]
        else:
            retained[0] = self._initial_full_modal[:modes]
            conserved_mass_mode = float(retained[0, 0])

        post_transitions = steps - 1 - handoff
        if post_transitions:
            post_latent = generator.standard_normal((post_transitions, modes))
            post_innovations = np.einsum(
                "tij,tj->ti",
                self._post_factors,
                post_latent,
                optimize=False,
            )
            current = retained[handoff].copy()
            for offset, innovation in enumerate(post_innovations):
                current = self._retained_diagonal * current + innovation
                current[0] = conserved_mass_mode
                retained[handoff + offset + 1] = current

        spatial: FloatArray | None = None
        if reconstruct_spatial:
            spatial = np.empty((steps, nodes), dtype=float)
            if handoff:
                spatial[:handoff] = pre_full @ self._full_vectors.T
            spatial[handoff:] = retained[handoff:] @ self._retained_vectors.T

        binned: list[BinnedCountTrajectory] = []
        for width in widths:
            operator = contiguous_bin_sum_operator(nodes, width)
            counts = np.empty((steps, operator.shape[0]), dtype=float)
            if handoff:
                full_observation = operator @ self._full_vectors
                counts[:handoff] = pre_full @ full_observation.T
            retained_observation = operator @ self._retained_vectors
            counts[handoff:] = retained[handoff:] @ retained_observation.T
            binned.append(BinnedCountTrajectory(width=width, counts=counts))

        full_updates = (steps - 1) * nodes
        return DirectModalGaussianHandoffResult(
            retained_modal_amplitudes=retained,
            pre_handoff_full_modal_amplitudes=pre_full,
            spatial_counts=spatial,
            binned_counts=tuple(binned),
            handoff_step=handoff,
            handoff_time=self.handoff_time,
            initial_modes=nodes,
            retained_modes=modes,
            state_update_count=self.state_update_count,
            full_state_update_count=full_updates,
        )

    def run_coarse(
        self,
        rng: np.random.Generator | None = None,
        *,
        bin_widths: Sequence[int] = (4, 8, 16),
    ) -> DirectModalGaussianHandoffResult:
        """Draw a path and return modal plus binned outputs, but no fine field."""

        return self.run(
            rng,
            reconstruct_spatial=False,
            bin_widths=bin_widths,
        )


@dataclass(frozen=True, slots=True)
class AnalyticProjectionErrors:
    """Systematic moment loss caused solely by the retained spatial subspace."""

    retained_modes: int
    handoff_step: int
    handoff_time: float
    bin_width: int | None
    observable_dimension: int
    mean_relative_l2_error: float
    variance_relative_l2_error: float
    covariance_relative_frobenius_error: float
    modal_update_fraction_of_full: float


def analytic_projection_errors(
    config: DiffusionConfig,
    *,
    retained_modes: int,
    handoff_time: float = 0.0,
    bin_width: int | None = None,
    covariance_time_indices: Sequence[int] | None = None,
) -> AnalyticProjectionErrors:
    """Return exact systematic moment errors for a raw retained reconstruction.

    Before handoff the comparison is exact.  At and after handoff, multinomial
    moments are projected into the first ``retained_modes`` cosine modes.  With
    ``bin_width`` the same predeclared contiguous sum operator is applied to
    both the exact and projected moments before errors are measured.

    The calculation is analytic: no Gaussian or multinomial trajectories are
    sampled, so the reported ratios contain no Monte Carlo error.
    """

    modes = int(retained_modes)
    if not 1 <= modes <= config.n_nodes:
        raise ValueError("retained_modes must lie in [1, n_nodes]")
    handoff = _resolve_handoff_step(config, handoff_time)
    if bin_width is None:
        observation = np.eye(config.n_nodes, dtype=float)
    else:
        observation = contiguous_bin_sum_operator(config.n_nodes, bin_width)

    if covariance_time_indices is None:
        covariance_indices = np.arange(config.n_steps, dtype=int)
    else:
        covariance_indices = np.asarray(tuple(covariance_time_indices), dtype=int)
        if covariance_indices.ndim != 1 or covariance_indices.size == 0:
            raise ValueError("covariance_time_indices must be nonempty")
        if (
            int(np.min(covariance_indices)) < 0
            or int(np.max(covariance_indices)) >= config.n_steps
        ):
            raise ValueError("covariance time index outside simulated interval")

    particle_count = float(config.n_particles)
    probabilities = multinomial_node_probabilities(config)
    vectors = _cosine_basis(config, modes).eigenvectors
    observed_vectors = observation @ vectors

    # The observation rows are disjoint indicator bins (or identity rows), so
    # aggregating multinomial categories simply sums their probabilities.
    observed_probabilities = probabilities @ observation.T
    exact_mean = particle_count * observed_probabilities
    modal_mean = particle_count * probabilities @ vectors
    projected_mean = modal_mean @ observed_vectors.T
    hybrid_mean = exact_mean.copy()
    hybrid_mean[handoff:] = projected_mean[handoff:]

    exact_variance = particle_count * observed_probabilities * (
        1.0 - observed_probabilities
    )
    projected_variance = np.empty_like(exact_variance)
    covariance_numerator_squared = 0.0
    covariance_denominator_squared = 0.0
    selected = set(int(index) for index in covariance_indices)

    for time_index, probability in enumerate(probabilities):
        modal_covariance = _modal_covariance(
            probability,
            vectors,
            particle_count,
        )
        projected_variance[time_index] = np.einsum(
            "ia,ab,ib->i",
            observed_vectors,
            modal_covariance,
            observed_vectors,
            optimize=True,
        )
        if time_index not in selected:
            continue
        q = observed_probabilities[time_index]
        exact_covariance = particle_count * (
            np.diag(q) - np.outer(q, q)
        )
        covariance_denominator_squared += float(
            np.sum(exact_covariance * exact_covariance)
        )
        if time_index >= handoff:
            projected_covariance = (
                observed_vectors @ modal_covariance @ observed_vectors.T
            )
            difference = projected_covariance - exact_covariance
            covariance_numerator_squared += float(np.sum(difference * difference))

    hybrid_variance = exact_variance.copy()
    hybrid_variance[handoff:] = projected_variance[handoff:]

    def relative_norm(numerator: FloatArray, denominator: FloatArray) -> float:
        scale = float(np.linalg.norm(denominator.ravel()))
        value = float(np.linalg.norm(numerator.ravel()))
        if scale == 0.0:
            return 0.0 if value == 0.0 else float("inf")
        return value / scale

    full_updates = (config.n_steps - 1) * config.n_nodes
    state_updates = (
        handoff * config.n_nodes
        + (config.n_steps - 1 - handoff) * modes
    )
    covariance_error = (
        0.0
        if covariance_denominator_squared == 0.0
        else float(
            np.sqrt(covariance_numerator_squared / covariance_denominator_squared)
        )
    )
    return AnalyticProjectionErrors(
        retained_modes=modes,
        handoff_step=handoff,
        handoff_time=float(config.times[handoff]),
        bin_width=bin_width,
        observable_dimension=observation.shape[0],
        mean_relative_l2_error=relative_norm(hybrid_mean - exact_mean, exact_mean),
        variance_relative_l2_error=relative_norm(
            hybrid_variance - exact_variance,
            exact_variance,
        ),
        covariance_relative_frobenius_error=covariance_error,
        modal_update_fraction_of_full=state_updates / full_updates,
    )

