"""Minimal coarse-observable controls for the 16-node-bin experiment.

These controls deliberately reuse the established direct Gaussian model and
the exact vectorized count-walk transition.  They change only what is retained
and returned: fixed contiguous spatial-bin sums replace the full node field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .compiled_simplex import compiled_warm_simplex_bank_counts
from .config import DiffusionConfig
from .direct_modal import DirectModalGaussianDiffusion
from .reduced_modal_experiments import contiguous_bin_sum_operator

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _bin_starts(n_nodes: int, width: int) -> NDArray[np.int64]:
    # Reuse the public validator so the streaming and modal controls share the
    # exact predeclared bin definition.
    contiguous_bin_sum_operator(n_nodes, width)
    return np.arange(0, n_nodes, width, dtype=np.int64)


def sum_contiguous_bins(values: NDArray[np.generic], width: int) -> NDArray[np.generic]:
    """Sum the last axis into globally left-aligned contiguous bins."""

    array = np.asarray(values)
    if array.ndim == 0:
        raise ValueError("values must have a spatial axis")
    starts = _bin_starts(array.shape[-1], width)
    return np.add.reduceat(array, starts, axis=-1)


def vectorized_multinomial_binned_diffusion(
    config: DiffusionConfig,
    *,
    bin_width: int = 16,
    rng: np.random.Generator | None = None,
) -> IntArray:
    """Run the exact vectorized walk while storing only spatial-bin outputs.

    The current and next full node-count vectors remain necessary to preserve
    the original transition law.  Unlike the established full-field walker,
    no ``(time, node)`` history is retained.  For a common seed, the returned
    bins exactly equal binning that established walk after the fact.
    """

    generator = np.random.default_rng() if rng is None else rng
    starts = _bin_starts(config.n_nodes, bin_width)
    output = np.empty((config.n_steps, starts.size), dtype=np.int64)
    current = np.zeros(config.n_nodes, dtype=np.int64)
    updated = np.empty_like(current)
    current[config.impulse_index] = config.n_particles
    output[0] = np.add.reduceat(current, starts)

    p = float(config.jump_probability)
    move_probabilities = np.full(config.n_nodes, 2.0 * p, dtype=float)
    move_probabilities[[0, -1]] = p
    right_shares = np.full(config.n_nodes, 0.5, dtype=float)
    right_shares[0] = 1.0
    right_shares[-1] = 0.0

    for time_index in range(config.n_steps - 1):
        movers = generator.binomial(current, move_probabilities)
        right = generator.binomial(movers, right_shares)
        movers -= right  # Reuse as left movers, matching the established path.
        np.subtract(current, movers, out=updated)
        updated -= right
        updated[:-1] += movers[1:]
        updated[1:] += right[:-1]
        output[time_index + 1] = np.add.reduceat(updated, starts)
        current, updated = updated, current

    return output


@dataclass(frozen=True, slots=True)
class BinnedGaussianResult:
    """A coarse Gaussian trajectory with no returned fine spatial field."""

    counts: FloatArray
    retained_modes: int
    bin_width: int
    readout: str

    @property
    def evolving_state_dimension(self) -> int:
        return self.retained_modes

    @property
    def returned_output_bytes(self) -> int:
        return self.counts.nbytes


class ReducedModalBinnedGaussian:
    """Evolve only ``M`` modes and observe fixed bins without reconstructing nodes."""

    def __init__(
        self,
        config: DiffusionConfig,
        *,
        retained_modes: int,
        bin_width: int = 16,
        psd_tolerance: float = 1.0e-10,
    ) -> None:
        self.config = config
        self.retained_modes = int(retained_modes)
        self.bin_width = int(bin_width)
        self.model = DirectModalGaussianDiffusion(
            config,
            n_modes=self.retained_modes,
            psd_tolerance=psd_tolerance,
        )
        self._bin_operator = contiguous_bin_sum_operator(config.n_nodes, self.bin_width)
        self._modal_observation = self._bin_operator @ self.model.basis.eigenvectors
        self._modal_observation.setflags(write=False)

    @property
    def n_bins(self) -> int:
        return self._bin_operator.shape[0]

    @property
    def evolving_state_dimension(self) -> int:
        return self.retained_modes

    @property
    def random_inputs_per_transition(self) -> int:
        return self.retained_modes

    @property
    def returned_output_bytes(self) -> int:
        return self.config.n_steps * self.n_bins * np.dtype(float).itemsize

    @property
    def setup_array_nbytes(self) -> int:
        arrays = (
            self.model.basis.eigenvalues,
            self.model.basis.eigenvectors,
            self.model._transition,
            self.model._one_step_factors,
            self.model._single_particle_probabilities,
            self.model._modal_means,
            self.model._modal_covariances,
            self.model._innovation_covariances,
            self.model._innovation_factors,
            self._bin_operator,
            self._modal_observation,
        )
        unique = {id(array): array for array in arrays}
        return int(sum(array.nbytes for array in unique.values()))

    def run_raw(
        self, rng: np.random.Generator | None = None
    ) -> BinnedGaussianResult:
        modal = self.model.run(rng=rng, reconstruct_spatial=False)
        if modal.spatial_counts is not None:  # pragma: no cover - guarded call
            raise RuntimeError("modal-only draw unexpectedly reconstructed nodes")
        counts = modal.modal_amplitudes @ self._modal_observation.T
        return BinnedGaussianResult(
            counts=counts,
            retained_modes=self.retained_modes,
            bin_width=self.bin_width,
            readout="raw_gaussian_bins",
        )

    def run_physical(
        self, rng: np.random.Generator | None = None
    ) -> BinnedGaussianResult:
        raw = self.run_raw(rng)
        counts = compiled_warm_simplex_bank_counts(
            raw.counts, self.config.n_particles
        )
        return BinnedGaussianResult(
            counts=counts,
            retained_modes=self.retained_modes,
            bin_width=self.bin_width,
            readout="compiled_output_only_simplex_ledger_in_bin_space",
        )
