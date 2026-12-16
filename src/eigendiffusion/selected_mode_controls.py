"""Fixed-count Gaussian diffusion projected onto explicitly selected eigenmodes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import DiffusionConfig
from .direct_modal import _cosine_basis, _modal_transition_diagonal
from .fixed_count_controls import FixedCountModalBins, _FixedCountDirectModal, validate_fixed_initial_counts
from .operators import Eigenbasis
from .reduced_modal_experiments import contiguous_bin_sum_operator
from .references import random_walk_transition_matrix


class _SelectedFixedCountDirectModal(_FixedCountDirectModal):
    """Prepare the inherited moment and innovation methods with a subset basis."""

    def __init__(
        self,
        config: DiffusionConfig,
        initial_counts: NDArray[np.int64],
        mode_indices: tuple[int, ...],
        psd_tolerance: float,
    ) -> None:
        self._initial_counts = initial_counts
        self._origins = np.flatnonzero(initial_counts)
        self._cohort_counts = initial_counts[self._origins]
        if self._origins.size == 1:
            config = replace(config, impulse_index=int(self._origins[0]))
        self.config = config

        # Select columns before preparing moments or factoring innovations.
        # Reuse the reflecting DCT-II basis convention from the prefix model.
        prefix = _cosine_basis(config, mode_indices[-1] + 1)
        columns = np.asarray(mode_indices, dtype=np.intp)
        self.basis = Eigenbasis(
            eigenvalues=prefix.eigenvalues[columns],
            eigenvectors=np.ascontiguousarray(prefix.eigenvectors[:, columns]),
        )
        self._transition = random_walk_transition_matrix(config)
        self._one_step_factors = _modal_transition_diagonal(config, self.basis)
        self._psd_tolerance = psd_tolerance
        self._single_particle_probabilities = self._prepare_probabilities()
        self._modal_means, self._modal_covariances = self._prepare_modal_moments()
        self._innovation_covariances, self._innovation_factors = self._prepare_innovations()


class SelectedModeModalBins(FixedCountModalBins):
    """Evolve an explicit set of reflecting cosine modes and return reporting bins.

    ``mode_indices`` are distinct zero-based frequencies in the full basis and
    must include the conserved mass mode 0. The frequencies are sorted so the
    mass coordinate comes first and coordinate order is independent of how the
    set was selected. The count cohort moments, Gaussian dynamics, bin map,
    and physical correction are shared with :class:`FixedCountModalBins`.
    """

    def __init__(
        self,
        config: DiffusionConfig,
        initial_counts: ArrayLike,
        *,
        mode_indices: Iterable[int],
        bin_width: int = 16,
        psd_tolerance: float = 1.0e-10,
    ) -> None:
        modes = tuple(mode_indices)
        if not modes or any(
            not isinstance(mode, Integral) or isinstance(mode, bool) for mode in modes
        ):
            raise ValueError("mode_indices must be a nonempty collection of integer indices")
        modes = tuple(sorted(map(int, modes)))
        if modes[0] < 0 or modes[-1] >= config.n_nodes or len(set(modes)) != len(modes):
            raise ValueError("mode_indices must be distinct and within the full basis")
        if modes[0] != 0:
            raise ValueError("mode_indices must include the conserved mass mode 0")
        if not np.isfinite(psd_tolerance) or psd_tolerance <= 0.0:
            raise ValueError("psd_tolerance must be positive and finite")
        self.mode_indices = modes

        if modes == tuple(range(len(modes))):
            super().__init__(
                config,
                initial_counts,
                retained_modes=len(modes),
                bin_width=bin_width,
                psd_tolerance=psd_tolerance,
            )
            return

        self.config = config
        self.retained_modes = len(modes)
        self._bin_operator = contiguous_bin_sum_operator(config.n_nodes, bin_width)
        self.bin_width = int(bin_width)
        self.model = _SelectedFixedCountDirectModal(
            config,
            validate_fixed_initial_counts(config, initial_counts),
            modes,
            float(psd_tolerance),
        )
        self._modal_observation = self._bin_operator @ self.model.basis.eigenvectors
        self._modal_observation.setflags(write=False)
