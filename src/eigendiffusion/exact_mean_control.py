"""Replace the deterministic bin mean while keeping the retained Gaussian dynamics."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .coarse_observable_controls import BinnedGaussianResult, _bin_starts
from .config import DiffusionConfig
from .fixed_count_controls import validate_fixed_initial_counts
from .selected_mode_controls import SelectedModeModalBins


class ExactMeanModalBins(SelectedModeModalBins):
    """Observe the existing reduced fluctuations around the exact bin mean.

    A prepared deterministic translation replaces the projected mean of the
    original bin readout. Thus the same random draw produces the same centered
    trajectory in both readouts. No additional modes or innovations are needed.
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
        super().__init__(
            config,
            initial_counts,
            mode_indices=mode_indices,
            bin_width=bin_width,
            psd_tolerance=psd_tolerance,
        )
        # The parent has already computed the exact population-averaged fine
        # probabilities, including the correct weights for fixed multi-origin
        # counts. Observe them directly without storing another fine history.
        self._exact_mean_schedule = self.model._single_particle_probabilities @ self._bin_operator.T
        self._exact_mean_schedule *= self.config.n_particles
        self._mean_shift_schedule = self._exact_mean_schedule - super().mean
        self._exact_mean_schedule.setflags(write=False)
        self._mean_shift_schedule.setflags(write=False)

    @property
    def exact_mean_schedule(self) -> NDArray[np.float64]:
        """Read-only expected counts, shaped as saved times by reporting bins."""
        return self._exact_mean_schedule

    @property
    def mean(self) -> NDArray[np.float64]:
        return self.exact_mean_schedule

    @property
    def mean_shift_schedule(self) -> NDArray[np.float64]:
        """Read-only exact mean minus the analytic retained-mode mean."""
        return self._mean_shift_schedule

    @property
    def mean_schedule_nbytes(self) -> int:
        """Persistent storage of the exact bin mean and cached translation."""
        return self._exact_mean_schedule.nbytes + self._mean_shift_schedule.nbytes

    @property
    def setup_array_nbytes(self) -> int:
        return super().setup_array_nbytes + self.mean_schedule_nbytes

    def shift_raw_counts(self, raw_counts: ArrayLike) -> NDArray[np.float64]:
        """Translate baseline raw counts, keeping the paired input unchanged."""
        values = np.asarray(raw_counts, dtype=float)
        if values.shape[-2:] != self._mean_shift_schedule.shape:
            raise ValueError("raw_counts must end with the saved-time and reporting-bin axes")
        return values + self._mean_shift_schedule

    def run_raw(self, rng: np.random.Generator | None = None) -> BinnedGaussianResult:
        result = super().run_raw(rng)
        # result.counts is freshly allocated by the original readout, so the
        # offset can be added in place without another trajectory-sized buffer.
        np.add(result.counts, self._mean_shift_schedule, out=result.counts)
        return replace(result, readout="raw_exact_mean_gaussian_bins")


def reachable_reporting_bins(
    config: DiffusionConfig,
    initial_counts: ArrayLike,
    *,
    bin_width: int = 16,
) -> NDArray[np.bool_]:
    """Return exact-step reachability from all occupied initial nodes.

    Propagate Boolean support using the positive transitions of the reflecting
    stencil. Interior stay edges disappear at jump probability one half, while
    the two reflecting endpoints retain their stay edges.
    """
    counts = validate_fixed_initial_counts(config, initial_counts)
    starts = _bin_starts(config.n_nodes, bin_width)
    jump = min(float(config.jump_probability), 0.5)
    current = counts > 0
    updated = np.empty_like(current)
    reachable = np.empty((config.n_steps, starts.size), dtype=bool)
    for step in range(config.n_steps):
        np.logical_or.reduceat(current, starts, out=reachable[step])
        if jump < 0.5:
            updated[:] = current
        else:
            updated.fill(False)
            updated[0], updated[-1] = current[0], current[-1]
        if jump > 0.0:
            updated[:-1] |= current[1:]
            updated[1:] |= current[:-1]
        current, updated = updated, current
    return reachable
