"""Covariance-based subset selection in a fixed diffusion eigenbasis."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ObservedCovarianceObjective:
    """Compare modal subsets through covariance in the reporting coordinates.

    Each cross-covariance block already includes propagation on its column
    axis, e.g. `C_t @ diag(gamma**lag)`. A subset restricts both axes of
    each block, so the objective retains all interactions within that subset.
    Weighted squared errors are summed after scaling each block. The default
    scale is its exact observed Frobenius norm. Exactly zero blocks use the
    largest observed norm (or 1 if every block is zero).
    """

    def __init__(
        self,
        cross_covariances: ArrayLike,
        observation: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        scales: ArrayLike | None = None,
    ) -> None:
        blocks = np.array(cross_covariances, dtype=float, copy=True)
        observe = np.array(observation, dtype=float, copy=True)
        if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or not blocks.size:
            raise ValueError("cross_covariances must have shape (targets, modes, modes)")
        if observe.ndim != 2 or observe.shape[1] != blocks.shape[1] or not observe.size:
            raise ValueError("observation must have shape (outputs, modes)")
        if not np.all(np.isfinite(blocks)) or not np.all(np.isfinite(observe)):
            raise ValueError("covariance blocks and observation must be finite")
        exact = observe @ blocks @ observe.T
        if scales is None:
            denominators = np.linalg.norm(exact, axis=(1, 2))
            fallback = denominators.max()
            denominators[denominators == 0.0] = fallback if fallback > 0.0 else 1.0
        else:
            denominators = np.array(scales, dtype=float, copy=True)
        if (
            denominators.shape != (len(blocks),)
            or not np.all(np.isfinite(denominators))
            or np.any(denominators <= 0.0)
        ):
            raise ValueError("scales must contain one positive finite value per target")
        if weights is None:
            importance = np.ones(len(blocks))
        else:
            importance = np.array(weights, dtype=float, copy=True)
        if (
            importance.shape != (len(blocks),)
            or not np.all(np.isfinite(importance))
            or np.any(importance < 0)
            or not np.any(importance > 0)
        ):
            raise ValueError("weights must be finite and nonnegative with positive total")
        importance /= importance.max()
        importance /= importance.sum()
        for array in (blocks, observe, exact, denominators, importance):
            array.setflags(write=False)
        self.cross_covariances = blocks
        self.observation = observe
        self.exact_covariance = exact
        self.scales = denominators
        self.weights = importance

    @property
    def n_modes(self) -> int:
        return self.observation.shape[1]

    def _mode_indices(self, modes: ArrayLike) -> NDArray[np.int64]:
        selected = np.asarray(modes)
        if selected.ndim != 1 or (selected.size and selected.dtype.kind not in "iu"):
            raise ValueError("modes must be a vector of integer indices")
        if np.any(selected < 0) or np.any(selected >= self.n_modes):
            raise ValueError("mode index out of range")
        if np.unique(selected).size != selected.size:
            raise ValueError("duplicate mode index")
        return selected.astype(np.int64, copy=False)

    def predicted_covariance(self, modes: ArrayLike) -> NDArray[np.float64]:
        indices = self._mode_indices(modes)
        observe = self.observation[:, indices]
        return observe @ self.cross_covariances[:, indices[:, None], indices] @ observe.T

    def relative_errors(self, modes: ArrayLike) -> NDArray[np.float64]:
        error = self.predicted_covariance(modes) - self.exact_covariance
        return np.linalg.norm(error, axis=(1, 2)) / self.scales

    def score(self, modes: ArrayLike) -> float:
        error = self.relative_errors(modes)
        return float(np.sqrt(self.weights @ error**2))

    def _weighted_blocks(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        factor = np.sqrt(self.weights)[:, None, None] / self.scales[:, None, None]
        return self.cross_covariances * factor, self.exact_covariance * factor

    def _ranked_order(
        self, scores: NDArray[np.float64], required_modes: ArrayLike
    ) -> NDArray[np.int64]:
        required = self._mode_indices(required_modes)
        candidates = np.setdiff1d(np.arange(self.n_modes), required, assume_unique=True)
        return np.concatenate((required, candidates[np.argsort(-scores[candidates], kind="stable")]))

    def observable_energy_order(
        self, indices: ArrayLike | None = None, required_modes: ArrayLike = (0,)
    ) -> NDArray[np.int64]:
        """Rank by modal variance times squared observation gain.

        Use indices of symmetric same-time blocks when the objective also
        includes lagged blocks. This diagonal baseline omits cross-mode terms
        from the ranking, while evaluation still uses the full subset blocks.
        """

        selected = np.arange(len(self.weights)) if indices is None else np.asarray(indices)
        if (
            selected.ndim != 1 or not selected.size or selected.dtype.kind not in "iu"
            or np.any(selected < 0) or np.any(selected >= len(self.weights))
        ):
            raise ValueError("indices must identify one or more valid covariance targets")
        diagonal = np.diagonal(self.cross_covariances[selected], axis1=1, axis2=2)
        weighted_variances = (self.weights[selected] / self.scales[selected]) @ diagonal
        output_gain = np.sum(self.observation**2, axis=0)
        return self._ranked_order(weighted_variances * output_gain, required_modes)

    def contribution_order(self, required_modes: ArrayLike = (0,)) -> NDArray[np.int64]:
        """Rank each mode by the covariance error incurred when omitting it."""

        blocks, _ = self._weighted_blocks()
        observe = self.observation
        rows = blocks @ observe.T
        cols = blocks.swapaxes(1, 2) @ observe.T
        diagonal = np.diagonal(blocks, axis1=1, axis2=2)
        # Remove the diagonal once because it appears in both row and column.
        rows -= diagonal[..., None] * observe.T
        ratings = _update_squared_norm(observe, rows, cols)
        return self._ranked_order(ratings, required_modes)

    def greedy_order(
        self, max_modes: int, required_modes: ArrayLike = (0,)
    ) -> NDArray[np.int64]:
        """Fit nested subsets by checking every possible one-mode addition.

        Each candidate contributes two rank-one output updates. Their squared
        norms and products with the residual can be computed without forming a
        separate (target, output, output) tensor for every candidate. Scores
        are recomputed for every addition because cross terms depend on the
        current subset. Exact ties favor the lower candidate index.
        """

        required = self._mode_indices(required_modes)
        if not isinstance(max_modes, Integral) or not len(required) <= max_modes <= self.n_modes:
            raise ValueError("max_modes must include the required modes and fit the basis")
        blocks, exact = self._weighted_blocks()
        observe = self.observation
        diagonal = np.diagonal(blocks, axis1=1, axis2=2)
        diagonal_rows = diagonal[..., None] * observe.T
        rows = np.zeros_like(diagonal_rows)
        cols = np.zeros_like(diagonal_rows)
        residual = exact.copy()
        used = np.zeros(self.n_modes, dtype=bool)
        order = np.empty(max_modes, dtype=np.int64)
        for position in range(max_modes):
            if position < len(required):
                mode = required[position]
            else:
                candidate_rows = rows + diagonal_rows
                residual_right = (residual @ observe).swapaxes(1, 2)
                residual_left = (residual.swapaxes(1, 2) @ observe).swapaxes(1, 2)
                inner = np.einsum("tib,tib->i", candidate_rows, residual_left)
                inner += np.einsum("tib,tib->i", cols, residual_right)
                delta = _update_squared_norm(observe, candidate_rows, cols) - 2.0 * inner
                delta[used] = np.inf
                mode = int(np.argmin(delta))
            direction = observe[:, mode]
            update_rows = rows[:, mode] + diagonal_rows[:, mode]
            residual -= direction[None, :, None] * update_rows[:, None, :]
            residual -= cols[:, mode, :, None] * direction[None, None, :]
            rows += blocks[:, :, mode, None] * direction
            cols += blocks[:, mode, :, None] * direction
            order[position] = mode
            used[mode] = True
        return order


def _update_squared_norm(
    observation: NDArray[np.float64],
    rows: NDArray[np.float64],
    cols: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Squared norm of each candidate's sum of two rank-one updates."""

    mode_gain = np.einsum("bi,bi->i", observation, observation)
    row_norm = np.einsum("tib,tib->i", rows, rows)
    col_norm = np.einsum("tib,tib->i", cols, cols)
    row_dot = np.einsum("tib,bi->ti", rows, observation)
    col_dot = np.einsum("tib,bi->ti", cols, observation)
    return mode_gain * (row_norm + col_norm) + 2.0 * np.einsum("ti,ti->i", row_dot, col_dot)
