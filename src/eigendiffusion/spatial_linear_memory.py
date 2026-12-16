"""Finite-order Gaussian prediction from exact spatial count covariances."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np

from .compiled_simplex import compiled_warm_simplex_bank_counts


def _draw_linear_memory(initial, coefficients, innovations, order):
    steps, dimensions = innovations.shape
    history = np.zeros(order * dimensions)
    values = np.empty((steps + 1, dimensions))
    values[0] = initial
    history[:dimensions] = initial
    for step in range(steps):
        for coordinate in range(dimensions):
            value = innovations[step, coordinate]
            for index in range(min((step + 1) * dimensions, history.size)):
                value += coefficients[step, coordinate, index] * history[index]
            values[step + 1, coordinate] = value
        for index in range(history.size - 1, dimensions - 1, -1):
            history[index] = history[index - dimensions]
        history[:dimensions] = values[step + 1]
    return values


@lru_cache(maxsize=1)
def _kernel():
    from numba import njit

    return njit(cache=True)(_draw_linear_memory)


def compile_spatial_linear_memory():
    """Warm the same array signature used in a prepared trajectory."""
    _kernel()(np.zeros(2), np.zeros((2, 2, 4)), np.zeros((2, 2)), 2)


def _helmert_contrasts(bins: int) -> np.ndarray:
    contrasts = np.zeros((bins, bins - 1))
    for index in range(1, bins):
        scale = np.sqrt(index * (index + 1))
        contrasts[:index, index - 1] = 1.0 / scale
        contrasts[index, index - 1] = -index / scale
    return contrasts


class SpatialLinearMemory:
    """Time-dependent Gaussian regression on the previous p spatial frames.

    Predict the next centered frame by least squares using the exact projected
    joint covariance. The conditional noise is independent between transitions.
    The Helmert contrasts remove only the deterministic total-mass coordinate.
    No trajectories or tunable error targets are used in the regression.
    """

    def __init__(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        cross_covariance: Callable[[int, int], np.ndarray],
        *,
        order: int,
        rcond: float = 1e-11,
    ):
        self.mean = np.array(mean, dtype=float)
        steps, bins = self.mean.shape
        if not isinstance(order, int) or not 1 <= order < steps:
            raise ValueError("order must be an integer between 1 and steps - 1")
        if bins < 2 or covariance.shape != (steps, bins, bins):
            raise ValueError("covariance must have shape (steps, bins, bins)")
        if not 0 < rcond < 1:
            raise ValueError("rcond must lie between zero and one")
        if np.max(np.abs(covariance[0])) > 1e-9:
            raise ValueError("this control starts from fixed initial counts")
        self.order = order
        self.total_mass = int(round(self.mean[0].sum()))
        self.contrasts = _helmert_contrasts(bins)
        dimensions = bins - 1
        state_size = order * dimensions
        self.coefficients = np.zeros((steps - 1, dimensions, state_size))
        self.factors = np.empty((steps - 1, dimensions, dimensions))

        u = self.contrasts
        same = u.T @ covariance @ u
        nearby = [same]
        for lag in range(1, order + 1):
            nearby.append(np.stack([
                u.T @ cross_covariance(first, first + lag) @ u
                for first in range(steps - lag)
            ]))

        def block(first, second):
            if first <= second:
                return nearby[second - first][first]
            return nearby[first - second][second].T

        for step in range(steps - 1):
            previous = range(step, max(-1, step - order), -1)
            inputs = np.block([[block(i, j) for j in previous] for i in previous])
            joint = np.hstack([block(step + 1, j) for j in previous])
            eigenvalues, vectors = np.linalg.eigh((inputs + inputs.T) * 0.5)
            keep = eigenvalues > rcond * max(float(eigenvalues[-1]), 1.0)
            axes = vectors[:, keep]
            prediction = ((joint @ axes) / eigenvalues[keep]) @ axes.T
            innovation = same[step + 1] - prediction @ joint.T
            noise, axes = np.linalg.eigh((innovation + innovation.T) * 0.5)
            if noise[0] < -1e-8 * max(float(noise[-1]), 1.0):
                raise ValueError("inconsistent projected temporal covariance")
            self.coefficients[step, :, :inputs.shape[0]] = prediction
            self.factors[step] = axes * np.sqrt(np.maximum(noise, 0.0))

    @property
    def evolving_state_dimension(self):
        return self.coefficients.shape[-1]

    @property
    def random_inputs_per_transition(self):
        return self.contrasts.shape[1]

    @property
    def setup_array_nbytes(self):
        return sum(x.nbytes for x in (self.mean, self.contrasts, self.coefficients, self.factors))

    @property
    def live_state_bytes_excluding_output(self):
        dimensions = self.random_inputs_per_transition
        return 8 * (self.evolving_state_dimension + (2 * self.mean.shape[0] - 1) * dimensions)

    def run_raw(self, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(self.factors.shape[:2])
        innovations = np.einsum("tij,tj->ti", self.factors, z, optimize=False)
        residual = _kernel()(np.zeros(z.shape[1]), self.coefficients, innovations, self.order)
        return self.mean + residual @ self.contrasts.T

    def run(self, rng: np.random.Generator) -> np.ndarray:
        return compiled_warm_simplex_bank_counts(self.run_raw(rng), self.total_mass)

    def _advance(self, step, columns):
        # Left multiplication by the companion matrix, using its shift structure.
        dimensions = self.random_inputs_per_transition
        return np.vstack((self.coefficients[step] @ columns, columns[:-dimensions]))

    def analytic_covariances(self, pairs):
        """Return raw one-time and requested two-time output covariances."""
        requests = set(pairs)
        by_origin = {}
        for first, second in sorted(requests):
            if not 0 <= first <= second < self.mean.shape[0]:
                raise ValueError("pair must be in chronological order within saved frames")
            by_origin.setdefault(first, []).append(second)
        dimensions = self.random_inputs_per_transition
        state = np.zeros((self.evolving_state_dimension,) * 2)
        same = []
        cross = {}
        for step in range(self.mean.shape[0]):
            same.append(self.contrasts @ state[:dimensions, :dimensions] @ self.contrasts.T)
            if step in by_origin:
                propagated = state[:, :dimensions]
                cursor = step
                for second in by_origin[step]:
                    while cursor < second:
                        propagated = self._advance(cursor, propagated)
                        cursor += 1
                    cross[step, second] = (
                        self.contrasts @ propagated[:dimensions].T @ self.contrasts.T
                    )
            if step < self.mean.shape[0] - 1:
                left = self._advance(step, state)
                state = self._advance(step, left.T).T
                state[:dimensions, :dimensions] += self.factors[step] @ self.factors[step].T
                state = (state + state.T) * 0.5
        return np.stack(same), cross
