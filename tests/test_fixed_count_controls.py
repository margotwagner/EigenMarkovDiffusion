from __future__ import annotations

import numpy as np
import pytest

from eigendiffusion.coarse_observable_controls import (
    ReducedModalBinnedGaussian,
    vectorized_multinomial_binned_diffusion,
)
from eigendiffusion.coarse_spatial import compiled_coarse_spatial_available
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.fixed_count_controls import (
    ExactFixedCountWalk,
    FixedCountModalBins,
    FixedCountReference,
    compile_fixed_count_walk_kernel,
    fine_cohort_probability_history,
    validate_fixed_initial_counts,
)
from eigendiffusion.references import random_walk_transition_matrix


def _config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=211,
        n_nodes=17,
        n_steps=12,
        impulse_index=4,
        dt=0.05,
        length=2.0,
        diffusion_coefficient=0.01,
    )


def _two_origins(config: DiffusionConfig) -> np.ndarray:
    counts = np.zeros(config.n_nodes, dtype=np.int64)
    counts[[1, 14]] = (126, config.n_particles - 126)
    return counts


def test_fixed_counts_validation() -> None:
    config = _config()
    values = _two_origins(config)
    validated = validate_fixed_initial_counts(config, values)
    assert not validated.flags.writeable
    assert not np.shares_memory(values, validated)
    with pytest.raises(ValueError, match="integer vector"):
        validate_fixed_initial_counts(config, values.astype(float))
    with pytest.raises(ValueError, match="sum"):
        validate_fixed_initial_counts(config, values + 1)
    with pytest.raises(ValueError, match="valid integer node"):
        fine_cohort_probability_history(config, [-1])


def test_cohort_reference_matches_dense_lag_formula() -> None:
    config = _config()
    counts = _two_origins(config)
    reference = FixedCountReference(config, counts, bin_width=4)
    transition = random_walk_transition_matrix(config)
    operator = reference.bin_operator
    first, second = 3, 9
    future = np.linalg.matrix_power(transition, second - first)
    exact = np.zeros((operator.shape[0], operator.shape[0]))
    for node in np.flatnonzero(counts):
        initial = np.eye(config.n_nodes)[node]
        p = np.linalg.matrix_power(transition, first) @ initial
        q = future @ p
        position = np.flatnonzero(reference.origins == node)[0]
        np.testing.assert_allclose(reference.cohort_probabilities[first, position], p, atol=1e-15)
        exact += counts[node] * operator @ (p[:, None] * future.T - np.outer(p, q)) @ operator.T
    np.testing.assert_allclose(reference.cross_covariance(first, second), exact, atol=1e-12)
    np.testing.assert_allclose(reference.cross_covariance(second, first), exact.T, atol=1e-12)
    np.testing.assert_array_equal(
        reference.cross_covariance(first, first), reference.covariance[first]
    )
    np.testing.assert_array_equal(reference.cross_covariance(0, second), np.zeros_like(exact))


def test_fixed_initial_counts_differ_from_a_random_mixture() -> None:
    config = _config()
    counts = _two_origins(config)
    reference = FixedCountReference(config, counts, bin_width=4)
    initial_bins = reference.bin_operator @ counts
    np.testing.assert_array_equal(reference.mean[0], initial_bins)
    np.testing.assert_array_equal(reference.covariance[0], 0.0)
    np.testing.assert_array_equal(reference.empty_probability[0], initial_bins == 0)
    mixture_probability = reference.mean[1] / config.n_particles
    multinomial_variance = config.n_particles * mixture_probability * (1.0 - mixture_probability)
    assert np.max(multinomial_variance - reference.variance[1]) > 30.0


def test_full_modal_moments_match_fixed_count_reference() -> None:
    config = _config()
    counts = _two_origins(config)
    reference = FixedCountReference(config, counts, bin_width=4)
    model = FixedCountModalBins(config, counts, retained_modes=config.n_nodes, bin_width=4)
    np.testing.assert_allclose(model.mean, reference.mean, atol=1.0e-12)
    np.testing.assert_allclose(model.covariance, reference.covariance, atol=1.0e-12)
    np.testing.assert_allclose(
        model.cross_covariance(2, 8), reference.cross_covariance(2, 8), atol=1.0e-12
    )


def test_impulse_modal_and_vectorized_paths_preserve_existing_law_seedwise() -> None:
    config = _config()
    counts = np.zeros(config.n_nodes, dtype=np.int64)
    counts[config.impulse_index] = config.n_particles
    old_modal = ReducedModalBinnedGaussian(config, retained_modes=8, bin_width=4)
    model = FixedCountModalBins(config, counts, retained_modes=8, bin_width=4)
    old_raw = old_modal.run_raw(np.random.default_rng(7)).counts
    new_raw = model.run_raw(np.random.default_rng(7)).counts
    np.testing.assert_array_equal(new_raw, old_raw)
    old_walk = vectorized_multinomial_binned_diffusion(
        config, bin_width=4, rng=np.random.default_rng(7)
    )
    new_walk = ExactFixedCountWalk(config, counts, bin_width=4).run(np.random.default_rng(7))
    np.testing.assert_array_equal(new_walk, old_walk)


def test_compiled_walk_and_physical_modal_have_equal_shape_and_conserve_mass() -> None:
    if not compiled_coarse_spatial_available():
        pytest.skip("Numba is unavailable")
    compile_fixed_count_walk_kernel()
    config = _config()
    counts = _two_origins(config)
    walker = ExactFixedCountWalk(config, counts, bin_width=4)
    exact = walker.run_compiled(np.random.default_rng(42))
    np.testing.assert_array_equal(exact, walker.run_compiled(np.random.default_rng(42)))
    assert exact.shape == (config.n_steps, 5)
    assert exact.dtype == np.int64
    assert np.min(exact) >= 0
    assert exact.nbytes == walker.returned_output_bytes
    np.testing.assert_array_equal(exact.sum(axis=1), config.n_particles)
    model = FixedCountModalBins(config, counts, retained_modes=8, bin_width=4)
    physical = model.run_physical(np.random.default_rng(42)).counts
    assert physical.shape == exact.shape
    assert np.min(physical) >= 0.0
    np.testing.assert_allclose(physical.sum(axis=1), config.n_particles, atol=1.0e-12)
