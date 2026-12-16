import numpy as np
import pytest

from eigendiffusion.compiled_simplex import compiled_warm_simplex_available
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.fixed_count_controls import FixedCountModalBins, FixedCountReference
from eigendiffusion.references import random_walk_transition_matrix
from eigendiffusion.selected_mode_controls import SelectedModeModalBins


def _case(multiple_origins=True):
    config = DiffusionConfig(
        n_nodes=17,
        n_steps=12,
        n_particles=211,
        dt=0.05,
        length=2.0,
        diffusion_coefficient=0.01,
        impulse_index=4,
    )
    counts = np.zeros(config.n_nodes, dtype=np.int64)
    if multiple_origins:
        counts[[1, 14]] = (126, 85)
    else:
        counts[config.impulse_index] = config.n_particles
    return config, counts


@pytest.mark.parametrize("multiple_origins", [False, True])
def test_prefix_projection_preserves_seedwise_fixed_count_paths(multiple_origins):
    cfg, counts = _case(multiple_origins)
    fixed = FixedCountModalBins(cfg, counts, retained_modes=8, bin_width=4)
    selected = SelectedModeModalBins(cfg, counts, mode_indices=range(8), bin_width=4)
    np.testing.assert_array_equal(selected.mean, fixed.mean)
    np.testing.assert_array_equal(selected.covariance, fixed.covariance)
    np.testing.assert_array_equal(
        selected.run_raw(np.random.default_rng(81)).counts,
        fixed.run_raw(np.random.default_rng(81)).counts,
    )


def test_noncontiguous_mode_moments_match_projected_fine_cohort_law():
    cfg, counts = _case()
    selected = SelectedModeModalBins(cfg, counts, mode_indices=(16, 0, 3, 8), bin_width=4)
    reference = FixedCountReference(cfg, counts, bin_width=4)
    vectors = selected.model.basis.eigenvectors
    observing_projected_nodes = reference.bin_operator @ vectors @ vectors.T
    transition = random_walk_transition_matrix(cfg)

    first, second = 3, 9
    future = np.linalg.matrix_power(transition, second - first)
    fine_covariance = np.zeros_like(transition)
    for number, first_probability, second_probability in zip(
        reference.cohort_counts,
        reference.cohort_probabilities[first],
        reference.cohort_probabilities[second],
        strict=True,
    ):
        fine_covariance += number * (
            first_probability[:, None] * future.T
            - np.outer(first_probability, second_probability)
        )

    expected = observing_projected_nodes @ fine_covariance @ observing_projected_nodes.T
    np.testing.assert_allclose(selected.cross_covariance(first, second), expected, atol=1e-12)
    np.testing.assert_allclose(selected.cross_covariance(second, first), expected.T, atol=1e-12)
    assert selected.mode_indices == (0, 3, 8, 16)
    assert selected.evolving_state_dimension == selected.random_inputs_per_transition == 4

    factors = selected.model.innovation_factors
    covariance = selected.model.modal_covariances
    decay = selected.model.one_step_factors
    assert factors.shape == (cfg.n_steps - 1, 4, 4)
    np.testing.assert_allclose(
        factors @ factors.transpose(0, 2, 1),
        covariance[1:] - decay[:, None] * covariance[:-1] * decay[None, :],
        atol=1e-12,
    )
    np.testing.assert_array_equal(factors[:, 0], 0.0)


def test_noncontiguous_bin_readout_conserves_total_particle_count():
    cfg, counts = _case()
    selected = SelectedModeModalBins(cfg, counts, mode_indices=(0, 4, 9, 16), bin_width=4)
    raw = selected.run_raw(np.random.default_rng(55)).counts
    assert raw.shape == (cfg.n_steps, 5)
    assert raw.nbytes == selected.returned_output_bytes
    np.testing.assert_allclose(raw.sum(axis=1), cfg.n_particles, atol=1e-12)
    if compiled_warm_simplex_available():
        physical = selected.run_physical(np.random.default_rng(55)).counts
        assert np.min(physical) >= 0.0
        np.testing.assert_allclose(physical.sum(axis=1), cfg.n_particles, atol=1e-12)


@pytest.mark.parametrize("modes", [[], [2, 3], [0, 1, 1], [0, -1], [0, 17], [0, 2.0], [0, True]])
def test_mode_indices_require_distinct_valid_integers_and_include_mass(modes):
    cfg, counts = _case()
    with pytest.raises(ValueError, match="mode_indices"):
        SelectedModeModalBins(cfg, counts, mode_indices=modes, bin_width=4)
