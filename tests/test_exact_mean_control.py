import numpy as np
import pytest

from eigendiffusion.compiled_simplex import compiled_warm_simplex_available
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.exact_mean_control import ExactMeanModalBins, reachable_reporting_bins
from eigendiffusion.fixed_count_controls import FixedCountReference
from eigendiffusion.references import random_walk_transition_matrix
from eigendiffusion.selected_mode_controls import SelectedModeModalBins


@pytest.mark.parametrize("multiple_origins", [False, True])
def test_mean_replacement_changes_only_deterministic_readout(multiple_origins):
    config = DiffusionConfig(
        n_particles=211, n_nodes=17, n_steps=12, dt=0.05, length=2.0,
        diffusion_coefficient=0.01, impulse_index=4,
    )
    counts = np.zeros(config.n_nodes, dtype=np.int64)
    if multiple_origins:
        counts[[1, 14]] = (126, 85)
    else:
        counts[config.impulse_index] = config.n_particles
    modes = (0, 3, 8, 16)
    baseline = SelectedModeModalBins(config, counts, mode_indices=modes, bin_width=4)
    replaced = ExactMeanModalBins(config, counts, mode_indices=modes, bin_width=4)
    reference = FixedCountReference(config, counts, bin_width=4)

    np.testing.assert_allclose(replaced.mean, reference.mean, atol=5e-13, rtol=0.0)
    np.testing.assert_allclose(replaced.mean.sum(axis=1), config.n_particles, atol=5e-13, rtol=0.0)
    np.testing.assert_array_equal(replaced.covariance, baseline.covariance)
    np.testing.assert_array_equal(replaced.cross_covariance(3, 9), baseline.cross_covariance(3, 9))
    np.testing.assert_array_equal(replaced.model.one_step_factors, baseline.model.one_step_factors)
    np.testing.assert_array_equal(replaced.model.innovation_factors, baseline.model.innovation_factors)
    np.testing.assert_array_equal(
        replaced.model.innovation_covariances, baseline.model.innovation_covariances
    )
    assert replaced.mode_indices == baseline.mode_indices == modes
    assert replaced.evolving_state_dimension == baseline.evolving_state_dimension == len(modes)
    assert replaced.setup_array_nbytes - baseline.setup_array_nbytes == replaced.mean_schedule_nbytes
    assert replaced.mean_schedule_nbytes == 2 * replaced.returned_output_bytes

    raw = baseline.run_raw(np.random.default_rng(27)).counts
    paired = replaced.run_raw(np.random.default_rng(27)).counts
    np.testing.assert_array_equal(paired, replaced.shift_raw_counts(raw))
    np.testing.assert_allclose(paired - replaced.mean, raw - baseline.mean, atol=5e-13, rtol=0.0)
    np.testing.assert_allclose(paired[0], reference.mean[0], atol=5e-13, rtol=0.0)
    np.testing.assert_allclose(paired.sum(axis=1), config.n_particles, atol=5e-13, rtol=0.0)
    np.testing.assert_array_equal(replaced.shift_raw_counts(np.stack([raw, raw])), [paired, paired])

    if compiled_warm_simplex_available():
        physical = replaced.run_physical(np.random.default_rng(27)).counts
        assert np.min(physical) >= 0.0
        np.testing.assert_allclose(physical.sum(axis=1), config.n_particles, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("jump", [0.25, 0.5])
def test_reporting_support_matches_boolean_transition_graph_for_fixed_origins(jump):
    config = DiffusionConfig(n_particles=9, n_nodes=17, n_steps=20, dt=1.0, length=16.0,
                             diffusion_coefficient=jump)
    counts = np.zeros(config.n_nodes, dtype=np.int64)
    counts[[2, 10]] = (3, 6)
    actual = reachable_reporting_bins(config, counts, bin_width=1)
    transition = random_walk_transition_matrix(config) > 0.0
    expected = [counts > 0]
    for _ in range(1, config.n_steps):
        expected.append(np.any(transition & expected[-1][None, :], axis=1))
    np.testing.assert_array_equal(actual, np.stack(expected))
    # Check the shortened last bin and the OR of independently occupied starts.
    np.testing.assert_array_equal(
        reachable_reporting_bins(config, counts, bin_width=4),
        np.logical_or.reduceat(actual, np.arange(0, 17, 4), axis=1),
    )
    if jump == 0.5:
        assert actual[0, 10] and not actual[1, 10] and actual[2, 10]
