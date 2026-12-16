import numpy as np
import pytest

from eigendiffusion.baselines import vectorized_multinomial_random_walk_diffusion
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.cropped_walk import (
    CroppedWalkPlan,
    absorbing_single_particle_survival,
    absorbing_window_exit_probability,
    analytic_cropped_reflecting_moments,
    centered_cropped_window,
    cropped_diffusion_config,
    cropped_vectorized_multinomial_random_walk_diffusion,
)
from eigendiffusion.references import random_walk_transition_matrix


def _canonical_config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=5_275,
        n_nodes=201,
        n_steps=233,
        impulse_index=118,
        dt=100.0 / 232.0,
        length=4.0,
        diffusion_coefficient=2.20e-4,
    )


@pytest.mark.parametrize(
    ("width", "start", "stop", "local_impulse"),
    (
        (101, 68, 169, 50),
        (109, 64, 173, 54),
        (121, 58, 179, 60),
        (201, 0, 201, 118),
    ),
)
def test_canonical_centered_window_mapping(
    width: int, start: int, stop: int, local_impulse: int
) -> None:
    window = centered_cropped_window(_canonical_config(), width)

    assert (window.start, window.stop) == (start, stop)
    assert window.impulse_local_index == local_impulse
    assert window.evolving_state_dimension == width
    np.testing.assert_array_equal(window.full_indices, np.arange(start, stop))


@pytest.mark.parametrize("width", (101, 109, 121, 201))
def test_cropped_config_preserves_grid_spacing_timestep_and_jump_probability(
    width: int,
) -> None:
    full = _canonical_config()
    local = cropped_diffusion_config(full, width)

    assert local.n_nodes == width
    assert local.n_steps == full.n_steps
    assert local.n_particles == full.n_particles
    assert local.dt == full.dt
    assert local.diffusion_coefficient == full.diffusion_coefficient
    assert local.dx == pytest.approx(full.dx, rel=0.0, abs=1.0e-15)
    assert local.jump_probability == pytest.approx(
        full.jump_probability, rel=0.0, abs=1.0e-14
    )


def test_cropped_walk_is_padded_physical_integer_and_mass_conserving() -> None:
    config = DiffusionConfig(
        n_particles=73,
        n_nodes=11,
        n_steps=20,
        impulse_index=6,
        dt=0.5,
        length=2.0,
        diffusion_coefficient=0.02,
    )
    window = centered_cropped_window(config, 5)
    counts = cropped_vectorized_multinomial_random_walk_diffusion(
        config, window, rng=np.random.default_rng(12)
    )

    assert counts.shape == (config.n_steps, config.n_nodes)
    assert np.issubdtype(counts.dtype, np.integer)
    assert np.all(counts >= 0)
    assert np.all(counts.sum(axis=1) == config.n_particles)
    assert np.all(counts[:, : window.start] == 0)
    assert np.all(counts[:, window.stop :] == 0)


def test_full_window_matches_existing_vectorized_walk_for_same_seed() -> None:
    config = DiffusionConfig(
        n_particles=83,
        n_nodes=9,
        n_steps=13,
        impulse_index=6,
        dt=0.4,
        length=2.0,
        diffusion_coefficient=0.02,
    )
    expected = vectorized_multinomial_random_walk_diffusion(
        config, rng=np.random.default_rng(41)
    )
    observed = cropped_vectorized_multinomial_random_walk_diffusion(
        config, config.n_nodes, rng=np.random.default_rng(41)
    )

    np.testing.assert_array_equal(observed, expected)


def test_absorbing_survival_matches_explicit_restricted_transition() -> None:
    config = DiffusionConfig(
        n_particles=3,
        n_nodes=5,
        n_steps=3,
        impulse_index=2,
        dt=1.0,
        length=4.0,
        diffusion_coefficient=0.2,
    )
    window = centered_cropped_window(config, 3)
    transition = random_walk_transition_matrix(config)
    restricted = transition[window.full_slice, window.full_slice]
    initial = np.asarray([0.0, 1.0, 0.0])
    expected = np.asarray(
        [1.0, np.sum(initial @ restricted), np.sum(initial @ restricted @ restricted)]
    )

    survival = absorbing_single_particle_survival(config, window)
    np.testing.assert_allclose(survival, expected, atol=1.0e-15)
    assert survival[-1] == pytest.approx(0.92)

    summary = absorbing_window_exit_probability(config, window)
    assert summary.single_particle_exit_probability == pytest.approx(0.08)
    assert summary.any_particle_exit_probability == pytest.approx(1.0 - 0.92**3)
    assert summary.expected_exiting_particles == pytest.approx(0.24)


def test_analytic_padded_moments_and_storage_accounting() -> None:
    config = DiffusionConfig(
        n_particles=101,
        n_nodes=9,
        n_steps=8,
        impulse_index=5,
        dt=0.5,
        length=2.0,
        diffusion_coefficient=0.02,
    )
    plan = CroppedWalkPlan.centered(config, 5)
    moments = analytic_cropped_reflecting_moments(
        config, plan.window, covariance_time_indices=[2, 7]
    )

    assert plan.evolving_state_dimension == 5
    assert plan.nbytes == config.n_steps * 5 * np.dtype(np.int64).itemsize
    assert plan.padded_trajectory_nbytes == (
        config.n_steps * config.n_nodes * np.dtype(np.int64).itemsize
    )
    np.testing.assert_allclose(moments.probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(moments.mean.sum(axis=1), config.n_particles)
    assert moments.covariance is not None
    assert moments.covariance.shape == (2, config.n_nodes, config.n_nodes)
    np.testing.assert_allclose(moments.covariance.sum(axis=2), 0.0, atol=1.0e-12)
    assert np.all(moments.probabilities[:, : plan.window.start] == 0.0)
    assert np.all(moments.probabilities[:, plan.window.stop :] == 0.0)
