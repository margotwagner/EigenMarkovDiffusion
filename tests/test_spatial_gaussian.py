from dataclasses import replace

import numpy as np
import pytest

from eigendiffusion import DiffusionConfig
from eigendiffusion.innovation_completion import PreparedInnovationCompletion
from eigendiffusion.references import random_walk_transition_matrix
from eigendiffusion.spatial_gaussian import (
    MatchedCompressedSpatialGaussianDiffusion,
    SpatialGaussianDiffusion,
)


def _config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=300,
        n_nodes=9,
        n_steps=8,
        impulse_index=5,
        dt=0.2,
        length=1.0,
        diffusion_coefficient=0.01,
    )


def test_spatial_gaussian_is_seeded_conservative_and_really_spatial() -> None:
    config = _config()
    model = SpatialGaussianDiffusion(config)
    first = model.run(np.random.default_rng(17))
    second = model.run(np.random.default_rng(17))

    assert np.array_equal(first.spatial_counts, second.spatial_counts)
    assert first.evolving_state_dimension == config.n_nodes
    assert first.latent_count == (config.n_steps - 1) * (3 * config.n_nodes - 2)
    assert first.nbytes == config.n_steps * config.n_nodes * np.dtype(float).itemsize
    assert np.count_nonzero(first.spatial_counts[0]) == 1
    assert first.spatial_counts[0, config.impulse_index] == config.n_particles
    assert np.all(np.isfinite(first.spatial_counts))
    assert np.allclose(
        first.spatial_counts.sum(axis=1),
        config.n_particles,
        rtol=0.0,
        atol=1.0e-11,
    )


def test_spatial_gaussian_uses_exact_ensemble_mean_innovation_covariance() -> None:
    config = _config()
    model = SpatialGaussianDiffusion(config)
    means = model.expected_counts
    transition = random_walk_transition_matrix(config)

    for time_index in range(config.n_steps - 1):
        observed = model.innovation_covariance(time_index)
        expected = np.diag(means[time_index + 1]) - (
            transition @ np.diag(means[time_index]) @ transition.T
        )
        assert np.allclose(observed, expected, rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(observed.sum(axis=0), 0.0, atol=1.0e-12)
        assert np.allclose(observed.sum(axis=1), 0.0, atol=1.0e-12)


def test_matched_compressed_spatial_factors_and_path_match_modal_baseline() -> None:
    config = _config()
    prepared = PreparedInnovationCompletion.from_config(
        config,
        retained_modes=4,
        conditional_rank=3,
    )
    spatial = MatchedCompressedSpatialGaussianDiffusion(config, prepared)
    transformed = spatial.spatial_innovation_factors
    vectors = prepared.basis.eigenvectors

    assert spatial.evolving_state_dimension == config.n_nodes
    assert spatial.maximum_latent_width == 7
    assert spatial.latent_count == prepared.sampler.latent_count
    for time_index, modal_factor in enumerate(prepared.sampler.joint_factors):
        expected_factor = vectors @ modal_factor
        assert np.allclose(transformed[time_index], expected_factor, atol=1.0e-13)
        assert np.allclose(
            transformed[time_index] @ transformed[time_index].T,
            vectors @ modal_factor @ modal_factor.T @ vectors.T,
            rtol=1.0e-12,
            atol=1.0e-12,
        )

    modal_rng = np.random.default_rng(41)
    spatial_rng = np.random.default_rng(41)
    modal_result = prepared.run(modal_rng)
    spatial_result = spatial.run(spatial_rng)
    assert np.allclose(
        spatial_result.spatial_counts,
        modal_result.spatial_counts,
        rtol=1.0e-11,
        atol=1.0e-10,
    )
    np.testing.assert_equal(
        spatial_rng.bit_generator.state,
        modal_rng.bit_generator.state,
    )
    assert np.allclose(
        spatial_result.spatial_counts.sum(axis=1),
        config.n_particles,
        rtol=0.0,
        atol=1.0e-9,
    )


@pytest.mark.parametrize(
    "mismatched_config",
    (
        replace(_config(), n_particles=_config().n_particles + 1),
        replace(_config(), impulse_index=_config().impulse_index - 1),
    ),
)
def test_matched_compressed_spatial_rejects_mismatched_initial_condition(
    mismatched_config: DiffusionConfig,
) -> None:
    prepared = PreparedInnovationCompletion.from_config(
        _config(),
        retained_modes=4,
        conditional_rank=3,
    )

    with pytest.raises(ValueError, match="initial mass or impulse"):
        MatchedCompressedSpatialGaussianDiffusion(mismatched_config, prepared)


def test_matched_compressed_spatial_rejects_mismatched_transition() -> None:
    config = _config()
    prepared = PreparedInnovationCompletion.from_config(
        config,
        retained_modes=4,
        conditional_rank=3,
    )
    mismatched = replace(config, length=1.2 * config.length)

    with pytest.raises(ValueError, match="transition factors"):
        MatchedCompressedSpatialGaussianDiffusion(mismatched, prepared)


def test_matched_compressed_spatial_rejects_same_step_kernel_on_wrong_time_grid() -> None:
    config = _config()
    prepared = PreparedInnovationCompletion.from_config(
        config,
        retained_modes=4,
        conditional_rank=3,
    )
    # D * dt / dx**2, and therefore the discrete one-step transition, stays
    # fixed. The eigenvalue check still rejects the different physical clock.
    mismatched = replace(
        config,
        dt=0.5 * config.dt,
        diffusion_coefficient=2.0 * config.diffusion_coefficient,
    )

    with pytest.raises(ValueError, match="basis eigenvalues"):
        MatchedCompressedSpatialGaussianDiffusion(mismatched, prepared)
