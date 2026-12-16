from __future__ import annotations

import numpy as np
import pytest

from eigendiffusion.config import DiffusionConfig
from eigendiffusion.direct_modal import DirectModalGaussianDiffusion
from eigendiffusion.reduced_modal_experiments import (
    DirectModalGaussianHandoff,
    analytic_projection_errors,
    contiguous_bin_sum_operator,
)


def _config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=211,
        n_nodes=7,
        n_steps=9,
        impulse_index=2,
        dt=0.25,
    )


def test_handoff_stores_full_states_only_before_switch() -> None:
    config = _config()
    model = DirectModalGaussianHandoff(
        config,
        retained_modes=3,
        handoff_time=0.75,
    )
    result = model.run(np.random.default_rng(3), reconstruct_spatial=False)

    assert model.handoff_step == 3
    assert model.pre_handoff_factor_shape == (3, 7, 7)
    assert model.post_handoff_factor_shape == (5, 3, 3)
    assert result.pre_handoff_full_modal_amplitudes.shape == (3, 7)
    assert result.retained_modal_amplitudes.shape == (9, 3)
    assert result.post_handoff_modal_amplitudes.shape == (6, 3)
    assert result.spatial_counts is None
    assert result.state_update_count == 3 * 7 + 5 * 3
    assert result.modal_update_fraction_of_full == pytest.approx(36 / 56)


def test_zero_handoff_is_identical_to_start_reduced_direct_model() -> None:
    config = _config()
    handoff = DirectModalGaussianHandoff(
        config,
        retained_modes=4,
        handoff_time=0.0,
    )
    direct = DirectModalGaussianDiffusion(config, n_modes=4)

    observed = handoff.run(np.random.default_rng(17))
    expected = direct.run(np.random.default_rng(17))

    assert observed.pre_handoff_full_modal_amplitudes.shape == (0, config.n_nodes)
    assert np.array_equal(observed.retained_modal_amplitudes, expected.modal_amplitudes)
    assert np.array_equal(observed.spatial_counts, expected.spatial_counts)


def test_full_mode_handoff_is_identical_to_full_direct_model() -> None:
    config = _config()
    handoff = DirectModalGaussianHandoff(
        config,
        retained_modes=config.n_nodes,
        handoff_time=1.0,
    )
    direct = DirectModalGaussianDiffusion(config, n_modes=config.n_nodes)

    observed = handoff.run(np.random.default_rng(29))
    expected = direct.run(np.random.default_rng(29))

    assert np.array_equal(observed.retained_modal_amplitudes, expected.modal_amplitudes)
    assert np.array_equal(observed.spatial_counts, expected.spatial_counts)


def test_bin_operator_and_coarse_only_path_match_spatial_sums() -> None:
    config = _config()
    model = DirectModalGaussianHandoff(
        config,
        retained_modes=4,
        handoff_time=0.5,
    )
    spatial = model.run(np.random.default_rng(7), bin_widths=(2, 4))
    coarse = model.run_coarse(np.random.default_rng(7), bin_widths=(2, 4))

    assert coarse.spatial_counts is None
    assert spatial.spatial_counts is not None
    for width in (2, 4):
        operator = contiguous_bin_sum_operator(config.n_nodes, width)
        expected = spatial.spatial_counts @ operator.T
        np.testing.assert_allclose(spatial.binned(width), expected, atol=1.0e-12)
        np.testing.assert_allclose(coarse.binned(width), expected, atol=1.0e-12)
        np.testing.assert_allclose(
            coarse.binned(width).sum(axis=1),
            config.n_particles,
            atol=1.0e-11,
        )

    operator = contiguous_bin_sum_operator(7, 4)
    assert operator.shape == (2, 7)
    np.testing.assert_array_equal(operator.sum(axis=0), np.ones(7))
    np.testing.assert_array_equal(operator.sum(axis=1), np.asarray([4.0, 3.0]))


def test_raw_spatial_handoff_conserves_mass() -> None:
    config = _config()
    result = DirectModalGaussianHandoff(
        config,
        retained_modes=3,
        handoff_time=0.75,
    ).run(np.random.default_rng(11))

    assert result.spatial_counts is not None
    np.testing.assert_allclose(
        result.spatial_counts.sum(axis=1),
        config.n_particles,
        atol=1.0e-11,
    )


def test_analytic_projection_errors_are_zero_at_full_rank_and_coarser_when_binned() -> None:
    config = _config()
    full = analytic_projection_errors(
        config,
        retained_modes=config.n_nodes,
        handoff_time=0.5,
        covariance_time_indices=[1, 4, 8],
    )
    fine = analytic_projection_errors(
        config,
        retained_modes=3,
        covariance_time_indices=[1, 4, 8],
    )
    coarse = analytic_projection_errors(
        config,
        retained_modes=3,
        bin_width=4,
        covariance_time_indices=[1, 4, 8],
    )

    assert full.mean_relative_l2_error < 1.0e-12
    assert full.variance_relative_l2_error < 1.0e-12
    assert full.covariance_relative_frobenius_error < 1.0e-12
    assert fine.mean_relative_l2_error > 0.0
    assert fine.variance_relative_l2_error > 0.0
    assert fine.covariance_relative_frobenius_error > 0.0
    assert coarse.observable_dimension == 2
    assert coarse.mean_relative_l2_error < fine.mean_relative_l2_error


@pytest.mark.parametrize("n_nodes,width", [(0, 2), (7, 0), (7, -1), (7, 1.5)])
def test_bin_operator_rejects_invalid_arguments(n_nodes: int, width: int) -> None:
    with pytest.raises(ValueError):
        contiguous_bin_sum_operator(n_nodes, width)
