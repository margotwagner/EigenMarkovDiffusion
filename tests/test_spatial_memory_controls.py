import numpy as np
import pytest

from eigendiffusion.coarse_spatial import compiled_coarse_spatial_available
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.references import random_walk_transition_matrix
from eigendiffusion.spatial_memory_controls import SpatialCountControl, nested_spatial_partition


@pytest.mark.parametrize(
    "cells, expected_per_bin",
    [(13, [1] * 13), (26, [2] * 13), (52, [4] * 13), (75, [6] * 12 + [3]),
     (100, [8] * 12 + [4]), (201, [16] * 12 + [9])],
)
def test_nested_partition_preserves_reporting_bins(cells, expected_per_bin):
    partition = nested_spatial_partition(201, cells)
    np.testing.assert_array_equal(partition.cells_per_reporting_bin, expected_per_bin)
    np.testing.assert_array_equal(
        partition.cell_to_reporting_bin[partition.node_to_cell], np.arange(201) // 16
    )
    assert len(partition.cell_sizes) == cells
    assert np.all(partition.cell_sizes > 0)


def _fixed_counts_config():
    config = DiffusionConfig(n_nodes=21, n_steps=25, n_particles=180, diffusion_coefficient=0.01)
    counts = np.zeros(config.n_nodes, dtype=int)
    counts[[0, 6, 18]] = [65, 85, 30]
    return config, counts


def _exact_lag(config, counts, lag, origins, width):
    transition = random_walk_transition_matrix(config)
    report = np.eye((config.n_nodes + width - 1) // width)[np.arange(config.n_nodes) // width].T
    propagator = np.linalg.matrix_power(transition, lag)
    result = np.zeros((len(report), len(report)))
    for origin in origins:
        for node in np.flatnonzero(counts):
            before = np.linalg.matrix_power(transition, origin)[:, node]
            after = propagator @ before
            joint = before[:, None] * propagator.T
            result += counts[node] * report @ (joint - np.outer(before, after)) @ report.T
    return result / len(origins)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_calibrated_history_reproduces_fixed_origin_covariances_through_order(order):
    config, counts = _fixed_counts_config()
    model = SpatialCountControl(config, counts, n_cells=7, reporting_width=6, history_order=order)
    origins = np.array([0, 1, 2, 6, 15])
    for lag in range(order + 1):
        np.testing.assert_allclose(
            model.analytic_lag_covariance(lag, origins),
            _exact_lag(config, counts, lag, origins, 6),
            atol=6.0e-13,
        )
    np.testing.assert_allclose(
        model.analytic_covariances[origins].mean(axis=0),
        _exact_lag(config, counts, 0, origins, 6),
        atol=6.0e-13,
    )
    assert model.n_cohorts == 3
    assert model.evolving_state_dimension == model.states_per_cohort * 3
    assert np.linalg.norm(
        model.analytic_lag_covariance(7, origins) - _exact_lag(config, counts, 7, origins, 6)
    ) > 1.0e-3


def test_singleton_uniform_is_exact_and_merges_cohorts():
    config, counts = _fixed_counts_config()
    model = SpatialCountControl(
        config, counts, n_cells=config.n_nodes, reporting_width=6, calibration="uniform"
    )
    origins = np.array([0, 1, 5, 10])
    np.testing.assert_allclose(
        model.analytic_lag_covariance(7, origins),
        _exact_lag(config, counts, 7, origins, 6),
        atol=1.0e-12,
    )
    assert model.n_cohorts == 3
    assert model.evolving_state_dimension == config.n_nodes


def test_integer_paths_include_fixed_initial_condition_and_preserve_mass():
    config, counts = _fixed_counts_config()
    model = SpatialCountControl(config, counts, n_cells=7, reporting_width=6, history_order=3)
    first = model.run(np.random.default_rng(73))
    np.testing.assert_array_equal(first[0], np.add.reduceat(counts, np.arange(0, counts.size, 6)))
    results = [first]
    if compiled_coarse_spatial_available():
        compiled = model.run_compiled(np.random.default_rng(73))
        np.testing.assert_array_equal(compiled, model.run_compiled(np.random.default_rng(73)))
        results.append(compiled)
    for values in results:
        assert values.dtype == np.int64
        assert np.min(values) >= 0
        np.testing.assert_array_equal(values.sum(axis=1), counts.sum())


def test_compiled_paths_match_calibrated_mean_within_sampling_error():
    if not compiled_coarse_spatial_available():
        pytest.skip("the optional Numba dependency is unavailable")
    config, counts = _fixed_counts_config()
    model = SpatialCountControl(config, counts, n_cells=7, reporting_width=6, history_order=3)
    rng = np.random.default_rng(202)
    ensemble = np.stack([model.run_compiled(rng) for _ in range(1400)])
    error = np.abs(ensemble.mean(axis=0) - model.analytic_mean)
    stderr = np.sqrt(np.diagonal(model.analytic_covariances, axis1=1, axis2=2) / len(ensemble))
    assert np.max(error / np.maximum(stderr, 0.02)) < 4.5

