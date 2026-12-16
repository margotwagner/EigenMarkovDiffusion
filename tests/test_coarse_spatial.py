from __future__ import annotations

import numpy as np
import pytest

from eigendiffusion.coarse_spatial import (
    CoarseSpatialMarkovDiffusion,
    aggregate_lifted_transition,
    aligned_spatial_partition,
    compiled_coarse_spatial_available,
    compile_coarse_spatial_kernel,
    conditional_probability_lifting,
    uniform_within_cell_lifting,
)
from eigendiffusion.config import DiffusionConfig
from eigendiffusion.references import random_walk_transition_matrix


def _config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=211,
        n_nodes=20,
        n_steps=12,
        impulse_index=10,
        dt=0.25,
        length=2.0,
        diffusion_coefficient=0.01,
    )


@pytest.mark.parametrize("n_cells,refinement", [(13, 1), (26, 2), (52, 4)])
def test_benchmark_partition_is_aligned_and_complete(
    n_cells: int, refinement: int
) -> None:
    partition = aligned_spatial_partition(201, n_cells, reporting_width=16)

    assert partition.n_reporting_bins == 13
    assert partition.refinements_per_reporting_bin == refinement
    assert np.all(partition.cell_sizes > 0)
    np.testing.assert_array_equal(partition.aggregation.sum(axis=0), 1.0)
    np.testing.assert_array_equal(partition.reporting_aggregation.sum(axis=0), 1.0)
    np.testing.assert_array_equal(
        partition.reporting_aggregation @ partition.aggregation,
        aligned_spatial_partition(201, 13, reporting_width=16).aggregation,
    )

    expected_final = {13: [9], 26: [5, 4], 52: [3, 2, 2, 2]}[n_cells]
    np.testing.assert_array_equal(partition.cell_sizes[-refinement:], expected_final)


def test_invalid_partition_cannot_cross_reporting_bins() -> None:
    with pytest.raises(ValueError, match="multiple"):
        aligned_spatial_partition(201, 25, reporting_width=16)
    with pytest.raises(ValueError, match="at least one"):
        aligned_spatial_partition(17, 25, reporting_width=4)


def test_uniform_transition_matches_dense_bpl_formula() -> None:
    config = _config()
    partition = aligned_spatial_partition(20, 10, reporting_width=4)
    lifting = uniform_within_cell_lifting(partition)
    transition = aggregate_lifted_transition(
        random_walk_transition_matrix(config), partition, lifting
    )
    model = CoarseSpatialMarkovDiffusion(
        config, n_cells=10, calibration="uniform", reporting_width=4
    )

    np.testing.assert_allclose(model.transitions[0], transition, atol=1.0e-15)
    np.testing.assert_allclose(transition.sum(axis=0), 1.0, atol=1.0e-15)
    assert np.min(transition) >= 0.0
    rows, columns = np.nonzero(transition)
    assert np.max(np.abs(rows - columns)) <= 1


def test_conditional_lifting_uses_uniform_convention_for_zero_cells() -> None:
    partition = aligned_spatial_partition(20, 10, reporting_width=4)
    probability = np.zeros(20)
    probability[10] = 1.0
    lifting = conditional_probability_lifting(probability, partition)
    uniform = uniform_within_cell_lifting(partition)
    occupied = partition.node_to_cell[10]

    np.testing.assert_allclose(lifting.sum(axis=0), 1.0)
    np.testing.assert_array_equal(lifting[:, occupied], probability)
    for cell in range(partition.n_cells):
        if cell != occupied:
            np.testing.assert_array_equal(lifting[:, cell], uniform[:, cell])


def test_calibrated_model_reproduces_exact_one_time_coarse_marginals() -> None:
    config = _config()
    model = CoarseSpatialMarkovDiffusion(
        config, n_cells=10, calibration="calibrated", reporting_width=4
    )
    exact_coarse = model.fine_probabilities @ model.partition.aggregation.T
    exact_output = model.fine_probabilities @ (
        model.partition.reporting_aggregation @ model.partition.aggregation
    ).T

    np.testing.assert_allclose(model.coarse_probabilities, exact_coarse, atol=2.0e-15)
    np.testing.assert_allclose(model.output_probabilities, exact_output, atol=2.0e-15)

    expected_mean = config.n_particles * exact_output
    expected_covariance = -config.n_particles * np.einsum(
        "ti,tj->tij", exact_output, exact_output
    )
    diagonal = np.arange(exact_output.shape[1])
    expected_covariance[:, diagonal, diagonal] += config.n_particles * exact_output
    np.testing.assert_allclose(model.analytic_output_mean(), expected_mean, atol=1.0e-12)
    np.testing.assert_allclose(
        model.analytic_output_covariance(), expected_covariance, atol=1.0e-12
    )


def test_calibrated_transition_matches_dense_bpl_formula() -> None:
    config = _config()
    model = CoarseSpatialMarkovDiffusion(
        config, n_cells=10, calibration="calibrated", reporting_width=4
    )
    fine_transition = random_walk_transition_matrix(config)
    for step in (0, 1, 7, 10):
        lifting = conditional_probability_lifting(
            model.fine_probabilities[step], model.partition
        )
        expected = aggregate_lifted_transition(
            fine_transition, model.partition, lifting
        )
        np.testing.assert_allclose(model.transitions[step], expected, atol=1.0e-15)


def test_calibrated_same_time_cross_covariance_matches_marginal_covariance() -> None:
    model = CoarseSpatialMarkovDiffusion(
        _config(), n_cells=10, calibration="calibrated", reporting_width=4
    )
    for step in (0, 1, 7, 11):
        np.testing.assert_allclose(
            model.analytic_output_cross_covariance(step, step),
            model.analytic_output_covariance()[step],
            atol=1.0e-12,
        )


@pytest.mark.parametrize("calibration", ["uniform", "calibrated"])
def test_coarse_spatial_draw_is_reproducible_integer_and_physical(
    calibration: str,
) -> None:
    config = _config()
    model = CoarseSpatialMarkovDiffusion(
        config, n_cells=10, calibration=calibration, reporting_width=4
    )
    first = model.run(np.random.default_rng(19))
    second = model.run(np.random.default_rng(19))

    np.testing.assert_array_equal(first.counts, second.counts)
    assert first.counts.shape == (config.n_steps, 5)
    assert np.issubdtype(first.counts.dtype, np.integer)
    assert np.all(first.counts >= 0)
    assert np.all(first.counts.sum(axis=1) == config.n_particles)
    assert first.evolving_state_dimension == 10
    assert first.returned_output_bytes == first.counts.nbytes
    assert model.random_inputs_per_transition == 20
    assert model.returned_output_bytes == first.counts.nbytes


def test_compiled_coarse_spatial_draw_is_reproducible_and_physical() -> None:
    if not compiled_coarse_spatial_available():
        pytest.skip("optional Numba compiler is unavailable")
    compile_coarse_spatial_kernel()
    config = _config()
    model = CoarseSpatialMarkovDiffusion(
        config, n_cells=10, calibration="calibrated", reporting_width=4
    )
    first = model.run_compiled(np.random.default_rng(51))
    second = model.run_compiled(np.random.default_rng(51))

    np.testing.assert_array_equal(first.counts, second.counts)
    assert np.all(first.counts >= 0)
    assert np.all(first.counts.sum(axis=1) == config.n_particles)
