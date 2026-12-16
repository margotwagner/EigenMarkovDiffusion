import numpy as np
import pytest

from eigendiffusion.output_mode_selection import ObservedCovarianceObjective


def test_covariance_prediction_restricts_both_modal_axes():
    rng = np.random.default_rng(913)
    a = rng.normal(size=(3, 6, 6))
    eigenvalue_decay = np.array([1.0, 0.9, 0.7, 0.5, 0.3, 0.1])
    blocks = (a @ a.swapaxes(1, 2)) * eigenvalue_decay**2
    observation = rng.normal(size=(4, 6))
    objective = ObservedCovarianceObjective(blocks, observation)
    modes = np.array([0, 4, 2])
    projection = np.diag(np.isin(np.arange(6), modes))
    exact = observation @ blocks @ observation.T
    predicted = observation @ projection @ blocks @ projection @ observation.T
    np.testing.assert_allclose(objective.exact_covariance, exact)
    np.testing.assert_allclose(objective.predicted_covariance(modes), predicted)
    np.testing.assert_allclose(objective.predicted_covariance(modes[::-1]), predicted)
    np.testing.assert_allclose(
        objective.relative_errors(modes),
        np.linalg.norm(predicted - exact, axis=(1, 2)) / np.linalg.norm(exact, axis=(1, 2)),
    )
    assert objective.score(np.arange(6)) == 0.0


def test_greedy_matches_brute_force_with_nonsymmetric_lag_blocks():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(5, 12, 12))
    decay = np.linspace(1.0, 0.1, 12)
    blocks = (a @ a.swapaxes(1, 2)) * decay ** np.arange(5)[:, None, None]
    observation = rng.normal(size=(3, 12))
    objective = ObservedCovarianceObjective(
        blocks, observation, weights=[1, 1, 3, 1, 0], scales=[3, 2, 8, 6, 7],
    )
    expected = [0, 5]
    for _ in range(6):
        remaining = sorted(set(range(12)) - set(expected))
        expected.append(min(remaining, key=lambda mode: objective.score([*expected, mode])))
    np.testing.assert_array_equal(objective.greedy_order(8, required_modes=(0, 5)), expected)


def test_one_pass_contribution_order_matches_direct_omission():
    rng = np.random.default_rng(2)
    blocks = rng.normal(size=(2, 7, 7))
    observation = rng.normal(size=(4, 7))
    objective = ObservedCovarianceObjective(blocks, observation)
    scores = [
        objective.score([i for i in range(7) if i != omitted])
        for omitted in range(7)
    ]
    expected = [0, *sorted(range(1, 7), key=lambda mode: -scores[mode])]
    np.testing.assert_array_equal(objective.contribution_order(), expected)


def test_output_energy_and_zero_covariance_behave_deterministically():
    observation = np.array([[1.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.5, 0.0]])
    blocks = np.array([np.zeros((4, 4)), np.diag([0.0, 1.0, 10.0, 20.0])])
    objective = ObservedCovarianceObjective(blocks, observation)
    np.testing.assert_array_equal(objective.observable_energy_order([1]), [0, 1, 2, 3])
    np.testing.assert_array_equal(objective.greedy_order(4), [0, 1, 2, 3])
    np.testing.assert_allclose(objective.predicted_covariance([]), np.zeros((2, 2, 2)))
    assert np.isfinite(objective.score([]))
    with pytest.raises(ValueError, match="duplicate"):
        objective.score([0, 0])
