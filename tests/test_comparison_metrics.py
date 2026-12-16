from __future__ import annotations

import numpy as np
import pytest

from eigendiffusion.comparison_metrics import (
    empty_tail_probability_diagnostics,
    joint_time_sliced_wasserstein,
    physical_support_diagnostics,
)


def test_physical_support_distinguishes_integer_and_continuous_counts() -> None:
    integer = np.asarray(
        [
            [[5, 0], [4, 1]],
            [[5, 0], [3, 2]],
        ],
        dtype=np.int64,
    )
    integer_result = physical_support_diagnostics(integer, 5)
    assert integer_result.minimum_output == 0.0
    assert integer_result.negative_entry_fraction == 0.0
    assert integer_result.maximum_mass_error == 0.0
    assert integer_result.integer_entry_fraction == 1.0
    assert integer_result.nonzero_integer_entry_fraction == 1.0
    assert integer_result.trajectories_all_integer_fraction == 1.0

    continuous = integer.astype(float)
    continuous[0, 1] = [3.75, 1.25]
    continuous_result = physical_support_diagnostics(continuous, 5)
    assert continuous_result.maximum_mass_error == 0.0
    assert continuous_result.integer_entry_fraction < 1.0
    assert continuous_result.nonzero_integer_entry_fraction < 1.0
    assert continuous_result.trajectories_all_integer_fraction == 0.5


def test_physical_support_reports_negative_and_mass_errors() -> None:
    values = np.asarray([[[5.1, -0.1], [4.0, 0.9]]])
    result = physical_support_diagnostics(values, 5)
    assert result.negative_entry_fraction == 0.25
    assert result.trajectories_with_any_negative_fraction == 1.0
    assert result.maximum_mass_error == pytest.approx(0.1)
    assert result.minimum_output == -0.1


def test_empty_tail_diagnostics_are_zero_for_identical_samples() -> None:
    values = np.asarray(
        [
            [[0, 10], [2, 8]],
            [[1, 9], [4, 6]],
            [[0, 10], [3, 7]],
            [[2, 8], [5, 5]],
        ]
    )
    mean = np.asarray([[0.75, 9.25], [3.5, 6.5]])
    variance = np.ones_like(mean)
    result = empty_tail_probability_diagnostics(
        values,
        values.copy(),
        mean,
        variance,
        time_indices=[0, 1],
    )
    assert result.empty_probability_mean_absolute_error == 0.0
    assert result.lower_tail_probability_mean_absolute_error == 0.0
    assert result.upper_tail_probability_mean_absolute_error == 0.0
    assert result.evaluated_marginals == 4


def test_empty_tail_diagnostics_use_fixed_analytic_thresholds() -> None:
    reference = np.asarray([[[0]], [[1]], [[2]], [[3]]])
    estimate = np.asarray([[[0]], [[0]], [[0]], [[2]]])
    result = empty_tail_probability_diagnostics(
        reference,
        estimate,
        np.asarray([[2.0]]),
        np.asarray([[0.25]]),
        time_indices=[0],
        sigma_multiple=2.0,
    )
    # Thresholds are <=1 and >=3. Reference probabilities are 1/2 each;
    # estimate probabilities are 3/4 and zero.
    assert result.lower_tail_probability_mean_absolute_error == 0.25
    assert result.upper_tail_probability_mean_absolute_error == 0.25
    assert result.empty_probability_mean_absolute_error == 0.5


def test_joint_time_sliced_wasserstein_identity_and_shift() -> None:
    rng = np.random.default_rng(42)
    values = rng.normal(size=(80, 4, 3))
    # Give every time block a fixed total, as in the count trajectories.
    values -= values.mean(axis=2, keepdims=True)
    same = joint_time_sliced_wasserstein(
        values,
        values.copy(),
        time_pairs=[(0, 2), (1, 3)],
        n_projections=12,
        seed=9,
    )
    assert same.joint_sliced_wasserstein == 0.0
    assert same.joint_sliced_normalized_wasserstein == 0.0

    shifted = values.copy()
    shifted[:, 2, 0] += 1.0
    shifted[:, 2, 1] -= 1.0
    changed = joint_time_sliced_wasserstein(
        values,
        shifted,
        time_pairs=[(0, 2), (1, 3)],
        n_projections=12,
        seed=9,
    )
    assert changed.joint_sliced_wasserstein > 0.0
    assert changed.joint_sliced_normalized_wasserstein > 0.0


@pytest.mark.parametrize(
    "call,match",
    [
        (
            lambda values: empty_tail_probability_diagnostics(
                values, values[:, :, :1], np.zeros((2, 2)), np.ones((2, 2)), time_indices=[0]
            ),
            "shapes must match",
        ),
        (
            lambda values: joint_time_sliced_wasserstein(
                values, values, time_pairs=[(0, 3)]
            ),
            "outside",
        ),
    ],
)
def test_comparison_metrics_validate_shapes(call, match: str) -> None:
    values = np.zeros((3, 2, 2))
    with pytest.raises(ValueError, match=match):
        call(values)
