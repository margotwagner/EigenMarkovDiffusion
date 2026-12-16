import numpy as np
import pytest

from eigendiffusion.compiled_simplex import (
    compiled_warm_simplex_available,
    compiled_warm_simplex_bank_readout,
)
from eigendiffusion.reachability_readout import (
    ReachabilitySimplexBank,
    compile_reachability_simplex_kernel,
    reachability_simplex_bank_readout,
)
from eigendiffusion.simplex import project_to_mass_simplex


@pytest.fixture(scope="module")
def compiled_face_kernel():
    if not compiled_warm_simplex_available():
        pytest.skip("Numba is unavailable")
    compile_reachability_simplex_kernel()


def test_unavailable_bin_keeps_residual_and_can_repay_when_open():
    raw = np.array([[7.0, 3.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    allowed = np.array([[True, False, False], [True, True, False], [True, True, True]])
    result = reachability_simplex_bank_readout(raw, 10, allowed, compiled=False)

    assert result.residuals[0, 1] == 3.0
    np.testing.assert_array_equal(result.counts, [[10.0, 0.0, 0.0], [7.0, 3.0, 0.0], [10.0, 0.0, 0.0]])
    np.testing.assert_array_equal(result.residuals, np.cumsum(raw - result.counts, axis=0))


def test_compiled_face_projection_matches_row_reference(compiled_face_kernel):
    rng = np.random.default_rng(19)
    raw = rng.normal(10.0, 20.0, (24, 8))
    raw += (150.0 - raw.sum(axis=1, keepdims=True)) / raw.shape[1]
    eligible = np.arange(24)[:, None] >= np.arange(8)[None, :] * 2
    bank = ReachabilitySimplexBank(eligible, 150)
    result = bank.readout(raw)
    counts, diagnostics = bank.counts_with_diagnostics(raw)
    expected = np.zeros_like(raw)
    residual = np.zeros(raw.shape[1])
    for t, support in enumerate(eligible):
        adjusted = raw[t] + residual
        expected[t, support] = project_to_mass_simplex(adjusted[support], 150)
        residual = adjusted - expected[t]

    assert not diagnostics.used_fallback
    np.testing.assert_array_equal(counts, result.counts)
    np.testing.assert_allclose(result.counts, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(result.residuals, np.cumsum(raw - counts, axis=0), atol=1e-11, rtol=0)
    np.testing.assert_allclose(result.adjusted_inputs[1:], raw[1:] + result.residuals[:-1], atol=1e-11, rtol=0)
    np.testing.assert_allclose(counts.sum(axis=1), 150.0, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(counts[~eligible], 0.0)
    assert np.all(counts >= 0.0)


def test_all_eligible_uses_identical_compiled_readout(compiled_face_kernel):
    raw = np.array([[32.0, -3.0, -9.0], [-15.0, -5.0, 40.0], [5.0, 5.0, 10.0]])
    mask = np.ones_like(raw, dtype=bool)
    baseline = compiled_warm_simplex_bank_readout(raw, 20)
    result = reachability_simplex_bank_readout(raw, 20, mask)

    np.testing.assert_array_equal(result.counts, baseline.counts)
    np.testing.assert_array_equal(result.residuals, baseline.residuals)
    np.testing.assert_array_equal(result.adjusted_inputs, baseline.adjusted_inputs)


def test_face_projection_replays_numpy_on_numerical_guard(compiled_face_kernel):
    raw = np.array([[7.0, 3.0, 0.0], [40_000.0, -40_000.0, 10.0], [30.0, -10.0, -10.0]])
    mask = np.array([[True, False, False], [True, True, False], [True, True, True]])
    result, diagnostics = ReachabilitySimplexBank(mask, 10).counts_with_diagnostics(raw)

    assert diagnostics.fallback_row == 1
    assert diagnostics.fallback_rows == len(raw)
    np.testing.assert_array_equal(result, ReachabilitySimplexBank(mask, 10, compiled=False).counts(raw))


def test_face_and_path_shape_are_checked():
    with pytest.raises(ValueError, match="at least one bin must be reachable"):
        ReachabilitySimplexBank(np.array([[True, False], [False, False]]), 10)
    with pytest.raises(ValueError, match="same shape"):
        ReachabilitySimplexBank(np.array([[True, False]]), 10, compiled=False).counts(np.zeros((3, 2)))
