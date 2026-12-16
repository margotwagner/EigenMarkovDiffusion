import numpy as np

from eigendiffusion.compiled_simplex import compiled_warm_simplex_available
from eigendiffusion.spatial_linear_memory import SpatialLinearMemory


def test_linear_memory_recovers_fixed_start_ar2_law_and_mass():
    # A scalar AR(2), observed as equal and opposite count fluctuations.
    steps = 12
    impulse_response = np.eye(steps)
    impulse_response[:, 0] = 0.0
    for step in range(1, steps):
        impulse_response[step] += 0.6 * impulse_response[step - 1]
        if step > 1:
            impulse_response[step] += 0.2 * impulse_response[step - 2]
    truth = impulse_response @ impulse_response.T
    direction = np.array([1.0, -1.0]) / np.sqrt(2)
    direction_covariance = np.outer(direction, direction)

    def cross(first, second):
        return truth[first, second] * direction_covariance

    mean = np.full((steps, 2), 10.0)
    covariance = np.stack([cross(t, t) for t in range(steps)])
    pairs = [(0, 3), (1, 5), (3, 4), (3, 11), (7, 7)]
    model = SpatialLinearMemory(mean, covariance, cross, order=2)
    same, lagged = model.analytic_covariances(pairs)
    np.testing.assert_allclose(same, covariance, atol=1e-12)
    for pair in pairs:
        np.testing.assert_allclose(lagged[pair], cross(*pair), atol=1e-12)
    assert model.evolving_state_dimension == 2
    if compiled_warm_simplex_available():
        physical = model.run(np.random.default_rng(42))
        assert np.min(physical) >= 0
        np.testing.assert_allclose(physical.sum(axis=1), 20.0, atol=1e-12)

    shorter = SpatialLinearMemory(mean, covariance, cross, order=1)
    shorter_same, shorter_lagged = shorter.analytic_covariances(pairs)
    np.testing.assert_allclose(shorter_same, same, atol=1e-12)
    assert np.linalg.norm(shorter_lagged[3, 11] - lagged[3, 11]) > 0.01
