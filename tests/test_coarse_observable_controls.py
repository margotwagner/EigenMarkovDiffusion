from __future__ import annotations

import numpy as np

from eigendiffusion.baselines import vectorized_multinomial_random_walk_diffusion
from eigendiffusion.coarse_observable_controls import (
    ReducedModalBinnedGaussian,
    sum_contiguous_bins,
    vectorized_multinomial_binned_diffusion,
)
from eigendiffusion.config import DiffusionConfig


def _config() -> DiffusionConfig:
    return DiffusionConfig(
        n_particles=211,
        n_nodes=17,
        n_steps=12,
        impulse_index=10,
        dt=0.25,
        length=2.0,
        diffusion_coefficient=0.01,
    )


def test_streaming_exact_bins_match_binned_full_walk_seedwise() -> None:
    config = _config()
    full = vectorized_multinomial_random_walk_diffusion(
        config, np.random.default_rng(41)
    )
    binned = vectorized_multinomial_binned_diffusion(
        config, bin_width=4, rng=np.random.default_rng(41)
    )

    np.testing.assert_array_equal(binned, sum_contiguous_bins(full, 4))
    assert binned.shape == (config.n_steps, 5)
    assert np.issubdtype(binned.dtype, np.integer)
    assert np.all(binned >= 0)
    assert np.all(binned.sum(axis=1) == config.n_particles)


def test_modal_bins_are_formed_without_fine_reconstruction() -> None:
    config = _config()
    control = ReducedModalBinnedGaussian(
        config, retained_modes=8, bin_width=4
    )
    raw = control.run_raw(np.random.default_rng(17))
    reference = control.model.run(
        np.random.default_rng(17), reconstruct_spatial=True
    )

    assert reference.spatial_counts is not None
    np.testing.assert_allclose(
        raw.counts,
        sum_contiguous_bins(reference.spatial_counts, 4),
        rtol=1.0e-12,
        atol=1.0e-11,
    )
    assert raw.counts.shape == (config.n_steps, 5)
    assert raw.evolving_state_dimension == 8
    assert raw.returned_output_bytes == raw.counts.nbytes
    assert control.random_inputs_per_transition == 8


def test_bin_space_physical_readout_is_nonnegative_and_conservative() -> None:
    config = _config()
    control = ReducedModalBinnedGaussian(
        config, retained_modes=5, bin_width=4
    )
    physical = control.run_physical(np.random.default_rng(9))

    assert np.all(np.isfinite(physical.counts))
    assert np.min(physical.counts) >= 0.0
    np.testing.assert_allclose(
        physical.counts.sum(axis=1), config.n_particles, atol=1.0e-10
    )
    assert physical.readout == "compiled_output_only_simplex_ledger_in_bin_space"
