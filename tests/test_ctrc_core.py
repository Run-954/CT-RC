"""Unit tests for the unified src/ctrc core library."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ctrc import (
    CTRCModel,
    LSTMRegressor,
    TCNLSTMRegressor,
    TDRRegressor,
    TimeDelayedReservoir,
    blend_projected_states,
    compute_conceptor,
    compute_continuity_metrics,
    compute_metrics,
    conceptor_spectral_stats,
    frobenius_cosine,
    prior_ridge_update,
    projection_residuals,
    residual_softmax_gate,
    rls_rank_one_update,
)
from ctrc.tdr import _calc_channel_states_py


def test_tdr_numba_matches_pure_python_and_shape() -> None:
    rng = np.random.RandomState(0)
    emg = rng.rand(120, 4).astype(np.float64)
    res = TimeDelayedReservoir(n_channels=4, n_nodes_per_channel=15, seed=42)
    states = res.transform_trial(emg)
    assert states.shape == (120, 60)
    assert np.isfinite(states).all()

    # Verify channel 0 matches pure-Python reference bit-for-bit
    projected_ch0 = emg[:, [0]] @ res.masks[0]
    ref_ch0 = _calc_channel_states_py(projected_ch0, res.eta, res.gamma, res.alpha, res.theta, res.warmup)
    np.testing.assert_allclose(states[:, :15], ref_ch0, rtol=1e-12, atol=1e-12)


def test_conceptor_properties_and_spectral_stats() -> None:
    rng = np.random.RandomState(1)
    # Rank-3 signal embedded in 20D
    latent = rng.randn(300, 3)
    basis = rng.randn(3, 20)
    states = latent @ basis + 0.01 * rng.randn(300, 20)

    c = compute_conceptor(states, aperture=50.0)
    assert c.shape == (20, 20)
    np.testing.assert_allclose(c, c.T, atol=1e-10)
    evals = np.linalg.eigvalsh(c)
    assert evals.min() >= -1e-10 and evals.max() <= 1.0 + 1e-10

    stats = conceptor_spectral_stats(c)
    assert 2.5 < stats["d_eff_trace"] < 10.0
    assert np.isclose(frobenius_cosine(c, c), 1.0, atol=1e-9)


def test_prior_ridge_closed_form_optimality_and_unregularized_bias() -> None:
    rng = np.random.RandomState(2)
    X = rng.randn(80, 10)
    w_src = rng.randn(1, 10)
    b_src = np.array([0.5])
    y = X @ w_src.T + 3.2 + 0.05 * rng.randn(80, 1)

    coef, intercept = prior_ridge_update(X, y, w_src, b_src, mu=1e4)
    # Huge mu keeps weights near w_src, while unregularized bias shifts freely to ~3.2
    np.testing.assert_allclose(coef, w_src, atol=0.05)
    assert abs(float(intercept[0]) - 3.2) < 0.1


def test_rls_rank_one_update_reduces_error() -> None:
    rng = np.random.RandomState(3)
    d = 8
    w_true = rng.randn(d + 1)
    w_aug = np.zeros(d + 1)
    p_inv = 100.0 * np.eye(d + 1)

    for _ in range(120):
        x = rng.randn(d)
        y = float(np.dot(x, w_true[:-1]) + w_true[-1])
        w_aug, p_inv = rls_rank_one_update(w_aug, p_inv, x, y, forgetting=0.99)

    np.testing.assert_allclose(w_aug, w_true, atol=1e-2)


def test_residual_gate_and_ctrc_end_to_end() -> None:
    rng = np.random.RandomState(4)
    t = np.linspace(0, 4 * np.pi, 160)
    x_m1 = [np.column_stack([np.sin(t + 0.2 * k), np.cos(t + 0.1 * k)]) for k in range(3)]
    y_m1 = [np.sin(t).reshape(-1, 1) for _ in range(3)]
    x_m2 = [np.column_stack([np.sin(2 * t + 0.2 * k), np.cos(2 * t + 0.1 * k)]) for k in range(3)]
    y_m2 = [np.cos(2 * t).reshape(-1, 1) for _ in range(3)]

    model = CTRCModel(n_channels=2, n_nodes_per_channel=12, aperture=30.0, mu=0.1, seed=7)
    assert model.num_trainable_parameters == 25
    model.fit_multi_mode({"m1": x_m1, "m2": x_m2}, {"m1": y_m1, "m2": y_m2})
    model.adapt_mode(x_m1[:1], y_m1[:1], mode="m1")
    pred = model.predict_mode(x_m1[1], mode="m1")
    assert pred.shape == (160, 1)
    met = compute_metrics(y_m1[1], pred, skip_initial=20)
    assert met["R2"] > 0.7

    # Continuous transition soft blending
    cont = np.vstack([x_m1[0][:80], x_m2[0][:80]])
    y_trans, weights = model.predict_transition(cont, "m1", "m2")
    assert y_trans.shape == (160, 1)
    assert weights.shape == (160,)
    assert np.all(np.diff(weights) >= -1e-12)  # monotonic=True

    cont_met = compute_continuity_metrics(
        np.vstack([y_m1[0][:80], y_m2[0][:80]]), y_trans, [160], [80], y_range_deg=60.0
    )
    assert cont_met["boundary_jump_deg"] >= 0.0
    assert cont_met["rms_jerk_pm20_deg_s3"] >= 0.0


def test_deep_baseline_parameter_counts_match_paper_tables() -> None:
    # Gait120 (12 channels) — Table 2: LSTM = 204,929; TCN-LSTM = 1,005,377
    lstm_12 = LSTMRegressor({"input_size": 12, "hidden_size": 128, "num_layers": 2, "output_size": 1}, device="cpu")
    tcn_12 = TCNLSTMRegressor(
        {
            "input_size": 12,
            "tcn_channels": [64, 64, 64, 64],
            "tcn_kernel_size": 5,
            "tcn_dropout": 0.2,
            "lstm_hidden_size": 256,
            "lstm_num_layers": 2,
            "lstm_dropout": 0.2,
            "output_size": 1,
        },
        device="cpu",
    )
    assert lstm_12.num_parameters() == 204929
    assert tcn_12.num_parameters() == 1005377

    # Amputee (4 channels) — Table 3: LSTM = 200,833; TCN-LSTM = 1,002,305
    lstm_4 = LSTMRegressor({"input_size": 4, "hidden_size": 128, "num_layers": 2, "output_size": 1}, device="cpu")
    tcn_4 = TCNLSTMRegressor(
        {
            "input_size": 4,
            "tcn_channels": [64, 64, 64, 64],
            "tcn_kernel_size": 5,
            "tcn_dropout": 0.2,
            "lstm_hidden_size": 256,
            "lstm_num_layers": 2,
            "lstm_dropout": 0.2,
            "output_size": 1,
        },
        device="cpu",
    )
    assert lstm_4.num_parameters() == 200833
    assert tcn_4.num_parameters() == 1002305

    # Smoke forward pass
    dummy = torch.zeros((2, 30, 12))
    assert lstm_12.model(dummy).shape == (2, 30, 1)
    assert tcn_12.model(dummy).shape == (2, 30, 1)
