"""High-level TDR and CT-RC model interfaces."""
from __future__ import annotations

import time
from typing import Dict, List, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge

from .conceptor import (
    blend_projected_states,
    compute_conceptor,
    projection_residuals,
    residual_softmax_gate,
)
from .tdr import TimeDelayedReservoir
from .transfer import prior_ridge_update


class TDRRegressor:
    """Single-mode Time-Delayed Reservoir (TDR) baseline with optional prior-ridge transfer."""

    def __init__(
        self,
        n_channels: int,
        n_nodes_per_channel: int = 90,
        *,
        eta: float = 0.9,
        gamma: float = 0.45,
        alpha: float = 0.9,
        theta: float = 0.8,
        lambda_reg: float = 1e-2,
        mu: float | None = None,
        seed: int | None = 42,
        use_global_rng: bool = False,
        masks: np.ndarray | None = None,
    ) -> None:
        self.reservoir = TimeDelayedReservoir(
            n_channels=n_channels,
            n_nodes_per_channel=n_nodes_per_channel,
            eta=eta,
            gamma=gamma,
            alpha=alpha,
            theta=theta,
            seed=seed,
            use_global_rng=use_global_rng,
            masks=masks,
        )
        self.lambda_reg = float(lambda_reg)
        self.mu = float(mu) if mu is not None else None
        self.readout = Ridge(alpha=self.lambda_reg)
        self.adapted_coef_: np.ndarray | None = None
        self.adapted_intercept_: np.ndarray | None = None
        self.train_time: float = 0.0
        self.adapt_time: float = 0.0
        self.infer_time: float = 0.0

    def fit(self, x_train: Sequence[np.ndarray] | np.ndarray, y_train: Sequence[np.ndarray] | np.ndarray) -> "TDRRegressor":
        t0 = time.perf_counter()
        if isinstance(x_train, (list, tuple)):
            states = self.reservoir.transform_batch(x_train)
            targets = np.concatenate(y_train, axis=0)
        else:
            states = self.reservoir.transform_trial(x_train)
            targets = np.asarray(y_train)
        self.readout.fit(states, targets)
        self.adapted_coef_ = np.asarray(self.readout.coef_, dtype=np.float64).copy()
        self.adapted_intercept_ = np.asarray(self.readout.intercept_, dtype=np.float64).copy()
        self.train_time = time.perf_counter() - t0
        return self

    def adapt(self, x_cal: Sequence[np.ndarray] | np.ndarray, y_cal: Sequence[np.ndarray] | np.ndarray, *, mu: float | None = None) -> "TDRRegressor":
        eff_mu = self.mu if mu is None else float(mu)
        if eff_mu is None:
            raise ValueError("Transfer regularization mu must be provided.")
        t0 = time.perf_counter()
        if isinstance(x_cal, (list, tuple)):
            states = self.reservoir.transform_batch(x_cal)
            targets = np.concatenate(y_cal, axis=0)
        else:
            states = self.reservoir.transform_trial(x_cal)
            targets = np.asarray(y_cal)
        self.adapted_coef_, self.adapted_intercept_ = prior_ridge_update(
            states,
            targets,
            self.readout.coef_,
            self.readout.intercept_,
            eff_mu,
        )
        self.adapt_time = time.perf_counter() - t0
        return self

    def predict(self, x_test: Sequence[np.ndarray] | np.ndarray, *, adapted: bool = True) -> np.ndarray:
        t0 = time.perf_counter()
        states = (
            self.reservoir.transform_batch(x_test)
            if isinstance(x_test, (list, tuple))
            else self.reservoir.transform_trial(x_test)
        )
        if adapted and self.adapted_coef_ is not None:
            pred = states @ self.adapted_coef_.T + self.adapted_intercept_
        else:
            pred = self.readout.predict(states)
        self.infer_time = time.perf_counter() - t0
        return np.asarray(pred, dtype=np.float64)

    @property
    def num_trainable_parameters(self) -> int:
        return self.reservoir.state_dim + 1


class CTRCModel:
    """Conceptor-enhanced Transfer Reservoir Computing (CT-RC) framework.

    Combines:
      1. Multichannel Mackey-Glass Time-Delayed Reservoir (Sec. 2.2)
      2. Mode-specific Conceptor projection matrices + unified shared readout (Sec. 2.3)
      3. Residual-gated soft Conceptor blending for continuous transitions (Sec. 2.3, 3.4)
      4. Source-prior closed-form ridge adaptation for rapid cross-subject transfer (Sec. 2.4)
    """

    def __init__(
        self,
        n_channels: int,
        n_nodes_per_channel: int = 90,
        *,
        eta: float = 0.9,
        gamma: float = 0.45,
        alpha: float = 0.9,
        theta: float = 0.8,
        aperture: float = 68.2190320772197,
        mu: float = 0.12915496650148828,
        lambda_src: float = 1e-3,
        seed: int | None = 42,
        use_global_rng: bool = False,
        masks: np.ndarray | None = None,
    ) -> None:
        self.reservoir = TimeDelayedReservoir(
            n_channels=n_channels,
            n_nodes_per_channel=n_nodes_per_channel,
            eta=eta,
            gamma=gamma,
            alpha=alpha,
            theta=theta,
            seed=seed,
            use_global_rng=use_global_rng,
            masks=masks,
        )
        self.aperture = float(aperture)
        self.mu = float(mu)
        self.lambda_src = float(lambda_src)
        self.ridge = Ridge(alpha=self.lambda_src)
        self.conceptors: Dict[str, np.ndarray] = {}
        self.mode_names: List[str] = []
        self.adapted_coef_: np.ndarray | None = None
        self.adapted_intercept_: np.ndarray | None = None
        self.train_time: float = 0.0
        self.adapt_time: float = 0.0
        self.infer_time: float = 0.0

    def fit_multi_mode(
        self,
        x_by_mode: Mapping[str, Sequence[np.ndarray]],
        y_by_mode: Mapping[str, Sequence[np.ndarray]],
        *,
        skip_initial: int = 0,
    ) -> "CTRCModel":
        """Train mode-specific Conceptors and a single shared source readout (Eqs. 12-19)."""
        t0 = time.perf_counter()
        self.conceptors = {}
        self.mode_names = list(x_by_mode.keys())
        filtered_states: List[np.ndarray] = []
        targets: List[np.ndarray] = []

        for mode in self.mode_names:
            states = self.reservoir.transform_batch(x_by_mode[mode], skip_initial=skip_initial)
            conceptor = compute_conceptor(states, self.aperture)
            self.conceptors[mode] = conceptor
            filtered_states.append(states @ conceptor.T)
            mode_y = [
                np.asarray(y, dtype=np.float64)[skip_initial:].reshape(-1, 1)
                for y in y_by_mode[mode]
            ]
            targets.append(np.vstack(mode_y))

        self.ridge.fit(np.vstack(filtered_states), np.vstack(targets))
        self.adapted_coef_ = np.asarray(self.ridge.coef_, dtype=np.float64).copy()
        self.adapted_intercept_ = np.asarray(self.ridge.intercept_, dtype=np.float64).copy()
        self.train_time = time.perf_counter() - t0
        return self

    def adapt_mode(
        self,
        x_cal: Sequence[np.ndarray],
        y_cal: Sequence[np.ndarray],
        mode: str,
        *,
        skip_initial: int = 0,
        mu: float | None = None,
    ) -> "CTRCModel":
        """Closed-form source-prior transfer on one mode's calibration set (Eq. 29)."""
        t0 = time.perf_counter()
        eff_mu = self.mu if mu is None else float(mu)
        conceptor = self.conceptors[mode]
        states = self.reservoir.transform_batch(x_cal, skip_initial=skip_initial)
        filtered = states @ conceptor.T
        targets = np.vstack([np.asarray(y, dtype=np.float64)[skip_initial:].reshape(-1, 1) for y in y_cal])
        self.adapted_coef_, self.adapted_intercept_ = prior_ridge_update(
            filtered,
            targets,
            self.ridge.coef_,
            self.ridge.intercept_,
            eff_mu,
        )
        self.adapt_time = time.perf_counter() - t0
        return self

    def predict_mode(
        self,
        x_test: Sequence[np.ndarray] | np.ndarray,
        mode: str,
        *,
        use_adapted: bool = True,
    ) -> np.ndarray:
        """Predict knee angle for one gait mode (Eq. 31)."""
        t0 = time.perf_counter()
        conceptor = self.conceptors[mode]
        states = (
            self.reservoir.transform_batch(x_test)
            if isinstance(x_test, (list, tuple))
            else self.reservoir.transform_trial(x_test)
        )
        filtered = states @ conceptor.T
        if use_adapted and self.adapted_coef_ is not None:
            pred = filtered @ self.adapted_coef_.T + self.adapted_intercept_
        else:
            pred = self.ridge.predict(filtered)
        self.infer_time = time.perf_counter() - t0
        return np.asarray(pred, dtype=np.float64)

    def predict_transition(
        self,
        emg_trial: np.ndarray,
        mode_from: str,
        mode_to: str,
        *,
        temperature: float = 1e-3,
        ema_rho: float = 0.02,
        monotonic: bool = True,
        use_adapted: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict across a continuous mode transition via residual-gated blending (Eqs. 20-23)."""
        t0 = time.perf_counter()
        states = self.reservoir.transform_trial(emg_trial)
        pair = {mode_from: self.conceptors[mode_from], mode_to: self.conceptors[mode_to]}
        res = projection_residuals(states, pair)
        weights = residual_softmax_gate(
            res[mode_from],
            res[mode_to],
            temperature=temperature,
            ema_rho=ema_rho,
            monotonic=monotonic,
        )
        blended = blend_projected_states(states, pair[mode_from], pair[mode_to], weights)
        if use_adapted and self.adapted_coef_ is not None:
            pred = blended @ self.adapted_coef_.T + self.adapted_intercept_
        else:
            pred = self.ridge.predict(blended)
        self.infer_time = time.perf_counter() - t0
        return np.asarray(pred, dtype=np.float64), weights

    @property
    def num_trainable_parameters(self) -> int:
        """Number of trainable readout parameters (C * N + 1 = 1,081 in the paper)."""
        return self.reservoir.state_dim + 1
