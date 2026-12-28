"""Conceptor-enhanced Transfer Reservoir Computing (CT-RC) core package.

Reference:
    R. Zhou, X. Zhang, Y. Lv, J. Zhang, Y. Song, and J. Xu,
    "Learning Human Gait Dynamics from sEMG: A Time-delayed Reservoir Computing Method,"
    Journal of Bionic Engineering (Revision 4).
"""

from .baselines import LSTMRegressor, TCNLSTMRegressor, TemporalConvNet
from .conceptor import (
    blend_projected_states,
    compute_conceptor,
    conceptor_spectral_stats,
    frobenius_cosine,
    projection_residuals,
    residual_softmax_gate,
)
from .metrics import (
    compute_continuity_metrics,
    compute_metrics,
    compute_nrmse_pct,
)
from .models import CTRCModel, TDRRegressor
from .tdr import TimeDelayedReservoir, generate_channel_masks
from .transfer import prior_ridge_update, rls_rank_one_update
from .utils import benchmark_latency_ms, pad_and_stack, set_global_seed

__all__ = [
    "TimeDelayedReservoir",
    "generate_channel_masks",
    "compute_conceptor",
    "conceptor_spectral_stats",
    "frobenius_cosine",
    "projection_residuals",
    "residual_softmax_gate",
    "blend_projected_states",
    "prior_ridge_update",
    "rls_rank_one_update",
    "TDRRegressor",
    "CTRCModel",
    "TemporalConvNet",
    "LSTMRegressor",
    "TCNLSTMRegressor",
    "compute_metrics",
    "compute_nrmse_pct",
    "compute_continuity_metrics",
    "set_global_seed",
    "pad_and_stack",
    "benchmark_latency_ms",
]
__version__ = "1.0.0"
