"""allocation-frontier: optimización de portafolios research-grade.

Estimadores de covarianza (muestral, Ledoit-Wolf, RMT), retornos
(histórico, Black-Litterman), fronteras (clásica, Michaud) y backtest
walk-forward sin lookahead.
"""

from . import data, metrics, plotting
from .backtest import run_comparison, walk_forward
from .frontier import efficient_frontier, resampled_frontier, simulate_moments
from .metrics import spectral_bet_diagnostics, spectral_effective_bets
from .moments.covariance import (
    LedoitWolfShrinkage,
    RMTDenoisedCovariance,
    SampleCovariance,
    ensure_psd,
)
from .moments.returns import black_litterman, historical_mean, implied_equilibrium_returns
from .optimize import equal_weight, max_sharpe, min_variance, target_return

__all__ = [
    "LedoitWolfShrinkage",
    "RMTDenoisedCovariance",
    "SampleCovariance",
    "black_litterman",
    "data",
    "efficient_frontier",
    "ensure_psd",
    "equal_weight",
    "historical_mean",
    "implied_equilibrium_returns",
    "max_sharpe",
    "metrics",
    "min_variance",
    "plotting",
    "resampled_frontier",
    "run_comparison",
    "simulate_moments",
    "spectral_bet_diagnostics",
    "spectral_effective_bets",
    "target_return",
    "walk_forward",
]
