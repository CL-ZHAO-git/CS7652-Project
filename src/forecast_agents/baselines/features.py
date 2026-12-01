"""Causal price features for the baselines.

Every function takes a (sessions x stocks) array of total-return index levels and
row t of each output uses only rows 0..t. Callers pass arrays already truncated at
the fit cutoff or forecast origin, so later prices are never available at all.
"""

import numpy as np

# Rows needed for the longest feature (60-session return): 60 returns need 61 levels.
LOOKBACK = 61
FEATURES = ("ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "mkt_1", "mkt_5", "mkt_20")


def returns(closes, lag):
    out = np.full(closes.shape, np.nan)
    if len(closes) > lag:
        out[lag:] = closes[lag:] / closes[:-lag] - 1
    return out


def volatility(closes, window=20):
    """Sample standard deviation of the last `window` daily returns."""
    daily = returns(closes, 1)
    out = np.full(closes.shape, np.nan)
    if len(closes) > window:
        windows = np.lib.stride_tricks.sliding_window_view(daily[1:], window, axis=0)
        out[window:] = windows.std(axis=-1, ddof=1)
    return out


def feature_matrix(closes):
    """(T, S, F) features in FEATURES order; NaN during warm-up."""
    r1, r5, r20, r60 = (returns(closes, lag) for lag in (1, 5, 20, 60))
    market = [np.broadcast_to(r.mean(axis=1, keepdims=True), r.shape) for r in (r1, r5, r20)]
    return np.stack([r1, r5, r20, r60, volatility(closes), *market], axis=-1)


def lag_matrix(closes, lags):
    """(T, S, lags) daily returns at t, t-1, ..., t-lags+1."""
    daily = returns(closes, 1)
    out = np.full(daily.shape + (lags,), np.nan)
    for lag in range(lags):
        out[lag:, :, lag] = daily[:len(daily) - lag]
    return out


def labels(closes, horizon):
    """h-session forward return at each row; NaN where it has not matured in this array."""
    out = np.full(closes.shape, np.nan)
    if len(closes) > horizon:
        out[:-horizon] = closes[horizon:] / closes[:-horizon] - 1
    return out
