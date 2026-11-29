"""Clear-sky normalization: P = E · A · κ'.

The profile E is fitted to the PVGIS series (the simulated plant), not to measured data, so it exists before the
first measurement of the plant.

  E(day of year, hour): 95% quantile of the power at each hour of the day in a circular window of ±21 days of
                        the year, smoothed with 4 annual harmonics;
  κ = y / E in the daytime hours (zenith < 85°), limited to [0, 1.6];
  A = level of the plant, causal: min(90% quantile of κ in the high-sun hours (cos z > 0.3) of the last 30 days,
      the same quantile over the last 7 days / 0.95), clipped to `limits`; it is 1 without history. The
      experiment uses an upper limit of 2.0: E comes from a simulated 1 kWp DC system and the plant power is in p.u.
      of the AC rating, so the normal level is already above 1 (DC/AC ratio).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _harmonic_basis(d: np.ndarray, K: int = 4) -> np.ndarray:
    w = 2 * np.pi * d / 365.0
    return np.column_stack([np.ones_like(w)] + [f(k * w) for k in range(1, K + 1) for f in (np.sin, np.cos)])


def envelope(y: np.ndarray, doy: np.ndarray, hour: np.ndarray, daytime: np.ndarray, q: float = 0.95,
             window_days: int = 21, min_samples: int = 12, K: int = 4) -> np.ndarray:
    """[365, 24] table of the clear-sky profile (same unit as y)."""
    d0 = np.minimum(doy.astype(int), 365) - 1
    ok = np.isfinite(y) & daytime
    tab = np.zeros((365, 24))
    days = np.arange(365)
    for h in range(24):
        m = ok & (hour == h)
        if m.sum() < 50:
            continue
        d_h, y_h = d0[m], y[m]
        raw = np.full(365, np.nan)
        for d in range(365):
            dist = np.abs(d_h - d)
            dist = np.minimum(dist, 365 - dist)
            sel = dist <= window_days
            if sel.sum() >= min_samples:
                raw[d] = np.quantile(y_h[sel], q)
        val = np.isfinite(raw)
        if val.sum() < 30:
            continue
        coef, *_ = np.linalg.lstsq(_harmonic_basis(days[val].astype(float), K), raw[val], rcond=None)
        tab[:, h] = np.clip(_harmonic_basis(days.astype(float), K) @ coef, 0.0, None)
    return tab


def E_at(tab: np.ndarray, doy: np.ndarray, hour: np.ndarray, daytime: np.ndarray) -> np.ndarray:
    """Profile at the given hours (0 in the hours that are not daytime)."""
    d0 = np.minimum(doy.astype(int), 365) - 1
    E = tab[d0, hour.astype(int)].astype(float)
    E[~daytime] = 0.0
    return E


def kappa(y: np.ndarray, E: np.ndarray, daytime: np.ndarray, floor: float = 0.03, ceiling: float = 1.6) -> np.ndarray:
    """Clear-sky index of the power; NaN at night, where E ~ 0 or without a measurement."""
    k = np.full(len(y), np.nan)
    ok = daytime & (E > floor) & np.isfinite(y)
    k[ok] = np.clip(y[ok] / E[ok], 0.0, ceiling)
    return k


def plant_level(k: np.ndarray, cosz: np.ndarray, days: int = 30, q: float = 0.90, min_n: int = 24,
                limits=(0.4, 1.3), fast_days: int = 7, margin: float = 0.05) -> np.ndarray:
    """Level of the plant A(t), causal (uses only the hours up to t, inclusive)."""
    s = pd.Series(np.where(cosz > 0.3, k, np.nan))
    a = s.rolling(24 * days, min_periods=min_n).quantile(q).ffill().values
    a = np.where(np.isfinite(a), a, 1.0)
    if fast_days:
        r = s.rolling(24 * fast_days, min_periods=12).quantile(q).values
        a = np.minimum(a, np.where(np.isfinite(r), r / (1 - margin), np.inf))
    return np.clip(a, *limits)
