"""Day-ahead samples: 24 input steps, output = the 24 hours of day D.

Issued at `issue_hour` LST of D-1 (12: last observation = the 11:00 interval of D-1; 24: the whole day D-1).
Step s (0..23) gathers:
  past (24 h up to the last observation): κ' = κ / A(issue time) (0 at night or without a measurement),
                                          measurement valid?, cos z;
  future (hour s of D): E, cos z, sine and cosine of the hour, [κ of the GFS].
Without clear-sky normalization: past = y / scale, valid?; future = sine and cosine of the hour, [κ of the GFS].

The network predicts κ' (with normalization) or y / scale (without); the forecast in p.u. is S · output, with
S = E(D, h) · A(issue time) or S = constant scale. The loss is the MSE in p.u. over the hours with a measured
target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Samples:
    X: np.ndarray            # [n, 24, F]
    Y: np.ndarray            # [n, 24] target in p.u. (0 where missing)
    S: np.ndarray            # [n, 24] output scale
    M: np.ndarray            # [n, 24] 1 where a measured target exists
    days: pd.DatetimeIndex   # day D of each sample
    A_issue: np.ndarray      # [n] plant level at the issue time

    def __len__(self):
        return len(self.days)

    def sub(self, m) -> "Samples":
        m = np.asarray(m)
        return Samples(self.X[m], self.Y[m], self.S[m], self.M[m], self.days[m], self.A_issue[m])


def _take(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.full(idx.shape, np.nan)
    ok = (idx >= 0) & (idx < len(a))
    out[ok] = a[idx[ok]]
    return out


def build(H: pd.DataFrame, days, issue_hour: int = 12, clear_sky_norm: bool = True, A: np.ndarray | None = None,
          scale: float = 1.0, nwp_col: str | None = None) -> Samples:
    """H: continuous hourly LST series with y, cosz and, with normalization, E and kappa (κ = y / E); optional
    `nwp_col`."""
    days = pd.DatetimeIndex(days)
    t0 = H.index[0]
    i0 = np.asarray((days - t0) / pd.Timedelta(hours=1)).astype(int)
    i_obs = i0 - (25 - issue_hour)                         # 12 -> 11:00 of D-1; 24 -> 23:00 of D-1
    P = i_obs[:, None] - np.arange(23, -1, -1)[None, :]    # 24 h of past up to the last observation
    F = i0[:, None] + np.arange(24)[None, :]               # the 24 h of D
    y = H["y"].values.astype(float)
    cosz = H["cosz"].values.astype(float)
    obs_valid = np.isfinite(_take(y, P)).astype(float)
    h = np.arange(24)
    hs = np.broadcast_to(np.sin(2 * np.pi * h / 24), F.shape)
    hc = np.broadcast_to(np.cos(2 * np.pi * h / 24), F.shape)
    Y = _take(y, F)
    if clear_sky_norm:
        A = np.ones(len(H)) if A is None else A
        A_issue = np.nan_to_num(_take(A, i_obs), nan=1.0)
        k_obs = _take(H["kappa"].values, P) / A_issue[:, None]
        E_f = _take(H["E"].values, F)
        feats = [k_obs, obs_valid, _take(cosz, P), E_f, _take(cosz, F), hs, hc]
        S = E_f * A_issue[:, None]
    else:
        A_issue = np.ones(len(days))
        feats = [_take(y, P) / scale, obs_valid, hs, hc]
        S = np.full(F.shape, float(scale))
    if nwp_col is not None:
        feats.append(_take(H[nwp_col].values, F))
    X = np.nan_to_num(np.stack(feats, axis=-1)).astype(np.float32)
    M = np.isfinite(Y)
    return Samples(X=X, Y=np.nan_to_num(Y).astype(np.float32), S=np.nan_to_num(S).astype(np.float32),
                   M=M.astype(np.float32), days=days, A_issue=A_issue)
