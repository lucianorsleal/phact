"""Metrics in p.u. of the nominal power, over the daytime hours (zenith < 85° at the middle of the hour) of the
valid days. MBE = observed - forecast."""
from __future__ import annotations

import numpy as np


def metrics(pred: np.ndarray, obs: np.ndarray, daytime: np.ndarray, valid_day: np.ndarray) -> dict:
    """pred, obs, daytime: [days, 24]; valid_day: [days]."""
    m = daytime & valid_day[:, None] & np.isfinite(obs) & np.isfinite(pred)
    e = (obs - pred)[m]
    e24 = (obs - pred)[valid_day[:, None] & np.isfinite(obs) & np.isfinite(pred)]
    return {"RMSE_pu_daytime": float(np.sqrt(np.mean(e ** 2))), "MAE_pu_daytime": float(np.mean(np.abs(e))),
            "MBE_pu_daytime": float(np.mean(e)),
            "nRMSE_daytime_%": float(100 * np.sqrt(np.mean(e ** 2)) / np.mean(obs[m])),
            "RMSE_pu_24h": float(np.sqrt(np.mean(e24 ** 2))), "hours": int(m.sum())}
