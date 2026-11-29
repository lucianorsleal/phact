"""Daily quality control.

Removes days with more than 10% of the daytime hours missing, inverter failures or snow (power ~0 with the sun
high) and flattened profiles (curtailment or clipping).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _longest_run(mask: np.ndarray) -> int:
    best = current = 0
    for m in mask:
        current = current + 1 if m else 0
        best = max(best, current)
    return best


def _plateaus(y: np.ndarray, delta_max: float, y_min: float, n_min: int) -> list:
    """Runs of >= n_min consecutive hours with y >= y_min and |dy| <= delta_max. Returns their means."""
    means = []
    i = 0
    n = len(y)
    while i < n:
        if not (np.isfinite(y[i]) and y[i] >= y_min):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(y[j + 1]) and y[j + 1] >= y_min and abs(y[j + 1] - y[j]) <= delta_max:
            j += 1
        if j - i + 1 >= n_min:
            means.append(float(np.mean(y[i:j + 1])))
        i = j + 1
    return means


def daily_qc(h: pd.DataFrame, site: dict, cfg_qc: dict) -> pd.DataFrame:
    """h: hourly UTC index with columns y, zenith, ghi_cs. Returns a table per day (local standard time)."""
    lst = h.index.tz_convert(site["tz_lst"])
    data = h.assign(date_lst=lst.date, daytime=h["zenith"] < cfg_qc["max_zenith_deg"])
    zo = cfg_qc["zero_output"]
    pl = cfg_qc["plateau"]
    rows = []
    day_plateaus = []
    for date, g in data.groupby("date_lst", sort=True):
        d = g[g["daytime"]]
        n_d = int(len(d))
        y = d["y"].to_numpy(dtype=float)
        valid = np.isfinite(y)
        # hours curtailed by the grid operator (ONS) leave the series, but do not count as missing data
        constr = d["constrained"].to_numpy(dtype=bool) if "constrained" in d.columns else np.zeros(n_d, dtype=bool)
        n_base = n_d - int(constr.sum())
        missing_frac = 1.0 - valid.sum() / n_base if n_base > 0 else (0.0 if n_d else 1.0)
        zero = valid & (y <= zo["y_max"]) & (d["ghi_cs"].to_numpy() >= zo["ghi_cs_min"])
        zero_run = _longest_run(zero)
        day_plateaus.append(_plateaus(y, pl["delta_max"], pl["y_min"], pl["consecutive_hours"]))
        rows.append({
            "date_lst": pd.Timestamp(date),
            "daytime_hours": n_d,
            "valid_hours": int(valid.sum()),
            "missing_frac": round(float(missing_frac), 4),
            "norm_energy": round(float(np.nansum(y)), 4),
            "y_max": round(float(np.nanmax(y)), 4) if valid.any() else np.nan,
            "constrained_hours": int(constr.sum()),
            "flag_missing": bool(missing_frac > cfg_qc["max_missing_daytime_frac"]),
            "flag_zero_output": bool(zero_run >= zo["consecutive_hours"]),
            "flag_ons_constraint": bool(constr.any()),
        })
    t = pd.DataFrame(rows)
    # Ceiling of the period: 90th percentile of the daily maximum in a 31-day window. A plateau at the ceiling is
    # clipping (limit of the inverter or of the capacity available in those weeks); a plateau well below the
    # ceiling is an occasional limitation (curtailment).
    ceiling = t["y_max"].rolling(31, center=True, min_periods=10).quantile(0.9).to_numpy()
    ceiling_frac = float(pl.get("clipping_ceiling_frac", 0.9))
    clip, curt, level = [], [], []
    for plateaus, cc in zip(day_plateaus, ceiling):
        is_clip = [m >= pl["clipping_threshold"] or (np.isfinite(cc) and m >= ceiling_frac * cc) for m in plateaus]
        clip.append(any(is_clip))
        curt.append(any(not c for c in is_clip))
        level.append(round(float(max(plateaus)), 4) if plateaus else np.nan)
    t["ceiling_31d"] = np.round(ceiling, 4)
    t["plateau_level"] = level
    t["flag_curtailment"] = curt
    t["flag_clipping"] = clip
    remove = t["flag_missing"] | t["flag_zero_output"]
    if cfg_qc.get("remove_ons_constraint_days", False):
        remove |= t["flag_ons_constraint"]
    if pl.get("remove_curtailment", True):
        remove |= t["flag_curtailment"]
    if pl.get("remove_clipping", True):
        remove |= t["flag_clipping"]
    t["keep"] = ~remove
    return t


def qc_summary(t: pd.DataFrame) -> dict:
    n = len(t)
    if n == 0:
        return {}
    return {
        "days": n,
        "days_removed": int((~t["keep"]).sum()),
        "pct_removed": round(100.0 * (~t["keep"]).mean(), 2),
        "pct_missing": round(100.0 * t["flag_missing"].mean(), 2),
        "pct_zero_output": round(100.0 * t["flag_zero_output"].mean(), 2),
        "pct_curtailment": round(100.0 * t["flag_curtailment"].mean(), 2),
        "pct_clipping": round(100.0 * t["flag_clipping"].mean(), 2),
        "pct_days_ons_constraint": round(100.0 * t["flag_ons_constraint"].mean(), 2),
    }
