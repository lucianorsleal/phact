"""Selection of the GFS cycle 'available' at each issue time (no look-ahead).

Rule: a forecast issued at t0 uses the most recent cycle available at t0 with a dissemination latency of 5 h, that
is, the latest cycle c with c + 5 h <= t0. If the chosen cycle has no data for a target hour, it steps back 6 h at a
time (up to 24 h) and marks 'cycle_substituted'.

Typical use:
    import pandas as pd
    from collection.nwp_selection import day_ahead_inputs
    gfs = pd.read_parquet("../data/processed/GEO/gfs_hourly.parquet")
    da = day_ahead_inputs(gfs, "Etc/GMT+5")      # day ahead, issued at 12:00 local standard time
"""

from __future__ import annotations

import pandas as pd

NWP_VARS = ["ghi_nwp", "k_nwp", "tcc", "t2m", "rh2m", "t2m_x_rh2m", "u10", "v10", "ghi_cs"]


def available_cycle(t0_utc, latency_h: float = 5):
    """Latest cycle c (00/06/12/18 UTC) with c + latency <= t0."""
    if isinstance(t0_utc, pd.Timestamp):
        t = t0_utc.tz_convert("UTC") if t0_utc.tzinfo else t0_utc.tz_localize("UTC")
    else:
        t = pd.DatetimeIndex(pd.to_datetime(t0_utc, utc=True))
    return (t - pd.Timedelta(hours=latency_h)).floor("6h")


def _join(targets: pd.DataFrame, gfs: pd.DataFrame, steps_back=(0, 6, 12, 18, 24)) -> pd.DataFrame:
    g = gfs.set_index(["cycle_utc", "valid_utc"])
    cols = [c for c in NWP_VARS + ["lead_h"] if c in g.columns]
    res = None
    for r in steps_back:
        key = pd.MultiIndex.from_arrays([targets["cycle_utc"] - pd.Timedelta(hours=r), targets["valid_utc"]])
        part = g.reindex(key)[cols].reset_index(drop=True)
        part["cycle_used"] = (targets["cycle_utc"] - pd.Timedelta(hours=r)).to_numpy()
        if res is None:
            res = part
        else:
            missing = res["ghi_nwp"].isna() & part["ghi_nwp"].notna()
            res.loc[missing] = part.loc[missing]
    out = pd.concat([targets.reset_index(drop=True), res], axis=1)
    out["cycle_substituted"] = out["cycle_used"] != out["cycle_utc"]
    return out


def day_ahead_inputs(gfs: pd.DataFrame, tz_lst: str, issue_hour_local: int = 12, latency_h: float = 5,
                     days_lst=None) -> pd.DataFrame:
    """For each day D (local standard time), the issue at 12:00 of D-1 and the 24 hours of D."""
    if days_lst is None:
        v = pd.DatetimeIndex(gfs["valid_utc"]).tz_convert(tz_lst)
        days_lst = pd.date_range(v.min().normalize() + pd.Timedelta(days=2), v.max().normalize(), freq="D")
    days = pd.DatetimeIndex(days_lst)
    if days.tz is None:
        days = days.tz_localize(tz_lst)
    t0 = (days - pd.Timedelta(days=1) + pd.Timedelta(hours=issue_hour_local)).tz_convert("UTC")
    c = available_cycle(t0, latency_h)
    targets = pd.DataFrame({
        "day_lst": days.tz_localize(None).repeat(24),
        "hour_lst": list(range(24)) * len(days),
        "issue_utc": t0.repeat(24),
        "cycle_utc": c.repeat(24),
    })
    valid = pd.DatetimeIndex(days.repeat(24)) + pd.to_timedelta(targets["hour_lst"].to_numpy(), unit="h")
    targets["valid_utc"] = valid.tz_convert("UTC")
    return _join(targets, gfs)
