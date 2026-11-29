"""Measured plant data and day-ahead GFS inputs (folder data/processed/<PLANT>, written by data_collection/).

Conventions of the data collection: complete hourly series; the time stamp marks the START of the interval
[t, t+1h) in local standard time (LST, no daylight saving time); y = power in p.u. of the nominal power;
`daytime` = zenith at the middle of the hour < 85°; `keep_day` = day approved by the quality control.

As in the SolNet protocol: a day rejected by the QC becomes missing; a night hour (zenith >= 90°) without data
becomes 0.

GFS: `gfs_day_ahead.parquet` already holds, for each hour of day D, the forecast of the cycle available at the
issue time, 12:00 LST of D-1 (cycle + 5 h <= issue time). k_nwp = GFS GHI / clear-sky GHI, capped at 1.5.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Site:
    name: str
    lat: float
    lon: float
    pnom_kw: float
    tz_offset_h: float
    hours: pd.DataFrame        # hourly LST index: y, daytime, cosz, zenith
    gfs: pd.DataFrame | None   # hourly LST index: k_nwp, ghi_cs, ghi_nwp
    summary: dict
    orientation: tuple | None = None   # (tilt, PVGIS aspect: 0 = south) of the module plane


def parse_orientation(text: str):
    """'20° / azimuth 180°' -> (20.0, 0.0): PVGIS tilt and aspect (azimuth from north - 180)."""
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", text or "")
    if len(nums) < 2:
        return None
    tilt, az = (float(n.replace(",", ".")) for n in nums[:2])
    return tilt, az - 180.0


def load_site(data_dir, name: str = "GEO") -> Site:
    folder = Path(data_dir) / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(folder / "hourly_power.parquet").sort_values("time_utc")
    t_lst = pd.DatetimeIndex(df["time_lst"]).as_unit("ns")
    t_utc = pd.DatetimeIndex(df["time_utc"]).tz_convert("UTC").tz_localize(None).as_unit("ns")
    offset = (t_lst - t_utc) / pd.Timedelta(hours=1)
    assert np.all(offset == offset[0]), "the time zone offset is not fixed"
    assert (np.diff(t_lst.values).astype("timedelta64[s]").astype(int) == 3600).all(), "the series has gaps"

    y = df["y"].astype(float).values.copy()
    y[~df["keep_day"].astype(bool).values] = np.nan          # day rejected by the QC
    zen = df["zenith"].astype(float).values
    y[(zen >= 90) & np.isnan(y)] = 0.0                          # night without data = 0
    hours = pd.DataFrame({"y": y, "daytime": df["daytime"].astype(bool).values,
                          "cosz": df["cos_zenith"].astype(float).values, "zenith": zen}, index=t_lst)

    gfs = None
    path = folder / "gfs_day_ahead.parquet"
    if path.exists():
        g = pd.read_parquet(path)
        idx = pd.DatetimeIndex(g["day_lst"]).as_unit("ns") + pd.to_timedelta(g["hour_lst"].astype(int), unit="h")
        gfs = pd.DataFrame({"k_nwp": g["k_nwp"].astype(float).values, "ghi_cs": g["ghi_cs"].astype(float).values,
                            "ghi_nwp": g["ghi_nwp"].astype(float).values}, index=idx).sort_index()
        gfs = gfs[~gfs.index.duplicated()]
    return Site(name=name, lat=float(summary["lat"]), lon=float(summary["lon"]), pnom_kw=float(summary["pnom_kw"]),
                tz_offset_h=float(offset[0]), hours=hours, gfs=gfs, summary=summary,
                orientation=parse_orientation(summary.get("ref_orientation", "")))


def complete_days(y: pd.Series) -> pd.Series:
    """True on the days (LST) with all 24 hours present and finite (the valid-day criterion of SolNet)."""
    ok = np.isfinite(y.values)
    s = pd.Series(ok, index=y.index)
    return s.groupby(y.index.normalize()).agg(lambda v: bool(v.all()) and len(v) == 24)
