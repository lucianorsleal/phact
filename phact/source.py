"""Source domain: the PVGIS series at the plant location (simulated 1 kWp plant, 14% losses), with the PVGIS
optimal angles or with the actual mounting of the plant (module plane from summary.json, or a tracker).

Databases:
  ERA5  : PVGIS v5_3, 2005-2021 (GEO; the database that covers the years with archived GFS forecasts);
  SARAH3: PVGIS v5_3, 2005-2023 (PIR; covers the years with archived GFS forecasts).

Alignment: for each database, the shift of the time stamps (-0.5, 0 or +0.5 h) is the one that puts the centre
of the clear-sky curve of the horizontal GHI at solar noon (mean over the 12 months). It uses only PVGIS and the
sun position.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pvgis import download, to_intervals
from .solar import sun_position, solar_noon_lst

SOURCES = {
    "ERA5": dict(version="v5_3", database="PVGIS-ERA5", years=(2005, 2021)),
    "SARAH3": dict(version="v5_3", database="PVGIS-SARAH3", years=(2005, 2023)),
}

# mountings with a tracker (name -> PVGIS trackingtype)
TRACKERS = {"tracker_ns": 1}          # single horizontal north-south axis


@dataclass
class Source:
    name: str
    hours: pd.DataFrame          # hourly LST index: y (p.u. of 1 kWp), ghi (W/m2), daytime, cosz
    shift_h: float
    diagnostics: pd.DataFrame    # error of the curve centre relative to solar noon, for each shift
    inputs: dict                 # `inputs` block of the PVGIS response (database, optimal angles)


def _center_minus_noon(ghi_int: pd.Series, lon: float, tz_offset_h: float) -> pd.Series:
    """Per month: centre (h, middle of the interval) of the profile of the 95% quantile of GHI minus the mean
    solar noon."""
    s = ghi_int.copy()
    s.index = s.index + pd.Timedelta(hours=tz_offset_h)
    out = {}
    for m in range(1, 13):
        sm = s[s.index.month == m]
        profile = sm.groupby(sm.index.hour).quantile(0.95).reindex(range(24)).fillna(0.0).values
        center = float(((np.arange(24) + 0.5) * profile).sum() / profile.sum())
        days = pd.date_range(f"2010-{m:02d}-01", periods=28, freq="D")
        out[m] = center - float(np.mean(solar_noon_lst(days.values, lon, tz_offset_h)))
    return pd.Series(out)


def choose_shift(ghi_stamps: pd.Series, lon: float, tz_offset_h: float, options=(-0.5, 0.0, 0.5)):
    rows = {}
    for d in options:
        e = _center_minus_noon(to_intervals(ghi_stamps, d), lon, tz_offset_h)
        rows[d] = {"mean_error_h": float(e.mean()), "max_abs_error_h": float(e.abs().max())}
    diag = pd.DataFrame(rows).T
    diag.index.name = "shift_h"
    best = float(diag["mean_error_h"].abs().idxmin())
    return best, diag


def prepare_source(site, name: str, cache_dir, end_lst=None, orientation=None) -> Source:
    """orientation=None: PVGIS optimal angles; (tilt, PVGIS aspect): given plane; a name in TRACKERS
    (e.g. "tracker_ns"): tracker."""
    spec = SOURCES[name]
    years = spec["years"]
    if isinstance(orientation, str):
        pv, inputs = download(site.lat, site.lon, *years, spec["database"], spec["version"], cache_dir,
                              tracking=TRACKERS[orientation])
    else:
        tilt, aspect = orientation if orientation is not None else (None, None)
        pv, inputs = download(site.lat, site.lon, *years, spec["database"], spec["version"], cache_dir,
                              tilt=tilt, aspect=aspect)
    gh, _ = download(site.lat, site.lon, *years, spec["database"], spec["version"], cache_dir, horizontal=True)
    shift, diag = choose_shift(gh["GHI"], site.lon, site.tz_offset_h)

    y = to_intervals(pv["P"] / 1000.0, shift)                 # W per kWp -> p.u. of 1 kWp
    ghi = to_intervals(gh["GHI"], shift).reindex(y.index)
    t_mid = (y.index + pd.Timedelta(minutes=30)).values
    zen, _ = sun_position(t_mid, site.lat, site.lon)
    idx_lst = y.index + pd.Timedelta(hours=site.tz_offset_h)
    H = pd.DataFrame({"y": y.values, "ghi": ghi.values, "daytime": zen < 85.0, "cosz": np.cos(np.deg2rad(zen))},
                     index=idx_lst)
    # complete days in local time only
    start = H.index[0] if H.index[0].hour == 0 else H.index[0].normalize() + pd.Timedelta(days=1)
    end = H.index[-1] if H.index[-1].hour == 23 else H.index[-1].normalize() - pd.Timedelta(hours=1)
    H = H.loc[start:end]
    if end_lst is not None:
        H = H[H.index < pd.Timestamp(end_lst)]
    return Source(name=name, hours=H, shift_h=shift, diagnostics=diag, inputs=inputs)
