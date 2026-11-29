"""Solar geometry, clear sky (Ineichen-Perez, pvlib) and time zone check."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import pvlib

log = logging.getLogger("collection")

FINE_STEP = pd.Timedelta(minutes=5)


def site_altitude(site: dict) -> float:
    if site.get("altitude_m") is not None:
        return float(site["altitude_m"])
    try:
        from pvlib.location import lookup_altitude
        return float(lookup_altitude(site["lat"], site["lon"]))
    except Exception:  # noqa: BLE001
        return 0.0


def location(site: dict) -> pvlib.location.Location:
    return pvlib.location.Location(site["lat"], site["lon"], tz="UTC", altitude=site_altitude(site))


class ClearSky:
    """Clear-sky GHI (Ineichen-Perez) on a 5-min step, with means over arbitrary intervals."""

    def __init__(self, site: dict, start, end):
        loc = location(site)
        start = _utc(start).floor("D") - pd.Timedelta(days=2)
        end = _utc(end).ceil("D") + pd.Timedelta(days=5)
        edges = pd.date_range(start, end, freq=FINE_STEP)
        mids = edges[:-1] + FINE_STEP / 2  # [t, t+5min) represented by t+2.5min
        cs = loc.get_clearsky(mids, model="ineichen")
        ghi = cs["ghi"].clip(lower=0).to_numpy(dtype=float)
        self.t0 = edges[0]
        self.step_s = FINE_STEP.total_seconds()
        self.cum = np.concatenate([[0.0], np.cumsum(ghi)])
        self.n = len(ghi)

    def mean(self, start, end) -> np.ndarray:
        """Mean clear-sky GHI over [start, end) in W/m² (edges on the 5-min step)."""
        a = ((pd.DatetimeIndex(start) - self.t0).total_seconds() / self.step_s)
        b = ((pd.DatetimeIndex(end) - self.t0).total_seconds() / self.step_s)
        a = np.clip(np.round(np.asarray(a, dtype=float)).astype(int), 0, self.n)
        b = np.clip(np.round(np.asarray(b, dtype=float)).astype(int), 0, self.n)
        width = np.maximum(b - a, 1)
        return (self.cum[b] - self.cum[a]) / width


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def hourly_attributes(site: dict, hours_utc, sky: Optional[ClearSky] = None) -> pd.DataFrame:
    """Zenith at the middle of the hour, cos(zenith) and the mean clear-sky GHI of the hour [t, t+1h)."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    mid = hours_utc + pd.Timedelta(minutes=30)
    pos = pvlib.solarposition.get_solarposition(mid, site["lat"], site["lon"],
                                                altitude=site_altitude(site), method="nrel_numpy")
    if sky is None:
        sky = ClearSky(site, hours_utc.min(), hours_utc.max())
    ghi_cs = sky.mean(hours_utc, hours_utc + pd.Timedelta(hours=1))
    zen = pos["apparent_zenith"].to_numpy(dtype=float)
    return pd.DataFrame({
        "zenith": zen,
        "cos_zenith": np.cos(np.radians(zen)),
        "ghi_cs": ghi_cs,
    }, index=hours_utc)


def clearsky_poa(site: dict, hours_utc, tilt: float, azimuth: float) -> pd.Series:
    """Clear-sky irradiance on the module plane (W/m², Ineichen-Perez + isotropic model) at the middle of each
    hour. Azimuth in the pvlib convention: 180 = south, 0 = north."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    mid = hours_utc + pd.Timedelta(minutes=30)
    loc = location(site)
    sp = loc.get_solarposition(mid)
    cs = loc.get_clearsky(mid, model="ineichen", solar_position=sp)
    poa = pvlib.irradiance.get_total_irradiance(float(tilt), float(azimuth), sp["apparent_zenith"],
                                                sp["azimuth"], cs["dni"], cs["ghi"], cs["dhi"])["poa_global"]
    return pd.Series(np.clip(poa.to_numpy(dtype=float), 0.0, None), index=hours_utc)


def reference_orientation(site: dict, meta: Optional[dict] = None) -> tuple:
    """(tilt, azimuth) of the plane used to discount the clear sky: from the source, from config.yaml or, if
    missing, tilt = |lat| (up to 35°) facing the equator."""
    meta = meta or {}
    tilt = meta.get("ref_tilt", site.get("ref_tilt"))
    az = meta.get("ref_azimuth", site.get("ref_azimuth"))
    if tilt is None:
        tilt = min(abs(float(site["lat"])), 35.0)
    if az is None:
        az = 180.0 if float(site["lat"]) >= 0 else 0.0
    return float(tilt), float(az)


def _circular_center(hours: np.ndarray, weights: np.ndarray) -> float:
    ang = 2 * np.pi * hours / 24.0
    s = float(np.sum(weights * np.sin(ang)))
    c = float(np.sum(weights * np.cos(ang)))
    return np.arctan2(s, c) * 24.0 / (2 * np.pi)


def estimate_lag(y: pd.Series, ghi_cs: pd.Series, tz_lst: str = "UTC", period: str = "month") -> pd.DataFrame:
    """Difference (h) between the daytime centre of mass of the power and that of the clear sky, per period.

    period='month' or 'week' (Sunday to Saturday in local time). Close to 0: time zone and interval label are
    right. Close to +-1 h: a one-hour shift (daylight saving time, wrong time zone, or the start/end label of the
    hour swapped).
    """
    df = pd.DataFrame({"y": y, "cs": ghi_cs}).dropna()
    df = df[df["cs"] > 0]
    if df.empty:
        return pd.DataFrame(columns=["period", "start_lst", "lag_h", "n_hours"])
    idx = df.index
    loc = idx.tz_convert(tz_lst).tz_localize(None)
    if period == "week":
        start = (loc.normalize() - pd.to_timedelta((loc.dayofweek + 1) % 7, unit="D"))
        key = start.strftime("%Y-%m-%d")
    else:
        start = loc.to_period("M").to_timestamp()
        key = loc.strftime("%Y-%m")
    df = df.assign(h=idx.hour + idx.minute / 60.0, key=key, start=start)
    rows = []
    for k, g in df.groupby("key"):
        profile = g.groupby("h")[["y", "cs"]].mean()
        if profile["y"].clip(lower=0).sum() <= 0 or len(profile) < 6:
            continue
        h = profile.index.to_numpy(dtype=float)
        d = (_circular_center(h, profile["y"].clip(lower=0).to_numpy())
             - _circular_center(h, profile["cs"].to_numpy()))
        d = (d + 12) % 24 - 12
        rows.append({"period": k, "start_lst": g["start"].iloc[0], "lag_h": round(float(d), 3),
                     "n_hours": int(len(g))})
    return pd.DataFrame(rows)
