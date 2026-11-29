"""Sun position with the NOAA algorithm."""
from __future__ import annotations

import numpy as np


def _terms(t_utc):
    t = np.asarray(t_utc).astype("datetime64[s]")
    jd = t.astype("int64") / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    rad = np.deg2rad
    L0 = np.mod(280.46646 + T * (36000.76983 + 0.0003032 * T), 360.0)
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (np.sin(rad(M)) * (1.914602 - T * (0.004817 + 0.000014 * T)) + np.sin(rad(2 * M)) * (0.019993 - 0.000101 * T)
         + np.sin(rad(3 * M)) * 0.000289)
    om = 125.04 - 1934.136 * T
    lam = L0 + C - 0.00569 - 0.00478 * np.sin(rad(om))
    eps0 = 23.0 + (26.0 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * np.cos(rad(om))
    decl = np.arcsin(np.sin(rad(eps)) * np.sin(rad(lam)))
    y = np.tan(rad(eps) / 2.0) ** 2
    eqt = 4.0 * np.rad2deg(y * np.sin(2 * rad(L0)) - 2 * e * np.sin(rad(M)) + 4 * e * y * np.sin(rad(M)) * np.cos(2 * rad(L0))
                           - 0.5 * y * y * np.sin(4 * rad(L0)) - 1.25 * e * e * np.sin(2 * rad(M)))   # minutes
    return t, decl, eqt


def sun_position(t_utc, lat: float, lon: float):
    """Solar zenith and azimuth (degrees) at the given UTC instants."""
    t, decl, eqt = _terms(t_utc)
    rad = np.deg2rad
    minutes = (t - t.astype("datetime64[D]")).astype("int64") / 60.0
    tst = np.mod(minutes + eqt + 4.0 * lon, 1440.0)
    H = rad(tst / 4.0 - 180.0)
    phi = rad(lat)
    cosz = np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(H), -1.0, 1.0)
    zen = np.rad2deg(np.arccos(cosz))
    az = np.mod(np.rad2deg(np.arctan2(np.sin(H), np.cos(H) * np.sin(phi) - np.tan(decl) * np.cos(phi))) + 180.0, 360.0)
    return zen, az


def solar_noon_lst(dates, lon: float, tz_offset_h: float) -> np.ndarray:
    """Time (decimal hours, in local standard time LST = UTC + tz_offset_h) of solar noon on each date."""
    t = np.asarray(dates).astype("datetime64[D]").astype("datetime64[s]") + np.timedelta64(12 * 3600, "s")
    _, _, eqt = _terms(t)
    return (720.0 - 4.0 * lon - eqt) / 60.0 + tz_offset_h
