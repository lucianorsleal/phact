"""PVGIS (seriescalc): download with a disk cache and conversion of the time stamps to hourly intervals.

Each PVGIS database stamps the hour in its own way (at GEO: PVGIS-NSRDB at hh:00, PVGIS-ERA5 at hh:30), and the
returned `H_sun` is the sun elevation at the stamp itself. The measured power series of the plant labels the
START of the interval [t, t+1h). `to_intervals` brings the PVGIS values to that convention, assuming that the
value of each stamp holds at the instant (stamp + shift); the shift is chosen in `source.choose_shift` from the
position of solar noon, without using any measured data.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://re.jrc.ec.europa.eu/api/{version}/seriescalc"


def download(lat: float, lon: float, start_year: int, end_year: int, database: str, version: str, cache_dir,
             horizontal: bool = False, losses: float = 14.0, tilt: float | None = None,
             aspect: float | None = None, tracking: int | None = None):
    """Hourly PVGIS series (UTC stamps) and the `inputs` block of the response.

    horizontal=False: 1 kWp system with 14% losses (P in W = W per kWp):
                      - fixed, with the PVGIS optimal angles (tilt=None) or with the given tilt and aspect
                        (PVGIS aspect: 0 = south, -90 = east, 90 = west);
                      - or with a tracker (tracking = PVGIS trackingtype; 1 = single horizontal north-south axis).
    horizontal=True : irradiance on the horizontal plane only (GHI = Gb(i) + Gd(i) + Gr(i)).
    """
    p = {"lat": round(float(lat), 4), "lon": round(float(lon), 4), "startyear": int(start_year),
         "endyear": int(end_year), "outputformat": "json", "localtime": 0, "components": 1, "raddatabase": database}
    if horizontal:
        p.update(pvcalculation=0, angle=0, aspect=0, optimalangles=0)
    elif tracking:
        p.update(pvcalculation=1, peakpower=1, loss=losses, optimalangles=0, trackingtype=int(tracking),
                 angle=float(tilt or 0.0))
    elif tilt is None:
        p.update(pvcalculation=1, peakpower=1, loss=losses, optimalangles=1)
    else:
        p.update(pvcalculation=1, peakpower=1, loss=losses, optimalangles=0, angle=float(tilt),
                 aspect=float(aspect or 0.0))
    key_text = version + "&" + "&".join(f"{k}={p[k]}" for k in sorted(p))
    cache_dir = Path(cache_dir)
    path = cache_dir / (hashlib.sha1(key_text.encode("utf-8")).hexdigest()[:20] + ".json")
    path_gz = path.with_name(path.name + ".gz")          # new downloads are stored compressed
    if path.exists():
        raw = path.read_text(encoding="utf-8")
    elif path_gz.exists():
        raw = gzip.decompress(path_gz.read_bytes()).decode("utf-8")
    else:
        for attempt in range(4):
            try:
                r = requests.get(URL.format(version=version), params=p, timeout=600)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        if not r.ok:
            raise RuntimeError(f"PVGIS {version} {database} {start_year}-{end_year}: {r.status_code} {r.text[:300]}")
        raw = r.text
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path_gz.with_name(path_gz.name + ".tmp")
        tmp.write_bytes(gzip.compress(raw.encode("utf-8")))
        tmp.replace(path_gz)
    j = json.loads(raw)
    d = pd.DataFrame(j["outputs"]["hourly"])
    d.index = pd.DatetimeIndex(pd.to_datetime(d.pop("time"), format="%Y%m%d:%H%M")).as_unit("ns")
    if horizontal:
        d["GHI"] = d["Gb(i)"] + d["Gd(i)"] + d["Gr(i)"]
    return d, j["inputs"]


def to_intervals(series: pd.Series, shift_h: float) -> pd.Series:
    """Value of each interval [t, t+1h) (t on the full UTC hour).

    The value of each stamp is taken as the value at the instant (stamp + shift_h); the value of the interval is
    the linear interpolation at its middle (t + 30 min). On the hourly grid this gives the value itself when the
    instant falls in the middle of the interval and the mean of the two neighbours when it falls on the edge.
    """
    tau = (series.index.values.astype("datetime64[ns]") + np.timedelta64(int(round(shift_h * 3600)), "s"))
    t_start = pd.Timestamp(tau[0]).ceil("h")
    t_end = pd.Timestamp(tau[-1]).floor("h") - pd.Timedelta(hours=1)
    grid = pd.date_range(t_start, t_end, freq="h")
    mid = (grid + pd.Timedelta(minutes=30)).values.astype("datetime64[ns]").astype("int64")
    v = np.interp(mid, tau.astype("int64"), series.values.astype(float))
    return pd.Series(v, index=grid)
