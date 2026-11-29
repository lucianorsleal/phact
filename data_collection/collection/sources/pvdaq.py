"""GEO: Simon Solar Farm (Social Circle, Georgia, USA), system 9069 of PVDAQ (NREL/OEDI).

Source: OEDI data lake, 2023 DOE Solar Data Prize dataset (CC-BY 4.0)
  https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9069_OEDI/
    data/9069_electrical_ac.csv           AC quantities of each inverter, 5 min (1.77 GB). The series uses the AC
                                          power of the 40 inverters (inverter_NN_ac_power_(kw)): from Jun 2022 on,
                                          some of them stay stopped and the plant meter delivers only 65-75% of
                                          the nominal power. With the inverters, y = power of the inverters with
                                          data / their capacity.
    data/9069_meter_data.csv              export meter of the plant, 5 min, kW (meter_1 up to ~2019, meter_2 from
                                          2020 on). Used to check the sum of the inverters and as an alternative
                                          series (power: meter).
    metadata/9069_system_metadata.json    38,687 kW DC; 40 inverters of 825 kW (33 MW AC); fixed, azimuth 180°,
                                          tilt 20°; 'time_interval' L (time stamp at the start of the interval)
measured_on is in local civil time (EST/EDT, with daylight saving time): tz_data = America/New_York.
At night the inverters and the meter record auxiliary consumption (negative values): it becomes 0.
"""

from __future__ import annotations

import json
import logging
import re
import warnings

import numpy as np
import pandas as pd

from ..aggregation import HourlyAccumulator, hour_start
from ..util import download_file, new_session

log = logging.getLogger("collection")

URL_BASE = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/{sid}_OEDI/"
FILES = {"meter": "data/{sid}_meter_data.csv", "inverters": "data/{sid}_electrical_ac.csv",
         "metadata": "metadata/{sid}_system_metadata.json"}
SIZES = {9069: {"meter": 73_345_005, "inverters": 1_767_155_102}}
_RE_METER = re.compile(r"^meter_(\d+)_ac_power_\(kw\)_meter_\d+$")
_RE_INV = re.compile(r"^inverter_(\d+)_ac_power_\(kw\)_inv_\d+$")
SAMPLES_H = 12  # 5 min


def _url(site, key):
    sid = int(site["system_id"])
    return URL_BASE.format(sid=sid) + FILES[key].format(sid=sid)


def _path(site, dirs, key):
    return dirs.raw_dir(site["code"]) / FILES[key].format(sid=int(site["system_id"])).split("/")[-1]


def uses_inverters(site: dict) -> bool:
    return str(site.get("power", "meter")).strip().lower().startswith("inverter")


def check(site: dict, cfg: dict, sess) -> str:
    parts = []
    for key in ("meter",) + (("inverters",) if uses_inverters(site) else ()):
        r = sess.head(_url(site, key), timeout=60)
        r.raise_for_status()
        parts.append(f"{FILES[key].format(sid=site['system_id'])}: "
                     f"{int(r.headers.get('Content-Length', 0)) / 1e6:.1f} MB")
    return "; ".join(parts)


def download(site: dict, cfg: dict, dirs, **_) -> None:
    sess = new_session()
    sizes = SIZES.get(int(site["system_id"]), {})
    keys = ["metadata", "meter"] + (["inverters"] if uses_inverters(site) else [])
    for key in keys:
        download_file(_url(site, key), _path(site, dirs, key), expected_size=sizes.get(key),
                      session=sess, description=f"PVDAQ {site['system_id']} {key}", timeout=120)


def _read_metadata(path) -> dict:
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    inv = m.get("Inverters", {}) or {}
    cap = {}
    for v in inv.values():
        n = re.search(r"(\d+)\s*$", str(v.get("name", "")))
        if n and v.get("AC capacity(kW)"):
            cap[int(n.group(1))] = float(v["AC capacity(kW)"]) * float(v.get("quantity", 1) or 1)
    ac = sum(float(v.get("AC capacity(kW)", 0) or 0) * float(v.get("quantity", 1) or 1) for v in inv.values())
    system = m.get("System", {}) or {}
    return {"dc_kw": system.get("power(kW DC)"), "ac_kw_inverters": ac or None, "n_inverters": len(inv),
            "interval": next((v.get("time_interval") for v in inv.values() if v.get("time_interval")), None),
            "inverter_cap_kw": cap}


def read_meter(path) -> pd.DataFrame:
    """kW of the plant per local time stamp (no time zone), with the meters already combined."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if _RE_METER.match(c.strip())]
    if not cols:
        raise RuntimeError(f"no AC power column of a meter in {path.name}")
    df = pd.read_csv(path, usecols=["measured_on"] + cols, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    cols = [c.strip() for c in cols]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["measured_on"] = pd.to_datetime(df["measured_on"], errors="coerce")
    df = df.dropna(subset=["measured_on"]).drop_duplicates("measured_on").set_index("measured_on").sort_index()
    # the meter with the highest number (the newest) has priority; the previous one fills the gaps
    order = sorted(cols, key=lambda c: -int(_RE_METER.match(c).group(1)))
    p = df[order[0]]
    for c in order[1:]:
        p = p.combine_first(df[c])
    out = pd.DataFrame({"p_kw": p})
    out["meter"] = np.select([df[c].notna() for c in order], [int(_RE_METER.match(c).group(1)) for c in order], 0)
    return out


def _utc(local_index, tz_data):
    t = pd.DatetimeIndex(local_index).tz_localize(tz_data, ambiguous="NaT", nonexistent="NaT")
    ok = ~t.isna()
    return t, ok


def _period_hours(site):
    start = pd.Timestamp(site["start"]).tz_localize(site["tz_lst"]).tz_convert("UTC")
    end = (pd.Timestamp(site["end"]) + pd.Timedelta(days=1)).tz_localize(site["tz_lst"]).tz_convert("UTC")
    return pd.date_range(start, end, freq="h", inclusive="left")


def _meter_hourly(site, dirs, step):
    """(mean hourly kW of the meter, availability, date ranges of the meters)."""
    path = _path(site, dirs, "meter")
    log.info("  reading %s", path.name)
    d = read_meter(path)
    ranges = []
    for m in sorted(set(d["meter"]) - {0}):
        idx = d.index[d["meter"] == m]
        ranges.append(f"meter {int(m)}: {idx.min():%Y-%m-%d} to {idx.max():%Y-%m-%d}")
    t, ok = _utc(d.index, site["tz_data"])
    d = d[ok]
    t_utc = t[ok].tz_convert("UTC")
    p = d["p_kw"].clip(lower=0.0)  # auxiliary consumption at night -> 0
    acc = HourlyAccumulator()
    series = pd.DataFrame({"p": p.to_numpy(dtype="float64")}, index=t_utc)
    acc.add(series, hour_start(t_utc, site.get("interval_label", "start"), step, site["tz_lst"]))
    mean, avail = acc.result(samples_per_hour=pd.Timedelta(hours=1) / step)
    return mean["p"], avail["p"], ranges


def _mask_stopped_samples(block: pd.DataFrame, cap: pd.Series, y_median_min: float = 0.2,
                          y_unit_max: float = 0.02):
    """Sample by sample: an inverter at ~0 while the median of the fleet produces is a stopped inverter -> NaN."""
    p = block.to_numpy(dtype=np.float32, copy=True)
    y = p / cap.reindex(block.columns).to_numpy(dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(y, axis=1)
    stopped = (y <= y_unit_max) & (med >= y_median_min)[:, None]
    p[stopped] = np.nan
    return pd.DataFrame(p, index=block.index, columns=block.columns), stopped.sum(axis=0)


def read_inverters(path, site: dict, cap_by_number: dict, step, chunk: int = 100_000):
    """Hourly sums and counts of kW per inverter (samples of stopped inverters already masked).

    Reads only the time stamp and the 40 AC power columns, in chunks, to fit in memory."""
    header = pd.read_csv(path, nrows=0).columns
    tcol = next((c for c in header if c.strip().lower() == "measured_on"), header[0])
    cols = [c for c in header if _RE_INV.match(c.strip())]
    if not cols:
        raise RuntimeError(f"no AC power column of an inverter in {path.name}")
    nums = [int(_RE_INV.match(c.strip()).group(1)) for c in cols]
    default = float(np.median(list(cap_by_number.values()))) if cap_by_number else 825.0
    cap = pd.Series([cap_by_number.get(n, default) for n in nums], index=nums, dtype=float)
    acc = HourlyAccumulator()
    stopped = pd.Series(0, index=nums, dtype="int64")
    n_samples = 0
    label = site.get("interval_label", "start")
    for ch in pd.read_csv(path, usecols=[tcol] + cols, chunksize=chunk, low_memory=False):
        t = pd.to_datetime(ch[tcol], errors="coerce")
        ch = ch[t.notna().to_numpy()]
        t = t[t.notna()]
        tz, ok = _utc(t, site["tz_data"])
        ch = ch[ok]
        if ch.empty:
            continue
        p = ch[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32", copy=True)
        p[p < 0] = 0.0                                   # consumption at night
        p[p > 1.2 * cap.to_numpy(dtype="float32")[None, :]] = np.nan   # impossible reading
        df = pd.DataFrame(p, index=tz[ok].tz_convert("UTC"), columns=nums)
        df = df[~df.index.duplicated(keep="first")]
        df, st = _mask_stopped_samples(df, cap)
        stopped = stopped.add(pd.Series(st, index=nums), fill_value=0)
        acc.add(df, hour_start(df.index, label, step, site["tz_lst"]))
        n_samples += len(df)
    if acc.sums is None:
        raise RuntimeError(f"{path.name}: no inverter reading")
    return acc.sums.sort_index(), acc.counts.sort_index(), cap, stopped, n_samples


def mask_stopped_days(sums: pd.DataFrame, counts: pd.DataFrame, cap: pd.Series, tz_lst: str,
                      frac_max: float = 0.05, min_energy_h: float = 0.5):
    """An inverter that, on a sunny day, produces <= 5% of the energy (per kW) of the median of the others is left
    out for that whole day. This catches the inverters switched off for weeks or months also in the hours with
    little light, which the sample-by-sample filter (median >= 0.2) does not reach.
    min_energy_h: minimum median, in equivalent hours at full power, for the day to count."""
    day = sums.index.tz_convert(tz_lst).floor("D")
    e = sums.groupby(day).sum(min_count=1).div(cap.reindex(sums.columns), axis=1) / SAMPLES_H
    n = counts.groupby(day).sum()
    e = e.where(n > 0)
    med = e.median(axis=1, skipna=True)
    stopped = e.le(frac_max * med.to_numpy()[:, None]) & med.ge(min_energy_h).to_numpy()[:, None]
    m = stopped.reindex(day).to_numpy()
    sums = sums.mask(m)
    counts = counts.mask(m, 0)
    return sums, counts, stopped.sum()


def _inverters_hourly(site, cfg, dirs, attributes_fn, md, step):
    path = _path(site, dirs, "inverters")
    log.info("  reading the inverter power in %s (%.2f GB, takes a few minutes)", path.name,
             path.stat().st_size / 1e9)
    sums, counts, cap, stopped_samples, n_samples = read_inverters(path, site, md.get("inverter_cap_kw", {}), step)
    sums, counts, stopped_days = mask_stopped_days(sums, counts, cap, site["tz_lst"])
    hours = _period_hours(site)
    sums = sums.reindex(hours)
    counts = counts.reindex(hours).fillna(0.0)
    c = cap.reindex(sums.columns).to_numpy(dtype=float)
    num = sums.fillna(0.0).to_numpy().sum(axis=1)            # kW x samples
    den = (counts.to_numpy() * c[None, :]).sum(axis=1)       # kW of capacity x samples
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(den > 0, num / den, np.nan)
    avail = np.clip(den / (SAMPLES_H * c.sum()), 0.0, 1.0)  # fraction of the installed capacity with data
    lim = float(site.get("min_fleet_availability", 0.5))
    y = np.where(avail >= lim, y, np.nan)

    attrs = attributes_fn(hours)
    daytime = (attrs["zenith"] < cfg["qc"]["max_zenith_deg"]).to_numpy()
    avail_inv = (counts / SAMPLES_H).clip(upper=1.0).to_numpy()
    tab = pd.DataFrame({
        "inverter": sums.columns.astype(int),
        "capacity_kw": c,
        "daytime_availability": np.round(avail_inv[daytime].mean(axis=0), 4),
        "stopped_days_masked": stopped_days.reindex(sums.columns).fillna(0).astype(int).to_numpy(),
        "stopped_samples_masked": stopped_samples.reindex(sums.columns).fillna(0).astype(int).to_numpy(),
    })

    out = pd.DataFrame(index=hours)
    out["y"] = y
    out["capacity_kw"] = den / SAMPLES_H
    out["p_kw"] = out["y"] * out["capacity_kw"]
    out["availability"] = avail
    out["n_units"] = (counts.to_numpy().sum(axis=1) / SAMPLES_H).round(1)

    # check against the plant meter in the hours with all inverters running
    meta_extra = {}
    try:
        pm, dm, ranges = _meter_hourly(site, dirs, step)
        pm = pm.reindex(hours).where(dm.reindex(hours) >= 0.8)
        full = (avail >= 0.98) & daytime & (y > 0.3) & np.isfinite(pm.to_numpy())
        r = pm.to_numpy()[full] / (num[full] / SAMPLES_H)
        if r.size:
            meta_extra["meter_to_inverter_sum_ratio"] = round(float(np.median(r)), 4)
        meta_extra["power_channels"] = "inverters (40 x AC power); " + "; ".join(ranges)
    except Exception as e:  # noqa: BLE001
        log.warning("  could not check against the meter: %s", e)
        meta_extra["power_channels"] = "inverters (40 x AC power)"
    pnom = float(site.get("pnom_kw") or c.sum())
    meta = {
        "pnom_kw": pnom,
        "pnom_unit": (f"installed kW_ac ({len(c)} inverters of {np.median(c):.0f} kW); y = AC power of the "
                      "inverters with data / their capacity"),
        "n_units": int(len(c)),
        "units_table": tab,
        "system_id": int(site["system_id"]),
        "lat": site["lat"], "lon": site["lon"],
        "mean_daytime_fleet_availability": round(float(np.nanmean(avail[daytime])), 4),
        "inverter_days_masked": int(stopped_days.sum()),
        **meta_extra,
    }
    if md:
        meta["pvdaq_metadata"] = {k: v for k, v in md.items() if k != "inverter_cap_kw"}
    log.info("  GEO: PVDAQ %s from the inverters, %d samples of 5 min, %d hours with data; %d stopped "
             "inverter-days removed; mean daytime availability %.1f%%; meter / sum of the inverters = %s",
             site["system_id"], n_samples, int(np.isfinite(y).sum()), int(stopped_days.sum()),
             100 * meta["mean_daytime_fleet_availability"], meta.get("meter_to_inverter_sum_ratio"))
    return out, meta


def hourly(site: dict, cfg: dict, dirs, attributes_fn) -> tuple:
    md = _read_metadata(_path(site, dirs, "metadata"))
    step = pd.Timedelta(minutes=int(site.get("step_min", 5)))
    if uses_inverters(site):
        if not _path(site, dirs, "inverters").exists():
            raise FileNotFoundError(f"{_path(site, dirs, 'inverters').name} is missing; run "
                                    "'python collect.py download --sources pvdaq'")
        return _inverters_hourly(site, cfg, dirs, attributes_fn, md, step)

    path = _path(site, dirs, "meter")
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run 'python collect.py download --sources pvdaq'")
    mean, avail, ranges = _meter_hourly(site, dirs, step)
    hours = _period_hours(site)
    mean = mean.reindex(hours)
    avail = avail.reindex(hours).fillna(0.0)
    lim = float(cfg["qc"].get("min_hour_availability", 0.8))
    p_h = mean.where(avail >= lim)
    pnom = float(site.get("pnom_kw") or md.get("ac_kw_inverters") or np.nan)
    out = pd.DataFrame(index=hours)
    out["p_kw"] = p_h
    out["y"] = p_h / pnom
    out["availability"] = avail
    meta = {
        "pnom_kw": pnom,
        "pnom_unit": "kW_ac (40 inverters of 825 kW; 38.7 MW DC)",
        "system_id": int(site["system_id"]),
        "lat": site["lat"], "lon": site["lon"],
        "p_max_observed_kw": round(float(np.nanmax(p_h.to_numpy())), 1) if p_h.notna().any() else None,
        "power_channels": "; ".join(ranges),
    }
    if md:
        meta["pvdaq_metadata"] = {k: v for k, v in md.items() if k != "inverter_cap_kw"}
    log.info("  GEO: PVDAQ %s, Pnom = %.0f kW AC, %d hours with data; %s", site["system_id"], pnom,
             int(p_h.notna().sum()), meta["power_channels"])
    return out, meta
