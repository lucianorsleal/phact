"""Archived GFS 0.25° (NSF NCAR GDEX d084001 = RDA ds084.1), through the THREDDS NetCDF Subset Service.

For each cycle (00/06/12/18 UTC) and forecast hour (f003..f048), it asks the server for a 4x4 box of grid points
around the site only (~8 KB per request) with six variables:
    mean surface DSWRF (W/m²), mean total cloud cover (%), T2m (K), RH2m (%), u10 and v10 (m/s).
The raw files go to data/raw/gfs/<SITE>/<YYYY>/<YYYYMMDD>.npz (one file per cycle day), which allows the download
to be resumed and the data to be interpolated to another point without downloading again.

The processing converts the GFS means (0-3 h / 0-6 h windows that restart every 6 h) into 3-h means, interpolates
them to whole hours and writes data/processed/<SITE>/gfs_hourly.parquet.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from .util import USER_AGENT

log = logging.getLogger("collection")

VARS = ["dswrf", "tcc", "t2m", "rh2m", "u10", "v10"]
_PATTERNS = {
    "dswrf": re.compile(r"^Downward_Short-Wave_Radiation_Flux_surface_(\d+)_Hour_Average$"),
    "tcc": re.compile(r"^Total_cloud_cover_entire_atmosphere_(\d+)_Hour_Average$"),
    "t2m": re.compile(r"^Temperature_height_above_ground$"),
    "rh2m": re.compile(r"^Relative_humidity_height_above_ground$"),
    "u10": re.compile(r"^u-component_of_wind_height_above_ground$"),
    "v10": re.compile(r"^v-component_of_wind_height_above_ground$"),
}
_LEVEL = {"t2m": 2.0, "rh2m": 2.0, "u10": 10.0, "v10": 10.0}
ST_OK, ST_MISSING, ST_ERROR = 1, 0, -1


def variable_names(fh: int) -> list:
    suffix = "3_Hour_Average" if fh % 6 == 3 else "6_Hour_Average"
    return [f"Downward_Short-Wave_Radiation_Flux_surface_{suffix}",
            f"Total_cloud_cover_entire_atmosphere_{suffix}",
            "Temperature_height_above_ground", "Relative_humidity_height_above_ground",
            "u-component_of_wind_height_above_ground", "v-component_of_wind_height_above_ground"]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def box(lat: float, lon: float) -> dict:
    """4x4 box of points of the 0.25° grid around the point (lon in -180..180).
    Lats in decreasing order (as in the GFS), lons increasing."""
    la0 = math.floor(lat / 0.25) * 0.25
    lo0 = math.floor(lon / 0.25) * 0.25
    lats = np.array([la0 + 0.5, la0 + 0.25, la0, la0 - 0.25])
    lons = np.array([lo0 - 0.25, lo0, lo0 + 0.25, lo0 + 0.5])
    return {"lats": lats, "lons": lons, "north": lats[0] + 0.01, "south": lats[-1] - 0.01,
            "west": lons[0] - 0.01, "east": lons[-1] + 0.01}


def _range(a) -> list:
    start, end, step = (int(x) for x in a)
    return list(range(start, end + 1, step))


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def site_cycles(site: dict, cfg_gfs: dict, start=None, end=None) -> pd.DatetimeIndex:
    s0 = pd.Timestamp(site["start"]).tz_localize(site["tz_lst"]).tz_convert("UTC") - pd.Timedelta(days=2)
    s1 = (pd.Timestamp(site["end"]) + pd.Timedelta(days=1)).tz_localize(site["tz_lst"]).tz_convert("UTC")
    s0 = max(s0.floor("D"), _utc(cfg_gfs["archive_start"]))
    if start is not None:
        s0 = max(s0, _utc(start))
    if end is not None:
        s1 = min(s1, _utc(end) + pd.Timedelta(days=1))
    hours = [int(h) for h in cfg_gfs.get("cycles", [0, 6, 12, 18])]
    days = pd.date_range(s0.floor("D"), s1.floor("D"), freq="D")
    c = [d + pd.Timedelta(hours=h) for d in days for h in hours]
    return pd.DatetimeIndex([x for x in c if s0 <= x < s1])


def forecast_hours(cfg_gfs: dict) -> list:
    return _range(cfg_gfs["forecast_hours"])


def plan_requests(sites: list, cfg_gfs: dict, start=None, end=None) -> dict:
    """{day YYYYMMDD: {(cycle, fh): [site codes]}}"""
    plan: dict = {}
    fhs = forecast_hours(cfg_gfs)
    for s in sites:
        for c in site_cycles(s, cfg_gfs, start, end):
            day = c.strftime("%Y%m%d")
            for fh in fhs:
                plan.setdefault(day, {}).setdefault((c, fh), []).append(s["code"])
    return dict(sorted(plan.items()))


def day_file(site_dir: Path, day: str) -> Path:
    return site_dir / day[:4] / f"{day}.npz"


# ---------------------------------------------------------------------------
# NCSS request and NetCDF reading
# ---------------------------------------------------------------------------
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        ad = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2)
        s.mount("https://", ad)
        _local.s = s
    return _local.s


def file_url(server: str, cycle: pd.Timestamp, fh: int) -> str:
    return f"{server}/{cycle:%Y}/{cycle:%Y%m%d}/gfs.0p25.{cycle:%Y%m%d%H}.f{fh:03d}.grib2"


_alt_names: dict = {}
_names_lock = threading.Lock()


def _discover_names(url: str, timeout: int) -> list:
    """If the standard names fail, reads the dataset.xml of the file and picks the variables."""
    r = _session().get(url + "/dataset.xml", timeout=timeout)
    r.raise_for_status()
    names = re.findall(r'<grid name="([^"]+)"', r.text)
    chosen = []
    for v in VARS:
        cand = [n for n in names if _PATTERNS[v].match(n)]
        if not cand:
            raise KeyError(f"variable {v} not found in {url}")
        if v in ("dswrf", "tcc"):
            cand.sort(key=lambda n: int(_PATTERNS[v].match(n).group(1)))
        chosen.append(cand[0])
    return chosen


def _txt(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def read_nc(content: bytes, bx: dict, cycle: pd.Timestamp):
    """Extracts the 4x4 box of the six variables and the limits (h) of the averaging window of the DSWRF."""
    from scipy.io import netcdf_file

    with netcdf_file(io.BytesIO(content), "r", mmap=False) as nc:
        V = nc.variables
        lat = np.asarray(V["latitude"].data, dtype=float)
        lon = np.asarray(V["longitude"].data, dtype=float) % 360.0

        def find(target, grid):
            dif = np.abs(grid - target)
            return int(np.argmin(dif)) if dif.min() < 0.01 else -1

        ilat = [find(la, lat) for la in bx["lats"]]
        ilon = [find(lo % 360.0, lon) for lo in bx["lons"]]
        data = np.full((len(VARS), 4, 4), np.nan, dtype=np.float32)
        t0 = t1 = np.nan
        for k, v in enumerate(VARS):
            name = next((n for n in V if _PATTERNS[v].match(n)), None)
            if name is None:
                continue
            var = V[name]
            arr = np.array(var.data, dtype=np.float64)
            for att in ("_FillValue", "missing_value"):
                if hasattr(var, att):
                    arr[arr == float(np.ravel(getattr(var, att))[0])] = np.nan
            dims = list(var.dimensions)
            sel = []
            for d in dims:
                if d.startswith("height_above_ground"):
                    levels = np.asarray(V[d].data, dtype=float)
                    i = np.where(np.isclose(levels, _LEVEL[v]))[0]
                    sel.append(int(i[0]) if len(i) else None)
                elif d in ("latitude", "longitude"):
                    sel.append(slice(None))
                else:
                    sel.append(0)
            if any(s is None for s in sel):
                continue
            field = arr[tuple(sel)]
            for a, ia in enumerate(ilat):
                for b, ib in enumerate(ilon):
                    if ia >= 0 and ib >= 0:
                        data[k, a, b] = field[ia, ib]
            if v == "dswrf":
                tdim = dims[0]
                bnd = _txt(getattr(V[tdim], "bounds", b""))
                if bnd and bnd in V:
                    units = _txt(V[tdim].units)
                    base = _utc(units.split("since", 1)[1].strip())
                    offset = (base - cycle).total_seconds() / 3600.0
                    b0, b1 = np.ravel(V[bnd].data)[:2]
                    t0, t1 = float(b0) + offset, float(b1) + offset
    return data, t0, t1


class ServerUnavailable(IOError):
    """HTTP 5xx, 429, timeout or connection refused: a problem of the server, not of the request."""


class CircuitBreaker:
    """Pauses all workers when the NCAR server stops answering.

    After `threshold` consecutive server failures, all wait `pause` (5 min, doubling up to 60 min) before trying
    again. This way an outage of the THREDDS server does not turn into thousands of requests marked as failed: the
    download just stops and resumes by itself when the server is back.
    """

    def __init__(self, threshold: int = 12, initial_pause_s: float = 300, max_pause_s: float = 3600):
        self.threshold, self.p0, self.pmax = threshold, initial_pause_s, max_pause_s
        self.lock = threading.Lock()
        self.consecutive = 0
        self.pause = initial_pause_s
        self.open_until = 0.0

    def wait(self) -> None:
        while True:
            with self.lock:
                left = self.open_until - time.time()
            if left <= 0:
                return
            time.sleep(min(left, 30))

    def failure(self, reason: str) -> None:
        with self.lock:
            self.consecutive += 1
            if self.consecutive >= self.threshold and time.time() >= self.open_until:
                self.open_until = time.time() + self.pause
                log.warning("GFS: NCAR server unavailable (%s); pausing for %.0f min before trying again",
                            reason[:80], self.pause / 60)
                self.pause = min(self.pause * 2, self.pmax)
                self.consecutive = 0

    def success(self) -> None:
        with self.lock:
            if self.pause > self.p0 and self.consecutive == 0:
                log.info("GFS: the NCAR server is answering again")
            self.consecutive = 0
            self.pause = self.p0


breaker = CircuitBreaker()


def fetch(server: str, cycle: pd.Timestamp, fh: int, bx: dict, timeout: int, retries: int,
          max_server_failures: int = 400):
    """Makes one NCSS request. Returns (status, data[6,4,4] or None, t0, t1).

    Errors of the request (invalid answer etc.) use up to `retries` attempts. Server outages do not use attempts:
    the circuit breaker pauses the download until the server is back.
    """
    url = file_url(server, cycle, fh)
    names = _alt_names.get(fh % 6) or variable_names(fh)
    wait_s = 5
    names_switched = False
    attempt = 0
    server_failures = 0
    while attempt < retries:
        breaker.wait()
        try:
            params = [("var", n) for n in names] + [
                ("north", f"{bx['north']:.3f}"), ("south", f"{bx['south']:.3f}"),
                ("west", f"{bx['west']:.3f}"), ("east", f"{bx['east']:.3f}"), ("accept", "netcdf3")]
            try:
                r = _session().get(url, params=params, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                raise ServerUnavailable(type(e).__name__) from e
            if r.status_code == 404:
                breaker.success()
                return ST_MISSING, None, np.nan, np.nan
            if r.status_code in (429, 500, 502, 503, 504):
                raise ServerUnavailable(f"HTTP {r.status_code}")
            if r.status_code == 400:
                breaker.success()
                if names_switched:
                    # even with the names read from the file itself: the file is unreadable on the server
                    log.debug("  GFS: %s f%03d unreadable on the server (HTTP 400); treated as missing", cycle, fh)
                    return ST_MISSING, None, np.nan, np.nan
                names_switched = True
                try:
                    file_names = _discover_names(url, timeout)
                except Exception as e:  # noqa: BLE001
                    log.debug("  GFS: %s f%03d without a readable catalogue (%s); treated as missing", cycle, fh, e)
                    return ST_MISSING, None, np.nan, np.nan
                if file_names == names:
                    log.debug("  GFS: %s f%03d unreadable on the server (HTTP 400); treated as missing", cycle, fh)
                    return ST_MISSING, None, np.nan, np.nan
                names = file_names
                continue
            r.raise_for_status()
            if not r.content.startswith(b"CDF"):
                raise IOError("the answer is not NetCDF")
            data, t0, t1 = read_nc(r.content, bx, cycle)
            breaker.success()
            if names_switched and names != variable_names(fh):
                with _names_lock:
                    if _alt_names.get(fh % 6) != names:
                        _alt_names[fh % 6] = names
                        log.info("  GFS: alternative variable names for f%03d: %s", fh, names[:2])
            return ST_OK, data, t0, t1
        except ServerUnavailable as e:
            breaker.failure(str(e))
            server_failures += 1
            if server_failures >= max_server_failures:
                log.debug("  GFS gave up on %s f%03d after %d server outages", cycle, fh, server_failures)
                return ST_ERROR, None, np.nan, np.nan
            time.sleep(wait_s)
            wait_s = min(wait_s * 2, 60)
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt >= retries:
                log.debug("  GFS failed %s f%03d: %s", cycle, fh, e)
                return ST_ERROR, None, np.nan, np.nan
            time.sleep(wait_s)
            wait_s = min(wait_s * 2, 120)
    return ST_ERROR, None, np.nan, np.nan


# ---------------------------------------------------------------------------
# Download (parallel and resumable)
# ---------------------------------------------------------------------------
def write_day(path: Path, rows: list, bx: dict) -> None:
    """rows: [(cycle, fh, status, data|None, t0, t1)]"""
    rows = sorted(rows, key=lambda x: (x[0], x[1]))
    n = len(rows)
    data = np.full((n, len(VARS), 4, 4), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        if row[3] is not None:
            data[i] = row[3]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            cycle=np.array([int(x[0].timestamp()) for x in rows], dtype=np.int64),
            fh=np.array([x[1] for x in rows], dtype=np.int16),
            status=np.array([x[2] for x in rows], dtype=np.int8),
            t0=np.array([x[4] for x in rows], dtype=np.float32),
            t1=np.array([x[5] for x in rows], dtype=np.float32),
            data=data, lats=np.asarray(bx["lats"], dtype=np.float32),
            lons=np.asarray(bx["lons"], dtype=np.float32))
        f.flush()
        os.fsync(f.fileno())  # the content is on disk before the swap (power failure)
    tmp.replace(path)


def _read_day(path: Path) -> list:
    with np.load(path) as z:
        cycle, fh, status = z["cycle"], z["fh"], z["status"]
        data, t0, t1 = z["data"], z["t0"], z["t1"]
    out = []
    for i in range(len(cycle)):
        st = int(status[i])
        out.append((pd.Timestamp(int(cycle[i]), unit="s", tz="UTC"), int(fh[i]), st,
                    data[i] if st == ST_OK else None, float(t0[i]), float(t1[i])))
    return out


def _same_box(z, bx: dict) -> bool:
    return (np.allclose(np.asarray(z["lats"], dtype=float), bx["lats"], atol=1e-4)
            and np.allclose(np.asarray(z["lons"], dtype=float) % 360.0, np.asarray(bx["lons"]) % 360.0, atol=1e-4))


def _contains_point(z, lat: float, lon: float) -> bool:
    la = np.asarray(z["lats"], dtype=float)
    lo = np.asarray(z["lons"], dtype=float) % 360.0
    return bool(la.min() <= lat <= la.max() and lo.min() <= lon % 360.0 <= lo.max())


def _done_keys(path: Path, redo_failures: bool, bx: Optional[dict] = None) -> set:
    """(cycle, fh) already resolved in the file of the day (ok or missing in the NCAR archive).
    If the file is from another box (the site point changed in config.yaml), nothing counts as done."""
    if not path.exists():
        return set()
    try:
        with np.load(path) as z:
            if bx is not None and not _same_box(z, bx):
                return set()
            cycle, fh, status = z["cycle"], z["fh"], z["status"]
        ok = status != ST_ERROR if redo_failures else np.ones(len(status), dtype=bool)
        return {(int(c), int(f)) for c, f, o in zip(cycle, fh, ok) if o}
    except Exception:  # noqa: BLE001
        return set()


def download(cfg: dict, dirs, sites: list, start=None, end=None, workers=None,
             redo_failures: bool = False, estimate_only: bool = False) -> None:
    g = cfg["gfs"]
    server = g["ncss_server"].rstrip("/")
    timeout, retries = int(g.get("timeout_s", 120)), int(g.get("retries", 6))
    n_workers = int(workers or g.get("workers", 8))
    boxes = {s["code"]: box(s["lat"], s["lon"]) for s in sites}
    plan = plan_requests(sites, g, start, end)

    pending: dict = {}
    for day, tasks in plan.items():
        codes_day = {code for v in tasks.values() for code in v}
        done = {code: _done_keys(day_file(dirs.gfs_dir(code), day), redo_failures, boxes[code])
                for code in codes_day}
        t = {}
        for (c, fh), codes in tasks.items():
            missing = [code for code in codes if (int(c.timestamp()), fh) not in done[code]]
            if missing:
                t[(c, fh)] = missing
        if t:
            pending[day] = t
    n_files = sum(len(t) for t in pending.values())
    n_req = sum(len(v) for t in pending.values() for v in t.values())
    log.info("GFS: %d days in the plan, %d with pending requests; %d GRIB files missing (%d NCSS requests) "
             "with %d workers", len(plan), len(pending), n_files, n_req, n_workers)
    if n_workers > 64:
        log.warning("GFS: %d workers were never tested (32 worked well). With too many requests the NCAR server "
                    "tends to answer 429/503 or to time out, and the download pauses for 5-60 min; if this shows "
                    "up in the log, set 'workers' in config.yaml back to 32.", n_workers)
    if n_req:
        # measured in 2026 on the 2019+ files (GFS v15): ~0.4 request/s with 8 workers and ~1.8 with 32; there is no
        # measurement above 32, so the estimate does not grow beyond that
        rate = min(0.055 * n_workers, 1.8)
        log.info("GFS: rough estimate: %.0f h at ~%.1f requests/s (depends on the load of the NCAR server)",
                 n_req / rate / 3600, rate)
    if estimate_only or not pending:
        return

    t_start = time.time()
    count = {"done": 0, "failures": 0}

    def task(c, fh, codes):
        res = {}
        for code in codes:  # in sequence: the 2nd site uses the file already open on the server
            res[code] = fetch(server, c, fh, boxes[code], timeout, retries)
        return c, fh, res

    def finish(day, futs):
        by_site: dict = {}
        for f in futs:
            c, fh, res = f.result()
            for code, (st, d, t0, t1) in res.items():
                by_site.setdefault(code, []).append((c, fh, st, d, t0, t1))
                count["done"] += 1
                count["failures"] += int(st == ST_ERROR)
        for code, rows in by_site.items():
            path = day_file(dirs.gfs_dir(code), day)
            old = []
            if path.exists():
                try:
                    with np.load(path) as z:
                        same = _same_box(z, boxes[code])
                    old = _read_day(path) if same else []
                except Exception as e:  # noqa: BLE001
                    log.warning("  GFS: %s unreadable (%s); it will be written again", path.name, e)
            if old:
                new = {(x[0], x[1]) for x in rows}
                rows = [x for x in old if (x[0], x[1]) not in new] + rows
            write_day(path, rows, boxes[code])
        elapsed = time.time() - t_start
        rate = count["done"] / max(elapsed, 1e-6)
        left = (n_req - count["done"]) / max(rate, 1e-6)
        log.info("GFS %s ok | %d/%d requests (%.1f%%) | %.2f requests/s | failures %d | ~%.1f h left",
                 day, count["done"], n_req, 100.0 * count["done"] / n_req, rate, count["failures"], left / 3600)

    window = max(2, n_workers // 8 + 2)
    days = list(pending.keys())
    in_flight: dict = {}
    ex = ThreadPoolExecutor(max_workers=n_workers)
    interrupted = False
    try:
        i = 0
        while i < len(days) or in_flight:
            while i < len(days) and len(in_flight) < window:
                day = days[i]
                in_flight[day] = [ex.submit(task, c, fh, codes) for (c, fh), codes in pending[day].items()]
                i += 1
            not_done = [f for fs in in_flight.values() for f in fs if not f.done()]
            if not_done:
                wait(not_done, return_when=FIRST_COMPLETED, timeout=60)
            for day in [d for d, fs in in_flight.items() if all(f.done() for f in fs)]:
                finish(day, in_flight.pop(day))
    except KeyboardInterrupt:
        interrupted = True
        log.warning("GFS: interrupted; the days already written are saved. Run again to continue.")
        raise
    finally:
        ex.shutdown(wait=not interrupted, cancel_futures=True)
    if count["failures"]:
        log.warning("GFS: %d requests failed after %d attempts; run again with --redo-failures",
                    count["failures"], retries)


# ---------------------------------------------------------------------------
# Processing: 3-h means and hourly interpolation
# ---------------------------------------------------------------------------
def bilinear_weights(lats, lons, lat, lon) -> np.ndarray:
    """Weights (4x4) of the bilinear interpolation of the point inside the box (decreasing lats)."""
    lon = lon % 360.0
    lons = np.asarray(lons, dtype=float) % 360.0
    lats = np.asarray(lats, dtype=float)
    W = np.zeros((4, 4))
    ia = int(np.clip(np.searchsorted(-lats, -lat) - 1, 0, 2))
    ib = int(np.clip(np.searchsorted(lons, lon) - 1, 0, 2))
    fa = float(np.clip((lats[ia] - lat) / (lats[ia] - lats[ia + 1]), 0, 1))
    fb = float(np.clip((lon - lons[ib]) / (lons[ib + 1] - lons[ib]), 0, 1))
    W[ia, ib] = (1 - fa) * (1 - fb)
    W[ia + 1, ib] = fa * (1 - fb)
    W[ia, ib + 1] = (1 - fa) * fb
    W[ia + 1, ib + 1] = fa * fb
    return W


def load_raw(site_dir: Path, lat: float, lon: float) -> pd.DataFrame:
    files = [a for a in sorted(site_dir.glob("*/*.npz")) if not a.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"no GFS raw files in {site_dir}; run 'python collect.py download --sources gfs'")
    parts = []
    outside = 0
    unreadable = 0
    for a in files:
        try:
            with np.load(a) as z:
                z = {k: z[k] for k in ("lats", "lons", "data", "cycle", "fh", "status", "t0", "t1")}
        except Exception:  # noqa: BLE001
            unreadable += 1
            continue
        if not _contains_point(z, lat, lon):
            outside += 1  # file of an old box (the site point changed): ignored
            continue
        W = bilinear_weights(z["lats"], z["lons"], lat, lon)
        d = z["data"].astype(np.float64)  # (n, 6, 4, 4)
        valid = np.isfinite(d)
        num = np.sum(np.where(valid, d, 0.0) * W, axis=(2, 3))
        den = np.sum(valid * W, axis=(2, 3))
        vals = np.where(den > 0.5, num / np.where(den > 0, den, 1.0), np.nan)
        df = pd.DataFrame(vals, columns=VARS)
        df["cycle"] = pd.to_datetime(z["cycle"], unit="s", utc=True)
        df["fh"] = z["fh"].astype(int)
        df["status"] = z["status"].astype(int)
        df["t0"] = z["t0"].astype(float)
        df["t1"] = z["t1"].astype(float)
        parts.append(df)
    if unreadable:
        log.warning("  GFS: %d unreadable daily file(s) of %s were ignored; run 'python collect.py download "
                    "--sources gfs' to download them again", unreadable, site_dir.name)
    if outside:
        log.warning("  GFS: %d daily file(s) of %s are from another box (did the site point change?) and were "
                    "ignored; run 'python collect.py download --sources gfs' to download them again",
                    outside, site_dir.name)
    if not parts:
        raise FileNotFoundError(f"no GFS raw file in {site_dir} covers the point ({lat:.4f}, {lon:.4f})")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["cycle", "fh"], keep="last").sort_values(["cycle", "fh"]).reset_index(drop=True)
    df.loc[df["status"] != ST_OK, VARS] = np.nan
    return df


def _default_width(fh: int) -> float:
    return 3.0 if fh % 6 == 3 else 6.0


def means_3h(df: pd.DataFrame, var: str, fhs: list) -> pd.DataFrame:
    """3-h means ending at each fh (cycle x fh), from the GFS windows: an fh with fh%6==3 holds the 3-h mean; an
    fh with fh%6==0 holds the 6-h mean, and mean[fh-3, fh] = 2*mean6[fh-6, fh] - mean3[fh-6, fh-3]."""
    base = df.set_index(["cycle", "fh"])
    vals = base[var].unstack("fh").reindex(columns=fhs)
    width = (base["t1"] - base["t0"]).round().unstack("fh").reindex(columns=fhs)
    out = pd.DataFrame(np.nan, index=vals.index, columns=fhs)
    for fh in fhs:
        w = width[fh].fillna(_default_width(fh))
        r3 = vals[fh].where(w == 3)
        if fh - 3 in fhs:
            prev = vals[fh - 3].where(width[fh - 3].fillna(_default_width(fh - 3)) == 3)
            r6 = (2.0 * vals[fh] - prev).where(w == 6)
        else:
            r6 = pd.Series(np.nan, index=vals.index)
        out[fh] = r3.where(w == 3, r6)
    return out


def _interp(x_target: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    if ok.sum() == 0:
        return np.full(x_target.shape, np.nan)
    if ok.sum() == 1:
        return np.full(x_target.shape, float(y[ok][0]))
    return np.interp(x_target, x[ok], y[ok])  # constant outside the range


def process(site: dict, cfg: dict, dirs, sky) -> pd.DataFrame:
    """Hourly table per cycle: cycle_utc, valid_utc (start of the target hour), lead_h and the variables.

    The target hours follow the local standard clock of the site (with a UTC+09:30 time zone they start at
    hh:30 UTC). lead_h = hours between the cycle and the END of the target hour (the hour [c+5h, c+6h) has
    lead_h = 6).
    """
    from .aggregation import tz_fraction_h

    frac = tz_fraction_h(site["tz_lst"])
    mode = cfg["gfs"].get("ghi_interpolation", "k_linear")
    df = load_raw(dirs.gfs_dir(site["code"]), site["lat"], site["lon"])
    fhs = sorted(int(x) for x in df["fh"].unique())
    fh_arr = np.array(fhs, dtype=float)
    m_ghi = means_3h(df, "dswrf", fhs).clip(lower=0)
    m_tcc = means_3h(df, "tcc", fhs).clip(0, 100)
    base = df.set_index(["cycle", "fh"])
    inst = {v: base[v].unstack("fh").reindex(columns=fhs) for v in ("t2m", "rh2m", "u10", "v10")}

    parts = []
    for c in m_ghi.index:
        g3 = m_ghi.loc[c].to_numpy(dtype=float)
        t2 = inst["t2m"].loc[c].to_numpy(dtype=float)
        has = np.isfinite(g3) | np.isfinite(t2)
        if not has.any():
            continue
        # starts of the target hours (h after the cycle), with the whole hour covered by the data
        hh = np.arange(3.0 + frac, fh_arr[has].max() - 1.0 + 1e-9, 1.0)
        if hh.size == 0:
            continue
        mm = hh + 0.5
        start_h = c + pd.to_timedelta(hh, unit="h")
        cs_1h = sky.mean(start_h, start_h + pd.Timedelta(hours=1))
        start3 = c + pd.to_timedelta(fh_arr - 3, unit="h")
        cs_3h = sky.mean(start3, start3 + pd.Timedelta(hours=3))
        k3 = np.where(cs_3h >= 20.0, g3 / np.maximum(cs_3h, 1e-6), np.nan)
        k3 = np.clip(k3, 0.0, 1.5)
        if mode == "k_constant":
            idx = np.clip(np.searchsorted(fh_arr, hh, side="right"), 0, len(fh_arr) - 1)
            k_h = k3[idx]
            k_h = np.where(np.isfinite(k_h), k_h, _interp(mm, fh_arr - 1.5, k3))
        else:
            k_h = _interp(mm, fh_arr - 1.5, k3)
        day = cs_1h >= 1.0
        rec = {
            "cycle_utc": c, "valid_utc": start_h, "lead_h": (hh + 1.0).astype(np.float32),
            "ghi_nwp": np.where(day, k_h * cs_1h, 0.0), "ghi_cs": cs_1h,
            "k_nwp": np.where(day, k_h, 0.0),
            "tcc": _interp(mm, fh_arr - 1.5, m_tcc.loc[c].to_numpy(dtype=float)) / 100.0,
        }
        for v in ("t2m", "rh2m", "u10", "v10"):
            rec[v] = _interp(mm, fh_arr, inst[v].loc[c].to_numpy(dtype=float))
        parts.append(pd.DataFrame(rec))
    if not parts:
        raise RuntimeError(f"GFS of {site['code']}: no cycle with data")
    out = pd.concat(parts, ignore_index=True)
    out["t2m"] = out["t2m"] - 273.15
    out["rh2m"] = out["rh2m"].clip(0, 100)
    out["tcc"] = out["tcc"].clip(0, 1)
    out["t2m_x_rh2m"] = out["t2m"] * out["rh2m"]
    num = ["ghi_nwp", "ghi_cs", "k_nwp", "tcc", "t2m", "rh2m", "u10", "v10", "t2m_x_rh2m"]
    out[num] = out[num].astype("float32")
    return out


def coverage(site_dir: Path, lat: Optional[float] = None, lon: Optional[float] = None) -> dict:
    st = []
    for a in sorted(site_dir.glob("*/*.npz")):
        if a.name.endswith(".tmp.npz"):
            continue
        try:
            with np.load(a) as z:
                if lat is not None and lon is not None and not _contains_point(z, lat, lon):
                    continue
                st.append(z["status"])
        except Exception:  # noqa: BLE001
            continue
    if not st:
        return {"days": 0, "files": 0, "ok": 0, "missing_in_archive": 0, "failures": 0}
    s = np.concatenate(st)
    return {"days": len(st), "files": int(s.size), "ok": int((s == ST_OK).sum()),
            "missing_in_archive": int((s == ST_MISSING).sum()), "failures": int((s == ST_ERROR).sum())}
