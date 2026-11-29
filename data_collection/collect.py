#!/usr/bin/env python3
"""Data collection for the PHACT experiments: plant power (GEO from PVDAQ, PIR from the ONS) and archived GFS
forecasts (NSF NCAR GDEX).

Usage (from this folder; paths in config.yaml are relative to it):
    python collect.py check                    # tests the access to all sources (1-2 min)
    python collect.py download                  # power of all sites in config.yaml, then the GFS
    python collect.py download --sources gfs    # GFS only: long (days); can be stopped and resumed
    python collect.py process                   # writes ../data/processed/<SITE>/...
    python collect.py status                    # what has been downloaded
    python collect.py all                       # downloads and processes everything (power first, GFS after)

Power sources (field 'source' of each site in config.yaml): pvdaq (GEO) and ons (PIR). The 'gfs' source serves all
sites.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the collection package sits next to this file

from collection import __version__  # noqa: E402
from collection import gfs as gfs_mod  # noqa: E402
from collection.processing import SOURCES, process_site, write_report  # noqa: E402
from collection.util import load_config, make_dirs, setup_logging  # noqa: E402

log = logging.getLogger("collection")


def apply_coordinates(cfg, D) -> None:
    """Sites whose point is defined by the data (e.g. the collector substation of an ONS complex) write
    raw/<SITE>/coordinates.json; the GFS and the processing use that point."""
    for code, s in cfg["sites"].items():
        path = D.raw / code / "coordinates.json"
        if path.exists():
            try:
                c = json.loads(path.read_text(encoding="utf-8"))
                if c.get("id_ons") and str(c["id_ons"]) != str(s.get("id_ons", "")).strip():
                    log.info("%s: %s belongs to another plant (%s); the point of config.yaml is used", code,
                             path.name, c["id_ons"])
                    continue
                if (round(s["lat"], 4), round(s["lon"], 4)) != (round(c["lat"], 4), round(c["lon"], 4)):
                    log.info("%s: site point = (%.4f, %.4f), from %s", code, c["lat"], c["lon"], path.name)
                s["lat"], s["lon"] = float(c["lat"]), float(c["lon"])
            except Exception as e:  # noqa: BLE001
                log.warning("%s: could not read %s: %s", code, path, e)


def _sites(cfg, codes):
    all_sites = cfg["sites"]
    codes = codes or list(all_sites)
    unknown = [c for c in codes if c not in all_sites]
    if unknown:
        sys.exit(f"unknown site(s): {unknown}; use {list(all_sites)}")
    return [all_sites[c] for c in codes]


def cmd_download(cfg, D, args):
    selected = _sites(cfg, args.sites)
    sources = args.sources or sorted({s["source"] for s in selected}) + ["gfs"]
    errors = []
    for s in selected:
        f, code = s["source"], s["code"]
        if f not in sources:
            continue
        log.info("== Downloading %s (%s) ==", f.upper(), code)
        try:
            if f == "ons":
                SOURCES[f].download(s, cfg, D, capacity_factor=args.ons_capacity_factor)
            else:
                SOURCES[f].download(s, cfg, D)
        except Exception as e:  # noqa: BLE001
            log.exception("  failure in %s (%s): %s", f, code, e)
            errors.append(code)
    if "gfs" in sources:
        log.info("== Downloading GFS 0.25° (NSF NCAR GDEX d084001) ==")
        try:
            gfs_mod.download(cfg, D, _sites(cfg, args.sites), start=args.gfs_start, end=args.gfs_end,
                             workers=args.workers, redo_failures=args.redo_failures, estimate_only=args.estimate)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            log.error("  failure in the GFS: %s", e)
            errors.append("gfs")
    if errors:
        log.error("Finished with failures in: %s (see %s)", ", ".join(errors), D.logs / "collection.log")
        return 1
    log.info("Downloads finished.")
    return 0


def cmd_process(cfg, D, args):
    summaries = []
    errors = []
    for s in _sites(cfg, args.sites):
        try:
            summaries.append(process_site(s, cfg, D, with_gfs=not args.no_gfs))
        except Exception as e:  # noqa: BLE001
            log.exception("  failed to process %s: %s", s["code"], e)
            errors.append(s["code"])
    # adds the previous summaries of the sites not processed now
    done = {r["site"] for r in summaries}
    for code in cfg["sites"]:
        path = D.processed / code / "summary.json"
        if code not in done and path.exists():
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
    order = list(cfg["sites"])
    summaries.sort(key=lambda r: order.index(r["site"]))
    write_report(summaries, D)
    return 1 if errors else 0


def cmd_status(cfg, D, args):
    print(f"Data folder: {D.root}")
    for s in _sites(cfg, args.sites):
        code = s["code"]
        folder = D.raw_dir(code)
        files = [a for a in sorted(folder.iterdir()) if a.is_file()]
        size = sum(a.stat().st_size for a in files) / 1e6
        print(f"\n{code} ({s['source']}): {len(files)} raw file(s), {size:.0f} MB")
        for a in files:
            print(f"   {a.name:55s} {a.stat().st_size / 1e6:10.1f} MB")
        plan = gfs_mod.plan_requests([s], cfg["gfs"])
        cov = gfs_mod.coverage(D.gfs_dir(code), s["lat"], s["lon"])
        print(f"   GFS: {cov['days']} of {len(plan)} days written; files ok {cov.get('ok', 0)}, "
              f"missing {cov.get('missing_in_archive', 0)}, failures {cov.get('failures', 0)}")
        proc = D.processed / code
        if (proc / "hourly_power.parquet").exists():
            print(f"   processed: {', '.join(sorted(p.name for p in proc.iterdir()))}")
    return 0


def cmd_check(cfg, D, args):
    """Tests the access to each source used in config.yaml (a few seconds each)."""
    import numpy as np
    import pandas as pd

    from collection.util import new_session

    sess = new_session()
    results = []

    def test(name, fn):
        t0 = time.time()
        try:
            info = fn()
            results.append((name, "OK", f"{time.time() - t0:.1f} s", info))
        except Exception as e:  # noqa: BLE001
            results.append((name, "FAILED", f"{time.time() - t0:.1f} s", str(e)[:300]))

    seen = set()
    for s in _sites(cfg, args.sites):
        mod = SOURCES[s["source"]]
        key = (s["source"], s.get("id_ons"), s.get("system_id"))
        if key in seen or not hasattr(mod, "check"):
            continue
        seen.add(key)
        test(f"{s['source']} ({s['code']})", lambda m=mod, st=s: m.check(st, cfg, sess))

    def t_gfs():
        s = _sites(cfg, args.sites)[0]
        bx = gfs_mod.box(s["lat"], s["lon"])
        c = pd.Timestamp("2023-03-10 12:00", tz="UTC")
        url = gfs_mod.file_url(cfg["gfs"]["ncss_server"].rstrip("/"), c, 15)
        params = [("var", n) for n in gfs_mod.variable_names(15)] + [
            ("north", f"{bx['north']:.3f}"), ("south", f"{bx['south']:.3f}"),
            ("west", f"{bx['west']:.3f}"), ("east", f"{bx['east']:.3f}"), ("accept", "netcdf3")]
        r = sess.get(url, params=params, timeout=90)
        if r.status_code >= 500:
            raise IOError(f"HTTP {r.status_code}: the NCAR THREDDS server is down at the moment "
                          "(the GFS download waits for it to come back by itself)")
        r.raise_for_status()
        d, t0, t1 = gfs_mod.read_nc(r.content, bx, c)
        return f"4x4 box ok, mean T2m {np.nanmean(d[2]) - 273.15:.1f} °C, averaging window [{t0:.0f}, {t1:.0f}] h"

    log.info("Testing the access to the sources...")
    test("NCAR GDEX THREDDS (GFS)", t_gfs)
    for name, st, dt, info in results:
        (log.info if st == "OK" else log.warning)("  [%s] %s (%s): %s", st, name, dt, info)
    return 0 if all(r[1] == "OK" for r in results) else 1


def _prepare_windows_console():
    """On Windows: prevents automatic sleep while the collection runs and turns off the 'quick edit mode' of the
    console (a click in the window would pause the program until Enter is pressed). Applies only to this
    process/window; nothing is changed in the system settings."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        h = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, (mode.value | 0x0080) & ~0x0040)  # EXTENDED_FLAGS, without QUICK_EDIT
        log.info("Windows: automatic sleep blocked while the collection runs")
    except Exception as e:  # noqa: BLE001
        log.debug("could not adjust the console: %s", e)


def cmd_all(cfg, D, args):
    rc = 0
    args.sources = sorted({s["source"] for s in _sites(cfg, args.sites)})
    rc |= cmd_download(cfg, D, args)
    apply_coordinates(cfg, D)
    args.no_gfs = True
    rc |= cmd_process(cfg, D, args)
    if args.power_only:
        log.info("Power series ready (--power-only: run 'python collect.py download --sources gfs' and "
                 "'python collect.py process' for the GFS).")
        return rc
    log.info("Power series ready. Starting the GFS (long step; can be stopped with Ctrl+C and resumed).")
    args.sources = ["gfs"]
    rc |= cmd_download(cfg, D, args)
    args.no_gfs = False
    rc |= cmd_process(cfg, D, args)
    return rc


def main(argv=None):
    p = argparse.ArgumentParser(description="Data collection for the PHACT experiments")
    p.add_argument("--config", default=None, help="path of config.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--sites", nargs="+", help="codes of config.yaml, e.g. GEO PIR (default: all)")

    sp = sub.add_parser("check", help="tests the access to the sources")
    common(sp)
    sp = sub.add_parser("download", help="downloads the raw data")
    common(sp)
    sp.add_argument("--sources", nargs="+", choices=sorted(SOURCES) + ["gfs"])
    sp.add_argument("--ons-capacity-factor", action="store_true",
                    help="also filters the ONS 'Fator de Capacidade' dataset (~1.2 GB streamed)")
    sp.add_argument("--gfs-start", help="YYYY-MM-DD (for tests only)")
    sp.add_argument("--gfs-end", help="YYYY-MM-DD (for tests only)")
    sp.add_argument("--workers", type=int, help="simultaneous requests to the GFS server (default: config.yaml)")
    sp.add_argument("--redo-failures", action="store_true", help="redoes the GFS days with failed requests")
    sp.add_argument("--estimate", action="store_true", help="only shows how many GFS requests are missing")
    sp = sub.add_parser("process", help="writes the hourly series, the QC and the report")
    common(sp)
    sp.add_argument("--no-gfs", action="store_true")
    sp = sub.add_parser("status", help="shows what has been downloaded")
    common(sp)
    sp = sub.add_parser("all", help="downloads and processes everything (power first, GFS after)")
    common(sp)
    sp.add_argument("--power-only", action="store_true", help="downloads and processes the power only (no GFS)")
    sp.add_argument("--ons-capacity-factor", action="store_true")
    sp.add_argument("--workers", type=int)
    a = p.parse_args(argv)
    for k, v in {"sites": None, "ons_capacity_factor": False, "gfs_start": None, "gfs_end": None,
                 "workers": None, "redo_failures": False, "estimate": False, "no_gfs": False,
                 "sources": None, "power_only": False}.items():
        if not hasattr(a, k):
            setattr(a, k, v)

    cfg = load_config(a.config)
    D = make_dirs(cfg)
    setup_logging(D.logs, a.verbose)
    log.info("collection v%s | data in %s | sites: %s", __version__, D.root, ", ".join(cfg["sites"]))
    apply_coordinates(cfg, D)
    if a.cmd in ("download", "all"):
        _prepare_windows_console()
    cmds = {"download": cmd_download, "process": cmd_process, "status": cmd_status, "check": cmd_check,
            "all": cmd_all}
    try:
        return cmds[a.cmd](cfg, D, a)
    except KeyboardInterrupt:
        log.warning("Interrupted. Run the same command again to continue from where it stopped.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
