"""Builds, for each site, the clean hourly series, the daily QC, the hourly GFS and the report."""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from . import gfs as gfs_mod
from . import qc
from .nwp_selection import day_ahead_inputs
from .solar import ClearSky, clearsky_poa, estimate_lag, hourly_attributes, reference_orientation
from .sources import ons, pvdaq

log = logging.getLogger("collection")

SOURCES = {"ons": ons, "pvdaq": pvdaq}


def _period_utc(site):
    start = pd.Timestamp(site["start"]).tz_localize(site["tz_lst"]).tz_convert("UTC")
    end = (pd.Timestamp(site["end"]) + pd.Timedelta(days=1)).tz_localize(site["tz_lst"]).tz_convert("UTC")
    return start, end


def _site_qc(cfg_qc: dict, site: dict) -> dict:
    """QC parameters of the site: the 'qc' section of config.yaml with the settings of the 'qc' key of the site
    itself on top (e.g. PIR turns off the removal of clipping). Nested dictionaries are merged."""
    def merge(base: dict, extra: dict) -> dict:
        out = dict(base)
        for k, v in (extra or {}).items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(cfg_qc, site.get("qc") or {})


def _save(df: pd.DataFrame, base_path, csv: bool = True) -> None:
    df.to_parquet(base_path.with_suffix(".parquet"), index=False)
    if csv:
        df.to_csv(base_path.with_suffix(".csv"), index=False, date_format="%Y-%m-%d %H:%M:%S%z")


def process_site(site: dict, cfg: dict, dirs, with_gfs: bool = True) -> dict:
    code = site["code"]
    log.info("== Processing %s (%s) ==", code, site["name"])
    site = dict(site)
    cfg_qc = _site_qc(cfg["qc"], site)
    if site.get("qc"):
        log.info("  %s: QC settings of this site only: %s", code, site["qc"])
    start, end = _period_utc(site)
    sky = ClearSky(site, start, end)

    def attrs_fn(hours, s=site, c=sky):
        return hourly_attributes(s, hours, c)

    mod = SOURCES[site["source"]]
    h, meta = mod.hourly(site, cfg, dirs, attrs_fn)
    if (abs(meta.get("lat", site["lat"]) - site["lat"]) > 1e-6) or (abs(meta.get("lon", site["lon"]) - site["lon"]) > 1e-6):
        log.info("  site coordinates updated to (%.5f, %.5f)", meta["lat"], meta["lon"])
        site["lat"], site["lon"] = meta["lat"], meta["lon"]
        sky = ClearSky(site, start, end)
    folder = dirs.processed_dir(code)

    attrs = hourly_attributes(site, h.index, sky)
    h = h.join(attrs)
    h["daytime"] = h["zenith"] < cfg_qc["max_zenith_deg"]
    # physically impossible values become missing; small negative values become 0
    h.loc[h["y"] > 1.2, ["y", "p_kw"]] = np.nan
    h.loc[h["y"] < 0, ["y", "p_kw"]] = 0.0

    lag = estimate_lag(h["y"].where(h["daytime"]), h["ghi_cs"], site["tz_lst"], "month")
    lag.to_csv(folder / "tz_check_monthly.csv", index=False, date_format="%Y-%m-%d")
    med = float(lag["lag_h"].median()) if not lag.empty else float("nan")
    bad = lag[(lag["lag_h"].abs() > 0.5)] if not lag.empty else lag
    if not np.isnan(med) and abs(med) > 0.5:
        log.warning("  %s: the power is shifted by ~%.2f h relative to the sun; check 'tz_data' and "
                    "'interval_label' in config.yaml", code, med)

    t_qc = qc.daily_qc(h, site, cfg_qc)
    t_qc.to_csv(folder / "daily_qc.csv", index=False, date_format="%Y-%m-%d")
    # monthly ceiling (p99 of y in the daytime hours, relative to the p99 of the clear-sky irradiance on the module
    # plane in the same month): shows drops of the available capacity that last for months.
    # Reference = 90th percentile of this ratio over the months.
    yd = h.loc[h["daytime"], "y"]
    month_lst = yd.index.tz_convert(site["tz_lst"]).tz_localize(None).to_period("M")
    ceil_m = yd.groupby(month_lst).quantile(0.99).rename("y_p99").to_frame()
    ceil_m["y_max"] = yd.groupby(month_lst).max()
    tilt_ref, az_ref = reference_orientation(site, meta)
    poa = clearsky_poa(site, yd.index, tilt_ref, az_ref)
    ceil_m["poa_cs_p99"] = poa.groupby(month_lst).quantile(0.99)
    ratio = ceil_m["y_p99"] / ceil_m["poa_cs_p99"].where(ceil_m["poa_cs_p99"] > 0)
    ref_ratio = ratio.quantile(0.9)
    ceil_m["relative_ceiling"] = ratio / ref_ratio if ref_ratio and np.isfinite(ref_ratio) else np.nan
    ceil_m = ceil_m.round(4)
    ceil_m.index = ceil_m.index.astype(str)
    ceil_m.rename_axis("month").reset_index().to_csv(folder / "ceiling_check_monthly.csv", index=False)
    low_months = ceil_m.loc[ceil_m["relative_ceiling"] < 0.8, "relative_ceiling"]
    lst = h.index.tz_convert(site["tz_lst"])
    h["date_lst"] = pd.to_datetime(lst.date)
    h = h.join(t_qc.set_index("date_lst")["keep"].rename("keep_day"), on="date_lst")
    h["keep_day"] = h["keep_day"].fillna(False).astype(bool)
    h["time_lst"] = lst.tz_localize(None)
    h["hour_lst"] = lst.hour.astype("int16")
    h["day_of_year"] = lst.dayofyear.astype("int16")
    h["month"] = lst.month.astype("int16")
    h.index.name = "time_utc"
    out = h.reset_index()
    order = ["time_utc", "time_lst", "date_lst", "hour_lst", "day_of_year", "month", "y", "p_kw", "capacity_kw",
             "availability", "n_units", "constrained", "zenith", "cos_zenith", "ghi_cs", "daytime", "keep_day"]
    out = out[[c for c in order if c in out.columns]]
    _save(out, folder / "hourly_power")
    if isinstance(meta.get("units_table"), pd.DataFrame):
        meta["units_table"].to_csv(folder / "units.csv", index=False)
    if isinstance(meta.get("ons_registry_composition"), pd.DataFrame):
        meta["ons_registry_composition"].to_csv(folder / "ons_composition.csv", index=False)

    res_qc = qc.qc_summary(t_qc)
    valid = out.loc[out["daytime"] & out["y"].notna(), "time_utc"]
    summary = {
        "site": code, "name": site["name"], "source": site["source"],
        "lat": round(float(site["lat"]), 5), "lon": round(float(site["lon"]), 5),
        "koppen": site.get("koppen"), "tz_lst": site["tz_lst"],
        "period": f"{site['start']} to {site['end']}",
        "pnom_kw": meta["pnom_kw"], "pnom_unit": meta.get("pnom_unit"),
        "n_units": meta.get("n_units"),
        "first_valid_hour_utc": str(valid.min()) if len(valid) else None,
        "last_valid_hour_utc": str(valid.max()) if len(valid) else None,
        "daytime_hours": int(out["daytime"].sum()),
        "pct_daytime_hours_with_data": round(100.0 * out.loc[out["daytime"], "y"].notna().mean(), 2),
        "y_p999_daytime": round(float(out.loc[out["daytime"], "y"].quantile(0.999)), 4),
        "median_lag_h": round(med, 3) if not np.isnan(med) else None,
        "months_lag_above_0p5h": int(len(bad)),
        "monthly_ceiling_p99_min_max": (round(float(ceil_m["y_p99"].min()), 3), round(float(ceil_m["y_p99"].max()), 3))
        if len(ceil_m) else None,
        "ref_orientation": f"{tilt_ref:.0f}° / azimuth {az_ref:.0f}°",
        "months_ceiling_below_80pct": [f"{m} ({v:.2f})" for m, v in low_months.items()],
        **{f"qc_{k}": v for k, v in res_qc.items()},
        "qc_remove_clipping": bool(cfg_qc["plateau"].get("remove_clipping", True)),
        "qc_remove_curtailment": bool(cfg_qc["plateau"].get("remove_curtailment", True)),
    }
    if site.get("qc"):
        summary["qc_site_overrides"] = site["qc"]
    for k in ("p_max_observed_kw", "sum_effective_power_mw", "n_plants_ons_registry", "id_ons", "ons_name",
              "installed_capacity_mw_min_max", "mean_daytime_fleet_availability", "ons_constraint_period",
              "pct_generating_hours_constrained", "system_id", "power_channels"):
        if k in meta:
            summary[k] = meta[k]

    if with_gfs:
        try:
            log.info("  processing the GFS of %s", code)
            g = gfs_mod.process(site, cfg, dirs, sky)
            g.to_parquet(folder / "gfs_hourly.parquet", index=False)
            da = day_ahead_inputs(g, site["tz_lst"], latency_h=cfg["gfs"].get("latency_h", 5))
            da.to_parquet(folder / "gfs_day_ahead.parquet", index=False)
            cov = gfs_mod.coverage(dirs.gfs_dir(code), site["lat"], site["lon"])
            summary.update({f"gfs_{k}": v for k, v in cov.items()})
            summary["gfs_cycles"] = int(g["cycle_utc"].nunique())
            summary["gfs_pct_ghi_missing"] = round(100.0 * g["ghi_nwp"].isna().mean(), 3)
            log.info("  GFS %s: %d cycles, %d rows", code, summary["gfs_cycles"], len(g))
        except FileNotFoundError as e:
            log.warning("  GFS of %s not downloaded yet (%s)", code, e)
            summary["gfs_days"] = 0
    with open(folder / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log.info("  %s: Pnom = %s kW | %.1f%% of the daytime hours with data | %s%% of the days removed by the QC",
             code, summary["pnom_kw"], summary["pct_daytime_hours_with_data"], summary.get("qc_pct_removed"))
    return summary


def write_report(summaries: list, dirs) -> None:
    if not summaries:
        return
    tab = pd.DataFrame(summaries)
    tab.to_csv(dirs.processed / "sites_summary.csv", index=False)
    L = []
    L.append("# Data collection report\n")
    L.append(f"Generated on {datetime.now():%Y-%m-%d %H:%M}.\n")
    L.append("| Site | Location (lat, lon) | Köppen | System | Pnom | Period | Days removed by the QC |")
    L.append("|---|---|---|---|---|---|---|")
    for r in summaries:
        system = r.get("ons_name") or r["name"]
        if (r.get("n_units") or 0) > 1:
            system += f" — {r['n_units']} units"
        pn = r["pnom_kw"]
        pn_txt = f"{pn / 1000:.1f} MW" if pn >= 10000 else f"{pn:.1f} kW"
        L.append(f"| {r['site']} | {r['lat']:.4f}, {r['lon']:.4f} | {r.get('koppen')} | {system} | "
                 f"{pn_txt} ({r.get('pnom_unit')}) | {r['period']} | {r.get('qc_pct_removed', '—')}% |")
    L.append("")
    for r in summaries:
        L.append(f"## {r['site']} — {r['name']}\n")
        L.append(f"- Daytime hours with data: {r['pct_daytime_hours_with_data']}% "
                 f"(first {r['first_valid_hour_utc']}, last {r['last_valid_hour_utc']} UTC)")
        L.append(f"- 99.9th percentile of y in the daytime hours: {r['y_p999_daytime']} (physical limit)")
        kept = lambda key: "" if r.get(key, True) else ", kept"  # noqa: E731
        L.append(f"- QC: {r.get('qc_days_removed')} of {r.get('qc_days')} days removed "
                 f"(missing {r.get('qc_pct_missing')}%, zero output {r.get('qc_pct_zero_output')}%, "
                 f"curtailment {r.get('qc_pct_curtailment')}%{kept('qc_remove_curtailment')}, "
                 f"clipping {r.get('qc_pct_clipping')}%{kept('qc_remove_clipping')})")
        if r.get("qc_site_overrides"):
            L.append(f"- QC settings of this site only (config.yaml): {r['qc_site_overrides']}")
        d = r.get("median_lag_h")
        L.append(f"- Time zone check: median lag {d} h; months with |lag| > 0.5 h: {r.get('months_lag_above_0p5h')}")
        if r.get("monthly_ceiling_p99_min_max"):
            low = r.get("months_ceiling_below_80pct") or []
            L.append(f"- Monthly ceiling (p99 of y in the daytime hours): from {r['monthly_ceiling_p99_min_max'][0]} "
                     f"to {r['monthly_ceiling_p99_min_max'][1]}; months with a ceiling < 80% of the usual (after "
                     f"discounting the clear sky of the month on the plane {r.get('ref_orientation')}): "
                     + (f"{len(low)} — {', '.join(low[:24])}" + (" ..." if len(low) > 24 else "")
                        if low else "none")
                     + " (long drops indicate unavailable capacity; see ceiling_check_monthly.csv)")
        if r.get("gfs_days"):
            L.append(f"- GFS: {r['gfs_cycles']} cycles; files ok {r['gfs_ok']}, missing in the NCAR archive "
                     f"{r['gfs_missing_in_archive']}, failures {r['gfs_failures']}; GHI missing "
                     f"{r['gfs_pct_ghi_missing']}%")
        else:
            L.append("- GFS: not downloaded/processed yet")
        for k in ("p_max_observed_kw", "sum_effective_power_mw", "n_plants_ons_registry",
                  "installed_capacity_mw_min_max", "mean_daytime_fleet_availability", "ons_constraint_period",
                  "pct_generating_hours_constrained", "qc_pct_days_ons_constraint", "system_id", "power_channels"):
            if r.get(k) is not None:
                L.append(f"- {k}: {r[k]}")
        L.append("")
    (dirs.processed / "collection_report.md").write_text("\n".join(L), encoding="utf-8")
    log.info("Report: %s", dirs.processed / "collection_report.md")
