"""PIR: photovoltaic plant complex of the ONS (Brazilian grid operator), verified hourly generation.

Site: PIR = Conj. Pirapora 2 (MG, Brazil). The ONS files hold all the plants of the country, so a file already
downloaded in the folder of another ONS site is copied instead of being downloaded again.

Sources: ONS Dados Abertos (CC-BY 4.0)
  'Geração por Usina em Base Horária' (generation per plant, hourly)  https://dados.ons.org.br/dataset/geracao-usina-2
      yearly files up to 2021 and monthly files from 2022 on, in Parquet (smaller) or CSV; val_geracao in MWmed
      (hourly mean in MW); din_instante in Brasília time, with daylight saving time while it existed (up to
      16 Feb 2019): hence tz_data = America/Sao_Paulo.
  'Restrição de operação por constrained-off de usinas fotovoltaicas, detalhamento por usina' (curtailment by the
      operator, per plant)  https://dados.ons.org.br/dataset/restricao_coff_fotovoltaica_detail  (from Apr 2024 on)
      one row per plant and half hour; flg_geracaorestrita = 1 when the generation was limited by the ONS. The
      hours with some limited half hour in some plant of the complex leave the series (y = NaN) and are marked in
      the column 'constrained'.
"""

from __future__ import annotations

import json
import logging
import re
import shutil

import numpy as np
import pandas as pd

from ..util import download_file, new_session

log = logging.getLogger("collection")

BASE = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/"
URL_GENERATION = BASE + "geracao_usina_2_ho/{name}"
URL_CAPACITY = BASE + "capacidade-geracao/CAPACIDADE_GERACAO.csv"
URL_CAPACITY_FACTOR = BASE + "fator_capacidade_2_di/{name}"
URL_COFF = BASE + "restricao_coff_fotovoltaica_detail_tm/{name}"
COFF_START = pd.Timestamp("2024-04-01")  # first published month of the per-plant detail
COFF_COLS = ["din_instante", "id_ons", "nom_usina", "id_ons_conjuntousina", "nom_conjuntousina",
             "flg_geracaorestrita", "val_geracaoverificada", "val_geracaoestimada"]


def _coff_names(site: dict, ext: str = "parquet") -> list:
    start = max(pd.Timestamp(site["start"]).replace(day=1), COFF_START)
    end = pd.Timestamp(site["end"])
    if start > end:
        return []
    return [f"RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_{p.year}_{p.month:02d}.{ext}"
            for p in pd.period_range(start, end, freq="M")]


def _generation_names(site: dict, ext: str = "parquet") -> list:
    start, end = pd.Timestamp(site["start"]), pd.Timestamp(site["end"])
    names = []
    for year in range(start.year, end.year + 1):
        if year <= 2021:
            names.append(f"GERACAO_USINA-2_{year}.{ext}")
        else:
            for month in range(1, 13):
                m0 = pd.Timestamp(year=year, month=month, day=1)
                if start.replace(day=1) <= m0 <= end:
                    names.append(f"GERACAO_USINA-2_{year}_{month:02d}.{ext}")
    return names


def _copy_from_other_site(name: str, folder) -> None:
    """If `name` is not in the folder of the site but was already downloaded in the folder of another ONS site
    (raw/<OTHER>/), copies it from there: the ONS files are the same for all plants."""
    dest = folder / name
    if dest.exists():
        return
    for other in sorted(folder.parent.glob(f"*/{name}")):
        if other.parent == folder or other.parent.name == "gfs" or not other.is_file():
            continue
        tmp = dest.with_name(dest.name + ".part")
        try:
            shutil.copy2(other, tmp)
            tmp.replace(dest)
        except OSError as e:
            log.warning("  could not copy %s from raw/%s (%s); downloading it", name, other.parent.name, e)
            tmp.unlink(missing_ok=True)
            return
        log.info("  copied from raw/%s: %s", other.parent.name, name)
        return


def download(site: dict, cfg: dict, dirs, capacity_factor: bool = False, **_) -> None:
    sess = new_session()
    folder = dirs.raw_dir(site["code"])
    for name in _generation_names(site, "parquet"):
        dest = folder / name
        _copy_from_other_site(name, folder)
        try:
            download_file(URL_GENERATION.format(name=name), dest, session=sess, description=f"ONS {name}")
        except Exception as e:  # noqa: BLE001
            log.warning("  parquet unavailable (%s); trying CSV", e)
            name_csv = name.replace(".parquet", ".csv")
            download_file(URL_GENERATION.format(name=name_csv), folder / name_csv, session=sess,
                          description=f"ONS {name_csv}")
    download_file(URL_CAPACITY, folder / "CAPACIDADE_GERACAO.csv", session=sess,
                  description="ONS installed capacity (plant registry)")
    if site.get("ons_constraint", True):
        for name in _coff_names(site, "parquet"):
            _copy_from_other_site(name, folder)
            try:
                download_file(URL_COFF.format(name=name), folder / name, session=sess, description=f"ONS {name}")
            except Exception as e:  # noqa: BLE001
                log.warning("  parquet unavailable (%s); trying CSV", e)
                name_csv = name.replace(".parquet", ".csv")
                download_file(URL_COFF.format(name=name_csv), folder / name_csv, session=sess,
                              description=f"ONS {name_csv}")
    if capacity_factor:
        _download_capacity_factor_filtered(site, folder, sess)
    _ons_coordinates(site, folder, sess)


def _ons_coordinates(site: dict, folder, sess) -> None:
    """Writes raw/<SITE>/coordinates.json with the collector substation of the complex, taken from the ONS
    'Fator de Capacidade' (capacity factor) dataset (one of the last months of the period). The GFS and the
    processing then use this point. If that fails, the lat/lon of config.yaml stay."""
    dest = folder / "coordinates.json"
    id_ons = str(site["id_ons"]).strip()
    if dest.exists():
        try:
            if json.loads(dest.read_text(encoding="utf-8")).get("id_ons") == id_ons:
                return
        except Exception:  # noqa: BLE001
            pass
    end = pd.Timestamp(site["end"]).to_period("M")
    months = [p for p in (end - k for k in range(3)) if p.year >= 2022]  # the yearly files are too large
    for p in months:
        name = f"FATOR_CAPACIDADE-2_{p.year}_{p.month:02d}.parquet"
        tmp = folder / f"_coordinates_{name}"
        try:
            download_file(URL_CAPACITY_FACTOR.format(name=name), tmp, session=sess,
                          description=f"ONS {name} (coordinates of the complex)")
            df = pd.read_parquet(tmp)
        except Exception as e:  # noqa: BLE001
            log.warning("  ONS coordinates: %s unavailable (%s)", name, e)
            continue
        finally:
            tmp.unlink(missing_ok=True)
        df.columns = [str(c).strip().lower() for c in df.columns]
        sel = None
        for col in ("id_ons", "id_ons_conjuntousina", "ceg"):
            if col in df.columns:
                m = df[col].astype(str).str.strip() == id_ons
                if m.any():
                    sel = df[m]
                    break
        if sel is None:
            log.warning("  ONS coordinates: %s does not appear in %s", id_ons, name)
            continue
        for la, lo in (("val_latitudesecoletora", "val_longitudesecoletora"),
                       ("val_latitudepontoconexao", "val_longitudepontoconexao")):
            if la in sel.columns and lo in sel.columns:
                lat = pd.to_numeric(sel[la], errors="coerce").median()
                lon = pd.to_numeric(sel[lo], errors="coerce").median()
                if pd.notna(lat) and pd.notna(lon) and -35 < lat < 6 and -75 < lon < -30:
                    dest.write_text(json.dumps({"lat": round(float(lat), 6), "lon": round(float(lon), 6),
                                                "id_ons": id_ons, "source": f"ONS {name}, {la}/{lo}"}),
                                    encoding="utf-8")
                    log.info("  %s: ONS coordinates (%s) = (%.5f, %.5f)", site["code"],
                             la.replace("val_latitude", ""), lat, lon)
                    return
        log.warning("  ONS coordinates: %s without latitude/longitude in %s", id_ons, name)
    log.warning("  %s: keeping the coordinates of config.yaml (%.4f, %.4f)", site["code"], site["lat"], site["lon"])


def check(site: dict, cfg: dict, sess) -> str:
    last = _generation_names(site, "parquet")[-1]
    r = sess.head(URL_GENERATION.format(name=last), timeout=60)
    r.raise_for_status()
    txt = f"{last}: {int(r.headers.get('Content-Length', 0)) / 1e6:.1f} MB"
    coff = _coff_names(site, "parquet")
    if coff and site.get("ons_constraint", True):
        r = sess.head(URL_COFF.format(name=coff[-1]), timeout=60)
        r.raise_for_status()
        txt += f"; {coff[-1]}: {int(r.headers.get('Content-Length', 0)) / 1e6:.1f} MB"
    return txt


def _read_coff(path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep=";", dtype=str)
    df.columns = [str(c).strip().lower() for c in df.columns]
    for c in COFF_COLS:
        if c not in df.columns:
            df[c] = None
    return df[COFF_COLS]


def constraints(site: dict, folder) -> tuple:
    """(Hourly UTC series 'constrained', start, end of the coverage) for the complex of the site, or None.

    Constrained hour = some half hour with flg_geracaorestrita = 1 in some plant of the complex."""
    files = {}
    for name in _coff_names(site, "parquet"):
        a = folder / name
        alt = folder / name.replace(".parquet", ".csv")
        if a.exists():
            files[name] = a
        elif alt.exists():
            files[name] = alt
    if not files:
        return None
    id_ons = str(site["id_ons"]).strip()
    base = str(site.get("ons_name", "")).replace("Conj. ", "").strip().upper()
    parts = []
    for a in files.values():
        df = _read_coff(a)
        ids = df["id_ons"].astype(str).str.strip()
        ids_cx = df["id_ons_conjuntousina"].astype(str).str.strip()
        names_cx = df["nom_conjuntousina"].astype(str).str.upper()
        sel = (ids == id_ons) | (ids_cx == id_ons)
        if not sel.any() and base:
            sel = names_cx.str.contains(base, regex=False, na=False)
        parts.append(df[sel])
    d = pd.concat(parts, ignore_index=True)
    if d.empty:
        log.warning("  %s: no constrained-off row for %s in the ONS files", site["code"], id_ons)
        return None
    d["din_instante"] = pd.to_datetime(d["din_instante"], errors="coerce")
    d["flg"] = pd.to_numeric(d["flg_geracaorestrita"], errors="coerce").fillna(0) > 0
    d = d.dropna(subset=["din_instante"])
    t = pd.DatetimeIndex(d["din_instante"]).tz_localize(site["tz_data"], ambiguous="NaT", nonexistent="NaT")
    ok = ~t.isna()
    t = t[ok].tz_convert("UTC")
    hour = t.tz_convert(site["tz_lst"]).floor("h").tz_convert("UTC")  # half hour [t, t+30 min)
    r = pd.Series(d.loc[ok, "flg"].to_numpy(), index=hour).groupby(level=0).max()
    n_plants = d["nom_usina"].nunique()
    log.info("  %s: constrained-off of %d plant(s) of the complex, %s to %s; %d hour(s) with constraint",
             site["code"], n_plants, r.index.min(), r.index.max(), int(r.sum()))
    return r, r.index.min(), r.index.max()


def _download_capacity_factor_filtered(site: dict, folder, sess) -> None:
    """Optional: streams the 'Fator de Capacidade' (capacity factor) dataset (it has coordinates and capacity
    hour by hour) and keeps only the rows of the chosen complex (avoids writing ~1.2 GB to disk)."""
    dest = folder / f"capacity_factor_{site['id_ons']}.csv"
    if dest.exists():
        log.info("  already there: %s", dest.name)
        return
    start, end = pd.Timestamp(site["start"]), pd.Timestamp(site["end"])
    names = []
    for year in range(start.year, end.year + 1):
        if year <= 2021:
            names.append(f"FATOR_CAPACIDADE_{year}.csv")
        else:
            names += [f"FATOR_CAPACIDADE-2_{year}_{m:02d}.csv" for m in range(1, 13)]
    header = None
    rows = []
    for name in names:
        log.info("  filtering %s as a stream", name)
        with sess.get(URL_CAPACITY_FACTOR.format(name=name), stream=True, timeout=120) as r:
            r.raise_for_status()
            for i, ln in enumerate(r.iter_lines(decode_unicode=False)):
                txt = ln.decode("utf-8", errors="replace")
                if i == 0:
                    header = header or txt
                    continue
                if f";{site['id_ons']};" in txt:
                    rows.append(txt)
    tmp = dest.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(header + "\n" + "\n".join(rows) + "\n")
    tmp.replace(dest)
    log.info("  ok: %s (%d rows)", dest.name, len(rows))


def _read_generation(path, id_ons: str, ons_name: str) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep=";", dtype=str)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "id_ons" in df.columns:
        sel = df[df["id_ons"].astype(str).str.strip() == id_ons]
    else:
        sel = df.iloc[0:0]
    if sel.empty and "nom_usina" in df.columns:
        sel = df[df["nom_usina"].astype(str).str.strip() == ons_name]
    sel = sel.copy()
    sel["din_instante"] = pd.to_datetime(sel["din_instante"], errors="coerce")
    sel["val_geracao"] = pd.to_numeric(sel["val_geracao"], errors="coerce")
    if "id_estado" not in sel.columns:
        sel["id_estado"] = None
    return sel[["din_instante", "val_geracao", "id_estado"]].dropna(subset=["din_instante"])


def hourly(site: dict, cfg: dict, dirs, attributes_fn) -> tuple:
    folder = dirs.raw_dir(site["code"])
    parts = []
    for name in _generation_names(site, "parquet"):
        path = folder / name
        if not path.exists():
            alt = folder / name.replace(".parquet", ".csv")
            if alt.exists():
                path = alt
            else:
                raise FileNotFoundError(f"{name} is missing; run 'python collect.py download --sources ons'")
        parts.append(_read_generation(path, site["id_ons"], site.get("ons_name", "")))
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        raise RuntimeError(f"no ONS row for {site['id_ons']} / {site.get('ons_name')}")
    state = df["id_estado"].dropna().astype(str).str.strip()
    state = site.get("state") or (state.mode().iloc[0] if len(state) else None)
    df = df.groupby("din_instante", as_index=False)["val_geracao"].mean()
    # Brasília time with daylight saving time (America/Sao_Paulo): the repeated hour at the end of the summer time
    # (16 Feb 2019 23:00) and the missing hour at its start have no unique UTC instant; they become NaT and are
    # dropped (they are night hours).
    t = pd.DatetimeIndex(df["din_instante"]).tz_localize(site["tz_data"], ambiguous="NaT", nonexistent="NaT")
    valid = ~t.isna()
    if (~valid).any():
        log.info("  %s: %d ambiguous/missing hour(s) at the daylight saving time changes dropped: %s",
                 site["code"], int((~valid).sum()),
                 ", ".join(str(x) for x in df.loc[~valid, "din_instante"].head(4)))
    t = t[valid].tz_convert("UTC")
    if site.get("interval_label", "start") == "end":
        t = t - pd.Timedelta(hours=1)
    series = pd.Series(df.loc[valid, "val_geracao"].to_numpy(), index=t).sort_index()
    series = series[~series.index.duplicated()]

    start = pd.Timestamp(site["start"]).tz_localize(site["tz_lst"]).tz_convert("UTC")
    end = (pd.Timestamp(site["end"]) + pd.Timedelta(days=1)).tz_localize(site["tz_lst"]).tz_convert("UTC")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    mw = series.reindex(hours)
    pnom_kw = float(site["pnom_kw"])
    out = pd.DataFrame(index=hours)
    out["p_kw"] = (mw * 1000.0).clip(lower=0)
    out["y"] = out["p_kw"] / pnom_kw
    out["availability"] = mw.notna().astype(float)
    res_coff = constraints(site, folder) if site.get("ons_constraint", True) else None
    if res_coff is not None:
        r, start_c, end_c = res_coff
        out["constrained"] = r.astype(bool).reindex(hours, fill_value=False).to_numpy(dtype=bool)
        out.loc[out["constrained"], ["p_kw", "y"]] = np.nan
        covered = (out.index >= start_c) & (out.index <= end_c)

    meta = {
        "pnom_kw": pnom_kw,
        "pnom_unit": "kW_ac (installed capacity reported by the ONS)",
        "id_ons": site["id_ons"],
        "ons_name": site.get("ons_name"),
        "lat": site["lat"], "lon": site["lon"],
    }
    if res_coff is not None:
        gen = (mw > 0.01 * pnom_kw / 1000.0).to_numpy()  # hours with generation (proxy of the daytime hours)
        base_h = covered & gen
        meta["ons_constraint_period"] = (f"{start_c.tz_convert(site['tz_lst']):%Y-%m-%d} to "
                                         f"{end_c.tz_convert(site['tz_lst']):%Y-%m-%d}")
        meta["pct_generating_hours_constrained"] = round(
            100.0 * float(out.loc[base_h | (covered & out["constrained"].to_numpy()), "constrained"].mean()), 2)
    reg = folder / "CAPACIDADE_GERACAO.csv"
    if reg.exists():
        try:
            meta.update(_registry_composition(site, reg, state))
        except Exception as e:  # noqa: BLE001
            log.warning("  could not read the ONS capacity registry: %s", e)
    fc = folder / f"capacity_factor_{site['id_ons']}.csv"
    if fc.exists():
        f = pd.read_csv(fc, sep=";", dtype=str)
        for c in ("val_capacidadeinstalada", "val_latitudesecoletora", "val_longitudesecoletora"):
            f[c] = pd.to_numeric(f[c], errors="coerce")
        meta["installed_capacity_mw_min_max"] = (float(f["val_capacidadeinstalada"].min()),
                                                 float(f["val_capacidadeinstalada"].max()))
    log.info("  %s: %s (%s), Pnom = %.1f MW, %d hours with data",
             site["code"], site.get("ons_name"), site["id_ons"], pnom_kw / 1000, int(mw.notna().sum()))
    return out, meta


def _registry_composition(site: dict, reg, state) -> dict:
    """Plants of the complex in the ONS capacity registry. With 'ons_plant_cegs' in config.yaml, by the CEG
    (without the .01 suffix); without it, by the name of the complex contained in the name of the plant.
    Warns if some plant started operating after the start of the period or was decommissioned in it."""
    c = pd.read_csv(reg, sep=";", dtype=str)
    pv = c[c["nom_tipousina"].str.contains("FOTOV", na=False)]
    # CEG without the version suffix: UFV.RS.MG.033185-6.01 -> UFV.RS.MG.033185-6
    cegs = [re.sub(r"\.\d+$", "", str(x).strip()) for x in (site.get("ons_plant_cegs") or [])]
    if cegs:
        base = pv["ceg"].astype(str).str.strip().str.replace(r"\.\d+$", "", regex=True)
        pv = pv[base.isin(cegs)]
    else:
        base_name = str(site.get("ons_name", "")).replace("Conj. ", "").upper()
        if state:
            pv = pv[pv["id_estado"] == state]
        if base_name:
            pv = pv[pv["nom_usina"].str.upper().str.contains(base_name, na=False)]
    pv = pv.assign(mw=pd.to_numeric(pv["val_potenciaefetiva"].str.replace(",", "."), errors="coerce"),
                   oper=pd.to_datetime(pv["dat_entradaoperacao"], errors="coerce"),
                   decom=pd.to_datetime(pv["dat_desativacao"], errors="coerce"))
    start, end = pd.Timestamp(site["start"]), pd.Timestamp(site["end"])
    # generating units that start after the end of the period (e.g. future extensions) do not count
    pv = pv[pv["oper"].isna() | (pv["oper"] <= end)]
    comp = (pv.groupby(["nom_usina", "ceg"], as_index=False)
            .agg(mw=("mw", "sum"), dat_entradaoperacao=("oper", "max"), dat_desativacao=("decom", "min")))
    if cegs and len(comp) < len(cegs):
        log.warning("  %s: only %d of the %d plants of 'ons_plant_cegs' appear in the ONS registry",
                    site["code"], len(comp), len(cegs))
    late = comp[comp["dat_entradaoperacao"] > start]
    for _, r in late.iterrows():
        log.warning("  %s: %s (%s) started operating on %s, after the start of the period (%s)", site["code"],
                    r["nom_usina"], r["ceg"], f"{r['dat_entradaoperacao']:%Y-%m-%d}", f"{start:%Y-%m-%d}")
    decom = comp[comp["dat_desativacao"].notna() & (comp["dat_desativacao"] <= end)]
    for _, r in decom.iterrows():
        log.warning("  %s: %s (%s) was decommissioned on %s", site["code"], r["nom_usina"], r["ceg"],
                    f"{r['dat_desativacao']:%Y-%m-%d}")
    for col in ("dat_entradaoperacao", "dat_desativacao"):
        comp[col] = comp[col].dt.strftime("%Y-%m-%d")
    return {"ons_registry_composition": comp, "sum_effective_power_mw": round(float(comp["mw"].sum()), 3),
            "n_plants_ons_registry": int(len(comp))}
