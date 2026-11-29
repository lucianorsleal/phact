"""Variants of the model and the full protocol.

Protocol: the plant data start at `target_start`; the test covers the `n_test_days` days from `test_start` (GEO:
364 days from 1 Jun 2021; PIR: the 365 days of 2022). For k = 1..12, the k months before the test are the plant
data (80% training / 20% validation, in chronological order); k = 0 means no plant data. For each k:
  Target   = the network trained from scratch on the k months (k = 0: random weights);
  Transfer = the network pre-trained on the source, with layer 1 frozen and fine-tuned at the learning rate / 10
             (k = 0: no fine-tuning). Transfer is PHACT.
References: persistence (the whole day D-1) and smart persistence (last κ observed before the issue time × E).

Data available in case k: the plant only "exists" from the start of the case on (k = 0: two days before the test,
enough for the input of the first day). The level A of each case is computed only from the measurements from then
on, and during the test it keeps updating with the incoming measurements (online, without retraining), like the
"previous day" input of the network.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .clearsky import E_at, envelope, kappa, plant_level
from .data import Site, complete_days
from .evaluation import metrics
from .model import LSTM, freeze_layer1
from .samples import Samples, build
from .source import Source, prepare_source
from .training import fit, predict

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "processed"        # output of data_collection/ (one folder per plant)
CACHE_DIR = REPO / "data" / "pvgis_cache"     # PVGIS responses (downloaded once)

# Source of each plant: the PVGIS database and the days D of the pre-training samples, which are the years with
# archived GFS forecasts, up to the eve of the test year.
#   GEO: PVGIS-ERA5 (v5_3), Mar 2016 to May 2021.
#   PIR: PVGIS-SARAH3 (v5_3), Jun 2018 to Dec 2021.
# Actual mounting:
#   GEO: fixed plane, 20° facing south (`ref_orientation` in summary.json, from data_collection/config.yaml).
#   PIR: single-axis horizontal north-south trackers (PVGIS trackingtype 1). From Jun 2018 to Dec 2021 the hourly
#        q90 of y/E relative to 10-13 h stays between 0.90 and 1.01 from 7 to 16 h with the PVGIS tracker; with a
#        fixed 17° plane it goes from 0.98 to 2.5, and with the PVGIS optimal angles up to 5.4. Those angles are
#        19° with azimuth -129 (facing north-east): the PVGIS optimization also fails here, since a 23° plane
#        facing north yields more energy.
_GEO = dict(source="ERA5", source_period=("2016-03-01", "2021-05-31"))
_PIR = dict(source="SARAH3", source_period=("2018-06-03", "2021-12-31"))


def _variants(src: dict, mounting: str) -> dict:
    """The full model and its ablations, with the source and the actual mounting of one plant."""
    return {
        "phact": dict(**src, orientation=mounting, clear_sky_norm=True, use_A=True, nwp="mos",
                      description="full model: clear-sky normalization with the actual mounting, level correction A, "
                                  "GFS input and MOS pre-training with archived GFS forecasts"),
        "lstm_baseline": dict(**src, orientation="optimal", clear_sky_norm=False, use_A=False, nwp=None,
                              description="reference LSTM pre-trained on the same source: no clear-sky normalization, "
                                          "no A, no NWP, PVGIS optimal angles"),
        "no_nwp": dict(**src, orientation=mounting, clear_sky_norm=True, use_A=True, nwp=None,
                       description="full model without the NWP input"),
        "pp_pretraining": dict(**src, orientation=mounting, clear_sky_norm=True, use_A=True, nwp="pp",
                               description="perfect-prognosis pre-training with the smoothing of the NWP: κ from 3-h "
                                           "(UTC) means of the PVGIS GHI, interpolated to the middle of the hour"),
        "optimal_angles": dict(**src, orientation="optimal", clear_sky_norm=True, use_A=True, nwp="mos",
                               description="full model with the clear-sky profile at the PVGIS optimal angles"),
        "no_level_correction": dict(**src, orientation=mounting, clear_sky_norm=True, use_A=False, nwp="mos",
                                    description="full model with A = 1 (no level correction)"),
        "no_clear_sky_norm": dict(**src, orientation=mounting, clear_sky_norm=False, use_A=False, nwp="mos",
                                  description="full model without clear-sky normalization (direct power / scale); "
                                              "keeps the NWP input and the MOS pre-training"),
    }


VARIANTS = {"GEO": _variants(_GEO, "plant"), "PIR": _variants(_PIR, "tracker_ns")}
PROTOCOL = {"GEO": dict(target_start="2020-06-01", test_start="2021-06-01", n_test_days=364),
            "PIR": dict(target_start="2021-01-01", test_start="2022-01-01", n_test_days=365)}


@dataclass
class Config:
    variant: str = "phact"
    description: str = ""
    source: str = "ERA5"
    source_period: tuple = ("2016-03-01", "2021-05-31")   # days D of the source samples
    orientation: str | tuple = "plant"   # "optimal" (PVGIS optimal angles), "plant" (summary.json), a tracker of
                                         # source.TRACKERS or a fixed plane (tilt, PVGIS aspect: 0 = south)
    clear_sky_norm: bool = True
    use_A: bool = True
    A_limits: tuple = (0.4, 2.0)    # E comes from a simulated 1 kWp DC system and the plant has DC > AC
    nwp: str | None = None          # None, "mos" (archived GFS forecasts in the source) or "pp" (perfect prognosis)
    issue_hour: int = 12
    ensemble_size: int = 1          # networks averaged in each run
    schedule: str = "constant"
    patience: int | None = None
    epochs: int = 200
    batch_size: int = 32
    lr: float = 1e-4
    finetune_lr_divisor: float = 10.0
    hidden: int = 400
    layers: int = 3
    dropout: float = 0.5
    cap: float = 1.0                # nominal AC power (p.u.)
    target_scale: float = 0.86      # without clear-sky normalization: 0.86 x nominal power
    seed: int = 0
    target_start: str = "2020-06-01"
    test_start: str = "2021-06-01"
    n_test_days: int = 364


def make_config(plant: str, variant: str, **kw) -> Config:
    """Config of a variant at a plant (GEO or PIR)."""
    base = {**PROTOCOL[plant], **VARIANTS[plant][variant]}
    base.update(kw)
    return Config(variant=variant, **base)


@dataclass
class Prepared:
    cfg: Config
    site: Site
    source: Source
    tab_E: np.ndarray            # profile [365, 24] in p.u. of 1 kWp
    Hf: pd.DataFrame             # hourly source series (LST): y, ghi, daytime, cosz, E, kappa, A, [k_nwp]
    Ha: pd.DataFrame             # hourly plant series (LST): y, daytime, cosz, zenith, E, kappa, [k_nwp]
    source_days: pd.DatetimeIndex
    test_days: pd.DatetimeIndex
    valid_day: np.ndarray        # [days] D and D-1 complete
    daytime: np.ndarray          # [days, 24] zenith < 85°
    observed: np.ndarray         # [days, 24] measured y (p.u.)
    source_scale: float


def prepare(site: Site, cfg: Config, cache_dir) -> Prepared:
    if cfg.nwp not in (None, "mos", "pp"):
        raise ValueError(f"unknown nwp option {cfg.nwp!r} (use None, 'mos' or 'pp')")
    test_start = pd.Timestamp(cfg.test_start)
    source, Hf, tab, source_days, source_scale = _prepare_source(site, cfg, cache_dir, test_start)

    test_days = pd.date_range(test_start, periods=cfg.n_test_days, freq="D")
    Ha = site.hours.loc[pd.Timestamp(cfg.target_start) - pd.Timedelta(days=3):
                        test_days[-1] + pd.Timedelta(hours=23)].copy()
    doy, hour = Ha.index.day_of_year.values, Ha.index.hour.values
    Ha["E"] = E_at(tab, doy, hour, Ha["daytime"].values)
    Ha["kappa"] = kappa(Ha["y"].values, Ha["E"].values, Ha["daytime"].values)
    if cfg.nwp:
        Ha["k_nwp"] = site.gfs["k_nwp"].reindex(Ha.index).fillna(0.0).values
    complete = complete_days(Ha["y"])
    valid_day = (complete.reindex(test_days).fillna(False).values.astype(bool)
                 & complete.reindex(test_days - pd.Timedelta(days=1)).fillna(False).values.astype(bool))
    F = _day_index(Ha, test_days)
    observed = Ha["y"].values[F]
    daytime = Ha["zenith"].values[F] < 85.0
    return Prepared(cfg, site, source, tab, Hf, Ha, source_days, test_days, valid_day, daytime, observed,
                    source_scale)


def _prepare_source(site: Site, cfg: Config, cache_dir, test_start):
    if isinstance(cfg.orientation, (tuple, list)):
        plane = tuple(float(x) for x in cfg.orientation)
    elif cfg.orientation == "plant":
        if site.orientation is None:
            raise ValueError(f"{site.name}: no 'ref_orientation' in summary.json; use orientation='optimal'")
        plane = site.orientation
    elif cfg.orientation == "optimal":
        plane = None                                      # PVGIS optimal angles
    else:
        plane = cfg.orientation                           # tracker (source.TRACKERS)
    source = prepare_source(site, cfg.source, cache_dir, end_lst=test_start, orientation=plane)
    Hf = source.hours.copy()
    doy, hour = Hf.index.day_of_year.values, Hf.index.hour.values
    tab = envelope(Hf["y"].values, doy, hour, Hf["daytime"].values)
    Hf["E"] = E_at(tab, doy, hour, Hf["daytime"].values)
    Hf["kappa"] = kappa(Hf["y"].values, Hf["E"].values, Hf["daytime"].values)
    Hf["A"] = plant_level(Hf["kappa"].values, Hf["cosz"].values, limits=cfg.A_limits) if cfg.use_A else 1.0
    if cfg.nwp == "mos":
        Hf["k_nwp"] = site.gfs["k_nwp"].reindex(Hf.index).fillna(0.0).values
    elif cfg.nwp == "pp":
        Hf["k_nwp"] = kappa_3h(Hf["ghi"].values, site.gfs["ghi_cs"].reindex(Hf.index).values, Hf.index,
                               site.tz_offset_h)
    src_start, src_end = cfg.source_period
    source_days = pd.date_range(src_start, src_end, freq="D")
    source_days = source_days[(source_days - pd.Timedelta(days=2) >= Hf.index[0])
                              & (source_days + pd.Timedelta(hours=23) <= Hf.index[-1])]
    n_tr = round(0.8 * len(source_days))
    source_scale = float(Hf["y"].loc[source_days[0]:source_days[n_tr - 1] + pd.Timedelta(hours=23)].max())
    return source, Hf, tab, source_days, source_scale


def kappa_3h(ghi: np.ndarray, cs: np.ndarray, idx_lst: pd.DatetimeIndex, tz_offset_h: float) -> np.ndarray:
    """Perfect-prognosis κ at the time resolution of the NWP (the same treatment as in
    data_collection/collection/gfs.py): means of the GHI and of the clear-sky GHI in the 3-h GFS windows (multiples
    of 3 h UTC); κ3 = ratio of the means where the mean clear-sky GHI is >= 20 W/m2, limited to [0, 1.5]; linear
    interpolation from the window centres to the middle of each hour; 0 where the clear-sky GHI of the hour is
    < 1 W/m2."""
    h_utc = np.asarray((idx_lst - pd.Timestamp("2000-01-01")) / pd.Timedelta(hours=1)) - tz_offset_h
    win = np.floor(h_utc / 3.0).astype(np.int64)
    df = pd.DataFrame({"win": win, "g": ghi, "c": cs})
    ag = df.groupby("win").agg(g=("g", "mean"), c=("c", "mean"), n=("g", "count"), nc=("c", "count"))
    ok = (ag["n"] == 3) & (ag["nc"] == 3) & (ag["c"] >= 20.0)
    k3 = np.clip(ag["g"].values / np.maximum(ag["c"].values, 1e-6), 0.0, 1.5)
    center = ag.index.values * 3.0 + 1.5
    valid = ok.values & np.isfinite(k3)
    k_h = np.interp(h_utc + 0.5, center[valid], k3[valid])
    return np.where(np.nan_to_num(cs) >= 1.0, k_h, 0.0)


def _day_index(H: pd.DataFrame, days) -> np.ndarray:
    i0 = np.asarray((pd.DatetimeIndex(days) - H.index[0]) / pd.Timedelta(hours=1)).astype(int)
    return i0[:, None] + np.arange(24)[None, :]


def case_series(prep: Prepared, start) -> tuple[pd.DataFrame, np.ndarray]:
    """Plant series with measurements only from `start` on, and the level A computed from them."""
    cols = ["y", "cosz", "E", "kappa"] + (["k_nwp"] if prep.cfg.nwp else [])
    Hk = prep.Ha[cols].copy()
    before = Hk.index < pd.Timestamp(start)
    Hk.loc[before, ["y", "kappa"]] = np.nan
    A = (plant_level(Hk["kappa"].values, Hk["cosz"].values, limits=prep.cfg.A_limits) if prep.cfg.use_A
         else np.ones(len(Hk)))
    return Hk, A


def _build(prep: Prepared, H, days, A, scale) -> Samples:
    c = prep.cfg
    return build(H, days, c.issue_hour, c.clear_sky_norm, A, scale, "k_nwp" if c.nwp else None)


def _split(smp: Samples):
    n_tr = round(0.8 * len(smp))
    tr, va = smp.sub(np.arange(n_tr)), smp.sub(np.arange(n_tr, len(smp)))
    return tr.sub(tr.M.sum(1) > 0), va.sub(va.M.sum(1) > 0)


def _seed(s: int):
    torch.manual_seed(s)
    np.random.seed(s)


def pretrain(prep: Prepared, log=print) -> dict:
    """Pre-training on the source (one network per ensemble member)."""
    c = prep.cfg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smp_src = _build(prep, prep.Hf, prep.source_days, prep.Hf["A"].values if c.clear_sky_norm else None,
                     prep.source_scale)
    tr_f, va_f = _split(smp_src)
    n_inputs = smp_src.X.shape[-1]
    info = {"train": len(tr_f), "validation": len(va_f), "inputs": n_inputs}
    log(f"source {c.source}: {prep.source_days[0].date()} to {prep.source_days[-1].date()}, "
        f"{len(tr_f)} training days / {len(va_f)} validation days, {n_inputs} inputs per step")
    weights, times, curve, epoch = [], {}, None, None
    for s in range(c.ensemble_size):
        _seed(c.seed + s)
        m = LSTM(n_inputs, c.hidden, c.layers, 24, c.dropout).to(device)
        t0 = time.time()
        r = fit(m, tr_f, va_f, c.epochs, c.lr, c.batch_size, c.schedule, c.patience, device)
        times[f"source_s{s}"] = time.time() - t0
        if s == 0:
            curve, epoch = r, r["best_epoch"]
        weights.append(copy.deepcopy(m.state_dict()))
        log(f"  member {s}: best epoch {r['best_epoch']} of {r['epochs_run']}, "
            f"validation loss {min(r['validation']):.5f} ({times[f'source_s{s}'] / 60:.1f} min)")
    return {"weights": weights, "n_inputs": n_inputs, "samples": info, "times": times, "curve": curve,
            "epoch": epoch}


def run(prep: Prepared, log=print) -> dict:
    """Full protocol: pre-training, the cases k = 0..12, the references and the metrics."""
    c = prep.cfg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    src = pretrain(prep, log)
    times, curves = dict(src["times"]), {"source": src["curve"]}
    epochs, samples_info = {"source": src["epoch"]}, {"source": src["samples"]}
    source_weights, n_inputs = src["weights"], src["n_inputs"]

    # ---- cases from 0 to 12 months
    test_start = pd.Timestamp(c.test_start)
    preds = {}
    level = {}
    for k in range(13):
        start = test_start - pd.DateOffset(months=k) if k > 0 else test_start - pd.Timedelta(days=2)
        Hk, A = case_series(prep, start)
        smp_test = _build(prep, Hk, prep.test_days, A, c.target_scale)
        level[k] = smp_test.A_issue
        if k > 0:
            tr, va = _split(_build(prep, Hk, pd.date_range(start + pd.Timedelta(days=1),
                                                           test_start - pd.Timedelta(days=1), freq="D"),
                                   A, c.target_scale))
            samples_info[f"{k}m"] = {"start": str(pd.Timestamp(start).date()), "train": len(tr),
                                     "validation": len(va)}
        p_t, p_f = [], []
        t0 = time.time()
        for s in range(c.ensemble_size):
            _seed(c.seed + 1000 * (k + 1) + s)
            mt = LSTM(n_inputs, c.hidden, c.layers, 24, c.dropout).to(device)
            if k > 0:
                r = fit(mt, tr, va, c.epochs, c.lr, c.batch_size, c.schedule, c.patience, device)
                if s == 0:
                    curves[f"target_{k}m"], epochs[f"Target_{k}m"] = r, r["best_epoch"]
            p_t.append(predict(mt, smp_test, c.clear_sky_norm, c.cap))
            mf = LSTM(n_inputs, c.hidden, c.layers, 24, c.dropout).to(device)
            mf.load_state_dict(source_weights[s])
            if k > 0:
                freeze_layer1(mf)
                r = fit(mf, tr, va, c.epochs, c.lr / c.finetune_lr_divisor, c.batch_size, c.schedule, c.patience,
                        device)
                if s == 0:
                    curves[f"transfer_{k}m"], epochs[f"Transfer_{k}m"] = r, r["best_epoch"]
            p_f.append(predict(mf, smp_test, c.clear_sky_norm, c.cap))
        preds[f"Target_{k}m"] = np.mean(p_t, axis=0)
        preds[f"Transfer_{k}m"] = np.mean(p_f, axis=0)
        times[f"case_{k}m"] = time.time() - t0
        if k > 0:
            log(f"{k:2d} m (from {pd.Timestamp(start).date()}): {len(tr)} train / {len(va)} validation; "
                f"epoch target {epochs.get(f'Target_{k}m')}, transfer {epochs.get(f'Transfer_{k}m')} "
                f"({times[f'case_{k}m'] / 60:.1f} min)")

    # ---- references
    Ha = prep.Ha
    F = _day_index(Ha, prep.test_days)
    y = Ha["y"].values
    preds["Persistence"] = y[F - 24]
    i_obs = F[:, 0] - (25 - c.issue_hour)
    k_last = pd.Series(Ha["kappa"].values).ffill().values[i_obs]
    preds["SmartPersistence"] = np.clip(np.nan_to_num(k_last)[:, None] * Ha["E"].values[F], 0.0, None)

    # ---- metrics
    rows = []
    for name, p in preds.items():
        model_name, _, months_txt = name.partition("_")
        months = [int(months_txt[:-1])] if months_txt else list(range(13))
        m = metrics(p, prep.observed, prep.daytime, prep.valid_day)
        for k in months:
            rows.append({"model": model_name, "months": k, "epoch": epochs.get(name), **m})
    met = pd.DataFrame(rows).sort_values(["model", "months"]).reset_index(drop=True)
    pers = met[met.model == "Persistence"].set_index("months")["RMSE_pu_daytime"]
    met["skill_persistence"] = 1 - met["RMSE_pu_daytime"] / met["months"].map(pers)
    spers = met[met.model == "SmartPersistence"].set_index("months")["RMSE_pu_daytime"]
    met["skill_smart_persistence"] = 1 - met["RMSE_pu_daytime"] / met["months"].map(spers)
    times["total"] = time.time() - t_start
    log(f"total {times['total'] / 60:.1f} min")
    return {"metrics": met, "forecasts": preds, "curves": curves, "level": level, "times": times,
            "samples": samples_info, "device": str(device)}


def save(prep: Prepared, res: dict, folder) -> Path:
    """Writes the results of a run to <folder>/<variant>/. The run file is written last: it marks the run as done."""
    c = prep.cfg
    folder = Path(folder) / c.variant
    folder.mkdir(parents=True, exist_ok=True)
    res["metrics"].to_csv(folder / f"metrics_{c.variant}.csv", index=False)
    hours = (prep.test_days.values[:, None] + np.arange(24) * np.timedelta64(1, "h")).ravel()
    df = pd.DataFrame({"observed": prep.observed.ravel(), "daytime": prep.daytime.ravel(),
                       "valid_day": np.repeat(prep.valid_day, 24)}, index=pd.DatetimeIndex(hours, name="time_lst"))
    for name, p in res["forecasts"].items():
        df[name] = p.ravel()
    df.to_parquet(folder / f"forecasts_{c.variant}.parquet")
    pd.DataFrame({f"{k}m": v for k, v in res["level"].items()}, index=prep.test_days).to_parquet(
        folder / f"level_A_{c.variant}.parquet")
    json.dump(res["curves"], open(folder / f"curves_{c.variant}.json", "w"))
    run_info = {"config": asdict(c),
                "source": {"database": c.source, "shift_h": prep.source.shift_h,
                           "alignment_diagnostics": prep.source.diagnostics.reset_index().to_dict("records"),
                           "pvgis_inputs": prep.source.inputs, "source_scale": prep.source_scale,
                           "days": [str(prep.source_days[0].date()), str(prep.source_days[-1].date())]},
                "test": {"days": [str(prep.test_days[0].date()), str(prep.test_days[-1].date())],
                         "valid_days": int(prep.valid_day.sum()),
                         "daytime_hours": int((prep.daytime & prep.valid_day[:, None]).sum())},
                "samples": res["samples"], "times_s": res["times"], "device": res["device"],
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch": torch.__version__, "pandas": pd.__version__}
    json.dump(run_info, open(folder / f"run_{c.variant}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=str)
    return folder
