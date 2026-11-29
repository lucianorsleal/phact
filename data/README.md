# Data

Inputs of the experiments for the two plants, GEO and PIR, derived from public sources (see the table at the end).
`run_experiments.py` reads `processed/` and `pvgis_cache/`; `data_collection/collect.py` writes them. The collection
also creates `raw/` (the downloaded files, about 2 GB) and `logs/`, which are not versioned.

## Conventions

- Every hourly time stamp marks the START of the hour [t, t+1h).
- LST is local standard time, with a fixed offset and no daylight saving time: UTC−5 at GEO (`Etc/GMT+5`) and UTC−3 at
  PIR (`Etc/GMT+3`).
- `y` is the power in per unit (p.u.) of the nominal AC power. GEO: AC power of the inverters with data divided by
  their capacity (40 inverters of 825 kW, 33 MW in all); the hour is missing when less than half of the capacity has
  data. PIR: hourly generation reported by the ONS divided by 329 MW (the sum of the 11 plants of the complex).
  Values above 1.2 are set missing and negative values are set to 0.
- Solar geometry: apparent zenith at the middle of the hour (pvlib, NREL algorithm). Clear-sky GHI: Ineichen-Perez
  (pvlib), mean over the hour. A daytime hour has zenith < 85°.
- Coordinates: GEO 33.6762, −83.676 (PVDAQ metadata); PIR −17.4056, −44.9225 (the collector substation reported by
  the ONS).

## processed/

| File | Content |
|---|---|
| `collection_report.md` | summary of both sites: location, period, QC results, time-zone check, GFS coverage |
| `sites_summary.csv` | the `summary.json` of both sites in one table |
| `<SITE>/hourly_power.parquet` | hourly power, solar geometry and the QC flag; `hourly_power.csv` is the same table |
| `<SITE>/daily_qc.csv` | daily quality control |
| `<SITE>/gfs_hourly.parquet` | hourly GFS values at the plant, for every cycle |
| `<SITE>/gfs_day_ahead.parquet` | GFS input of each forecast day, from the cycle available at the issue time |
| `<SITE>/summary.json` | site metadata and summary statistics |
| `<SITE>/tz_check_monthly.csv` | monthly lag of the measured profile relative to the clear sky (time-zone check) |
| `<SITE>/ceiling_check_monthly.csv` | monthly ceiling of y relative to the clear sky on the module plane |
| `GEO/units.csv` | per inverter: capacity, daytime availability and the stopped days and samples masked |
| `PIR/ons_composition.csv` | the 11 plants of the complex in the ONS registry (columns as in the registry) |

The model reads `hourly_power.parquet`, `gfs_day_ahead.parquet` (columns `k_nwp`, `ghi_cs`, `ghi_nwp`) and
`summary.json` (`lat`, `lon`, `pnom_kw`, `ref_orientation`). It sets `y` missing on the days with
`keep_day = False`, and to 0 in the night hours (zenith ≥ 90°) without data.

### hourly_power

GEO: 67,944 hours, 2016-03-01 to 2023-11-30 (LST). PIR: 40,200 hours, 2018-06-01 to 2022-12-31.

| Column | Unit | Description |
|---|---|---|
| `time_utc` | UTC | start of the hour |
| `time_lst`, `date_lst`, `hour_lst` | LST | start of the hour, its date and its hour (0–23) |
| `day_of_year`, `month` | | in LST |
| `y` | p.u. | measured power (see Conventions) |
| `p_kw` | kW | GEO: power of the inverters with data; PIR: generation reported by the ONS |
| `capacity_kw` | kW | GEO only: capacity of the inverters with data in the hour |
| `availability` | 0–1 | GEO: fraction of the installed capacity with data; PIR: 1 if the ONS reported the hour |
| `n_units` | | GEO only: mean number of inverters with data |
| `zenith`, `cos_zenith` | ° | apparent solar zenith angle at the middle of the hour |
| `ghi_cs` | W/m² | clear-sky GHI, mean over the hour |
| `daytime` | | zenith < 85° |
| `keep_day` | | day kept by the QC (`keep` in `daily_qc.csv`) |

### daily_qc

| Column | Description |
|---|---|
| `date_lst` | day (LST) |
| `daytime_hours`, `valid_hours` | daytime hours of the day, and those with data |
| `missing_frac` | fraction of the daytime hours without data |
| `norm_energy` | sum of `y` over the daytime hours (equivalent hours at nominal power) |
| `y_max` | daily maximum of `y` |
| `constrained_hours`, `flag_ons_constraint` | hours curtailed by the ONS; not available for these periods, so always 0 / False |
| `flag_missing` | `missing_frac` > 0.10 |
| `flag_zero_output` | `y` ≤ 0.01 for 2 or more consecutive hours with clear-sky GHI ≥ 300 W/m² (inverter failure, snow) |
| `ceiling_31d` | 90th percentile of the daily maximum in a centred 31-day window |
| `plateau_level` | highest mean of a plateau: 4 or more consecutive hours with `y` ≥ 0.20 changing by ≤ 0.005 |
| `flag_clipping` | a plateau ≥ 0.95 or ≥ 90% of `ceiling_31d` |
| `flag_curtailment` | a plateau below that |
| `keep` | the day has none of the flags `flag_missing`, `flag_zero_output`, `flag_curtailment` and, at GEO only, `flag_clipping` |

PIR keeps the clipping days because the trackers give clear days a flat top (`data_collection/config.yaml`).

### gfs_hourly

GFS 0.25° forecasts of the cycles 00, 06, 12 and 18 UTC, interpolated bilinearly from the grid to the plant location
and brought to hourly steps. The 3-h mean of the downward shortwave flux becomes a clear-sky index (mean flux / mean
clear-sky GHI of the same 3 h, where the latter is ≥ 20 W/m², clipped to [0, 1.5]), which is interpolated linearly
to the middle of each hour and multiplied by the clear-sky GHI of the hour. The cloud cover (3-h mean) and the
instantaneous variables are interpolated linearly in time.

| Column | Unit | Description |
|---|---|---|
| `cycle_utc` | UTC | cycle (run) time |
| `valid_utc` | UTC | start of the target hour |
| `lead_h` | h | from the cycle to the end of the target hour |
| `ghi_nwp` | W/m² | GFS GHI, mean over the hour (`k_nwp` × `ghi_cs`) |
| `ghi_cs` | W/m² | clear-sky GHI, as in `hourly_power` |
| `k_nwp` | | GFS clear-sky index, 0 to 1.5; 0 when `ghi_cs` < 1 W/m² |
| `tcc` | 0–1 | total cloud cover |
| `t2m` | °C | temperature at 2 m |
| `rh2m` | % | relative humidity at 2 m |
| `u10`, `v10` | m/s | wind components at 10 m |
| `t2m_x_rh2m` | °C·% | product `t2m` × `rh2m` |

Known defect: in 12 cycles (9 at GEO, 3 at PIR) the archive holds a non-physical temperature at one forecast hour, so
54 hourly `t2m` values of `gfs_hourly.parquet` (and 4 of `PIR/gfs_day_ahead.parquet`, night hours of 2020-10-21) are
below −60 °C. The model does not use `t2m`, `rh2m`, `tcc` or the wind; screen them before other uses.

### gfs_day_ahead

One row per forecast day D (LST) and hour. The issue time is 12:00 LST of D − 1; the cycle available then is the
latest one with cycle + 5 h ≤ issue time (12 UTC at GEO, 06 UTC at PIR). When that cycle has no value for an hour,
the cycle 6, 12, 18 or 24 h earlier is used.

| Column | Description |
|---|---|
| `day_lst`, `hour_lst` | forecast day and hour (LST) |
| `issue_utc` | issue time (UTC) |
| `cycle_utc` | cycle available at the issue time |
| `cycle_used`, `cycle_substituted` | cycle whose values are in the row, and whether it differs from `cycle_utc` |
| `valid_utc`, `lead_h` and the variables | as in `gfs_hourly` |

### summary.json

Site metadata (name, source, coordinates, Köppen class, LST zone, period, `pnom_kw` and its definition), data
coverage, the QC results (`qc_*`), the time-zone and ceiling checks, and the GFS coverage (`gfs_*`: days, files, files
missing in the NCAR archive, failures).

## pvgis_cache/

The responses of the PVGIS 5.3 `seriescalc` API used by the seven variants, unchanged (JSON; the PIR files are
gzip-compressed). Each file name is the start of the SHA-1 of the request parameters (`phact/pvgis.py`), which is how
the code finds them without network access. The PV simulations are for 1 kWp with 14% losses.

| File | Plant | Database, years | Request | Used by |
|---|---|---|---|---|
| `14e26662b62b02662dbc.json` | GEO | PVGIS-ERA5, 2005–2021 | PV, fixed 20°, aspect 0° (the actual mounting) | all variants except `optimal_angles` and `lstm_baseline` |
| `4484177ca4411f9e59a5.json` | GEO | PVGIS-ERA5, 2005–2021 | PV, PVGIS optimal angles (33°, aspect −7°) | `optimal_angles`, `lstm_baseline` |
| `243d56576c05c12924c6.json` | GEO | PVGIS-ERA5, 2005–2021 | irradiance on the horizontal plane | all variants |
| `3415b350f63c5084b701.json.gz` | PIR | PVGIS-SARAH3, 2005–2023 | PV, single-axis north-south tracker (the actual mounting) | all variants except `optimal_angles` and `lstm_baseline` |
| `79e324cf1e43220420e6.json.gz` | PIR | PVGIS-SARAH3, 2005–2023 | PV, PVGIS optimal angles (19°, aspect −129°) | `optimal_angles`, `lstm_baseline` |
| `085fb08497a0bc7b971d.json.gz` | PIR | PVGIS-SARAH3, 2005–2023 | irradiance on the horizontal plane | all variants |

PVGIS aspect: 0 = south, −90 = east, 90 = west.

## Regenerating the data

`cd data_collection; python collect.py all` downloads the raw files into `raw/` and rewrites `processed/` (see the
main [README](../README.md)). A PVGIS request that is not in `pvgis_cache/` is downloaded by `run_experiments.py` and
stored there.

## Sources and terms

| Data | Source | Terms |
|---|---|---|
| GEO power | NREL, PVDAQ Public Datasets (OEDI), system 9069, <https://data.openei.org/submissions/4568> | CC BY 4.0 |
| PIR power and plant registry | Operador Nacional do Sistema Elétrico (ONS), <https://dados.ons.org.br> | CC BY 4.0 |
| GFS forecasts | NCEP/NWS/NOAA/U.S. Department of Commerce, "NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive", NSF NCAR GDEX d084001, [doi:10.5065/D65D8PWK](https://doi.org/10.5065/D65D8PWK) | CC BY 4.0 |
| PVGIS responses | European Commission, Joint Research Centre, PVGIS 5.3 | free use with the acknowledgement "PVGIS © European Communities, 2001-2026" |

These data are not covered by the MIT license of the code.
