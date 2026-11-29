# Data collection report

Generated on 2026-11-28 20:40.

| Site | Location (lat, lon) | Köppen | System | Pnom | Period | Days removed by the QC |
|---|---|---|---|---|---|---|
| GEO | 33.6762, -83.6760 | Cfa | Social Circle, GA, US (Simon Solar Farm, PVDAQ 9069) — 40 units | 33.0 MW (installed kW_ac (40 inverters of 825 kW); y = AC power of the inverters with data / their capacity) | 2016-03-01 to 2023-11-30 | 8.16% |
| PIR | -17.4056, -44.9225 | Aw | Conj. Pirapora 2 | 329.0 MW (kW_ac (installed capacity reported by the ONS)) | 2018-06-01 to 2022-12-31 | 0.12% |

## GEO — Social Circle, GA, US (Simon Solar Farm, PVDAQ 9069)

- Daytime hours with data: 93.49% (first 2016-03-01 13:00:00+00:00, last 2023-11-28 21:00:00+00:00 UTC)
- 99.9th percentile of y in the daytime hours: 0.9989 (physical limit)
- QC: 231 of 2831 days removed (missing 6.92%, zero output 1.24%, curtailment 0.0%, clipping 0.0%)
- Time zone check: median lag -0.014 h; months with |lag| > 0.5 h: 0
- Monthly ceiling (p99 of y in the daytime hours): from 0.754 to 1.0; months with a ceiling < 80% of the usual (after discounting the clear sky of the month on the plane 20° / azimuth 180°): 8 — 2021-06 (0.80), 2021-07 (0.78), 2021-08 (0.79), 2022-07 (0.80), 2023-06 (0.78), 2023-07 (0.76), 2023-08 (0.78), 2023-09 (0.79) (long drops indicate unavailable capacity; see ceiling_check_monthly.csv)
- GFS: 11333 cycles; files ok 195928, missing in the NCAR archive 216, failures 0; GHI missing 0.0%
- mean_daytime_fleet_availability: 0.8709
- qc_pct_days_ons_constraint: 0.0
- system_id: 9069
- power_channels: inverters (40 x AC power); meter 1: 2016-02-17 to 2019-04-04; meter 2: 2020-03-26 to 2023-11-29

## PIR — Pirapora, MG, BR (Conj. Pirapora 2, ONS)

- Daytime hours with data: 99.95% (first 2018-06-01 10:00:00+00:00, last 2022-12-31 20:00:00+00:00 UTC)
- 99.9th percentile of y in the daytime hours: 0.9845 (physical limit)
- QC: 2 of 1675 days removed (missing 0.06%, zero output 0.06%, curtailment 0.0%, clipping 5.73%, kept)
- QC settings of this site only (config.yaml): {'plateau': {'remove_clipping': False}}
- Time zone check: median lag -0.09 h; months with |lag| > 0.5 h: 0
- Monthly ceiling (p99 of y in the daytime hours): from 0.756 to 0.999; months with a ceiling < 80% of the usual (after discounting the clear sky of the month on the plane 17° / azimuth 0°): none (long drops indicate unavailable capacity; see ceiling_check_monthly.csv)
- GFS: 6709 cycles; files ok 122070, missing in the NCAR archive 90, failures 0; GHI missing 0.0%
- sum_effective_power_mw: 329.0
- n_plants_ons_registry: 11
- qc_pct_days_ons_constraint: 0.0
