# PHACT

Code and data for the paper **"PHACT: Physics-Anchored Cold-Start Transfer Learning for Day-Ahead Power Forecasting
at Photovoltaic Plants Without Training Data"**.

PHACT forecasts the 24 hourly power values of the next day for a photovoltaic (PV) plant that has no measurement
history yet. This repository holds what is needed to reproduce the experiments of the paper:

1. `data_collection/` downloads and quality-controls the plant measurements and the archived GFS forecasts;
2. `run_experiments.py` pre-trains, fine-tunes and tests the model and its ablations.

The processed data of both plants and the PVGIS simulations used by the experiments are included in
[`data/`](data/README.md), so step 2 runs right after cloning. Step 1 is needed only to rebuild the data from their
sources.

## Method in brief

The forecast for hour *h* of day *D* is

```
ŷ(D, h) = min( E(D, h) · A(τ) · clip(κ̂'(D, h), 0, 1.6),  1 )      [p.u. of the nominal power]
```

- **E**, the clear-sky power profile of the plant: the 0.95 quantile of a PVGIS simulation of the plant with its actual
  mounting, over a ±21-day circular window, smoothed with four harmonics (a 365 × 24 table).
- **A**, the level-correction factor, updated online from the measurements before the issue time τ: the 90th
  percentile of the clear-sky index κ = y / E over 30 days, limited by its 7-day value / 0.95 and clipped to [0.4, 2].
- **κ̂'**, the clear-sky index predicted by an LSTM (3 layers × 400 units, dropout 0.5, linear output for the
  24 hours). Its 24 input steps hold the past 24 h (κ' = κ / A, a valid-measurement flag, cos z) and the hours of
  day D (E, cos z, sine and cosine of the hour, and the clear-sky index of the GFS 0.25° forecast).
- **Pre-training** uses the PVGIS simulation of the same plant paired with the GFS forecasts archived for the same days
  (model output statistics, MOS), so the network learns the errors of the forecasts it receives in operation.
- **Fine-tuning** on k = 1..12 months of plant data freezes the first LSTM layer and divides the learning rate by 10.
  With k = 0 the pre-trained network is used as it is (cold start).

Forecasts are issued at 12:00 local standard time (LST) of day D − 1. The GFS input comes from the latest cycle
available 5 h after its nominal time (12 UTC at GEO, 06 UTC at PIR), with a fallback to earlier cycles.

## Plants and protocol

| | GEO | PIR |
|---|---|---|
| Plant | Simon Solar Farm, Social Circle, Georgia, US (PVDAQ system 9069) | Conj. Pirapora 2, Pirapora, Minas Gerais, Brazil (ONS) |
| Size and mounting | 33 MW AC, fixed tilt 20°, facing south | 329 MW (11 plants), single-axis north-south trackers |
| Pre-training source | PVGIS-ERA5, days from 2016-03-01 to 2021-05-31 | PVGIS-SARAH3, days from 2018-06-03 to 2021-12-31 |
| Plant data available from | 2020-06-01 | 2021-01-01 |
| Test period | 364 days from 2021-06-01 | the 365 days of 2022 |

For each case k = 0..12, the k months before the test period are the plant data (first 80% for training, last 20% for
validation, in chronological order). Each case trains two networks: *Target*, trained from scratch on the k months,
and *Transfer* (PHACT), the pre-trained network fine-tuned on them. The references are persistence (the whole day
D − 1) and smart persistence (the last clear-sky index observed before the issue time, times E).

## Variants

`run_experiments.py` runs seven variants at each plant, with three seeds each (42 runs):

| Variant | Row in the paper | Change with respect to `phact` |
|---|---|---|
| `phact` | PHACT (full model) | — |
| `lstm_baseline` | LSTM baseline | no clear-sky normalization, no A, no NWP input; PVGIS optimal angles |
| `no_nwp` | Without NWP input | no GFS input |
| `pp_pretraining` | Perfect-prognosis pre-training | the pre-training input is κ from 3-h means of the PVGIS irradiance instead of the archived GFS |
| `optimal_angles` | Optimal angles instead of actual mounting | E and the source simulated at the PVGIS optimal angles |
| `no_level_correction` | Without level correction (A ≡ 1) | A = 1 |
| `no_clear_sky_norm` | Without clear-sky normalization (E and A) | the network predicts power / scale directly; keeps the GFS input and the MOS pre-training |

## Repository layout

```
PHACT/
├── data/                       # included data (see data/README.md)
│   ├── processed/              #   hourly power, daily QC and GFS inputs of GEO and PIR
│   └── pvgis_cache/            #   the six PVGIS responses used by the experiments
├── data_collection/            # step 1: plant power and GFS forecasts
│   ├── collect.py              #   command line (check, download, process, status, all)
│   ├── config.yaml             #   sites, periods, QC and GFS settings
│   └── collection/             #   QC, hourly aggregation, GFS download and interpolation
│       └── sources/            #   PVDAQ (GEO) and ONS (PIR) readers
├── phact/                      # the model package
│   ├── solar.py                #   sun position (NOAA algorithm)
│   ├── pvgis.py                #   PVGIS client with disk cache
│   ├── data.py                 #   loads the output of data_collection/
│   ├── source.py               #   PVGIS source series aligned by solar time
│   ├── clearsky.py             #   profile E, clear-sky index κ and level A
│   ├── samples.py              #   day-ahead samples
│   ├── model.py                #   LSTM
│   ├── training.py             #   masked training loop and layer freezing
│   ├── evaluation.py           #   metrics
│   └── experiment.py           #   variants and the full protocol
├── run_experiments.py          # step 2: the 42 runs
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

Step 1 also writes `data/raw/` (the downloaded files, about 2 GB) and `data/logs/`, and step 2 writes `results/`.
These folders are ignored by git.

## Installation

Python 3.12 or later (required by NumPy 2.5 and SciPy 1.18; tested with Python 3.13 on Windows 11). A CUDA GPU is
recommended for step 2.

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the PyTorch build that matches your CUDA version first, following
<https://pytorch.org/get-started/locally/>, then run the line above.

## Reproducing the experiments

### Step 1 (optional): data

The processed data are already in `data/processed/`. This step rebuilds them from the sources:

```bash
cd data_collection
python collect.py check     # tests the access to PVDAQ, ONS and the NCAR THREDDS server (1-2 min)
python collect.py all       # downloads and processes everything: power first, GFS after
cd ..
```

- **Power.** GEO: three files from the PVDAQ bucket of the Open Energy Data Initiative (about 1.8 GB, mostly the
  inverter file). PIR: the hourly generation of the ONS from 2018 to 2022 and the plant registry (about 200 MB).
- **GFS.** About 290,000 small requests to the THREDDS NetCDF Subset Service (4 × 4 grid points around each plant,
  cycles 00/06/12/18 UTC, forecast hours 3 to 48). With 32 parallel requests this takes about two days. The download
  can be stopped with Ctrl+C and resumed by running the same command again; days that failed are retried with
  `python collect.py download --sources gfs --redo-failures`. If the server answers with many 429/503 errors, lower
  `workers` in `config.yaml` (or pass `--workers 8`).
- `python collect.py status` shows what has been downloaded, and
  `python collect.py download --sources gfs --estimate` shows how many GFS requests are still missing.

The processing (the last part of `all`, or `python collect.py process`) writes `data/processed/` again. With the raw
files used for the paper it reproduces the included series; since the folder is versioned, `git status` shows any
difference, for instance after a revision of the source data. The files and their columns are described in
[data/README.md](data/README.md).

### Step 2: experiments

```bash
python run_experiments.py
```

Each run pre-trains the network on the PVGIS source and then trains and tests the 13 cases. The PVGIS responses that
the seven variants need are in `data/pvgis_cache/`, so no download is made; a request that is not there (another
plant or setting) is sent to the PVGIS API and its response is stored in the same folder. On a laptop GPU (RTX 3050,
6 GB) a run takes 10 to 65 minutes, and the 42 runs take about 10 hours with the default of two runs at a time
(`--processes`). Runs that are done are skipped, so the script can be stopped and started again. Subsets can be run
with `--plants`, `--variants` and `--seeds`; a quick check of the whole pipeline is

```bash
python run_experiments.py --plants GEO --variants phact --seeds 0 --epochs 1 --results results/_smoke
```

Each run writes `results/<PLANT>/seed<n>/<variant>/`:

| File | Content |
|---|---|
| `metrics_<variant>.csv` | RMSE, MAE and MBE in p.u. of the nominal power over the daytime hours, nRMSE, RMSE over 24 h and skill against both persistence references, for each model and k |
| `forecasts_<variant>.parquet` | hourly forecasts of the test period: `observed`, `daytime`, `valid_day`, `Persistence`, `SmartPersistence`, `Target_<k>m` and `Transfer_<k>m` |
| `level_A_<variant>.parquet` | level A of each case at the issue time of each test day |
| `curves_<variant>.json` | training and validation losses per epoch and the epoch chosen |
| `run_<variant>.json` | configuration, PVGIS inputs, sample counts and run times; written last, so its presence marks the run as done |

The log of each run is in `results/<PLANT>/logs/`. The metrics are computed over the daytime hours (zenith < 85° at
the middle of the hour) of the valid days of the test period.

Both steps accept other folders through command-line options (`--help`), for example `--data-dir` and
`--pvgis-cache` in `run_experiments.py`.

## Reproducibility notes

- **Seeds.** Pre-training uses the run seed s (0, 1 or 2) and case k uses s + 1000 (k + 1). The paper reports the
  mean over the three seeds.
- **GPU.** The cuDNN LSTM kernels are not bit-for-bit deterministic, so a new run on a GPU gives slightly different
  numbers from those in the paper; the CPU is slower but repeatable on the same machine.
- **Windows.** A run sometimes ends with exit code 0xC0000409 when CUDA shuts down, after all files are written.
  `run_experiments.py` decides success by the presence of `run_<variant>.json`, not by the exit code.
- **Data revisions.** The included data come from PVGIS 5.3 and from ONS files downloaded in October and November
  2026. The providers may revise their data, so a new download (step 1, or a PVGIS request that is not in the cache)
  may give slightly different series.

## Data sources and terms of use

`data/` holds data derived from four public sources: the hourly plant power (aggregated from the 5-min inverter data
at GEO, taken from the hourly ONS generation at PIR) with its daily quality control, the GFS forecasts interpolated to
each plant and to hourly steps, and the PVGIS responses as returned by the API. The raw downloads are not included.
Please cite the sources if you use these data.

| Data | Provider | Terms | In `data/` |
|---|---|---|---|
| GEO power (system 9069) | NREL, PVDAQ Public Datasets, Open Energy Data Initiative (OEDI), <https://data.openei.org/submissions/4568> | CC BY 4.0 | hourly series |
| PIR power | Operador Nacional do Sistema Elétrico (ONS), "Geração por Usina em Base Horária", <https://dados.ons.org.br> | CC BY 4.0 | hourly series |
| GFS 0.25° forecasts | NCEP/NWS/NOAA/U.S. Department of Commerce, "NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive", NSF NCAR Geoscience Data Exchange, dataset d084001, [doi:10.5065/D65D8PWK](https://doi.org/10.5065/D65D8PWK) | CC BY 4.0 | hourly values at each plant |
| PV simulations | European Commission, Joint Research Centre, PVGIS 5.3 (API `seriescalc`) | free use with the acknowledgement "PVGIS © European Communities, 2001-2026" | API responses, unchanged |

The MIT license of this repository covers the code only; the data in `data/` keep the terms of their sources.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{phact,
  title   = {{PHACT}: Physics-Anchored Cold-Start Transfer Learning for Day-Ahead Power Forecasting at Photovoltaic
             Plants Without Training Data},
  author  = {<authors>},
  journal = {<journal>},
  year    = {<year>},
  doi     = {<doi>}
}
```

The archived version of this code is on Zenodo: `<Zenodo DOI, pending>`.

## License

The code is under the MIT license; see [LICENSE](LICENSE). The network, the training loop and the transfer protocol
are adapted from the SolNet reproducibility package, also under the MIT license; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The data in `data/` are not covered by this license (see
[Data sources and terms of use](#data-sources-and-terms-of-use)).
