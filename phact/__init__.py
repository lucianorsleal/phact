"""PHACT: day-ahead PV power forecasting for a new plant, pre-trained on a PVGIS simulation of the same plant.

The forecast is P̂ = min(E · A · clip(κ̂', 0, 1.6), 1): E is the clear-sky profile of the plant (PVGIS, actual
mounting), A is the online level-correction factor and κ̂' is predicted by an LSTM fed with the GFS forecast.

Modules:
  solar       sun position and solar noon (NOAA algorithm)
  pvgis       PVGIS download with disk cache and conversion of the time stamps to hourly intervals
  data        measured plant series and day-ahead GFS inputs (output of data_collection/)
  source      PVGIS series at the plant location, aligned by solar time (the pre-training source domain)
  clearsky    clear-sky profile E, clear-sky index κ and level-correction factor A
  samples     day-ahead samples (24 h of input -> the 24 h of day D), issued at 12:00 LST of D-1
  model       LSTM (3 x 400, dropout 0.5, linear layer -> 24 outputs)
  training    masked training loop, best epoch by validation, layer freezing, optional OneCycle schedule
  evaluation  metrics in p.u. of the nominal power over the daytime hours
  experiment  variants and the full protocol (source, cases from 0 to 12 months, references)
"""
