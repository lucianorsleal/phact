"""Aggregation of sub-hourly series into hourly means."""

from __future__ import annotations

import pandas as pd


def hour_start(t_utc: pd.DatetimeIndex, label: str, step: pd.Timedelta, tz_lst: str = "UTC") -> pd.DatetimeIndex:
    """Local clock hour [t, t+1h) to which each sample belongs (returned in UTC).

    label='end'  : the sample at t represents [t-step, t)  -> hour = floor(t - step)
    label='start': the sample at t represents [t, t+step)  -> hour = floor(t)
    The rounding is done in local standard time, which matters in time zones with a half-hour offset (UTC+09:30):
    there the local hours start at hh:30 UTC.
    """
    t_utc = pd.DatetimeIndex(t_utc)
    if label == "end":
        t = t_utc - step
    elif label == "start":
        t = t_utc
    else:
        raise ValueError(f"invalid interval_label: {label!r} (use 'start' or 'end')")
    return t.tz_convert(tz_lst).floor("h").tz_convert("UTC")


def tz_fraction_h(tz_lst: str) -> float:
    """Fractional part of the local time zone offset in hours (0.5 for UTC+09:30)."""
    off = pd.Timestamp("2020-01-01", tz=tz_lst).utcoffset().total_seconds() / 3600.0
    return off % 1.0


class HourlyAccumulator:
    """Accumulates hourly sums and counts per column, in chunks (for large files)."""

    def __init__(self):
        self.sums = None
        self.counts = None

    def add(self, data: pd.DataFrame, hours: pd.DatetimeIndex) -> None:
        data = data.astype("float64")
        g = data.groupby(hours)
        s = g.sum(min_count=1)
        c = g.count()
        if self.sums is None:
            self.sums, self.counts = s, c
        else:
            self.sums = self.sums.add(s, fill_value=0)
            self.counts = self.counts.add(c, fill_value=0)

    def result(self, samples_per_hour: float):
        """(mean, availability) per hour and column."""
        if self.sums is None:
            return pd.DataFrame(), pd.DataFrame()
        sums = self.sums.sort_index()
        counts = self.counts.reindex_like(sums).fillna(0)
        mean = sums / counts.where(counts > 0)
        avail = (counts / samples_per_hour).clip(upper=1.0)
        return mean, avail
