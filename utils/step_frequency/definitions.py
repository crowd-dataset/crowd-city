"""When a track has a valid step frequency, and the tables of the valid ones.

Three definitions over the same spectra: v1, the first one; v2, the one used (chosen before any value of a locality
existed, from simulated tracks, vehicles as tracks without a gait, and lidar speed); strict, a narrower v2. v2 and
strict leave riders out: a person whose box overlaps a bicycle or motorcycle box in enough of its frames.
"""
import numpy as np
import pandas as pd

from utils.step_frequency.spectrum import STEP_BAND

RIDER_SHARE = 0.2      # a track is a rider's from this share of frames with an overlapping bicycle or motorcycle box
NULL_QUANTILE = 0.999  # the quality of v2 is exceeded by one simulated track without a gait in a thousand
# quality q, lowest and highest peak (Hz), power of the first over the second peak, duration (s), box height (share of
# the frame height), riders left out
DEFINITIONS = {"v1": dict(quality=9.809912655253058, low=None, high=None, dominance=None, seconds=3.0, height=0.08,
                          riders_out=False),
               "v2": dict(quality=20.58, low=1.40, high=2.60, dominance=1.0, seconds=3.0, height=0.08,
                          riders_out=True),
               "strict": dict(quality=20.58, low=1.45, high=2.55, dominance=1.5, seconds=4.0, height=0.10,
                              riders_out=True)}
# What a definition had to meet (tools/full_run/step_frequency/): share of frequency error on simulated tracks, rank
# correlation with lidar speed on Waymo, and share of vehicles that get a step frequency
LARGEST_SYNTHETIC_ERROR = 0.02
LOWEST_LIDAR_RANK_CORRELATION = 0.31
LARGEST_VEHICLE_SHARE = 0.01
# Least number of tracks of a locality in the analysis of step frequency by itself
LOCALITY_THRESHOLDS = {"primary": {"crossers": 30, "other": 100}, "low": {"crossers": 20, "other": 50},
                       "high": {"crossers": 50, "other": 200}}
SUMS = ["v", "c", "c2", "hv", "hv2", "chv", "h", "h2", "h_v", "nlow", "c_nolow", "c2_nolow"]


def band_margin(definition):
    """Distance of the lowest accepted peak from the edge of the step band (Hz)."""
    low = DEFINITIONS[definition]["low"]
    return 0.0 if low is None else round(low * 100) / 100 - STEP_BAND[0]


def validity(d, definition):
    """(valid, kept) per track: valid step frequency, and whether the definition counts the track at all."""
    rule = DEFINITIONS[definition]
    valid = (d.cad_v1.notna() & (d.q_v1 >= rule["quality"]) & (d.dur_s >= rule["seconds"])
             & (d.med_h >= rule["height"]))
    if rule["low"] is not None:
        peak = np.round(d.peak_raw.fillna(-9) * 100)      # compared in whole hundredths of a hertz
        dominance = np.where(d.p2.notna() & (d.p2 > 0), d.p1 / d.p2.where(d.p2 > 0, 1), np.inf)
        valid &= ((peak >= round(rule["low"] * 100)) & (peak <= round(rule["high"] * 100))
                  & (dominance >= rule["dominance"]))
    kept = ~(d.rider_share.fillna(0) >= RIDER_SHARE) if rule["riders_out"] else pd.Series(True, index=d.index)
    return valid, kept


def is_crosser(d):
    """A track counted as a crossing by the box rule or picked by the road rule."""
    return (d.rule_d == 1) | (d.selected == 1)


def track_table(d, definition):
    """The valid tracks of a definition: one row per track with its step frequency (cad_hz)."""
    valid, kept = validity(d, definition)
    t = d.assign(crosser=is_crosser(d))[kept & valid]
    t = t[["stem", "loc", "track", "rule_d", "selected", "dur_s", "rows", "med_h", "cad_v1", "q_v1", "vx", "crosser"]]
    return t.rename(columns={"cad_v1": "cad_hz", "q_v1": "q", "vx": "x_slope"})


def segment_sums(d, definition):
    """Sums over the valid tracks per segment and group (crossers, other), from which every locality mean follows."""
    valid, kept = validity(d, definition)
    e = d[kept].copy()
    v = valid[kept]
    e["measure"] = np.where(is_crosser(e), "crossers", "other")
    e["v"] = v.astype(float)
    e["c"] = np.where(v, e.cad_v1, 0.0)
    e["c2"] = e.c ** 2
    e["hv"] = np.where(v, e.med_h, 0.0)
    e["hv2"] = e.hv ** 2
    e["chv"] = e.c * e.hv
    e["h"] = e.med_h
    e["h2"] = e.med_h ** 2
    e["h_v"] = e.med_h * e.v
    low = v & (e.cad_v1 <= 1.35)         # superset of the tracks to which the octave rule applied
    e["nlow"] = low.astype(float)
    e["c_nolow"] = np.where(low, 0.0, e.c)
    e["c2_nolow"] = e.c_nolow ** 2
    groups = e.groupby(["stem", "measure"], sort=False, observed=True)
    out = groups[SUMS].sum()
    out["n_all"] = groups.size()
    out["loc"] = groups["loc"].first()
    out["rate_source"] = groups["rate_source"].first() if "rate_source" in e else ""
    return out.reset_index().rename(columns={"v": "n_valid"})
