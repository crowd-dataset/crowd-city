"""Step frequency of a pedestrian track from its sequence of boxes (no video needed).

The box of a walking person widens and narrows with every step. Signals: log(width / height) and log(width), each with
a centred moving average removed; spectrum: mean of their two normalised Lomb-Scargle spectra. The step frequency is
the highest local maximum inside the step band. Octave rule: if half that frequency is also in the band and has enough
power, the half is taken (the spectrum can peak at twice the step frequency). Quality q: power of the peak over the
median power.
"""
import numpy as np
from scipy.signal import lombscargle

DETREND_SECONDS = 1.0          # window of the moving average
LOWEST_HZ, HIGHEST_HZ = 0.5, 4.5
HIGHEST_RATE_SHARE = 0.45      # the spectrum ends at this share of the frame rate if that is below HIGHEST_HZ
RESOLUTION_HZ = 0.01
STEP_BAND = (1.3, 2.7)         # Hz
OCTAVE_SHARE = 0.5             # least power of the half frequency, as a share of the peak's
MINIMUM_ROWS = 10              # shorter tracks have no step frequency
GRID = np.round(np.arange(LOWEST_HZ, HIGHEST_HZ, RESOLUTION_HZ), 2)


def spectrum(t, x, freqs):
    """Lomb-Scargle spectrum of x at the times t, with sum 1."""
    x = x - x.mean()
    if x.std() == 0:
        return np.zeros_like(freqs)
    p = lombscargle(t, x, 2 * np.pi * freqs)
    return p / p.sum()


def detrend(t, x, window=DETREND_SECONDS):
    out = np.empty_like(x)
    for i, ti in enumerate(t):
        s = np.abs(t - ti) <= window / 2
        out[i] = x[i] - x[s].mean()
    return out


def box_spectrum(t, w, h, fps):
    """Frequencies and the mean spectrum of the two box signals."""
    freqs = np.arange(LOWEST_HZ, min(HIGHEST_HZ, HIGHEST_RATE_SHARE * fps), RESOLUTION_HZ)
    return freqs, (spectrum(t, detrend(t, np.log(w / h)), freqs) + spectrum(t, detrend(t, np.log(w)), freqs)) / 2


def _local_maxima(freqs, power):
    band = (freqs >= STEP_BAND[0]) & (freqs <= STEP_BAND[1])
    return np.r_[False, (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:]), False] & band


def step_frequency(t, w, h, fps):
    """(step frequency in Hz, quality q); no value if the band has no local maximum."""
    freqs, power = box_spectrum(t, w, h, fps)
    maxima = _local_maxima(freqs, power)
    if not maxima.any():
        return np.nan, 0.0
    i = np.argmax(np.where(maxima, power, -1))
    f = freqs[i]
    if f / 2 >= STEP_BAND[0]:
        j = np.argmin(np.abs(freqs - f / 2))
        if power[j] >= OCTAVE_SHARE * power[i]:
            f, i = freqs[j], j
    return f, power[i] / np.median(power)


def spectral_features(t, w, h, fps):
    """What the definitions of a valid step frequency need: the three highest local maxima in the step band (frequency
    and power over the median), the power at half and twice the first, whether the octave rule applies, the distance of
    the first from the band's edges, and the spectrum on GRID."""
    freqs, power = box_spectrum(t, w, h, fps)
    highest = min(HIGHEST_HZ, HIGHEST_RATE_SHARE * fps)
    median = float(np.median(power)) or 1e-12
    found = np.where(_local_maxima(freqs, power))[0]
    top = found[np.argsort(power[found])[::-1][:3]] if len(found) else []
    peaks = [(float(freqs[i]), float(power[i] / median)) for i in top] + [(np.nan, np.nan)] * (3 - len(top))
    out = {"pmed": median, "f1": peaks[0][0], "p1": peaks[0][1], "f2": peaks[1][0], "p2": peaks[1][1],
           "f3": peaks[2][0], "p3": peaks[2][1], "octave": 0, "p_half": np.nan, "p_double": np.nan,
           "edge_lo": np.nan, "edge_hi": np.nan, "peak_raw": np.nan}
    if len(top):
        i = top[0]
        f = freqs[i]
        out["peak_raw"] = float(f)
        half = int(np.argmin(np.abs(freqs - f / 2)))
        out["p_half"] = float(power[half] / median)
        if 2 * f < highest:
            out["p_double"] = float(power[int(np.argmin(np.abs(freqs - 2 * f)))] / median)
        if f / 2 >= STEP_BAND[0] and power[half] >= OCTAVE_SHARE * power[i]:
            out["octave"] = 1
        out["edge_lo"] = float(f - STEP_BAND[0])
        out["edge_hi"] = float(STEP_BAND[1] - f)
    full = np.full(len(GRID), np.nan)
    full[: len(freqs)] = power[: len(GRID)]
    return out, full
