"""Mel filter banks and pitch conversions, ported from librosa so it is not a dependency.

The Mel-Band RoFormers derive their band layout, and so their checkpoint shapes, from
which weights are above zero. Some of those are rounding residue around 1e-18: keep the
operations and their order as they are, so every array stays bit-identical to librosa's.
"""

import numpy as np

# Slaney's scale: linear below 1 kHz, logarithmic above.
_HZ_PER_MEL = 200.0 / 3
_LOG_START_HZ = 1000.0
_LOG_START_MEL = _LOG_START_HZ / _HZ_PER_MEL
_LOG_STEP = np.log(6.4) / 27.0


def hz_to_mel(frequencies) -> np.ndarray:
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    mels = frequencies / _HZ_PER_MEL
    log = frequencies >= _LOG_START_HZ
    mels[log] = _LOG_START_MEL + np.log(frequencies[log] / _LOG_START_HZ) / _LOG_STEP
    return mels


def mel_to_hz(mels) -> np.ndarray:
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    frequencies = _HZ_PER_MEL * mels
    log = mels >= _LOG_START_MEL
    frequencies[log] = _LOG_START_HZ * np.exp(_LOG_STEP * (mels[log] - _LOG_START_MEL))
    return frequencies


def mel_filters(
    sr: float,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
    norm: str | None = "slaney",
) -> np.ndarray:
    """Triangular filters, float32, shape (n_mels, n_fft // 2 + 1).

    ``norm="slaney"`` gives each filter a constant energy, ``None`` a peak of 1.
    """
    if norm not in ("slaney", None):
        raise ValueError(f"Unknown mel filter norm: {norm!r}")
    if fmax is None:
        fmax = float(sr) / 2
    n_mels = int(n_mels)
    weights = np.zeros((n_mels, int(1 + n_fft // 2)), dtype=np.float32)

    bin_hz = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin)[0], hz_to_mel(fmax)[0], n_mels + 2))
    widths = np.diff(edges)
    ramps = np.subtract.outer(edges, bin_hz)
    for i in range(n_mels):
        rising = -ramps[i] / widths[i]
        falling = ramps[i + 2] / widths[i + 1]
        weights[i] = np.maximum(0, np.minimum(rising, falling))

    if norm == "slaney":
        weights *= (2.0 / (edges[2:] - edges[:-2]))[:, np.newaxis]
    return weights


def hz_to_midi(frequencies):
    return 12 * (np.log2(np.asanyarray(frequencies)) - np.log2(440.0)) + 69


def midi_to_hz(notes):
    return 440.0 * (2.0 ** ((np.asanyarray(notes) - 69.0) / 12.0))
