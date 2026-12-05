"""Differential entropy (DE) band features from raw EEG.

DE of a band-limited signal assumed Gaussian: 0.5 * log(2*pi*e*var)  (Duan et al., NER 2013).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 31.0),
    "gamma": (31.0, 45.0),
}


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def differential_entropy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    with np.errstate(invalid="ignore", over="ignore"):
        var = np.var(np.asarray(x, dtype=np.float64), axis=axis, dtype=np.float64)
    invalid = ~np.isfinite(var) | (var <= 0)
    if np.any(invalid):
        index = tuple(int(i) for i in np.unravel_index(int(np.flatnonzero(invalid)[0]), np.shape(var)))
        raise ValueError(f"DE variance must be finite and positive; invalid index {index}")
    return 0.5 * (np.log(2 * np.pi * np.e) + np.log(var))


def de_features(
    eeg: np.ndarray,
    fs: float,
    window_s: float = 1.0,
    bands: dict[str, tuple[float, float]] = BANDS,
) -> np.ndarray:
    """Compute DE per non-overlapping window.

    eeg: (channels, samples) for a single clip.
    Returns: (windows, channels, bands).
    """
    if eeg.ndim != 2:
        raise ValueError(f"expected (channels, samples), got {eeg.shape}")
    win = int(round(window_s * fs))
    n_win = eeg.shape[1] // win
    if n_win == 0:
        raise ValueError("clip shorter than one window")
    out = np.empty((n_win, eeg.shape[0], len(bands)), dtype=np.float32)
    for b, (name, (lo, hi)) in enumerate(bands.items()):
        filt = bandpass(eeg, fs, lo, hi)[:, : n_win * win]
        try:
            entropy = differential_entropy(filt.reshape(eeg.shape[0], n_win, win), axis=-1)
        except ValueError as exc:
            raise ValueError(f"band {name}, index is (channel, window): {exc}") from exc
        out[:, :, b] = entropy.T
    return out
