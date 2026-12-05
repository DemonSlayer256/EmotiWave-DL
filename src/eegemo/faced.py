"""FACED loader for the provided DE features (Synapse syn50614194, EEG_Features/DE/*.pkl).

Documented DE layout (Chen et al., Sci. Data 2023): VideoNum x ElecNum x TrialDur x FreqBand = 28 x 32 x 30 x 5
(last 30 s of each clip, 1 s windows). Clip order matches CBraMod's preprocessing_faced.py labels;
still confirm against Supplementary Table S1 before reporting results.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .labels import harmonize

# 28 clips grouped by category: 3 each except neutral (4).
FACED_CLIP_CATEGORIES: list[str] = (
    ["anger"] * 3 + ["disgust"] * 3 + ["fear"] * 3 + ["sadness"] * 3 + ["neutral"] * 4
    + ["amusement"] * 3 + ["inspiration"] * 3 + ["joy"] * 3 + ["tenderness"] * 3
)
N_CLIPS = 28
N_CHANNELS = 32
N_BANDS = 5


def clip_labels() -> np.ndarray:
    """Target class index per clip (-1 for clips excluded from the 4-class task)."""
    return harmonize(FACED_CLIP_CATEGORIES, "faced")


def load_subject_de(path: str | Path) -> np.ndarray:
    """Load one subject's DE features (clips, channels, windows, bands) -> (clips, windows, channels, bands)."""
    with open(path, "rb") as f:
        arr = np.asarray(pickle.load(f), dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != N_CLIPS or arr.shape[-1] != N_BANDS:
        raise ValueError(f"unexpected FACED DE shape {arr.shape}; check file format")
    return arr.transpose(0, 2, 1, 3)


def list_subject_files(root: str | Path) -> list[Path]:
    return sorted(Path(root).glob("*.pkl"))
