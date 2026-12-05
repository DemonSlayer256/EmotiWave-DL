"""Harmonization of dataset-specific emotion categories to the 4 target classes."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from . import TARGET_CLASSES

# Dataset category -> target class. Categories not listed are excluded from the 4-class task.
LABEL_MAPS: dict[str, dict[str, str]] = {
    "faced": {"joy": "happy", "sadness": "sad", "fear": "fear", "anger": "anger"},
    # MPED: "happy" = joy + funny merged (project decision, see docs/datasets.md).
    "mped": {"joy": "happy", "funny": "happy", "sadness": "sad", "fear": "fear", "anger": "anger"},
    "thu_ep": {"joy": "happy", "sadness": "sad", "fear": "fear", "anger": "anger"},
}

CLASS_TO_INDEX = {c: i for i, c in enumerate(TARGET_CLASSES)}


def harmonize(categories: Sequence[str], dataset: str, mapping: Mapping[str, str] | None = None) -> np.ndarray:
    """Map per-clip categories to target class indices; excluded clips get -1."""
    mapping = LABEL_MAPS[dataset] if mapping is None else mapping
    return np.array([CLASS_TO_INDEX[mapping[c]] if c in mapping else -1 for c in categories], dtype=int)
