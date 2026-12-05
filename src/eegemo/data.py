"""Dataset-independent windows with explicit subject, trial, and stimulus identities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WindowDataset:
    x: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    clips: np.ndarray
    stimuli: np.ndarray
    window_seconds: float
    representation: str
    synthetic: bool = False

    def __post_init__(self) -> None:
        if self.representation not in ("bands", "raw"):
            raise ValueError("representation must be 'bands' or 'raw'")
        if self.x.ndim != 3 or 0 in self.x.shape or not np.isfinite(self.x).all():
            raise ValueError("x must be finite nonempty (windows, channels, bands_or_samples)")
        if self.x.dtype.kind != "f":
            raise ValueError("x must contain floating-point values")
        if not np.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        for name in ("labels", "subjects", "clips", "stimuli"):
            values = getattr(self, name)
            if values.shape != (len(self.x),) or values.dtype.kind not in "iu":
                raise ValueError(f"{name} must be a one-dimensional integer array matching x")
            if (values < 0).any():
                raise ValueError(f"{name} must be nonnegative")
        if not np.array_equal(np.unique(self.labels), np.arange(4)):
            raise ValueError("dataset must contain exactly the four target labels 0, 1, 2, 3")
        for subject in np.unique(self.subjects):
            mask = self.subjects == subject
            for clip in np.unique(self.clips[mask]):
                rows = mask & (self.clips == clip)
                if len(np.unique(self.labels[rows])) != 1 or len(np.unique(self.stimuli[rows])) != 1:
                    raise ValueError("each (subject, clip) must have one label and stimulus")

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, x=self.x, labels=self.labels, subjects=self.subjects,
            clips=self.clips, stimuli=self.stimuli, window_seconds=self.window_seconds,
            representation=self.representation, synthetic=self.synthetic,
        )

    @classmethod
    def load(cls, path: str | Path) -> WindowDataset:
        with np.load(path, allow_pickle=False) as archive:
            return cls(
                x=archive["x"], labels=archive["labels"], subjects=archive["subjects"],
                clips=archive["clips"], stimuli=archive["stimuli"],
                window_seconds=float(archive["window_seconds"].item()),
                representation=str(archive["representation"].item()),
                synthetic=bool(archive["synthetic"].item()),
            )


def synthetic_dataset(
    representation: str = "bands",
    seed: int = 0,
    n_subjects: int = 5,
    clips_per_class: int = 3,
    windows_per_clip: int = 4,
    n_channels: int = 8,
) -> WindowDataset:
    """Generate an intentionally learnable engineering fixture, not physiological EEG."""
    if representation not in ("bands", "raw"):
        raise ValueError("representation must be 'bands' or 'raw'")
    if n_subjects < 3 or clips_per_class < 2 or windows_per_clip < 1 or n_channels < 1:
        raise ValueError("need >=3 subjects, >=2 clips/class, and positive windows/channels")
    rng = np.random.default_rng(seed)
    width = 5 if representation == "bands" else 128
    templates = rng.normal(size=(4, n_channels, width))
    if representation == "raw":
        time = np.arange(width) / 128
        templates = np.stack([
            rng.uniform(0.7, 1.3, (n_channels, 1)) * np.sin(2 * np.pi * freq * time)
            for freq in (6, 10, 18, 30)
        ])
    examples, labels, subjects, clips = [], [], [], []
    for subject in range(n_subjects):
        offset = rng.normal(scale=0.4, size=(n_channels, 1))
        for label in range(4):
            for clip in range(clips_per_class):
                stimulus = label * clips_per_class + clip
                clip_offset = rng.normal(scale=0.15, size=(n_channels, width))
                for _ in range(windows_per_clip):
                    examples.append(
                        templates[label] + offset + clip_offset
                        + rng.normal(scale=0.1, size=(n_channels, width))
                    )
                    labels.append(label)
                    subjects.append(subject)
                    clips.append(stimulus)
    return WindowDataset(
        x=np.asarray(examples, dtype=np.float32), labels=np.asarray(labels),
        subjects=np.asarray(subjects), clips=np.asarray(clips), stimuli=np.asarray(clips),
        window_seconds=1.0, representation=representation, synthetic=True,
    )
