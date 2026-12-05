"""Gradient-free subject calibration: feature standardization + prototype classifier.

Normalization statistics are fitted on the target subject's calibration data only.
"""

from __future__ import annotations

import numpy as np


class SubjectStandardizer:
    """Calibration-only input z-scoring; this does not implement hidden-layer AdaBN."""

    def fit(self, x: np.ndarray) -> "SubjectStandardizer":
        if x.ndim < 2 or 0 in x.shape or not np.isfinite(x).all():
            raise ValueError("calibration inputs must be finite and nonempty")
        self.feature_shape_ = x.shape[1:]
        flat = x.reshape(x.shape[0], -1)
        self.mean_ = flat.mean(axis=0)
        self.std_ = flat.std(axis=0) + 1e-6
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mean_"):
            raise ValueError("standardizer is not fitted")
        if x.shape[1:] != self.feature_shape_ or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("inputs must be finite, nonempty, and match the fitted feature shape")
        shape = x.shape
        return ((x.reshape(shape[0], -1) - self.mean_) / self.std_).reshape(shape)


class PrototypeClassifier:
    """Nearest class-mean classifier in embedding space (cosine or euclidean)."""

    def __init__(self, metric: str = "cosine"):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(metric)
        self.metric = metric

    def _normalize(self, z: np.ndarray) -> np.ndarray:
        if self.metric == "cosine":
            return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
        return z

    def fit(
        self, z: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None,
    ) -> "PrototypeClassifier":
        """Fit means, optionally giving each calibration clip equal weight."""
        self._validate_embeddings(z)
        if y.shape != (len(z),) or y.dtype.kind not in "iu" or (y < 0).any():
            raise ValueError("labels must be nonnegative integers matching embeddings")
        if groups is not None:
            if groups.shape != y.shape or groups.dtype.kind not in "iu":
                raise ValueError("groups must be integer clip identifiers matching labels")
            for group in np.unique(groups):
                if len(np.unique(y[groups == group])) != 1:
                    raise ValueError("each calibration clip must have exactly one label")
        self.classes_ = np.unique(y)
        z = self._normalize(z)
        if groups is not None:
            clip_ids = np.unique(groups)
            z = np.stack([z[groups == clip].mean(axis=0) for clip in clip_ids])
            y = np.array([y[groups == clip][0] for clip in clip_ids])
        self.prototypes_ = self._normalize(np.stack([z[y == c].mean(axis=0) for c in self.classes_]))
        return self

    @staticmethod
    def _validate_embeddings(z: np.ndarray) -> None:
        if z.ndim != 2 or 0 in z.shape or not np.isfinite(z).all():
            raise ValueError("embeddings must be a finite nonempty matrix")

    def decision_function(self, z: np.ndarray) -> np.ndarray:
        if not hasattr(self, "prototypes_"):
            raise ValueError("prototype classifier is not fitted")
        self._validate_embeddings(z)
        if z.shape[1] != self.prototypes_.shape[1]:
            raise ValueError("embedding dimension differs from calibration")
        z = self._normalize(z)
        if self.metric == "cosine":
            return z @ self.prototypes_.T
        return -((z[:, None, :] - self.prototypes_[None]) ** 2).sum(-1)

    def predict(self, z: np.ndarray) -> np.ndarray:
        scores = self.decision_function(z)
        return self.classes_[np.argmax(scores, axis=1)]
