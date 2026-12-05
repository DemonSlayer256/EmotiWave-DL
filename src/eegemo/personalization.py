"""Persisted calibration state for either neural embeddings or a feature-only control."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import PrototypeClassifier, SubjectStandardizer

Encoder = Callable[[np.ndarray], np.ndarray]


def flatten_control(x: np.ndarray) -> np.ndarray:
    """Non-deep control: no learned representation and no emotion-validity claim."""
    return x.reshape(len(x), -1)


@dataclass
class PersonalizedClassifier:
    encoder: Encoder
    standardizer: SubjectStandardizer
    classifier: PrototypeClassifier

    @classmethod
    def calibrate(
        cls, x: np.ndarray, y: np.ndarray, clips: np.ndarray,
        encoder: Encoder = flatten_control, metric: str = "cosine",
    ) -> PersonalizedClassifier:
        if not np.array_equal(np.unique(y), np.arange(4)):
            raise ValueError("calibration requires all four target classes")
        standardizer = SubjectStandardizer().fit(x)
        classifier = PrototypeClassifier(metric).fit(
            encoder(standardizer.transform(x)), y, groups=clips,
        )
        return cls(encoder, standardizer, classifier)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classifier.predict(self.encoder(self.standardizer.transform(x)))

    def save(self, path: str | Path) -> None:
        """Store target statistics/prototypes, not encoder weights or raw recordings."""
        np.savez_compressed(
            path, schema_version=1, mean=self.standardizer.mean_,
            std=self.standardizer.std_, feature_shape=self.standardizer.feature_shape_,
            classes=self.classifier.classes_, prototypes=self.classifier.prototypes_,
            metric=self.classifier.metric,
        )

    @classmethod
    def load(
        cls, path: str | Path, encoder: Encoder = flatten_control,
    ) -> PersonalizedClassifier:
        """Restore using the exact same encoder used during calibration."""
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["schema_version"].item()) != 1:
                raise ValueError("unsupported calibration schema")
            shape = archive["feature_shape"]
            if shape.ndim != 1 or shape.dtype.kind not in "iu" or (shape <= 0).any():
                raise ValueError("invalid calibration feature shape")
            standardizer = SubjectStandardizer()
            standardizer.feature_shape_ = tuple(int(value) for value in shape)
            standardizer.mean_ = archive["mean"]
            standardizer.std_ = archive["std"]
            width = int(np.prod(shape))
            if (
                standardizer.mean_.shape != (width,) or standardizer.std_.shape != (width,)
                or not np.isfinite(standardizer.mean_).all()
                or not np.isfinite(standardizer.std_).all()
                or (standardizer.std_ <= 0).any()
            ):
                raise ValueError("invalid calibration normalization state")
            classifier = PrototypeClassifier(str(archive["metric"].item()))
            classifier.classes_ = archive["classes"]
            classifier.prototypes_ = archive["prototypes"]
            classifier._validate_embeddings(classifier.prototypes_)
            if not np.array_equal(classifier.classes_, np.arange(4)) or len(classifier.prototypes_) != 4:
                raise ValueError("invalid calibration classes/prototypes")
        return cls(encoder, standardizer, classifier)
