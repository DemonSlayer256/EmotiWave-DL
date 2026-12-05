"""Leak-free evaluation splits.

Calibration and test data for a target subject always come from *different clips*,
and the target subject is never part of the pretraining pool.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from .data import WindowDataset


@dataclass(frozen=True)
class CalibrationSplit:
    subject: int
    k: int
    calib_clips: tuple[int, ...]
    test_clips: tuple[int, ...]


def clip_disjoint_splits(clip_labels: Sequence[int], k: int, subject: int = -1) -> Iterator[CalibrationSplit]:
    """Enumerate all ways to pick k calibration clips per class; remaining clips of those classes are test.

    clip_labels: target class index per clip (-1 = excluded clip).
    Every class must have more than k clips so that at least one unseen clip remains for testing.
    """
    labels = np.asarray(clip_labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or (labels < -1).any():
        raise ValueError("clip_labels must be a one-dimensional integer array with -1 for exclusions")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    classes = sorted(int(c) for c in np.unique(labels) if c >= 0)
    if not classes:
        raise ValueError("no included classes")
    per_class = {c: np.flatnonzero(labels == c).tolist() for c in classes}
    for c, clips in per_class.items():
        if len(clips) <= k:
            raise ValueError(f"class {c} has {len(clips)} clips; need > k={k} for a clip-disjoint test set")
    combos = [list(itertools.combinations(per_class[c], k)) for c in classes]
    for choice in itertools.product(*combos):
        calib = tuple(sorted(i for group in choice for i in group))
        test = tuple(sorted(i for c in classes for i in per_class[c] if i not in calib))
        yield CalibrationSplit(subject, k, calib, test)


def leave_one_subject_out(subjects: Sequence[int]) -> Iterator[tuple[int, list[int]]]:
    """Yield (target_subject, pretraining_subjects) with the target excluded."""
    subjects = list(subjects)
    for s in subjects:
        yield s, [t for t in subjects if t != s]


def assert_no_leakage(split: CalibrationSplit, pretrain_subjects: Sequence[int]) -> None:
    if set(split.calib_clips) & set(split.test_clips):
        raise AssertionError("calibration and test clips overlap")
    if split.subject in set(pretrain_subjects):
        raise AssertionError("target subject present in pretraining pool")


@dataclass(frozen=True)
class ExperimentPartition:
    train: np.ndarray
    validation: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    source_stimulus_holdout: bool

    def validate(self, data: WindowDataset) -> None:
        groups = (self.train, self.validation, self.calibration, self.test)
        for indices in groups:
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0:
                raise ValueError("every partition must have nonempty one-dimensional integer indices")
            if (indices < 0).any() or (indices >= len(data.x)).any():
                raise ValueError("partition index out of bounds")
            if len(np.unique(indices)) != len(indices):
                raise ValueError("duplicate windows in partition")
            if not np.array_equal(np.unique(data.labels[indices]), np.arange(4)):
                raise ValueError("every partition must contain all four classes")
        for a, b in itertools.combinations(groups, 2):
            if np.intersect1d(a, b).size:
                raise ValueError("window overlap between partitions")
        train_subjects = set(data.subjects[self.train])
        validation_subjects = set(data.subjects[self.validation])
        target_subjects = set(data.subjects[self.calibration])
        if len(target_subjects) != 1 or target_subjects != set(data.subjects[self.test]):
            raise ValueError("calibration and test must belong to the same single target subject")
        if train_subjects & validation_subjects or target_subjects & (train_subjects | validation_subjects):
            raise ValueError("training, validation, and target subjects must be disjoint")
        if set(data.clips[self.calibration]) & set(data.clips[self.test]):
            raise ValueError("target calibration/test clips overlap")
        if set(data.stimuli[self.calibration]) & set(data.stimuli[self.test]):
            raise ValueError("target calibration/test stimuli overlap, including repeated trials")
        if self.source_stimulus_holdout:
            source = np.concatenate((self.train, self.validation))
            if set(data.stimuli[source]) & set(data.stimuli[self.test]):
                raise ValueError("test stimuli appear in source training or validation")


def experiment_partition(
    data: WindowDataset,
    target_subject: int,
    validation_subject: int,
    k: int,
    fold: int = 0,
    source_stimulus_holdout: bool = False,
) -> ExperimentPartition:
    """Select one deterministic calibration rotation with a separate source-validation user."""
    if target_subject == validation_subject:
        raise ValueError("validation subject must differ from target")
    if fold < 0:
        raise ValueError("fold must be nonnegative")
    if not {target_subject, validation_subject} <= set(data.subjects):
        raise ValueError("target/validation subject not present")
    target = data.subjects == target_subject
    clips = np.unique(data.clips[target])
    labels = [int(data.labels[target & (data.clips == clip)][0]) for clip in clips]
    choices = clip_disjoint_splits(labels, k, subject=target_subject)
    selected = next(itertools.islice(choices, fold, fold + 1), None)
    if selected is None:
        raise ValueError("fold exceeds the available calibration rotations")
    calibration = np.flatnonzero(target & np.isin(data.clips, clips[list(selected.calib_clips)]))
    test = np.flatnonzero(target & np.isin(data.clips, clips[list(selected.test_clips)]))
    train_mask = ~np.isin(data.subjects, [target_subject, validation_subject])
    validation_mask = data.subjects == validation_subject
    if source_stimulus_holdout:
        allowed = ~np.isin(data.stimuli, data.stimuli[test])
        train_mask &= allowed
        validation_mask &= allowed
    partition = ExperimentPartition(
        train=np.flatnonzero(train_mask), validation=np.flatnonzero(validation_mask),
        calibration=calibration, test=test, source_stimulus_holdout=source_stimulus_holdout,
    )
    partition.validate(data)
    return partition
