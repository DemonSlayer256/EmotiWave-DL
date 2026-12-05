"""Build the project's window dataset from the FACED BIDS EEG recordings."""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import TARGET_CLASSES
from .data import WindowDataset
from .faced import FACED_CLIP_CATEGORIES
from .features import BANDS, de_features
from .labels import harmonize

TAIL_SECONDS = 30.0
WINDOW_SECONDS = 1.0
CHANNEL_NAMES = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T3", "T4", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "T5", "T6", "PO3", "PO4", "Oz", "O1", "O2",
)
CHANNEL_ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
EXCLUDED_CHANNELS = {"A1", "A2", "HEOR", "HEOL"}
N_CHANNELS = len(CHANNEL_NAMES)


@dataclass(frozen=True)
class Trial:
    video_index: int
    onset: float
    duration: float
    label: int


def _read_target_trials(events_path: Path) -> list[Trial]:
    with events_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    video_rows: dict[int, dict[str, str]] = {}
    for row in rows:
        raw_index = (row.get("video_index") or "").strip()
        if not raw_index or raw_index.casefold() == "n/a":
            continue
        try:
            video_index = int(raw_index)
        except ValueError as exc:
            raise ValueError(f"invalid video_index {raw_index!r} in {events_path}") from exc
        if not 1 <= video_index <= len(FACED_CLIP_CATEGORIES):
            raise ValueError(f"video_index {video_index} is out of range in {events_path}")
        if video_index in video_rows:
            raise ValueError(f"duplicate video_index {video_index} in {events_path}")
        video_rows[video_index] = row

    expected_indices = set(range(1, len(FACED_CLIP_CATEGORIES) + 1))
    if set(video_rows) != expected_indices:
        missing = sorted(expected_indices - set(video_rows))
        raise ValueError(f"expected all 28 video events in {events_path}; missing {missing}")

    trials = []
    for video_index, category in enumerate(FACED_CLIP_CATEGORIES, start=1):
        label = int(harmonize([category], "faced")[0])
        if label < 0:
            continue
        row = video_rows[video_index]
        event_category = (row.get("emotion_label") or "").strip().casefold()
        if event_category != category.casefold():
            raise ValueError(
                f"video {video_index} label mismatch in {events_path}: "
                f"expected {category!r}, found {event_category!r}"
            )
        try:
            onset = float(row["onset"])
            duration = float(row["duration"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid onset or duration for video {video_index} in {events_path}") from exc
        if not np.isfinite(onset) or not np.isfinite(duration) or onset < 0 or duration < TAIL_SECONDS:
            raise ValueError(
                f"video {video_index} has invalid onset/duration in {events_path}: "
                f"{onset}, {duration}"
            )
        trials.append(Trial(video_index, onset, duration, label))

    counts = np.bincount([trial.label for trial in trials], minlength=len(TARGET_CLASSES))
    if not np.array_equal(counts, np.full(len(TARGET_CLASSES), 3)):
        raise ValueError(f"expected 3 target clips per class in {events_path}; got {counts.tolist()}")
    return trials


def _tail_sample_range(
    onset: float,
    duration: float,
    sfreq: float,
    tail_seconds: float = TAIL_SECONDS,
) -> tuple[int, int]:
    if (
        not np.isfinite(onset)
        or not np.isfinite(duration)
        or not np.isfinite(sfreq)
        or not np.isfinite(tail_seconds)
        or onset < 0
        or duration < tail_seconds
        or sfreq <= 0
        or tail_seconds <= 0
    ):
        raise ValueError("onset, duration, sampling frequency, and tail length must be valid")
    stop = int(round((onset + duration) * sfreq))
    expected_samples = int(round(tail_seconds * sfreq))
    start = stop - expected_samples
    return start, stop


def _canonical_channel_order(channel_names: tuple[str, ...]) -> tuple[int, ...]:
    indices: dict[str, int] = {}
    unexpected = []
    for index, name in enumerate(channel_names):
        canonical = CHANNEL_ALIASES.get(name, name)
        if canonical in CHANNEL_NAMES:
            if canonical in indices:
                raise ValueError(f"multiple recorded channels map to {canonical}")
            indices[canonical] = index
        elif name not in EXCLUDED_CHANNELS:
            unexpected.append(name)
    missing = [name for name in CHANNEL_NAMES if name not in indices]
    if missing or unexpected:
        raise ValueError(f"invalid FACED EEG channels; missing={missing}, unexpected={unexpected}")
    return tuple(indices[name] for name in CHANNEL_NAMES)


def _flat_windows(eeg: np.ndarray, window_samples: int) -> np.ndarray:
    windows = eeg.reshape(eeg.shape[0], -1, window_samples)
    return np.ptp(windows, axis=-1) == 0


def preprocess_faced(data_root: str | Path) -> tuple[WindowDataset, dict]:
    """Extract target-clip DE windows and reproducibility metadata from FACED BIDS."""
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError(
            "FACED BDF preprocessing requires MNE; install with `pip install -e \".[preprocessing]\"`"
        ) from exc

    data_root = Path(data_root)
    recording_paths = sorted(data_root.glob("sub-*/eeg/sub-*_task-watchingVideoClips_eeg.bdf"))
    if not recording_paths:
        raise FileNotFoundError(f"no FACED BIDS EEG recordings found under {data_root}")

    feature_parts = []
    label_parts = []
    subject_parts = []
    clip_parts = []
    stimulus_parts = []
    sample_rates: Counter[str] = Counter()
    flat_windows = []
    channel_names: tuple[str, ...] | None = None
    subject_count = 0

    for recording_path in recording_paths:
        match = re.fullmatch(r"sub-(\d+)", recording_path.parents[1].name)
        if match is None:
            raise ValueError(f"unexpected FACED subject directory: {recording_path.parents[1]}")
        subject = int(match.group(1))
        events_path = recording_path.with_name(recording_path.name.replace("_eeg.bdf", "_events.tsv"))
        metadata_path = recording_path.with_suffix(".json")
        if not events_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"missing events or EEG metadata for {recording_path}")
        trials = _read_target_trials(events_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))

        raw = mne.io.read_raw_bdf(recording_path, preload=False, verbose="ERROR")
        try:
            fs = float(raw.info["sfreq"])
            if not np.isclose(fs, float(metadata["SamplingFrequency"])):
                raise ValueError(f"sampling-frequency mismatch for {recording_path}")
            available_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
            available_names = tuple(raw.ch_names[index] for index in available_picks)
            channel_order = _canonical_channel_order(available_names)
            eeg_picks = [available_picks[index] for index in channel_order]
            if channel_names is None:
                channel_names = CHANNEL_NAMES

            expected_samples = int(round(TAIL_SECONDS * fs))
            window_samples = int(round(WINDOW_SECONDS * fs))
            for trial in trials:
                start, stop = _tail_sample_range(trial.onset, trial.duration, fs)
                if stop > raw.n_times:
                    raise ValueError(f"video {trial.video_index} extends beyond {recording_path}")
                eeg = raw.get_data(picks=eeg_picks, start=start, stop=stop)
                if eeg.shape != (N_CHANNELS, expected_samples):
                    raise ValueError(
                        f"unexpected tail shape for video {trial.video_index} in {recording_path}: "
                        f"{eeg.shape}"
                    )
                flat = _flat_windows(eeg, window_samples)
                for channel in np.flatnonzero(np.any(flat, axis=1)):
                    flat_windows.append({
                        "subject": subject,
                        "video_index": trial.video_index,
                        "channel": CHANNEL_NAMES[int(channel)],
                        "window_indices": np.flatnonzero(flat[channel]).tolist(),
                    })
                try:
                    features = de_features(eeg, fs, window_s=WINDOW_SECONDS)
                except ValueError as exc:
                    raise ValueError(
                        f"DE extraction failed for {recording_path}, video {trial.video_index}; "
                        f"channel order is {CHANNEL_NAMES}: {exc}"
                    ) from exc
                if features.shape != (int(TAIL_SECONDS / WINDOW_SECONDS), N_CHANNELS, len(BANDS)):
                    raise ValueError(f"unexpected DE feature shape for video {trial.video_index}")
                n_windows = len(features)
                feature_parts.append(features)
                label_parts.append(np.full(n_windows, trial.label, dtype=np.int64))
                subject_parts.append(np.full(n_windows, subject, dtype=np.int64))
                clip_parts.append(np.full(n_windows, trial.video_index - 1, dtype=np.int64))
                stimulus_parts.append(np.full(n_windows, trial.video_index - 1, dtype=np.int64))
            sample_rates[str(fs)] += 1
            subject_count += 1
        finally:
            raw.close()

    dataset = WindowDataset(
        x=np.concatenate(feature_parts).astype(np.float32, copy=False),
        labels=np.concatenate(label_parts),
        subjects=np.concatenate(subject_parts),
        clips=np.concatenate(clip_parts),
        stimuli=np.concatenate(stimulus_parts),
        window_seconds=WINDOW_SECONDS,
        representation="bands",
    )
    manifest = {
        "dataset": "FACED",
        "dataset_doi": "10.82901/nemar.nm000112",
        "source_doi": "10.7303/syn50614194",
        "subject_count": subject_count,
        "window_count": len(dataset.x),
        "class_window_counts": {
            name: int(np.count_nonzero(dataset.labels == index))
            for index, name in enumerate(TARGET_CLASSES)
        },
        "subjects": "sub-NNN mapped to integer NNN",
        "stimulus_and_clip_ids": "video_index - 1; stable across subjects",
        "representation": "per-channel differential entropy, one feature per band",
        "differential_entropy": {
            "formula": "0.5 * (ln(2 * pi * e) + ln(population variance))",
            "signal_unit": "volts",
            "variance_dtype": "float64",
            "variance_floor": None,
            "invalid_variance_policy": "fail on zero or non-finite variance",
            "feature_dtype": "float32",
        },
        "signal_quality": {
            "exactly_flat_raw_channel_windows": sum(len(item["window_indices"]) for item in flat_windows),
            "flat_window_details": flat_windows,
            "policy": (
                "report exactly constant raw channel-windows before filtering; "
                "no data is rejected or repaired"
            ),
        },
        "bands_hz": {name: list(bounds) for name, bounds in BANDS.items()},
        "filter": "4th-order Butterworth band-pass, zero-phase SOS, applied per video clip",
        "window_seconds": WINDOW_SECONDS,
        "windows": "non-overlapping; final 30 seconds of each target clip",
        "target_classes": list(TARGET_CLASSES),
        "target_label_source": "BIDS events.tsv emotion_label, checked against FACED video index",
        "excluded_categories": ["disgust", "neutral", "amusement", "inspiration", "tenderness"],
        "eeg_channels": list(channel_names or ()),
        "channel_name_aliases": CHANNEL_ALIASES,
        "excluded_channels": sorted(EXCLUDED_CHANNELS),
        "sampling_frequency_subject_counts": dict(sorted(sample_rates.items())),
        "signal_handling": (
            "MNE reads BDF EEG in volts; channel aliases are harmonized to the common 30-channel "
            "scalp montage and A1/A2 or HEOR/HEOL channels are excluded. No extra resampling, "
            "re-referencing, artifact rejection, or baseline correction is applied."
        ),
    }
    return dataset, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="FACED BIDS dataset root")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/faced_de_windows.npz"),
        help="output WindowDataset archive (will not overwrite existing files)",
    )
    args = parser.parse_args(argv)
    manifest_path = args.output.with_suffix(".json")
    if args.output.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {args.output} or {manifest_path}")

    dataset, manifest = preprocess_faced(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(args.output)
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    flat_count = manifest["signal_quality"]["exactly_flat_raw_channel_windows"]
    if flat_count:
        warnings.warn(
            f"{flat_count} exactly flat raw channel-windows detected; see {manifest_path}. "
            "No data was rejected or repaired.",
            UserWarning,
        )
    print(
        f"Saved {len(dataset.x):,} windows from {manifest['subject_count']} subjects "
        f"to {args.output} (manifest: {manifest_path})"
    )


if __name__ == "__main__":
    main()
