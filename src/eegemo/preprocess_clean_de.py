"""Extract DE windows from quality-screened FACED raw clips."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from . import TARGET_CLASSES
from .cbramod.preprocess import SEGMENT_SECONDS, TARGET_FS
from .data import WindowDataset
from .features import BANDS, de_features
from .preprocess_faced import CHANNEL_NAMES, N_CHANNELS, TAIL_SECONDS

WINDOW_SECONDS = 1.0
SEGMENTS_PER_CLIP = int(TAIL_SECONDS / SEGMENT_SECONDS)
WINDOWS_PER_CLIP = int(TAIL_SECONDS / WINDOW_SECONDS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_clean_de(source: str | Path) -> tuple[WindowDataset, dict]:
    """Convert the raw exporter output, keeping complete clips and their identities."""
    source = Path(source)
    source_manifest_path = source / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if (
        source_manifest["dataset"] != "FACED"
        or source_manifest["sampling_hz"] != TARGET_FS
        or source_manifest["stored_signal_unit"] != "volts"
        or source_manifest["channels"] != list(CHANNEL_NAMES)
    ):
        raise ValueError(f"incompatible raw preprocessing manifest: {source_manifest_path}")

    reports = source_manifest["subjects"]
    subjects = [report["subject"] for report in reports]
    included = [report for report in reports if report["included"]]
    if len(set(subjects)) != len(subjects) or len(included) != source_manifest["subject_count"]:
        raise ValueError("raw manifest has inconsistent subject identities or counts")
    expected_files = {f"sub-{report['subject']:03d}.npz" for report in included}
    actual_files = {path.name for path in source.glob("sub-*.npz")}
    if expected_files != actual_files:
        raise ValueError("raw subject files do not match the preprocessing manifest")

    feature_parts, label_parts, subject_parts, clip_parts, stimulus_parts = [], [], [], [], []
    source_hashes = {}
    source_windows = 0
    for report in included:
        subject = report["subject"]
        path = source / f"sub-{subject:03d}.npz"
        raw = WindowDataset.load(path)
        retained = [clip for clip in report["clips"] if not clip["skipped"]]
        clip_ids = [clip["video_index"] for clip in retained]
        clip_labels = [clip["label"] for clip in retained]
        if (
            len(set(clip_ids)) != len(clip_ids)
            or any(label not in range(len(TARGET_CLASSES)) for label in clip_labels)
            or np.bincount(clip_labels, minlength=len(TARGET_CLASSES)).tolist()
            != report["remaining_clips_per_class"]
        ):
            raise ValueError(f"inconsistent retained clips in manifest for subject {subject}")
        expected_clips = np.repeat([clip["video_index"] - 1 for clip in retained], SEGMENTS_PER_CLIP)
        expected_labels = np.repeat([clip["label"] for clip in retained], SEGMENTS_PER_CLIP)
        if (
            raw.synthetic
            or raw.representation != "raw"
            or raw.window_seconds != SEGMENT_SECONDS
            or raw.x.shape != (len(expected_clips), N_CHANNELS, TARGET_FS * SEGMENT_SECONDS)
            or not np.all(raw.subjects == subject)
            or not np.array_equal(raw.clips, expected_clips)
            or not np.array_equal(raw.stimuli, expected_clips)
            or not np.array_equal(raw.labels, expected_labels)
        ):
            raise ValueError(f"raw windows and clip ordering do not match manifest for subject {subject}")

        for index, clip in enumerate(retained):
            start = index * SEGMENTS_PER_CLIP
            eeg = np.concatenate(raw.x[start:start + SEGMENTS_PER_CLIP], axis=1)
            try:
                features = de_features(eeg, TARGET_FS, window_s=WINDOW_SECONDS)
            except ValueError as exc:
                raise ValueError(f"subject {subject}, video {clip['video_index']}: {exc}") from exc
            if features.shape != (WINDOWS_PER_CLIP, N_CHANNELS, len(BANDS)):
                raise ValueError(f"unexpected DE feature shape for subject {subject}, video {clip['video_index']}")
            feature_parts.append(features)
            label_parts.append(np.full(WINDOWS_PER_CLIP, clip["label"], dtype=np.int64))
            subject_parts.append(np.full(WINDOWS_PER_CLIP, subject, dtype=np.int64))
            clip_parts.append(np.full(WINDOWS_PER_CLIP, clip["video_index"] - 1, dtype=np.int64))
            stimulus_parts.append(np.full(WINDOWS_PER_CLIP, clip["video_index"] - 1, dtype=np.int64))
        source_windows += len(raw.x)
        source_hashes[path.name] = _sha256(path)

    if not feature_parts or source_windows != source_manifest["window_count"]:
        raise ValueError("raw manifest has no usable data or an inconsistent window count")
    dataset = WindowDataset(
        x=np.concatenate(feature_parts),
        labels=np.concatenate(label_parts),
        subjects=np.concatenate(subject_parts),
        clips=np.concatenate(clip_parts),
        stimuli=np.concatenate(stimulus_parts),
        window_seconds=WINDOW_SECONDS,
        representation="bands",
    )
    manifest = {
        "dataset": "FACED",
        "source_raw_directory": str(source),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "source_subject_sha256": source_hashes,
        "source_quality_policy": source_manifest["quality_policy"],
        "source_signal_processing": source_manifest["signal_processing"],
        "subject_count": len(included),
        "excluded_subjects": [report["subject"] for report in reports if not report["included"]],
        "skipped_clip_count": sum(clip["skipped"] for report in reports for clip in report["clips"]),
        "remaining_clips_per_subject": {
            str(report["subject"]): report["remaining_clips_per_class"] for report in included
        },
        "window_count": len(dataset.x),
        "class_window_counts": {
            name: int(np.count_nonzero(dataset.labels == index))
            for index, name in enumerate(TARGET_CLASSES)
        },
        "channels": list(CHANNEL_NAMES),
        "input_signal_unit": "volts",
        "sampling_hz": TARGET_FS,
        "bands_hz": {name: list(bounds) for name, bounds in BANDS.items()},
        "software_versions": {
            package: importlib.metadata.version(package) for package in ("numpy", "scipy")
        },
        "filter": (
            "4th-order Butterworth band-pass per band, zero-phase SOS, applied to each "
            "reconstructed 30-second clip after the raw preprocessing filter"
        ),
        "differential_entropy": (
            "0.5 * (ln(2*pi*e) + ln(population variance)); float64 variance; "
            "no variance floor; zero or non-finite variance is an error"
        ),
        "window_seconds": WINDOW_SECONDS,
        "feature_dtype": "float32",
        "identity": "subject is sub-NNN; clip and stimulus are video_index - 1",
        "normalization": "not applied; fit on the appropriate training or calibration partition only",
        "limitations": (
            "Offline zero-phase processing. The raw quality screen is not comprehensive; "
            "no ICA or general ocular/muscle artifact removal is performed."
        ),
    }
    return dataset, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="quality-screened FACED raw directory")
    parser.add_argument("--output", type=Path, required=True, help="new .npz archive")
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz":
        raise ValueError("output must have the .npz extension")
    manifest_path = args.output.with_suffix(".json")
    if args.output.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {args.output} or {manifest_path}")
    dataset, manifest = extract_clean_de(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(args.output)
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {len(dataset.x):,} DE windows from {manifest['subject_count']} subjects to {args.output}")
    print(f"Quality and provenance: {manifest_path}")


if __name__ == "__main__":
    main()
