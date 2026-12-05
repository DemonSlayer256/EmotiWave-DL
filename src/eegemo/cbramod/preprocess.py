"""Prepare FACED raw EEG as separate, subject-indexed CBraMod inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from ..data import WindowDataset
from ..preprocess_faced import (
    CHANNEL_NAMES,
    N_CHANNELS,
    TAIL_SECONDS,
    _canonical_channel_order,
    _flat_windows,
    _read_target_trials,
    _tail_sample_range,
)

TARGET_FS = 200
SEGMENT_SECONDS = 10
PATCH_SAMPLES = 200
GROSS_PEAK_TO_PEAK_UV = 5000.0


def _montage_name() -> str:
    import mne

    return "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def model_input(windows: np.ndarray) -> np.ndarray:
    """Convert stored volts to CBraMod's FACED scale and one-second patches."""
    if windows.ndim != 3 or windows.shape[2] != TARGET_FS * SEGMENT_SECONDS:
        raise ValueError("expected (windows, channels, 2000) ten-second signals")
    if windows.dtype.kind != "f" or not np.isfinite(windows).all():
        raise ValueError("model inputs must be finite floating-point values in volts")
    return (windows * 1e4).reshape(len(windows), windows.shape[1], SEGMENT_SECONDS, PATCH_SAMPLES)


def _process_clip(eeg: np.ndarray, fs: float) -> tuple[np.ndarray | None, dict]:
    import mne

    if not np.isfinite(fs) or fs <= 0 or not float(fs).is_integer():
        raise ValueError("sampling frequency must be a positive integer")
    fs = int(fs)
    if eeg.shape != (N_CHANNELS, int(TAIL_SECONDS) * fs) or not np.isfinite(eeg).all():
        raise ValueError("expected a finite 30-second clip in the canonical channel order")
    if fs <= 94:
        raise ValueError("sampling frequency must support the 47 Hz upper cutoff")

    flat = _flat_windows(eeg, fs)
    bad_indices = np.flatnonzero(np.any(flat, axis=1))
    raw_segments = eeg.reshape(N_CHANNELS, 3, SEGMENT_SECONDS * fs)
    peak_to_peak_uv = np.ptp(raw_segments, axis=-1).T * 1e6
    centered = raw_segments - raw_segments.mean(axis=-1, keepdims=True)
    rms_uv = (np.sqrt(np.mean(centered * centered, axis=-1)).T * 1e6).tolist()
    max_abs_uv = (np.max(np.abs(raw_segments), axis=-1).T * 1e6).tolist()
    quality = {
        "flat_channels": [
            {
                "channel": CHANNEL_NAMES[int(index)],
                "flat_one_second_windows": np.flatnonzero(flat[index]).tolist(),
            }
            for index in bad_indices
        ],
        "raw_peak_to_peak_uv": peak_to_peak_uv.tolist(),
        "raw_centered_rms_uv": rms_uv,
        "raw_max_abs_uv": max_abs_uv,
        "gross_excursions": [
            {
                "segment_index": int(segment),
                "channel": CHANNEL_NAMES[int(channel)],
                "peak_to_peak_uv": float(peak_to_peak_uv[segment, channel]),
            }
            for segment, channel in np.argwhere(peak_to_peak_uv > GROSS_PEAK_TO_PEAK_UV)
        ],
        "interpolated_channels": [],
        "skip_reason": None,
    }
    if quality["gross_excursions"]:
        quality["skip_reason"] = "gross_peak_to_peak_excursion"
        return None, quality
    if len(bad_indices) > N_CHANNELS - 4:
        quality["skip_reason"] = "fewer_than_four_non_flat_channels"
        return None, quality
    quality["interpolated_channels"] = quality["flat_channels"]

    if len(bad_indices):
        info = mne.create_info(list(CHANNEL_NAMES), fs, ch_types="eeg")
        raw = mne.io.RawArray(eeg.copy(), info, verbose="ERROR")
        raw.set_montage(mne.channels.make_standard_montage(_montage_name()), verbose="ERROR")
        raw.info["bads"] = [CHANNEL_NAMES[int(i)] for i in bad_indices]
        raw.set_eeg_reference("average", verbose="ERROR")
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
        referenced = raw.get_data()
    else:
        referenced = eeg - eeg.mean(axis=0, keepdims=True)

    sos = butter(4, [0.05, 47.0], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, referenced, axis=-1)
    divisor = gcd(fs, TARGET_FS)
    resampled = resample_poly(filtered, TARGET_FS // divisor, fs // divisor, axis=-1)
    if resampled.shape != (N_CHANNELS, int(TAIL_SECONDS) * TARGET_FS):
        raise ValueError(f"unexpected resampled clip shape {resampled.shape}")
    if not np.isfinite(resampled).all():
        raise ValueError("preprocessing produced non-finite values")
    segments = resampled.reshape(N_CHANNELS, 3, SEGMENT_SECONDS * TARGET_FS)
    return segments.transpose(1, 0, 2).astype(np.float32), quality


def preprocess_subject(recording_path: Path) -> tuple[WindowDataset | None, dict]:
    import mne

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

    parts, labels, clips, quality = [], [], [], []
    raw = mne.io.read_raw_bdf(recording_path, preload=False, verbose="ERROR")
    try:
        fs = float(raw.info["sfreq"])
        if not np.isclose(fs, float(metadata["SamplingFrequency"])):
            raise ValueError(f"sampling-frequency mismatch for {recording_path}")
        picks = mne.pick_types(raw.info, eeg=True, exclude=[])
        order = _canonical_channel_order(tuple(raw.ch_names[index] for index in picks))
        eeg_picks = [picks[index] for index in order]
        for trial in trials:
            start, stop = _tail_sample_range(trial.onset, trial.duration, fs)
            if stop > raw.n_times:
                raise ValueError(f"video {trial.video_index} extends beyond {recording_path}")
            eeg = raw.get_data(picks=eeg_picks, start=start, stop=stop)
            try:
                segments, clip_quality = _process_clip(eeg, fs)
            except ValueError as exc:
                raise ValueError(f"{recording_path}, video {trial.video_index}: {exc}") from exc
            quality.append({
                "video_index": trial.video_index,
                "label": trial.label,
                "skipped": segments is None,
                **clip_quality,
            })
            if segments is None:
                continue
            parts.append(segments)
            labels.extend([trial.label] * len(segments))
            clips.extend([trial.video_index - 1] * len(segments))
    finally:
        raw.close()

    class_clip_counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=4) // 3
    report = {
        "subject": subject,
        "sampling_hz": fs,
        "included": bool(np.all(class_clip_counts > 0)),
        "remaining_clips_per_class": class_clip_counts.tolist(),
        "clips": quality,
    }
    if not report["included"]:
        report["exclusion_reason"] = "one or more target classes have no remaining clips"
        return None, report

    clips_array = np.asarray(clips, dtype=np.int64)
    data = WindowDataset(
        x=np.concatenate(parts),
        labels=np.asarray(labels, dtype=np.int64),
        subjects=np.full(len(labels), subject, dtype=np.int64),
        clips=clips_array,
        stimuli=clips_array.copy(),
        window_seconds=float(SEGMENT_SECONDS),
        representation="raw",
    )
    return data, report


def preprocess_faced(data_root: Path, output: Path, subjects: list[int] | None = None) -> dict:
    recordings = sorted(data_root.glob("sub-*/eeg/sub-*_task-watchingVideoClips_eeg.bdf"))
    if not recordings:
        raise FileNotFoundError(f"no FACED BIDS EEG recordings found under {data_root}")
    if subjects is not None:
        if not subjects or any(subject < 0 for subject in subjects) or len(set(subjects)) != len(subjects):
            raise ValueError("subjects must be unique nonnegative IDs")
        recordings = [p for p in recordings if p.parents[1].name in {f"sub-{s:03d}" for s in subjects}]
        found = {int(p.parents[1].name[4:]) for p in recordings}
        if found != set(subjects):
            raise FileNotFoundError(f"FACED recordings not found for subjects {sorted(set(subjects) - found)}")

    output.mkdir(parents=True, exist_ok=False)
    subject_reports = []
    sample_rates: Counter[str] = Counter()
    window_count = 0
    for recording in recordings:
        data, report = preprocess_subject(recording)
        sample_rates[str(report["sampling_hz"])] += 1
        subject_reports.append(report)
        skipped = sum(clip["skipped"] for clip in report["clips"])
        if data is None:
            print(f"Excluded subject {report['subject']}: {report['exclusion_reason']}", flush=True)
        else:
            path = output / f"sub-{report['subject']:03d}.npz"
            data.save(path)
            window_count += len(data.x)
            print(f"Saved {path}: {len(data.x)} segments; skipped {skipped} clips", flush=True)

    manifest = {
        "dataset": "FACED",
        "dataset_doi": "10.82901/nemar.nm000112",
        "subject_count": sum(report["included"] for report in subject_reports),
        "subjects_examined": len(subject_reports),
        "window_count": window_count,
        "channels": list(CHANNEL_NAMES),
        "stored_signal_unit": "volts",
        "stored_shape": ["segments", N_CHANNELS, TARGET_FS * SEGMENT_SECONDS],
        "model_input_shape": ["segments", N_CHANNELS, SEGMENT_SECONDS, PATCH_SAMPLES],
        "model_input_scaling": "volts * 10000 (microvolts / 100)",
        "sampling_hz": TARGET_FS,
        "interpolation_montage": _montage_name(),
        "software_versions": {
            package: importlib.metadata.version(package) for package in ("numpy", "scipy", "mne")
        },
        "original_sampling_hz_examined_subject_counts": dict(sorted(sample_rates.items())),
        "signal_processing": (
            "Final 30 seconds per video; common-average reference excluding exactly flat channels; "
            "spherical-spline interpolation of those channels for the entire clip; "
            "fourth-order 0.05-47 Hz Butterworth bandpass with zero-phase SOS; "
            "polyphase anti-alias resampling; non-overlapping 10-second segments."
        ),
        "quality_policy": (
            "A raw 10-second channel segment with peak-to-peak amplitude above 5000 microvolts "
            "causes its whole 30-second clip to be skipped before referencing or filtering. "
            "This is an engineering screen, not a validated clinical threshold. "
            "Exactly constant one-second raw channel-windows in retained clips trigger whole-clip "
            "channel interpolation; clips with fewer than four non-flat channels are skipped. "
            "A subject without any remaining clip in each class is excluded. "
            "Per-channel, per-segment raw peak-to-peak, centered RMS, and maximum absolute amplitude "
            "are reported in microvolts. No other artifact detection, rejection or ICA is performed."
        ),
        "identity": "subject is sub-NNN; clip and stimulus are video_index - 1",
        "offline_only": True,
        "subjects": subject_reports,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    if window_count == 0:
        raise ValueError(f"no subjects have usable clips from all four classes; see {output / 'manifest.json'}")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True, help="new output directory; never overwritten")
    parser.add_argument("--subjects", nargs="+", type=int, help="optional subject IDs for a pilot")
    args = parser.parse_args(argv)
    manifest = preprocess_faced(args.data_root, args.output, args.subjects)
    print(f"Saved {manifest['window_count']} segments from {manifest['subject_count']} subjects")
    print(f"Review signal-quality measurements and interpolation decisions in {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
