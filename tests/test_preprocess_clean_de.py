import json

import numpy as np
import pytest

from eegemo.data import WindowDataset
from eegemo.features import de_features
from eegemo.preprocess_clean_de import extract_clean_de, main
from eegemo.preprocess_faced import CHANNEL_NAMES


def _raw_source(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    t = np.arange(2000) / 200
    wave = np.arange(1, 31)[:, None] * 1e-6 * (
        np.sin(2 * np.pi * 10 * t) + 0.1 * np.sin(2 * np.pi * 35 * t)
    )
    x = np.stack([wave * (1 + i / 10) for i in range(12)]).astype(np.float32)
    clips = np.repeat(np.arange(4), 3)
    raw = WindowDataset(
        x=x, labels=clips.copy(), subjects=np.zeros(12, dtype=np.int64),
        clips=clips, stimuli=clips.copy(), window_seconds=10.0, representation="raw",
    )
    raw.save(source / "sub-000.npz")
    manifest = {
        "dataset": "FACED",
        "sampling_hz": 200,
        "stored_signal_unit": "volts",
        "channels": list(CHANNEL_NAMES),
        "subject_count": 1,
        "window_count": 12,
        "quality_policy": "test quality policy",
        "signal_processing": "test preprocessing",
        "subjects": [
            {
                "subject": 0, "included": True, "remaining_clips_per_class": [1, 1, 1, 1],
                "clips": [{"video_index": i + 1, "label": i, "skipped": False} for i in range(4)],
            },
            {
                "subject": 1, "included": False,
                "clips": [{"video_index": 1, "label": 0, "skipped": True}],
            },
        ],
    }
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return source, raw, manifest


def test_extract_clean_de_preserves_clips_and_uses_whole_clip_filter(tmp_path):
    source, raw, _ = _raw_source(tmp_path)

    data, manifest = extract_clean_de(source)

    assert data.x.shape == (120, 30, 5)
    assert data.representation == "bands" and data.window_seconds == 1
    np.testing.assert_array_equal(data.labels, np.repeat(np.arange(4), 30))
    np.testing.assert_array_equal(data.clips, data.labels)
    np.testing.assert_array_equal(data.stimuli, data.clips)
    whole_clip = np.concatenate(raw.x[:3], axis=1)
    np.testing.assert_allclose(data.x[:30], de_features(whole_clip, 200))
    assert manifest["excluded_subjects"] == [1]
    assert manifest["skipped_clip_count"] == 1
    assert manifest["source_subject_sha256"]["sub-000.npz"]


def test_extract_rejects_clip_order_mismatch(tmp_path):
    source, _, manifest = _raw_source(tmp_path)
    manifest["subjects"][0]["clips"][0]["video_index"] = 20
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="clip ordering"):
        extract_clean_de(source)


def test_interpolated_raw_clip_can_be_converted_to_finite_de():
    pytest.importorskip("mne")
    from eegemo.cbramod.preprocess import _process_clip

    fs = 250
    time = np.arange(30 * fs) / fs
    eeg = np.arange(1, 31)[:, None] * 1e-6 * np.sin(2 * np.pi * 10 * time)
    eeg[7] = 4e-6
    segments, quality = _process_clip(eeg, fs)
    assert segments is not None
    assert quality["interpolated_channels"][0]["channel"] == CHANNEL_NAMES[7]
    features = de_features(np.concatenate(segments, axis=1), 200)
    assert features.shape == (30, 30, 5)
    assert np.isfinite(features).all()


def test_cli_saves_complete_archive_and_refuses_to_overwrite(tmp_path):
    source, _, _ = _raw_source(tmp_path)
    output = tmp_path / "clean_de.npz"
    main(["--source", str(source), "--output", str(output)])
    data = WindowDataset.load(output)
    assert data.x.shape == (120, 30, 5)
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["window_count"] == 120
    with pytest.raises(FileExistsError):
        main(["--source", str(source), "--output", str(output)])
    with pytest.raises(ValueError, match=".npz extension"):
        main(["--source", str(source), "--output", str(tmp_path / "uppercase.NPZ")])
    output.with_suffix(".json").unlink()
    output.unlink()
    output.with_suffix(".json").touch()
    with pytest.raises(FileExistsError):
        main(["--source", str(source), "--output", str(output)])
