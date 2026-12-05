import json

import numpy as np
import pytest

pytest.importorskip("mne")
import mne

from eegemo.cbramod.preprocess import _process_clip, model_input, preprocess_faced
from eegemo.data import WindowDataset
from eegemo.preprocess_faced import CHANNEL_NAMES, Trial


@pytest.mark.parametrize("fs", [250, 1000])
def test_clip_processing_interpolates_flat_channel_and_resamples(fs):
    time = np.arange(30 * fs) / fs
    amplitudes = np.arange(1, 31)[:, None] * 1e-6
    eeg = amplitudes * np.sin(2 * np.pi * 10 * time)
    eeg[7] = 4e-6

    segments, quality = _process_clip(eeg, fs)

    assert segments.shape == (3, 30, 2000)
    assert segments.dtype == np.float32
    assert np.isfinite(segments).all()
    assert quality["interpolated_channels"] == [{
        "channel": CHANNEL_NAMES[7],
        "flat_one_second_windows": list(range(30)),
    }]
    assert np.ptp(segments[:, 7, :]) > 0
    assert np.max(np.abs(segments[:, np.arange(30) != 7, :].mean(axis=1))) < 1e-10
    assert len(quality["raw_peak_to_peak_uv"]) == 3
    assert quality["raw_peak_to_peak_uv"][0][7] == 0


def test_clip_processing_skips_mostly_flat_input():
    segments, quality = _process_clip(np.zeros((30, 30 * 250)), 250)
    assert segments is None
    assert quality["skip_reason"] == "fewer_than_four_non_flat_channels"


def test_gross_excursion_skips_whole_clip_before_interpolation():
    time = np.arange(30 * 250) / 250
    eeg = np.arange(1, 31)[:, None] * 1e-6 * np.sin(2 * np.pi * 10 * time)
    eeg[7] = 4e-6
    eeg[27, 2500:5000] = 0.01 * np.sin(2 * np.pi * 10 * time[2500:5000])

    segments, quality = _process_clip(eeg, 250)
    assert segments is None
    assert quality["skip_reason"] == "gross_peak_to_peak_excursion"
    assert quality["interpolated_channels"] == []
    assert quality["flat_channels"][0]["channel"] == CHANNEL_NAMES[7]
    assert [(item["segment_index"], item["channel"]) for item in quality["gross_excursions"]] == [(1, "Oz")]


def test_model_input_uses_microvolts_divided_by_100_and_one_second_patches():
    windows = np.full((2, 30, 2000), 2e-6, dtype=np.float32)
    converted = model_input(windows)
    assert converted.shape == (2, 30, 10, 200)
    np.testing.assert_allclose(converted, 0.02)
    with pytest.raises(ValueError, match="2000"):
        model_input(windows[:, :, :100])


def test_export_saves_dataset_identity_quality_and_refuses_overwrite(tmp_path, monkeypatch):
    fs = 250
    subject_dir = tmp_path / "data" / "sub-000" / "eeg"
    subject_dir.mkdir(parents=True)
    recording = subject_dir / "sub-000_task-watchingVideoClips_eeg.bdf"
    recording.touch()
    recording.with_suffix(".json").write_text(json.dumps({"SamplingFrequency": fs}), encoding="utf-8")
    recording.with_name(recording.name.replace("_eeg.bdf", "_events.tsv")).touch()

    time = np.arange(150 * fs) / fs
    signals = np.arange(1, 31)[:, None] * 1e-6 * np.sin(2 * np.pi * 10 * time)
    signals[27, :10 * fs] = 0.01 * np.sin(2 * np.pi * 10 * time[:10 * fs])
    raw = mne.io.RawArray(signals, mne.create_info(list(CHANNEL_NAMES), fs, "eeg"), verbose="ERROR")
    monkeypatch.setattr(mne.io, "read_raw_bdf", lambda *args, **kwargs: raw)
    monkeypatch.setattr(
        "eegemo.cbramod.preprocess._read_target_trials",
        lambda path: [Trial(i + 1, 30 * i, 30, label) for i, label in enumerate([0, 0, 1, 2, 3])],
    )
    output = tmp_path / "output"
    manifest = preprocess_faced(tmp_path / "data", output, [0])
    data = WindowDataset.load(output / "sub-000.npz")

    assert data.x.shape == (12, 30, 2000)
    assert data.labels.tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
    assert data.clips.tolist() == [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3
    assert np.array_equal(data.clips, data.stimuli)
    assert manifest["subject_count"] == 1
    assert manifest["window_count"] == 12
    assert manifest["subjects"][0]["clips"][0]["skipped"]
    assert manifest["subjects"][0]["remaining_clips_per_class"] == [1, 1, 1, 1]
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest
    with pytest.raises(FileExistsError):
        preprocess_faced(tmp_path / "data", output, [0])

    monkeypatch.setattr(
        "eegemo.cbramod.preprocess._read_target_trials",
        lambda path: [Trial(1, 0, 30, 0), Trial(3, 60, 30, 1),
                      Trial(4, 90, 30, 2), Trial(5, 120, 30, 3)],
    )
    excluded_output = tmp_path / "excluded"
    with pytest.raises(ValueError, match="no subjects have usable clips"):
        preprocess_faced(tmp_path / "data", excluded_output, [0])
    excluded = json.loads((excluded_output / "manifest.json").read_text(encoding="utf-8"))
    assert excluded["subject_count"] == 0
    assert not excluded["subjects"][0]["included"]
    assert not (excluded_output / "sub-000.npz").exists()
