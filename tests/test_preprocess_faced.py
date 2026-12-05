import csv

import numpy as np
import pytest

from eegemo.faced import FACED_CLIP_CATEGORIES
from eegemo.preprocess_faced import (
    CHANNEL_ALIASES,
    CHANNEL_NAMES,
    _canonical_channel_order,
    _flat_windows,
    _read_target_trials,
    _tail_sample_range,
)


def test_flat_windows_checks_raw_segments_before_filtering():
    eeg = np.array([[3, 3, 3, 3, 1, 2, 1, 2], [1, 2, 3, 4, 0, 0, 0, 0]], dtype=float)
    assert _flat_windows(eeg, 4).tolist() == [[True, False], [False, True]]


def _write_events(path, categories=None):
    categories = categories or FACED_CLIP_CATEGORIES
    fields = ["video_index", "emotion_label", "onset", "duration"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for index, category in enumerate(categories, start=1):
            writer.writerow(
                {
                    "video_index": index,
                    "emotion_label": category.title(),
                    "onset": index * 100,
                    "duration": 60,
                }
            )


def test_target_trial_parser_selects_only_four_target_emotions(tmp_path):
    path = tmp_path / "events.tsv"
    _write_events(path)

    trials = _read_target_trials(path)

    assert [trial.video_index for trial in trials] == [1, 2, 3, 7, 8, 9, 10, 11, 12, 23, 24, 25]
    assert [trial.label for trial in trials] == [3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0]


def test_target_trial_parser_rejects_mismatched_event_label(tmp_path):
    path = tmp_path / "events.tsv"
    categories = list(FACED_CLIP_CATEGORIES)
    categories[0] = "joy"
    _write_events(path, categories)

    with pytest.raises(ValueError, match="label mismatch"):
        _read_target_trials(path)


def test_tail_sample_range_selects_exact_final_30_seconds():
    assert _tail_sample_range(onset=10, duration=52, sfreq=250) == (8000, 15500)


def test_tail_sample_range_handles_rounded_event_timestamps():
    start, stop = _tail_sample_range(
        onset=981.164,
        duration=75.77400000000011,
        sfreq=250,
    )

    assert stop - start == 7500


def test_tail_sample_range_rejects_too_short_clips():
    with pytest.raises(ValueError, match="must be valid"):
        _tail_sample_range(onset=10, duration=29, sfreq=250)


@pytest.mark.parametrize(
    "names",
    [
        (*CHANNEL_NAMES[:14], "T7", "T8", *CHANNEL_NAMES[16:23], "P7", "P8", *CHANNEL_NAMES[25:], "HEOR", "HEOL"),
        (*CHANNEL_NAMES[:16], "A1", "A2", *CHANNEL_NAMES[16:]),
    ],
)
def test_channel_order_harmonizes_faced_montage_variants(names):
    indices = _canonical_channel_order(names)

    assert tuple(CHANNEL_ALIASES.get(names[index], names[index]) for index in indices) == CHANNEL_NAMES


def test_channel_order_rejects_missing_canonical_channel():
    with pytest.raises(ValueError, match="invalid FACED EEG channels"):
        _canonical_channel_order(CHANNEL_NAMES[:-1])
