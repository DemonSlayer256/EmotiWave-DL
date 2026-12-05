import numpy as np
import pytest

from eegemo import faced
from eegemo.calibration import PrototypeClassifier, SubjectStandardizer
from eegemo.features import de_features, differential_entropy
from eegemo.labels import harmonize
from eegemo.metrics import macro_f1
from eegemo.splits import assert_no_leakage, clip_disjoint_splits, leave_one_subject_out


def test_faced_labels_have_three_clips_per_target_class():
    labels = faced.clip_labels()
    assert len(labels) == 28
    assert [int((labels == c).sum()) for c in range(4)] == [3, 3, 3, 3]


def test_faced_loader_uses_documented_layout(tmp_path):
    import pickle

    arr = np.zeros((28, 30, 30, 5), dtype=np.float32)  # 30 channels x 30 windows: ambiguous by shape alone
    arr[:, 3, 7, :] = 1.0  # channel 3, window 7
    p = tmp_path / "sub000.pkl"
    p.write_bytes(pickle.dumps(arr))
    out = faced.load_subject_de(p)
    assert out.shape == (28, 30, 30, 5)
    assert np.all(out[:, 7, 3, :] == 1.0)


def test_mped_merges_joy_and_funny_into_happy():
    assert harmonize(["joy", "funny", "disgust", "anger"], "mped").tolist() == [0, 0, -1, 3]


@pytest.mark.parametrize("k,expected", [(1, 3**4), (2, 3**4)])
def test_clip_disjoint_splits_rotate_all_combinations_without_overlap(k, expected):
    splits = list(clip_disjoint_splits(faced.clip_labels(), k, subject=0))
    assert len(splits) == expected
    for s in splits:
        assert len(s.calib_clips) == 4 * k and len(s.test_clips) == 4 * (3 - k)
        assert not set(s.calib_clips) & set(s.test_clips)
        assert_no_leakage(s, pretrain_subjects=[1, 2])


def test_split_rejects_k_leaving_no_test_clip():
    with pytest.raises(ValueError):
        list(clip_disjoint_splits(faced.clip_labels(), k=3))


def test_leakage_check_catches_target_in_pretraining():
    target, pool = next(leave_one_subject_out([0, 1, 2]))
    assert target not in pool
    split = next(clip_disjoint_splits(faced.clip_labels(), 1, subject=target))
    with pytest.raises(AssertionError):
        assert_no_leakage(split, pretrain_subjects=[target])


def test_de_features_reflect_band_power():
    fs, t = 250, np.arange(0, 4, 1 / 250)
    eeg = np.stack([np.sin(2 * np.pi * 10 * t), 0.1 * np.sin(2 * np.pi * 10 * t)])
    de = de_features(eeg, fs, window_s=1.0)
    assert de.shape == (4, 2, 5)
    alpha = 2
    assert np.all(de[:, 0, alpha] > de[:, 1, alpha])
    assert np.all(de[:, 0, alpha] > de[:, 0, 0])


def test_differential_entropy_preserves_low_power_and_unit_scaling():
    signal = np.array([-1.0, 0.0, 1.0], dtype=np.float64) * 1e-7
    expected = 0.5 * (np.log(2 * np.pi * np.e) + np.log(np.var(signal)))

    assert differential_entropy(signal) == pytest.approx(expected)
    assert differential_entropy(signal * 1e6) - differential_entropy(signal) == pytest.approx(np.log(1e6))
    assert differential_entropy(signal * 0.1) - differential_entropy(signal) == pytest.approx(np.log(0.1))


def test_differential_entropy_accumulates_float32_variance_in_float64():
    signal = np.array([-1e-30, 0.0, 1e-30], dtype=np.float32)
    expected = 0.5 * (np.log(2 * np.pi * np.e) + np.log(np.var(signal.astype(np.float64))))
    assert differential_entropy(signal) == pytest.approx(expected)


@pytest.mark.parametrize("signal", [[0.0, 0.0], [1.0, np.nan], [1.0, np.inf]])
def test_differential_entropy_rejects_invalid_variance(signal):
    with pytest.raises(ValueError, match="variance"):
        differential_entropy(np.array(signal))


def test_de_features_reports_band_channel_and_window_for_invalid_variance():
    eeg = np.zeros((2, 500))
    with pytest.raises(ValueError, match=r"delta.*channel, window.*invalid index \(0, 0\)"):
        de_features(eeg, fs=250)


def test_prototype_calibration_separates_shifted_subject_data():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 16)) * 3
    offset = 50.0  # subject-specific shift removed by standardization
    y_cal, y_test = np.repeat(np.arange(4), 20), np.repeat(np.arange(4), 30)
    x_cal = centers[y_cal] + rng.normal(size=(80, 16)) + offset
    x_test = centers[y_test] + rng.normal(size=(120, 16)) + offset
    std = SubjectStandardizer().fit(x_cal)
    clf = PrototypeClassifier().fit(std.transform(x_cal), y_cal)
    assert macro_f1(y_test, clf.predict(std.transform(x_test)), 4) > 0.95
