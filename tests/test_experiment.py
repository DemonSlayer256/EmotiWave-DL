from dataclasses import replace
import json

import numpy as np
import pytest

from eegemo.calibration import PrototypeClassifier, SubjectStandardizer
from eegemo.data import WindowDataset, synthetic_dataset
from eegemo.experiment import main, run_experiment
from eegemo.personalization import PersonalizedClassifier
from eegemo.splits import experiment_partition, clip_disjoint_splits


@pytest.mark.parametrize("representation", ["bands", "raw"])
def test_dataset_round_trip_and_reproducibility(tmp_path, representation):
    data = synthetic_dataset(representation)
    path = tmp_path / "windows.npz"
    data.save(path)
    loaded = WindowDataset.load(path)
    np.testing.assert_array_equal(loaded.x, data.x)
    np.testing.assert_array_equal(loaded.stimuli, data.stimuli)
    np.testing.assert_array_equal(synthetic_dataset(representation).x, data.x)
    assert loaded.representation == representation
    assert loaded.synthetic is True


def test_dataset_rejects_mixed_labels_within_one_trial():
    data = synthetic_dataset()
    labels = data.labels.copy()
    labels[0] = 3
    with pytest.raises(ValueError, match="each .subject, clip."):
        replace(data, labels=labels)


def test_stimulus_can_have_different_subject_self_reports():
    data = synthetic_dataset()
    labels = data.labels.copy()
    rows = (data.subjects == 1) & (data.stimuli == 0)
    labels[rows] = 3
    revised = replace(data, labels=labels)
    assert set(revised.labels[revised.stimuli == 0]) == {0, 3}


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("strict", [False, True])
def test_subject_validation_and_stimulus_holdouts(k, strict):
    data = synthetic_dataset()
    part = experiment_partition(data, 0, 1, k, source_stimulus_holdout=strict)
    part.validate(data)
    assert set(data.subjects[part.train]) == {2, 3, 4}
    assert set(data.subjects[part.validation]) == {1}
    assert set(data.subjects[part.calibration]) == set(data.subjects[part.test]) == {0}
    test_stimuli = set(data.stimuli[part.test])
    assert not test_stimuli & set(data.stimuli[part.calibration])
    source_stimuli = set(data.stimuli[np.concatenate([part.train, part.validation])])
    assert bool(test_stimuli & source_stimuli) is not strict
    assert len(np.unique(data.clips[part.calibration])) == k * 4


def test_validator_detects_claimed_strict_split_with_source_stimulus_overlap():
    data = synthetic_dataset()
    part = experiment_partition(data, 0, 1, 1)
    with pytest.raises(ValueError, match="test stimuli appear"):
        replace(part, source_stimulus_holdout=True).validate(data)


def test_trial_ids_do_not_hide_repeated_stimuli():
    data = synthetic_dataset()
    stimuli = data.stimuli.copy()
    stimuli[stimuli == 1] = 0
    repeated = replace(data, stimuli=stimuli)
    with pytest.raises(ValueError, match="repeated trials"):
        experiment_partition(repeated, 0, 1, 1)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_rejects_invalid_shot_budget(k):
    with pytest.raises(ValueError, match="positive integer"):
        list(clip_disjoint_splits([0, 0, 1, 1], k))


def test_normalization_and_prototypes_ignore_query_changes(tmp_path):
    data = synthetic_dataset()
    part = experiment_partition(data, 0, 1, 1)
    before = data.x.copy()
    model = PersonalizedClassifier.calibrate(
        data.x[part.calibration], data.labels[part.calibration], data.clips[part.calibration],
    )
    mean = model.standardizer.mean_.copy()
    prototypes = model.classifier.prototypes_.copy()
    model.predict(data.x[part.test] + 1000)
    np.testing.assert_array_equal(model.standardizer.mean_, mean)
    np.testing.assert_array_equal(model.classifier.prototypes_, prototypes)
    np.testing.assert_array_equal(data.x, before)
    path = tmp_path / "calibration.npz"
    model.save(path)
    restored = PersonalizedClassifier.load(path)
    np.testing.assert_array_equal(
        restored.predict(data.x[part.test]), model.predict(data.x[part.test]),
    )
    np.testing.assert_allclose(mean, data.x[part.calibration].reshape(len(part.calibration), -1).mean(0))


def test_clip_balanced_prototypes_are_not_dominated_by_long_trials():
    embeddings = np.array([[0.0]] * 9 + [[10.0], [20.0]])
    labels = np.array([0] * 10 + [1])
    clips = np.array([0] * 9 + [1, 2])
    model = PrototypeClassifier("euclidean").fit(embeddings, labels, groups=clips)
    np.testing.assert_allclose(model.prototypes_.ravel(), [5.0, 20.0])


def test_invalid_or_unfitted_calibration_is_explicit():
    with pytest.raises(ValueError, match="not fitted"):
        SubjectStandardizer().transform(np.ones((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        SubjectStandardizer().fit(np.array([[np.nan]]))
    with pytest.raises(ValueError, match="not fitted"):
        PrototypeClassifier().predict(np.ones((3, 2)))
    with pytest.raises(ValueError, match="exactly one label"):
        PrototypeClassifier().fit(np.ones((2, 2)), np.array([0, 1]), groups=np.array([1, 1]))


@pytest.mark.parametrize("representation", ["bands", "raw"])
@pytest.mark.parametrize("k", [1, 2])
def test_end_to_end_control_writes_honest_report(tmp_path, representation, k):
    output = tmp_path / "run"
    data = synthetic_dataset(representation)
    report = run_experiment(data, output, k=k, source_stimulus_holdout=True)
    persisted = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert persisted == report
    assert report["synthetic"]
    assert not report["neural_training_performed"]
    assert report["total_encoder_parameters"] == 0
    assert report["trainable_parameters_during_prototype_calibration"] == 0
    assert report["protocol"] == "joint_subject_and_test_stimulus_holdout"
    assert report["calibration_exposure_seconds"] is None
    assert np.asarray(report["metrics"]["window"]["confusion_matrix"]).shape == (4, 4)
    assert report["calibration_retained_signal_seconds"] == k * 4 * 4
    assert report["metrics"]["clip_mean_scores"]["accuracy"] > 0.75
    assert report["timing_seconds"]["calibration_total"] >= 0
    with pytest.raises(FileExistsError, match="overwrite"):
        run_experiment(data, output)


def test_cli_runs_without_neural_dependencies(tmp_path, capsys):
    output = tmp_path / "cli"
    main(["--synthetic", "--strict-stimuli", "--k", "2", "--output", str(output)])
    assert "SYNTHETIC ENGINEERING CHECK ONLY" in capsys.readouterr().out
    assert (output / "calibration.npz").exists()
