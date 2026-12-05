import os

import numpy as np
import pytest

# Backend selection is explicit. Never silently substitute NumPy for requested TensorFlow training.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
keras = pytest.importorskip("keras", reason="install the neural or inference extra", exc_type=ImportError)

from eegemo.data import synthetic_dataset
from eegemo.models import KerasEncoder, build_encoder, fit_linear_head, train_encoder
from eegemo.personalization import PersonalizedClassifier
from eegemo.splits import experiment_partition


def test_synthetic_cpu_benchmark_has_no_accuracy_claim():
    from eegemo.benchmark import benchmark_calibration

    report = benchmark_calibration(channels=4, windows_per_clip=2, repeats=2)
    assert not report["neural_training_performed"]
    assert report["encoder_parameters"] > 0
    assert len(report["records"]) == 2
    assert [row["windows"] for row in report["records"]] == [8, 16]
    assert all(len(row["calibration_seconds"]) == 2 for row in report["records"])
    assert all(row["calibration_state_bytes"] > 0 for row in report["records"])


@pytest.mark.parametrize("representation", ["bands", "raw"])
def test_encoder_forward_serialization_and_personalization(tmp_path, representation):
    data = synthetic_dataset(representation)
    part = experiment_partition(data, 0, 1, 1, source_stimulus_holdout=True)
    encoder = KerasEncoder(build_encoder(data.x.shape[1:], representation), batch_size=7)
    embedding = encoder(data.x[:9])
    assert embedding.shape == (9, 16)
    assert np.isfinite(embedding).all()
    assert encoder.model.count_params() < 1_000_000
    path = tmp_path / "encoder.keras"
    encoder.save(path)
    loaded = KerasEncoder.load(path)
    np.testing.assert_allclose(loaded(data.x[:9]), embedding, rtol=1e-5, atol=1e-5)
    calibrated = PersonalizedClassifier.calibrate(
        data.x[part.calibration], data.labels[part.calibration],
        data.clips[part.calibration], encoder=encoder,
    )
    state = tmp_path / "calibration.npz"
    calibrated.save(state)
    restored = PersonalizedClassifier.load(state, encoder=loaded)
    np.testing.assert_array_equal(
        restored.predict(data.x[part.test]), calibrated.predict(data.x[part.test]),
    )


@pytest.mark.skipif(keras.backend.backend() != "tensorflow", reason="requires TensorFlow training")
@pytest.mark.parametrize("representation", ["bands", "raw"])
def test_source_training_and_head_adaptation(tmp_path, representation):
    data = synthetic_dataset(representation)
    part = experiment_partition(data, 0, 1, 1, source_stimulus_holdout=True)
    encoder, history = train_encoder(data, part, epochs=1)
    assert len(history["val_loss"]) == 1
    assert np.isfinite(history["loss"]).all()
    model = PersonalizedClassifier.calibrate(
        data.x[part.calibration], data.labels[part.calibration],
        data.clips[part.calibration], encoder=encoder,
    )
    calibration_embeddings = encoder(model.standardizer.transform(data.x[part.calibration]))
    weights_before = [value.copy() for value in encoder.model.get_weights()]
    head = fit_linear_head(calibration_embeddings, data.labels[part.calibration], epochs=1)
    assert tuple(head.output.shape) == (None, 4)
    for before, after in zip(weights_before, encoder.model.get_weights()):
        np.testing.assert_array_equal(before, after)
