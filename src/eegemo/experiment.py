"""Reproducible dataset-free controls and optional TensorFlow pretraining experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from . import TARGET_CLASSES
from .data import WindowDataset, synthetic_dataset
from .metrics import accuracy, confusion_matrix, macro_f1
from .personalization import Encoder, PersonalizedClassifier, flatten_control
from .splits import ExperimentPartition, experiment_partition


def _scores(y: np.ndarray, predictions: np.ndarray) -> dict:
    return {
        "accuracy": accuracy(y, predictions),
        "macro_f1": macro_f1(y, predictions, 4),
        "confusion_matrix": confusion_matrix(y, predictions, 4).tolist(),
    }


def _clip_predictions(
    clips: np.ndarray, labels: np.ndarray, scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(clips)
    truth = np.array([labels[clips == clip][0] for clip in unique])
    predictions = np.array([scores[clips == clip].mean(axis=0).argmax() for clip in unique])
    return truth, predictions


def _partition_manifest(data: WindowDataset, partition: ExperimentPartition) -> dict:
    manifest = {}
    for name in ("train", "validation", "calibration", "test"):
        indices = getattr(partition, name)
        manifest[name] = {
            "indices": indices.tolist(),
            "subjects": np.unique(data.subjects[indices]).tolist(),
            "stimuli": np.unique(data.stimuli[indices]).tolist(),
            "clips": np.unique(data.clips[indices]).tolist(),
            "windows": len(indices),
        }
    return manifest


def run_experiment(
    data: WindowDataset,
    output: str | Path,
    *,
    target_subject: int = 0,
    validation_subject: int = 1,
    k: int = 1,
    fold: int = 0,
    source_stimulus_holdout: bool = False,
    encoder_kind: str = "control",
    epochs: int = 20,
    seed: int = 0,
) -> dict:
    """Run one subject/rotation. Control mode is intentionally not deep learning."""
    if encoder_kind not in ("control", "keras"):
        raise ValueError("encoder_kind must be 'control' or 'keras'")
    partition = experiment_partition(
        data, target_subject, validation_subject, k, fold, source_stimulus_holdout,
    )
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing run directory: {output}")

    encoder: Encoder = flatten_control
    neural_encoder = None
    history = None
    parameter_count = 0
    pretraining_start = perf_counter()
    if encoder_kind == "keras":
        from .models import train_encoder

        neural_encoder, history = train_encoder(data, partition, epochs=epochs, seed=seed)
        encoder = neural_encoder
        parameter_count = int(neural_encoder.model.count_params())
    pretraining_seconds = perf_counter() - pretraining_start

    output.mkdir(parents=True)
    encoder_path = output / "encoder.keras"
    encoder_hash = None
    if neural_encoder is not None:
        neural_encoder.save(encoder_path)
        encoder_hash = hashlib.sha256(encoder_path.read_bytes()).hexdigest()

    x_cal = data.x[partition.calibration]
    y_cal = data.labels[partition.calibration]
    clips_cal = data.clips[partition.calibration]
    start = perf_counter()
    personalized = PersonalizedClassifier.calibrate(x_cal, y_cal, clips_cal, encoder=encoder)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    state_path = output / "calibration.npz"
    personalized.save(state_path)
    save_seconds = perf_counter() - start
    restored = PersonalizedClassifier.load(state_path, encoder=encoder)
    x_test = data.x[partition.test]
    start = perf_counter()
    predictions = restored.predict(x_test)
    prediction_seconds = perf_counter() - start
    if not np.array_equal(predictions, personalized.predict(x_test)):
        raise RuntimeError("calibration state did not round-trip faithfully")
    decision_scores = restored.classifier.decision_function(
        encoder(restored.standardizer.transform(x_test)),
    )
    clip_truth, clip_pred = _clip_predictions(
        data.clips[partition.test], data.labels[partition.test], decision_scores,
    )
    packages = {}
    for package in ("numpy", "scipy", "eegemo"):
        packages[package] = importlib.metadata.version(package)
    if encoder_kind == "keras":
        import keras

        packages["keras"] = keras.__version__
        packages["tensorflow"] = importlib.metadata.version("tensorflow")

    result = {
        "schema_version": 1,
        "synthetic": data.synthetic,
        "evidence": (
            "SYNTHETIC ENGINEERING CHECK ONLY; not evidence of emotion recognition"
            if data.synthetic else "Single target subject and rotation; not a publication aggregate"
        ),
        "encoder": encoder_kind,
        "neural_training_performed": encoder_kind == "keras",
        "representation": data.representation,
        "feature_shape": list(data.x.shape[1:]),
        "classes": list(TARGET_CLASSES),
        "target_subject": target_subject,
        "validation_subject": validation_subject,
        "k_clips_per_class": k,
        "fold": fold,
        "seed": seed,
        "protocol": (
            "joint_subject_and_test_stimulus_holdout"
            if source_stimulus_holdout else "target_clip_disjoint_source_stimuli_may_overlap"
        ),
        "metrics": {
            "window": _scores(data.labels[partition.test], predictions),
            "clip_mean_scores": _scores(clip_truth, clip_pred),
        },
        "timing_seconds": {
            "source_training": pretraining_seconds if encoder_kind == "keras" else 0.0,
            "calibration_fit_and_embedding": fit_seconds,
            "calibration_save": save_seconds,
            "calibration_total": fit_seconds + save_seconds,
            "prediction_batch": prediction_seconds,
            "prediction_compute_per_window": prediction_seconds / len(x_test),
        },
        "timing_scope": (
            "Already-loaded input windows; includes target normalization fit, embedding, prototypes "
            "and calibration-state save. Excludes import/model load, acquisition and feature extraction. "
            "Single cold fit/batch, not a deployment latency guarantee."
        ),
        "calibration_retained_signal_seconds": len(x_cal) * data.window_seconds,
        "calibration_exposure_seconds": None,
        "total_encoder_parameters": parameter_count,
        "trainable_parameters_during_prototype_calibration": 0,
        "encoder_sha256": encoder_hash,
        "history": history,
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
            "thread_environment": {
                name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS")
            },
            "packages": packages,
        },
        "partition": _partition_manifest(data, partition),
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="engineering fixture; not real EEG")
    source.add_argument("--data", type=Path, help="validated WindowDataset .npz archive")
    parser.add_argument("--representation", choices=("bands", "raw"), default="bands",
                        help="synthetic representation; file input uses its stored representation")
    parser.add_argument("--encoder", choices=("control", "keras"), default="control")
    parser.add_argument("--target-subject", type=int, default=0)
    parser.add_argument("--validation-subject", type=int, default=1)
    parser.add_argument("--k", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--strict-stimuli", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    data = (
        synthetic_dataset(args.representation, seed=args.seed)
        if args.synthetic else WindowDataset.load(args.data)
    )
    result = run_experiment(
        data, args.output, target_subject=args.target_subject,
        validation_subject=args.validation_subject, k=args.k, fold=args.fold,
        source_stimulus_holdout=args.strict_stimuli, encoder_kind=args.encoder,
        epochs=args.epochs, seed=args.seed,
    )
    print(result["evidence"])
    print(f"Saved results to {args.output}")
    print(f"Calibration computation (loaded windows): {result['timing_seconds']['calibration_total']:.6f}s")


if __name__ == "__main__":
    main()
