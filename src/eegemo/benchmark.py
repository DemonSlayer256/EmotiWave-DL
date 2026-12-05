"""Synthetic-shape CPU calibration timing, never an emotion-accuracy experiment."""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import keras
import numpy as np

from .models import KerasEncoder, build_encoder
from .personalization import PersonalizedClassifier


def benchmark_calibration(
    representation: str = "bands",
    channels: int = 32,
    windows_per_clip: int = 30,
    samples_per_window: int = 250,
    repeats: int = 5,
    seed: int = 0,
) -> dict:
    if min(channels, windows_per_clip, samples_per_window, repeats) < 1:
        raise ValueError("benchmark sizes and repeats must be positive")
    if keras.backend.backend() == "tensorflow":
        import tensorflow as tf

        if tf.config.get_visible_devices("GPU"):
            raise RuntimeError("CPU benchmark requires GPU disabled before startup (CUDA_VISIBLE_DEVICES=-1)")
    elif keras.backend.backend() != "numpy":
        raise RuntimeError("CPU timing is supported here only for NumPy or CPU TensorFlow")
    keras.utils.set_random_seed(seed)
    width = 5 if representation == "bands" else samples_per_window
    encoder = KerasEncoder(build_encoder((channels, width), representation))
    rng = np.random.default_rng(seed)
    records = []
    with tempfile.TemporaryDirectory(prefix="eegemo-benchmark-") as directory:
        state_path = Path(directory) / "calibration.npz"
        for k in (1, 2):
            clips = np.repeat(np.arange(4 * k), windows_per_clip)
            labels = np.repeat(np.arange(4), k * windows_per_clip)
            x = rng.normal(size=(len(labels), channels, width)).astype(np.float32)
            # Warm the numerical runtime separately, without treating random weights as a trained model.
            encoder(x[:1])
            durations, prediction_durations = [], []
            for _ in range(repeats):
                start = perf_counter()
                calibrated = PersonalizedClassifier.calibrate(x, labels, clips, encoder=encoder)
                calibrated.save(state_path)
                durations.append(perf_counter() - start)
                start = perf_counter()
                calibrated.predict(x[:1])
                prediction_durations.append(perf_counter() - start)
            records.append({
                "k_clips_per_class": k,
                "windows": len(x),
                "retained_signal_seconds": len(x),
                "input_shape": list(x.shape),
                "calibration_seconds": durations,
                "median_calibration_seconds": float(np.median(durations)),
                "max_calibration_seconds": max(durations),
                "observed_max_below_60_seconds": max(durations) < 60,
                "single_window_prediction_seconds": prediction_durations,
                "calibration_state_bytes": state_path.stat().st_size,
            })
    return {
        "evidence": "Random inputs and UNTRAINED neural encoder; compute measurement only",
        "representation": representation, "backend": keras.backend.backend(),
        "neural_training_performed": False, "keras_version": keras.__version__,
        "numpy_version": np.__version__, "seed": seed,
        "python": platform.python_version(), "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {
            name: os.environ.get(name) for name in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS")
        },
        "encoder_parameters": int(encoder.model.count_params()),
        "timing_scope": (
            "Warmed numerical runtime; calibration-only input standardization, neural embedding "
            "forward passes, clip-balanced prototypes, and compressed state save. "
            "Excludes import/model startup, acquisition, filtering and feature extraction. "
            "No accuracy evidence and no guarantee on other hardware or real inputs."
        ),
        "assumed_window_seconds": 1.0,
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("bands", "raw"), default="bands")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--windows-per-clip", type=int, default=30)
    parser.add_argument("--samples-per-window", type=int, default=250)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark report: {args.output}")
    result = benchmark_calibration(
        representation=args.representation, channels=args.channels,
        windows_per_clip=args.windows_per_clip, samples_per_window=args.samples_per_window,
        repeats=args.repeats, seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result["evidence"])
    for record in result["records"]:
        print(
            f"k={record['k_clips_per_class']}: median calibration "
            f"{record['median_calibration_seconds']:.6f}s"
        )


if __name__ == "__main__":
    main()
