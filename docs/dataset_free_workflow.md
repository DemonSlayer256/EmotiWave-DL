# Dataset-free development and validation

This workflow develops engineering infrastructure without FACED or MPED. The
artificial examples deliberately contain easy class-dependent patterns; they
are **not EEG measurements** and cannot establish emotion accuracy, biological
validity, generalization, or suitability for clinical or product use.

## What exists

- A validated dataset-independent window format and seeded synthetic fixtures
  for band features and raw-shaped inputs.
- One target subject, a distinct source-validation subject, and remaining
  source-training subjects. Target calibration and test trials/stimuli are
  disjoint. The stricter option excludes the target test stimuli from source
  training and source validation.
- A feature-only nearest-prototype **control**, plus compact Keras encoders
  for band-feature and raw-shaped inputs. The band encoder is an MLP, not a
  channel-agnostic electrode-position model; the raw encoder is a compact
  temporal CNN, not an EEGNet reproduction.
- Source-supervised TensorFlow encoder training with source-validation early
  stopping, and a separate fixed-step linear-head training function. The main
  experiment currently evaluates frozen-encoder prototypes only; the linear
  head is not yet a complete comparison runner. Adapters, AdaBN, meta-learning,
  episodic training, and cross-dataset adapters are not implemented.
- Target-only input z-scoring and clip-balanced prototypes, with calibration
  state saved separately from the encoder. Input z-scoring is **not AdaBN**.
- Window- and clip-level metrics, an explicit partition manifest, parameter
  counts, environment details, and measured calibration timing.

## Setup

### TensorFlow training

On Windows, after installing Python 3.12 separately:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,neural]"
$env:KERAS_BACKEND = "tensorflow"
python -m pytest -q
```

The current machine was last checked with Python 3.14 only, and the package
index did not offer a compatible TensorFlow wheel for that interpreter.
**TensorFlow training and the two TensorFlow-specific tests have not been
verified**. The project does not install or change Python automatically.

### Dataset-free control and Keras inference

For only the non-neural synthetic control, install `.[dev]`. To check Keras
forward passes and serialization without TensorFlow, install `.[dev,inference]`
and set `KERAS_BACKEND=numpy` before starting Python:

```powershell
python -m pip install -e ".[dev,inference]"
$env:KERAS_BACKEND = "numpy"
python -m pytest -q
```

Keras' NumPy backend cannot train these models. Its optional JAX dependency
can be large. This backend is used only for inference/serialization and
synthetic timing; TensorFlow remains the selected training framework.

## Run a synthetic experiment

All commands below create new paths and deliberately refuse to overwrite an
existing run. Run them from the project root.

```powershell
python -m eegemo.experiment --synthetic --representation bands --strict-stimuli --k 1 --output runs\bands-control
python -m eegemo.experiment --synthetic --representation raw --strict-stimuli --k 2 --output runs\raw-control
```

Default `--encoder control` uses flattened input and nearest prototypes; it is
not a neural model. To attempt source-supervised neural training, first install
the TensorFlow extra, then:

```powershell
$env:KERAS_BACKEND = "tensorflow"
python -m eegemo.experiment --synthetic --representation bands --encoder keras --strict-stimuli --k 1 --epochs 20 --output runs\bands-keras
```

`results.json` records its synthetic status, the train/validation/calibration/
test window indices and identities, configuration, per-window and per-clip
scores, and measured time. `calibration.npz` stores normalization statistics
and class prototypes, not raw recordings. A Keras run also saves
`encoder.keras` and its SHA-256 digest in the results. Reuse the **same**
encoder when loading its calibration state; matching is not yet enforced by
the state loader. Treat learned models and subject-specific statistics as
potentially sensitive data.

The CLI performs **one subject and one calibration rotation**, not LOSO or
the full set of rotations. A publication analysis needs a controlled loop over
subjects and rotations, source-only model selection, participant-level
aggregation and uncertainty intervals.

## Splits and normalization

Without `--strict-stimuli`, target calibration and test use different
stimuli, but source training may include the target test stimulus from other
subjects. With `--strict-stimuli`, those target test stimuli are also removed
from both source training and source validation. This is stronger protection
against stimulus memorization, although it does not eliminate all confounds.

The validation subject is distinct from training and target subjects. Source
training and source validation may still share stimuli with one another; the
validation score is therefore not a separately stimulus-disjoint source
validation estimate. Target test labels are not used in fitting or early
stopping. All source windows for each subject are used to estimate that
subject's input normalization; the target's statistics use calibration
windows only. This is not a strictly causal per-window normalization policy.
If source or target windows overlap, summing their durations does not give
unique signal duration.

For three target clips in each of four classes, `--k 1` or `--k 2` gives
81 possible class-balanced combinations. `--fold` selects one deterministic
combination. Folds reuse trials and are not independent participants.

## Data interface for later use

The future data adapter must produce a `WindowDataset` and save it as an NPZ
archive using `WindowDataset.save`. It must independently verify input labels
and stimulus IDs; no FACED/MPED integration is claimed by this interface.

| Field | Format |
|---|---|
| `x` | Finite floating array `(windows, channels, bands_or_time_samples)`. Consistent channel order, reference and sample rate must be established externally. |
| `labels` | Integer class per window: happy=0, sad=1, fear=2, anger=3; all four classes present. Excluded labels are filtered out before creating the dataset. |
| `subjects` | Integer participant identifier per window; IDs must be unique across datasets when combined. |
| `clips` | Integer trial identifier per window, unique within each subject. Windows of the same subject/trial must share label and stimulus. |
| `stimuli` | Integer stimulus identity per window, consistent across participants and repeated presentations. Different participants may report different emotions for the same stimulus. |
| `window_seconds` | Positive duration of each window. |
| `representation` | `bands` or `raw`; both encoders expect fixed channel count/order. |
| `synthetic` | Explicit flag, `True` only for artificial data. |

Use `--data path\to\windows.npz` instead of `--synthetic` after validating the
adapter and obtaining the appropriate data-use permissions. NPZ loading
disallows pickle; never load untrusted serialized data. The older FACED
loader uses pickle and must only be used with trusted files.

## CPU timing experiment

With the inference extra installed, for example:

```powershell
$env:KERAS_BACKEND = "numpy"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m eegemo.benchmark --representation bands --channels 32 --windows-per-clip 30 --repeats 5 --output runs\bands-cpu.json
python -m eegemo.benchmark --representation raw --channels 32 --windows-per-clip 30 --samples-per-window 250 --repeats 5 --output runs\raw-cpu.json
```

These are synthetic shapes, not loaded FACED files. They use random inputs and
**untrained** neural weights; timing includes calibration-only normalization,
batched encoder forward passes, clip-balanced prototypes and compressed
calibration-state saving. It excludes model/import startup, acquisition, raw
filtering and DE feature extraction. It is not a total-user-wait or streaming
latency measurement. Under TensorFlow the benchmark requires disabling GPU
visibility before startup, for example `$env:CUDA_VISIBLE_DEVICES = "-1"`.

### Recorded run

On this machine, Python 3.14.7, Keras 3.15.1 NumPy backend, NumPy 2.5.5,
Intel64 Family 6 Model 186 Stepping 2, 20 logical CPUs, with
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`, five warmed runs were made
sequentially for each representation. Input shapes were 32 channels and 30
one-second windows per calibration clip; raw windows had 250 samples.

| Untrained encoder | Parameters | k=1 median / max | k=2 median / max |
|---|---:|---:|---:|
| Band-feature MLP | 11,344 | 0.00356 / 0.00837 s | 0.00456 / 0.00488 s |
| Raw temporal CNN | 5,544 | 0.03438 / 0.05823 s | 0.06387 / 0.12144 s |

All observed warm runs were under one minute **for the included computation
only**. This does not establish a trained model's real-data calibration time
or accuracy, nor guarantee the same result on other devices. The generated JSON
reports are in git-ignored `runs\synthetic-readiness\`; rerun the commands on
the target system for a new measurement.

## Remaining work before research claims

1. Run TensorFlow-specific training and linear-head tests under Python 3.12.
2. Verify FACED/MPED labels, trial/stimulus identities, feature shape, channels,
   sampling, and dataset-use terms with real authorized files.
3. Implement and validate a real-data adapter, participant/rotation runner,
   reproducible aggregation, and clinically appropriate or user-centered
   deployment requirements.
4. Compare calibrated deep models and relevant baselines without test leakage;
   include uncertainty, acquisition and feature-computation time.
5. Recheck primary sources and outstanding novelty claims. No paper-specific
   conclusions are established by synthetic software tests.
