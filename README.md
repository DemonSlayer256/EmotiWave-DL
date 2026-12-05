# EEG Emotion Recognition with Fast Subject Calibration

Research prototype for 4-class (happy / sad / fear / anger) EEG emotion recognition
with fast subject calibration. Real-data accuracy and deployment speed have not been established.

## Documentation
- [docs/preprocessing_audit.md](docs/preprocessing_audit.md) - real FACED audit, preprocessing details, confirmed DE variance-floor blocker, and system diagram
- [docs/methods_and_terminology_guide.md](docs/methods_and_terminology_guide.md) - terminology, method workings, limitations, and paper-by-paper source register
- [docs/dataset_free_workflow.md](docs/dataset_free_workflow.md) - synthetic runs, split definitions, benchmark results, and remaining validation
- [docs/research_notes.md](docs/research_notes.md) — overall plan and decisions
- [docs/novelty_analysis.md](docs/novelty_analysis.md) — prior work and novelty matrix
- [docs/input_representations.md](docs/input_representations.md) — input representation survey
- [docs/datasets.md](docs/datasets.md) — dataset verification, label mapping, access templates

## Setup
For the planned TensorFlow training path, use Python 3.12 and install the neural
and test extras:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,neural]"
pytest
```

For the dataset-free NumPy control only, `python -m pip install -e ".[dev]"`
is sufficient. The separate `inference` extra and `KERAS_BACKEND=numpy` can
exercise Keras forward passes without TensorFlow; this is **not** a substitute
for validating TensorFlow training.

## Dataset-free run

```powershell
python -m eegemo.experiment --synthetic --strict-stimuli --k 1 --output runs\example
```

This runs a **non-neural control** on artificial data, not an emotion-recognition
experiment. The report and calibration state are saved in the run folder. Use
`--encoder keras` with the TensorFlow extra to train a compact encoder on source
subjects, then calibrate with target prototypes. TensorFlow training has not yet
been verified in the current environment. See the workflow document for the
input format, alternative splits, benchmarks, and limitations.

## Data
No dataset download is required for synthetic checks. `data/` is git-ignored.
The following figure shows the full 30-second raw EEG tails for four
stimulus categories from subject 000, across eight channels. Each channel
uses the same voltage scale across categories; scales differ between
channels. Channel medians are removed for display only. These individual
examples do not establish emotion-specific EEG patterns.

![Thirty seconds of raw FACED EEG for four stimulus categories](docs/raw_eeg_four_emotions_30s.png)

A [five-second anger example](docs/raw_eeg_example.png) is also available.

For quality-screened FACED DE features, first prepare the raw clips, then extract
DE into a separate archive:

```powershell
python -m pip install -e ".[preprocessing]"
python -m eegemo.cbramod.preprocess --data-root data --output data\processed\cbramod_raw_v1
python -m eegemo.preprocess_clean_de --source data\processed\cbramod_raw_v1 --output data\processed\faced_de_clean_v1.npz
eegemo --data data\processed\faced_de_clean_v1.npz --strict-stimuli --output runs\faced_control
```

If the raw directory already exists, reuse it and run only the second command.
Neither converter overwrites its output. The DE archive contains finite
one-second windows with shape `(windows, 30, 5)` and subject, clip, stimulus,
and four-class labels; the accompanying JSON records source hashes and
processing provenance. The source raw manifest retains per-clip quality
measurements, skip reasons, and interpolation decisions.

The raw step uses the final 30 seconds of each target clip, rejects gross
excursions, applies common-average reference excluding exactly flat channels,
interpolates those channels, filters at 0.05-47 Hz and resamples to 200 Hz. The DE step
reassembles each clip before applying the five additional zero-phase
band-pass filters (1-4, 4-8, 8-14, 14-31, 31-45 Hz); then it computes
30 non-overlapping one-second DE windows. Thus the raw filter and DE filters
are both applied. The model learns from DE features, not raw samples.

The archive is not globally normalized. Fit normalization on the appropriate
source-training or target-calibration partition, never on target test data.
Hold out target test clips and, for strict evaluation, their stimuli from
source training and validation. Window counts are not independent trial counts.
The cleaning is offline, and retained EEG is **not guaranteed artifact-free**:
there is no ICA or general ocular/muscle artifact removal.

The local cleaned archive contains 43,740 windows from 122 subjects. Subject 30
was excluded after clip screening; 15 clips were skipped for gross excursions.
All 122 included subjects support one calibration clip per class plus held-out
test clips; 119 support two. The example runs the non-neural control, not neural
training. TensorFlow training and real-data accuracy have not been verified.

The legacy `eegemo.preprocess_faced` converter can still create an uncleaned
DE archive directly from the BDF recordings. `faced_de_windows_v3.npz` is such
an archive, not the quality-screened input described above.

**Audit warning:** the older `faced_de_windows.npz` archive used a DE variance
floor that clipped 51.84% of its gamma features. The corrected extractor
preserves finite positive variances and rejects zero or non-finite variances;
it does not repair previously generated archives. The legacy converter reports
but does not repair exactly flat raw channel-windows. See
[the preprocessing audit](docs/preprocessing_audit.md) for details.

### Separate CBraMod raw-data preparation

The raw preparation path is separate from the DE archive:

```powershell
python -m eegemo.cbramod.preprocess --data-root data --output data\processed\cbramod_raw_v1
```

The output directory must not already exist. For a smaller pilot, append
`--subjects 0 4 30 61 100`. Each included subject has an NPZ loadable with
`WindowDataset.load`; `manifest.json` records exclusions, interpolation,
signal-quality measurements, units and preprocessing settings. Stored signals
are in volts with shape `(segments, 30, 2000)` at 200 Hz. Call
`eegemo.cbramod.preprocess.model_input` on a batch to obtain the
`(batch, 30, 10, 200)` patches scaled as microvolts/100, as in the
[CBraMod FACED loader](https://github.com/wjq-learning/CBraMod/blob/main/datasets/faced_dataset.py).
The official fixed-size 32-channel classifier heads need adaptation for this
30-channel montage. CBraMod itself and its training integration are not included.

Exactly flat channels in retained clips are interpolated. A whole 30-second
clip is skipped if any raw 10-second channel segment exceeds 5,000 microvolts
peak-to-peak; this is a conservative engineering screen, **not a validated
clinical threshold**. Subjects lacking any target class after exclusion are
omitted. Other artifacts are reported only through descriptive amplitude
measurements, not automatically removed; there is no ICA. The result is an
offline research preparation, not a fully cleaned or deployment-ready dataset.
It differs from the original FACED/CBraMod preprocessing and must be validated
before comparing accuracy.

## Code layout (`src/eegemo`)
- `labels.py` — harmonized 4-class label maps (MPED: joy + funny → happy)
- `features.py` — band-pass + differential entropy features
- `preprocess_clean_de.py` — DE extraction from quality-screened 30-second clips
- `splits.py` — clip-disjoint calibration splits (k = 1, 2 clips/emotion, all combinations), LOSO, leakage checks
- `calibration.py` — gradient-free calibration: subject standardization + prototype classifier
- `metrics.py` — accuracy, macro-F1, confusion matrix
- `faced.py` — FACED DE-feature loader (clip order must be verified against `Stimuli_info.xlsx`)
- `data.py`, `experiment.py` — validated window metadata, synthetic data, and single-rotation runs
- `models.py`, `personalization.py` — compact Keras encoders and saved subject calibration
- `benchmark.py` — synthetic-shape calibration timing, not an accuracy test
- `cbramod/` — separate 200 Hz raw-signal preparation and patch conversion
