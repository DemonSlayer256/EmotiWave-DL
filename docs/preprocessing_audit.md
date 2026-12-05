# FACED preprocessing audit and whole-system design

## Update: quality-screened DE pipeline

The recommended DE path now derives features from the separate
`cbramod_raw_v1` quality-screened signals, not from the uncleaned v3 DE archive.
The source step skips an entire clip when any 10-second raw channel segment
exceeds 5,000 microvolts peak-to-peak, interpolates channels with exactly
flat one-second windows, applies common-average reference, then filters
0.05-47 Hz and resamples to 200 Hz. Subjects missing a class after exclusion
are omitted. The threshold is an engineering screen, not a validated clinical
criterion; exact-flat detection and the excursion screen do not detect all
bad channels or artifacts. The source manifest records all clip-level
measurements, skip reasons, and interpolation decisions.

The new DE converter reassembles the three consecutive 10-second stored
segments of each retained clip. It applies the five existing zero-phase
Butterworth band filters to the full 30-second clip, *after* the raw step's
0.05-47 Hz filter, then computes 30 non-overlapping one-second DE windows.
Consequently this is double-filtered relative to the original DE converter,
and filter-edge effects remain at the start and end of each cropped clip.
The saved array is `(windows, 30, 5)` float32, with separate labels and
subject, clip and stimulus IDs. Its manifest records the source manifest and
subject-file SHA-256 hashes, settings, subject class counts and exclusions.
The raw signals are in volts when DE variance is computed in float64.

No global normalization is applied: fit statistics within the appropriate
source-training or target-calibration partition. Do not fit on the target
test set. The processing is offline and no ICA or general ocular/muscle
artifact removal is performed. Additional signal-quality review and
leakage-resistant real-data model evaluation remain necessary; this pipeline
does not establish model accuracy or deployment readiness.

The local `faced_de_clean_v1` archive was checked against every subject and
clip in the raw manifest: it contains 43,740 finite windows from 1,458 clips
across 122 subjects. All 15 skipped clips exceeded the excursion threshold;
subject 30's other three retained clips are absent because the subject lacks
all four classes. The per-class window counts are 10,950 happy, 10,890 sad,
10,950 fear and 10,950 anger. All 122 included subjects have enough clips
for one-shot calibration with disjoint test clips, while 119 have enough for
two-shot calibration; subjects 3, 4 and 91 do not qualify for two-shot.
Representative feature recomputation and strict source-stimulus split checks
passed. This is data-pipeline validation, not neural-network validation.

The remaining sections describe the earlier audit and legacy converter unless
explicitly noted; their historical conclusions and counts are not the
quality-screened archive's counts.

## Update: DE numerical correction

The extractor now calculates population variance in float64 without the
fixed floor, and fails with recording, video, band, channel index and window
context when variance is zero or non-finite. Feature outputs remain float32;
input EEG remains in volts. The preprocessing manifest records the formula,
units, numerical policy and output dtype. It also reports raw channel-windows
that are exactly constant before filtering, including subject, video, channel
and window indices. Filtering can otherwise introduce tiny numerical
fluctuations into flat data. Reported segments are not rejected or repaired.
This limited check does not detect all flat, clipped or noisy signals. This
change cannot restore values in the old archive: regenerate to a new path and
validate it separately.

The measurements below describe the **original implementation and archive**.
The numerical correction does not itself resolve the signal-quality,
reference, artifact, filtering-boundary or research-validation questions.

### Corrected archive check

The regenerated `data/processed/faced_de_windows_v3.npz` contains 44,280
finite feature windows from 123 subjects. Labels, subjects, clips and stimuli
match the original archive; values outside the old floor match it to within
float32 precision. The new manifest reports 420 exactly flat raw
channel-windows: subject 30, channel F8, in all 12 target clips (360 windows);
and subject 100, channel PO3, in two target clips (60 windows). No data was
rejected or repaired. These flags require a prespecified handling decision
and additional signal-quality review before freezing the research baseline.

## Verdict

The audited module was an operational FACED-to-feature converter, but it was
**not yet ready to freeze for publication or deployment**. Its labels, channel
harmonization, sample boundaries and saved feature shapes check out on the local
dataset. However, the differential-entropy variance floor destroys variation
in a substantial fraction of the saved features. Fix that numerical issue and
regenerate a separately versioned feature archive before treating these features
as the research baseline.

This was a read-only audit of the implementation and raw/processed recordings.
No preprocessing implementation or existing dataset was changed. MNE was added
only to the session's temporary validation environment.

## 1. What was actually verified

Local input: `data/sub-000` through `data/sub-122`.

- 123 real binary BDF recordings, totaling 33,719,359,104 bytes (33.72 GB,
  approximately 31.40 GiB), not Git-annex pointer files.
- Every BDF file size agrees with its header's channel/sample/record counts.
- All 123 headers contain 32 channels and identify physical dimensions as `uV`.
- The channel TSV order agrees with the BDF header for every recording.
- Sampling rates from the BDF headers agree with their EEG JSON sidecars:
  68 subjects at 1000 Hz and 55 at 250 Hz.
- Target-event parsing, label mapping, tail sample boundaries and saved
  subject/clip label counts were checked for all subjects.
- Three representatives covering the observed sampling-rate/channel-name
  combinations were read through MNE: subjects 000, 004 and 061.
  Their 12 target clips each were reprocessed: all 1,080 resulting feature
  windows matched the stored float32 output exactly. This establishes
  reproducibility of the current computation, not scientific correctness of
  every preprocessing choice.
- Existing split validation passed on the actual archive for both target-only
  clip separation and strict source-stimulus holdout.
- The test suite produced **42 passed, 2 skipped**, with 23 upstream
  Keras/NumPy deprecation warnings. The two skipped tests exercise TensorFlow
  training. The test run used Keras' NumPy backend, not TensorFlow training.

These are structural and representative signal-level checks, not a complete
manual signal-quality review of all 33.72 GB or proof of emotion accuracy.
The BIDS conversion script's prose mentions a different sampling-rate split;
the counts above come from the files actually present locally.

### Saved archive

`data/processed/faced_de_windows.npz` loads through `WindowDataset.load`
with finite float32 values, `synthetic=False`, and shape:

```text
(44,280 windows, 30 scalp channels, 5 frequency bands)
```

Each subject supplies 12 clips x 30 windows = 360 windows. Each of the four
classes supplies 11,070 windows across subjects. Each model input contains
150 DE values. Windows from a clip are correlated observations, not 30
independent trials.

## 2. Current preprocessing, step by step

The main converter is `src/eegemo/preprocess_faced.py`; filtering and entropy
are implemented in `src/eegemo/features.py`.

### 2.1 Recording and event discovery

The converter discovers BDF recordings, reads the corresponding `events.tsv`
and EEG JSON, and opens recordings lazily through MNE. Only the required
30-second segments are requested rather than loading complete sessions into
memory. It checks sampling-rate agreement, selected event timing, expected
channel identities and output dimensions, and closes recordings after use.

### 2.2 Four-class label selection

Video IDs, rather than presentation order, determine the target emotion:

| Video indices, 1-based | FACED category | Project label | Integer label |
|---|---|---|---|
| 23-25 | Joy | happy | 0 |
| 10-12 | Sadness | sad | 1 |
| 7-9 | Fear | fear | 2 |
| 1-3 | Anger | anger | 3 |

Other categories are excluded. In FACED, happy currently means **joy only**,
not all positive emotions. The event's intended emotion is checked against
the video-ID mapping. These are stimulus-target labels, not a claim that every
participant's subjective response matched them. Self-report disagreement
should be quantified in a later sensitivity analysis using a prespecified rule.

Clip and stimulus IDs are `video_index - 1`, stable across people. This enables
the later split code to distinguish a new person's clip from a genuinely
unseen stimulus.

### 2.3 Common electrode montage and units

Thirty common scalp channels are ordered identically for every person:

```text
Fp1 Fp2 Fz F3 F4 F7 F8 FC1 FC2 FC5 FC6 Cz C3 C4 T3 T4
CP1 CP2 CP5 CP6 Pz P3 P4 T5 T6 PO3 PO4 Oz O1 O2
```

Aliases are T7 -> T3, T8 -> T4, P7 -> T5 and P8 -> T6. Cohort-specific
A1/A2 or HEOR/HEOL channels are excluded. Unknown, missing or duplicate
mapped scalp channels cause errors.

MNE converts correctly labelled microvolt BDF measurements to **volts**.
All audited local BDF headers have the recognized `uV` label. The conversion
script's warning about historical malformed `?V` units is therefore not an
observed defect in these downloaded BDFs.

Dropping ocular channels is not eye-artifact removal: eye activity can still
contaminate scalp EEG. Dropping A1/A2 also does not create an average reference.
The DE converter performs no additional re-referencing. The FACED paper reports
CPz as the acquisition reference, while the example BIDS EEG JSON reports
`n/a`; verify how the BIDS conversion preserved that reference.

### 2.4 Selecting the final 30 seconds

For each selected clip, the converter computes an exclusive stop sample:

```text
stop  = round((onset + duration) * sampling_frequency)
start = stop - round(30 * sampling_frequency)
```

This yields exactly 30,000 samples/channel at 1000 Hz or 7,500 at 250 Hz.
The choice fixes the data quantity per clip and follows the intended
last-30-second feature protocol. It does not establish that the last
30 seconds are always the most emotion-informative.

The current code crops first and filters that tail. Filtering a larger
within-trial interval, then cropping the retained tail, is worth evaluating
to reduce the artificial left-edge boundary. Never filter across a
calibration/test boundary; preserve clip boundaries.

### 2.5 Five-band zero-phase filtering

Each 30-second, 30-channel segment is separately filtered into:

| Band | Cutoffs |
|---|---|
| Delta | 1-4 Hz |
| Theta | 4-8 Hz |
| Alpha | 8-14 Hz |
| Beta | 14-31 Hz |
| Gamma | 31-45 Hz |

The code uses SciPy's `butter(order=4, btype="bandpass", output="sos")`
followed by `sosfiltfilt`, at the recording's native sampling rate.
The Butterworth band-pass transformation and forward/backward application
mean this should not be described as a simple fourth-order causal filter.
Forward/backward filtering avoids phase delay but uses future samples and
changes the magnitude response relative to a single pass.

No separate resampling is applied. That is technically feasible for DE:
both recording rates support all five bands and produce the same feature
dimensions. It does not eliminate acquisition-cohort effects. A common-rate
ablation, if used, must include proper anti-alias filtering when downsampling.

There is no explicit mains notch. The upper band cutoff attenuates energy above
45 Hz but is not a brick-wall filter or proof of adequate line-noise removal.
Choose any notch after inspecting spectra and the actual line frequency.

### 2.6 One-second windows and differential entropy

Filtering occurs on the complete 30-second tail, **not independently on each
one-second window**. Each filtered band is then divided into 30 non-overlapping
one-second windows. For each channel/window/band:

```text
variance = mean((samples - mean(samples))**2)  # population variance
DE = 0.5 * ln(2 * pi * e * variance)
```

This is the entropy of a Gaussian with the observed variance, used as an
EEG feature; it is not a nonparametric estimate of arbitrary signal entropy.
It is a monotonic log-power-like feature: larger band variance gives larger
DE. Natural logarithms express it in nats. Its absolute value depends on
the signal unit, and negative DE values in volts are not themselves an error.

The output is 30 windows x 30 channels x 5 bands per clip. The converter stores
these alongside labels, subject IDs, clip IDs, stimulus IDs, window duration and
representation, plus a JSON manifest.

### 2.7 Normalization happens after splitting

The converter does not fit a dataset-wide normalizer. During source training,
the existing training code normalizes source data per subject. For a target
subject, the standardizer is fitted only on calibration features:

```text
z = (feature - calibration_mean) / (calibration_std + 1e-6)
```

The same stored statistics transform that subject's held-out test features.
Do not fit target statistics using calibration and test clips together.
This input normalization is not hidden-layer adaptive batch normalization.

## 3. Confirmed numerical blocker: variance floor

The audited version of `differential_entropy` computed:

```python
var = np.var(x, axis=axis)
return 0.5 * np.log(2 * np.pi * np.e * np.maximum(var, 1e-12))
```

Because input is in volts, this floors variance at **1 square microvolt**,
equivalent to 1 microvolt standard deviation. Genuine lower-power signals
are consequently mapped to exactly the same DE value, approximately
`-12.396572`. It is not merely protection against log(0).

Measured on the entire existing feature archive:

| Band | Values exactly at floor | Total per band | Percentage |
|---|---:|---:|---:|
| Delta | 83,712 | 1,328,400 | 6.30% |
| Theta | 180,953 | 1,328,400 | 13.62% |
| Alpha | 173,749 | 1,328,400 | 13.08% |
| Beta | 185,935 | 1,328,400 | 14.00% |
| Gamma | 688,605 | 1,328,400 | 51.84% |

Representative raw-signal recomputations also directly confirmed that
variances fall below this threshold. Z-scoring cannot restore the lost values.

An independent scale check demonstrates the issue: DE should obey
`h(a*x) = h(x) + ln(abs(a))` for a nondegenerate signal. For a 0.1-microvolt,
10-Hz sinusoid converted from volts to microvolts, the expected shift is
13.81551 nats; this implementation returns 11.16635 because the volt-scale
variance was floored.

### Required correction before freezing the baseline

Use an explicitly documented signal unit and distinguish numerical protection
from physiological quality thresholds. Either keep volts with a numerical
zero-protection scheme that preserves nonzero low-power variance, or convert
to microvolts consistently and choose a documented numerical guard there.
Flat/dead channels should be flagged by quality control rather than silently
treated as ordinary observations. Do not mix the two unit conventions between
calibration and prediction.

Add focused regression tests for low-amplitude signals and the unit-scaling
identity. Then regenerate to a **new output path** and retain provenance;
the current CLI correctly refuses overwriting existing output. Merely editing
the formula does not repair the already saved archive or trained models.

## 4. What is still missing or intentionally absent

### Research readiness

1. Validate a newly generated archive using the corrected DE calculation; do
   not use the original floored archive as the corrected baseline.
2. Produce signal-quality reports: flat channels, clipping/saturation,
   amplitude excursions, line-noise spectra and rejected/interpolated data.
   The sampled raw signals have large offsets/excursions; this motivates
   inspection but alone does not distinguish DC offsets from artifacts.
3. Decide and document the reference and artifact strategy based on acquisition
   provenance. ICA is an option, not a universally mandatory or automatically
   superior preprocessing step. If using ocular regressors, retain them in a
   separate cleaning branch before dropping them from model inputs.
4. Evaluate boundary handling and sensitivity to sampling-rate cohorts.
5. Add stronger cache provenance: input identity/checksums, code version,
   dependency versions, units, numerical guard and quality-control counts.
   The current JSON already records useful settings, but not all of these.
6. Validate actual TensorFlow training, aggregate target-subject/rotation
   experiments and quantify real accuracy. Nothing in this audit establishes
   a deep-learning result or fulfills a novelty claim.

Quality-control or adaptive preprocessing choices must not be tuned using
held-out target labels. Subject/clip filters and exclusions need explicit,
prespecified reporting rather than hidden removal of difficult cases.

### Deployment readiness

- `sosfiltfilt` is offline: it uses the future of each processed segment.
- Selecting a clip's final 30 seconds assumes its end is known.
- There is no stateful causal streaming filter, packet handling, drift monitor
  or signal-quality/uncertainty rejection path yet.
- A causal alternative needs its own validated filter state, warm-up, latency
  and accuracy measurements; it is not a drop-in equivalent.
- The DE converter supplies DE inputs only. A separate experimental CBraMod
  raw exporter now produces 200 Hz windows and quality reports, but its
  artifact policy and model integration still need validation.
- The current montage is fixed at 30 channels, not a channel-agnostic or
  reduced-headset implementation.

Artifact removal, baseline correction, resampling, referencing and notch
filtering are design choices to justify and test, not a checklist that must
all be added indiscriminately.

## 5. Whole-system design

```mermaid
flowchart TD
    A[FACED BDF + events + channel/EEG metadata]
    B[Validate rates, units, montage and target labels]
    C[Select 12 clips; retain final 30 seconds per clip]
    D[Five-band offline filtering; 1-second windows; DE]
    E[Feature cache plus subject, clip and stimulus IDs]
    F[Subject/clip-aware split; optional strict stimulus holdout]
    G[Source subjects: per-subject normalization]
    H[Compact Keras encoder; supervised four-class pretraining]
    I[Separate source subject: validation and model selection]
    J[Freeze encoder]
    K[Target: k=1 or 2 calibration clips per emotion]
    L[Fit target normalization on calibration only]
    M[Encode calibration; create four clip-balanced prototypes]
    N[Target held-out clips; apply saved normalization]
    O[Same frozen encoder; cosine-nearest prototype]
    P[Happy / sad / fear / anger]
    Q[Window and clip metrics; subject-level aggregation; CPU timing]
    A --> B --> C --> D --> E --> F
    F --> G --> H --> J
    F --> I --> H
    F --> K --> L --> M
    J --> M
    F --> N --> O --> P --> Q
    L --> N
    J --> O
    M --> O
```

**Status at the time of the audit:** preprocessing and feature caching execute
and representative output is reproducible, but the DE floor was a blocker.
The extractor has since been corrected as described above; corrected archives
still need validation. Split, model construction,
inference and prototype components exist. TensorFlow training and a full real
FACED evaluation remain unverified. Streaming, systematic quality control and
cross-dataset validation are not implemented end-to-end.

Source model: 150 DE inputs -> Dense(64, ELU) -> 16-dimensional embedding;
a four-class head is attached for source training. The deployed encoder
contains 10,704 parameters for the current 30-channel DE input. Source training
does not have to repeat during target calibration.

For the target person, k=1 uses four calibration clips and leaves eight test
clips; k=2 uses eight calibration clips and leaves four test clips. At 30
retained seconds per clip this represents 120 or 240 seconds of retained EEG,
not necessarily the duration of a complete acquisition session. Actual clip
durations, induction, rest and setup add time. Acquisition time, preprocessing
time, model loading and prototype fitting must be reported separately.

Pretraining holds the target subject out. Because calibration supplies target
labels, the final task is few-shot subject personalization, not zero-shot
subject-independent classification. Keep whole clips together when splitting;
randomly splitting their one-second windows is not a valid generalization
test. The stricter option also excludes target test stimuli from every source
subject, separating subject adaptation from stimulus recognition.
