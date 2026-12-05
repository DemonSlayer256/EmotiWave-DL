# EEG Emotion Recognition: Methods, Terminology, and Paper-by-Paper Guide

Prepared for the four-class happy / sad / fear / anger fast-calibration project.

## How to use this document

This is an explanatory companion to [research_notes.md](research_notes.md), [input_representations.md](input_representations.md), [novelty_analysis.md](novelty_analysis.md), and [datasets.md](datasets.md). It covers the methods and paper names recorded in those documents, plus leads retained from the earlier discussion.

Read Sections 1-3 for the signal-processing foundation, Sections 4-9 for model and adaptation methods, and Sections 10-12 for evaluation and application to this project. Section 13 maps individual papers to those explanations and supplies source links.

### Evidence and publication-use policy

- **General explanation:** a standard mathematical or conceptual account of a method. It does not imply that every paper bearing that method's name uses the exact implementation described here.
- **Recorded paper summary:** an explanation based on the literature notes already collected in this project. Some earlier checks verified only titles, abstracts, or metadata, not full methods or released code.
- **Pending verification:** the exact architecture, citation, or protocol was not established in the previous research. These entries are included for coverage, not presented as fully reviewed papers.
- No new experiments or independent source-verification campaign were performed to produce this guide. Previously recorded reference links are starting points for checking the original sources, not a guarantee of bibliographic accuracy.
- A paper title or abstract cannot establish all training details. In particular, do not infer leakage, CPU speed, missing experiments, or novelty from an accuracy value or a title.
- Numerical performance claims are deliberately not reproduced here. They are protocol-dependent and several earlier notes contain provisional figures.

**Important corrections to earlier shorthand**

1. Input z-scoring is **not the same method as AdaBN**.
2. Few-shot does not necessarily mean few clips: a paper's "shot" may be a short window.
3. Few trainable parameters do not necessarily mean cheap inference.
4. A foundation model need not be fully fine-tuned; a frozen encoder with a small head is also possible, although its forward pass may remain expensive.
5. Different clips for target calibration and target testing do not guarantee that test stimuli were absent from source-subject pretraining.
6. Better accuracy after adaptation is not, on its own, evidence of leakage.
7. Four valence-arousal quadrants cannot uniquely represent happy, sad, fear, and anger.
8. A single dataset paper is not a new neural-network method, and a review is not a primary experimental result.

## Contents

1. [Problem and EEG vocabulary](#1-problem-and-eeg-vocabulary)
2. [Preprocessing and signal quality](#2-preprocessing-and-signal-quality)
3. [Input representations and feature extraction](#3-input-representations-and-feature-extraction)
4. [Neural-network building blocks](#4-neural-network-building-blocks)
5. [Major supervised EEG model families](#5-major-supervised-eeg-model-families)
6. [Transfer learning and distribution alignment](#6-transfer-learning-and-distribution-alignment)
7. [Few-shot learning and fast calibration](#7-few-shot-learning-and-fast-calibration)
8. [Self-supervision and foundation models](#8-self-supervision-and-foundation-models)
9. [Multimodal learning and efficient deployment](#9-multimodal-learning-and-efficient-deployment)
10. [Evaluation, leakage, and scientific interpretation](#10-evaluation-leakage-and-scientific-interpretation)
11. [Metrics, compute, and uncertainty](#11-metrics-compute-and-uncertainty)
12. [Putting the methods together for this project](#12-putting-the-methods-together-for-this-project)
13. [Paper-by-paper explanatory catalogue and source register](#13-paper-by-paper-explanatory-catalogue-and-source-register)
14. [Abbreviation index](#14-abbreviation-index)

---

## 1. Problem and EEG vocabulary

### 1.1 What EEG measures

Electroencephalography (EEG) measures voltage differences at scalp electrodes. Signals reflect mixtures of many neural sources, recording hardware effects, and non-neural activity. An electrode is not a direct measurement of one emotion or one isolated brain region.

- **Channel / electrode:** one recorded signal. The reference scheme affects how that signal is defined.
- **Montage:** electrode locations and recording arrangement. A 32-channel and a 62-channel montage differ in coverage, not just array length.
- **10-20 system:** a standardized scalp-location naming convention. F, T, C, P, and O roughly indicate frontal, temporal, central, parietal, and occipital locations. Electrode coordinates can be used as model inputs.
- **Reference / re-referencing:** the voltage baseline against which channels are measured. Common-average referencing subtracts the mean across selected electrodes at each time point. Different references change covariance and feature distributions.
- **Sampling rate, `fs`:** samples per second, in hertz. At 250 Hz, one second contains 250 samples per channel.
- **Nyquist frequency:** `fs / 2`; frequencies at or above this cannot be represented unambiguously.

### 1.2 Emotion labels

**Discrete classification** assigns a category such as joy, anger, fear, or sadness. **Dimensional classification** predicts quantities such as:

- **Valence:** pleasant versus unpleasant.
- **Arousal:** low versus high activation.
- **Dominance:** perceived control.

Fear and anger can both have low valence and high arousal. Thus a low-valence/high-arousal label cannot tell them apart. DEAP-style quadrants address a different target from our four discrete classes.

**Stimulus-assigned labels** describe the intended emotion of a clip. **Self-report labels** describe what a participant says they felt. Neither is a direct physiological ground truth, and they may disagree. Our paper must state which target it predicts.

**Label harmonization** maps dataset categories to common targets. Our current choices are FACED joy -> happy and MPED joy + funny -> happy, with sadness -> sad. Merging funny with joy is a project decision, not a universal equivalence established by neuroscience.

### 1.3 Units of data

- **Subject:** participant.
- **Session:** one recording occasion; another day or setup can create a new domain shift.
- **Stimulus / clip:** the video or other material presented.
- **Trial:** one presentation and associated recording; repeated presentations may share a stimulus.
- **Window / epoch:** a short segment extracted from a trial. In model training, "epoch" also means one pass through the training dataset; the two usages are different.
- **Example / sample:** ambiguous. It may mean one voltage measurement, one window, or one trial. Always specify.

For example, one 30-second clip can produce thirty non-overlapping 1-second windows. Those are thirty model inputs but only one independent stimulus presentation.

### 1.4 What fast personalization means

The desired process is:

`other people's EEG -> offline pretraining -> new user's calibration EEG -> personalized predictions`

The new subject must be absent from offline training and hyperparameter selection if we claim adaptation to a previously unseen user. Once labeled target data are used, the evaluation is **supervised subject adaptation / personalized calibration**, not zero-calibration subject-independent recognition.

Separate:

- **Acquisition time:** how long the user wears the headset and provides calibration data.
- **Calibration computation:** processing, embedding extraction, fitting statistics/head, and saving the personalized state.
- **Prediction latency:** how long each later prediction takes, including the observation window.

The project's under-one-minute target concerns computation; it does not mean the user supplies all calibration EEG in under one minute.

## 2. Preprocessing and signal quality

### 2.1 Band-pass and notch filtering

A **band-pass filter** retains a frequency range and attenuates others. A **Butterworth** design has a smooth passband; filter order controls roll-off and computational cost.

A **notch filter** attenuates a narrow line-noise frequency, usually 50 or 60 Hz. Whether it is needed depends on acquisition and the rest of the filter chain.

**Why:** reduce slow drift, electrical interference, or high-frequency noise before feature extraction.

**Limitations:** filtering cannot separate all muscle activity from neural activity. Gamma-band EEG can be contaminated by muscle signals. Selecting bands based on test accuracy would bias evaluation.

Earlier notes proposed both 4-45 Hz preprocessing and five bands including delta around 1-4 Hz. Those choices are inconsistent if applied together: removing frequencies below 4 Hz removes most delta information. Decide the passband and band definitions jointly, and document exact edges.

### 2.2 Zero-phase versus causal filtering

**Forward-backward filtering** applies a filter in both directions, reducing phase distortion but using future samples. It is suitable for offline clips or buffered processing with an explicitly stated delay.

**Causal filtering** uses only present and past samples, making it appropriate for genuinely streaming systems. Its phase and startup effects differ.

Do not advertise a zero-latency online pipeline solely because an offline model predicts quickly. A real-time version needs causal processing or a declared buffering delay.

### 2.3 Artifact handling: ICA and adaptive filters

**Independent component analysis (ICA)** approximates multichannel EEG as a linear mixture of independent components. Components associated with eye blinks, eye movements, or muscle activity can be identified and removed, then the EEG reconstructed.

**Why:** artifacts may be much larger than neural signals and may correlate with stimuli.

**Limitations:** component identification is imperfect; ICA needs adequate data and channel information, can remove useful signals, and has fitting cost. For deployment, include fitting/application time. Do not fit a target preprocessing transform using held-out target test data in an inductive experiment.

An **adaptive filter** updates its coefficients to suppress interference, often using an artifact-reference signal such as electrooculography (EOG). It is attractive online but needs a useful reference and a justified update rule.

### 2.4 Resampling and anti-aliasing

**Downsampling** reduces sample rate and storage/compute. Frequencies above the new Nyquist frequency must be attenuated first using an anti-aliasing filter.

**Why:** harmonize datasets recorded at different rates and avoid processing unnecessary samples.

**Limitations:** resampling does not harmonize reference, electrode coverage, device gain, or participant populations.

### 2.5 Windowing, overlap, and baseline correction

Window length trades temporal resolution for stable spectral estimates. Short windows permit more frequent predictions but can give noisy low-frequency estimates. Overlap gives denser predictions, not proportionally more independent evidence.

**Baseline correction** subtracts a pre-stimulus signal or feature baseline. It can reduce individual offsets but requires a comparable baseline at deployment. It differs from z-scoring.

Filtering, smoothing, or feature extraction across split boundaries can share information. Keep calibration/test trials separate before applying operations that mix their data.

### 2.6 Normalization

Standardization maps each feature to:

`x_standardized = (x - mean_calibration) / (std_calibration + epsilon)`

**Why:** subjects and sessions have different amplitude scales and offsets. **Epsilon** prevents division by zero.

Fit statistics on calibration data and freeze them for subsequent test inputs in the main inductive protocol. Apply a consistent subject-normalization recipe during source training. Otherwise training and deployment inputs can follow incompatible distributions.

Input standardization is inexpensive, but it does not directly adapt intermediate neural-network feature distributions. See AdaBN in Section 6.

## 3. Input representations and feature extraction

### 3.1 Frequency bands, PSD, and band power

Common approximate bands are delta, theta, alpha, beta, and gamma. Exact limits vary across papers. A band has no one-to-one relationship with a specific emotion.

**Power spectral density (PSD)** describes how signal power is distributed over frequency. Welch estimation averages spectra from shorter, possibly overlapping segments to reduce variance. **Band power** integrates PSD over a frequency range.

**Why:** compact summary of oscillatory activity; much smaller than raw EEG.

**Cost / limits:** spectral estimation is cheap relative to many large networks, but discards waveform details. Estimates depend on sampling, reference, window length, units, and artifact treatment.

### 3.2 Differential entropy (DE)

For a continuous random variable, differential entropy measures distributional spread. Assuming a band-filtered signal is Gaussian:

`DE = 0.5 * ln(2 * pi * e * variance)`

**Working:** filter a channel into each band, calculate variance in each window, and apply the equation. For `C` channels and `B` bands, one window becomes `C x B` numbers.

**Why:** log-compressed energy-like features are compact and have extensive EEG-emotion precedent: Duan; Zheng and Lu; stable-pattern work [R01-R03].

**Limits:** Gaussian DE is a distributional assumption, not a measurement of emotional complexity. For the same filtered signal, DE and log variance contain essentially the same information up to scale and constants. Units and preprocessing matter. DE is not guaranteed to beat raw EEG in our setting.

### 3.3 Differential and ratio asymmetry

**DASM** compares DE between paired hemispheric electrodes, often by subtraction. **RASM** uses a ratio; exact definitions must follow the chosen paper. **DCAU** compares selected anterior/posterior relationships using the source's definitions.

**Why:** encode hypotheses about hemispheric or regional differences with few extra features [R03, R19].

**Limits:** asymmetry is not a deterministic emotion code. Pairing requires compatible electrodes; ratios can be unstable when denominators are small or when applied to signed log features.

### 3.4 Hjorth parameters and fractal features

- **Activity:** signal variance.
- **Mobility:** approximately `sqrt(var(first derivative) / var(signal))`.
- **Complexity:** mobility of the derivative divided by mobility of the signal; reflects deviation from a simple oscillation.
- **Fractal dimension:** family of measures estimating waveform roughness or self-similarity; Higuchi and other estimators are not interchangeable.

**Why:** inexpensive complementary time-domain descriptors, reviewed by Jenke et al. [R04].

**Limits:** noise and window length affect them. Feature extraction alone is not deep learning; a downstream learned encoder can still satisfy a deep-learning methodology.

### 3.5 Linear dynamical system (LDS) smoothing

Model an unobserved, slowly changing state:

`state_t = A * state_(t-1) + noise`

`observed_features_t = H * state_t + noise`

Kalman filtering/smoothing estimates latent states from noisy features.

**Why:** emotion-related patterns may vary more slowly than window-level feature noise [R03].

**Limits:** a smoother may use future windows, while a causal filter does not. Do not smooth across calibration/test boundaries; report whether test-time processing is causal.

### 3.6 Electrode maps and 2D/3D/4D tensors

Place channel values onto a scalp-like grid. Missing grid points can be zero-filled or interpolated. **Radial basis function (RBF) interpolation** estimates spatial values from distance-dependent basis functions.

- **2D map:** height x width, often with bands as feature channels.
- **3D representation:** for example height x width x time.
- **4D representation:** for example height x width x frequency band x time.

**Why:** expose spatial organization to CNNs; used by CRNN, 4D-CRNN, 4D-aNN, and TDMNN families [R05-R09, P01].

**Limits:** interpolation adds no new measurements. Resizing a scalp grid to a large image can increase cost without increasing physical resolution. Tensor rank does not tell us the convolution dimensionality: a "4D input" model need not perform a literal four-dimensional convolution.

Cho and Hwang's spatially interpolated voltage frames are not the same input as DE maps; these were conflated in one earlier research lead.

### 3.7 Raw EEG

Input is a channel x time array, or a batch of such arrays. The network learns temporal filters, spatial combinations, and discriminative features jointly.

**Why:** avoids committing to hand-designed bands and may retain transient or phase information [R10-R15].

**Limits:** larger input, more sensitivity to acquisition details, and potentially higher data requirements. Compact raw-input models can nevertheless be fast and competitive; this requires measurement, not an assumption.

### 3.8 STFT, CWT, wavelet packets, and recurrence plots

**Short-time Fourier transform (STFT):** slide a window through time and compute a Fourier transform at each position. Magnitude/power gives a spectrogram. It has a fixed time-frequency resolution trade-off.

**Continuous wavelet transform (CWT):** correlate the signal with shifted and scaled wavelets. A scalogram displays magnitude or power across time and scale/frequency, with scale-dependent resolution.

**Wavelet packet transform:** recursively split both low- and high-frequency branches to produce a richer frequency decomposition.

**Why:** CNNs can learn time-frequency patterns that fixed band averages miss. Almanza-Conejo is the CWT-CNN lead; wavelet and Haar-wavelet papers are separately recorded in Section 13.

**Limits:** image generation, per-channel storage, and image CNNs may be expensive. Methodological descriptions of STFT here do not establish that our literature search verified a particular STFT-emotion paper.

**Recurrence plot:** reconstruct a dynamical state trajectory and create a matrix indicating when states are close. It exposes repeated temporal patterns.

**Limits:** sensitive to embedding parameters and distance threshold; potentially quadratic in trajectory length. The earlier Bahari/Janghorbani lead uses KNN, not a deep network [R20].

### 3.9 Connectivity features

- **Pearson correlation:** normalized linear amplitude co-variation between two channels.
- **Coherence:** frequency-specific association derived from cross- and auto-spectra.
- **Phase-locking value (PLV):** consistency of phase difference:
  `PLV(i,j) = abs(mean(exp(j * (phase_i - phase_j))))`.
- **Phase-lag index (PLI):** consistency of the sign of a nonzero phase lag; intended to reduce sensitivity to some zero-lag mixing effects.

**Why:** represent relationships between electrodes rather than treating channels independently; connectivity can define graph edges [R18].

**Limits:** common reference and volume conduction can create apparent coupling. PLV is not proof of causal communication. Full pairwise computation/storage grows roughly with `C^2`; short-window estimates can be unreliable.

### 3.10 Covariance, SPD matrices, and tangent space

For centered multichannel data `X`, covariance summarizes co-variation:

`S = X * X^T / (T - 1)`

A matrix is **symmetric positive definite (SPD)** if it is symmetric and all eigenvalues are positive. Short/noisy recordings may yield singular covariance, so regularization or shrinkage is often needed.

SPD matrices form a curved space, or **manifold**. Ordinary element-wise averaging/distances can ignore useful geometric structure. A **Riemannian metric** defines geometry-aware distances and means. A **tangent-space map** converts SPD matrices into vectors near a reference matrix.

**Why:** compact spatial summaries and geometry-aware alignment; foundational BCI work and later emotion studies [R21, S01-S05].

**Limits:** covariance loses temporal order; matrix decomposition often scales cubically in channel count; the vector dimension changes with montage. Riemannian geometry itself is not a deep-learning method. SPDNet-style layers or a learned downstream encoder provide the neural component.

### 3.11 Patches, tokens, electrode embeddings, and set encoders

A **patch** is a short time segment, often from one channel. A **token** is its learned vector representation. **Electrode embeddings** add channel identity or location; **temporal positional embeddings** add order.

A **set encoder** applies shared processing to channel items and pools across them. Mean pooling is invariant to input ordering. Attention pooling can learn to weight items. If each item includes its electrode coordinates, spatial identity is preserved while array order need not be fixed.

**Why:** potentially share a model across differing channel counts and layouts; related ideas occur in BIOT, LaBraM, EEG-X, and topology-agnostic models [F03-F06, F09-F10].

**Limits:** accepting variable channel counts is not evidence of successful cross-headset transfer. Coordinate conventions, reference, missing regions, and device noise still matter. A graph network is not automatically montage-agnostic merely because graphs can have different sizes.

## 4. Neural-network building blocks

### 4.1 Encoder, backbone, head, embedding, and loss

- **Encoder / backbone:** the feature-producing network `z = f_theta(x)`.
- **Embedding / latent representation:** the output vector `z`, intended to preserve useful information in a smaller space.
- **Classification head:** maps `z` to class scores, often a linear or small multilayer network.
- **Logits:** scores before probability normalization.
- **Softmax:** `p_c = exp(score_c) / sum_j exp(score_j)`.
- **Cross-entropy:** `-log(p_correct)` averaged over training examples.
- **Gradient descent / backpropagation:** compute loss derivatives and update trainable parameters.
- **Regularization:** restrictions or penalties intended to reduce overfitting, such as weight decay, dropout, or graph priors.

### 4.2 CNNs and separable convolution

A **convolutional neural network (CNN)** reuses filters across locations or times. Temporal filters detect waveform patterns; spatial filters combine electrodes; image convolutions detect patterns in maps.

**Depthwise convolution** applies separate filters to input channels or feature maps. **Pointwise convolution** uses 1x1 kernels to mix them. A **separable convolution** factors operations to reduce parameters and multiplication cost.

**Why:** strong local structure with parameter sharing; EEGNet uses efficient convolutional building blocks [R10].

**Limits:** locality depends on the representation. Adjacent array indices are not necessarily adjacent scalp electrodes.

### 4.3 RNNs, LSTM, and bidirectional LSTM

A **recurrent neural network (RNN)** maintains a hidden state as it reads a sequence. **Long short-term memory (LSTM)** adds input, forget, and output gates plus a memory cell, helping retain information over longer sequences.

**Bidirectional LSTM (Bi-LSTM)** reads forward and backward, combining both contexts.

**Why:** model how EEG features evolve across windows, as in CRNN/ACRNN and TDMNN-style processing.

**Limits:** sequential computation can be slower than parallel CNNs. Bidirectional models require future context within the processed chunk and are not strictly causal online predictors.

### 4.4 Attention, self-attention, and transformers

**Attention** assigns data-dependent weights. Channel attention weights electrodes/features; temporal attention weights time positions.

**Self-attention** forms queries, keys, and values from the same sequence:

`Attention(Q,K,V) = softmax(Q*K^T / sqrt(d)) * V`

**Multi-head attention** learns several such relations in parallel. **Cross-attention** takes queries from one representation and keys/values from another. Transformers combine attention with feed-forward blocks, normalization, residual connections, and positional information.

**Why:** relate distant times/channels and fuse views. **Limits:** dense attention can cost quadratically in token count; attention weights are not automatically causal or faithful explanations of emotion physiology.

### 4.5 Graph neural networks

Channels become **nodes**, their features are node attributes, and an **adjacency matrix** encodes edges. Message passing mixes neighboring features. A common illustrative update is:

`H_next = activation(A_normalized * H * W)`

Edges may come from electrode distance, connectivity, a learned matrix, or combinations.

**Why:** represent irregular electrode layouts and interactions more directly than a rectangular image [R16-R18].

**Limits:** learned adjacency may capture recording artifacts; graph design and regularization matter. Learned adjacency is not necessarily a physiological connectivity estimate.

### 4.6 Dense connections, capsules, residuals, and neural ODEs

- **Dense network connections:** concatenate outputs of earlier layers to later ones, encouraging feature reuse; not just a fully connected layer.
- **Residual connection:** add an input to a transformation of itself, easing optimization.
- **Capsule network:** uses vector-valued units intended to encode attributes and agreement between parts, with routing mechanisms. Bidirectional capsule variants require paper-specific definitions.
- **Neural ordinary differential equation (neural ODE):** models a hidden state evolving under a learned continuous-time derivative, solved numerically. It is not intrinsically faster than a fixed-depth network.

These explain terms in MetaEmotionNet, Bi-CapsNet, and manifold-contrastive leads; exact configurations remain paper-specific.

## 5. Major supervised EEG model families

| Family / papers | How it works | Why use it here? | Main limitation |
|---|---|---|---|
| DE + DBN [R02] | Feed band descriptors into a deep belief network, historically built from stacked restricted Boltzmann machines and then supervised tuning. | Establishes an early deep-learning band-feature baseline. | Older optimization/architecture; not evidence that DBNs are currently best. |
| EEGNet [R10] | Temporal convolution, depthwise spatial filtering, and separable convolution learn compact features. | Small raw-input baseline with a reusable learned encoder. | Spatial configuration often depends on channel count; size varies with configuration. |
| DeepConvNet / ShallowConvNet [R11] | Deep stacked temporal/spatial filters versus a shallower power-like pipeline using operations such as squaring and log compression. | Compare learned rich features against a strong low-complexity raw-signal model. | Foundational general EEG models, not proof of emotion/few-shot superiority. |
| CNN on DE maps [R06] | Arrange band features spatially, then learn local map patterns. | Tests value of electrode topology at low input dimensionality. | Grid/interpolation choices affect montage transfer. |
| Sequential / parallel CRNN [R08-R09] | CNN extracts spatial features and an RNN handles time; parallel variants combine separate spatial/temporal branches. | Combines where and when information occurs. | More moving parts and calibration cost than a tiny encoder. |
| 4D-CRNN [R05] | Organize spatial, spectral, and temporal information in a tensor, learn spatial features, and aggregate temporal structure recurrently. | Strong precedent for DE-map plus temporal learning. | Exact axes, bands, and convolution operators must follow the source. |
| 4D-aNN [L01] | Recorded as attention over a four-axis EEG representation. | Motivates selecting useful spatial/spectral/temporal information. | Exact attention design was not verified. |
| Cho-Hwang 3D CNN [R07] | Interpolate voltage topographies across time and process the resulting volume with a 3D video-style network. | Shows raw spatial-temporal imaging as an alternative to DE. | Large interpolated volumes and offline evaluation do not establish deployment efficiency. |
| C3D and R(2+1)D [R07] | C3D uses 3D kernels; R(2+1)D factors spatial and temporal convolution into separate operations. | Learn temporal changes in scalp maps. | Factoring convolution does not by itself guarantee smaller/faster models. |
| TDMNN [P01] | Recorded pipeline: DE-map CNN features, scrambled feature groupings with distribution matching, parallel LSTM branches, and decision fusion. | A higher-complexity reference for subject-personalized results. | Scrambling is a training regularizer, not removal of trial dependence; exact losses/splits need source checking. |
| ACRNN [R13] | Channel weighting plus convolutional/recurrent processing and self-attention. | Learn useful electrodes and time segments. | Attention does not prove channels are causally emotion-specific. |
| TSception [R12] | Multiple temporal scales and hemispheric/asymmetric spatial processing. | Compact emotion-specific raw-input comparator. | Still needs reliable electrode ordering and source-compatible preprocessing. |
| EEG Conformer [R14] | Convolution learns local EEG structure; transformer blocks model longer dependencies. | Compare local-only against local-plus-global modeling. | Token length and attention increase cost. |
| DGCNN [R16] | Learns relationships between channel nodes while graph-convolving their features. | Flexible inter-electrode relationships. | Learned graph may overfit subjects or montage. |
| RGNN [R17] | Graph learning/convolution with regularization intended to improve robustness to EEG and subject variation. | Useful graph-transfer comparator. | Do not assume zero calibration or identical performance across montages. |
| PLV-GCN [R18] | Build relationships from phase synchrony and classify with graph convolutions. | Tests whether coupling helps beyond band power. | Reliable phase estimation and artifact control are necessary. |
| BiHDM [R19] | Model hemispheric structures and their discrepancies with learned feature processing. | Explicit spatial-asymmetry prior. | Correct hemisphere pairs/order required; not universal emotion lateralization. |
| LGGNet [R15] | Learn local anatomical-group features and global relations between groups. | Combines physiological grouping with learned graphs. | Group definitions and cost must be validated for each montage. |

Other named architectures with incomplete source coverage are registered in Section 13 rather than given invented layer-by-layer descriptions.

## 6. Transfer learning and distribution alignment

### 6.1 Source, target, domain shift, and negative transfer

A **domain** is a data distribution, such as one subject/session/dataset. **Source** domains provide pretraining data; the **target** is the new user or dataset.

**Domain shift** includes amplitude changes, electrode/reference differences, session drift, demographic variation, or different stimuli. **Negative transfer** occurs when adapting or pooling sources reduces target performance.

**Pretraining** learns reusable weights. **Fine-tuning** updates some or all of them on target data. A **linear probe** freezes the encoder and fits only a linear classifier; it assesses a representation under a restricted adaptation strategy, not the best possible full-model performance.

### 6.2 DANN and adversarial domain adaptation

A **domain-adversarial neural network (DANN)** uses:

1. An encoder.
2. An emotion classifier.
3. A domain classifier predicting subject/domain.

The emotion head learns to predict labels. The encoder is trained to make the domain classifier fail, often through a **gradient reversal layer** that flips the gradient from the domain loss.

**Why:** encourage features useful for emotion but less informative about source identity.

**Limits:** erasing all subject information may erase useful personalization. Aligning different class mixtures can mix emotions. DANN is a general domain-adaptation method, not specifically a few-shot method.

**ADDA** (adversarial discriminative domain adaptation) instead commonly trains a source encoder, then adversarially aligns a separate target encoder to source features. The earlier transformer/ADDA paper lead needs bibliographic verification.

### 6.3 MMD and multi-source adaptation

**Maximum mean discrepancy (MMD)** measures distribution difference through means in a kernel feature space:

`MMD^2 = norm(mean(phi(source)) - mean(phi(target)))^2`

**Why:** a differentiable alignment loss without a domain classifier. Used in the recorded TDMNN, EvoFA, and multi-source adaptation discussions.

**Limits:** global distribution matching does not guarantee class alignment; kernels, loss weights, and class proportions matter.

**MS-MDA** uses multi-source adaptation with source-specific processing/alignment and combined decisions [A05]. It aims to avoid treating every source subject as identical. More branches can increase training/storage costs; exact implementation must follow the paper.

### 6.4 AdaBN versus ordinary standardization

**Batch normalization (BN)** normalizes hidden activations using estimated means/variances, followed by learned scale and offset.

**Adaptive batch normalization (AdaBN)** replaces or adapts source-domain BN statistics with statistics estimated from target data while often keeping learned weights fixed [A06].

**Why:** cheap adjustment to hidden-activation distribution shift.

**Limits:** needs a network with suitable BN layers; few or class-imbalanced target examples can give unstable statistics. Updating BN layers must not accidentally activate dropout or update weights. Input z-scoring can be compared with AdaBN but is not its implementation.

**Stratified normalization** estimates statistics within defined groups such as subjects or sessions [A07]. It is a broader grouping strategy; exact variants must be distinguished experimentally.

### 6.5 Riemannian alignment / Procrustes analysis

Re-center covariance matrices using a domain reference, illustratively:

`S_aligned = M^(-1/2) * S * M^(-1/2)`

where `M` is an appropriate domain covariance mean. Riemannian Procrustes methods add geometry-aware scale/rotation alignment [S04].

**Why:** account for systematic covariance changes with relatively few fitted parameters.

**Limits:** fitting a target reference still uses target data and must obey the evaluation protocol. Supervised rotations may need target labels. Different channel counts need a common space or projection.

### 6.6 Test-time adaptation and source-free adaptation

**Test-time adaptation (TTA)** updates a model or its state during deployment using unlabeled inputs, for example through entropy minimization or a self-supervised loss.

**Source-free adaptation** has the trained source model but not the original source recordings. **Unsupervised domain adaptation** uses target inputs without their emotion labels.

**Why:** handle drift or restricted source-data availability.

**Limits:** confident wrong predictions can reinforce themselves; updates can forget earlier calibration. TTA is not always gradient-free. State clearly whether updates use only past inputs, the current input, or the complete future test batch.

## 7. Few-shot learning and fast calibration

### 7.1 N-way K-shot and support/query sets

**N-way** means `N` classes. **K-shot** means `K` labeled examples per class. **Support set** is calibration data; **query set** supplies later predictions and evaluation.

Our main setting is four-way, one- or two-**clip** calibration per class on FACED. It is not directly comparable with a paper using three 1-second windows per class.

**Episodic learning** trains by repeatedly constructing small support/query tasks, rather than only large shuffled batches. To simulate our use, tasks should separate subjects appropriately and support/query should use different clips.

### 7.2 Prototypical networks and nearest-class means

For encoder embeddings `z = f_theta(x)`, calculate a prototype:

`prototype_c = mean(embedding_i for support examples with label c)`

Predict the class with the nearest prototype under Euclidean or cosine distance.

**Working:** source training can shape embeddings through episodic query loss. Target calibration then computes class means without gradient updates.

**Why:** cheap personalization with few trainable or fitted quantities.

**Limits:** one mean poorly represents multimodal class structure. Noisy labels/poor embeddings distort prototypes. A nearest-centroid classifier on handcrafted DE alone is not a deep model; the deep-learning version uses a trained neural encoder.

For clips of unequal duration, averaging every window gives longer clips more influence. A useful comparison is to average within clips first, then average clip embeddings equally.

### 7.3 Cosine, Euclidean distance, and relation networks

**Cosine similarity** measures direction agreement after length normalization. **Euclidean distance** measures absolute distance. Both require source-validation selection, not choosing whichever works best on test subjects.

A **relation network** learns a similarity function between a query embedding and class/support representations instead of using a fixed distance.

**Why:** learned comparisons can capture more than a mean-distance rule.

**Limits:** extra parameters and query computation; a learned comparator can overfit support/query correlations.

### 7.4 MAML and subject-as-task learning

**Model-agnostic meta-learning (MAML)** learns an initialization that adapts quickly:

1. Copy parameters for one task/subject.
2. Take a small number of gradient steps on its support data.
3. Evaluate the adapted parameters on query data.
4. Update the shared initialization to improve that post-adaptation query performance across tasks.

Illustratively:

`theta_subject = theta - alpha * gradient(loss_support(theta))`

`theta <- theta - beta * gradient(mean(loss_query(theta_subject)))`

**Why:** optimize for fast learning, rather than hoping ordinary pretraining adapts easily.

**Limits:** meta-training may be expensive, especially with second-order derivatives. At deployment MAML still needs gradients. Strong performance on random-window episodes may not transfer to unseen-clip episodes.

FACE and MetaEmotionNet are recorded subject-as-task precedents [A01, A04]; MAML-EEG and other leads require further primary-source review.

### 7.5 Adapters and LoRA

An **adapter** is a small trainable module inserted into an otherwise frozen network, often down-projecting features to a bottleneck and up-projecting back with a residual connection.

**Low-rank adaptation (LoRA)** writes a weight change as:

`W_adapted = W_frozen + B*A`

where the rank of `B*A` is much smaller than the full matrix dimensions.

**Why:** reduce trainable parameters, optimizer state, and per-subject storage.

**Limits:** gradients may still need to pass through substantial network computation. Frozen weights still cost time to execute. LoRA on a large encoder does not automatically meet a CPU budget. Rank, insertion locations, and update steps affect accuracy.

### 7.6 FACE, EvoFA, MetaEmotionNet, and DP-STCL

- **FACE [A01]:** recorded as graph and CNN views fused with attention, then meta-learned partial adaptation using small modules. Its motivation is learning complementary spatial relations while limiting target updates. Our comparison should separate the value of its representation from its adaptation mechanism. Exact shot unit and clip split must be checked.
- **EvoFA [A02]:** recorded as a few-shot learner with an additional MMD-based adaptation procedure using source representations/snapshots. Its motivation is that a representation learned across sources can still mismatch a particular target. It is not equivalent to computing a mean and variance.
- **MetaEmotionNet [A04]:** spatial/spectral/temporal attention and a dense 3D-network design coupled with meta-learning, according to recorded title/metadata. Exact layers, episodes, and adaptation steps remain unverified. Its contribution cannot be reproduced from the title alone.
- **DP-STCL [A03]:** recorded as two processing orders, temporal-then-spatial and spatial-then-temporal, joined by contrastive/cross-path objectives, with a few-shot low-rank adaptation stage. It motivates studying complementary representations rather than a single ordering. Fine-tuning locations, exact architecture, and shot definitions need full-source confirmation.

None of these descriptions establishes that a paper's protocol is leaky. Our notes flag missing clip-level detail; that is a verification task, not a proven misconduct finding.

## 8. Self-supervision and foundation models

### 8.1 Supervised, self-supervised, and contrastive objectives

**Supervised learning** uses emotion labels. **Self-supervised learning (SSL)** constructs training targets from the input itself, such as predicting missing segments or matching related recordings.

**Contrastive learning** brings related examples (**positive pairs**) together and separates unrelated ones (**negative pairs**). An InfoNCE-style objective rewards a positive pair's similarity relative to alternatives; **temperature** controls how sharply similarities are weighted.

**Why:** exploit recordings without expensive target labels.

**Limits:** how positives/negatives are defined determines what is learned. Stronger augmentation is not always better: transformations can destroy emotion-related spectral/spatial information.

### 8.2 CLISA and stimulus-aligned positives

CLISA is recorded as aligning EEG from different people exposed to the same stimulus [A08].

**Working:** encourage features shared across people watching corresponding stimulus content; use the learned representation for downstream classification.

**Why:** reduce subject variation by exploiting experimental synchronization.

**Risk:** a feature can become good at recognizing film content rather than felt emotion. Therefore compare a stimulus-aligned objective against label-aware or stimulus-independent alternatives, and evaluate on stimuli absent from the source pool when making unseen-stimulus claims.

**Supervised contrastive learning** instead defines positives through emotion labels. It avoids requiring identical source clips but inherits label noise and still needs clip-independent evaluation.

### 8.3 Masked modeling, tokenization, and predictive learning

**Masked modeling** removes patches and trains a model to predict missing signals, features, or discrete codes. A **tokenizer** maps continuous input to representations; a learned codebook gives **discrete tokens**.

**Autoregressive learning** predicts later sequence elements from earlier ones. **Predictive representation learning** can use teacher targets or latent representations instead of raw reconstruction.

**Why:** learn structure from large unlabeled datasets.

**Limits:** reconstructing EEG does not guarantee that emotion classes become separable. Pretraining can learn artifacts, device identity, or dominant clinical patterns.

### 8.4 Foundation-model families and their uses

| Model / source | Main working principle | Why relevant | Caution |
|---|---|---|---|
| BENDR [F01] | Convolutional representations and masked contrastive sequence modeling. | Example of reusable EEG SSL representations. | Original non-emotion/general EEG evidence does not establish four-emotion calibration performance. |
| Neuro-GPT [F02] | Recorded as generative/predictive EEG pretraining using convolutional features and a GPT-style sequence model. | Tests whether broad temporal pretraining helps limited labels. | Exact objective and emotion applicability need source review. |
| BIOT [F03] | Converts channel-level biosignal segments into tokens for shared cross-data learning. | Different channel availability and dataset formats. | Cross-data capability is not guaranteed cross-device emotion accuracy. |
| LaBraM [F04] | Learns EEG patch/code representations and masked prediction with spatial/temporal information. | Large-scale transferable features, frozen encoder or teacher. | Check task-specific preprocessing, reference, checkpoints, and source overlap. |
| EEGPT [F05] | Spatiotemporal masked/predictive pretraining of EEG representations. | Frozen features or limited downstream adaptation. | Exact pretraining target and supported input configuration require implementation review. |
| CBraMod [F06] | Factorized/criss-cross spatial and temporal attention with masked EEG pretraining. | Strong comparison for learned raw-patch features. | Recorded FACED preprocessing is fixed-format; do not assume arbitrary montage support without checking. |
| LaBraM at Scale [F07] | Recorded scaling study of larger pretraining/models and transfer strategies. | Context for model size versus downstream adaptation. | Retained lead; exact scaling findings need primary verification. |
| EEG-PRIME [F08] | Recorded prototype-aligned conditioning, including label-semantic information. | Alternative to fitting all target parameters. | Text-label prototypes are not identical to class means from target EEG. |
| EEG-X / LUNA / CortexBridge [F09-F11] | Respectively recorded device-robust/location-aware, topology-agnostic, and cortical/montage-alignment approaches. | Ideas for varying electrode layouts. | Exact mechanisms and emotion benchmarks were not fully reviewed. |
| Brant [F12] | Foundation learning for intracranial neural signals. | Broader representation-learning context. | Intracranial signals are not interchangeable with scalp emotion EEG. |

### 8.5 GMSS, multi-view consistency, and saliency

**Graph-based multi-task SSL (GMSS)** trains representations through graph-oriented auxiliary tasks [O01]. Auxiliary tasks provide supervisory signals without relying only on emotion labels. Exact tasks must be read from the original paper.

**Multi-view learning** uses different representations of the same recording, such as topology maps and graphs. **Consistency loss**, for example mean squared error (MSE), encourages compatible embeddings or predictions.

**Saliency-based fusion** weights or selects information considered important before combining representations [O02]. Saliency can be learned or derived from gradients; the precise method differs across papers.

**Why:** encourage complementary information and reduce reliance on one view.

**Limits:** consistent views can consistently encode artifacts. Saliency is a diagnostic signal, not proof of biological mechanism.

## 9. Multimodal learning and efficient deployment

### 9.1 What peripheral modalities measure

- **ECG:** electrical heart activity; can yield heart rate and variability.
- **HRV:** heart-rate variability. Reliable estimates for some measures require longer intervals than a short EEG window.
- **GSR / EDA:** skin-conductance changes related to sympathetic activity; tonic level and phasic responses evolve on different timescales.
- **RSP:** respiratory rate and waveform.
- **Eye tracking / EOG:** gaze, pupils, blinks, or eye-movement signals, depending on instrumentation.

These can complement EEG but do not uniquely identify individual emotions. Different response delays require synchronization and a justified fusion window.

### 9.2 Early, intermediate, and late fusion

- **Early fusion:** concatenate input features before one classifier.
- **Intermediate fusion:** use separate learned encoders and combine embeddings, perhaps with gating or cross-attention.
- **Late fusion:** combine predicted scores/probabilities from separate modality classifiers.

**Why:** multiple physiological systems can supply complementary evidence. EmotionMeter, MPED, and the multimodal comparison lead motivate this [R23, D02, O03].

**Limits:** more sensors, setup time, missing-data handling, and cost. Always compare against EEG-only using the same subject/clip splits. A model must not silently require unavailable peripheral sensors at deployment.

**Missing-modality training** masks modalities during training or learns fusion that tolerates missing inputs. GUARD is a recorded related lead, but its specific mechanism is not sufficiently reviewed to reproduce [O04].

### 9.3 Distillation, pruning, and quantization

**Knowledge distillation** trains a small student to match a larger teacher's softened class probabilities or embeddings, alongside label loss.

**Why:** retain some teacher knowledge at lower deployment cost; KD-DANN combines the motivation of domain adaptation and compression [O05].

**Limits:** teacher training/inference to generate targets is an offline expense; a weak or confounded teacher transfers its weaknesses. Do not let the teacher use held-out target evaluation data.

**Pruning** removes weights, channels, or modules. **Quantization** uses lower-precision arithmetic. Both can reduce deployment cost, but actual CPU gains depend on supported kernels and hardware; smaller files alone do not prove lower latency.

These are deployment options, not verified central mechanisms of every efficiency paper mentioned.

### 9.4 Parameter efficiency versus compute efficiency

An adapter may train only a small fraction of parameters while still running a large frozen encoder. Report both trainable and total parameters, as well as end-to-end measured time.

For truly cheap calibration, first test a compact frozen encoder plus target statistics and prototypes. Do not describe the complete pipeline as gradient-free if it still updates adapter weights with backpropagation.

## 10. Evaluation, leakage, and scientific interpretation

### 10.1 Evaluation settings

| Setting | What is shared? | What question is answered? |
|---|---|---|
| Within-subject / subject-dependent | Same participant in training and testing, different allowed trials. | Can a personalized model recognize new data from a known person? |
| Cross-session | Same person, different recording sessions. | Does personalization survive session drift? |
| Subject-independent | Test subjects absent from training; no supervised target calibration. | Can a model work immediately for a new person? |
| Calibrated unseen-subject | Source subjects train the encoder; labeled target support personalizes it. | How well and how quickly can it learn a new user? |
| Cross-dataset | Source and target datasets differ. | How robust is transfer across acquisition/population/protocol shifts? |

**LOSO** holds out one subject at a time. **Grouped k-fold** holds out groups of subjects/trials as appropriate. These describe grouping, not whether calibration is permitted; state both.

### 10.2 Two distinct clip-disjoint protocols

**Protocol A: target clip-disjoint.** The target person's calibration clips differ from their test clips. However, source subjects may have watched those same test clips during pretraining.

**Protocol B: joint subject-and-stimulus holdout.** The target person and target test stimuli are both excluded from source training and source validation.

Protocol B gives stronger evidence of generalizing to new emotional stimuli. Protocol A is useful but cannot support the same claim. A trial identifier is not enough if repeated presentations of the same stimulus receive different trial IDs.

This distinction is particularly important for same-stimulus contrastive learning and the stimulus-memorization audits [Q01-Q04].

### 10.3 Leakage, confounds, and legitimate transductive adaptation

**Data leakage** is use of evaluation information unavailable under the claimed deployment/evaluation setting. Examples include:

- Splitting overlapping or closely related windows from the same trial between calibration and evaluation when claiming new-trial generalization.
- Selecting preprocessing, learning rates, epochs, or model variants by target test performance.
- Fitting target statistics on future test recordings in a supposedly inductive frozen-calibration protocol.
- Including held-out subjects in representation training while claiming completely unseen users.

**Confounding** means the model predicts through another correlated factor: film identity, facial-muscle activity, or acquisition cohort, for example.

**Transductive evaluation** intentionally allows the complete unlabeled target batch. This is not automatically invalid or "leakage" if declared, applied fairly to baselines, and matched to a realistic use case. It must not be reported as inductive online operation.

**Online adaptation** must specify ordering and which past/current inputs can update state before each scored prediction.

### 10.4 Source validation and repeated calibration splits

Use source-only validation subjects/stimuli to choose hyperparameters. Keep target query labels inaccessible until evaluation. If target-based tuning is allowed, reserve a separate validation set and count its labels/time in the calibration budget.

With three clips for each of four emotions:

- `k=1`: `3^4 = 81` support choices.
- `k=2`: `choose(3,2)^4 = 81` support choices.

Those folds reuse recordings; they are not 81 independent datasets. Average within subjects first and base uncertainty on independent participants, not on all correlated windows/folds.

For MPED, merging joy and funny can provide more happy clips than the other classes. Keep calibration budgets class-balanced, and use macro metrics so the merged class does not dominate.

### 10.5 Stimulus probes, self-reports, and explainability

A **linear probe** on frozen embeddings can test how much stimulus identity is recoverable. High stimulus decoding is a warning signal, not proof that every emotion prediction uses only stimulus.

Compare results on clips with strong versus weak self-report agreement, without choosing thresholds on the test outcome. Analyze sample counts and label uncertainty. Do not reinterpret a stimulus-label classifier as a direct readout of felt emotion.

**Ablation study:** remove or replace one component under otherwise comparable conditions. **Saliency map:** visualization of model sensitivity. **Explainability:** broader attempts to understand decisions; neither saliency nor attention alone establishes causality.

## 11. Metrics, compute, and uncertainty

### 11.1 Classification metrics

- **Confusion matrix:** rows are true classes and columns predicted classes; state this convention.
- **Accuracy:** correct predictions / all predictions.
- **Precision for class c:** `TP / (TP + FP)`.
- **Recall for class c:** `TP / (TP + FN)`.
- **F1 for class c:** `2 * precision * recall / (precision + recall)`.
- **Macro-F1:** unweighted mean of the four class F1 scores, with an explicit rule for absent classes.
- **Balanced accuracy:** mean recall across classes.

Window-level accuracy and clip-level accuracy are different. A clip prediction may average probabilities or aggregate embeddings. Choose the rule in advance and report both when useful.

A balanced four-class chance reference is 25%, but an imbalanced task also needs a majority-class baseline. Confidence/probability calibration is different from subject calibration: it asks whether predicted probabilities match empirical correctness.

### 11.2 Timing and memory

Measure:

`calibration_compute = preprocessing + target-statistics fit + encoder forward passes + head fit + save`

Report loading/startup separately as well as total first-use latency. Also specify:

- CPU model, number of threads, memory, framework/version, and precision.
- Calibration clip count, used signal duration, and total stimulus exposure.
- Warm versus cold runs and median/spread over repeats.
- Inference batch size and observation window.
- Total/trainable parameters, peak memory, and multiply-accumulate operations or FLOPs where available.

Precomputed-feature timing excludes online feature extraction unless added back. FACED's 30-second retained EEG segments do not mean a user watched only 30 seconds; actual film exposure and rating time may be longer.

### 11.3 Uncertainty and statistical comparison

Report per-subject results, mean and spread, and confidence intervals using subjects as the primary resampling unit. Use paired subject-level comparisons for competing methods.

Avoid claiming a reliable improvement from a small mean difference without uncertainty analysis. Bootstrap resampling is one option, but correlated folds/windows must not be treated as independent participants.

## 12. Putting the methods together for this project

### 12.1 A concrete explanatory pipeline

1. **Define labels:** FACED joy/sadness/fear/anger; MPED joy+funny/sadness/fear/anger.
2. **Define subject and stimulus splits before learning:** distinguish target clip-disjoint from joint subject-and-stimulus holdout.
3. **Choose a representation by source validation:** DE/log band power is a low-cost candidate, not an established winner. Compare a compact raw-input encoder.
4. **Train a neural encoder offline:** supervised, episodic/prototypical, or contrastive objectives are alternatives to compare, not all mandatory components.
5. **Observe target calibration clips:** one or two per emotion for the main FACED setting; account for full acquisition burden.
6. **Fit calibration-only normalization:** apply the same overall normalization recipe used during source learning.
7. **Extract embeddings and compute prototypes:** average within clips first if using clip-balanced prototypes.
8. **Freeze personalized state for main testing:** do not update on future test recordings.
9. **Evaluate unseen clips:** include macro-F1, clip/window performance, CPU calibration time, and participant uncertainty.
10. **Optional controlled extensions:** AdaBN, tiny adapters, graph/asymmetry features, peripheral fusion, cross-dataset transfer, or teacher distillation.

### 12.2 What each candidate is meant to contribute

| Candidate | Intended benefit | What would establish the benefit? |
|---|---|---|
| DE/log band power | Compact, inexpensive inputs. | End-to-end time/accuracy comparison with raw-input models. |
| Electrode-aware shared encoder | Handle differing channel availability. | Same trained encoder tested under specified montage/channel changes. |
| Episodic training | Learn embeddings useful with little support. | Better held-out-clip calibration than ordinary supervised pretraining. |
| Input normalization | Reduce subject-level feature shift. | No-normalization versus calibration-only normalization ablation. |
| AdaBN | Adapt hidden-feature statistics cheaply. | Correct AdaBN implementation compared separately with input z-scoring. |
| Prototypes | Gradient-free, low-storage personalization. | Accuracy/time comparison with linear-head/full fine-tuning. |
| Adapters/LoRA | More expressive personalization with few updates. | Improvement large enough to justify added CPU computation. |
| Multimodal fusion | Complement EEG information. | Matched-split EEG-only/fused comparison including sensor cost. |
| Strict stimulus holdout | Test beyond learned film identity. | Joint subject/stimulus-disjoint evaluation. |

### 12.3 What is and is not implemented

The current package has initial feature extraction, label mapping, split utilities, input standardization, prototype classification, metrics, and a FACED loader. This is infrastructure, not a trained or validated deep emotion-recognition system.

At the time of this guide:

- No trained neural encoder, source-validation pipeline, or real-data performance is established.
- `SubjectStandardizer` is input z-scoring, not AdaBN.
- The split helper separates target calibration/test clip indices; it does not by itself enforce global source-stimulus exclusion.
- Synthetic unit tests do not establish label-map correctness, real-data loader compatibility, accuracy, or a one-minute deployment threshold.

Classical feature-only or Riemannian baselines can be scientifically useful controls, but the project's proposed method must retain a learned neural component to meet the deep-learning requirement.

## 13. Paper-by-paper explanatory catalogue and source register

Identifiers below are local to this guide. Links were carried over from prior research unless explicitly marked as an unresolved lead. For publication, check author lists, title, version, year, venue, equations, protocol, and code against each primary source. A 2026/2027 record is not validated merely because it appears in the earlier notes.

### 13.1 Feature extraction and supervised architectures

| ID | Paper / source | Working, purpose, and evidence boundary |
|---|---|---|
| R01 | Duan et al., *Differential entropy feature for EEG-based emotion classification*, 2013. [DOI](https://doi.org/10.1109/NER.2013.6695876) | Gaussian DE compresses band variance into a feature. Supports Section 3.2; its original classifier need not be deep learning. |
| R02 | Zheng and Lu, *Investigating critical frequency bands and channels ... with deep neural networks*, 2015. [DOI](https://doi.org/10.1109/TAMD.2015.2431497) | DE features and deep belief networks investigate band/channel contributions. Supports compact band-feature inputs, not a universal optimal montage. |
| R03 | Zheng et al., *Identifying stable patterns over time for emotion recognition from EEG*. [DOI](https://doi.org/10.1109/TAFFC.2017.2712143) | Compares feature families and temporal stability, including smoothed descriptors. Explains why repeatable features matter for personalization; exact rankings require full-table review. |
| R04 | Jenke et al., *Feature extraction and selection for emotion recognition from EEG*, 2014. [DOI](https://doi.org/10.1109/TAFFC.2014.2339834) | Feature comparison/selection, including time/frequency/complexity measures. Background for Sections 3.1-3.4 rather than our proposed deep architecture. |
| R05 | Shen et al., *EEG-based emotion recognition using 4D convolutional recurrent neural network*, 2020. [DOI](https://doi.org/10.1007/s11571-020-09634-1) | Spatial/spectral/temporal feature organization with convolutional-recurrent learning. See Sections 3.6 and 5. |
| R06 | Hwang et al., recorded as *Learning CNN features from DE features ...*, 2019. [Recorded DOI](https://doi.org/10.1007/s10044-019-00860-w) | DE-map CNN precedent. Exact title/authors and layer details should be rechecked; do not cite the shortened recorded title as authoritative. |
| R07 | Cho and Hwang, *Spatio-temporal representation of an electroencephalogram for emotion recognition using a three-dimensional convolutional neural network*, *Sensors* 20:3491, 2020. [DOI](https://doi.org/10.3390/s20123491) | Interpolated scalp-voltage frames become a video-like volume for C3D/R(2+1)D. Not a DE-map pipeline. Dataset quadrant labels do not match our required emotions. |
| R08 | Li et al., *Emotion recognition from multi-channel EEG data through convolutional recurrent neural network*, BIBM 2016. [DOI](https://doi.org/10.1109/BIBM.2016.7822545) | CNN and recurrence combine spatial and temporal learning. Exact mapping and sequence construction require source confirmation. |
| R09 | Yang et al., *Emotion recognition from multi-channel EEG through parallel convolutional recurrent neural network*, IJCNN 2018. [DOI](https://doi.org/10.1109/IJCNN.2018.8489331) | Parallel branches represent complementary EEG structure before fusion. Do not conflate it with a differently titled continuous-CNN paper. |
| R10 | Lawhern et al., *EEGNet*, 2018. [DOI](https://doi.org/10.1088/1741-2552/aace8c) | Compact temporal/spatial/separable convolutions; baseline for raw EEG. Parameter count depends on configuration. |
| R11 | Schirrmeister et al., *Deep learning with convolutional neural networks for EEG decoding and visualization*, 2017. [DOI](https://doi.org/10.1002/hbm.23730) | Deep and shallow raw-EEG convolutional models, including power-like processing. General EEG evidence, not automatically emotion-specific. |
| R12 | Ding et al., *TSception: Capturing temporal dynamics and spatial asymmetry from EEG for emotion recognition*. [DOI](https://doi.org/10.1109/TAFFC.2022.3169001) | Multi-scale temporal and hemisphere-aware spatial kernels. Useful efficient emotion baseline. |
| R13 | Tao et al., *EEG-based emotion recognition via channel-wise attention and self attention* (ACRNN). [DOI](https://doi.org/10.1109/TAFFC.2020.3025777) | Attention combined with convolutional/recurrent extraction weights useful channels and sequential features. |
| R14 | Song et al., *EEG Conformer*. [DOI](https://doi.org/10.1109/TNSRE.2022.3230250) | Local convolution followed by transformer relationships. Broader EEG-decoding architecture. |
| R15 | Ding et al., *LGGNet: Learning from local-global-graph representations for brain-computer interface*. [DOI](https://doi.org/10.1109/TNNLS.2023.3236635) | Uses local electrode groups and global learned relations. Anatomical priors can reduce unconstrained graph learning. |
| R16 | Song et al., *EEG emotion recognition using dynamical graph convolutional neural networks* (DGCNN). [DOI](https://doi.org/10.1109/TAFFC.2018.2817622) | Learns channel relationships for graph convolution on EEG features. Online/publication years differ in notes; verify final bibliographic form. |
| R17 | Zhong et al., *EEG-based emotion recognition using regularized graph neural networks* (RGNN). [DOI](https://doi.org/10.1109/TAFFC.2020.2994159) | Combines graph learning with robustness-oriented regularization. Exact priors and losses need implementation-level review. |
| R18 | Wang et al., *Phase-locking value based graph convolutional neural networks for emotion recognition*, 2019. [DOI](https://doi.org/10.1109/ACCESS.2019.2927768) | PLV-derived graph relations plus learned classification. See connectivity cautions in Section 3.9. |
| R19 | Li et al., *A novel bi-hemispheric discrepancy model for EEG emotion recognition* (BiHDM). [DOI](https://doi.org/10.1109/TCDS.2020.2999337) | Learns hemisphere-specific structure/discrepancies. Motivates asymmetry without making fixed one-emotion/one-hemisphere claims. |
| R20 | Bahari and Janghorbani, recurrence-plot analysis and KNN, 2013. [Recorded DOI](https://doi.org/10.1109/ICBME.2013.6782224) | Repeated dynamical states become descriptors for nearest-neighbor classification. Non-deep precursor, not our proposed final method. |
| R21 | Barachant et al., *Multiclass brain-computer interface classification by Riemannian geometry*. [DOI](https://doi.org/10.1109/TBME.2011.2172210) | Covariance geometry and tangent-space/distance concepts for BCI. Motor-imagery context must not be relabeled as emotion evidence. |
| R22 | Ouyang et al., recorded window-length study. [Recorded DOI](https://doi.org/10.3390/s22134939) | Examines segmentation effects. Exact title, evaluation, and optimal settings require checking; no universal window length is established here. |
| R23 | Zheng et al., *EmotionMeter: A multimodal framework for recognizing human emotions*. [DOI](https://doi.org/10.1109/TCYB.2018.2797176) | EEG and eye-related information are combined. Supports complementary-modality motivation, not an anger-inclusive SEED-IV label claim. |
| R24 | Dura et al., recorded channel-selection study, 2021. [Recorded DOI](https://doi.org/10.1016/j.procs.2021.09.049) | Selects informative electrodes to reduce recording/model requirements. Exact selection procedure was not read. |
| R25 | Ganguly et al., recorded electrode-selection study, 2019. [Recorded DOI](https://doi.org/10.1109/I2CT45611.2019.9033929) | Another lead for comparing channel subsets. Selection must use training/validation, not held-out test performance. |
| P01 | Ju et al., TDMNN, *Cognitive Neurodynamics* 18:405-416; user-provided article `11571_2023_Article_10004.pdf`. | Recorded as map CNN + distribution matching + parallel recurrent branches. DOI/full title were not captured reliably in the reviewed notes; check against the PDF before formal citation. |

### 13.2 Adaptation, meta-learning, and few-shot papers

| ID | Paper / source | Working, purpose, and evidence boundary |
|---|---|---|
| A01 | Liu et al., FACE. [arXiv](https://arxiv.org/abs/2503.18998), [recorded journal DOI](https://doi.org/10.1109/TAFFC.2026.3754079) | Cross-view graph/CNN representations plus meta-learned limited adaptation; see Section 7.6. Verify support-unit and clip independence. |
| A02 | Jin et al., EvoFA. [arXiv](https://arxiv.org/abs/2409.15733) | Few-shot learner with an additional distribution-alignment procedure. Exact target-data access distinguishes it from simple supervised fine-tuning. |
| A03 | DP-STCL, *Beyond Modeling Order ...*. [Recorded arXiv](https://arxiv.org/abs/2610.35540) | Recorded dual-path contrastive pretraining and low-rank few-shot adaptation. Prior agent reports vary in title/authors; primary-source revalidation is required. |
| A04 | Ning et al., MetaEmotionNet. [DOI](https://doi.org/10.1109/TIM.2023.3338676) | Spatial/spectral/temporal attention and meta-learning. Recorded venue is IEEE TIM, not TAFFC; full architecture remains pending. |
| A05 | Chen et al., MS-MDA. [Recorded arXiv](https://arxiv.org/abs/2107.07740) | Multi-source distribution alignment and source-specific learning. Verify the exact citation/version and branch combination. |
| A06 | Li et al., *Adaptive batch normalization for practical domain adaptation*, 2018. [DOI](https://doi.org/10.1016/j.patcog.2018.03.005) | Adapt hidden BN statistics to target distribution without necessarily updating network weights. |
| A07 | Fdez et al., stratified normalization for cross-subject EEG emotion recognition, 2021. [DOI](https://doi.org/10.3389/fnins.2021.626277) | Normalize within subject/session strata to reduce nuisance differences. Exact variants need source confirmation. |
| A08 | Shen et al., CLISA. [DOI](https://doi.org/10.1109/TAFFC.2022.3164516), [arXiv](https://arxiv.org/abs/2109.09559) | Contrastive subject-invariant representation learning with stimulus correspondence. See Section 8.2 for identity-confound risks. |
| A09 | Ning et al., recorded *Cross-subject EEG emotion recognition using domain adaptive few-shot learning networks*, BIBM 2021. [DOI](https://doi.org/10.1109/BIBM52615.2021.9669542) | Combines limited target labels with domain adaptation. Exact architecture, shots, and split unit were not established. |
| A10 | Furukawa et al., recorded few-shot/domain-adaptation emotion paper, GCCE 2021. [DOI](https://doi.org/10.1109/GCCE53005.2021.9621793) | Another calibration/transfer precedent; do not infer which alignment loss or classifier it uses from the title. |
| A11 | DANN, Ganin et al. | General domain-adversarial representation learning; Section 6.2 gives the standard mechanism. Exact primary citation was not captured in existing notes. |
| A12 | Source-free UDA with predictive coding/test-time training. [Recorded arXiv](https://arxiv.org/abs/2606.28202) | Recorded adaptation without source data, using target objectives. It is not automatically supervised few-shot calibration or gradient-free. |
| A13 | Group Resonance Network. [Recorded arXiv](https://arxiv.org/abs/2603.11119) | Recorded learnable group prototypes and leakage-aware reference construction. Distinguish learned source/group prototypes from target class means. Full details pending. |
| A14 | Explainable spatial-temporal-spectral meta-learning. [Recorded DOI](https://doi.org/10.1016/j.eswa.2026.131229) | Title-level lead connecting explanation and meta-learning. No exact mechanism established. |

### 13.3 SPD, manifold, and wavelet papers

| ID | Paper / source | Working, purpose, and evidence boundary |
|---|---|---|
| S01 | Wang et al., *A prototype-based SPD matrix network for domain adaptation EEG emotion recognition*. [DOI](https://doi.org/10.1016/j.patcog.2020.107626) | Neural processing that respects covariance geometry with prototype-based class structure/adaptation. Exact layers/prototype update equations require full text. |
| S02 | Zhang and Etemad, *Spatio-temporal EEG representation learning on Riemannian manifold and Euclidean space*. [DOI](https://doi.org/10.1109/TETCI.2023.3332549), [arXiv](https://arxiv.org/abs/2008.08633) | Recorded combination of geometry-aware covariance and temporal DE learning. Tests complementarity between spaces. |
| S03 | Gao et al., enhanced SPD matrices/manifold dimensionality reduction. [DOI](https://doi.org/10.1016/j.compbiomed.2022.105606) | Builds a geometry-aware lower-dimensional description to reduce redundancy; exact enhancement is pending. |
| S04 | Rodrigues et al., *Riemannian Procrustes analysis: Transfer learning for brain-computer interfaces*. [DOI](https://doi.org/10.1109/TBME.2018.2889705) | Geometry-aware recentering/alignment across domains. Foundational BCI transfer reference, not automatically a deep emotion model. |
| S05 | Shi et al., multi-source manifold metric transfer learning. [DOI](https://doi.org/10.1016/j.compbiomed.2024.108445) | Recorded metric learning to transfer between subjects on a manifold. Exact objective and deep-learning status require checking. |
| S06 | Riemannian graph transformer with geodesic adversarial adaptation. [Recorded DOI](https://doi.org/10.1016/j.aej.2026.03.045) | Title-level combination of geometry, attention, and adversarial alignment; no layer-level explanation verified. |
| S07 | MGMCL: Multi-Granularity Manifold Contrastive Learning with Neural ODEs. [Recorded arXiv](https://arxiv.org/abs/2608.08440) | Recorded manifold representations and contrastive objectives at multiple scales, with continuous-depth modeling. Exact mechanism pending. |
| S08 | Real-time EEG emotion recognition using Riemannian quantification learning. [Recorded DOI](https://doi.org/10.1016/j.bspc.2025.109223) | Potential efficiency comparator; "real-time" in the title does not establish calibration time or CPU hardware. |
| S09 | Almanza-Conejo et al., CWT and CNN emotion recognition. [Recorded DOI](https://doi.org/10.1007/s00521-022-07843-9) | Convert EEG into wavelet time-frequency features/images and learn a CNN classifier. Exact transform/image setup needs full text. |
| S10 | Cheah et al., short-time-span personalized emotion CNN, 2019. [Recorded DOI](https://doi.org/10.1109/ICSIPA45851.2019.8977786) | Short-window personalized CNN lead. STFT use was not verified and must not be asserted. |
| S11 | Soundariya and Thangaraj, multi-scale wavelet/spatiotemporal network. [Recorded DOI](https://doi.org/10.1038/s41598-026-53295-9) | Title-level multi-scale wavelet lead; exact wavelet transform and model are pending. |
| S12 | Guo and Wang, convolution-spike/Haar-wavelet network. [Recorded DOI](https://doi.org/10.1007/s11760-026-05243-3) | Title-level Haar-wavelet and spiking-network lead. A spiking network models event-like neuron activity, but its exact role/efficiency here is unverified. |

### 13.4 Foundation and channel-flexible model papers

| ID | Paper / source | Working, purpose, and evidence boundary |
|---|---|---|
| F01 | Kostas et al., BENDR. [arXiv](https://arxiv.org/abs/2101.12037) | Masked contrastive EEG representation pretraining; Section 8.4. No verified four-emotion calibration result in our notes. |
| F02 | Neuro-GPT. [arXiv](https://arxiv.org/abs/2311.03764) | Generative/predictive EEG pretraining; retained as broad EEG evidence rather than emotion-specific validation. |
| F03 | BIOT. [arXiv](https://arxiv.org/abs/2305.10351) | Shared token-based learning across biosignal datasets/channels. Exact supported differences and emotion results require source review. |
| F04 | LaBraM, ICLR 2024. [arXiv](https://arxiv.org/abs/2405.18765) | Large-scale EEG patch/token pretraining with position information and downstream adaptation. |
| F05 | EEGPT, NeurIPS 2024. [Recorded proceedings DOI](https://doi.org/10.52202/079017-1239) | Predictive/masked spatiotemporal EEG pretraining. Do not infer arbitrary-coordinate transfer solely from electrode embeddings. |
| F06 | CBraMod, ICLR 2025. [arXiv](https://arxiv.org/abs/2412.07236), [code](https://github.com/wjq-learning/CBraMod) | Criss-cross spatial/temporal representation learning. FACED preprocessing code informed the recorded feature layout, but not confirmed emotion-name mapping. |
| F07 | LaBraM at Scale. [Recorded arXiv](https://arxiv.org/abs/2611.03165) | Scaling/pretraining/fine-tuning comparison lead. Exact model sizes and conclusions remain provisional. |
| F08 | EEG-PRIME. [Recorded arXiv](https://arxiv.org/abs/2608.13072) | Prototype-aligned/conditioned EEG learning with zero-shot ambitions. Requires full-source confirmation. |
| F09 | EEG-X. [Recorded arXiv](https://arxiv.org/abs/2511.08861) | Location-aware/device-robust EEG pretraining lead. Relevant to montage flexibility; exact emotion benchmarks pending. |
| F10 | LUNA. [Recorded DOI](https://doi.org/10.52202/085713-2377) | Topology-agnostic foundation-model lead. Exact tokenization/aggregation not established in prior notes. |
| F11 | CortexBridge. [Recorded arXiv](https://arxiv.org/abs/2610.01124) | Cortical/montage alignment lead. Exact projection and downstream evidence pending. |
| F12 | Brant. [Recorded DOI](https://doi.org/10.52202/075280-1144) | Intracranial neural foundation learning; context only for scalp-EEG emotion work. |

### 13.5 Other related methods, efficiency, and cross-dataset papers

| ID | Paper / source | Working, purpose, and evidence boundary |
|---|---|---|
| O01 | GMSS. [Recorded arXiv](https://arxiv.org/abs/2205.01030) | Graph-based multi-task SSL; motivates auxiliary training signals. Exact tasks pending. |
| O02 | Delvigne et al., saliency-based feature fusion. [Recorded arXiv](https://arxiv.org/abs/2201.03891) | Combine feature sources using importance information. Exact saliency/fusion definition pending. |
| O03 | Liu et al., recorded multimodal performance/robustness comparison. [Recorded DOI](https://doi.org/10.1109/TCDS.2021.3071170) | Compares fusion/robustness choices; do not claim a specific channel-dropout improvement without reading results. |
| O04 | GUARD / joint calibration under incomplete EEG-eye modalities. [Recorded arXiv](https://arxiv.org/abs/2609.39413) | Missing-modality and domain-calibration lead; exact modality handling pending. |
| O05 | Lightweight domain-adversarial network with knowledge distillation. [Recorded arXiv](https://arxiv.org/abs/2305.07446) | Student mimics teacher while learning transferable representations. Exact CPU calibration evidence not established. |
| O06 | EEG Emotion Copilot. [Recorded arXiv](https://arxiv.org/abs/2410.00166) | Large-language-model emotion-decoding lead. Exact EEG-to-language interface and training are unreviewed; not a current CPU-first choice. |
| O07 | Han and Weng, cognitive-inspired hierarchical cross-dataset learning. [Recorded DOI](https://doi.org/10.3390/electronics15101971) | Title-level cross-dataset approach; architecture and source/target datasets pending. |
| O08 | Weng and Huang, masked generative-contrastive cross-dataset learning. [Recorded DOI](https://doi.org/10.1016/j.neucom.2026.135030) | Recorded reconstruction plus discrimination/transfer lead. Publication date/version and mechanism require confirmation. |
| O09 | Emmanuel and Valderrama, cross-dataset robustness under wearable channel constraints. [Recorded DOI](https://doi.org/10.1109/CCECE68150.2026.11610468) | Potential overlap with channel-subset evaluation. Exact montages, transfer protocol, and results pending. |

### 13.6 Evaluation audits and reviews

| ID | Paper / source | What it contributes and how to use it |
|---|---|---|
| Q01 | Li et al., *The Perils and Pitfalls of Block Design for EEG Classification Experiments*. [DOI](https://doi.org/10.1109/TPAMI.2020.2973153) | Explains temporal/block confounds in EEG decoding. Motivates correct splitting; not a new emotion classifier. |
| Q02 | Gerster et al., stimulus identity on FACED. [Recorded preprint DOI](https://doi.org/10.64898/2026.06.12.731889) | Recorded audit comparing stimulus labeling/identity and emotion interpretation. Treat preprint status and exact conclusions carefully. |
| Q03 | Xu and Plataniotis, stimulus memorization audit. [Recorded arXiv](https://arxiv.org/abs/2610.28422) | Recorded joint subject/stimulus-holdout investigation. Motivates Protocol B, not blanket invalidation of every prior result. |
| Q04 | Khan et al., review-process failures in DEAP affective estimation. [Recorded arXiv](https://arxiv.org/abs/2508.02417) | Methodological audit lead. Exact prevalence/accuracy-inflation numbers must be checked before quotation. |
| Q05 | Palazzo et al., *Correct block-design experiments mitigate temporal correlation bias ...* | Recorded rebuttal/discussion lead. Bibliographic source unresolved; both sides of methodological disputes should be read. |
| Q06 | *Pretrained, Frozen, Still Leaking ...*. [Recorded arXiv](https://arxiv.org/abs/2606.09189) | Title-level frozen-encoder audit lead. Freezing weights alone does not guarantee independent evaluation; exact audit mechanism pending. |
| Q07 | Hamzah and Abdalla, *EEG-based emotion recognition systems; comprehensive study*, Heliyon e31485, 2024. | User-provided survey; taxonomy and literature-discovery source. Verify individual claims in primary papers. |
| Q08 | Alarcao and Fonseca, *Emotions recognition using EEG signals: A survey*. [DOI](https://doi.org/10.1109/TAFFC.2017.2714671) | Background taxonomy spanning features, learning, and evaluation. Not a head-to-head experiment on our protocol. |
| Q09 | Jafari 2023, *Computers in Biology and Medicine*, deep-learning EEG-emotion review lead. | Exact title/citation unresolved. Retain as a search lead, not a publication-ready reference. |
| Q10 | Wang 2023, *Frontiers in Psychology*, EEG-emotion deep-learning review lead. | Exact title/citation unresolved; no paper-specific methodological claims made here. |

### 13.7 Dataset papers and the methods they support

These papers define measurements, labels, and collection protocols. Their main contribution is data, not necessarily a new deep classifier.

| ID | Dataset / source | Why discussed; current project relevance |
|---|---|---|
| D01 | FACED, Chen et al., *A large finer-grained affective computing EEG dataset*. [DOI](https://doi.org/10.1038/s41597-023-02650-w) | EEG plus ratings; discrete joy/sadness/fear/anger available. Three clips per target emotion constrain target clip-disjoint calibration to one or two clips. |
| D02 | MPED, Song et al., IEEE Access 2019. [DOI](https://doi.org/10.1109/ACCESS.2019.2891579) | Multimodal EEG/peripheral physiology and discrete emotions. Exact file metadata/access still need confirmation. Joy+funny merge is our decision. |
| D03 | THU-EP, Hu et al., *Similar brains blend emotion in similar ways ...*. [DOI](https://doi.org/10.1016/j.neuroimage.2021.118819) | Earlier emotion-profile cohort; relationship/overlap with FACED must be checked before combining subjects. |
| D04 | DEAP, Koelstra et al. [DOI](https://doi.org/10.1109/T-AFFC.2011.15) | Multimodal dimensional-affect benchmark; useful background but quadrants do not satisfy our fear/anger distinction. |
| D05 | EAV, Lee et al. [DOI](https://doi.org/10.1038/s41597-024-03838-4) | Conversational EEG/audio/video; recorded label set lacks fear, so excluded from the main four-class task. |
| D06 | Emognition, Saganowski et al. [DOI](https://doi.org/10.1038/s41597-022-01262-0) | Wearable emotion physiology; happiness/joy is not a named category in the recorded label list. Amusement as happy would require an explicit alternative task. |
| D07 | EmoEEG-MC. [Recorded DOI](https://doi.org/10.1038/s41597-025-05349-2) | Multiple elicitation contexts; recorded label set lacks anger. |
| D08 | MAHNOB-HCI, Soleymani et al. [DOI](https://doi.org/10.1109/T-AFFC.2011.25) | Multimodal annotations; availability/counts of our four labels remain unverified. |
| D09 | K-EmoCon. [DOI](https://doi.org/10.1038/s41597-020-00630-y) | Conversational continuous affect with wearable sensing; requires a different segmentation/label-coverage analysis. |
| D10 | SEED / SEED-IV / SEED-V | Widely used source papers for feature and architecture evidence. Recorded labels do not include all four required classes; SEED-IV is introduced in EmotionMeter [R23]. |
| D11 | DREAMER, AMIGOS, ASCERTAIN, DECAF | Earlier dataset leads; exact annotations need primary checks. They are not confirmed four-discrete-label EEG datasets here; DECAF concerns MEG rather than the intended scalp EEG. |
| D12 | GAMEEMO, TYUT 2.0, WeDea | Earlier leads involving game categories, ERP/speech-related elicitation, or other discrete annotations. Exact label suitability and data availability are unresolved or unsuitable in current notes. ERP means event-related potential, an EEG response time-locked to an event. |
| D13 | DENS, FEEL, visual-art/music dataset | Unreviewed search leads; no label compatibility or method established. Recorded repository lead: [DOI](https://doi.org/10.24310/riuma.47142). |

### 13.8 Named leads not yet sufficiently identified

All names below appeared in research notes or earlier discussion. This register prevents them disappearing from coverage while avoiding invented working details.

| Lead | What can be explained now | What remains to verify |
|---|---|---|
| L01: 4D-aNN, Xiao 2022 | Attention can weight spatial/spectral/temporal feature tensors (Sections 3.6, 4.4). | Exact paper, axes, attention layers, training protocol. |
| L02: SST-EmotionNet, Jia 2020 | Recorded spatial/spectral/temporal-network lead. | Exact branch structure, losses, citation. |
| L03: V-IAG, Song 2023 | Recorded graph-related emotion method. | Full name, graph construction, novelty, citation. Do not infer them from the acronym. |
| L04: ECLGCNN, Yin 2021 | Recorded graph/CNN lead. | Acronym expansion, edge learning, pooling, citation. |
| L05: Bi-CapsNet, Liu 2022 | Capsule principles are explained in Section 4.6. | Meaning of bidirectionality and routing in this specific model. |
| L06: ST-GCLSTM, Feng 2022 | A spatial-temporal graph/LSTM combination would mix graph messages with recurrent memory. | Whether/how the actual paper implements that combination. |
| L07: PR-PL | Recorded adaptation/prototype-related lead. | Full title and mechanism; acronym alone is insufficient. |
| L08: MAML-EEG | MAML learns fast-adapting initializations (Section 7.4). | Exact paper and EEG-specific modifications. |
| L09: FreAML | Earlier FACE-related notes describe a Bayesian/meta-learning lead. Bayesian learning represents parameter uncertainty rather than only point weights. | Exact objective, posterior approximation, and citation. |
| L10: SIML | Earlier meta-learning lead. | Full name, whether/how it models subject invariance, citation. |
| L11: EmoDSN | Earlier Siamese-network lead. A Siamese model uses shared encoders on paired inputs and a similarity/distance objective. | Exact pair construction, loss, and citation. |
| L12: Ning et al., prototypical learning | Class-mean metric learning is explained in Section 7.2. | Exact paper; do not conflate with A04/A09. |
| L13: Xie et al., temporal-asynchronous contrastive alignment | Alignment may need to tolerate different emotional response delays. | Exact alignment operator, loss, and source. |
| L14: Zheng et al., ICME 2014 DBN lead | DE+DBN family explained in Sections 3.2 and 5. | Exact reference and differences from R02. |
| L15: Liu/Sourina real-time subject-dependent lead | Fractal features describe signal roughness (Section 3.4). | Exact model, paper, deep-learning status, and timing protocol. |
| L16: Cimtay 2020 pretrained CNN | Transfer an existing CNN to EEG-derived inputs, then adapt a head or layers (Section 6.1). | Exact architecture, data encoding, and evaluation. |
| L17: Algarni 2022 Bi-LSTM | Bidirectional recurrence uses past and future context within a sequence (Section 4.3). | Exact feature inputs and causal/deployment assumptions. |
| L18: Zhang 2020 variational pathway reasoning | Variational methods optimize an approximate latent distribution; pathway reasoning suggests structured relations. | Exact interpretation cannot be determined from the recorded short name. |
| L19: Cai 2023 PCDG | Domain generalization trains on sources to work on a new domain without target adaptation. | Acronym expansion, objectives, citation, and whether that is the actual paper's setting. |
| L20: Sartipi 2023 ADDA + transformer | ADDA aligns source/target encoders adversarially; a transformer models token relationships (Sections 4.4, 6.2). | Exact paper, combination, labels, and protocol. |
| L21: STFT/scalogram candidates recalled as Li 2016, Hasanzadeh 2021, Alhalaseh 2020 | Transform families explained in Section 3.8. | Exact references and whether each actually uses those transforms. |
| L22: Kilgallen et al., repeated-stimulus confound | Repeated stimuli can make train/test recognition easier without learning emotion (Section 10). | Exact citation and empirical protocol. |
| L23: Brain2Image critique | General block/temporal-confound issue explained through Q01. | Exact intended paper; do not conflate with unrelated image-reconstruction studies. |

## 14. Abbreviation index

| Term | Meaning / where explained |
|---|---|
| AdaBN / BN | Adaptive batch normalization / batch normalization; Section 6.4. |
| ADDA / DANN | Adversarial discriminative domain adaptation / domain-adversarial neural network; Section 6.2. |
| BCI | Brain-computer interface. |
| Bi-LSTM / LSTM / RNN | Bidirectional long short-term memory / long short-term memory / recurrent neural network; Section 4.3. |
| CNN / CRNN / GCN / GNN | Convolutional / convolutional-recurrent / graph-convolutional / graph neural network; Sections 4-5. |
| CPU / GPU | Central / graphics processing unit; hardware affects actual runtime. |
| CWT / STFT | Continuous wavelet / short-time Fourier transform; Section 3.8. |
| DASM / RASM / DCAU | Asymmetry/regional feature families; exact source definitions required; Section 3.3. |
| DBN / RBM | Deep belief network / restricted Boltzmann machine; Section 5. |
| DE / PSD | Differential entropy / power spectral density; Sections 3.1-3.2. |
| ECG / EDA / GSR / RSP / HRV | Cardiac / electrodermal / skin-conductance / respiratory / heart-variability measures; Section 9.1. |
| EEG / EOG / ERP / MEG | Electroencephalography / electrooculography / event-related potential / magnetoencephalography. MEG measures magnetic fields, not scalp voltage. |
| FLOPs / MACs | Floating-point operations / multiply-accumulate operations; conventions differ and must be stated. |
| FSL / SSL / TTA / UDA | Few-shot learning / self-supervised learning / test-time adaptation / unsupervised domain adaptation. |
| ICA / LDS | Independent component analysis / linear dynamical system; Sections 2.3, 3.5. |
| KNN | K-nearest neighbors; classify by nearby labeled examples, not necessarily a neural method. |
| LoRA / MAML | Low-rank adaptation / model-agnostic meta-learning; Sections 7.4-7.5. |
| LOSO | Leave one subject out; Section 10. |
| MLP / MSE | Multilayer perceptron / mean squared error. MLP means a feed-forward stack of learned layers. |
| MMD | Maximum mean discrepancy; Section 6.3. |
| ODE | Ordinary differential equation; Section 4.6. |
| PLI / PLV | Phase-lag index / phase-locking value; Section 3.9. |
| RBF | Radial basis function; Section 3.6. |
| SPD | Symmetric positive definite; Section 3.10. |

### Publication checklist for using this guide

1. Follow source links and obtain the exact version actually used.
2. Replace shortened/provisional references with verified bibliographic records.
3. Inspect methods, supplements, and code before attributing exact architectures or protocols.
4. Label preprints as preprints; distinguish metadata checks from full-text review.
5. Cite the source method for each borrowed component, and identify our modifications separately.
6. State every split boundary, shot unit, target-data access rule, label map, and timing inclusion.
7. Present unverified novelty as a research hypothesis, not a demonstrated first.
8. Treat this document as an explanatory working guide, not a substitute for reading and citing primary papers.
