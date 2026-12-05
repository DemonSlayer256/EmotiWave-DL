# EEG-Based Emotion Recognition with Fast Subject Calibration — Research Notes

> Living document for project planning, literature tracking, and publication writing.
> Last updated: 2026-11-30

> **UPDATE (literature deep-read, 2026-11-30) — supersedes conflicting statements below:**
> - Detailed companion docs: [novelty_analysis.md](novelty_analysis.md), [input_representations.md](input_representations.md), [datasets.md](datasets.md).
> - **Datasets:** FACED is the verified primary dataset (open on Synapse, 3 clips each of joy/anger/fear/sadness per subject). MPED is secondary (published in *IEEE Access*, not TAFFC; access path unverified). **EAV rejected — no fear label.** THU-EP is the 80-subject predecessor of FACED.
> - **Novelty:** "pretrain + few-shot subject adaptation" is already done (FACE, EvoFA, DP-STCL, MetaEmotionNet). Remaining open claims: clip-disjoint leak-free few-shot protocol; measured CPU < 1 min calibration; gradient-free AdaBN + prototype calibration; MPED anger-inclusive few-shot; cross-dataset + channel-subset robustness; multimodal calibration ablation.
> - **Corrections:** MetaEmotionNet is in *IEEE Trans. Instrum. Meas.* (doi 10.1109/TIM.2023.3338676), not TAFFC. FACE is in *IEEE TAFFC* 2026 (doi 10.1109/TAFFC.2026.3754079).
> - **Input representation (provisional):** per-channel DE (5 bands) + electrode-position embeddings + set/attention pooling; ablations: DE+asymmetry graph, raw compact CNN, Riemannian tangent space.
> - **Framework:** TensorFlow/Keras. **Environment:** Python 3.14 installed without packages; TensorFlow needs Python ≤ 3.12/3.13 → separate environment required.

---

## 1. Problem Statement

- **Task:** EEG-based emotion recognition, 4 discrete classes: **happy, sad, fear, anger** (all four are a hard requirement).
- **Methodology:** Deep learning only.
- **Target setting:** Subject-dependent performance achieved via **fast calibration**. A model is pretrained once on many subjects, then a new user is calibrated with very little labeled data and compute.
- **Calibration budget:** ~3 labeled trials per emotion (~5–10 min of EEG).
- **Calibration compute:** < 1 minute on CPU / edge device.
- **Compute available:** CPU only for now; GPU / Colab possible later (pretraining may move there).
- **Deployment headset:** Unknown (dataset-only study for now) → model should be channel-agnostic and tested on reduced channel subsets.
- **Deliverables:** (1) Publishable paper (journal/conference), (2) Product prototype.

---

## 2. Starting Literature (provided papers)

### 2.1 Hamzah & Abdalla 2024 — "EEG-based emotion recognition systems; comprehensive study", *Heliyon* 10:e31485
- Survey; Table 3 (datasets), Table 5 (2020–2023 DL results), Sec. 4.4.2, Sec. 6–7 (challenges/future work).
- Dataset usage: DEAP 51%, SEED 19%, own data 17%, DREAMER 7%.
- DL usage: LSTM variants ~50%, CNN variants ~36%.
- Topographic-map inputs give best CNN performance but need many channels.
- Typical preprocessing: band-pass 4–45 Hz, ICA / adaptive filtering, 1–2 s windows.
- Open challenges: small datasets, cross-subject variability, interpretability; future: domain adaptation, self-supervised learning, transformers.
- **Caution:** Table 5 contains inconsistent values (e.g., "7.25"); verify against original papers before citing.
- **Evaluation:** Aggregates reported numbers; mostly subject-dependent or leaky protocols.

### 2.2 Ju et al. 2024 — TDMNN, *Cognitive Neurodynamics* 18:405–416
- Pipeline: 4D DE features (9×8 grid × 4 bands × 2T sections, T=3 s) → CNN (4D-CRNN backbone) → random scrambling + MMD loss across 3 branches → 3 parallel LSTMs → voting.
- Results (subject-dependent, 5-fold CV within subject): SEED 97.20%, SEED-IV 89.70 ± 6.61%, DEAP 98.08/98.25%, DREAMER 99.45/99.51%.
- SEED-IV baselines reported: 4D-aNN 86.77, RGNN 79.37, BiHDM 74.35.
- Leave-one-subject-out (LOSO) on SEED: only ~50–70%.
- Code: github.com/jxygithub123/TDMNN (Keras/TF).
- **Evaluation:** Mostly subject-dependent.

### 2.3 Cho & Hwang 2020 — 3D CNN spatio-temporal EEG, *Sensors* 20(12):3491
- Raw EEG → 2D electrode topology frames (9×9, RBF interpolation, resized 64×64) → 3D stream (128×64×64, 1 s) → C3D / R(2+1)D.
- DEAP: 99.11 / 99.74% binary, 99.73% 4-class (HALV=angry, HAHV=delight, LALV=depressed, LAHV=relaxed).
- 33–53 M parameters.
- **Evaluation:** 5-fold random split pooled across all subjects — neither clean subject-dependent nor subject-independent. Windows of the same trial leak into train and test → results likely inflated.

**Conclusion:** The 97–99% figures in these papers do not demonstrate generalization to a new person.

---

## 3. Datasets

### 3.1 Selected (contain true discrete happy/sad/fear/anger)
| Dataset | Subjects | Channels | Modalities | Labels | Role |
|---|---|---|---|---|---|
| **MPED** (Song et al. 2019, IEEE TAFFC) | 23 | 62 | EEG + ECG + RSP + GSR | joy, funny, anger, fear, disgust, sadness, neutral (7) | Primary target; multimodal ablation |
| **FACED** (Chen et al. 2023, *Scientific Data*, doi 10.1038/s41597-023-02650-w) | 123 | 32 | EEG | amusement, inspiration, joy, tenderness, anger, fear, disgust, sadness, neutral (9) | Large pretraining pool + target |
| **EAV** (2024) | TBV | TBV | EEG + audio + video | TBV | Candidate; verify labels & license |

TBV = to be verified.

**Harmonized 4-label map:** joy/amusement → happy; sadness → sad; fear → fear; anger → anger; all other classes dropped.

### 3.2 Excluded (and why)
| Dataset | Reason |
|---|---|
| SEED-IV (15 subj, 62 ch; happy/sad/fear/neutral) | No anger |
| SEED-V (16 subj; happy/sad/fear/disgust/neutral) | No anger |
| DEAP (32 subj, 32 ch), DREAMER (23 subj, 14 ch) | Only valence/arousal; fear and anger collapse into the same LVHA quadrant |
| GAMEEMO | Labels are boring/calm/horror/funny |
| TYUT 2.0 | ERP/speech-stimulus based |
| THU-EP | Labels/relationship to FACED to be verified |

### 3.3 Access
- MPED, SEED family, DEAP, DREAMER: request/application forms.
- FACED: believed to be on Synapse, open-style license (to verify).

---

## 4. Evaluation Protocols — Subject-Dependent vs Subject-Independent

| Protocol | Definition | Notes |
|---|---|---|
| Subject-dependent | Train and test on the same subject | Must split by **trial/clip**, not random windows |
| Subject-independent | LOSO or grouped k-fold by subject | Reflects real use on unseen people |
| Fast calibration (ours) | Pretrain on other subjects; calibrate on k clips/class of target; test on different clips | Bridges both settings |

### 4.1 Known leakage sources (to avoid and to point out in the paper)
1. Windows from the same clip in both train and test.
2. Normalization / BatchNorm statistics fitted on all data including test.
3. Early stopping / hyperparameters selected on test accuracy.
4. Target subject included in pretraining (common in foundation-model papers).
5. Clip identity = label identity → model can memorize clips (calibration and test must use different clips).
6. Fine-tuning cost rarely reported in comparable units.

---

## 5. Related Work (verification status noted)

✔ = confirmed via arXiv abstract in this session; others are known but numbers/venues must be re-checked.

| Paper | Year / Venue | Method | Relevance | Link |
|---|---|---|---|---|
| ✔ FACE: Few-shot Adapter with Cross-view Fusion | 2025, arXiv 2503.18998 | Meta-learned adapters, cross-view fusion; few-shot cross-subject | **Closest prior work** | arxiv.org/abs/2503.18998 |
| ✔ EvoFA: Evolvable Fast Adaptation | 2024, arXiv 2409.15733 | Fast adaptation to new subjects | **Closest prior work** | arxiv.org/abs/2409.15733 |
| ✔ DP-STCL | 2026, arXiv 2610.35540 | Dual-path contrastive + LoRA few-shot; SEED/SEED-IV/SEED-V/FACED | Close prior work | arxiv.org/abs/2610.35540 |
| ✔ CBraMod | ICLR 2025, arXiv 2412.07236 | Criss-cross transformer foundation model; SOTA on FACED/SEED-V; full fine-tuning | Strong baseline / teacher | arxiv.org/abs/2412.07236 |
| ✔ LaBraM at Scale | 2026, arXiv 2611.03165 | 5.8M→1.97B params; full FT > linear probe | Foundation-model context | arxiv.org/abs/2611.03165 |
| MetaEmotionNet | 2024, IEEE TAFFC | Spatial-temporal-spectral attention + MAML | Meta-learning baseline | — |
| LaBraM | ICLR 2024 | Neural tokenizer + masked prediction | Foundation model | arxiv.org/abs/2405.18765 |
| BIOT | NeurIPS 2023 | Channel-flexible tokenization | Channel-agnostic idea | arxiv.org/abs/2305.10351 |
| EEGPT | NeurIPS 2024 | Masked spatio-temporal pretraining | Foundation model | — |
| BENDR | 2021, Front. Hum. Neurosci. | Contrastive pretraining | SSL baseline | arxiv.org/abs/2101.12037 |
| Neuro-GPT | 2024, ISBI | Autoregressive pretraining | SSL baseline | arxiv.org/abs/2311.03764 |
| CLISA | 2022, IEEE TAFFC | Contrastive inter-subject alignment (same clip = positive) | Pretraining objective for our backbone | arxiv.org/abs/2109.09559 |
| MS-MDA | 2021, Front. Neurosci. | Multi-source domain adaptation | Cross-subject baseline | arxiv.org/abs/2107.07740 |
| DANN | Ganin et al. | Domain-adversarial training | Cross-subject baseline | — |
| RGNN | 2020, IEEE TAFFC | Regularized graph NN | Baseline | arxiv.org/abs/1907.07835 |
| DGCNN | Song et al. 2018 | Dynamical graph CNN | Baseline | — |
| EEGNet | 2018, J. Neural Eng. | Compact CNN (~3k params) | Lightweight baseline | arxiv.org/abs/1611.08024 |
| 4D-CRNN (Shen 2020), 4D-aNN (Xiao 2022), ACRNN (Tao 2020), BiHDM (Li 2020), V-IAG (Song 2023), SST-EmotionNet (Jia 2020), ECLGCNN (Yin 2021), Bi-CapsNet (Liu 2022), ST-GCLSTM (Feng 2022), PR-PL, AdaBN (Li 2018) | various | CNN/CRNN/graph/attention/adaptation | Background & baselines | — |
| Reviews: Jafari 2023 (Comput Biol Med), Wang 2023 (Front Psychol) | | DL for EEG emotion reviews | Background | — |

**Typical reported numbers (approximate, to verify):** SEED-IV subject-dependent ~80–90%; SEED-IV cross-subject ~60–75%; MPED original 7-class ≲ 40%; FACED 9-class cross-subject modest.

---

## 6. Identified Research Gaps & Novelty Directions

1. **Leakage-free fast-calibration benchmark:** harmonized 4-class (happy/sad/fear/anger) across MPED + FACED; k = 1/2/3 calibration clips per class; test on different clips; report accuracy vs. calibration time.
2. **Calibration-ready compact backbone (< 1 M params):** CLISA-style cross-subject contrastive pretraining + episodic meta-training (task = subject).
3. **Two-stage CPU calibration (< 1 min):** (a) label-free alignment (per-subject normalization + AdaBN / test-time BN stats), (b) few-shot head (class prototypes and/or tiny LoRA/adapter).
4. **Channel-agnostic design:** electrode-position encoding to pretrain across 62-ch (MPED) and 32-ch (FACED); robustness on 14- and 8-ch subsets.
5. **Multimodal ablation (MPED):** EEG vs. EEG + ECG/GSR/RSP late fusion.
6. **Efficiency-first reporting:** parameters, CPU calibration time, inference latency; optional distillation from CBraMod/LaBraM teacher.

**Differentiation from FACE / EvoFA / DP-STCL:** discrete 4-class with anger, clip-disjoint protocol, explicit CPU time budget, cross-dataset calibration, channel subsets. *Novelty must be confirmed after reading these papers in full.*

---

## 7. Proposed Method

1. **Preprocessing:** band-pass 4–45 Hz, artifact removal (ICA), 1–3 s windows, DE/PSD features in 5 bands, electrode coordinates as positional encoding.
2. **Pretraining (GPU/Colab):** contrastive inter-subject alignment + episodic meta-learning on source subjects (target subject excluded).
3. **Unlabeled alignment:** per-subject normalization + AdaBN on the new user's unlabeled EEG.
4. **Few-shot calibration (CPU):** frozen backbone + prototype classifier and/or tiny adapter/LoRA trained on ~3 trials/emotion.
5. **Optional:** knowledge distillation from a foundation model; multimodal late fusion on MPED.

---

## 8. Evaluation Plan

- Target subject never seen in pretraining (LOSO at pretraining level).
- Calibration and test from **different clips**; normalization from calibration data only; no early stopping on test.
- Cross-dataset: pretrain FACED → calibrate/test MPED, and vice versa.
- Metrics: accuracy, macro-F1, confusion matrix (watch fear↔anger confusion), per-subject variance, accuracy vs. # calibration trials (k=1,2,3), CPU calibration wall-clock, parameter count, inference latency, channel-subset robustness.
- Baselines: per-subject from scratch (EEGNet, DGCNN, 4D-CRNN/TDMNN), full fine-tuning, DANN, MS-MDA, FACE, EvoFA, MetaEmotionNet, CBraMod fine-tuning.

---

## 9. Risks

- **Few clips per emotion** (MPED ~4/emotion/subject): with 3 for calibration only 1 remains for testing → noisy estimates; FACED helps.
- Novelty overlap with FACE / EvoFA / DP-STCL must be checked.
- Dataset access forms may take time.
- Several facts unverified (FACED details, EAV labels, MetaEmotionNet numbers).

---

## 10. Work Plan (Todos)

1. Verify discrete-label datasets (MPED, FACED, EAV; search other multimodal sets with anger).
2. Read closest prior work (FACE, EvoFA, MetaEmotionNet, CLISA, DP-STCL, CBraMod).
3. Build harmonized preprocessing (depends on 1).
4. Train per-subject baselines with clip-disjoint splits (depends on 3).
5. Pretrain calibration-ready backbone (depends on 2, 4).
6. Implement CPU fast calibration (depends on 5).
7. MPED multimodal ablation (depends on 6).
8. Evaluation and reporting (depends on 6).

---

## 11. Open Items to Verify Before Publication
- [ ] FACED dataset details and license
- [ ] EAV labels and license
- [ ] THU-EP labels and relation to FACED
- [ ] MetaEmotionNet venue and numbers
- [ ] Survey Table 5 values against original papers
- [ ] Full read of FACE, EvoFA, DP-STCL to confirm novelty
