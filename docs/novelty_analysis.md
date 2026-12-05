# Novelty Analysis — Fast Subject Calibration for EEG Emotion Recognition

> Last updated: 2026-11-30. Source: literature deep-read (arXiv API, Crossref, partial full-text HTML).
> ✔ = verified in this session; [U] = unverified, do not cite before checking.

## 1. Key Finding

The generic idea **"pretrain on many subjects → adapt to a new subject with a few labeled samples"** is **already published**:

| Prior work | What it already does |
|---|---|
| FACE [1] | MAML (task = subject) + bottleneck adapters, K ∈ {1,3,5,10} shots, SEED/SEED-IV/SEED-V |
| EvoFA [2] | Few-shot learning + MMD-based alignment to target (label-free alignment + few-shot) |
| DP-STCL [3] | CLISA-style same-stimulus contrastive pretraining + LoRA few-shot (3/5/10 shots), incl. FACED 9-class |
| MetaEmotionNet [5] | MAML across subjects (details [U]) |
| CLISA [4] | Subject-invariant contrastive pretraining (zero-shot to unseen subjects/stimuli) |

**Weakness common to all few-shot papers read:** none describes a **clip-disjoint** support/query split.
- FACE: "randomly shuffles the target subject's samples" → K/class support, rest = query (1–4 s DE windows → support & query almost surely share trials).
- EvoFA: support/query from the same session; authors attribute high SEED-V 1-shot accuracy to "high similarity between data within the same trial".
- DP-STCL: FACED 9-class jumps 66.5% (cross-subject) → 80.4% with 3 shots → suspicious of trial overlap; no clip-disjoint statement.
- Xu & Plataniotis [9] show stimulus identity is recoverable from contrastive EEG encoders; holding out subjects **and** stimuli jointly costs 2–44 pts.

## 2. Verified Details of Closest Work

### FACE [1] (Liu, Chen, Zhang; IEEE TAFFC 2026, arXiv 2503.18998)
- GCN branch + CNN branch, cross-view fusion via multi-head attention; residual bottleneck adapter with BN.
- MAML: inner α=0.01, 10 steps; outer β=0.001; only attention/adapter/head adapted.
- Supervised pretraining (50 epochs) + 50 meta episodes, N=2 subjects/episode.
- LOSO; K ∈ {1,3,5,10}; 200 repeats. GPU (AMD MI250); no CPU/wall-clock calibration time.
- Comparison rows in its Table II: FSA-TSP (3-shot) SEED 93.55 / SEED-IV 87.96; MAML-EEG (5-shot) SEED 79.54 / SEED-IV 84.95.
- Code: github.com/cs-jerry/face

### EvoFA [2] (Jin et al., arXiv 2409.15733, 2024)
- Stage 1: base FSL (ProtoNet/RelationNet) on G2G + 2D-CNN; Stage 2: adaptation layer with MMD to source snapshots.
- SEED (3-class), SEED-V (5-class); 3/5-way, 1/5-shot; intra- and inter-subject.
- No compute time reported; code "will be released".

### DP-STCL [3] (Xiao et al., arXiv 2610.35540, Oct 2026)
- Dual encoders (temporal→spatial, spatial→temporal) + same-stimulus cross-subject contrastive loss + MSE cross-path alignment.
- Frozen encoder; LoRA on classifier for few-shot.
- Cross-subject: SEED 90.3, SEED-IV 76.8, SEED-V 79.0, FACED-2 80.5, FACED-9 66.5.
- Few-shot LoRA (3/5/10): SEED-IV 77.2/77.9/83.6; FACED-9 80.4/86.0/91.8; head-only FACED-9 ~36.
- No code found; CPU time not reported.

### Others
- CBraMod [6], LaBraM [7]: foundation models, full fine-tuning, large; channel-flexible.
- EEG-PRIME [8]: zero-shot foundation model incl. emotion, cross-dataset without calibration.
- Source-free UDA + test-time training [10]: label-free cross-dataset (DEAP/SEED/DREAMER).
- GUARD [11]: EEG+eye multimodal unsupervised calibration with missing modality.
- GMSS [12], saliency fusion [13]: evaluated on MPED, no few-shot.
- KD-DANN [14]: lightweight distilled student (DEAP), no few-shot.
- Explainable STS meta-learning [15]: subject-independent meta-learning (metadata only).

## 3. Novelty Matrix

✔ done · ◐ partial · ✗ not found · ? unverified

| Paper | 4-class incl. anger | Clip-disjoint few-shot | CPU <1 min calib | Label-free + few-shot | Cross-dataset calib | Channel-agnostic | Multimodal ablation | Efficiency report |
|---|---|---|---|---|---|---|---|---|
| FACE [1] | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ |
| EvoFA [2] | ✗ | ✗ | ✗ | ✔ (MMD) | ✗ | ✗ | ✗ | ✗ |
| DP-STCL [3] | ◐ (FACED-9) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ |
| MetaEmotionNet [5] | ? | ? | ? | ? | ? | ? | ? | ? |
| CLISA [4] | ✗ | ◐ (zero-shot unseen stimuli) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| CBraMod/LaBraM [6,7] | ? | ✗ | ✗ | ✗ | ◐ | ✔ | ✗ | ✗ |
| EEG-PRIME [8] | ? | ✗ | ✗ | ✗ | ✔ (zero-shot) | ✔ | ✗ | ✗ |
| UDA+TTT [10] | ✗ | ✗ | ✗ | ✔ | ✔ | ✗ | ✗ | ◐ |
| Stimulus audit [9] | – | ✔ (protocol only) | – | – | – | – | – | – |

## 4. Revised Positioning

**Do NOT claim as novel:** subject-as-task meta-learning; adapter/LoRA few-shot on contrastive backbone; few-shot + distribution alignment in general; BN inside adapters.

**Claims that remain open (pending wider search):**
1. **Clip-disjoint, leak-free few-shot calibration protocol** — strongest contribution. Re-run FACE- and DP-STCL-style methods under leaky vs. clip-disjoint splits to quantify inflation.
2. **Measured CPU calibration < 1 min** with a < 1 M-param model (seconds, CPU model, threads, FLOPs).
3. **Gradient-free calibration: AdaBN + prototype head** (vs. EvoFA's gradient-based MMD).
4. **Happy/sad/fear/anger few-shot on MPED** — no few-shot MPED paper found.
5. **Cross-dataset few-shot calibration + channel-subset robustness** for discrete emotions (FACED ↔ MPED).
6. **Multimodal (EEG + ECG/RSP/GSR) ablation in a calibration setting** (MPED).

**Framing:** "A leak-free benchmark and a deployment-grade calibration recipe" rather than "a new adaptation architecture". Avoid headlining "4-class"; the anger-inclusive MPED/FACED setting is the novel part.

## 4b. Wider Sweep Update (2026-11-30)

### Stimulus-identity / leakage evidence (strong motivation for the clip-disjoint protocol)
- **Gerster et al. 2026 (bioRxiv, doi 10.64898/2026.06.12.731889)** � on **FACED**, classification reflects **stimulus identity rather than emotion** (intra- and cross-subject; LinearSVC and CLISA). Accuracy unchanged whether subjects felt the emotion; drops with self-report labels; *rises* when one video per emotion is kept (intra 58.8?71.3%, cross 39.4?44.9%). Causes: few stimuli per category, stimulus-assigned labels, within-video temporal splits.
- **Xu & Plataniotis 2026 (arXiv 2610.28422)** � held-out-stimulus evaluation costs 2�44 pts.
- **Li et al., TPAMI 2020 (doi 10.1109/TPAMI.2020.2973153)** � block-design temporal-correlation confound in EEG classification.
- **Khan et al. 2025 (arXiv 2508.02417)** � 101 DEAP studies, ~87% methodological errors; leakage inflates accuracy up to 46%.

**Implication for our design:** clip-disjoint calibration/test is necessary but still leaves the stimulus confound (each test clip is a *new* stimulus of the same class � this is exactly what we want to measure). Add an analysis: compare accuracy vs. self-report agreement (FACED ratings) and a "stimulus-ID probe" on embeddings, following Gerster et al.

### Gradient-free calibration components (already exist individually)
- AdaBN: Li et al., *Pattern Recognit.* 2018, doi 10.1016/j.patcog.2018.03.005.
- Stratified (per-subject/session) normalization for cross-subject emotion: Fdez et al., *Front. Neurosci.* 2021, doi 10.3389/fnins.2021.626277.
- Prototype-based SPD network for emotion DA: Wang et al., *Pattern Recognit.* 2021, doi 10.1016/j.patcog.2020.107626.
- EEG-PRIME (arXiv 2608.13072): cosine prototypes from text label embeddings; Group Resonance Network (arXiv 2603.11119): learnable group prototypes, "leakage-safe reference construction" (SEED, DEAP).
? Novelty must be the **combination under a clip-disjoint protocol with measured CPU time**, not the components.

### Channel-agnostic models (already exist)
EEG-X (arXiv 2511.08861), LUNA (NeurIPS 2025, doi 10.52202/085713-2377), BIOT, LaBraM, EEGPT (NeurIPS 2024, doi 10.52202/079017-1239), CortexBridge (arXiv 2610.01124). ? Channel-agnostic design is a means, not a headline claim.

### Cross-dataset / channel-constrained (check overlap)
- Emmanuel & Valderrama, IEEE CCECE 2026, doi 10.1109/CCECE68150.2026.11610468 � cross-dataset robustness under wearable channel constraints.
- Han & Weng, *Electronics* 2026, doi 10.3390/electronics15101971; Weng & Huang, *Neurocomputing* 2027, doi 10.1016/j.neucom.2026.135030.

### Updated novelty-risk
| Claim | Risk |
|---|---|
| Clip-disjoint few-shot calibration protocol + benchmark | Low�moderate (audits exist but no calibration method under it) |
| Gradient-free AdaBN/standardization + prototype calibration | Moderate (components known; combination + protocol is new) |
| k-shot calibration on FACED | Moderate�high (FACE/EvoFA � verify their splits) |
| Electrode-embedding set encoder | Moderate (EEG-X, LUNA, LaBraM, BIOT) |
| Measured CPU calibration < 1 min | Low (none found) |
| FACED?MPED cross-dataset | Moderate |

Wording rule: never claim "first"; use "to our knowledge, among the works reviewed".
## 5. Still to Read (primary sources)
MetaEmotionNet, EEGPT, MAML-EEG, FreAML, SIML, EmoDSN, Ning et al. prototypical network, CLISA follow-ups (Xie et al.), FACE result tables, DP-STCL efficiency section, CBraMod/LaBraM emotion tables. Search IEEE Xplore/Scopus/Scholar for wider coverage.

## References (IEEE)
[1] H. Liu, C. L. P. Chen, and T. Zhang, "FACE: Few-shot adapter with cross-view fusion for cross-subject EEG emotion recognition," *IEEE Trans. Affect. Comput.*, 2026, doi: 10.1109/TAFFC.2026.3754079; arXiv:2503.18998. Code: https://github.com/cs-jerry/face
[2] M. Jin, D. Zhang, G. Zhao, C. Du, and J. Li, "EvoFA: Evolvable fast adaptation for EEG emotion recognition," arXiv:2409.15733, 2024.
[3] Z. Xiao *et al.*, "Beyond modeling order: Dual-path spatiotemporal representation learning for cross-subject EEG emotion recognition," arXiv:2610.35540, 2026.
[4] X. Shen, X. Liu, X. Hu, D. Zhang, and S. Song, "Contrastive learning of subject-invariant EEG representations for cross-subject emotion recognition," *IEEE Trans. Affect. Comput.*, 2022, doi: 10.1109/TAFFC.2022.3164516.
[5] X. Ning *et al.*, "MetaEmotionNet: Spatial–spectral–temporal-based attention 3-D dense network with meta-learning for EEG emotion recognition," *IEEE Trans. Instrum. Meas.*, 2024, doi: 10.1109/TIM.2023.3338676.
[6] J. Wang *et al.*, "CBraMod: A criss-cross brain foundation model for EEG decoding," in *Proc. ICLR*, 2025, arXiv:2412.07236.
[7] W.-B. Jiang *et al.*, "Large brain model for learning generic representations with tremendous EEG data in BCI," in *Proc. ICLR*, 2024, arXiv:2405.18765.
[8] S. Zhang *et al.*, "EEG-PRIME: Prototype-aligned representation learning with multi-level conditioning for EEG decoding," arXiv:2608.13072, 2026.
[9] H. Xu and K. N. Plataniotis, "How much of cross-subject EEG emotion recognition is stimulus memorization?," arXiv:2610.28422, 2026.
[10] M. N. Imtiaz and N. Khan, "An enhanced source-free unsupervised domain adaptation framework for cross-dataset EEG emotion recognition via predictive coding and test-time training," arXiv:2606.28202, 2026.
[11] Y. Wu and J. Li, "Aligning the incomplete: Joint distribution calibration for multimodal EEG-eye emotion recognition," arXiv:2609.39413, 2026.
[12] Y. Li *et al.*, "GMSS: Graph-based multi-task self-supervised learning for EEG emotion recognition," arXiv:2205.01030, 2022.
[13] V. Delvigne *et al.*, "A saliency based feature fusion model for EEG emotion estimation," arXiv:2201.03891, 2022.
[14] Z. Wang *et al.*, "A lightweight domain adversarial neural network based on knowledge distillation for EEG-based cross-subject emotion recognition," arXiv:2305.07446, 2023.
[15] Z. Zhang, S. Cai, X. Zhang, and X. Tang, "Explainable spatial-temporal-spectral meta-learning for subject-independent EEG-based emotion recognition," *Expert Syst. Appl.*, 2026, doi: 10.1016/j.eswa.2026.131229.
[16] T. Song *et al.*, "MPED: A multi-modal physiological emotion database for discrete emotion recognition," *IEEE Access*, 2019, doi: 10.1109/ACCESS.2019.2891579.
[17] "EAV: EEG-audio-video dataset for emotion recognition in conversational contexts," *Sci. Data*, 2024, doi: 10.1038/s41597-024-03838-4.
[18] W. Ning *et al.*, "Cross-subject EEG emotion recognition using domain adaptive few-shot learning networks," in *Proc. IEEE BIBM*, 2021, doi: 10.1109/BIBM52615.2021.9669542.
[19] Furukawa *et al.*, "Emotion recognition with domain adaptation based on few-shot EEG learning," in *Proc. IEEE GCCE*, 2021, doi: 10.1109/GCCE53005.2021.9621793.
