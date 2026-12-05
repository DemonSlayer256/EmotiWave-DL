# Input Representations for EEG Emotion Recognition — Survey & Decision

> Last updated: 2026-11-30. [V] = metadata verified via Crossref; [U] = unverified (do not cite before checking).
> Numerical results were not verified; comparisons below are qualitative syntheses.

## 1. Categories and Supporting Literature

### 1.1 Hand-crafted band features (DE, PSD, asymmetry, Hjorth, fractal)
- Differential entropy (DE) introduced for emotion: Duan et al. 2013 [1] [V].
- DE + DBN on SEED; beta/gamma most informative; reduced channel sets feasible: Zheng & Lu 2015 [2] [V].
- DE vs PSD vs DASM/RASM/DCAU, LDS smoothing; DE most stable over time: Zheng et al. 2019 [3] [V].
- Multimodal DE + eye movements (SEED-IV): EmotionMeter [4] [V].
- Large feature comparison (Hjorth, fractal, etc.): Jenke et al. 2014 [5] [V]; survey: Alarcão & Fonseca 2019 [6] [V].

### 1.2 2D/3D/4D topographic maps
- 4D-CRNN (DE maps × band × time): Shen et al. 2020 [7] [V].
- CNN on DE maps: Hwang et al. 2019 [8] [V]; Cho & Hwang 2020 3D CNN (Sensors 20(12):3491, provided PDF) [9].
- CRNN on frame maps: Li et al. 2016 [10] [V]; parallel CRNN: Yang et al. 2018 [11] [V]; 4D-aNN (Xiao 2022) [U].

### 1.3 Raw EEG end-to-end
- EEGNet [12] [V]; Deep/ShallowConvNet [13] [V]; TSception (emotion, asymmetric spatial kernels) [14] [V];
  ACRNN [15] [V]; EEG Conformer [16] [V]; LGGNet [17] [V].

### 1.4 Time-frequency / recurrence images
- Recurrence plots: Bahari & Janghorbani 2013 [22] [V].
- STFT/CWT scalogram CNNs: **no verified emotion paper yet** — gap to search.

### 1.5 Graph / connectivity
- DGCNN [18] [V]; RGNN [19] [V]; PLV-based GCN [20] [V]; BiHDM (hemispheric asymmetry) [21] [V].

### 1.6 Riemannian / SPD covariance
- Method reference (motor imagery): Barachant et al. 2012 [23] [V]. **No verified emotion-specific paper yet.**

### 1.7 Tokenized patches / channel-agnostic embeddings (foundation models)
- BIOT [36], LaBraM [34], EEGPT [37], CBraMod [35] — all [U] metadata in this survey (CBraMod/LaBraM arXiv IDs verified in novelty_analysis.md).

### 1.8 Multimodal (EEG + peripheral)
- MPED [25] [V]; FACED [26] [V]; DEAP [27] [V]; multimodal robustness comparison: Liu et al. 2022 [28] [V].

### 1.9 Window length & channel selection
- Window length effect: Ouyang et al. 2022 [24] [V] (optimal value to be read from paper).
- Channel selection: Dura et al. 2021 [29] [V]; Ganguly et al. 2019 [30] [V].

### 1.10 Few-shot EEG emotion (representation context)
- Ning et al. 2021 [31] [V]; Furukawa et al. 2021 [32] [V]; FACE 2026 [33] [V].

## 2. Comparison Under Our Constraints (few-shot calibration, CPU, channel-agnostic)

| Representation | Few-shot / cross-subject | CPU cost | Channel-agnostic | Channel reduction |
|---|---|---|---|---|
| Band DE/PSD vector [1–3] | **Strong** — low-dim, stable across sessions | Very low | Natural if per-channel + pooled | Supported [2, 29] |
| Topographic maps [7–11] | Moderate (more params, fixed grid) | Moderate | **Poor** (montage-tied grid) | Needs interpolation |
| Raw + compact CNN [12–17] | Weaker with few samples | Low–moderate | Spatial layers tied to #channels | Unless per-channel |
| Time–frequency images | Unverified | Higher | Possible via per-channel pooling | Unverified |
| Graph/connectivity [18–21] | Good cross-subject | Moderate (O(C²)) | Partial (position-based graph) | Plausible |
| Riemannian/SPD [23] | Plausible (recentering) | Low (O(C³) eig) | Needs projection | Unverified |
| Foundation tokens [34–37] | Strong in theory | **Heavy** | **Best** | Designed for it |
| Multimodal [25, 28] | Adds information | Low (peripheral) | Peripheral fixed | May compensate EEG loss |

## 3. Ranked Candidate Strategies

1. **Per-channel DE (5 bands, short windows) + electrode-position embeddings + set/attention pooling encoder** — primary. Stable, cheap, channel-agnostic; calibrate only a small head. Evidence: [1–3, 24, 29]; embedding idea from [34–37].
2. **DE + asymmetry (DASM/RASM) + lightweight position-based graph** — secondary. Asymmetry prior [3, 14, 21]; graph [18, 19].
3. **Raw EEG compact CNN (EEGNet/TSception) with per-channel spatial stage** — ablation; freeze temporal filters, calibrate head [12, 14, 31, 33].
4. **Riemannian tangent-space + per-subject recentering** — cheap few-shot baseline [23].
5. **Foundation models (CBraMod/LaBraM)** — teacher for distillation only [34, 35].
- **Multimodal add-on (MPED):** ECG/GSR/RSP feature branch with late fusion [25, 28].

**Decision (provisional):** Strategy 1 as main representation; Strategies 2–4 as ablations; 5 optional if GPU available.
Window length to be fixed after reading [24]; tentative 1–4 s windows.

## 4. Gaps to Close
- **Update 2026-11-30 (verified additions):**
  - Riemannian/SPD for emotion: Wang et al., *Pattern Recognit.* 2021, doi 10.1016/j.patcog.2020.107626 (prototype SPD network); Zhang & Etemad, *IEEE TETCI* 2023, doi 10.1109/TETCI.2023.3332549; Gao et al., *Comput. Biol. Med.* 2022, doi 10.1016/j.compbiomed.2022.105606; Shi et al., *Comput. Biol. Med.* 2024, doi 10.1016/j.compbiomed.2024.108445; Riemannian Procrustes (MI) Rodrigues et al., *IEEE TBME* 2019, doi 10.1109/TBME.2018.2889705.
  - CWT scalogram CNN for emotion: Almanza-Conejo et al., *Neural Comput. Appl.* 2022, doi 10.1007/s00521-022-07843-9. No verified STFT-spectrogram emotion CNN yet.
  - Channel-agnostic: EEG-X (arXiv 2511.08861), LUNA (NeurIPS 2025, doi 10.52202/085713-2377), EEGPT (NeurIPS 2024, doi 10.52202/079017-1239).
  - FACED DE layout verified from paper: 28 clips × 32 electrodes × 30 s × 5 bands (1 s windows, last 30 s of each clip, 250 Hz preprocessed).
- Find verified STFT/CWT emotion CNN and Riemannian emotion papers (IEEE Xplore/Scholar).
- Verify channel-agnostic position-embedding emotion models.
- Read [24] (window length), [29], [2] (channel reduction) for numbers.

## References (IEEE)
[1] Y.-L. Duan, J.-Y. Zhu, and B.-L. Lu, "Differential entropy feature for EEG-based emotion classification," in *Proc. 6th IEEE/EMBS NER*, 2013, doi: 10.1109/NER.2013.6695876.
[2] W.-L. Zheng and B.-L. Lu, "Investigating critical frequency bands and channels for EEG-based emotion recognition with deep neural networks," *IEEE Trans. Auton. Ment. Dev.*, 2015, doi: 10.1109/TAMD.2015.2431497.
[3] W.-L. Zheng, J.-Y. Zhu, and B.-L. Lu, "Identifying stable patterns over time for emotion recognition from EEG," *IEEE Trans. Affect. Comput.*, 2019, doi: 10.1109/TAFFC.2017.2712143.
[4] W.-L. Zheng *et al.*, "EmotionMeter: A multimodal framework for recognizing human emotions," *IEEE Trans. Cybern.*, 2019, doi: 10.1109/TCYB.2018.2797176.
[5] R. Jenke, A. Peer, and M. Buss, "Feature extraction and selection for emotion recognition from EEG," *IEEE Trans. Affect. Comput.*, 2014, doi: 10.1109/TAFFC.2014.2339834.
[6] S. M. Alarcão and M. J. Fonseca, "Emotions recognition using EEG signals: A survey," *IEEE Trans. Affect. Comput.*, 2019, doi: 10.1109/TAFFC.2017.2714671.
[7] F. Shen *et al.*, "EEG-based emotion recognition using 4D convolutional recurrent neural network," *Cogn. Neurodyn.*, 2020, doi: 10.1007/s11571-020-09634-1.
[8] S. Hwang *et al.*, "Learning CNN features from DE features for EEG-based emotion recognition," *Pattern Anal. Appl.*, 2019, doi: 10.1007/s10044-019-00860-w.
[9] J. Cho and H. Hwang, "Spatio-temporal representation of an electroencephalogram for emotion recognition using a three-dimensional convolutional neural network," *Sensors*, vol. 20, no. 12, p. 3491, 2020.
[10] X. Li *et al.*, "Emotion recognition from multi-channel EEG data through convolutional recurrent neural network," in *Proc. IEEE BIBM*, 2016, doi: 10.1109/BIBM.2016.7822545.
[11] Y. Yang *et al.*, "Emotion recognition from multi-channel EEG through parallel convolutional recurrent neural network," in *Proc. IJCNN*, 2018, doi: 10.1109/IJCNN.2018.8489331.
[12] V. J. Lawhern *et al.*, "EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces," *J. Neural Eng.*, 2018, doi: 10.1088/1741-2552/aace8c.
[13] R. T. Schirrmeister *et al.*, "Deep learning with convolutional neural networks for EEG decoding and visualization," *Hum. Brain Mapp.*, 2017, doi: 10.1002/hbm.23730.
[14] Y. Ding *et al.*, "TSception: Capturing temporal dynamics and spatial asymmetry from EEG for emotion recognition," *IEEE Trans. Affect. Comput.*, 2023, doi: 10.1109/TAFFC.2022.3169001.
[15] W. Tao *et al.*, "EEG-based emotion recognition via channel-wise attention and self attention," *IEEE Trans. Affect. Comput.*, 2023, doi: 10.1109/TAFFC.2020.3025777.
[16] Y. Song *et al.*, "EEG Conformer: Convolutional transformer for EEG decoding and visualization," *IEEE Trans. Neural Syst. Rehabil. Eng.*, 2023, doi: 10.1109/TNSRE.2022.3230250.
[17] Y. Ding *et al.*, "LGGNet: Learning from local-global-graph representations for brain–computer interface," *IEEE Trans. Neural Netw. Learn. Syst.*, 2024, doi: 10.1109/TNNLS.2023.3236635.
[18] T. Song *et al.*, "EEG emotion recognition using dynamical graph convolutional neural networks," *IEEE Trans. Affect. Comput.*, 2020, doi: 10.1109/TAFFC.2018.2817622.
[19] P. Zhong, D. Wang, and C. Miao, "EEG-based emotion recognition using regularized graph neural networks," *IEEE Trans. Affect. Comput.*, 2022, doi: 10.1109/TAFFC.2020.2994159.
[20] Z. Wang, Y. Tong, and X. Heng, "Phase-locking value based graph convolutional neural networks for emotion recognition," *IEEE Access*, 2019, doi: 10.1109/ACCESS.2019.2927768.
[21] Y. Li *et al.*, "A novel bi-hemispheric discrepancy model for EEG emotion recognition," *IEEE Trans. Cogn. Dev. Syst.*, 2021, doi: 10.1109/TCDS.2020.2999337.
[22] A. Bahari and A. Janghorbani, "EEG-based emotion recognition using recurrence plot analysis and K nearest neighbor classifier," in *Proc. ICBME*, 2013, doi: 10.1109/ICBME.2013.6782224.
[23] A. Barachant *et al.*, "Multiclass brain–computer interface classification by Riemannian geometry," *IEEE Trans. Biomed. Eng.*, 2012, doi: 10.1109/TBME.2011.2172210.
[24] D. Ouyang *et al.*, "The effect of time window length on EEG-based emotion recognition," *Sensors*, vol. 22, 2022, doi: 10.3390/s22134939.
[25] T. Song *et al.*, "MPED: A multi-modal physiological emotion database for discrete emotion recognition," *IEEE Access*, 2019, doi: 10.1109/ACCESS.2019.2891579.
[26] J. Chen *et al.*, "A large finer-grained affective computing EEG dataset," *Sci. Data*, 2023, doi: 10.1038/s41597-023-02650-w.
[27] S. Koelstra *et al.*, "DEAP: A database for emotion analysis using physiological signals," *IEEE Trans. Affect. Comput.*, 2012, doi: 10.1109/T-AFFC.2011.15.
[28] Liu *et al.*, "Comparing recognition performance and robustness of multimodal deep learning models for multimodal emotion recognition," *IEEE Trans. Cogn. Dev. Syst.*, 2022, doi: 10.1109/TCDS.2021.3071170.
[29] Dura *et al.*, "EEG channel selection strategy for deep learning in emotion recognition," *Procedia Comput. Sci.*, 2021, doi: 10.1016/j.procs.2021.09.049.
[30] Ganguly *et al.*, "Electrode channel selection for emotion recognition based on EEG signal," in *Proc. I2CT*, 2019, doi: 10.1109/I2CT45611.2019.9033929.
[31] Ning *et al.*, "Cross-subject EEG emotion recognition using domain adaptive few-shot learning networks," in *Proc. IEEE BIBM*, 2021, doi: 10.1109/BIBM52615.2021.9669542.
[32] Furukawa *et al.*, "Emotion recognition with domain adaptation based on few-shot EEG learning," in *Proc. IEEE GCCE*, 2021, doi: 10.1109/GCCE53005.2021.9621793.
[33] H. Liu, C. L. P. Chen, and T. Zhang, "FACE: Few-shot adapter with cross-view fusion for cross-subject EEG emotion recognition," *IEEE Trans. Affect. Comput.*, 2026, doi: 10.1109/TAFFC.2026.3754079.
[34] [U] W.-B. Jiang, L.-M. Zhao, and B.-L. Lu, "Large brain model for learning generic representations with tremendous EEG data in BCI," in *Proc. ICLR*, 2024, arXiv:2405.18765.
[35] [U] J. Wang *et al.*, "CBraMod: A criss-cross brain foundation model for EEG decoding," in *Proc. ICLR*, 2025, arXiv:2412.07236.
[36] [U] C. Yang, M. B. Westover, and J. Sun, "BIOT: Biosignal transformer for cross-data learning in the wild," in *Proc. NeurIPS*, 2023, arXiv:2305.10351.
[37] [U] G. Wang *et al.*, "EEGPT: Pretrained transformer for universal and reliable EEG representation," in *Proc. NeurIPS*, 2024.
