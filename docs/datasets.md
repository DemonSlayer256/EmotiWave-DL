# Datasets — Verification, Selection, and Access

> Last updated: 2026-11-30. [UNVERIFIED] items must be confirmed before publication.
> Hard requirement: true discrete labels for **happy/joy, sad, fear, anger**.

## 1. Selected Datasets (ranked)

### 1.1 FACED — Finer-grained Affective Computing EEG Dataset (PRIMARY, verified)
- **Citation:** J. Chen, X. Wang, C. Huang, X. Hu, X. Shen, and D. Zhang, "A large finer-grained affective computing EEG dataset," *Sci. Data*, vol. 10, art. 740, 2023, doi: 10.1038/s41597-023-02650-w.
- **Subjects:** 123 (75 F, age 17–38, native Chinese); ethics THU201906.
- **EEG:** 32 ch (10–20), NeuSen.W32 wireless (Neuracle); **250 or 1000 Hz depending on cohort** (see `Recording_info.csv`); ref CPz, gnd AFz.
- **Modalities:** EEG + self-reports only.
- **Stimuli:** 28 film clips (mean 66 s, 34–129 s); 9 categories: amusement, inspiration, joy, tenderness, anger, disgust, fear, sadness, neutral.
- **Clips per target emotion per subject:** anger 3, fear 3, sadness 3, joy 3 (neutral 4).
- **Format:** raw `.bdf`, ratings `.mat`, preprocessed `.pkl`, DE/PSD features `.pkl`, code.
- **Access:** Synapse project syn50614194 (https://doi.org/10.7303/syn50614194). Free Synapse login; no access requirements returned by API; immediate.
- **Licence:** article CC BY 4.0; dataset "open-access for research purposes" (Synapse licence text [UNVERIFIED]).
- **Caveats:** mixed sampling rates; only 3 clips/emotion → with 3-shot calibration nothing remains for testing (see §4); **Gerster et al. 2026 (bioRxiv, doi 10.64898/2026.06.12.731889) show FACED classification is driven by stimulus identity rather than emotion** — strong motivation for our clip-disjoint protocol.
- **Verified file layout:** `EEG_Features/DE/subXXX.pkl` = 28 clips × 32 electrodes × 30 s × 5 bands; `Processed_Data/subXXX.pkl` = 28 × 32 × 7500 (250 Hz, last 30 s). Check channel count locally (Gerster et al. use 30, excluding mastoids).
- **Clip → emotion (0-indexed, inferred from paper order + CBraMod `preprocessing_faced.py`):** anger 0–2, disgust 3–5, fear 6–8, sadness 9–11, neutral 12–15, amusement 16–18, inspiration 19–21, joy 22–24, tenderness 25–27. Confirm with Supplementary Table S1.

### 1.2 MPED — Multi-modal Physiological Emotion Database (SECONDARY, partly verified)
- **Citation:** T. Song, W. Zheng, C. Lu, Y. Zong, X. Zhang, and Z. Cui, "MPED: A multi-modal physiological emotion database for discrete emotion recognition," *IEEE Access*, vol. 7, pp. 12177–12191, 2019, doi: 10.1109/ACCESS.2019.2891579. (Note: IEEE Access, **not** TAFFC.)
- **Verified:** modalities EEG + GSR + respiration + ECG; 28 clips from >1500 candidates; six discrete emotions + neutral; "made publicly available".
- **[UNVERIFIED]:** ~23 subjects, 62-ch NeuroScan, 1000 Hz, 4 clips/emotion, labels joy/funny/anger/fear/disgust/sadness/neutral, format, licence.
- **Access:** no official URL found; request to corresponding author (Prof. Wenming Zheng, Southeast University) [UNVERIFIED].
- **Caveat:** "joy" and "funny" are separate positive classes — decide mapping for "happy" (default: joy only; ablation: joy+funny).

### 1.3 THU-EP (FACED predecessor — use only if needed)
- **Citation:** X. Hu, F. Wang, and D. Zhang, "Similar brains blend emotion in similar ways: Neural representations of individual difference in emotion profiles," *NeuroImage*, vol. 247, art. 118819, 2022, doi: 10.1016/j.neuroimage.2021.118819.
- Secondary source: 80 students, same 28 clips / 9 categories as FACED, 32 ch, 250 Hz. Possible subject overlap with FACED [UNVERIFIED].
- Access: contact Prof. Dan Zhang lab (Tsinghua) [UNVERIFIED]. Prefer FACED (superset paradigm).

## 2. Rejected / Conditional

| Dataset | Reason |
|---|---|
| EAV (Lee et al., *Sci. Data* 11:1026, 2024, doi: 10.1038/s41597-024-03838-4) | **No fear** (neutral, anger, happiness, sadness, calmness). 42 subj, 30 ch @500 Hz, Zenodo DUA. |
| Emognition (Saganowski et al., *Sci. Data* 9, 2022, doi: 10.1038/s41597-022-01262-0) | **No happiness/joy** (amusement, awe, enthusiasm, liking, surprise, anger, disgust, fear, sadness); Muse 2 (4 ch). Weak fallback if amusement accepted as happy. |
| EmoEEG-MC (*Sci. Data*, 2025, doi: 10.1038/s41597-025-05349-2) | **No anger**. 60 subj, 64 ch, OpenNeuro ds005540. |
| SEED-IV, SEED-V, SEED | No anger |
| DEAP, AMIGOS, ASCERTAIN, DREAMER | Dimensional labels only; DECAF is MEG |
| MAHNOB-HCI (Soleymani et al., *IEEE TAFFC* 3, 2012, doi: 10.1109/T-AFFC.2011.25) | Conditional: per-clip emotion keywords may include all 4 [UNVERIFIED], but only 20 clips/subject; EULA |
| K-EmoCon (*Sci. Data*, 2020, doi: 10.1038/s41597-020-00630-y) | Conversational continuous annotations, not balanced clips |

**To search further:** Zenodo, OpenNeuro, Scientific Data 2024–2026 (DENS, FEEL, visual-art/music dataset doi: 10.24310/riuma.47142 — labels unchecked).

## 3. Harmonized Label Map

| Target | FACED | MPED | THU-EP |
|---|---|---|---|
| happy | joy | joy (ablation: + funny) | joy |
| sad | sadness | sadness | sadness |
| fear | fear | fear | fear |
| anger | anger | anger | anger |
All other categories excluded from the 4-class task (may be used for unlabeled/self-supervised pretraining).

## 4. Protocol Implication (important)
FACED has **3 clips per emotion per subject**; MPED reportedly ~4. Clip-disjoint calibration therefore allows:
- **FACED:** k = 1 or 2 calibration clips/emotion, remaining 2 or 1 for test → rotate over all clip combinations (leave-clips-out CV).
- **MPED:** k = 1–3, remaining for test.
- User's target "~3 trials per emotion" is achievable only as **total calibration time** (e.g., 2 clips × ~66 s ≈ 2+ min/emotion) or on MPED. Report accuracy vs. k and vs. calibration seconds.

## 5. Access-Request Templates

### 5.1 FACED (Synapse — usually no email needed)
> Subject: FACED dataset access request (syn50614194)
>
> Dear FACED team,
> I am [Name], a [position] at [Institution], supervised by [Supervisor]. I request access to FACED (doi:10.7303/syn50614194) for non-commercial academic research on fast subject calibration for EEG emotion recognition. I will use the data only for this purpose, will not redistribute it, will not attempt to re-identify subjects, and will cite Chen et al., Sci. Data 10:740 (2023). My Synapse username is [username].
> Kind regards, [Name], [Institution email], [ORCID]

### 5.2 MPED
> Subject: Request for MPED database access
>
> Dear Prof. Zheng,
> I am [Name], [position] at [Institution], working under [Supervisor]. I would like to request access to the MPED database (Song et al., IEEE Access 7:12177–12191, 2019) for non-commercial academic research on fast subject calibration for EEG emotion recognition. We will use the anger, fear, sadness and joy/funny trials. Please send the licence or data-use agreement and let us know who must sign it on our side. We will use the data solely for this research, will not redistribute it, and will cite the paper in any publication.
> Sincerely, [Name], [Institutional email], [Supervisor and signing authority]

### 5.3 THU-EP
> Subject: Request for THU-EP dataset access
>
> Dear Prof. Zhang,
> I am [Name], [position] at [Institution], supervised by [Supervisor]. I request access to the THU-EP dataset (Hu et al., NeuroImage 247:118819, 2022) for non-commercial academic research on fast subject calibration for EEG emotion recognition. Could you share the download link and any data-use agreement? If the 80 THU-EP subjects overlap with those in FACED, please tell me so I can avoid double-counting. We will not redistribute the data and will cite your papers.
> Kind regards, [Name], [Institution], [Supervisor]
