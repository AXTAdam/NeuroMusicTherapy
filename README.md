<h1 align="center">Zero-Shot Acoustic-to-Electrodermal Transfer From Popular Music to Digital Music Therapy: Cross-Domain Validation Study</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2f855a.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Source-PMEmo2019-1769aa.svg" alt="PMEmo2019">
  <img src="https://img.shields.io/badge/Target-MCUD%201.0-0f766e.svg" alt="MCUD 1.0">
  <img src="https://img.shields.io/badge/Descriptors-389%20Essentia-4f46e5.svg" alt="389 Essentia descriptors">
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#key-results">Key Results</a> &nbsp;&middot;&nbsp;
  <a href="#repository-structure">Repository Structure</a> &nbsp;&middot;&nbsp;
  <a href="#data-and-tool-setup">Data &amp; Tools</a> &nbsp;&middot;&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

---

## Overview

Evidence-based music therapy reduces anxiety, pain, and physiological stress across clinical settings, yet curated clinical music repositories such as the **Music Clinical Usage Dataset (MCUD 1.0)** lack listener physiological recordings—limiting objective autonomic validation and algorithmic playlist engineering.

This repository provides the official preprocessing scripts, 389-descriptor feature alignment list, dual-pathway modeling pipelines, evaluation outputs, and publication tables.

<div align="center">
  <img src="./figures/Figure_1.png" alt="Acoustic2EDA-MusicTherapy Study Framework" width="100%">
  <br>
  <sub><strong>Figure 1. End-to-end three-stage cross-domain validation framework.</strong> Stage 1 screens 50 Hz peripheral electrodermal activity (EDA) signals and aligns 389 identical Essentia acoustic descriptors. Stage 2 trains regularized linear dual-pathway models under artist-grouped 5-fold cross-validation. Stage 3 transfers frozen weights zero-shot to MCUD 1.0 for indication profiling, leave-one-playlist-out (LOPO) retrieval, and iso-principle sequencing.</sub>
</div>

<br>

| **Stage 1: Signal QC & Alignment** | **Stage 2: Dual-Pathway Modeling** | **Stage 3: Clinical Transfer & Engine** |
| :---: | :---: | :---: |
| PMEmo2019 (794 clips, 401 listeners) | Artist-Grouped 5-Fold CV | MCUD 1.0 (362 tracks, 42 RCT playlists) |
| Applies 6-rule EDA quality control (retaining 7,530/7,960 traces), defines a fixed 0–17 s tonic SCL change target to remove clip-duration confounding, and aligns 389 Essentia v2.1-β2 descriptors. | Trains regularized linear models (`RidgeCV` for subjective affect; `PCA50+RidgeCV` for objective 17 s EDA) with `[-5, 5]` z-clipping, perceptual mediation analysis, and nonlinear controls. | Transfers frozen weights zero-shot to MCUD 1.0 for indication-specific autonomic profiling, LOPO RCT track retrieval (`N = 40` playlists), and iso-principle progressive calming sequencing. |

> **7,530 clean 50 Hz EDA traces** &nbsp;|&nbsp; **389 matched Essentia features** &nbsp;|&nbsp; **Zero-shot clinical transfer (`r = 0.805 / 0.733`)** &nbsp;|&nbsp; **40-playlist LOPO &amp; iso-principle benchmarks**

---

## Key Results

### 1. Source Modeling (`PMEmo2019`) and Zero-Shot Cross-Domain Transfer (`MCUD 1.0`)

| Stage | Target | Model | N | Pearson *r* | *P* value | Median AUC | Q1 vs Q4 AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| PMEmo 5-Fold GroupKFold | Subjective Arousal | `RidgeCV_389` | 767 | +0.836 | < .001 | 0.925 | 0.991 |
| PMEmo 5-Fold GroupKFold | Subjective Valence | `RidgeCV_389` | 767 | +0.713 | < .001 | 0.852 | 0.962 |
| PMEmo 5-Fold GroupKFold | Objective EDA (`z_fix17`) | `PCA50+RidgeCV` | 761 | +0.149 | < .001 | 0.559 | 0.608 |
| PMEmo Mediation Check | Actual EDA (`z_fix17`) | OOF Predicted Arousal | 761 | +0.170 | < .001 | — | — |
| Zero-Shot → MCUD 1.0 | MCUD Arousal | `pred_arousal` (`RidgeCV`) | 361 | +0.805 | < .001 | 0.888 | 0.989 |
| Zero-Shot → MCUD 1.0 | MCUD Arousal | `pred_eda_fix17` (`PCA50+Ridge`) | 361 | +0.733 | < .001 | 0.846 | 0.977 |
| Zero-Shot → MCUD 1.0 | MCUD Valence | `pred_valence` (`RidgeCV`) | 361 | +0.515 | < .001 | 0.749 | 0.851 |
| Zero-Shot → MCUD 1.0 | MCUD Arousal | `RandomForest_389` (control) | 361 | +0.109 | .038 | 0.498 | 0.549 |

### 2. Clinical Profiling, LOPO Retrieval, and Iso-Principle Sequencing (`MCUD 1.0`)

- **Clinical vs Popular Autonomic Profile**: RCT-validated clinical tracks exhibit significantly lower predicted 17 s EDA reactivity than popular music (`-0.0680` vs `0.0000`, Cohen's *d* = `-1.191`, *P* < .001).
- **Indication & Instrumentation Specificity**: Calming goals (Emotional well-being, Physical Health, Motor skills) cluster in the low-EDA relaxation zone, whereas **Cognitive skills** tracks demand higher autonomic engagement (*d* = `+0.973`, *q* < .001). Instrumental tracks show markedly lower predicted EDA than vocal tracks (*d* = `-1.101`, *P* < .001).
- **LOPO RCT Track Retrieval (`N = 40` playlists)**:

| Scenario | Method | AUROC (Mean ± SD) | Recall@20 | NDCG@20 | P@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| S1: Clinical vs General Pool (`PMEmo`, `N = 761`) | `Acoustic_Centroid` (389-dim) | 0.723 ± 0.177 | 0.259 | 0.248 | 0.200 |
| S1: Clinical vs General Pool (`PMEmo`, `N = 761`) | `Physio_3dim_Only` | 0.788 ± 0.135 | 0.212 | 0.153 | 0.138 |
| S1: Clinical vs General Pool (`PMEmo`, `N = 761`) | **`Physio_Acoustic_Hybrid`** | **0.982 ± 0.047** | **0.871** | **0.796** | **0.660** |
| S2: Clinical vs Other Clinical Indications | `Acoustic_Centroid` (389-dim) | 0.536 ± 0.111 | 0.183 | 0.151 | 0.105 |
| S2: Clinical vs Other Clinical Indications | `Physio_3dim_Only` | 0.566 ± 0.136 | 0.205 | 0.155 | 0.128 |
| S2: Clinical vs Other Clinical Indications | **`Physio_Acoustic_Hybrid`** | **0.741 ± 0.153** | **0.409** | **0.317** | **0.250** |

- **Iso-Principle Sequencing (`N = 40` playlists)**:

| Sequencing Strategy | Mean Step `\|ΔEDA\|` | Kendall's *τ* | Tail Relaxation Rate | Adjacent Diversity |
| --- | ---: | ---: | ---: | ---: |
| `MCUD_Default` (alphabetical) | 0.0548 | -0.131 | 56.3% | 0.893 |
| `Random_Order` (20 seeds) | 0.0565 | 0.000 | 65.4% | 0.928 |
| **`Iso_Physio_Order`** | **0.0190 (-65.3%)** | **+0.999** | **99.4%** | 0.782 |
| **`Iso_Diverse_Greedy`** | **0.0194 (-64.6%)** | **+0.973** | **98.5%** | **0.795** |

---

## Repository Structure

<details open>
<summary><strong>Click to expand/collapse repository layout</strong></summary>

```text
Acoustic2EDA-MusicTherapy/
├── README.md                                          # Project documentation
├── LICENSE                                            # MIT License
├── requirements.txt                                   # Python dependencies
├── .gitignore                                         # Excludes raw external datasets and binaries
├── figures/
│   ├── Figure_1.png                                   # End-to-end cross-domain validation framework
│   ├── Figure_2.png                                   # PMEmo EDA QC, CV benchmark & acoustic drivers
│   ├── Figure_3.png                                   # Zero-shot transfer validation on MCUD 1.0
│   ├── Figure_4.png                                   # Clinical autonomic profiling across indications
│   ├── Figure_5.png                                   # LOPO clinical retrieval benchmark
│   └── Figure_6.png                                   # Iso-principle playlist sequencing evaluation
├── scripts/
│   ├── step1_clean_pmemo_eda.py                       # 6-rule 50 Hz EDA QC & fixed 17 s SCL target
│   ├── step2_extract_pmemo_essentia.py                # Essentia v2.1-beta2 extraction & 389-dim alignment
│   ├── step3_train_dual_models.py                     # Artist-grouped 5-fold CV & zero-shot MCUD transfer
│   ├── step4_mcud_clinical_analysis.py                # Clinical group stats, playlist audit & classification
│   ├── step5_playlist_retrieval_and_iso_eval.py       # LOPO retrieval & iso-principle sequencing evaluation
│   └── generate_paper_figures_and_tables.py           # Reproduces all manuscript figures and summary tables
├── tables/
│   ├── paper_tables.md                                # Formatted summary of Tables 1-3
│   ├── table1_datasets.csv                            # Cohort scale, QC & feature alignment
│   ├── table2_cv_and_transfer.csv                     # PMEmo CV & MCUD zero-shot metrics
│   └── table3_retrieval_and_sequencing.csv            # Retrieval & iso-principle sequencing metrics
└── data/
    ├── README.md                                      # External dataset & Essentia setup instructions
    ├── mcud/                                          # Place MCUD 1.0 workbooks here (not redistributed)
    ├── pmemo/                                         # Place PMEmo2019 here for Steps 1-2 (not redistributed)
    └── processed/
        ├── pmemo_eda/
        │   ├── song_eda_clean.csv                     # Song-level QC-passed EDA targets (794 songs)
        │   └── trace_qc_and_features.csv              # Trace-level QC flags & EDA features (7,960 traces)
        ├── pmemo_essentia/
        │   ├── aligned_feature_columns.json           # Exact 389 matched Essentia descriptor names
        │   └── pmemo_essentia_features.csv            # Slimmed 794 x 389 aligned acoustic matrix (~4.2 MB)
        ├── step3_models/
        │   ├── pmemo_oof_predictions.csv              # Out-of-fold PMEmo affect & EDA predictions
        │   ├── mcud_predictions.csv                   # Zero-shot transferred scores for 362 MCUD tracks
        │   └── top_acoustic_drivers.csv               # Feature-level correlations with EDA & arousal
        ├── step4_mcud/
        │   ├── clinical_group_stats.csv               # Nonparametric tests, effect sizes & BH-FDR q-values
        │   └── playlist_level_summary.csv             # Autonomic summaries across 42 RCT playlists
        └── step5_eval/
            ├── retrieval_benchmark_results.csv        # Per-playlist LOPO retrieval metrics (N = 40)
            └── iso_sequencing_metrics.csv             # Per-playlist iso-principle sequencing metrics (N = 40)
```

</details>

---

## Data and Tool Setup

Neither raw commercial audio nor third-party source datasets are redistributed in this repository. Both public datasets are available from their original releases:

| Resource | Role | Official Source | Required For |
| --- | --- | --- | --- |
| **MCUD 1.0** | Target clinical music repertoire (378 tracks, 42 RCT playlists) | Du et al., *Scientific Data* (2026), DOI: [`10.1038/s41597-026-07978-7`](https://doi.org/10.1038/s41597-026-07978-7) | Steps 2–6 |
| **PMEmo2019** | Source 50 Hz EDA recordings, affect ratings, and 794 chorus clips | Zhang et al., *ACM ICMR* (2018) / [PMEmo Dataset](https://github.com/HuiZhangDB/PMEmo) | Steps 1–2 only |
| **Essentia v2.1-β2** | Matched acoustic feature extractor (`streaming_extractor_music`) | [Essentia Official Extractors](https://essentia.upf.edu/extractors/) | Step 2 only |

To reproduce **Steps 3–6**, you only need to download the **MCUD 1.0** spreadsheets (`Song_Acoustic_Features.xlsx`, `Song_Emotional_Labels.xlsx`, `Playlist_Features.xlsx`) into `data/mcud/`, because the QC-cleaned PMEmo EDA targets and the slimmed 389-descriptor Essentia feature matrix (`data/processed/pmemo_essentia/pmemo_essentia_features.csv`) are already included.

See [`data/README.md`](data/README.md) for the exact folder layout and file checklist.

---

## Reproduction

### 1. Create the Python environment

```bash
git clone https://github.com/<your-username>/Acoustic2EDA-MusicTherapy.git
cd Acoustic2EDA-MusicTherapy

conda create -n acoustic2eda python=3.10 -y
conda activate acoustic2eda
python -m pip install -r requirements.txt
```

### 2. Run the pipeline

Run all commands from the repository root so relative `data/`, `figures/`, and `tables/` paths resolve correctly.

**Option A — Fast Reproduction (Steps 3–6, requires only `data/mcud/`):**

```bash
python scripts/step3_train_dual_models.py
python scripts/step4_mcud_clinical_analysis.py
python scripts/step5_playlist_retrieval_and_iso_eval.py
python scripts/generate_paper_figures_and_tables.py
```

**Option B — Full End-to-End Reproduction from Raw Audio & 50 Hz EDA (Steps 1–6):**

After placing **PMEmo2019** under `data/pmemo/PMEmo2019/`, **MCUD 1.0** under `data/mcud/`, and **Essentia v2.1-β2** under `tools/essentia/essentia-extractors-v2.1_beta2/`:

```bash
python scripts/step1_clean_pmemo_eda.py
python scripts/step2_extract_pmemo_essentia.py
python scripts/step3_train_dual_models.py
python scripts/step4_mcud_clinical_analysis.py
python scripts/step5_playlist_retrieval_and_iso_eval.py
python scripts/generate_paper_figures_and_tables.py
```

> **Note on `generate_paper_figures_and_tables.py`:** When raw `data/pmemo/PMEmo2019/EDA/1000_EDA.csv` is present, Figure 1 plots the exact recorded 50 Hz trace from Track #1000; if raw PMEmo EDA files are absent locally, the script automatically falls back to an illustrative 50 Hz signal curve for that inset while generating all remaining empirical panels and tables from `data/processed/` and `data/mcud/`.

---

## Clinical Use Notice

This repository is intended for academic research, methodological validation, and algorithmic benchmarking. Transferred autonomic scores reflect population-level psychophysiological tendencies rather than individualized patient monitoring and should not be used as a standalone clinical prescribing system. Clinical deployment should incorporate prospective validation, credentialed music therapist oversight, and patient-specific preferences.

---

## License

This repository is released under the [MIT License](LICENSE). Source datasets (PMEmo2019 and MCUD 1.0) and Essentia remain subject to their respective original licenses.

---

## Citation

The manuscript is currently under review.

If you use the upstream resources integrated in this study, please also cite:

- **MCUD 1.0**: Du J, Song J, Xu Z, Fang Y, Zhang Y, Bi C, et al. MCUD 1.0: A Clinical Music Usage Data Resource for Personalized Music Therapy. *Scientific Data*. 2026;13(1):1612. doi:10.1038/s41597-026-07978-7.
- **PMEmo2019**: Zhang K, Zhang H, Li S, Yang C, Sun L. The PMEmo Dataset for Music Emotion Recognition. *Proceedings of the 2018 ACM on International Conference on Multimedia Retrieval (ICMR)*. 2018:135–142.
- **Essentia**: Bogdanov D, Wack N, Gómez E, Gulati S, Herrera P, Mayor O, et al. Essentia: An Audio Analysis Library for Music Information Retrieval. *ISMIR / Zenodo*. 2013.

---

## Contact

For technical questions, data access inquiries, or collaborations, please open an issue or contact:

- Zhichuan Xu: zhichuanxu2001@wchscu.cn
