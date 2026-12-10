# Data and External Tool Setup

This repository distributes only derived preprocessing outputs, the 389-descriptor alignment list, slimmed PMEmo acoustic features, and evaluation tables generated in this study. Raw source datasets and third-party binaries are excluded to respect original dataset distribution terms and GitHub size limits.

## 1. MCUD 1.0 (Required for Steps 2–6)

Download the official **Music Clinical Usage Dataset (MCUD 1.0)** from its *Scientific Data* publication:

- Du J, Song J, Xu Z, Fang Y, Zhang Y, Bi C, et al. *MCUD 1.0: A Clinical Music Usage Data Resource for Personalized Music Therapy*. Scientific Data. 2026;13(1):1612. DOI: [10.1038/s41597-026-07978-7](https://doi.org/10.1038/s41597-026-07978-7)

Place the MCUD 1.0 Excel workbooks under `data/mcud/`:

```text
data/mcud/
├── Playlist_Features.xlsx          # Used in Steps 4, 5, and figure generation
├── Song_Acoustic_Features.xlsx     # Used in Steps 2, 3, 4, 5, and figure generation
└── Song_Emotional_Labels.xlsx      # Used in Step 3 zero-shot validation
```

## 2. PMEmo2019 (Required only for Steps 1–2)

If you wish to rerun 50 Hz EDA signal screening (`step1_clean_pmemo_eda.py`) or raw MP3 acoustic feature extraction (`step2_extract_pmemo_essentia.py`), obtain **PMEmo2019** from its official repository:

- [PMEmo Dataset (GitHub)](https://github.com/HuiZhangDB/PMEmo)

Extract it so the directory layout matches:

```text
data/pmemo/PMEmo2019/
├── metadata.csv
├── annotations/
│   └── static_annotations.csv
├── chorus/
│   └── *.mp3                       # 794 chorus clips
└── EDA/
    └── *_EDA.csv                   # 794 50 Hz EDA files
```

## 3. Essentia v2.1-β2 Extractor (Required only for Step 2)

To match the exact acoustic feature pipeline used to construct MCUD 1.0, `step2_extract_pmemo_essentia.py` invokes the official **Essentia v2.1-beta2** `streaming_extractor_music` binary:

- Download from: [https://essentia.upf.edu/extractors/](https://essentia.upf.edu/extractors/)
- Place `streaming_extractor_music.exe` (Windows) or update `ESSENTIA_EXE` in `scripts/step2_extract_pmemo_essentia.py` for Linux/macOS:

```text
tools/essentia/essentia-extractors-v2.1_beta2/streaming_extractor_music.exe
```

## 4. Included Derived Files (`data/processed/`)

The following outputs are already bundled so Steps 3–6 can be reproduced directly once `data/mcud/` is populated:

| Path | Description |
| --- | --- |
| `pmemo_eda/song_eda_clean.csv` | Song-level QC-passed EDA targets (`z_fix17_scl_delta_mean`, etc.) and affect ratings across 794 PMEmo tracks. |
| `pmemo_eda/trace_qc_and_features.csv` | Trace-level QC audit flags and signal metrics across all 7,960 listener traces. |
| `pmemo_essentia/aligned_feature_columns.json` | Exact list of 389 numeric Essentia descriptors shared between PMEmo and MCUD 1.0. |
| `pmemo_essentia/pmemo_essentia_features.csv` | Slimmed matrix containing `musicId` and the 389 aligned numeric Essentia descriptors (`794 × 390`). |
| `step3_models/pmemo_oof_predictions.csv` | Artist-grouped 5-fold out-of-fold predictions on PMEmo. |
| `step3_models/mcud_predictions.csv` | Zero-shot transferred affect and 17 s EDA scores for 362 complete MCUD 1.0 tracks. |
| `step3_models/top_acoustic_drivers.csv` | Acoustic descriptor correlations with 17 s EDA reactivity and subjective arousal. |
| `step4_mcud/clinical_group_stats.csv` | Nonparametric statistical tests, Cohen's *d*, and BH-FDR *q*-values across clinical subgroups. |
| `step4_mcud/playlist_level_summary.csv` | Playlist-level autonomic summaries across 42 RCT playlists. |
| `step5_eval/retrieval_benchmark_results.csv` | Leave-one-playlist-out retrieval metrics across 40 multi-track RCT playlists. |
| `step5_eval/iso_sequencing_metrics.csv` | Iso-principle sequencing metrics across 40 multi-track RCT playlists. |
