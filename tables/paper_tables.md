# Publication Tables (Ready for Manuscript)

## Table 1. Cohort Summary, Signal Quality Control, and Feature Alignment

| Dataset            | Role                               | Scale                                   | QC_Alignment                                                                  | Features                        |
|:-------------------|:-----------------------------------|:----------------------------------------|:------------------------------------------------------------------------------|:--------------------------------|
| PMEmo2019 (Source) | Acoustic-to-Physiology Modeling    | 794 MP3 clips (36.2s med); 401 subjects | 7,530/7,960 clean 50Hz EDA traces (430 dropped: min<=0); 767 w/ VA; 761 >=17s | 389 aligned Essentia v2.1_beta2 |
| MCUD 1.0 (Target)  | Zero-Shot Clinical Transfer & Eval | 378 clinical songs; 42 RCT playlists    | 362 complete songs (16 missing Essentia excluded); 40 playlists >=4 tracks    | 389 aligned Essentia v2.1_beta2 |


## Table 2. Artist-Grouped 5-Fold Cross-Validation (`PMEmo`) and Zero-Shot Cross-Domain Transfer (`MCUD 1.0`)

| Stage                   | Target                   | Model                        |   N |   Pearson_r |   p_value | Med_AUC   | Q1vQ4_AUC   |
|:------------------------|:-------------------------|:-----------------------------|----:|------------:|----------:|:----------|:------------|
| PMEmo 5-Fold GroupKFold | Subjective Arousal(mean) | RidgeCV_389                  | 767 |       0.836 | 3.3e-201  | 0.925     | 0.991       |
| PMEmo 5-Fold GroupKFold | Subjective Valence(mean) | RidgeCV_389                  | 767 |       0.713 | 4.92e-120 | 0.852     | 0.962       |
| PMEmo 5-Fold GroupKFold | Objective EDA (z_fix17)  | PCA50+RidgeCV                | 761 |       0.149 | 3.61e-05  | 0.559     | 0.608       |
| PMEmo Mediation Check   | Actual EDA (z_fix17)     | OOF Pred Arousal             | 761 |       0.17  | 2.33e-06  | -         | -           |
| Zero-Shot -> MCUD 1.0   | MCUD Arousal             | pred_arousal (RidgeCV)       | 361 |       0.805 | 2.09e-83  | 0.888     | 0.989       |
| Zero-Shot -> MCUD 1.0   | MCUD Arousal             | pred_eda_fix17 (PCA50+Ridge) | 361 |       0.733 | 4.88e-62  | 0.846     | 0.977       |
| Zero-Shot -> MCUD 1.0   | MCUD Valence             | pred_valence (RidgeCV)       | 361 |       0.515 | 8.12e-26  | 0.749     | 0.851       |
| Zero-Shot -> MCUD 1.0   | MCUD Arousal             | pred_eda_slope (RF_389)      | 361 |       0.109 | 0.0383    | 0.498     | 0.549       |


## Table 3. Leave-One-Playlist-Out RCT Retrieval and Iso-Principle Sequencing Evaluation (`N = 40` Playlists)

| Benchmark             | Method                 | Metric_1          | Metric_2   | Metric_3        | Metric_4   |
|:----------------------|:-----------------------|:------------------|:-----------|:----------------|:-----------|
| S1_General_Pool       | Random                 | AUROC=0.492±0.105 | R@20=0.036 | NDCG@20=0.033   | P@10=0.020 |
| S1_General_Pool       | Acoustic_Centroid      | AUROC=0.723±0.177 | R@20=0.259 | NDCG@20=0.248   | P@10=0.200 |
| S1_General_Pool       | Physio_3dim_Only       | AUROC=0.788±0.135 | R@20=0.212 | NDCG@20=0.153   | P@10=0.138 |
| S1_General_Pool       | Physio_Acoustic_Hybrid | AUROC=0.982±0.047 | R@20=0.871 | NDCG@20=0.796   | P@10=0.660 |
| S2_Hard_Clinical      | Random                 | AUROC=0.518±0.081 | R@20=0.163 | NDCG@20=0.132   | P@10=0.102 |
| S2_Hard_Clinical      | Acoustic_Centroid      | AUROC=0.536±0.111 | R@20=0.183 | NDCG@20=0.151   | P@10=0.105 |
| S2_Hard_Clinical      | Physio_3dim_Only       | AUROC=0.566±0.136 | R@20=0.205 | NDCG@20=0.155   | P@10=0.128 |
| S2_Hard_Clinical      | Physio_Acoustic_Hybrid | AUROC=0.741±0.153 | R@20=0.409 | NDCG@20=0.317   | P@10=0.250 |
| Iso_Sequencing (N=40) | MCUD_Default           | Step|dEDA|=0.0548 | Tau=-0.131 | TailRelax=0.563 | Div=0.893  |
| Iso_Sequencing (N=40) | Random_Order           | Step|dEDA|=0.0565 | Tau=-0.000 | TailRelax=0.654 | Div=0.928  |
| Iso_Sequencing (N=40) | Iso_Physio_Order       | Step|dEDA|=0.0190 | Tau=+0.999 | TailRelax=0.994 | Div=0.782  |
| Iso_Sequencing (N=40) | Iso_Diverse_Greedy     | Step|dEDA|=0.0194 | Tau=+0.973 | TailRelax=0.985 | Div=0.795  |
