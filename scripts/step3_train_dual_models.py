import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

OUT_DIR = "data/processed/step3_models"
os.makedirs(OUT_DIR, exist_ok=True)


def clip_z(X):
    return np.clip(X, -5.0, 5.0)


def make_models():
    clipper = FunctionTransformer(clip_z, validate=False)
    return {
        "PCA20+RidgeCV": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), clipper,
            PCA(n_components=20, random_state=42), RidgeCV(alphas=np.logspace(-1, 5, 13))
        ),
        "PCA50+RidgeCV": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), clipper,
            PCA(n_components=50, random_state=42), RidgeCV(alphas=np.logspace(-1, 5, 13))
        ),
        "RidgeCV_389": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), clipper,
            RidgeCV(alphas=np.logspace(0, 6, 13))
        ),
        "ElasticNetCV_389": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), clipper,
            ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=3, max_iter=5000, random_state=42)
        ),
        "RandomForest_389": make_pipeline(
            SimpleImputer(strategy="median"), RobustScaler(), clipper,
            RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5, n_jobs=-1, random_state=42)
        ),
    }


def eval_metrics(y_true, y_pred):
    r, p = pearsonr(y_true, y_pred)
    rho, sp_p = spearmanr(y_true, y_pred)
    auc_med = roc_auc_score((y_true > np.median(y_true)).astype(int), y_pred)
    q25, q75 = np.percentile(y_true, [25, 75])
    qm = (y_true <= q25) | (y_true >= q75)
    auc_q = roc_auc_score((y_true[qm] >= q75).astype(int), y_pred[qm])
    return {
        "r": float(r),
        "p": float(p),
        "rho": float(rho),
        "med_auc": float(auc_med),
        "q14_auc": float(auc_q),
    }


def main():
    # 1. Load datasets
    feat_cols = json.load(open("data/processed/pmemo_essentia/aligned_feature_columns.json", encoding="utf-8"))
    pm_feat = pd.read_csv("data/processed/pmemo_essentia/pmemo_essentia_features.csv")
    pm_eda = pd.read_csv("data/processed/pmemo_eda/song_eda_clean.csv")
    pm = pm_eda.merge(pm_feat[["musicId"] + feat_cols], on="musicId", how="inner")
    pm = pm[(pm["n_valid_subj"] >= 5) & pm["Arousal(mean)"].notna()].reset_index(drop=True)

    mcud_af = pd.read_excel("data/mcud/Song_Acoustic_Features.xlsx")
    mcud_el = pd.read_excel("data/mcud/Song_Emotional_Labels.xlsx")
    mcud = mcud_af.merge(mcud_el[["Song ID", "Valence", "Arousal", "Mood Tags"]], on="Song ID", how="left")
    mcud["essentia_missing"] = mcud[feat_cols].isna().sum(axis=1) > 0
    print(f"PMEmo valid songs: {len(pm)} | Aligned Essentia features: {len(feat_cols)}")
    print(f"MCUD total songs: {len(mcud)} | Complete Essentia: {(~mcud['essentia_missing']).sum()} | Missing: {mcud['essentia_missing'].sum()}")

    # 2. Artist-grouped 5-fold CV Benchmark
    print("\n" + "=" * 78)
    print("STEP 3.2: ARTIST-GROUPED 5-FOLD CV BENCHMARK ON PMEmo (389 ESSENTIA FEATURES)")
    print("=" * 78)

    targets = ["Arousal(mean)", "Valence(mean)", "z_fix17_scl_delta_mean", "z_scl_rel_change_per_s_mean"]
    groups_all = pm["artist"].fillna("UNKNOWN").astype(str).values
    gkf = GroupKFold(n_splits=5)

    oof_df = pm[["musicId", "title", "artist", "duration", "Arousal(mean)", "Valence(mean)", "z_fix17_scl_delta_mean", "z_scl_rel_change_per_s_mean"]].copy()
    best_model_names = {}

    for tgt in targets:
        mask = pm[tgt].notna().values
        X = pm.loc[mask, feat_cols].values.astype(np.float64)
        y = pm.loc[mask, tgt].values.astype(np.float64)
        g = groups_all[mask]

        print(f"\n--- Target: {tgt} (N={len(y)}) ---")
        best_r = -9.0
        best_name = None
        best_pred = None
        for mname, pipe in make_models().items():
            pred = cross_val_predict(pipe, X, y, cv=gkf, groups=g)
            met = eval_metrics(y, pred)
            print(f"  {mname:18s} | r={met['r']:+.3f} (p={met['p']:.2e}) | rho={met['rho']:+.3f} | MedAUC={met['med_auc']:.3f} | Q1vsQ4={met['q14_auc']:.3f}")
            if met["r"] > best_r:
                best_r = met["r"]
                best_name = mname
                best_pred = pred
        best_model_names[tgt] = best_name
        oof_col = f"oof_{tgt}"
        oof_df[oof_col] = np.nan
        oof_df.loc[mask, oof_col] = best_pred

    oof_df.to_csv(os.path.join(OUT_DIR, "pmemo_oof_predictions.csv"), index=False)

    # Mediation check: OOF predicted Arousal vs actual EDA
    sub_med = oof_df[["oof_Arousal(mean)", "z_fix17_scl_delta_mean", "oof_z_fix17_scl_delta_mean"]].dropna()
    r_aro_eda, p_aro_eda = pearsonr(sub_med["oof_Arousal(mean)"], sub_med["z_fix17_scl_delta_mean"])
    r_dir_eda, p_dir_eda = pearsonr(sub_med["oof_z_fix17_scl_delta_mean"], sub_med["z_fix17_scl_delta_mean"])
    print(f"\n[Mediation Check on N={len(sub_med)}]")
    print(f"  OOF Pred Arousal -> Actual EDA (fix17): r={r_aro_eda:+.3f} (p={p_aro_eda:.2e})")
    print(f"  Direct Audio     -> Actual EDA (fix17): r={r_dir_eda:+.3f} (p={p_dir_eda:.2e}) using {best_model_names['z_fix17_scl_delta_mean']}")

    # 3. Acoustic Driver Interpretability Analysis
    print("\n" + "=" * 78)
    print("STEP 3.3: TOP ACOUSTIC DRIVERS (SUBJECTIVE AROUSAL vs OBJECTIVE EDA)")
    print("=" * 78)
    mask_eda = pm["z_fix17_scl_delta_mean"].notna().values
    X_eda = pm.loc[mask_eda, feat_cols].values.astype(np.float64)
    y_aro = pm.loc[mask_eda, "Arousal(mean)"].values.astype(np.float64)
    y_eda = pm.loc[mask_eda, "z_fix17_scl_delta_mean"].values.astype(np.float64)

    scaler = StandardScaler()
    X_sc = clip_z(scaler.fit_transform(X_eda))
    ridge_aro = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(X_sc, (y_aro - y_aro.mean()) / y_aro.std())
    ridge_eda = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(X_sc, (y_eda - y_eda.mean()) / y_eda.std())

    drv_rows = []
    for idx, c in enumerate(feat_cols):
        rho_a, p_a = spearmanr(X_eda[:, idx], y_aro)
        rho_e, p_e = spearmanr(X_eda[:, idx], y_eda)
        drv_rows.append({
            "feature": c,
            "rho_arousal": float(rho_a),
            "p_arousal": float(p_a),
            "ridge_w_arousal": float(ridge_aro.coef_[idx]),
            "rho_eda_fix17": float(rho_e),
            "p_eda_fix17": float(p_e),
            "ridge_w_eda_fix17": float(ridge_eda.coef_[idx]),
        })
    drv_df = pd.DataFrame(drv_rows)
    drv_df.to_csv(os.path.join(OUT_DIR, "top_acoustic_drivers.csv"), index=False)

    print("\nTop 10 features correlated with Subjective Arousal:")
    top_a = drv_df.reindex(drv_df["rho_arousal"].abs().sort_values(ascending=False).index).head(10)
    for _, r in top_a.iterrows():
        print(f"  {r['feature']:48s} | rho_aro={r['rho_arousal']:+.3f} | rho_eda={r['rho_eda_fix17']:+.3f}")

    print("\nTop 10 features correlated with Objective EDA (z_fix17_scl_delta):")
    top_e = drv_df.reindex(drv_df["rho_eda_fix17"].abs().sort_values(ascending=False).index).head(10)
    for _, r in top_e.iterrows():
        print(f"  {r['feature']:48s} | rho_eda={r['rho_eda_fix17']:+.3f} (p={r['p_eda_fix17']:.2e}) | rho_aro={r['rho_arousal']:+.3f}")

    # 4. Zero-Shot Cross-Domain Validation on MCUD 1.0
    print("\n" + "=" * 78)
    print("STEP 3.4: ZERO-SHOT CROSS-DOMAIN TRANSFER (PMEmo -> MCUD 1.0)")
    print("=" * 78)
    valid_mcud = mcud[~mcud["essentia_missing"]].copy().reset_index(drop=True)
    X_mcud = valid_mcud[feat_cols].values.astype(np.float64)

    models_full = make_models()
    for tgt, pred_col in [
        ("Arousal(mean)", "pred_arousal"),
        ("Valence(mean)", "pred_valence"),
        ("z_fix17_scl_delta_mean", "pred_eda_fix17"),
        ("z_scl_rel_change_per_s_mean", "pred_eda_slope"),
    ]:
        bname = best_model_names[tgt]
        pipe = make_models()[bname]
        mask = pm[tgt].notna().values
        pipe.fit(pm.loc[mask, feat_cols].values.astype(np.float64), pm.loc[mask, tgt].values.astype(np.float64))
        valid_mcud[pred_col] = pipe.predict(X_mcud)
        print(f"  Fitted {bname:18s} on PMEmo {tgt:28s} -> MCUD range=[{valid_mcud[pred_col].min():.3f}, {valid_mcud[pred_col].max():.3f}]")

    # Evaluate against MCUD's own ground-truth Arousal & Valence labels
    mc_eval = valid_mcud[valid_mcud["Arousal"].notna() & valid_mcud["Valence"].notna()].copy()
    print(f"\nZero-Shot Alignment vs MCUD 1.0 Ground-Truth Labels (N={len(mc_eval)} complete songs):")
    for pred_c, gt_c in [
        ("pred_arousal", "Arousal"),
        ("pred_valence", "Valence"),
        ("pred_eda_fix17", "Arousal"),
        ("pred_eda_slope", "Arousal"),
    ]:
        met = eval_metrics(mc_eval[gt_c].values, mc_eval[pred_c].values)
        print(f"  {pred_c:16s} vs MCUD {gt_c:8s} | r={met['r']:+.3f} (p={met['p']:.2e}) | rho={met['rho']:+.3f} | MedAUC={met['med_auc']:.3f} | Q1vsQ4={met['q14_auc']:.3f}")

    keep_cols = [
        "Song ID", "Song Title", "Artist", "Album", "Lyrics", "Genre",
        "Treatment Goal", "Disease Information", "Medical Action", "Intervention Implementation",
        "Arousal", "Valence", "Mood Tags",
        "pred_arousal", "pred_valence", "pred_eda_fix17", "pred_eda_slope",
    ]
    valid_mcud[keep_cols].to_csv(os.path.join(OUT_DIR, "mcud_predictions.csv"), index=False)
    print(f"\nSaved {OUT_DIR}/mcud_predictions.csv ({len(valid_mcud)} rows).")


if __name__ == "__main__":
    main()
