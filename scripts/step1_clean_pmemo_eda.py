import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PMEMO_ROOT = "data/pmemo/PMEmo2019"
OUT_DIR = "data/processed/pmemo_eda"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_trace_features(sig_50hz, fs=50.0):
    """Filter 50Hz EDA, decompose tonic/phasic, and compute duration-invariant features."""
    # Mild 0.1s median filter for isolated single-sample spikes
    sig_med = signal.medfilt(sig_50hz, kernel_size=5)
    # 4th-order Butterworth low-pass at 1.5 Hz and downsample 50Hz -> 10Hz
    sos_lp = signal.butter(4, 1.5, btype="lowpass", fs=fs, output="sos")
    sig_filt = signal.sosfiltfilt(sos_lp, sig_med)
    ds = sig_filt[::5]
    fs_ds = fs / 5.0  # 10 Hz
    dur_s = len(ds) / fs_ds

    # Tonic (SCL) via 0.05 Hz low-pass (padlen safe for shorter signals)
    sos_ton = signal.butter(4, 0.05, btype="lowpass", fs=fs_ds, output="sos")
    padlen = min(3 * 9, len(ds) - 1)
    tonic = signal.sosfiltfilt(sos_ton, ds, padlen=padlen)
    phasic = ds - tonic

    # 1. Full-song duration-normalized metrics
    t_ax = np.arange(len(tonic)) / fs_ds
    scl_slope_per_s = float(np.polyfit(t_ax, tonic, 1)[0])
    n_2s = min(int(2.0 * fs_ds), len(ds) // 3)
    base_2s = float(np.mean(ds[:n_2s]))
    end_2s = float(np.mean(ds[-n_2s:]))
    scl_rel_change_per_s = float((end_2s - base_2s) / ((base_2s + 1e-6) * dur_s))

    # SCR peaks on phasic signal (prominence >= 0.02 uS, min distance 1.5s)
    peaks, _ = signal.find_peaks(phasic, prominence=0.02, distance=int(1.5 * fs_ds))
    scr_rate_per_min = float(len(peaks) / (dur_s / 60.0))
    scr_amp_per_s = float(np.mean(np.maximum(phasic, 0.0)))
    tonic_mean = float(np.mean(tonic))

    # 2. Strictly fixed-window [0s..17s] metrics (identical duration across >=95% of songs)
    n_17s = int(17.0 * fs_ds)
    if len(ds) >= n_17s:
        ds17 = ds[:n_17s]
        ph17 = phasic[:n_17s]
        b17 = float(np.mean(ds17[:int(2.0 * fs_ds)]))
        e17 = float(np.mean(ds17[int(15.0 * fs_ds):n_17s]))
        fix17_scl_delta = float((e17 - b17) / (b17 + 1e-6))
        fix17_scr_amp = float(np.mean(np.maximum(ph17, 0.0)))
        pk17, _ = signal.find_peaks(ph17, prominence=0.02, distance=int(1.5 * fs_ds))
        fix17_scr_rate = float(len(pk17) / (17.0 / 60.0))
    else:
        fix17_scl_delta = np.nan
        fix17_scr_amp = np.nan
        fix17_scr_rate = np.nan

    return {
        "tonic_mean": tonic_mean,
        "scl_slope_per_s": scl_slope_per_s,
        "scl_rel_change_per_s": scl_rel_change_per_s,
        "scr_rate_per_min": scr_rate_per_min,
        "scr_amp_per_s": scr_amp_per_s,
        "fix17_scl_delta": fix17_scl_delta,
        "fix17_scr_amp": fix17_scr_amp,
        "fix17_scr_rate": fix17_scr_rate,
    }


def step1_qc_and_extract():
    eda_files = sorted(glob.glob(os.path.join(PMEMO_ROOT, "EDA", "*_EDA.csv")))
    rows = []
    drop_counts = {"nan_gt_5pct": 0, "dur_lt_10s": 0, "min_le_0": 0, "flatline": 0, "max_gt_80": 0, "jump_gt_1pct": 0}

    for fp in eda_files:
        mid = int(os.path.basename(fp).split("_")[0])
        df = pd.read_csv(fp)
        t = df.iloc[:, 0].values.astype(np.float64)
        dur_s = float(t[-1] - t[0])
        for col in df.columns[1:]:
            v = df[col].values.astype(np.float64)
            nan_pct = float(np.isnan(v).mean())
            vmin = float(np.nanmin(v))
            vmax = float(np.nanmax(v))
            vstd = float(np.nanstd(v))
            jump_frac = float((np.abs(np.diff(v)) > 0.5).mean()) if len(v) > 1 else 0.0

            reason = "PASS"
            if nan_pct > 0.05:
                reason = "nan_gt_5pct"
            elif dur_s < 10.0:
                reason = "dur_lt_10s"
            elif vmin <= 0.0:
                reason = "min_le_0"
            elif vstd < 1e-4:
                reason = "flatline"
            elif vmax > 80.0:
                reason = "max_gt_80"
            elif jump_frac > 0.01:
                reason = "jump_gt_1pct"

            rec = {
                "musicId": mid,
                "subjectId": str(col),
                "dur_s": round(dur_s, 2),
                "qc_status": "PASS" if reason == "PASS" else "DROP",
                "qc_reason": reason,
                "raw_min": round(vmin, 4),
                "raw_max": round(vmax, 4),
                "raw_std": round(vstd, 4),
            }
            if reason == "PASS":
                # Interpolate rare NaNs if any (<5%)
                if nan_pct > 0:
                    nans = np.isnan(v)
                    v[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), v[~nans])
                feats = extract_trace_features(v, fs=50.0)
                rec.update(feats)
            else:
                drop_counts[reason] += 1
            rows.append(rec)

    tdf = pd.DataFrame(rows)
    return tdf, drop_counts


def step2_normalize_and_aggregate(tdf):
    feat_cols = [
        "tonic_mean", "scl_slope_per_s", "scl_rel_change_per_s",
        "scr_rate_per_min", "scr_amp_per_s",
        "fix17_scl_delta", "fix17_scr_amp", "fix17_scr_rate",
    ]
    passed = tdf[tdf["qc_status"] == "PASS"].copy()

    # Keep subjects with >= 5 valid songs
    subj_counts = passed["subjectId"].value_counts()
    valid_subjs = subj_counts[subj_counts >= 5].index
    passed = passed[passed["subjectId"].isin(valid_subjs)].copy()

    # Within-subject Z-score normalization, winsorized to [-4, 4]
    z_cols = []
    for c in feat_cols:
        zc = f"z_{c}"
        z_cols.append(zc)
        passed[zc] = passed.groupby("subjectId")[c].transform(
            lambda s: np.clip((s - s.mean()) / (s.std(ddof=0) + 1e-8), -4.0, 4.0)
        )

    # Map z-scores back onto full tdf for saving trace_qc_and_features.csv
    tdf_out = tdf.merge(passed[["musicId", "subjectId"] + z_cols], on=["musicId", "subjectId"], how="left")
    tdf_out.to_csv(os.path.join(OUT_DIR, "trace_qc_and_features.csv"), index=False)

    # Song-level aggregation (mean & median of within-subject Z-scored metrics)
    agg_dict = {"subjectId": "count"}
    for zc in z_cols:
        agg_dict[zc] = ["mean", "median"]
    song_agg = passed.groupby("musicId").agg(agg_dict)
    song_agg.columns = ["n_valid_subj"] + [f"{c}_{st}" for c, st in song_agg.columns[1:]]
    song_agg = song_agg.reset_index()

    meta = pd.read_csv(os.path.join(PMEMO_ROOT, "metadata.csv"))
    sa = pd.read_csv(os.path.join(PMEMO_ROOT, "annotations/static_annotations.csv"))
    sdf = meta.merge(song_agg, on="musicId", how="left").merge(sa, on="musicId", how="left")
    sdf["n_valid_subj"] = sdf["n_valid_subj"].fillna(0).astype(int)
    sdf.to_csv(os.path.join(OUT_DIR, "song_eda_clean.csv"), index=False)
    return passed, sdf, z_cols


def step3_validate(passed, sdf, z_cols):
    print("=" * 75)
    print("STEP 1 VALIDATION: PMEmo2019 EDA CLEANING & QUALITY AUDIT")
    print("=" * 75)
    print(f"Songs with >=5 valid subjects: {(sdf['n_valid_subj'] >= 5).sum()} / {len(sdf)} "
          f"(median n_valid_subj = {sdf['n_valid_subj'].median():.1f}, min = {sdf['n_valid_subj'].min()})")

    # 1. Split-half inter-subject reliability (20 random splits)
    rng = np.random.default_rng(42)
    print("\n1) Inter-Subject Reliability (Split-Half Correlation across ~10 subjects/song, 20 repeats):")
    reliability = {}
    for zc in z_cols:
        rs = []
        for _ in range(20):
            h1, h2 = {}, {}
            for mid, grp in passed.groupby("musicId"):
                vals = grp[zc].dropna().values
                if len(vals) < 6:
                    continue
                idx = rng.permutation(len(vals))
                half = len(vals) // 2
                h1[mid] = np.mean(vals[idx[:half]])
                h2[mid] = np.mean(vals[idx[half:2 * half]])
            s1 = pd.Series(h1)
            s2 = pd.Series(h2)
            r, _ = pearsonr(s1, s2)
            rs.append(r)
        r_half = float(np.mean(rs))
        sb_r = (2 * r_half) / (1 + r_half) if r_half > -0.99 else 0.0
        reliability[zc] = (r_half, sb_r)
        print(f"  {zc:26s}: split_half_r={r_half:+.3f} | Spearman-Brown full={sb_r:+.3f}")

    # 2. Duration confounder check + 3. Construct validity vs Arousal/Valence
    sdf_ok = sdf[(sdf["n_valid_subj"] >= 5) & sdf["Arousal(mean)"].notna()].copy()
    print(f"\n2) Duration Confounder & Construct Validity (N={len(sdf_ok)} songs with >=5 valid subj + VA):")
    for zc in z_cols:
        col = f"{zc}_mean"
        sub = sdf_ok[[col, "duration", "Arousal(mean)", "Valence(mean)"]].dropna()
        rd, pd_ = spearmanr(sub[col], sub["duration"])
        ra, pa = spearmanr(sub[col], sub["Arousal(mean)"])
        rv, pv = spearmanr(sub[col], sub["Valence(mean)"])
        print(f"  {col:31s} | vs dur: rho={rd:+.3f} (p={pd_:.2e}) | vs Arousal: rho={ra:+.3f} (p={pa:.2e}) | vs Valence: rho={rv:+.3f} (p={pv:.2e})")

    # 4. Artist-grouped 5-fold CV predictability using static_features.csv
    sf = pd.read_csv(os.path.join(PMEMO_ROOT, "features/static_features.csv"))
    m = sdf_ok.merge(sf, on="musicId")
    feat_cols = [c for c in sf.columns if c != "musicId"]
    X_all = np.nan_to_num(m[feat_cols].values, nan=0.0, posinf=0.0, neginf=0.0)
    groups = m["artist"].fillna("UNKNOWN").astype(str).values
    gkf = GroupKFold(n_splits=5)
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1e4))

    print(f"\n3) Artist-Grouped 5-Fold CV (Audio static_features -> Cleaned EDA, N={len(m)} songs):")
    for tgt in ["Arousal(mean)"] + [f"{zc}_mean" for zc in z_cols]:
        sub_mask = m[tgt].notna().values
        X = X_all[sub_mask]
        y = m.loc[sub_mask, tgt].values
        g = groups[sub_mask]
        pred = cross_val_predict(pipe, X, y, cv=gkf, groups=g)
        r, p = pearsonr(y, pred)
        auc = roc_auc_score((y > np.median(y)).astype(int), pred)
        print(f"  Audio -> {tgt:31s}: N={len(y):3d} | Pearson r={r:+.3f} (p={p:.2e}) | High/Low AUC={auc:.3f}")


if __name__ == "__main__":
    tdf, drops = step1_qc_and_extract()
    print(f"Total traces processed: {len(tdf)} | PASS: {(tdf['qc_status']=='PASS').sum()} | DROP: {(tdf['qc_status']=='DROP').sum()}")
    print(f"Drop breakdown: {drops}")
    passed, sdf, z_cols = step2_normalize_and_aggregate(tdf)
    step3_validate(passed, sdf, z_cols)
