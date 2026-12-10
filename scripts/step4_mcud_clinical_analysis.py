import ast
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

OUT_DIR = "data/processed/step4_mcud"
FIG_DIR = "docs/figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

GOALS = [
    "Emotional well-being",
    "Cognitive skills",
    "Physical Health",
    "Motor skills",
    "Psychological/Behavioral",
]


def norm_text(s):
    if pd.isna(s):
        return ""
    return str(s).replace("\xa0", " ").strip()


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-12))


def bh_fdr(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n)
    out[order] = adj
    return out


def parse_song_goals(val):
    txt = norm_text(val)
    if not txt:
        return set()
    try:
        items = ast.literal_eval(txt)
        joined = ";".join(norm_text(x) for x in items)
    except Exception:
        joined = txt
    found = set()
    for g in GOALS:
        if g in joined:
            found.add(g)
    return found


def parse_song_list(val):
    if pd.isna(val):
        return []
    try:
        arr = ast.literal_eval(str(val))
        return [int(round(float(x))) for x in arr if pd.notna(x)]
    except Exception:
        return []


def run_step4():
    # Load data
    mcud_pred = pd.read_csv("data/processed/step3_models/mcud_predictions.csv")
    pmemo_oof = pd.read_csv("data/processed/step3_models/pmemo_oof_predictions.csv")
    pf = pd.read_excel("data/mcud/Playlist_Features.xlsx")
    mcud_af = pd.read_excel("data/mcud/Song_Acoustic_Features.xlsx")
    feat_cols = json.load(open("data/processed/pmemo_essentia/aligned_feature_columns.json", encoding="utf-8"))

    # Merge exact 389 Essentia features onto mcud_pred
    mcud = mcud_pred.merge(mcud_af[["Song ID"] + feat_cols], on="Song ID", how="left")

    # Normalize goal & intervention labels
    for g in GOALS:
        mcud[f"goal_{g}"] = mcud["Treatment Goal"].apply(lambda x: int(g in parse_song_goals(x)))
    mcud["primary_goal"] = mcud["Treatment Goal"].apply(
        lambda x: sorted(parse_song_goals(x))[0] if len(parse_song_goals(x)) > 0 else "Other"
    )

    pf["Treatment Goal Clean"] = pf["Treatment Goal"].apply(norm_text).str.strip(";")
    pf["Intervention Clean"] = pf["Intervention Implementation"].apply(norm_text).str.strip(";")

    # =========================================================================
    # 4.1 Physiological Profiles: Pop vs Clinical, Goals, Modality, Lyrics
    # =========================================================================
    print("=" * 78)
    print("STEP 4.1: CLINICAL PHYSIOLOGICAL PROFILE COMPARISONS (N=362 MCUD vs N=767 PMEmo)")
    print("=" * 78)

    stats_rows = []

    # 1) Pop (PMEmo OOF) vs Clinical (MCUD)
    for pm_c, mc_c, label in [
        ("oof_z_fix17_scl_delta_mean", "pred_eda_fix17", "Predicted EDA Change (fix17)"),
        ("oof_Arousal(mean)", "pred_arousal", "Predicted Arousal"),
        ("oof_Valence(mean)", "pred_valence", "Predicted Valence"),
    ]:
        a = pmemo_oof[pm_c].dropna().values
        b = mcud[mc_c].dropna().values
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(b, a)  # clinical minus pop
        print(f"  Pop (N={len(a)}) vs Clinical (N={len(b)}) [{label}]: "
              f"Pop={a.mean():.4f}±{a.std():.4f} | Clin={b.mean():.4f}±{b.std():.4f} | d={d:+.3f}, p={p:.2e}")
        stats_rows.append({
            "comparison": "Pop_vs_Clinical", "group_a": "PMEmo_Pop", "group_b": "MCUD_Clinical",
            "metric": mc_c, "mean_a": a.mean(), "mean_b": b.mean(), "cohens_d": d, "p_value": p,
        })

    # 2) Song-level across 5 Treatment Goals (each goal vs rest + overall KW)
    print("\n  Song-level Treatment Goal Profiles (pred_eda_fix17 & pred_arousal):")
    goal_groups_eda = []
    goal_labels_kw = []
    pvals_goal = []
    temp_rows = []
    for g in GOALS:
        m = mcud[f"goal_{g}"].values == 1
        sub_in = mcud.loc[m]
        sub_out = mcud.loc[~m]
        u_e, p_e = mannwhitneyu(sub_in["pred_eda_fix17"], sub_out["pred_eda_fix17"])
        u_a, p_a = mannwhitneyu(sub_in["pred_arousal"], sub_out["pred_arousal"])
        d_e = cohens_d(sub_in["pred_eda_fix17"], sub_out["pred_eda_fix17"])
        d_a = cohens_d(sub_in["pred_arousal"], sub_out["pred_arousal"])
        pvals_goal.append(p_e)
        temp_rows.append((g, m.sum(), sub_in["pred_eda_fix17"].mean(), sub_in["pred_eda_fix17"].std(),
                          sub_in["pred_arousal"].mean(), d_e, p_e, d_a, p_a))
        stats_rows.append({
            "comparison": "Goal_vs_Rest", "group_a": g, "group_b": "Rest_of_MCUD",
            "metric": "pred_eda_fix17", "mean_a": sub_in["pred_eda_fix17"].mean(),
            "mean_b": sub_out["pred_eda_fix17"].mean(), "cohens_d": d_e, "p_value": p_e,
        })
    fdr_goal = bh_fdr(pvals_goal)
    for (g, n_g, me, se, ma, de, pe, da, pa), q in zip(temp_rows, fdr_goal):
        print(f"    {g:26s} (N={n_g:3d}): pred_eda={me:+.4f}±{se:.4f} (d={de:+.3f}, p={pe:.2e}, q={q:.2e}) | pred_aro={ma:.3f} (d={da:+.3f}, p={pa:.2e})")

    # 3) Lyrics (Instrumental vs Vocal)
    m_inst = mcud["Lyrics"] == "NO"
    a_i, b_v = mcud.loc[m_inst, "pred_eda_fix17"], mcud.loc[~m_inst, "pred_eda_fix17"]
    _, p_lv = mannwhitneyu(a_i, b_v)
    d_lv = cohens_d(a_i, b_v)
    print(f"\n  Instrumental (N={m_inst.sum()}) vs Vocal (N={(~m_inst).sum()}) [pred_eda_fix17]: "
          f"Inst={a_i.mean():+.4f} vs Vocal={b_v.mean():+.4f} | d={d_lv:+.3f}, p={p_lv:.2e}")
    stats_rows.append({
        "comparison": "Lyrics", "group_a": "Instrumental", "group_b": "Vocal",
        "metric": "pred_eda_fix17", "mean_a": a_i.mean(), "mean_b": b_v.mean(), "cohens_d": d_lv, "p_value": p_lv,
    })

    # 4) Intervention Modality (Playlist-level & Song-level)
    mcud["is_music_med"] = mcud["Intervention Implementation"].astype(str).str.contains("Music Medicine")
    a_mm = mcud.loc[mcud["is_music_med"], "pred_eda_fix17"]
    b_mt = mcud.loc[~mcud["is_music_med"], "pred_eda_fix17"]
    _, p_int = mannwhitneyu(a_mm, b_mt)
    print(f"  Music Medicine (N={len(a_mm)}) vs Music Therapy Only (N={len(b_mt)}) [pred_eda_fix17]: "
          f"MM={a_mm.mean():+.4f} vs MT={b_mt.mean():+.4f} | d={cohens_d(a_mm, b_mt):+.3f}, p={p_int:.2e}")

    pd.DataFrame(stats_rows).to_csv(os.path.join(OUT_DIR, "clinical_group_stats.csv"), index=False)

    # =========================================================================
    # 4.2 Clinical Playlist Physiological Structure & Iso-Principle Re-Ordering
    # =========================================================================
    print("\n" + "=" * 78)
    print("STEP 4.2: PLAYLIST PHYSIOLOGICAL STRUCTURE & ISO-PRINCIPLE RE-ORDERING")
    print("=" * 78)

    song_map = mcud.set_index("Song ID").to_dict("index")
    pl_rows = []
    n_alpha_sorted = 0

    for _, prow in pf.iterrows():
        sids = parse_song_list(prow["Song List"])
        if sids == sorted(sids):
            n_alpha_sorted += 1
        matched = [song_map[sid] for sid in sids if sid in song_map]
        n_total = len(sids)
        n_match = len(matched)
        pl_goal = norm_text(prow["Treatment Goal Clean"])
        edas = [m["pred_eda_fix17"] for m in matched]
        aros = [m["pred_arousal"] for m in matched]
        row_info = {
            "Playlist ID": prow["Playlist ID"],
            "Treatment Goal": pl_goal,
            "Intervention": prow["Intervention Clean"],
            "Disease": norm_text(prow["Disease information"]),
            "n_songs_total": n_total,
            "n_songs_matched": n_match,
            "mean_pred_eda": float(np.mean(edas)) if n_match > 0 else np.nan,
            "std_pred_eda": float(np.std(edas, ddof=1)) if n_match > 1 else np.nan,
            "range_pred_eda": float(np.max(edas) - np.min(edas)) if n_match > 1 else np.nan,
            "mean_pred_arousal": float(np.mean(aros)) if n_match > 0 else np.nan,
            "std_pred_arousal": float(np.std(aros, ddof=1)) if n_match > 1 else np.nan,
            "mean_mcud_arousal": float(np.nanmean([m["Arousal"] for m in matched])) if n_match > 0 else np.nan,
        }
        pl_rows.append(row_info)

    pl_df = pd.DataFrame(pl_rows)
    pl_df.to_csv(os.path.join(OUT_DIR, "playlist_level_summary.csv"), index=False)

    print(f"  CRITICAL AUDIT: {n_alpha_sorted}/{len(pl_df)} playlists store Song List strictly sorted by ascending Song ID (alphabetical order, NOT playback order).")
    multi_pl = pl_df[pl_df["n_songs_matched"] >= 4].copy()
    print(f"  Multi-song playlists (>=4 matched): {len(multi_pl)}/{len(pl_df)}")
    print(f"  Within-playlist EDA spread (std): median={multi_pl['std_pred_eda'].median():.4f}, range median={multi_pl['range_pred_eda'].median():.4f}")

    # Playlist-level goal comparison (Emotional vs Cognitive)
    pl_emo = pl_df[pl_df["Treatment Goal"].str.contains("Emotional", na=False)]
    pl_cog = pl_df[pl_df["Treatment Goal"].str.contains("Cognitive", na=False)]
    _, p_pl_ec_eda = mannwhitneyu(pl_emo["mean_pred_eda"].dropna(), pl_cog["mean_pred_eda"].dropna())
    _, p_pl_ec_aro = mannwhitneyu(pl_emo["mean_pred_arousal"].dropna(), pl_cog["mean_pred_arousal"].dropna())
    print(f"  Playlist-level Emotional (N={len(pl_emo)}) vs Cognitive (N={len(pl_cog)}):")
    print(f"    mean_pred_eda    : {pl_emo['mean_pred_eda'].mean():+.4f} vs {pl_cog['mean_pred_eda'].mean():+.4f} (d={cohens_d(pl_cog['mean_pred_eda'].dropna(), pl_emo['mean_pred_eda'].dropna()):+.3f}, p={p_pl_ec_eda:.3e})")
    print(f"    mean_pred_arousal: {pl_emo['mean_pred_arousal'].mean():.4f} vs {pl_cog['mean_pred_arousal'].mean():.4f} (d={cohens_d(pl_cog['mean_pred_arousal'].dropna(), pl_emo['mean_pred_arousal'].dropna()):+.3f}, p={p_pl_ec_aro:.3e})")

    # Representative playlist Iso-principle re-ordering demo (p1: N=18 ICU mechanical ventilation)
    p1_sids = parse_song_list(pf.loc[pf["Playlist ID"] == "p1", "Song List"].iloc[0])
    p1_tracks = [(sid, song_map[sid]["Song Title"], song_map[sid]["pred_eda_fix17"], song_map[sid]["pred_arousal"])
                 for sid in p1_sids if sid in song_map]
    p1_sorted_iso = sorted(p1_tracks, key=lambda x: x[2], reverse=True)
    print(f"  Iso-Principle Re-Ordering Demo on p1 (N={len(p1_tracks)} tracks, mechanical ventilation):")
    print(f"    Alphabetical order first 3 vs last 3 pred_eda: {[round(x[2],4) for x in p1_tracks[:3]]} -> {[round(x[2],4) for x in p1_tracks[-3:]]}")
    print(f"    Iso-reordered      first 3 vs last 3 pred_eda: {[round(x[2],4) for x in p1_sorted_iso[:3]]} -> {[round(x[2],4) for x in p1_sorted_iso[-3:]]}")

    # =========================================================================
    # 4.3 Downstream Clinical Usage Classification Benchmark
    # =========================================================================
    print("\n" + "=" * 78)
    print("STEP 4.3: DOWNSTREAM MCUD CLINICAL USAGE CLASSIFICATION (5-FOLD CV, N=362)")
    print("=" * 78)

    X_ess = mcud[feat_cols].values.astype(np.float64)
    X_phy = mcud[["pred_eda_fix17", "pred_arousal", "pred_valence"]].values.astype(np.float64)
    X_comb = np.hstack([X_ess, X_phy])

    Y_multi = mcud[[f"goal_{g}" for g in GOALS]].values
    # Exclude extremely rare classes or evaluate all 5 goals? All 5 have >=13 songs!
    print("  Positive counts per goal (out of 362):", {g: int(mcud[f"goal_{g}"].sum()) for g in GOALS})

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    def eval_multilabel(name, X_mat, use_pca=False):
        y_prob = np.zeros_like(Y_multi, dtype=float)
        for tr, te in kf.split(X_mat):
            if use_pca:
                prep = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42))
            else:
                prep = StandardScaler()
            Xtr = prep.fit_transform(X_mat[tr])
            Xte = prep.transform(X_mat[te])
            clf = OneVsRestClassifier(LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42))
            clf.fit(Xtr, Y_multi[tr])
            y_prob[te] = clf.predict_proba(Xte)
        y_pred = (y_prob >= 0.5).astype(int)
        macro_f1 = f1_score(Y_multi, y_pred, average="macro", zero_division=0)
        micro_f1 = f1_score(Y_multi, y_pred, average="micro", zero_division=0)
        per_auc = {}
        for j, g in enumerate(GOALS):
            per_auc[g] = float(roc_auc_score(Y_multi[:, j], y_prob[:, j]))
        macro_auc = float(np.mean(list(per_auc.values())))
        print(f"  {name:34s} | Macro-F1={macro_f1:.4f} | Micro-F1={micro_f1:.4f} | Macro-AUC={macro_auc:.4f}")
        return {"name": name, "macro_f1": macro_f1, "micro_f1": micro_f1, "macro_auc": macro_auc, "per_auc": per_auc}

    bench_res = []
    bench_res.append(eval_multilabel("A1: Essentia-389 (LogReg)", X_ess, use_pca=False))
    bench_res.append(eval_multilabel("A2: Essentia-PCA30 (LogReg)", X_ess, use_pca=True))
    bench_res.append(eval_multilabel("B : Physio-Transfer 3-dim ONLY", X_phy, use_pca=False))

    # C: PCA30(Essentia) + Physio-Transfer 3-dim (fit PCA inside fold only on Essentia cols!)
    y_prob_c = np.zeros_like(Y_multi, dtype=float)
    for tr, te in kf.split(X_ess):
        prep_e = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42))
        prep_p = StandardScaler()
        Xtr = np.hstack([prep_e.fit_transform(X_ess[tr]), prep_p.fit_transform(X_phy[tr])])
        Xte = np.hstack([prep_e.transform(X_ess[te]), prep_p.transform(X_phy[te])])
        clf = OneVsRestClassifier(LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42))
        clf.fit(Xtr, Y_multi[tr])
        y_prob_c[te] = clf.predict_proba(Xte)
    y_pred_c = (y_prob_c >= 0.5).astype(int)
    per_auc_c = {g: float(roc_auc_score(Y_multi[:, j], y_prob_c[:, j])) for j, g in enumerate(GOALS)}
    res_c = {
        "name": "C : PCA30(Essentia) + Physio-3dim",
        "macro_f1": float(f1_score(Y_multi, y_pred_c, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(Y_multi, y_pred_c, average="micro", zero_division=0)),
        "macro_auc": float(np.mean(list(per_auc_c.values()))),
        "per_auc": per_auc_c,
    }
    print(f"  {res_c['name']:34s} | Macro-F1={res_c['macro_f1']:.4f} | Micro-F1={res_c['micro_f1']:.4f} | Macro-AUC={res_c['macro_auc']:.4f}")
    bench_res.append(res_c)

    print("\n  Per-Goal ROC-AUC Breakdown (A2 Essentia-PCA30 vs B Physio-3dim vs C Combined):")
    for g in GOALS:
        print(f"    {g:26s}: A2={bench_res[1]['per_auc'][g]:.3f} | B={bench_res[2]['per_auc'][g]:.3f} | C={bench_res[3]['per_auc'][g]:.3f}")

    # =========================================================================
    # 4.4 Generate 3 High-Resolution Figures (300 DPI)
    # =========================================================================
    # Figure 1: Pop vs Clinical Goals EDA profiles
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    plot_groups = [
        ("Pop Music\n(PMEmo, N=761)", pmemo_oof["oof_z_fix17_scl_delta_mean"].dropna().values),
        ("MCUD All\n(N=362)", mcud["pred_eda_fix17"].values),
        ("Emotional\n(N=253)", mcud.loc[mcud["goal_Emotional well-being"] == 1, "pred_eda_fix17"].values),
        ("Physical\n(N=112)", mcud.loc[mcud["goal_Physical Health"] == 1, "pred_eda_fix17"].values),
        ("Cognitive\n(N=75)", mcud.loc[mcud["goal_Cognitive skills"] == 1, "pred_eda_fix17"].values),
        ("Motor\n(N=25)", mcud.loc[mcud["goal_Motor skills"] == 1, "pred_eda_fix17"].values),
    ]
    df_f1 = pd.DataFrame([(lbl, v) for lbl, arr in plot_groups for v in arr], columns=["Group", "Predicted EDA (z_fix17)"])
    sns.boxplot(data=df_f1, x="Group", y="Predicted EDA (z_fix17)", ax=axes[0], palette="Set2", showfliers=False)
    axes[0].axhline(0, ls="--", color="gray", lw=1)
    axes[0].set_title("A. Predicted EDA Reactivity: Pop vs Clinical Goals", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelsize=8.5)

    # Panel B: Arousal vs EDA scatter colored by Instrumental vs Vocal or Emotional vs Cognitive
    sub_b = mcud[(mcud["goal_Emotional well-being"] == 1) | (mcud["goal_Cognitive skills"] == 1)].copy()
    sub_b["Tag"] = np.where(sub_b["goal_Cognitive skills"] == 1, "Cognitive skills", "Emotional well-being")
    sns.scatterplot(data=sub_b, x="pred_arousal", y="pred_eda_fix17", hue="Tag", alpha=0.68, s=42, ax=axes[1], palette={"Emotional well-being": "#2a9d8f", "Cognitive skills": "#e76f51"})
    axes[1].set_title("B. Clinical Songs in (Pred Arousal, Pred EDA) Space", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Predicted Arousal (PMEmo-trained)")
    axes[1].set_ylabel("Predicted EDA Reactivity (z_fix17)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_clinical_eda_profiles.png"), dpi=300)
    plt.close(fig)

    # Figure 2: Playlist-Level Structure & Iso-Principle Re-Ordering Demo
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    pl_plot = pl_df.copy()
    pl_plot["Goal_Group"] = np.where(
        pl_plot["Treatment Goal"].str.contains("Emotional", na=False), "Emotional\n(N=28)",
        np.where(pl_plot["Treatment Goal"].str.contains("Cognitive", na=False), "Cognitive\n(N=9)", "Other\n(N=5)")
    )
    sns.boxplot(data=pl_plot, x="Goal_Group", y="mean_pred_eda", ax=axes[0], palette="Set2", showfliers=False)
    sns.stripplot(data=pl_plot, x="Goal_Group", y="mean_pred_eda", ax=axes[0], color="black", alpha=0.55, size=5)
    axes[0].axhline(0, ls="--", color="gray", lw=1)
    axes[0].set_title("A. Playlist-Level Mean Predicted EDA (N=42 RCT Playlists)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Playlist Mean Predicted EDA (z_fix17)")

    # Panel B: Iso-Principle Re-Ordering on Representative Playlist p1
    x_pos = np.arange(1, len(p1_tracks) + 1)
    y_alpha = [t[2] for t in p1_tracks]
    y_iso = [t[2] for t in p1_sorted_iso]
    axes[1].plot(x_pos, y_alpha, marker="o", ls="--", color="#999999", label="MCUD 1.0 Alphabetical ID Order")
    axes[1].plot(x_pos, y_iso, marker="s", ls="-", color="#2a9d8f", lw=2.2, label="Physiology-Guided Iso-Principle Order")
    axes[1].axhline(0, ls=":", color="gray", lw=1)
    axes[1].set_title("B. Iso-Principle Re-Ordering Demo (Playlist p1, N=18 ICU)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Track Position in Playlist")
    axes[1].set_ylabel("Predicted EDA Reactivity (z_fix17)")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_playlist_iso_trajectories.png"), dpi=300)
    plt.close(fig)

    # Figure 3: Downstream Clinical Usage Benchmark
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    b_rows = []
    for br in bench_res:
        b_rows.append({"Model": br["name"].split(":")[0].strip(), "Metric": "Macro-F1", "Score": br["macro_f1"]})
        b_rows.append({"Model": br["name"].split(":")[0].strip(), "Metric": "Micro-F1", "Score": br["micro_f1"]})
        b_rows.append({"Model": br["name"].split(":")[0].strip(), "Metric": "Macro-AUC", "Score": br["macro_auc"]})
    sns.barplot(data=pd.DataFrame(b_rows), x="Model", y="Score", hue="Metric", ax=axes[0], palette="viridis")
    axes[0].set_ylim(0, 0.9)
    axes[0].set_title("A. Multi-Label Clinical Goal Classification (5-Fold CV)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Feature Representation (A1/A2=Essentia, B=Physio-3dim, C=Combined)")

    g_rows = []
    for g in GOALS:
        for br in [bench_res[1], bench_res[2], bench_res[3]]:
            g_rows.append({"Goal": g.replace(" well-being", "").replace(" skills", "").replace(" Health", ""),
                           "Model": br["name"].split(":")[0].strip(), "ROC-AUC": br["per_auc"][g]})
    sns.barplot(data=pd.DataFrame(g_rows), x="Goal", y="ROC-AUC", hue="Model", ax=axes[1], palette="Set2")
    axes[1].axhline(0.5, ls="--", color="gray", lw=1)
    axes[1].set_ylim(0.35, 0.9)
    axes[1].set_title("B. Per-Goal ROC-AUC: Essentia vs Physio-3dim vs Combined", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_clinical_usage_benchmark.png"), dpi=300)
    plt.close(fig)
    print("\nSaved 3 publication-quality figures in docs/figures/.")


if __name__ == "__main__":
    run_step4()
