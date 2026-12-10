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
from scipy.spatial.distance import cosine
from scipy.stats import kendalltau, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

OUT_DIR = "data/processed/step5_eval"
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


def parse_song_goals(val):
    txt = norm_text(val)
    if not txt:
        return set()
    try:
        items = ast.literal_eval(txt)
        joined = ";".join(norm_text(x) for x in items)
    except Exception:
        joined = txt
    return {g for g in GOALS if g in joined}


def parse_song_list(val):
    if pd.isna(val):
        return []
    try:
        arr = ast.literal_eval(str(val))
        return [int(round(float(x))) for x in arr if pd.notna(x)]
    except Exception:
        return []


def ndcg_at_k(y_true, y_score, k=20):
    order = np.argsort(-y_score)[:k]
    rels = y_true[order]
    dcg = np.sum(rels / np.log2(np.arange(2, len(rels) + 2)))
    ideal_rels = np.sort(y_true)[::-1][:k]
    idcg = np.sum(ideal_rels / np.log2(np.arange(2, len(ideal_rels) + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def retrieval_metrics(y_true, y_score):
    auroc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    order = np.argsort(-y_score)
    top10 = y_true[order[:10]]
    top20 = y_true[order[:20]]
    p10 = float(np.mean(top10))
    r20 = float(np.sum(top20) / np.sum(y_true))
    ndcg20 = ndcg_at_k(y_true, y_score, k=20)
    return {"auroc": auroc, "ap": ap, "p_at_10": p10, "r_at_20": r20, "ndcg_at_20": ndcg20}


def run_retrieval_benchmark(mcud, pmemo, pf, feat_cols):
    print("=" * 78)
    print("STEP 5.1: LEAVE-ONE-PLAYLIST-OUT (LOPO) CLINICAL RETRIEVAL BENCHMARK")
    print("=" * 78)

    X_mc_ess = mcud[feat_cols].values.astype(np.float64)
    X_mc_phy = mcud[["pred_eda_fix17", "pred_arousal", "pred_valence"]].values.astype(np.float64)
    X_pm_ess = pmemo[feat_cols].values.astype(np.float64)
    X_pm_phy = pmemo[["oof_z_fix17_scl_delta_mean", "oof_Arousal(mean)", "oof_Valence(mean)"]].values.astype(np.float64)

    mc_sids = mcud["Song ID"].values
    mc_goals = [parse_song_goals(x) for x in mcud["Treatment Goal"]]
    kf_pm = KFold(n_splits=5, shuffle=True, random_state=42)
    pm_splits = list(kf_pm.split(X_pm_ess))

    rng = np.random.default_rng(42)
    rows = []

    for _, prow in pf.iterrows():
        pid = prow["Playlist ID"]
        sids = parse_song_list(prow["Song List"])
        pl_goals = parse_song_goals(prow["Treatment Goal"])
        if not pl_goals:
            continue
        # Primary goal of playlist (prioritize Cognitive/Motor/Physical if specific, or first sorted)
        primary_goal = sorted(pl_goals)[0]
        test_mask = np.isin(mc_sids, sids)
        n_test = int(test_mask.sum())
        if n_test < 4:
            continue

        # Training positives: MCUD songs NOT in held-out playlist p that share primary_goal
        train_pos_mask = (~test_mask) & np.array([primary_goal in gs for gs in mc_goals])
        if train_pos_mask.sum() < 5:
            continue

        # ---------------- SCENARIO 1: Held-out RCT songs vs 761 PMEmo General Music Pool ----------------
        n_pm = len(pmemo)
        y_sc1 = np.concatenate([np.ones(n_test, dtype=int), np.zeros(n_pm, dtype=int)])

        # Zero-leakage 5-fold OOF scoring over PMEmo distractors
        sc_ac_pm, sc_ph_pm, sc_hy_pm = np.zeros(n_pm), np.zeros(n_pm), np.zeros(n_pm)
        sc_ac_te_folds, sc_ph_te_folds, sc_hy_te_folds = [], [], []

        for tr_pm, te_pm in pm_splits:
            # 1) Acoustic Centroid (distance to training clinical positives centroid in fold-standardized space)
            sc_e = StandardScaler().fit(np.vstack([X_mc_ess[train_pos_mask], X_pm_ess[tr_pm]]))
            Z_pos_e = sc_e.transform(X_mc_ess[train_pos_mask])
            Z_te_e = sc_e.transform(X_mc_ess[test_mask])
            Z_pm_te_e = sc_e.transform(X_pm_ess[te_pm])
            cent_e = Z_pos_e.mean(axis=0)
            sc_ac_te_folds.append(-np.linalg.norm(Z_te_e - cent_e, axis=1))
            sc_ac_pm[te_pm] = -np.linalg.norm(Z_pm_te_e - cent_e, axis=1)

            # 2) Physio 3-dim Only (distance to training clinical goal physio centroid)
            sc_p = StandardScaler().fit(np.vstack([X_mc_phy[train_pos_mask], X_pm_phy[tr_pm]]))
            Z_pos_p = sc_p.transform(X_mc_phy[train_pos_mask])
            Z_te_p = sc_p.transform(X_mc_phy[test_mask])
            Z_pm_te_p = sc_p.transform(X_pm_phy[te_pm])
            cent_p = Z_pos_p.mean(axis=0)
            sc_ph_te_folds.append(-np.linalg.norm(Z_te_p - cent_p, axis=1))
            sc_ph_pm[te_pm] = -np.linalg.norm(Z_pm_te_p - cent_p, axis=1)

            # 3) Hybrid Classifier: PCA30(Essentia) + Physio_3dim trained on train_pos vs tr_pm
            pca = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42))
            X_tr_comb = np.hstack([
                pca.fit_transform(np.vstack([X_mc_ess[train_pos_mask], X_pm_ess[tr_pm]])),
                sc_p.transform(np.vstack([X_mc_phy[train_pos_mask], X_pm_phy[tr_pm]])),
            ])
            y_tr_comb = np.concatenate([np.ones(train_pos_mask.sum()), np.zeros(len(tr_pm))])
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_comb, y_tr_comb)

            X_te_pos_comb = np.hstack([pca.transform(X_mc_ess[test_mask]), Z_te_p])
            X_te_pm_comb = np.hstack([pca.transform(X_pm_ess[te_pm]), Z_pm_te_p])
            sc_hy_te_folds.append(clf.predict_proba(X_te_pos_comb)[:, 1])
            sc_hy_pm[te_pm] = clf.predict_proba(X_te_pm_comb)[:, 1]

        scores_sc1 = {
            "Random": rng.random(len(y_sc1)),
            "Acoustic_Centroid": np.concatenate([np.mean(sc_ac_te_folds, axis=0), sc_ac_pm]),
            "Physio_3dim_Only": np.concatenate([np.mean(sc_ph_te_folds, axis=0), sc_ph_pm]),
            "Physio_Acoustic_Hybrid": np.concatenate([np.mean(sc_hy_te_folds, axis=0), sc_hy_pm]),
        }
        for mname, svec in scores_sc1.items():
            met = retrieval_metrics(y_sc1, svec)
            rows.append({"scenario": "S1_General_Pool", "playlist_id": pid, "goal": primary_goal, "n_test": n_test, "method": mname, **met})

        # ---------------- SCENARIO 2: Hard Clinical Discrimination (vs Other-Goal MCUD songs) ----------------
        neg_mc_mask = (~test_mask) & np.array([primary_goal not in gs for gs in mc_goals])
        if neg_mc_mask.sum() >= 20:
            neg_idx = np.flatnonzero(neg_mc_mask)
            y_sc2 = np.concatenate([np.ones(n_test, dtype=int), np.zeros(len(neg_idx), dtype=int)])
            kf_mc = KFold(n_splits=5, shuffle=True, random_state=42)
            sc2_ac_neg, sc2_ph_neg, sc2_hy_neg = np.zeros(len(neg_idx)), np.zeros(len(neg_idx)), np.zeros(len(neg_idx))
            sc2_ac_te, sc2_ph_te, sc2_hy_te = [], [], []

            for tr_n, te_n in kf_mc.split(neg_idx):
                tr_neg_idx = neg_idx[tr_n]
                te_neg_idx = neg_idx[te_n]
                tr_all_idx = np.concatenate([np.flatnonzero(train_pos_mask), tr_neg_idx])
                y_tr = np.concatenate([np.ones(train_pos_mask.sum()), np.zeros(len(tr_neg_idx))])

                sc_e = StandardScaler().fit(X_mc_ess[tr_all_idx])
                cent_e = sc_e.transform(X_mc_ess[train_pos_mask]).mean(axis=0)
                sc2_ac_te.append(-np.linalg.norm(sc_e.transform(X_mc_ess[test_mask]) - cent_e, axis=1))
                sc2_ac_neg[te_n] = -np.linalg.norm(sc_e.transform(X_mc_ess[te_neg_idx]) - cent_e, axis=1)

                sc_p = StandardScaler().fit(X_mc_phy[tr_all_idx])
                cent_p = sc_p.transform(X_mc_phy[train_pos_mask]).mean(axis=0)
                sc2_ph_te.append(-np.linalg.norm(sc_p.transform(X_mc_phy[test_mask]) - cent_p, axis=1))
                sc2_ph_neg[te_n] = -np.linalg.norm(sc_p.transform(X_mc_phy[te_neg_idx]) - cent_p, axis=1)

                pca = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42))
                X_tr_comb = np.hstack([pca.fit_transform(X_mc_ess[tr_all_idx]), sc_p.transform(X_mc_phy[tr_all_idx])])
                clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_comb, y_tr)
                sc2_hy_te.append(clf.predict_proba(np.hstack([pca.transform(X_mc_ess[test_mask]), sc_p.transform(X_mc_phy[test_mask])]))[:, 1])
                sc2_hy_neg[te_n] = clf.predict_proba(np.hstack([pca.transform(X_mc_ess[te_neg_idx]), sc_p.transform(X_mc_phy[te_neg_idx])]))[:, 1]

            scores_sc2 = {
                "Random": rng.random(len(y_sc2)),
                "Acoustic_Centroid": np.concatenate([np.mean(sc2_ac_te, axis=0), sc2_ac_neg]),
                "Physio_3dim_Only": np.concatenate([np.mean(sc2_ph_te, axis=0), sc2_ph_neg]),
                "Physio_Acoustic_Hybrid": np.concatenate([np.mean(sc2_hy_te, axis=0), sc2_hy_neg]),
            }
            for mname, svec in scores_sc2.items():
                met = retrieval_metrics(y_sc2, svec)
                rows.append({"scenario": "S2_Hard_Clinical", "playlist_id": pid, "goal": primary_goal, "n_test": n_test, "method": mname, **met})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_DIR, "retrieval_benchmark_results.csv"), index=False)

    for scen in ["S1_General_Pool", "S2_Hard_Clinical"]:
        sub = res_df[res_df["scenario"] == scen]
        n_pl = sub["playlist_id"].nunique()
        print(f"\n--- {scen} (N={n_pl} held-out RCT playlists) ---")
        for m in ["Random", "Acoustic_Centroid", "Physio_3dim_Only", "Physio_Acoustic_Hybrid"]:
            sm = sub[sub["method"] == m]
            print(f"  {m:23s} | AUROC={sm['auroc'].mean():.3f}±{sm['auroc'].std():.3f} | AP={sm['ap'].mean():.3f} | "
                  f"P@10={sm['p_at_10'].mean():.3f} | R@20={sm['r_at_20'].mean():.3f} | NDCG@20={sm['ndcg_at_20'].mean():.3f}")
        piv_auc = sub.pivot(index="playlist_id", columns="method", values="auroc")
        piv_ndcg = sub.pivot(index="playlist_id", columns="method", values="ndcg_at_20")
        _, p_hy_ac = wilcoxon(piv_auc["Physio_Acoustic_Hybrid"], piv_auc["Acoustic_Centroid"])
        _, p_ph_rnd = wilcoxon(piv_auc["Physio_3dim_Only"], piv_auc["Random"])
        _, p_hy_ac_n = wilcoxon(piv_ndcg["Physio_Acoustic_Hybrid"], piv_ndcg["Acoustic_Centroid"])
        print(f"  Wilcoxon p: Physio_3dim > Random (AUROC) p={p_ph_rnd:.2e} | Hybrid vs Acoustic_Centroid: AUROC p={p_hy_ac:.2e}, NDCG@20 p={p_hy_ac_n:.2e}")

    return res_df


def eval_sequence(edas, X_z_seq):
    n = len(edas)
    steps = np.abs(np.diff(edas))
    mean_step = float(np.mean(steps))
    tau, _ = kendalltau(np.arange(n), -np.array(edas))
    tau = 0.0 if np.isnan(tau) else float(tau)
    k_tail = max(1, n // 3)
    # MCUD Emotional well-being Q75 floor = -0.049
    tail_relax = float(np.mean(np.array(edas[-k_tail:]) <= -0.049))
    divs = [cosine(X_z_seq[i], X_z_seq[i + 1]) for i in range(n - 1)]
    mean_div = float(np.mean(divs))
    return {
        "mean_abs_step_eda": mean_step,
        "kendall_tau_calming": tau,
        "tail_relax_rate": tail_relax,
        "adj_acoustic_diversity": mean_div,
    }


def greedy_diverse_iso(edas, X_z_seq):
    n = len(edas)
    remaining = list(range(n))
    # Start at highest pred_eda (initial matching state)
    cur = int(np.argmax(edas))
    order = [cur]
    remaining.remove(cur)
    while remaining:
        # Prefer small downward step in EDA while avoiding near-duplicate adjacent tracks
        best_j = None
        best_cost = 1e9
        for j in remaining:
            step = edas[j] - edas[cur]
            # Penalize upward jumps heavily, reward gentle downward step
            eda_cost = abs(step) + (0.15 if step > 0.005 else 0.0)
            div = cosine(X_z_seq[cur], X_z_seq[j])
            # Encourage moderate acoustic variety (penalize very low diversity < 0.25)
            div_pen = max(0.0, 0.35 - div) * 0.08
            cost = eda_cost + div_pen
            if cost < best_cost:
                best_cost = cost
                best_j = j
        order.append(best_j)
        remaining.remove(best_j)
        cur = best_j
    return order


def run_iso_benchmark(mcud, pf, feat_cols):
    print("\n" + "=" * 78)
    print("STEP 5.2: QUANTITATIVE ISO-PRINCIPLE SEQUENCING BENCHMARK (N=40 PLAYLISTS)")
    print("=" * 78)

    X_z = StandardScaler().fit_transform(mcud[feat_cols].values.astype(np.float64))
    sid_to_idx = {int(sid): idx for idx, sid in enumerate(mcud["Song ID"].values)}
    rng = np.random.default_rng(42)

    rows = []
    for _, prow in pf.iterrows():
        pid = prow["Playlist ID"]
        sids = parse_song_list(prow["Song List"])
        idxs = [sid_to_idx[sid] for sid in sids if sid in sid_to_idx]
        if len(idxs) < 4:
            continue
        edas = mcud.iloc[idxs]["pred_eda_fix17"].values
        X_sub = X_z[idxs]
        n = len(idxs)

        # 1. Default alphabetical order
        m_def = eval_sequence(edas, X_sub)
        rows.append({"playlist_id": pid, "n_tracks": n, "strategy": "MCUD_Default", **m_def})

        # 2. Random order (mean of 20 permutations)
        rnd_list = []
        for _ in range(20):
            perm = rng.permutation(n)
            rnd_list.append(eval_sequence(edas[perm], X_sub[perm]))
        m_rnd = {k: float(np.mean([d[k] for d in rnd_list])) for k in rnd_list[0]}
        rows.append({"playlist_id": pid, "n_tracks": n, "strategy": "Random_Order", **m_rnd})

        # 3. Iso-Physio pure descending
        iso_ord = np.argsort(-edas)
        m_iso = eval_sequence(edas[iso_ord], X_sub[iso_ord])
        rows.append({"playlist_id": pid, "n_tracks": n, "strategy": "Iso_Physio_Order", **m_iso})

        # 4. Iso-Diverse Greedy
        div_ord = greedy_diverse_iso(edas, X_sub)
        m_div = eval_sequence(edas[div_ord], X_sub[div_ord])
        rows.append({"playlist_id": pid, "n_tracks": n, "strategy": "Iso_Diverse_Greedy", **m_div})

    iso_df = pd.DataFrame(rows)
    iso_df.to_csv(os.path.join(OUT_DIR, "iso_sequencing_metrics.csv"), index=False)

    for st in ["MCUD_Default", "Random_Order", "Iso_Physio_Order", "Iso_Diverse_Greedy"]:
        sub = iso_df[iso_df["strategy"] == st]
        print(f"  {st:19s} | Step|ΔEDA|={sub['mean_abs_step_eda'].mean():.4f} | "
              f"Tau={sub['kendall_tau_calming'].mean():+.3f} | TailRelax={sub['tail_relax_rate'].mean():.3f} | "
              f"Div={sub['adj_acoustic_diversity'].mean():.3f}")

    for metric in ["mean_abs_step_eda", "kendall_tau_calming", "tail_relax_rate"]:
        piv = iso_df.pivot(index="playlist_id", columns="strategy", values=metric)
        _, p_iso_def = wilcoxon(piv["Iso_Physio_Order"], piv["MCUD_Default"])
        _, p_div_def = wilcoxon(piv["Iso_Diverse_Greedy"], piv["MCUD_Default"])
        print(f"  Wilcoxon [{metric:20s}]: Iso_Physio vs Default p={p_iso_def:.2e} | Iso_Diverse vs Default p={p_div_def:.2e}")

    return iso_df


def make_figure(res_df, iso_df):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Retrieval AUROC across S1 and S2
    order_m = ["Random", "Acoustic_Centroid", "Physio_3dim_Only", "Physio_Acoustic_Hybrid"]
    short_m = {"Random": "Random", "Acoustic_Centroid": "Acoustic\nCentroid", "Physio_3dim_Only": "Physio\n3-dim", "Physio_Acoustic_Hybrid": "Hybrid\n(Physio+PCA)"}
    plot_a = res_df.copy()
    plot_a["Method"] = plot_a["method"].map(short_m)
    plot_a["Scenario"] = plot_a["scenario"].map({"S1_General_Pool": "S1: Clinical vs General Pop (PMEmo)", "S2_Hard_Clinical": "S2: Hard Within-MCUD Goal Match"})
    sns.barplot(data=plot_a, x="Method", y="auroc", hue="Scenario",
                order=[short_m[m] for m in order_m], ax=axes[0], palette=["#2a9d8f", "#e76f51"])
    axes[0].axhline(0.5, ls="--", color="gray", lw=1)
    axes[0].set_ylim(0.35, 1.02)
    axes[0].set_title("A. Leave-One-Playlist-Out RCT Retrieval (AUROC)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("AUROC (Mean ± 95% CI across 40 Playlists)")

    # Panel B: Iso-Principle Sequencing (Step |dEDA| vs Kendall Tau dual view using normalized barplot)
    m_rows = []
    for st in ["MCUD_Default", "Random_Order", "Iso_Physio_Order", "Iso_Diverse_Greedy"]:
        sub = iso_df[iso_df["strategy"] == st]
        lbl = st.replace("_Order", "").replace("MCUD_", "")
        m_rows.append({"Strategy": lbl, "Metric": "Step Smoothness (1 - 10*|ΔEDA|)", "Value": 1.0 - 10.0 * sub["mean_abs_step_eda"].mean()})
        m_rows.append({"Strategy": lbl, "Metric": "Calming Monotonicity (Kendall Tau)", "Value": sub["kendall_tau_calming"].mean()})
        m_rows.append({"Strategy": lbl, "Metric": "Tail Relaxation Rate (≤ -0.049)", "Value": sub["tail_relax_rate"].mean()})
    # Actually better: plot Kendall tau & Step |ΔEDA| cleanly via barplot of mean_abs_step_eda and tail_relax_rate? Let's plot mean_abs_step_eda + kendall_tau directly on two clean y-axes or normalized cleanly!
    # Cleanest: plot directly Kendall's tau & Tail Relaxation Rate (both in [-0.2, 1.05]), and annotate Step |ΔEDA|!
    iso_melt = iso_df.melt(id_vars=["playlist_id", "strategy"], value_vars=["kendall_tau_calming", "tail_relax_rate"],
                           var_name="Metric", value_name="Score")
    iso_melt["Strategy"] = iso_melt["strategy"].map({
        "MCUD_Default": "Default\n(Alpha)", "Random_Order": "Random\nShuffle",
        "Iso_Physio_Order": "Iso-Physio\n(Pure)", "Iso_Diverse_Greedy": "Iso-Diverse\n(Greedy)"
    })
    iso_melt["Metric"] = iso_melt["Metric"].map({
        "kendall_tau_calming": "Calming Monotonicity (Kendall τ)",
        "tail_relax_rate": "Tail Relaxation Attainment Rate"
    })
    sns.barplot(data=iso_melt, x="Strategy", y="Score", hue="Metric", ax=axes[1], palette="viridis")
    axes[1].axhline(0, ls="--", color="gray", lw=1)
    axes[1].set_ylim(-0.25, 1.28)
    axes[1].set_title("B. Playlist Iso-Principle Sequencing Quality (N=40)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Score (Higher = Better Calming Progression)")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
    # Annotate exact Mean |ΔEDA| cleanly above each bar group without touching legend
    step_means = iso_df.groupby("strategy")["mean_abs_step_eda"].mean()
    y_pos = {"MCUD_Default": 0.70, "Random_Order": 0.76, "Iso_Physio_Order": 1.05, "Iso_Diverse_Greedy": 1.05}
    for idx_s, st in enumerate(["MCUD_Default", "Random_Order", "Iso_Physio_Order", "Iso_Diverse_Greedy"]):
        axes[1].text(idx_s, y_pos[st], f"|ΔEDA|={step_means[st]:.3f}", ha="center", fontsize=8, color="navy", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_retrieval_and_iso_benchmark.png"), dpi=300)
    plt.close(fig)
    print(f"\nSaved {FIG_DIR}/fig4_retrieval_and_iso_benchmark.png.")


def main():
    mcud_pred = pd.read_csv("data/processed/step3_models/mcud_predictions.csv")
    mcud_af = pd.read_excel("data/mcud/Song_Acoustic_Features.xlsx")
    feat_cols = json.load(open("data/processed/pmemo_essentia/aligned_feature_columns.json", encoding="utf-8"))
    mcud = mcud_pred.merge(mcud_af[["Song ID"] + feat_cols], on="Song ID", how="left")

    pm_oof = pd.read_csv("data/processed/step3_models/pmemo_oof_predictions.csv")
    pm_ess = pd.read_csv("data/processed/pmemo_essentia/pmemo_essentia_features.csv")
    pmemo = pm_oof.merge(pm_ess[["musicId"] + feat_cols], on="musicId", how="inner")
    pmemo = pmemo[pmemo["oof_z_fix17_scl_delta_mean"].notna()].reset_index(drop=True)

    pf = pd.read_excel("data/mcud/Playlist_Features.xlsx")

    res_df = run_retrieval_benchmark(mcud, pmemo, pf, feat_cols)
    iso_df = run_iso_benchmark(mcud, pf, feat_cols)
    make_figure(res_df, iso_df)


if __name__ == "__main__":
    main()
