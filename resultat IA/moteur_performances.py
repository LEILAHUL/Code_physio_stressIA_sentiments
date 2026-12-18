"""
MOTEUR 1 — ANALYSE DES PERFORMANCES DES MODÈLES D'APPRENTISSAGE AUTOMATIQUE
===========================================================================
Analyse uniquement les performances (MCC, Accuracy, F1, AUC, Kappa, Matrices de confusion,
Zero-shot, Calibration, Comparaisons entre modèles, Datasets, Parcimonie, Temps, FDR & IC 95%).

Exécution autonome :
    python moteur_performances.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon

from config_et_chargement import (
    EXCEL_PATH,
    EXCLURE_CONFIGS_INCOMPLETES,
    METRIQUE_PRINCIPALE,
    ORDRE_GROUPES,
    OUTPUT_ROOT,
    PALETTE_GROUPES,
    PASSES_DEFAUT,
    SEUIL_COMPLETUDE_MIN,
    SEUIL_FDR,
    audit_completude,
    benjamini_hochberg,
    charger_onglet,
    configurer_style_graphiques,
    correction_holm,
    sauvegarder_excel_atomique,
    slugify,
    verifier_excel,
)


# =============================================================================
# 1. MEILLEURS MODÈLES (GLOBAL, PAR SENTIMENT, MEILLEURES CONFIGS)
# =============================================================================
def analyser_meilleurs_modeles(
    df: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """
    - Top modèles globaux avec IC 95 %
    - Meilleurs modèles par sentiment (barres + IC 95 %)
    - Meilleure configuration (Dataset + Config_Features) par Modèle × Sentiment
    - Performance moyenne des modèles par Sentiment (heatmap + barres groupées)
    """
    sub_cal = df[df["Nb_Blocs_Calibration"] > 0].copy()
    if sub_cal.empty:
        sub_cal = df.copy()

    # 1a. Tableau Top 5 par Sentiment × Calibration
    cols_top = [
        "Sentiment", "Nb_Blocs_Calibration", "Config_Courte", "Famille_Modele",
        "Config_Features", "Accuracy_pct", "Accuracy_CI_95", "F1_Unifie",
        "MCC", "p_value_FDR_Unifie", "Significatif_FDR", "Temps_Execution_sec",
    ]
    top_df = (
        df.sort_values(metrique, ascending=False)
        .groupby(["Sentiment", "Nb_Blocs_Calibration"], group_keys=False)
        .head(5)[cols_top]
        .reset_index(drop=True)
    )
    top_df.to_excel(writer, sheet_name=f"{onglet}_TopModeles", index=False)

    # Figure 01 : Forest plot Top 12 modèles globaux avec IC 95 %
    top12 = df.sort_values(metrique, ascending=False).head(12).iloc[::-1].copy()
    top12["Etiquette"] = (
        top12["Sentiment"]
        + " | " + top12["Famille_Modele"]
        + " [" + top12["Config_Features"] + "]"
        + " | " + top12["DS_Label"]
        + " | C" + top12["Nb_Blocs_Calibration"].astype(str)
    )
    plt.figure(figsize=(13, 0.55 * len(top12) + 2.2))
    y_pos = np.arange(len(top12))
    err_low = top12["Accuracy_pct"] - top12["CI_Low"]
    err_high = top12["CI_High"] - top12["Accuracy_pct"]
    couleurs = ["#1b9e77" if s else "#d95f02" for s in top12["Significatif_FDR"]]
    plt.errorbar(top12["Accuracy_pct"], y_pos, xerr=[err_low, err_high], fmt="o", ecolor="gray", elinewidth=1.8, capsize=4, markersize=0)
    plt.scatter(top12["Accuracy_pct"], y_pos, c=couleurs, s=85, zorder=3)
    plt.yticks(y_pos, top12["Etiquette"], fontsize=9.5)
    seuil_hasard = 50.0 if onglet == "Binaire" else 33.3
    plt.axvline(seuil_hasard, color="red", linestyle="--", alpha=0.6, label=f"Hasard ({seuil_hasard}%)")
    plt.xlabel("Accuracy (%) avec IC 95%")
    plt.title(f"[{onglet}] Top 12 modèles globaux ({label_cal} | vert = FDR < {SEUIL_FDR}, orange = NS)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_01_top_modeles_IC95.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 1b. Meilleurs modèles par sentiment (Top 6 par sentiment, 1 figure par sentiment ou panneaux)
    sentiments = sorted(sub_cal["Sentiment"].unique())
    top_par_sent = (
        sub_cal.sort_values(metrique, ascending=False)
        .groupby("Sentiment", group_keys=False)
        .head(8)[cols_top]
        .reset_index(drop=True)
    )
    top_par_sent.to_excel(writer, sheet_name=f"{onglet}_Top_ParSent", index=False)

    fig, axes = plt.subplots(1, len(sentiments), figsize=(7.2 * len(sentiments), 5.6), squeeze=False)
    axes = axes[0]
    for ax, sent in zip(axes, sentiments):
        top_s = (
            sub_cal[sub_cal["Sentiment"] == sent]
            .sort_values(metrique, ascending=False)
            .groupby("Famille_Modele", as_index=False)
            .first()
            .sort_values(metrique, ascending=True)
        )
        etiquettes = (
            top_s["Famille_Modele"]
            + "\n[" + top_s["DS_Label"] + " | C"
            + top_s["Nb_Blocs_Calibration"].astype(str) + "]"
        )
        cols_bar = ["#1b9e77" if s else "#f59e0b" for s in top_s["Significatif_FDR"]]
        bars = ax.barh(etiquettes, top_s[metrique], color=cols_bar)
        for bar, acc, val in zip(bars, top_s["Accuracy_pct"], top_s[metrique]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ({acc:.1f}%)", va="center", fontsize=9, fontweight="bold")
        ax.set_xlim(0, max(0.85, top_s[metrique].max() * 1.32))
        ax.set_title(f"{sent}", fontweight="bold")
        ax.set_xlabel(f"{metrique} max (Accuracy %)")
    fig.suptitle(f"[{onglet}] Meilleur score de chaque architecture par Sentiment ({label_cal} | vert = FDR < {SEUIL_FDR})", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_02_meilleurs_modeles_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 1c. Meilleure configuration exacte par Modèle × Sentiment
    idx_best = sub_cal.groupby(["Famille_Modele", "Sentiment"])[metrique].idxmax()
    best_cfg_df = sub_cal.loc[idx_best, [
        "Famille_Modele", "Sentiment", "DS_Label", "Config_Features",
        "Nb_Blocs_Calibration", "Accuracy_pct", "Accuracy_CI_95", "F1_Unifie",
        "MCC", "Significatif_FDR", "Temps_Execution_sec",
    ]].sort_values(["Sentiment", metrique], ascending=[True, False]).reset_index(drop=True)
    best_cfg_df.to_excel(writer, sheet_name=f"{onglet}_BestCfg_ModxS", index=False)

    # Heatmap annotée : score max + config gagnante (fenêtre + features)
    piv_val = best_cfg_df.pivot(index="Famille_Modele", columns="Sentiment", values=metrique)
    ordre_fam = piv_val.mean(axis=1).sort_values(ascending=False).index.tolist()
    piv_val = piv_val.reindex(ordre_fam)

    annot_cfg = pd.DataFrame("", index=ordre_fam, columns=piv_val.columns)
    for _, r in best_cfg_df.iterrows():
        feat_court = str(r["Config_Features"]).replace("Toutes Physio + ", "AllP+").replace(" Physio + ", "P+").replace(" fNIRS", "fN").replace("Aucune (Brut)", "Brut")
        annot_cfg.loc[r["Famille_Modele"], r["Sentiment"]] = f"{r[metrique]:.2f}\n{r['DS_Label']}\n{feat_court}"

    plt.figure(figsize=(12.5, 7.2))
    sns.heatmap(piv_val, annot=annot_cfg, fmt="", cmap="YlGnBu", linewidths=0.6, annot_kws={"fontsize": 8.5}, cbar_kws={"label": f"{metrique} max"})
    plt.title(f"[{onglet}] Meilleure configuration (Fenêtre | Step | Mode | Features) par Modèle × Sentiment ({label_cal})", fontweight="bold")
    plt.ylabel("")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_03_meilleure_config_modele_x_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 1d. Performance MOYENNE des modèles par Sentiment (Heatmap + Barres groupées)
    ctx_best_feat = ["Config_Courte", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele"]
    sub_best_feat = sub_cal.groupby(ctx_best_feat, as_index=False)[metrique].max()
    moy_mod_sent = sub_best_feat.pivot_table(index="Famille_Modele", columns="Sentiment", values=metrique, aggfunc="mean")
    moy_mod_sent = moy_mod_sent.reindex(moy_mod_sent.mean(axis=1).sort_values(ascending=False).index)

    moy_all_runs = sub_cal.groupby(["Famille_Modele", "Sentiment"], as_index=False).agg(
        N=(metrique, "count"),
        Perf_Moy=(metrique, "mean"),
        Perf_SD=(metrique, "std"),
        Perf_Med=(metrique, "median"),
        Perf_Max=(metrique, "max"),
        Acc_Moy=("Accuracy_pct", "mean"),
    ).round(3)
    moy_all_runs.to_excel(writer, sheet_name=f"{onglet}_Moy_ModxSent", index=False)

    plt.figure(figsize=(8.8, 5.5))
    sns.heatmap(moy_mod_sent, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.6,
                cbar_kws={"label": f"{metrique} moyen (meilleure config features)"})
    plt.title(f"[{onglet}] {metrique} moyen par Modèle × Sentiment ({label_cal})", fontweight="bold")
    plt.ylabel("")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_04a_perf_moyenne_modele_x_sentiment_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 5.8))
    ax = sns.barplot(
        data=sub_best_feat, x="Sentiment", y=metrique, hue="Famille_Modele",
        hue_order=moy_mod_sent.index.tolist(), errorbar="sd", capsize=0.04,
    )
    plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
    plt.title(f"[{onglet}] Performance moyenne (± SD) des modèles par Sentiment ({label_cal})", fontweight="bold")
    plt.xlabel("")
    plt.ylabel(f"{metrique} moyen")
    plt.legend(title="Modèle", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_04b_perf_moyenne_modele_x_sentiment_barres.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 2. PERFORMANCE PAR DATASET & PAR MODÈLE (FENÊTRE, STEP, PARTIEL/COMPLET)
# =============================================================================
def _wilcoxon_sur_paires(piv: pd.DataFrame, col_a, col_b, description: dict) -> dict | None:
    if col_a not in piv.columns or col_b not in piv.columns:
        return None
    sub = piv[[col_a, col_b]].dropna()
    if len(sub) < 5:
        return None
    diff = sub[col_a] - sub[col_b]
    p_val = 1.0 if np.all(diff == 0) else float(wilcoxon(sub[col_a], sub[col_b])[1])
    return {
        **description,
        "N_paires": len(sub),
        "Moyenne_A": round(sub[col_a].mean(), 4),
        "Moyenne_B": round(sub[col_b].mean(), 4),
        "Delta_A_moins_B": round(diff.mean(), 4),
        "Mediane_Delta": round(diff.median(), 4),
        "Pct_A_meilleur": round((diff > 0).mean() * 100, 1),
        "Wilcoxon_p": p_val,
        "Significatif_0.05": p_val < 0.05,
    }


def analyser_par_dataset_et_modele(
    df_brut: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """
    - Fiche complète par dataset (complétude, chevauchement, volumes, temps, meilleur modèle)
    - Comparaison globale de segmentation (05) + 1 graphe dédié par modèle (sous-dossier)
    - 4 graphes séparés (distribution, par sentiment, par famille, temps vs perf)
    - Grille Fenêtre × Step + comparatif Partiel vs Complet (auto-activé)
    - Tests de Wilcoxon stricts ceteris paribus (Complet/Partiel, Step, Fenêtre)
    """
    max_lignes = df_brut.groupby("Config_Courte").size().max()
    sub_cal = df_brut[df_brut["Nb_Blocs_Calibration"] > 0].copy()
    if sub_cal.empty:
        return

    ordre_configs = (
        sub_cal[["Config_Courte", "Fenetre_Parsed_sec", "Step_sec", "Mode_Participants"]]
        .drop_duplicates()
        .sort_values(["Fenetre_Parsed_sec", "Step_sec", "Mode_Participants"])["Config_Courte"]
        .tolist()
    )
    ordre_sentiments = sorted(sub_cal["Sentiment"].unique())

    # 2a. Fiche signalétique par dataset
    lignes_fiche = []
    for cfg, grp in df_brut.groupby("Config_Courte"):
        cal = grp[grp["Nb_Blocs_Calibration"] > 0]
        zs = grp[grp["Nb_Blocs_Calibration"] == 0]
        best_row = cal.loc[cal[metrique].idxmax()] if not cal.empty else grp.loc[grp[metrique].idxmax()]
        lignes_fiche.append({
            "Config_Courte": cfg,
            "Fenetre_sec": int(grp["Fenetre_Parsed_sec"].iloc[0]),
            "Step_sec": float(grp["Step_sec"].iloc[0]),
            "Chevauchement_pct": float(grp["Chevauchement_pct"].iloc[0]),
            "Mode_Participants": grp["Mode_Participants"].iloc[0],
            "Sous_Groupe": grp["Sous_Groupe"].iloc[0],
            "Baseline": grp["Baseline"].iloc[0],
            "Nb_Fenetres_par_Bloc": int(grp["Nb_Fenetres_par_Bloc"].iloc[0]),
            "Nb_Lignes": len(grp),
            "Completude": "Complet" if len(grp) == max_lignes else f"Incomplet ({len(grp)}/{max_lignes})",
            "Volume_Teste_Min": int(grp["Volume_Testé"].min()),
            "Volume_Teste_Max": int(grp["Volume_Testé"].max()),
            "Acc_Moy_Calib_pct": round(cal["Accuracy_pct"].mean(), 2) if not cal.empty else np.nan,
            "MCC_Moy_Calib": round(cal["MCC"].mean(), 3) if not cal.empty else np.nan,
            "MCC_Med_Calib": round(cal["MCC"].median(), 3) if not cal.empty else np.nan,
            "MCC_Max_Calib": round(cal["MCC"].max(), 3) if not cal.empty else np.nan,
            "F1_Moy_Calib": round(cal["F1_Unifie"].mean(), 3) if not cal.empty else np.nan,
            "Pct_Sig_FDR_Calib": round(cal["Significatif_FDR"].mean() * 100, 1) if not cal.empty else np.nan,
            "MCC_Max_ZeroShot": round(zs["MCC"].max(), 3) if not zs.empty else np.nan,
            "Temps_Moy_Calib_sec": round(cal["Temps_Execution_sec"].mean(), 1) if not cal.empty else np.nan,
            "Temps_Total_Run_h": round(grp["Temps_Execution_sec"].sum() / 3600.0, 2),
            "Meilleur_Modele": f"{best_row['Modèle']} ({best_row['Sentiment']}, C{best_row['Nb_Blocs_Calibration']})",
            "Meilleur_Acc_pct": round(best_row["Accuracy_pct"], 1),
        })

    fiche_df = pd.DataFrame(lignes_fiche).sort_values(["Fenetre_sec", "Step_sec", "Mode_Participants"]).reset_index(drop=True)
    fiche_df.to_excel(writer, sheet_name=f"{onglet}_DS_Fiche", index=False)

    # 2b. Tableaux Dataset × Sentiment et Dataset × Modèle
    ds_x_sent = sub_cal.pivot_table(
        index=["Config_Courte", "Fenetre_Parsed_sec", "Step_sec", "Mode_Participants"],
        columns="Sentiment", values=[metrique, "Accuracy_pct"], aggfunc=["mean", "max"],
    ).round(3)
    ds_x_sent.columns = [f"{st}_{val}_{q}" for st, val, q in ds_x_sent.columns]
    ds_x_sent.reset_index().to_excel(writer, sheet_name=f"{onglet}_DS_x_Sent", index=False)

    ctx_fam = ["Config_Courte", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele"]
    ds_x_fam = (
        sub_cal.groupby(ctx_fam, as_index=False)[metrique].max()
        .pivot_table(index="Famille_Modele", columns="Config_Courte", values=metrique, aggfunc="mean")
        .reindex(columns=ordre_configs)
        .round(3)
    )
    ds_x_fam = ds_x_fam.loc[ds_x_fam.mean(axis=1).sort_values(ascending=False).index]
    ds_x_fam.to_excel(writer, sheet_name=f"{onglet}_DS_x_Modele")

    recap_seg_mod = (
        sub_cal.groupby(["Famille_Modele", "Config_Courte", "Sentiment"], as_index=False)
        .agg(N=(metrique, "count"), Perf_Moy=(metrique, "mean"), Perf_Med=(metrique, "median"), Perf_Max=(metrique, "max"), Acc_Moy=("Accuracy_pct", "mean"))
        .round(3)
    )
    recap_seg_mod.to_excel(writer, sheet_name=f"{onglet}_Seg_x_Modele", index=False)

    # 2c. Tests appariés stricts (Complet/Partiel, Step, Fenêtre)
    tests_ds = []
    cles_m = ["Sentiment", "Nb_Blocs_Calibration", "Famille_Modele", "Config_Features"]

    for (fen, stp, sg), grp in sub_cal.groupby(["Fenetre_Parsed_sec", "Step_sec", "Sous_Groupe"]):
        if {"Complet", "Partiel"}.issubset(set(grp["Mode_Participants"].unique())):
            piv = grp.pivot_table(index=cles_m, columns="Mode_Participants", values=metrique, aggfunc="mean")
            res = _wilcoxon_sur_paires(piv, "Complet", "Partiel", {
                "Axe_Teste": "Participants (Complet vs Partiel)",
                "Contexte_Fixe": f"Fenêtre={int(fen)}s, Step={int(stp)}s ({sg})",
                "Option_A": "Complet", "Option_B": "Partiel",
            })
            if res:
                tests_ds.append(res)

    for (fen, mode, sg), grp in sub_cal.groupby(["Fenetre_Parsed_sec", "Mode_Participants", "Sous_Groupe"]):
        steps = sorted(grp["Step_sec"].dropna().unique())
        if len(steps) >= 2:
            piv = grp.pivot_table(index=cles_m, columns="Step_sec", values=metrique, aggfunc="mean")
            for i in range(len(steps)):
                for j in range(i + 1, len(steps)):
                    res = _wilcoxon_sur_paires(piv, steps[i], steps[j], {
                        "Axe_Teste": "Pas d'avancement (Step)",
                        "Contexte_Fixe": f"Fenêtre={int(fen)}s, Mode={mode} ({sg})",
                        "Option_A": f"step {int(steps[i])}s", "Option_B": f"step {int(steps[j])}s",
                    })
                    if res:
                        tests_ds.append(res)

    for (stp, mode, sg), grp in sub_cal.groupby(["Step_sec", "Mode_Participants", "Sous_Groupe"]):
        fens = sorted(grp["Fenetre_Parsed_sec"].dropna().unique())
        if len(fens) >= 2:
            piv = grp.pivot_table(index=cles_m, columns="Fenetre_Parsed_sec", values=metrique, aggfunc="mean")
            for i in range(len(fens)):
                for j in range(i + 1, len(fens)):
                    res = _wilcoxon_sur_paires(piv, fens[i], fens[j], {
                        "Axe_Teste": "Taille de fenêtre (à step identique)",
                        "Contexte_Fixe": f"Step={int(stp)}s, Mode={mode} ({sg})",
                        "Option_A": f"{int(fens[i])}s", "Option_B": f"{int(fens[j])}s",
                    })
                    if res:
                        tests_ds.append(res)

    if tests_ds:
        pd.DataFrame(tests_ds).to_excel(writer, sheet_name=f"{onglet}_DS_TestsAxes", index=False)

    # 2d. Figure 05 : Comparaison globale de segmentation + 1 graphe par modèle (sous-dossier)
    if len(ordre_configs) >= 2:
        plt.figure(figsize=(13, 6))
        sns.boxplot(data=sub_cal, x="Sentiment", y=metrique, hue="Config_Courte", order=ordre_sentiments, hue_order=ordre_configs, showfliers=False)
        sns.stripplot(data=sub_cal, x="Sentiment", y=metrique, hue="Config_Courte", order=ordre_sentiments, hue_order=ordre_configs, dodge=True, alpha=0.35, legend=False, palette="dark:black", size=3.5)
        plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
        plt.title(f"[{onglet}] Comparaison globale des configurations de segmentation ({label_cal})", fontweight="bold")
        plt.ylabel(metrique)
        plt.xlabel("")
        plt.legend(title="Configuration Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_05_comparaison_segmentation_globale.png", dpi=200, bbox_inches="tight")
        plt.close()

        sous_dir_mod = output_dir / "performance_par_modele_et_dataset"
        sous_dir_mod.mkdir(parents=True, exist_ok=True)

        for famille in sorted(sub_cal["Famille_Modele"].unique()):
            sub_m = sub_cal[sub_cal["Famille_Modele"] == famille].copy()
            if sub_m["Config_Courte"].nunique() < 2:
                continue
            max_pts = sub_m.groupby(["Sentiment", "Config_Courte"]).size().max()

            plt.figure(figsize=(13, 6))
            if max_pts <= 1:
                ax = sns.barplot(data=sub_m, x="Sentiment", y=metrique, hue="Config_Courte", order=ordre_sentiments, hue_order=ordre_configs, errorbar=None)
                for container in ax.containers:
                    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9.5, fontweight="bold")
            else:
                sns.boxplot(data=sub_m, x="Sentiment", y=metrique, hue="Config_Courte", order=ordre_sentiments, hue_order=ordre_configs, showfliers=False)
                sns.stripplot(
                    data=sub_m, x="Sentiment", y=metrique, hue="Config_Courte",
                    order=ordre_sentiments, hue_order=ordre_configs, dodge=True,
                    alpha=0.75 if max_pts <= 4 else 0.45, legend=False, palette="dark:black",
                    size=7.0 if max_pts <= 4 else 4.5,
                )
            plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
            plt.title(f"[{onglet} — {famille}] Performance par Sentiment et Dataset ({label_cal})", fontweight="bold")
            plt.ylabel(metrique)
            plt.xlabel("")
            plt.legend(title="Configuration Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(sous_dir_mod / f"{onglet}_05_segmentation_{slugify(famille)}.png", dpi=200, bbox_inches="tight")
            plt.close()

    # 2e. Figures 06a à 06d : 4 vues séparées par Dataset (1 idée par figure)
    ordre_perf = sub_cal.groupby("Config_Courte")[metrique].mean().sort_values(ascending=False).index.tolist()

    # 06a : Distribution globale par dataset
    plt.figure(figsize=(10.5, max(4.2, 1.15 * len(ordre_perf) + 1.8)))
    sns.boxplot(data=sub_cal, y="Config_Courte", x=metrique, order=ordre_perf, showfliers=False, color="#e2e8f0", width=0.55)
    sns.stripplot(data=sub_cal, y="Config_Courte", x=metrique, order=ordre_perf, alpha=0.45, size=4.5, color="#1d4ed8")
    plt.axvline(0, color="gray", linestyle="--", alpha=0.6)
    plt.title(f"[{onglet}] Distribution globale du {metrique} par Dataset ({label_cal})", fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_06a_datasets_distribution.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 06b : Dataset × Sentiment
    plt.figure(figsize=(10.8, 5.5))
    ax = sns.barplot(data=sub_cal, x="Sentiment", y=metrique, hue="Config_Courte", order=ordre_sentiments, hue_order=ordre_configs, errorbar=("ci", 95), capsize=0.05)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", label_type="center", color="white", fontweight="bold", fontsize=9)
    plt.title(f"[{onglet}] {metrique} moyen par Sentiment selon le Dataset ({label_cal}, IC 95%)", fontweight="bold")
    plt.xlabel("")
    plt.ylabel(f"{metrique} moyen")
    plt.legend(title="Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_06b_datasets_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 06c : Architecture × Dataset
    plt.figure(figsize=(max(8.5, 2.8 * len(ordre_configs) + 3.5), 5.8))
    sns.heatmap(ds_x_fam, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.6,
                cbar_kws={"label": f"{metrique} moyen (meilleure config features)"})
    plt.title(f"[{onglet}] Impact du Dataset selon l'architecture ({label_cal})", fontweight="bold")
    plt.ylabel("")
    plt.xlabel("")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_06c_datasets_par_famille.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 06d : Temps moyen vs Performance par Dataset
    recap_t = sub_cal.groupby("Config_Courte", as_index=False).agg(
        Perf_Moy=(metrique, "mean"),
        Temps_Moy=("Temps_Execution_sec", "mean"),
        Nb_Fen=("Nb_Fenetres_par_Bloc", "first"),
    )
    plt.figure(figsize=(9.8, 5.5))
    sns.scatterplot(data=recap_t, x="Temps_Moy", y="Perf_Moy", hue="Config_Courte", size="Nb_Fen", sizes=(180, 500), zorder=3)
    x_mid = recap_t["Temps_Moy"].mean()
    for _, r in recap_t.iterrows():
        est_droite = r["Temps_Moy"] > x_mid
        plt.annotate(
            f"{r['Config_Courte']}\n({int(r['Nb_Fen'])} fen/bloc)",
            (r["Temps_Moy"], r["Perf_Moy"]),
            textcoords="offset points",
            xytext=(-12, -16) if est_droite else (12, 6),
            ha="right" if est_droite else "left",
            fontsize=9,
        )
    plt.margins(x=0.24, y=0.22)
    plt.title(f"[{onglet}] Compromis Performance vs Temps moyen par Dataset ({label_cal})", fontweight="bold")
    plt.xlabel("Temps moyen d'exécution par run (secondes)")
    plt.ylabel(f"{metrique} moyen")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_06d_datasets_temps_vs_perf.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2f. Figure 07 : Grille Fenêtre × Step (séparée par Partiel / Complet)
    modes_presents = sorted(sub_cal["Mode_Participants"].unique())
    if sub_cal["Fenetre_Parsed_sec"].nunique() >= 2 or sub_cal["Step_sec"].nunique() >= 2:
        fig, axes = plt.subplots(1, len(modes_presents), figsize=(7.5 * len(modes_presents), 5.2), squeeze=False)
        axes = axes[0]
        grp_stats = sub_cal.groupby(["Mode_Participants", "Fenetre_Parsed_sec", "Step_sec"])[metrique].mean()
        vmin, vmax = grp_stats.min(), grp_stats.max()

        for ax, mode in zip(axes, modes_presents):
            sub_m = sub_cal[sub_cal["Mode_Participants"] == mode]
            piv_mean = sub_m.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="mean")
            piv_max = sub_m.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="max")
            piv_n = sub_m.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="count")

            annot = pd.DataFrame("", index=piv_mean.index, columns=piv_mean.columns)
            for r in piv_mean.index:
                for c in piv_mean.columns:
                    if pd.notna(piv_mean.loc[r, c]):
                        annot.loc[r, c] = f"moy {piv_mean.loc[r, c]:.3f}\nmax {piv_max.loc[r, c]:.2f}\n(n={int(piv_n.loc[r, c])})"

            sns.heatmap(piv_mean, annot=annot, fmt="", cmap="YlGnBu", vmin=vmin, vmax=vmax, linewidths=0.8, ax=ax)
            ax.set_title(f"Mode : {mode}", fontweight="bold")
            ax.set_xlabel("Pas d'avancement — Step (sec)")
            ax.set_ylabel("Taille de fenêtre (sec)")

        fig.suptitle(f"[{onglet}] Impact combiné Taille de fenêtre × Step ({metrique}, {label_cal})", y=1.03, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_07_grille_fenetre_step.png", dpi=200, bbox_inches="tight")
        plt.close()
        
    # Figures 07b : Même grille Fenêtre × Step, mais séparée pour chaque Sentiment
        for sent in ordre_sentiments:
            sub_s = sub_cal[sub_cal["Sentiment"] == sent]
            modes_s = sorted(sub_s["Mode_Participants"].unique())
            if sub_s.empty or (sub_s["Fenetre_Parsed_sec"].nunique() < 2 and sub_s["Step_sec"].nunique() < 2):
                continue

            fig, axes = plt.subplots(1, len(modes_s), figsize=(7.5 * len(modes_s), 5.2), squeeze=False)
            axes = axes[0]
            grp_s = sub_s.groupby(["Mode_Participants", "Fenetre_Parsed_sec", "Step_sec"])[metrique].mean()
            vmin_s, vmax_s = grp_s.min(), grp_s.max()

            for ax, mode in zip(axes, modes_s):
                sub_sm = sub_s[sub_s["Mode_Participants"] == mode]
                piv_mean = sub_sm.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="mean")
                piv_max = sub_sm.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="max")
                piv_n = sub_sm.pivot_table(index="Fenetre_Parsed_sec", columns="Step_sec", values=metrique, aggfunc="count")

                annot = pd.DataFrame("", index=piv_mean.index, columns=piv_mean.columns)
                for r in piv_mean.index:
                    for c in piv_mean.columns:
                        if pd.notna(piv_mean.loc[r, c]):
                            annot.loc[r, c] = f"moy {piv_mean.loc[r, c]:.3f}\nmax {piv_max.loc[r, c]:.2f}\n(n={int(piv_n.loc[r, c])})"

                sns.heatmap(piv_mean, annot=annot, fmt="", cmap="YlGnBu", vmin=vmin_s, vmax=vmax_s, linewidths=0.8, ax=ax)
                ax.set_title(f"Mode : {mode}", fontweight="bold")
                ax.set_xlabel("Pas d'avancement — Step (sec)")
                ax.set_ylabel("Taille de fenêtre (sec)")

            fig.suptitle(
                f"[{onglet} — {sent}] Impact combiné Taille de fenêtre × Step ({metrique}, {label_cal})",
                y=1.03,
                fontweight="bold",
            )
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_07_grille_fenetre_step_{sent}.png", dpi=200, bbox_inches="tight")
            plt.close()

    # 2g. Figure 08 : Comparaison directe PARTIEL vs COMPLET (auto-activée)
    if {"Partiel", "Complet"}.issubset(set(modes_presents)):
        sub_cal["Paire_Fen_Step"] = (
            sub_cal["Fenetre_Parsed_sec"].astype(int).astype(str) + "s | step "
            + sub_cal["Step_sec"].astype(int).astype(str) + "s"
        )
        paires_communes = [
            p for p, g in sub_cal.groupby("Paire_Fen_Step")
            if {"Partiel", "Complet"}.issubset(set(g["Mode_Participants"].unique()))
        ]
        if paires_communes:
            sub_pc = sub_cal[sub_cal["Paire_Fen_Step"].isin(paires_communes)]
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            sns.boxplot(data=sub_pc, x="Paire_Fen_Step", y=metrique, hue="Mode_Participants", showfliers=False, ax=axes[0])
            axes[0].set_title("Par configuration (Fenêtre | Step)", fontweight="bold")
            axes[0].set_xlabel("")
            axes[0].tick_params(axis="x", rotation=15)
            axes[0].get_legend().remove()

            sns.boxplot(data=sub_pc, x="Sentiment", y=metrique, hue="Mode_Participants", order=ordre_sentiments, showfliers=False, ax=axes[1])
            axes[1].set_title("Par sentiment (configs appariées)", fontweight="bold")
            axes[1].set_xlabel("")
            axes[1].legend(title="Mode Participants", bbox_to_anchor=(1.02, 1), loc="upper left")

            fig.suptitle(f"[{onglet}] Effet des participants partiels : Partiel vs Complet ({label_cal})", y=1.02, fontweight="bold")
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_08_partiel_vs_complet.png", dpi=200, bbox_inches="tight")
            plt.close()


# =============================================================================
# 3. ANALYSE DÉDIÉE AU ZÉRO-SHOT (Nb_Blocs_Calibration == 0)
# =============================================================================
def analyser_zero_shot(
    df_brut: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
):
    """Analyse complète des performances maximales et moyennes en Zero-Shot (0 bloc de calibration)."""
    zs = df_brut[df_brut["Nb_Blocs_Calibration"] == 0].copy()
    if zs.empty:
        return

    # 3a. Top modèles Zero-Shot par Sentiment & par Dataset
    cols_zs = [
        "Sentiment", "DS_Label", "Famille_Modele", "Config_Features",
        "Accuracy_pct", "Accuracy_CI_95", "F1_Unifie", "MCC",
        "p_value_brute_Unifie", "p_value_FDR_Unifie", "Significatif_FDR",
    ]
    top_zs = (
        zs.sort_values(metrique, ascending=False)
        .groupby(["Sentiment", "DS_Label"], group_keys=False)
        .head(3)[cols_zs]
        .reset_index(drop=True)
    )
    top_zs.to_excel(writer, sheet_name=f"{onglet}_ZeroShot_Top", index=False)

    recap_zs = zs.groupby(["Famille_Modele", "Sentiment"], as_index=False).agg(
        N=(metrique, "count"),
        MCC_Max=("MCC", "max"),
        MCC_Moy=("MCC", "mean"),
        Acc_Max=("Accuracy_pct", "max"),
        Acc_Moy=("Accuracy_pct", "mean"),
        Nb_Sig_FDR=("Significatif_FDR", "sum"),
    ).round(3)
    recap_zs.to_excel(writer, sheet_name=f"{onglet}_ZeroShot_Recap", index=False)

    # Figure 09a : Performance MAX Zero-Shot par Modèle × Sentiment (MCC & Accuracy)
    piv_mcc_max = zs.pivot_table(index="Famille_Modele", columns="Sentiment", values="MCC", aggfunc="max")
    piv_acc_max = zs.pivot_table(index="Famille_Modele", columns="Sentiment", values="Accuracy_pct", aggfunc="max")
    ordre_f = piv_mcc_max.mean(axis=1).sort_values(ascending=False).index.tolist()
    piv_mcc_max = piv_mcc_max.reindex(ordre_f)
    piv_acc_max = piv_acc_max.reindex(ordre_f)

    annot_zs = pd.DataFrame("", index=ordre_f, columns=piv_mcc_max.columns)
    for r in ordre_f:
        for c in piv_mcc_max.columns:
            m_val, a_val = piv_mcc_max.loc[r, c], piv_acc_max.loc[r, c]
            if pd.notna(m_val):
                annot_zs.loc[r, c] = f"MCC {m_val:.2f}\n({a_val:.1f}%)"

    plt.figure(figsize=(9.5, 5.8))
    sns.heatmap(
        piv_mcc_max, annot=annot_zs, fmt="", cmap="RdYlGn", center=0.0, vmin=-0.10, vmax=max(0.25, piv_mcc_max.values.max()),
        linewidths=0.6, cbar_kws={"label": "MCC max en Zero-Shot"},
    )
    seuil_h = 50.0 if onglet == "Binaire" else 33.3
    plt.title(f"[{onglet}] Performance MAX en Zero-Shot (0 bloc) par Modèle × Sentiment\n(Hasard : MCC = 0.00 / Accuracy = {seuil_h}%)", fontweight="bold")
    plt.ylabel("")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_09a_zeroshot_max_modele_x_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 09b : Performance MAX Zero-Shot par Dataset × Sentiment (barres groupées)
    max_ds_sent = zs.groupby(["DS_Label", "Sentiment"], as_index=False)[metrique].max()
    plt.figure(figsize=(10.5, 5.2))
    ax = sns.barplot(data=max_ds_sent, x="Sentiment", y=metrique, hue="DS_Label")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9.5, fontweight="bold")
    plt.axhline(0, color="red", linestyle="--", alpha=0.6, label="Hasard (MCC = 0)")
    plt.title(f"[{onglet}] {metrique} MAX en Zero-Shot par Sentiment et Dataset", fontweight="bold")
    plt.ylabel(f"{metrique} max (Zero-Shot)")
    plt.xlabel("")
    plt.legend(title="Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_09b_zeroshot_max_par_dataset.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 4. IMPACT DE LA CALIBRATION & RENDEMENT MARGINAL (0 -> 2 vs 2 -> 3)
# =============================================================================
def analyser_calibration(
    df: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
):
    """Courbes d'évolution 0 / 2 / 3 blocs + décomposition du gain marginal (0->2 vs 2->3)."""
    recap_calib = (
        df.groupby(["Sentiment", "Nb_Blocs_Calibration", "Paradigme"])
        .agg(
            N=("MCC", "count"),
            Acc_moy=("Accuracy_pct", "mean"),
            Acc_max=("Accuracy_pct", "max"),
            MCC_moy=("MCC", "mean"),
            MCC_max=("MCC", "max"),
            Pct_Significatif_FDR=("Significatif_FDR", lambda x: 100.0 * x.mean()),
            Temps_moy_sec=("Temps_Execution_sec", "mean"),
        )
        .round(2)
        .reset_index()
    )
    recap_calib.to_excel(writer, sheet_name=f"{onglet}_RecapCalib", index=False)

    calibs = set(df["Nb_Blocs_Calibration"].dropna().unique())
    if len(calibs) < 2:
        return

    # Figure 10 : Impact de la calibration par famille et sentiment
    sentiments = sorted(df["Sentiment"].unique())
    fig, axes = plt.subplots(1, len(sentiments), figsize=(6.8 * len(sentiments), 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    ticks = sorted(calibs)
    labels_t = [{0: "0 (Zero-shot)", 2: "2 blocs", 3: "3 blocs"}.get(t, f"{t} blocs") for t in ticks]

    for ax, sent in zip(axes, sentiments):
        sub = df[df["Sentiment"] == sent]
        best_fam = sub.groupby(["Config_Courte", "Nb_Blocs_Calibration", "Famille_Modele"], as_index=False)[metrique].max()
        sns.lineplot(data=best_fam, x="Nb_Blocs_Calibration", y=metrique, hue="Famille_Modele", marker="o", linewidth=2.4, errorbar="sd", ax=ax)
        ax.set_title(sent, fontweight="bold")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels_t)
        ax.set_xlabel("Calibration")
        ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
        if ax != axes[-1]:
            ax.get_legend().remove()
        else:
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Famille")

    axes[0].set_ylabel(f"{metrique} (meilleure config features)")
    fig.suptitle(f"[{onglet}] Impact de la calibration par famille de modèle", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_10_impact_calibration.png", dpi=200, bbox_inches="tight")
    plt.close()
    
    # Figures 10b : 1 graphique individuel par sentiment (même échelle Y pour comparer)
    y_min = min(-0.15, df[metrique].min() - 0.05)
    y_max = min(1.0, df[metrique].max() + 0.08)

    for sent in sentiments:
        sub = df[df["Sentiment"] == sent]
        best_fam = sub.groupby(
            ["Config_Courte", "Nb_Blocs_Calibration", "Famille_Modele"], as_index=False
        )[metrique].max()

        plt.figure(figsize=(9.5, 5.8))
        sns.lineplot(
            data=best_fam,
            x="Nb_Blocs_Calibration",
            y=metrique,
            hue="Famille_Modele",
            marker="o",
            linewidth=2.5,
            errorbar="sd",
        )
        plt.xticks(ticks, labels_t)
        plt.ylim(y_min, y_max)
        plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
        plt.xlabel("Calibration")
        plt.ylabel(f"{metrique} (meilleure config features)")
        plt.title(f"[{onglet} — {sent}] Impact de la calibration par famille de modèle", fontweight="bold")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Famille")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_10_impact_calibration_{sent}.png", dpi=200, bbox_inches="tight")
        plt.close()

    # Figure 11 : Rendement marginal (0 -> 2 vs 2 -> 3)
    if {0, 2, 3}.issubset(calibs):
        ctx = ["Config_Courte", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele"]
        best = df.groupby(ctx, as_index=False)[metrique].max()
        piv = best.pivot_table(index="Famille_Modele", columns="Nb_Blocs_Calibration", values=metrique, aggfunc="mean")
        piv["Gain_0_a_2"] = piv[2] - piv[0]
        piv["Gain_2_a_3"] = piv[3] - piv[2]
        piv["Gain_Total_0_a_3"] = piv[3] - piv[0]
        piv["Part_Gain_2_a_3_pct"] = np.where(piv["Gain_Total_0_a_3"] > 0, piv["Gain_2_a_3"] / piv["Gain_Total_0_a_3"] * 100.0, np.nan)
        piv = piv.sort_values(3, ascending=False).round(3)
        piv.to_excel(writer, sheet_name=f"{onglet}_Gain_Calib")

        ordre = piv.index.tolist()[::-1]
        g02, g23, p23 = piv.loc[ordre, "Gain_0_a_2"].values, piv.loc[ordre, "Gain_2_a_3"].values, piv.loc[ordre, "Part_Gain_2_a_3_pct"].values
        plt.figure(figsize=(10.8, 5.6))
        y_pos = np.arange(len(ordre))
        plt.barh(y_pos, g02, color="#2563eb", label="Gain 0 → 2 blocs (démarrage)")
        plt.barh(y_pos, g23, left=g02, color="#f59e0b", label="Gain 2 → 3 blocs (rendement marginal)")
        for i, (v1, v2, pct) in enumerate(zip(g02, g23, p23)):
            tot = v1 + v2
            txt = f"+{tot:.3f} (dont {pct:.0f}% sur 2→3)" if pd.notna(pct) else f"+{tot:.3f}"
            plt.text(tot + 0.008, i, txt, va="center", fontsize=9.2, fontweight="bold")
        plt.yticks(y_pos, ordre)
        plt.xlim(0, max(0.55, (g02 + g23).max() * 1.38))
        plt.xlabel(f"Gain moyen en {metrique} (meilleure config features par contexte)")
        plt.title(f"[{onglet}] Rendement marginal de la calibration (0→2 vs 2→3 blocs) par architecture", fontweight="bold")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_11_rendement_marginal_calibration.png", dpi=200, bbox_inches="tight")
        plt.close()


# =============================================================================
# 5. COMPARAISONS STATISTIQUES ENTRE MODÈLES (FRIEDMAN + WILCOXON HOLM)
# =============================================================================
def _evaluer_duels_apparies(piv: pd.DataFrame):
    rangs = piv.rank(axis=1, ascending=False)
    ordre = rangs.mean().sort_values().index.tolist()
    piv, rangs = piv[ordre], rangs[ordre]

    classement = pd.DataFrame({
        "Moyenne": piv.mean(),
        "Mediane": piv.median(),
        "Ecart_Type": piv.std(),
        "Max": piv.max(),
        "Rang_Moyen": rangs.mean(),
        "Pct_1er": (rangs == 1).mean() * 100.0,
        "Pct_Dernier": (rangs == rangs.max(axis=1).values[:, None]).mean() * 100.0,
    }).round(3)

    if len(piv) >= 3 and len(ordre) >= 3:
        _, p_f = friedmanchisquare(*[piv[c].values for c in ordre])
        classement["Friedman_p"] = round(p_f, 6)
    else:
        classement["Friedman_p"] = np.nan

    win_mat = pd.DataFrame(np.nan, index=ordre, columns=ordre)
    p_mat = pd.DataFrame(np.nan, index=ordre, columns=ordre)
    duels = []
    for i, m1 in enumerate(ordre):
        for j, m2 in enumerate(ordre):
            if i == j:
                continue
            win_mat.loc[m1, m2] = (piv[m1] > piv[m2]).mean() * 100.0
            if j > i:
                diff = piv[m1] - piv[m2]
                p_val = 1.0 if np.all(diff == 0) else float(wilcoxon(piv[m1], piv[m2], zero_method="wilcox")[1])
                duels.append({
                    "Modele_A": m1, "Modele_B": m2, "N_paires": len(piv),
                    "Delta_moyen_A_moins_B": diff.mean(),
                    "WinRate_A_pct": (diff > 0).mean() * 100.0,
                    "WinRate_B_pct": (diff < 0).mean() * 100.0,
                    "p_brute": p_val,
                })

    duels_df = pd.DataFrame(duels)
    if not duels_df.empty:
        duels_df["p_Holm"] = correction_holm(duels_df["p_brute"].values)
        duels_df["Significatif"] = duels_df["p_Holm"] < 0.05
        for _, row in duels_df.iterrows():
            p_mat.loc[row["Modele_A"], row["Modele_B"]] = row["p_Holm"]
            p_mat.loc[row["Modele_B"], row["Modele_A"]] = row["p_Holm"]

    return classement, duels_df, win_mat, p_mat


def analyser_comparaisons_modeles(
    df: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """Tests de Friedman + Duels appariés Wilcoxon-Holm (7 familles & 4 modèles tabulaires)."""
    sub_cal = df[df["Nb_Blocs_Calibration"] > 0].copy()
    if sub_cal.empty:
        return

    def _tracer_classement(piv, classement, suffixe):
        ordre = classement.index.tolist()
        long_df = piv.reset_index().melt(id_vars=piv.index.names, value_vars=ordre, var_name="Famille_Modele", value_name=metrique)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
        sns.boxplot(data=long_df, y="Famille_Modele", x=metrique, order=ordre, showfliers=False, ax=ax1, color="#e8eef5")
        sns.stripplot(data=long_df, y="Famille_Modele", x=metrique, order=ordre, ax=ax1, alpha=0.65, size=5.5, color="#1f77b4")
        ax1.axvline(0, color="gray", linestyle="--", alpha=0.6)
        ax1.set_title(f"Distribution ({metrique})", fontweight="bold")
        ax1.set_ylabel("")

        couleurs = sns.color_palette("viridis", n_colors=len(ordre))
        ax2.barh(ordre[::-1], classement["Rang_Moyen"].values[::-1], color=couleurs[::-1])
        for idx, val in enumerate(classement["Rang_Moyen"].values[::-1]):
            ax2.text(val + 0.08, idx, f"{val:.2f}", va="center", fontweight="bold")
        ax2.set_xlim(0, len(ordre) + 0.85)
        ax2.set_xlabel("Rang moyen (1 = meilleur)")
        ax2.set_title("Classement moyen apparié", fontweight="bold")
        fig.suptitle(f"[{onglet}] Comparaison des modèles — {suffixe} ({label_cal}, N={len(piv)})", y=1.02, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_12_classement_{suffixe}.png", dpi=200, bbox_inches="tight")
        plt.close()

    def _tracer_duels(win_mat, p_mat, titre, fichier):
        annot = pd.DataFrame("", index=win_mat.index, columns=win_mat.columns)
        for r in win_mat.index:
            for c in win_mat.columns:
                if r == c:
                    annot.loc[r, c] = "—"
                else:
                    w, p = win_mat.loc[r, c], p_mat.loc[r, c]
                    etoiles = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                    annot.loc[r, c] = f"{w:.0f}%{etoiles}"
        plt.figure(figsize=(10, 7.2))
        sns.heatmap(win_mat, annot=annot, fmt="", cmap="RdYlGn", vmin=0, vmax=100, center=50, linewidths=0.6,
                    cbar_kws={"label": "% de contextes où [Ligne] > [Colonne]"})
        plt.title(f"{titre}\n(* p<0.05, ** p<0.01, *** p<0.001 après correction de Holm)", fontweight="bold")
        plt.xlabel("Modèle battu (colonne)")
        plt.ylabel("Modèle gagnant (ligne)")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(fichier, dpi=200, bbox_inches="tight")
        plt.close()

    # Niveau 1 : 7 familles (meilleure config features par contexte)
    ctx7 = ["Config_Courte", "Sentiment", "Nb_Blocs_Calibration"]
    piv7 = (
        sub_cal.groupby(ctx7 + ["Famille_Modele"], as_index=False)[metrique].max()
        .pivot(index=ctx7, columns="Famille_Modele", values=metrique)
        .dropna()
    )
    if len(piv7) >= 3:
        cl7, duels7, win7, p7 = _evaluer_duels_apparies(piv7)
        cl7.to_excel(writer, sheet_name=f"{onglet}_Rank7_Calib")
        duels7.round(4).to_excel(writer, sheet_name=f"{onglet}_Duels7_Calib", index=False)
        _tracer_classement(piv7, cl7, "7_familles")
        _tracer_duels(win7, p7, f"[{onglet}] Duels des 7 familles ({label_cal}, meilleure config features)", output_dir / f"{onglet}_13a_duels_7familles.png")

    # Niveau 2 : Modèles à features appariés sur chaque Config_Features
    # (Exclut automatiquement une famille si elle n'a tourné que sur 1 seule config, ex: Hybride sur 20+20 uniquement)
    sub_tab = sub_cal[sub_cal["Config_Features"] != "Aucune (Brut)"]
    ctx4 = ["Config_Courte", "Sentiment", "Nb_Blocs_Calibration", "Config_Features"]
    piv_raw = sub_tab.pivot_table(index=ctx4, columns="Famille_Modele", values=metrique, aggfunc="mean")
    if not piv_raw.empty:
        couverture = piv_raw.notna().mean(axis=0)
        cols_ok = couverture[couverture >= 0.5].index.tolist()
        piv4 = piv_raw[cols_ok].dropna()
        if len(piv4) >= 3 and len(cols_ok) >= 2:
            cl4, duels4, win4, p4 = _evaluer_duels_apparies(piv4)
            cl4.to_excel(writer, sheet_name=f"{onglet}_Rank_Tab")
            duels4.round(4).to_excel(writer, sheet_name=f"{onglet}_Duels_Tab", index=False)
            _tracer_classement(piv4, cl4, f"{len(cols_ok)}_tabulaires")
            _tracer_duels(win4, p4, f"[{onglet}] Duels stricts des {len(cols_ok)} modèles à features ({label_cal})", output_dir / f"{onglet}_13b_duels_tabulaires.png")


# =============================================================================
# 6. PARCIMONIE (CONFIG FEATURES) & PARETO TEMPS D'EXÉCUTION
# =============================================================================
def analyser_parcimonie_et_temps(
    df: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """Heatmap Config_Features, Courbe de parcimonie (25 -> 2200 features) et Pareto Temps vs Perf."""
    sub_cal = df[df["Nb_Blocs_Calibration"] > 0].copy()
    if sub_cal.empty:
        return

    # 6a. Heatmap Famille × Config_Features (Calib 3 si présent, sinon Calib max)
    cal_cible = 3 if (sub_cal["Nb_Blocs_Calibration"] == 3).any() else int(sub_cal["Nb_Blocs_Calibration"].max())
    sub_h = sub_cal[(sub_cal["Nb_Blocs_Calibration"] == cal_cible) & (sub_cal["Config_Features"] != "Aucune (Brut)")]
    if not sub_h.empty:
        sentiments = sorted(sub_h["Sentiment"].unique())
        ordre_feats = [
            f for f in [
                "Toutes", "Toutes Physio + 100 fNIRS", "Toutes Physio + 50 fNIRS",
                "Toutes Physio + 30 fNIRS", "20 Physio + 20 fNIRS", "10 Physio + 15 fNIRS",
            ] if f in sub_h["Config_Features"].unique()
        ]
        fig, axes = plt.subplots(1, len(sentiments), figsize=(6.8 * len(sentiments), 5.2), sharey=True, squeeze=False)
        axes = axes[0]
        vmax = sub_h[metrique].max()
        for ax, s in zip(axes, sentiments):
            piv = (
                sub_h[sub_h["Sentiment"] == s]
                .pivot_table(index="Famille_Modele", columns="Config_Features", values=metrique, aggfunc="mean")
                .reindex(columns=ordre_feats)
            )
            sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=vmax, ax=ax)
            ax.set_title(f"{s} (Calib {cal_cible})", fontweight="bold")
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=35)
        fig.suptitle(f"[{onglet}] Effet de la sélection de caractéristiques ({metrique} moyen)", y=1.03, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_14_heatmap_config_features.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 6b. Courbe de parcimonie
    sub_p = sub_cal[sub_cal["Config_Features"] != "Aucune (Brut)"].copy()
    if not sub_p.empty and sub_p["Config_Features"].nunique() >= 2:
        nb_map = sub_p.groupby("Config_Features")[["Physio_Sélectionnés", "fNIRS_Sélectionnés"]].mean().sum(axis=1)
        nominaux = {
            "10 Physio + 15 fNIRS": 25.0, "20 Physio + 20 fNIRS": 40.0,
            "Toutes Physio + 30 fNIRS": 200.0, "Toutes Physio + 50 fNIRS": 220.0,
            "Toutes Physio + 100 fNIRS": 270.0, "Toutes": 2180.0,
        }
        for cfg in sub_p["Config_Features"].unique():
            if cfg not in nb_map or pd.isna(nb_map[cfg]) or nb_map[cfg] == 0:
                nb_map[cfg] = nominaux.get(cfg, np.nan)
        sub_p["Nb_Features_Total"] = sub_p["Config_Features"].map(nb_map)

        recap = sub_p.groupby(["Config_Features", "Nb_Features_Total", "Famille_Modele"], as_index=False).agg(
            Perf_Moy=(metrique, "mean"), Perf_Max=(metrique, "max"), Temps_Moy_sec=("Temps_Execution_sec", "mean"),
        ).sort_values(["Famille_Modele", "Nb_Features_Total"])
        ref_t = recap[recap["Config_Features"] == "Toutes"].set_index("Famille_Modele")["Perf_Moy"]
        recap["Delta_vs_Toutes"] = recap.apply(lambda r: r["Perf_Moy"] - ref_t.get(r["Famille_Modele"], np.nan), axis=1)
        recap.round(3).to_excel(writer, sheet_name=f"{onglet}_Parcimonie", index=False)

        plt.figure(figsize=(10.5, 5.8))
        sns.lineplot(data=recap, x="Nb_Features_Total", y="Perf_Moy", hue="Famille_Modele", marker="o", linewidth=2.5, markersize=8)
        plt.xscale("log")
        xticks_vals = sorted(nb_map.dropna().unique())
        plt.xticks(xticks_vals, [f"{int(round(v))}" for v in xticks_vals], rotation=35, ha="right", fontsize=9.5)
        plt.xlabel("Nombre total de caractéristiques retenues (échelle log)")
        plt.ylabel(f"{metrique} moyen ({label_cal})")
        plt.title(f"[{onglet}] Courbe de parcimonie : Performance selon le nombre de caractéristiques", fontweight="bold")
        plt.legend(title="Modèle", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_15_courbe_parcimonie.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 6c. Pareto Performance vs Temps d'exécution
    sub_t = sub_cal[sub_cal["Nb_Blocs_Calibration"] == cal_cible]
    if not sub_t.empty:
        plt.figure(figsize=(11, 6.2))
        sns.scatterplot(
            data=sub_t, x="Temps_Execution_sec", y=metrique,
            hue="Famille_Modele", style="Sentiment",
            size="Significatif_FDR", sizes={True: 140, False: 45}, alpha=0.85,
        )
        plt.xscale("log")
        plt.title(f"[{onglet}] Compromis Performance vs Temps de calcul (Calib {cal_cible})", fontweight="bold")
        plt.xlabel("Temps d'exécution (secondes, échelle log)")
        plt.ylabel(metrique)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_16_pareto_temps_perf.png", dpi=200, bbox_inches="tight")
        plt.close()


# =============================================================================
# 7. DIAGNOSTICS D'ERREURS (3 CLASSES & BIAIS DE SEUIL BINAIRE) + AUDIT FDR/IC95
# =============================================================================
def _parse_matrice_confusion_3x3(s: str) -> pd.Series:
    nums = [int(x) for x in re.findall(r"\d+", str(s))]
    if len(nums) != 12:
        return pd.Series(dtype=float)
    m = np.array([[nums[1], nums[2], nums[3]], [nums[5], nums[6], nums[7]], [nums[9], nums[10], nums[11]]], dtype=float)
    tot = m.sum()
    if tot == 0:
        return pd.Series(dtype=float)
    exact = np.trace(m) / tot * 100.0
    err_adj = (m[0, 1] + m[1, 0] + m[1, 2] + m[2, 1]) / tot * 100.0
    err_ext = (m[0, 2] + m[2, 0]) / tot * 100.0
    part_ext = (err_ext / (err_adj + err_ext) * 100.0) if (err_adj + err_ext) > 0 else 0.0
    rec = [m[k, k] / m[k].sum() * 100.0 if m[k].sum() > 0 else np.nan for k in range(3)]
    return pd.Series({
        "Exact_pct": exact, "Err_Adjacente_pct": err_adj, "Err_Extreme_0_2_pct": err_ext,
        "Part_Err_Extreme_pct": part_ext, "Rappel_C0_pct": rec[0], "Rappel_C1_pct": rec[1], "Rappel_C2_pct": rec[2],
        "CM_00": m[0, 0], "CM_01": m[0, 1], "CM_02": m[0, 2],
        "CM_10": m[1, 0], "CM_11": m[1, 1], "CM_12": m[1, 2],
        "CM_20": m[2, 0], "CM_21": m[2, 1], "CM_22": m[2, 2],
    })


def analyser_erreurs_et_audit(
    df: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str = "Calib 2 & 3",
):
    """Matrices de confusion 3 classes (Conteneur), biais Sens/Spéc & AUC/MCC (Binaire), Audit FDR & IC 95%."""
    cal = df[df["Nb_Blocs_Calibration"] > 0].copy()
    if cal.empty:
        return

    # 7a. Conteneur : Anatomie des erreurs 3 classes
    if "Matrice_Confusion" in cal.columns:
        sub3 = cal[cal["Nb_Blocs_Calibration"] == 3].copy()
        if sub3.empty:
            sub3 = cal.copy()
        parsed = sub3["Matrice_Confusion"].apply(_parse_matrice_confusion_3x3)
        sub3 = pd.concat([sub3, parsed], axis=1).dropna(subset=["Exact_pct"])
        if not sub3.empty:
            cols_cm = ["Exact_pct", "Err_Adjacente_pct", "Err_Extreme_0_2_pct", "Part_Err_Extreme_pct", "Rappel_C0_pct", "Rappel_C1_pct", "Rappel_C2_pct"]
            recap_fam = sub3.groupby("Famille_Modele")[cols_cm].mean().sort_values("Exact_pct", ascending=False).round(1)
            sub_top = sub3[sub3["Famille_Modele"].isin(["Random Forest", "XGBoost", "DL NARX"])]
            if sub_top.empty:
                sub_top = sub3
            recap_sent = sub_top.groupby("Sentiment")[cols_cm].mean().round(1)
            recap_fam.to_excel(writer, sheet_name=f"{onglet}_CM_Famille")
            recap_sent.to_excel(writer, sheet_name=f"{onglet}_CM_Sentiment")

            # 17a : Décomposition Exact / Adjacente / Extrême
            df_p = recap_sent[["Exact_pct", "Err_Adjacente_pct", "Err_Extreme_0_2_pct"]].copy()
            df_p.columns = ["Exact", "Erreur adjacente (0↔1, 1↔2)", "Erreur extrême (0↔2)"]
            ax = df_p.plot(kind="bar", stacked=True, figsize=(9.5, 5.4), color=["#16a34a", "#f59e0b", "#dc2626"], width=0.58)
            for c in ax.containers:
                ax.bar_label(c, fmt="%.1f%%", label_type="center", color="white", fontweight="bold", fontsize=10)
            plt.title(f"[{onglet}] Décomposition des erreurs ordinales par Sentiment (Calib 3, RF/XGB/NARX)", fontweight="bold")
            plt.ylabel("Part des prédictions (%)")
            plt.xlabel("")
            plt.xticks(rotation=0)
            plt.ylim(0, 105)
            plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_17a_erreurs_ordinales_sentiment.png", dpi=200, bbox_inches="tight")
            plt.close()

            # 17b : Matrices de confusion moyennes normalisées
            sentiments = sorted(sub_top["Sentiment"].unique())
            fig, axes = plt.subplots(1, len(sentiments), figsize=(5.2 * len(sentiments) + 1.2, 4.8), squeeze=False)
            axes = axes[0]
            for idx, (ax, sent) in enumerate(zip(axes, sentiments)):
                grp = sub_top[sub_top["Sentiment"] == sent]
                cm_sum = np.array([
                    [grp["CM_00"].sum(), grp["CM_01"].sum(), grp["CM_02"].sum()],
                    [grp["CM_10"].sum(), grp["CM_11"].sum(), grp["CM_12"].sum()],
                    [grp["CM_20"].sum(), grp["CM_21"].sum(), grp["CM_22"].sum()],
                ], dtype=float)
                rs = cm_sum.sum(axis=1, keepdims=True)
                cm_pct = np.divide(cm_sum, rs, out=np.zeros_like(cm_sum), where=rs > 0) * 100.0
                sns.heatmap(
                    cm_pct, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=85,
                    xticklabels=["Prédit 0", "Prédit 1", "Prédit 2"], yticklabels=["Vrai 0", "Vrai 1", "Vrai 2"],
                    linewidths=0.8, ax=ax, cbar=(idx == len(sentiments) - 1),
                    cbar_kws={"label": "Part de la vraie classe (%)"} if idx == len(sentiments) - 1 else None,
                )
                ax.set_title(f"{sent}\n(Err. extrême = {recap_sent.loc[sent, 'Err_Extreme_0_2_pct']:.1f}%)", fontweight="bold")
            fig.suptitle(f"[{onglet}] Matrices de confusion moyennes normalisées (Calib 3, RF + XGBoost + DL NARX)", fontweight="bold", y=1.04)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_17b_matrices_confusion_3classes.png", dpi=200, bbox_inches="tight")
            plt.close()

            # 17c : Rappel par classe
            rec_df = recap_sent[["Rappel_C0_pct", "Rappel_C1_pct", "Rappel_C2_pct"]].copy()
            rec_df.columns = ["Classe 0 (Bas)", "Classe 1 (Moyen)", "Classe 2 (Haut)"]
            ax = rec_df.plot(kind="bar", figsize=(9.5, 5.2), color=["#3b82f6", "#a855f7", "#10b981"], width=0.68)
            for c in ax.containers:
                ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=9.5, fontweight="bold")
            plt.axhline(33.3, color="red", linestyle="--", alpha=0.6, label="Hasard (33.3 %)")
            plt.title(f"[{onglet}] Rappel par classe (détection d'effondrement de classe, Calib 3)", fontweight="bold")
            plt.ylabel("Rappel (%)")
            plt.xlabel("")
            plt.xticks(rotation=0)
            plt.ylim(0, 95)
            plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_17c_rappel_par_classe.png", dpi=200, bbox_inches="tight")
            plt.close()

    # 7b. Binaire : Diagnostic Sensibilité / Spécificité & AUC vs MCC
    if {"VN", "FP", "FN", "VP", "AUC_ROC"}.issubset(set(cal.columns)):
        sub_b = cal.copy()
        sub_b["Sensibilite_pct"] = sub_b["VP"] / (sub_b["VP"] + sub_b["FN"]).replace(0, np.nan) * 100.0
        sub_b["Specificite_pct"] = sub_b["VN"] / (sub_b["VN"] + sub_b["FP"]).replace(0, np.nan) * 100.0
        sub_b["Taux_Pred_C1_pct"] = (sub_b["VP"] + sub_b["FP"]) / (sub_b["VP"] + sub_b["FP"] + sub_b["VN"] + sub_b["FN"]).replace(0, np.nan) * 100.0
        sub_b["Desequilibre_Seuil_pct"] = (sub_b["Sensibilite_pct"] - sub_b["Specificite_pct"]).abs()

        sub_b.groupby(["Famille_Modele", "Sentiment"])[
            ["Accuracy_pct", "MCC", "AUC_ROC", "Sensibilite_pct", "Specificite_pct", "Taux_Pred_C1_pct", "Desequilibre_Seuil_pct"]
        ].mean().round(2).reset_index().to_excel(writer, sheet_name=f"{onglet}_Biais_Seuil", index=False)

        plt.figure(figsize=(9.5, 6.8))
        sns.scatterplot(data=sub_b, x="Specificite_pct", y="Sensibilite_pct", hue="Famille_Modele", style="Sentiment", s=75, alpha=0.82)
        plt.plot([0, 100], [0, 100], color="gray", linestyle="--", alpha=0.7, label="Équilibre parfait (Sens = Spéc)")
        plt.axvline(50, color="#cbd5e1", linestyle=":", alpha=0.8)
        plt.axhline(50, color="#cbd5e1", linestyle=":", alpha=0.8)
        plt.xlim(-2, 102)
        plt.ylim(-2, 102)
        plt.xlabel("Spécificité — Rappel Classe 0 (%)")
        plt.ylabel("Sensibilité — Rappel Classe 1 (%)")
        plt.title(f"[{onglet}] Sensibilité vs Spécificité ({label_cal})\n(Coins extrêmes = effondrement sur une classe)", fontweight="bold")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_18a_sensibilite_vs_specificite.png", dpi=200, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(9.5, 6.2))
        sns.scatterplot(data=sub_b, x="AUC_ROC", y="MCC", hue="Famille_Modele", style="Sentiment", s=80, alpha=0.85)
        x_ref = np.linspace(0.5, 0.95, 50)
        plt.plot(x_ref, 2 * x_ref - 1, color="gray", linestyle="--", alpha=0.7, label="Référence théorique (MCC ≈ 2·AUC − 1)")
        plt.axvline(0.5, color="red", linestyle=":", alpha=0.5)
        plt.axhline(0.0, color="red", linestyle=":", alpha=0.5)
        plt.xlabel("AUC-ROC (pouvoir discriminant indépendant du seuil)")
        plt.ylabel("MCC (performance au seuil de décision)")
        plt.title(f"[{onglet}] Pouvoir discriminant (AUC) vs Décision (MCC) — {label_cal}", fontweight="bold")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_18b_auc_vs_mcc.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 7c. Audit FDR & Largeur des IC 95 %
    cal["Largeur_IC95_pts"] = cal["CI_High"] - cal["CI_Low"]
    lignes_fdr = []
    for q, idx in cal.groupby("Sentiment").groups.items():
        p_b = cal.loc[idx, "p_value_brute_Unifie"].values
        fdr_cal = benjamini_hochberg(p_b)
        sub_q = cal.loc[idx]
        lignes_fdr.append({
            "Sentiment": q,
            "N_Runs_Calibres": len(sub_q),
            "FDR_Taille_Famille_Originale": int(sub_q["FDR_Taille_Famille"].max()) if "FDR_Taille_Famille" in sub_q else np.nan,
            "Nb_Sig_pBrute_0.05": int(((sub_q["p_value_brute_Unifie"] < 0.05) & (sub_q["MCC"] > 0)).sum()),
            "Nb_Sig_FDR_Original": int(((sub_q["p_value_FDR_Unifie"] < 0.05) & (sub_q["MCC"] > 0)).sum()),
            "Nb_Sig_FDR_CalibSeul": int(((fdr_cal < 0.05) & (sub_q["MCC"].values > 0)).sum()),
        })
    pd.DataFrame(lignes_fdr).to_excel(writer, sheet_name=f"{onglet}_Audit_FDR", index=False)
    cal.groupby(["Famille_Modele", "DS_Label"])["Largeur_IC95_pts"].agg(["count", "mean", "median", "std"]).round(2).to_excel(
        writer, sheet_name=f"{onglet}_Largeur_IC95"
    )

    plt.figure(figsize=(9.5, 5.8))
    sns.scatterplot(data=cal, x="p_value_brute_Unifie", y="p_value_FDR_Unifie", hue="Sentiment", style="Nb_Blocs_Calibration", s=70, alpha=0.8)
    plt.axvline(0.05, color="red", linestyle="--", alpha=0.6, label="Seuil α = 0.05")
    plt.axhline(0.05, color="red", linestyle="--", alpha=0.6)
    plt.xlim(-0.02, 0.50)
    plt.ylim(-0.02, 0.60)
    plt.xlabel("p-value brute (avant correction)")
    plt.ylabel("p-value FDR (après correction)")
    plt.title(f"[{onglet}] Impact de la correction FDR ({label_cal})", fontweight="bold")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_19a_audit_fdr_sensibilite.png", dpi=200, bbox_inches="tight")
    plt.close()

    ordre_f = cal.groupby("Famille_Modele")["Largeur_IC95_pts"].mean().sort_values().index.tolist()
    ordre_ds_ic = (
        cal[["DS_Label", "Fenetre_Parsed_sec", "Step_sec", "Mode_Participants"]]
        .drop_duplicates()
        .sort_values(["Fenetre_Parsed_sec", "Step_sec", "Mode_Participants"])["DS_Label"]
        .tolist()
    )
    plt.figure(figsize=(11.5, 6.0))
    sns.boxplot(data=cal, y="Famille_Modele", x="Largeur_IC95_pts", hue="DS_Label", order=ordre_f, hue_order=ordre_ds_ic, showfliers=False)
    plt.xlabel("Largeur de l'intervalle de confiance à 95 % (points d'accuracy)")
    plt.ylabel("")
    plt.title(f"[{onglet}] Stabilité inter-participants : Largeur des IC 95 % par Dataset ({label_cal})", fontweight="bold")
    plt.legend(title="Dataset (Fenêtre | Step | Mode)", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_19b_largeur_IC95_stabilite.png", dpi=200, bbox_inches="tight")
    plt.close()




# =============================================================================
# 7b. COMPARAISON INTER-MODES : BINAIRE vs CONTENEUR (PERFORMANCES)
# =============================================================================
def comparer_performances_binaire_vs_conteneur(
    dfs_par_onglet: dict[str, pd.DataFrame],
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """Compare les performances (MCC, F1) entre Binaire (2 classes) et Conteneur (3 classes) sur leurs datasets communs."""
    if not {"Binaire", "Conteneur"}.issubset(set(dfs_par_onglet.keys())):
        return

    df_b = dfs_par_onglet["Binaire"]
    df_c = dfs_par_onglet["Conteneur"]
    ds_communs = sorted(set(df_b["DS_Label"].unique()) & set(df_c["DS_Label"].unique()))
    if not ds_communs:
        return

    sb = df_b[(df_b["DS_Label"].isin(ds_communs)) & (df_b["Nb_Blocs_Calibration"] > 0)].copy()
    sc = df_c[(df_c["DS_Label"].isin(ds_communs)) & (df_c["Nb_Blocs_Calibration"] > 0)].copy()
    if sb.empty or sc.empty:
        return

    sb["Mode"] = "Binaire (2 classes)"
    sc["Mode"] = "Conteneur (3 classes)"
    comb = pd.concat([sb, sc], ignore_index=True)

    # Meilleure config features par (Mode, DS_Label, Sentiment, Calibration, Famille)
    ctx = ["Mode", "DS_Label", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele"]
    best = comb.groupby(ctx, as_index=False)[metrique].max()

    piv_fam = best.pivot_table(index="Famille_Modele", columns="Mode", values=metrique, aggfunc="mean")
    piv_fam = piv_fam.reindex(piv_fam.mean(axis=1).sort_values(ascending=False).index)
    piv_fam["Delta_Bin_moins_Con"] = piv_fam["Binaire (2 classes)"] - piv_fam["Conteneur (3 classes)"]
    piv_fam.round(3).to_excel(writer, sheet_name="Bin_vs_Con_PerfFam")

    piv_sent = best.pivot_table(index="Sentiment", columns="Mode", values=metrique, aggfunc="mean")
    piv_sent["Delta_Bin_moins_Con"] = piv_sent["Binaire (2 classes)"] - piv_sent["Conteneur (3 classes)"]
    piv_sent.round(3).to_excel(writer, sheet_name="Bin_vs_Con_PerfSent")

    # Figure 20a : Barres groupées par Famille (Binaire vs Conteneur)
    plt.figure(figsize=(11, 5.5))
    ax = sns.barplot(
        data=best, x="Famille_Modele", y=metrique, hue="Mode",
        order=piv_fam.index.tolist(), errorbar="sd", capsize=0.05,
        palette=["#2563eb", "#ea580c"],
    )
    plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
    plt.title(f"Comparaison Binaire vs Conteneur par Architecture ({label_cal}, datasets communs)", fontweight="bold")
    plt.ylabel(f"{metrique} moyen (± SD)")
    plt.xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Mode", loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "Comparaison_20a_perf_Bin_vs_Con_par_modele.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 20b : Barres groupées par Sentiment (Binaire vs Conteneur)
    plt.figure(figsize=(9.5, 5.2))
    ax = sns.barplot(
        data=best, x="Sentiment", y=metrique, hue="Mode",
        errorbar=("ci", 95), capsize=0.06, palette=["#2563eb", "#ea580c"],
    )
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", label_type="center", color="white", fontweight="bold", fontsize=10)
    plt.axhline(0, color="gray", linestyle="--", alpha=0.6)
    plt.title(f"Comparaison Binaire vs Conteneur par Sentiment ({label_cal}, datasets communs)", fontweight="bold")
    plt.ylabel(f"{metrique} moyen (IC 95%)")
    plt.xlabel("")
    plt.legend(title="Mode", loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "Comparaison_20b_perf_Bin_vs_Con_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()




# =============================================================================
# 7c. COMPARAISON ENTRE GROUPES (TOUS vs CONTRÔLE vs STRESS — NON OPTIMISÉS)
# =============================================================================
def analyser_comparaison_groupes(
    df_brut: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """
    Compare les performances entre groupes de participants (Tous vs Contrôle vs Stress)
    STRICTEMENT sur les modèles NON optimisés (~Est_Optimise) et sur des paires exactes
    (même Base_DS, Sentiment, Calibration, Famille_Modele, Config_Features).
    """
    df_no = df_brut[(~df_brut["Est_Optimise"]) & (df_brut["Nb_Blocs_Calibration"] > 0)].copy()
    if df_no.empty:
        return

    groupes_presents = [g for g in ORDRE_GROUPES if g in df_no["Groupe_Normalise"].unique()]
    autres_g = sorted(set(df_no["Groupe_Normalise"].unique()) - set(groupes_presents))
    groupes_presents.extend(autres_g)
    if len(groupes_presents) < 2:
        return

    # Restreindre aux niveaux de calibration partagés par au moins 2 groupes (ex: Calib 3)
    cal_par_g = df_no.groupby("Nb_Blocs_Calibration")["Groupe_Normalise"].nunique()
    calibs_communes = sorted(cal_par_g[cal_par_g >= 2].index.tolist())
    if not calibs_communes:
        return

    df_g = df_no[df_no["Nb_Blocs_Calibration"].isin(calibs_communes)].copy()
    lbl_cal_g = ", ".join(f"C{int(c)}" for c in calibs_communes)
    cles_app = ["Base_DS", "DS_Label", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele", "Config_Features"]

    piv_all = df_g.pivot_table(index=cles_app, columns="Groupe_Normalise", values=metrique, aggfunc="mean")
    cols_ok = [g for g in groupes_presents if g in piv_all.columns]
    piv_strict = piv_all[cols_ok].dropna()

    # Si 'Tous' n'a aucune config commune exacte avec Stress/Contrôle, comparer Contrôle vs Stress
    if len(piv_strict) < 3 and {"Contrôle", "Stress"}.issubset(set(cols_ok)):
        cols_ok = ["Contrôle", "Stress"]
        piv_strict = piv_all[cols_ok].dropna()
    if len(piv_strict) < 2:
        return

    sous_dir = output_dir / "comparaison_groupes"
    sous_dir.mkdir(parents=True, exist_ok=True)
    pal_g = {g: PALETTE_GROUPES.get(g, "#64748b") for g in cols_ok}

    print(
        f"[{onglet}] Comparaison Groupes ({' vs '.join(cols_ok)}) — "
        f"{len(piv_strict)} configs exactement appariées ({lbl_cal_g}, modèles non optimisés uniquement)"
    )

    # Reconstruire le DataFrame long strictement apparié (avec Accuracy et Significatif)
    idx_strict = piv_strict.index
    df_app = df_g.set_index(cles_app).loc[idx_strict].reset_index()
    df_app = df_app[df_app["Groupe_Normalise"].isin(cols_ok)].copy()

    # 1. Tableau récapitulatif par Sentiment × Groupe
    recap_grp = (
        df_app.groupby(["Sentiment", "Groupe_Normalise"], as_index=False)
        .agg(
            N=(metrique, "count"),
            MCC_Moy=("MCC", "mean"),
            MCC_SD=("MCC", "std"),
            MCC_Med=("MCC", "median"),
            MCC_Max=("MCC", "max"),
            Acc_Moy_pct=("Accuracy_pct", "mean"),
            Acc_Max_pct=("Accuracy_pct", "max"),
            Pct_Sig_FDR=("Significatif_FDR", lambda x: 100.0 * x.mean()),
        )
        .round(3)
    )
    recap_grp.to_excel(writer, sheet_name=f"{onglet}_Grp_Recap", index=False)
    
    # 1b. Tableau récapitulatif GLOBAL par Groupe (tous sentiments & datasets confondus)
    recap_grp_global = (
        df_app.groupby("Groupe_Normalise", as_index=False)
        .agg(
            N=(metrique, "count"),
            MCC_Moy=("MCC", "mean"),
            MCC_SD=("MCC", "std"),
            MCC_Med=("MCC", "median"),
            MCC_Max=("MCC", "max"),
            Acc_Moy_pct=("Accuracy_pct", "mean"),
            Acc_Max_pct=("Accuracy_pct", "max"),
            F1_Moy=("F1_Unifie", "mean"),
            Pct_Sig_FDR=("Significatif_FDR", lambda x: 100.0 * x.mean()),
        )
        .set_index("Groupe_Normalise")
        .reindex(cols_ok)
        .reset_index()
        .round(3)
    )
    recap_grp_global.to_excel(writer, sheet_name=f"{onglet}_Grp_Global", index=False)

    # 1c. Tableau GLOBAL Dataset × Groupe (tous sentiments confondus)
    piv_ds_glob = (
        df_app.groupby(["DS_Label", "Groupe_Normalise"], as_index=False)[metrique]
        .mean()
        .pivot(index="DS_Label", columns="Groupe_Normalise", values=metrique)
        .reindex(columns=cols_ok)
        .round(3)
    )
    if {"Stress", "Contrôle"}.issubset(set(cols_ok)):
        piv_ds_glob["Delta_Stress_moins_Ctrl"] = (piv_ds_glob["Stress"] - piv_ds_glob["Contrôle"]).round(3)
    piv_ds_glob.reset_index().to_excel(writer, sheet_name=f"{onglet}_Grp_DS_Glob", index=False)

    # Figure G00 : Comparaison GLOBALE des groupes (tous sentiments & datasets confondus)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    sns.barplot(
        data=df_app, x="Groupe_Normalise", y=metrique,
        order=cols_ok, palette=pal_g, errorbar=("ci", 95), capsize=0.08, ax=ax1,
    )
    for c in ax1.containers:
        ax1.bar_label(c, fmt="%.3f", padding=4, fontweight="bold", fontsize=10)
    ax1.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax1.set_title(f"{metrique} moyen global (IC 95 %)", fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel(f"{metrique} moyen")

    sns.boxplot(
        data=df_app, x="Groupe_Normalise", y=metrique,
        order=cols_ok, palette=pal_g, showfliers=False, width=0.52, ax=ax2,
    )
    sns.stripplot(
        data=df_app, x="Groupe_Normalise", y=metrique,
        order=cols_ok, color="#0f172a", alpha=0.35, size=3.8, jitter=0.18, ax=ax2,
    )
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax2.set_title("Distribution globale (tous sentiments & datasets)", fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_ylabel(metrique)

    fig.suptitle(
        f"[{onglet}] Comparaison GLOBALE des performances par Groupe ({' vs '.join(cols_ok)})\n"
        f"({lbl_cal_g} | Modèles non optimisés | N={len(piv_strict)} configs appariées)",
        fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G00_perf_groupes_global.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure G03b : Comparaison GLOBALE entre Datasets par Groupe (tous sentiments confondus)
    ordre_ds_g = (
        df_app.groupby("DS_Label")[metrique].mean().sort_values(ascending=False).index.tolist()
    )
    if len(ordre_ds_g) >= 2:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(max(14.5, 2.2 * len(ordre_ds_g) + 7.0), 5.6),
            gridspec_kw={"width_ratios": [1.45, 1.0]},
        )
        sns.barplot(
            data=df_app, x="DS_Label", y=metrique, hue="Groupe_Normalise",
            order=ordre_ds_g, hue_order=cols_ok, palette=pal_g,
            errorbar=("ci", 95), capsize=0.05, ax=ax1,
        )
        for c in ax1.containers:
            ax1.bar_label(c, fmt="%.2f", label_type="center", color="white", fontweight="bold", fontsize=8.8)
        ax1.axhline(0, color="gray", linestyle="--", alpha=0.6)
        ax1.set_title(f"{metrique} moyen par Dataset et Groupe (IC 95 %)", fontweight="bold")
        ax1.set_xlabel("")
        ax1.set_ylabel(f"{metrique} moyen")
        ax1.tick_params(axis="x", rotation=18)
        ax1.legend(title="Groupe", loc="upper right")

        sns.heatmap(
            piv_ds_glob.loc[ordre_ds_g, cols_ok], annot=True, fmt=".3f", cmap="YlGnBu",
            linewidths=0.6, ax=ax2, cbar_kws={"label": f"{metrique} moyen"},
        )
        ax2.set_title("Synthèse Dataset × Groupe (tous sentiments)", fontweight="bold")
        ax2.set_xlabel("")
        ax2.set_ylabel("")

        fig.suptitle(
            f"[{onglet}] Comparaison des Groupes entre Datasets ({lbl_cal_g} | Non optimisés)",
            fontweight="bold", y=1.03,
        )
        plt.tight_layout()
        plt.savefig(sous_dir / f"{onglet}_G03b_perf_groupes_entre_datasets_global.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 2. Pivot Modèle × Groupe (par Sentiment) et Dataset × Groupe (par Sentiment)
    piv_mod = (
        df_app.groupby(["Sentiment", "Famille_Modele", "Groupe_Normalise"], as_index=False)[metrique]
        .mean()
        .pivot(index=["Sentiment", "Famille_Modele"], columns="Groupe_Normalise", values=metrique)
        .reindex(columns=cols_ok)
        .round(3)
    )
    if {"Stress", "Contrôle"}.issubset(set(cols_ok)):
        piv_mod["Delta_Stress_moins_Ctrl"] = (piv_mod["Stress"] - piv_mod["Contrôle"]).round(3)
    piv_mod.reset_index().to_excel(writer, sheet_name=f"{onglet}_Grp_ParMod", index=False)

    piv_ds = (
        df_app.groupby(["Sentiment", "DS_Label", "Groupe_Normalise"], as_index=False)[metrique]
        .mean()
        .pivot(index=["Sentiment", "DS_Label"], columns="Groupe_Normalise", values=metrique)
        .reindex(columns=cols_ok)
        .round(3)
    )
    if {"Stress", "Contrôle"}.issubset(set(cols_ok)):
        piv_ds["Delta_Stress_moins_Ctrl"] = (piv_ds["Stress"] - piv_ds["Contrôle"]).round(3)
    piv_ds.reset_index().to_excel(writer, sheet_name=f"{onglet}_Grp_ParDS", index=False)

    # 3. Tests de Wilcoxon appariés (Global, par Sentiment, par Modèle) sur toutes paires de groupes
    tests_rows = []
    paires_g = []
    if {"Stress", "Contrôle"}.issubset(set(piv_all.columns)):
        paires_g.append(("Stress", "Contrôle"))
    if {"Stress", "Tous"}.issubset(set(piv_all.columns)):
        paires_g.append(("Stress", "Tous"))
    if {"Contrôle", "Tous"}.issubset(set(piv_all.columns)):
        paires_g.append(("Contrôle", "Tous"))

    for g_a, g_b in paires_g:
        res_glob = _wilcoxon_sur_paires(piv_all, g_a, g_b, {
            "Perimetre": "Global", "Sous_Perimetre": "Tous",
            "Groupe_A": g_a, "Groupe_B": g_b,
        })
        if res_glob:
            tests_rows.append(res_glob)

        for sent in sorted(piv_all.index.get_level_values("Sentiment").unique()):
            sub_s = piv_all.xs(sent, level="Sentiment")
            res_s = _wilcoxon_sur_paires(sub_s, g_a, g_b, {
                "Perimetre": "Sentiment", "Sous_Perimetre": sent,
                "Groupe_A": g_a, "Groupe_B": g_b,
            })
            if res_s:
                tests_rows.append(res_s)

        for fam in sorted(piv_all.index.get_level_values("Famille_Modele").unique()):
            sub_f = piv_all.xs(fam, level="Famille_Modele")
            res_f = _wilcoxon_sur_paires(sub_f, g_a, g_b, {
                "Perimetre": "Modèle", "Sous_Perimetre": fam,
                "Groupe_A": g_a, "Groupe_B": g_b,
            })
            if res_f:
                tests_rows.append(res_f)

    df_tests = pd.DataFrame(tests_rows)
    if not df_tests.empty:
        df_tests["p_Holm"] = np.nan
        for perim, idx_p in df_tests.groupby("Perimetre").groups.items():
            df_tests.loc[idx_p, "p_Holm"] = correction_holm(df_tests.loc[idx_p, "Wilcoxon_p"].values)
        df_tests["Sig_Holm_0.05"] = df_tests["p_Holm"] < 0.05
        df_tests.to_excel(writer, sheet_name=f"{onglet}_Grp_Tests", index=False)

    ordre_sent = sorted(df_app["Sentiment"].unique())
    ordre_fam = (
        df_app.groupby("Famille_Modele")[metrique].mean().sort_values(ascending=False).index.tolist()
    )

    # Figure G01 : Comparaison globale par Sentiment (Barplot IC 95 % + Boxplot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    sns.barplot(
        data=df_app, x="Sentiment", y=metrique, hue="Groupe_Normalise",
        order=ordre_sent, hue_order=cols_ok, palette=pal_g,
        errorbar=("ci", 95), capsize=0.05, ax=ax1,
    )
    for c in ax1.containers:
        ax1.bar_label(c, fmt="%.2f", label_type="center", color="white", fontweight="bold", fontsize=9.5)
    ax1.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax1.set_title(f"{metrique} moyen (IC 95 %)", fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel(f"{metrique} moyen")
    ax1.get_legend().remove()

    sns.boxplot(
        data=df_app, x="Sentiment", y=metrique, hue="Groupe_Normalise",
        order=ordre_sent, hue_order=cols_ok, palette=pal_g,
        showfliers=False, ax=ax2,
    )
    sns.stripplot(
        data=df_app, x="Sentiment", y=metrique, hue="Groupe_Normalise",
        order=ordre_sent, hue_order=cols_ok, dodge=True,
        alpha=0.35, legend=False, palette="dark:black", size=3.5, ax=ax2,
    )
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax2.set_title("Distribution des runs appariés", fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_ylabel(metrique)
    ax2.legend(title="Groupe", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle(
        f"[{onglet}] Comparaison des performances par Groupe ({' vs '.join(cols_ok)})\n"
        f"(Configs exactement appariées | {lbl_cal_g} | Modèles non optimisés uniquement, N={len(piv_strict)})",
        fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G01_perf_groupes_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure G02 : Performance par Modèle × Groupe (1 panneau par Sentiment)
    fig, axes = plt.subplots(1, len(ordre_sent), figsize=(6.6 * len(ordre_sent), 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, sent in zip(axes, ordre_sent):
        sub_s = df_app[df_app["Sentiment"] == sent]
        sns.barplot(
            data=sub_s, x="Famille_Modele", y=metrique, hue="Groupe_Normalise",
            order=ordre_fam, hue_order=cols_ok, palette=pal_g,
            errorbar="sd", capsize=0.04, ax=ax,
        )
        ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
        ax.set_title(sent, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=22)
        if ax != axes[-1]:
            ax.get_legend().remove()
        else:
            ax.legend(title="Groupe", bbox_to_anchor=(1.02, 1), loc="upper left")
    axes[0].set_ylabel(f"{metrique} moyen (± SD)")
    fig.suptitle(
        f"[{onglet}] Performance par Architecture et Groupe ({lbl_cal_g} | Non optimisés, configs appariées)",
        fontweight="bold", y=1.03,
    )
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G02_perf_groupes_par_modele.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure G03 : Heatmap Dataset × Groupe (1 panneau par Sentiment)
    fig, axes = plt.subplots(1, len(ordre_sent), figsize=(5.8 * len(ordre_sent) + 1.5, max(4.2, 0.72 * df_app["DS_Label"].nunique() + 2.2)), sharey=True, squeeze=False)
    axes = axes[0]
    vmin_d = df_app.groupby(["Sentiment", "DS_Label", "Groupe_Normalise"])[metrique].mean().min()
    vmax_d = df_app.groupby(["Sentiment", "DS_Label", "Groupe_Normalise"])[metrique].mean().max()
    for idx, (ax, sent) in enumerate(zip(axes, ordre_sent)):
        sub_s = df_app[df_app["Sentiment"] == sent]
        piv_s = sub_s.pivot_table(index="DS_Label", columns="Groupe_Normalise", values=metrique, aggfunc="mean").reindex(columns=cols_ok)
        sns.heatmap(
            piv_s, annot=True, fmt=".3f", cmap="YlGnBu", vmin=vmin_d, vmax=vmax_d,
            linewidths=0.6, ax=ax, cbar=(idx == len(ordre_sent) - 1),
            cbar_kws={"label": f"{metrique} moyen"} if idx == len(ordre_sent) - 1 else None,
        )
        ax.set_title(sent, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(f"[{onglet}] Performance par Dataset et Groupe ({lbl_cal_g} | Non optimisés)", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G03_perf_groupes_par_dataset.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure G04 : Focus direct Stress vs Contrôle (Δ MCC = Stress − Contrôle) sur TOUTES leurs paires communes
    if {"Stress", "Contrôle"}.issubset(set(piv_all.columns)):
        piv_sc = piv_all[["Stress", "Contrôle"]].dropna().copy()
        if len(piv_sc) >= 2:
            piv_sc["Delta"] = piv_sc["Stress"] - piv_sc["Contrôle"]
            df_sc = piv_sc.reset_index()

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
            s_ord = sorted(df_sc["Sentiment"].unique())
            means_s = [df_sc[df_sc["Sentiment"] == s]["Delta"].mean() for s in s_ord]
            cols_s = ["#dc2626" if v >= 0 else "#16a34a" for v in means_s]
            bars = ax1.bar(s_ord, means_s, color=cols_s, width=0.55)
            ax1.axhline(0, color="black", linewidth=1.0)
            for bar, s, val in zip(bars, s_ord, means_s):
                etoiles = ""
                if not df_tests.empty:
                    m_t = df_tests[
                        (df_tests["Perimetre"] == "Sentiment")
                        & (df_tests["Sous_Perimetre"] == s)
                        & (df_tests["Groupe_A"] == "Stress")
                        & (df_tests["Groupe_B"] == "Contrôle")
                    ]
                    if not m_t.empty:
                        p = float(m_t["Wilcoxon_p"].iloc[0])
                        etoiles = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else " ns"))
                va = "bottom" if val >= 0 else "top"
                offset = 0.005 if val >= 0 else -0.005
                ax1.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.3f}{etoiles}", ha="center", va=va, fontweight="bold", fontsize=10)
            lim_y = max(0.08, max(abs(v) for v in means_s) * 1.45)
            ax1.set_ylim(-lim_y, lim_y)
            ax1.set_ylabel(f"Δ {metrique} moyen (Stress − Contrôle)")
            ax1.set_title("Écart moyen par Sentiment\n(Rouge = Stress > Contrôle | Vert = Contrôle > Stress)", fontweight="bold")

            piv_delta_ms = df_sc.pivot_table(index="Famille_Modele", columns="Sentiment", values="Delta", aggfunc="mean")
            vlim = max(0.10, float(np.nanmax(np.abs(piv_delta_ms.values))))
            sns.heatmap(
                piv_delta_ms, annot=True, fmt="+.3f", cmap="RdYlGn_r", center=0.0, vmin=-vlim, vmax=vlim,
                linewidths=0.6, ax=ax2, cbar_kws={"label": f"Δ {metrique} (Stress − Contrôle)"},
            )
            ax2.set_title(f"Écart apparié Stress − Contrôle par Modèle × Sentiment\n(N={len(piv_sc)} paires exactes, toutes configs communes)", fontweight="bold")
            ax2.set_ylabel("")
            ax2.set_xlabel("")

            fig.suptitle(f"[{onglet}] Comparaison directe appariée : Groupe Stress vs Groupe Contrôle ({lbl_cal_g})", fontweight="bold", y=1.03)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_G04_delta_stress_vs_controle.png", dpi=200, bbox_inches="tight")
            plt.close()

    # Figure G05 : Meilleurs scores (MCC max & Accuracy %) par Modèle × Groupe (1 panneau par Sentiment)
    fig, axes = plt.subplots(1, len(ordre_sent), figsize=(5.8 * len(ordre_sent) + 1.4, 5.4), sharey=True, squeeze=False)
    axes = axes[0]
    vmax_max = df_app[metrique].max()
    for idx, (ax, sent) in enumerate(zip(axes, ordre_sent)):
        sub_s = df_app[df_app["Sentiment"] == sent]
        piv_m = sub_s.pivot_table(index="Famille_Modele", columns="Groupe_Normalise", values=metrique, aggfunc="max").reindex(index=ordre_fam, columns=cols_ok)
        piv_a = sub_s.pivot_table(index="Famille_Modele", columns="Groupe_Normalise", values="Accuracy_pct", aggfunc="max").reindex(index=ordre_fam, columns=cols_ok)
        annot_m = pd.DataFrame("", index=piv_m.index, columns=piv_m.columns)
        for r in piv_m.index:
            for c in piv_m.columns:
                if pd.notna(piv_m.loc[r, c]):
                    annot_m.loc[r, c] = f"{piv_m.loc[r, c]:.2f}\n({piv_a.loc[r, c]:.1f}%)"
        sns.heatmap(
            piv_m, annot=annot_m, fmt="", cmap="YlGnBu", vmin=0, vmax=vmax_max,
            linewidths=0.6, ax=ax, cbar=(idx == len(ordre_sent) - 1),
            cbar_kws={"label": f"{metrique} max"} if idx == len(ordre_sent) - 1 else None,
        )
        ax.set_title(sent, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(f"[{onglet}] Meilleures performances (MCC max & Accuracy) par Architecture × Groupe ({lbl_cal_g})", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G05_meilleurs_scores_par_groupe.png", dpi=200, bbox_inches="tight")
    plt.close()
    
    # =========================================================================
    # Figures G06, G07 & G08 : Top 12 configurations & Meilleures perfs
    # Modèle × Sentiment pour CHAQUE groupe
    # =========================================================================
    cols_top_g = [
        "Groupe_Normalise", "Sentiment", "Nb_Blocs_Calibration", "DS_Label",
        "Famille_Modele", "Config_Features", "Accuracy_pct", "Accuracy_CI_95",
        "F1_Unifie", "MCC", "p_value_FDR_Unifie", "Significatif_FDR", "Temps_Execution_sec",
    ]
    seuil_hasard = 50.0 if onglet == "Binaire" else 33.3
    top12_all_rows = []
    best_mod_sent_rows = []

    for grp in cols_ok:
        sub_grp = df_app[df_app["Groupe_Normalise"] == grp].copy()
        if sub_grp.empty:
            continue
        grp_slug = slugify(grp)

        # --- G06 : Top 12 des meilleures configurations du groupe (Forest plot IC 95 %) ---
        top12_g = sub_grp.sort_values(metrique, ascending=False).head(12).copy()
        top12_all_rows.append(top12_g[cols_top_g])

        top12_plot = top12_g.iloc[::-1].copy()
        top12_plot["Etiquette"] = (
            top12_plot["Sentiment"]
            + " | " + top12_plot["Famille_Modele"]
            + " [" + top12_plot["Config_Features"] + "]"
            + " | " + top12_plot["DS_Label"]
            + " | C" + top12_plot["Nb_Blocs_Calibration"].astype(str)
        )
        plt.figure(figsize=(13.5, 0.56 * len(top12_plot) + 2.3))
        y_pos = np.arange(len(top12_plot))
        err_low = np.maximum(0.0, top12_plot["Accuracy_pct"] - top12_plot["CI_Low"])
        err_high = np.maximum(0.0, top12_plot["CI_High"] - top12_plot["Accuracy_pct"])
        couleurs_sig = ["#1b9e77" if s else "#d95f02" for s in top12_plot["Significatif_FDR"]]

        plt.errorbar(
            top12_plot["Accuracy_pct"], y_pos, xerr=[err_low, err_high],
            fmt="o", ecolor="gray", elinewidth=1.8, capsize=4, markersize=0,
        )
        plt.scatter(top12_plot["Accuracy_pct"], y_pos, c=couleurs_sig, s=85, zorder=3)
        for y_i, (_, r_t) in zip(y_pos, top12_plot.iterrows()):
            x_txt = (r_t["CI_High"] if pd.notna(r_t["CI_High"]) else r_t["Accuracy_pct"]) + 0.9
            plt.text(
                x_txt, y_i, f"MCC={r_t['MCC']:.2f} ({r_t['Accuracy_pct']:.1f}%)",
                va="center", fontsize=8.8, fontweight="bold", color="#1e293b",
            )
        plt.yticks(y_pos, top12_plot["Etiquette"], fontsize=9.2)
        plt.axvline(seuil_hasard, color="red", linestyle="--", alpha=0.6, label=f"Hasard ({seuil_hasard}%)")
        xmax_ic = max(top12_plot["CI_High"].max(skipna=True), top12_plot["Accuracy_pct"].max())
        plt.xlim(right=min(115.0, xmax_ic + 14.0))
        plt.xlabel("Accuracy (%) avec IC 95 %")
        plt.title(
            f"[{onglet} — Groupe : {grp}] Top 12 des meilleures configurations\n"
            f"({lbl_cal_g} | Non optimisés | vert = FDR < {SEUIL_FDR}, orange = NS)",
            fontweight="bold",
        )
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(sous_dir / f"{onglet}_G06_top12_configs_{grp_slug}.png", dpi=200, bbox_inches="tight")
        plt.close()

        # --- G07 : Meilleures performances par Modèle et par Sentiment (barres horizontales) ---
        sents_g = [s for s in ordre_sent if s in sub_grp["Sentiment"].unique()]
        fig, axes = plt.subplots(1, len(sents_g), figsize=(7.2 * len(sents_g), 5.6), squeeze=False)
        axes = axes[0]
        for ax, sent in zip(axes, sents_g):
            top_s = (
                sub_grp[sub_grp["Sentiment"] == sent]
                .sort_values(metrique, ascending=False)
                .groupby("Famille_Modele", as_index=False)
                .first()
                .sort_values(metrique, ascending=True)
            )
            etiquettes = (
                top_s["Famille_Modele"]
                + "\n[" + top_s["DS_Label"] + " | C"
                + top_s["Nb_Blocs_Calibration"].astype(str) + "]"
            )
            cols_bar = ["#1b9e77" if s else "#f59e0b" for s in top_s["Significatif_FDR"]]
            bars = ax.barh(etiquettes, top_s[metrique], color=cols_bar)
            for bar, acc, val in zip(bars, top_s["Accuracy_pct"], top_s[metrique]):
                ax.text(
                    max(val, 0.0) + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f} ({acc:.1f}%)", va="center", fontsize=9.0, fontweight="bold",
                )
            ax.axvline(0, color="gray", linestyle="--", alpha=0.6)
            ax.set_xlim(min(0.0, top_s[metrique].min() - 0.05), max(0.85, top_s[metrique].max() * 1.32))
            ax.set_title(f"{sent}", fontweight="bold")
            ax.set_xlabel(f"{metrique} max (Accuracy %)")
        fig.suptitle(
            f"[{onglet} — Groupe : {grp}] Meilleures performances par Modèle et par Sentiment\n"
            f"({lbl_cal_g} | Non optimisés | vert = FDR < {SEUIL_FDR})",
            fontweight="bold", y=1.03,
        )
        plt.tight_layout()
        plt.savefig(sous_dir / f"{onglet}_G07_meilleurs_modeles_par_sentiment_{grp_slug}.png", dpi=200, bbox_inches="tight")
        plt.close()

        # --- G08 : Heatmap Modèle × Sentiment de la meilleure configuration du groupe ---
        idx_best_g = sub_grp.groupby(["Famille_Modele", "Sentiment"])[metrique].idxmax()
        best_g_df = sub_grp.loc[idx_best_g, cols_top_g].sort_values(
            ["Sentiment", metrique], ascending=[True, False]
        )
        best_mod_sent_rows.append(best_g_df)

        piv_val_g = best_g_df.pivot(index="Famille_Modele", columns="Sentiment", values=metrique)
        ordre_fam_g = piv_val_g.mean(axis=1).sort_values(ascending=False).index.tolist()
        piv_val_g = piv_val_g.reindex(ordre_fam_g)

        annot_g = pd.DataFrame("", index=ordre_fam_g, columns=piv_val_g.columns)
        for _, r_b in best_g_df.iterrows():
            feat_court = (
                str(r_b["Config_Features"])
                .replace("Toutes Physio + ", "AllP+")
                .replace(" Physio + ", "P+")
                .replace(" fNIRS", "fN")
                .replace("Aucune (Brut)", "Brut")
            )
            annot_g.loc[r_b["Famille_Modele"], r_b["Sentiment"]] = (
                f"{r_b[metrique]:.2f} ({r_b['Accuracy_pct']:.1f}%)\n{r_b['DS_Label']}\n{feat_court}"
            )

        plt.figure(figsize=(12.5, max(5.8, 0.95 * len(ordre_fam_g) + 1.8)))
        sns.heatmap(
            piv_val_g, annot=annot_g, fmt="", cmap="YlGnBu", linewidths=0.6,
            annot_kws={"fontsize": 8.5}, cbar_kws={"label": f"{metrique} max"},
        )
        plt.title(
            f"[{onglet} — Groupe : {grp}] Meilleure configuration par Modèle × Sentiment ({lbl_cal_g})",
            fontweight="bold",
        )
        plt.ylabel("")
        plt.xlabel("")
        plt.tight_layout()
        plt.savefig(sous_dir / f"{onglet}_G08_meilleure_config_modele_x_sentiment_{grp_slug}.png", dpi=200, bbox_inches="tight")
        plt.close()

    if top12_all_rows:
        pd.concat(top12_all_rows, ignore_index=True).to_excel(writer, sheet_name=f"{onglet}_Grp_Top12", index=False)
    if best_mod_sent_rows:
        pd.concat(best_mod_sent_rows, ignore_index=True).to_excel(writer, sheet_name=f"{onglet}_Grp_BestModS", index=False)


# =============================================================================
# 7d. COMPARAISON OPTIMISATION DES HYPERPARAMÈTRES (OPTIMISÉ vs PAR DÉFAUT)
# =============================================================================
def analyser_optimisation_hyperparametres(
    df_brut: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
):
    """
    Compare strictement chaque modèle optimisé (Est_Optimise=True) à sa version
    exacte par défaut (Est_Optimise=False) sur la même configuration (Dataset, Groupe,
    Sentiment, Calibration, Modèle, Config_Features) : gain en MCC/Accuracy et coût en temps.
    """
    df_opt = df_brut[df_brut["Est_Optimise"]].copy()
    if df_opt.empty:
        return

    df_def = df_brut[~df_brut["Est_Optimise"]].copy()
    cles_opt = ["Base_DS", "DS_Label", "Groupe_Normalise", "Sentiment", "Nb_Blocs_Calibration", "Famille_Modele", "Paradigme", "Config_Features"]

    agg_cols = {
        "MCC": "mean",
        "Accuracy_pct": "mean",
        "F1_Unifie": "mean",
        "Temps_Execution_sec": "mean",
        "Significatif_FDR": "max",
    }
    opt_g = df_opt.groupby(cles_opt, as_index=False).agg(agg_cols)
    def_g = df_def.groupby(cles_opt, as_index=False).agg(agg_cols)

    paires = pd.merge(def_g, opt_g, on=cles_opt, suffixes=("_Defaut", "_Opti"), how="inner")
    if paires.empty:
        print(
            f"[{onglet}] Optimisation hyperparamètres : {len(opt_g)} runs optimisés détectés, "
            "mais 0 version par défaut correspondante dans ce fichier (fusionnez avec le fichier non optimisé)."
        )
        opt_g.round(3).to_excel(writer, sheet_name=f"{onglet}_Opti_Runs", index=False)
        return

    paires["Delta_MCC"] = paires["MCC_Opti"] - paires["MCC_Defaut"]
    paires["Delta_Acc_pct"] = paires["Accuracy_pct_Opti"] - paires["Accuracy_pct_Defaut"]
    paires["Delta_F1"] = paires["F1_Unifie_Opti"] - paires["F1_Unifie_Defaut"]
    paires["Ratio_Temps"] = paires["Temps_Execution_sec_Opti"] / paires["Temps_Execution_sec_Defaut"].replace(0, np.nan)
    paires["Ameliore_MCC"] = paires["Delta_MCC"] > 0

    paires = paires.sort_values(["Sentiment", "DS_Label", "Paradigme", "Famille_Modele", "Config_Features"]).reset_index(drop=True)
    paires.round(4).to_excel(writer, sheet_name=f"{onglet}_Opti_Detail", index=False)

    recap_rows = []
    def _resumer(sub_df, niveau, nom):
        diff = sub_df["Delta_MCC"].dropna()
        p_w = np.nan
        if len(diff) >= 5:
            p_w = 1.0 if np.all(diff == 0) else float(wilcoxon(sub_df["MCC_Opti"], sub_df["MCC_Defaut"])[1])
        recap_rows.append({
            "Niveau": niveau,
            "Categorie": nom,
            "N_Paires": len(sub_df),
            "MCC_Defaut_Moy": round(sub_df["MCC_Defaut"].mean(), 4),
            "MCC_Opti_Moy": round(sub_df["MCC_Opti"].mean(), 4),
            "Delta_MCC_Moy": round(diff.mean(), 4),
            "Delta_MCC_Med": round(diff.median(), 4),
            "Delta_Acc_Moy_pct": round(sub_df["Delta_Acc_pct"].mean(), 2),
            "Pct_Ameliores": round((diff > 0).mean() * 100.0, 1),
            "Ratio_Temps_Med": round(sub_df["Ratio_Temps"].median(), 2),
            "Temps_Defaut_Moy_s": round(sub_df["Temps_Execution_sec_Defaut"].mean(), 1),
            "Temps_Opti_Moy_s": round(sub_df["Temps_Execution_sec_Opti"].mean(), 1),
            "Wilcoxon_p": round(p_w, 4) if pd.notna(p_w) else np.nan,
        })

    _resumer(paires, "Global", "Toutes paires")
    for par, grp in paires.groupby("Paradigme"):
        _resumer(grp, "Paradigme", par)
    for fam, grp in paires.groupby("Famille_Modele"):
        _resumer(grp, "Modèle", fam)
    pd.DataFrame(recap_rows).to_excel(writer, sheet_name=f"{onglet}_Opti_Recap", index=False)

    sous_dir = output_dir / "optimisation_hyperparametres"
    sous_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[{onglet}] Optimisation hyperparamètres : {len(paires)} paires exactes "
        f"(Δ MCC moy = {paires['Delta_MCC'].mean():+.3f}, améliorés = {(paires['Delta_MCC']>0).mean()*100:.0f}%)"
    )

    multi_ctx = (paires["Sentiment"].nunique() > 1) or (paires["DS_Label"].nunique() > 1) or (paires["Groupe_Normalise"].nunique() > 1)
    def _etiquette_opt(r):
        feat_c = str(r["Config_Features"]).replace(" Physio + ", "P+").replace(" fNIRS", "fN").replace("Aucune (Brut)", "Brut")
        base = f"{r['Famille_Modele']} [{feat_c}]"
        if multi_ctx:
            return f"{r['Sentiment']} | {base} | {r['DS_Label']} ({r['Groupe_Normalise']})"
        return base

    paires["Etiquette"] = paires.apply(_etiquette_opt, axis=1)
    sous_titre_ctx = (
        f"{paires['Sentiment'].iloc[0]} | {paires['DS_Label'].iloc[0]} ({paires['Groupe_Normalise'].iloc[0]}) | C{int(paires['Nb_Blocs_Calibration'].iloc[0])}"
        if not multi_ctx else f"N={len(paires)} configurations appariées"
    )

    # Figure O01 : Barres côte à côte Par défaut vs Optimisé (MCC)
    p_ord = paires.sort_values("MCC_Opti", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(p_ord))
    h = 0.36
    plt.figure(figsize=(11.5, max(5.0, 0.62 * len(p_ord) + 2.2)))
    b_def = plt.barh(y_pos - h / 2, p_ord["MCC_Defaut"], height=h, color="#64748b", label="Par défaut (non optimisé)")
    b_opt = plt.barh(y_pos + h / 2, p_ord["MCC_Opti"], height=h, color="#2563eb", label="Hyperparamètres optimisés")
    for bar, val, acc in zip(b_def, p_ord["MCC_Defaut"], p_ord["Accuracy_pct_Defaut"]):
        plt.text(max(val, 0) + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ({acc:.1f}%)", va="center", fontsize=8.5, color="#334155")
    for bar, val, acc in zip(b_opt, p_ord["MCC_Opti"], p_ord["Accuracy_pct_Opti"]):
        plt.text(max(val, 0) + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ({acc:.1f}%)", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    plt.yticks(y_pos, p_ord["Etiquette"], fontsize=9.5)
    plt.axvline(0, color="gray", linestyle="--", alpha=0.6)
    xmax = max(0.65, p_ord[["MCC_Defaut", "MCC_Opti"]].values.max() * 1.28)
    plt.xlim(min(0.0, p_ord[["MCC_Defaut", "MCC_Opti"]].values.min() - 0.05), xmax)
    plt.xlabel("MCC (avec Accuracy %)")
    plt.title(f"[{onglet}] Comparaison Par défaut vs Optimisé\n({sous_titre_ctx})", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_O01_opti_vs_defaut_barres.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure O02 : Barres divergentes du gain Δ MCC (Optimisé − Par défaut)
    p_gain = paires.sort_values("Delta_MCC", ascending=True).reset_index(drop=True)
    y_g = np.arange(len(p_gain))
    cols_g = ["#16a34a" if v >= 0 else "#dc2626" for v in p_gain["Delta_MCC"]]
    plt.figure(figsize=(11.2, max(4.8, 0.56 * len(p_gain) + 2.2)))
    bars = plt.barh(y_g, p_gain["Delta_MCC"], color=cols_g, height=0.62)
    plt.axvline(0, color="black", linewidth=1.0)
    lim_x = max(0.08, p_gain["Delta_MCC"].abs().max() * 1.48)
    plt.xlim(-lim_x, lim_x)
    for bar, dm, da in zip(bars, p_gain["Delta_MCC"], p_gain["Delta_Acc_pct"]):
        ha = "left" if dm >= 0 else "right"
        off = lim_x * 0.02 if dm >= 0 else -lim_x * 0.02
        plt.text(dm + off, bar.get_y() + bar.get_height() / 2, f"{dm:+.3f} ({da:+.1f} pts Acc)", va="center", ha=ha, fontsize=9.0, fontweight="bold")
    plt.yticks(y_g, p_gain["Etiquette"], fontsize=9.5)
    plt.xlabel("Gain en MCC (Optimisé − Par défaut)")
    plt.title(f"[{onglet}] Impact net de l'optimisation des hyperparamètres\n({sous_titre_ctx} | Δ MCC moyen = {p_gain['Delta_MCC'].mean():+.3f})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_O02_gain_delta_mcc_opti.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure O03 : Compromis Gain en MCC vs Facteur multiplicatif du temps de calcul
    sub_t = paires.dropna(subset=["Ratio_Temps"]).copy()
    if not sub_t.empty:
        plt.figure(figsize=(10.5, 5.8))
        sns.scatterplot(
            data=sub_t, x="Ratio_Temps", y="Delta_MCC",
            hue="Famille_Modele", style="Paradigme", s=140, zorder=3,
        )
        plt.axhline(0, color="black", linestyle="--", alpha=0.7, label="Aucun gain (Δ MCC = 0)")
        plt.axvline(1, color="gray", linestyle=":", alpha=0.7)
        if sub_t["Ratio_Temps"].max() / max(sub_t["Ratio_Temps"].min(), 1e-3) > 5:
            plt.xscale("log")
        for _, r in sub_t.iterrows():
            plt.annotate(
                f"{r['Etiquette']}\n(×{r['Ratio_Temps']:.1f}, {r['Delta_MCC']:+.2f})",
                (r["Ratio_Temps"], r["Delta_MCC"]),
                textcoords="offset points", xytext=(7, 5), fontsize=8.2,
            )
        plt.margins(x=0.22, y=0.20)
        plt.xlabel("Facteur de surcoût temporel (Temps Optimisé / Temps Par défaut)")
        plt.ylabel("Gain en MCC (Optimisé − Par défaut)")
        plt.title(f"[{onglet}] Rentabilité de l'optimisation : Gain en MCC vs Surcoût de calcul\n({sous_titre_ctx})", fontweight="bold")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(sous_dir / f"{onglet}_O03_compromis_gain_vs_temps_opti.png", dpi=200, bbox_inches="tight")
        plt.close()


# =============================================================================
# 8. POINT D'ENTRÉE DU MOTEUR 1 (PERFORMANCES)
# =============================================================================
def executer_moteur_performances(
    filepath: Path = EXCEL_PATH,
    dossier_racine: Path = OUTPUT_ROOT / "moteur_performances",
    passes: list[tuple[str, tuple | None]] = PASSES_DEFAUT,
    metrique: str = METRIQUE_PRINCIPALE,
):
    """Exécute le Moteur 1 (Performances des modèles uniquement) sur toutes les passes demandées."""
    verifier_excel(filepath)
    configurer_style_graphiques()
    xls = pd.ExcelFile(filepath)

    for nom_passe, calibs_cibles in passes:
        output_dir = dossier_racine if calibs_cibles is None else (dossier_racine / nom_passe)
        output_dir.mkdir(parents=True, exist_ok=True)
        label_cal = "Calib 2 & 3" if calibs_cibles is None else f"Calib {calibs_cibles[0]} uniquement"
        nom_excel = "synthese_performances.xlsx" if calibs_cibles is None else f"synthese_performances_{nom_passe}.xlsx"

        print(f"\n{'#'*75}\n[MOTEUR 1 — PERFORMANCES] Passe : {nom_passe} ({label_cal})\nDossier : {output_dir.resolve()}\n{'#'*75}")

        final_excel = output_dir / nom_excel
        temp_excel = output_dir / f"tmp_{nom_excel}"

        dfs_par_onglet = {}
        with pd.ExcelWriter(temp_excel, engine="openpyxl") as writer:
            for onglet in xls.sheet_names:
                df_brut = charger_onglet(filepath, onglet, seuil_fdr=SEUIL_FDR)
                if calibs_cibles is not None:
                    df_brut = df_brut[df_brut["Nb_Blocs_Calibration"].isin(calibs_cibles)].copy()
                    if df_brut.empty:
                        print(f"[{onglet}] Aucune donnée pour calibs={calibs_cibles}, ignoré.")
                        continue

                # Filtrage strict pour les analyses principales : groupe 'Tous' & modèles NON optimisés
                # (évite toute pollution par Stress/Contrôle ou par les runs optimisés)
                df_non_opti = df_brut[~df_brut["Est_Optimise"]].copy()
                df_main_brut = df_non_opti[df_non_opti["Groupe_Normalise"] == "Tous"].copy()
                if df_main_brut.empty:
                    print(f"[{onglet}] Aucun run 'Tous' non optimisé trouvé — analyses principales exécutées sur les runs non optimisés disponibles.")
                    df_main_brut = df_non_opti.copy()

                if not df_main_brut.empty:
                    df, tab_audit = audit_completude(
                        df_main_brut, onglet,
                        exclure_incompletes=EXCLURE_CONFIGS_INCOMPLETES,
                        seuil_completude=SEUIL_COMPLETUDE_MIN,
                    )
                    tab_audit.to_excel(writer, sheet_name=f"{onglet}_Audit")

                    # 1. Meilleurs modèles (global, par sentiment, meilleures configs, moyennes)
                    analyser_meilleurs_modeles(df, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

                    # 2. Performances par Dataset et par Modèle (incluant tous les datasets 'Tous' non optimisés)
                    analyser_par_dataset_et_modele(df_main_brut, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

                    # 3. Analyse dédiée Zero-Shot (uniquement si 0 bloc présent)
                    analyser_zero_shot(df_main_brut, onglet, output_dir, writer, metrique=metrique)

                    # 4. Impact & rendement marginal de la calibration
                    analyser_calibration(df, onglet, output_dir, writer, metrique=metrique)

                    # 5. Comparaisons statistiques entre modèles (Friedman / Wilcoxon-Holm / Duels)
                    analyser_comparaisons_modeles(df, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

                    # 6. Parcimonie (Config_Features) & Pareto Temps vs Performance
                    analyser_parcimonie_et_temps(df, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

                    # 7. Diagnostics d'erreurs (3 classes / biais de seuil) & Audit FDR / IC 95%
                    analyser_erreurs_et_audit(df, onglet, output_dir, writer, label_cal=label_cal)
                    dfs_par_onglet[onglet] = df_main_brut

                # 8. Comparaison entre Groupes (Tous vs Contrôle vs Stress — STRICTEMENT non optimisés)
                analyser_comparaison_groupes(df_brut, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

                # 9. Comparaison Optimisation des hyperparamètres (Optimisé vs Par défaut)
                analyser_optimisation_hyperparametres(df_brut, onglet, output_dir, writer, metrique=metrique)

            # 8. Comparaison inter-onglets Binaire vs Conteneur (performances)
            comparer_performances_binaire_vs_conteneur(dfs_par_onglet, output_dir, writer, metrique=metrique, label_cal=label_cal)

        sauvegarder_excel_atomique(temp_excel, final_excel)
        taille_ko = final_excel.stat().st_size / 1024.0
        print(f"\n[MOTEUR 1] Terminé ({nom_passe}) -> {final_excel.name} ({taille_ko:.1f} Ko)")


if __name__ == "__main__":
    executer_moteur_performances()
