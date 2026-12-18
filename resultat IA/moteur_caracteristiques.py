"""
MOTEUR 2 — ANALYSE DES CARACTÉRISTIQUES, RÉGIONS CÉRÉBRALES & CORRÉLATIONS fNIRS
================================================================================
Analyse exclusivement les caractéristiques retenues (SelectKBest par participant / pli),
en se basant strictement sur les modèles statistiquement significatifs ayant un
MCC > SEUIL_MCC_MIN_FEATURES (par défaut 0.25, soit 25 %) et pondérés par le MCC.

Exécution autonome :
    python moteur_caracteristiques.py
"""

import re
from collections import Counter
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config_et_chargement import (
    CANAUX_DROIT,
    CANAUX_GAUCHE,
    DATASET_ZIP_PATH,
    SEUIL_CORR_REDONDANCE,
    extraire_chromophore,
    retirer_prefixe_temporel,
    AUTORISER_FALLBACK_P_BRUTE,
    CANAUX_BRITE_LITE,
    CONFIGS_FEATURES_SELECTIVES,
    EXCEL_PATH,
    EXCLURE_CONFIGS_INCOMPLETES,
    FAMILLES_FEATURES_PRINCIPALES,
    OPTODES_BRITE_LITE,
    ORDRE_CHROMOPHORES,
    ORDRE_GROUPES,
    ORDRE_REGIONS_FNIRS,
    OUTPUT_ROOT,
    PASSES_DEFAUT,
    SEUIL_COMPLETUDE_MIN,
    SEUIL_FDR,
    SEUIL_MCC_MIN_FEATURES,
    audit_completude,
    categoriser_feature,
    charger_onglet,
    classer_descripteur_math,
    configurer_style_graphiques,
    extraire_historique_features_complet,
    get_prefix_transformation,
    sauvegarder_excel_atomique,
    slugify,
    verifier_excel,
)

from moteur_correlations_features import construire_map_voisins_redondants

# =============================================================================
# UTILITAIRES DE FILTRAGE (SIGNIFICATIF + MCC > 0.25) ET PONDÉRATION MCC
# =============================================================================
def filtrer_runs_mcc_et_sig(
    recs: list[dict],
    cle_groupe,
    autoriser_fallback: bool = AUTORISER_FALLBACK_P_BRUTE,
    mcc_min_override: float | None = None,
    fallback_tous_mcc_positif: bool = False,
) -> tuple[dict, list[str]]:
    """
    Pour chaque groupe défini par cle_groupe(r), retient les runs avec :
      - p_FDR < SEUIL_FDR ET MCC > seuil_mcc (par défaut SEUIL_MCC_MIN_FEATURES = 0.25)
    Si 0 run passe FDR dans ce groupe et autoriser_fallback=True :
      - bascule sur p_brute < SEUIL_FDR ET MCC > seuil_mcc
    Si fallback_tous_mcc_positif=True (utilisé uniquement pour la figure 07 avec seuil MCC > 0
    afin d'inclure SVM) et qu'aucun run n'est significatif :
      - bascule sur tous les runs calibrés ayant MCC > seuil_mcc.
    """
    seuil_mcc = SEUIL_MCC_MIN_FEATURES if mcc_min_override is None else float(mcc_min_override)
    groupes_tous = {}
    for r in recs:
        k = cle_groupe(r)
        groupes_tous.setdefault(k, []).append(r)

    selection = {}
    journal = []
    for k in sorted(groupes_tous.keys()):
        sub = groupes_tous[k]
        if mcc_min_override is None:
            sf = [r for r in sub if r["Sig_FDR_MCC"]]
            sb = [r for r in sub if r["Sig_Brute_MCC"]]
        else:
            sf = [r for r in sub if (r["p_FDR"] < SEUIL_FDR) and (r["MCC"] > seuil_mcc)]
            sb = [r for r in sub if (r["p_brute"] < SEUIL_FDR) and (r["MCC"] > seuil_mcc)]

        if sf:
            selection[k] = sf
            journal.append(f"{k}: FDR+MCC>{seuil_mcc:.2f} ({len(sf)}/{len(sub)})")
        elif autoriser_fallback and sb:
            selection[k] = sb
            journal.append(f"{k}: [FALLBACK p_brute]+MCC>{seuil_mcc:.2f} ({len(sb)}/{len(sub)})")
        elif fallback_tous_mcc_positif:
            sp = [r for r in sub if (r["Calibration"] > 0) and (r["MCC"] > seuil_mcc)]
            if sp:
                selection[k] = sp
                journal.append(f"{k}: [MCC>{seuil_mcc:.2f} sans seuil p] ({len(sp)}/{len(sub)})")
            else:
                journal.append(f"{k}: AUCUN run (0/{len(sub)})")
        else:
            journal.append(f"{k}: AUCUN run (0/{len(sub)})")

    return selection, journal


def _moyenne_ponderee_dict(runs: list[dict], champ: str, cles: list, en_pourcent_brut: bool = True) -> pd.Series:
    """Calcule la moyenne pondérée par MCC d'un dictionnaire de fréquences par run."""
    w = np.array([max(r["MCC"], 0.0) for r in runs], dtype=float)
    if w.sum() <= 0:
        return pd.Series(0.0, index=cles)
    vals = []
    for k in cles:
        arr = np.array([r[champ].get(k, 0.0) for r in runs], dtype=float)
        v = float(np.average(arr, weights=w))
        vals.append(v * 100.0 if en_pourcent_brut else v)
    return pd.Series(vals, index=cles)


def _normaliser_100(s: pd.Series) -> pd.Series:
    tot = s.sum()
    return (s / tot * 100.0) if tot > 0 else s


def _nom_paire_regions(pair: tuple[str, str]) -> str:
    return f"{pair[0]} ↔ {pair[1]}"


def _tracer_heatmap_rc_avec_marges(mat_rc: pd.DataFrame, titre: str, fichier_sortie: Path, vmax: float = 12.5):
    """Heatmap 8 Régions × 4 Chromophores avec totaux marginaux (Total Région & Total Chromo)."""
    fig, (ax_main, ax_row) = plt.subplots(
        1, 2, figsize=(9.6, 5.6), gridspec_kw={"width_ratios": [4.2, 1.05], "wspace": 0.08}
    )
    sns.heatmap(mat_rc, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, vmin=0, vmax=vmax, ax=ax_main, cbar=False)
    ax_main.set_ylabel("")
    ax_main.set_xlabel("")
    tot_ch = mat_rc.sum(axis=0)
    ax_main.set_xticklabels([f"{c}\n({tot_ch[c]:.1f}%)" for c in mat_rc.columns], rotation=0, fontweight="bold")

    tot_reg = mat_rc.sum(axis=1).to_frame("Total\nRégion")
    sns.heatmap(
        tot_reg, annot=True, fmt=".1f", cmap="Oranges", linewidths=0.6,
        vmin=5, vmax=max(22.0, tot_reg.values.max()), ax=ax_row, yticklabels=False,
        cbar_kws={"label": "Total région (%)"},
    )
    ax_row.set_ylabel("")
    ax_row.set_xlabel("")
    ax_row.set_xticklabels(["Total\nRégion"], rotation=0, fontweight="bold")
    fig.suptitle(f"{titre}\n(Activité locale — hasard : 3.1%/case, 12.5%/région, 25%/chromo)", fontweight="bold", y=1.02)
    plt.savefig(fichier_sortie, dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 1. MEILLEURES CARACTÉRISTIQUES POUR CHAQUE SENTIMENT (+ TAXONOMIE)
# =============================================================================
def analyser_features_par_sentiment(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """Meilleures caractéristiques par sentiment, spécifiques, transversales, sous-types et taxonomie math."""
    sig_par_sent, journal = filtrer_runs_mcc_et_sig(recs, lambda r: r["Sentiment"])
    print(f"[{onglet}] Features par Sentiment — " + " | ".join(journal))
    if not sig_par_sent:
        return

    sentiments = sorted(sig_par_sent.keys())
    toutes_feats = sorted(set().union(*(r["Feat_Freq"].keys() for rs in sig_par_sent.values() for r in rs)))

    mat = pd.DataFrame(
        {s: _moyenne_ponderee_dict(sig_par_sent[s], "Feat_Freq", toutes_feats, True) for s in sentiments},
        index=toutes_feats,
    )
    mat.index.name = "Feature"
    mat = pd.concat([mat, mat.index.to_series().apply(categoriser_feature)], axis=1)
    mat["Descripteur_Math"] = [classer_descripteur_math(f) for f in mat.index]

    vals = np.sort(mat[sentiments].values, axis=1)
    mat["Moyenne_Globale"] = mat[sentiments].mean(axis=1)
    mat["Min_Sentiment"] = vals[:, 0]
    mat["Max_Sentiment"] = vals[:, -1]
    mat["Sentiment_Dominant"] = mat[sentiments].idxmax(axis=1)
    mat["Specificite_Delta"] = (vals[:, -1] - vals[:, -2]) if len(sentiments) >= 2 else vals[:, -1]

    # Export Excel : Top 15 par sentiment & modalité, spécifiques, transversales, sous-types, taxonomie
    top_rows = []
    for mod in ["Physio", "fNIRS"]:
        sm = mat[mat["Modalite"] == mod]
        for s in sentiments:
            for rg, (feat, val) in enumerate(sm[s].nlargest(15).items(), start=1):
                top_rows.append({"Modalite": mod, "Sentiment": s, "Rang": rg, "Feature": feat, "Taux_MCC_pct": round(val, 1)})
    pd.DataFrame(top_rows).to_excel(writer, sheet_name=f"{onglet}_Feat_TopSent", index=False)

    mat.sort_values("Specificite_Delta", ascending=False).head(100).round(1).to_excel(writer, sheet_name=f"{onglet}_Feat_Spec")
    mat.sort_values("Min_Sentiment", ascending=False).head(40).round(1).to_excel(writer, sheet_name=f"{onglet}_Feat_Transv")

    repart_sig = mat.groupby(["Modalite", "Sous_Type"])[sentiments].sum()
    for mod in repart_sig.index.get_level_values(0).unique():
        repart_sig.loc[mod] = (repart_sig.loc[mod].div(repart_sig.loc[mod].sum(axis=0), axis=1) * 100.0).values
    repart_sig.round(1).to_excel(writer, sheet_name=f"{onglet}_Signal_x_Sent")

    taxo_tab = mat.groupby(["Modalite", "Descripteur_Math"])[sentiments].sum()
    for mod in taxo_tab.index.get_level_values(0).unique():
        taxo_tab.loc[mod] = (taxo_tab.loc[mod].div(taxo_tab.loc[mod].sum(axis=0), axis=1) * 100.0).values
    taxo_tab.round(1).to_excel(writer, sheet_name=f"{onglet}_Taxo_Math")

    # Figures 01 : Meilleures caractéristiques (Top 6 les plus fréquentes par sentiment) — Physio & fNIRS
    for mod in ["Physio", "fNIRS"]:
        sm = mat[mat["Modalite"] == mod]
        sel_top = []
        for s in sentiments:
            for f in sm[s].nlargest(6).index:
                if f not in sel_top:
                    sel_top.append(f)
        if sel_top:
            plot_df = sm.loc[sel_top, sentiments]
            plt.figure(figsize=(10, 0.44 * len(plot_df) + 2.4))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {mod}] Meilleures caractéristiques par Sentiment\n({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_01_top_features_par_sentiment_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

        # Figures 02 : Biomarqueurs les plus SPÉCIFIQUES à chaque sentiment
        sel_spec = []
        for s in sentiments:
            top_q = sm[sm["Sentiment_Dominant"] == s].sort_values("Specificite_Delta", ascending=False).head(6).index.tolist()
            sel_spec.extend(top_q)
        if sel_spec:
            plot_df = sm.loc[sel_spec, sentiments]
            plt.figure(figsize=(10, 0.44 * len(plot_df) + 2.4))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {mod}] Biomarqueurs les plus spécifiques par Sentiment\n({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_02_features_specifiques_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

    # Figure 03 : Biomarqueurs transversaux (communs aux 3 sentiments)
    transv = mat.sort_values("Min_Sentiment", ascending=False).head(15)[sentiments]
    plt.figure(figsize=(10, 6.8))
    sns.heatmap(transv, annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
    plt.title(f"[{onglet}] Top 15 caractéristiques transversales (communes aux 3 sentiments, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
    plt.ylabel("")
    plt.yticks(fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_03_features_transversales.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 04 : Répartition des sous-types de signaux + Figure 05 : Taxonomie mathématique
    for mod in ["Physio", "fNIRS"]:
        if mod in repart_sig.index.get_level_values(0):
            repart_sig.loc[mod].T.plot(kind="bar", stacked=True, figsize=(9.5, 5.2), colormap="tab10", width=0.6)
            plt.title(f"[{onglet} — {mod}] Poids des sous-types de signaux par Sentiment (%)", fontweight="bold")
            plt.ylabel("Part des sélections (%)")
            plt.xlabel("")
            plt.xticks(rotation=0)
            plt.ylim(0, 105)
            plt.legend(title="Sous-type", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_04_repartition_signaux_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

        if mod in taxo_tab.index.get_level_values(0):
            taxo_tab.loc[mod].T.plot(kind="bar", stacked=True, figsize=(9.5, 5.2), colormap="tab10", width=0.6)
            plt.title(f"[{onglet} — {mod}] Taxonomie des descripteurs mathématiques par Sentiment (%)", fontweight="bold")
            plt.ylabel("Part des sélections (%)")
            plt.xlabel("")
            plt.xticks(rotation=0)
            plt.ylim(0, 105)
            plt.legend(title="Descripteur", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_05_taxonomie_descripteurs_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()


# =============================================================================
# 2. MEILLEURES CARACTÉRISTIQUES POUR CHAQUE SENTIMENT PAR MODÈLE
# =============================================================================
def analyser_features_par_modele(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """Compare les caractéristiques sélectionnées par chaque architecture (RF, XGB, Hybride, SVM) par Sentiment."""
    sig_par_ms, journal = filtrer_runs_mcc_et_sig(recs, lambda r: (r["Sentiment"], r["Famille"]))
    print(f"[{onglet}] Features Sentiment×Modèle (MCC > {SEUIL_MCC_MIN_FEATURES:.2f}) — {len(sig_par_ms)} couples retenus")
    if not sig_par_ms:
        return

    couples = sorted(sig_par_ms.keys())
    col_labels = [f"{s} | {m}" for s, m in couples]
    toutes_feats = sorted(set().union(*(r["Feat_Freq"].keys() for rs in sig_par_ms.values() for r in rs)))

    mat = pd.DataFrame(
        {f"{s} | {m}": _moyenne_ponderee_dict(sig_par_ms[(s, m)], "Feat_Freq", toutes_feats, True) for s, m in couples},
        index=toutes_feats,
    )
    mat.index.name = "Feature"
    mat["Modalite"] = ["fNIRS" if "fNIRS" in f else "Physio" for f in mat.index]

    sous_dir = output_dir / "par_modele"
    sous_dir.mkdir(parents=True, exist_ok=True)

    # Export Top 10 par (Sentiment × Modèle × Modalité) — STRICTEMENT MCC > 0.25
    top_rows = []
    for mod in ["Physio", "fNIRS"]:
        sm = mat[mat["Modalite"] == mod][col_labels]
        for col in col_labels:
            sent, fam = col.split(" | ", 1)
            for rg, (feat, val) in enumerate(sm[col].nlargest(10).items(), start=1):
                top_rows.append({
                    "Modalite": mod, "Sentiment": sent, "Famille_Modele": fam,
                    "Nb_Runs_Retenus": len(sig_par_ms[(sent, fam)]),
                    "Rang": rg, "Feature": feat, "Taux_MCC_pct": round(val, 1),
                })
    pd.DataFrame(top_rows).to_excel(writer, sheet_name=f"{onglet}_Feat_ParMod", index=False)

    # Figure 07 & Similarité inter-modèles : seuil abaissé à MCC > 0.00 (inclut SVM pour comparaison)
    sig_par_ms_0, _ = filtrer_runs_mcc_et_sig(
        recs, lambda r: (r["Sentiment"], r["Famille"]),
        mcc_min_override=0.0, fallback_tous_mcc_positif=True,
    )
    if sig_par_ms_0:
        couples_0 = sorted(sig_par_ms_0.keys())
        col_labels_0 = [f"{s} | {m}" for s, m in couples_0]
        feats_0 = sorted(set().union(*(r["Feat_Freq"].keys() for rs in sig_par_ms_0.values() for r in rs)))
        mat_0 = pd.DataFrame(
            {f"{s} | {m}": _moyenne_ponderee_dict(sig_par_ms_0[(s, m)], "Feat_Freq", feats_0, True) for s, m in couples_0},
            index=feats_0,
        )
        mat_0["Modalite"] = ["fNIRS" if "fNIRS" in f else "Physio" for f in mat_0.index]

        simil_rows = []
        for mod in ["Physio", "fNIRS"]:
            sm0 = mat_0[mat_0["Modalite"] == mod][col_labels_0]
            if len(col_labels_0) >= 2:
                corr_m = sm0.corr()
                for i in range(len(col_labels_0)):
                    for j in range(i + 1, len(col_labels_0)):
                        s1, f1 = col_labels_0[i].split(" | ", 1)
                        s2, f2 = col_labels_0[j].split(" | ", 1)
                        t1, t2 = set(sm0[col_labels_0[i]].nlargest(15).index), set(sm0[col_labels_0[j]].nlargest(15).index)
                        simil_rows.append({
                            "Modalite": mod, "Couple_1": col_labels_0[i], "Couple_2": col_labels_0[j],
                            "Meme_Sentiment": s1 == s2, "Correlation_Pearson": round(corr_m.iloc[i, j], 3),
                            "Jaccard_Top15": round(len(t1 & t2) / len(t1 | t2), 3),
                        })

                plt.figure(figsize=(max(8, 1.0 * len(col_labels_0) + 2.5), max(6.2, 0.82 * len(col_labels_0) + 2.0)))
                sns.heatmap(corr_m, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.1, vmax=1.0, linewidths=0.5,
                            cbar_kws={"label": "Corrélation de Pearson entre modèles"})
                plt.title(f"[{onglet} — {mod}] Similarité des caractéristiques entre (Sentiment × Modèle)\n({label_cal} | Seuil MCC > 0.00, SVM inclus)", fontweight="bold")
                plt.xticks(rotation=35, ha="right")
                plt.yticks(rotation=0)
                plt.tight_layout()
                plt.savefig(output_dir / f"{onglet}_07_similarite_modeles_{mod}.png", dpi=200, bbox_inches="tight")
                plt.close()

        if simil_rows:
            pd.DataFrame(simil_rows).to_excel(writer, sheet_name=f"{onglet}_Simil_Mod", index=False)

    # Figures 06 : 1 heatmap claire par SENTIMENT × MODALITÉ (colonnes = Modèles significatifs avec MCC > 0.25)
    for sent in sorted({s for s, _ in couples}):
        cols_s = [c for c in col_labels if c.startswith(f"{sent} | ")]
        mod_names = [c.split(" | ", 1)[1] for c in cols_s]
        if not mod_names:
            continue

        for mod in ["Physio", "fNIRS"]:
            sm = mat[mat["Modalite"] == mod][cols_s].copy()
            sm.columns = mod_names
            top_f = []
            for m_name in mod_names:
                for f in sm[m_name].nlargest(6).index:
                    if f not in top_f:
                        top_f.append(f)
            if not top_f:
                continue

            plot_df = sm.loc[top_f].copy()
            plot_df = (
                plot_df.assign(_dom=plot_df.idxmax(axis=1), _max=plot_df.max(axis=1))
                .sort_values(["_dom", "_max"], ascending=[True, False])
                .drop(columns=["_dom", "_max"])
            )
            plt.figure(figsize=(max(8.5, 2.3 * len(mod_names) + 4.8), 0.44 * len(plot_df) + 2.2))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {sent} — {mod}] Meilleures caractéristiques par Modèle\n({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=15, ha="right")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_06_features_{sent}_{mod}_par_Modele.png", dpi=200, bbox_inches="tight")
            plt.close()


# =============================================================================
# 3. MEILLEURES CARACTÉRISTIQUES POUR CHAQUE SENTIMENT PAR DATASET
# =============================================================================
def analyser_features_par_dataset_et_sentiment(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """Compare les caractéristiques par Sentiment × Dataset + transformations temporelles + robustesse."""
    sig_par_ds, journal = filtrer_runs_mcc_et_sig(recs, lambda r: (r["DS_Label"], r["Sentiment"]))
    print(f"[{onglet}] Features Dataset×Sentiment (MCC > {SEUIL_MCC_MIN_FEATURES:.2f}) — {len(sig_par_ds)} couples retenus")
    if not sig_par_ds:
        return

    couples = sorted(sig_par_ds.keys())
    col_labels = sorted([f"{sent} | {ds}" for ds, sent in couples])
    toutes_feats = sorted(set().union(*(r["Feat_Freq"].keys() for rs in sig_par_ds.values() for r in rs)))

    mat = pd.DataFrame(
        {f"{sent} | {ds}": _moyenne_ponderee_dict(sig_par_ds[(ds, sent)], "Feat_Freq", toutes_feats, True) for ds, sent in couples},
        index=toutes_feats,
    )
    mat.index.name = "Feature"
    mat["Modalite"] = ["fNIRS" if "fNIRS" in f else "Physio" for f in mat.index]
    mat["Transformation"] = [get_prefix_transformation(f) for f in mat.index]

    sous_dir = output_dir / "par_dataset"
    sous_dir.mkdir(parents=True, exist_ok=True)

    # Exports Excel + matrice de similarité (Figure 10)
    top10_rows, simil_rows = [], []
    for mod in ["Physio", "fNIRS"]:
        sm = mat[mat["Modalite"] == mod][col_labels]
        for col in col_labels:
            sent, ds = col.split(" | ", 1)
            for rg, (feat, val) in enumerate(sm[col].nlargest(10).items(), start=1):
                top10_rows.append({"Modalite": mod, "Sentiment": sent, "Dataset": ds, "Rang": rg, "Feature": feat, "Taux_MCC_pct": round(val, 1)})

        if len(col_labels) >= 2:
            corr_m = sm.corr()
            for i in range(len(col_labels)):
                for j in range(i + 1, len(col_labels)):
                    s1, d1 = col_labels[i].split(" | ", 1)
                    s2, d2 = col_labels[j].split(" | ", 1)
                    t1, t2 = set(sm[col_labels[i]].nlargest(15).index), set(sm[col_labels[j]].nlargest(15).index)
                    rel = "Même sentiment / DS diff" if (s1 == s2 and d1 != d2) else ("Même DS / Sentiments diff" if (d1 == d2 and s1 != s2) else "DS et sentiment diff")
                    simil_rows.append({
                        "Modalite": mod, "Couple_1": col_labels[i], "Couple_2": col_labels[j],
                        "Type_Relation": rel, "Correlation_Pearson": round(corr_m.iloc[i, j], 3),
                        "Jaccard_Top15": round(len(t1 & t2) / len(t1 | t2), 3),
                    })

            plt.figure(figsize=(max(8, 1.05 * len(col_labels) + 2.5), max(6.5, 0.85 * len(col_labels) + 2)))
            sns.heatmap(corr_m, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.1, vmax=1.0, linewidths=0.5,
                        cbar_kws={"label": "Corrélation de Pearson"})
            plt.title(f"[{onglet} — {mod}] Similarité des caractéristiques (Sentiment × Dataset, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.xticks(rotation=35, ha="right")
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_10_similarite_ds_x_sent_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

    pd.DataFrame(top10_rows).to_excel(writer, sheet_name=f"{onglet}_DSxS_Top10", index=False)
    if simil_rows:
        pd.DataFrame(simil_rows).to_excel(writer, sheet_name=f"{onglet}_DSxS_Simil", index=False)

    # Figures 08 : 1 graphe par SENTIMENT × MODALITÉ (colonnes = Datasets)
    for sent in sorted({s for _, s in couples}):
        cols_s = [c for c in col_labels if c.startswith(f"{sent} | ")]
        ds_names = [c.split(" | ", 1)[1] for c in cols_s]
        if len(ds_names) < 2:
            continue
        for mod in ["Physio", "fNIRS"]:
            sm = mat[mat["Modalite"] == mod][cols_s].copy()
            sm.columns = ds_names
            top_f = []
            for ds in ds_names:
                for f in sm[ds].nlargest(6).index:
                    if f not in top_f:
                        top_f.append(f)
            if not top_f:
                continue
            plot_df = sm.loc[top_f].copy()
            plot_df = (
                plot_df.assign(_dom=plot_df.idxmax(axis=1), _max=plot_df.max(axis=1))
                .sort_values(["_dom", "_max"], ascending=[True, False])
                .drop(columns=["_dom", "_max"])
            )
            plt.figure(figsize=(max(8.5, 2.5 * len(ds_names) + 5.0), 0.44 * len(plot_df) + 2.2))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {sent} — {mod}] Caractéristiques par Dataset ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=15, ha="right")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_08_features_{sent}_{mod}_par_DS.png", dpi=200, bbox_inches="tight")
            plt.close()

    # Figures 09 : 1 graphe par DATASET × MODALITÉ (colonnes = Sentiments)
    for ds in sorted({d for d, _ in couples}):
        cols_d = [c for c in col_labels if c.endswith(f" | {ds}")]
        sent_names = [c.split(" | ", 1)[0] for c in cols_d]
        if len(sent_names) < 2:
            continue
        for mod in ["Physio", "fNIRS"]:
            sm = mat[mat["Modalite"] == mod][cols_d].copy()
            sm.columns = sent_names
            top_f = []
            for s in sent_names:
                for f in sm[s].nlargest(6).index:
                    if f not in top_f:
                        top_f.append(f)
            if not top_f:
                continue
            plot_df = sm.loc[top_f].copy()
            plot_df = (
                plot_df.assign(_dom=plot_df.idxmax(axis=1), _max=plot_df.max(axis=1))
                .sort_values(["_dom", "_max"], ascending=[True, False])
                .drop(columns=["_dom", "_max"])
            )
            plt.figure(figsize=(max(8.5, 2.2 * len(sent_names) + 5.0), 0.44 * len(plot_df) + 2.2))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {ds} — {mod}] Caractéristiques par Sentiment ({label_cal})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=0)
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_09_features_{slugify(ds)}_{mod}_par_Sent.png", dpi=200, bbox_inches="tight")
            plt.close()

    # Figures 11 & 12 : Transformations temporelles par Dataset + Features robustes inter-datasets
    datasets = sorted({d for d, _ in couples})
    if len(datasets) >= 2:
        mat_ds = pd.DataFrame(index=toutes_feats)
        mat_ds["Modalite"] = mat["Modalite"]
        mat_ds["Transformation"] = mat["Transformation"]
        for ds in datasets:
            cols_d = [c for c in col_labels if c.endswith(f" | {ds}")]
            mat_ds[ds] = mat[cols_d].mean(axis=1)

        transf_tab = mat_ds.groupby(["Modalite", "Transformation"])[datasets].sum()
        for mod in transf_tab.index.get_level_values(0).unique():
            transf_tab.loc[mod] = (transf_tab.loc[mod].div(transf_tab.loc[mod].sum(axis=0), axis=1) * 100.0).values
        transf_tab.round(1).to_excel(writer, sheet_name=f"{onglet}_DS_Transf")

        for mod in ["Physio", "fNIRS"]:
            if mod in transf_tab.index.get_level_values(0):
                transf_tab.loc[mod].T.plot(kind="bar", stacked=True, figsize=(max(7.5, 2.8 * len(datasets) + 2.5), 5.2), colormap="Set2")
                plt.title(f"[{onglet} — {mod}] Part des transformations temporelles par Dataset (%)", fontweight="bold")
                plt.ylabel("Part des sélections (%)")
                plt.xlabel("")
                plt.xticks(rotation=15, ha="right")
                plt.legend(title="Transformation", bbox_to_anchor=(1.02, 1), loc="upper left")
                plt.tight_layout()
                plt.savefig(output_dir / f"{onglet}_11_transformations_ds_{mod}.png", dpi=200, bbox_inches="tight")
                plt.close()

        rob = mat_ds.assign(_min=mat_ds[datasets].min(axis=1)).sort_values("_min", ascending=False).head(15)[datasets]
        plt.figure(figsize=(max(8.5, 2.6 * len(datasets) + 5.0), 6.8))
        sns.heatmap(rob, annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                    cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
        plt.title(f"[{onglet}] Top 15 caractéristiques robustes (communes à tous les Datasets)", fontweight="bold")
        plt.ylabel("")
        plt.xticks(rotation=15, ha="right")
        plt.yticks(fontsize=9.5)
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_12_features_robustes_ds.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Figures 12b & 12c : Caractéristiques les plus ROBUSTES entre Datasets, PAR SENTIMENT
        rob_sent_rows = []
        for sent in sorted({s for _, s in couples}):
            cols_s = [c for c in col_labels if c.startswith(f"{sent} | ")]
            ds_names = [c.split(" | ", 1)[1] for c in cols_s]
            if len(ds_names) < 2:
                continue

            df_s = mat[cols_s].copy()
            df_s.columns = ds_names
            df_s["Modalite"] = mat["Modalite"]
            df_s["Min_Inter_DS"] = df_s[ds_names].min(axis=1)
            df_s["Moy_Inter_DS"] = df_s[ds_names].mean(axis=1)

            # 12b : Top 15 globales (Physio + fNIRS) les plus robustes pour ce Sentiment
            top_rob_all = df_s.sort_values(["Min_Inter_DS", "Moy_Inter_DS"], ascending=False).head(15)
            plot_rob = top_rob_all[ds_names]
            plt.figure(figsize=(max(8.5, 2.5 * len(ds_names) + 5.0), 0.44 * len(plot_rob) + 2.2))
            sns.heatmap(plot_rob, annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {sent}] Top 15 caractéristiques les plus robustes entre Datasets\n({label_cal} | triées par minimum inter-datasets, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=15, ha="right")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_12b_features_robustes_ds_{sent}.png", dpi=200, bbox_inches="tight")
            plt.close()

            # 12c : Top 12 robustes séparées par modalité (Physio / fNIRS) pour ce Sentiment
            for mod in ["Physio", "fNIRS"]:
                sm_rob = df_s[df_s["Modalite"] == mod].sort_values(["Min_Inter_DS", "Moy_Inter_DS"], ascending=False).head(12)
                if sm_rob.empty:
                    continue
                for rg, (feat, r_row) in enumerate(sm_rob.iterrows(), start=1):
                    rob_sent_rows.append({
                        "Sentiment": sent, "Modalite": mod, "Rang": rg, "Feature": feat,
                        "Min_Inter_DS_pct": round(r_row["Min_Inter_DS"], 1),
                        "Moy_Inter_DS_pct": round(r_row["Moy_Inter_DS"], 1),
                    })
                plot_m = sm_rob[ds_names]
                plt.figure(figsize=(max(8.5, 2.5 * len(ds_names) + 5.0), 0.44 * len(plot_m) + 2.2))
                sns.heatmap(plot_m, annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                            cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
                plt.title(f"[{onglet} — {sent} — {mod}] Top 12 caractéristiques robustes entre Datasets ({label_cal})", fontweight="bold")
                plt.ylabel("")
                plt.xticks(rotation=15, ha="right")
                plt.yticks(fontsize=9.5)
                plt.tight_layout()
                plt.savefig(sous_dir / f"{onglet}_12c_features_robustes_ds_{sent}_{mod}.png", dpi=200, bbox_inches="tight")
                plt.close()

        if rob_sent_rows:
            pd.DataFrame(rob_sent_rows).to_excel(writer, sheet_name=f"{onglet}_DSxS_Rob", index=False)


# =============================================================================
# 4. RÉGIONS CÉRÉBRALES & CHROMOPHORES fNIRS (PAR SENTIMENT, DATASET & MODÈLE)
# =============================================================================
def analyser_fnirs_regions_et_chromophores_onglet(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    - Topographie préfrontale Artinis Brite Lite (T3/T4 dorsal, T1/T5 ventral) par Sentiment
    - Régions cérébrales par (Sentiment × Dataset) ET par (Sentiment × Modèle)
    - Chromophores (HbO, HbR, HbT, HbDiff) par Sentiment, par Dataset et par Modèle
    - Matrices détaillées Région × Chromophore (8×4) par Sentiment, par Dataset et par Modèle
    """
    sig_ds_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: (r["DS_Label"], r["Sentiment"]))
    sig_mod_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: (r["Sentiment"], r["Famille"]))
    sig_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: r["Sentiment"])
    if not sig_sent:
        return

    sentiments = sorted(sig_sent.keys())

    # 4a. Topographie bandeau Artinis Brite Lite par Sentiment (Figure 13)
    canaux = list(CANAUX_BRITE_LITE.keys())
    df_ch_tot = pd.DataFrame(0.0, index=canaux, columns=sentiments)
    paires_ch_q = {s: Counter() for s in sentiments}

    for s in sentiments:
        rs = sig_sent[s]
        w_tot = sum(max(r["MCC"], 0.0) for r in rs) or 1.0
        for r in rs:
            w = max(r["MCC"], 0.0) / w_tot
            for ch, val in r["fNIRS_Ch_Local"].items():
                if ch in df_ch_tot.index:
                    df_ch_tot.loc[ch, s] += w * val
            for (c1, c2), val in r["fNIRS_Ch_Pairs"].items():
                if c1 in df_ch_tot.index and c2 in df_ch_tot.index:
                    df_ch_tot.loc[c1, s] += 0.5 * w * val
                    df_ch_tot.loc[c2, s] += 0.5 * w * val
                    paires_ch_q[s][(c1, c2)] += w * val

    df_ch_pct = df_ch_tot.div(df_ch_tot.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0) * 100.0
    meta_df = pd.DataFrame.from_dict(CANAUX_BRITE_LITE, orient="index")
    pd.concat([meta_df[["Region", "Hemi", "Zone", "Axe"]], df_ch_pct.round(1)], axis=1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_Canaux")
    pd.concat([
        df_ch_pct.groupby(meta_df["Hemi"]).sum().rename(index=lambda x: f"Hémisphère {x}"),
        df_ch_pct.groupby(meta_df["Zone"]).sum().rename(index=lambda x: f"Zone {x}"),
        df_ch_pct.groupby(meta_df["Axe"]).sum().rename(index=lambda x: f"Axe {x}"),
    ]).round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_Axes")

    fig, axes = plt.subplots(1, len(sentiments), figsize=(7.2 * len(sentiments), 5.8), squeeze=False)
    axes = axes[0]
    cmap = plt.cm.YlOrRd
    vmin, vmax = 5.0, max(20.0, df_ch_pct.values.max() + 1.0)
    for ax, s in zip(axes, sentiments):
        bandeau = mpatches.FancyBboxPatch((-3.65, -1.78), 7.3, 3.56, boxstyle="round,pad=0.15,rounding_size=1.2", facecolor="#f8fafc", edgecolor="#334155", linewidth=2.0, zorder=0)
        ax.add_patch(bandeau)
        ax.plot([0, 0], [-1.72, 1.72], color="#94a3b8", linestyle="--", linewidth=1.2, zorder=1)
        ax.text(-3.55, 2.08, "Droite participant", fontsize=10, color="#334155", ha="left", fontweight="bold")
        ax.text( 3.55, 2.08, "Gauche participant", fontsize=10, color="#334155", ha="right", fontweight="bold")
        ax.text(0, -2.18, "Bas = Sourcils (Ventral : T1, T5)   |   Haut = Dorsal (T3, T4)", fontsize=8.8, color="#64748b", ha="center")

        tot_p = sum(paires_ch_q[s].values()) or 1.0
        for (c1, c2), val in sorted(paires_ch_q[s].items(), key=lambda x: x[1], reverse=True)[:4]:
            pct_p = 100.0 * val / tot_p
            ax.plot([CANAUX_BRITE_LITE[c1]["x"], CANAUX_BRITE_LITE[c2]["x"]],
                    [CANAUX_BRITE_LITE[c1]["y"], CANAUX_BRITE_LITE[c2]["y"]],
                    color="#2563eb", alpha=0.55, linewidth=1.4 + pct_p / 3.0, zorder=2)

        for opt, (ox, oy) in OPTODES_BRITE_LITE.items():
            is_r = opt.startswith("R")
            ax.scatter(ox, oy, s=260, facecolor="white", edgecolor="#0284c7" if is_r else "#eab308", linewidth=2.2, zorder=3)
            ax.text(ox, oy, opt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0369a1" if is_r else "#a16207", zorder=4)

        for ch, info in CANAUX_BRITE_LITE.items():
            val = df_ch_pct.loc[ch, s]
            norm_v = np.clip((val - vmin) / (vmax - vmin), 0, 1)
            ax.scatter(info["x"], info["y"], s=140 + val * 40, facecolor=cmap(norm_v), edgecolor="#1e293b", linewidth=1.3, zorder=5)
            ax.text(info["x"], info["y"], f"{val:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if norm_v > 0.58 else "#0f172a", zorder=6)
            offset_y = 0.36 if info["Axe"] == "Dorsal" else -0.38
            ax.text(info["x"], info["y"] + offset_y, ch.replace("Rx", "R").replace("Tx", "T"), ha="center", va="center", fontsize=7.8, color="#334155", zorder=6)

        ax.set_title(s, fontsize=14, fontweight="bold", pad=12)
        ax.set_xlim(-4.0, 4.0)
        ax.set_ylim(-2.45, 2.40)
        ax.set_aspect("equal")
        ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06, aspect=42)
    cbar.set_label("Poids du canal (% — hasard = 12.5 %) | Traits bleus = Top 4 corrélations/cohérences")
    fig.suptitle(f"[{onglet}] Cartographie préfrontale Artinis Brite Lite ({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(output_dir / f"{onglet}_13_topographie_fnirs_bandeau.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4a-bis. TOP RÉGIONS CÉRÉBRALES PAR SENTIMENT (Heatmap + Barres classées + Excel)
    reg_sent = pd.DataFrame({
        s: _normaliser_100(_moyenne_ponderee_dict(sig_sent[s], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
        for s in sentiments
    }, index=ORDRE_REGIONS_FNIRS)
    reg_sent_trie = reg_sent.assign(Moyenne=reg_sent.mean(axis=1)).sort_values("Moyenne", ascending=False)
    reg_sent_trie.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_TopRegS")

    # Figure 13b : Heatmap Top Régions cérébrales par Sentiment (triée par poids moyen décroissant)
    plt.figure(figsize=(9.5, 5.6))
    sns.heatmap(
        reg_sent_trie[sentiments], annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.6,
        vmin=5, vmax=max(20.0, reg_sent.values.max()),
        cbar_kws={"label": "Poids de la région (% — hasard uniforme = 12.5 %)"},
    )
    plt.title(f"[{onglet}] Top régions cérébrales utilisées par Sentiment\n({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
    plt.ylabel("")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_13b_top_regions_par_sentiment_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 13c : Classement des régions cérébrales par Sentiment (barres horizontales)
    fig, axes = plt.subplots(1, len(sentiments), figsize=(6.8 * len(sentiments), 5.4), squeeze=False)
    axes = axes[0]
    xmax_reg = max(22.0, reg_sent.values.max() * 1.18)
    for ax, s in zip(axes, sentiments):
        ser_s = reg_sent[s].sort_values(ascending=True)
        couleurs_r = ["#dc2626" if v >= 15.0 else ("#f59e0b" if v >= 12.5 else "#64748b") for v in ser_s.values]
        bars = ax.barh(ser_s.index, ser_s.values, color=couleurs_r)
        for bar, val in zip(bars, ser_s.values):
            ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.2, fontweight="bold")
        ax.axvline(12.5, color="gray", linestyle="--", alpha=0.7, label="Hasard (12.5 %)")
        ax.set_xlim(0, xmax_reg)
        ax.set_title(f"{s}", fontweight="bold", fontsize=13)
        ax.set_xlabel("Part des sélections fNIRS (%)")
        ax.legend(loc="lower right", fontsize=8.8)
    fig.suptitle(f"[{onglet}] Classement des régions cérébrales par Sentiment ({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_13c_top_regions_par_sentiment_barres.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4b. Régions cérébrales par (Sentiment × Dataset) — Figure 14a
    if sig_ds_sent:
        reg_ds_sent = pd.DataFrame({
            f"{s} | {ds}": _normaliser_100(_moyenne_ponderee_dict(rs, "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
            for (ds, s), rs in sorted(sig_ds_sent.items(), key=lambda x: (x[0][1], x[0][0]))
        }, index=ORDRE_REGIONS_FNIRS)
        reg_ds_sent.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_Reg_DSxS")

        plt.figure(figsize=(max(10, 1.45 * len(reg_ds_sent.columns) + 3.5), 5.8))
        sns.heatmap(reg_ds_sent, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, vmin=5, vmax=max(20, reg_ds_sent.values.max()),
                    cbar_kws={"label": "Poids de la région (% — hasard = 12.5 %)"})
        plt.title(f"[{onglet}] Régions cérébrales utilisées par (Sentiment × Dataset) — MCC > {SEUIL_MCC_MIN_FEATURES:.2f}", fontweight="bold")
        plt.ylabel("")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_14a_regions_par_sentiment_x_dataset.png", dpi=200, bbox_inches="tight")
        plt.close()

        sous_dir_ds = output_dir / "par_dataset"
        sous_dir_ds.mkdir(parents=True, exist_ok=True)
        for s in sentiments:
            cols_s = [c for c in reg_ds_sent.columns if c.startswith(f"{s} | ")]
            if len(cols_s) >= 2:
                df_d = reg_ds_sent[cols_s].copy()
                df_d.columns = [c.split(" | ", 1)[1] for c in cols_s]
                plt.figure(figsize=(max(8, 2.2 * len(df_d.columns) + 3.5), 5.4))
                sns.heatmap(df_d, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, vmin=5, vmax=max(20, df_d.values.max()),
                            cbar_kws={"label": "Poids de la région (% — hasard = 12.5 %)"})
                plt.title(f"[{onglet} — {s}] Régions cérébrales par Dataset (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
                plt.ylabel("")
                plt.xticks(rotation=15, ha="right")
                plt.tight_layout()
                plt.savefig(sous_dir_ds / f"{onglet}_14d_regions_{s}_par_Dataset.png", dpi=200, bbox_inches="tight")
                plt.close()

    # 4c. Régions cérébrales par (Sentiment × Modèle) — Figure 14b & 14c (par sentiment)
    if sig_mod_sent:
        reg_mod_sent = pd.DataFrame({
            f"{s} | {m}": _normaliser_100(_moyenne_ponderee_dict(rs, "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
            for (s, m), rs in sorted(sig_mod_sent.items())
        }, index=ORDRE_REGIONS_FNIRS)
        reg_mod_sent.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_Reg_MxS")

        plt.figure(figsize=(max(10, 1.35 * len(reg_mod_sent.columns) + 3.5), 5.8))
        sns.heatmap(reg_mod_sent, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, vmin=5, vmax=max(20, reg_mod_sent.values.max()),
                    cbar_kws={"label": "Poids de la région (% — hasard = 12.5 %)"})
        plt.title(f"[{onglet}] Régions cérébrales utilisées par (Sentiment × Modèle) — MCC > {SEUIL_MCC_MIN_FEATURES:.2f}", fontweight="bold")
        plt.ylabel("")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_14b_regions_par_sentiment_x_modele.png", dpi=200, bbox_inches="tight")
        plt.close()

        sous_dir_mod = output_dir / "par_modele"
        sous_dir_mod.mkdir(parents=True, exist_ok=True)
        for s in sentiments:
            cols_s = [c for c in reg_mod_sent.columns if c.startswith(f"{s} | ")]
            if len(cols_s) >= 2:
                df_m = reg_mod_sent[cols_s].copy()
                df_m.columns = [c.split(" | ", 1)[1] for c in cols_s]
                plt.figure(figsize=(max(8, 2.0 * len(df_m.columns) + 3.5), 5.4))
                sns.heatmap(df_m, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, vmin=5, vmax=max(20, df_m.values.max()),
                            cbar_kws={"label": "Poids de la région (% — hasard = 12.5 %)"})
                plt.title(f"[{onglet} — {s}] Régions cérébrales par Modèle (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
                plt.ylabel("")
                plt.xticks(rotation=15, ha="right")
                plt.tight_layout()
                plt.savefig(sous_dir_mod / f"{onglet}_14c_regions_{s}_par_Modele.png", dpi=200, bbox_inches="tight")
                plt.close()

    # 4d. Chromophores en activité locale pure (hasard = 25 % chacun) : par Sentiment, Dataset & Modèle
    ch_sent = pd.DataFrame({
        s: _normaliser_100(_moyenne_ponderee_dict(sig_sent[s], "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES, False))
        for s in sentiments
    }, index=ORDRE_CHROMOPHORES)
    ch_sent.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_ChromoS")

    ax = ch_sent.T.plot(kind="bar", figsize=(9.5, 5.2), color=["#dc2626", "#2563eb", "#16a34a", "#d97706"], width=0.72)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=9)
    plt.axhline(25.0, color="gray", linestyle="--", alpha=0.7, label="Hasard uniforme (25 %)")
    plt.title(f"[{onglet}] Chromophores fNIRS (activité locale) par Sentiment — MCC > {SEUIL_MCC_MIN_FEATURES:.2f}", fontweight="bold")
    plt.ylabel("Part des sélections locales (%)")
    plt.xlabel("")
    plt.xticks(rotation=0)
    plt.ylim(0, max(50, ch_sent.values.max() + 7))
    plt.legend(title="Chromophore", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_15a_chromophores_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Par Dataset
    ds_list_all = sorted({ds for ds, _ in sig_ds_sent})
    if ds_list_all:
        ch_ds = pd.DataFrame(0.0, index=ORDRE_CHROMOPHORES, columns=ds_list_all)
        for ds in ds_list_all:
            series_d = [_normaliser_100(_moyenne_ponderee_dict(rs, "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES, False))
                        for (d, _), rs in sig_ds_sent.items() if d == ds]
            ch_ds[ds] = pd.concat(series_d, axis=1).mean(axis=1)
        ch_ds.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_ChromoD")

        ax = ch_ds.T.plot(kind="bar", figsize=(max(9, 2.8 * len(ds_list_all) + 2.5), 5.2), color=["#dc2626", "#2563eb", "#16a34a", "#d97706"], width=0.72)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=9)
        plt.axhline(25.0, color="gray", linestyle="--", alpha=0.7, label="Hasard uniforme (25 %)")
        plt.title(f"[{onglet}] Chromophores fNIRS (activité locale) par Dataset", fontweight="bold")
        plt.ylabel("Part des sélections locales (%)")
        plt.xlabel("")
        plt.xticks(rotation=15, ha="right")
        plt.ylim(0, max(48, ch_ds.values.max() + 7))
        plt.legend(title="Chromophore", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_15b_chromophores_par_dataset.png", dpi=200, bbox_inches="tight")
        plt.close()

    # Par Modèle
    mods_all = sorted({m for _, m in sig_mod_sent})
    if mods_all:
        ch_mod = pd.DataFrame(0.0, index=ORDRE_CHROMOPHORES, columns=mods_all)
        for m in mods_all:
            series_m = [_normaliser_100(_moyenne_ponderee_dict(rs, "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES, False))
                        for (_, fm), rs in sig_mod_sent.items() if fm == m]
            ch_mod[m] = pd.concat(series_m, axis=1).mean(axis=1)
        ch_mod.round(1).to_excel(writer, sheet_name=f"{onglet}_fNIRS_ChromoM")

        ax = ch_mod.T.plot(kind="bar", figsize=(max(9, 2.5 * len(mods_all) + 2.5), 5.2), color=["#dc2626", "#2563eb", "#16a34a", "#d97706"], width=0.72)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=9)
        plt.axhline(25.0, color="gray", linestyle="--", alpha=0.7, label="Hasard uniforme (25 %)")
        plt.title(f"[{onglet}] Chromophores fNIRS (activité locale) par Modèle", fontweight="bold")
        plt.ylabel("Part des sélections locales (%)")
        plt.xlabel("")
        plt.xticks(rotation=15, ha="right")
        plt.ylim(0, max(48, ch_mod.values.max() + 7))
        plt.legend(title="Chromophore", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_15c_chromophores_par_modele.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 4e. Matrices détaillées RÉGION × CHROMOPHORE (8×4) : par Sentiment, par Dataset & par Modèle
    def _matrice_rc(runs) -> pd.DataFrame:
        w = np.array([max(r["MCC"], 0.0) for r in runs], dtype=float)
        mat = pd.DataFrame(0.0, index=ORDRE_REGIONS_FNIRS, columns=ORDRE_CHROMOPHORES)
        for reg in ORDRE_REGIONS_FNIRS:
            for ch in ORDRE_CHROMOPHORES:
                vals = np.array([r["fNIRS_RC_Local"].get((reg, ch), 0.0) for r in runs], dtype=float)
                mat.loc[reg, ch] = float(np.average(vals, weights=w)) if w.sum() > 0 else 0.0
        tot = mat.values.sum()
        return (mat / tot * 100.0) if tot > 0 else mat

    mats_ds_s = {k: _matrice_rc(rs) for k, rs in sig_ds_sent.items()}
    mats_mod_s = {k: _matrice_rc(rs) for k, rs in sig_mod_sent.items()}
    vmax_rc = max(12.5, max((m.values.max() for m in list(mats_ds_s.values()) + list(mats_mod_s.values())), default=12.5))

    sous_dir_rc = output_dir / "rc_details"  
    sous_dir_rc.mkdir(parents=True, exist_ok=True)
    lignes_rc_sent, lignes_rc_ds, lignes_rc_mod = [], [], []

    for sent in sentiments:
        ds_for_s = sorted([ds for ds, q in sig_ds_sent if q == sent])
        mod_for_s = sorted([m for q, m in sig_mod_sent if q == sent])

        # Juste par Sentiment (moyenne équipondérée des datasets)
        mat_s = sum(mats_ds_s[(ds, sent)] for ds in ds_for_s) / len(ds_for_s) if ds_for_s else _matrice_rc(sig_sent[sent])
        _tracer_heatmap_rc_avec_marges(
            mat_s, f"[{onglet} — {sent}] Profil Région × Chromophore ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})",
            output_dir / f"{onglet}_16_RC_sentiment_{sent}.png", vmax=vmax_rc,
        )
        df_s = mat_s.copy()
        df_s["Total_Region_pct"] = df_s.sum(axis=1)
        df_s.insert(0, "Sentiment", sent)
        df_s.insert(1, "Region", df_s.index)
        lignes_rc_sent.append(df_s.reset_index(drop=True))

        # Par Dataset (détails individuels + panneaux côte à côte Figure 17)
        if ds_for_s:
            for ds in ds_for_s:
                m_ds = mats_ds_s[(ds, sent)]
                _tracer_heatmap_rc_avec_marges(
                    m_ds, f"[{onglet} — {sent} | {ds}] Région × Chromophore (n={len(sig_ds_sent[(ds, sent)])})",
                    sous_dir_rc / f"{onglet}_RC_{sent}_DS_{slugify(ds)}.png", vmax=vmax_rc,
                )
                df_d = m_ds.copy()
                df_d["Total_Region_pct"] = df_d.sum(axis=1)
                df_d.insert(0, "Sentiment", sent)
                df_d.insert(1, "Dataset", ds)
                df_d.insert(2, "Region", df_d.index)
                lignes_rc_ds.append(df_d.reset_index(drop=True))

            n_ds = len(ds_for_s)
            fig, axes = plt.subplots(1, n_ds, figsize=(5.4 * n_ds + 1.8, 5.6), sharey=True, squeeze=False)
            axes = axes[0]
            for idx, (ax, ds) in enumerate(zip(axes, ds_for_s)):
                m_ds = mats_ds_s[(ds, sent)]
                sns.heatmap(m_ds, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, vmin=0, vmax=vmax_rc, ax=ax,
                            cbar=(idx == n_ds - 1), cbar_kws={"label": "Part locale (%)"} if idx == n_ds - 1 else None)
                tc = m_ds.sum(axis=0)
                ax.set_xticklabels([f"{c}\n({tc[c]:.0f}%)" for c in m_ds.columns], rotation=0, fontsize=9.5)
                ax.set_title(f"{ds}\n(n={len(sig_ds_sent[(ds, sent)])} runs)", fontweight="bold", fontsize=10.5)
                ax.set_ylabel("")
            fig.suptitle(f"[{onglet} — {sent}] Région × Chromophore par Dataset (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold", y=1.03)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_17_RC_comparaison_DS_{sent}.png", dpi=200, bbox_inches="tight")
            plt.close()

        # Par Modèle (panneaux côte à côte Figure 18)
        if mod_for_s:
            for fm in mod_for_s:
                m_fm = mats_mod_s[(sent, fm)]
                df_m = m_fm.copy()
                df_m["Total_Region_pct"] = df_m.sum(axis=1)
                df_m.insert(0, "Sentiment", sent)
                df_m.insert(1, "Famille_Modele", fm)
                df_m.insert(2, "Region", df_m.index)
                lignes_rc_mod.append(df_m.reset_index(drop=True))

            n_m = len(mod_for_s)
            fig, axes = plt.subplots(1, n_m, figsize=(5.2 * n_m + 1.8, 5.6), sharey=True, squeeze=False)
            axes = axes[0]
            for idx, (ax, fm) in enumerate(zip(axes, mod_for_s)):
                m_fm = mats_mod_s[(sent, fm)]
                sns.heatmap(m_fm, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, vmin=0, vmax=vmax_rc, ax=ax,
                            cbar=(idx == n_m - 1), cbar_kws={"label": "Part locale (%)"} if idx == n_m - 1 else None)
                tc = m_fm.sum(axis=0)
                ax.set_xticklabels([f"{c}\n({tc[c]:.0f}%)" for c in m_fm.columns], rotation=0, fontsize=9.5)
                ax.set_title(f"{fm}\n(n={len(sig_mod_sent[(sent, fm)])} runs)", fontweight="bold", fontsize=10.5)
                ax.set_ylabel("")
            fig.suptitle(f"[{onglet} — {sent}] Région × Chromophore par Modèle (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold", y=1.03)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_18_RC_comparaison_Modele_{sent}.png", dpi=200, bbox_inches="tight")
            plt.close()

    if lignes_rc_sent:
        pd.concat(lignes_rc_sent, ignore_index=True).round(1).to_excel(writer, sheet_name=f"{onglet}_RC_ParSent", index=False)
    if lignes_rc_ds:
        pd.concat(lignes_rc_ds, ignore_index=True).round(1).to_excel(writer, sheet_name=f"{onglet}_RC_ParDSxS", index=False)
    if lignes_rc_mod:
        pd.concat(lignes_rc_mod, ignore_index=True).round(1).to_excel(writer, sheet_name=f"{onglet}_RC_ParModxS", index=False)


# =============================================================================
# 5. CORRÉLATIONS / CONNECTIVITÉ fNIRS (PAR SENTIMENT, PAR DATASET & PAR MODÈLE)
# =============================================================================
def analyser_correlations_fnirs(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    Analyse dédiée aux corrélations / cohérences inter-régions fNIRS (28 paires de régions) :
    - Matrices symétriques 8 Régions × 8 Régions par Sentiment (19a)
    - Top paires de corrélations par Sentiment (19b)
    - Top paires de corrélations par Dataset pour chaque Sentiment (20)
    - Top paires de corrélations par Modèle pour chaque Sentiment (21)
    - Bilan Intra-Droit / Intra-Gauche / Inter-Hémisphérique & Corrélation vs Cohérence (22)
    """
    sig_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: r["Sentiment"])
    sig_ds_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: (r["DS_Label"], r["Sentiment"]))
    sig_mod_sent, _ = filtrer_runs_mcc_et_sig(recs, lambda r: (r["Sentiment"], r["Famille"]))
    if not sig_sent:
        return

    sentiments = sorted(sig_sent.keys())
    toutes_paires = sorted(set().union(*(r["fNIRS_Corr_Pairs_Reg"].keys() for rs in sig_sent.values() for r in rs)))
    if not toutes_paires:
        return

    def _paires_pct(runs) -> pd.Series:
        s = _moyenne_ponderee_dict(runs, "fNIRS_Corr_Pairs_Reg", toutes_paires, False)
        return _normaliser_100(s)

    # 5a. Top corrélations par Sentiment + Matrices 8×8 par Sentiment (Figures 19a & 19b)
    df_corr_sent = pd.DataFrame({s: _paires_pct(sig_sent[s]) for s in sentiments})
    df_corr_sent.index = [_nom_paire_regions(p) for p in df_corr_sent.index]
    df_corr_sent["Moyenne"] = df_corr_sent.mean(axis=1)
    df_corr_sent.sort_values("Moyenne", ascending=False).round(1).to_excel(writer, sheet_name=f"{onglet}_Corr_TopSent")

    # 19a : Matrices 8×8 (1 panneau par sentiment)
    fig, axes = plt.subplots(1, len(sentiments), figsize=(7.0 * len(sentiments), 6.2), squeeze=False)
    axes = axes[0]
    mats_8x8 = {}
    vmax_8 = 10.0
    for s in sentiments:
        ser = _paires_pct(sig_sent[s])
        m8 = pd.DataFrame(0.0, index=ORDRE_REGIONS_FNIRS, columns=ORDRE_REGIONS_FNIRS)
        for (r1, r2), val in ser.items():
            if r1 in m8.index and r2 in m8.columns:
                m8.loc[r1, r2] += val
                m8.loc[r2, r1] += val
        np.fill_diagonal(m8.values, np.nan)
        mats_8x8[s] = m8
        vmax_8 = max(vmax_8, float(np.nanmax(m8.values)))

    for idx, (ax, s) in enumerate(zip(axes, sentiments)):
        sns.heatmap(
            mats_8x8[s], annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=vmax_8,
            linewidths=0.5, ax=ax, cbar=(idx == len(sentiments) - 1),
            cbar_kws={"label": "Part de la connectivité (% — hasard = 3.6 %)"} if idx == len(sentiments) - 1 else None,
        )
        ax.set_title(f"{s}", fontweight="bold", fontsize=13)
        ax.tick_params(axis="x", rotation=40, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)
        if idx > 0:
            ax.set_yticklabels([])
    fig.suptitle(f"[{onglet}] Matrices de corrélation / cohérence fNIRS (8 Régions × 8 Régions, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_19a_matrices_correlations_regions.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 19b : Heatmap des Top paires de corrélations par Sentiment
    top_p_sent = []
    for s in sentiments:
        for p in df_corr_sent[s].nlargest(6).index:
            if p not in top_p_sent:
                top_p_sent.append(p)
    plot_cs = df_corr_sent.loc[top_p_sent, sentiments]
    plt.figure(figsize=(10.5, 0.45 * len(plot_cs) + 2.4))
    sns.heatmap(plot_cs, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                cbar_kws={"label": "Part des sélections de connectivité (% — hasard = 3.6 %)"})
    plt.title(f"[{onglet}] Corrélations / Cohérences fNIRS les plus utilisées par Sentiment ({label_cal})", fontweight="bold")
    plt.ylabel("")
    plt.yticks(fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_19b_top_correlations_par_sentiment.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 19c : Classement des Top 10 corrélations / cohérences fNIRS par Sentiment (barres horizontales)
    n_top_corr = min(10, len(df_corr_sent))
    fig, axes = plt.subplots(1, len(sentiments), figsize=(7.6 * len(sentiments), 0.55 * n_top_corr + 2.4), squeeze=False)
    axes = axes[0]
    hasard_corr = 100.0 / 28.0  # 28 paires possibles entre les 8 régions (~3.6 %)
    xmax_corr = max(12.0, df_corr_sent[sentiments].values.max() * 1.22)

    for ax, s in zip(axes, sentiments):
        ser_s = df_corr_sent[s].nlargest(n_top_corr).sort_values(ascending=True)
        couleurs_c = [
            "#dc2626" if v >= 6.0 else ("#f59e0b" if v >= hasard_corr else "#64748b")
            for v in ser_s.values
        ]
        bars = ax.barh(ser_s.index, ser_s.values, color=couleurs_c)
        for bar, val in zip(bars, ser_s.values):
            ax.text(val + 0.18, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.0, fontweight="bold")
        ax.axvline(hasard_corr, color="gray", linestyle="--", alpha=0.7, label=f"Hasard ({hasard_corr:.1f} %)")
        ax.set_xlim(0, xmax_corr)
        ax.set_title(f"{s}", fontweight="bold", fontsize=13)
        ax.set_xlabel("Part de la connectivité fNIRS (%)")
        ax.tick_params(axis="y", labelsize=8.8)
        ax.legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        f"[{onglet}] Top {n_top_corr} corrélations / cohérences fNIRS par Sentiment ({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f})",
        fontweight="bold", y=1.03,
    )
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_19c_top_correlations_par_sentiment_barres.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 5b. Corrélations les plus utilisées PAR DATASET (pour chaque Sentiment) — Figure 20
    sous_dir_ds = output_dir / "par_dataset"
    sous_dir_ds.mkdir(parents=True, exist_ok=True)
    rows_corr_ds = []

    for s in sentiments:
        ds_s = sorted([ds for ds, q in sig_ds_sent if q == s])
        if not ds_s:
            continue
        df_d = pd.DataFrame({ds: _paires_pct(sig_ds_sent[(ds, s)]) for ds in ds_s})
        df_d.index = [_nom_paire_regions(p) for p in df_d.index]

        for ds in ds_s:
            for rg, (p_lbl, val) in enumerate(df_d[ds].nlargest(8).items(), start=1):
                rows_corr_ds.append({"Sentiment": s, "Dataset": ds, "Rang": rg, "Paire_Regions": p_lbl, "Part_Conn_pct": round(val, 1)})

        if len(ds_s) >= 2:
            top_p = []
            for ds in ds_s:
                for p in df_d[ds].nlargest(5).index:
                    if p not in top_p:
                        top_p.append(p)
            plot_d = df_d.loc[top_p]
            plt.figure(figsize=(max(9.5, 2.5 * len(ds_s) + 5.2), 0.45 * len(plot_d) + 2.2))
            sns.heatmap(plot_d, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Part de la connectivité (% — hasard = 3.6 %)"})
            plt.title(f"[{onglet} — {s}] Corrélations fNIRS les plus utilisées par Dataset (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=15, ha="right")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir_ds / f"{onglet}_20_correlations_{s}_par_DS.png", dpi=200, bbox_inches="tight")
            plt.close()

    if rows_corr_ds:
        pd.DataFrame(rows_corr_ds).to_excel(writer, sheet_name=f"{onglet}_Corr_ParDS", index=False)

    # 5c. Corrélations les plus utilisées PAR MODÈLE (pour chaque Sentiment) — Figure 21
    sous_dir_mod = output_dir / "par_modele"
    sous_dir_mod.mkdir(parents=True, exist_ok=True)
    rows_corr_mod = []

    for s in sentiments:
        mod_s = sorted([m for q, m in sig_mod_sent if q == s])
        if not mod_s:
            continue
        df_m = pd.DataFrame({m: _paires_pct(sig_mod_sent[(s, m)]) for m in mod_s})
        df_m.index = [_nom_paire_regions(p) for p in df_m.index]

        for m in mod_s:
            for rg, (p_lbl, val) in enumerate(df_m[m].nlargest(8).items(), start=1):
                rows_corr_mod.append({"Sentiment": s, "Famille_Modele": m, "Rang": rg, "Paire_Regions": p_lbl, "Part_Conn_pct": round(val, 1)})

        if len(mod_s) >= 2:
            top_p = []
            for m in mod_s:
                for p in df_m[m].nlargest(5).index:
                    if p not in top_p:
                        top_p.append(p)
            plot_m = df_m.loc[top_p]
            plt.figure(figsize=(max(9.5, 2.3 * len(mod_s) + 5.2), 0.45 * len(plot_m) + 2.2))
            sns.heatmap(plot_m, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Part de la connectivité (% — hasard = 3.6 %)"})
            plt.title(f"[{onglet} — {s}] Corrélations fNIRS les plus utilisées par Modèle (MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=15, ha="right")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir_mod / f"{onglet}_21_correlations_{s}_par_Modele.png", dpi=200, bbox_inches="tight")
            plt.close()

    if rows_corr_mod:
        pd.DataFrame(rows_corr_mod).to_excel(writer, sheet_name=f"{onglet}_Corr_ParMod", index=False)

    # 5d. Bilan Hémisphérique (Intra-Droit / Intra-Gauche / Inter) & Type (Corrélation vs Cohérence) — Figure 22
    hemi_keys = ["Intra-Droit", "Intra-Gauche", "Inter-Hémisphérique"]
    type_keys = ["Corrélation", "Cohérence"]
    df_hemi = pd.DataFrame({s: _normaliser_100(_moyenne_ponderee_dict(sig_sent[s], "fNIRS_Corr_Hemi", hemi_keys, False)) for s in sentiments}, index=hemi_keys)
    df_type = pd.DataFrame({s: _normaliser_100(_moyenne_ponderee_dict(sig_sent[s], "fNIRS_Corr_Type", type_keys, False)) for s in sentiments}, index=type_keys)
    pd.concat([df_hemi, df_type]).round(1).to_excel(writer, sheet_name=f"{onglet}_Corr_Hemi")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
    df_hemi.T.plot(kind="bar", stacked=True, ax=ax1, color=["#2563eb", "#16a34a", "#f59e0b"], width=0.58)
    ax1.set_title("Type spatial de connectivité (%)\n(Hasard : Intra-D 21.4%, Intra-G 21.4%, Inter 57.1%)", fontweight="bold")
    ax1.set_ylabel("Part des sélections (%)")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=0)
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)

    df_type.T.plot(kind="bar", stacked=True, ax=ax2, color=["#0ea5e9", "#8b5cf6"], width=0.58)
    ax2.set_title("Corrélation vs Cohérence spectrale (%)", fontweight="bold")
    ax2.set_ylabel("Part des sélections (%)")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9.5)

    fig.suptitle(f"[{onglet}] Structure de la connectivité fNIRS par Sentiment ({label_cal})", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_22_connectivite_hemis_et_type.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 6. STABILITÉ & HÉTÉROGÉNÉITÉ INTER-PARTICIPANTS (SUJET PAR SUJET)
# =============================================================================
def analyser_stabilite_et_participants(
    recs: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
):
    """Stabilité Jaccard par famille + accord RF vs XGB sur le même participant vs participants différents."""
    if not recs:
        return

    df_stab = pd.DataFrame([{
        "Famille": r["Famille"], "Type_Unite": r["Type_Unite"],
        "Sentiment": r["Sentiment"], "Calibration": r["Calibration"],
        "Jaccard_Stabilite": r["Jaccard_Stabilite"],
    } for r in recs])
    cal_stab = df_stab[df_stab["Calibration"] >= 2]
    if not cal_stab.empty:
        cal_stab.groupby(["Famille", "Type_Unite", "Sentiment"], as_index=False)["Jaccard_Stabilite"].mean().pivot(
            index=["Famille", "Type_Unite"], columns="Sentiment", values="Jaccard_Stabilite"
        ).round(3).to_excel(writer, sheet_name=f"{onglet}_Stab_Jaccard")

    sub = [r for r in recs if r["Type_Unite"] == "Sujet" and r["Config_Features"] == "20 Physio + 20 fNIRS"]
    if not sub:
        return
    max_cal = max(r["Calibration"] for r in sub)
    sub = [r for r in sub if r["Calibration"] == max_cal]

    lignes_acc, lignes_suj = [], []
    for (ds, sent) in sorted({(r["DS_Label"], r["Sentiment"]) for r in sub}):
        rf_l = [r for r in sub if r["DS_Label"] == ds and r["Sentiment"] == sent and r["Famille"] == "Random Forest"]
        xgb_l = [r for r in sub if r["DS_Label"] == ds and r["Sentiment"] == sent and r["Famille"] == "XGBoost"]
        if not rf_l or not xgb_l:
            continue
        rf_d, xgb_d = rf_l[0]["Par_Unite"], xgb_l[0]["Par_Unite"]
        sujets = sorted(set(rf_d.keys()) & set(xgb_d.keys()))
        if len(sujets) < 5:
            continue

        j_meme = [len(rf_d[s] & xgb_d[s]) / len(rf_d[s] | xgb_d[s]) if (rf_d[s] | xgb_d[s]) else 0.0 for s in sujets]
        j_diff, j_intra = [], []
        n_s = len(sujets)
        mat_rf = np.zeros((n_s, n_s))
        for i in range(n_s):
            mat_rf[i, i] = 1.0
            for j in range(i + 1, n_s):
                u_rf = len(rf_d[sujets[i]] | rf_d[sujets[j]])
                val_rf = len(rf_d[sujets[i]] & rf_d[sujets[j]]) / u_rf if u_rf else 0.0
                mat_rf[i, j] = mat_rf[j, i] = val_rf
                j_intra.append(val_rf)
                if (i + j) % 2 == 0:
                    u_c = len(rf_d[sujets[i]] | xgb_d[sujets[j]])
                    j_diff.append(len(rf_d[sujets[i]] & xgb_d[sujets[j]]) / u_c if u_c else 0.0)

        lignes_acc.append({
            "Dataset": ds, "Sentiment": sent, "Nb_Sujets": n_s,
            "Jaccard_MemeSujet_RF_vs_XGB": round(float(np.mean(j_meme)), 3),
            "Jaccard_SujetsDiff_RF_vs_XGB": round(float(np.mean(j_diff)), 3),
            "Jaccard_InterSujets_RF": round(float(np.mean(j_intra)), 3),
            "Ratio_Spec_Individuelle": round(float(np.mean(j_meme) / max(np.mean(j_diff), 1e-6)), 2),
        })
        for i, s in enumerate(sujets):
            lignes_suj.append({
                "Dataset": ds, "Sentiment": sent, "Participant": s,
                "Jaccard_RF_vs_XGB": round(j_meme[i], 3),
                "Similarite_Cohorte_RF": round((mat_rf[i].sum() - 1.0) / max(n_s - 1, 1), 3),
            })

    if not lignes_acc:
        return
    df_acc, df_suj = pd.DataFrame(lignes_acc), pd.DataFrame(lignes_suj)
    df_acc.to_excel(writer, sheet_name=f"{onglet}_Heterog_Suj", index=False)
    recap_suj = df_suj.groupby("Participant", as_index=False)[["Jaccard_RF_vs_XGB", "Similarite_Cohorte_RF"]].mean().sort_values("Similarite_Cohorte_RF").round(3)
    recap_suj.to_excel(writer, sheet_name=f"{onglet}_Profil_Suj", index=False)

    long_a = df_acc.melt(
        id_vars=["Dataset", "Sentiment"],
        value_vars=["Jaccard_MemeSujet_RF_vs_XGB", "Jaccard_SujetsDiff_RF_vs_XGB", "Jaccard_InterSujets_RF"],
        var_name="Comparaison", value_name="Jaccard",
    )
    long_a["Comparaison"] = long_a["Comparaison"].map({
        "Jaccard_MemeSujet_RF_vs_XGB": "Même participant (RF vs XGB)",
        "Jaccard_SujetsDiff_RF_vs_XGB": "Participants différents (RF vs XGB)",
        "Jaccard_InterSujets_RF": "Inter-participants (RF seul)",
    })
    long_a["Contexte"] = long_a["Sentiment"] + "\n(" + long_a["Dataset"] + ")"
    plt.figure(figsize=(max(10.5, 2.3 * long_a["Contexte"].nunique()), 5.6))
    ax = sns.barplot(data=long_a, x="Contexte", y="Jaccard", hue="Comparaison", palette=["#16a34a", "#94a3b8", "#2563eb"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=2, fontsize=8.8)
    plt.title(f"[{onglet}] Spécificité individuelle des features (Calib {max_cal}, 20 Physio + 20 fNIRS)", fontweight="bold")
    plt.ylabel("Indice de Jaccard moyen")
    plt.xlabel("")
    plt.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_23a_specificite_individuelle_sujets.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5.0))
    sns.histplot(recap_suj["Similarite_Cohorte_RF"], bins=18, kde=True, color="#2563eb")
    med = recap_suj["Similarite_Cohorte_RF"].median()
    plt.axvline(med, color="red", linestyle="--", label=f"Médiane = {med:.3f}")
    plt.xlabel("Similarité moyenne (Jaccard RF) du participant avec le reste de la cohorte")
    plt.ylabel("Nombre de participants")
    plt.title(f"[{onglet}] Homogénéité des {len(recap_suj)} participants (Calib {max_cal})", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_23b_distribution_homogeneite_sujets.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 7. COMPARAISON INTER-MODES : BINAIRE vs CONTENEUR (DATASETS COMMUNS)
# =============================================================================
def comparer_binaire_vs_conteneur(
    recs_par_onglet: dict[str, list[dict]],
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """Compare Binaire vs Conteneur sur les datasets communs (features, niveaux fNIRS, régions, chromophores, corrélations)."""
    if not {"Binaire", "Conteneur"}.issubset(set(recs_par_onglet.keys())):
        return

    rb, rc = recs_par_onglet["Binaire"], recs_par_onglet["Conteneur"]
    ds_communs = sorted({r["DS_Label"] for r in rb} & {r["DS_Label"] for r in rc})
    if not ds_communs:
        return

    sig_b, _ = filtrer_runs_mcc_et_sig([r for r in rb if r["DS_Label"] in ds_communs], lambda r: (r["DS_Label"], r["Sentiment"]))
    sig_c, _ = filtrer_runs_mcc_et_sig([r for r in rc if r["DS_Label"] in ds_communs], lambda r: (r["DS_Label"], r["Sentiment"]))
    paires_com = sorted(set(sig_b.keys()) & set(sig_c.keys()))
    if not paires_com:
        return

    all_feats = sorted(set().union(*(r["Feat_Freq"].keys() for p in paires_com for r in sig_b[p] + sig_c[p])))
    mod_map = pd.Series(["fNIRS" if "fNIRS" in f else "Physio" for f in all_feats], index=all_feats)

    # 7a. Accord exact par (Dataset × Sentiment × Modalité) — Figure 24
    rows_acc = []
    prof_b, prof_c = {}, {}
    for p in paires_com:
        ds, sent = p
        pb = _moyenne_ponderee_dict(sig_b[p], "Feat_Freq", all_feats, True)
        pc = _moyenne_ponderee_dict(sig_c[p], "Feat_Freq", all_feats, True)
        prof_b[p], prof_c[p] = pb, pc
        for mod in ["Physio", "fNIRS"]:
            sb, sc = pb[mod_map == mod], pc[mod_map == mod]
            t1, t2 = set(sb.nlargest(15).index), set(sc.nlargest(15).index)
            rows_acc.append({
                "Modalite": mod, "Dataset": ds, "Sentiment": sent,
                "Pearson_r": round(sb.corr(sc), 3),
                "Communes_Top15": len(t1 & t2),
                "Jaccard_Top15": round(len(t1 & t2) / len(t1 | t2), 3),
            })
    df_acc = pd.DataFrame(rows_acc)
    df_acc.to_excel(writer, sheet_name="Bin_vs_Con_Accord", index=False)

    df_acc["Etiquette"] = df_acc["Sentiment"] + "\n(" + df_acc["Dataset"] + ")"
    plt.figure(figsize=(max(10, 1.75 * df_acc["Etiquette"].nunique()), 5.5))
    ax = sns.barplot(data=df_acc, x="Etiquette", y="Pearson_r", hue="Modalite", palette=["#2563eb", "#ea580c"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=3, fontsize=9.5, fontweight="bold")
    plt.ylim(0, 1.05)
    plt.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    plt.title(f"Accord des caractéristiques : Binaire vs Conteneur ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
    plt.ylabel("Corrélation de Pearson (r)")
    plt.xlabel("")
    plt.xticks(rotation=12, ha="right")
    plt.legend(title="Modalité", loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "Comparaison_24_accord_Binaire_vs_Conteneur.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 7b. Heatmaps Binaire vs Conteneur par Sentiment × Modalité (Figures 25)
    sentiments = sorted({s for _, s in paires_com})
    detail_rows = []
    for sent in sentiments:
        ds_s = [ds for ds, q in paires_com if q == sent]
        pb_s = pd.concat([prof_b[(ds, sent)] for ds in ds_s], axis=1).mean(axis=1)
        pc_s = pd.concat([prof_c[(ds, sent)] for ds in ds_s], axis=1).mean(axis=1)
        df_s = pd.DataFrame({"Sentiment": sent, "Modalite": mod_map, "Binaire_pct": pb_s, "Conteneur_pct": pc_s, "Min_BC": np.minimum(pb_s, pc_s)})
        for mod in ["Physio", "fNIRS"]:
            sm = df_s[df_s["Modalite"] == mod]
            detail_rows.append(sm.assign(_m=sm[["Binaire_pct", "Conteneur_pct"]].max(axis=1)).sort_values("_m", ascending=False).head(25).drop(columns="_m").reset_index().rename(columns={"index": "Feature"}))
            feats_sel = []
            for col in ["Binaire_pct", "Conteneur_pct"]:
                for f in sm[col].nlargest(6).index:
                    if f not in feats_sel:
                        feats_sel.append(f)
            if not feats_sel:
                continue
            plot_df = sm.loc[feats_sel, ["Binaire_pct", "Conteneur_pct"]].copy()
            plot_df.columns = ["Binaire (2 classes)", "Conteneur (3 classes)"]
            plot_df = plot_df.loc[sm.loc[feats_sel].sort_values("Min_BC", ascending=False).index]
            plt.figure(figsize=(9.5, 0.44 * len(plot_df) + 2.2))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "Taux pondéré MCC (%)"})
            plt.title(f"[{sent} — {mod}] Binaire vs Conteneur (r = {sm['Binaire_pct'].corr(sm['Conteneur_pct']):.2f})", fontweight="bold")
            plt.ylabel("")
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(output_dir / f"Comparaison_25_Bin_vs_Con_{sent}_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()
    pd.concat(detail_rows, ignore_index=True).round(1).to_excel(writer, sheet_name="Bin_vs_Con_Feat", index=False)

    # 7c. Progression de la reproductibilité fNIRS selon le niveau d'agrégation (Figure 26)
    niveaux = [
        ("Feat_Freq", "1. Feature exacte\n(fNIRS)", False, True),
        ("Base_Freq", "2. Sans préfixe\n(fNIRS)", False, True),
        ("fNIRS_RC_Local", "3. Région × Chromo\n(32 couples)", True, False),
        ("fNIRS_Reg_All", "4. Région cérébrale\n(8 régions)", True, False),
        ("fNIRS_Chromo_Local", "5. Chromophore seul\n(4 signaux)", True, False),
    ]
    rows_prog = []
    for field, lbl, norm, fnirs_only in niveaux:
        cles = sorted(set().union(*(r[field].keys() for p in paires_com for r in sig_b[p] + sig_c[p])))
        if fnirs_only:
            cles = [k for k in cles if "fNIRS" in str(k)]
        if len(cles) < 2:
            continue
        vb = {p: (_normaliser_100(_moyenne_ponderee_dict(sig_b[p], field, cles, False)) if norm else _moyenne_ponderee_dict(sig_b[p], field, cles, False)) for p in paires_com}
        vc = {p: (_normaliser_100(_moyenne_ponderee_dict(sig_c[p], field, cles, False)) if norm else _moyenne_ponderee_dict(sig_c[p], field, cles, False)) for p in paires_com}
        r_bc = [vb[p].corr(vc[p]) for p in paires_com]
        r_ds_b, r_ds_c = [], []
        if len(ds_communs) >= 2:
            for s in sentiments:
                for i in range(len(ds_communs)):
                    for j in range(i + 1, len(ds_communs)):
                        p1, p2 = (ds_communs[i], s), (ds_communs[j], s)
                        if p1 in vb and p2 in vb:
                            r_ds_b.append(vb[p1].corr(vb[p2]))
                        if p1 in vc and p2 in vc:
                            r_ds_c.append(vc[p1].corr(vc[p2]))
        rows_prog.append({
            "Niveau": lbl.replace("\n", " "), "Label_Plot": lbl, "Nb_Elements": len(cles),
            "Accord_Bin_vs_Con_r": round(float(np.nanmean(r_bc)), 3),
            "Accord_InterDS_Bin_r": round(float(np.nanmean(r_ds_b)), 3) if r_ds_b else np.nan,
            "Accord_InterDS_Con_r": round(float(np.nanmean(r_ds_c)), 3) if r_ds_c else np.nan,
        })
    if rows_prog:
        df_prog = pd.DataFrame(rows_prog)
        df_prog.drop(columns="Label_Plot").to_excel(writer, sheet_name="fNIRS_Accord_Niv", index=False)
        long_p = df_prog.melt(id_vars="Label_Plot", value_vars=["Accord_Bin_vs_Con_r", "Accord_InterDS_Bin_r", "Accord_InterDS_Con_r"], var_name="Comp", value_name="r").dropna()
        long_p["Comp"] = long_p["Comp"].map({
            "Accord_Bin_vs_Con_r": "Binaire vs Conteneur (même DS & sentiment)",
            "Accord_InterDS_Bin_r": "Inter-Datasets en Binaire",
            "Accord_InterDS_Con_r": "Inter-Datasets en Conteneur",
        })
        plt.figure(figsize=(11, 5.4))
        sns.lineplot(data=long_p, x="Label_Plot", y="r", hue="Comp", marker="o", linewidth=2.6, markersize=8)
        for _, r in long_p.iterrows():
            plt.text(r["Label_Plot"], r["r"] + 0.025, f"{r['r']:.2f}", ha="center", fontsize=9, fontweight="bold")
        plt.ylim(0, 1.08)
        plt.ylabel("Corrélation de Pearson moyenne (r)")
        plt.xlabel("")
        plt.title(f"Reproductibilité fNIRS selon le niveau d'agrégation ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
        plt.legend(title="", loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / "Comparaison_26_fNIRS_reproductibilite_par_niveau.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 7d. Régions, Chromophores et Top Corrélations côte à côte Binaire vs Conteneur (Figures 27a, 27b, 27c)
    def _agg_sent_com(sig_d, field, cles):
        out = {}
        for s in sentiments:
            s_list = [_normaliser_100(_moyenne_ponderee_dict(sig_d[(ds, s)], field, cles, False)) for ds in ds_communs if (ds, s) in sig_d]
            if s_list:
                out[s] = pd.concat(s_list, axis=1).mean(axis=1)
        return pd.DataFrame(out, index=cles)

    reg_b, reg_c = _agg_sent_com(sig_b, "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS), _agg_sent_com(sig_c, "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS)
    ch_b, ch_c = _agg_sent_com(sig_b, "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES), _agg_sent_com(sig_c, "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES)

    ordre_cols = [c for s in sentiments for c in (f"{s}\n(Bin)", f"{s}\n(Cont)") if s in reg_b.columns and s in reg_c.columns]
    comp_reg = pd.concat({f"{s}\n(Bin)": reg_b[s] for s in reg_b.columns} | {f"{s}\n(Cont)": reg_c[s] for s in reg_c.columns}, axis=1)[ordre_cols]
    comp_ch = pd.concat({f"{s}\n(Bin)": ch_b[s] for s in ch_b.columns} | {f"{s}\n(Cont)": ch_c[s] for s in ch_c.columns}, axis=1)[ordre_cols]

    comp_reg.round(1).to_excel(writer, sheet_name="Bin_vs_Con_Reg")
    comp_ch.round(1).to_excel(writer, sheet_name="Bin_vs_Con_Chr")

    plt.figure(figsize=(10.5, 5.6))
    sns.heatmap(comp_reg, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, cbar_kws={"label": "Poids région (% — hasard = 12.5 %)"})
    plt.title(f"Régions préfrontales fNIRS : Binaire vs Conteneur ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "Comparaison_27a_fNIRS_regions_Bin_vs_Con.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9.5, 4.4))
    sns.heatmap(comp_ch, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, cbar_kws={"label": "Part locale (% — hasard = 25.0 %)"})
    plt.title(f"Chromophores fNIRS (local) : Binaire vs Conteneur ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "Comparaison_27b_fNIRS_chromos_Bin_vs_Con.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 27c : Top corrélations Binaire vs Conteneur
    all_pairs_reg = sorted(set().union(*(r["fNIRS_Corr_Pairs_Reg"].keys() for p in paires_com for r in sig_b[p] + sig_c[p])))
    if all_pairs_reg:
        cr_b, cr_c = _agg_sent_com(sig_b, "fNIRS_Corr_Pairs_Reg", all_pairs_reg), _agg_sent_com(sig_c, "fNIRS_Corr_Pairs_Reg", all_pairs_reg)
        cr_b.index = [_nom_paire_regions(p) for p in cr_b.index]
        cr_c.index = [_nom_paire_regions(p) for p in cr_c.index]
        comp_corr = pd.concat({f"{s}\n(Bin)": cr_b[s] for s in cr_b.columns} | {f"{s}\n(Cont)": cr_c[s] for s in cr_c.columns}, axis=1)[ordre_cols]
        top_c = comp_corr.assign(_max=comp_corr.max(axis=1)).sort_values("_max", ascending=False).head(15).drop(columns="_max")
        top_c.round(1).to_excel(writer, sheet_name="Bin_vs_Con_Corr")

        plt.figure(figsize=(11.5, 0.45 * len(top_c) + 2.4))
        sns.heatmap(top_c, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, cbar_kws={"label": "Part connectivité (% — hasard = 3.6 %)"})
        plt.title(f"Top 15 corrélations fNIRS : Binaire vs Conteneur ({label_cal}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
        plt.ylabel("")
        plt.yticks(fontsize=9.2)
        plt.tight_layout()
        plt.savefig(output_dir / "Comparaison_27c_fNIRS_correlations_Bin_vs_Con.png", dpi=200, bbox_inches="tight")
        plt.close()

# =============================================================================
# 7b. COMPARAISON DES CARACTÉRISTIQUES & RÉGIONS PAR GROUPE (TOUS / CONTRÔLE / STRESS)
# =============================================================================
def analyser_caracteristiques_par_groupe(
    recs_non_opti_rf_xgb: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    Compare les caractéristiques Physio & fNIRS, les régions cérébrales, les chromophores
    et les corrélations entre groupes (Tous vs Contrôle vs Stress), STRICTEMENT sur
    Random Forest & XGBoost NON optimisés (Sig. & MCC > 0.25) et à calibration comparable.
    """
    if not recs_non_opti_rf_xgb:
        return

    groupes_presents = [g for g in ORDRE_GROUPES if any(r["Groupe_Normalise"] == g for r in recs_non_opti_rf_xgb)]
    autres = sorted({r["Groupe_Normalise"] for r in recs_non_opti_rf_xgb} - set(groupes_presents))
    groupes_presents.extend(autres)
    if len(groupes_presents) < 2:
        return

    # Aligner sur les niveaux de calibration partagés par >= 2 groupes (ex: Calib 3)
    cal_par_g = {}
    for r in recs_non_opti_rf_xgb:
        cal_par_g.setdefault(r["Calibration"], set()).add(r["Groupe_Normalise"])
    calibs_communes = sorted(c for c, gs in cal_par_g.items() if len(gs) >= 2 and c > 0)
    if not calibs_communes:
        return

    recs_g = [r for r in recs_non_opti_rf_xgb if r["Calibration"] in calibs_communes]

    # Pour éviter de biaiser 'Tous' par des datasets absents de Stress/Contrôle, aligner Base_DS si recouvrement
    base_ds_sous_grp = {r["Base_DS"] for r in recs_g if r["Groupe_Normalise"] != "Tous"}
    base_ds_tous = {r["Base_DS"] for r in recs_g if r["Groupe_Normalise"] == "Tous"}
    if base_ds_tous & base_ds_sous_grp:
        recs_g = [
            r for r in recs_g
            if (r["Groupe_Normalise"] != "Tous") or (r["Base_DS"] in base_ds_sous_grp)
        ]

    sig_sg, journal = filtrer_runs_mcc_et_sig(recs_g, lambda r: (r["Sentiment"], r["Groupe_Normalise"]))
    lbl_cal_g = ", ".join(f"C{int(c)}" for c in calibs_communes)
    print(f"[{onglet}] Caractéristiques par Groupe ({lbl_cal_g}, non optimisés) — " + " | ".join(journal))
    if len(sig_sg) < 2:
        return

    sous_dir = output_dir / "comparaison_groupes"
    sous_dir.mkdir(parents=True, exist_ok=True)

    sentiments = sorted({s for s, _ in sig_sg})
    groupes_ok = [g for g in groupes_presents if any(grp == g for _, grp in sig_sg)]
    couples = [(s, g) for s in sentiments for g in groupes_ok if (s, g) in sig_sg]
    col_labels = [f"{s} | {g}" for s, g in couples]

    # 1. Matrice des caractéristiques & Similarité inter-groupes (G01 + G02)
    toutes_feats = sorted(set().union(*(r["Feat_Freq"].keys() for rs in sig_sg.values() for r in rs)))
    mat = pd.DataFrame(
        {f"{s} | {g}": _moyenne_ponderee_dict(sig_sg[(s, g)], "Feat_Freq", toutes_feats, True) for s, g in couples},
        index=toutes_feats,
    )
    mat["Modalite"] = ["fNIRS" if "fNIRS" in f else "Physio" for f in mat.index]

    top_rows, simil_rows = [], []
    for mod in ["Physio", "fNIRS"]:
        sm = mat[mat["Modalite"] == mod][col_labels]
        for col in col_labels:
            sent, grp = col.split(" | ", 1)
            for rg, (feat, val) in enumerate(sm[col].nlargest(10).items(), start=1):
                top_rows.append({
                    "Modalite": mod, "Sentiment": sent, "Groupe": grp,
                    "Nb_Runs": len(sig_sg[(sent, grp)]),
                    "Rang": rg, "Feature": feat, "Taux_MCC_pct": round(val, 1),
                })

        if len(col_labels) >= 2:
            corr_m = sm.corr()
            for i in range(len(col_labels)):
                for j in range(i + 1, len(col_labels)):
                    s1, g1 = col_labels[i].split(" | ", 1)
                    s2, g2 = col_labels[j].split(" | ", 1)
                    t1, t2 = set(sm[col_labels[i]].nlargest(15).index), set(sm[col_labels[j]].nlargest(15).index)
                    simil_rows.append({
                        "Modalite": mod, "Couple_1": col_labels[i], "Couple_2": col_labels[j],
                        "Meme_Sentiment": s1 == s2, "Correlation_Pearson": round(corr_m.iloc[i, j], 3),
                        "Jaccard_Top15": round(len(t1 & t2) / len(t1 | t2), 3),
                    })

            plt.figure(figsize=(max(8, 1.05 * len(col_labels) + 2.5), max(6.2, 0.85 * len(col_labels) + 2.0)))
            sns.heatmap(
                corr_m, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.1, vmax=1.0, linewidths=0.5,
                cbar_kws={"label": "Corrélation de Pearson"},
            )
            plt.title(f"[{onglet} — {mod}] Similarité des caractéristiques entre Groupes\n({lbl_cal_g} | RF & XGBoost non optimisés | MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.xticks(rotation=35, ha="right")
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_G01_similarite_groupes_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

        # G02 : Top caractéristiques par Groupe pour chaque Sentiment
        for sent in sentiments:
            cols_s = [c for c in col_labels if c.startswith(f"{sent} | ")]
            g_names = [c.split(" | ", 1)[1] for c in cols_s]
            if len(g_names) < 2:
                continue
            sm_s = sm[cols_s].copy()
            sm_s.columns = g_names
            top_f = []
            for gn in g_names:
                for f in sm_s[gn].nlargest(6).index:
                    if f not in top_f:
                        top_f.append(f)
            if not top_f:
                continue
            plot_df = sm_s.loc[top_f].copy()
            plot_df = (
                plot_df.assign(_dom=plot_df.idxmax(axis=1), _max=plot_df.max(axis=1))
                .sort_values(["_dom", "_max"], ascending=[True, False])
                .drop(columns=["_dom", "_max"])
            )
            plt.figure(figsize=(max(8.5, 2.3 * len(g_names) + 5.0), 0.44 * len(plot_df) + 2.2))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection pondéré MCC (%)"})
            plt.title(f"[{onglet} — {sent} — {mod}] Meilleures caractéristiques par Groupe ({lbl_cal_g}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=0)
            plt.yticks(fontsize=9.5)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_G02_features_{sent}_{mod}_par_Groupe.png", dpi=200, bbox_inches="tight")
            plt.close()

    pd.DataFrame(top_rows).to_excel(writer, sheet_name=f"{onglet}_Grp_FeatTop", index=False)
    if simil_rows:
        pd.DataFrame(simil_rows).to_excel(writer, sheet_name=f"{onglet}_Grp_Simil", index=False)

    # 2. Régions cérébrales fNIRS par (Sentiment × Groupe) — G03 + Topographie bandeau G04
    reg_sg = pd.DataFrame({
        f"{s} | {g}": _normaliser_100(_moyenne_ponderee_dict(sig_sg[(s, g)], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
        for s, g in couples
    }, index=ORDRE_REGIONS_FNIRS)
    reg_sg.round(1).to_excel(writer, sheet_name=f"{onglet}_Grp_Reg")

    plt.figure(figsize=(max(9.5, 1.35 * len(reg_sg.columns) + 3.2), 5.8))
    sns.heatmap(reg_sg, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                vmin=5, vmax=max(20.0, reg_sg.values.max()),
                cbar_kws={"label": "Poids de la région (% — hasard = 12.5 %)"})
    plt.title(f"[{onglet}] Régions cérébrales par (Sentiment × Groupe) — {lbl_cal_g}, non optimisés", fontweight="bold")
    plt.ylabel("")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G03_regions_par_sentiment_x_groupe.png", dpi=200, bbox_inches="tight")
    plt.close()

    # G04 : Cartographie préfrontale Artinis Brite Lite côte à côte (Tous | Contrôle | Stress) par Sentiment
    canaux = list(CANAUX_BRITE_LITE.keys())
    for sent in sentiments:
        grps_s = [g for g in groupes_ok if (sent, g) in sig_sg]
        if len(grps_s) < 2:
            continue
        df_ch_tot = pd.DataFrame(0.0, index=canaux, columns=grps_s)
        paires_ch = {g: Counter() for g in grps_s}
        for g in grps_s:
            rs = sig_sg[(sent, g)]
            w_tot = sum(max(r["MCC"], 0.0) for r in rs) or 1.0
            for r in rs:
                w = max(r["MCC"], 0.0) / w_tot
                for ch, val in r["fNIRS_Ch_Local"].items():
                    if ch in df_ch_tot.index:
                        df_ch_tot.loc[ch, g] += w * val
                for (c1, c2), val in r["fNIRS_Ch_Pairs"].items():
                    if c1 in df_ch_tot.index and c2 in df_ch_tot.index:
                        df_ch_tot.loc[c1, g] += 0.5 * w * val
                        df_ch_tot.loc[c2, g] += 0.5 * w * val
                        paires_ch[g][(c1, c2)] += w * val
        df_ch_pct = df_ch_tot.div(df_ch_tot.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0) * 100.0

        fig, axes = plt.subplots(1, len(grps_s), figsize=(7.0 * len(grps_s), 5.6), squeeze=False)
        axes = axes[0]
        cmap = plt.cm.YlOrRd
        vmin, vmax = 5.0, max(20.0, df_ch_pct.values.max() + 1.0)
        for ax, g in zip(axes, grps_s):
            bandeau = mpatches.FancyBboxPatch((-3.65, -1.78), 7.3, 3.56, boxstyle="round,pad=0.15,rounding_size=1.2", facecolor="#f8fafc", edgecolor="#334155", linewidth=2.0, zorder=0)
            ax.add_patch(bandeau)
            ax.plot([0, 0], [-1.72, 1.72], color="#94a3b8", linestyle="--", linewidth=1.2, zorder=1)
            ax.text(-3.55, 2.08, "Droite participant", fontsize=9.5, color="#334155", ha="left", fontweight="bold")
            ax.text(3.55, 2.08, "Gauche participant", fontsize=9.5, color="#334155", ha="right", fontweight="bold")
            ax.text(0, -2.18, "Bas = Sourcils (Ventral : T1, T5)   |   Haut = Dorsal (T3, T4)", fontsize=8.5, color="#64748b", ha="center")
            tot_p = sum(paires_ch[g].values()) or 1.0
            for (c1, c2), val in sorted(paires_ch[g].items(), key=lambda x: x[1], reverse=True)[:4]:
                pct_p = 100.0 * val / tot_p
                ax.plot([CANAUX_BRITE_LITE[c1]["x"], CANAUX_BRITE_LITE[c2]["x"]],
                        [CANAUX_BRITE_LITE[c1]["y"], CANAUX_BRITE_LITE[c2]["y"]],
                        color="#2563eb", alpha=0.55, linewidth=1.4 + pct_p / 3.0, zorder=2)
            for opt, (ox, oy) in OPTODES_BRITE_LITE.items():
                is_r = opt.startswith("R")
                ax.scatter(ox, oy, s=240, facecolor="white", edgecolor="#0284c7" if is_r else "#eab308", linewidth=2.0, zorder=3)
                ax.text(ox, oy, opt, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0369a1" if is_r else "#a16207", zorder=4)
            for ch, info in CANAUX_BRITE_LITE.items():
                val = df_ch_pct.loc[ch, g]
                norm_v = np.clip((val - vmin) / (vmax - vmin), 0, 1)
                ax.scatter(info["x"], info["y"], s=140 + val * 38, facecolor=cmap(norm_v), edgecolor="#1e293b", linewidth=1.3, zorder=5)
                ax.text(info["x"], info["y"], f"{val:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white" if norm_v > 0.58 else "#0f172a", zorder=6)
                offset_y = 0.36 if info["Axe"] == "Dorsal" else -0.38
                ax.text(info["x"], info["y"] + offset_y, ch.replace("Rx", "R").replace("Tx", "T"), ha="center", va="center", fontsize=7.6, color="#334155", zorder=6)
            ax.set_title(f"{g} (n={len(sig_sg[(sent, g)])} runs)", fontsize=13, fontweight="bold", pad=12)
            ax.set_xlim(-4.0, 4.0)
            ax.set_ylim(-2.45, 2.40)
            ax.set_aspect("equal")
            ax.axis("off")
        sm_cb = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cbar = fig.colorbar(sm_cb, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06, aspect=42)
        cbar.set_label("Poids du canal (% — hasard = 12.5 %) | Traits bleus = Top 4 corrélations/cohérences")
        fig.suptitle(f"[{onglet} — {sent}] Topographie préfrontale par Groupe ({lbl_cal_g} | Non optimisés, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontsize=13.5, fontweight="bold", y=0.98)
        plt.savefig(sous_dir / f"{onglet}_G04_topographie_bandeau_{sent}_par_Groupe.png", dpi=200, bbox_inches="tight")
        plt.close()

    # 3. Chromophores locaux par (Sentiment × Groupe) — G05
    ch_sg = pd.DataFrame({
        f"{s} | {g}": _normaliser_100(_moyenne_ponderee_dict(sig_sg[(s, g)], "fNIRS_Chromo_Local", ORDRE_CHROMOPHORES, False))
        for s, g in couples
    }, index=ORDRE_CHROMOPHORES)
    ch_sg.round(1).to_excel(writer, sheet_name=f"{onglet}_Grp_Chromo")

    plt.figure(figsize=(max(9.5, 1.3 * len(ch_sg.columns) + 2.8), 4.6))
    sns.heatmap(ch_sg, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6,
                cbar_kws={"label": "Part locale (% — hasard = 25.0 %)"})
    plt.title(f"[{onglet}] Chromophores fNIRS (activité locale) par (Sentiment × Groupe) — {lbl_cal_g}", fontweight="bold")
    plt.ylabel("")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(sous_dir / f"{onglet}_G05_chromophores_par_groupe.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4. Top corrélations / cohérences fNIRS par Groupe pour chaque Sentiment — G06
    toutes_paires = sorted(set().union(*(r["fNIRS_Corr_Pairs_Reg"].keys() for rs in sig_sg.values() for r in rs)))
    if toutes_paires:
        rows_corr = []
        for sent in sentiments:
            grps_s = [g for g in groupes_ok if (sent, g) in sig_sg]
            if len(grps_s) < 2:
                continue
            df_c = pd.DataFrame({
                g: _normaliser_100(_moyenne_ponderee_dict(sig_sg[(sent, g)], "fNIRS_Corr_Pairs_Reg", toutes_paires, False))
                for g in grps_s
            })
            df_c.index = [_nom_paire_regions(p) for p in df_c.index]
            for g in grps_s:
                for rg, (p_lbl, val) in enumerate(df_c[g].nlargest(8).items(), start=1):
                    rows_corr.append({"Sentiment": sent, "Groupe": g, "Rang": rg, "Paire_Regions": p_lbl, "Part_Conn_pct": round(val, 1)})
            top_p = []
            for g in grps_s:
                for p in df_c[g].nlargest(5).index:
                    if p not in top_p:
                        top_p.append(p)
            plot_c = df_c.loc[top_p]
            plt.figure(figsize=(max(9.5, 2.3 * len(grps_s) + 5.2), 0.45 * len(plot_c) + 2.2))
            sns.heatmap(plot_c, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Part de la connectivité (% — hasard = 3.6 %)"})
            plt.title(f"[{onglet} — {sent}] Top corrélations fNIRS par Groupe ({lbl_cal_g}, MCC > {SEUIL_MCC_MIN_FEATURES:.2f})", fontweight="bold")
            plt.ylabel("")
            plt.xticks(rotation=0)
            plt.yticks(fontsize=9.3)
            plt.tight_layout()
            plt.savefig(sous_dir / f"{onglet}_G06_correlations_{sent}_par_Groupe.png", dpi=200, bbox_inches="tight")
            plt.close()
        if rows_corr:
            pd.DataFrame(rows_corr).to_excel(writer, sheet_name=f"{onglet}_Grp_Corr", index=False)

# =============================================================================
# 7c. EXTENSION DES SÉLECTIONS AVEC LES FEATURES REDONDANTES (|r| > 0.85)
# =============================================================================
def etendre_recs_avec_redondances(
    recs: list[dict],
    voisins_map: dict[str, set[str]],
) -> list[dict]:
    """
    Pour chaque run et chaque participant/pli, ajoute aux features sélectionnées
    toutes leurs features fortement corrélées (|r| > seuil) et recalcule les
    fréquences (features, canaux, régions, chromophores, corrélations fNIRS).
    """
    if not voisins_map:
        return []

    recs_etendus = []
    for r in recs:
        par_unite_ext = {}
        c_exact, c_base = Counter(), Counter()
        c_ch_local, c_ch_pair = Counter(), Counter()
        c_reg_all, c_reg_local = Counter(), Counter()
        c_chromo_loc, c_chromo_conn, c_chromo_all = Counter(), Counter(), Counter()
        c_rc_local = Counter()
        c_corr_pairs_reg, c_corr_type, c_corr_hemi = Counter(), Counter(), Counter()

        for unit_key, fset in r["Par_Unite"].items():
            fset_ext = set(fset)
            for f in fset:
                if f in voisins_map:
                    fset_ext.update(voisins_map[f])
            par_unite_ext[unit_key] = fset_ext
            c_exact.update(fset_ext)

            for f in fset_ext:
                c_base[retirer_prefixe_temporel(f)] += 1
                if "fNIRS" not in f:
                    continue

                chromo = extraire_chromophore(f)
                c_chromo_all[chromo] += 1
                chs = re.findall(r"Rx\d+_Tx\d+", f)

                if len(chs) == 1 and chs[0] in CANAUX_BRITE_LITE:
                    ch_id = chs[0]
                    reg = CANAUX_BRITE_LITE[ch_id]["Region"]
                    c_ch_local[ch_id] += 1.0
                    c_reg_local[reg] += 1.0
                    c_reg_all[reg] += 1.0
                    c_chromo_loc[chromo] += 1.0
                    c_rc_local[(reg, chromo)] += 1.0

                elif len(chs) == 2 and chs[0] in CANAUX_BRITE_LITE and chs[1] in CANAUX_BRITE_LITE:
                    pair_ch = tuple(sorted(chs))
                    c_ch_pair[pair_ch] += 1.0
                    c_chromo_conn[chromo] += 1.0
                    r1, r2 = CANAUX_BRITE_LITE[chs[0]]["Region"], CANAUX_BRITE_LITE[chs[1]]["Region"]
                    c_corr_pairs_reg[tuple(sorted((r1, r2)))] += 1.0
                    c_reg_all[r1] += 0.5
                    c_reg_all[r2] += 0.5
                    if "_Corr_" in f:
                        c_corr_type["Corrélation"] += 1.0
                    elif "_Coh_" in f:
                        c_corr_type["Cohérence"] += 1.0
                    if chs[0] in CANAUX_DROIT and chs[1] in CANAUX_DROIT:
                        c_corr_hemi["Intra-Droit"] += 1.0
                    elif chs[0] in CANAUX_GAUCHE and chs[1] in CANAUX_GAUCHE:
                        c_corr_hemi["Intra-Gauche"] += 1.0
                    else:
                        c_corr_hemi["Inter-Hémisphérique"] += 1.0

        n_u = r["N_unites"]
        r_ext = dict(r)
        r_ext.update({
            "Par_Unite": par_unite_ext,
            "Feat_Freq": {k: v / n_u for k, v in c_exact.items()},
            "Base_Freq": {k: v / n_u for k, v in c_base.items()},
            "fNIRS_Ch_Local": {k: v / n_u for k, v in c_ch_local.items()},
            "fNIRS_Ch_Pairs": {k: v / n_u for k, v in c_ch_pair.items()},
            "fNIRS_Reg_All": {k: v / n_u for k, v in c_reg_all.items()},
            "fNIRS_Reg_Local": {k: v / n_u for k, v in c_reg_local.items()},
            "fNIRS_Chromo_Local": {k: v / n_u for k, v in c_chromo_loc.items()},
            "fNIRS_Chromo_Conn": {k: v / n_u for k, v in c_chromo_conn.items()},
            "fNIRS_Chromo_All": {k: v / n_u for k, v in c_chromo_all.items()},
            "fNIRS_RC_Local": {k: v / n_u for k, v in c_rc_local.items()},
            "fNIRS_Corr_Pairs_Reg": {k: v / n_u for k, v in c_corr_pairs_reg.items()},
            "fNIRS_Corr_Type": {k: v / n_u for k, v in c_corr_type.items()},
            "fNIRS_Corr_Hemi": {k: v / n_u for k, v in c_corr_hemi.items()},
        })
        recs_etendus.append(r_ext)

    return recs_etendus


def analyser_impact_redondantes(
    recs_brut: list[dict],
    recs_ext: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    Compare directement :
    1) Le gain de poids par région cérébrale fNIRS (Étendu − Brut) par Sentiment
    2) Les Top caractéristiques "masquées" (fort gain après réinjection des redondances)
    """
    sig_b, _ = filtrer_runs_mcc_et_sig(recs_brut, lambda r: r["Sentiment"])
    sig_e, _ = filtrer_runs_mcc_et_sig(recs_ext, lambda r: r["Sentiment"])
    sentiments = sorted(set(sig_b.keys()) & set(sig_e.keys()))
    if not sentiments:
        return

    # 1. Delta par région cérébrale fNIRS (Étendu − Brut)
    reg_b = pd.DataFrame({s: _normaliser_100(_moyenne_ponderee_dict(sig_b[s], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False)) for s in sentiments}, index=ORDRE_REGIONS_FNIRS)
    reg_e = pd.DataFrame({s: _normaliser_100(_moyenne_ponderee_dict(sig_e[s], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False)) for s in sentiments}, index=ORDRE_REGIONS_FNIRS)
    delta_reg = (reg_e - reg_b).round(1)
    delta_reg.to_excel(writer, sheet_name=f"{onglet}_Red_DeltaReg")

    vlim = max(3.0, float(np.abs(delta_reg.values).max()))
    plt.figure(figsize=(9.5, 5.4))
    sns.heatmap(
        delta_reg, annot=True, fmt="+.1f", cmap="RdBu_r", center=0.0, vmin=-vlim, vmax=vlim,
        linewidths=0.6, cbar_kws={"label": "Variation de poids (pts de % : Étendu − Brut)"},
    )
    plt.title(f"[{onglet}] Effet de la réinjection des redondances (|r|>{SEUIL_CORR_REDONDANCE:.2f}) sur les régions fNIRS\n({label_cal} | + = région sous-représentée à cause de la suppression)", fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_R01_delta_regions_redondantes.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Top features les plus "masquées" (gain de taux de sélection après réinjection)
    toutes_feats = sorted(set().union(*(r["Feat_Freq"].keys() for s in sentiments for r in sig_e[s])))
    mat_b = pd.DataFrame({s: _moyenne_ponderee_dict(sig_b[s], "Feat_Freq", toutes_feats, True) for s in sentiments}, index=toutes_feats)
    mat_e = pd.DataFrame({s: _moyenne_ponderee_dict(sig_e[s], "Feat_Freq", toutes_feats, True) for s in sentiments}, index=toutes_feats)
    mat_delta = (mat_e - mat_b)
    mat_delta["Modalite"] = ["fNIRS" if "fNIRS" in f else "Physio" for f in mat_delta.index]
    mat_delta["Gain_Max"] = mat_delta[sentiments].max(axis=1)

    mat_delta.sort_values("Gain_Max", ascending=False).head(80).round(1).to_excel(writer, sheet_name=f"{onglet}_Red_Masquees")

    for mod in ["Physio", "fNIRS"]:
        sm = mat_delta[mat_delta["Modalite"] == mod].sort_values("Gain_Max", ascending=False).head(15)
        if sm.empty or sm["Gain_Max"].max() <= 0:
            continue
        plot_df = sm[sentiments]
        plt.figure(figsize=(10, 0.44 * len(plot_df) + 2.4))
        sns.heatmap(plot_df, annot=True, fmt="+.1f", cmap="YlOrRd", linewidths=0.5,
                    cbar_kws={"label": "Gain de taux de sélection (pts de %)"})
        plt.title(f"[{onglet} — {mod}] Top 15 caractéristiques masquées par le filtre |r| > {SEUIL_CORR_REDONDANCE:.2f}\n(Gain de sélection une fois les redondances réinjectées)", fontweight="bold")
        plt.ylabel("")
        plt.yticks(fontsize=9.2)
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_R02_features_masquees_{mod}.png", dpi=200, bbox_inches="tight")
        plt.close()

def _aligner_recs_groupes(recs_non_opti_rf_xgb: list[dict]) -> tuple[list[dict], list[str], str]:
    """Aligne les runs sur les calibrations et Base_DS partagés entre groupes."""
    if not recs_non_opti_rf_xgb:
        return [], [], ""
    groupes_presents = [g for g in ORDRE_GROUPES if any(r["Groupe_Normalise"] == g for r in recs_non_opti_rf_xgb)]
    autres = sorted({r["Groupe_Normalise"] for r in recs_non_opti_rf_xgb} - set(groupes_presents))
    groupes_presents.extend(autres)
    if len(groupes_presents) < 2:
        return [], [], ""

    cal_par_g = {}
    for r in recs_non_opti_rf_xgb:
        cal_par_g.setdefault(r["Calibration"], set()).add(r["Groupe_Normalise"])
    calibs_communes = sorted(c for c, gs in cal_par_g.items() if len(gs) >= 2 and c > 0)
    if not calibs_communes:
        return [], [], ""

    recs_g = [r for r in recs_non_opti_rf_xgb if r["Calibration"] in calibs_communes]
    base_ds_sous_grp = {r["Base_DS"] for r in recs_g if r["Groupe_Normalise"] != "Tous"}
    base_ds_tous = {r["Base_DS"] for r in recs_g if r["Groupe_Normalise"] == "Tous"}
    if base_ds_tous & base_ds_sous_grp:
        recs_g = [
            r for r in recs_g
            if (r["Groupe_Normalise"] != "Tous") or (r["Base_DS"] in base_ds_sous_grp)
        ]
    lbl_cal_g = ", ".join(f"C{int(c)}" for c in calibs_communes)
    return recs_g, groupes_presents, lbl_cal_g


def _calculer_poids_canaux_et_paires(runs: list[dict]) -> tuple[pd.Series, Counter]:
    """Calcule le poids (%) de chaque canal Brite Lite et les paires de connectivité pondérées par MCC."""
    canaux = list(CANAUX_BRITE_LITE.keys())
    tot_ch = pd.Series(0.0, index=canaux)
    paires_ch = Counter()
    w_tot = sum(max(r["MCC"], 0.0) for r in runs) or 1.0
    for r in runs:
        w = max(r["MCC"], 0.0) / w_tot
        for ch, val in r["fNIRS_Ch_Local"].items():
            if ch in tot_ch.index:
                tot_ch[ch] += w * val
        for (c1, c2), val in r["fNIRS_Ch_Pairs"].items():
            if c1 in tot_ch.index and c2 in tot_ch.index:
                tot_ch[c1] += 0.5 * w * val
                tot_ch[c2] += 0.5 * w * val
                paires_ch[(c1, c2)] += w * val
    s = tot_ch.sum()
    return (tot_ch / s * 100.0 if s > 0 else tot_ch), paires_ch


def _dessiner_bandeau_sur_ax(ax, ch_pct: pd.Series, paires_ch: Counter, titre: str, vmin: float, vmax: float):
    """Dessine une carte préfrontale Artinis Brite Lite sur un axe Matplotlib."""
    cmap = plt.cm.YlOrRd
    bandeau = mpatches.FancyBboxPatch(
        (-3.65, -1.78), 7.3, 3.56, boxstyle="round,pad=0.15,rounding_size=1.2",
        facecolor="#f8fafc", edgecolor="#334155", linewidth=2.0, zorder=0,
    )
    ax.add_patch(bandeau)
    ax.plot([0, 0], [-1.72, 1.72], color="#94a3b8", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(-3.55, 2.08, "Droite participant", fontsize=9.0, color="#334155", ha="left", fontweight="bold")
    ax.text(3.55, 2.08, "Gauche participant", fontsize=9.0, color="#334155", ha="right", fontweight="bold")
    ax.text(0, -2.18, "Bas = Ventral (T1, T5)   |   Haut = Dorsal (T3, T4)", fontsize=8.0, color="#64748b", ha="center")

    tot_p = sum(paires_ch.values()) or 1.0
    for (c1, c2), val in sorted(paires_ch.items(), key=lambda x: x[1], reverse=True)[:4]:
        pct_p = 100.0 * val / tot_p
        ax.plot(
            [CANAUX_BRITE_LITE[c1]["x"], CANAUX_BRITE_LITE[c2]["x"]],
            [CANAUX_BRITE_LITE[c1]["y"], CANAUX_BRITE_LITE[c2]["y"]],
            color="#2563eb", alpha=0.55, linewidth=1.4 + pct_p / 3.0, zorder=2,
        )
    for opt, (ox, oy) in OPTODES_BRITE_LITE.items():
        is_r = opt.startswith("R")
        ax.scatter(ox, oy, s=220, facecolor="white", edgecolor="#0284c7" if is_r else "#eab308", linewidth=2.0, zorder=3)
        ax.text(ox, oy, opt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1" if is_r else "#a16207", zorder=4)
    for ch, info in CANAUX_BRITE_LITE.items():
        val = ch_pct.get(ch, 0.0)
        norm_v = np.clip((val - vmin) / max(vmax - vmin, 1e-6), 0, 1)
        ax.scatter(info["x"], info["y"], s=130 + val * 36, facecolor=cmap(norm_v), edgecolor="#1e293b", linewidth=1.3, zorder=5)
        ax.text(info["x"], info["y"], f"{val:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white" if norm_v > 0.58 else "#0f172a", zorder=6)
        offset_y = 0.36 if info["Axe"] == "Dorsal" else -0.38
        ax.text(info["x"], info["y"] + offset_y, ch.replace("Rx", "R").replace("Tx", "T"), ha="center", va="center", fontsize=7.4, color="#334155", zorder=6)

    ax.set_title(titre, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-2.45, 2.40)
    ax.set_aspect("equal")
    ax.axis("off")


def analyser_regions_avant_apres_global_et_groupes(
    recs_brut_main: list[dict],
    recs_ext_main: list[dict],
    recs_brut_grp: list[dict],
    recs_ext_grp: list[dict],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    Compare directement Avant (Brut) vs Après (+ Redondantes) :
    - R01b : Utilisation des 8 régions cérébrales par Sentiment (barres côte à côte)
    - R03  : Utilisation des 8 régions cérébrales Avant vs Après & Delta par Groupe × Sentiment
    - R04  : Topographie bandeau Artinis Brite Lite Avant vs Après par Groupe (1 figure / sentiment)
    """
    # --- 1. Global par Sentiment (R01b) ---
    sig_b, _ = filtrer_runs_mcc_et_sig(recs_brut_main, lambda r: r["Sentiment"])
    sig_e, _ = filtrer_runs_mcc_et_sig(recs_ext_main, lambda r: r["Sentiment"])
    sentiments = sorted(set(sig_b.keys()) & set(sig_e.keys()))
    if sentiments:
        rows_av_ap = []
        fig, axes = plt.subplots(1, len(sentiments), figsize=(6.6 * len(sentiments), 5.6), sharey=True, squeeze=False)
        axes = axes[0]
        y_pos = np.arange(len(ORDRE_REGIONS_FNIRS))
        h = 0.38

        for ax, s in zip(axes, sentiments):
            vb = _normaliser_100(_moyenne_ponderee_dict(sig_b[s], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
            ve = _normaliser_100(_moyenne_ponderee_dict(sig_e[s], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False))
            for reg in ORDRE_REGIONS_FNIRS:
                rows_av_ap.append({
                    "Sentiment": s, "Region": reg,
                    "Avant_pct": round(vb[reg], 1), "Apres_Red_pct": round(ve[reg], 1),
                    "Delta_pts": round(ve[reg] - vb[reg], 1),
                })

            b1 = ax.barh(y_pos + h / 2, vb.values, height=h, color="#64748b", label="Avant (Brut)")
            b2 = ax.barh(y_pos - h / 2, ve.values, height=h, color="#dc2626", alpha=0.88, label="Après (+ Redondantes)")
            for bar, val in zip(b1, vb.values):
                ax.text(val + 0.25, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.2, color="#334155")
            for bar, val in zip(b2, ve.values):
                ax.text(val + 0.25, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#991b1b")
            ax.axvline(12.5, color="gray", linestyle="--", alpha=0.7, label="Hasard (12.5 %)")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(ORDRE_REGIONS_FNIRS, fontsize=9.2)
            ax.invert_yaxis()
            ax.set_xlim(0, max(24.0, max(vb.max(), ve.max()) * 1.25))
            ax.set_title(s, fontweight="bold", fontsize=12.5)
            ax.set_xlabel("Part des sélections fNIRS (%)")
            if ax == axes[-1]:
                ax.legend(loc="lower right", fontsize=8.5)

        pd.DataFrame(rows_av_ap).to_excel(writer, sheet_name=f"{onglet}_Red_RegAvAp", index=False)
        fig.suptitle(f"[{onglet}] Utilisation des régions cérébrales : Avant vs Après réinjection des redondances ({label_cal})", fontweight="bold", y=1.03)
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_R01b_regions_avant_apres.png", dpi=200, bbox_inches="tight")
        plt.close()

    # --- 2. Par Groupe : Régions Avant vs Après (R03) & Topographie Avant vs Après (R04) ---
    rb_g, grps_pres, lbl_cal_g = _aligner_recs_groupes(recs_brut_grp)
    re_g, _, _ = _aligner_recs_groupes(recs_ext_grp)
    if not rb_g or not re_g:
        return

    sig_bg, _ = filtrer_runs_mcc_et_sig(rb_g, lambda r: (r["Sentiment"], r["Groupe_Normalise"]))
    sig_eg, _ = filtrer_runs_mcc_et_sig(re_g, lambda r: (r["Sentiment"], r["Groupe_Normalise"]))
    couples_com = sorted(set(sig_bg.keys()) & set(sig_eg.keys()))
    if len(couples_com) < 2:
        return

    sents_g = sorted({s for s, _ in couples_com})
    grps_ok = [g for g in grps_pres if any(grp == g for _, grp in couples_com)]
    couples_ord = [(s, g) for s in sents_g for g in grps_ok if (s, g) in sig_bg and (s, g) in sig_eg]

    # R03 : 3 heatmaps empilées/côte à côte (Avant, Après, Delta) par (Sentiment × Groupe)
    cols_lbl = [f"{s} | {g}" for s, g in couples_ord]
    mat_av = pd.DataFrame({f"{s} | {g}": _normaliser_100(_moyenne_ponderee_dict(sig_bg[(s, g)], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False)) for s, g in couples_ord}, index=ORDRE_REGIONS_FNIRS)
    mat_ap = pd.DataFrame({f"{s} | {g}": _normaliser_100(_moyenne_ponderee_dict(sig_eg[(s, g)], "fNIRS_Reg_All", ORDRE_REGIONS_FNIRS, False)) for s, g in couples_ord}, index=ORDRE_REGIONS_FNIRS)
    mat_dl = mat_ap - mat_av

    # Export Excel détaillé
    rows_grp_reg = []
    for s, g in couples_ord:
        col = f"{s} | {g}"
        for reg in ORDRE_REGIONS_FNIRS:
            rows_grp_reg.append({
                "Sentiment": s, "Groupe": g, "Region": reg,
                "Avant_pct": round(mat_av.loc[reg, col], 1),
                "Apres_Red_pct": round(mat_ap.loc[reg, col], 1),
                "Delta_pts": round(mat_dl.loc[reg, col], 1),
            })
    pd.DataFrame(rows_grp_reg).to_excel(writer, sheet_name=f"{onglet}_Red_GrpReg", index=False)

    vmax_r = max(20.0, mat_av.values.max(), mat_ap.values.max())
    vlim_d = max(3.0, float(np.abs(mat_dl.values).max()))
    fig, axes = plt.subplots(3, 1, figsize=(max(10.5, 1.35 * len(cols_lbl) + 3.2), 14.5), sharex=True)
    sns.heatmap(mat_av, annot=True, fmt=".1f", cmap="YlOrRd", vmin=5, vmax=vmax_r, linewidths=0.5, ax=axes[0], cbar_kws={"label": "% (hasard=12.5%)"})
    axes[0].set_title("1. AVANT réinjection (Sélections brutes)", fontweight="bold")
    axes[0].set_ylabel("")

    sns.heatmap(mat_ap, annot=True, fmt=".1f", cmap="YlOrRd", vmin=5, vmax=vmax_r, linewidths=0.5, ax=axes[1], cbar_kws={"label": "% (hasard=12.5%)"})
    axes[1].set_title(f"2. APRÈS réinjection des redondances (|r| > {SEUIL_CORR_REDONDANCE:.2f})", fontweight="bold")
    axes[1].set_ylabel("")

    sns.heatmap(mat_dl, annot=True, fmt="+.1f", cmap="RdBu_r", center=0.0, vmin=-vlim_d, vmax=vlim_d, linewidths=0.5, ax=axes[2], cbar_kws={"label": "Δ pts de %"})
    axes[2].set_title("3. VARIATION (Après − Avant) : + = région masquée par la suppression", fontweight="bold")
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", rotation=25)

    fig.suptitle(f"[{onglet}] Régions cérébrales par Groupe : Avant vs Après redondances ({lbl_cal_g}, non optimisés)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_R03_grp_regions_av_ap.png", dpi=200, bbox_inches="tight")
    plt.close()

    # R04 : Topographie bandeau Artinis Brite Lite — Avant (ligne 1) vs Après (ligne 2) par Groupe
    for sent in sents_g:
        grps_s = [g for g in grps_ok if (sent, g) in sig_bg and (sent, g) in sig_eg]
        if len(grps_s) < 2:
            continue
        cache_av = {g: _calculer_poids_canaux_et_paires(sig_bg[(sent, g)]) for g in grps_s}
        cache_ap = {g: _calculer_poids_canaux_et_paires(sig_eg[(sent, g)]) for g in grps_s}
        vmax_t = max(
            20.0,
            max(ch.max() for ch, _ in cache_av.values()),
            max(ch.max() for ch, _ in cache_ap.values()),
        ) + 1.0
        vmin_t = 5.0

        fig, axes = plt.subplots(2, len(grps_s), figsize=(6.8 * len(grps_s), 10.6), squeeze=False)
        for col_i, g in enumerate(grps_s):
            ch_av, p_av = cache_av[g]
            ch_ap, p_ap = cache_ap[g]
            _dessiner_bandeau_sur_ax(axes[0, col_i], ch_av, p_av, f"{g} — AVANT (Brut, n={len(sig_bg[(sent, g)])})", vmin_t, vmax_t)
            _dessiner_bandeau_sur_ax(axes[1, col_i], ch_ap, p_ap, f"{g} — APRÈS (+ Redondantes)", vmin_t, vmax_t)

        sm_cb = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(vmin=vmin_t, vmax=vmax_t))
        cbar = fig.colorbar(sm_cb, ax=axes, orientation="horizontal", fraction=0.035, pad=0.04, aspect=45)
        cbar.set_label("Poids du canal (% — hasard = 12.5 %) | Traits bleus = Top 4 corrélations/cohérences")
        fig.suptitle(
            f"[{onglet} — {sent}] Topographie préfrontale par Groupe : Avant vs Après redondances ({lbl_cal_g})",
            fontsize=13.5, fontweight="bold", y=0.99,
        )
        plt.savefig(output_dir / f"{onglet}_R04_grp_topo_av_ap_{sent}.png", dpi=200, bbox_inches="tight")
        plt.close()

# =============================================================================
# 7d. REGROUPEMENT DES TOP CARACTÉRISTIQUES PAR CLUSTERS DE REDONDANCE
# =============================================================================
def construire_clusters_redondance(voisins_map: dict[str, set[str]]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """
    Partitionne les features corrélées (|r| > seuil) en clusters disjoints intra-modalité.
    Retourne :
      - feat_to_cid : {feature: cluster_id}
      - cid_to_members : {cluster_id: [liste triée des features du cluster]}
    """
    visite = set()
    feat_to_cid = {}
    cid_to_members = {}
    idx_c = 1

    for feat in sorted(voisins_map.keys()):
        if feat in visite:
            continue
        mod_f = "fNIRS" in feat
        pile = [feat]
        comp = []
        visite.add(feat)
        while pile:
            u = pile.pop()
            comp.append(u)
            for v in voisins_map.get(u, ()):
                if v not in visite and (("fNIRS" in v) == mod_f):
                    visite.add(v)
                    pile.append(v)
        if len(comp) >= 2:
            cid = f"CL_{idx_c:04d}"
            idx_c += 1
            comp_sorted = sorted(comp)
            cid_to_members[cid] = comp_sorted
            for f in comp_sorted:
                feat_to_cid[f] = cid

    return feat_to_cid, cid_to_members


def _ajouter_freq_clusters_aux_recs(recs: list[dict], feat_to_cid: dict[str, str]) -> list[dict]:
    """Ajoute un champ 'Clust_Freq' (taux de sélection de l'union de chaque cluster par unité)."""
    out = []
    for r in recs:
        c_clust = Counter()
        for fset in r["Par_Unite"].values():
            # Union par participant/pli : au moins une feature du cluster sélectionnée
            cset = {feat_to_cid.get(f, f) for f in fset}
            c_clust.update(cset)
        n_u = r["N_unites"]
        r_c = dict(r)
        r_c["Clust_Freq"] = {k: v / n_u for k, v in c_clust.items()}
        out.append(r_c)
    return out


def _nommer_clusters(
    cids: list[str],
    cid_to_members: dict[str, list[str]],
    runs_ref: list[dict],
) -> tuple[dict[str, str], pd.DataFrame]:
    """Nomme chaque cluster par son représentant le plus fréquent + nb de redondantes regroupées."""
    feats_actives = sorted(set().union(*(r["Feat_Freq"].keys() for r in runs_ref)))
    freq_brut = _moyenne_ponderee_dict(runs_ref, "Feat_Freq", feats_actives, True) if feats_actives else pd.Series(dtype=float)

    cid_to_label = {}
    rows_dict = []
    for cid in cids:
        if cid in cid_to_members:
            membres = cid_to_members[cid]
            membres_tries = sorted(membres, key=lambda f: freq_brut.get(f, 0.0), reverse=True)
            leader = membres_tries[0]
            actifs = [f for f in membres_tries if freq_brut.get(f, 0.0) > 0]
            label = f"{leader} (+{len(membres) - 1} red.)"
            cid_to_label[cid] = label
            rows_dict.append({
                "Cluster_ID": cid,
                "Label_Graphique": label,
                "Modalite": "fNIRS" if "fNIRS" in leader else "Physio",
                "Taille_Cluster": len(membres),
                "Nb_Actifs_SelectKBest": len(actifs),
                "Leader": leader,
                "Taux_Leader_Seul_pct": round(float(freq_brut.get(leader, 0.0)), 1),
                "Membres_Actifs": ", ".join(actifs),
                "Tous_Membres_Cluster": ", ".join(membres_tries[:20]) + ("..." if len(membres_tries) > 20 else ""),
            })
        else:
            cid_to_label[cid] = cid

    df_dict = pd.DataFrame(rows_dict).sort_values(["Modalite", "Nb_Actifs_SelectKBest", "Taille_Cluster"], ascending=[True, False, False]) if rows_dict else pd.DataFrame()
    return cid_to_label, df_dict


def analyser_top_features_regroupees(
    recs_main: list[dict],
    recs_grp: list[dict],
    voisins_map: dict[str, set[str]],
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    label_cal: str,
):
    """
    Génère les Top caractéristiques en regroupant les features redondantes (|r| > 0.85)
    en un seul cluster (taux = union par participant) :
    - R05 : Top clusters par Sentiment (Physio & fNIRS)
    - R06 : Top clusters par Groupe pour chaque Sentiment (Physio & fNIRS)
    - Onglets Excel : Clust_Dict (légende complète), Clust_Sent, Clust_Grp
    """
    feat_to_cid, cid_to_members = construire_clusters_redondance(voisins_map)
    if not cid_to_members:
        return

    # --- 1. Par Sentiment (R05) ---
    recs_m_c = _ajouter_freq_clusters_aux_recs(recs_main, feat_to_cid)
    sig_s, _ = filtrer_runs_mcc_et_sig(recs_m_c, lambda r: r["Sentiment"])
    if sig_s:
        sentiments = sorted(sig_s.keys())
        tous_cids = sorted(set().union(*(r["Clust_Freq"].keys() for rs in sig_s.values() for r in rs)))
        runs_ref = [r for rs in sig_s.values() for r in rs]
        cid_to_label, df_dict = _nommer_clusters(tous_cids, cid_to_members, runs_ref)
        if not df_dict.empty:
            df_dict.to_excel(writer, sheet_name=f"{onglet}_Clust_Dict", index=False)

        mat = pd.DataFrame(
            {s: _moyenne_ponderee_dict(sig_s[s], "Clust_Freq", tous_cids, True) for s in sentiments},
            index=tous_cids,
        )
        mat["Label"] = [cid_to_label[c] for c in mat.index]
        mat["Modalite"] = ["fNIRS" if "fNIRS" in lbl else "Physio" for lbl in mat["Label"]]

        rows_sent = []
        for mod in ["Physio", "fNIRS"]:
            sm = mat[mat["Modalite"] == mod].set_index("Label")[sentiments]
            for s in sentiments:
                for rg, (lbl, val) in enumerate(sm[s].nlargest(15).items(), start=1):
                    rows_sent.append({"Modalite": mod, "Sentiment": s, "Rang": rg, "Cluster_Feature": lbl, "Taux_Union_MCC_pct": round(val, 1)})

            sel_top = []
            for s in sentiments:
                for lbl in sm[s].nlargest(6).index:
                    if lbl not in sel_top:
                        sel_top.append(lbl)
            if sel_top:
                plot_df = sm.loc[sel_top]
                plt.figure(figsize=(11.2, 0.44 * len(plot_df) + 2.4))
                sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
                            cbar_kws={"label": "Taux de sélection du cluster pondéré MCC (%)"})
                plt.title(
                    f"[{onglet} — {mod}] Top caractéristiques regroupées par clusters redondants (|r|>{SEUIL_CORR_REDONDANCE:.2f})\n"
                    f"({label_cal} | Sig. & MCC > {SEUIL_MCC_MIN_FEATURES:.2f} | (+k red.) = caractéristiques fusionnées)",
                    fontweight="bold",
                )
                plt.ylabel("")
                plt.yticks(fontsize=9.2)
                plt.tight_layout()
                plt.savefig(output_dir / f"{onglet}_R05_top_clusters_sent_{mod}.png", dpi=200, bbox_inches="tight")
                plt.close()

        if rows_sent:
            pd.DataFrame(rows_sent).to_excel(writer, sheet_name=f"{onglet}_Clust_Sent", index=False)

    # --- 2. Par Groupe (R06) ---
    recs_g_al, grps_pres, lbl_cal_g = _aligner_recs_groupes(recs_grp)
    if not recs_g_al:
        return

    recs_g_c = _ajouter_freq_clusters_aux_recs(recs_g_al, feat_to_cid)
    sig_sg, _ = filtrer_runs_mcc_et_sig(recs_g_c, lambda r: (r["Sentiment"], r["Groupe_Normalise"]))
    if len(sig_sg) < 2:
        return

    sents_g = sorted({s for s, _ in sig_sg})
    grps_ok = [g for g in grps_pres if any(grp == g for _, grp in sig_sg)]
    couples = [(s, g) for s in sents_g for g in grps_ok if (s, g) in sig_sg]
    col_labels = [f"{s} | {g}" for s, g in couples]

    cids_g = sorted(set().union(*(r["Clust_Freq"].keys() for rs in sig_sg.values() for r in rs)))
    runs_ref_g = [r for rs in sig_sg.values() for r in rs]
    cid_to_label_g, _ = _nommer_clusters(cids_g, cid_to_members, runs_ref_g)

    mat_g = pd.DataFrame(
        {f"{s} | {g}": _moyenne_ponderee_dict(sig_sg[(s, g)], "Clust_Freq", cids_g, True) for s, g in couples},
        index=cids_g,
    )
    mat_g["Label"] = [cid_to_label_g[c] for c in mat_g.index]
    mat_g["Modalite"] = ["fNIRS" if "fNIRS" in lbl else "Physio" for lbl in mat_g["Label"]]

    rows_grp = []
    for mod in ["Physio", "fNIRS"]:
        sm = mat_g[mat_g["Modalite"] == mod].set_index("Label")[col_labels]
        for col in col_labels:
            sent, grp = col.split(" | ", 1)
            for rg, (lbl, val) in enumerate(sm[col].nlargest(10).items(), start=1):
                rows_grp.append({"Modalite": mod, "Sentiment": sent, "Groupe": grp, "Rang": rg, "Cluster_Feature": lbl, "Taux_Union_MCC_pct": round(val, 1)})

        for sent in sents_g:
            cols_s = [c for c in col_labels if c.startswith(f"{sent} | ")]
            g_names = [c.split(" | ", 1)[1] for c in cols_s]
            if len(g_names) < 2:
                continue
            sm_s = sm[cols_s].copy()
            sm_s.columns = g_names
            top_l = []
            for gn in g_names:
                for lbl in sm_s[gn].nlargest(6).index:
                    if lbl not in top_l:
                        top_l.append(lbl)
            if not top_l:
                continue
            plot_df = sm_s.loc[top_l].copy()
            plot_df = (
                plot_df.assign(_dom=plot_df.idxmax(axis=1), _max=plot_df.max(axis=1))
                .sort_values(["_dom", "_max"], ascending=[True, False])
                .drop(columns=["_dom", "_max"])
            )
            plt.figure(figsize=(max(9.5, 2.3 * len(g_names) + 5.6), 0.44 * len(plot_df) + 2.3))
            sns.heatmap(plot_df, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
                        cbar_kws={"label": "Taux de sélection du cluster pondéré MCC (%)"})
            plt.title(
                f"[{onglet} — {sent} — {mod}] Top caractéristiques regroupées par Groupe\n"
                f"({lbl_cal_g} | Clusters redondants |r|>{SEUIL_CORR_REDONDANCE:.2f} | MCC > {SEUIL_MCC_MIN_FEATURES:.2f})",
                fontweight="bold",
            )
            plt.ylabel("")
            plt.xticks(rotation=0)
            plt.yticks(fontsize=9.2)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_R06_top_clusters_grp_{sent}_{mod}.png", dpi=200, bbox_inches="tight")
            plt.close()

    if rows_grp:
        pd.DataFrame(rows_grp).to_excel(writer, sheet_name=f"{onglet}_Clust_Grp", index=False)

# =============================================================================
# 8. POINT D'ENTRÉE DU MOTEUR 2 (CARACTÉRISTIQUES & fNIRS)
# =============================================================================
def executer_moteur_caracteristiques(
    filepath: Path = EXCEL_PATH,
    dossier_racine: Path = OUTPUT_ROOT / "moteur_caracteristiques",
    passes: list[tuple[str, tuple | None]] = PASSES_DEFAUT,
    mcc_min: float = SEUIL_MCC_MIN_FEATURES,
):
    """
    Exécute le Moteur 2 (Caractéristiques, Régions cérébrales & Corrélations fNIRS)
    avec UNE SEULE LECTURE STREAMING par onglet et filtrage strict Sig. & MCC > mcc_min.
    """
    verifier_excel(filepath)
    configurer_style_graphiques()
    xls = pd.ExcelFile(filepath)

    voisins_redondants = construire_map_voisins_redondants(DATASET_ZIP_PATH, seuil=SEUIL_CORR_REDONDANCE)

    for nom_passe, calibs_cibles in passes:
        output_dir = dossier_racine if calibs_cibles is None else (dossier_racine / nom_passe)
        output_dir.mkdir(parents=True, exist_ok=True)
        label_cal = "Calib 2 & 3" if calibs_cibles is None else f"Calib {calibs_cibles[0]} uniquement"
        nom_excel = "synthese_caracteristiques.xlsx" if calibs_cibles is None else f"synthese_caracteristiques_{nom_passe}.xlsx"

        print(f"\n{'#'*75}\n[MOTEUR 2 — CARACTÉRISTIQUES & fNIRS] Passe : {nom_passe} ({label_cal} | RF & XGBoost | MCC > {mcc_min:.2f})\nDossier : {output_dir.resolve()}\n{'#'*75}")

        final_excel = output_dir / nom_excel
        temp_excel = output_dir / f"tmp_{nom_excel}"
        recs_par_onglet = {}

        with pd.ExcelWriter(temp_excel, engine="openpyxl") as writer:
            for onglet in xls.sheet_names:
                # Identification rapide des datasets complets / quasi-complets
                df_brut = charger_onglet(filepath, onglet, seuil_fdr=SEUIL_FDR)
                if calibs_cibles is not None:
                    df_brut = df_brut[df_brut["Nb_Blocs_Calibration"].isin(calibs_cibles)].copy()
                if df_brut.empty:
                    continue

                # Audit de complétude isolé sur 'Tous' & non optimisés (évite tout biais)
                df_no = df_brut[~df_brut["Est_Optimise"]].copy()
                df_main = df_no[df_no["Groupe_Normalise"] == "Tous"].copy()
                if df_main.empty:
                    df_main = df_no.copy()
                if df_main.empty:
                    continue
                df_ok, _ = audit_completude(
                    df_main, onglet,
                    exclure_incompletes=EXCLURE_CONFIGS_INCOMPLETES,
                    seuil_completude=SEUIL_COMPLETUDE_MIN,
                )
                datasets_ok = set(df_ok["Information_DataSet"].unique())

                # Lecture UNIQUE en streaming de tout l'historique SelectKBest de l'onglet
                print(f"[{onglet}] Lecture streaming unique des historiques SelectKBest...")
                recs_tous = extraire_historique_features_complet(
                    filepath, onglet,
                    configs_selectives=CONFIGS_FEATURES_SELECTIVES,
                    datasets_autorises=None,
                    calibs_autorisees=calibs_cibles,
                    seuil_p=SEUIL_FDR,
                    mcc_min=mcc_min,
                )
                if not recs_tous:
                    print(f"[{onglet}] Aucun historique SelectKBest trouvé, ignoré.")
                    continue

                # Exclusion STRICTE des modèles optimisés pour toutes les analyses de features
                recs_non_opti = [r for r in recs_tous if not r["Est_Optimise"]]
                recs_main = [r for r in recs_non_opti if r["Groupe_Normalise"] == "Tous"]
                if not recs_main:
                    recs_main = recs_non_opti

                recs_complets = [r for r in recs_main if r["Dataset"] in datasets_ok]
                recs_tous_rf_xgb = [r for r in recs_main if r["Famille"] in FAMILLES_FEATURES_PRINCIPALES]
                recs_complets_rf_xgb = [r for r in recs_complets if r["Famille"] in FAMILLES_FEATURES_PRINCIPALES]
                recs_par_onglet[onglet] = recs_tous_rf_xgb

                # 1. Meilleures caractéristiques par Sentiment (RF & XGBoost, datasets complets/quasi-complets)
                analyser_features_par_sentiment(recs_complets_rf_xgb, onglet, output_dir, writer, label_cal)

                # 2. Comparaison des caractéristiques par Modèle (toutes familles pour Fig. 07 avec SVM & Hybride)
                analyser_features_par_modele(recs_complets, onglet, output_dir, writer, label_cal)

                # 3. Meilleures caractéristiques par Sentiment ET par Dataset (RF & XGBoost, tous datasets présents)
                analyser_features_par_dataset_et_sentiment(recs_tous_rf_xgb, onglet, output_dir, writer, label_cal)

                # 4. Régions cérébrales & Chromophores fNIRS (RF & XGBoost)
                analyser_fnirs_regions_et_chromophores_onglet(recs_tous_rf_xgb, onglet, output_dir, writer, label_cal)

                # 5. Corrélations / Connectivité fNIRS (RF & XGBoost)
                analyser_correlations_fnirs(recs_tous_rf_xgb, onglet, output_dir, writer, label_cal)

                # 6. Stabilité Jaccard (toutes familles) & Hétérogénéité inter-participants (RF vs XGBoost)
                analyser_stabilite_et_participants(recs_complets, onglet, output_dir, writer)
                
                # 6b. Comparaison des caractéristiques & régions par Groupe (Tous vs Contrôle vs Stress, RF & XGBoost non optimisés)
                recs_grp_rf_xgb = [r for r in recs_non_opti if r["Famille"] in FAMILLES_FEATURES_PRINCIPALES]
                analyser_caracteristiques_par_groupe(recs_grp_rf_xgb, onglet, output_dir, writer, label_cal)

                # 6c. Versions étendues avec features redondantes (|r| > 0.85) :
                #     - Top features, cartographie fNIRS & analyses par Groupe (+ topographies par Groupe)
                #     - Comparaison directe Avant vs Après (régions cérébrales & topographies par Groupe)
                #     - Top caractéristiques regroupées par clusters de redondance (par Sentiment & par Groupe)
                if voisins_redondants:
                    dir_red = output_dir / "redondances"
                    dir_red.mkdir(parents=True, exist_ok=True)
                    recs_comp_ext = etendre_recs_avec_redondances(recs_complets_rf_xgb, voisins_redondants)
                    recs_tous_ext = etendre_recs_avec_redondances(recs_tous_rf_xgb, voisins_redondants)
                    recs_grp_ext = etendre_recs_avec_redondances(recs_grp_rf_xgb, voisins_redondants)

                    analyser_features_par_sentiment(recs_comp_ext, f"{onglet}_Red", dir_red, writer, f"{label_cal} + Redondantes")
                    analyser_fnirs_regions_et_chromophores_onglet(recs_tous_ext, f"{onglet}_Red", dir_red, writer, f"{label_cal} + Redondantes")
                    analyser_caracteristiques_par_groupe(recs_grp_ext, f"{onglet}_Red", dir_red, writer, f"{label_cal} + Redondantes")
                    analyser_impact_redondantes(recs_tous_rf_xgb, recs_tous_ext, onglet, dir_red, writer, label_cal)
                    analyser_regions_avant_apres_global_et_groupes(
                        recs_tous_rf_xgb, recs_tous_ext,
                        recs_grp_rf_xgb, recs_grp_ext,
                        onglet, dir_red, writer, label_cal,
                    )
                    analyser_top_features_regroupees(
                        recs_complets_rf_xgb, recs_grp_rf_xgb,
                        voisins_redondants, onglet, dir_red, writer, label_cal,
                    )

            # 7. Comparaison inter-onglets (Binaire vs Conteneur sur datasets communs)
            comparer_binaire_vs_conteneur(recs_par_onglet, output_dir, writer, label_cal)

        sauvegarder_excel_atomique(temp_excel, final_excel)
        taille_ko = final_excel.stat().st_size / 1024.0
        print(f"\n[MOTEUR 2] Terminé ({nom_passe}) -> {final_excel.name} ({taille_ko:.1f} Ko)")


if __name__ == "__main__":
    executer_moteur_caracteristiques()
