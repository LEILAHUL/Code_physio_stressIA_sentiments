"""
MOTEUR 4 — IMPACT DE LA VARIABILITÉ DES QUESTIONNAIRES SUR LES PERFORMANCES DES GROUPES
=======================================================================================
Croise la variabilité des réponses aux questionnaires (Score_Confiance, Score_SoA,
Score_TiA) — calculée par groupe (Tous, Contrôle, Stress) et par dataset — avec les
performances des modèles d'apprentissage automatique (MCC, Accuracy, IC 95 %, FDR).

Exécution autonome :
    python moteur_variabilite_questionnaires.py
"""

import json
import re
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

from config_et_chargement import (
    BASE_DIR,
    DATASET_ZIP_PATH,
    DOSSIER_LSL_PATH,
    DOSSIER_SOCIO_PATH,
    EXCEL_PATH,
    METRIQUE_PRINCIPALE,
    ORDRE_GROUPES,
    OUTPUT_ROOT,
    PALETTE_GROUPES,
    PASSES_DEFAUT,
    SEUIL_FDR,
    charger_onglet,
    configurer_style_graphiques,
    parse_dataset_info,
    sauvegarder_excel_atomique,
    verifier_excel,
)

# Permet d'importer preparation.* et utils.* situés dans le dossier parent
if str(BASE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(BASE_DIR.parent))

from preparation.feature_engineering import extraire_numero_bloc
from preparation.questionnaires import charger_scores_questionnaires

try:
    from utils.data_utils import appliquer_seuils_cibles, obtenir_seuils_cibles
    _HAS_UTILS_SEUILS = True
except ImportError:
    _HAS_UTILS_SEUILS = False

QUESTIONNAIRES = ["Score_Confiance", "Score_SoA", "Score_TiA"]
METHODE_SEUIL = "Equitable"


# =============================================================================
# 1. UTILITAIRES (GROUPES JSON, SEUILS, CORRÉLATIONS SÉCURISÉES)
# =============================================================================
def _extraire_id_numerique(val) -> str:
    match = re.search(r"(\d+)", str(val))
    return match.group(1) if match else str(val).strip()


def _trouver_cle_json(obj, cle):
    if isinstance(obj, dict):
        if cle in obj and obj[cle] is not None:
            return obj[cle]
        for v in obj.values():
            res = _trouver_cle_json(v, cle)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _trouver_cle_json(item, cle)
            if res is not None:
                return res
    return None


def _charger_groupes_participants(dossier_socio: Path) -> pd.DataFrame:
    """Lit 'conditionXP_FRNQ' dans *donnesParticipants*json -> 'Contrôle' / 'Stress'."""
    if not dossier_socio.exists():
        print(f"[!] Dossier socio introuvable : {dossier_socio}")
        return pd.DataFrame(columns=["_pid_num", "condition_groupe", "Groupe_Normalise"])

    mapping_labels = {1: "Contrôle", 2: "Stress"}
    lignes = []
    for fichier in dossier_socio.rglob("*donnesParticipants*json"):
        match_pid = re.search(r"participant\s*(\d+)", fichier.name, re.IGNORECASE)
        if not match_pid:
            continue
        try:
            with open(fichier, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        val_cond = _trouver_cle_json(data, "conditionXP_FRNQ")
        if val_cond is None:
            continue
        try:
            cond_int = int(float(str(val_cond).strip()))
        except ValueError:
            continue
        if cond_int in mapping_labels:
            lignes.append({
                "_pid_num": match_pid.group(1),
                "condition_groupe": cond_int,
                "Groupe_Normalise": mapping_labels[cond_int],
            })
    return pd.DataFrame(lignes).drop_duplicates(subset=["_pid_num"])


def _nom_base_vers_ds_label(nom_base: str) -> str:
    """Convertit le nom d'un CSV du ZIP au format DS_Label de config_et_chargement."""
    txt = str(nom_base)
    if not txt.startswith("Config:"):
        m = re.search(r"(\d+s_.+)$", txt)
        txt = f"Config: {m.group(1)}" if m else f"Config: {txt}"
    return str(parse_dataset_info(txt)["DS_Label"])


def _normaliser_seuils(seuils) -> list[float]:
    if seuils is None:
        return []
    if isinstance(seuils, (int, float, np.floating, np.integer)):
        return [float(seuils)]
    if isinstance(seuils, dict):
        return sorted(float(v) for v in seuils.values() if isinstance(v, (int, float, np.floating, np.integer)))
    return sorted(float(x) for x in seuils)


def _discretiser_cible(y: pd.Series, mode: str, quest: str) -> tuple[pd.Series, list[float]]:
    """Applique vos fonctions exactes de seuillage (ou quantiles en secours)."""
    if _HAS_UTILS_SEUILS:
        meta_info = {
            "Methode_Seuil": METHODE_SEUIL,
            "Nom_Questionnaire_Brut": quest,
            "Type_Prediction": "Absolu",
        }
        seuils_bruts = obtenir_seuils_cibles(y, mode, meta_info=meta_info, y_fallback=None)
        y_cls = pd.Series(appliquer_seuils_cibles(y, mode, seuils_bruts), index=y.index)
        return y_cls, _normaliser_seuils(seuils_bruts)

    if mode == "binaire":
        s = [float(y.median())]
        y_cls = (y > s[0]).astype(int)
    else:
        q1, q2 = float(y.quantile(1 / 3)), float(y.quantile(2 / 3))
        s = [q1, q2]
        y_cls = pd.Series(np.digitize(y.values, bins=s, right=True), index=y.index)
    return y_cls, s


def _safe_corr(x, y):
    """Retourne (r_pearson, p_pearson, rho_spearman, p_spearman) sans planter sur série constante."""
    df_xy = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df_xy) < 4 or df_xy["x"].nunique() < 2 or df_xy["y"].nunique() < 2:
        return np.nan, np.nan, np.nan, np.nan
    rp, pp = pearsonr(df_xy["x"], df_xy["y"])
    rs, ps = spearmanr(df_xy["x"], df_xy["y"])
    return float(rp), float(pp), float(rs), float(ps)


def _etoiles_p(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# =============================================================================
# 2. EXTRACTION DES MÉTRIQUES DE VARIABILITÉ PAR DATASET, SENTIMENT ET GROUPE
# =============================================================================
def extraire_variabilite_questionnaires(
    zip_path: Path = DATASET_ZIP_PATH,
    dossier_socio: Path = DOSSIER_SOCIO_PATH,
    dossier_lsl: Path = DOSSIER_LSL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcule pour chaque (DS_Label × Mode × Sentiment × Groupe_Normalise) :
    - Dispersion globale : SD_Total, IQR, Etendue, CV_pct
    - Variabilité intra-participant : SD_Intra_Moy, SD_Intra_Med, Amplitude_Intra_Moy,
      Pct_Sujets_Invariants (SD == 0), Ratio_Var_Intra_Pct (part de variance intra / totale)
    - Structure des classes & seuils : Entropie_Classes_Norm, Part_Classe_Maj_pct,
      Pct_Proche_Seuil (±5 % de l'étendue autour d'un seuil), Pct_Sujets_Monoclasse.
    Retourne aussi le détail par participant (df_sujets) pour les distributions individuelles.
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive ZIP introuvable : {zip_path}")

    lsl_arg = str(dossier_lsl) if dossier_lsl.exists() else "Logs_LSL"
    df_labels = charger_scores_questionnaires(str(dossier_socio), dossier_lsl=lsl_arg)
    df_groupes = _charger_groupes_participants(dossier_socio)

    with zipfile.ZipFile(zip_path, "r") as zf:
        fichiers_csv = sorted(
            f for f in zf.namelist()
            if f.startswith("features_cohorte_") and f.endswith(".csv")
        )

    lignes_var = []
    lignes_sujets = []

    for nom_csv in fichiers_csv:
        nom_base = nom_csv.replace("features_cohorte_", "").replace(".csv", "")
        ds_label = _nom_base_vers_ds_label(nom_base)

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(f"features_cohorte_{nom_base}.csv") as f:
                    cols_dispo = pd.read_csv(f, nrows=0).columns.tolist()
                    cols_keep = [c for c in ["participant_id", "Event_Name", "occurrence_bloc", "sous_fenetre_locale"] if c in cols_dispo]
                with zf.open(f"features_cohorte_{nom_base}.csv") as f:
                    df_feat = pd.read_csv(f, usecols=cols_keep)
                with zf.open(f"metadata_brut_{nom_base}.csv") as f:
                    meta_dispo = pd.read_csv(f, nrows=0).columns.tolist()
                    meta_keep = [c for c in ["participant_id", "occurrence_bloc", "sous_fenetre_locale"] if c in meta_dispo]
                with zf.open(f"metadata_brut_{nom_base}.csv") as f:
                    df_meta = pd.read_csv(f, usecols=meta_keep)
        except KeyError:
            continue

        masque = df_feat["Event_Name"].str.contains("bloc start|vas ended", case=False, na=False)
        df_feat = df_feat[masque].copy()
        if df_feat.empty:
            continue

        if "occurrence_bloc" not in df_feat.columns:
            df_feat["occurrence_bloc"] = df_feat["Event_Name"].apply(extraire_numero_bloc)
        df_feat = df_feat.dropna(subset=["occurrence_bloc"])

        for d in (df_feat, df_meta):
            if "sous_fenetre_locale" in d.columns:
                d["window_id"] = d["sous_fenetre_locale"].astype(int)
            else:
                d["window_id"] = d.groupby(["participant_id", "occurrence_bloc"]).cumcount() + 1

        df_m = pd.merge(df_feat, df_labels, on=["participant_id", "occurrence_bloc"], how="inner")
        df_master = pd.merge(
            df_m,
            df_meta[["participant_id", "occurrence_bloc", "window_id"]],
            on=["participant_id", "occurrence_bloc", "window_id"],
            how="inner",
        )
        if df_master.empty:
            continue

        if not df_groupes.empty:
            df_master["_pid_num"] = df_master["participant_id"].apply(_extraire_id_numerique)
            df_master = df_master.drop(columns=["condition_groupe", "Groupe_Normalise"], errors="ignore")
            df_master = pd.merge(df_master, df_groupes, on="_pid_num", how="left")
        else:
            df_master["Groupe_Normalise"] = np.nan

        # Déduplication au niveau (participant × bloc) : 1 ligne = 1 réponse réelle au questionnaire
        df_blocs = df_master.drop_duplicates(subset=["participant_id", "occurrence_bloc"]).copy()

        for quest in QUESTIONNAIRES:
            if quest not in df_blocs.columns:
                continue
            sentiment = quest.replace("Score_", "")
            sub_q = df_blocs.dropna(subset=[quest]).copy()
            if sub_q.empty:
                continue

            # Détail individuel (pour distributions V02) sur le dataset complet le plus riche
            for pid, g_p in sub_q.groupby("participant_id"):
                if len(g_p) < 2:
                    continue
                grp_p = g_p["Groupe_Normalise"].iloc[0]
                if pd.isna(grp_p):
                    continue
                vals_p = g_p[quest].values.astype(float)
                lignes_sujets.append({
                    "DS_Label": ds_label,
                    "Sentiment": sentiment,
                    "Participant": pid,
                    "Groupe_Normalise": grp_p,
                    "Nb_Blocs": len(vals_p),
                    "Score_Moy_Sujet": float(np.mean(vals_p)),
                    "SD_Intra_Sujet": float(np.std(vals_p, ddof=1)),
                    "Amplitude_Sujet": float(np.max(vals_p) - np.min(vals_p)),
                    "Est_Invariant": float(np.std(vals_p, ddof=0)) == 0.0,
                })

            # Calcul par Groupe : Tous, Contrôle, Stress
            for grp_nom in ORDRE_GROUPES:
                if grp_nom == "Tous":
                    g_df = sub_q
                else:
                    g_df = sub_q[sub_q["Groupe_Normalise"] == grp_nom]
                if len(g_df) < 5:
                    continue

                y = g_df[quest].astype(float)
                sd_tot = float(y.std(ddof=1))
                moy = float(y.mean())
                med = float(y.median())
                q25, q75 = float(y.quantile(0.25)), float(y.quantile(0.75))
                iqr = q75 - q25
                etendue = float(y.max() - y.min())
                cv_pct = (sd_tot / abs(moy) * 100.0) if abs(moy) > 1e-9 else np.nan

                # Statistiques intra-participant (sujets avec >= 2 blocs)
                par_suj = g_df.groupby("participant_id")[quest].agg(["count", "mean", "std", "min", "max"])
                par_suj_multi = par_suj[par_suj["count"] >= 2].copy()
                if not par_suj_multi.empty:
                    sd_intra_moy = float(par_suj_multi["std"].mean())
                    sd_intra_med = float(par_suj_multi["std"].median())
                    amp_intra_moy = float((par_suj_multi["max"] - par_suj_multi["min"]).mean())
                    pct_invariants = float((par_suj_multi["std"] == 0).mean() * 100.0)
                else:
                    sd_intra_moy = sd_intra_med = amp_intra_moy = pct_invariants = np.nan

                # Décomposition exacte de la variance : Var_intra / Var_totale (%)
                moy_suj_map = g_df.groupby("participant_id")[quest].transform("mean")
                var_tot = float(((y - moy) ** 2).mean())
                var_intra = float(((y - moy_suj_map) ** 2).mean())
                ratio_var_intra = (var_intra / var_tot * 100.0) if var_tot > 0 else np.nan

                # Indicateurs dépendants du mode de découpage (Binaire vs Multiclasse)
                for mode, onglet_cible in [("binaire", "Binaire"), ("multiclasse", "Conteneur")]:
                    k_classes = 2 if mode == "binaire" else 3
                    y_cls, seuils = _discretiser_cible(y, mode, quest)

                    probs = y_cls.value_counts(normalize=True).values
                    entropie = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                    entropie_norm = entropie / np.log(k_classes)
                    part_maj = float(probs.max() * 100.0)

                    # % de réponses proches d'un seuil (±5 % de l'étendue observée)
                    marge = 0.05 * etendue if etendue > 0 else 0.0
                    if seuils and marge > 0:
                        dist_min = np.min([np.abs(y.values - s) for s in seuils], axis=0)
                        pct_proche_seuil = float((dist_min <= marge).mean() * 100.0)
                    else:
                        pct_proche_seuil = np.nan

                    # % de participants monoclasses (tous leurs blocs dans la même classe)
                    df_tmp_cls = pd.DataFrame({"pid": g_df["participant_id"].values, "cls": y_cls.values})
                    nb_cls_par_suj = df_tmp_cls.groupby("pid")["cls"].agg(["count", "nunique"])
                    nb_cls_multi = nb_cls_par_suj[nb_cls_par_suj["count"] >= 2]
                    pct_monoclasse = float((nb_cls_multi["nunique"] == 1).mean() * 100.0) if not nb_cls_multi.empty else np.nan

                    lignes_var.append({
                        "DS_Label": ds_label,
                        "Onglet": onglet_cible,
                        "Mode": mode,
                        "Sentiment": sentiment,
                        "Groupe_Normalise": grp_nom,
                        "Nb_Sujets": int(g_df["participant_id"].nunique()),
                        "Nb_Reponses_Blocs": int(len(g_df)),
                        "Score_Moy": round(moy, 3),
                        "Score_Med": round(med, 3),
                        "SD_Total": round(sd_tot, 3),
                        "IQR": round(iqr, 3),
                        "Etendue_Totale": round(etendue, 3),
                        "CV_pct": round(cv_pct, 2) if pd.notna(cv_pct) else np.nan,
                        "SD_Intra_Moy": round(sd_intra_moy, 3) if pd.notna(sd_intra_moy) else np.nan,
                        "SD_Intra_Med": round(sd_intra_med, 3) if pd.notna(sd_intra_med) else np.nan,
                        "Amplitude_Intra_Moy": round(amp_intra_moy, 3) if pd.notna(amp_intra_moy) else np.nan,
                        "Pct_Sujets_Invariants": round(pct_invariants, 1) if pd.notna(pct_invariants) else np.nan,
                        "Ratio_Var_Intra_Pct": round(ratio_var_intra, 1) if pd.notna(ratio_var_intra) else np.nan,
                        "Entropie_Classes_Norm": round(entropie_norm, 3),
                        "Part_Classe_Maj_pct": round(part_maj, 1),
                        "Pct_Proche_Seuil": round(pct_proche_seuil, 1) if pd.notna(pct_proche_seuil) else np.nan,
                        "Pct_Sujets_Monoclasse": round(pct_monoclasse, 1) if pd.notna(pct_monoclasse) else np.nan,
                    })

    return pd.DataFrame(lignes_var), pd.DataFrame(lignes_sujets)


# =============================================================================
# 3. GRAPHIQUES DE VARIABILITÉ PURE (V01 & V02)
# =============================================================================
def tracer_profil_variabilite_groupes(df_var: pd.DataFrame, df_sujets: pd.DataFrame, output_dir: Path):
    """V01 (profil global de variabilité par Groupe × Sentiment) et V02 (distributions individuelles)."""
    # Prendre le mode binaire (les métriques de variabilité brute sont identiques entre modes)
    sub = df_var[df_var["Mode"] == "binaire"].copy()
    if sub.empty:
        return

    # Moyenne par (Sentiment × Groupe) sur les datasets disponibles
    agg_sg = sub.groupby(["Sentiment", "Groupe_Normalise"], as_index=False)[[
        "SD_Total", "SD_Intra_Moy", "Pct_Sujets_Invariants", "Ratio_Var_Intra_Pct"
    ]].mean()
    ordre_sent = sorted(agg_sg["Sentiment"].unique())
    grps = [g for g in ORDRE_GROUPES if g in agg_sg["Groupe_Normalise"].unique()]
    pal = {g: PALETTE_GROUPES.get(g, "#64748b") for g in grps}

    # --- V01 : 4 panneaux de variabilité par Groupe × Sentiment ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    metriques_v01 = [
        ("SD_Total", "Dispersion globale (Écart-type total)", "%.2f"),
        ("SD_Intra_Moy", "Variabilité intra-participant moyenne (SD intra)", "%.2f"),
        ("Ratio_Var_Intra_Pct", "Part de variance intra-participant (%)", "%.1f%%"),
        ("Pct_Sujets_Invariants", "Participants invariants — réponses constantes (%)", "%.1f%%"),
    ]
    for ax, (col, titre, fmt) in zip(axes.flat, metriques_v01):
        sns.barplot(
            data=agg_sg, x="Sentiment", y=col, hue="Groupe_Normalise",
            order=ordre_sent, hue_order=grps, palette=pal, ax=ax,
        )
        for c in ax.containers:
            ax.bar_label(c, fmt=fmt, padding=2, fontsize=8.8, fontweight="bold")
        ax.set_title(titre, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.legend(title="Groupe", loc="best", fontsize=9)

    fig.suptitle("Profil de variabilité des réponses aux questionnaires par Groupe et Sentiment", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "V01_profil_variabilite_groupes.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- V02 : Distribution des SD individuels (Contrôle vs Stress) avec Mann-Whitney U ---
    if df_sujets.empty:
        return
    # Choisir le dataset ayant le plus de participants pour éviter les doublons inter-datasets
    ds_ref = df_sujets.groupby("DS_Label")["Participant"].nunique().idxmax()
    suj_ref = df_sujets[df_sujets["DS_Label"] == ds_ref].copy()
    grps_sc = [g for g in ["Contrôle", "Stress"] if g in suj_ref["Groupe_Normalise"].unique()]
    if len(grps_sc) < 2:
        return

    fig, axes = plt.subplots(1, len(ordre_sent), figsize=(6.0 * len(ordre_sent), 5.6), squeeze=False)
    axes = axes[0]
    for ax, sent in zip(axes, ordre_sent):
        s_df = suj_ref[suj_ref["Sentiment"] == sent]
        sns.boxplot(
            data=s_df, x="Groupe_Normalise", y="SD_Intra_Sujet", hue="Groupe_Normalise",
            order=grps_sc, hue_order=grps_sc, palette=pal, showfliers=False, width=0.5, legend=False, ax=ax,
        )
        sns.stripplot(
            data=s_df, x="Groupe_Normalise", y="SD_Intra_Sujet",
            order=grps_sc, color="#0f172a", alpha=0.55, size=5, jitter=0.18, ax=ax,
        )
        v_ctrl = s_df[s_df["Groupe_Normalise"] == "Contrôle"]["SD_Intra_Sujet"].dropna()
        v_str = s_df[s_df["Groupe_Normalise"] == "Stress"]["SD_Intra_Sujet"].dropna()
        if len(v_ctrl) >= 3 and len(v_str) >= 3:
            _, p_mwu = mannwhitneyu(v_ctrl, v_str, alternative="two-sided")
            inv_c = (v_ctrl == 0).mean() * 100.0
            inv_s = (v_str == 0).mean() * 100.0
            ax.set_title(
                f"{sent}\nMWU p={p_mwu:.3f}{_etoiles_p(p_mwu)} | Invariants: Ctrl {inv_c:.0f}% vs Stress {inv_s:.0f}%",
                fontweight="bold", fontsize=10.5,
            )
        else:
            ax.set_title(sent, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Écart-type intra-participant (SD)" if ax == axes[0] else "")

    fig.suptitle(f"Distribution de la variabilité intra-participant : Contrôle vs Stress\n(Dataset de référence : {ds_ref})", fontweight="bold", y=1.04)
    plt.tight_layout()
    plt.savefig(output_dir / "V02_distributions_sd_intra_sujets.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 4. CROISEMENT VARIABILITÉ × PERFORMANCES ML DES GROUPES (V03 À V06)
# =============================================================================
def analyser_impact_variabilite_sur_perf(
    df_perf: pd.DataFrame,
    df_var_onglet: pd.DataFrame,
    onglet: str,
    output_dir: Path,
    writer: pd.ExcelWriter,
    metrique: str = METRIQUE_PRINCIPALE,
    label_cal: str = "Calib 2 & 3",
):
    """Croise variabilité des questionnaires et performances ML par (Dataset × Sentiment × Groupe)."""
    sub_p = df_perf[(~df_perf["Est_Optimise"]) & (df_perf["Nb_Blocs_Calibration"] > 0)].copy()
    if sub_p.empty or df_var_onglet.empty:
        return

    sub_p["Largeur_IC95_pts"] = sub_p["CI_High"] - sub_p["CI_Low"]

    perf_agg = (
        sub_p.groupby(["DS_Label", "Sentiment", "Groupe_Normalise"], as_index=False)
        .agg(
            Nb_Runs=(metrique, "count"),
            MCC_Moy=("MCC", "mean"),
            MCC_Max=("MCC", "max"),
            Acc_Moy_pct=("Accuracy_pct", "mean"),
            Pct_Sig_FDR=("Significatif_FDR", lambda x: 100.0 * x.mean()),
            Largeur_IC95_Moy=("Largeur_IC95_pts", "mean"),
        )
        .round(3)
    )

    # Agréger par (DS_Label, Sentiment, Groupe_Normalise) pour garantir l'unicité des clés
    df_var_agg = (
        df_var_onglet.groupby(["DS_Label", "Sentiment", "Groupe_Normalise"], as_index=False)
        .mean(numeric_only=True)
    )
    fusion = pd.merge(perf_agg, df_var_agg, on=["DS_Label", "Sentiment", "Groupe_Normalise"], how="inner")
    niveau_jointure = "Dataset × Sentiment × Groupe"

    # Secours si les noms de datasets ne recouvrent pas : jointure sur (Sentiment, Groupe_Normalise)
    if len(fusion) < 4:
        var_sg = df_var_onglet.groupby(["Sentiment", "Groupe_Normalise"], as_index=False).mean(numeric_only=True)
        perf_sg = perf_agg.groupby(["Sentiment", "Groupe_Normalise"], as_index=False).mean(numeric_only=True)
        fusion = pd.merge(perf_sg, var_sg, on=["Sentiment", "Groupe_Normalise"], how="inner")
        fusion["DS_Label"] = "Moyenne_Datasets"
        niveau_jointure = "Sentiment × Groupe"

    if fusion.empty:
        print(f"[{onglet}] Aucune correspondance variabilité ↔ performance trouvée.")
        return

    print(f"[{onglet}] Impact variabilité ↔ performance : {len(fusion)} points ({niveau_jointure})")
    fusion.round(3).to_excel(writer, sheet_name=f"{onglet}_Var_x_Perf", index=False)

    grps = [g for g in ORDRE_GROUPES if g in fusion["Groupe_Normalise"].unique()]
    pal = {g: PALETTE_GROUPES.get(g, "#64748b") for g in grps}
    ordre_sent = sorted(fusion["Sentiment"].unique())
    col_perf = "MCC_Moy" if metrique == "MCC" else "Acc_Moy_pct"

    # --- V03 : 4 scatterplots Variabilité vs Performance (MCC moyen) ---
    axes_var = [
        ("SD_Total", "Dispersion globale (SD total)"),
        ("SD_Intra_Moy", "Variabilité intra-participant (SD intra)"),
        ("Pct_Sujets_Monoclasse", "Participants monoclasses (%)"),
        ("Pct_Proche_Seuil", "Réponses proches du seuil (±5 % étendue, %)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, (col_x, lbl_x) in zip(axes.flat, axes_var):
        sub_xy = fusion.dropna(subset=[col_x, col_perf])
        sns.scatterplot(
            data=sub_xy, x=col_x, y=col_perf, hue="Groupe_Normalise", style="Sentiment",
            hue_order=grps, palette=pal, s=110, alpha=0.88, ax=ax,
        )
        if len(sub_xy) >= 4 and sub_xy[col_x].nunique() >= 2:
            sns.regplot(
                data=sub_xy, x=col_x, y=col_perf, scatter=False,
                color="#334155", line_kws={"linestyle": "--", "linewidth": 1.8}, ci=None, ax=ax,
            )
        rp, pp, rs, ps = _safe_corr(sub_xy[col_x], sub_xy[col_perf])
        stat_txt = f"Pearson r={rp:+.2f} (p={pp:.3f}{_etoiles_p(pp)})\nSpearman ρ={rs:+.2f} (p={ps:.3f}{_etoiles_p(ps)})" if pd.notna(rp) else "N insuffisant"
        ax.set_title(f"{lbl_x}\n{stat_txt}", fontweight="bold", fontsize=10.5)
        ax.set_xlabel(lbl_x)
        ax.set_ylabel(f"{col_perf} ({label_cal})")
        ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.2, loc="best")

    fig.suptitle(f"[{onglet}] Impact de la variabilité des questionnaires sur les performances des groupes\n({label_cal} | {niveau_jointure} | N={len(fusion)})", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_V03_var_vs_perf_scatter.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- V04 : Comparaison directe Δ Variabilité vs Δ Performance (Stress − Contrôle) ---
    if {"Stress", "Contrôle"}.issubset(set(fusion["Groupe_Normalise"].unique())):
        piv_s = (
            fusion[fusion["Groupe_Normalise"] == "Stress"]
            .groupby(["DS_Label", "Sentiment"])
            .mean(numeric_only=True)
        )
        piv_c = (
            fusion[fusion["Groupe_Normalise"] == "Contrôle"]
            .groupby(["DS_Label", "Sentiment"])
            .mean(numeric_only=True)
        )
        communs = piv_s.index.intersection(piv_c.index)
        if len(communs) >= 2:
            delta_df = pd.DataFrame(index=communs)
            for c in ["MCC_Moy", "MCC_Max", "Acc_Moy_pct", "SD_Total", "SD_Intra_Moy", "Ratio_Var_Intra_Pct", "Pct_Sujets_Monoclasse", "Entropie_Classes_Norm", "Pct_Proche_Seuil"]:
                delta_df[f"Delta_{c}"] = piv_s.loc[communs, c] - piv_c.loc[communs, c]
            delta_df = delta_df.reset_index()
            delta_df.round(3).to_excel(writer, sheet_name=f"{onglet}_Delta_Str_Ctrl", index=False)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

            # Panneau gauche : Écart moyen Stress − Contrôle par Sentiment (Δ SD_Intra & Δ MCC)
            agg_d = delta_df.groupby("Sentiment", as_index=False)[["Delta_SD_Intra_Moy", "Delta_MCC_Moy", "Delta_Pct_Sujets_Monoclasse"]].mean()
            x_pos = np.arange(len(agg_d))
            w = 0.36
            b1 = ax1.bar(x_pos - w / 2, agg_d["Delta_MCC_Moy"], width=w, color="#dc2626", label="Δ MCC moyen (Stress − Ctrl)")
            ax1.axhline(0, color="black", linewidth=1.0)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(agg_d["Sentiment"], fontweight="bold")
            ax1.set_ylabel("Δ MCC moyen (Stress − Contrôle)", color="#dc2626", fontweight="bold")
            for bar, v in zip(b1, agg_d["Delta_MCC_Moy"]):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + (0.004 if v >= 0 else -0.008), f"{v:+.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#991b1b")

            ax1_r = ax1.twinx()
            b2 = ax1_r.bar(x_pos + w / 2, agg_d["Delta_SD_Intra_Moy"], width=w, color="#2563eb", alpha=0.8, label="Δ SD intra-sujet (Stress − Ctrl)")
            ax1_r.set_ylabel("Δ SD intra-participant (Stress − Contrôle)", color="#2563eb", fontweight="bold")
            for bar, v in zip(b2, agg_d["Delta_SD_Intra_Moy"]):
                ax1_r.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.8, fontweight="bold", color="#1e3a8a")

            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax1_r.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8.5)
            ax1.set_title("Écart Stress − Contrôle par Sentiment\n(Performance ML vs Variabilité intra-sujet)", fontweight="bold")

            # Panneau droit : Scatter Δ SD_Intra vs Δ MCC sur chaque (Dataset × Sentiment)
            sns.scatterplot(
                data=delta_df, x="Delta_SD_Intra_Moy", y="Delta_MCC_Moy",
                hue="Sentiment", s=130, alpha=0.9, ax=ax2,
            )
            if len(delta_df) >= 4 and delta_df["Delta_SD_Intra_Moy"].nunique() >= 2:
                sns.regplot(
                    data=delta_df, x="Delta_SD_Intra_Moy", y="Delta_MCC_Moy",
                    scatter=False, color="#334155", line_kws={"linestyle": "--"}, ci=None, ax=ax2,
                )
            ax2.axhline(0, color="gray", linestyle=":", alpha=0.7)
            ax2.axvline(0, color="gray", linestyle=":", alpha=0.7)
            rp_d, pp_d, rs_d, ps_d = _safe_corr(delta_df["Delta_SD_Intra_Moy"], delta_df["Delta_MCC_Moy"])
            txt_d = f"r={rp_d:+.2f} (p={pp_d:.3f}) | ρ={rs_d:+.2f} (p={ps_d:.3f})" if pd.notna(rp_d) else ""
            ax2.set_title(f"Δ Variabilité intra vs Δ MCC (Stress − Contrôle)\n{txt_d}", fontweight="bold")
            ax2.set_xlabel("Δ SD intra-participant (Stress − Contrôle)")
            ax2.set_ylabel("Δ MCC moyen (Stress − Contrôle)")
            ax2.legend(title="Sentiment", loc="best")

            fig.suptitle(f"[{onglet}] L'écart de variabilité explique-t-il l'écart de performance Stress vs Contrôle ? ({label_cal})", fontweight="bold", y=1.03)
            plt.tight_layout()
            plt.savefig(output_dir / f"{onglet}_V04_delta_var_vs_delta_perf.png", dpi=200, bbox_inches="tight")
            plt.close()

    # --- V05 : Heatmap des corrélations (Spearman) Indicateurs de variabilité × Métriques ML ---
    cols_var_h = [
        "SD_Total", "IQR", "CV_pct", "SD_Intra_Moy", "Amplitude_Intra_Moy",
        "Ratio_Var_Intra_Pct", "Pct_Sujets_Invariants", "Pct_Sujets_Monoclasse",
        "Entropie_Classes_Norm", "Part_Classe_Maj_pct", "Pct_Proche_Seuil",
    ]
    cols_perf_h = ["MCC_Moy", "MCC_Max", "Acc_Moy_pct", "Pct_Sig_FDR", "Largeur_IC95_Moy"]
    mat_rho = pd.DataFrame(np.nan, index=cols_var_h, columns=cols_perf_h)
    annot_h = pd.DataFrame("", index=cols_var_h, columns=cols_perf_h)
    rows_corr = []

    for cv in cols_var_h:
        for cp in cols_perf_h:
            rp, pp, rs, ps = _safe_corr(fusion[cv], fusion[cp])
            mat_rho.loc[cv, cp] = rs
            annot_h.loc[cv, cp] = f"{rs:+.2f}{_etoiles_p(ps)}" if pd.notna(rs) else "—"
            rows_corr.append({
                "Indicateur_Variabilite": cv, "Metrique_Perf": cp,
                "Pearson_r": round(rp, 3) if pd.notna(rp) else np.nan,
                "Pearson_p": round(pp, 4) if pd.notna(pp) else np.nan,
                "Spearman_rho": round(rs, 3) if pd.notna(rs) else np.nan,
                "Spearman_p": round(ps, 4) if pd.notna(ps) else np.nan,
            })

    pd.DataFrame(rows_corr).to_excel(writer, sheet_name=f"{onglet}_Corr_VarPerf", index=False)

    if mat_rho.notna().any().any():
        plt.figure(figsize=(10.5, 6.8))
        sns.heatmap(
            mat_rho, annot=annot_h, fmt="", cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0,
            linewidths=0.6, cbar_kws={"label": "Corrélation de Spearman (ρ)"},
        )
        plt.title(f"[{onglet}] Corrélations entre variabilité des questionnaires et performances ML\n({label_cal} | N={len(fusion)} | * p<0.05, ** p<0.01, *** p<0.001)", fontweight="bold")
        plt.ylabel("")
        plt.xlabel("")
        plt.tight_layout()
        plt.savefig(output_dir / f"{onglet}_V05_heatmap_corr_var_perf.png", dpi=200, bbox_inches="tight")
        plt.close()

    # --- V06 : Mise en regard directe Monoclasses / Ambiguïté de seuil vs MCC par Groupe × Sentiment ---
    agg_v06 = fusion.groupby(["Sentiment", "Groupe_Normalise"], as_index=False)[[
        "Pct_Sujets_Monoclasse", "Pct_Proche_Seuil", "MCC_Moy"
    ]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    panneaux = [
        ("Pct_Sujets_Monoclasse", "Sujets monoclasses (%)", "%.1f%%"),
        ("Pct_Proche_Seuil", "Réponses proches du seuil (%)", "%.1f%%"),
        ("MCC_Moy", f"MCC moyen ({label_cal})", "%.2f"),
    ]
    for ax, (col, titre, fmt) in zip(axes, panneaux):
        sns.barplot(
            data=agg_v06, x="Sentiment", y=col, hue="Groupe_Normalise",
            order=ordre_sent, hue_order=grps, palette=pal, ax=ax,
        )
        for c in ax.containers:
            ax.bar_label(c, fmt=fmt, padding=2, fontsize=8.8, fontweight="bold")
        ax.set_title(titre, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if ax != axes[-1]:
            ax.get_legend().remove()
        else:
            ax.legend(title="Groupe", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle(f"[{onglet}] Mise en regard : contraintes de seuillage des questionnaires vs Performance ML par Groupe", fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / f"{onglet}_V06_seuils_vs_perf_groupes.png", dpi=200, bbox_inches="tight")
    plt.close()


# =============================================================================
# 5. POINT D'ENTRÉE DU MOTEUR 4
# =============================================================================
def executer_moteur_variabilite_questionnaires(
    filepath: Path = EXCEL_PATH,
    zip_path: Path = DATASET_ZIP_PATH,
    dossier_socio: Path = DOSSIER_SOCIO_PATH,
    dossier_lsl: Path = DOSSIER_LSL_PATH,
    dossier_racine: Path = OUTPUT_ROOT / "moteur_variab_quest",
    passes: list[tuple[str, tuple | None]] = PASSES_DEFAUT,
    metrique: str = METRIQUE_PRINCIPALE,
):
    verifier_excel(filepath)
    configurer_style_graphiques()
    xls = pd.ExcelFile(filepath)

    print(f"\n{'#'*75}\n[MOTEUR 4 — VARIABILITÉ QUESTIONNAIRES × PERFORMANCES]\nExtraction des scores & groupes...\n{'#'*75}")
    df_var, df_sujets = extraire_variabilite_questionnaires(
        zip_path=zip_path, dossier_socio=dossier_socio, dossier_lsl=dossier_lsl
    )
    if df_var.empty:
        print("[!] Aucune donnée de questionnaire extraite.")
        return

    dossier_racine.mkdir(parents=True, exist_ok=True)
    tracer_profil_variabilite_groupes(df_var, df_sujets, dossier_racine)

    for nom_passe, calibs_cibles in passes:
        output_dir = dossier_racine if calibs_cibles is None else (dossier_racine / nom_passe)
        output_dir.mkdir(parents=True, exist_ok=True)
        label_cal = "Calib 2 & 3" if calibs_cibles is None else f"Calib {calibs_cibles[0]} uniquement"
        nom_excel = "synthese_variab_perf.xlsx" if calibs_cibles is None else f"synthese_variab_perf_{nom_passe}.xlsx"

        final_excel = output_dir / nom_excel
        temp_excel = output_dir / f"tmp_{nom_excel}"

        with pd.ExcelWriter(temp_excel, engine="openpyxl") as writer:
            df_var.to_excel(writer, sheet_name="Var_Par_DS_Grp", index=False)
            if not df_sujets.empty:
                df_sujets.to_excel(writer, sheet_name="Var_Par_Sujet", index=False)

            for onglet in xls.sheet_names:
                df_brut = charger_onglet(filepath, onglet, seuil_fdr=SEUIL_FDR)
                if calibs_cibles is not None:
                    df_brut = df_brut[df_brut["Nb_Blocs_Calibration"].isin(calibs_cibles)].copy()
                if df_brut.empty:
                    continue

                df_var_o = df_var[df_var["Onglet"] == onglet].copy()
                analyser_impact_variabilite_sur_perf(
                    df_brut, df_var_o, onglet, output_dir, writer, metrique=metrique, label_cal=label_cal
                )

        sauvegarder_excel_atomique(temp_excel, final_excel)
        print(f"[MOTEUR 4] Terminé ({nom_passe}) -> {final_excel.name} ({final_excel.stat().st_size / 1024.0:.1f} Ko)")


if __name__ == "__main__":
    executer_moteur_variabilite_questionnaires()