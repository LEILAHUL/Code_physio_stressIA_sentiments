"""
Chargement des datasets depuis l'archive ZIP et préparation des matrices
(X_brut, X_tab, y, groupes, blocs) pour les exécutions mono-tâche et Multi-Task (MTL).
"""

import io
import re
import zipfile
import traceback
import numpy as np
import pandas as pd

from preparation.questionnaires import charger_scores_questionnaires
from preparation.feature_engineering import (
    extraire_numero_bloc,
    imputer_avec_indicateurs_manquants,
)

COLS_A_EXCLURE = [
    "participant_id", "condition_groupe", "Event_Name", "Parent_Event",
    "Progression", "Duration_s", "occurrence_bloc", "index_brut",
    "Score_Confiance", "Score_SoA", "Score_TiA", "Score_VAS",
    "Event_Short", "Event_Name_Clean", "window_id", "sous_fenetre_locale",
    "Time_Offset_s", "Reference_Delta",
]


def lister_datasets_zip(chemin_zip):
    """
    Liste les noms des fichiers CSV de features (`features_cohorte_*.csv`) présents dans l'archive ZIP.

    Args:
        chemin_zip (str | Path): Chemin vers l'archive ZIP contenant les datasets.

    Returns:
        list[str]: Noms de fichiers CSV correspondants dans l'archive.
    """
    with zipfile.ZipFile(chemin_zip, "r") as zf:
        return [
            f for f in zf.namelist()
            if f.startswith("features_cohorte_") and f.endswith(".csv")
        ]


def charger_dataset_depuis_zip(
    chemin_zip,
    nom_base,
    dossier_questionnaires="Donnees socio et questionnaires",
    dossier_lsl="Logs_LSL",
):
    """
    Charge et aligne les features tabulaires, les métadonnées, les scores de questionnaires
    et le tenseur 3D brut depuis l'archive ZIP.

    Nettoie les valeurs `NaN`/`Inf` du tenseur 3D, filtre les événements de blocs, encode le sexe
    et signale les éventuelles désynchronisations ou exclusions de sujets.

    Args:
        chemin_zip (str | Path): Chemin vers l'archive ZIP du dataset.
        nom_base (str): Identifiant de configuration du dataset (sans préfixe/extension).
        dossier_questionnaires (str): Dossier contenant les questionnaires.
        dossier_lsl (str): Dossier des logs LSL.

    Returns:
        tuple[pd.DataFrame, np.ndarray, float, int] | None: `(df_master, X_brut_total, duree_fenetre,
        n_sous_fenetres_global)` ou `None` en cas d'erreur.
    """
    match_duree = re.search(r"^(\d+)s_", nom_base)
    duree_fenetre = float(match_duree.group(1)) if match_duree else 60.0

    try:
        print("\n[Préparation] Chargement des fichiers depuis l'archive ZIP unique en RAM...")
        with zipfile.ZipFile(chemin_zip, "r") as zf:
            with zf.open(f"features_cohorte_{nom_base}.csv") as f:
                df_features_raw = pd.read_csv(f).copy()

            try:
                with zf.open(f"metadata_brut_{nom_base}.csv") as f:
                    df_meta = pd.read_csv(f).copy()
            except KeyError:
                print(f"    [Alerte] Fichier metadata_brut_{nom_base}.csv introuvable.")
                return None

            try:
                npy_data = zf.read(f"X_brut_total_{nom_base}.npy")
                X_brut_total = np.load(io.BytesIO(npy_data)).astype(np.float32)

                nb_nans = np.isnan(X_brut_total).sum()
                nb_infs = np.isinf(X_brut_total).sum()
                if nb_nans > 0 or nb_infs > 0:
                    print(f"    ⚠️ [Nettoyage 3D] {nb_nans} NaN et {nb_infs} Inf détectés. Remplacement par 0.0...")
                    X_brut_total = np.nan_to_num(X_brut_total, nan=0.0, posinf=0.0, neginf=0.0)
            except KeyError:
                print(f"    [Alerte] Tenseur X_brut_total_{nom_base}.npy introuvable.")
                return None

        if "participant_id" not in df_features_raw.columns:
            print("\n⚠️ ERREUR COLONNES : 'participant_id' introuvable !")
            return None

        masque_blocs = df_features_raw["Event_Name"].str.contains("bloc start|vas ended", case=False, na=False)
        df_features = df_features_raw[masque_blocs].copy()
        if df_features.empty:
            print(f"\n⚠️ ERREUR CRITIQUE : df_features est vide après filtrage pour {nom_base}.")
            return None

        if "occurrence_bloc" not in df_features.columns:
            df_features["occurrence_bloc"] = df_features["Event_Name"].apply(extraire_numero_bloc)
        df_features = df_features.dropna(subset=["occurrence_bloc"])

        if "sous_fenetre_locale" in df_features.columns:
            df_features["window_id"] = df_features["sous_fenetre_locale"].astype(int)
        else:
            df_features["window_id"] = df_features.groupby(["participant_id", "occurrence_bloc"]).cumcount() + 1

        df_meta["index_brut"] = df_meta.index
        df_labels = charger_scores_questionnaires(dossier_questionnaires, dossier_lsl=dossier_lsl)

        if "sous_fenetre_locale" in df_meta.columns:
            df_meta["window_id"] = df_meta["sous_fenetre_locale"].astype(int)
        else:
            df_meta["window_id"] = df_meta.groupby(["participant_id", "occurrence_bloc"]).cumcount() + 1

        n_sous_fenetres_global = int(df_features.groupby(["participant_id", "occurrence_bloc"]).size().max())
        df_merged_features = pd.merge(df_features, df_labels, on=["participant_id", "occurrence_bloc"], how="inner")

        if "sexe" in df_merged_features.columns:
            df_merged_features["sexe_encode"] = (
                df_merged_features["sexe"]
                .astype(str)
                .str.lower()
                .map({
                    "masculin": 0.0, "homme": 0.0, "m": 0.0,
                    "feminin": 1.0, "femme": 1.0, "f": 1.0,
                })
                .fillna(0.5)
            )
        else:
            df_merged_features["sexe_encode"] = 0.5

        nb_physio = df_features.groupby("participant_id")["occurrence_bloc"].nunique()
        nb_lsl = df_labels.groupby("participant_id")["occurrence_bloc"].nunique()
        for pid in df_features["participant_id"].unique():
            if pid in nb_lsl.index and nb_physio.get(pid, 0) != nb_lsl.get(pid, 0):
                print(f"    ⚠️ [ALERTE DÉSYNCHRO] {pid} : {nb_physio.get(pid, 0)} blocs Physio vs {nb_lsl.get(pid, 0)} blocs Psycho.")

        sujets_avant_meta = set(df_merged_features["participant_id"].unique())
        df_master = pd.merge(
            df_merged_features,
            df_meta[["participant_id", "occurrence_bloc", "window_id", "index_brut"]],
            on=["participant_id", "occurrence_bloc", "window_id"],
            how="inner",
        )
        sujets_apres_meta = set(df_master["participant_id"].unique())
        sujets_sans_3d = sujets_avant_meta - sujets_apres_meta
        if sujets_sans_3d:
            print(f"    ⚠️ [Exclusion Cohérence ML/DL] {len(sujets_sans_3d)} sujet(s) écarté(s) (sans tenseur 3D) : {sorted(sujets_sans_3d)}")

        print(f"[Préparation] ✅ Données chargées ! ({n_sous_fenetres_global} fenêtres max par bloc)")
        return df_master, X_brut_total, duree_fenetre, n_sous_fenetres_global

    except Exception as e:
        print(f"[Erreur fatale] Données inaccessibles pour {nom_base} : {e}")
        traceback.print_exc()
        return None


def preparer_cible_monotache(df_master_lagged, X_brut_total, quest, type_pred, val_groupe):
    """
    Prépare les matrices d'entrée et la cible pour une tâche mono-tâche (un questionnaire,
    un type de prédiction et une cohorte).

    Calcule la variation par rapport au Bloc 0 si `type_pred == "Variation"`, filtre la cohorte,
    impute les valeurs manquantes tabulaires avec indicateurs et aligne le tenseur 3D.

    Args:
        df_master_lagged (pd.DataFrame): DataFrame maître enrichi temporellement.
        X_brut_total (np.ndarray): Tenseur 3D des signaux bruts.
        quest (str): Nom de la colonne cible (questionnaire).
        type_pred (str): `"Absolu"` ou `"Variation"`.
        val_groupe (int | None): Identifiant de `condition_groupe` à conserver, ou `None` pour tous.

    Returns:
        tuple | None: `(X_brut_cible, X_tab_cible, y_cible, groupes, blocs)` ou `None` si vide.
    """
    df_cible_full = df_master_lagged.dropna(subset=[quest]).copy()
    df_cible_full = df_cible_full.sort_values(by=["participant_id", "occurrence_bloc", "window_id"]).reset_index(drop=True)

    if type_pred == "Absolu":
        y_cible_full = df_cible_full[quest]
    else:
        mask_fam = df_cible_full["occurrence_bloc"] == 0
        moyennes_fam = df_cible_full[mask_fam].groupby("participant_id")[quest].mean()
        sujets_sans_fam = set(df_cible_full["participant_id"].unique()) - set(moyennes_fam.dropna().index)
        if sujets_sans_fam:
            print(f"    ⚠️ [Variation - {quest}] {len(sujets_sans_fam)} sujet(s) exclus (sans Bloc 0).")
        y_cible_full = df_cible_full[quest] - df_cible_full["participant_id"].map(moyennes_fam)
        df_cible_full = df_cible_full[~mask_fam].copy()
        y_cible_full = y_cible_full[~mask_fam].copy()

    df_cible_full["TARGET_TMP"] = y_cible_full
    df_cible_full = df_cible_full.dropna(subset=["TARGET_TMP"]).copy()
    if df_cible_full.empty:
        return None

    if val_groupe is not None:
        if "condition_groupe" not in df_cible_full.columns:
            return None
        df_cible = df_cible_full[df_cible_full["condition_groupe"] == val_groupe].copy()
    else:
        df_cible = df_cible_full.copy()

    if df_cible.empty:
        return None

    y_cible = df_cible["TARGET_TMP"]
    X_brut_cible = X_brut_total[df_cible["index_brut"].values]
    cols_a_ignorer = COLS_A_EXCLURE + [c for c in df_cible.columns if c.startswith("Score_")] + ["TARGET_TMP"]
    X_tab_cible = (
        df_cible.drop(columns=[c for c in cols_a_ignorer if c in df_cible.columns], errors="ignore")
        .select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
    )
    X_tab_cible = imputer_avec_indicateurs_manquants(X_tab_cible)
    groupes, blocs = df_cible["participant_id"], df_cible["occurrence_bloc"]
    return X_brut_cible, X_tab_cible, y_cible, groupes, blocs


def preparer_cible_multitask(df_master_lagged, X_brut_total, cibles_noms, type_pred, val_groupe):
    """
    Prépare les matrices d'entrée et le DataFrame multi-cibles pour l'entraînement Multi-Task (MTL).

    Applique le même filtrage, calcul de variation par rapport au Bloc 0, imputation tabulaire
    et alignement 3D que `preparer_cible_monotache`, mais pour l'ensemble de `cibles_noms`.

    Args:
        df_master_lagged (pd.DataFrame): DataFrame maître enrichi temporellement.
        X_brut_total (np.ndarray): Tenseur 3D des signaux bruts.
        cibles_noms (list[str]): Noms des colonnes cibles à prédire conjointement.
        type_pred (str): `"Absolu"` ou `"Variation"`.
        val_groupe (int | None): Identifiant de `condition_groupe` à conserver, ou `None` pour tous.

    Returns:
        tuple | None: `(X_brut_mtl, X_tab_mtl, y_df_mtl, groupes_mtl, blocs_mtl)` ou `None` si vide.
    """
    df_cible_full = df_master_lagged.dropna(subset=cibles_noms).copy()
    if df_cible_full.empty:
        return None
    df_cible_full = df_cible_full.sort_values(by=["participant_id", "occurrence_bloc", "window_id"])

    y_df_tmp = pd.DataFrame(index=df_cible_full.index)
    for q in cibles_noms:
        if type_pred == "Absolu":
            y_df_tmp[q] = df_cible_full[q]
        else:
            mask_fam = df_cible_full["occurrence_bloc"] == 0
            moyennes_fam = df_cible_full[mask_fam].groupby("participant_id")[q].mean()
            y_df_tmp[q] = df_cible_full[q] - df_cible_full["participant_id"].map(moyennes_fam)

    if type_pred == "Variation":
        mask_fam = df_cible_full["occurrence_bloc"] == 0
        df_cible_full = df_cible_full[~mask_fam].copy()
        y_df_tmp = y_df_tmp[~mask_fam].copy()

    df_cible_full = pd.concat([df_cible_full, y_df_tmp.add_suffix("_TARGET")], axis=1)
    colonnes_cibles = [f"{q}_TARGET" for q in cibles_noms]
    df_cible_full = df_cible_full.dropna(subset=colonnes_cibles).copy()
    if df_cible_full.empty:
        return None

    if val_groupe is not None:
        if "condition_groupe" not in df_cible_full.columns:
            return None
        df_cible = df_cible_full[df_cible_full["condition_groupe"] == val_groupe].copy()
    else:
        df_cible = df_cible_full.copy()

    if df_cible.empty:
        return None

    y_df_mtl = df_cible[colonnes_cibles].rename(columns=lambda x: x.replace("_TARGET", ""))
    X_brut_mtl = X_brut_total[df_cible["index_brut"].values]
    cols_a_ignorer = COLS_A_EXCLURE + [
        c for c in df_cible.columns if c.startswith("Score_") or c.endswith("_TARGET")
    ]
    X_tab_mtl = (
        df_cible.drop(columns=[c for c in cols_a_ignorer if c in df_cible.columns], errors="ignore")
        .select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
    )
    X_tab_mtl = imputer_avec_indicateurs_manquants(X_tab_mtl)
    groupes_mtl, blocs_mtl = df_cible["participant_id"], df_cible["occurrence_bloc"]
    return X_brut_mtl, X_tab_mtl, y_df_mtl, groupes_mtl, blocs_mtl