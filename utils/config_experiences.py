"""
Gestion des catalogues, du filtrage des datasets et de la planification des expériences IA.
Supporte deux modes :
- Plan précis depuis un fichier Excel (construire_plan_excel)
- Plan général depuis les paramètres du script (construire_plan_script)
"""

import os
import re
import math
import json
import hashlib
import itertools
from pathlib import Path
import numpy as np
import pandas as pd


# =============================================================================
# CATALOGUES DE RÉFÉRENCE & MAPPING DES NOMS DE DATASETS
# =============================================================================
CATALOGUE_MODELES_ML = ["XGBoost", "Random Forest", "SVM"]
CATALOGUE_MODELES_DL = ["DL CNN-LSTM", "DL CNN 1D", "DL NARX"]
CATALOGUE_MODELES_TOUS = (
    CATALOGUE_MODELES_ML
    + ["DL Hybride"]
    + CATALOGUE_MODELES_DL
    + ["Hybride Multi-Task"]
)

CATALOGUE_CONFIGS_FEATURES = {
    "Toutes": {"Physio": None, "fNIRS": None},
    "Toutes Physio + 100 fNIRS": {"Physio": None, "fNIRS": 100},
    "Toutes Physio + 50 fNIRS": {"Physio": None, "fNIRS": 50},
    "Toutes Physio + 30 fNIRS": {"Physio": None, "fNIRS": 30},
    "20 Physio + 20 fNIRS": {"Physio": 20, "fNIRS": 20},
    "10 Physio + 15 fNIRS": {"Physio": 10, "fNIRS": 15},
}

CATALOGUE_COHORTES = {
    "Tous": None,
    "Groupe_1 (Stress)": 1,
    "Groupe_2 (Control)": 2,
}

# Mapping entre les valeurs de grille_configurations.xlsx et les abréviations dans les noms du ZIP
ALIAS_FILTRES_FNIRS = {
    "passe_bande": ["pband", "passe_bande"],
    "passe_bas": ["pbas", "passe_bas"],
    "wavelet": ["wav", "wavelet"],
    "aucun": ["aucun", "nofilt", "raw"],
}

COLONNES_FILTRE_DATASET = [
    "dataset",
    "participants_partiels",
    "duree_fenetre_sec",
    "chevauchement_step_s",
    "fnirs_shift_sec",
    "fnirs_filtre",
    "fnirs_artefact_std",
    "ecg_ondelette",
    "ecg_highcut_hz",
    "baseline_mode",
]


# =============================================================================
# OUTILS DE PARSING & NORMALISATION
# =============================================================================
def safe_bool(val, default=False):
    """
    Convertit une valeur hétérogène (booléen, numérique, chaîne Excel ou `NaN`) en `bool` de façon sûre.

    Args:
        val: Valeur brute à convertir.
        default (bool): Valeur retournée si `val` est indéterminée ou non reconnue.

    Returns:
        bool: Booléen résultant.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "1.0", "oui", "yes", "vrai", "o", "y"):
        return True
    if s in ("false", "0", "0.0", "non", "no", "faux", "n", "", "nan", "none"):
        return False
    return default


def _est_vide_ou_wildcard(val):
    """Indique si une cellule est vide, `NaN` ou vaut un joker (`*`, `ALL`), sans masquer `'Tous'`/`'Toutes'`."""
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    s = str(val).strip()
    return s == "" or s.upper() in ("*", "ALL")


def _split_multi(val):
    """Découpe une valeur texte multi-éléments séparée par `;` ou `,` en liste de chaînes nettoyées."""
    if _est_vide_ou_wildcard(val):
        return []
    return [p.strip() for p in re.split(r"[;,]", str(val)) if p.strip()]


def _normaliser_mode(val):
    """Normalise un libellé de mode d'analyse vers `'lineaire'`, `'binaire'`, `'multiclasse'` ou `None`."""
    s = str(val).strip().lower().replace("é", "e").replace("-", "").replace(" ", "")
    return {
        "lineaire": "lineaire",
        "regression": "lineaire",
        "binaire": "binaire",
        "multiclasse": "multiclasse",
        "multiclasses": "multiclasse",
    }.get(s)


def _normaliser_questionnaire(val):
    """Normalise un nom de questionnaire (ou `'MULTITASK'`) vers son identifiant canonique."""
    s = str(val).strip().lower()
    return {
        "score_confiance": "Score_Confiance",
        "confiance": "Score_Confiance",
        "score_soa": "Score_SoA",
        "soa": "Score_SoA",
        "score_tia": "Score_TiA",
        "tia": "Score_TiA",
        "multitask": "MULTITASK",
        "mtl": "MULTITASK",
    }.get(s)


def _normaliser_type_pred(val):
    """Normalise un type de prédiction vers `'Absolu'`, `'Variation'` ou `None`."""
    return {"absolu": "Absolu", "variation": "Variation"}.get(str(val).strip().lower())


def _normaliser_seuil(val):
    """Normalise une méthode de seuillage vers `'Equitable'`, `'Fixe'`, `'Hybride'` ou `None`."""
    s = str(val).strip().lower().replace("é", "e")
    return {"equitable": "Equitable", "fixe": "Fixe", "hybride": "Hybride"}.get(s)


def _normaliser_cohorte(val):
    """Normalise un libellé de cohorte vers une clé de `CATALOGUE_COHORTES` ou `None`."""
    s = str(val).strip().lower().replace("ô", "o")
    return {
        "tous": "Tous",
        "groupe_1 (stress)": "Groupe_1 (Stress)",
        "groupe_1": "Groupe_1 (Stress)",
        "stress": "Groupe_1 (Stress)",
        "1": "Groupe_1 (Stress)",
        "groupe_2 (control)": "Groupe_2 (Control)",
        "groupe_2": "Groupe_2 (Control)",
        "control": "Groupe_2 (Control)",
        "controle": "Groupe_2 (Control)",
        "2": "Groupe_2 (Control)",
    }.get(s)


def _normaliser_modele(val):
    """Normalise un nom de modèle ML, DL ou hybride vers son identifiant canonique."""
    s = str(val).strip().lower()
    return {
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
        "random forest": "Random Forest",
        "rf": "Random Forest",
        "svm": "SVM",
        "dl hybride": "DL Hybride",
        "hybride": "DL Hybride",
        "dl cnn-lstm": "DL CNN-LSTM",
        "cnn-lstm": "DL CNN-LSTM",
        "dl cnn 1d": "DL CNN 1D",
        "cnn 1d": "DL CNN 1D",
        "cnn1d": "DL CNN 1D",
        "dl narx": "DL NARX",
        "narx": "DL NARX",
        "hybride multi-task": "Hybride Multi-Task",
        "hybride multitask": "Hybride Multi-Task",
        "multitask": "Hybride Multi-Task",
        "mtl": "Hybride Multi-Task",
    }.get(s)


def _normaliser_apprentissage(val):
    """Normalise un régime d'apprentissage vers `'Zero-Shot'`, `'Calibration'`, `'Intra-Sujet'` ou `None`."""
    s = str(val).strip().lower().replace("é", "e")
    return {
        "zero-shot": "Zero-Shot",
        "zeroshot": "Zero-Shot",
        "zero shot": "Zero-Shot",
        "sans calibration": "Zero-Shot",
        "calibration": "Calibration",
        "few-shot": "Calibration",
        "fewshot": "Calibration",
        "intra-sujet": "Intra-Sujet",
        "intrasujet": "Intra-Sujet",
        "intra": "Intra-Sujet",
    }.get(s)


def resoudre_config_features(nom_cf):
    """
    Résout une configuration de sélection de features (catalogue ou motif `<n|Toutes> physio + <n|Toutes> fnirs`).

    Args:
        nom_cf (str): Nom de configuration à interpréter.

    Returns:
        tuple[str | None, dict | None]: `(nom_normalise, {"Physio": ..., "fNIRS": ...})` ou `(None, None)`.
    """
    if _est_vide_ou_wildcard(nom_cf):
        return None, None
    s = str(nom_cf).strip()
    for k, v in CATALOGUE_CONFIGS_FEATURES.items():
        if k.lower() == s.lower():
            return k, v
    m = re.match(r"^(toutes|\d+)\s*physio\s*\+\s*(toutes|\d+)\s*fnirs$", s, flags=re.IGNORECASE)
    if m:
        p = None if m.group(1).lower() == "toutes" else int(m.group(1))
        f = None if m.group(2).lower() == "toutes" else int(m.group(2))
        return s, {"Physio": p, "fNIRS": f}
    return None, None


# =============================================================================
# FILTRAGE DES DATASETS DEPUIS LEUR NOM FORMATÉ
# =============================================================================
def dataset_correspond_filtres(nom_base, filtres_row):
    """
    Vérifie si le nom formaté d'un dataset satisfait tous les critères de filtrage d'une ligne Excel.

    Args:
        nom_base (str): Identifiant du dataset (ex. `60s_partiel_shift0.0s_...`).
        filtres_row (dict): Dictionnaire des colonnes de filtrage issues de la configuration.

    Returns:
        bool: `True` si le dataset correspond à tous les filtres non vides, `False` sinon.
    """
    nom_enc = f"_{nom_base}_"
    nom_low = nom_enc.lower()

    val_ds = filtres_row.get("dataset")
    if not _est_vide_ou_wildcard(val_ds):
        cibles_ds = _split_multi(val_ds)
        if not any(c.lower() in nom_base.lower() for c in cibles_ds):
            return False

    val_part = filtres_row.get("participants_partiels")
    if not _est_vide_ou_wildcard(val_part):
        attendus = {safe_bool(v) for v in _split_multi(val_part)}
        if ("_partiel_" in nom_low) not in attendus:
            return False

    val_dur = filtres_row.get("duree_fenetre_sec")
    if not _est_vide_ou_wildcard(val_dur):
        m = re.search(r"^(\d+(?:\.\d+)?)s_", nom_base)
        if not m:
            return False
        dur_ds = float(m.group(1))
        if not any(math.isclose(dur_ds, float(v), abs_tol=1e-6) for v in _split_multi(val_dur)):
            return False

    val_step = filtres_row.get("chevauchement_step_s")
    if not _est_vide_ou_wildcard(val_step):
        m = re.search(r"_step(\d+(?:\.\d+)?)s_", nom_low)
        if not m:
            return False
        step_ds = float(m.group(1))
        if not any(math.isclose(step_ds, float(v), abs_tol=1e-6) for v in _split_multi(val_step)):
            return False

    val_shift = filtres_row.get("fnirs_shift_sec")
    if not _est_vide_ou_wildcard(val_shift):
        m = re.search(r"_shift(-?\d+(?:\.\d+)?)s_", nom_low)
        if not m:
            return False
        shift_ds = float(m.group(1))
        if not any(math.isclose(shift_ds, float(v), abs_tol=1e-6) for v in _split_multi(val_shift)):
            return False

    val_art = filtres_row.get("fnirs_artefact_std")
    if not _est_vide_ou_wildcard(val_art):
        m = re.search(r"_art(\d+(?:\.\d+)?)_", nom_low)
        if not m:
            return False
        art_ds = float(m.group(1))
        if not any(math.isclose(art_ds, float(v), abs_tol=1e-6) for v in _split_multi(val_art)):
            return False

    val_filt = filtres_row.get("fnirs_filtre")
    if not _est_vide_ou_wildcard(val_filt):
        ok_filt = False
        for v in _split_multi(val_filt):
            v_low = v.lower()
            tokens = ALIAS_FILTRES_FNIRS.get(v_low, [v_low])
            if any(f"_{tok}_" in nom_low for tok in tokens):
                ok_filt = True
                break
        if not ok_filt:
            return False

    val_ecg = filtres_row.get("ecg_highcut_hz")
    if not _est_vide_ou_wildcard(val_ecg):
        m = re.search(r"_ecg(\d+(?:\.\d+)?)_", nom_low)
        if not m:
            return False
        ecg_ds = float(m.group(1))
        if not any(math.isclose(ecg_ds, float(v), abs_tol=1e-6) for v in _split_multi(val_ecg)):
            return False

    val_wav = filtres_row.get("ecg_ondelette")
    if not _est_vide_ou_wildcard(val_wav):
        if not any(f"_{v.lower()}_" in nom_low for v in _split_multi(val_wav)):
            return False

    val_base = filtres_row.get("baseline_mode")
    if not _est_vide_ou_wildcard(val_base):
        if not any(f"_base_{v.lower()}_" in nom_low for v in _split_multi(val_base)):
            return False

    return True


# =============================================================================
# VALIDATION & CONSTRUCTION DES PLANS D'EXÉCUTION
# =============================================================================
def _creer_tache_normalisee(
    nom_csv, mode, questionnaire, type_pred, methode_seuil,
    cohorte, modele, type_apprentissage, nb_calib,
    config_features, optimiser_ml, optimiser_dl
):
    """
    Valide et normalise une tâche d'expérience atomique, ou retourne `None` si la combinaison
    (modèle, cible, mode, apprentissage, blocs, features) est incompatible.
    """
    est_ml = modele in CATALOGUE_MODELES_ML
    est_dl_brut = modele in CATALOGUE_MODELES_DL
    est_hybride = (modele == "DL Hybride")
    est_mtl = (modele == "Hybride Multi-Task")

    if mode == "lineaire":
        methode_seuil = "Equitable"

    if est_mtl:
        questionnaire = "MULTITASK"
    elif questionnaire == "MULTITASK":
        return None

    if type_apprentissage == "Intra-Sujet" and not est_ml:
        return None

    if type_apprentissage == "Zero-Shot":
        nb_calib = 0
    elif nb_calib <= 0:
        return None

    if est_dl_brut:
        config_features = "Aucune (Brut)"
    elif config_features not in CATALOGUE_CONFIGS_FEATURES:
        nom_cf, _ = resoudre_config_features(config_features)
        if nom_cf is None:
            return None
        config_features = nom_cf

    opt_ml = bool(optimiser_ml) if (est_ml or est_hybride or est_mtl) else False
    opt_dl = bool(optimiser_dl) if (est_dl_brut or est_hybride or est_mtl) else False

    return {
        "nom_csv": nom_csv,
        "mode": mode,
        "questionnaire": questionnaire,
        "type_pred": type_pred,
        "methode_seuil": methode_seuil,
        "cohorte": cohorte,
        "modele": modele,
        "type_apprentissage": type_apprentissage,
        "nb_calib": int(nb_calib),
        "config_features": config_features,
        "optimiser_ml": opt_ml,
        "optimiser_dl": opt_dl,
    }


def _dedoublonner_taches(taches):
    """Supprime les tâches en double tout en conservant l'ordre de première apparition."""
    vues = set()
    uniques = []
    for t in taches:
        cle = (
            t["nom_csv"], t["mode"], t["questionnaire"], t["type_pred"],
            t["methode_seuil"], t["cohorte"], t["modele"],
            t["type_apprentissage"], t["nb_calib"], t["config_features"],
            t["optimiser_ml"], t["optimiser_dl"],
        )
        if cle not in vues:
            vues.add(cle)
            uniques.append(t)
    return uniques


def construire_plan_script(fichiers_csv_internes, params):
    """
    Génère la liste dédoublonnée des tâches d'expériences à partir du dictionnaire `PARAMS_SCRIPT`.

    Args:
        fichiers_csv_internes (list[str]): Datasets disponibles dans l'archive ZIP.
        params (dict): Paramètres généraux (modes, modèles, cohortes, blocs, features, options).

    Returns:
        list[dict]: Plan de tâches normalisées.
    """
    taches = []
    modeles_mono = list(params["modeles_ml"])
    if params.get("activer_dl_hybride", True):
        modeles_mono.append("DL Hybride")
    modeles_mono.extend(params["modeles_dl"])

    opt_ml = params.get("optimiser_ml", False)
    opt_dl = params.get("optimiser_dl", False)

    for nom_csv in fichiers_csv_internes:
        for mode in params["modes"]:
            seuils = ["Equitable"] if mode == "lineaire" else params["methodes_seuil"]
            for type_pred in params["types_prediction"]:
                for methode_seuil in seuils:
                    for cohorte in params["cohortes"]:
                        # 1. Modèles mono-tâche
                        for quest in params["questionnaires"]:
                            for modele in modeles_mono:
                                cf_list = ["Aucune (Brut)"] if modele in CATALOGUE_MODELES_DL else params["configs_features"]
                                for type_app in params["types_apprentissage"]:
                                    if type_app == "Zero-Shot":
                                        blocs_list = [0]
                                    elif type_app == "Calibration":
                                        blocs_list = params["blocs_calibration"]
                                    elif type_app == "Intra-Sujet":
                                        if modele not in CATALOGUE_MODELES_ML:
                                            continue
                                        blocs_list = params["blocs_intra"]
                                    else:
                                        continue

                                    for nb_calib in blocs_list:
                                        for nom_cf in cf_list:
                                            t = _creer_tache_normalisee(
                                                nom_csv, mode, quest, type_pred, methode_seuil,
                                                cohorte, modele, type_app, nb_calib,
                                                nom_cf, opt_ml, opt_dl
                                            )
                                            if t:
                                                taches.append(t)

                        # 2. Multi-Task Learning (MTL)
                        if params.get("activer_mtl", True):
                            for type_app in params["types_apprentissage"]:
                                if type_app == "Zero-Shot":
                                    blocs_list = [0]
                                elif type_app == "Calibration":
                                    blocs_list = params["blocs_calibration_mtl"]
                                else:
                                    continue

                                for nb_calib in blocs_list:
                                    for nom_cf in params["configs_features"]:
                                        t = _creer_tache_normalisee(
                                            nom_csv, mode, "MULTITASK", type_pred, methode_seuil,
                                            cohorte, "Hybride Multi-Task", type_app, nb_calib,
                                            nom_cf, opt_ml, opt_dl
                                        )
                                        if t:
                                            taches.append(t)

    return _dedoublonner_taches(taches)


def generer_excel_config_modele(chemin_excel):
    """
    Génère un fichier Excel modèle d'expériences pré-rempli avec des exemples (actifs et inactifs).

    Args:
        chemin_excel (str | Path): Chemin de sortie du fichier `.xlsx` à créer.
    """
    exemples = [
        {
            "actif": True,
            "dataset": "",
            "participants_partiels": True,
            "duree_fenetre_sec": 60,
            "chevauchement_step_s": 60,
            "fnirs_shift_sec": 0,
            "fnirs_filtre": "passe_bande",
            "fnirs_artefact_std": 5,
            "ecg_ondelette": "sym4",
            "ecg_highcut_hz": 40,
            "baseline_mode": "complete",
            "mode": "binaire",
            "questionnaire": "Score_Confiance",
            "type_prediction": "Absolu",
            "methode_seuil": "Equitable",
            "cohorte": "Tous",
            "modele": "XGBoost",
            "type_apprentissage": "Zero-Shot",
            "nb_blocs_calibration": 0,
            "config_features": "20 Physio + 20 fNIRS",
            "optimiser_hp": True,
        },
        {
            "actif": True,
            "dataset": "",
            "participants_partiels": False,
            "duree_fenetre_sec": 120,
            "chevauchement_step_s": 60,
            "fnirs_shift_sec": 0,
            "fnirs_filtre": "passe_bande",
            "fnirs_artefact_std": 5,
            "ecg_ondelette": "sym4",
            "ecg_highcut_hz": 40,
            "baseline_mode": "last_180s",
            "mode": "multiclasse",
            "questionnaire": "MULTITASK",
            "type_prediction": "Variation",
            "methode_seuil": "Hybride",
            "cohorte": "Groupe_1 (Stress)",
            "modele": "Hybride Multi-Task",
            "type_apprentissage": "Calibration",
            "nb_blocs_calibration": "2; 3",
            "config_features": "Toutes Physio + 50 fNIRS",
            "optimiser_hp": False,
        },
        {
            "actif": False,
            "dataset": "120s_partiel",
            "participants_partiels": "",
            "duree_fenetre_sec": "",
            "chevauchement_step_s": "",
            "fnirs_shift_sec": "",
            "fnirs_filtre": "",
            "fnirs_artefact_std": "",
            "ecg_ondelette": "",
            "ecg_highcut_hz": "",
            "baseline_mode": "",
            "mode": "binaire",
            "questionnaire": "*",
            "type_prediction": "Absolu",
            "methode_seuil": "Fixe",
            "cohorte": "Groupe_2 (Control)",
            "modele": "Random Forest; SVM",
            "type_apprentissage": "Intra-Sujet",
            "nb_blocs_calibration": "5; 6",
            "config_features": "10 Physio + 15 fNIRS",
            "optimiser_hp": True,
        },
    ]
    df_modele = pd.DataFrame(exemples)
    Path(chemin_excel).parent.mkdir(parents=True, exist_ok=True)
    df_modele.to_excel(chemin_excel, index=False)
    print(f"📄 Modèle Excel de configuration généré : '{chemin_excel}'")


def construire_plan_excel(
    chemin_excel,
    fichiers_csv_internes,
    blocs_defaut_calib=(2, 3),
    blocs_defaut_mtl=(1, 2, 3),
    blocs_defaut_intra=(4, 5, 6, 7),
):
    """
    Lit un fichier Excel de configuration d'expériences, filtre les datasets correspondants dans
    l'archive ZIP et retourne la liste dédoublonnée des tâches validées.

    Crée automatiquement un fichier modèle si `chemin_excel` n'existe pas encore.

    Args:
        chemin_excel (str | Path): Chemin vers le fichier Excel de planification.
        fichiers_csv_internes (list[str]): Datasets disponibles dans l'archive ZIP.
        blocs_defaut_calib (tuple[int, ...]): Blocs par défaut pour la calibration mono-tâche.
        blocs_defaut_mtl (tuple[int, ...]): Blocs par défaut pour la calibration Multi-Task.
        blocs_defaut_intra (tuple[int, ...]): Blocs par défaut pour l'évaluation intra-sujet.

    Returns:
        list[dict]: Tâches normalisées prêtes à être exécutées.
    """
    if not os.path.exists(chemin_excel):
        print(f"⚠️ Le fichier '{chemin_excel}' n'existe pas encore. Création d'un fichier modèle...")
        generer_excel_config_modele(chemin_excel)
        print("👉 Remplissez ce fichier Excel puis relancez le script.")
        return []

    df_cfg = pd.read_excel(chemin_excel)
    df_cfg.columns = [str(c).strip().lower() for c in df_cfg.columns]

    datasets_disponibles = [
        (f, f.replace("features_cohorte_", "").replace(".csv", ""))
        for f in fichiers_csv_internes
    ]

    taches = []
    for idx, row in df_cfg.iterrows():
        ligne_num = idx + 2
        row_dict = row.to_dict()

        if "actif" in row_dict and not _est_vide_ou_wildcard(row_dict["actif"]):
            if not safe_bool(row_dict["actif"], default=True):
                continue

        # 1. Filtrage des datasets correspondant à la ligne
        filtres_ds = {k: row_dict.get(k) for k in COLONNES_FILTRE_DATASET}
        ds_match = [
            nom_csv for nom_csv, nom_base in datasets_disponibles
            if dataset_correspond_filtres(nom_base, filtres_ds)
        ]
        if not ds_match:
            filtres_actifs = {k: v for k, v in filtres_ds.items() if not _est_vide_ou_wildcard(v)}
            print(f"    ⚠️ [Excel ligne {ligne_num}] Aucun dataset du ZIP ne correspond aux filtres : {filtres_actifs}")
            continue

        # 2. Parsing des paramètres IA
        raw_modes = _split_multi(row_dict.get("mode"))
        modes = [m for m in (_normaliser_mode(x) for x in raw_modes) if m] if raw_modes else ["binaire", "multiclasse"]
        if not modes:
            print(f"    ⚠️ [Excel ligne {ligne_num}] Mode invalide : {row_dict.get('mode')}")
            continue

        raw_modeles = _split_multi(row_dict.get("modele"))
        modeles = [m for m in (_normaliser_modele(x) for x in raw_modeles) if m] if raw_modeles else list(CATALOGUE_MODELES_TOUS)
        if not modeles:
            print(f"    ⚠️ [Excel ligne {ligne_num}] Modèle invalide : {row_dict.get('modele')}")
            continue

        raw_quests = _split_multi(row_dict.get("questionnaire"))
        quests_base = [q for q in (_normaliser_questionnaire(x) for x in raw_quests) if q] if raw_quests else ["Score_Confiance", "Score_SoA", "Score_TiA"]

        raw_tpreds = _split_multi(row_dict.get("type_prediction"))
        tpreds = [t for t in (_normaliser_type_pred(x) for x in raw_tpreds) if t] if raw_tpreds else ["Absolu", "Variation"]

        raw_seuils = _split_multi(row_dict.get("methode_seuil"))
        seuils_base = [s for s in (_normaliser_seuil(x) for x in raw_seuils) if s] if raw_seuils else ["Equitable", "Fixe", "Hybride"]

        raw_cohortes = _split_multi(row_dict.get("cohorte"))
        cohortes = [c for c in (_normaliser_cohorte(x) for x in raw_cohortes) if c] if raw_cohortes else list(CATALOGUE_COHORTES.keys())

        raw_apps = _split_multi(row_dict.get("type_apprentissage"))
        apps = [a for a in (_normaliser_apprentissage(x) for x in raw_apps) if a] if raw_apps else ["Zero-Shot", "Calibration", "Intra-Sujet"]

        raw_blocs = _split_multi(row_dict.get("nb_blocs_calibration"))
        blocs_explicites = []
        for b in raw_blocs:
            try:
                blocs_explicites.append(int(float(b)))
            except ValueError:
                print(f"    ⚠️ [Excel ligne {ligne_num}] nb_blocs_calibration invalide ignoré : '{b}'")

        raw_cfs = _split_multi(row_dict.get("config_features"))
        if raw_cfs:
            cfs_base = []
            for c in raw_cfs:
                nom_cf, _ = resoudre_config_features(c)
                if nom_cf:
                    cfs_base.append(nom_cf)
                else:
                    print(f"    ⚠️ [Excel ligne {ligne_num}] config_features inconnue ignorée : '{c}'")
        else:
            cfs_base = list(CATALOGUE_CONFIGS_FEATURES.keys())

        if "optimiser_ml" in row_dict or "optimiser_dl" in row_dict:
            opt_ml = safe_bool(row_dict.get("optimiser_ml"), default=safe_bool(row_dict.get("optimiser_hp"), default=False))
            opt_dl = safe_bool(row_dict.get("optimiser_dl"), default=safe_bool(row_dict.get("optimiser_hp"), default=False))
        else:
            opt_global = safe_bool(row_dict.get("optimiser_hp"), default=False)
            opt_ml, opt_dl = opt_global, opt_global

        # 3. Combinaisons de la ligne
        nb_taches_ligne = 0
        for nom_csv, mode, modele, type_pred, cohorte, type_app in itertools.product(
            ds_match, modes, modeles, tpreds, cohortes, apps
        ):
            seuils_eff = ["Equitable"] if mode == "lineaire" else seuils_base
            quests_eff = ["MULTITASK"] if modele == "Hybride Multi-Task" else [q for q in quests_base if q != "MULTITASK"]
            cfs_eff = ["Aucune (Brut)"] if modele in CATALOGUE_MODELES_DL else cfs_base

            if type_app == "Zero-Shot":
                blocs_eff = [0]
            elif blocs_explicites:
                blocs_eff = [b for b in blocs_explicites if b > 0]
            elif type_app == "Calibration":
                blocs_eff = list(blocs_defaut_mtl if modele == "Hybride Multi-Task" else blocs_defaut_calib)
            elif type_app == "Intra-Sujet":
                blocs_eff = list(blocs_defaut_intra)
            else:
                blocs_eff = []

            for quest, methode_seuil, nb_calib, nom_cf in itertools.product(
                quests_eff, seuils_eff, blocs_eff, cfs_eff
            ):
                t = _creer_tache_normalisee(
                    nom_csv, mode, quest, type_pred, methode_seuil,
                    cohorte, modele, type_app, nb_calib,
                    nom_cf, opt_ml, opt_dl
                )
                if t:
                    taches.append(t)
                    nb_taches_ligne += 1

        if nb_taches_ligne == 0:
            print(f"    ⚠️ [Excel ligne {ligne_num}] Aucune combinaison valide générée (vérifiez compatibilité modèle / apprentissage / blocs).")

    return _dedoublonner_taches(taches)


def calculer_hash_plan_dataset(taches_ds):
    """
    Calcule un hash MD5 tronqué (10 caractères) représentant l'ensemble des tâches prévues pour
    un dataset, afin d'invalider les marqueurs `.done` lors d'un changement de plan.

    Args:
        taches_ds (list[dict]): Tâches planifiées pour un même dataset.

    Returns:
        str: Empreinte hexadécimale courte.
    """
    payload = json.dumps(
        sorted(
            (
                t["mode"], t["questionnaire"], t["type_pred"], t["methode_seuil"],
                t["cohorte"], t["modele"], t["type_apprentissage"], t["nb_calib"],
                t["config_features"], t["optimiser_ml"], t["optimiser_dl"]
            )
            for t in taches_ds
        ),
        ensure_ascii=False,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]