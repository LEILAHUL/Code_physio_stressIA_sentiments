"""
MOTEUR D'ANALYSE MAÎTRE (MOTHER SCRIPT) - V11 (Architecture Modulaire)
Point d'entrée léger qui délègue :
- La planification et le parsing Excel/Script à utils/config_experiences.py
- La gestion RAM et l'historique de reprise à utils/gestion_execution.py
- Le chargement ZIP et le découpage des cibles à utils/chargement_batch.py
"""

import sys
import gc
import time
import shutil
from pathlib import Path
from collections import defaultdict

# --- Configuration de l'environnement AVANT tout import TensorFlow ---
from config_env import configurer_environnement

configurer_environnement()  # À conserver ici absolument

from utils.data_utils import purger_cache_global, CACHE_MODELES_DIR
from utils.metrics_et_stats import sauvegarder_resultats_excel
from utils.config_experiences import (
    CATALOGUE_MODELES_ML,
    CATALOGUE_MODELES_DL,
    CATALOGUE_COHORTES,
    resoudre_config_features,
    construire_plan_script,
    construire_plan_excel,
    calculer_hash_plan_dataset,
)
from utils.gestion_execution import (
    ram_trop_haute,
    redemarrer_processus,
    creer_signature,
    charger_historique,
    est_deja_calcule,
)
from utils.chargement_batch import (
    lister_datasets_zip,
    charger_dataset_depuis_zip,
    preparer_cible_monotache,
    preparer_cible_multitask,
)
from preparation.feature_engineering import appliquer_ingenierie_temporelle
from ia_moteurs.moteur_ml import executer_tabulaire
from ia_moteurs.moteur_dl import executer_brut
from ia_moteurs.moteur_hybride import executer_hybride, executer_hybride_multitask


# =============================================================================
# 🟢 1. INTERRUPTEUR PRINCIPAL & CHEMINS
# =============================================================================
UTILISER_CONFIG_EXCEL = True  # True = lance l'Excel précis | False = lance les paramètres généraux ci-dessous
FICHIER_CONFIG_EXCEL = "config_experiences_ia.xlsx"

FICHIER_EXCEL_RESULTATS = "resultat IA/comparaison model opti v2 config precise.xlsx"
CHEMIN_ZIP_GLOBAL = Path("data_set/new_feat_litterature_et_architecture.zip")
ECRASER_DONNEES = False  # True pour purger tout l'historique et recommencer à zéro


# =============================================================================
# 🟢 2. PARAMÈTRES GÉNÉRAUX (utilisés uniquement si UTILISER_CONFIG_EXCEL = False)
# =============================================================================
PARAMS_SCRIPT = {
    "optimiser_ml": False,
    "optimiser_dl": False,
    "modes": ["multiclasse", "binaire"],                           # "lineaire", "binaire", "multiclasse"
    "questionnaires": ["Score_Confiance", "Score_SoA", "Score_TiA"],
    "types_prediction": ["Absolu", "Variation"],                   # "Absolu", "Variation"
    "methodes_seuil": ["Equitable", "Fixe", "Hybride"],            # En linéaire -> seul "Equitable" est utilisé
    "cohortes": ["Tous", "Groupe_1 (Stress)", "Groupe_2 (Control)"],
    "types_apprentissage": ["Zero-Shot", "Calibration", "Intra-Sujet"],
    "blocs_calibration": [2, 3],
    "blocs_calibration_mtl": [1, 2, 3],
    "blocs_intra": [4, 5, 6, 7],
    "modeles_ml": ["XGBoost", "Random Forest", "SVM"],
    "modeles_dl": ["DL CNN-LSTM", "DL CNN 1D", "DL NARX"],
    "activer_dl_hybride": True,
    "activer_mtl": True,
    "configs_features": [
        "Toutes",
        "Toutes Physio + 100 fNIRS",
        "Toutes Physio + 50 fNIRS",
        "Toutes Physio + 30 fNIRS",
        "20 Physio + 20 fNIRS",
        "10 Physio + 15 fNIRS",
    ],
}

ORDRE_PHASE = {"Zero-Shot": 0, "Calibration": 1, "Intra-Sujet": 2}
ORDRE_MODE = {"lineaire": 0, "binaire": 1, "multiclasse": 2}
CIBLES_MTL_NOMS = ["Score_Confiance", "Score_SoA", "Score_TiA"]


# =============================================================================
# FONCTIONS D'ORCHESTRATION (MONO-TÂCHE & MULTI-TASK)
# =============================================================================
def _preparer_appel_monotache(mdl, type_app, nom_cf, X_brut, X_tab, y, groupes, blocs, mode):
    """
    Associe une tâche mono-tâche à son libellé de modèle, son type de données, sa fonction moteur,
    ses arguments positionnels et ses options nommées.

    Args:
        mdl (str): Nom du modèle ML, DL ou hybride demandé.
        type_app (str): Type d'apprentissage (`"Zero-Shot"`, `"Calibration"` ou `"Intra-Sujet"`).
        nom_cf (str): Nom de la configuration de features.
        X_brut: Tenseur des signaux bruts/ondes.
        X_tab: Matrice des features tabulaires.
        y: Vecteur cible.
        groupes: Identifiants de groupe (sujets) pour la validation/découpage.
        blocs: Informations de blocs temporels.
        mode (str): Mode de prédiction (`"lineaire"`, `"binaire"`, `"multiclasse"`).

    Returns:
        tuple: `(nom_modele, type_donnees, fn_exec, fn_args, fn_kwargs)`.
    """
    if mdl in CATALOGUE_MODELES_ML:
        if type_app == "Zero-Shot":
            return f"{mdl} [{nom_cf}]", "Features (ML)", executer_tabulaire, (X_tab, y, groupes, blocs, mode), {"is_dl": False}
        if type_app == "Calibration":
            return f"Calibration {mdl} [{nom_cf}]", "Features (ML Chronologique)", executer_tabulaire, (X_tab, y, groupes, blocs, mode), {"is_dl": False}
        return f"Intra-Sujet {mdl} [{nom_cf}]", "Features (ML Intra)", executer_tabulaire, (X_tab, y, groupes, blocs, mode), {"is_dl": False, "is_intra": True}

    if mdl == "DL Hybride":
        nom = f"DL Hybride [{nom_cf}]" if type_app == "Zero-Shot" else f"Calibration Hybride [{nom_cf}]"
        td = "Hybride (Ondes + Features)" if type_app == "Zero-Shot" else "Hybride (Fine-Tuning)"
        return nom, td, executer_hybride, (X_brut, X_tab, y, groupes, blocs, mode), {}

    nom = mdl if type_app == "Zero-Shot" else f"Calibration {mdl}"
    td = "Brut (Ondes)" if type_app == "Zero-Shot" else "Brut (Ondes Fine-Tuning)"
    return nom, td, executer_brut, (X_brut, y, groupes, blocs, mode), {}


def executer_lot_monotache(
    taches_mono, mode, df_master_lagged, X_brut_total,
    info_dataset_texte, duree_fenetre, n_sous_fenetres_global,
    resultats, completed_tasks, nb_resultats_avant
):
    """
    Exécute l'ensemble des tâches mono-tâche d'un mode donné pour un dataset, regroupées par
    cible (questionnaire, type de prédiction, méthode de seuil) et cohorte.

    Gère l'historique de reprise, la sauvegarde incrémentale Excel, la purge RAM/VRAM avec
    redémarrage si nécessaire, ainsi que la purge du cache après calibration.

    Args:
        taches_mono (list[dict]): Tâches mono-tâche planifiées pour le mode courant.
        mode (str): Mode de prédiction (`"lineaire"`, `"binaire"`, `"multiclasse"`).
        df_master_lagged (pd.DataFrame): DataFrame enrichi par ingénierie temporelle.
        X_brut_total: Tenseur global des signaux bruts.
        info_dataset_texte (str): Libellé descriptif du dataset pour les métadonnées.
        duree_fenetre: Durée de fenêtre issue du chargement ZIP.
        n_sous_fenetres_global: Nombre de sous-fenêtres par bloc.
        resultats (dict[str, list]): Accumulateur des résultats par mode, muté en place.
        completed_tasks (set): Signatures des tâches déjà exécutées, mutée en place.
        nb_resultats_avant (int): Nombre de résultats déjà présents dans `resultats[mode]` avant le lot.
    """
    groupes_mono = defaultdict(list)
    for t in taches_mono:
        groupes_mono[(t["questionnaire"], t["type_pred"], t["methode_seuil"], t["cohorte"])].append(t)

    for (quest, type_pred, methode_seuil, nom_cohorte), liste_taches in groupes_mono.items():
        nom_cible_excel = f"{quest}_{type_pred}_{methode_seuil}"
        print(f"\n  ➤ Cible : [{nom_cible_excel}] | Cohorte : [{nom_cohorte}] ({len(liste_taches)} tâche(s))")

        prep = preparer_cible_monotache(df_master_lagged, X_brut_total, quest, type_pred, CATALOGUE_COHORTES[nom_cohorte])
        if prep is None:
            continue
        X_brut_cible, X_tab_cible, y_cible, groupes, blocs = prep

        meta_base = {
            "Information_DataSet": f"{info_dataset_texte} | {nom_cohorte}",
            "Duree_Fenetre_sec": duree_fenetre,
            "Nb_Fenetres_par_Bloc": n_sous_fenetres_global,
            "Questionnaire": nom_cible_excel,
            "Methode_Seuil": methode_seuil,
            "Nom_Questionnaire_Brut": quest,
            "Type_Prediction": type_pred,
            "Nb_Blocs_Calibration": 0,
            "Optimiser_ML": False,
            "Optimiser_DL": False,
        }

        liste_taches.sort(key=lambda x: (ORDRE_PHASE[x["type_apprentissage"]], x["nb_calib"], x["config_features"], x["modele"]))
        a_eu_calib = any(t["type_apprentissage"] == "Calibration" for t in liste_taches)
        phase_prec, calib_prec = None, None

        for tache in liste_taches:
            mdl, type_app, nb_calib, nom_cf = tache["modele"], tache["type_apprentissage"], tache["nb_calib"], tache["config_features"]
            _, lim_cf = resoudre_config_features(nom_cf)

            if phase_prec is not None and (type_app != phase_prec or nb_calib != calib_prec):
                if len(resultats[mode]) > nb_resultats_avant and ram_trop_haute(f"après {phase_prec} ({calib_prec} blocs)"):
                    redemarrer_processus(resultats, f"Purge après {phase_prec} ({calib_prec} blocs)", FICHIER_EXCEL_RESULTATS)

            nom_modele, type_donnees, fn_exec, fn_args, fn_kwargs = _preparer_appel_monotache(
                mdl, type_app, nom_cf, X_brut_cible, X_tab_cible, y_cible, groupes, blocs, mode
            )

            meta = meta_base.copy()
            meta.update({
                "Modèle": nom_modele,
                "Type_Données": type_donnees,
                "Nb_Blocs_Calibration": nb_calib,
                "Optimiser_ML": tache["optimiser_ml"],
                "Optimiser_DL": tache["optimiser_dl"],
                "Config_Features": "Aucune (Brut)" if mdl in CATALOGUE_MODELES_DL else nom_cf,
                "Limites_Features": None if mdl in CATALOGUE_MODELES_DL else lim_cf,
            })

            print(f"    ➜ Traitement : {nom_modele} | {type_app} ({nb_calib} blocs) | Opti ML:{meta['Optimiser_ML']} DL:{meta['Optimiser_DL']}")
            if not est_deja_calcule(completed_tasks, meta, mode):
                t0 = time.perf_counter()
                res = fn_exec(*fn_args, meta_info=meta, **fn_kwargs)
                temps_exec = round(time.perf_counter() - t0, 1)
                print(f"      ⏱ {nom_modele} : {temps_exec}s")

                if res:
                    items = res if isinstance(res, list) else [res]
                    ajoute = False
                    for item in items:
                        if isinstance(item, dict) and item.get("Volume_Testé", 0) > 0:
                            item["Temps_Execution_sec"] = temps_exec
                            resultats[mode].append(item)
                            completed_tasks.add(creer_signature(meta, mode))
                            ajoute = True
                    if ajoute:
                        sauvegarder_resultats_excel(resultats, FICHIER_EXCEL_RESULTATS)
            else:
                print("      [Info] ⏩ Déjà calculé dans l'historique, ignoré.")

            phase_prec, calib_prec = type_app, nb_calib

        if a_eu_calib:
            purger_cache_global(meta_base, mode)

        del X_brut_cible, X_tab_cible, y_cible
        import tensorflow.keras.backend as K
        K.clear_session()
        gc.collect()


def executer_lot_multitask(
    taches_mtl, mode, df_master_lagged, X_brut_total,
    info_dataset_texte, duree_fenetre, n_sous_fenetres_global,
    resultats, completed_tasks, nb_resultats_avant
):
    """
    Exécute les tâches hybrides multi-tâche (prédiction simultanée de `CIBLES_MTL_NOMS`) pour un
    mode et un dataset donnés, regroupées par type de prédiction, méthode de seuil et cohorte.

    Vérifie la complétude des cibles dans l'historique, sauvegarde les résultats au fil de l'eau,
    gère la reprise sur alerte RAM et nettoie le cache/session Keras en fin de lot.

    Args:
        taches_mtl (list[dict]): Tâches multi-tâche planifiées pour le mode courant.
        mode (str): Mode de prédiction (`"lineaire"`, `"binaire"`, `"multiclasse"`).
        df_master_lagged (pd.DataFrame): DataFrame enrichi par ingénierie temporelle.
        X_brut_total: Tenseur global des signaux bruts.
        info_dataset_texte (str): Libellé descriptif du dataset pour les métadonnées.
        duree_fenetre: Durée de fenêtre issue du chargement ZIP.
        n_sous_fenetres_global: Nombre de sous-fenêtres par bloc.
        resultats (dict[str, list]): Accumulateur des résultats par mode, muté en place.
        completed_tasks (set): Signatures des tâches déjà exécutées, mutée en place.
        nb_resultats_avant (int): Nombre de résultats déjà présents dans `resultats[mode]` avant le lot.
    """
    groupes_mtl = defaultdict(list)
    for t in taches_mtl:
        groupes_mtl[(t["type_pred"], t["methode_seuil"], t["cohorte"])].append(t)

    for (type_pred, methode_seuil, nom_cohorte), liste_taches_mtl in groupes_mtl.items():
        print(f"\n  ➤ Multi-Task (3 cibles) : [{type_pred}_{methode_seuil}] | Cohorte : [{nom_cohorte}] ({len(liste_taches_mtl)} tâche(s))")

        prep = preparer_cible_multitask(df_master_lagged, X_brut_total, CIBLES_MTL_NOMS, type_pred, CATALOGUE_COHORTES[nom_cohorte])
        if prep is None:
            continue
        X_brut_mtl, X_tab_mtl, y_df_mtl, groupes_mtl_ids, blocs_mtl = prep

        meta_base_mtl = {
            "Information_DataSet": f"{info_dataset_texte} | {nom_cohorte}",
            "Duree_Fenetre_sec": duree_fenetre,
            "Nb_Fenetres_par_Bloc": n_sous_fenetres_global,
            "Questionnaire": f"MULTITASK_{type_pred}_{methode_seuil}",
            "Methode_Seuil": methode_seuil,
            "Type_Prediction": type_pred,
            "Nom_Questionnaire_Brut": "MULTITASK",
            "Nb_Blocs_Calibration": 0,
            "Modèle": "Hybride Multi-Task",
            "Type_Données": "Hybride (Ondes + Features)",
            "Optimiser_ML": False,
            "Optimiser_DL": False,
        }

        def _mtl_deja_complet(meta_ref):
            """Retourne True si toutes les cibles de `CIBLES_MTL_NOMS` sont déjà présentes dans l'historique."""
            for q_nom in CIBLES_MTL_NOMS:
                m_chk = meta_ref.copy()
                m_chk["Questionnaire"] = f"{q_nom}_{type_pred}_{methode_seuil}"
                if not est_deja_calcule(completed_tasks, m_chk, mode):
                    return False
            return True

        liste_taches_mtl.sort(key=lambda x: (x["config_features"], ORDRE_PHASE[x["type_apprentissage"]], x["nb_calib"]))
        a_eu_calib = False

        for tache in liste_taches_mtl:
            nom_cf, nb_calib, type_app = tache["config_features"], tache["nb_calib"], tache["type_apprentissage"]
            _, lim_cf = resoudre_config_features(nom_cf)

            meta_mtl = meta_base_mtl.copy()
            meta_mtl.update({
                "Config_Features": nom_cf,
                "Limites_Features": lim_cf,
                "Nb_Blocs_Calibration": nb_calib,
                "Optimiser_ML": tache["optimiser_ml"],
                "Optimiser_DL": tache["optimiser_dl"],
                "Modèle": (
                    f"Hybride Multi-Task [{nom_cf}]"
                    if type_app == "Zero-Shot"
                    else f"Calibration Hybride Multi-Task [{nom_cf}]"
                ),
            })

            if not _mtl_deja_complet(meta_mtl):
                print(f"    ➜ Traitement : {meta_mtl['Modèle']} | {type_app} ({nb_calib} blocs) | Opti DL:{meta_mtl['Optimiser_DL']}")
                t0 = time.perf_counter()
                res_list = executer_hybride_multitask(X_brut_mtl, X_tab_mtl, y_df_mtl, groupes_mtl_ids, blocs_mtl, mode, meta_mtl)
                temps_exec = round(time.perf_counter() - t0, 1)
                print(f"      ⏱ {meta_mtl['Modèle']} : {temps_exec}s")

                if res_list:
                    ajoute = False
                    for res in res_list:
                        if res and res.get("Volume_Testé", 0) > 0:
                            res["Temps_Execution_sec"] = temps_exec
                            sig = creer_signature(res, mode)
                            if sig not in completed_tasks:
                                resultats[mode].append(res)
                                completed_tasks.add(sig)
                                ajoute = True
                    if ajoute:
                        sauvegarder_resultats_excel(resultats, FICHIER_EXCEL_RESULTATS)
            else:
                print(f"      [Info MTL] ⏩ {meta_mtl['Modèle']} ({nb_calib} blocs) déjà calculé (3/3 cibles), ignoré.")

            if type_app == "Calibration":
                a_eu_calib = True

            if len(resultats[mode]) > nb_resultats_avant and ram_trop_haute(f"après MTL {type_app} ({nb_calib} blocs)"):
                redemarrer_processus(resultats, f"Purge après MTL {type_app} ({nb_calib} blocs)", FICHIER_EXCEL_RESULTATS)

        if a_eu_calib:
            purger_cache_global(meta_base_mtl, mode)

        del X_brut_mtl, X_tab_mtl, y_df_mtl
        import tensorflow.keras.backend as K
        K.clear_session()
        gc.collect()


# =============================================================================
# BOUCLE PRINCIPALE
# =============================================================================
def main():
    """
    Point d'entrée du moteur batch IA : charge l'historique, construit le plan d'exécution (Excel
    ou script), itère sur les datasets de l'archive ZIP et lance les lots mono-tâche et multi-tâche.

    Supporte la reprise après redémarrage (`--is_restarted`), le fast-forward par marqueur `.done`
    et la sauvegarde finale dans `FICHIER_EXCEL_RESULTATS`.
    """
    global ECRASER_DONNEES

    print("\n" + "=" * 75)
    mode_txt = f"MODE EXCEL PRÉCIS ({FICHIER_CONFIG_EXCEL})" if UTILISER_CONFIG_EXCEL else "MODE PARAMÈTRES SCRIPT (GÉNÉRAL)"
    print(f"🚀 DÉMARRAGE DU MOTEUR MAÎTRE BATCH — {mode_txt}")
    print("=" * 75)

    if "--is_restarted" in sys.argv:
        ECRASER_DONNEES = False
        print("    🔄 [Système] Reprise après redémarrage (RAM purgée). ECRASER_DONNEES forcé à False.")

    resultats, completed_tasks = charger_historique(FICHIER_EXCEL_RESULTATS)

    if ECRASER_DONNEES:
        print("    ⚠️ [PURGE GLOBALE] ECRASER_DONNEES est activé : Effacement de tout l'historique !")
        resultats = {"lineaire": [], "binaire": [], "multiclasse": []}
        completed_tasks = set()
        shutil.rmtree(CACHE_MODELES_DIR, ignore_errors=True)
        shutil.rmtree(Path("resultat IA/datasets_termines"), ignore_errors=True)

    if not CHEMIN_ZIP_GLOBAL.exists():
        print(f"⚠️ Aucun fichier d'archive trouvé à '{CHEMIN_ZIP_GLOBAL}'.")
        return

    fichiers_csv_internes = lister_datasets_zip(CHEMIN_ZIP_GLOBAL)
    if not fichiers_csv_internes:
        print(f"⚠️ L'archive '{CHEMIN_ZIP_GLOBAL}' ne contient aucun fichier de features CSV.")
        return

    # --- Construction du plan d'exécution selon l'interrupteur ---
    if UTILISER_CONFIG_EXCEL:
        plan_taches = construire_plan_excel(
            FICHIER_CONFIG_EXCEL,
            fichiers_csv_internes,
            blocs_defaut_calib=PARAMS_SCRIPT["blocs_calibration"],
            blocs_defaut_mtl=PARAMS_SCRIPT["blocs_calibration_mtl"],
            blocs_defaut_intra=PARAMS_SCRIPT["blocs_intra"],
        )
    else:
        plan_taches = construire_plan_script(fichiers_csv_internes, PARAMS_SCRIPT)

    if not plan_taches:
        print("⚠️ Aucune tâche à exécuter. Arrêt du programme.")
        return

    taches_par_dataset = defaultdict(list)
    for t in plan_taches:
        taches_par_dataset[t["nom_csv"]].append(t)

    print(f"📂 {len(fichiers_csv_internes)} datasets disponibles dans l'archive.")
    print(f"🎯 {len(taches_par_dataset)} dataset(s) ciblé(s) | {len(plan_taches)} exécution(s) planifiée(s).")

    dossier_marqueurs = Path("resultat IA/datasets_termines")
    dossier_marqueurs.mkdir(parents=True, exist_ok=True)

    for nom_csv in fichiers_csv_internes:
        if nom_csv not in taches_par_dataset:
            continue

        taches_ds = taches_par_dataset[nom_csv]
        nom_base = nom_csv.replace("features_cohorte_", "").replace(".csv", "")
        info_dataset_texte = f"Config: {nom_base}"

        print("\n" + "█" * 90)
        print(f"⚙️  TRAITEMENT DU DATASET : {nom_base} ({len(taches_ds)} tâche(s) planifiée(s))")
        print("█" * 90)

        hash_plan = calculer_hash_plan_dataset(taches_ds)
        fichier_marqueur = dossier_marqueurs / f"{nom_base}_{hash_plan}.done"
        if fichier_marqueur.exists() and not ECRASER_DONNEES:
            print(f"    ⏩ [FAST-FORWARD] Plan déjà terminé ('{fichier_marqueur.name}'). Dataset ignoré !")
            continue

        donnees = charger_dataset_depuis_zip(CHEMIN_ZIP_GLOBAL, nom_base)
        if donnees is None:
            continue
        df_master, X_brut_total, duree_fenetre, n_sous_fenetres_global = donnees

        print("  ➤ Application de l'ingénierie temporelle (Calcul unique)...")
        df_master_lagged = appliquer_ingenierie_temporelle(df_master, mode_fenetre=True)

        modes_presents = sorted({t["mode"] for t in taches_ds}, key=lambda m: ORDRE_MODE.get(m, 99))
        for mode in modes_presents:
            print("\n" + "=" * 50)
            print(f"🔵 DÉBUT DES ANALYSES POUR LE MODE : {mode.upper()}")
            print("=" * 50)

            nb_resultats_avant = len(resultats[mode])
            taches_mode = [t for t in taches_ds if t["mode"] == mode]

            executer_lot_monotache(
                [t for t in taches_mode if t["modele"] != "Hybride Multi-Task"],
                mode, df_master_lagged, X_brut_total,
                info_dataset_texte, duree_fenetre, n_sous_fenetres_global,
                resultats, completed_tasks, nb_resultats_avant,
            )

            executer_lot_multitask(
                [t for t in taches_mode if t["modele"] == "Hybride Multi-Task"],
                mode, df_master_lagged, X_brut_total,
                info_dataset_texte, duree_fenetre, n_sous_fenetres_global,
                resultats, completed_tasks, nb_resultats_avant,
            )

            if len(resultats[mode]) > nb_resultats_avant:
                nouveaux = len(resultats[mode]) - nb_resultats_avant
                print(f"      [RAM ALERTE] {nouveaux} nouveaux modèles générés.")
                if ram_trop_haute(f"fin du mode {mode}"):
                    redemarrer_processus(resultats, "Fin de mode", FICHIER_EXCEL_RESULTATS)
                else:
                    sauvegarder_resultats_excel(resultats, FICHIER_EXCEL_RESULTATS)
            else:
                print("      [RAM Info] Aucun nouveau calcul sur l'ensemble de ce mode, on continue...")

        del X_brut_total, df_master, df_master_lagged
        gc.collect()
        fichier_marqueur.touch()

    print("\n" + "=" * 75)
    print("💾 SAUVEGARDE FINALE DES RÉSULTATS")
    print("=" * 75)
    sauvegarder_resultats_excel(resultats, FICHIER_EXCEL_RESULTATS)
    print("✅ Terminé ! Toutes les configurations planifiées ont été évaluées.")


if __name__ == "__main__":
    main()