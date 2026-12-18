"""
Gestion système de l'exécution batch :
- Surveillance de la RAM et redémarrage propre du processus (checkpoint + purge Joblib).
- Gestion de l'historique Excel et des signatures de reprise après arrêt/crash.
"""

import os
import sys
import gc
import shutil
import tempfile
import warnings
import psutil
import numpy as np
import pandas as pd

from utils.metrics_et_stats import sauvegarder_resultats_excel

SEUIL_RAM_PROCESSUS_PCT = 70
SEUIL_RAM_SYSTEME_PCT = 85


# =============================================================================
# SURVEILLANCE RAM & REDÉMARRAGE CONDITIONNEL
# =============================================================================
def ram_trop_haute(contexte=""):
    """
    Évalue l'occupation mémoire du processus (RSS) et du système, tente une libération Joblib/GC
    si le seuil système est dépassé et indique s'il faut redémarrer.

    Args:
        contexte (str): Libellé affiché dans la trace console.

    Returns:
        bool: `True` si le seuil processus ou système est dépassé, `False` sinon.
    """
    vm = psutil.virtual_memory()
    if vm.percent > SEUIL_RAM_SYSTEME_PCT:
        try:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(wait=False)
        except Exception:
            pass
        gc.collect()
        vm = psutil.virtual_memory()

    total_go = vm.total / 1e9
    rss_go = psutil.Process().memory_info().rss / 1e9
    pct_proc = 100 * rss_go / total_go
    trop_haute = pct_proc > SEUIL_RAM_PROCESSUS_PCT or vm.percent > SEUIL_RAM_SYSTEME_PCT
    suite = "-> REDÉMARRAGE" if trop_haute else "-> on continue"
    print(f"      [RAM] {contexte} : processus {rss_go:.1f} Go ({pct_proc:.0f} % de {total_go:.0f} Go) | système {vm.percent:.0f} % {suite}")
    return trop_haute


def redemarrer_processus(resultats, raison, fichier_excel):
    """
    Sauvegarde l'état courant dans Excel, nettoie les dossiers de memmapping Joblib temporaires
    et remplace le processus courant via `os.execv` avec l'argument `--is_restarted`.

    Args:
        resultats (dict[str, list]): Résultats accumulés à sauvegarder avant redémarrage.
        raison (str): Motif du redémarrage affiché dans les logs.
        fichier_excel (str | Path): Chemin du classeur Excel de checkpoint.
    """
    from joblib.externals.loky.backend.resource_tracker import unregister

    print(f"      [RAM ALERTE] {raison} : sauvegarde du checkpoint et redémarrage...")
    sauvegarder_resultats_excel(resultats, fichier_excel)
    gc.collect()

    for root, dirs, _ in os.walk(tempfile.gettempdir(), topdown=False):
        for name in dirs:
            if name.startswith("joblib_memmapping_folder"):
                dir_path = os.path.join(root, name)
                try:
                    unregister(dir_path, "folder")
                except Exception:
                    pass
                shutil.rmtree(dir_path, ignore_errors=True)

    if "--is_restarted" not in sys.argv:
        sys.argv.append("--is_restarted")
    executable = sys.executable
    args = [executable] + list(sys.argv)
    warnings.filterwarnings("ignore")
    os.execv(executable, args)


# =============================================================================
# HISTORIQUE & SIGNATURES DE REPRISE
# =============================================================================
def _safe_bool_sig(val, default=False):
    """Convertit une valeur de métadonnée en booléen normalisé pour la construction des signatures."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "1.0", "oui", "yes", "vrai"):
        return True
    if s in ("false", "0", "0.0", "non", "no", "faux", "", "nan", "none"):
        return False
    return default


def creer_signature(r, mode_str):
    """Génère un tuple signature immuable identifiant une exécution de modèle dans l'historique."""
    def _safe_float(val):
        try:
            v = float(val)
            return 0.0 if np.isnan(v) else v
        except Exception:
            return 0.0

    return (
        str(mode_str),
        str(r.get("Information_DataSet")),
        str(_safe_float(r.get("Nb_Fenetres_par_Bloc", 0))),
        str(_safe_float(r.get("Duree_Fenetre_sec", 0))),
        str(r.get("Questionnaire")),
        str(r.get("Modèle")),
        str(r.get("Config_Features")),
        str(_safe_float(r.get("Nb_Blocs_Calibration", 0))),
        str(_safe_bool_sig(r.get("Optimiser_ML", False))),
        str(_safe_bool_sig(r.get("Optimiser_DL", False))),
    )


def charger_historique(fichier):
    """
    Charge les résultats déjà présents dans le classeur Excel et reconstruit l'ensemble des
    signatures de tâches complétées.

    Args:
        fichier (str | Path): Chemin du fichier Excel d'historique.

    Returns:
        tuple[dict[str, list], set]: `(resultats_par_mode, completed_tasks)`.
    """
    res = {"lineaire": [], "binaire": [], "multiclasse": []}
    completed_tasks = set()
    if os.path.exists(fichier):
        try:
            xls = pd.ExcelFile(fichier)
            mapping = {"Linéaire": "lineaire", "Binaire": "binaire", "Conteneur": "multiclasse"}
            total_lignes = 0
            for sheet, key in mapping.items():
                if sheet in xls.sheet_names:
                    df = pd.read_excel(xls, sheet_name=sheet)
                    res[key] = df.to_dict("records")
                    total_lignes += len(res[key])
                    for r in res[key]:
                        completed_tasks.add(creer_signature(r, key))
            print(f"✅ Historique chargé avec succès ({total_lignes} modèles récupérés).")
        except Exception as e:
            print(f"⚠️ Erreur de lecture de l'historique : {e}")
    return res, completed_tasks


def est_deja_calcule(completed_tasks, meta, mode_str):
    """Retourne `True` si la signature correspondant à `meta` et `mode_str` figure dans `completed_tasks`."""
    return creer_signature(meta, mode_str) in completed_tasks