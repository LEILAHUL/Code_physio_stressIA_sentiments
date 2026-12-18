"""
MODULE : data_utils.py
Gère le cache disque des modèles globaux, la discrétisation des cibles continues,
et les scissions (splits) robustes de validation croisée intra/inter-sujets.
"""

import os
import json
import hashlib
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import dump as _joblib_dump, load as _joblib_load
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

# =============================================================================
# 1. CACHE DISQUE DES MODÈLES GLOBAUX (DL)
# -----------------------------------------------------------------------------
# L'entraînement global (50 epochs max x 3 plis) de executer_brut / executer_hybride /
# executer_hybride_multitask NE DÉPEND PAS du nombre de blocs de calibration : seul le
# fine-tuning par sujet en dépend. Sans cache, le même réseau était ré-entraîné 4 fois
# par cible (Zéro-Shot, puis calibration 1, 2 et 3). Ici, on l'entraîne une seule fois,
# on sauvegarde son état sur disque (survit aux redémarrages os.execv) puis on le recharge.
# Le fine-tuning, la calibration et l'évaluation par sujet restent strictement identiques.
# =============================================================================
UTILISER_CACHE_MODELES_GLOBAUX = True
CACHE_MODELES_DIR = Path("cache_modeles_globaux")
VERSION_CACHE_MODELES = "v1"

def _empreinte_donnees(X_brut, X_tab, y, groupes, blocs):
    """
    Calcule une empreinte MD5 sous-échantillonnée des matrices d'entrée, cibles, groupes et blocs
    pour empêcher la réutilisation d'un cache global sur des données différentes.
    """
    h = hashlib.md5()
    h.update(np.asarray(X_brut.shape).tobytes())
    pas = max(1, len(X_brut) // 256)
    h.update(np.ascontiguousarray(X_brut[::pas]).tobytes())
    if X_tab is not None:
        h.update(str(list(X_tab.columns)).encode("utf-8"))
        h.update(np.asarray(X_tab.shape).tobytes())
        h.update(np.ascontiguousarray(np.nan_to_num(X_tab.iloc[::pas].to_numpy(dtype=np.float64))).tobytes())
    h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(y, dtype=np.float64))).tobytes())
    h.update(str(list(np.asarray(groupes))).encode("utf-8"))
    h.update(np.ascontiguousarray(np.asarray(blocs, dtype=np.float64)).tobytes())
    return h.hexdigest()

def _sous_dossier_cache(meta_info, mode):
    """Retourne le sous-dossier de cache disque dédié à la cible (dataset, questionnaire, mode)."""
    base = f"{meta_info.get('Information_DataSet')}|{meta_info.get('Questionnaire')}|{mode}"
    return CACHE_MODELES_DIR / hashlib.md5(base.encode("utf-8")).hexdigest()[:12]

def _chemin_cache_global(type_modele, meta_info, mode, fold, empreinte):
    """
    Construit le chemin du fichier `.joblib` de cache pour un pli et un modèle global donné,
    en normalisant le nom du modèle pour partager le cache entre zéro-shot et calibration.
    """
    nom_modele_brut = str(meta_info.get("Modèle", ""))
    
    # On garde seulement la base du nom ("Hybride", "Hybride (Fine-Tuning)", etc.)
    if "Hybride" in nom_modele_brut:
        nom_modele_normalise = "Hybride"
    elif "MTL" in nom_modele_brut or "Multi-Task" in nom_modele_brut:
        nom_modele_normalise = "MTL"
    else:
        # Fallback pour les autres moteurs (CNN-LSTM, NARX...)
        import re
        nom_modele_normalise = re.sub(r'Calibration\s+', '', nom_modele_brut)
        nom_modele_normalise = re.sub(r'\s*\[.*?\]', '', nom_modele_normalise).strip()
    
    cle = json.dumps({
        "version": VERSION_CACHE_MODELES, "type": type_modele, "pli": int(fold), "mode": mode,
        "methode_seuil": meta_info.get("Methode_Seuil"),
        "type_prediction": meta_info.get("Type_Prediction"),
        "quest_brut": meta_info.get("Nom_Questionnaire_Brut"),
        "top_features": sorted(map(str, meta_info.get("Top_Features", []))),
        "modele": nom_modele_normalise,            
        "config_features": meta_info.get("Config_Features"), 
        "optimiser_dl": meta_info.get("Optimiser_DL"),
        "donnees": empreinte,
    }, sort_keys=True)
    
    nom = hashlib.md5(cle.encode("utf-8")).hexdigest()[:16]
    return _sous_dossier_cache(meta_info, mode) / f"{type_modele}_pli{fold}_{nom}.joblib"

def charger_cache_global(chemin):
    """Charge un état de modèle global depuis le disque, ou retourne `None` en cas d'absence/erreur."""
    if not UTILISER_CACHE_MODELES_GLOBAUX or not chemin.exists():
        return None
    try:
        return _joblib_load(chemin)
    except Exception as e:
        print(f"        [Cache] Lecture impossible ({e}) -> ré-entraînement.")
        return None

def sauver_cache_global(chemin, etat):
    """Sauvegarde atomiquement (fichier temporaire + `os.replace`) un état de modèle global sur disque."""
    if not UTILISER_CACHE_MODELES_GLOBAUX:
        return
    try:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        tmp = chemin.with_name(chemin.name + f".tmp{os.getpid()}")
        _joblib_dump(etat, tmp)
        os.replace(tmp, chemin)
    except Exception as e:
        print(f"        [Cache] Sauvegarde impossible ({e}) : on continue sans cache.")

def purger_cache_global(meta_info, mode):
    """Supprime le répertoire de cache disque associé à la cible et au mode indiqués."""
    """Libère le disque une fois le dernier niveau de calibration terminé pour cette cible."""
    shutil.rmtree(_sous_dossier_cache(meta_info, mode), ignore_errors=True)

# =============================================================================
# 2. SEUILS ET DISCRÉTISATION DES CIBLES
# =============================================================================
SEUILS_LITTERATURE = {
    'Absolu': {
        'Score_Confiance': {'binaire': 60.0, 'multiclasse': [33.3, 66.6]},
        'Score_SoA':       {'binaire': 33, 'multiclasse': [24, 35]},
        'Score_TiA':       {'binaire': 3, 'multiclasse': [2, 3]}
    },
    'Variation': {
        'Score_Confiance': {'binaire': 0.0, 'multiclasse': [-10.0, 10.0]},
        'Score_SoA':       {'binaire': 0.0, 'multiclasse': [-5, 5]},
        'Score_TiA':       {'binaire': 0.0, 'multiclasse': [-1, 1]}
    }
}

def obtenir_seuils_cibles(y_train, mode, meta_info=None, y_fallback=None):
    """
    Détermine les seuils de discrétisation d'une cible continue (`Fixe`, `Hybride` ou `Equitable`).

    Args:
        y_train (pd.Series | np.ndarray): Valeurs cibles d'entraînement.
        mode (str): `'lineaire'`, `'binaire'` ou `'multiclasse'`.
        meta_info (dict | None): Métadonnées précisant la méthode, le questionnaire et le type de prédiction.
        y_fallback (pd.Series | np.ndarray | None): Série de secours si `y_train` contient moins de 15 valeurs.

    Returns:
        float | list[float] | None: Seuil binaire, bornes multiclasses, ou `None` en mode linéaire.
    """
    if mode == 'lineaire':
        return None

    methode = meta_info.get("Methode_Seuil", "Equitable") if meta_info else "Equitable"
    quest = meta_info.get("Nom_Questionnaire_Brut", "Score_Confiance") if meta_info else "Score_Confiance"
    type_pred = meta_info.get("Type_Prediction", "Absolu") if meta_info else "Absolu"

    if methode == 'Fixe':
        seuils_fixes = SEUILS_LITTERATURE.get(type_pred, {}).get(quest, {})
        if mode == 'binaire':
            return seuils_fixes.get('binaire', 0.0)
        elif mode == 'multiclasse':
            seuils_m = seuils_fixes.get('multiclasse', [-10.0, 10.0])
            return [-np.inf, seuils_m[0], seuils_m[1], np.inf]
            
    if len(y_train) < 15 and y_fallback is not None and len(y_fallback) >= 15:
        y_reference = pd.Series(y_fallback)
    else:
        y_reference = pd.Series(y_train)

    y_reference_clean = y_reference.dropna()
    
    if len(y_reference_clean) == 0:
        return 0.0 if mode == 'binaire' else [-np.inf, -1e-6, 1e-6, np.inf]

    # Extraction des valeurs numériques et des bornes absolues
    valeurs = y_reference_clean.values.astype(float)
    vmin, vmax = float(np.nanmin(valeurs)), float(np.nanmax(valeurs))

    # =========================================================================
    # 🟢 NOUVELLE MÉTHODE HYBRIDE (Basée sur l'amplitude Min-Max réelle)
    # =========================================================================
    if methode == 'Hybride':
        if mode == 'binaire':
            # On coupe exactement au milieu de l'intervalle [min, max]
            return vmin + (vmax - vmin) / 2.0
        elif mode == 'multiclasse':
            if vmin < vmax:
                tiers = (vmax - vmin) / 3.0
                return [-np.inf, vmin + tiers, vmin + 2.0 * tiers, np.inf]
            else:
                return [-np.inf, vmin - 1e-6, vmin + 1e-6, np.inf]

    # =========================================================================
    # MÉTHODE EQUITABLE (Statistique par la Médiane / Percentiles)
    # =========================================================================
    if mode == 'binaire':
        return float(np.nanmedian(valeurs))
        
    if mode == 'multiclasse':
        q1, q2 = np.nanpercentile(valeurs, [33.3333, 66.6667])
        if q1 < q2:
            return [-np.inf, float(q1), float(q2), np.inf]

        med = float(np.nanmedian(valeurs))
        eps = 1e-6
        if np.any(valeurs < med - eps) and np.any(valeurs > med + eps):
            print(f"      ⚠️ [Alerte Discrétisation] Tertiles confondus en {med:.2f}. "
                  f"Découpage en 3 classes autour de la médiane (< {med:.2f}, == {med:.2f}, > {med:.2f}).")
            return [-np.inf, med - eps, med + eps, np.inf]

        if vmin < vmax:
            tiers = (vmax - vmin) / 3.0
            return [-np.inf, vmin + tiers, vmin + 2.0 * tiers, np.inf]

        return [-np.inf, med - eps, med + eps, np.inf]

def appliquer_seuils_cibles(y_data, mode, seuils):
    """Convertit une cible continue en étiquettes de classes (`0`, `1`, `2`) selon les seuils fournis."""
    if mode == 'lineaire': return y_data.copy()
    if mode == 'binaire': return (y_data >= seuils).astype(int)
    if mode == 'multiclasse':
        labels = list(range(len(seuils) - 1))
        cut = pd.cut(y_data, bins=seuils, labels=labels, right=False)
        if cut.isna().any():
            cut = cut.fillna(labels[len(labels) // 2])
        return cut.astype(int)

def creer_split_interne_robuste(X_tr_sub, y_tr_continu, groupes_tr, mode, meta_info):
    """
    Construit un découpage train/validation interne groupé par sujet en privilégiant la préservation
    des classes via `StratifiedGroupKFold`, avec repli sur `GroupShuffleSplit`.

    Args:
        X_tr_sub: Données d'entrée du sous-ensemble d'entraînement.
        y_tr_continu: Cible continue correspondante.
        groupes_tr: Identifiants de sujets pour le regroupement.
        mode (str): `'lineaire'`, `'binaire'` ou `'multiclasse'`.
        meta_info (dict): Métadonnées transmises à `obtenir_seuils_cibles`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Indices `(idx_train, idx_val)` relatifs à `X_tr_sub`.
    """
    seuils_estimes = obtenir_seuils_cibles(y_tr_continu, mode, meta_info=meta_info)
    y_disc = appliquer_seuils_cibles(y_tr_continu, mode, seuils_estimes).values

    if mode in ['binaire', 'multiclasse'] and len(np.unique(y_disc)) >= 2:
        n_groupes = len(np.unique(groupes_tr))
        n_splits_inner = min(5, n_groupes)
        if n_splits_inner >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits_inner, shuffle=True, random_state=42)
            meilleur_split = None
            max_classes_t = -1
            for cand_t, cand_v in sgkf.split(X_tr_sub, y_disc, groups=groupes_tr):
                nb_c_t = len(np.unique(y_disc[cand_t]))
                nb_c_v = len(np.unique(y_disc[cand_v]))
                if nb_c_t == len(np.unique(y_disc)) and nb_c_v >= min(2, nb_c_t):
                    return cand_t, cand_v
                if nb_c_t > max_classes_t:
                    max_classes_t = nb_c_t
                    meilleur_split = (cand_t, cand_v)
            if meilleur_split is not None:
                return meilleur_split

    # 🟢 CORRECTION : Recherche active d'un split préservant les classes au lieu d'un tirage aveugle
    gss_inner = GroupShuffleSplit(n_splits=15, test_size=0.2, random_state=42)
    
    if mode == 'lineaire':
        return next(gss_inner.split(X_tr_sub, y_tr_continu, groups=groupes_tr))
        
    meilleur_split_fb = None
    max_classes_train = -1
    
    for cand_t, cand_v in gss_inner.split(X_tr_sub, y_disc, groups=groupes_tr):
        classes_in_train = len(np.unique(y_disc[cand_t]))
        
        # Si ce split aléatoire contient toutes les classes dans le set d'entraînement, on le garde
        if classes_in_train == len(np.unique(y_disc)):
            return cand_t, cand_v
            
        # Sinon on mémorise le "moins pire"
        if classes_in_train > max_classes_train:
            max_classes_train = classes_in_train
            meilleur_split_fb = (cand_t, cand_v)
            
    return meilleur_split_fb