"""
MODULE : feature_selection.py
Gère le filtrage, la séparation et la décorrélation des caractéristiques (features).
C'est ici que vous pourrez ajouter vos futures méthodes de sélection par canaux.
"""

import numpy as np
import pandas as pd

def filtrer_colonnes_tabulaires(X_df):
    """Sélectionne les colonnes de variation dynamique pour l'analyse inter-sujets.

    Conserve les préfixes de variation/manque (``Delta_``, ``Relatif_``,
    ``Lag1_``, ``Vitesse_``, ``Tendance_``, ``Is_Missing_``) tout en excluant
    certains doublons ou tendances brutes non centrées, et préserve ``age`` et
    ``sexe_encode`` s'ils sont présents.

    Args:
        X_df (pd.DataFrame): Matrice de caractéristiques candidate.

    Returns:
        pd.DataFrame: Copie filtrée de ``X_df`` (ou ``X_df.copy()`` si aucune
            colonne de variation n'est trouvée).
    """
    cols_variation = [
        c for c in X_df.columns
        if c.startswith(('Delta_', 'Relatif_', 'Lag1_', 'Vitesse_', 'Tendance_', 'Is_Missing_'))
        and not (c.startswith('Tendance_Mean3_') and not c.startswith('Tendance_Mean3_Delta_'))
        and not c.startswith('Vitesse_Delta_')       # Évite le doublon exact avec Vitesse_<Brut>
        and not c.startswith('Tendance_Std3_Delta_') # Évite le doublon exact avec Tendance_Std3_<Brut>
    ]
    cols_a_sauver = [c for c in ["age", "sexe_encode"] if c in X_df.columns]
    
    if len(cols_variation) > 0:
        cols_finales = list(dict.fromkeys(cols_variation + cols_a_sauver))
        return X_df[cols_finales].copy()
    return X_df.copy()

def separer_familles_features(colonnes):
    """Répartit les noms de colonnes entre familles fNIRS et cardiorespiratoire.

    La recherche est insensible à la casse. Les colonnes correspondant à la
    famille fNIRS sont priorisées et exclues de la famille physiologique.

    Args:
        colonnes (Iterable[str]): Noms de colonnes à classer.

    Returns:
        tuple[list[str], list[str]]: Couple ``(cols_fnirs, cols_physio)``.
    """
    # =========================================================================
    # 📍 ZONE DE MODIFICATION : SÉLECTION PAR CANAUX
    # =========================================================================
    # C'est ici que vous pourrez affiner la séparation en détectant des canaux spécifiques.
    # Par exemple, vous pourrez rajouter : mots_eeg = ("fp1", "fp2", "cz") ou 
    # isoler les canaux fNIRS spécifiques (ex: "hbo_ch1", "hbo_ch2").
    # =========================================================================
    
    mots_fnirs = ("fnirs", "hbo", "hbr", "hbdiff")
    mots_phys  = ("ecg", "rsp", "rsa", "hrv")
    
    c_fnirs = [c for c in colonnes if any(k in c.lower() for k in mots_fnirs)]
    c_phys  = [c for c in colonnes if any(k in c.lower() for k in mots_phys) and c not in c_fnirs]
    return c_fnirs, c_phys

def supprimer_features_fortement_correlees(X_train, features_triees, seuil=0.85):
    """Élimine les variables redondantes selon une corrélation absolue maximale.

    Parcourt ``features_triees`` dans l'ordre fourni (supposé trié par
    importance) et retire les colonnes dont la corrélation absolue avec une
    colonne déjà conservée dépasse ``seuil``.

    Args:
        X_train (pd.DataFrame): Jeu d'entraînement utilisé pour la corrélation.
        features_triees (list[str]): Liste ordonnée des colonnes à évaluer.
        seuil (float, optional): Seuil de corrélation absolue au-delà duquel
            une colonne est écartée. Par défaut ``0.85``.

    Returns:
        list[str]: Sous-liste décorrélée de ``features_triees``.
    """
    X_train_reduit = X_train[features_triees]
    corr_matrix = X_train_reduit.corr().abs()
    corr_vals = corr_matrix.values
    cols_a_supprimer = set()
    
    for i in range(len(features_triees)):
        if features_triees[i] in cols_a_supprimer:
            continue
        for j in range(i + 1, len(features_triees)):
            if features_triees[j] in cols_a_supprimer:
                continue
            corr = corr_vals[i, j]
            if not np.isnan(corr) and corr > seuil:
                cols_a_supprimer.add(features_triees[j])
                
    return [c for c in features_triees if c not in cols_a_supprimer]

def construire_features_forcees(X_df_train, scores_dict=None, seuil_corr_missing=0.85, max_missing=4):
    """Construit la liste des variables forcées (contexte et indicateurs de manque).

    Combine les variables sociodémographiques/de contexte disponibles avec un
    sous-ensemble décorrélé et plafonné des colonnes ``Is_Missing_*`` calculées
    sur le pli d'entraînement.

    Args:
        X_df_train (pd.DataFrame): Données d'entraînement du pli courant.
        scores_dict (dict[str, float] | None, optional): Scores d'importance
            pour trier et filtrer (``> 0.0``) les indicateurs ``Is_Missing_*``.
        seuil_corr_missing (float, optional): Seuil de décorrélation appliqué aux
            indicateurs de manque. Par défaut ``0.85``.
        max_missing (int, optional): Nombre maximal d'indicateurs ``Is_Missing_*``
            conservés. Par défaut ``4``.

    Returns:
        list[str]: Noms de colonnes forcées, sans doublons, dans leur ordre de
            priorité.
    """
    variables_contexte = [
        c for c in ["age", "sexe_encode", "Lag1_Is_Premiere_Fenetre_Bloc"]
        if c in X_df_train.columns
    ]
    
    indicateurs_bruts = [c for c in X_df_train.columns if c.startswith('Is_Missing_')]
    if len(indicateurs_bruts) > 1:
        # On trie d'abord les Is_Missing_ par importance (XGBoost/RF) pour garder les plus informatifs
        if scores_dict is not None:
            indicateurs_bruts = sorted(indicateurs_bruts, key=lambda k: scores_dict.get(k, 0.0), reverse=True)
        indicateurs_propres = supprimer_features_fortement_correlees(
            X_df_train, indicateurs_bruts, seuil=seuil_corr_missing
        )
    else:
        indicateurs_propres = indicateurs_bruts

    # On ne garde que les 'max_missing' meilleurs indicateurs de manque (et uniquement ceux ayant une importance > 0 si disponible)
    if scores_dict is not None:
        indicateurs_propres = [c for c in indicateurs_propres if scores_dict.get(c, 0.0) > 0.0][:max_missing]
    else:
        indicateurs_propres = indicateurs_propres[:max_missing]

    # Dédoublonnage tout en préservant l'ordre
    return list(dict.fromkeys(variables_contexte + indicateurs_propres))