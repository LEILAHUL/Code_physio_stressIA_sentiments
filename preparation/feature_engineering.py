"""
MODULE UTILITAIRE : FEATURE ENGINEERING
Dédié à l'ingénierie temporelle unifiée pour éviter les désynchronisations 
entre le générateur de profils et le moteur IA.
"""
import pandas as pd
import numpy as np
import re
import logging

# 🟢 FIX POINT 1 : MUTUALISATION DE LA LOGIQUE D'EXTRACTION DU BLOC
def extraire_numero_bloc(event_name):
    """Extrait l'occurrence numérique d'un bloc à partir du nom d'un événement.

    Centralise la logique de parsing utilisée par le prétraitement physiologique
    et le moteur IA afin d'éviter toute désynchronisation.

    Args:
        event_name (Any): Nom ou libellé de l'événement (converti en chaîne).

    Returns:
        int | None: ``0`` pour ``"vas ended"``, ``-1`` pour ``"baseline"``,
            l'entier extrait pour ``bloc start_<n>_``, ou ``None`` si aucun motif
            ne correspond.
    """
    nom = str(event_name).lower()
    if "vas ended" in nom:
        return 0
    if "baseline" in nom:
        return -1
    match = re.search(r'bloc start_(\d+)_', nom)
    if match:
        return int(match.group(1))
    if "bloc start" in nom:
        logging.warning(f"extraire_numero_bloc: motif 'bloc start' détecté mais regex non matchée pour '{event_name}'")
    return None

# 🟢 FIX POINT 7 : INDICATEURS DE MANQUE AVEC TRAÇABILITÉ (sans imputation)
def imputer_avec_indicateurs_manquants(df_num, prefixe_indicateur="Is_Missing_", dedoublonner=True):
    """Ajoute des colonnes indicatrices de valeurs manquantes (``NaN``) sans imputer.

    Conserve les ``NaN`` d'origine pour préserver la gestion native des arbres
    (ex. XGBoost) et éviter toute fuite de données avant un ``SimpleImputer``
    dans un pipeline. Optionnellement, déduplique les indicateurs identiques à
    ``Lag1_Is_Premiere_Fenetre_Bloc`` ou entre eux.

    Args:
        df_num (pd.DataFrame): DataFrame de variables numériques.
        prefixe_indicateur (str, optional): Préfixe des colonnes indicatrices
            créées. Par défaut ``"Is_Missing_"``.
        dedoublonner (bool, optional): Si ``True``, supprime les indicateurs
            redondants. Par défaut ``True``.

    Returns:
        pd.DataFrame: Copie du DataFrame enrichie des colonnes indicatrices.
    """
    df = df_num.copy()
    masque_nan = df.isna()
    colonnes_avec_nan = df.columns[masque_nan.any(axis=0)]

    if len(colonnes_avec_nan) > 0:
        indicateurs = pd.DataFrame(
            {f"{prefixe_indicateur}{c}": masque_nan[c].astype(int) for c in colonnes_avec_nan},
            index=df.index
        )

        if dedoublonner:
            # 1. Indicateurs identiques au marqueur de 1ère fenêtre (déjà présent comme feature)
            if "Lag1_Is_Premiere_Fenetre_Bloc" in df.columns:
                identiques_lag = indicateurs.eq(df["Lag1_Is_Premiere_Fenetre_Bloc"], axis=0).all(axis=0)
                indicateurs = indicateurs.loc[:, ~identiques_lag.values]
            # 2. Indicateurs identiques entre eux (on garde le premier)
            if indicateurs.shape[1] > 1:
                doublons = indicateurs.T.duplicated(keep="first").values
                indicateurs = indicateurs.loc[:, ~doublons]

        if indicateurs.shape[1] > 0:
            df = pd.concat([df, indicateurs], axis=1)

    return df

# Alias au nom fidèle à ce que fait réellement la fonction
ajouter_indicateurs_manquants = imputer_avec_indicateurs_manquants

def appliquer_ingenierie_temporelle(df_merged, mode_fenetre=False):
    """Calcule les dynamiques temporelles unifiées par participant et bloc.

    Trie les observations selon l'identifiant de fenêtre disponible, détecte les
    ruptures de continuité (``Lag1_Is_Premiere_Fenetre_Bloc``), puis calcule
    vectoriellement la vélocité (``Vitesse_*``) et les tendances glissantes sur
    fenêtre de 3 segments continus (``Tendance_Mean3_*``, ``Tendance_Std3_*``).
    Supprime les colonnes se terminant par ``_base``.

    Args:
        df_merged (pd.DataFrame): Données fusionnées contenant au minimum
            ``participant_id`` et ``occurrence_bloc``.
        mode_fenetre (bool, optional): Si ``True`` et ``window_id`` est présent,
            utilise ``window_id`` pour ordonner les fenêtres. Par défaut ``False``.

    Returns:
        pd.DataFrame: DataFrame enrichi des variables temporelles et nettoyé
            des colonnes ``_base``.
    """
    print("      > [Feature Engineering] Création unifiée des dynamiques temporelles (Vélocités & Tendances)...")
    df_eng = df_merged.copy()

    # 🟢 Un index dupliqué ferait planter l'alignement des nouvelles colonnes
    if not df_eng.index.is_unique:
        logging.warning("appliquer_ingenierie_temporelle: index dupliqué dans df_merged -> reset_index(drop=True) appliqué.")
        df_eng = df_eng.reset_index(drop=True)
    
    if mode_fenetre and "window_id" in df_eng.columns:
        colonnes_tri = ["participant_id", "occurrence_bloc", "window_id"]
    elif "sous_fenetre_locale" in df_eng.columns:
        colonnes_tri = ["participant_id", "occurrence_bloc", "sous_fenetre_locale"]
    else:
        colonnes_tri = ["participant_id", "occurrence_bloc", "Progression"]

    # Exécution conditionnelle du tri
    if not df_eng.set_index(colonnes_tri).index.is_monotonic_increasing:
        df_eng = df_eng.sort_values(by=colonnes_tri, kind="stable") 

    def _est_feature_physio(c):
        if "Score_" in c or c.endswith("_base") or c.startswith("Relatif_") \
           or c.startswith("Vitesse_") or c.startswith("Tendance_") or "Time_Offset" in c: # <--- AJOUT ICI
            return False
        if "Interpolation_Ratio" in c or "Rejection_Ratio" in c or "Quality_Score" in c or "Quality_SQI" in c:
            return False
        if c.startswith("Delta_") or c.startswith("ECG_") or c.startswith("RSP_") or c.startswith("fNIRS_") or c.startswith("RSA_"):
            return True
        if "kurtosis" in c.lower() or "skewness" in c.lower() or "hbdiff" in c.lower():
            return True
        if c.endswith("_mean") or "_Mean" in c or c.endswith("_std") or "_Std" in c:
            return True
        return False

    colonnes_cles = [c for c in df_eng.columns if _est_feature_physio(c) and pd.api.types.is_numeric_dtype(df_eng[c])]

    if not colonnes_cles:
        logging.warning("appliquer_ingenierie_temporelle: aucune colonne physio détectée, aucune dynamique créée.")
        cols_a_supprimer = [c for c in df_eng.columns if c.endswith("_base")]
        return df_eng.drop(columns=cols_a_supprimer) if cols_a_supprimer else df_eng

    # 🟢 Les lignes sans clé de groupe (participant_id / occurrence_bloc NaN, ex. "Signal_Entier")
    # sont exclues du groupby : on les traite explicitement (dynamiques = NaN, marqueur "1ère fenêtre" = 1)
    masque_cles = df_eng[["participant_id", "occurrence_bloc"]].notna().all(axis=1)
    if not masque_cles.all():
        logging.warning(f"appliquer_ingenierie_temporelle: {int((~masque_cles).sum())} ligne(s) sans clé "
                        f"(participant_id/occurrence_bloc NaN) -> dynamiques temporelles = NaN pour ces lignes.")
    df_calc = df_eng.loc[masque_cles]

    # 🟢 OPTIMISATION : calcul VECTORISÉ sur toutes les colonnes d'un coup (au lieu d'une boucle colonne par colonne)
    groupe = df_calc.groupby(["participant_id", "occurrence_bloc"], sort=False)

    # 🟢 CORRECTION : Vérification de la continuité réelle des sous-fenêtres
    col_id_fen = "window_id" if "window_id" in df_calc.columns else (
        "sous_fenetre_locale" if "sous_fenetre_locale" in df_calc.columns else None
    )

    if col_id_fen is not None:
        ecart_fenetre = df_calc[col_id_fen] - groupe[col_id_fen].shift(1)
        # On tolère une micro-coupure (écart de 2, voire 3 selon votre fréquence).
        # Une rupture est déclarée pour un grand saut (> 2), un recul inattendu (< 1),
        # ou un NaN (1ère fenêtre du bloc).
        est_rupture = (ecart_fenetre > 2) | (ecart_fenetre < 1) | ecart_fenetre.isna()
    else:
        est_rupture = (groupe.cumcount() == 0)

    # A. Indicateur de rupture de séquence (1ère fenêtre du bloc ou post-trou)
    premiere_fenetre = est_rupture.astype(int).rename("Lag1_Is_Premiere_Fenetre_Bloc")

    # 🟢 FIX TROUS TEMPORELS : Chaque fois que est_rupture vaut True, on incrémente un ID de segment.
    # Ainsi, le rolling(3) redémarre à neuf après une fenêtre rejetée sans moyenner à travers un trou.
    segment_continu = est_rupture.astype(int).cumsum()
    groupe_continu = df_calc.groupby(
        [df_calc["participant_id"], df_calc["occurrence_bloc"], segment_continu],
        sort=False
    )

    # Séparation entre colonnes brutes et colonnes Delta_ pour éviter de créer
    # Vitesse_Delta_* et Tendance_Std3_Delta_* (strictement égales à Vitesse_<Brut> et Tendance_Std3_<Brut>)
    cols_sans_delta = [c for c in colonnes_cles if not c.startswith("Delta_")]

    # B. Vélocité (Vraie dérivée temporelle : Delta_Y / Delta_T)
    delta_y = df_calc[cols_sans_delta] - groupe[cols_sans_delta].shift(1)
    
    if "Time_Offset_s" in df_calc.columns:
        # Calcul du vrai temps écoulé entre les deux sous-fenêtres
        delta_t = df_calc["Time_Offset_s"] - groupe["Time_Offset_s"].shift(1)
        # Sécurité : remplacer les écarts nuls par NaN pour éviter la division par zéro
        delta_t = delta_t.replace(0, np.nan)
        
        # Division vectorielle universelle : crée des vitesses standardisées (ex: bpm/sec)
        vitesse = delta_y.div(delta_t, axis=0).add_prefix("Vitesse_")
    else:
        # Fallback de rétrocompatibilité pour les anciens datasets déjà extraits
        vitesse = delta_y.add_prefix("Vitesse_")

    vitesse.loc[est_rupture, :] = np.nan

    # C. Tendance glissante sur segments continus uniquement
    # - Mean3 : min_periods=1 (sur 1 point, la moyenne glissante = la valeur elle-même, pas de NaN)
    # - Std3  : min_periods=2 explicite (l'écart-type sur 1 point est mathématiquement indéfini -> NaN,
    #           capté proprement par Lag1_Is_Premiere_Fenetre_Bloc == 1)
    tendance_mean = (
        groupe_continu[colonnes_cles].rolling(window=3, min_periods=1).mean()
        .reset_index(level=[0, 1, 2], drop=True).add_prefix("Tendance_Mean3_")
    )
    tendance_std = (
        groupe_continu[cols_sans_delta].rolling(window=3, min_periods=2).std()
        .reset_index(level=[0, 1, 2], drop=True).add_prefix("Tendance_Std3_")
    )

    # Regroupement des calculs en une seule matrice
    df_nouvelles = pd.concat([premiere_fenetre, vitesse, tendance_mean, tendance_std], axis=1)
    
    # Jointure ultra-rapide sur l'index d'origine sans reindexation coûteuse
    df_final = df_eng.join(df_nouvelles)
    
    # Remplissage par défaut pour la variable catégorielle de lag
    df_final["Lag1_Is_Premiere_Fenetre_Bloc"] = df_final["Lag1_Is_Premiere_Fenetre_Bloc"].fillna(1).astype(int)
    
    # Purge définitive des colonnes brutes de référence
    cols_a_supprimer = [c for c in df_final.columns if c.endswith("_base")]
    if cols_a_supprimer:
        df_final = df_final.drop(columns=cols_a_supprimer)
        
    return df_final
