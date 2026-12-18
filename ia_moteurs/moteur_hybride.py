"""
MODULE : moteur_hybride.py
Moteurs d'exécution pour les modèles Hybrides et Multi-Task Learning (MTL).
- executer_hybride (Multi-modal)
- executer_hybride_multitask (MTL)
"""

import os
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, LayerNormalization

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.base import clone
from xgboost import XGBClassifier, XGBRegressor

import sklearn
sklearn.set_config(enable_metadata_routing=True)

from utils import data_utils
from utils.data_utils import (obtenir_seuils_cibles, appliquer_seuils_cibles, creer_split_interne_robuste, 
                              charger_cache_global, sauver_cache_global, purger_cache_global, 
                              _chemin_cache_global, _empreinte_donnees)
from preparation.feature_selection import (filtrer_colonnes_tabulaires, separer_familles_features, 
                                           supprimer_features_fortement_correlees, construire_features_forcees)
from ia_moteurs.architectures_dl import constr_hybride, constr_hybride_multitask
from utils.metrics_et_stats import calculer_metriques

def executer_hybride(X_brut, X_tab, y, groupes, blocs, mode, meta_info):
    """Évalue un modèle hybride (ondes 3D + features tabulaires) en ``GroupKFold``.

    Filtre, décorrèle et sélectionne les variables tabulaires par famille
    (fNIRS / Physio) à l'intérieur de chaque pli, entraîne ``constr_hybride``,
    puis évalue en zéro-shot ou avec calibration par sujet.

    Args:
        X_brut (np.ndarray): Tenseur 3D des signaux bruts.
        X_tab (pd.DataFrame): Matrice des variables tabulaires.
        y (pd.Series): Variable cible continue.
        groupes (pd.Series): Identifiants de participants.
        blocs (pd.Series): Numéros de blocs par observation.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        meta_info (dict): Configuration et métadonnées (enrichies avec les
            statistiques de sélection de features, ``_sujets`` et ``_blocs``).

    Returns:
        Any: Métriques calculées par ``calculer_metriques`` (ou ``[]`` si le
            nombre de sujets est insuffisant).
    """
    import time # ⏱️ AJOUT

    print(f"\n📊 --- DÉBUT DU PROFILAGE : {mode} ---")
    t_global_debut = time.time() # ⏱️ Chrono global

    t0 = time.time()

    y_vrai, y_pred, y_prob, t_sujet, t_bloc = [], [], [], [], []
    historique_features_plis = []  # 🟢 AJOUT : Pour stocker le compte à chaque pli
    nb_calib = meta_info["Nb_Blocs_Calibration"]
    
    # Boucle EXTERNE : Garantit que 100% des sujets sont testés 1 seule fois
    n_splits_outer = min(5, groupes.nunique())
    if n_splits_outer < 2:
        print("      ⚠️ [Alerte] Pas assez de sujets pour la validation croisée. Analyse ignorée.")
        return []
    gkf_outer = GroupKFold(n_splits=n_splits_outer)
    print("      > Entraînement Deep Learning Hybride (GroupKFold = 5)...")  
    
    c_fnirs, c_phys = separer_familles_features(X_tab.columns)
    
    empreinte_cache = _empreinte_donnees(X_brut, X_tab, y, groupes, blocs) if data_utils.UTILISER_CACHE_MODELES_GLOBAUX else ""

    for fold, (idx_tr, idx_te) in enumerate(gkf_outer.split(X_brut, y, groups=groupes)):
        print(f"        - Calcul du Pli {fold + 1}/5...")
        
        idx_t, idx_v = creer_split_interne_robuste(
            X_brut[idx_tr], y.iloc[idx_tr], groupes.iloc[idx_tr], mode, meta_info
        )
        
        chemin_cache = _chemin_cache_global("hybride", meta_info, mode, fold, empreinte_cache)
        etat = charger_cache_global(chemin_cache)
        if etat is not None:
            t5 = time.time() # ⏱️ Fin Étape 2
            try:
                seuils, scaler_y, w_base = etat["seuils"], etat["scaler_y"], etat["w_base"]
                tab_pipeline = etat["tab_pipeline"]
                X_t_tr = pd.DataFrame(columns=etat["colonnes_tab"])
                n_tab_features = etat["n_tab_features"]
                nb_classes_pli = etat.get("nb_classes_pli", 3)
                params_dl = etat.get("params_dl", {'epochs': 50, 'batch_size': 16})
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                
                mod_g = constr_hybride(X_brut.shape[1], X_brut.shape[2], n_tab_features, mode, nb_classes=nb_classes_pli, **p_arch)
                mod_g.set_weights(w_base)
                X_b_tr = X_t_tr_sc = y_tr_g = None
                
                # 🟢 CORRECTION : On extrait les features sauvegardées dans le cache !
                nb_f_fold = etat.get("nb_fnirs_sel", 0)
                nb_p_fold = etat.get("nb_physio_sel", 0)
                features_du_pli = etat.get("features_sel", [])
                historique_features_plis.append((nb_f_fold, nb_p_fold, features_du_pli))
                
                print("        ♻️  Modèle global du pli réutilisé (cache disque)")
            except Exception as e_cache:
                print(f"        [Cache] Entrée inutilisable ({e_cache}) -> ré-entraînement.")
                etat = None
        if etat is None:
            y_tr_sub = y.iloc[idx_tr].iloc[idx_t]
            seuils = obtenir_seuils_cibles(y_tr_sub, mode, meta_info=meta_info, y_fallback=None)
            y_tr_g_raw = appliquer_seuils_cibles(y.iloc[idx_tr], mode, seuils).values

            classes_presentes_t = np.sort(np.unique(y_tr_g_raw[idx_t])).astype(int)
            if mode in ['binaire', 'multiclasse'] and len(classes_presentes_t) < 2:
                print(f"        ⚠️ [Pli {fold + 1}] Une seule classe ({classes_presentes_t}) dans idx_t (mode {mode}). Pli ignoré.")
                continue

            nb_classes_pli = 3
            y_tr_g = y_tr_g_raw.copy() # On garde toujours les labels bruts (0, 1, 2)

            if mode == 'multiclasse' and len(classes_presentes_t) < 3:
                print(f"        ℹ️ [Pli {fold + 1}] Seulement {len(classes_presentes_t)}/3 classes dans idx_t ({classes_presentes_t.tolist()}). Le modèle reste figé à 3 classes (géré par class_weight).")
                
            # 🟢 SCALING DE LA CIBLE EN MODE LINÉAIRE (Hybride)
            scaler_y = None
            if mode == 'lineaire':
                from sklearn.preprocessing import StandardScaler
                scaler_y = StandardScaler()
                scaler_y.fit(y_tr_g[idx_t].reshape(-1, 1))
                y_tr_g = scaler_y.transform(y_tr_g.reshape(-1, 1)).flatten()
        
            # 1. Traitement des ondes
            X_b_tr = X_brut[idx_tr].copy()
            # 2. Traitement Tabulaire (les NaN sont conservés pour ne pas biaiser XGBoost ni RobustScaler)
            X_t_tr = X_tab.iloc[idx_tr].copy()

            # 🟢 FIX SELECTKBEST : On filtre les colonnes constantes sur idx_t (en ignorant les NaN)
            masque_var_inner = X_t_tr.iloc[idx_t].std(skipna=True) > 1e-8
            X_t_tr = X_t_tr.loc[:, masque_var_inner]

            # 🟢 FIX INTER-SUJET : Forcer l'utilisation des variations pour l'Hybride
            X_t_tr = filtrer_colonnes_tabulaires(X_t_tr)
        
            X_train_inner = X_t_tr.iloc[idx_t]
            y_train_inner = appliquer_seuils_cibles(y_tr_sub, mode, seuils)
            
            # 🟢 SÉCURITÉ CLASSE UNIQUE & TRAÇABILITÉ MULTICLASSE
            classes_presentes_t = np.unique(y_tr_g[idx_t])
            if mode in ['binaire', 'multiclasse'] and len(classes_presentes_t) < 2:
                print(f"        ⚠️ [Pli {fold + 1}] Une seule classe ({classes_presentes_t}) dans idx_t (mode {mode}). Pli ignoré.")
                continue

            if mode in ['binaire', 'multiclasse']:
                from sklearn.preprocessing import LabelEncoder
                label_encoder = LabelEncoder()
                y_train_inner_xgb = label_encoder.fit_transform(y_tr_g[idx_t])
            else:
                y_train_inner_xgb = y_train_inner
        
            # 🟢 Évaluation des interactions via XGBoost SUR DONNÉES PROPRES (Anti-Fuite)
            prep_selector = Pipeline([
                ('scaler', RobustScaler()),
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))
            ])
            X_train_inner_clean = pd.DataFrame(prep_selector.fit_transform(X_train_inner), columns=X_train_inner.columns, index=X_train_inner.index)

            metrique_xgb = 'logloss' if mode == 'binaire' else 'mlogloss'
            xgb_eval = XGBRegressor(n_estimators=25, max_depth=4, tree_method="hist", random_state=42, n_jobs=-1) if mode == 'lineaire' else XGBClassifier(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=-1, eval_metric=metrique_xgb)
            
            if mode != 'lineaire':
                from sklearn.utils.class_weight import compute_sample_weight
                poids_eval = compute_sample_weight('balanced', y_train_inner_xgb)
                xgb_eval.fit(X_train_inner_clean, y_train_inner_xgb, sample_weight=poids_eval)
            else:
                xgb_eval.fit(X_train_inner_clean, y_train_inner_xgb)
            
            scores_dict = dict(zip(X_train_inner.columns, xgb_eval.feature_importances_))
            
            # 🟢 NOUVEAU : Construction des features forcées avec décorrélation des Is_Missing_ sur X_train_inner
            features_forcees = construire_features_forcees(X_train_inner, scores_dict=scores_dict)
        
            c_fnirs, c_phys = separer_familles_features(X_train_inner.columns)
        
            # 🟢 1. Récupérer toutes les features triées par importance
            features_candidates = list(set(c_fnirs + c_phys))
            features_triees = sorted(features_candidates, key=lambda k: scores_dict.get(k, 0), reverse=True)
            
            # 🟢 2. Filtre de Corrélation appliqué sur le set d'entraînement interne
            colonnes_propres = supprimer_features_fortement_correlees(X_train_inner_clean, features_triees) 
            
            # 🟢 3. On réinjecte les features forcées (Age, Sexe, Missing) de force
            colonnes_propres.extend([c for c in features_forcees if c in X_train_inner.columns and c not in colonnes_propres]) 
        
            # On applique le masque final à X_t_tr (Pas de X_tr ni X_te ici)
            X_t_tr = X_t_tr[colonnes_propres]
                
            use_selectkbest = True
            c_fnirs, c_phys = separer_familles_features(X_t_tr.columns)

            # 🟢 CORRECTION DOUBLONS : Identifier et retirer les features forcées
            colonnes_a_forcer = [c for c in features_forcees if c in X_t_tr.columns]
            c_fnirs = [c for c in c_fnirs if c not in colonnes_a_forcer]
            c_phys = [c for c in c_phys if c not in colonnes_a_forcer]

            # =========================================================================
            # 📍 APPLICATION STRICTE DES LIMITES (HYBRIDE STANDARD)
            # =========================================================================
            # 🟢 SÉCURITÉ : Tolère le cas où Limites_Features est explicitement None
            limites_config = meta_info.get("Limites_Features") or {}
            lim_f = limites_config.get("fNIRS")
            lim_p = limites_config.get("Physio")
            
            k_fnirs = min(lim_f, len(c_fnirs)) if lim_f is not None else len(c_fnirs)
            k_phys = min(lim_p, len(c_phys)) if lim_p is not None else len(c_phys)

            xgb_selector = (
                XGBRegressor(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=-1)
                if mode == 'lineaire'
                else XGBClassifier(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=-1, eval_metric=metrique_xgb)
            )

            transformers = []
            if len(c_fnirs) > 0 and k_fnirs > 0:
                pipe_fnirs = Pipeline([
                    ('scaler', RobustScaler()),
                    ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)),
                    # 🟢 CORRECTION : On clone l'estimateur pour isoler son état
                    ('sel', SelectFromModel(clone(xgb_selector), threshold=-np.inf, max_features=k_fnirs))
                ])
                transformers.append(('fnirs', pipe_fnirs, c_fnirs))
            if len(c_phys) > 0 and k_phys > 0:
                pipe_phys = Pipeline([
                    ('scaler', RobustScaler()),
                    ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)),
                    # 🟢 CORRECTION : On clone l'estimateur pour isoler son état
                    ('sel', SelectFromModel(clone(xgb_selector), threshold=-np.inf, max_features=k_phys))
                ])
                transformers.append(('phys', pipe_phys, c_phys))

            if colonnes_a_forcer:
                transformers.append(('forcees', 'passthrough', colonnes_a_forcer))
        
            # 🟢 CORRECTION TRANSFORMERS VIDE ET ERREUR STRINGS
            if not transformers:
                cols_num = [c for c in X_t_tr.columns if pd.api.types.is_numeric_dtype(X_t_tr[c])]
                # 🟢 CORRECTION : Remplacement de [X_t_tr.columns[0]] par list(X_t_tr.columns[:1])
                cols_fallback = cols_num if cols_num else list(X_t_tr.columns[:1])
                transformers.append(('fallback', 'passthrough', cols_fallback))
                
            prep = ColumnTransformer(transformers, remainder='drop')
            
            # 🟢 FIX : Suppression du RobustScaler global (évite la double normalisation),
            # mais maintien OBLIGATOIRE du SimpleImputer pour protéger le réseau de neurones des NaN.
            tab_pipeline = Pipeline([
                ('prep', prep),
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))
            ])

            # 🟢 IMPORTANT : Routage dynamique des poids vers le XGBoost du SelectFromModel
            # 🟢 La sélection de features fonctionne sans sample_weight (évite les crashs de ColumnTransformer)
            fit_params_hyb = {}
            tab_pipeline.fit(X_t_tr.iloc[idx_t], y_train_inner_xgb, **fit_params_hyb)
            X_t_tr_sc = tab_pipeline.transform(X_t_tr)
            
            n_tab_features = X_t_tr_sc.shape[1]
            
            cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
            kwargs = {'callbacks':cb, 'verbose':0}
            
            if mode != 'lineaire': 
                nb_c = 2 if mode == 'binaire' else nb_classes_pli
                classes_attendues = range(nb_c)
                array_classes = np.unique(y_tr_g[idx_t])
                
                if len(array_classes) > 1:
                    cw = compute_class_weight('balanced', classes=array_classes, y=y_tr_g[idx_t])
                    dict_cw = {int(k): float(v) for k, v in zip(array_classes, cw)}
                    for c in classes_attendues:
                        if int(c) not in dict_cw:
                            dict_cw[int(c)] = 1.0
                    kwargs['class_weight'] = dict_cw
                else:
                    kwargs['class_weight'] = {int(c): 1.0 for c in classes_attendues}
            
            if meta_info.get("Optimiser_DL", False):
                import random
                rng = random.Random(42 + fold) # 🟢 Fix initialisation
                meilleur_val_loss = float('inf')
                param_grid = {
                    'lr': [1e-4, 5e-4, 1e-3], 'dropout_rate': [0.3, 0.4, 0.5],
                    'filters': [32, 64, 128], 'lstm_units': [32, 64, 128],
                    'nb_lstm': [1, 2],
                    'dense_units': [32, 64, 128], 'kernel_size': [3, 5, 7],
                    'batch_size': [16, 32], 'epochs': [30, 50, 70]
                }
                
                w_base = None
                params_dl = None
                for it in range(5): 
                    p = {k: rng.choice(v) for k, v in param_grid.items()}
                    bs = p.pop('batch_size')
                    ep = p.pop('epochs')
                    
                    mod_temp = constr_hybride(X_brut.shape[1], X_brut.shape[2], n_tab_features, mode, nb_classes=nb_classes_pli, **p)
                    
                    # 🟢 FIX CPU + BATCHING (Train ET Validation, sans .cache())
                    with tf.device('/CPU:0'):
                        train_dataset_rs = tf.data.Dataset.from_tensor_slices(
                            ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_tr_g[idx_t])
                        ).batch(bs).prefetch(tf.data.AUTOTUNE)

                        val_dataset_rs = tf.data.Dataset.from_tensor_slices(
                            ((X_b_tr[idx_v], X_t_tr_sc[idx_v]), y_tr_g[idx_v])
                        ).batch(bs).prefetch(tf.data.AUTOTUNE)

                    # 🟢 ACCÉLÉRATION : EarlyStopping adapté pour la recherche
                    early_stop_rs = tf.keras.callbacks.EarlyStopping(
                        monitor='val_loss', # Le dictionnaire kwargs doit contenir des données de validation
                        patience=3, 
                        restore_best_weights=True
                    )
                    kwargs_rs = {k: v for k, v in kwargs.items() if k != 'callbacks'}
                    
                    
                    hist = mod_temp.fit(
                        train_dataset_rs,
                        validation_data=val_dataset_rs,
                        epochs=ep,
                        callbacks=[early_stop_rs],
                        **kwargs_rs
                    )
                    
                    if w_base is None:
                        w_base = mod_temp.get_weights()
                        p['batch_size'] = bs
                        p['epochs'] = ep
                        params_dl = p

                    # Récupération sécurisée de val_loss (au cas où 'val_loss' manquerait)
                    loss_key = 'val_loss' if 'val_loss' in hist.history else 'loss'
                    val_loss = min(hist.history[loss_key])
                    
                    if val_loss < meilleur_val_loss:
                        meilleur_val_loss = val_loss
                        w_base = mod_temp.get_weights() # Stockage en RAM classique
                        p['batch_size'] = bs
                        p['epochs'] = ep
                        params_dl = p

                    # 🟢 PURGE EXPLICITE DU GRAPHE ET DES TENSEURS CACHÉS
                    del mod_temp, hist, train_dataset_rs, val_dataset_rs
                    gc.collect()
                    K.clear_session()
                        
                # 🟢 FIX : Reconstruction du modèle global optimal
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                mod_g = constr_hybride(X_brut.shape[1], X_brut.shape[2], n_tab_features, mode, nb_classes=nb_classes_pli, **p_arch)
                mod_g.set_weights(w_base)
                
            else:

                params_dl = {'epochs': 50, 'batch_size': 16} 
                mod_g = constr_hybride(X_brut.shape[1], X_brut.shape[2], n_tab_features, mode, nb_classes=nb_classes_pli)
                
            
                # 🟢 FIX CPU + BATCHING (Train ET Validation, sans .cache())
                with tf.device('/CPU:0'):
                    train_dataset = tf.data.Dataset.from_tensor_slices(
                        ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_tr_g[idx_t])
                    ).batch(params_dl['batch_size']).prefetch(tf.data.AUTOTUNE)

                    val_dataset = tf.data.Dataset.from_tensor_slices(
                        ((X_b_tr[idx_v], X_t_tr_sc[idx_v]), y_tr_g[idx_v])
                    ).batch(params_dl['batch_size']).prefetch(tf.data.AUTOTUNE)
                
                # 🟢 2. Pipeline de données : Le CPU prépare pendant que le GPU calcule
                train_dataset = train_dataset.cache().prefetch(tf.data.AUTOTUNE)
                
                # 🟢 3. Early Stopping : On arrête si ça ne s'améliore plus pendant 5 époques de suite
                early_stop = tf.keras.callbacks.EarlyStopping(
                    monitor='loss', 
                    patience=5,          # Nombre d'époques à attendre avant d'arrêter
                    restore_best_weights=True # Garde les meilleurs poids, pas les derniers
                )
                

                # Lancement de l'entraînement avec le frein d'urgence activé
                mod_g.fit(
                    train_dataset,
                    validation_data=val_dataset,
                    epochs=params_dl['epochs'],
                    **kwargs
                )
                w_base = mod_g.get_weights()
                del train_dataset, val_dataset
                
            # --- Comptage des features retenues ---
            nb_f_fold, nb_p_fold = 0, 0
            features_du_pli = [] # 🟢 NOUVEAU : On trace les noms
            
            if etat is not None:
                nb_f_fold = etat.get("nb_fnirs_sel", 0)
                nb_p_fold = etat.get("nb_physio_sel", 0)
                features_du_pli = etat.get("features_sel", [])
            elif use_selectkbest:
                try: 
                    masque_f = tab_pipeline.named_steps['prep'].named_transformers_['fnirs'].named_steps['sel'].get_support()
                    nb_f_fold = sum(masque_f)
                    features_du_pli.extend([c_fnirs[i] for i, m in enumerate(masque_f) if m])
                except: pass
                try: 
                    masque_p = tab_pipeline.named_steps['prep'].named_transformers_['phys'].named_steps['sel'].get_support()
                    nb_p_fold = sum(masque_p)
                    features_du_pli.extend([c_phys[i] for i, m in enumerate(masque_p) if m])
                except: pass
                if colonnes_a_forcer:
                    features_du_pli.extend(colonnes_a_forcer)
                    
            historique_features_plis.append((nb_f_fold, nb_p_fold, features_du_pli))

            # Puis on reprend l'enregistrement du cache si nécessaire
            if etat is None:
                sauver_cache_global(chemin_cache, {
                    "seuils": seuils, "scaler_y": scaler_y, "w_base": w_base,
                    "tab_pipeline": tab_pipeline, "colonnes_tab": list(X_t_tr.columns),
                    "n_tab_features": int(n_tab_features), 
                    "nb_classes_pli": nb_classes_pli, 
                    "nb_fnirs_sel": int(nb_f_fold), "nb_physio_sel": int(nb_p_fold), 
                    "features_sel": features_du_pli, # 🟢 NOUVEAU
                    "params_dl": params_dl
                })
        
        # =========================================================================
        # ⚡ OPTIMISATION MASSIVE : ZÉRO-SHOT (Batch Prediction globale)
        # =========================================================================
        if nb_calib == 0:
            print("        ⚡ OPTIMISATION ZÉRO-SHOT : Prédiction globale ultra-rapide...")
            mask_test_global = np.zeros(len(y), dtype=bool)
            for s in np.unique(groupes.iloc[idx_te]):
                b_s = blocs[(groupes == s)]
                vrais_b = np.sort(np.unique(b_s[b_s > 0]))
                if len(vrais_b) > 0: 
                    mask_test_global[(groupes == s) & np.isin(blocs, vrais_b)] = True
            
            idx_te_clean = np.intersect1d(idx_te, np.where(mask_test_global)[0])
            if len(idx_te_clean) > 0:
                X_b_te = X_brut[idx_te_clean]
                X_t_te = X_tab.iloc[idx_te_clean].reindex(columns=X_t_tr.columns, fill_value=np.nan)
                X_t_te_sc = tab_pipeline.transform(X_t_te)
                
                # 🟢 FIX GPU OOM : Batching manuel pour l'Hybride
                preds_list = []
                taille_batch = params_dl.get('batch_size', 32)
                for b_start in range(0, len(X_b_te), taille_batch):
                    b_end = b_start + taille_batch
                    preds_list.extend(mod_g([X_b_te[b_start:b_end], X_t_te_sc[b_start:b_end]], training=False).numpy())
                preds = np.array(preds_list)

                if mode == 'lineaire': preds = scaler_y.inverse_transform(preds.reshape(-1, 1))
                
                if mode == 'binaire':
                    y_prob.extend(preds.flatten().tolist())
                    y_pred.extend((preds.flatten() > 0.5).astype(int).tolist())
                elif mode == 'multiclasse':
                    y_pred.extend(np.argmax(preds, axis=1).tolist())
                    y_prob.extend([0.0] * len(preds))
                else:
                    y_pred.extend(preds.flatten().tolist())
                    y_prob.extend([0.0] * len(preds))
                    
                y_s_te = appliquer_seuils_cibles(y.iloc[idx_te_clean], mode, seuils).values
                y_vrai.extend(y_s_te.tolist())
                t_sujet.extend(groupes.iloc[idx_te_clean].tolist())
                t_bloc.extend(blocs.iloc[idx_te_clean].tolist())

            del mod_g, w_base
            K.clear_session()
            gc.collect()
            continue # Saute la boucle par sujet, on passe au pli suivant !
            
        # =========================================================================
        # 🎯 MODE FEW-SHOT : CALIBRATION PAR SUJET
        # =========================================================================
        modele_recompile = False
        for i, sujet in enumerate(np.unique(groupes.iloc[idx_te])):
            try:

                idx_s = np.where(groupes == sujet)[0]

                # 🟢 Copie brute et réalignement des colonnes (tab_pipeline s'occupe du RobustScaler puis de l'imputation 0.0)
                X_b_s, X_t_s_raw = X_brut[idx_s].copy(), X_tab.iloc[idx_s].copy()
                X_t_s = X_t_s_raw.reindex(columns=X_t_tr.columns, fill_value=np.nan)
                
                b_s = blocs.iloc[idx_s].values
                y_s = appliquer_seuils_cibles(y.iloc[idx_s], mode, seuils).values
                
                if mode == 'lineaire':
                    y_s_scaled = scaler_y.transform(y_s.reshape(-1, 1)).flatten()
                else:
                    y_s_scaled = y_s
                    
                vrais_blocs = np.sort(np.unique(b_s[b_s > 0]))
                if len(vrais_blocs) <= nb_calib: continue
                
                b_cal = vrais_blocs[:nb_calib] if nb_calib > 0 else []
                b_ev = vrais_blocs[nb_calib:]
                
                if 0 in b_s and nb_calib > 0:
                    b_cal = np.insert(b_cal, 0, 0)
                    
                idx_ev = np.where(np.isin(b_s, b_ev))[0]
                idx_cal = np.where(np.isin(b_s, b_cal))[0]
                
                if len(idx_ev) == 0: continue

                X_t_s_sc = tab_pipeline.transform(X_t_s)
                    
                mod_g.set_weights(w_base)

                # 🟢 GEL DES COUCHES & COMPILATION (Exécuté 1 seule fois au 1er sujet valide du pli)
                # Le tronc temporel (Conv1D + LSTM) reste 100% gelé.
                if not modele_recompile:
                    couches_denses = [l for l in mod_g.layers if isinstance(l, Dense)]
                    denses_a_degeler = set(couches_denses[-2:])

                    for layer in mod_g.layers:
                        # 🟢 Dégel de la couche dense finale, de ln_tab ET des couches LayerNormalization
                        if layer in denses_a_degeler or layer.name == 'ln_tab' or isinstance(layer, LayerNormalization):
                            layer.trainable = True
                        else:
                            layer.trainable = False

                    if mode == 'lineaire':
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss=tf.keras.losses.Huber())
                    elif mode == 'binaire':
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss='binary_crossentropy')
                    else:
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss='sparse_categorical_crossentropy')
                    modele_recompile = True

                                
                if len(idx_cal) > 0: 
                    taille_batch = min(16, max(1, len(idx_cal)))
                    
                    # 🟢 CORRECTION : Callback
                    cb_calib = [EarlyStopping(monitor='loss', patience=3, min_delta=0.001, restore_best_weights=True)]
                    
                    if meta_info.get("Optimiser_DL", False):
                        meilleur_loss_calib = float('inf')
                        meilleurs_poids_sujet = None
                        for lr_test in [1e-4, 5e-4, 1e-3]:
                            mod_g.set_weights(w_base)
                            mod_g.optimizer.learning_rate.assign(lr_test)
                            
                            if hasattr(mod_g.optimizer, 'variables'):
                                vars_opt = mod_g.optimizer.variables() if callable(mod_g.optimizer.variables) else mod_g.optimizer.variables
                                for var in vars_opt:
                                    var.assign(tf.zeros_like(var))
                            if hasattr(mod_g.optimizer, 'iterations'):
                                mod_g.optimizer.iterations.assign(0)

                            hist = mod_g.fit([X_b_s[idx_cal], X_t_s_sc[idx_cal]], y_s_scaled[idx_cal], epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                            loss_calib = min(hist.history['loss'])

                            if loss_calib < meilleur_loss_calib:
                                meilleur_loss_calib = loss_calib
                                meilleurs_poids_sujet = mod_g.get_weights()

                            # 🟢 SUPPRESSION DE L'HISTORIQUE LOCAL POUR LIBÉRER LA VRAM
                            del hist
                            gc.collect()

                        mod_g.set_weights(meilleurs_poids_sujet)
                    else:
                        # 🟢 Purge pour l'exécution unique si Optimiser_DL est désactivé
                        if hasattr(mod_g.optimizer, 'variables'):
                            vars_opt = mod_g.optimizer.variables() if callable(mod_g.optimizer.variables) else mod_g.optimizer.variables
                            for var in vars_opt:
                                var.assign(tf.zeros_like(var))
                        if hasattr(mod_g.optimizer, 'iterations'):
                            mod_g.optimizer.iterations.assign(0)
                        if hasattr(mod_g.optimizer, 'learning_rate'):
                            mod_g.optimizer.learning_rate.assign(5e-4)
                        mod_g.fit([X_b_s[idx_cal], X_t_s_sc[idx_cal]], y_s_scaled[idx_cal], epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                    
                preds = mod_g([X_b_s[idx_ev], X_t_s_sc[idx_ev]], training=False).numpy()
                
                # 🟢 FIX ROBUSTESSE (Buffers locaux) : Transaction atomique pour éviter le désalignement
                if mode == 'lineaire':
                    preds = scaler_y.inverse_transform(preds.reshape(-1, 1))

                if mode == 'binaire':
                    local_prob = preds.flatten().tolist()
                    local_pred = (preds.flatten() > 0.5).astype(int).tolist()
                elif mode == 'multiclasse': 
                    local_pred = np.argmax(preds, axis=1).tolist()
                    local_prob = [0.0] * len(preds)
                else: 
                    local_pred = preds.flatten().tolist()
                    local_prob = [0.0] * len(preds)
                    
                local_vrai = y_s[idx_ev].tolist()
                local_sujet = [sujet] * len(idx_ev)
                local_bloc = b_s[idx_ev].tolist()
                
                # 🟢 TRANSACTION ATOMIQUE : On applique tout uniquement si tout a réussi
                y_prob.extend(local_prob)
                y_pred.extend(local_pred)
                y_vrai.extend(local_vrai)
                t_sujet.extend(local_sujet)
                t_bloc.extend(local_bloc)
                
            except Exception as e:
                print(f"        [Erreur Sujet] Échec DL Hybride pour le sujet {sujet} : {e}")
                continue

        del mod_g, w_base
        X_b_tr = X_t_tr = X_t_tr_sc = y_tr_g = None
        K.clear_session()
        gc.collect()
            
    if historique_features_plis:
        meta_info["fNIRS_Sélectionnés"] = round(np.mean([x[0] for x in historique_features_plis]), 1)
        meta_info["Physio_Sélectionnés"] = round(np.mean([x[1] for x in historique_features_plis]), 1)
        
        # 🟢 NOUVEAU : Création de l'historique détaillé (Pli par Pli) pour le modèle Hybride
        import json
        dico_features_plis = {f"Pli_{i+1}": ", ".join(feats) for i, (_, _, feats) in enumerate(historique_features_plis)}
        # Utilisez meta_info_base pour le MTL, ou meta_info pour le modèle classique
        meta_info["Historique_SelectKBest_Detaillé"] = json.dumps(dico_features_plis, ensure_ascii=False)
        
        # 🟢 NOUVEAU : Agrégation et extraction du Top 10
        from collections import Counter
        toutes_les_features_vues = []
        for _, _, feats in historique_features_plis:
            toutes_les_features_vues.extend(feats)
            
        if toutes_les_features_vues:
            compteur = Counter(toutes_les_features_vues)
            nb_plis = len(historique_features_plis)
            top_stables = [f"{feat} ({int(occ/nb_plis*100)}%)" for feat, occ in compteur.most_common(10)]
            meta_info["Top_10_Features_Stables"] = " | ".join(top_stables)
        else:
            meta_info["Top_10_Features_Stables"] = "N/A"
        
    meta_info["_sujets"] = t_sujet; meta_info["_blocs"] = t_bloc

    return calculer_metriques(y_vrai, y_pred, y_prob, mode, meta_info)

def executer_hybride_multitask(X_brut, X_tab, y_df, groupes, blocs, mode, meta_info_base):
    """Évalue le modèle hybride multi-tâches sur Confiance, SoA et TiA.

    Sélectionne les features tabulaires via forêts aléatoires multi-cibles,
    entraîne ``HomoscedasticMTLModel`` avec pondération par incertitude, puis
    retourne les métriques détaillées pour chacune des trois cibles.

    Args:
        X_brut (np.ndarray): Tenseur 3D des signaux bruts.
        X_tab (pd.DataFrame): Matrice des variables tabulaires.
        y_df (pd.DataFrame): DataFrame contenant ``Score_Confiance``,
            ``Score_SoA`` et ``Score_TiA``.
        groupes (pd.Series): Identifiants de participants.
        blocs (pd.Series): Numéros de blocs par observation.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        meta_info_base (dict): Configuration de base (enrichie avec les
            statistiques de sélection de features).

    Returns:
        list[Any]: Liste des résultats de ``calculer_metriques`` pour chaque
            cible (ou ``[]`` si le nombre de sujets est insuffisant).
    """
    noms_cibles = ['Score_Confiance', 'Score_SoA', 'Score_TiA']
    cles_sorties = ['out_conf', 'out_soa', 'out_tia']
    
    y_vrais, y_preds, y_probs = {c: [] for c in noms_cibles}, {c: [] for c in noms_cibles}, {c: [] for c in noms_cibles}
    t_sujet, t_bloc = [], []
    historique_features_plis = []  # 🟢 AJOUT
    
    nb_calib = meta_info_base["Nb_Blocs_Calibration"]
    # Boucle EXTERNE : Garantit que 100% des sujets sont testés 1 seule fois
    n_splits_outer = min(5, groupes.nunique())
    if n_splits_outer < 2:
        print("      ⚠️ [Alerte] Pas assez de sujets pour la validation croisée. Analyse ignorée.")
        return []
    gkf_outer = GroupKFold(n_splits=n_splits_outer)
    print("      > Entraînement Deep Learning Hybride MULTI-TASK (GroupKFold = 5)...")
    
    # 🟢 FIX : Remplacement de 'y' par 'y_df'
    empreinte_cache = _empreinte_donnees(X_brut, X_tab, y_df, groupes, blocs) if data_utils.UTILISER_CACHE_MODELES_GLOBAUX else ""
    for fold, (idx_tr, idx_te) in enumerate(gkf_outer.split(X_brut, y_df, groups=groupes)):
        print(f"        - Calcul du Pli {fold + 1}/5...")
        
        # 🟢 CORRECTION : Génération d'un split interne valide simultanément pour les 3 cibles
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=10, test_size=0.2, random_state=42 + fold)
        meilleur_split = None
        
        for cand_t, cand_v in gss.split(X_brut[idx_tr], groups=groupes.iloc[idx_tr]):
            split_valide = True
            if mode in ['binaire', 'multiclasse']:
                for cible in noms_cibles:
                    y_sub = y_df[cible].iloc[idx_tr].iloc[cand_t]
                    # Estimation rapide des classes présentes pour ce split
                    seuils_tmp = obtenir_seuils_cibles(y_sub, mode, meta_info=meta_info_base)
                    classes_t = np.unique(appliquer_seuils_cibles(y_sub, mode, seuils_tmp))
                    if len(classes_t) < 2:
                        split_valide = False
                        break
            if split_valide:
                meilleur_split = (cand_t, cand_v)
                break
                
        if meilleur_split is None:
            print(f"        ⚠️ [Pli {fold + 1}] Impossible de trouver un split contenant >= 2 classes pour toutes les cibles. Pli ignoré.")
            continue
            
        idx_t, idx_v = meilleur_split
        
        chemin_cache = _chemin_cache_global("mtl", meta_info_base, mode, fold, empreinte_cache)
        etat = charger_cache_global(chemin_cache)
        if etat is not None:
            try:
                seuils, scalers_mtl, w_base = etat["seuils"], etat["scalers_mtl"], etat["w_base"]
                tab_pipeline = etat["tab_pipeline"]
                X_t_tr = pd.DataFrame(columns=etat["colonnes_tab"])
                n_tab_features = etat["n_tab_features"]
                params_dl = etat.get("params_dl", {'epochs': 50, 'batch_size': 16})
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                
                mod_g = constr_hybride_multitask(X_brut.shape[1], X_brut.shape[2], n_tab_features, mode, **p_arch)
                mod_g.set_weights(w_base)
                X_b_tr = X_t_tr_sc = None
                
                # 🟢 CORRECTION : On extrait les features sauvegardées dans le cache !
                nb_f_fold = etat.get("nb_fnirs_sel", 0)
                nb_p_fold = etat.get("nb_physio_sel", 0)
                features_du_pli = etat.get("features_sel", [])
                historique_features_plis.append((nb_f_fold, nb_p_fold, features_du_pli))
                
                print("        ♻️  Modèle global MTL du pli réutilisé (cache disque)")
            except Exception as e_cache:
                etat = None
        if etat is None:
            seuils, y_tr_g_dict, y_v_dict, y_t_dict = {}, {}, {}, {}
        
            # 🟢 SCALING MTL INDÉPENDANT PAR CIBLE
            scalers_mtl = {}
            if mode == 'lineaire':
                from sklearn.preprocessing import StandardScaler
            
            for i, cible in enumerate(noms_cibles):
                y_tr_sub = y_df[cible].iloc[idx_tr].iloc[idx_t]
                meta_tmp = meta_info_base.copy()
                meta_tmp["Nom_Questionnaire_Brut"] = cible
                seuils[cible] = obtenir_seuils_cibles(y_tr_sub, mode, meta_info=meta_tmp, y_fallback=None)
                y_tr_g_full = appliquer_seuils_cibles(y_df[cible].iloc[idx_tr], mode, seuils[cible]).values.astype(np.float32)
                
                # 🟢 FIX POINT D (MTL) : Si une classe existe dans idx_v mais pas dans idx_t,
                # on rabat idx_v sur la classe présente dans idx_t la plus proche pour éviter que val_loss n'explose
                if mode in ['binaire', 'multiclasse']:
                    classes_t = np.unique(y_tr_g_full[idx_t])
                    if len(classes_t) >= 2:
                        y_v_clean = np.array([
                            val if val in classes_t else classes_t[np.argmin(np.abs(classes_t - val))]
                            for val in y_tr_g_full[idx_v]
                        ], dtype=np.float32)
                    else:
                        y_v_clean = y_tr_g_full[idx_v]
                
                if mode == 'lineaire':
                    scalers_mtl[cles_sorties[i]] = StandardScaler()
                    scalers_mtl[cles_sorties[i]].fit(y_tr_g_full[idx_t].reshape(-1, 1))
                    y_tr_g_full = scalers_mtl[cles_sorties[i]].transform(y_tr_g_full.reshape(-1, 1)).flatten()
                    y_v_clean = y_tr_g_full[idx_v]
                
                y_tr_g_dict[cles_sorties[i]] = y_tr_g_full
                y_v_dict[cles_sorties[i]] = y_v_clean
                y_t_dict[cles_sorties[i]] = y_tr_g_full[idx_t]
            
            X_b_tr = X_brut[idx_tr].copy()
            
            # 2. Traitement Tabulaire (sans écraser les NaN par 0.0 avant le RobustScaler)
            X_t_tr = X_tab.iloc[idx_tr].copy()

            # 🟢 Filtrage de la variance strictement sur idx_t (en ignorant les NaN)
            masque_var_inner = X_t_tr.iloc[idx_t].std(skipna=True) > 1e-8
            X_t_tr = X_t_tr.loc[:, masque_var_inner]

            # 🟢 FIX INTER-SUJET : Forcer l'utilisation des variations pour le MTL
            X_t_tr = filtrer_colonnes_tabulaires(X_t_tr)

            X_train_inner = X_t_tr.iloc[idx_t]
            Y_mtl_inner = np.column_stack([y_t_dict['out_conf'], y_t_dict['out_soa'], y_t_dict['out_tia']])

            if mode in ['binaire', 'multiclasse']:
                if any(len(np.unique(Y_mtl_inner[:, col])) < 2 for col in range(Y_mtl_inner.shape[1])):
                    print(f"        ⚠️ [Pli {fold + 1}] Une seule classe sur au moins une cible MTL dans idx_t. Pli ignoré.")
                    continue

            c_fnirs, c_phys = separer_familles_features(X_train_inner.columns)

            # 🟢 Évaluation des interactions SUR DONNÉES PROPRES (Anti-Fuite)
            prep_selector = Pipeline([
                ('scaler', RobustScaler()),
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))
            ])
            X_train_inner_rf = pd.DataFrame(prep_selector.fit_transform(X_train_inner), columns=X_train_inner.columns, index=X_train_inner.index)
            
            rf_eval = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42, n_jobs=-1) if mode == 'lineaire' else RandomForestClassifier(n_estimators=50, max_depth=4, class_weight='balanced', random_state=42, n_jobs=-1)

            features_a_garder = set()
            scores_max = {c: 0.0 for c in X_train_inner.columns}

            for col_cible in range(Y_mtl_inner.shape[1]):
                rf_eval.fit(X_train_inner_rf, Y_mtl_inner[:, col_cible])
                importances_cible = dict(zip(X_train_inner.columns, rf_eval.feature_importances_))
                
                for k, v in importances_cible.items():
                    scores_max[k] = max(scores_max[k], v) # Garde le meilleur potentiel de la feature
                    
                fnirs_t = sorted(c_fnirs, key=lambda k: importances_cible[k], reverse=True)
                phys_t = sorted(c_phys, key=lambda k: importances_cible[k], reverse=True)
                
                # Injection des top features expertes de la cible en cours
                features_a_garder.update(fnirs_t)
                features_a_garder.update(phys_t)

            features_forcees = construire_features_forcees(X_train_inner, scores_dict=scores_max)
            features_a_garder.update(features_forcees)

            features_a_filtrer = list(features_a_garder - set(features_forcees))
            features_triees = sorted(features_a_filtrer, key=lambda k: scores_max.get(k, 0), reverse=True)
            
            # 🟢 Restauration du filtre de corrélation (SUR LES DONNÉES PROPRES X_train_inner_rf)
            colonnes_propres = supprimer_features_fortement_correlees(X_train_inner_rf, features_triees)
            
            # On réinjecte les features forcées de force
            colonnes_propres.extend([c for c in features_forcees if c in X_train_inner.columns and c not in colonnes_propres])
        
            # On applique le masque final
            X_t_tr = X_t_tr[colonnes_propres]
        
            use_selectkbest = True
            c_fnirs, c_phys = separer_familles_features(X_t_tr.columns)

            # 🟢 CORRECTION DOUBLONS : Identifier et retirer les features forcées
            colonnes_a_forcer = [c for c in features_forcees if c in X_t_tr.columns]
            c_fnirs = [c for c in c_fnirs if c not in colonnes_a_forcer]
            c_phys = [c for c in c_phys if c not in colonnes_a_forcer]
            
            # =========================================================================
            # 📍 APPLICATION STRICTE DES LIMITES (HYBRIDE MTL)
            # =========================================================================
            lim_f = meta_info_base.get("Limites_Features", {}).get("fNIRS")
            lim_p = meta_info_base.get("Limites_Features", {}).get("Physio")
            
            k_fnirs = min(lim_f, len(c_fnirs)) if lim_f is not None else len(c_fnirs)
            k_phys = min(lim_p, len(c_phys)) if lim_p is not None else len(c_phys)

            transformers = []
            
            # 🟢 Utilisation de RandomForest (supporte nativement le Multi-Output 2D de Y_mtl et class_weight='balanced')
            rf_selector = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42, n_jobs=-1) if mode == 'lineaire' else RandomForestClassifier(n_estimators=50, max_depth=4, class_weight='balanced', random_state=42, n_jobs=-1)

            if len(c_fnirs) > 0 and k_fnirs > 0:
                pipe_fnirs = Pipeline([
                    ('scaler', RobustScaler()),
                    ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)),
                    # 🟢 CORRECTION : On clone l'estimateur pour isoler son état
                    ('sel', SelectFromModel(clone(rf_selector), threshold=-np.inf, max_features=k_fnirs))
                ])
                transformers.append(('fnirs', pipe_fnirs, c_fnirs))
            if len(c_phys) > 0 and k_phys > 0:
                pipe_phys = Pipeline([
                    ('scaler', RobustScaler()),
                    ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)),
                    # 🟢 CORRECTION : On clone l'estimateur pour isoler son état
                    ('sel', SelectFromModel(clone(rf_selector), threshold=-np.inf, max_features=k_phys))
                ])
                transformers.append(('phys', pipe_phys, c_phys))           
            
            # 🟢 CORRECTION : On force la conservation explicite de l'âge, du sexe et des features JSON
            if colonnes_a_forcer:
                transformers.append(('forcees', 'passthrough', colonnes_a_forcer))
            
            # 🟢 CORRECTION TRANSFORMERS VIDE ET ERREUR STRINGS
            if not transformers:
                # S'assurer de ne passer que des colonnes numériques si on fallback
                cols_num = [c for c in X_t_tr.columns if pd.api.types.is_numeric_dtype(X_t_tr[c])]
                # 🟢 CORRECTION : Remplacement de [X_t_tr.columns[0]] par list(X_t_tr.columns[:1])
                cols_fallback = cols_num if cols_num else list(X_t_tr.columns[:1])
                transformers.append(('fallback', 'passthrough', cols_fallback))
                
            prep = ColumnTransformer(transformers, remainder='drop')
                        
            # 🟢 FIX : Suppression du RobustScaler global (évite la double normalisation),
            # mais maintien OBLIGATOIRE du SimpleImputer pour protéger le réseau de neurones des NaN.
            tab_pipeline = Pipeline([
                ('prep', prep),
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))
            ])
        
            # 2. Empilement des 3 cibles et Fit global
            Y_mtl = np.column_stack([y_t_dict['out_conf'], y_t_dict['out_soa'], y_t_dict['out_tia']])
            tab_pipeline.fit(X_t_tr.iloc[idx_t], Y_mtl) 
        
            X_t_tr_sc = tab_pipeline.transform(X_t_tr)
            
            cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
            kwargs_fit = {'callbacks':cb, 'verbose':0}
            
            # 🟢 CORRECTION KERAS 3 MTL : sample_weight par sortie (compatible tf.data.Dataset)
            sample_weight_dict = None
            if mode != 'lineaire':
                sample_weight_dict = {}
                nb_c = 2 if mode == 'binaire' else 3
                for i, cible in enumerate(noms_cibles):
                    cle_sortie = cles_sorties[i]
                    y_vals = np.ravel(y_t_dict[cle_sortie])
                    array_classes = np.unique(y_vals)

                    if len(array_classes) > 1:
                        cw = compute_class_weight('balanced', classes=array_classes, y=y_vals)
                        dict_cw = {int(k): float(v) for k, v in zip(array_classes, cw)}
                        for c in range(nb_c):
                            dict_cw.setdefault(int(c), 1.0)
                        sample_weight_dict[cle_sortie] = np.array(
                            [dict_cw[int(y)] for y in y_vals], dtype=np.float32
                        )
                    else:
                        sample_weight_dict[cle_sortie] = np.ones(len(y_vals), dtype=np.float32)

            
            if meta_info_base.get("Optimiser_DL", False):
                import random
                rng = random.Random(42 + fold) # 🟢 Fix initialisation
                meilleur_val_loss = float('inf')
                
                param_grid = {
                    'lr': [1e-4, 5e-4, 1e-3], 'dropout_rate': [0.3, 0.4, 0.5],
                    'filters': [32, 64, 128], 'lstm_units': [32, 64, 128],
                    'nb_lstm': [1, 2],
                    'dense_units': [32, 64, 128], 'kernel_size': [3, 5, 7],
                    'batch_size': [16, 32], 'epochs': [30, 50, 70]
                }
                
                for it in range(5):
                    p = {k: rng.choice(v) for k, v in param_grid.items()}
                    bs = p.pop('batch_size')
                    ep = p.pop('epochs')
                    
                    mod_temp = constr_hybride_multitask(X_brut.shape[1], X_brut.shape[2], X_t_tr_sc.shape[1], mode, **p)

                    # 🟢 FIX GPU OOM MTL : Train ET Validation créés sur CPU, sans .cache()
                    with tf.device('/CPU:0'):
                        if sample_weight_dict is not None:
                            train_dataset_rs = tf.data.Dataset.from_tensor_slices(
                                ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_t_dict, sample_weight_dict)
                            ).batch(bs).prefetch(tf.data.AUTOTUNE)
                        else:
                            train_dataset_rs = tf.data.Dataset.from_tensor_slices(
                                ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_t_dict)
                            ).batch(bs).prefetch(tf.data.AUTOTUNE)
                            
                        val_dataset_rs = tf.data.Dataset.from_tensor_slices(
                            ((X_b_tr[idx_v], X_t_tr_sc[idx_v]), y_v_dict)
                        ).batch(bs).prefetch(tf.data.AUTOTUNE)

                    hist = mod_temp.fit(
                        train_dataset_rs,
                        validation_data=val_dataset_rs,
                        epochs=ep,
                        **kwargs_fit
                    )
                    
                    val_loss = min(hist.history['val_loss'])
                    if val_loss < meilleur_val_loss:
                        meilleur_val_loss = val_loss
                        w_base = mod_temp.get_weights()
                        p['batch_size'] = bs
                        p['epochs'] = ep
                        params_dl = p

                    # 🟢 PURGE EXPLICITE DU GRAPHE ET DES TENSEURS CACHÉS
                    del mod_temp, hist, train_dataset_rs, val_dataset_rs
                    gc.collect()
                    K.clear_session()
                
                # 🟢 FIX : Reconstruction du modèle global optimal
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                mod_g = constr_hybride_multitask(X_brut.shape[1], X_brut.shape[2], X_t_tr_sc.shape[1], mode, **p_arch)
                mod_g.set_weights(w_base)
                
            else:
                # 🟢 Fallback classique
                params_dl = {'dropout_rate': 0.4, 'epochs': 50, 'batch_size': 16}
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                mod_g = constr_hybride_multitask(X_brut.shape[1], X_brut.shape[2], X_t_tr_sc.shape[1], mode, **p_arch)
                
                # 🟢 FIX GPU OOM MTL : Train ET Validation créés sur CPU, sans .cache()
                with tf.device('/CPU:0'):
                    if sample_weight_dict is not None:
                        train_dataset_mtl = tf.data.Dataset.from_tensor_slices(
                            ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_t_dict, sample_weight_dict)
                        ).batch(params_dl['batch_size']).prefetch(tf.data.AUTOTUNE)
                    else:
                        train_dataset_mtl = tf.data.Dataset.from_tensor_slices(
                            ((X_b_tr[idx_t], X_t_tr_sc[idx_t]), y_t_dict)
                        ).batch(params_dl['batch_size']).prefetch(tf.data.AUTOTUNE)

                    val_dataset_mtl = tf.data.Dataset.from_tensor_slices(
                        ((X_b_tr[idx_v], X_t_tr_sc[idx_v]), y_v_dict)
                    ).batch(params_dl['batch_size']).prefetch(tf.data.AUTOTUNE)
                
                mod_g.fit(
                    train_dataset_mtl,
                    validation_data=val_dataset_mtl,
                    epochs=params_dl['epochs'],
                    **kwargs_fit
                )
                w_base = mod_g.get_weights()
                del train_dataset_mtl, val_dataset_mtl

            # --- Comptage des features retenues (MTL) ---
            nb_f_fold, nb_p_fold = 0, 0
            features_du_pli = [] # 🟢 NOUVEAU
            
            if etat is not None:
                nb_f_fold = etat.get("nb_fnirs_sel", 0)
                nb_p_fold = etat.get("nb_physio_sel", 0)
                features_du_pli = etat.get("features_sel", [])
            elif use_selectkbest:
                try: 
                    masque_f = tab_pipeline.named_steps['prep'].named_transformers_['fnirs'].named_steps['sel'].get_support()
                    nb_f_fold = sum(masque_f)
                    features_du_pli.extend([c_fnirs[i] for i, m in enumerate(masque_f) if m])
                except: pass
                try: 
                    masque_p = tab_pipeline.named_steps['prep'].named_transformers_['phys'].named_steps['sel'].get_support()
                    nb_p_fold = sum(masque_p)
                    features_du_pli.extend([c_phys[i] for i, m in enumerate(masque_p) if m])
                except: pass
                if colonnes_a_forcer:
                    features_du_pli.extend(colonnes_a_forcer)
                    
            historique_features_plis.append((nb_f_fold, nb_p_fold, features_du_pli))

            # Puis on reprend l'enregistrement du cache si nécessaire
            if etat is None:
                sauver_cache_global(chemin_cache, {
                    "seuils": seuils, "scalers_mtl": scalers_mtl, "w_base": w_base,
                    "tab_pipeline": tab_pipeline,
                    "colonnes_tab": list(X_t_tr.columns), "n_tab_features": int(X_t_tr_sc.shape[1]),
                    "nb_fnirs_sel": int(nb_f_fold), "nb_physio_sel": int(nb_p_fold),
                    "features_sel": features_du_pli, # 🟢 NOUVEAU
                    "params_dl": params_dl
                })
        
        # =========================================================================
        # ⚡ OPTIMISATION MASSIVE : ZÉRO-SHOT MTL (Batch Prediction globale)
        # =========================================================================
        if nb_calib == 0:
            print("        ⚡ OPTIMISATION ZÉRO-SHOT MTL : Prédiction globale ultra-rapide...")
            mask_test_global = np.zeros(len(y_df), dtype=bool)
            for s in np.unique(groupes.iloc[idx_te]):
                b_s = blocs[(groupes == s)]
                vrais_b = np.sort(np.unique(b_s[b_s > 0]))
                if len(vrais_b) > 0: mask_test_global[(groupes == s) & np.isin(blocs, vrais_b)] = True
            
            idx_te_clean = np.intersect1d(idx_te, np.where(mask_test_global)[0])
            if len(idx_te_clean) > 0:
                X_b_te = X_brut[idx_te_clean]
                X_t_te = X_tab.iloc[idx_te_clean].reindex(columns=X_t_tr.columns, fill_value=np.nan)
                X_t_te_sc = tab_pipeline.transform(X_t_te)
                
                # 🟢 FIX GPU OOM : Batching manuel pour l'Hybride MTL
                preds_list_cibles = {i: [] for i in range(len(noms_cibles))}
                taille_batch = params_dl.get('batch_size', 32)
                for b_start in range(0, len(X_b_te), taille_batch):
                    b_end = b_start + taille_batch
                    preds_batch = mod_g([X_b_te[b_start:b_end], X_t_te_sc[b_start:b_end]], training=False)
                    preds_batch = preds_batch if isinstance(preds_batch, list) else [preds_batch]
                    
                    for k_target in range(len(noms_cibles)):
                        preds_list_cibles[k_target].extend(preds_batch[k_target].numpy())
                
                preds = [np.array(preds_list_cibles[k]) for k in range(len(noms_cibles))]
                
                for k_target, cible in enumerate(noms_cibles):
                    p_c = np.array(preds[k_target])
                    if mode == 'lineaire': p_c = scalers_mtl[cles_sorties[k_target]].inverse_transform(p_c.reshape(-1, 1)).flatten()
                    
                    if mode == 'binaire':
                        y_probs[cible].extend(p_c.flatten().tolist())
                        y_preds[cible].extend((p_c.flatten() > 0.5).astype(int).tolist())
                    elif mode == 'multiclasse': 
                        y_preds[cible].extend(np.argmax(p_c, axis=1).tolist())
                        y_probs[cible].extend([0.0] * len(p_c))
                    else: 
                        y_preds[cible].extend(p_c.tolist())
                        y_probs[cible].extend([0.0] * len(p_c))
                        
                    y_s_brut = appliquer_seuils_cibles(y_df[cible].iloc[idx_te_clean], mode, seuils[cible]).values.astype(np.float32)
                    y_vrais[cible].extend(y_s_brut.tolist())
                    
                t_sujet.extend(groupes.iloc[idx_te_clean].tolist())
                t_bloc.extend(blocs.iloc[idx_te_clean].tolist())
            
            del mod_g, w_base
            K.clear_session()
            gc.collect()
            continue # Saute la boucle par sujet
            
        # =========================================================================
        # 🎯 MODE FEW-SHOT MTL : CALIBRATION PAR SUJET
        # =========================================================================
        modele_recompile = False
        for i, sujet in enumerate(np.unique(groupes.iloc[idx_te])):
            try:
                idx_s = np.where(groupes == sujet)[0]
                X_b_s, X_t_s_raw = X_brut[idx_s].copy(), X_tab.iloc[idx_s].copy()
                X_t_s = X_t_s_raw.reindex(columns=X_t_tr.columns, fill_value=np.nan)
                
                b_s = blocs.iloc[idx_s].values
                
                y_s_dict = {}
                y_s_brut_dict = {}
                for k, cible in enumerate(noms_cibles):
                    y_s_brut = appliquer_seuils_cibles(y_df[cible].iloc[idx_s], mode, seuils[cible]).values.astype(np.float32)
                    y_s_brut_dict[cles_sorties[k]] = y_s_brut
                    if mode == 'lineaire':
                        y_s_dict[cles_sorties[k]] = scalers_mtl[cles_sorties[k]].transform(y_s_brut.reshape(-1, 1)).flatten()
                    else:
                        y_s_dict[cles_sorties[k]] = y_s_brut
                                                            
                vrais_blocs = np.sort(np.unique(b_s[b_s > 0]))
                if len(vrais_blocs) <= nb_calib: continue
                
                b_cal = vrais_blocs[:nb_calib] if nb_calib > 0 else []
                b_ev = vrais_blocs[nb_calib:]
                
                if 0 in b_s and nb_calib > 0:
                    b_cal = np.insert(b_cal, 0, 0)
                    
                idx_ev = np.where(np.isin(b_s, b_ev))[0]
                idx_cal = np.where(np.isin(b_s, b_cal))[0]
                if len(idx_ev) == 0: continue

                X_t_s_sc = tab_pipeline.transform(X_t_s)

                mod_g.set_weights(w_base)
                mod_g.freeze_log_vars = True  # 🟢 Bloque la dérive des log_var pendant le Fine-Tuning intra-sujet

                # 🟢 GEL DES COUCHES & COMPILATION (Exécuté 1 seule fois au 1er sujet valide du pli)
                if not modele_recompile:
                    for layer in mod_g.layers:
                        layer_name = layer.name.lower()
                        # 🟢 Dégel des tours spécifiques, des têtes de prédiction, de ln_tab ET des couches LayerNormalization
                        if layer_name.startswith(('tower_', 'out_')) or layer_name == 'ln_tab' or isinstance(layer, LayerNormalization):
                            layer.trainable = True
                        else:
                            layer.trainable = False

                    print(f"      [Debug Couches MTL] : {[(l.name, l.trainable) for l in mod_g.layers]}")
                    optimiseur_local = tf.keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0 if mode == 'lineaire' else None)
                    mod_g.compile(optimizer=optimiseur_local)
                    modele_recompile = True
                
                if len(idx_cal) > 0:
                    taille_batch = min(16, max(1, len(idx_cal)))
                    y_cal_dict = {k: v[idx_cal] for k, v in y_s_dict.items()}
                    
                    # 🟢 CORRECTION : Callback
                    cb_calib = [EarlyStopping(monitor='loss', patience=3, min_delta=0.001, restore_best_weights=True)]
                    
                    if meta_info_base.get("Optimiser_DL", False):
                        meilleur_loss_calib = float('inf')
                        meilleurs_poids_sujet = None

                        for lr_test in [1e-4, 5e-4, 1e-3]:
                            mod_g.set_weights(w_base)
                            mod_g.optimizer.learning_rate.assign(lr_test)
                            
                            if hasattr(mod_g.optimizer, 'variables'):
                                vars_opt = mod_g.optimizer.variables() if callable(mod_g.optimizer.variables) else mod_g.optimizer.variables
                                for var in vars_opt:
                                    var.assign(tf.zeros_like(var))
                            if hasattr(mod_g.optimizer, 'iterations'):
                                mod_g.optimizer.iterations.assign(0)

                            hist = mod_g.fit([X_b_s[idx_cal], X_t_s_sc[idx_cal]], y_cal_dict, epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                            loss_calib = hist.history['loss'][-1]

                            if loss_calib < meilleur_loss_calib:
                                meilleur_loss_calib = loss_calib
                                meilleurs_poids_sujet = mod_g.get_weights()

                            # 🟢 SUPPRESSION DE L'HISTORIQUE LOCAL POUR LIBÉRER LA VRAM
                            del hist
                            gc.collect()
                            
                        mod_g.set_weights(meilleurs_poids_sujet)
                    else:
                        # 🟢 Purge pour l'exécution unique si Optimiser_DL est désactivé
                        if hasattr(mod_g.optimizer, 'variables'):
                            vars_opt = mod_g.optimizer.variables() if callable(mod_g.optimizer.variables) else mod_g.optimizer.variables
                            for var in vars_opt:
                                var.assign(tf.zeros_like(var))
                        if hasattr(mod_g.optimizer, 'iterations'):
                            mod_g.optimizer.iterations.assign(0)
                        if hasattr(mod_g.optimizer, 'learning_rate'):
                            mod_g.optimizer.learning_rate.assign(5e-4)
                        mod_g.fit([X_b_s[idx_cal], X_t_s_sc[idx_cal]], y_cal_dict, epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                    
                # ⚡ PRÉDICTION DIRECTE (Plus rapide pour de petits arrays dans une boucle)
                preds_tensors = mod_g([X_b_s[idx_ev], X_t_s_sc[idx_ev]], training=False)
                preds = [p.numpy() for p in preds_tensors] if isinstance(preds_tensors, list) else [preds_tensors.numpy()]
                if not isinstance(preds, list):
                    preds = [preds] # Sécurité au cas où il n'y aurait qu'une sortie
                
                # 🟢 FIX ROBUSTESSE (Buffers locaux) : Évite le désalignement en cas de crash
                local_y_prob = {c: [] for c in noms_cibles}
                local_y_pred = {c: [] for c in noms_cibles}
                local_y_vrai = {c: [] for c in noms_cibles}
                
                for k_target, cible in enumerate(noms_cibles):
                    p_c = np.array(preds[k_target])
                    
                    if mode == 'lineaire':
                        p_c = scalers_mtl[cles_sorties[k_target]].inverse_transform(p_c.reshape(-1, 1)).flatten()
                    
                    if mode == 'binaire':
                        p_c_flat = p_c.flatten()
                        local_y_prob[cible] = p_c_flat.tolist()
                        local_y_pred[cible] = (p_c_flat > 0.5).astype(int).tolist()
                    elif mode == 'multiclasse': 
                        local_y_pred[cible] = np.argmax(p_c, axis=1).tolist()
                        local_y_prob[cible] = [0.0] * len(p_c)
                    else: 
                        local_y_pred[cible] = p_c.tolist()
                        local_y_prob[cible] = [0.0] * len(p_c)
                        
                    vraies_valeurs = y_s_brut_dict[cles_sorties[k_target]][idx_ev].flatten().tolist()
                    local_y_vrai[cible] = vraies_valeurs
                
                local_t_sujet = [sujet] * len(idx_ev)
                local_t_bloc = b_s[idx_ev].tolist()
                
                # 🟢 FIX : Restauration de l'assert de sécurité
                # 🟢 TRANSACTION ATOMIQUE : On applique tout uniquement si aucune exception n'a eu lieu
                for cible in noms_cibles:
                    y_probs[cible].extend(local_y_prob[cible])
                    y_preds[cible].extend(local_y_pred[cible])
                    y_vrais[cible].extend(local_y_vrai[cible])
                    assert len(y_vrais[cible]) == len(y_preds[cible]), f"Désalignement sur {cible}: vrais={len(y_vrais[cible])}, preds={len(y_preds[cible])}"
                    
                t_sujet.extend(local_t_sujet)
                t_bloc.extend(local_t_bloc)

            except Exception as e:
                print(f"        [Erreur Sujet] Échec DL MTL pour le sujet {sujet} : {e}")
                continue
            
        del mod_g, w_base
        X_b_tr = X_t_tr = X_t_tr_sc = None
        K.clear_session()
        gc.collect()
            
    if historique_features_plis:
        meta_info_base["fNIRS_Sélectionnés"] = round(np.mean([x[0] for x in historique_features_plis]), 1)
        meta_info_base["Physio_Sélectionnés"] = round(np.mean([x[1] for x in historique_features_plis]), 1)
        
        # 🟢 NOUVEAU : Création de l'historique détaillé (Pli par Pli) pour le modèle Hybride
        import json
        dico_features_plis = {f"Pli_{i+1}": ", ".join(feats) for i, (_, _, feats) in enumerate(historique_features_plis)}
        # Utilisez meta_info_base pour le MTL, ou meta_info pour le modèle classique
        meta_info_base["Historique_SelectKBest_Detaillé"] = json.dumps(dico_features_plis, ensure_ascii=False)
        
        # 🟢 NOUVEAU : Agrégation et extraction du Top 10
        from collections import Counter
        toutes_les_features_vues = []
        for _, _, feats in historique_features_plis:
            toutes_les_features_vues.extend(feats)
            
        if toutes_les_features_vues:
            compteur = Counter(toutes_les_features_vues)
            nb_plis = len(historique_features_plis)
            top_stables = [f"{feat} ({int(occ/nb_plis*100)}%)" for feat, occ in compteur.most_common(10)]
            meta_info_base["Top_10_Features_Stables"] = " | ".join(top_stables)
        else:
            meta_info_base["Top_10_Features_Stables"] = "N/A"

    resultats_mtl = []
    for cible in noms_cibles:
        meta_cible = meta_info_base.copy()
        meta_cible["Questionnaire"] = meta_cible["Questionnaire"].replace("MULTITASK", cible)
        meta_cible["Nom_Questionnaire_Brut"] = cible 
        meta_cible["_sujets"] = t_sujet; meta_cible["_blocs"] = t_bloc
        resultats_mtl.append(calculer_metriques(y_vrais[cible], y_preds[cible], y_probs[cible], mode, meta_cible))
    return resultats_mtl