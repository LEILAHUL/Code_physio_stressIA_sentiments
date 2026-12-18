"""
MODULE : moteur_ml.py
Moteur d'exécution pour l'entraînement et l'évaluation des modèles de Machine Learning.
- executer_tabulaire (Machine Learning & Random Search)
"""

import os
import json
import psutil
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedGroupKFold

import sklearn
sklearn.set_config(enable_metadata_routing=True)

from utils.data_utils import obtenir_seuils_cibles, appliquer_seuils_cibles
from preparation.feature_selection import (filtrer_colonnes_tabulaires, separer_familles_features, 
                                           supprimer_features_fortement_correlees, construire_features_forcees)
from utils.metrics_et_stats import calculer_metriques

def calculer_n_jobs(X_tab, facteur_copies=6, overhead_worker_mo=500, plafond=23):
    """Estime le nombre optimal de workers parallèles selon la RAM disponible.

    Args:
        X_tab (pd.DataFrame): Matrice tabulaire utilisée pour estimer l'empreinte
            mémoire par processus.
        facteur_copies (int, optional): Multiplicateur mémoire par worker.
            Par défaut ``6``.
        overhead_worker_mo (int, optional): Surcoût fixe estimé par worker en
            Mo. Par défaut ``500``.
        plafond (int, optional): Nombre maximal de workers autorisés. Par défaut
            ``23``.

    Returns:
        int: Nombre de processus à lancer (au moins ``1``).
    """
    taille_mo = X_tab.memory_usage(deep=True).sum() / 1e6
    par_worker = overhead_worker_mo + facteur_copies * taille_mo
    dispo_mo = psutil.virtual_memory().available / 1e6 * 0.7 
    return max(1, min(os.cpu_count() or 1, int(dispo_mo // par_worker), plafond))

def executer_tabulaire(X_tab, y, groupes, blocs, mode, meta_info, is_dl=False, is_intra=False):
    """Entraîne et évalue un modèle ML tabulaire (XGBoost, RF ou SVM).

    Applique une sélection de features par famille avec décorrélation, gère
    l'optimisation optionnelle par ``RandomizedSearchCV``, et exécute en
    parallèle soit un mode zéro-shot par pli, soit un mode few-shot/intra par
    sujet.

    Args:
        X_tab (pd.DataFrame): Matrice des variables tabulaires.
        y (pd.Series): Variable cible continue.
        groupes (pd.Series): Identifiants de participants.
        blocs (pd.Series): Numéros de blocs par observation.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        meta_info (dict): Configuration et métadonnées (enrichies avec
            l'historique des features, ``_sujets`` et ``_blocs``).
        is_dl (bool, optional): Indicateur conservé pour compatibilité d'appel.
            Par défaut ``False``.
        is_intra (bool, optional): Si ``True``, restreint l'apprentissage aux
            blocs de calibration du sujet courant. Par défaut ``False``.

    Returns:
        Any: Métriques calculées par ``calculer_metriques`` (ou ``{}`` si le
            nombre de sujets est insuffisant).
    """
    import time # ⏱️ AJOUT
    
    print(f"\n📊 --- DÉBUT DU PROFILAGE : {mode} ---")
    t_global_debut = time.time() # ⏱️ Chrono global

    t0 = time.time()
    
    nb_calib = meta_info["Nb_Blocs_Calibration"]
    sujets_uniques = np.unique(groupes)
    y_global_train = y.copy() 
    
    # 🟢 SÉPARATION STRICTE INTER vs INTRA
    X_tab = X_tab.astype(np.float32)
    if not is_intra:
        X_tab = filtrer_colonnes_tabulaires(X_tab)
    else:
        cols_intra = [c for c in X_tab.columns if not c.startswith(('Delta_', 'Relatif_', 'Vitesse_Delta_', 'Tendance_Mean3_Delta_', 'Tendance_Std3_Delta_'))]
        X_tab = X_tab[cols_intra].copy()
            
    n_splits_outer = min(5, groupes.nunique())
    if n_splits_outer < 2: return {}
    
    gkf_outer = GroupKFold(n_splits=n_splits_outer)
    sujet_to_train_mask = {}
    
    # GÉNÉRATION DU GROUP K-FOLD (5 PLIS)
    for idx_tr, idx_te in gkf_outer.split(X_tab, y, groups=groupes):
        sujets_te = groupes.iloc[idx_te].unique()
        for s in sujets_te:
            mask_tr = np.zeros(len(groupes), dtype=bool)
            mask_tr[idx_tr] = True
            sujet_to_train_mask[s] = mask_tr


    # =========================================================================
    # ⚡ OPTIMISATION MASSIVE (ZERO-SHOT) : 1 SEUL ENTRAÎNEMENT PAR PLI
    # =========================================================================
    def traiter_pli_zero_shot(fold, idx_tr, idx_te):
        # 🟢 FIX MULTIPROCESSING : Activer le routage au sein du processus travailleur
        import sklearn
        sklearn.set_config(enable_metadata_routing=True)

        mask_test_global = np.zeros(len(y), dtype=bool)
        sujets_du_pli = np.unique(groupes.iloc[idx_te])
        
        # On ne teste que sur les vrais blocs (>0)
        for s in sujets_du_pli:
            b_s = blocs[(groupes == s)]
            vrais_b = np.sort(np.unique(b_s[b_s > 0]))
            if len(vrais_b) > 0:
                mask_test_global[(groupes == s) & np.isin(blocs, vrais_b)] = True
                
        idx_te_clean = np.intersect1d(idx_te, np.where(mask_test_global)[0])
        if len(idx_te_clean) == 0: return None
        
        y_tr_brut = y.iloc[idx_tr]
        seuils = obtenir_seuils_cibles(y_tr_brut, mode, meta_info=meta_info, y_fallback=None)
        
        y_tr = appliquer_seuils_cibles(y_tr_brut, mode, seuils)
        y_te = appliquer_seuils_cibles(y.iloc[idx_te_clean], mode, seuils)
        
        if mode != 'lineaire' and len(np.unique(y_tr)) < 2: return None
        
        label_encoder = None
        if mode in ['binaire', 'multiclasse']:
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            y_tr = label_encoder.fit_transform(y_tr) 

        
        X_tr, X_te = X_tab.iloc[idx_tr].copy(), X_tab.iloc[idx_te_clean].copy()
        colonnes_variables = X_tr.columns[X_tr.std(skipna=True) > 1e-8]
        X_tr, X_te = X_tr[colonnes_variables], X_te[colonnes_variables]
        
        nom_modele = meta_info.get("Modèle", "XGBoost")
        metrique_xgb = 'logloss' if mode == 'binaire' else 'mlogloss'

        prep_selector = Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))])
        X_tr_clean = pd.DataFrame(prep_selector.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index)
        
        if "Random Forest" in nom_modele:
            eval_est = RandomForestRegressor(n_estimators=25, random_state=42, n_jobs=1) if mode == 'lineaire' else RandomForestClassifier(n_estimators=25, class_weight='balanced', random_state=42, n_jobs=1)
        elif "SVM" in nom_modele:
            from sklearn.linear_model import ElasticNet, LogisticRegression
            import warnings
            from sklearn.exceptions import ConvergenceWarning
            if mode == 'lineaire' :
                eval_est = ElasticNet(random_state=42, max_iter=200, tol=1e-3) 
            else :
                # 🟢 FIX SAGA SILENCIEUX ET CONFORME SKLEARN 1.8
                # On ignore les avertissements de convergence pour la sélection de features
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=UserWarning)
                    eval_est = LogisticRegression(l1_ratio=1.0, solver='saga', class_weight='balanced', random_state=42, max_iter=100)
        else:
            eval_est = XGBRegressor(n_estimators=25, max_depth=4, tree_method="hist", random_state=42, n_jobs=1) if mode == 'lineaire' else XGBClassifier(n_estimators=25, max_depth=4, tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)
        
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            from sklearn.utils.class_weight import compute_sample_weight
            eval_est.fit(X_tr_clean, y_tr, sample_weight=compute_sample_weight('balanced', y_tr))
        else:
            eval_est.fit(X_tr_clean, y_tr)
        
        importances = eval_est.feature_importances_ if hasattr(eval_est, 'feature_importances_') else np.abs(eval_est.coef_)
        if importances.ndim > 1: importances = np.mean(importances, axis=0)
        scores_dict = dict(zip(X_tr.columns, importances))
        
        features_forcees = construire_features_forcees(X_tr, scores_dict=scores_dict)
        c_fnirs, c_phys = separer_familles_features(X_tr.columns)
        
        features_triees = sorted(list(set(c_fnirs + c_phys)), key=lambda k: scores_dict.get(k, 0), reverse=True)
        colonnes_propres = supprimer_features_fortement_correlees(X_tr_clean, features_triees) 
        colonnes_propres.extend([c for c in features_forcees if c in X_tr.columns and c not in colonnes_propres]) 
        
        
        X_tr, X_te = X_tr[colonnes_propres], X_te[colonnes_propres]

        c_fnirs, c_phys = separer_familles_features(X_tr.columns)
        colonnes_a_forcer = [c for c in features_forcees if c in X_tr.columns]
        c_fnirs = [c for c in c_fnirs if c not in colonnes_a_forcer]
        c_phys = [c for c in c_phys if c not in colonnes_a_forcer]
        
        limites_config = meta_info.get("Limites_Features") or {}
        k_fnirs = min(limites_config.get("fNIRS") or len(c_fnirs), len(c_fnirs))
        k_phys = min(limites_config.get("Physio") or len(c_phys), len(c_phys))

        if "Random Forest" in nom_modele:
            selector_est = RandomForestRegressor(n_estimators=50, random_state=42) if mode == 'lineaire' else RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
        elif "SVM" in nom_modele:
            from sklearn.linear_model import ElasticNet, LogisticRegression
            selector_est = ElasticNet(random_state=42) if mode == 'lineaire' else LogisticRegression(penalty='elasticnet', l1_ratio=1.0, solver='saga', class_weight='balanced', random_state=42, max_iter=200, n_jobs=1)
        else:
            if mode == 'lineaire':
                selector_est = XGBRegressor(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=1)
            elif mode == 'binaire':
                # 🟢 CORRECTION : Calcul statique du ratio pour équilibrer la sélection de features
                nb_neg = np.sum(y_tr == 0)
                nb_pos = np.sum(y_tr == 1)
                ratio_poids = nb_neg / nb_pos if nb_pos > 0 else 1.0
                
                selector_est = XGBClassifier(
                    n_estimators=50, max_depth=4, tree_method="hist", 
                    random_state=42, n_jobs=1, eval_metric=metrique_xgb, 
                    scale_pos_weight=ratio_poids
                )
            else:
                # En multiclasse, on accepte le léger biais par défaut d'XGBoost dans SelectFromModel
                selector_est = XGBClassifier(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)                                        
        transformers = []
        if len(c_fnirs) > 0 and k_fnirs > 0:
            transformers.append(('fnirs', Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)), ('sel', SelectFromModel(clone(selector_est), threshold=-np.inf, max_features=k_fnirs))]), c_fnirs))
        if len(c_phys) > 0 and k_phys > 0:
            transformers.append(('phys', Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)), ('sel', SelectFromModel(clone(selector_est), threshold=-np.inf, max_features=k_phys))]), c_phys))
        if colonnes_a_forcer:
            transformers.append(('forcees', 'passthrough', colonnes_a_forcer))
        if not transformers:
            transformers.append(('fallback', 'passthrough', [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])] or [X_tr.columns[0]]))

            
        prep = ColumnTransformer(transformers, remainder='drop')
        
        if "Random Forest" in nom_modele:
            clf_base = RandomForestRegressor(random_state=42) if mode == 'lineaire' else RandomForestClassifier(class_weight='balanced', random_state=42)
        elif "SVM" in nom_modele:
            from sklearn.svm import SVR, SVC
            clf_base = TransformedTargetRegressor(regressor=SVR(), transformer=StandardScaler()) if mode == 'lineaire' else SVC(class_weight='balanced', probability=True, random_state=42)
        else:
            clf_base = XGBRegressor(tree_method="hist", random_state=42, n_jobs=1) if mode == 'lineaire' else XGBClassifier(tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)
            
        # 🟢 CORRECTION : Déclaration explicite du routage des poids pour XGBoost
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            clf_base.set_fit_request(sample_weight=True)
            
        mod = Pipeline([('prep', prep), ('clf', clf_base)])
        
        if meta_info.get("Optimiser_ML", False):
            if "Random Forest" in nom_modele:
                param_dist = {
                    'clf__n_estimators': [50, 100, 200, 300],
                    'clf__max_depth': [None, 5, 10, 20],
                    'clf__min_samples_split': [2, 5, 10],
                    'clf__min_samples_leaf': [1, 2, 4],
                    'clf__bootstrap': [True, False]
                }
            elif "SVM" in nom_modele:
                if mode == 'lineaire':
                    param_dist = {
                        'clf__regressor__C': [0.1, 1, 10],
                        'clf__regressor__gamma': ['scale', 'auto', 0.1, 0.01],
                        'clf__regressor__kernel': ['linear', 'rbf']
                    }
                else:
                    param_dist = {
                        'clf__C': [0.1, 1, 10],
                        'clf__gamma': ['scale', 'auto', 0.1, 0.01],
                        'clf__kernel': ['linear', 'rbf']
                    }
            else: # XGBoost
                param_dist = {
                    'clf__n_estimators': [50, 100, 200, 300], 
                    'clf__max_depth': [3, 5, 7, 10],
                    'clf__learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'clf__subsample': [0.6, 0.8, 1.0],           
                    'clf__colsample_bytree': [0.6, 0.8, 1.0],    
                    'clf__min_child_weight': [1, 3, 5]           
                }
            
            n_groupes_tr = len(np.unique(groupes.iloc[idx_tr]))
            n_splits_inner = min(3, n_groupes_tr)
            comptes_classes = pd.Series(y_tr).value_counts()
            peut_stratifier = (mode in ['binaire', 'multiclasse']) and (len(comptes_classes) >= 2) and (comptes_classes.min() >= n_splits_inner)

            if n_splits_inner >= 2:
                cv_interne = list(StratifiedGroupKFold(n_splits=n_splits_inner, shuffle=True, random_state=42).split(X_tr, y_tr, groups=groupes.iloc[idx_tr])) if peut_stratifier else list(GroupKFold(n_splits=n_splits_inner).split(X_tr, y_tr, groups=groupes.iloc[idx_tr]))
            else:
                cv_interne = StratifiedKFold(n_splits=2, shuffle=True, random_state=42) if peut_stratifier else KFold(n_splits=2, shuffle=True, random_state=42)
            
            mod = RandomizedSearchCV(mod, param_distributions=param_dist, n_iter=10, cv=cv_interne, n_jobs=1, random_state=42)
        
        fit_params = {}
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            from sklearn.utils.class_weight import compute_sample_weight
            # 🟢 CORRECTION : Le routeur attend le nom exact "sample_weight" sans préfixe d'étape
            fit_params['sample_weight'] = compute_sample_weight('balanced', y_tr)
                    
        mod.fit(X_tr, y_tr, **fit_params)
        pipeline_actif = mod.best_estimator_ if hasattr(mod, 'best_estimator_') else mod
        
        
        features_choisies = "Fournies_par_JSON"
        if transformers:
            f_choisies = []
            
            # 🟢 CORRECTION : Capture robuste avec traçabilité (Debug)
            try:
                masque_f = pipeline_actif.named_steps['prep'].named_transformers_['fnirs'].named_steps['sel'].get_support()
                f_choisies.extend([c_fnirs[i] for i, m in enumerate(masque_f) if m])
            except (KeyError, AttributeError):
                # Utile pour comprendre pourquoi un transformateur a sauté
                print("        [Debug] Extraction fNIRS ignorée (limite à 0 ou variance nulle).")
                
            try:
                masque_p = pipeline_actif.named_steps['prep'].named_transformers_['phys'].named_steps['sel'].get_support()
                f_choisies.extend([c_phys[i] for i, m in enumerate(masque_p) if m])
            except (KeyError, AttributeError):
                print("        [Debug] Extraction Physio ignorée (limite à 0 ou variance nulle).")
                
            features_choisies = ", ".join(f_choisies) if f_choisies else "Aucune_Feature_Retenue"
        
        pred_y_raw = pipeline_actif.predict(X_te)
        pred_y = label_encoder.inverse_transform(np.asarray(pred_y_raw, dtype=int)).tolist() if mode in ['binaire', 'multiclasse'] else pred_y_raw.tolist()
            
        prob_y = []
        if mode == 'binaire': 
            if hasattr(pipeline_actif, "predict_proba"):
                probas = pipeline_actif.predict_proba(X_te)
                classes_orig = label_encoder.inverse_transform(pipeline_actif.classes_)
                prob_y = probas[:, int(np.where(classes_orig == 1)[0][0])].tolist() if 1 in classes_orig and probas.shape[1] == 2 else [0.0] * len(y_te)
            else:
                prob_y = [float(p) for p in pred_y]
        else:
            prob_y = [0.0] * len(y_te)
        
        
        # On renvoie le résultat avec les informations temporelles exactes de l'ensemble de test
        return (y_te.tolist(), pred_y, prob_y, groupes.iloc[idx_te_clean].tolist(), blocs.iloc[idx_te_clean].tolist(), {f"Sujet_{s}": features_choisies for s in sujets_du_pli})

    # =========================================================================
    # 🧑‍🤝‍🧑 MODE FEW-SHOT / INTRA : 1 ENTRAÎNEMENT PAR SUJET
    # =========================================================================
    def traiter_sujet(sujet):

        # 🟢 FIX MULTIPROCESSING : Activer le routage au sein du processus travailleur
        import sklearn
        sklearn.set_config(enable_metadata_routing=True)

        mask_sujet = (groupes == sujet)
        blocs_sujet = blocs[mask_sujet]
        vrais_blocs = np.sort(np.unique(blocs_sujet[blocs_sujet > 0]))
        if len(vrais_blocs) <= nb_calib: return None
            
        b_calib = vrais_blocs[:nb_calib]
        b_test = vrais_blocs[nb_calib:]
        if 0 in blocs_sujet.values and nb_calib > 0: b_calib = np.insert(b_calib, 0, 0)
            
        mask_train_base = sujet_to_train_mask.get(sujet, np.zeros(len(groupes), dtype=bool))
        mask_test = mask_sujet.values & np.isin(blocs.values, b_test)
        
        mask_train = mask_sujet.values & np.isin(blocs.values, b_calib) if is_intra else mask_train_base | (mask_sujet.values & np.isin(blocs.values, b_calib))
            
        y_tr_brut = y[mask_train] 
        if len(y_tr_brut) == 0: return None
            
        seuils = obtenir_seuils_cibles(y_tr_brut, mode, meta_info=meta_info, y_fallback=None)
        y_tr = appliquer_seuils_cibles(y_tr_brut, mode, seuils)
        y_te = appliquer_seuils_cibles(y[mask_test], mode, seuils)
        
        if mode != 'lineaire' and len(np.unique(y_tr)) < 2: return None
            
        label_encoder = None
        if mode in ['binaire', 'multiclasse']:
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            y_tr = label_encoder.fit_transform(y_tr) 


        X_tr, X_te = X_tab[mask_train].copy(), X_tab[mask_test].copy()
        
        colonnes_variables = X_tr.columns[X_tr.std(skipna=True) > 1e-8]
        X_tr, X_te = X_tr[colonnes_variables], X_te[colonnes_variables]
        
        nom_modele = meta_info.get("Modèle", "XGBoost")
        metrique_xgb = 'logloss' if mode == 'binaire' else 'mlogloss'

        prep_selector = Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True))])
        X_tr_clean = pd.DataFrame(prep_selector.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index)
        
        if "Random Forest" in nom_modele:
            eval_est = RandomForestRegressor(n_estimators=25, random_state=42, n_jobs=1) if mode == 'lineaire' else RandomForestClassifier(n_estimators=25, class_weight='balanced', random_state=42, n_jobs=1)
        elif "SVM" in nom_modele:
            from sklearn.linear_model import ElasticNet, LogisticRegression
            import warnings
            from sklearn.exceptions import ConvergenceWarning

            if mode == 'lineaire':
                eval_est = ElasticNet(random_state=42, max_iter=200, tol=1e-3, selection='random')
            else:
                # 🟢 FIX SAGA SILENCIEUX ET CONFORME SKLEARN 1.8
                # On ignore les avertissements de convergence pour la sélection de features
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=UserWarning)
                    eval_est = LogisticRegression(l1_ratio=1.0, solver='saga', class_weight='balanced', random_state=42, max_iter=100)
        else:
            eval_est = XGBRegressor(n_estimators=25, max_depth=4, tree_method="hist", random_state=42, n_jobs=1) if mode == 'lineaire' else XGBClassifier(n_estimators=25, max_depth=4, tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)
        
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            from sklearn.utils.class_weight import compute_sample_weight
            eval_est.fit(X_tr_clean, y_tr, sample_weight=compute_sample_weight('balanced', y_tr))
        else:
            eval_est.fit(X_tr_clean, y_tr)
        
        importances = eval_est.feature_importances_ if hasattr(eval_est, 'feature_importances_') else np.abs(eval_est.coef_)
        if importances.ndim > 1: importances = np.mean(importances, axis=0)
        scores_dict = dict(zip(X_tr.columns, importances))
        
        features_forcees = construire_features_forcees(X_tr, scores_dict=scores_dict)
        c_fnirs, c_phys = separer_familles_features(X_tr.columns)
        
        features_triees = sorted(list(set(c_fnirs + c_phys)), key=lambda k: scores_dict.get(k, 0), reverse=True)
        colonnes_propres = supprimer_features_fortement_correlees(X_tr_clean, features_triees) 
        colonnes_propres.extend([c for c in features_forcees if c in X_tr.columns and c not in colonnes_propres]) 

        
        X_tr, X_te = X_tr[colonnes_propres], X_te[colonnes_propres]

        c_fnirs, c_phys = separer_familles_features(X_tr.columns)
        colonnes_a_forcer = [c for c in features_forcees if c in X_tr.columns]
        c_fnirs = [c for c in c_fnirs if c not in colonnes_a_forcer]
        c_phys = [c for c in c_phys if c not in colonnes_a_forcer]
        
        limites_config = meta_info.get("Limites_Features") or {}
        k_fnirs = min(limites_config.get("fNIRS") or len(c_fnirs), len(c_fnirs))
        k_phys = min(limites_config.get("Physio") or len(c_phys), len(c_phys))
        
        if "Random Forest" in nom_modele:
            selector_est = RandomForestRegressor(n_estimators=50, random_state=42) if mode == 'lineaire' else RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42)
        elif "SVM" in nom_modele:
            from sklearn.linear_model import ElasticNet, LogisticRegression
            selector_est = ElasticNet(random_state=42) if mode == 'lineaire' else LogisticRegression(penalty='elasticnet', l1_ratio=1.0, solver='saga', class_weight='balanced', random_state=42, max_iter=200,n_jobs=1)
        else:
            if mode == 'lineaire':
                selector_est = XGBRegressor(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=1)
            elif mode == 'binaire':
                # 🟢 CORRECTION : Calcul statique du ratio pour équilibrer la sélection de features
                nb_neg = np.sum(y_tr == 0)
                nb_pos = np.sum(y_tr == 1)
                ratio_poids = nb_neg / nb_pos if nb_pos > 0 else 1.0
                
                selector_est = XGBClassifier(
                    n_estimators=50, max_depth=4, tree_method="hist", 
                    random_state=42, n_jobs=1, eval_metric=metrique_xgb, 
                    scale_pos_weight=ratio_poids
                )
            else:
                # En multiclasse, on accepte le léger biais par défaut d'XGBoost dans SelectFromModel
                selector_est = XGBClassifier(n_estimators=50, max_depth=4, tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)                                        
        transformers = []
        if len(c_fnirs) > 0 and k_fnirs > 0:
            transformers.append(('fnirs', Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)), ('sel', SelectFromModel(clone(selector_est), threshold=-np.inf, max_features=k_fnirs))]), c_fnirs))
        if len(c_phys) > 0 and k_phys > 0:
            transformers.append(('phys', Pipeline([('scaler', RobustScaler()), ('imputer', SimpleImputer(strategy='constant', fill_value=0.0, keep_empty_features=True)), ('sel', SelectFromModel(clone(selector_est), threshold=-np.inf, max_features=k_phys))]), c_phys))
        if colonnes_a_forcer:
            transformers.append(('forcees', 'passthrough', colonnes_a_forcer))
        if not transformers:
            # 🟢 CORRECTION : Utilisation du slice [:1] pour éviter l'IndexError si X_tr.columns est vide
            transformers.append(('fallback', 'passthrough', [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])] or list(X_tr.columns[:1])))


        prep = ColumnTransformer(transformers, remainder='drop')
        
        if "Random Forest" in nom_modele:
            clf_base = RandomForestRegressor(random_state=42) if mode == 'lineaire' else RandomForestClassifier(class_weight='balanced', random_state=42)
        elif "SVM" in nom_modele:
            from sklearn.svm import SVR, SVC
            clf_base = TransformedTargetRegressor(regressor=SVR(), transformer=StandardScaler()) if mode == 'lineaire' else SVC(class_weight='balanced', probability=True, random_state=42)
        else:
            clf_base = XGBRegressor(tree_method="hist", random_state=42, n_jobs=1) if mode == 'lineaire' else XGBClassifier(tree_method="hist", random_state=42, n_jobs=1, eval_metric=metrique_xgb)
            
        # 🟢 CORRECTION : Déclaration explicite du routage des poids pour XGBoost
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            clf_base.set_fit_request(sample_weight=True)
            
        mod = Pipeline([('prep', prep), ('clf', clf_base)])
        
        if meta_info.get("Optimiser_ML", False):
            if "Random Forest" in nom_modele:
                param_dist = {
                    'clf__n_estimators': [50, 100, 200, 300],
                    'clf__max_depth': [None, 5, 10, 20],
                    'clf__min_samples_split': [2, 5, 10],
                    'clf__min_samples_leaf': [1, 2, 4],
                    'clf__bootstrap': [True, False]
                }
            elif "SVM" in nom_modele:
                if mode == 'lineaire':
                    param_dist = {
                        'clf__regressor__C': [0.1, 1, 10],
                        'clf__regressor__gamma': ['scale', 'auto', 0.1, 0.01],
                        'clf__regressor__kernel': ['linear', 'rbf']
                    }
                else:
                    param_dist = {
                        'clf__C': [0.1, 1, 10],
                        'clf__gamma': ['scale', 'auto', 0.1, 0.01],
                        'clf__kernel': ['linear', 'rbf']
                    }
            else: # XGBoost
                param_dist = {
                    'clf__n_estimators': [50, 100, 200, 300], 
                    'clf__max_depth': [3, 5, 7, 10],
                    'clf__learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'clf__subsample': [0.6, 0.8, 1.0],           
                    'clf__colsample_bytree': [0.6, 0.8, 1.0],    
                    'clf__min_child_weight': [1, 3, 5]           
                }
            
            if is_intra:
                n_splits_inner = 2
            else:
                groupes_tr = np.asarray(groupes)[mask_train]
                n_splits_inner = min(3, len(np.unique(groupes_tr)))

            if mode != 'lineaire':
                comptes_classes = pd.Series(y_tr).value_counts()
                peut_stratifier = (len(comptes_classes) >= 2) and (comptes_classes.min() >= n_splits_inner)
            else:
                peut_stratifier = False

            if is_intra:
                cv_interne = StratifiedKFold(n_splits=n_splits_inner, shuffle=True, random_state=42) if peut_stratifier else KFold(n_splits=n_splits_inner, shuffle=True, random_state=42)
            else:
                if n_splits_inner >= 2:
                    cv_interne = list(StratifiedGroupKFold(n_splits=n_splits_inner, shuffle=True, random_state=42).split(X_tr, y_tr, groups=groupes_tr)) if peut_stratifier else list(GroupKFold(n_splits=n_splits_inner).split(X_tr, y_tr, groups=groupes_tr))
                else:
                    cv_interne = StratifiedKFold(n_splits=2, shuffle=True, random_state=42) if peut_stratifier else KFold(n_splits=2, shuffle=True, random_state=42)
            
            mod = RandomizedSearchCV(mod, param_distributions=param_dist, n_iter=10, cv=cv_interne, n_jobs=1, random_state=42)
        
        fit_params = {}
        if mode != 'lineaire' and "XGBoost" in nom_modele:
            from sklearn.utils.class_weight import compute_sample_weight
            # 🟢 CORRECTION : Le routeur attend le nom exact "sample_weight" sans préfixe d'étape
            fit_params['sample_weight'] = compute_sample_weight('balanced', y_tr)
                    
        mod.fit(X_tr, y_tr, **fit_params)
        pipeline_actif = mod.best_estimator_ if hasattr(mod, 'best_estimator_') else mod

        
        features_choisies = "Fournies_par_JSON"
        if transformers:
            f_choisies = []
            
            # 🟢 CORRECTION : Capture robuste avec traçabilité (Debug)
            try:
                masque_f = pipeline_actif.named_steps['prep'].named_transformers_['fnirs'].named_steps['sel'].get_support()
                f_choisies.extend([c_fnirs[i] for i, m in enumerate(masque_f) if m])
            except (KeyError, AttributeError):
                # Utile pour comprendre pourquoi un transformateur a sauté
                print("        [Debug] Extraction fNIRS ignorée (limite à 0 ou variance nulle).")
                
            try:
                masque_p = pipeline_actif.named_steps['prep'].named_transformers_['phys'].named_steps['sel'].get_support()
                f_choisies.extend([c_phys[i] for i, m in enumerate(masque_p) if m])
            except (KeyError, AttributeError):
                print("        [Debug] Extraction Physio ignorée (limite à 0 ou variance nulle).")
                
            features_choisies = ", ".join(f_choisies) if f_choisies else "Aucune_Feature_Retenue"
        
        pred_y_raw = pipeline_actif.predict(X_te)
        pred_y = label_encoder.inverse_transform(np.asarray(pred_y_raw, dtype=int)).tolist() if mode in ['binaire', 'multiclasse'] else pred_y_raw.tolist()
            
        prob_y = []
        if mode == 'binaire': 
            if hasattr(pipeline_actif, "predict_proba"):
                probas = pipeline_actif.predict_proba(X_te)
                classes_orig = label_encoder.inverse_transform(pipeline_actif.classes_)
                prob_y = probas[:, int(np.where(classes_orig == 1)[0][0])].tolist() if 1 in classes_orig and probas.shape[1] == 2 else [0.0] * len(y_te)
            else:
                prob_y = [float(p) for p in pred_y]
        else:
            prob_y = [0.0] * len(y_te)

                
        return (y_te.tolist(), pred_y, prob_y, [sujet]*len(y_te), blocs[mask_test].tolist(), {f"Sujet_{sujet}": features_choisies})


    # =========================================================================
    # 🚀 EXÉCUTION DYNAMIQUE BIFURQUÉE
    # =========================================================================
    
    jobs_a_utiliser = calculer_n_jobs(X_tab)

    import joblib
    from joblib.externals.loky import get_reusable_executor
    joblib.parallel.loky.set_loky_pickler('cloudpickle')

    if nb_calib == 0 and not is_intra:
        print(f"      ⚡ OPTIMISATION ZÉRO-SHOT : Traitement par Pli ({n_splits_outer} itérations), nb_job = {jobs_a_utiliser}")
        with Parallel(n_jobs=min(n_splits_outer, jobs_a_utiliser), backend="loky", pre_dispatch="n_jobs") as parallel:
            resultats_bruts = parallel(delayed(traiter_pli_zero_shot)(fold, idx_tr, idx_te) for fold, (idx_tr, idx_te) in enumerate(gkf_outer.split(X_tab, y, groups=groupes)))
    else:
        print(f"      🎯 MODE FEW-SHOT / INTRA : Traitement par Pli et Sujet ({len(sujets_uniques)} itérations), nb_job = {jobs_a_utiliser}")
        with Parallel(n_jobs=jobs_a_utiliser, backend="loky", pre_dispatch="n_jobs") as parallel:
            resultats_bruts = parallel(delayed(traiter_sujet)(s) for s in sujets_uniques)
        
    get_reusable_executor().shutdown(wait=True)
        
    y_vrai, y_pred, y_prob, t_sujet, t_bloc = [], [], [], [], []
    dico_features_historique = {} 
    
    for res in resultats_bruts:
        if res is not None:
            y_vrai.extend(res[0]); y_pred.extend(res[1]); y_prob.extend(res[2])
            t_sujet.extend(res[3]); t_bloc.extend(res[4])
            dico_features_historique.update(res[5])

    meta_info["_sujets"] = t_sujet; meta_info["_blocs"] = t_bloc
    meta_info["Historique_SelectKBest_Detaillé"] = json.dumps(dico_features_historique)
    
    from collections import Counter
    toutes_les_features_vues = []
    for feats in dico_features_historique.values():
        if feats not in ["Fournies_par_JSON", "Erreur_Extraction"]:
            toutes_les_features_vues.extend([f.strip() for f in feats.split(",")])
            
    if toutes_les_features_vues:
        compteur = Counter(toutes_les_features_vues)
        nb_valides = len(dico_features_historique)
        top_stables = [f"{feat} ({int(occ/nb_valides*100)}%)" for feat, occ in compteur.most_common(10)]
        meta_info["Top_10_Features_Stables"] = " | ".join(top_stables)
    else:
        meta_info["Top_10_Features_Stables"] = "N/A"
        
    return calculer_metriques(y_vrai, y_pred, y_prob, mode, meta_info)