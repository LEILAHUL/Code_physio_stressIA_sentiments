"""
MODULE : moteur_dl.py
Moteur d'exécution pour le Deep Learning sur ondes temporelles brutes.
- executer_brut (CNN-LSTM)
"""

import gc
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, LayerNormalization

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from utils import data_utils
from utils.data_utils import (obtenir_seuils_cibles, appliquer_seuils_cibles, creer_split_interne_robuste, 
                              charger_cache_global, sauver_cache_global, 
                              _chemin_cache_global, _empreinte_donnees)
from ia_moteurs.architectures_dl import constr_cnn_lstm, constr_cnn_1d, constr_narx
from utils.metrics_et_stats import calculer_metriques

def executer_brut(X_brut, y, groupes, blocs, mode, meta_info):
    """Évalue un modèle DL sur séries temporelles brutes en ``GroupKFold``.

    Entraîne un modèle global (avec cache disque optionnel et recherche
    aléatoire d'hyperparamètres si ``Optimiser_DL`` est activé), puis effectue
    l'inférence en zéro-shot ou un fine-tuning par sujet en few-shot.

    Args:
        X_brut (np.ndarray): Tenseur 3D des signaux ``(N, seq_len, n_chan)``.
        y (pd.Series): Variable cible continue.
        groupes (pd.Series): Identifiants de participants pour le groupement.
        blocs (pd.Series): Numéros de blocs expérimentaux par observation.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        meta_info (dict): Métadonnées et options d'exécution (mutées avec
            ``_sujets`` et ``_blocs``).

    Returns:
        Any: Résultat retourné par ``calculer_metriques`` (ou ``[]`` si le
            nombre de sujets est insuffisant).
    """
    y_vrai, y_pred, y_prob, t_sujet, t_bloc = [], [], [], [], []
    nb_calib = meta_info["Nb_Blocs_Calibration"]
    n_splits_outer = min(5, groupes.nunique())
    if n_splits_outer < 2:
        print("      ⚠️ [Alerte] Pas assez de sujets pour la validation croisée. Analyse ignorée.")
        return []
    gkf_outer = GroupKFold(n_splits=n_splits_outer)
    print("      > Entraînement Deep Learning Brut (GroupKFold = 5)...")
    
    empreinte_cache = _empreinte_donnees(X_brut, None, y, groupes, blocs) if data_utils.UTILISER_CACHE_MODELES_GLOBAUX else ""
    for fold, (idx_tr, idx_te) in enumerate(gkf_outer.split(X_brut, y, groups=groupes)):
        print(f"        - Calcul du Pli {fold + 1}/5...")
        
        # 🟢 FIX POINT D : Split interne stratifié par groupe pour préserver toutes les classes dans idx_t
        idx_t, idx_v = creer_split_interne_robuste(
            X_brut[idx_tr], y.iloc[idx_tr], groupes.iloc[idx_tr], mode, meta_info
        )
        
        chemin_cache = _chemin_cache_global("brut", meta_info, mode, fold, empreinte_cache)
        etat = charger_cache_global(chemin_cache)
        if etat is not None:
            try:
                seuils, scaler_y, w_base = etat["seuils"], etat["scaler_y"], etat["w_base"]
                nb_classes_pli = etat.get("nb_classes_pli", 3)
                params_dl = etat.get("params_dl", {'epochs': 50, 'batch_size': 16}) # 🟢 RÉCUPÉRATION DU CACHE

                # =========================================================================
                # 📍 SÉLECTION DE L'ARCHITECTURE DEEP LEARNING
                # =========================================================================
                nom_modele_dl = meta_info.get("Modèle", "")
                
                # On filtre kwargs pour ne garder que les paramètres qui concernent l'architecture
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                
                if "NARX" in nom_modele_dl:
                    mod_g = constr_narx(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                elif "CNN 1D" in nom_modele_dl:
                    mod_g = constr_cnn_1d(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                else: 
                    mod_g = constr_cnn_lstm(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                    
                mod_g.set_weights(w_base)
                X_tr_g = y_tr_g = None
                print("        ♻️  Modèle global du pli réutilisé (cache disque, pas de ré-entraînement)")
            except Exception as e_cache:
                print(f"        [Cache] Entrée inutilisable ({e_cache}) -> ré-entraînement.")
                etat = None
        if etat is None:
            y_tr_sub = y.iloc[idx_tr].iloc[idx_t]
            seuils = obtenir_seuils_cibles(y_tr_sub, mode, meta_info=meta_info, y_fallback=y.iloc[idx_tr])
            y_tr_g_raw = appliquer_seuils_cibles(y.iloc[idx_tr], mode, seuils).values
            
            # 🟢 FIX POINT D : Vérification et remapping continu des classes (0..K-1) si une classe manque
            classes_presentes_t = np.sort(np.unique(y_tr_g_raw[idx_t])).astype(int)
            if mode in ['binaire', 'multiclasse'] and len(classes_presentes_t) < 2:
                print(f"        ⚠️ [Pli {fold + 1}] Une seule classe ({classes_presentes_t}) dans idx_t (mode {mode}). Pli ignoré.")
                continue

            nb_classes_pli = 3
            y_tr_g = y_tr_g_raw.copy() # On garde toujours les labels bruts (0, 1, 2)

            if mode == 'multiclasse' and len(classes_presentes_t) < 3:
                print(f"        ℹ️ [Pli {fold + 1}] Seulement {len(classes_presentes_t)}/3 classes dans idx_t ({classes_presentes_t.tolist()}). Le modèle reste figé à 3 classes (géré par class_weight).")
        
            scaler_y = None
            if mode == 'lineaire':
                from sklearn.preprocessing import StandardScaler
                scaler_y = StandardScaler()
                scaler_y.fit(y_tr_g[idx_t].reshape(-1, 1))
                y_tr_g = scaler_y.transform(y_tr_g.reshape(-1, 1)).flatten()
            
            X_tr_g = X_brut[idx_tr].copy()

            nom_modele_dl = meta_info.get("Modèle", "")
            cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
            kwargs = {'validation_data':(X_tr_g[idx_v], y_tr_g[idx_v]), 'callbacks':cb, 'verbose':0}
            
            if mode != 'lineaire': 
                nb_c = 2 if mode == 'binaire' else nb_classes_pli
                array_classes = np.unique(y_tr_g[idx_t])
                if len(array_classes) > 1:
                    cw = compute_class_weight('balanced', classes=array_classes, y=y_tr_g[idx_t])
                    dict_cw = {int(k): float(v) for k, v in zip(array_classes, cw)}
                    for c in range(nb_c):
                        if int(c) not in dict_cw:
                            dict_cw[int(c)] = 1.0
                    kwargs['class_weight'] = dict_cw
                else:
                    kwargs['class_weight'] = {int(c): 1.0 for c in range(nb_c)}
        
            # =========================================================================
            # 📍 VÉRITABLE RANDOM SEARCH DEEP LEARNING INTÉGRÉ
            # =========================================================================
            if meta_info.get("Optimiser_DL", False):
                import random
                # 🟢 Initialisation reproductible
                rng = random.Random(42 + fold)
                meilleur_val_loss = float('inf')
                
                if "NARX" in nom_modele_dl:
                    param_grid = {
                        'lr': [1e-4, 5e-4, 1e-3],
                        'dense_units': [64, 128, 256],
                        'nb_dense': [1, 2, 3],
                        'lags': [10, 50, 100],
                        'l2_reg': [1e-3, 1e-4, 1e-5],
                        'dropout_rate': [0.3, 0.4, 0.5],
                        'batch_size': [16, 32],
                        'epochs': [30, 50]
                    }
                else:
                    param_grid = {
                        'lr': [1e-4, 5e-4, 1e-3],
                        'dropout_rate': [0.3, 0.4, 0.5],
                        'filters': [32, 64, 128],
                        'dense_units': [32, 64, 128],
                        'kernel_size': [3, 5, 7],
                        'batch_size': [16, 32],
                        'epochs': [30, 50, 70]
                    }
                    if "CNN-LSTM" in nom_modele_dl:
                        param_grid['lstm_units'] = [32, 64, 128]
                        param_grid['nb_lstm'] = [1, 2]

                w_base = None
                params_dl = None

                for it in range(5): 
                    p = {k: rng.choice(v) for k, v in param_grid.items()}
                    bs = p.pop('batch_size')
                    ep = p.pop('epochs')
                    
                    if "NARX" in nom_modele_dl:
                        mod_temp = constr_narx(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p)
                    elif "CNN 1D" in nom_modele_dl:
                        mod_temp = constr_cnn_1d(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p)
                    else:
                        mod_temp = constr_cnn_lstm(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p)
                    
                    # 🟢 FIX GPU OOM : Création du flux protégé pour le Random Search
                    train_dataset_rs = tf.data.Dataset.from_tensor_slices(
                        (X_tr_g[idx_t], y_tr_g[idx_t])
                    ).batch(bs).cache().prefetch(tf.data.AUTOTUNE)

                    # 🟢 ACCÉLÉRATION : EarlyStopping adapté pour la recherche
                    # (On arrête vite si les hyperparamètres sont mauvais)
                    early_stop_rs = tf.keras.callbacks.EarlyStopping(
                        monitor='val_loss', # Attention: Il faut que kwargs contienne 'validation_data' ou 'validation_split'
                        patience=3, 
                        restore_best_weights=True
                    )
                    
                    # Gestion propre des callbacks
                    callbacks_rs = [early_stop_rs]
                    if 'callbacks' in kwargs:
                        callbacks_rs.extend(kwargs['callbacks'])
                        kwargs_rs = {k: v for k, v in kwargs.items() if k != 'callbacks'}
                    else:
                        kwargs_rs = kwargs
                    
                    # Entraînement protégé
                    hist = mod_temp.fit(train_dataset_rs, epochs=ep, callbacks=callbacks_rs, **kwargs_rs)
                    
                    if w_base is None:
                        w_base = mod_temp.get_weights()
                        p['batch_size'] = bs
                        p['epochs'] = ep
                        params_dl = p
                    
                    # Récupération de la perte (sécurisée si val_loss n'existe pas)
                    loss_key = 'val_loss' if 'val_loss' in hist.history else 'loss'
                    val_loss = min(hist.history[loss_key])
                    
                    if val_loss < meilleur_val_loss:
                        meilleur_val_loss = val_loss
                        w_base = mod_temp.get_weights()  # Les poids sont extraits sous forme de tableaux NumPy (sécurisés en RAM)
                        p['batch_size'] = bs
                        p['epochs'] = ep
                        params_dl = p
                        
                    # 🟢 PURGE EXPLICITE DU GRAPHE ET DES TENSEURS CACHÉS
                    del mod_temp
                    del hist
                    gc.collect()
                    K.clear_session()
                
                # 🟢 FIX : Reconstruction du modèle global optimal dans la branche IF
                p_arch = {k: v for k, v in params_dl.items() if k not in ['epochs', 'batch_size']}
                if "NARX" in nom_modele_dl:
                    mod_g = constr_narx(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                elif "CNN 1D" in nom_modele_dl:
                    mod_g = constr_cnn_1d(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                else:
                    mod_g = constr_cnn_lstm(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli, **p_arch)
                
                mod_g.set_weights(w_base)
                
            else:
                # 🟢 FIX GPU OOM : On réduit le batch_size à 8 ou 16 
                # Les données physiologiques brutes (X_brut) sont trop lourdes pour des gros batchs
                params_dl = {'epochs': 50, 'batch_size': 16}
                
                if "NARX" in nom_modele_dl:
                    mod_g = constr_narx(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli)
                elif "CNN 1D" in nom_modele_dl:
                    mod_g = constr_cnn_1d(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli)
                else:
                    mod_g = constr_cnn_lstm(X_brut.shape[1], X_brut.shape[2], mode, nb_classes=nb_classes_pli)
                
                
                # 🟢 FIX GPU OOM : On force la création du flux sur le CPU 
                # (empêche TF de copier toute la matrice sur le GPU d'un coup)
                with tf.device('/CPU:0'):
                    train_dataset = tf.data.Dataset.from_tensor_slices(
                        (X_tr_g[idx_t], y_tr_g[idx_t])
                    ).batch(params_dl['batch_size'])

                
                # 🟢 2. Pipeline de données : Le CPU prépare pendant que le GPU calcule
                train_dataset = train_dataset.cache().prefetch(tf.data.AUTOTUNE)
                
                # 🟢 3. Early Stopping : On coupe si le modèle a fini d'apprendre
                early_stop = tf.keras.callbacks.EarlyStopping(
                    monitor='loss', 
                    patience=5,               # Arrête après 5 époques sans amélioration
                    restore_best_weights=True # Restaure l'époque optimale
                )
                
                # Fusion des callbacks (au cas où kwargs en contient déjà)
                callbacks_list = [early_stop]
                if 'callbacks' in kwargs:
                    callbacks_list.extend(kwargs['callbacks'])
                    kwargs_sans_cb = {k: v for k, v in kwargs.items() if k != 'callbacks'}
                else:
                    kwargs_sans_cb = kwargs

                # Entraînement optimisé
                mod_g.fit(train_dataset, epochs=params_dl['epochs'], callbacks=callbacks_list, **kwargs_sans_cb)
                w_base = mod_g.get_weights()

            sauver_cache_global(chemin_cache, {
                "seuils": seuils, "scaler_y": scaler_y, "w_base": w_base,
                "nb_classes_pli": nb_classes_pli,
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
                if len(vrais_b) > 0: mask_test_global[(groupes == s) & np.isin(blocs, vrais_b)] = True
            
            idx_te_clean = np.intersect1d(idx_te, np.where(mask_test_global)[0])
            if len(idx_te_clean) > 0:
                X_b_te = X_brut[idx_te_clean]
                
                # 🟢 FIX GPU OOM : Découpage manuel en batchs (Évite le crash mémoire de TensorFlow)
                preds_list = []
                taille_batch = 32
                for b_start in range(0, len(X_b_te), taille_batch):
                    batch_x = X_b_te[b_start : b_start + taille_batch]
                    preds_list.extend(mod_g(batch_x, training=False).numpy())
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
                X_s, b_s = X_brut[idx_s].copy(), blocs.iloc[idx_s].values
                y_s = appliquer_seuils_cibles(y.iloc[idx_s], mode, seuils).values
                
                if mode == 'lineaire':
                    y_s_scaled = scaler_y.transform(y_s.reshape(-1, 1)).flatten()
                else:
                    y_s_scaled = y_s
                    
                # 🟢 FIX POINTS 3 et 4 : On sépare les "Vrais" essais du Bloc 0 (Familiarisation)
                vrais_blocs = np.sort(np.unique(b_s[b_s > 0]))
                if len(vrais_blocs) <= nb_calib: continue
                
                b_cal = vrais_blocs[:nb_calib] if nb_calib > 0 else []
                b_ev = vrais_blocs[nb_calib:]
                
                # On donne le Bloc 0 (Familiarisation) en "bonus" pour la calibration s'il existe
                if 0 in b_s and nb_calib > 0:
                    b_cal = np.insert(b_cal, 0, 0)
                    
                idx_ev = np.where(np.isin(b_s, b_ev))[0]
                if len(idx_ev) == 0: continue

                mod_g.set_weights(w_base)

                # 🟢 GEL DES COUCHES & COMPILATION (Exécuté 1 seule fois au 1er sujet valide du pli)
                if not modele_recompile:
                    couches_denses = [l for l in mod_g.layers if isinstance(l, Dense)]
                    denses_a_degeler = set(couches_denses[-2:])

                    for layer in mod_g.layers:
                        # 🟢 Dégel de la couche dense finale ET de la couche LayerNormalization
                        layer.trainable = (layer in denses_a_degeler or isinstance(layer, LayerNormalization))

                    if mode == 'lineaire':
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0), loss=tf.keras.losses.Huber())
                    elif mode == 'binaire':
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss='binary_crossentropy')
                    else:
                        mod_g.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss='sparse_categorical_crossentropy')
                    modele_recompile = True
                
                # 3. Entraînement de calibration du sujet
                idx_cal = np.where(np.isin(b_s, b_cal))[0]
                    
                # 🟢 CORRECTION : Callback agressif anti-oubli catastrophique
                cb_calib = [EarlyStopping(monitor='loss', patience=3, min_delta=0.001, restore_best_weights=True)]
                                        
                if len(idx_cal) > 0: 
                    taille_batch = min(16, max(1, len(idx_cal)))
                    
                    if meta_info.get("Optimiser_DL", False):
                        meilleur_loss_calib = float('inf')
                        meilleurs_poids_sujet = None
                        
                        for lr_test in [1e-4, 5e-4, 1e-3]:
                            mod_g.set_weights(w_base)
                            mod_g.optimizer.learning_rate.assign(lr_test)
                            
                            # 🟢 CORRECTION : Purge du momentum au début strict de chaque essai
                            if hasattr(mod_g.optimizer, 'variables'):
                                vars_opt = mod_g.optimizer.variables() if callable(mod_g.optimizer.variables) else mod_g.optimizer.variables
                                for var in vars_opt:
                                    var.assign(tf.zeros_like(var))
                            if hasattr(mod_g.optimizer, 'iterations'):
                                mod_g.optimizer.iterations.assign(0)
                            
                            # 🟢 CORRECTION : epochs=10 + callbacks=cb_calib
                            hist = mod_g.fit(X_s[idx_cal], y_s_scaled[idx_cal], epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                            loss_calib = hist.history['loss'][-1]
                            
                            if loss_calib < meilleur_loss_calib:
                                meilleur_loss_calib = loss_calib
                                meilleurs_poids_sujet = mod_g.get_weights()

                            # 🟢 SUPPRESSION DE L'HISTORIQUE LOCAL POUR LIBÉRER LA VRAM
                            del hist
                            gc.collect()
                            
                        # Code corrigé :
                        if meilleurs_poids_sujet is not None:
                            mod_g.set_weights(meilleurs_poids_sujet)
                        else:
                            mod_g.set_weights(w_base) # Retour à la case départ si tout a échoué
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
                        # 🟢 CORRECTION : epochs=10 + callbacks=cb_calib
                        mod_g.fit(X_s[idx_cal], y_s_scaled[idx_cal], epochs=10, batch_size=taille_batch, callbacks=cb_calib, verbose=0)
                preds = mod_g(X_s[idx_ev], training=False).numpy()
                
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
                print(f"        [Erreur Sujet] Échec DL Brut pour le sujet {sujet} : {e}")
                continue
            
        del mod_g, w_base
        X_tr_g = y_tr_g = None
        K.clear_session()
        gc.collect()
            
    meta_info["_sujets"] = t_sujet; meta_info["_blocs"] = t_bloc
    return calculer_metriques(y_vrai, y_pred, y_prob, mode, meta_info)