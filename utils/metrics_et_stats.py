"""
MODULE : metrics_et_stats.py
Gère le calcul des métriques d'évaluation (Régression/Classification),
les corrections statistiques (FDR) et l'exportation vers Excel.
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import (mean_absolute_error, r2_score, mean_squared_error,
                             accuracy_score, confusion_matrix, f1_score, 
                             cohen_kappa_score, roc_auc_score,
                             matthews_corrcoef, average_precision_score)
from openpyxl.styles import PatternFill, Font

def calculer_metriques(y_vrai, y_pred, y_prob, mode, meta_dict):
    """
    Aggrège et calcule l'ensemble des métriques de performance du modèle évalué.
    Gère automatiquement le type d'évaluation (Régression vs Classification).
    
    Args:
        y_vrai (list ou np.ndarray): Les vraies valeurs ou classes réelles.
        y_pred (list ou np.ndarray): Les prédictions générées par le modèle.
        y_prob (list): Les probabilités prédites (nécessaires pour l'AUC ROC en classification).
        mode (str): Type de tâche ('lineaire', 'binaire', 'multiclasse').
        meta_dict (dict): Dictionnaire de base contenant les informations du modèle testé.
        
    Returns:
        dict: Le dictionnaire `meta_dict` enrichi de toutes les métriques de performance, 
              prêt à être converti en DataFrame/Excel.
    """
    res = meta_dict.copy()
    res["Volume_Testé"] = len(y_vrai)
    if len(y_vrai) == 0: return res
    
    y_vrai, y_pred = np.array(y_vrai), np.array(y_pred)
    sujets = np.array(meta_dict.get("_sujets", []))
    
    # 🟢 CORRECTION : Bootstrap plus robuste (1000 itérations, seed fixe pour la stabilité)
    def _bootstrap_ci(metric_func, is_pct=False, **kwargs):
        """Estime un intervalle de confiance à 95 % par bootstrap groupé par sujet (1000 tirages)."""
        if len(np.unique(sujets)) < 3: return "N/A"
        scores = []
        uniques = np.unique(sujets)
        rng = np.random.default_rng(42) # Seed fixe pour éviter les fluctuations des CI
        
        for _ in range(1000): # 1000 itérations pour des percentiles 2.5/97.5 fiables
            sample_subjs = rng.choice(uniques, size=len(uniques), replace=True)
            idx = np.concatenate([np.where(sujets == s)[0] for s in sample_subjs])
            if len(idx) > 0:
                try:
                    sc = metric_func(y_vrai[idx], y_pred[idx], **kwargs)
                    scores.append(sc * 100 if is_pct else sc)
                except ValueError: 
                    pass # Évite le crash si une seule classe est présente dans le tirage
        if len(scores) < 10: return "N/A" # Sécurité
        return f"[{np.percentile(scores, 2.5):.1f} - {np.percentile(scores, 97.5):.1f}]"

    if len(np.unique(sujets)) > 1 and len(sujets) == len(y_vrai):
        df_stats = pd.DataFrame({'y_v': y_vrai, 'y_p': y_pred, 's': sujets})
        df_group = df_stats.groupby('s').mean()
        y_v_stat, y_p_stat = df_group['y_v'].values, df_group['y_p'].values
        # 🟢 CORRECTION : Suppression du np.round() qui créait des ex-aequo massifs
        y_p_stat_class = y_p_stat 
        y_v_stat_class = y_v_stat
    else:
        df_stats = None
        y_v_stat, y_p_stat = y_vrai, y_pred
        y_p_stat_class, y_v_stat_class = y_pred, y_vrai

    if mode == 'lineaire':
        erreurs_abs = np.abs(y_vrai - y_pred)
        idx_max = np.argmax(erreurs_abs)
        if np.std(y_v_stat) > 0 and np.std(y_p_stat) > 0:
            corr_r, p_val = stats.pearsonr(y_v_stat, y_p_stat)
        else:
            corr_r, p_val = 0.0, 1.0 
        res.update({
            "MAE": round(mean_absolute_error(y_vrai, y_pred), 2),
            "MAE_CI_95": _bootstrap_ci(mean_absolute_error),
            "RMSE": round(np.sqrt(mean_squared_error(y_vrai, y_pred)), 2),
            "R2": round(r2_score(y_vrai, y_pred), 2),
            "Pearson_r": round(corr_r, 3), "p_value_brute": p_val, 
            "Erreur_Max": round(erreurs_abs[idx_max], 2),
            "Sujet_Erreur_Max": sujets[idx_max] if len(sujets)>0 else "N/A"
        })
    elif mode == 'binaire':
        cm = confusion_matrix(y_vrai, y_pred, labels=[0, 1])
        
        # 🟢 CORRECTION STATISTIQUE BINAIRE : Utilisation de y_prob au lieu de y_pred
        if df_stats is not None and len(y_prob) == len(y_vrai):
            # On recrée un df incluant les probabilités
            df_bin = pd.DataFrame({'s': sujets, 'y_v': y_vrai, 'y_prob': y_prob})
            df_bin_agg = df_bin.groupby(['s', 'y_v'])['y_prob'].mean().reset_index()
            preds_vrai_0 = df_bin_agg.loc[df_bin_agg['y_v'] == 0, 'y_prob'].values
            preds_vrai_1 = df_bin_agg.loc[df_bin_agg['y_v'] == 1, 'y_prob'].values
        else:
            preds_vrai_0 = np.array(y_prob)[y_vrai == 0] if len(y_prob) == len(y_vrai) else np.array([])
            preds_vrai_1 = np.array(y_prob)[y_vrai == 1] if len(y_prob) == len(y_vrai) else np.array([])

        try:
            # On exige au moins 2 observations par groupe pour que le test ait du sens
            if len(preds_vrai_0) >= 2 and len(preds_vrai_1) >= 2:
                # Vérification de la variance : si toutes les prédictions sont identiques, le test est inutile
                if np.std(preds_vrai_0) > 0 or np.std(preds_vrai_1) > 0:
                    _, p_val = stats.mannwhitneyu(preds_vrai_1, preds_vrai_0, alternative='two-sided')
                else:
                    p_val = 1.0 # Variance nulle = aucune différence statistiquement significative
            else:
                p_val = 1.0
        except ValueError: 
            p_val = 1.0
            
        try:
            if len(y_prob) == len(y_vrai) and len(np.unique(y_vrai)) == 2:
                auc_val = round(roc_auc_score(y_vrai, y_prob), 2)
                ap_val = round(average_precision_score(y_vrai, y_prob), 2)
            else:
                auc_val = np.nan
                ap_val = np.nan
        except ValueError:
            auc_val = np.nan
            ap_val = np.nan

        res.update({
            "Accuracy_pct": round(accuracy_score(y_vrai, y_pred) * 100, 1),
            "Accuracy_CI_95": _bootstrap_ci(accuracy_score, is_pct=True),
            "F1_Score": round(f1_score(y_vrai, y_pred, zero_division=0), 2),
            "Kappa": round(cohen_kappa_score(y_vrai, y_pred), 2),
            "AUC_ROC": auc_val,
            "Average_Precision": ap_val,
            "MCC": round(matthews_corrcoef(y_vrai, y_pred), 2),
            "MWU_p_value_brute": p_val, 
            "VN": cm[0,0], "FP": cm[0,1], "FN": cm[1,0], "VP": cm[1,1]
        })
    elif mode == 'multiclasse':
        cm = confusion_matrix(y_vrai, y_pred, labels=[0, 1, 2])
        if (np.std(y_p_stat_class) > 0 and np.std(y_v_stat_class) > 0):
            corr_rho, p_val = stats.spearmanr(y_v_stat_class, y_p_stat_class)
        else:
            corr_rho, p_val = 0.0, 1.0
            
        res.update({
            "Accuracy_pct": round(accuracy_score(y_vrai, y_pred) * 100, 1),
            "Accuracy_CI_95": _bootstrap_ci(accuracy_score, is_pct=True),
            "F1_Macro": round(f1_score(y_vrai, y_pred, labels=[0, 1, 2], average='macro', zero_division=0), 2),
            "MCC": round(matthews_corrcoef(y_vrai, y_pred), 2),
            "Kappa_Quad": round(cohen_kappa_score(y_vrai, y_pred, labels=[0, 1, 2], weights='quadratic'), 2),
            "Spearman_rho": round(corr_rho, 3), "p_value_brute": p_val, 
            "Matrice_Confusion": f"Vrai 0:{cm[0]}, Vrai 1:{cm[1]}, Vrai 2:{cm[2]}"
        })
    res.pop("_sujets", None); res.pop("_blocs", None)
    return res

def appliquer_correction_fdr(resultats_dict, granularite="questionnaire"):
    """
    Applique la correction Benjamini-Hochberg (FDR) sur les p-values brutes (`p_value_brute` et
    `MWU_p_value_brute`) regroupées selon la granularité choisie.

    Args:
        resultats_dict (dict[str, list[dict]]): Résultats indexés par mode (`lineaire`, `binaire`, `multiclasse`).
        granularite (str): Périmètre de regroupement : `'questionnaire'`, `'global'` ou `'dataset'`.

    Returns:
        dict[str, list[dict]]: Dictionnaire enrichi des colonnes `*_FDR` et métadonnées associées.
    """
    from statsmodels.stats.multitest import multipletests

    if granularite not in ("questionnaire", "global", "dataset"):
        raise ValueError("granularite doit valoir 'questionnaire', 'global' ou 'dataset'")

    for mode, liste_res in resultats_dict.items():
        if not liste_res: continue
        
        groupes_contexte = {}
        for i, r in enumerate(liste_res):
            quest_brut = str(r.get("Nom_Questionnaire_Brut", r.get("Questionnaire", "N/A")))
            quest_compose = str(r.get("Questionnaire", "N/A"))

            if granularite == "global":
                cle_contexte = "TOUS_LES_TESTS"
            elif granularite == "questionnaire":
                cle_contexte = quest_brut
            else: 
                dataset = str(r.get("Information_DataSet", "N/A"))
                duree = str(r.get("Duree_Fenetre_sec", "N/A"))
                nb_fen = str(r.get("Nb_Fenetres_par_Bloc", "N/A"))
                cle_contexte = f"{dataset}_{duree}s_{nb_fen}w_{quest_compose}"

            if cle_contexte not in groupes_contexte:
                groupes_contexte[cle_contexte] = []
            groupes_contexte[cle_contexte].append(i)

        for cle_contexte, idxs_contexte in groupes_contexte.items():
            for key_p in ["p_value_brute", "MWU_p_value_brute"]:
                entries = [(i, liste_res[i][key_p]) for i in idxs_contexte 
                           if key_p in liste_res[i] and liste_res[i].get(key_p) is not None and not pd.isna(liste_res[i].get(key_p))]
                
                if not entries: continue

                idxs_valides, p_vals = zip(*entries)
                p_vals_arr = np.array(p_vals, dtype=float)
                
                try:
                    _, p_adj, _, _ = multipletests(p_vals_arr, method='fdr_bh')
                    nom_final = "p_value_FDR" if key_p == "p_value_brute" else "MWU_p_value_FDR"
                    
                    for i, p_corr in zip(idxs_valides, p_adj):
                        # 🟢 CORRECTION : On arrondit le résultat final ici
                        liste_res[i][nom_final] = round(p_corr, 4)
                        # Et on arrondit proprement la valeur brute d'origine pour l'Excel sans altérer le calcul
                        if isinstance(liste_res[i][key_p], float):
                            liste_res[i][key_p] = round(liste_res[i][key_p], 4)
                            
                        liste_res[i]["FDR_Taille_Famille"] = len(p_vals_arr)
                        liste_res[i]["FDR_Granularite"] = granularite
                        liste_res[i]["FDR_Cle_Contexte"] = cle_contexte
                except Exception as e:
                    print(f"⚠️ Erreur mineure lors de la correction FDR ({cle_contexte}) : {e}")

    return resultats_dict

def sauvegarder_resultats_excel(resultats_dict, nom_fichier, fdr_granularite="questionnaire"):
    """
    Exécute la correction statistique finale (FDR), structure les DataFrames, 
    applique les styles visuels (couleurs, en-têtes gras) et exporte 
    la totalité du dictionnaire vers le fichier Excel (Écrase et Remplace).
    
    Args:
        resultats_dict (dict): Les données à exporter triées par mode.
        nom_fichier (str): Nom et chemin du fichier Excel de destination.
        fdr_granularite (str): Voir `appliquer_correction_fdr` ("questionnaire" par défaut,
            recommandé ; "global" pour une correction encore plus conservatrice ;
            "dataset" pour reproduire l'ancien comportement, à des fins de comparaison
            uniquement — NE PAS utiliser pour un résultat final rapporté).
    """
    resultats_dict = appliquer_correction_fdr(resultats_dict, granularite=fdr_granularite)
    try:
        with pd.ExcelWriter(nom_fichier, engine='openpyxl') as writer:
            onglets = [("Linéaire", resultats_dict["lineaire"]), 
                       ("Binaire", resultats_dict["binaire"]), 
                       ("Conteneur", resultats_dict["multiclasse"])]
            
            fill_header = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
            font_header = Font(color="FFFFFF", bold=True)
            fill_col_impaire = PatternFill(start_color="EBF1DE", end_color="EBF1DE", fill_type="solid")
            fill_col_paire = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
            
            # 🟢 AJOUT : On mémorise si on a écrit au moins un onglet
            feuille_creee = False 
            
            for nom_onglet, donnees_onglet in onglets:
                if donnees_onglet:
                    feuille_creee = True # 🟢 AJOUT
                    df_export = pd.DataFrame(donnees_onglet)
                    
                    colonnes_historique_de_base = ["Top_10_Features_Stables", "Historique_SelectKBest_Detaillé"]
                    
                    # 🟢 FIX DOUBLONS & RECONSTRUCTION : Fusionner l'historique lu du fichier Excel avec les nouveaux résultats
                    for base_col in colonnes_historique_de_base:
                        part_cols = [c for c in df_export.columns if c.startswith(f"{base_col}_Part_")]
                        if part_cols:
                            import re
                            
                            # 🟢 SÉCURITÉ ANTI-CRASH (Regex) : Ignore les ".1" ajoutés par Pandas sur les anciens doublons
                            def extract_part_number(col_name):
                                """Extrait le numéro de segment `N` dans un nom de colonne `*_Part_N`."""
                                match = re.search(r'_Part_(\d+)', col_name)
                                return int(match.group(1)) if match else 999
                                
                            part_cols_sorted = sorted(part_cols, key=extract_part_number)
                            
                            def merge_parts(row):
                                """Concatène les fragments textuels non vides d'une ligne dans l'ordre."""
                                return ''.join(str(v) for v in row if pd.notna(v) and str(v) not in ["nan", "NaN", ""])
                                
                            reconstructed = df_export[part_cols_sorted].apply(merge_parts, axis=1)
                            
                            if base_col in df_export.columns:
                                df_export[base_col] = df_export[base_col].apply(
                                    lambda x: str(x) if pd.notna(x) and str(x) not in ["nan", "NaN", ""] else ""
                                )
                                df_export[base_col] = df_export[base_col] + reconstructed
                            else:
                                df_export[base_col] = reconstructed
                                
                            # On détruit les vieux morceaux : il n'y aura plus de doublons lors du nouveau découpage
                            df_export = df_export.drop(columns=part_cols)
                    
                    # 🟢 Ajout de la colonne identifiant le mode d'analyse
                    df_export["Mode_Analyse"] = nom_onglet
                    
                    colonnes_prioritaires = [
                        "Mode_Analyse", "Information_DataSet", "Duree_Fenetre_sec", "Nb_Fenetres_par_Bloc", 
                        "Questionnaire", "Modèle", "Type_Données", "Nb_Blocs_Calibration", "Volume_Testé",
                        "Temps_Execution_sec"
                    ]

                    # 🟢 NOUVEAU : ÉTALEMENT DES TEXTES (Remplace l'ancienne troncature destructive)
                    LIMITE_EXCEL = 30000 
                    colonnes_etalees_fin = [] 
                    nouvelles_colonnes_dict = {} # Stockage temporaire pour éviter la fragmentation
                    cols_a_supprimer = []
                    
                    for col in list(df_export.columns):
                        # On cible l'historique d'origine
                        if col in colonnes_historique_de_base:
                            max_len = df_export[col].apply(lambda x: len(str(x)) if isinstance(x, str) else 0).max()
                            
                            if max_len > LIMITE_EXCEL:
                                nb_chunks = (int(max_len) // LIMITE_EXCEL) + 1
                                for i in range(nb_chunks):
                                    col_chunk_name = f"{col}_Part_{i+1}"
                                    nouvelles_colonnes_dict[col_chunk_name] = df_export[col].apply(
                                        lambda x: str(x)[i*LIMITE_EXCEL : (i+1)*LIMITE_EXCEL] if isinstance(x, str) else (x if i == 0 else "")
                                    )
                                    colonnes_etalees_fin.append(col_chunk_name)
                                
                                # On note la colonne source pour la supprimer plus tard
                                cols_a_supprimer.append(col)
                            else:
                                colonnes_etalees_fin.append(col)

                    # 🟢 FIX PANDAS FRAGMENTATION : Concaténation en une seule fois
                    if nouvelles_colonnes_dict:
                        df_nouvelles_cols = pd.DataFrame(nouvelles_colonnes_dict)
                        df_export = pd.concat([df_export, df_nouvelles_cols], axis=1)
                        
                    if cols_a_supprimer:
                        df_export = df_export.drop(columns=cols_a_supprimer)

                    # 🟢 SÉCURITÉ ANTI-CRASH GÉNÉRALE (Pour les autres colonnes)
                    for col in df_export.select_dtypes(include=[object, "string"]):
                        if col not in colonnes_etalees_fin:
                            df_export[col] = df_export[col].apply(
                                lambda x: str(x)[:32000] + "... [TRONQUÉ]" if isinstance(x, str) and len(str(x)) > 32000 else x
                            )

                    # 🟢 PURGE DES ANCIENS FRAGMENTS FANTÔMES (qui polluent l'ordre)
                    colonnes_a_garder_mid = []
                    for c in df_export.columns:
                        if c not in colonnes_prioritaires and c not in colonnes_etalees_fin:
                            if "Historique_SelectKBest_Detaillé_Part_" in c:
                                df_export = df_export.drop(columns=[c])
                            else:
                                colonnes_a_garder_mid.append(c)

                    # 🟢 RÉORGANISATION FINALE SANS FAILLE
                    ordre_final = [c for c in colonnes_prioritaires if c in df_export.columns]
                    
                    # 🟢 Les métriques (RMSE, Acc, p-value...)
                    ordre_final += colonnes_a_garder_mid
                    
                    # 🟢 Le Top 10 et les morceaux d'historique (bien ordonnés) TOUT À LA FIN
                    colonnes_etalees_fin_triees = sorted(
                        [c for c in colonnes_etalees_fin if c in df_export.columns],
                        key=lambda x: (x.split('_Part_')[0], int(x.split('_Part_')[1])) if '_Part_' in x else (x, 0)
                    )
                    ordre_final += colonnes_etalees_fin_triees
                    
                    df_export = df_export[ordre_final]
                    df_export.to_excel(writer, sheet_name=nom_onglet, index=False)
                    worksheet = writer.sheets[nom_onglet]
                    
                    for col_idx, col_name in enumerate(df_export.columns, 1):
                        cell = worksheet.cell(row=1, column=col_idx)
                        cell.fill = fill_header; cell.font = font_header
                        col_fill = fill_col_paire if col_idx % 2 == 0 else fill_col_impaire
                        for row_idx in range(2, len(df_export) + 2):
                            worksheet.cell(row=row_idx, column=col_idx).fill = col_fill
                            
            # 🟢 SÉCURITÉ ANTI-CRASH EXCEL : Si les résultats sont totalement vides
            if not feuille_creee:
                pd.DataFrame({"Information": ["Aucun résultat généré ou historique purgé."]}).to_excel(writer, sheet_name="Vide", index=False)
                
        print(f"   [💾 Checkpoint] Sauvegarde réussie dans {nom_fichier}.")
    except Exception as e:
        print(f"   [⚠️ ERREUR] Sauvegarde échouée : {e}")