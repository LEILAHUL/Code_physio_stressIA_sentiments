import pathlib
import json
import re
import numpy as np
import pandas as pd

def charger_scores_questionnaires(dossier_socio: str, dossier_lsl: str = "Logs_LSL") -> pd.DataFrame:
    """Charge, inverse les items requis et agrège les scores de questionnaires.

    Parcourt les fichiers ``*_questionnaires.json`` d'un dossier, aligne les
    réponses sur les blocs via les logs LSL (ou, en repli, par clustering
    temporel si 10 clusters exacts sont détectés), et calcule ``Score_Confiance``,
    ``Score_SoA``, ``Score_TiA`` et ``Score_VAS``.

    Args:
        dossier_socio (str): Dossier contenant les fichiers JSON de questionnaires.
        dossier_lsl (str, optional): Dossier contenant les fichiers ``.jsonl``
            de synchronisation LSL. Par défaut ``"Logs_LSL"``.

    Returns:
        pd.DataFrame: Tableau des scores par ``participant_id`` et
            ``occurrence_bloc``, incluant ``Mode_Synchro``.
    """
    records = []
    dossier = pathlib.Path(dossier_socio)
    dossier_lsl_path = pathlib.Path(dossier_lsl)

    ITEMS_A_INVERSER = ["senseOfAgency_item2", "senseOfAgency_item3", "senseOfAgency_item6",
                        "trustInAuto_item4", "trustInAuto_item6", "trustInAuto_item8",
                        "trustInAuto_item13", "trustInAuto_item14"]

    def safe_float(valeur):
        try: return float(valeur)
        except: return np.nan

    def traiter_soa(cle, val):
        v = safe_float(val)
        if np.isnan(v): return v
        return 8.0 - v if cle in ITEMS_A_INVERSER else v

    def traiter_tia(cle, val):
        v = safe_float(val)
        if np.isnan(v): return v
        return 6.0 - v if cle in ITEMS_A_INVERSER else v

    for fichier_json in dossier.glob("*_questionnaires.json"):
        try:
            match = re.search(r'participant_?(\d+)', fichier_json.name.lower())
            if not match: continue
            pid_num = match.group(1)
            pid = f"participant_{pid_num}"

            blocs_info = []
            lsl_files = list(dossier_lsl_path.glob(f"*participant_{pid_num}_*.jsonl"))

            if lsl_files:
                with open(lsl_files[0], 'r', encoding='utf-8') as f_lsl:
                    dernier_vas_ended_ts = None
                    
                    for line in f_lsl:
                        if not line.strip(): continue
                        try:
                            entry = json.loads(line)
                            tag = entry.get("msg", {}).get("tag", "")
                            ts = entry.get("msg", {}).get("timestamp")

                            if ts is not None:
                                tag_lower = str(tag).lower()
                                if "vas ended" in tag_lower:
                                    dernier_vas_ended_ts = ts
                                elif "familiarisation ended" in tag_lower:
                                    if dernier_vas_ended_ts is not None:
                                        if not any(b["occ"] == 0 for b in blocs_info):
                                            blocs_info.append({"occ": 0, "ts": dernier_vas_ended_ts})
                                elif "bloc start" in tag_lower:
                                    # 🟢 FIX POINT 1 : Numérotation absolue lue DIRECTEMENT dans les data JSON
                                    bloc_num = entry.get("msg", {}).get("data", {}).get("Bloc")
                                    if bloc_num is not None:
                                        try:
                                            # 🟢 SHIFT +1 : On traduit l'indexation machine (0) en indexation humaine (1-8)
                                            occ_absolue = int(bloc_num) + 1
                                            
                                            # 🟢 FIX POINT 3 : Garde contre les doublons (ex: retransmission LSL)
                                            if not any(b["occ"] == occ_absolue for b in blocs_info):
                                                blocs_info.append({"occ": occ_absolue, "ts": ts})
                                            else:
                                                print(f"      [Info LSL] Doublon ignoré pour le bloc {occ_absolue} ({pid})")
                                        except (ValueError, TypeError):
                                            print(f"      [Alerte LSL] Numéro de bloc illisible pour {pid} : {bloc_num}")
                                    else:
                                        # 🟢 FIX POINT 2 : Suppression du skip silencieux
                                        print(f"      [Alerte LSL] Clé 'Bloc' absente dans le JSON pour {pid}")

                        except Exception as e:
                            # 🟢 FIX POINT 5 : Fin des erreurs silencieuses
                            print(f"      [Alerte LSL] Erreur de parsing JSONL sur {pid} : {e}")
                            continue

            blocs_info.sort(key=lambda x: x["ts"])

            with open(fichier_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list): continue

            q_conf = sorted([x for x in data if x.get("questionnaire") == "ConfianceEnSoiTrust"], key=lambda x: x.get("timestamp", 0))
            q_soa = sorted([x for x in data if x.get("questionnaire") == "SenseOfAgency"], key=lambda x: x.get("timestamp", 0))
            q_tia = sorted([x for x in data if x.get("questionnaire") in ["TiA_2Items", "TiA_17Items"]], key=lambda x: x.get("timestamp", 0))
            # 🟢 NOUVEAU : Extraction du questionnaire VAS
            q_vas = sorted([x for x in data if x.get("questionnaire") == "VAS"], key=lambda x: x.get("timestamp", 0))
            
            # =========================================================================
            # 🟢 FIX 5 & 6 : CHEMIN DE REPLI (CLUSTERING TEMPOREL ROBUSTE ET SÉCURISÉ)
            # =========================================================================
            if not blocs_info:
                toutes_reponses = q_conf + q_soa + q_tia + q_vas
                toutes_reponses.sort(key=lambda x: x.get("timestamp", 0))
                
                clusters = []
                for rep in toutes_reponses:
                    ts = rep.get("timestamp", 0)
                    if not clusters:
                        clusters.append([rep])
                    else:
                        ts_dernier = clusters[-1][-1].get("timestamp", 0)
                        ts_debut   = clusters[-1][0].get("timestamp", 0)

                        meme_bloc = (ts - ts_dernier < 120000) and (ts - ts_debut < 300000)
                        if clusters and meme_bloc:
                            clusters[-1].append(rep)
                        else:
                            clusters.append([rep])
                
                # 🟢 LOGIQUE DE SÉCURITÉ STRICTE
                if len(clusters) == 10:
                    print(f"    ⚠️ [MODE DÉGRADÉ] {pid} : Fichier LSL introuvable. "
                          f"Mais 10 blocs parfaits détectés. Reconstitution acceptée.")
                    
                    for i, cluster in enumerate(clusters):
                        if i == 5:
                            continue  # Tâche arithmétique isolée et ignorée
                        
                        occ_bloc = i if i < 5 else (i - 1)
                        rec = {"participant_id": pid, "occurrence_bloc": occ_bloc, "Mode_Synchro": "Heuristique"}
                        
                        q_c = next((q for q in cluster if q.get("questionnaire") == "ConfianceEnSoiTrust"), None)
                        if q_c:
                            vals = [safe_float(q_c.get("responses", {})[k]) for k in ["Confidence", "Trust"] if k in q_c.get("responses", {})]
                            vals_propres = [v for v in vals if not np.isnan(v)]
                            rec["Score_Confiance"] = np.mean(vals_propres) if vals_propres else np.nan

                        q_s = next((q for q in cluster if q.get("questionnaire") == "SenseOfAgency"), None)
                        if q_s:
                            vals = [traiter_soa(k, v["Valeur"]) for k, v in q_s.get("responses", {}).items() if "Valeur" in v]
                            rec["Score_SoA"] = sum(vals) if len([v for v in vals if not np.isnan(v)]) == 7 else np.nan

                        q_t = next((q for q in cluster if q.get("questionnaire") in ["TiA_2Items", "TiA_17Items"]), None)
                        if q_t:
                            vals = [traiter_tia(k, v["Valeur"]) for k, v in q_t.get("responses", {}).items() if "Valeur" in v]
                            vals_propres = [v for v in vals if not np.isnan(v)]
                            rec["Score_TiA"] = np.mean(vals_propres) if vals_propres else np.nan
                            
                        q_v = next((q for q in cluster if q.get("questionnaire") == "VAS"), None)
                        if q_v:
                            val = safe_float(q_v.get("responses"))
                            rec["Score_VAS"] = val if not np.isnan(val) else np.nan
                            
                        records.append(rec)
                else:
                    print(f"    ❌ [REJET] {pid} : Fichier LSL introuvable et compte anormal ({len(clusters)} blocs vs 10 attendus). "
                          f"Participant écarté pour prévenir la désynchronisation.")
                
                continue # On passe au participant suivant dans tous les cas sans LSL
            
            # =========================================================================
            # CHEMIN NORMAL (AVEC LSL)
            # =========================================================================
            for idx, bloc in enumerate(blocs_info):
                t_bloc_actuel = bloc["ts"]
                occ_actuelle = bloc["occ"]
                
                t_bloc_suivant = blocs_info[idx + 1]["ts"] if idx + 1 < len(blocs_info) else float('inf')
                rec = {"participant_id": pid, "occurrence_bloc": occ_actuelle, "Mode_Synchro": "LSL_Précis"}

                def trouver_quest_dans_fenetre(liste_quest):
                    marge_securite = -5000.0 
                    valides = [q for q in liste_quest if (t_bloc_actuel - marge_securite) <= q.get("timestamp", 0) < t_bloc_suivant]
                    return valides[0] if valides else None

                q_c = trouver_quest_dans_fenetre(q_conf)
                if q_c:
                    vals = [safe_float(q_c.get("responses", {})[k]) for k in ["Confidence", "Trust"] if k in q_c.get("responses", {})]
                    vals_propres = [v for v in vals if not np.isnan(v)]
                    rec["Score_Confiance"] = np.mean(vals_propres) if vals_propres else np.nan

                q_s = trouver_quest_dans_fenetre(q_soa)
                if q_s:
                    vals = [traiter_soa(k, v["Valeur"]) for k, v in q_s.get("responses", {}).items() if "Valeur" in v]
                    rec["Score_SoA"] = sum(vals) if len([v for v in vals if not np.isnan(v)]) == 7 else np.nan

                q_t = trouver_quest_dans_fenetre(q_tia)
                if q_t:
                    vals = [traiter_tia(k, v["Valeur"]) for k, v in q_t.get("responses", {}).items() if "Valeur" in v]
                    vals_propres = [v for v in vals if not np.isnan(v)]
                    rec["Score_TiA"] = np.mean(vals_propres) if vals_propres else np.nan
                    
                # 🟢 NOUVEAU : Lecture du score VAS
                q_v = trouver_quest_dans_fenetre(q_vas)
                if q_v:
                    val = safe_float(q_v.get("responses"))
                    rec["Score_VAS"] = val if not np.isnan(val) else np.nan

                records.append(rec)

        except Exception as e:
            print(f"    ⚠️ Erreur critique de lecture pour {fichier_json.name} : {e}")
            continue

    return pd.DataFrame(records)