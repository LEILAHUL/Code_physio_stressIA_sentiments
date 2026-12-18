import json
import re
from datetime import datetime
import pandas as pd

def injecter_evenements_ecg(fichier_ecg: str, fichier_jsonl: str, fichier_sortie: str):
    """Synchronise et injecte les événements JSONL dans un export ECG AcqKnowledge.

    Lit l'horodatage de début dans l'en-tête du fichier ``.txt``, convertit les
    timestamps ISO des événements en temps relatif (``t_acq``), injecte chaque
    événement sur l'échantillon le plus proche (avec décalage anti-écrasement),
    puis exporte le résultat en CSV.

    Args:
        fichier_ecg (str): Chemin vers l'export AcqKnowledge (``.txt``).
        fichier_jsonl (str): Chemin vers le journal d'événements JSONL.
        fichier_sortie (str): Chemin du fichier CSV de sortie.

    Raises:
        ValueError: Si la mention ``"Enregistrement sur:"`` ou son horodatage
            est introuvable dans l'en-tête ECG.
    """
    print("1. Lecture de l'en-tête ECG et extraction de l'horodatage...")
    heure_debut_ecg = None
    index_entete = 0
    
    with open(fichier_ecg, 'r', encoding='utf-8', errors='replace') as f:
        for i, ligne in enumerate(f):
            # Recherche de la ligne contenant l'heure de début
            if "Enregistrement sur:" in ligne:
                match = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)', ligne)
                if match:
                    heure_debut_ecg = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S.%f")
            
            # Fin de l'en-tête détectée, on note l'index de cette ligne
            if ligne.startswith("sec\t") or ligne.startswith("sec,"):
                index_entete = i
                break

    if not heure_debut_ecg:
        raise ValueError("Impossible de trouver 'Enregistrement sur:' dans l'en-tête de l'ECG.")
        
    print(f"   -> Heure de début ECG trouvée : {heure_debut_ecg}")

    print("2. Chargement des données ECG...")
    # skiprows=index_entete permet de sauter tout ce qui est AVANT la ligne "sec"
    df_ecg = pd.read_csv(fichier_ecg, sep='\t', skiprows=index_entete, low_memory=False)
    
    # Sécurité : on retire les éventuels espaces invisibles autour des noms de colonnes
    df_ecg.columns = df_ecg.columns.str.strip()
    
    # Renommer la colonne 'sec' en 't_acq'
    if 'sec' in df_ecg.columns:
        df_ecg.rename(columns={'sec': 't_acq'}, inplace=True)
    
    # On force la conversion de la colonne 't_acq' en numérique
    df_ecg['t_acq'] = pd.to_numeric(df_ecg['t_acq'], errors='coerce')
    
    # On supprime toutes les lignes où 't_acq' est NaN (nettoie la ligne "samples")
    df_ecg = df_ecg.dropna(subset=['t_acq']).reset_index(drop=True)
    
    # Nettoyage d'une éventuelle colonne vide à la fin (due à une tabulation finale)
    if df_ecg.columns[-1].startswith("Unnamed") or df_ecg.iloc[:, -1].isna().all():
        df_ecg = df_ecg.iloc[:, :-1]
    
    # Création des nouvelles colonnes pour les événements
    col_text = "fnirs_Event_text"
    col_num = "fnirs_Event"
    df_ecg[col_text] = ""
    df_ecg[col_num] = ""  # Initialisé vide pour ne pas polluer les données

    print("3. Traitement du fichier JSONL et injection des événements...")
    evenements_ajoutes = 0
    evenements_hors_limites = 0
    
    with open(fichier_jsonl, 'r', encoding='utf-8') as f:
        for ligne in f:
            if not ligne.strip():
                continue
                
            try:
                obj = json.loads(ligne.strip())
                heure_event = datetime.fromisoformat(obj['t'])
                
                # Calcul de la différence en secondes
                temps_relatif = (heure_event - heure_debut_ecg).total_seconds()
                
                # Extraction du message et du code numérique
                msg = obj.get("msg", {})
                code = obj.get("code", "")
                
                # Création du JSON compressé pour le texte
                json_compresse = json.dumps({"m": msg, "c": code}, ensure_ascii=False)
                
                # Injection au bon endroit dans le DataFrame
                if temps_relatif >= df_ecg['t_acq'].iloc[0] and temps_relatif <= df_ecg['t_acq'].iloc[-1]:
                    # Recherche de la ligne correspondant à l'instant le plus proche
                    idx_proche = (df_ecg['t_acq'] - temps_relatif).abs().argmin()
                    
                    # Mécanique anti-écrasement : si la case est déjà prise, on descend d'une ligne
                    while idx_proche < len(df_ecg) and df_ecg.at[idx_proche, col_text] != "":
                        idx_proche += 1
                        
                    if idx_proche < len(df_ecg):
                        df_ecg.at[idx_proche, col_text] = json_compresse
                        df_ecg.at[idx_proche, col_num] = code
                        evenements_ajoutes += 1
                else:
                    evenements_hors_limites += 1

            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                print(f"   -> Erreur lors de la lecture d'une ligne JSON : {e}")
                continue

    print(f"   -> {evenements_ajoutes} événements formatés et injectés.")
    if evenements_hors_limites:
        print(f"   -> ⚠ {evenements_hors_limites} événement(s) ignoré(s) car hors de la plage temporelle du fichier ECG.")

    print(f"4. Réorganisation des colonnes et sauvegarde : {fichier_sortie}")
    # Sélection et tri des colonnes : t_acq -> CH0 à CHx -> fnirs_Event_text -> fnirs_Event
    colonnes_canaux = [col for col in df_ecg.columns if col.startswith('CH')]
    colonnes_finales = ['t_acq'] + colonnes_canaux + [col_text, col_num]
    
    df_ecg = df_ecg[colonnes_finales]
    
    # Export du fichier en format CSV standard (séparateur virgule)
    df_ecg.to_csv(fichier_sortie, sep=',', index=False)
    print("Terminé !")

# =============================================================================
# EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    FICHIER_ECG = r"Acqknowledge\participant_155_date_2026-07-01.acq.txt"
    FICHIER_JSONL = r"Logs_LSL\logs_participant_155_session_1.jsonl"
    FICHIER_SORTIE = r"synchro\participant_155_syncro_sans_fnirs.csv"
    
    injecter_evenements_ecg(FICHIER_ECG, FICHIER_JSONL, FICHIER_SORTIE)