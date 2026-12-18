# main_physio.py
import os
import re
import json
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

import matplotlib
matplotlib.use('Agg') 
warnings.filterwarnings("ignore")

# --- Optimisation CPU ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# --- Nouveaux Imports de votre architecture ---
from physiologie.orchestrateur import PipelinePhysiologique
from physiologie.fnirs import extraire_paires_canaux_fnirs

try:
    from preparation.synchronisation import synchroniser_participant
except ImportError:
    raise ImportError("Impossible d'importer preparation/synchronisation.py.")

try:
    from preparation.insert_event_to_acq import injecter_evenements_ecg
except ImportError:
    print("Avertissement : insert_event_to_acq.py introuvable.")
    injecter_evenements_ecg = None

# Configuration des dossiers (Copier la configuration DOSSIER_ACQ, DOSSIER_FNIRS, etc.)
BASE_DIR = Path(__file__).parent.resolve()
DOSSIER_ACQ     = os.environ.get("DOSSIER_ACQ", str(BASE_DIR / "Acqknowledge" / "export"))
DOSSIER_FNIRS   = os.environ.get("DOSSIER_FNIRS", str(BASE_DIR / "fNIRS" / "export"))
DOSSIER_SYNCHRO = os.environ.get("DOSSIER_SYNCHRO", str(BASE_DIR / "synchro"))
DOSSIER_LSL     = os.environ.get("DOSSIER_LSL", str(BASE_DIR / "Logs_LSL"))
DOSSIER_SOCIO   = os.environ.get("DOSSIER_SOCIO", str(BASE_DIR / "Donnees socio et questionnaires"))

PARTICIPANTS_A_INCLURE = []
PARTICIPANTS_A_EXCLURE = [
    "participant_6", "participant_7", "participant_12", "participant_14",
    "participant_17", "participant_18", "participant_19", "participant_21",
    "participant_22", "participant_23", "participant_24", "participant_26",
    "participant_38", "participant_39", "participant_47", "participant_50",
    "participant_55", "participant_143"
] # Participant ne possédant que 1 ou 2 des trois signaux (ECG, Respiratoire et fNIRS)

# --- Configuration du Logging Dynamique ---
def configurer_logger(nom_fichier_base: str):
    """
    Configure un logger racine isolé par processus (PID) pour éviter les collisions lors
    de l'exécution parallèle avec Joblib.

    Écrit les avertissements et erreurs dans `pipeline_erreur/erreurs_extraction_<nom>_worker<PID>.log`,
    avec un repli automatique vers un fichier horodaté puis vers `stderr` en cas de verrou
    ou d'erreur d'E/S.

    Args:
        nom_fichier_base (str): Préfixe identifiant la configuration ou le lot en cours.
    """
    dossier_log = Path("pipeline_erreur")
    dossier_log.mkdir(exist_ok=True)
    
    # 🟢 PATCH : Ajout du PID pour éviter le crash de concurrence entre les processus Joblib
    pid = os.getpid()
    chemin_log = dossier_log / f"erreurs_extraction_{nom_fichier_base}_worker{pid}.log"
    
    logger = logging.getLogger()
    logger.setLevel(logging.WARNING)
    if logger.hasHandlers():
        for _h in logger.handlers[:]:  # Ferme ET retire (évite les fichiers verrouillés / doublons)
            try: _h.close()
            except Exception: pass
            logger.removeHandler(_h)
        
    import time
    try:
        handler = logging.FileHandler(chemin_log, encoding="utf-8")
        formatter = logging.Formatter('%(asctime)s | %(levelname)s | Processus %(process)d | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    except (PermissionError, IOError) as e:
        # Repli de sécurité : si le fichier principal est verrouillé, on tente un nom unique avec timestamp
        try:
            timestamp_sec = int(time.time() * 1000)
            chemin_secours = dossier_log / f"erreurs_extraction_{nom_fichier_base}_worker{pid}_{timestamp_sec}.log"
            handler = logging.FileHandler(chemin_secours, encoding="utf-8")
            formatter = logging.Formatter('%(asctime)s | %(levelname)s | Processus %(process)d | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        except Exception as ex:
            # En dernier recours absolu, on route vers la sortie d'erreur standard (stderr) pour garder une trace console
            import sys
            handler = logging.StreamHandler(sys.stderr)
            formatter = logging.Formatter('[LOG FALLBACK] %(asctime)s | Processus %(process)d | %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.warning(f"Impossible d'écrire dans les logs fichiers ({e}). Basculement sur stderr. Erreur secondaire: {ex}")
            
def decouvrir_participants(dossier_acq: str, dossier_fnirs: str, dossier_lsl: str = DOSSIER_LSL, inclure_partiels: bool = True) -> list:
    """
    Parcourt les dossiers d'exportation pour identifier les participants ayant des données physiologiques.
    
    Args:
        dossier_acq (str): Chemin vers les fichiers Acqknowledge (ECG/RSP).
        dossier_fnirs (str): Chemin vers les fichiers fNIRS.
        dossier_lsl (str): Chemin vers les marqueurs LSL.
        inclure_partiels (bool): Si False, ignore les participants n'ayant pas à la fois ECG/RSP et fNIRS.
        
    Returns:
        list: Liste de dictionnaires contenant les chemins de fichiers pour chaque participant valide.
    """
    def _extraire_id(nom):
        """Extrait l'identifiant normalisé `participant_<n>` depuis un nom de fichier, ou `None`."""
        m = re.search(r'(participant_\d+)', nom, re.IGNORECASE)
        return m.group(1).lower() if m else None

    acq_fichiers, fnirs_fichiers, lsl_fichiers = {}, {}, {}
    
    for f in sorted(Path(dossier_acq).glob("*.txt")):
        pid = _extraire_id(f.stem)
        if pid and "_clean" not in f.name: acq_fichiers[pid] = f
        
    for f in sorted(Path(dossier_fnirs).glob("*.txt")):
        pid = _extraire_id(f.stem)
        if pid and "_clean" not in f.name: fnirs_fichiers[pid] = f
        
    if Path(dossier_lsl).exists():
        for f in sorted(Path(dossier_lsl).glob("*.jsonl")):
            pid = _extraire_id(f.stem)
            if pid: lsl_fichiers[pid] = f

    tous_les_pids = set(acq_fichiers.keys()).union(set(fnirs_fichiers.keys()))
    
    participants = []
    for pid in sorted(tous_les_pids):
        if PARTICIPANTS_A_INCLURE and pid not in PARTICIPANTS_A_INCLURE:
            print(f"  [Exclusion] {pid} ignoré (absent de la liste blanche PARTICIPANTS_A_INCLURE).")
            continue
        if pid in PARTICIPANTS_A_EXCLURE and not inclure_partiels:
            continue

        has_acq = pid in acq_fichiers
        has_fnirs = pid in fnirs_fichiers
        
        if not inclure_partiels and not (has_acq and has_fnirs):
            continue
            
        if has_acq and has_fnirs: nom_sortie = f"{pid}_synchro.csv"
        elif has_acq and not has_fnirs: nom_sortie = f"{pid}_synchro_sans_fnirs.csv"
        elif has_fnirs and not has_acq: nom_sortie = f"{pid}_synchro_sans_ecg_resp.csv"
            
        chemin_sortie = Path(DOSSIER_SYNCHRO) / nom_sortie
        
        participants.append({
            "id": pid, "has_acq": has_acq, "has_fnirs": has_fnirs,
            "txt_acq": str(acq_fichiers[pid]) if has_acq else None,
            "txt_fnirs": str(fnirs_fichiers[pid]) if has_fnirs else None,
            "jsonl_lsl": str(lsl_fichiers[pid]) if pid in lsl_fichiers else None,
            "csv_synchro": str(chemin_sortie),
        })
        
    return participants

def detecter_canaux_acq(fichier_entree: str) -> dict:
    """
    Analyse l'en-tête d'un fichier texte Acqknowledge pour identifier automatiquement
    quelles colonnes correspondent à l'ECG et à la Respiration, en évitant les signaux pré-filtrés.

    Args:
        fichier_entree (str): Chemin vers le fichier texte exporté d'AcqKnowledge.

    Returns:
        dict: Dictionnaire `{"col_ecg": <str|None>, "col_resp": <str|None>}` des colonnes retenues.
    """
    UNITES = {"mV", "Volts", "V", "µV", "uV", "g", "Degrés", "%", "bpm"}
    MOTS_FILTRE = {"fir", "high pass", "low pass", "band pass", "low+high", "filtre"}
    
    descriptions = []
    index_entete = None

    with open(fichier_entree, "r", encoding="utf-8", errors="replace") as f:
        lignes = f.readlines()

    for i, ligne in enumerate(lignes):
        s = ligne.strip()
        if s.lower().startswith("sec\t") or s.lower().startswith("sec,"):
            index_entete = i; break
        if (
                not s
                or s.startswith("Graphe")
                or s.startswith("Enregistrement")
                or s.startswith("participant")
                or "msec/échantillon" in s.lower()
                or re.match(r"^\d+\s+canaux$", s, flags=re.IGNORECASE)
                or s in UNITES
            ):
                continue
        descriptions.append(s)

    # Dans detecter_canaux_acq :
    if index_entete is None:
        for i, ligne in enumerate(lignes):
            if "\tCH0\t" in ligne:
                index_entete = i; break
    # Protection anti-crash
    if index_entete is None:
        return {"col_ecg": None, "col_resp": None}

    sep = "\t" if "\t" in lignes[index_entete] else ","
    ch_names = [c.strip() for c in lignes[index_entete].strip().split(sep) if c.strip().lower().startswith("ch")]
    mapping = {ch: (descriptions[i] if i < len(descriptions) else "INCONNU") for i, ch in enumerate(ch_names)}

    col_ecg = col_resp = None
    for ch, desc in mapping.items():
        d = desc.lower()
        est_filtre = any(m in d for m in MOTS_FILTRE)
        if "ecg" in d and not est_filtre and col_ecg is None: col_ecg = ch
        if ("respiration" in d or "resp" in d) and not est_filtre and col_resp is None: col_resp = ch

    if not col_ecg: col_ecg = next((ch for ch, d in mapping.items() if "ecg" in d.lower()), None)
    if not col_resp: col_resp = next((ch for ch, d in mapping.items() if "respiration" in d.lower() or "resp" in d.lower()), None)

    return {"col_ecg": col_ecg, "col_resp": col_resp}

# 🟢 CORRECTION BUG DE GROUPE : Restauration de la V6
# 🟢 FIX AUDIT (matching + traçabilité) :
#   1. L'ancien "num_in_json in participant_id" était un test de SOUS-CHAÎNE :
#      "1" matchait participant_1 MAIS AUSSI participant_10, participant_11...
#      participant_19, participant_100, etc. -> mauvais condition_groupe silencieux.
#      On extrait maintenant le numéro exact du participant_id et on compare l'égalité.
#   2. Le fallback vers 0 était totalement silencieux. On logue désormais chaque
#      fallback pour pouvoir auditer combien de sujets sont concernés.
def recuperer_condition_groupe(participant_id: str, dossier_socio: str) -> int:
    """
    Récupère la condition expérimentale (`conditionXP_FRNQ`) d'un participant à partir des
    fichiers JSON sociodémographiques en comparant exactement son numéro de participant.

    Journalise un avertissement et retourne `0` par défaut si aucune correspondance n'est trouvée.

    Args:
        participant_id (str): Identifiant du participant (ex. `"participant_12"`).
        dossier_socio (str): Dossier contenant les fichiers JSON de participants.

    Returns:
        int: Code de condition de groupe, ou `0` en cas d'absence/erreur.
    """
    dossier = Path(dossier_socio)
    fichiers_json = list(dossier.glob("*.json")) + list(dossier.glob("*.JSON"))

    match_pid = re.search(r'(\d+)', str(participant_id))
    num_pid = int(match_pid.group(1)) if match_pid else None

    for fichier_json in fichiers_json:
        try:
            with open(fichier_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Unification de la lecture (liste ou dictionnaire)
                item = data[0] if (isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict)) else (data if isinstance(data, dict) else None)
                
                if item is not None and num_pid is not None:
                    match_json = re.search(r'(\d+)', str(item.get("participantNum", "")))
                    if match_json and int(match_json.group(1)) == num_pid:
                        if "conditionXP_FRNQ" in item and item["conditionXP_FRNQ"] is not None:
                            return int(item["conditionXP_FRNQ"])
        except Exception:
            continue

    logging.warning(f"Sujet {participant_id} | Aucune correspondance exacte trouvée pour "
                     f"'conditionXP_FRNQ' dans {dossier_socio} (numéro extrait: {num_pid}). "
                     f"condition_groupe fixé par défaut à 0 -> À AUDITER.")
    print(f"      ⚠️ [Alerte Groupe] {participant_id} : condition_groupe non trouvée, défaut = 0 (voir log).")
    return 0

def recuperer_infos_demographiques(participant_id: str, dossier_socio: str) -> dict:
    """
    Extrait l'âge et le sexe d'un participant depuis les fichiers JSON `donnesParticipants`.

    Args:
        participant_id (str): Identifiant du participant (ex. `"participant_12"`).
        dossier_socio (str): Dossier contenant les fichiers JSON sociodémographiques.

    Returns:
        dict | None: Dictionnaire `{"age": float|NaN, "sexe": str}` si trouvé ; retourne `None`
        implicitement si aucune correspondance n'est trouvée (après journalisation).
    """
    dossier = Path(dossier_socio)
    fichiers_json = list(dossier.glob("*.json")) + list(dossier.glob("*.JSON"))

    match_pid = re.search(r'(\d+)', str(participant_id))
    num_pid = match_pid.group(1) if match_pid else None

    infos = {"age": np.nan, "sexe": "inconnu"}

    for fichier_json in fichiers_json:
        # On peut cibler spécifiquement les fichiers contenant "donnesParticipants" pour aller plus vite
        if "donnesParticipants" not in fichier_json.name:
            continue
            
        try:
            with open(fichier_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Gestion de la structure (liste ou dictionnaire)
                item = data[0] if isinstance(data, list) and len(data) > 0 else data if isinstance(data, dict) else None
                
                if item:
                    num_in_json = str(item.get("participantNum", ""))
                    # Cast explicite en entier pour éviter que "06" ≠ "6"
                    if num_in_json and num_pid and int(num_in_json) == int(num_pid):
                        if "age" in item and item["age"]:
                            try:
                                infos["age"] = float(item["age"])
                            except ValueError:
                                pass
                        if "genre" in item and item["genre"]:
                            infos["sexe"] = str(item["genre"]).strip().lower()
                        return infos
        except Exception:
            continue

    logging.warning(f"Sujet {participant_id} | Infos démographiques non trouvées (age=NaN, sexe=inconnu).")
    
def _traiter_un_participant(p, i, total, ecraser_existant, pipeline, dossier_socio, inclure_partiels, params):
    """
    Exécute le traitement complet d'un participant (détection de canaux, synchronisation/injection
    d'événements, extraction physiologique, enrichissement socio-démo et mise en cache temporaire).

    Conçue pour être appelée par un worker Joblib ; capture les exceptions pour ne pas interrompre
    le reste de la cohorte.

    Args:
        p (dict): Descripteur du participant produit par `decouvrir_participants`.
        i (int): Index courant (0-based) dans la cohorte.
        total (int): Nombre total de participants à traiter.
        ecraser_existant (bool): Si True, regénère le CSV synchronisé même s'il existe déjà.
        pipeline (PipelinePhysiologique): Instance du pipeline d'extraction.
        dossier_socio (str): Dossier des données sociodémographiques.
        inclure_partiels (bool): Autorise ou non les participants aux signaux incomplets.
        params (dict | None): Hyperparamètres d'extraction et options de sortie.

    Returns:
        tuple[str, str, list]: `(participant_id, statut, liste_features)`.
    """
    params = params or {}
    nom_base = params.get("_nom_fichier_base", "default")
    configurer_logger(nom_base)
    pid = p["id"]
    print(f"\n[{i+1}/{total}] TRAITEMENT DE {pid.upper()}...")
    
    temp_dir = Path("temp_cache")
    temp_dir.mkdir(exist_ok=True)
    fichier_temp_signal = temp_dir / f"{pid}_signals.npy"
    fichier_temp_meta = temp_dir / f"{pid}_meta.csv"
    # Purge d'éventuels fichiers périmés (run précédent interrompu / autre configuration)
    for _f in (fichier_temp_signal, fichier_temp_meta):
        try:
            _f.unlink(missing_ok=True)
        except OSError:
            pass

    try:
        infos_acq = {"col_ecg": None, "col_resp": None}
        if p["has_acq"]: infos_acq = detecter_canaux_acq(p["txt_acq"])
        print (f"  [Info] {pid} | Colonnes détectées : ECG={infos_acq.get('col_ecg')}, Resp={infos_acq.get('col_resp')}")
        has_ecg = infos_acq.get("col_ecg") is not None
        has_resp = infos_acq.get("col_resp") is not None
        has_fnirs = p["has_fnirs"]

        if not inclure_partiels and not (has_ecg and has_resp and has_fnirs):
            return pid, "Ignoré (Incomplet)", []

        import zipfile
        chemin_csv = Path(p["csv_synchro"])
        chemin_zip = Path(DOSSIER_SYNCHRO).with_suffix('.zip')
        nom_interne = chemin_csv.name
        
        # Vérifie si le fichier est dans le ZIP
        est_dans_zip = False
        if chemin_zip.exists():
            with zipfile.ZipFile(chemin_zip, 'r') as z:
                est_dans_zip = nom_interne in z.namelist() or f"{chemin_zip.stem}/{nom_interne}" in z.namelist()

        # Si le fichier n'est ni en clair, ni dans le zip -> On le génère
        if not (chemin_csv.exists() or est_dans_zip) or ecraser_existant:
            if p["has_acq"] and p["has_fnirs"]:
                synchroniser_participant(fichier_acq=p["txt_acq"], fichier_fnirs=p["txt_fnirs"], csv_sortie=p["csv_synchro"], strategie_offset="robuste", visualiser=False)
            elif p["has_acq"] and not p["has_fnirs"]:
                if injecter_evenements_ecg is None:
                    raise ImportError("insert_event_ecg_resp_1.py introuvable : impossible de générer le CSV synchro sans fNIRS.")
                injecter_evenements_ecg(fichier_ecg=p["txt_acq"], fichier_jsonl=p["jsonl_lsl"], fichier_sortie=p["csv_synchro"])
            elif p["has_fnirs"] and not p["has_acq"]:
                # 🟢 FIX (Revue) : Ce cas (fNIRS seul, sans ECG/RSP) était prévu par
                # decouvrir_participants (nom_sortie = "..._synchro_sans_ecg_resp.csv")
                # mais AUCUNE fonction ne générait réellement ce CSV. Le pipeline tombait
                # ensuite sur pd.read_csv(fichier_synchro) -> FileNotFoundError, absorbé
                # silencieusement par le except générique de _traiter_un_participant et
                # journalisé comme une simple "erreur critique" indifférenciée.
                # Il n'existe pas encore de fonction de synchronisation dédiée au fNIRS
                # seul (à partir du LSL) dans les modules importés ici : on échoue donc
                # maintenant de façon EXPLICITE et TRAÇABLE plutôt que de laisser une
                # exception de lecture de fichier masquer la vraie cause.
                msg = (f"Sujet {pid} : fNIRS seul (sans ECG/RSP) — aucune fonction de "
                       f"synchronisation dédiée à ce cas n'est implémentée. Participant "
                       f"IGNORÉ (à ne pas confondre avec une erreur de traitement).")
                logging.error(msg)
                print(f"  ⚠️ [NON SUPPORTÉ] {msg}")
                return pid, "Ignoré (fNIRS seul non supporté)", []
                
        liste_features, signaux_sujet, meta_sujet = pipeline.traiter_sujet(
            fichier_synchro=p["csv_synchro"], participant_id=pid, 
            col_ecg=infos_acq.get("col_ecg"), col_resp=infos_acq.get("col_resp"), 
            window_size_s=params.get("duree_fenetre_sec", 60.0), n_sous_fenetres=params.get("nb_sous_fenetres", 10), # 🟢 DYNAMISÉ ICI, 
            params=params,
            visualiser=params.get("visualiser", False),
            dossier_export=params.get("dossier_export", None)
        )

        groupe = recuperer_condition_groupe(pid, dossier_socio)
        infos_demo = recuperer_infos_demographiques(pid, dossier_socio)
        
        for f in liste_features:
            f["participant_id"] = pid
            f["condition_groupe"] = groupe
            f["age"] = infos_demo["age"]
            f["sexe"] = infos_demo["sexe"]

        # Participant sans référence (ni Baseline ni Familiarisation) : pas de tenseur 3D, on n'écrit PAS de fichiers vides
        sans_3d = len(signaux_sujet) == 0 or len(meta_sujet) == 0
        if not sans_3d:
            np.save(fichier_temp_signal, np.array(signaux_sujet, dtype=np.float32))
            pd.DataFrame(meta_sujet).to_csv(fichier_temp_meta, index=False)
        del signaux_sujet, meta_sujet
        import gc; gc.collect()

        return pid, ("Succès_sans_3D" if sans_3d else "Succès"), liste_features
            
    except Exception as e:
        logging.error(f"Erreur critique sur {pid} : {e}", exc_info=True)
        print(f"  ✗ ERREUR sur {pid} : {e}")
        return pid, str(e), []
            
def determiner_max_canaux_fnirs(participants):
    """
    Estime le nombre maximal de paires de canaux fNIRS (HbO/HbR) présents dans la cohorte afin
    de calibrer la dimension du tenseur 3D.

    Inspecte en priorité les en-têtes CSV (sur disque ou dans `synchro.zip`), puis se replie
    sur les 200 premières lignes des fichiers TXT bruts si nécessaire.

    Args:
        participants (list[dict]): Liste des participants retournée par `decouvrir_participants`.

    Returns:
        int: Nombre maximal de canaux fNIRS détectés (0 si aucun).
    """
    print("  [Info] Scan rapide de la cohorte pour calibrer la taille du tenseur fNIRS...")
    import zipfile
    max_canaux = 0
    chemin_zip = Path(DOSSIER_SYNCHRO).with_suffix('.zip')
    
    for p in participants:
        if not p["has_fnirs"]: 
            continue
        try:
            chemin_csv = Path(p["csv_synchro"])
            # 1. Stratégie A : CSV sur disque ou dans synchro.zip (utilise exactement la même fonction que traiter_sujet)
            if chemin_csv.exists():
                cols = pd.read_csv(chemin_csv, nrows=0).columns
                cols_hbo, _, _ = extraire_paires_canaux_fnirs(cols)
                max_canaux = max(max_canaux, len(cols_hbo))
                continue
            elif chemin_zip.exists():
                nom_interne = chemin_csv.name
                with zipfile.ZipFile(chemin_zip, 'r') as z:
                    cible = nom_interne if nom_interne in z.namelist() else f"{chemin_zip.stem}/{nom_interne}"
                    if cible in z.namelist():
                        with z.open(cible) as f:
                            cols = pd.read_csv(f, nrows=0).columns
                            cols_hbo, _, _ = extraire_paires_canaux_fnirs(cols)
                            max_canaux = max(max_canaux, len(cols_hbo))
                            continue

            # 2. Stratégie B : Fichier brut TXT
            chemin_txt = Path(p["txt_fnirs"])
            if chemin_txt.exists():
                with open(chemin_txt, 'r', encoding='utf-8', errors='ignore') as f:
                    for _ in range(200):
                        ligne = f.readline()
                        if not ligne: break
                        n_hbo = len(re.findall(r'(O2Hb|HbO)', ligne, flags=re.IGNORECASE))
                        n_hbr = len(re.findall(r'(HHb|HbR)', ligne, flags=re.IGNORECASE))
                        if n_hbo > 0 and n_hbr > 0:
                            max_canaux = max(max_canaux, min(n_hbo, n_hbr))
        except Exception as e:
            logging.warning(f"determiner_max_canaux_fnirs ({p.get('id')}): {e}")
            continue
            
    return max_canaux

def traiter_cohorte_complete(ecraser_existant: bool = False, inclure_partiels: bool = True, params: dict = None): 
    """
    Orchestre l'extraction parallèle d'une cohorte complète, l'alignement des tenseurs 3D et
    métadonnées, et l'ajout des résultats dans `data_set/new_feat_litterature_et_architecture.zip`.

    Nettoie le dossier temporaire `temp_cache` en fin d'exécution (avec réessais sous Windows).

    Args:
        ecraser_existant (bool): Transmis à `_traiter_un_participant` pour forcer la resynchronisation.
        inclure_partiels (bool): Inclut ou exclut les participants avec signaux manquants.
        params (dict | None): Dictionnaire d'hyperparamètres et métadonnées de configuration.

    Returns:
        pd.DataFrame: DataFrame des features extraites pour la cohorte (ou vide si aucun enregistrement).
    """
    params = params or {}
    nom_fichier_base = params.get("_nom_fichier_base", "default")
    configurer_logger(nom_fichier_base)
    
    participants = decouvrir_participants(DOSSIER_ACQ, DOSSIER_FNIRS, inclure_partiels=inclure_partiels)
    
    # =========================================================================
    # 🟢 NOUVEAU : AUTO-CALIBRATION DU TENSEUR FNIRS
    # =========================================================================
    # On force la valeur calculée dynamique dans les paramètres globaux
    max_canaux = determiner_max_canaux_fnirs(participants)
    if max_canaux > 0:
        params["n_canaux_fnirs_tenseur"] = max_canaux
        print(f"  [Auto-Config] {max_canaux} canaux fNIRS maximum détectés. Tenseurs mathématiques alignés sur cette taille.")
    else:
        print("  [Auto-Config] Aucune donnée fNIRS détectée dans la cohorte.")
    # =========================================================================

    pipeline = PipelinePhysiologique(fs_unifiee=250.0)
    Path(DOSSIER_SYNCHRO).mkdir(parents=True, exist_ok=True)
    dossier_socio = DOSSIER_SOCIO
    temp_dir = Path("temp_cache")
    
    resultats_paralleles = Parallel(n_jobs=-6)(
        delayed(_traiter_un_participant)(p, i, len(participants), ecraser_existant, pipeline, dossier_socio, inclure_partiels, params) 
        for i, p in enumerate(participants)
    )

    records, liste_signaux_pour_concat, liste_meta_pour_concat = [], [], []
    participants_exclus_desync = []  # 🟢 Traçabilité des exclusions par désynchronisation disque

    print("\n[Fusion] Assemblage des données depuis le disque...")
    for pid, statut, features in resultats_paralleles:
        if statut == "Succès":
            sig_path = temp_dir / f"{pid}_signals.npy"
            meta_path = temp_dir / f"{pid}_meta.csv"

            # 🟢 FIX POINT MODÉRÉ (Revue) : 'records' n'est étendu QUE si les fichiers
            # signal/meta de CE participant existent réellement sur disque. Avant ce fix,
            # records.extend(features) était exécuté inconditionnellement dès que
            # statut == "Succès", même si l'écriture de sig_path/meta_path avait échoué
            # (verrou disque Windows, erreur I/O...). Ce participant se retrouvait alors
            # dans features_cohorte.csv sans exister dans metadata_brut.csv ni dans le
            # tenseur X_brut_total -> lignes orphelines silencieusement éliminées par le
            # merge 'inner' en aval (moteur_ia_master.py), donc une perte d'échantillon
            # invisible, jamais journalisée. On synchronise maintenant explicitement les
            # 3 sources et on journalise toute exclusion.
            if sig_path.exists() and meta_path.exists():
                liste_signaux_pour_concat.append((pid, np.load(sig_path), pd.read_csv(meta_path), features))
            else:
                participants_exclus_desync.append(pid)
                msg = (f"Statut 'Succès' mais fichier(s) manquant(s) sur disque "
                       f"(signal={sig_path.exists()}, meta={meta_path.exists()}). "
                       f"Participant EXCLU pour garantir la synchronisation des 3 sources.")
                logging.error(f"Sujet {pid} | {msg}")
                print(f"    ⚠️ [ALERTE DÉSYNCHRO DISQUE] Sujet {pid} | {msg}")

        elif statut == "Succès_sans_3D":
            # Politique explicite : si on souhaite que CSV et NPY soient strictement alignés, 
            # ou si on garde les features tabulaires seules, on trace la décision.
            records.extend(features)
            msg = (f"{pid} : features tabulaires archivées dans le CSV, mais participant absent "
                   f"du tenseur 3D (sera écarté lors du couplage ML/DL par le moteur IA).")
            logging.warning(msg)
            print(f"    ℹ️ [Info] {msg}")

    formes = [a.shape[1:] for _, a, _, _ in liste_signaux_pour_concat if a.ndim == 3 and a.shape[0] > 0]
    forme_ref = max(set(formes), key=formes.count) if formes else None
    
    paires_valides = []
    for pid, arr, meta_df, feats in liste_signaux_pour_concat:
        if arr.ndim != 3 or arr.shape[0] == 0:
            msg = f"Sujet {pid} | Tenseur vide ou dimension invalide (shape={arr.shape}). Exclu du dataset."
            logging.warning(msg); print(f"    ⚠️ [Rejet Tenseur] {msg}")
            continue
        if len(meta_df) != arr.shape[0]:
            msg = f"Sujet {pid} | Désynchronisation interne : len(meta_df)={len(meta_df)} != arr.shape[0]={arr.shape[0]}. Exclu du dataset."
            logging.warning(msg); print(f"    ⚠️ [Rejet Tenseur] {msg}")
            continue
        if forme_ref is not None and arr.shape[1:] != forme_ref:
            msg = f"Sujet {pid} | Forme du tenseur incohérente {arr.shape[1:]} vs référence {forme_ref}. Exclu du dataset."
            logging.warning(msg); print(f"    ⚠️ [Rejet Tenseur] {msg}")
            continue
        paires_valides.append((arr, meta_df, feats))
        
    liste_signaux_pour_concat = [a for a, _, _ in paires_valides]
    liste_meta_pour_concat = [m for _, m, _ in paires_valides]
    
    for _, _, feats in paires_valides:
        records.extend(feats)

    df = pd.DataFrame()
    # 🟢 On sauvegarde dès qu'il y a des features OU un tenseur (avant : rien n'était écrit sans tenseur 3D)
    if liste_signaux_pour_concat or records:
        import zipfile
        import io

        chemin_zip_global = Path("data_set/new_feat_litterature_et_architecture.zip")
        Path("data_set").mkdir(parents=True, exist_ok=True)

        # Les 3 fichiers de CETTE configuration sont toujours purgés de l'archive (pas de mélange ancien/nouveau)
        fichiers_a_maj = [
            f"X_brut_total_{nom_fichier_base}.npy",
            f"metadata_brut_{nom_fichier_base}.csv",
            f"features_cohorte_{nom_fichier_base}.csv",
        ]
        donnees_en_memoire = {}

        if liste_signaux_pour_concat:
            print("  -> Création du tenseur global et ajout à l'archive ZIP...")
            X_brut_total = np.concatenate(liste_signaux_pour_concat, axis=0)
            df_meta = pd.concat(liste_meta_pour_concat, ignore_index=True)
            buffer_npy = io.BytesIO()
            np.save(buffer_npy, X_brut_total)
            donnees_en_memoire[fichiers_a_maj[0]] = buffer_npy.getvalue()
            donnees_en_memoire[fichiers_a_maj[1]] = df_meta.to_csv(index=False).encode('utf-8')
            del X_brut_total
        else:
            logging.warning(f"[{nom_fichier_base}] Aucun tenseur 3D disponible : seules les features tabulaires sont archivées.")
            print("  ⚠️ Aucun tenseur 3D disponible : seules les features tabulaires sont archivées.")

        if records:
            df = pd.DataFrame(records)
            df = df.dropna(axis=1, how='all')

            meta_possibles = ["participant_id", "condition_groupe", "age", "sexe", "Event_Name", "Parent_Event", "Progression", "Duration_s", "label"]
            cols_meta = [c for c in meta_possibles if c in df.columns]
            cols_feat = [c for c in df.columns if c not in cols_meta]
            # Protection des clés de jointure même si la variance est nulle (ex: un seul bloc retenu)
            features_utiles = [c for c in cols_feat if df[c].nunique() > 1 or c in ["sous_fenetre_locale", "occurrence_bloc"]]

            df = df[cols_meta + features_utiles]
            donnees_en_memoire[fichiers_a_maj[2]] = df.to_csv(index=False).encode('utf-8')

        # Sauvegarde directe (Mode Append) sans fichier temporaire
        try:
            # Si le fichier existe on ajoute ('a'), sinon on le crée ('w')
            mode_ouverture = 'a' if chemin_zip_global.exists() else 'w'
            
            with zipfile.ZipFile(chemin_zip_global, mode_ouverture, zipfile.ZIP_DEFLATED) as z_out:
                for nom_fichier, contenu in donnees_en_memoire.items():
                    z_out.writestr(nom_fichier, contenu)

            print(f"\n✓ Succès ! Données ajoutées directement à l'archive ZIP.")

        except Exception as e:
            print(f"\n⚠️ Erreur critique lors de la sauvegarde ZIP : {e}")

    # Nettoyage du cache temporaire (toujours, même sans tenseur)
    import shutil
    import time
    if temp_dir.exists():
        for _ in range(3):
            try:
                shutil.rmtree(temp_dir)
                break
            except PermissionError:
                time.sleep(1)  # Laisse Windows libérer les verrous
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)

    del liste_signaux_pour_concat
    import gc
    gc.collect()

    return df if records else pd.DataFrame()

if __name__ == "__main__":
    
    # 🟢 CONTRÔLE DE RECALCUL 🟢
    RECALCULER_DATASET = False
    
    # Nom du vrai fichier Excel !
    fichier_config_excel = "grille_configurations.xlsx"
    
    # =========================================================================
    # 🟢 DICTIONNAIRE DES HYPERPARAMÈTRES PHYSIOLOGIQUES 🟢
    # =========================================================================
    config_template = {
        # --- Paramètres généraux ---
        "participants_partiels": True,  # True (inclut ceux qui ont des signaux manquants) ou False (uniquement les profils complets)
        "duree_fenetre_sec": 90.0,      # Taille de la fenêtre d'analyse en secondes (ex: 60.0, 90.0, 120.0)
        
        # --- 1. Chevauchement (Windowing) : Fixe vs Glissant ---
        "nb_sous_fenetres": 10,         # Nombre de fenêtres fixes réparties sur le bloc (utilisé SEULEMENT si chevauchement_step_s est vide)
        "chevauchement_step_s": 45.0,   # Pas d'avancement de la fenêtre glissante. Ex: 20.0 = avance toutes les 20s (beaucoup de data). Laissez vide dans Excel pour désactiver.
        
        # --- 2. fNIRS : Shift, type de filtre et sévérité des artefacts ---
        "fnirs_shift_sec": 0.0,         # Délai hémodynamique en secondes vers le passé : 0.0 (pas de shift), 3.0, 5.0, 7.0...
        "fnirs_filtre": "passe_bande",  # Type de filtre optique : "passe_bande" (0.01-0.5Hz) ou "passe_bas" (0.5Hz uniquement)
        "fnirs_artefact_std": 3.0,      # Nettoyage des mouvements (écarts-types) : 3.0 (plus strict) ou 5.0 (plus permissif)
        
        # --- 3. ECG & Respiration ---
        "ecg_ondelette": "sym4",        # Type d'ondelette pour le nettoyage du bruit ECG : "sym4", "db4", "coif3"
        "ecg_highcut_hz": 40.0,         # Fréquence de coupure haute du filtre passe-bande ECG : 17.0 ou 24.0
        
        # --- 4. Ligne de base (Baseline) ---
        "baseline_mode": "complete",    # Portion de la baseline utilisée pour les deltas : "complete", "last_60s", "last_30s", "last_90s"
        
        # --- 5. Visualisation QC (Contrôle Qualité) ---
        "visualiser": False,            # True pour générer et exporter les graphiques de signal (ECG, fNIRS, RSP), False pour aller vite
        "dossier_export": str(Path("figures/traitement").resolve())
    }

    # 1. SI LE FICHIER N'EXISTE PAS : On crée un vrai fichier .xlsx !
    if not os.path.exists(fichier_config_excel):
        print(f"\n[INFO] Création du fichier modèle '{fichier_config_excel}'...")
        pd.DataFrame([config_template]).to_excel(fichier_config_excel, index=False)
        print("  -> 1. Ouvrez ce fichier dans Excel.")
        print("  -> 2. Ajoutez autant de lignes que vous voulez (1 ligne = 1 dataset différent).")
        print("  -> 3. Enregistrez (gardez le format .xlsx) et relancez ce script !")
        exit()

    # 2. SI LE FICHIER EXISTE : On lit l'Excel et on lance la boucle
    print(f"\n[MOTEUR BATCH] Lecture du fichier '{fichier_config_excel}'...")
    df_configs = pd.read_excel(fichier_config_excel)

    for idx, row in df_configs.iterrows():
        print(f"\n" + "█"*80)
        print(f"🚀 TRAITEMENT DE LA CONFIGURATION {idx + 1} / {len(df_configs)}")
        print("█"*80)
        
        # Conversion de la ligne Excel en dictionnaire Python
        PARAMETRES_EXTRACTION = row.to_dict()
        
        # Nettoyage des valeurs vides d'Excel (qui deviennent des NaN) en 'None' pour Python
        for k, v in PARAMETRES_EXTRACTION.items():
            if pd.isna(v):
                PARAMETRES_EXTRACTION[k] = None

        DEFAUTS_CFG = {"fnirs_shift_sec": 0.0, "fnirs_artefact_std": 3.0,
                "ecg_highcut_hz": 40.0, "ecg_ondelette": "sym4"}
        for k, d in DEFAUTS_CFG.items():
            if PARAMETRES_EXTRACTION.get(k) is None:
                PARAMETRES_EXTRACTION[k] = d
                
        # Dans le main (Lecture d'Excel) :
        def to_bool(v):
            """Convertit une valeur issue d'Excel (`True`, `1`, `oui`, `yes`, etc.) en booléen."""
            return str(v).strip().lower() in ['true', '1', 'oui', 'yes'] if pd.notna(v) else False
            
        PARAMETRES_EXTRACTION["participants_partiels"] = to_bool(PARAMETRES_EXTRACTION["participants_partiels"])
        PARAMETRES_EXTRACTION["visualiser"] = to_bool(PARAMETRES_EXTRACTION["visualiser"])

        # Validation des hyperparamètres (une faute de frappe Excel ne doit pas produire un dataset silencieusement faux)
        erreurs_cfg = []
        if PARAMETRES_EXTRACTION.get("fnirs_filtre") not in ("passe_bande", "passe_bas"):
            erreurs_cfg.append(f"fnirs_filtre invalide : {PARAMETRES_EXTRACTION.get('fnirs_filtre')!r}")
        if not re.fullmatch(r"complete|last_\d+(\.\d+)?s", str(PARAMETRES_EXTRACTION.get("baseline_mode"))):
            erreurs_cfg.append(f"baseline_mode invalide : {PARAMETRES_EXTRACTION.get('baseline_mode')!r}")
        if PARAMETRES_EXTRACTION.get("nb_sous_fenetres") is None and not PARAMETRES_EXTRACTION.get("chevauchement_step_s"):
            erreurs_cfg.append("nb_sous_fenetres ET chevauchement_step_s sont vides")
        if erreurs_cfg:
            print(f"  ⛔ [Config {idx + 1} ignorée] " + " | ".join(erreurs_cfg))
            continue
        if PARAMETRES_EXTRACTION.get("nb_sous_fenetres") is not None:
            PARAMETRES_EXTRACTION["nb_sous_fenetres"] = int(PARAMETRES_EXTRACTION["nb_sous_fenetres"])  # Excel peut renvoyer un float

        # 🟢 GÉNÉRATION AUTOMATIQUE DU NOM DU FICHIER 🟢
        partiel_str = "partiel" if PARAMETRES_EXTRACTION["participants_partiels"] else "complet"
        nom_shift = f"shift{float(PARAMETRES_EXTRACTION.get('fnirs_shift_sec') or 0):.1f}s"
        nom_art = f"art{float(PARAMETRES_EXTRACTION['fnirs_artefact_std']):g}"  # :g -> 3.0='3' (compatible), 3.5='3.5' (plus de collision)
        nom_filtre = "pband" if PARAMETRES_EXTRACTION["fnirs_filtre"] == "passe_bande" else "pbas"
        nom_ecg = f"ecg{float(PARAMETRES_EXTRACTION['ecg_highcut_hz']):g}"
        nom_base = f"base_{PARAMETRES_EXTRACTION['baseline_mode']}"
        nom_chev = f"step{float(PARAMETRES_EXTRACTION.get('chevauchement_step_s') or 0):.1f}s" if PARAMETRES_EXTRACTION["chevauchement_step_s"] else f"fixe{int(PARAMETRES_EXTRACTION['nb_sous_fenetres'])}w"    
        
        nom_ondelette = str(PARAMETRES_EXTRACTION.get('ecg_ondelette', 'sym4'))
        nom_fichier_base = f"{float(PARAMETRES_EXTRACTION['duree_fenetre_sec']):g}s_{partiel_str}_{nom_shift}_{nom_art}_{nom_filtre}_{nom_ecg}_{nom_ondelette}_{nom_base}_{nom_chev}"        
        PARAMETRES_EXTRACTION["_nom_fichier_base"] = nom_fichier_base 
        
        print(f"  -> Paramètres actifs :")
        for k, v in PARAMETRES_EXTRACTION.items():
            if not k.startswith("_"): print(f"      - {k}: {v}")
        
        # 🟢 SÉCURITÉ : On vérifie si ce dataset a déjà été généré DANS LE ZIP GLOBAL
        chemin_zip_global = Path("data_set/new_feat_litterature_et_architecture.zip")
        dataset_deja_calcule = False
        nom_csv_attendu = f"features_cohorte_{nom_fichier_base}.csv"
        
        if chemin_zip_global.exists() and not RECALCULER_DATASET:
            import zipfile
            try:
                # Utilisation de ZIP_STORED pour une compatibilité maximale
                with zipfile.ZipFile(chemin_zip_global, 'r') as zf:  # lecture seule (le mode 'a' masquait les archives non-zip)
                    if nom_csv_attendu in zf.namelist():
                        dataset_deja_calcule = True
            except zipfile.BadZipFile:
                print(f"    ⚠️ [Alerte] L'archive {chemin_zip_global} est corrompue.")
        
        if dataset_deja_calcule:
            print(f"\n  ⏩ [Ignoré] Le dataset '{nom_fichier_base}' a déjà été extrait dans l'archive new_feat_litterature_et_architecture.zip !")
        else:
            df_resultat = traiter_cohorte_complete(
                ecraser_existant=False, 
                inclure_partiels=PARAMETRES_EXTRACTION["participants_partiels"],
                params=PARAMETRES_EXTRACTION
            )
            
            if not df_resultat.empty:
                print(f"\n  ✓ Extraction terminée pour la config {idx + 1}.")
            else:
                print(f"\n  [Alerte] Le traitement n'a généré aucune donnée pour la config {idx + 1}.")
            
            # 🟢 NOUVEAU : ON TUE LES DONNÉES EN RAM POUR LE PROCHAIN TOUR DE BOUCLE
            del df_resultat
            import gc
            gc.collect()
            # ----------------------------------------------------------------------

            # =========================================================================
            # 🟢 ARCHIVAGE DU LOG D'ERREUR AU FUR ET À MESURE (A LA FIN DU DATASET)
            # =========================================================================
            import logging
            import zipfile
            
            # 1. On détache le logger pour que Windows libère le fichier (évite l'erreur de permission)
            logger = logging.getLogger()
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
                
            # 2. On cible précisément le fichier log qui vient d'être généré
            # Libère les handles de fichiers détenus par les workers joblib (indispensable sous Windows)
            try:
                from joblib.externals.loky import get_reusable_executor
                get_reusable_executor().shutdown(wait=True)
            except Exception:
                pass

            chemin_zip_log = Path("pipeline_erreur.zip")
            # Les logs sont nommés ..._worker{PID}.log (un par processus) : on archive tous ceux de cette configuration
            logs_a_archiver = sorted(Path("pipeline_erreur").glob(f"erreurs_extraction_{nom_fichier_base}_worker*.log"))
            logs_a_archiver += sorted(Path("pipeline_erreur").glob(f"erreurs_extraction_{nom_fichier_base}.log"))
            nb_logs_archives = 0
            for chemin_log in logs_a_archiver:
                try:
                    with zipfile.ZipFile(chemin_zip_log, 'a', zipfile.ZIP_DEFLATED) as zf:
                        zf.write(chemin_log, arcname=chemin_log.name)
                    chemin_log.unlink()  # On supprime l'original une fois archivé
                    nb_logs_archives += 1
                except Exception as e:
                    print(f"  ⚠️ Impossible de compresser le log {chemin_log.name} : {e}")
            if nb_logs_archives:
                print(f"  📦 {nb_logs_archives} log(s) d'erreurs compressé(s) à la volée.")

    print("\n" + "="*80)
    print("🎉 TRAITEMENT BATCH TOTALEMENT TERMINÉ ! Tous vos datasets sont prêts.")
    print("="*80 + "\n")