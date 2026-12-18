# physiologie/orchestrateur.py
import numpy as np
import pandas as pd
import logging
from pathlib import Path

import json
from scipy.signal import resample_poly

# Nouveaux imports depuis la nouvelle architecture
from physiologie.ecg import TraitementECG
from physiologie.respiration import TraitementRespiratoire
from physiologie.fnirs import TraitementfNIRS, extraire_paires_canaux_fnirs
from preparation.feature_engineering import extraire_numero_bloc

# Constantes récupérées du fichier principal
CLES_META_FENETRE = frozenset({
    "Event_Name", "Parent_Event", "Progression", "Duration_s",
    "participant_id", "condition_groupe", "occurrence_bloc", "sous_fenetre_locale",
    "Time_Offset_s",
})

N_CANAUX_FNIRS_TENSEUR = None

def _choisir_fenetre_reference(fenetres):
    """
    Sélectionne la fenêtre de référence continue pour l'ancrage global des signaux.

    Args:
        fenetres (list[tuple]): Liste `(nom, debut, fin)` des fenêtres détectées.

    Returns:
        tuple[int | None, int | None, str]: `(debut, fin, source)` parmi Baseline,
            Familiarisation ou `"Signal_Entier"`.
    """
    for cible, source in (("baseline", "Baseline"), ("vas ended", "Familiarisation")):
        for nom, deb, fin in fenetres:
            if cible in str(nom).lower() and fin > deb:
                return deb, fin, source
    return None, None, "Signal_Entier"

class PipelinePhysiologique:
    """Orchestre la découpe des blocs, la synchronisation et délègue l'extraction aux modules."""
    def __init__(self, fs_unifiee: float = 250.0):
        """
        Initialise les sous-modules ECG, respiration et fNIRS à la fréquence unifiée.

        Args:
            fs_unifiee (float): Fréquence d'échantillonnage cible en Hz (défaut : 250.0).
        """
        self.ecg   = TraitementECG(fs=fs_unifiee)
        self.resp  = TraitementRespiratoire(fs=fs_unifiee)
        self.fnirs = TraitementfNIRS(fs=fs_unifiee)
        
    def _extraire_fenetres(self, df: pd.DataFrame, participant_id: str, col_evt: str = "evenement") -> list:
        """
        Segmente les blocs expérimentaux (Baseline, Blocs, Familiarisation) depuis les événements LSL.

        Parse les payloads JSON si présents, exclut les `bloc start` sans identifiant exploitable
        pour éviter de fausser l'appariement aux questionnaires, et filtre les fenêtres < 5 s.

        Args:
            df (pd.DataFrame): Table synchronisée contenant la colonne d'événements.
            participant_id (str): Identifiant du sujet pour les logs d'alerte.
            col_evt (str): Nom de la colonne d'événements (défaut : `"evenement"`).

        Returns:
            list[tuple[str, int, int]]: Liste `(nom_fenetre, idx_debut, idx_fin)`.
        """
        if col_evt not in df.columns: return [("Signal_Entier", 0, len(df))]
        valeurs = df[col_evt].astype(str).str.strip()
        est_evt = (valeurs != "") & (valeurs != "0") & (valeurs != "nan") & (valeurs != "0.0")
        changement = valeurs != valeurs.shift(1)
        idx_debuts = np.where(est_evt & changement)[0]

        evenements_chrono = []
        for idx in idx_debuts:
            nom_brut = valeurs.iloc[idx]
            nom_propre = nom_brut
            vrai_bloc_id = None  # 🟢 NOUVEAU : Pour stocker l'ID expérimental
            if "{" in nom_brut and "tag" in nom_brut:
                try:
                    s = nom_brut.replace('""', '"')
                    if s.startswith('"') and s.endswith('"'): s = s[1:-1]
                    payload = json.loads(s).get("m", {})
                    nom_propre = payload.get("tag", nom_brut)
                    
                    # 🟢 NOUVEAU : Extraction de l'ID absolu depuis le payload
                    if "bloc start" in str(nom_propre).lower():
                        vrai_bloc_id = payload.get("data", {}).get("Bloc")
                except Exception as e:
                    logging.warning(f"Sujet {participant_id} | Parsing JSON échoué à l'index {idx} : {e} -> {nom_brut}")
            evenements_chrono.append((nom_propre, idx, vrai_bloc_id))

        fenetres = []
        compteur_global = 1
        compteurs_types = {}
        
        for i in range(len(evenements_chrono)):
            nom_debut, idx_debut, vrai_bloc_id = evenements_chrono[i]
            nom_debut_lower = str(nom_debut).lower()

            # 🟢 FIX POINT MODÉRÉ (Revue) : cohérence avec utils_questionnaires.py.
            # Avant ce fix, un événement "bloc start" sans ID expérimental exploitable
            # (champ 'Bloc' absent ou payload JSON illisible) tombait dans le même
            # compteur de repli séquentiel que les événements "vas ended"/"baseline".
            # Ce compteur pouvait attribuer un num_occ qui coïncide, par hasard, avec le
            # num_occ RÉEL d'un autre bloc du même sujet -> la fenêtre physio se serait
            # alors appariée (via le merge participant_id/occurrence_bloc) avec le score
            # questionnaire d'un bloc différent, sans aucune alerte.
            # utils_questionnaires.py, lui, IGNORE déjà ce cas (aucune entrée créée quand
            # 'Bloc' est absent). On applique donc ici la même règle : on exclut la
            # fenêtre plutôt que de risquer un mauvais appariement silencieux.
            if "bloc start" in nom_debut_lower and vrai_bloc_id is None:
                msg = (f"Fenêtre 'bloc start' sans ID expérimental exploitable (champ 'Bloc' "
                       f"absent/illisible) à l'échantillon {idx_debut}. Fenêtre EXCLUE (au lieu "
                       f"d'être renumérotée par un compteur de repli), pour éviter un mauvais "
                       f"appariement avec les scores questionnaires.")
                logging.error(f"Sujet {participant_id} | {msg}")
                print(f"    ⚠️ [ALERTE BLOC] Sujet {participant_id} | {msg}")
                continue

            cibles_fin = []
            if "baseline start" in nom_debut_lower: 
                cibles_fin = ["baseline end"]
            elif "bloc start" in nom_debut_lower: 
                cibles_fin = ["performance notification", "bloc end"]
            elif "vas ended" in nom_debut_lower: 
                cibles_fin = ["familiarisation ended"] 
                
            if cibles_fin:
                idx_fin_trouve = None
                nom_fin_trouve = ""
                nb_vas = 0
                for j in range(i + 1, len(evenements_chrono)):
                    nom_cherche, idx_cherche, _ = evenements_chrono[j]
                    nom_cherche_lower = str(nom_cherche).lower()
                    
                    if "vas ended" in nom_cherche_lower and "familiarisation ended" in cibles_fin: 
                        nb_vas += 1
                    
                    # Arrêt de sécurité si on percute le début du bloc suivant
                    if "bloc start" in nom_cherche_lower and "bloc start" in nom_debut_lower:
                        idx_fin_trouve = idx_cherche; nom_fin_trouve = "Bloc end implicite"; break
                        
                    if any(cible in nom_cherche_lower for cible in cibles_fin) and nb_vas == 0:
                        idx_fin_trouve = idx_cherche; nom_fin_trouve = nom_cherche; break
                
                if idx_fin_trouve is not None:
                    nom_clean_debut = "".join(c for c in nom_debut if c.isalnum() or c in " _-")
                    nom_clean_fin = "Bloc end" if "bloc start" in nom_debut_lower else "".join(c for c in nom_fin_trouve if c.isalnum() or c in " _-")
                    
                    # 🟢 FIX CRITIQUE (POINT 1) : Utilisation du vrai ID expérimental pour la nomenclature
                    if vrai_bloc_id is not None:
                        # 🟢 SHIFT +1 : On traduit l'indexation machine (0) en indexation humaine (1-8)
                        num_occ = int(vrai_bloc_id) + 1
                    else:
                        if nom_clean_debut not in compteurs_types: compteurs_types[nom_clean_debut] = 1
                        num_occ = compteurs_types[nom_clean_debut]
                        compteurs_types[nom_clean_debut] += 1
                    
                    nom_fenetre = f"{compteur_global:02d}_{nom_clean_debut}_{num_occ}_to_{nom_clean_fin}"
                    if ((idx_fin_trouve - idx_debut) / self.ecg.fs) >= 5.0:
                        fenetres.append((nom_fenetre, idx_debut, idx_fin_trouve))
                        compteur_global += 1
        
        if not fenetres:
            msg_err = f"Sujet {participant_id} | AUCUN BLOC LSL IDENTIFIÉ (Orthographe modifiée ?)"
            logging.error(msg_err)
            print(f"    ⚠️ [ALERTE LSL] {msg_err}")
            return [("Signal_Entier", 0, len(df))]
            
        return fenetres

    # 🟢 CORRECTION QC : Restauration de visualiser_tout de la V6
    def visualiser_tout(self, t_array: np.ndarray = None, signal_ecg: np.ndarray = None, signal_resp: np.ndarray = None, data_hbo: np.ndarray = None, data_hbr: np.ndarray = None, noms_canaux_fnirs: list = None, titre_sujet: str = "Sujet", dossier_export: str = None, fenetres: list = None, global_mu_resp: float = None, global_std_resp: float = None, params: dict = None) -> None:
        """
        Lance la génération des figures QC (ECG, respiration, fNIRS) pour un participant.

        Args:
            t_array (np.ndarray, optional): Vecteur temporel en secondes.
            signal_ecg (np.ndarray, optional): Signal ECG brut.
            signal_resp (np.ndarray, optional): Signal respiratoire brut.
            data_hbo (np.ndarray, optional): Matrice HbO brute.
            data_hbr (np.ndarray, optional): Matrice HbR brute.
            noms_canaux_fnirs (list, optional): Noms courts des canaux fNIRS.
            titre_sujet (str): Identifiant utilisé pour le titre et les noms de fichiers.
            dossier_export (str, optional): Dossier de destination des PNG.
            fenetres (list, optional): Fenêtres à superposer.
            global_mu_resp (float, optional): Moyenne globale de référence respiratoire.
            global_std_resp (float, optional): Écart-type global de référence respiratoire.
            params (dict, optional): Hyperparamètres de filtrage et de détection d'artefacts.
        """
        if params is None: params = {}
        
        def _chemin(nom_fichier):
            if dossier_export:
                Path(dossier_export).mkdir(parents=True, exist_ok=True)
                return str(Path(dossier_export) / f"{titre_sujet}_{nom_fichier}.png")
            return None
            
        if signal_ecg is not None: 
            self.ecg.visualiser(signal_ecg, t_array=t_array, titre_sujet=titre_sujet, sauvegarder=_chemin("ECG"), fenetres=fenetres, ondelette=params.get("ecg_ondelette", "sym4"), highcut=params.get("ecg_highcut_hz", 24.0))
        if signal_resp is not None: 
            self.resp.visualiser(signal_resp, global_mu=global_mu_resp, global_sigma=global_std_resp, t_array=t_array, titre_sujet=titre_sujet, sauvegarder=_chemin("RESP"), fenetres=fenetres)
        if data_hbo is not None and data_hbr is not None:
            self.fnirs.visualiser(data_hbo, data_hbr, t_array=t_array, noms_canaux=noms_canaux_fnirs, titre_sujet=titre_sujet, sauvegarder=_chemin("fNIRS"), fenetres=fenetres, type_filtre=params.get("fnirs_filtre", "passe_bande"), seuil_std=params.get("fnirs_artefact_std", 3.0))
            
    def traiter_sujet(self, fichier_synchro: str, participant_id: str, col_ecg: str, col_resp: str, 
                      window_size_s: float = 60.0, n_sous_fenetres: int = 10,
                      params: dict = None, visualiser: bool = False, dossier_export: str = None):
        """
        Exécute le pipeline complet d'un participant : chargement, recalage, prétraitement,
        extraction multi-échelle (courte / 5 min), deltas baseline et tenseur 3D normalisé.

        Args:
            fichier_synchro (str): Chemin du CSV (ou repli sur `synchro.zip`).
            participant_id (str): Identifiant du participant.
            col_ecg (str): Nom de la colonne ECG.
            col_resp (str): Nom de la colonne respiratoire.
            window_size_s (float): Durée de la fenêtre courte en secondes (défaut : 60.0).
            n_sous_fenetres (int): Nombre de fenêtres si pas de pas de chevauchement fixe.
            params (dict, optional): Paramètres de recalage, filtrage, troncature et tenseur.
            visualiser (bool): Active l'export des graphiques QC.
            dossier_export (str, optional): Dossier de sortie des graphiques QC.

        Returns:
            tuple[list[dict], list[np.ndarray], list[dict]]: `(resultats_par_fenetre,
                signaux_bruts_du_sujet, meta_brutes_du_sujet)`.
        """
        # 🟢 IMPORT DES NOUVEAUX PARAMÈTRES
        if params is None: params = {}
        shift_sec = params.get("fnirs_shift_sec") or 0.0
        fnirs_artefact_std = params.get("fnirs_artefact_std", 3.0)
        fnirs_filtre = params.get("fnirs_filtre", "passe_bande")
        ecg_ondelette = params.get("ecg_ondelette", "sym4")
        ecg_highcut_hz = params.get("ecg_highcut_hz", 24.0) # 🟢 Paramètre du filtre ECG
        baseline_mode = params.get("baseline_mode", "complete")
        chevauchement_step_s = params.get("chevauchement_step_s", None)
        
        print("\n" + "="*60)
        print(f"PIPELINE PHYSIOLOGIQUE — {Path(fichier_synchro).name}")
        
        import zipfile
        chemin_csv = Path(fichier_synchro)
        # Force explicitement la recherche d'un fichier nommé exactement "synchro.zip" 
        # situé au même niveau que le dossier parent.
        chemin_zip = chemin_csv.parent.with_name("synchro.zip")
        nom_interne = chemin_csv.name

        # Si le ZIP existe mais que le fichier CSV normal n'est pas là
        if chemin_zip.exists() and not chemin_csv.exists():
            print(f"  [Info] Lecture de {nom_interne} directement depuis l'archive ZIP (en RAM)...")
            with zipfile.ZipFile(chemin_zip, 'r') as z:
                # Gère le cas où le fichier est à la racine du zip ou dans un sous-dossier portant le même nom
                chemin_interne = nom_interne if nom_interne in z.namelist() else f"{chemin_zip.stem}/{nom_interne}"
                with z.open(chemin_interne) as f:
                    df = pd.read_csv(f)
        else:
            # Comportement classique si le fichier n'est pas zippé
            df = pd.read_csv(fichier_synchro)
        
        cols_hbo, cols_hbr, noms_courts = extraire_paires_canaux_fnirs(df.columns)
        
        cols_signaux = [col_ecg, col_resp, "t_acq"] + cols_hbo + cols_hbr
        
                
        # 1. t_acq en float64 obligatoire (évite la perte de précision sur timestamps Unix)
        t_array = None
        fs_reelle = 250.0
        if "t_acq" in df.columns:
            t_acq_s = pd.to_numeric(df["t_acq"], errors='coerce').astype(np.float64)
            t_acq_s = t_acq_s.interpolate(method='linear', limit_direction='both')
            df["t_acq"] = t_acq_s
            t_array = t_acq_s.values
            if len(t_array) > 1:
                dt_median = float(np.nanmedian(np.diff(t_array)))
                if dt_median > 0:
                    fs_reelle = round(1.0 / dt_median)
            self.ecg.fs = self.resp.fs = self.fnirs.fs = fs_reelle

        fs = fs_reelle

        # 2. Chargement des signaux physiologiques avec traçabilité des trous > 4s (limit=int(2*fs))
        limit_interp = int(2.0 * fs)  # ~500 échantillons à 250 Hz (comble jusqu'à ~4s en 'both')
        cols_physio = [c for c in ([col_ecg, col_resp] + cols_hbo + cols_hbr) if c and c in df.columns]
        masques_trous_longs = {}

        for col in cols_physio:
            s = pd.to_numeric(df[col], errors='coerce').astype(np.float32)
            
            # 1. On interpole de façon lissée UNIQUEMENT les micros-coupures (<= 4 secondes)
            s_interp_court = s.interpolate(method='linear', limit=limit_interp, limit_direction='both')
            
            # 2. On identifie formellement tout ce qui dépasse 4 secondes comme un "Trou Long"
            masques_trous_longs[col] = s_interp_court.isna().values
            
            # 3. CORRECTION : Au lieu de tirer une diagonale géante qui perturbe les filtres
            # de fréquences, on remplit les grands trous avec la médiane neutre du signal sain.
            mediane_saine = s_interp_court.median()
            
            # Sécurité si le canal est 100% vide/mort
            if pd.isna(mediane_saine):
                mediane_saine = 0.0
                
            df[col] = s_interp_court.fillna(mediane_saine)

        # 🟢 DÉLAI HÉMODYNAMIQUE (Recalage temporel : ramène t + shift_sec à l'instant t)
        if shift_sec > 0 and (cols_hbo or cols_hbr):
            shift_samples = int(round(shift_sec * fs_reelle))
            print(f"  [Info] Recalage hémodynamique fNIRS de -{shift_sec}s ({shift_samples} éch. avancés).")
            for col in cols_hbo + cols_hbr:
                # 1. Décalage du signal (ffill aux bords uniquement pour éviter un saut dans Butterworth)
                df[col] = df[col].shift(-shift_samples).ffill().fillna(0.0)
                # 2. Décalage strictement identique du masque de trous longs
                m_orig = masques_trous_longs[col]
                m_shift = np.empty_like(m_orig, dtype=bool)
                if shift_samples < len(m_orig):
                    m_shift[:-shift_samples] = m_orig[shift_samples:]
                    # Les 'shift_samples' derniers points sont du padding (ffill) -> marqués comme invalides !
                    m_shift[-shift_samples:] = True
                else:
                    m_shift[:] = True
                masques_trous_longs[col] = m_shift
                
        cols_textes = [c for c in df.columns if c not in cols_signaux]
        for col in cols_textes:
            if col in df.columns:
                df[col] = df[col].astype(str).replace('nan', '')
                
        import gc; gc.collect()

        candidats_evt = ["fnirs_Event_text", "Event", "evenement", "Markers", "stim", "trigger"]
        col_evt = next((c for c in candidats_evt if c in df.columns), None)
        
        if col_evt is None: col_evt = "COLONNE_INEXISTANTE" 
        fenetres = self._extraire_fenetres(df, participant_id, col_evt)
        
        if not fenetres or (len(fenetres) == 1 and fenetres[0][0] == "Signal_Entier"):
            msg = f"Sujet {participant_id} : aucun événement/bloc LSL exploitable (Signal_Entier uniquement). Extraction annulée."
            logging.warning(msg)
            print(f"    ⚠️ [Abandon] {msg}")
            if visualiser:
                # Permet de garder le graphique QC si demandé avant de quitter
                self.visualiser_tout(
                    t_array=t_array,
                    signal_ecg=df[col_ecg].values if col_ecg in df.columns else None,
                    signal_resp=df[col_resp].values if col_resp in df.columns else None,
                    data_hbo=df[cols_hbo].values.T if cols_hbo else None,
                    data_hbr=df[cols_hbr].values.T if cols_hbr else None,
                    noms_canaux_fnirs=[c.replace("fnirs_", "").replace("_O2Hb", "") for c in cols_hbo],
                    titre_sujet=participant_id, dossier_export=dossier_export, fenetres=[], params=params
                )
            del df
            return [], [], []
        
        # 🟢 GESTION DYNAMIQUE DE LA BASELINE ET DE LA FAMILIARISATION
        duree_max_fam_sec = float(params.get("familiarisation_max_sec", 360.0))  # 6 minutes par défaut
        nouvelles_fenetres = []
        for f_nom, f_deb, f_fin in fenetres:
            f_nom_low = str(f_nom).lower()
            
            # 1. Troncature de la Baseline (si 'last_60s', 'last_30s', etc.)
            if "baseline" in f_nom_low and baseline_mode.startswith("last_"):
                try:
                    sec = float(baseline_mode.split("_")[1].replace("s", ""))
                    f_deb = max(f_deb, f_fin - int(sec * fs))
                    print(f"  [Info] Baseline tronquée aux {sec} dernières secondes.")
                except Exception:
                    pass
                    
            # 2. Troncature de la Familiarisation aux 6 dernières minutes (360s)
            elif "vas ended" in f_nom_low and duree_max_fam_sec > 0:
                duree_fam_actuelle = (f_fin - f_deb) / fs
                if duree_fam_actuelle > duree_max_fam_sec:
                    f_deb = max(f_deb, f_fin - int(duree_max_fam_sec * fs))
                    print(f"  [Info] Familiarisation réduite de {duree_fam_actuelle:.1f}s aux {duree_max_fam_sec:.0f} dernières secondes (6 min).")
                    
            nouvelles_fenetres.append((f_nom, f_deb, f_fin))
        fenetres = nouvelles_fenetres

        resultats_par_fenetre = []
        signaux_bruts_du_sujet = [] 
        meta_brutes_du_sujet = []   
        
        n_ch_reel = len(cols_hbo)
        n_ch_tenseur = int(params.get("n_canaux_fnirs_tenseur") or N_CANAUX_FNIRS_TENSEUR or n_ch_reel)
        if n_ch_reel > n_ch_tenseur:
            raise ValueError(f"{participant_id} : {n_ch_reel} canaux fNIRS > {n_ch_tenseur} emplacements du tenseur.")
        idx_hbo = list(range(4, 4 + n_ch_tenseur))
        idx_hbr = list(range(4 + n_ch_tenseur, 4 + 2 * n_ch_tenseur))
        idx_ind = list(range(4 + 2 * n_ch_tenseur, 4 + 3 * n_ch_tenseur))

        # =====================================================================
        # 🟢 NOUVEAU : PRÉTRAITEMENT GLOBAL (FULL SIGNAL) DE TOUS LES SIGNAUX
        # =====================================================================
        print("  [Info] Prétraitement de l'ECG, de la Respiration et de la fNIRS sur le signal complet...")
        
        # Sauvegarde des signaux bruts pour les graphiques de Contrôle Qualité (QC)
        if visualiser:
            sig_ecg_brut = df[col_ecg].values.copy() if col_ecg in df.columns else None
            sig_resp_brut = df[col_resp].values.copy() if col_resp in df.columns else None
            d_hbo_brut = df[cols_hbo].values.T.copy() if len(cols_hbo) > 0 else None
            d_hbr_brut = df[cols_hbr].values.T.copy() if len(cols_hbr) > 0 else None

        # --- 0. IDENTIFICATION UNIQUE DE LA FENÊTRE DE RÉFÉRENCE CONTINUE ---
        idx_deb_ref, idx_fin_ref, source_ref_globale = _choisir_fenetre_reference(fenetres)
        if source_ref_globale != "Baseline":
            msg = (f"Sujet {participant_id} : pas de Baseline exploitable -> Z-score global (ECG/RSP/fNIRS) "
                   f"ancré sur '{source_ref_globale}'.")
            logging.warning(msg)
            print(f"    ⚠️ [Alerte Référence] {msg}")
        else:
            print(f"  [Info] Référence globale (ECG/RSP/fNIRS) fixée sur le segment continu : {source_ref_globale}")

        # --- 1. ECG ---
        global_mu_ecg, global_std_ecg = None, None
        if col_ecg in df.columns:
            df[col_ecg] = self.ecg.pretraiter(df[col_ecg].values, ondelette=ecg_ondelette, highcut=ecg_highcut_hz)
            trou_ecg = masques_trous_longs.get(col_ecg, np.zeros(len(df), dtype=bool))
            df["trou_ecg"] = trou_ecg.astype(int)
            sl_ref = slice(idx_deb_ref, idx_fin_ref) if idx_deb_ref is not None else slice(None)
            seg_ecg = df[col_ecg].values[sl_ref][~trou_ecg[sl_ref]]
            if len(seg_ecg) > 0 and np.std(seg_ecg) > 0:
                global_mu_ecg = float(np.mean(seg_ecg))
                global_std_ecg = max(float(np.std(seg_ecg)), 1e-3)

        # --- 2. RESPIRATION ---
        global_mu_resp, global_std_resp = None, None
        if col_resp in df.columns:
            signal_filtre = self.resp._filtre_passe_bande(df[col_resp].values)
            # signal_lisse = self.resp._moyenne_mobile(signal_filtre)
            signal_lisse = signal_filtre  # On supprime le lissage car il est redondant avec le filtrage passe-bande
            trou_resp = masques_trous_longs.get(col_resp, np.zeros(len(df), dtype=bool))
            df["trou_resp"] = trou_resp.astype(int)
            sl_ref = slice(idx_deb_ref, idx_fin_ref) if idx_deb_ref is not None else slice(None)
            seg_resp = signal_lisse[sl_ref][~trou_resp[sl_ref]]
            if len(seg_resp) > 0 and np.std(seg_resp) > 0:
                global_mu_resp = float(np.mean(seg_resp))
                global_std_resp = max(float(np.std(seg_resp)), 1e-3)
                df[col_resp] = (signal_lisse - global_mu_resp) / global_std_resp
            else:
                # Sécurité : on ne laisse jamais le signal brut non filtré dans df[col_resp]
                df[col_resp] = 0.0  
                 
        # --- 3. fNIRS ---
        if cols_hbo and cols_hbr:
            data_hbo_full = df[cols_hbo].values.T
            data_hbr_full = df[cols_hbr].values.T
            
            # 🟢 ÉTAPE 1 : Filtre Ondelette (db5) contre les shifts de baseline
            hbo_wav = self.fnirs._debruitage_ondelette_fnirs(data_hbo_full, ondelette='db5')
            hbr_wav = self.fnirs._debruitage_ondelette_fnirs(data_hbr_full, ondelette='db5')
            
            # 🟢 ÉTAPE 2 : Détection des artéfacts par variance et correction Spline
            hbo_clean, mask_hbo, reject_hbo = self.fnirs._corriger_artefacts(hbo_wav, seuil_std=fnirs_artefact_std)
            hbr_clean, mask_hbr, reject_hbr = self.fnirs._corriger_artefacts(hbr_wav, seuil_std=fnirs_artefact_std)
            
            # 🟢 Fusion avec les trous longs (> 4s, déjà recalés si shift_sec > 0) ET sauvegarde dans df
            for i, col in enumerate(cols_hbo): 
                reject_hbo[i] |= masques_trous_longs[col]
                df[f"mask_{col}"] = mask_hbo[i].astype(int)
                df[f"reject_{col}"] = reject_hbo[i].astype(int)
            for i, col in enumerate(cols_hbr): 
                reject_hbr[i] |= masques_trous_longs[col]
                df[f"mask_{col}"] = mask_hbr[i].astype(int)
                df[f"reject_{col}"] = reject_hbr[i].astype(int)
            
            # 🟢 ÉTAPE 3 : Filtrage Butterworth classique
            if fnirs_filtre == "passe_bas":
                hbo_filt = self.fnirs._filtre_passe_bas(hbo_clean)
                hbr_filt = self.fnirs._filtre_passe_bas(hbr_clean)
            else:
                hbo_filt = self.fnirs._filtre_passe_bande(hbo_clean)
                hbr_filt = self.fnirs._filtre_passe_bande(hbr_clean)
                
            # 🟢 ÉTAPE 4 : Marquage Final (Suppression)
            # On applique les NaN (exclusion) APRÈS le filtre Butterworth pour ne pas le faire planter mathématiquement
            hbo_filt[reject_hbo] = np.nan
            hbr_filt[reject_hbr] = np.nan
            
            df[cols_hbo] = hbo_filt.T
            df[cols_hbr] = hbr_filt.T
            
            # 🟢 Calcul des statistiques de référence sur le segment continu (sans biais de chevauchement)
            sl_ref = slice(idx_deb_ref, idx_fin_ref) if idx_deb_ref is not None else slice(None)
            ref_hbo_stats, ref_hbr_stats = [], []
            for k in range(n_ch_reel):
                v_o = hbo_filt[k, sl_ref][~np.isnan(hbo_filt[k, sl_ref])]
                v_r = hbr_filt[k, sl_ref][~np.isnan(hbr_filt[k, sl_ref])]
                if v_o.size > 0 and v_r.size > 0:
                    ref_hbo_stats.append((float(np.mean(v_o)), max(float(np.std(v_o)), 1e-3)))
                    ref_hbr_stats.append((float(np.mean(v_r)), max(float(np.std(v_r)), 1e-3)))
                else:
                    ref_hbo_stats.append(None)
                    ref_hbr_stats.append(None)
        # =====================================================================

        for nom_fenetre, idx_debut, idx_fin in fenetres:
            vrai_numero_bloc = extraire_numero_bloc(nom_fenetre)
            duree_totale_s = (idx_fin - idx_debut) / fs
            window_size_samples = int(window_size_s * fs)
            print(f"\n  --- Époque : {nom_fenetre} ({duree_totale_s:.1f} s) ---")
            
            if (idx_fin - idx_debut) >= window_size_samples or "baseline" in nom_fenetre.lower():
                
                # 🟢 CORRECTION: Empêche np.linspace d'aller en arrière sur une baseline courte
                if (idx_fin - idx_debut) < window_size_samples:
                    starts = np.array([idx_debut], dtype=int)
                elif chevauchement_step_s is not None and chevauchement_step_s > 0:
                    step_samples = max(1, int(chevauchement_step_s * fs))
                    starts_list = list(np.arange(idx_debut, idx_fin - window_size_samples + 1, step_samples))
                    if len(starts_list) > 0:
                        derniere_fin = starts_list[-1] + window_size_samples
                        signal_perdu_sec = (idx_fin - derniere_fin) / fs
                        if signal_perdu_sec > 15.0:
                            starts_list.append(idx_fin - window_size_samples)
                    starts = np.unique(np.array(starts_list, dtype=int))
                else:
                    starts = np.unique(np.linspace(idx_debut, idx_fin - window_size_samples, n_sous_fenetres, dtype=int))
                
                nb_sous_fenetres_actuel = len(starts)
                    
                for i, start in enumerate(starts, 1):
                    try:
                        # 1. DÉFINITION DE LA FENÊTRE COURTE STANDARD (ex: 90s)
                        end = min(start + window_size_samples, idx_fin)
                        df_fen_short = df.iloc[start:end]
                        
                        # 2. DÉFINITION DE LA FENÊTRE LONGUE (5 minutes / 300s) RÉTROACTIVE
                        window_size_long_samples = int(300.0 * fs)
                        start_long = max(0, end - window_size_long_samples)
                        df_fen_long = df.iloc[start_long:end]

                        pct = int((i - 1) / (nb_sous_fenetres_actuel - 1) * 100) if nb_sous_fenetres_actuel > 1 else 0
                        features_fenetre = {
                            "Event_Name": f"{nom_fenetre}_Part{i}", 
                            "Parent_Event": nom_fenetre, 
                            "occurrence_bloc": vrai_numero_bloc,   # <- AJOUTÉ
                            "sous_fenetre_locale": i,              # <- AJOUTÉ
                            "Progression": pct, 
                            "Duration_s": min(float(window_size_s), round(len(df_fen_short) / fs, 2)),
                            "Time_Offset_s": float(start / fs)  # 🟢 NOUVEAU : Marqueur temporel absolu
                        }
                        
                        # TAILLE CIBLE DYNAMIQUE (50 Hz) pour le signal 3D
                        taille_cible = int(window_size_s * 50)
                        duree_reelle = len(df_fen_short) / fs
                        points_valides = min(taille_cible, int(duree_reelle * 50))
                        
                        ecg_fixe = np.zeros(taille_cible); ind_ecg = np.zeros(taille_cible)
                        resp_fixe = np.zeros(taille_cible); ind_resp = np.zeros(taille_cible)
                        fnirs_hbo_fixe = np.zeros((n_ch_tenseur, taille_cible))
                        fnirs_hbr_fixe = np.zeros((n_ch_tenseur, taille_cible))
                        ind_fnirs = np.zeros((n_ch_tenseur, taille_cible))                      
                        
                        df_ecg = None
                        
                        # ==========================================================
                        # EXTRACTION ECG (MULTI-RÉSOLUTION)
                        # ==========================================================
                        if col_ecg in df.columns:
                            try: 
                                sig_e_short = df_fen_short[col_ecg].values
                                sig_e_long = df_fen_long[col_ecg].values
                                
                                ratio_trou_ecg = df_fen_short["trou_ecg"].mean() if "trou_ecg" in df_fen_short else 0.0
                                if np.std(sig_e_short) > 0 and ratio_trou_ecg == 0.0:
                                    # A. Extraction sur la fenêtre courte (Réaction immédiate)
                                    feats_ecg_short, df_ecg = self.ecg.extraire_features(sig_e_short)
                                    
                                    # B. Extraction sur la fenêtre longue de 5 min (Régulation globale)
                                    # On ne l'exécute que si on a au moins 3 minutes de recul (180s) pour éviter les erreurs au tout début de l'enregistrement
                                    if np.std(sig_e_long) > 0 and len(sig_e_long) > int(180 * fs):
                                        feats_ecg_long, _ = self.ecg.extraire_features(sig_e_long)
                                    else:
                                        # Repli sur la fenêtre courte si on est dans les 3 premières minutes de l'expérience
                                        feats_ecg_long = feats_ecg_short.copy()
                                    
                                    bpm_mean = feats_ecg_short.get("HR_Mean", 0)
                                    sqi_ecg = feats_ecg_short.get("Quality_SQI", 1.0)
                                    
                                    # Rejet si FC hors bornes OU si la forme QRS moyenne est trop dégradée (< 0.5)
                                    if (40 <= bpm_mean <= 180) and (np.isnan(sqi_ecg) or sqi_ecg >= 0.50):
                                        ecg_fixe[:points_valides] = resample_poly(sig_e_short, points_valides, len(sig_e_short))
                                        ind_ecg[:points_valides] = np.ones(points_valides)
                                        
                                        # C. FUSION DES DEUX ÉCHELLES DE TEMPS
                                        # On prend la majorité des variables sur la fenêtre courte...
                                        features_finales_ecg = {f"ECG_{k}": v for k, v in feats_ecg_short.items()}
                                        
                                        # ... ET on écrase les variables nécessitant du temps long par celles de la fenêtre de 5 min
                                        variables_long_terme = ["HRV_VLF", "HRV_SD2", "HRV_SD1SD2", "HRV_DFA_alpha2"]
                                        for var in variables_long_terme:
                                            if var in feats_ecg_long:
                                                # On modifie le nom pour se rappeler qu'elles viennent de la fenêtre 5min
                                                features_finales_ecg[f"ECG_{var}_5min"] = feats_ecg_long[var]
                                                # On supprime la version courte tronquée pour ne pas polluer l'IA
                                                if f"ECG_{var}" in features_finales_ecg:
                                                    del features_finales_ecg[f"ECG_{var}"]
                                                    
                                        features_fenetre.update(features_finales_ecg)
                                    else:
                                        logging.warning(
                                            f"Sujet {participant_id} | {nom_fenetre}_Part{i} | "
                                            f"Rejet ECG: FC={bpm_mean:.1f} bpm, SQI={sqi_ecg:.2f}"
                                        )
                                        df_ecg = None  
                            except Exception as e: 
                                df_ecg = None  # 🟢 Réinitialisation impérative pour éviter un calcul RSA orphelin
                                logging.warning(f"Sujet {participant_id} | Fenêtre {nom_fenetre}_Part{i} | Échec ECG : {str(e)}")
                                
                        # ==========================================================
                        # EXTRACTION RESPIRATION (MULTI-RÉSOLUTION)
                        # ==========================================================
                        if col_resp in df.columns:
                            try: 
                                sig_r_short = df_fen_short[col_resp].values
                                sig_r_long = df_fen_long[col_resp].values
                                ratio_trou_resp = df_fen_short["trou_resp"].mean() if "trou_resp" in df_fen_short else 0.0
                                
                                if np.std(sig_r_short) > 0 and ratio_trou_resp == 0.0 and global_mu_resp is not None:
                                    # A. Extraction sur la fenêtre courte (Réactivité immédiate et RSA)
                                    feats_rsp_short = self.resp.extraire_features(sig_r_short, df_ecg=df_ecg)
                                    
                                    # B. Extraction sur la fenêtre longue de 5 min (Variabilité à long terme)
                                    # S'exécute si on a au moins 3 minutes de recul (180s)
                                    if np.std(sig_r_long) > 0 and len(sig_r_long) > int(180 * fs):
                                        # Pas besoin de passer df_ecg ici, on ne veut que les features de variabilité
                                        feats_rsp_long = self.resp.extraire_features(sig_r_long)
                                    else:
                                        feats_rsp_long = feats_rsp_short.copy()

                                    rsp_rate = feats_rsp_short.get("RSP_Rate_Mean", 0)
                                    if 6 <= rsp_rate <= 40:
                                        resp_fixe[:points_valides] = resample_poly(sig_r_short, points_valides, len(sig_r_short))
                                        ind_resp[:points_valides] = np.ones(points_valides)
                                        
                                        # C. FUSION DES DEUX ÉCHELLES DE TEMPS
                                        features_finales_rsp = {f"{k}": v for k, v in feats_rsp_short.items()}
                                        
                                        # Variables respiratoires écrasées par la version 5 minutes
                                        variables_long_terme_rsp = ["RSP_Poincare_SD2", "RSP_SD1SD2"]
                                        
                                        # Note : Si vous avez ajouté l'entropie spectrale, ajoutez "RSP_Spectral_Entropy" à la liste ci-dessus
                                        
                                        for var in variables_long_terme_rsp:
                                            if var in feats_rsp_long:
                                                features_finales_rsp[f"{var}_5min"] = feats_rsp_long[var]
                                                # Suppression de la version courte tronquée
                                                if var in features_finales_rsp:
                                                    del features_finales_rsp[var]
                                                    
                                        features_fenetre.update(features_finales_rsp)
                                    else:
                                        logging.warning(f"Sujet {participant_id} | {nom_fenetre}_Part{i} | Rejet RESP: Rate aberrante ({rsp_rate:.1f} c/m)")
                            except Exception as e: 
                                logging.warning(f"Sujet {participant_id} | Fenêtre {nom_fenetre}_Part{i} | Échec RESP : {str(e)}")
                            
                        # ==========================================================
                        # EXTRACTION fNIRS (MULTI-RÉSOLUTION 60s / 5min)
                        # ==========================================================
                        if cols_hbo and cols_hbr:
                            try: 
                                # Matrices de données pré-filtrées (n_ch_reel, n_samples)
                                hbo_short_T = df_fen_short[cols_hbo].values.T
                                hbr_short_T = df_fen_short[cols_hbr].values.T
                                hbo_long_T  = df_fen_long[cols_hbo].values.T
                                hbr_long_T  = df_fen_long[cols_hbr].values.T
                                
                                # Vérification qu'au moins un canal contient du signal valide non constant
                                if np.nanstd(hbo_short_T) > 0 or np.nanstd(hbr_short_T) > 0:
                                    
                                    # --- A. Extraction sur la fenêtre courte ---
                                    mask_hbo_short   = df_fen_short[[f"mask_{c}" for c in cols_hbo]].values.T
                                    mask_hbr_short   = df_fen_short[[f"mask_{c}" for c in cols_hbr]].values.T
                                    reject_hbo_short = df_fen_short[[f"reject_{c}" for c in cols_hbo]].values.T
                                    reject_hbr_short = df_fen_short[[f"reject_{c}" for c in cols_hbr]].values.T
                                    
                                    feats_fnirs_short = self.fnirs.extraire_features(
                                        hbo_short_T, hbr_short_T, 
                                        noms_canaux=noms_courts,
                                        mask_hbo=mask_hbo_short, mask_hbr=mask_hbr_short,
                                        reject_hbo=reject_hbo_short, reject_hbr=reject_hbr_short
                                    )

                                    # --- B. Extraction sur la fenêtre longue de 5 min ---
                                    if hbo_long_T.shape[1] > int(180 * fs):
                                        mask_hbo_long   = df_fen_long[[f"mask_{c}" for c in cols_hbo]].values.T
                                        mask_hbr_long   = df_fen_long[[f"mask_{c}" for c in cols_hbr]].values.T
                                        reject_hbo_long = df_fen_long[[f"reject_{c}" for c in cols_hbo]].values.T
                                        reject_hbr_long = df_fen_long[[f"reject_{c}" for c in cols_hbr]].values.T
                                        
                                        feats_fnirs_long = self.fnirs.extraire_features(
                                            hbo_long_T, hbr_long_T, 
                                            noms_canaux=noms_courts,
                                            mask_hbo=mask_hbo_long, mask_hbr=mask_hbr_long,
                                            reject_hbo=reject_hbo_long, reject_hbr=reject_hbr_long
                                        )
                                    else:
                                        feats_fnirs_long = feats_fnirs_short.copy()

                                    # --- C. FUSION DES ÉCHELLES DE TEMPS (Placé AVANT le tenseur 3D) ---
                                    features_finales_fnirs = {f"{k}": v for k, v in feats_fnirs_short.items()}
                                    mots_cles_long_terme = ["psd_LF", "Sample_Entropy", "Coh_", "SEF_90"]
                                    
                                    for key_long, val_long in feats_fnirs_long.items():
                                        if any(mot in key_long for mot in mots_cles_long_terme):
                                            features_finales_fnirs[f"{key_long}_5min"] = val_long
                                            features_finales_fnirs.pop(key_long, None)

                                    # Enregistrement immédiat des features tabulaires fNIRS
                                    features_fenetre.update(features_finales_fnirs)

                                    # --- D. Préparation des signaux par canal pour le tenseur 3D ---
                                    # Forme de fnirs_hbo_fixe / fnirs_hbr_fixe / ind_fnirs : (n_ch_tenseur, taille_cible)
                                    # Axe 0 = canal (ch_k), Axe 1 = temps (:points_valides)
                                    if points_valides > 0 and len(df_fen_short) > 0:
                                        idx_temps = np.arange(hbo_short_T.shape[1])
                                        for ch_k in range(n_ch_reel):
                                            sig_o = hbo_short_T[ch_k]
                                            sig_r = hbr_short_T[ch_k]
                                            valides_k = (~np.isnan(sig_o)) & (~np.isnan(sig_r))
                                            
                                            # Le canal est intégré au tenseur 3D s'il a au moins 50% de points sains
                                            if np.mean(valides_k) >= 0.5 and np.sum(valides_k) >= 2:
                                                sig_o_continu = np.interp(idx_temps, idx_temps[valides_k], sig_o[valides_k])
                                                sig_r_continu = np.interp(idx_temps, idx_temps[valides_k], sig_r[valides_k])
                                                
                                                fnirs_hbo_fixe[ch_k, :points_valides] = resample_poly(
                                                    sig_o_continu, points_valides, len(sig_o_continu)
                                                )
                                                fnirs_hbr_fixe[ch_k, :points_valides] = resample_poly(
                                                    sig_r_continu, points_valides, len(sig_r_continu)
                                                )
                                                ind_fnirs[ch_k, :points_valides] = 1.0
                            except Exception as e: 
                                logging.warning(f"Sujet {participant_id} | Fenêtre {nom_fenetre}_Part{i} | Échec fNIRS : {str(e)}")
                        
                        matrice_multicanal = np.column_stack((
                            ecg_fixe, ind_ecg, resp_fixe, ind_resp,
                            fnirs_hbo_fixe.T, fnirs_hbr_fixe.T, ind_fnirs.T))   # (T, 4 + 3N)
                        signaux_bruts_du_sujet.append(matrice_multicanal)
                        meta_brutes_du_sujet.append({
                            "participant_id": participant_id,
                            "occurrence_bloc": vrai_numero_bloc,   # <- vrai numéro de bloc, cohérent avec df_features
                            "sous_fenetre_locale": i,               # optionnel, gardé pour QC/traçabilité
                        })
                        resultats_par_fenetre.append(features_fenetre)
                    except Exception as e: 
                        logging.error(f"Sujet {participant_id} | Fenêtre {nom_fenetre}_Part{i} | Échec critique construction tenseur : {str(e)}")
                        continue
            else:
                # 🟢 FIX POINT 3 : Asymétrie résolue ! La fenêtre est totalement abandonnée.
                msg = f"  [⚠️ IGNORÉ] Tâche trop courte ({duree_totale_s:.1f}s < {window_size_s}s). Ignorée pour maintenir la symétrie CSV/NPY."
                print(msg)
                logging.warning(f"Sujet {participant_id} | {msg}")
            
        print("\n  [Baseline] Recherche de la phase de référence pour soustraction...")
        # 🟢 CORRECTION : Utilisation de .lower() ici aussi
        baseline_windows = [res for res in resultats_par_fenetre if "baseline start" in str(res.get("Parent_Event", "")).lower()]
        
        # 🟢 FIX POINT 2 : On repère aussi la familiarisation pour s'en servir de Back-up
        fam_windows = [res for res in resultats_par_fenetre if "vas ended" in str(res.get("Parent_Event", "")).lower()]
        
        baseline_dict = {}
        if baseline_windows:
            cles_possibles = list(dict.fromkeys(k for bw in baseline_windows for k in bw))  # union des clés de TOUTES les fenêtres
            for cle in cles_possibles:
                if cle not in CLES_META_FENETRE:
                    valeurs_valides = [bw.get(cle) for bw in baseline_windows if isinstance(bw.get(cle), (int, float, np.number)) and not np.isnan(bw.get(cle))]
                    if valeurs_valides: baseline_dict[cle] = np.mean(valeurs_valides)
                    
        fam_dict = {}
        if fam_windows:
            cles_possibles = list(dict.fromkeys(k for fw in fam_windows for k in fw))
            for cle in cles_possibles:
                if cle not in CLES_META_FENETRE:
                    valeurs_valides = [fw.get(cle) for fw in fam_windows if isinstance(fw.get(cle), (int, float, np.number)) and not np.isnan(fw.get(cle))]
                    if valeurs_valides: fam_dict[cle] = np.mean(valeurs_valides)
            
        for res in resultats_par_fenetre:
            if "baseline start" not in str(res.get("Parent_Event", "")).lower():
                nouvelles_features = {}
                sources_ref = set()  # Traçabilité : références réellement utilisées pour cette fenêtre
                
                for cle, valeur in list(res.items()): 
                    if isinstance(valeur, (int, float, np.number)) and not np.isnan(valeur):
                        val_ref = None
                        if cle in baseline_dict:
                            val_ref = baseline_dict[cle]
                            sources_ref.add("Vrai_Repos")
                        elif cle in fam_dict:
                            val_ref = fam_dict[cle]
                            sources_ref.add("Familiarisation")
                            
                        if val_ref is not None:
                            nouvelles_features[f"Delta_{cle}"] = float(valeur) - float(val_ref)
                            nouvelles_features[f"Relatif_{cle}"] = float(np.clip((float(valeur) - float(val_ref)) / (abs(float(val_ref)) + 1e-8), -100.0, 100.0))
                            
                ref_utilisee = "Aucune" if not sources_ref else (next(iter(sources_ref)) if len(sources_ref) == 1 else "Mixte")
                nouvelles_features["Reference_Delta"] = ref_utilisee  # "Mixte" = certaines features sur baseline, d'autres sur familiarisation
                res.update(nouvelles_features)
                
        # =====================================================================
        # NORMALISATION GLOBALE DU SIGNAL 3D (ANCRAGE CONTINU HOMOGÈNE)
        # =====================================================================
        if source_ref_globale in ("Baseline", "Familiarisation"):
            canaux_ok, canaux_fnirs_morts = [], []
            ecg_mort = False
            resp_mort = False

            if col_ecg in df.columns:
                if global_mu_ecg is not None and global_std_ecg is not None:
                    canaux_ok.append((0, 1, global_mu_ecg, global_std_ecg))
                else:
                    ecg_mort = True
                    msg = f"Sujet {participant_id} : aucune donnée ECG valide en référence ({source_ref_globale}) -> canal ECG du tenseur 3D invalidé (0 + indicateur 0)."
                    logging.warning(msg); print(f"    ⚠️ [Alerte] {msg}")

            if col_resp in df.columns:
                if global_mu_resp is None or global_std_resp is None:
                    resp_mort = True
                    msg = f"Sujet {participant_id} : aucune donnée RESP valide en référence ({source_ref_globale}) -> canal RESP du tenseur 3D invalidé (0 + indicateur 0)."
                    logging.warning(msg); print(f"    ⚠️ [Alerte] {msg}")

            if cols_hbo and cols_hbr:
                for k in range(n_ch_reel):
                    if ref_hbo_stats[k] is not None and ref_hbr_stats[k] is not None:
                        canaux_ok.append((idx_hbo[k], idx_ind[k], ref_hbo_stats[k][0], ref_hbo_stats[k][1]))
                        canaux_ok.append((idx_hbr[k], idx_ind[k], ref_hbr_stats[k][0], ref_hbr_stats[k][1]))
                    else:
                        canaux_fnirs_morts.append(k)

            if canaux_fnirs_morts:
                msg = (f"Sujet {participant_id} : canaux fNIRS sans donnée valide en référence ({source_ref_globale}) "
                       f"{[noms_courts[k] for k in canaux_fnirs_morts]} -> invalidés (0 + indicateur 0).")
                logging.warning(msg); print(f"    ⚠️ [Alerte] {msg}")

            for i in range(len(signaux_bruts_du_sujet)):
                s = signaux_bruts_du_sujet[i]
                for c, ind_c, mu, sd in canaux_ok:
                    m = s[:, ind_c] == 1
                    s[m, c] = (s[m, c] - mu) / sd
                if ecg_mort:
                    s[:, [0, 1]] = 0.0  # Remet l'ECG et son indicateur de validité à 0.0
                if resp_mort:
                    s[:, [2, 3]] = 0.0  # Remet la Respiration et son indicateur de validité à 0.0
                for k in canaux_fnirs_morts:
                    s[:, [idx_hbo[k], idx_hbr[k], idx_ind[k]]] = 0.0
        else:
            msg = (f"Sujet {participant_id} : ni Baseline ni Familiarisation -> impossible "
                   f"d'ancrer le Z-score des ondes brutes. Participant EXCLU du tenseur 3D.")
            logging.warning(msg); print(f"    ⚠️ [Alerte] {msg}")
            signaux_bruts_du_sujet, meta_brutes_du_sujet = [], []

        # =====================================================================
        # VISUALISATION FINALE (Restaurée de la V6)
        # =====================================================================
        if visualiser:
            print(f"  [Visualisation] Génération des graphiques pour {participant_id}...")
            # 🟢 CORRECTION : On utilise les variables '_brut' sauvegardées au début
            # au lieu du df qui contient maintenant les signaux déjà pré-traités !
            sig_ecg = sig_ecg_brut if col_ecg in df.columns else None
            sig_resp = sig_resp_brut if col_resp in df.columns else None
            d_hbo = d_hbo_brut if len(cols_hbo) > 0 else None
            d_hbr = d_hbr_brut if len(cols_hbr) > 0 else None

            self.visualiser_tout(
                t_array=t_array, signal_ecg=sig_ecg, signal_resp=sig_resp,
                data_hbo=d_hbo, data_hbr=d_hbr, noms_canaux_fnirs=noms_courts,
                titre_sujet=participant_id, dossier_export=dossier_export, fenetres=fenetres,
                global_mu_resp=global_mu_resp, global_std_resp=global_std_resp, params=params
            )
                    
        del df
        if visualiser:
            del sig_ecg_brut, sig_resp_brut, d_hbo_brut, d_hbr_brut, sig_ecg, sig_resp, d_hbo, d_hbr
        import gc; gc.collect()
                    
        return resultats_par_fenetre, signaux_bruts_du_sujet, meta_brutes_du_sujet