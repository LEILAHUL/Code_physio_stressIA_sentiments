# preparation/synchronisation.py
"""
Synchronisation et fusion des signaux ECG/RESP (AcqKnowledge) et fNIRS (OxySoft)
==================================================================================

Problème :
    Les deux systèmes d'acquisition démarrent à des instants différents et ont
    des fréquences d'échantillonnage différentes :
        • ECG/RESP  : 250 Hz  (1 échantillon toutes les 4 ms)
        • fNIRS     : 150 Hz   (1 échantillon toutes les 6.6 ms)

    → On ne peut pas simplement concaténer les colonnes : les lignes ne
      correspondent pas au même instant temporel.

Solution — Synchronisation par événements partagés :
    Les deux systèmes enregistrent le même stimulus externe (trigger TTL ou
    marqueur logiciel) :
        • Fichier ECG/RESP : colonne CH4 → quasi-zéro sauf lors d'un événement
          (ex. : valeur > 0.5 V pendant 1–2 ms)
        • Fichier fNIRS    : colonne 19 (index 18) → entier non nul au moment
          du même stimulus

    Algorithme :
        1. Détecter le 1er événement dans chaque fichier (front montant)
        2. Calculer l'offset temporel entre les deux débuts (t_ecg_evt - t_fnirs_evt)
        3. Rééchantillonner le fNIRS à 250 Hz par interpolation linéaire
        4. Aligner sur la fenêtre temporelle commune (overlap après offset)
        5. Fusionner en un seul DataFrame et sauvegarder en CSV

Résultat :
    Un CSV par participant avec toutes les colonnes ECG, RESP et fNIRS
    synchronisées sur le même axe temporel (250 Hz), avec une colonne
    'evenement' fusionnée des deux sources.

Dépendances :
    pip install pandas numpy scipy matplotlib
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scipy import signal as sp_signal

warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 0 — CONFIGURATION
# =============================================================================

DOSSIER_ACQ   = r"Acqknowledge/export"
DOSSIER_FNIRS = r"fNIRS/export"
DOSSIER_SYNCHRO = r"synchro"

FS_ACQ   = 250.0   # Hz — fréquence ECG/RESP (AcqKnowledge)
FS_FNIRS = 150.0    # Hz — fréquence fNIRS (OxySoft)

# Colonne événement dans le CSV ECG/RESP (_clean.csv)
COL_EVT_ACQ   = "CH4"

# Index (0-based) de la colonne événement dans le CSV fNIRS (_clean.csv)
# La colonne 19 du fichier = index 18 dans un DataFrame 0-indexé
IDX_EVT_FNIRS = 18

# Seuil de détection des fronts montants
SEUIL_EVT_ACQ   = 0.1    # Volts — valeur au-dessus de laquelle CH4 est un événement
SEUIL_EVT_FNIRS = 0.1    # Valeur non nulle dans la colonne fNIRS (souvent 1, 2, 3…)


# =============================================================================
# SECTION 1 — CHARGEMENT DES CSV PROPRES
# =============================================================================

def convert_to_csv_ecg_resp(
        fichier_entree: str = None,
        fichier_sortie: str = None,
) -> dict:
    """
    Convertit un fichier AcqKnowledge (.txt) en CSV propre et détecte
    automatiquement les colonnes ECG et Respiration brutes depuis
    le header.

    Le header AcqKnowledge liste les canaux dans cet ordre :
        ECG Brut [Sans titre1.acq, CH1]        → CH0
        mV
        Données respiration [...]               → CH1
        Volts
        ...
        ECG Brut [...] FIR High Pass FIR Low Pass → CH5  (filtré, ignoré)
        Données respiration [...] FIR Band Pass   → CH6  (filtré → col_resp)
        sec\tCH0\tCH1\t...

    Règles de détection :
        col_ecg  : contient "ECG"           ET sans mot de filtre (FIR, High, Low, Band)
        col_resp : contient "respiration"   ET avec mot de filtre passe-bande

    Args:
        fichier_entree : Chemin du .txt AcqKnowledge
        fichier_sortie : Chemin du .csv de sortie (défaut : même nom + _clean.csv)

    Returns:
        dict {'fichier_csv', 'col_ecg', 'col_resp', 'mapping'}
    """
    import pandas as pd

    if fichier_sortie is None:
        fichier_sortie = str(Path(fichier_entree).parent /
                             (Path(fichier_entree).stem + "_clean.csv"))

    print(f"  [ACQ] Conversion : {Path(fichier_entree).name}")

    # --- Lecture du header ---
    UNITES   = {"mV", "Volts", "V", "µV", "uV", "g", "Degrés", "Degrees", "%", "bpm"}
    MOTS_FILTRE = {"fir", "high pass", "low pass", "band pass", "low+high",
                   "filtre", "filter", "passe", "bande"}

    descriptions  = []
    index_entete  = None

    with open(fichier_entree, "r", encoding="utf-8", errors="replace") as f:
        lignes = f.readlines()

    for i, ligne in enumerate(lignes):
        s = ligne.strip()
        if s.lower().startswith("sec\t") or s.lower().startswith("sec,"):
            index_entete = i
            break
        if (not s or s.startswith("Graphe") or s.startswith("Enregistrement")
                or s.endswith("msec/échantillon") or s.endswith("canaux")
                or s.endswith("channels") or s in UNITES
                or s.startswith("participant")):
            continue
        descriptions.append(s)

    if index_entete is None:
        for i, ligne in enumerate(lignes):
            if "\tCH0\t" in ligne or "\tCH0," in ligne:
                index_entete = i
                break
    if index_entete is None:
        raise ValueError(f"Header introuvable dans {fichier_entree}")

    sep = "\t" if "\t" in lignes[index_entete] else ","
    ch_names = [c.strip() for c in lignes[index_entete].strip().split(sep)
                if c.strip().lower().startswith("ch")]
    # Création du dictionnaire en se protégeant contre les décalages de longueur
    mapping = {}
    for i, ch in enumerate(ch_names):
        desc = descriptions[i].strip() if i < len(descriptions) else f"Canal_Inconnu_{ch}"
        mapping[ch] = desc

    # --- NOUVEAU : AUDIT DU MAPPING ---
    print(f"  [Audit Canaux ACQ] {Path(fichier_entree).name}")
    for ch, desc in mapping.items():
        print(f"    -> {ch} : {desc}")

    def _est_filtre(desc_str):
        return any(m in desc_str.lower() for m in MOTS_FILTRE)

    col_ecg = col_resp = col_event = None
    
    # 1ère passe : Validation stricte
    for ch, desc in mapping.items():
        d = desc.lower()
        if "ecg" in d and not _est_filtre(d) and col_ecg is None:
            col_ecg = ch
        if ("respiration" in d or "resp" in d) and _est_filtre(d) and col_resp is None:
            col_resp = ch
        if "webeventsnumeric" in d and col_event is None:
            col_event = ch

    # 2ème passe : Fallback indulgent
    if not col_ecg:
        col_ecg = next((ch for ch, d in mapping.items() if "ecg" in d.lower()), None)
    if not col_resp:
        col_resp = next((ch for ch, d in mapping.items() if "respiration" in d.lower() or "resp" in d.lower()), None)
    print(f'col_event = {col_event}')

    print(f"    col_ecg={col_ecg} ({mapping.get(col_ecg,'?')})")
    print(f"    col_resp={col_resp} ({mapping.get(col_resp,'?')})")

    # --- Chargement et sauvegarde ---
    lignes_a_sauter = list(range(index_entete)) + [index_entete + 1]
    df = pd.read_csv(fichier_entree, skiprows=lignes_a_sauter, sep=sep,
                     encoding="utf-8", on_bad_lines="skip")
    if df.columns[-1].startswith("Unnamed") or df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]
    df.columns = df.columns.str.strip()
    df.to_csv(fichier_sortie, index=False)
    print(f"    → {len(df):,} lignes sauvegardées : {Path(fichier_sortie).name}")

    return {"fichier_csv": fichier_sortie, "col_ecg": col_ecg,
            "col_resp": col_resp,"col_event" : col_event, "mapping": mapping}
 
def convert_to_csv_fnirs(
        fichier_entree: str = None,
        fichier_sortie: str = None,
) -> str:
    """Convertit un export OxySoft fNIRS (``.txt``) en CSV propre avec temps.

    Extrait dynamiquement la fréquence d'échantillonnage de l'en-tête, normalise
    les noms de colonnes à partir de la légende, ajoute ``t_fnirs`` (en secondes)
    et répartit les événements multiples via une file FIFO (un par ligne).

    Args:
        fichier_entree (str | None, optional): Chemin du fichier ``.txt`` OxySoft.
        fichier_sortie (str | None, optional): Chemin du CSV de sortie. Si
            ``None``, utilise ``<stem>_clean.csv`` dans le même dossier.

    Returns:
        str: Chemin du fichier CSV généré.
    """
    import csv
    import re
    from pathlib import Path

    if fichier_sortie is None:
        fichier_sortie = str(Path(fichier_entree).parent /
                             (Path(fichier_entree).stem + "_clean.csv"))

    print(f"  [fNIRS] Conversion : {Path(fichier_entree).name}")

    legend_cols = {}
    header_ecrit = False
    compteur_lignes = 0
    
    en_lecture_legend = False
    legende_lue = False
    
    sample_rate = FS_FNIRS  # Valeur par défaut de sécurité

    file_evenements = []

    # Note : encoding='latin1' est obligatoire pour OxySoft pour éviter 
    # le plantage sur le caractère 'µ' (µmol/L) présent dans le header.
    with open(fichier_entree, 'r', encoding='latin1') as f_in, \
         open(fichier_sortie, 'w', newline='', encoding='utf-8') as f_out:

        writer = csv.writer(f_out)

        for line in f_in:
            line_raw = line.strip()

            # --- NOUVEAU : Extraction dynamique de la fréquence (Hz) ---
            if "sample rate:" in line_raw.lower():
                # Cherche le premier nombre décimal après "sample rate:"
                match = re.search(r'([\d\.]+)', line_raw.lower().split("rate:")[1])
                if match:
                    sample_rate = float(match.group(1))
                    print(f"    Fréquence détectée : {sample_rate} Hz")

            # --- 1. Détection du début de la légende ---
            if "Legend:" in line:
                en_lecture_legend = True
                continue

            est_ligne_numeros = bool(line_raw) and line_raw.replace('\t', '').replace(' ', '').isdigit()

            if en_lecture_legend:
                if not line_raw or est_ligne_numeros:
                    en_lecture_legend = False
                    legende_lue = True
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 2 and parts[0].strip().isdigit():
                    num_col = int(parts[0].strip())
                    nom_col_original = parts[1].strip()
                    
                    if nom_col_original in ["(Event)", "(Event text)", "(Sample number)"]:
                        nom_col = nom_col_original.replace('(', '').replace(')', '').replace(' ', '_')
                    else:
                        nom_col = re.sub(r'\[.*?\]', '', nom_col_original)
                        nom_col = re.sub(r'\(.*?\)', '', nom_col)
                        nom_col = nom_col.replace('-', '_').replace(' ', '_')
                        nom_col = re.sub(r'_+', '_', nom_col).strip('_')
                        
                        if not nom_col:
                            nom_col = nom_col_original.replace('(', '').replace(')', '').replace(' ', '_')
                            
                    legend_cols[num_col] = nom_col
                continue

            # --- 2. Phase de transition ---
            if not legende_lue or est_ligne_numeros:
                continue

            # --- 3. Lecture des Données ---
            parts = line.split('\t')
            
            if parts and parts[0].strip().isdigit():
                
                if not header_ecrit:
                    # On fige le nombre maximal de colonnes basé sur la légende !
                    max_cols = len(legend_cols)
                    headers = [legend_cols.get(i, f"Col_{i}") for i in range(1, max_cols + 1)]
                    headers[0] = "Sample"
                    headers.insert(1, "t_fnirs") 
                    writer.writerow(headers)
                    header_ecrit = True
                
                row_clean = [p.strip() for p in parts]
                expected_len = len(headers) - 1 # Longueur attendue sans t_fnirs
                
                # =================================================================
                # GESTION INTELLIGENTE : FILE D'ATTENTE (FIFO)
                # =================================================================
                # 1. Extraction de TOUS les événements présents sur cette ligne
                idx_evt = expected_len - 2
                while idx_evt + 1 < len(row_clean):
                    code = row_clean[idx_evt]
                    texte = row_clean[idx_evt + 1]
                    
                    # Si ce n'est pas une case vide ou un zéro d'Oxysoft, on met en file d'attente
                    if code not in ["0", "0.0", ""] or texte not in ["0", "0.0", ""]:
                        file_evenements.append((code, texte))
                    idx_evt += 2
                    
                # 2. Troncature et standardisation de la ligne actuelle
                row_clean = row_clean[:expected_len]
                while len(row_clean) < expected_len:
                    row_clean.append('')
                    
                # On vide temporairement les cases événement de la ligne
                row_clean[-2] = ''
                row_clean[-1] = ''
                
                # 3. Déchargement de la file d'attente : 1 événement par ligne
                if file_evenements:
                    code_a_injecter, texte_a_injecter = file_evenements.pop(0)
                    row_clean[-2] = code_a_injecter
                    row_clean[-1] = texte_a_injecter
                
                # NOUVEAU : Calcul du temps en secondes (Sample / Fréquence)
                try:
                    temps_sec = float(row_clean[0]) / sample_rate
                except ValueError:
                    temps_sec = 0.0
                
                # Insertion de la valeur temporelle juste après le "Sample"
                row_clean.insert(1, f"{temps_sec:.4f}")
                
                writer.writerow(row_clean)
                compteur_lignes += 1

    print(f"    → {compteur_lignes:,} lignes sauvegardées : {Path(fichier_sortie).name}")
    return fichier_sortie

def charger_csv_acq(chemin: str) -> pd.DataFrame:
    """Charge un CSV AcqKnowledge nettoyé et normalise la colonne temporelle.

    Args:
        chemin (str): Chemin vers le fichier ``_clean.csv`` ACQ.

    Returns:
        pd.DataFrame: DataFrame avec colonne ``t_acq`` en ``float32`` et lignes
            invalides supprimées.
    """
    df = pd.read_csv(chemin, dtype=np.float32, on_bad_lines="skip")
    df.columns = df.columns.str.strip()

    # La colonne temps s'appelle 'sec' ou est la première colonne
    col_t = "sec" if "sec" in df.columns else df.columns[0]
    df = df.rename(columns={col_t: "t_acq"})
    df = df.dropna(subset=["t_acq"]).reset_index(drop=True)

    print(f"  [ACQ]   {len(df):>8,} lignes  |  {len(df.columns)-1} canaux  |  "
          f"durée ≈ {df['t_acq'].iloc[-1]:.1f} s  →  {Path(chemin).name}")
    return df


def charger_csv_fnirs(chemin: str) -> pd.DataFrame:
    """Charge un CSV fNIRS nettoyé en préservant les colonnes textuelles d'événements.

    Args:
        chemin (str): Chemin vers le fichier ``_clean.csv`` fNIRS.

    Returns:
        pd.DataFrame: DataFrame avec ``t_fnirs`` nettoyé et signaux numériques
            convertis.
    """
    df = pd.read_csv(chemin, dtype=object, on_bad_lines="skip")
    df.columns = df.columns.str.strip()

    # Vu qu'on a ajouté "t_fnirs" en position 1, l'index de la colonne event se décale de +1.
    # Vos événements textuels (ex: A24) sont maintenant à l'index 18 et le JSON à 19.
    for i, col in enumerate(df.columns):
        if "Event" in col or i >= 18:  # On protège le texte
            df[col] = df[col].fillna("")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["t_fnirs"]).reset_index(drop=True)

    print(f"  [fNIRS] {len(df):>8,} lignes  |  {len(df.columns)-3} canaux  |  "
          f"durée ≈ {df['t_fnirs'].iloc[-1]:.1f} s  →  {Path(chemin).name}")
    return df


# =============================================================================
# SECTION 2 — DÉTECTION DES ÉVÉNEMENTS (FRONTS MONTANTS)
# =============================================================================

def detecter_evenements_acq(df: pd.DataFrame,
                              col_evt: str = COL_EVT_ACQ,
                              seuil: float = SEUIL_EVT_ACQ) -> np.ndarray:
    """Détecte les fronts montants d'événements dans un DataFrame ACQ.

    Args:
        df (pd.DataFrame): Données ACQ contenant ``t_acq`` et ``col_evt``.
        col_evt (str, optional): Nom de la colonne événement. Par défaut
            ``COL_EVT_ACQ``.
        seuil (float, optional): Seuil de détection du front montant. Par défaut
            ``SEUIL_EVT_ACQ``.

    Returns:
        np.ndarray: Instants (en secondes) des fronts montants détectés.

    Raises:
        KeyError: Si ``col_evt`` est absente de ``df``.
    """
    if col_evt not in df.columns:
        raise KeyError(f"Colonne événement '{col_evt}' absente du CSV ACQ.\n"
                       f"Colonnes disponibles : {list(df.columns)}")

    sig  = df[col_evt].fillna(0).values
    t    = df["t_acq"].values

    # Front montant : échantillon i passe le seuil, échantillon i-1 en dessous
    front = (sig[1:] >= seuil) & (sig[:-1] < seuil)
    idx_fronts = np.where(front)[0] + 1   # +1 car on compare i vs i-1

    temps_evt = t[idx_fronts]
    print(f"  [ACQ]   {len(temps_evt)} événement(s) détecté(s) dans {col_evt}  "
          f"(seuil={seuil})")
    if len(temps_evt):
        print(f"          Premier : t={temps_evt[0]:.3f} s  |  "
              f"Dernier : t={temps_evt[-1]:.3f} s")
    return temps_evt


def detecter_evenements_fnirs(df: pd.DataFrame,
                               idx_col: int = IDX_EVT_FNIRS,
                               seuil: float = SEUIL_EVT_FNIRS) -> np.ndarray:
    """Détecte les transitions vers un marqueur d'événement non vide dans fNIRS.

    Args:
        df (pd.DataFrame): Données fNIRS contenant ``t_fnirs``.
        idx_col (int, optional): Index de la colonne événement. Par défaut
            ``IDX_EVT_FNIRS``.
        seuil (float, optional): Conservé pour compatibilité d'API (non utilisé
            sur les marqueurs textuels). Par défaut ``SEUIL_EVT_FNIRS``.

    Returns:
        tuple[np.ndarray, str]: Instants des événements (en secondes) et nom de
            la colonne utilisée.

    Raises:
        IndexError: Si ``idx_col`` dépasse le nombre de colonnes de ``df``.
    """
    if idx_col >= len(df.columns):
        raise IndexError(
            f"Index colonne fNIRS {idx_col} hors limites "
            f"(le CSV a {len(df.columns)} colonnes).\n"
            f"Colonnes disponibles : {list(df.columns)}"
        )

    col_evt = df.columns[idx_col]
    
    # On convertit tout en texte et on nettoie les espaces
    valeurs = df[col_evt].astype(str).str.strip()
    
    # Création d'un signal binaire : 1 si la case contient un marqueur valide, 0 sinon.
    # On ignore les cases vides, les "nan", ou les "0"
    est_evt = (valeurs != "") & (valeurs != "nan") & (valeurs != "0") & (valeurs != "0.0")
    
    sig = est_evt.astype(int).values
    t   = df["t_fnirs"].values

    # Front montant : passe de 0 (pas d'événement) à 1 (événement "A24" détecté)
    front = (sig[1:] == 1) & (sig[:-1] == 0)
    idx_fronts = np.where(front)[0] + 1

    temps_evt = t[idx_fronts]
    
    print(f"  [fNIRS] {len(temps_evt)} événement(s) détecté(s) dans '{col_evt}' "
          f"(index={idx_col})")
    if len(temps_evt):
        print(f"          Premier : t={temps_evt[0]:.3f} s  (Marqueur : {valeurs.iloc[idx_fronts[0]]}) |  "
              f"Dernier : t={temps_evt[-1]:.3f} s")
              
    return temps_evt, col_evt


def calculer_offset(temps_evt_acq: np.ndarray,
                    temps_evt_fnirs: np.ndarray,
                    strategie: str = "premier") -> float:
    """
    Calcule le décalage temporel entre les deux acquisitions.

    L'offset est défini tel que :
        t_reel = t_fnirs + offset   (pour convertir le temps fNIRS en temps ACQ)

    Stratégies disponibles :
        'premier' / 'robuste' → Identifie l'offset modal (le plus fréquent) entre toutes 
                                les paires d'événements. C'est la méthode recommandée 
                                par défaut pour ignorer les faux positifs.
        'median'              → Médiane de tous les offsets inter-événements.
        'moindres_carres'     → Régression linéaire sur toutes les paires d'événements
                                (utile si les horloges des deux systèmes dérivent légèrement).

    Returns:
        float — offset en secondes (positif si fNIRS commence avant ACQ)
    """
    if len(temps_evt_acq) == 0 or len(temps_evt_fnirs) == 0:
        raise ValueError(
            "Impossible de calculer l'offset : aucun événement détecté dans "
            f"{'ACQ' if len(temps_evt_acq)==0 else 'fNIRS'}.\n"
            "Vérifiez COL_EVT_ACQ, IDX_EVT_FNIRS, et les seuils de détection."
        )

    if strategie in ["robuste", "premier"]: 
        # 1. On calcule TOUTES les différences de temps possibles (Matrice 2D)
        # Chaque événement ACQ est soustrait à chaque événement fNIRS
        diffs = temps_evt_acq[:, None] - temps_evt_fnirs[None, :]
        diffs_flat = diffs.flatten()
        
        # 2. On arrondit à 100 ms près pour créer des "boîtes" (bins)
        # Les vraies paires d'événements auront toutes exactement le même décalage !
        diffs_arrondies = np.round(diffs_flat, 1)
        
        # 3. On compte quelle boîte contient le plus de différences identiques
        valeurs_uniques, comptages = np.unique(diffs_arrondies, return_counts=True)
        offset_approx = valeurs_uniques[np.argmax(comptages)]
        
        # 4. On affine en faisant la médiane exacte des valeurs tombées dans cette boîte
        # (On prend une tolérance de +/- 200 ms autour de la boîte gagnante)
        masque_proches = np.abs(diffs_flat - offset_approx) < 0.2
        offset_final = float(np.median(diffs_flat[masque_proches]))
        
        nb_matchs = np.max(comptages)
        print(f"  [Offset] Stratégie ROBUSTE → offset = {offset_final:+.4f} s")
        print(f"           (Alignement parfait trouvé sur {nb_matchs} événements !)")
        
        # --- NOUVEAU : ALERTE DE FIABILITÉ ---
        if nb_matchs < 3:
            print(f"  [⚠️ ALERTE CRITIQUE] Qualité de l'alignement très faible ({nb_matchs} événements concordants).")
            print(f"  Vérifiez les données du participant manuellement (offset calculé = {offset_final:+.2f}s).")
        # -------------------------------------
        
        return offset_final

    elif strategie == "median":
        n = min(len(temps_evt_acq), len(temps_evt_fnirs))
        offsets = temps_evt_acq[:n] - temps_evt_fnirs[:n]
        offset  = float(np.median(offsets))
        return offset

    elif strategie == "moindres_carres":
        n = min(len(temps_evt_acq), len(temps_evt_fnirs))
        if n < 2:
            return calculer_offset(temps_evt_acq, temps_evt_fnirs, "robuste")
        a, b = np.polyfit(temps_evt_fnirs[:n], temps_evt_acq[:n], 1)
        return float(b)


# =============================================================================
# SECTION 3 — RÉÉCHANTILLONNAGE ET FUSION
# =============================================================================

def reechantillonner_fnirs(df_fnirs: pd.DataFrame,
                            t_cible: np.ndarray,
                            offset: float,
                            cols_signal: list = None) -> pd.DataFrame:
    """Recale et interpole linéairement les signaux fNIRS numériques sur l'axe ACQ.

    Args:
        df_fnirs (pd.DataFrame): Données fNIRS sources avec ``t_fnirs``.
        t_cible (np.ndarray): Axe temporel cible (en secondes, ex. ``t_acq``).
        offset (float): Décalage temporel ajouté à ``t_fnirs`` (``t_acq - t_fnirs``).
        cols_signal (list[str] | None, optional): Colonnes à rééchantillonner.
            Si ``None``, sélectionne automatiquement les colonnes hors événements.

    Returns:
        pd.DataFrame: DataFrame contenant ``t_acq`` et les colonnes ``fnirs_*``.
    """
    import pandas as pd
    import numpy as np
    
    t_fnirs_recale = df_fnirs["t_fnirs"].values + offset
    
    # On exclut volontairement les colonnes d'événements du redimensionnement mathématique
    if cols_signal is None:
        cols_signal = [c for c in df_fnirs.columns if c not in ["t_fnirs", df_fnirs.columns[0]] and "Event" not in str(c)]

    df_reech = pd.DataFrame(index=range(len(t_cible)))
    df_reech["t_acq"] = t_cible

    for col in cols_signal:
        est_numerique = pd.api.types.is_numeric_dtype(df_fnirs[col])
        if not est_numerique:
            continue
            
        valeurs = df_fnirs[col].fillna(0).values
        df_reech[f"fnirs_{col}"] = np.interp(
            t_cible, t_fnirs_recale, valeurs.astype(float),
            left=np.nan, right=np.nan
        )

    print(f"  [Rééch.] Les signaux continus fNIRS ont été recalés à {FS_ACQ} Hz")
    return df_reech


def fusionner(df_acq: pd.DataFrame,
              df_fnirs_reech: pd.DataFrame) -> pd.DataFrame:
    """Concatène horizontalement les signaux ACQ et fNIRS rééchantillonnés.

    Supprime les lignes où des colonnes ``fnirs_*`` sont manquantes afin de ne
    conserver que la zone de recouvrement valide.

    Args:
        df_acq (pd.DataFrame): DataFrame des signaux ACQ.
        df_fnirs_reech (pd.DataFrame): DataFrame fNIRS aligné sur ``t_acq``.

    Returns:
        pd.DataFrame: DataFrame fusionné et réindexé.
    """
    # CORRECTION : On a supprimé les .copy() qui engorgeaient la RAM
    df_acq_clean = df_acq.reset_index(drop=True)
    df_fnirs_clean = df_fnirs_reech.drop(columns=["t_acq"]).reset_index(drop=True)
    
    df_merge = pd.concat([df_acq_clean, df_fnirs_clean], axis=1)

    # Nettoyage des bords où le fNIRS n'a pas de données (les NaN)
    cols_fnirs = [c for c in df_merge.columns if c.startswith("fnirs_")]
    if cols_fnirs:
        # 🟢 CORRECTION : On vérifie TOUTES les colonnes fNIRS (retrait du [:1] fragile)
        df_merge = df_merge.dropna(subset=cols_fnirs).reset_index(drop=True)

    return df_merge

# =============================================================================
# SECTION 4 — VISUALISATION DE LA SYNCHRONISATION
# =============================================================================

def visualiser_synchronisation(df_acq: pd.DataFrame,
                                df_fnirs: pd.DataFrame,
                                df_fusionne: pd.DataFrame,
                                temps_evt_acq: np.ndarray,
                                temps_evt_fnirs: np.ndarray,
                                offset: float,
                                titre: str = "Synchronisation",
                                sauvegarder: str = None) -> None:
    """Produit une figure de diagnostic en 3 panneaux sur l'alignement ACQ/fNIRS.

    Args:
        df_acq (pd.DataFrame): Données ACQ brutes/nettoyées.
        df_fnirs (pd.DataFrame): Données fNIRS nettoyées.
        df_fusionne (pd.DataFrame): Données synchronisées.
        temps_evt_acq (np.ndarray): Instants d'événements ACQ (secondes).
        temps_evt_fnirs (np.ndarray): Instants d'événements fNIRS (secondes).
        offset (float): Décalage temporel appliqué à fNIRS (secondes).
        titre (str, optional): Identifiant affiché dans le titre. Par défaut
            ``"Synchronisation"``.
        sauvegarder (str | None, optional): Chemin d'enregistrement PNG. Si
            ``None``, la figure est fermée sans écriture disque.
    """
    COULEUR_ACQ   = "#2980b9"   # bleu
    COULEUR_FNIRS = "#e74c3c"   # rouge
    COULEUR_FUSE  = "#27ae60"   # vert

    fig = plt.figure(figsize=(15, 10), facecolor="white")
    fig.suptitle(f"Diagnostic de synchronisation — {titre}\n"
                 f"Offset appliqué : {offset:+.4f} s  "
                 f"({'fNIRS démarre avant ACQ' if offset > 0 else 'ACQ démarre avant fNIRS'})",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    col_evt_acq_vals   = df_acq[COL_EVT_ACQ].fillna(0).values
    t_acq              = df_acq["t_acq"].values
    t_fnirs_recale     = df_fnirs["t_fnirs"].values + offset
    col_evt_fnirs      = df_fnirs.columns[IDX_EVT_FNIRS]
    
    # --- MODIFICATION : Transformation du texte en signal binaire (0 ou 1) pour le graphique ---
    valeurs_txt = df_fnirs[col_evt_fnirs].astype(str).str.strip()
    est_evt = (valeurs_txt != "") & (valeurs_txt != "nan") & (valeurs_txt != "0") & (valeurs_txt != "0.0")
    col_evt_fnirs_vals = est_evt.astype(float).values
    # ---------------------------------------------------------------------------------------

    # --- Panneau ① gauche : signal événement ACQ brut ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t_acq, col_evt_acq_vals, color=COULEUR_ACQ, lw=0.8, label=f"ACQ {COL_EVT_ACQ}")
    ax1.scatter(temps_evt_acq, [SEUIL_EVT_ACQ * 1.2] * len(temps_evt_acq),
                color=COULEUR_ACQ, s=40, zorder=5, marker="v")
    ax1.set_title(f"① Événements ACQ ({COL_EVT_ACQ}) — bruts", fontsize=9, fontweight="bold")
    ax1.set_xlabel("Temps ACQ (s)", fontsize=8)
    ax1.axhline(SEUIL_EVT_ACQ, color="gray", lw=0.7, linestyle="--", label=f"Seuil={SEUIL_EVT_ACQ}")
    ax1.legend(fontsize=7)
    ax1.grid(True, color="#dfe6e9", lw=0.6)
    ax1.spines[["top", "right"]].set_visible(False)

    # --- Panneau ① droite : signal événement fNIRS brut (désormais 0 ou 1) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_fnirs["t_fnirs"].values, col_evt_fnirs_vals,
             color=COULEUR_FNIRS, lw=1.0, label=f"fNIRS (Présence de texte)")
    ax2.scatter(temps_evt_fnirs, [1.1] * len(temps_evt_fnirs),
                color=COULEUR_FNIRS, s=40, zorder=5, marker="v")
    ax2.set_title(f"① Événements fNIRS (col.{IDX_EVT_FNIRS}) — présence de marqueur", fontsize=9, fontweight="bold")
    ax2.set_xlabel("Temps fNIRS (s)", fontsize=8)
    ax2.axhline(0.5, color="gray", lw=0.7, linestyle="--", label="Seuil de détection")
    ax2.legend(fontsize=7)
    ax2.grid(True, color="#dfe6e9", lw=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    # --- Panneau ② : signaux superposés après recalage (axe commun ACQ) ---
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(t_acq, col_evt_acq_vals / (col_evt_acq_vals.max() + 1e-8),
             color=COULEUR_ACQ, lw=0.9, alpha=0.8, label="ACQ CH4 (normalisé)")
    # ax3.plot(t_fnirs_recale*6182.3/94515.3 + (166.288-10.81), col_evt_fnirs_vals,  # Plus besoin de diviser, c'est déjà entre 0 et 1
    #          color=COULEUR_FNIRS, lw=1.2, alpha=0.7, label="fNIRS (présence de texte)")
    ax3.plot(t_fnirs_recale, col_evt_fnirs_vals,  # Plus besoin de diviser, c'est déjà entre 0 et 1
             color=COULEUR_FNIRS, lw=1.2, alpha=0.7, label="fNIRS (présence de texte)")
    
    ax3.scatter(temps_evt_acq,
                np.ones(len(temps_evt_acq)) * 1.05,
                color=COULEUR_ACQ, s=50, zorder=5, marker="v", label="Évts ACQ")
    ax3.scatter(temps_evt_fnirs + offset,
                np.ones(len(temps_evt_fnirs)) * 0.95,
                color=COULEUR_FNIRS, s=50, zorder=5, marker="^", label="Évts fNIRS recalés")
    ax3.set_title(f"② Superposition après synchronisation (offset = {offset:+.4f} s)",
                  fontsize=9, fontweight="bold")
    ax3.set_xlabel("Temps ACQ (s)", fontsize=8)
    ax3.set_ylabel("Amplitude normalisée", fontsize=8)
    ax3.legend(fontsize=7, loc="upper right")
    ax3.grid(True, color="#dfe6e9", lw=0.6)
    ax3.spines[["top", "right"]].set_visible(False)

    # --- Panneau ③ : Zoom sur les 3 premiers événements ---
    ax4 = fig.add_subplot(gs[2, :])
    n_zoom = min(3, len(temps_evt_acq), len(temps_evt_fnirs))
    if n_zoom > 0:
        t_debut = min(temps_evt_acq[0], temps_evt_fnirs[0] + offset) - 2.0
        t_fin   = max(temps_evt_acq[n_zoom - 1],
                      temps_evt_fnirs[n_zoom - 1] + offset) + 2.0
        masque_acq   = (t_acq >= t_debut) & (t_acq <= t_fin)
        masque_fnirs = (t_fnirs_recale >= t_debut) & (t_fnirs_recale <= t_fin)

        sig_acq_z   = col_evt_acq_vals[masque_acq]
        sig_fnirs_z = col_evt_fnirs_vals[masque_fnirs]
        max_acq   = sig_acq_z.max() + 1e-8
        
        ax4.plot(t_acq[masque_acq],   sig_acq_z / max_acq,
                 color=COULEUR_ACQ,   lw=1.2, label="ACQ CH4")
        # ax4.plot(t_fnirs_recale[masque_fnirs]*6182.3/94515.3 + (166.288-10.81), sig_fnirs_z,
        #          color=COULEUR_FNIRS, lw=1.4, alpha=0.8, label="fNIRS (présence de texte)")
        ax4.plot(t_fnirs_recale[masque_fnirs], sig_fnirs_z,
                 color=COULEUR_FNIRS, lw=1.4, alpha=0.8, label="fNIRS (présence de texte)")

        for te in temps_evt_acq[:n_zoom]:
            ax4.axvline(te, color=COULEUR_ACQ, lw=1.0, linestyle="--", alpha=0.6)
        for te in (temps_evt_fnirs[:n_zoom] + offset):
            ax4.axvline(te, color=COULEUR_FNIRS, lw=1.0, linestyle=":", alpha=0.6)

        for k in range(n_zoom):
            ecart = temps_evt_acq[k] - (temps_evt_fnirs[k] + offset)
            x_mid = (temps_evt_acq[k] + temps_evt_fnirs[k] + offset) / 2
            ax4.annotate(f"Δ={ecart*1000:.1f} ms", xy=(x_mid, 0.5),
                         fontsize=7.5, color="#555", ha="center",
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    ax4.set_title(f"③ Zoom — {n_zoom} premier(s) événement(s) (vérification alignement)",
                  fontsize=9, fontweight="bold")
    ax4.set_xlabel("Temps ACQ (s)", fontsize=8)
    ax4.set_ylabel("Amplitude normalisée", fontsize=8)
    ax4.legend(fontsize=7, loc="upper right")
    ax4.grid(True, color="#dfe6e9", lw=0.6)
    ax4.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if sauvegarder:
        fig.savefig(sauvegarder, dpi=150, bbox_inches="tight")
        print(f"  [Fig] Figure sauvegardée → {sauvegarder}")
    plt.close()


# =============================================================================
# SECTION 5 — PIPELINE COMPLET POUR UN PARTICIPANT
# =============================================================================

def synchroniser_participant(
        fichier_acq: str,
        fichier_fnirs: str,
        csv_sortie: str = None,
        strategie_offset: str = "moindres_carres",
        col_evt_acq: str = COL_EVT_ACQ,
        idx_evt_fnirs: int = IDX_EVT_FNIRS,
        visualiser: bool = True,
        sauvegarder_figure: str = None,
) -> pd.DataFrame:
    """Exécute le pipeline complet de synchronisation ACQ/fNIRS pour un participant.

    Convertit les fichiers bruts si nécessaire, détecte les événements, estime
    l'offset, rééchantillonne le fNIRS, fusionne les signaux, réinjecte les
    événements fNIRS (avec gestion anti-collision et récupération hors bornes),
    génère optionnellement un diagnostic visuel, sauvegarde le CSV et nettoie
    les fichiers ``_clean.csv`` temporaires.

    Args:
        fichier_acq (str): Chemin du fichier ACQ (``.txt``, ``.acq`` ou ``.csv``).
        fichier_fnirs (str): Chemin du fichier fNIRS (``.txt`` ou ``.csv``).
        csv_sortie (str | None, optional): Chemin du CSV synchronisé final.
        strategie_offset (str, optional): Stratégie passée à ``calculer_offset``.
            Par défaut ``"moindres_carres"``.
        col_evt_acq (str, optional): Colonne événement ACQ. Par défaut
            ``COL_EVT_ACQ``.
        idx_evt_fnirs (int, optional): Index colonne événement fNIRS. Par défaut
            ``IDX_EVT_FNIRS``.
        visualiser (bool, optional): Génère la figure de contrôle. Par défaut
            ``True``.
        sauvegarder_figure (str | None, optional): Chemin PNG de la figure.

    Returns:
        pd.DataFrame: DataFrame synchronisé et sauvegardé.
    """
    import os
    import numpy as np
    import pandas as pd
    from pathlib import Path
    
    pid = Path(fichier_acq).stem.replace("_clean", "")
    print(f"\n{'='*65}")
    print(f"SYNCHRONISATION — {pid.upper()}")
    print(f"{'='*65}")

    print("\n[0/5] Vérification et conversion des fichiers...")
    if str(fichier_acq).lower().endswith(('.txt', '.acq')):
        dict_acq = convert_to_csv_ecg_resp(fichier_entree=fichier_acq)
        csv_acq_chemin = dict_acq["fichier_csv"]
        if dict_acq.get("col_event"):
            col_evt_acq = dict_acq["col_event"]
    else:
        csv_acq_chemin = fichier_acq

    if str(fichier_fnirs).lower().endswith('.txt'):
        csv_fnirs_chemin = convert_to_csv_fnirs(fichier_entree=fichier_fnirs)
    else:
        csv_fnirs_chemin = fichier_fnirs

    print("\n[1/5] Chargement des CSV...")
    df_acq   = charger_csv_acq(csv_acq_chemin)
    df_fnirs = charger_csv_fnirs(csv_fnirs_chemin)

    print("\n[2/5] Détection des événements...")
    # RECHERCHE DYNAMIQUE (sécurité anti-décalage de colonnes)
    col_text_name = next((c for c in df_fnirs.columns if "Event_text" in c), None)
    
    # 🟢 CORRECTION : Fallback sur le paramètre idx_evt_fnirs si la colonne n'est pas trouvée
    if col_text_name:
        idx_evt_fnirs_reel = df_fnirs.columns.get_loc(col_text_name)
    else:
        print(f"  [Info] Colonne 'Event_text' non trouvée, utilisation de l'index manuel ({idx_evt_fnirs}).")
        idx_evt_fnirs_reel = idx_evt_fnirs
        col_text_name = df_fnirs.columns[idx_evt_fnirs_reel]

    temps_evt_acq = detecter_evenements_acq(df_acq, col_evt_acq)
    temps_evt_fnirs, col_evt_text_origine = detecter_evenements_fnirs(df_fnirs, idx_evt_fnirs_reel)

    print("\n[3/5] Calcul de l'offset temporel...")
    offset = calculer_offset(temps_evt_acq, temps_evt_fnirs, strategie_offset)

    print("\n[4/5] Rééchantillonnage fNIRS → 250 Hz...")
    t_cible = df_acq["t_acq"].values
    df_fnirs_reech = reechantillonner_fnirs(df_fnirs, t_cible, offset)

    print("\n[5/5] Fusion des signaux et Injection des événements...")
    df_fusionne = fusionner(df_acq, df_fnirs_reech)

    # =====================================================================
    # INJECTION DANS LES COLONNES fnirs_Event_text ET fnirs_Event
    # =====================================================================
    # Détection de la vraie colonne numérique
    col_evt_num_name = next((c for c in df_fnirs.columns if c == "Event"), df_fnirs.columns[-2])
    
    # Noms finaux pour le fichier synchronisé
    nom_col_text_sync = f"fnirs_{col_text_name}"
    nom_col_num_sync  = f"fnirs_{col_evt_num_name}"
    
    # Initialisation des colonnes vides
    df_fusionne[nom_col_text_sync] = ""
    df_fusionne[nom_col_num_sync] = None
    df_fusionne[nom_col_num_sync] = df_fusionne[nom_col_num_sync].astype(object)

    # Extraction des vrais événements fNIRS avec leurs données JSON
    valeurs_txt = df_fnirs[col_text_name].astype(str).str.strip()
    est_evt = (valeurs_txt != "") & (valeurs_txt != "nan") & (valeurs_txt != "0") & (valeurs_txt != "0.0")
    df_evt_fnirs = df_fnirs[est_evt].copy()
    
    t_min = df_fusionne["t_acq"].min()
    t_max = df_fusionne["t_acq"].max()
    t_merge_array = df_fusionne["t_acq"].values
    lignes_a_ajouter = []
    
    # Placement chirurgical des événements
    for _, row in df_evt_fnirs.iterrows():
        texte_evt = str(row[col_text_name]).strip()
        num_evt = row[col_evt_num_name]
        t_evt_recale = row["t_fnirs"] + offset
        
        if t_min <= t_evt_recale <= t_max:
            # On cherche l'échantillon le plus proche à 250 Hz
            idx_proche = np.abs(t_merge_array - t_evt_recale).argmin()
            
            # --- MÉCANIQUE ANTI-FUSION (" | ") ---
            # Si la case est déjà prise, on descend d'une ligne (décalage de 4 ms)
            # jusqu'à trouver une case totalement vide.
            while idx_proche < len(df_fusionne):
                actuel_txt = str(df_fusionne.at[idx_proche, nom_col_text_sync]).strip()
                if actuel_txt in ["", "nan", "0", "0.0", "None"]:
                    break
                idx_proche += 1
                
            if idx_proche < len(df_fusionne):
                # Injection propre du texte JSON et du code numérique (1 par ligne)
                df_fusionne.at[idx_proche, nom_col_text_sync] = texte_evt
                df_fusionne.at[idx_proche, nom_col_num_sync] = num_evt
            else:
                # Si le décalage nous pousse en dehors du tableau, on met en attente
                nouvelle_ligne = {c: np.nan for c in df_fusionne.columns}
                nouvelle_ligne["t_acq"] = t_evt_recale
                nouvelle_ligne[nom_col_text_sync] = texte_evt
                nouvelle_ligne[nom_col_num_sync] = num_evt
                lignes_a_ajouter.append(nouvelle_ligne)
        else:
            # Si l'événement est coupé aux bords, on le sauvegarde pour la ré-injection
            nouvelle_ligne = {c: np.nan for c in df_fusionne.columns}
            nouvelle_ligne["t_acq"] = t_evt_recale
            nouvelle_ligne[nom_col_text_sync] = texte_evt
            nouvelle_ligne[nom_col_num_sync] = num_evt
            lignes_a_ajouter.append(nouvelle_ligne)
            
    # Ajout des événements hors-limites et tri chronologique STRICT (mergesort)
    if lignes_a_ajouter:
        df_ajouts = pd.DataFrame(lignes_a_ajouter)
        df_fusionne = pd.concat([df_fusionne, df_ajouts], ignore_index=True)
        df_fusionne = df_fusionne.sort_values(by="t_acq", kind="mergesort").reset_index(drop=True)
        
        # Sécurité pour ne pas abîmer le filtrage :
        cols_signaux = [c for c in df_fusionne.columns if c not in ["t_acq", nom_col_text_sync, nom_col_num_sync, col_evt_acq]]
        df_fusionne[cols_signaux] = df_fusionne[cols_signaux].ffill().bfill()
        
        # Les colonnes de texte ne doivent pas avoir de NaN
        df_fusionne[nom_col_text_sync] = df_fusionne[nom_col_text_sync].fillna("")
        df_fusionne[nom_col_num_sync] = df_fusionne[nom_col_num_sync].fillna(0.0)
        
        print(f"  [Info] {len(lignes_a_ajouter)} événement(s) fNIRS récupéré(s) (hors zone commune).")
    # =====================================================================

    if visualiser:
        print("\n[Viz] Génération de la figure de diagnostic...")
        visualiser_synchronisation(
            df_acq, df_fnirs, df_fusionne,
            temps_evt_acq, temps_evt_fnirs, offset,
            titre=pid, sauvegarder=sauvegarder_figure,
        )

    if csv_sortie is None:
        csv_sortie = str(Path(csv_acq_chemin).parent / f"{pid.split('_')[0]}_{pid.split('_')[1]}_synchro.csv")
    
    df_fusionne.to_csv(csv_sortie, index=False)
    print(f"\n  ✓ CSV synchronisé sauvegardé : {Path(csv_sortie).name}")

    print("\n[Nettoyage] Suppression des fichiers intermédiaires...")
    for fichier_temp in [csv_acq_chemin, csv_fnirs_chemin]:
        chemin_temp = Path(fichier_temp)
        if chemin_temp.name.endswith("_clean.csv") and chemin_temp.exists():
            try: chemin_temp.unlink()
            except Exception: pass

    return df_fusionne




# =============================================================================
# SECTION 6 — PIPELINE COHORTE COMPLÈTE
# =============================================================================

from joblib import Parallel, delayed

def _sync_un_participant(pid, acq_fichiers, fnirs_fichiers, dossier_sortie, strategie_offset, visualiser, dossier_figures, ecraser_existant):
    """Worker parallèle pour synchroniser un participant et résumer son statut.

    Args:
        pid (str): Identifiant normalisé du participant (ex. ``"participant_1"``).
        acq_fichiers (dict[str, Path]): Mapping ``pid -> fichier ACQ``.
        fnirs_fichiers (dict[str, Path]): Mapping ``pid -> fichier fNIRS``.
        dossier_sortie (str): Dossier de destination des CSV synchronisés.
        strategie_offset (str): Stratégie d'estimation de l'offset.
        visualiser (bool): Active la génération de figure.
        dossier_figures (str | None): Dossier de sortie des figures.
        ecraser_existant (bool): Si ``False``, ignore les fichiers déjà présents.

    Returns:
        tuple[str, str | dict]: Identifiant participant et statut/diagnostic.
    """
    from pathlib import Path
    
    csv_sortie = str(Path(dossier_sortie) / f"{pid}_synchro.csv")
    fig_chemin = (str(Path(dossier_figures) / f"{pid}_synchro_diag.png") if dossier_figures else None)

    # NOUVELLE VÉRIFICATION : Le fichier existe-t-il déjà ?
    if not ecraser_existant and Path(csv_sortie).exists():
        return pid, "Ignoré (Déjà existant)"
        
    try:
        df = synchroniser_participant(
            fichier_acq=str(acq_fichiers[pid]),
            fichier_fnirs=str(fnirs_fichiers[pid]),
            csv_sortie=csv_sortie,
            strategie_offset=strategie_offset,
            col_evt_acq=COL_EVT_ACQ,
            idx_evt_fnirs=IDX_EVT_FNIRS,
            visualiser=visualiser,
            sauvegarder_figure=fig_chemin,
        )
        # Note : Joblib libère automatiquement la RAM à la fin du processus,
        # plus besoin de faire gc.collect() manuellement ici !
        nb_evt_acq = len(df[COL_EVT_ACQ].dropna()) if COL_EVT_ACQ in df.columns else 0
        duree_finale = df["t_acq"].max() - df["t_acq"].min() if not df.empty else 0
        
        stats_diag = {
            "Participant": pid,
            "Statut": "Succès",
            "Duree_Synchronisee_sec": round(duree_finale, 1),
        }
        return pid, stats_diag
        
    except Exception as e:
        return pid, {"Participant": pid, "Statut": f"Erreur: {e}", "Duree_Synchronisee_sec": 0}

def synchroniser_cohorte(
        dossier_acq:   str = DOSSIER_ACQ,
        dossier_fnirs: str = DOSSIER_FNIRS,
        dossier_sortie: str = DOSSIER_SYNCHRO,
        strategie_offset: str = "premier",
        visualiser: bool = False,
        dossier_figures: str = None,
        ecraser_existant: bool = False,
) -> dict:
    """Synchronise en parallèle l'ensemble des participants communs ACQ/fNIRS.

    Apparie les fichiers par identifiant ``participant_<n>``, exécute
    ``_sync_un_participant`` avec ``joblib.Parallel`` et exporte un rapport
    CSV récapitulatif (``00_Rapport_Synchronisation_Cohorte.csv``).

    Args:
        dossier_acq (str, optional): Dossier des fichiers ACQ.
        dossier_fnirs (str, optional): Dossier des fichiers fNIRS.
        dossier_sortie (str, optional): Dossier de sortie des CSV synchronisés.
        strategie_offset (str, optional): Stratégie d'offset. Par défaut
            ``"premier"``.
        visualiser (bool, optional): Active les figures de diagnostic. Par défaut
            ``False``.
        dossier_figures (str | None, optional): Dossier de sortie des figures.
        ecraser_existant (bool, optional): Recalcule les CSV existants si
            ``True``. Par défaut ``False``.

    Returns:
        dict: Non renseigné explicitement dans l'implémentation actuelle
            (retourne ``None``).
    """
    import re
    from pathlib import Path

    Path(dossier_sortie).mkdir(parents=True, exist_ok=True)

    def _extraire_id(nom):
        m = re.search(r'(participant_\d+)', nom, re.IGNORECASE)
        return m.group(1).lower() if m else None

    def _lister_fichiers(dossier):
        fichiers = {}
        for f in Path(dossier).iterdir():
            if not f.is_file(): continue
            pid = _extraire_id(f.name)
            if not pid: continue
            ext = f.suffix.lower()
            is_clean = "_clean" in f.name.lower()
            if ext not in [".txt", ".acq", ".csv"]: continue

            if pid not in fichiers:
                fichiers[pid] = f
            else:
                if not is_clean and "_clean" in fichiers[pid].name:
                    fichiers[pid] = f
        return fichiers

    acq_fichiers   = _lister_fichiers(dossier_acq)
    fnirs_fichiers = _lister_fichiers(dossier_fnirs)

    ids_communs = sorted(set(acq_fichiers) & set(fnirs_fichiers))
    
    print(f"\n{'='*65}")
    print(f"SYNCHRONISATION COHORTE EN PARALLÈLE — {len(ids_communs)} participant(s)")
    print(f"{'='*65}")

    # =========================================================================
    # L'ACCÉLÉRATION EST ICI : n_jobs=-1 utilise 100% du processeur
    # =========================================================================
    print(f"  -> Lancement de la synchronisation simultanée (cela peut faire souffler les ventilateurs !)")
    
    resultats_bruts = Parallel(n_jobs=-2)(
        delayed(_sync_un_participant)(
            pid, acq_fichiers, fnirs_fichiers, dossier_sortie, 
            strategie_offset, visualiser, dossier_figures, ecraser_existant
        )
        for pid in ids_communs
    )

    # Tri des résultats après l'exécution parallèle
    erreurs   = []
    ignores   = 0
    diagnostics = [] # <-- NOUVEAU
    
    for pid, diag in resultats_bruts:
        if isinstance(diag, dict):
            diagnostics.append(diag)
            if "Erreur" in diag["Statut"]: erreurs.append(pid)
        elif "Ignoré" in diag:
            ignores += 1

    # --- NOUVEAU : EXPORT DU RAPPORT DE DIAGNOSTIC ---
    if diagnostics:
        df_diag = pd.DataFrame(diagnostics)
        chemin_rapport = Path(dossier_sortie) / "00_Rapport_Synchronisation_Cohorte.csv"
        df_diag.to_csv(chemin_rapport, index=False)
        print(f"\n  📊 Rapport de diagnostic exporté dans : {chemin_rapport}")
    # -------------------------------------------------

    print(f"\n{'='*65}")
    print(f"RÉSUMÉ : {len(diagnostics)-len(erreurs)} synchronisés | {ignores} ignorés (déjà faits) | {len(erreurs)} erreurs")


# =============================================================================
# SECTION 6bis — CORRECTION DE FICHIERS SYNCHRO DÉJÀ EXISTANTS
# =============================================================================

def completer_fichier_synchro(
        chemin_csv: str,
        col_evt_fnirs_reech: str = None,
        col_evenement: str = "evenement",
        sauvegarder: bool = True,
        suffixe_sortie: str = None,
) -> pd.DataFrame:
    """
    Recharge un CSV synchro déjà généré et rajoute directement sur les lignes
    correspondantes les événements fNIRS manquants dans la colonne fusionnée.

    Pratique pour corriger des participants déjà synchronisés SANS relancer
    toute la conversion/synchronisation (rapide, car ne relit que le CSV final).

    Args:
        chemin_csv          : chemin du fichier *_synchro.csv à corriger.
        col_evt_fnirs_reech : nom de la colonne fNIRS événement (auto-détectée
                               si None, ex. 'fnirs_WebEventsNumeric').
        col_evenement        : nom de la colonne d'événements à compléter.
        sauvegarder          : si True, écrit le résultat sur disque.
        suffixe_sortie       : si fourni (ex. "_complet"), sauvegarde dans un
                               nouveau fichier au lieu d'écraser l'original.

    Returns:
        DataFrame corrigé.
    """
    print(f"\n[Correction] Lecture : {Path(chemin_csv).name}")
    df = pd.read_csv(chemin_csv)

    # 1. Détection automatique de la colonne fNIRS si non spécifiée
    if col_evt_fnirs_reech is None:
        col_evt_fnirs_reech = next((c for c in df.columns if "fnirs_Event_text" in c or "fnirs_Markers" in c), None)

    if col_evenement not in df.columns:
        # Création de la colonne si elle n'existe pas du tout
        df[col_evenement] = ""

    n_avant = (~df.get(col_evenement, pd.Series(dtype=object))
               .astype(str).str.strip().isin(["", "nan", "0", "0.0", "None"])).sum()
    
    # 2. INJECTION RÉELLE DES DONNÉES
    if col_evt_fnirs_reech and col_evt_fnirs_reech in df.columns:
        # Identifier les lignes où un événement fNIRS existe
        masque_fnirs_valide = ~df[col_evt_fnirs_reech].astype(str).str.strip().isin(["", "nan", "0", "0.0", "None"])
        
        # Injecter ces événements dans la colonne cible (sans écraser ce qui existe déjà si possible, ou en concaténant)
        # Ici, on remplace simplement les cases vides de col_evenement par l'événement fNIRS
        masque_cible_vide = df[col_evenement].astype(str).str.strip().isin(["", "nan", "0", "0.0", "None"])
        lignes_a_mettre_a_jour = masque_fnirs_valide & masque_cible_vide
        
        df.loc[lignes_a_mettre_a_jour, col_evenement] = df.loc[lignes_a_mettre_a_jour, col_evt_fnirs_reech]

    n_apres = (~df.get(col_evenement, pd.Series(dtype=object))
               .astype(str).str.strip().isin(["", "nan", "0", "0.0", "None"])).sum()
    
    n_apres = (~df.get(col_evenement, pd.Series(dtype=object))
               .astype(str).str.strip().isin(["", "nan", "0", "0.0", "None"])).sum()


    print(f"  [Correction] Total d'événements dans '{col_evenement}' : "
          f"{n_avant} → {n_apres}")

    if sauvegarder:
        if suffixe_sortie:
            chemin_sortie = str(Path(chemin_csv).with_name(
                Path(chemin_csv).stem + suffixe_sortie + ".csv"))
        else:
            chemin_sortie = chemin_csv
        df.to_csv(chemin_sortie, index=False)
        print(f"  ✓ Sauvegardé : {Path(chemin_sortie).name}")

    return df


def completer_cohorte_synchro(
        dossier_synchro: str = DOSSIER_SYNCHRO,
        col_evt_fnirs_reech: str = None,
        col_evenement: str = "evenement",
        suffixe_sortie: str = None,
) -> dict:
    """Applique ``completer_fichier_synchro`` à tous les ``*_synchro.csv`` d'un dossier.

    Args:
        dossier_synchro (str, optional): Dossier contenant les CSV synchronisés.
            Par défaut ``DOSSIER_SYNCHRO``.
        col_evt_fnirs_reech (str | None, optional): Colonne source fNIRS à
            injecter.
        col_evenement (str, optional): Colonne cible à compléter. Par défaut
            ``"evenement"``.
        suffixe_sortie (str | None, optional): Suffixe ajouté au nom de fichier
            au lieu d'écraser l'original.

    Returns:
        dict[str, pd.DataFrame]: Dictionnaire ``nom_fichier -> DataFrame corrigé``.
    """
    resultats = {}
    fichiers = sorted(Path(dossier_synchro).glob("*_synchro.csv"))
    print(f"\n{'='*65}\nCORRECTION COHORTE — {len(fichiers)} fichier(s) trouvé(s)\n{'='*65}")
    for f in fichiers:
        try:
            resultats[f.name] = completer_fichier_synchro(
                str(f),
                col_evt_fnirs_reech=col_evt_fnirs_reech,
                col_evenement=col_evenement,
                sauvegarder=True,
                suffixe_sortie=suffixe_sortie,
            )
        except Exception as e:
            print(f"  ✗ ERREUR sur {f.name} : {e}")
    return resultats


# =============================================================================
# SECTION 7 — POINT D'ENTRÉE
# =============================================================================

if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Option A — Synchroniser un seul participant (pour tester/déboguer)
    # -----------------------------------------------------------------------
    # df_synchro = synchroniser_participant(
    #     fichier_acq  =r"Acqknowledge\export\participant_1_05-03-2026.acq.txt",
    #     fichier_fnirs=r"fNIRS\export\participant_1_05-03-2026.txt",
    #     csv_sortie=r"synchro\participant_1_synchro.csv",

    #     # Stratégie de calcul de l'offset :
    #     #   'premier'          → 1er événement commun (recommandé pour commencer)
    #     #   'median'           → médiane de tous les événements (si plusieurs triggers)
    #     #   'moindres_carres'  → régression (si les systèmes dérivent légèrement)
    #     strategie_offset="premier",
        
    #     col_evt_acq=COL_EVT_ACQ,
    #     idx_evt_fnirs=IDX_EVT_FNIRS,
    #     visualiser=True,   # False pour aller plus vite en production
    #     sauvegarder_figure=None,  # ex: r"C:\...\figures\participant_14_synchro.png"
    # )

    # print(f"\nAperçu du DataFrame synchronisé :")
    # print(df_synchro.iloc[:5, :10].to_string())
    # print(f"\nColonnes disponibles : {list(df_synchro.columns)}")


    # -----------------------------------------------------------------------
    # Option B — Synchroniser TOUS les participants
    # -----------------------------------------------------------------------
    resultats = synchroniser_cohorte(
        dossier_acq    = DOSSIER_ACQ,
        dossier_fnirs  = DOSSIER_FNIRS,
        dossier_sortie = DOSSIER_SYNCHRO,
        strategie_offset = "premier",
        visualiser     = True, 
        dossier_figures= r"figures/syncro",
        
        # True  : Force le recalcul de tout le monde et écrase les anciens
        # False : Ne calcule que les nouveaux participants
        ecraser_existant = False 
    )