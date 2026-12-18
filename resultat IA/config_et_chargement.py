"""
Configuration partagée, chargement rapide de l'Excel, mapping neuro-anatomique
Artinis Brite Lite et utilitaires statistiques pour les deux moteurs d'analyse.
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns

# =============================================================================
# 1. CONFIGURATION UTILISATEUR (À ADAPTER ICI UNIQUEMENT)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent

# Paramètres pour l'analyse de redondance / corrélation des features brutes
DATASET_ZIP_PATH = BASE_DIR.parent / "data_set" / "new_feat_litterature_et_architecture.zip"
SEUIL_CORR_REDONDANCE = 0.85

EXCEL_PATH = BASE_DIR / "comparaison model opti v2 (39).xlsx"
OUTPUT_ROOT = BASE_DIR / "resultats_analyse"

# Chemins pour l'analyse de variabilité des questionnaires (Moteur 4)
DOSSIER_SOCIO_PATH = BASE_DIR.parent / "Donnees socio et questionnaires"
DOSSIER_LSL_PATH = BASE_DIR.parent / "Logs_LSL"

# Paramètres généraux d'analyse
EXCLURE_CONFIGS_INCOMPLETES = True   # Exclut les runs très incomplets des moyennes globales
SEUIL_COMPLETUDE_MIN = 0.75          # Conserve les datasets complets à >= 75 % (ex: qqs hybrides manquants)
SEUIL_FDR = 0.05                     # Seuil de significativité statistique
METRIQUE_PRINCIPALE = "MCC"          # Choix : "MCC", "Accuracy_pct", "F1_Unifie"

# Paramètres spécifiques au Moteur 2 (Caractéristiques & fNIRS)
SEUIL_MCC_MIN_FEATURES = 0.25        # Critère demandé : MCC > 0.25 (soit > 25 %)
AUTORISER_FALLBACK_P_BRUTE = True    # Si 0 run passe FDR pour un couple (ex: TiA Binaire), replie sur p_brute < 0.05 (toujours avec MCC > 0.25)
CONFIGS_FEATURES_SELECTIVES = (
    "10 Physio + 15 fNIRS",
    "20 Physio + 20 fNIRS",
)
FAMILLES_FEATURES_PRINCIPALES = (
    "Random Forest",
    "XGBoost",
)
ORDRE_GROUPES = ["Tous", "Contrôle", "Stress"]
PALETTE_GROUPES = {
    "Tous": "#2563eb",
    "Contrôle": "#16a34a",
    "Stress": "#dc2626",
}

# Passes exécutées par défaut (None = toutes calibrations ; (3,) = Calib 3 uniquement)
PASSES_DEFAUT = [
    ("toutes_calibs", None),
    ("calib3_uniquement", (3,)),
]


def verifier_excel(filepath: Path = EXCEL_PATH) -> Path:
    """Vérifie l'existence du fichier Excel et liste les fichiers disponibles en cas d'erreur."""
    if not filepath.exists():
        fichiers_xlsx = [f.name for f in filepath.parent.glob("*.xlsx")]
        raise FileNotFoundError(
            f"Fichier introuvable : {filepath}\n"
            f"Fichiers .xlsx présents dans {filepath.parent} : {fichiers_xlsx}"
        )
    return filepath


def configurer_style_graphiques():
    """Applique un style homogène et lisible pour tous les graphiques."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.12)


# =============================================================================
# 2. MAPPING NEURO-ANATOMIQUE ARTINIS BRITE LITE FRONTAL
#    Orientation validée : T3 et T4 en haut (Dorsal), T1 et T5 en bas (Ventral)
# =============================================================================
OPTODES_BRITE_LITE = {
    "R1": (-3.0,  0.0),
    "R2": (-1.0,  0.0),
    "R3": ( 1.0,  0.0),
    "R4": ( 3.0,  0.0),
    "T3": (-2.0,  1.25),   # Dorsal droit
    "T1": (-2.0, -1.25),   # Ventral droit (au-dessus du sourcil)
    "T4": ( 2.0,  1.25),   # Dorsal gauche
    "T5": ( 2.0, -1.25),   # Ventral gauche (au-dessus du sourcil)
}

CANAUX_BRITE_LITE = {
    "Rx1_Tx3": {"rx": "R1", "tx": "T3", "Hemi": "Droit",  "Zone": "Latéral", "Axe": "Dorsal",  "Region": "dlPFC Droit"},
    "Rx1_Tx1": {"rx": "R1", "tx": "T1", "Hemi": "Droit",  "Zone": "Latéral", "Axe": "Ventral", "Region": "vlPFC Droit"},
    "Rx2_Tx3": {"rx": "R2", "tx": "T3", "Hemi": "Droit",  "Zone": "Médial",  "Axe": "Dorsal",  "Region": "mPFC/FPC Dorsal Droit"},
    "Rx2_Tx1": {"rx": "R2", "tx": "T1", "Hemi": "Droit",  "Zone": "Médial",  "Axe": "Ventral", "Region": "FPC Ventral Droit"},
    "Rx3_Tx4": {"rx": "R3", "tx": "T4", "Hemi": "Gauche", "Zone": "Médial",  "Axe": "Dorsal",  "Region": "mPFC/FPC Dorsal Gauche"},
    "Rx3_Tx5": {"rx": "R3", "tx": "T5", "Hemi": "Gauche", "Zone": "Médial",  "Axe": "Ventral", "Region": "FPC Ventral Gauche"},
    "Rx4_Tx4": {"rx": "R4", "tx": "T4", "Hemi": "Gauche", "Zone": "Latéral", "Axe": "Dorsal",  "Region": "dlPFC Gauche"},
    "Rx4_Tx5": {"rx": "R4", "tx": "T5", "Hemi": "Gauche", "Zone": "Latéral", "Axe": "Ventral", "Region": "vlPFC Gauche"},
}
for _ch, _info in CANAUX_BRITE_LITE.items():
    _x1, _y1 = OPTODES_BRITE_LITE[_info["rx"]]
    _x2, _y2 = OPTODES_BRITE_LITE[_info["tx"]]
    _info["x"] = (_x1 + _x2) / 2.0
    _info["y"] = (_y1 + _y2) / 2.0

ORDRE_REGIONS_FNIRS = [
    "dlPFC Droit",
    "vlPFC Droit",
    "mPFC/FPC Dorsal Droit",
    "FPC Ventral Droit",
    "mPFC/FPC Dorsal Gauche",
    "FPC Ventral Gauche",
    "dlPFC Gauche",
    "vlPFC Gauche",
]
ORDRE_CHROMOPHORES = ["HbO", "HbR", "HbT", "HbDiff"]

CANAUX_DROIT = {k for k, v in CANAUX_BRITE_LITE.items() if v["Hemi"] == "Droit"}
CANAUX_GAUCHE = {k for k, v in CANAUX_BRITE_LITE.items() if v["Hemi"] == "Gauche"}


# =============================================================================
# 3. PARSING DES MÉTADONNÉES (DATASET, MODÈLES, IC 95 %, FEATURES)
# =============================================================================
def normaliser_groupe(sous_groupe: str) -> str:
    """Normalise le nom du sous-groupe de participants en 'Tous', 'Contrôle' ou 'Stress'."""
    s = str(sous_groupe).strip()
    sl = s.lower()
    if "stress" in sl:
        return "Stress"
    if "control" in sl or "contrôle" in sl or "controle" in sl:
        return "Contrôle"
    if sl in {"tous", "all", "inconnu", "", "nan", "none"}:
        return "Tous"
    return s


def parse_bool_flag(val) -> bool:
    """Convertit proprement un drapeau booléen Excel (bool, 0/1, str, NaN) en booléen Python."""
    if val is None or pd.isna(val):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(int(val))
    return str(val).strip().lower() in {"true", "vrai", "1", "yes", "oui"}


def determiner_est_optimise(paradigme: str, opt_ml, opt_dl) -> bool:
    """Détermine si un run a utilisé l'optimisation d'hyperparamètres selon son paradigme."""
    ml = parse_bool_flag(opt_ml)
    dl = parse_bool_flag(opt_dl)
    if paradigme == "ML (Features)":
        return ml
    if paradigme == "DL (Signaux bruts)":
        return dl
    return ml or dl


def parse_dataset_info(text: str) -> pd.Series:
    """Extrait Fenêtre, Mode (Partiel/Complet), Shift, Baseline, Step, Chevauchement, Base_DS et Groupe."""
    text = str(text)
    base_ds = text.split("|")[0].strip() if "|" in text else text.strip()
    fenetre = re.search(r"Config:\s*(\d+)s_", text)
    # Capture strictement le token après "<duree>s_" (évite la collision avec "base_complete")
    mode_part = re.search(r"Config:\s*\d+s_([a-zA-ZÀ-ÿ]+)_", text)
    shift = re.search(r"shift([0-9.]+)s", text)
    baseline = re.search(r"base_(.+?)_step", text)
    step = re.search(r"step([0-9.]+)s", text)
    sous_groupe = re.search(r"\|\s*(.+)$", text)

    f_val = int(fenetre.group(1)) if fenetre else np.nan
    s_val = float(step.group(1)) if step else np.nan
    m_raw = mode_part.group(1).lower() if mode_part else "inconnu"
    if "partiel" in m_raw:
        m_val = "Partiel"
    elif "complet" in m_raw:
        m_val = "Complet"
    else:
        m_val = m_raw.capitalize()

    b_val = baseline.group(1) if baseline else "inconnue"
    g_val = sous_groupe.group(1).strip() if sous_groupe else "Tous"
    g_norm = normaliser_groupe(g_val)
    overlap_pct = (
        round((1.0 - s_val / f_val) * 100.0, 1)
        if (pd.notna(f_val) and pd.notna(s_val) and f_val > 0)
        else np.nan
    )

    step_txt = (
        f"{int(s_val)}s"
        if pd.notna(s_val) and float(s_val).is_integer()
        else (f"{s_val}s" if pd.notna(s_val) else "?s")
    )
    f_txt = f"{int(f_val)}s" if pd.notna(f_val) else "?s"
    suffixe_base = ""
    ds_label = f"{f_txt} | step {step_txt} | {m_val}{suffixe_base}"
    config_courte = f"{ds_label} ({g_norm})"

    return pd.Series({
        "Base_DS": base_ds,
        "Fenetre_Parsed_sec": f_val,
        "Mode_Participants": m_val,
        "Shift_sec": float(shift.group(1)) if shift else np.nan,
        "Baseline": b_val,
        "Step_sec": s_val,
        "Chevauchement_pct": overlap_pct,
        "Sous_Groupe": g_val,
        "Groupe_Normalise": g_norm,
        "Config_Courte": config_courte,
        "DS_Label": ds_label,
    })


def parse_model_family(model_name: str) -> str:
    """Regroupe les modèles indépendamment du préfixe Calibration et des crochets."""
    clean = re.sub(r"^Calibration\s+", "", str(model_name))
    clean = re.sub(r"\s*\[.*\]$", "", clean).strip()
    if clean in {"DL Hybride", "Hybride"}:
        return "Hybride (CNN-LSTM)"
    return clean


def parse_paradigm(family: str) -> str:
    if family in {"XGBoost", "Random Forest", "SVM"}:
        return "ML (Features)"
    if family == "Hybride (CNN-LSTM)":
        return "Hybride (Ondes + Features)"
    return "DL (Signaux bruts)"


def parse_ci95(ci_str: str) -> pd.Series:
    """Convertit '[39.9 - 53.0]' en bornes numériques pour les barres d'erreur."""
    m = re.search(r"\[([0-9.\-]+)\s*-\s*([0-9.\-]+)\]", str(ci_str))
    if m:
        return pd.Series({"CI_Low": float(m.group(1)), "CI_High": float(m.group(2))})
    return pd.Series({"CI_Low": np.nan, "CI_High": np.nan})


def slugify(texte: str) -> str:
    """Nettoie une chaîne pour en faire un nom de fichier sûr."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", str(texte)).strip("_")


def normaliser_mcc(val) -> float:
    """Sécurise le MCC sur [-1, 1] (convertit automatiquement si jamais en pourcentage > 1)."""
    if val is None or pd.isna(val):
        return np.nan
    v = float(val)
    return v / 100.0 if abs(v) > 1.0 else v


def extraire_chromophore(nom_feat: str) -> str:
    """Extrait HbO, HbR, HbT ou HbDiff d'un nom de feature fNIRS."""
    for ch in ("HbDiff", "HbO", "HbR", "HbT"):
        if f"_{ch}_" in nom_feat or nom_feat.endswith(f"_{ch}"):
            return ch
    return "Autre"


def retirer_prefixe_temporel(nom_feat: str) -> str:
    """Retire les préfixes Delta_, Relatif_, Tendance_Mean3_Delta_, Tendance_Std3_, Vitesse_."""
    return re.sub(
        r"^(Tendance_Mean3_Delta_|Tendance_Std3_Delta_|Tendance_Mean3_|Tendance_Std3_|Vitesse_|Delta_|Relatif_)",
        "",
        str(nom_feat),
    )


def get_prefix_transformation(feat: str) -> str:
    """Identifie la transformation temporelle appliquée à une caractéristique."""
    if feat.startswith("Tendance_Mean3_"):
        return "Tendance_Mean3"
    if feat.startswith("Tendance_Std3_"):
        return "Tendance_Std3"
    if feat.startswith("Vitesse_"):
        return "Vitesse"
    if feat.startswith("Delta_"):
        return "Delta"
    if feat.startswith("Relatif_"):
        return "Relatif"
    return "Autre"


def categoriser_feature(nom: str) -> pd.Series:
    """Identifie la modalité (fNIRS vs Physio) et la sous-famille de signal."""
    if "fNIRS" in nom:
        modalite = "fNIRS"
        if "_Corr_" in nom or "_Coh_" in nom:
            sous_type = "fNIRS Connectivité (Corr/Coh)"
        elif "HbO" in nom:
            sous_type = "fNIRS HbO"
        elif "HbR" in nom:
            sous_type = "fNIRS HbR"
        elif "HbDiff" in nom:
            sous_type = "fNIRS HbDiff"
        elif "HbT" in nom:
            sous_type = "fNIRS HbT"
        else:
            sous_type = "fNIRS Autre"
    else:
        modalite = "Physio"
        if "ECG_RSP" in nom:
            sous_type = "Couplage ECG-RSP"
        elif "RSA" in nom:
            sous_type = "RSA"
        elif "ECG_HRV" in nom or "ECG_HR" in nom:
            sous_type = "ECG / HRV"
        elif "ECG_Quality" in nom:
            sous_type = "ECG Qualité (SQI)"
        elif "RSP" in nom:
            sous_type = "Respiration (RSP)"
        else:
            sous_type = "Physio / Meta"
    return pd.Series({"Modalite": modalite, "Sous_Type": sous_type})


def classer_descripteur_math(feat: str) -> str:
    """Classe une caractéristique selon sa famille de descripteur mathématique."""
    f = str(feat).lower()
    if "_corr_" in f or "_coh_" in f or "crosscorr" in f:
        return "Connectivité / Couplage"
    if any(k in f for k in ["psd_", "sef_90", "peak_frequency", "lfhf", "_lfn", "_hfn", "_vlf", "_vhf", "_lf", "_hf"]):
        return "Spectral (PSD / Fréq)"
    if any(k in f for k in ["entropy", "sampen", "hjorth", "dfa_", "poincare", "sd1", "sd2"]):
        return "Non-linéaire / Complexité"
    if any(k in f for k in ["_cv", "_ptp", "_std", "rmssd", "sdnn", "pnn50", "tinn", "hti", "baevsky", "_dc", "amplitude"]):
        return "Variabilité / Amplitude"
    if any(k in f for k in ["skewness", "kurtosis", "polarity_ratio", "slope", "num_peaks", "phase_duration", "volume_proxy", "auc_norm"]):
        return "Morphologie / Forme"
    if any(k in f for k in ["_mean", "meannn", "hr_mean", "rate_mean", "rsa_"]):
        return "Niveau moyen / RSA"
    if any(k in f for k in ["sqi", "missing", "age", "sexe", "lag1"]):
        return "Qualité / Méta"
    return "Autre"


# =============================================================================
# 4. CHARGEMENT EXCEL RAPIDE & AUDIT DE COMPLÉTUDE
# =============================================================================
def charger_onglet(filepath: Path, sheet_name: str, seuil_fdr: float = SEUIL_FDR) -> pd.DataFrame:
    """Charge un onglet en excluant les ~220 colonnes Historique_SelectKBest."""
    header = pd.read_excel(filepath, sheet_name=sheet_name, nrows=0).columns.tolist()
    cols_utiles = [c for c in header if not str(c).startswith("Historique_SelectKBest_")]
    df = pd.read_excel(filepath, sheet_name=sheet_name, usecols=cols_utiles)

    # Harmonisation Binaire vs Conteneur
    df["MCC"] = df["MCC"].apply(normaliser_mcc)
    df["F1_Unifie"] = df["F1_Score"] if "F1_Score" in df.columns else df["F1_Macro"]
    df["p_value_brute_Unifie"] = (
        df["MWU_p_value_brute"] if "MWU_p_value_brute" in df.columns else df["p_value_brute"]
    )
    df["p_value_FDR_Unifie"] = (
        df["MWU_p_value_FDR"] if "MWU_p_value_FDR" in df.columns else df["p_value_FDR"]
    )
    # Significatif ET au-dessus du hasard (évite les corrélations négatives significatives)
    df["Significatif_FDR"] = (df["p_value_FDR_Unifie"] < seuil_fdr) & (df["MCC"] > 0)

    df = pd.concat([df, df["Information_DataSet"].apply(parse_dataset_info)], axis=1)
    df = pd.concat([df, df["Accuracy_CI_95"].apply(parse_ci95)], axis=1)
    df["Sentiment"] = df["Nom_Questionnaire_Brut"].astype(str).str.replace("Score_", "", regex=False)
    df["Famille_Modele"] = df["Modèle"].apply(parse_model_family)
    df["Paradigme"] = df["Famille_Modele"].apply(parse_paradigm)
    df["Label_Calib"] = df["Nb_Blocs_Calibration"].map({
        0: "Zero-shot (0)",
        2: "Calib 2 blocs",
        3: "Calib 3 blocs",
    }).fillna(df["Nb_Blocs_Calibration"].astype(str))

    # Détection de l'optimisation des hyperparamètres (compatible anciens & nouveaux fichiers)
    opt_ml_col = df["Optimiser_ML"] if "Optimiser_ML" in df.columns else pd.Series(False, index=df.index)
    opt_dl_col = df["Optimiser_DL"] if "Optimiser_DL" in df.columns else pd.Series(False, index=df.index)
    df["Optimiser_ML_Bool"] = opt_ml_col.apply(parse_bool_flag)
    df["Optimiser_DL_Bool"] = opt_dl_col.apply(parse_bool_flag)
    df["Est_Optimise"] = [
        determiner_est_optimise(par, ml, dl)
        for par, ml, dl in zip(df["Paradigme"], df["Optimiser_ML_Bool"], df["Optimiser_DL_Bool"])
    ]
    df["Statut_Opti"] = np.where(df["Est_Optimise"], "Optimisé", "Par défaut")

    return df


def audit_completude(
    df: pd.DataFrame,
    nom_onglet: str,
    exclure_incompletes: bool = EXCLURE_CONFIGS_INCOMPLETES,
    seuil_completude: float = SEUIL_COMPLETUDE_MIN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identifie les configurations incomplètes et conserve celles >= seuil_completude."""
    comptage = (
        df.groupby(["Config_Courte", "Nom_Questionnaire_Brut", "Nb_Blocs_Calibration"])
        .size()
        .unstack(fill_value=0)
    )
    print(f"\n{'='*70}\nAUDIT DE COMPLÉTUDE — {nom_onglet}\n{'='*70}")
    print(comptage)

    par_config = df.groupby("Config_Courte").size()
    max_attendu = par_config.max()
    seuil_lignes = int(np.ceil(max_attendu * seuil_completude))
    incompletes = par_config[par_config < seuil_lignes].index.tolist()
    quasi_completes = par_config[(par_config >= seuil_lignes) & (par_config < max_attendu)].index.tolist()

    if quasi_completes:
        print(f"\n[i] Configurations quasi complètes conservées (>= {seuil_completude:.0%} de {max_attendu}) : {quasi_completes}")

    if incompletes:
        print(f"\n[!] Configurations très incomplètes détectées (< {seuil_lignes}/{max_attendu} lignes) : {incompletes}")
        if exclure_incompletes:
            print("    -> Exclues des moyennes globales (EXCLURE_CONFIGS_INCOMPLETES=True).")
            return df[~df["Config_Courte"].isin(incompletes)].copy(), comptage

    return df.copy(), comptage


# =============================================================================
# 5. LECTEUR STREAMING UNIQUE DES JSON SELECTKBEST (POUR LE MOTEUR 2)
# =============================================================================
def extraire_historique_features_complet(
    filepath: Path,
    sheet_name: str,
    configs_selectives: tuple = CONFIGS_FEATURES_SELECTIVES,
    datasets_autorises: set | None = None,
    calibs_autorisees: tuple | None = None,
    seuil_p: float = SEUIL_FDR,
    mcc_min: float = SEUIL_MCC_MIN_FEATURES,
) -> list[dict]:
    """
    Lit EN UNE SEULE PASSE (openpyxl read_only) les colonnes Historique_SelectKBest_* d'un onglet.
    Extrait d'un coup tout ce dont le Moteur 2 a besoin :
    - fréquences par feature exacte et sans préfixe temporel,
    - détail par participant / pli (pour Jaccard et hétérogénéité inter-participants),
    - comptages fNIRS locaux par région, par chromophore et par couple (Région × Chromophore),
    - comptages des paires de corrélation/cohérence fNIRS (canaux & régions, type hémisphérique),
    - drapeaux de significativité stricts : p_FDR < seuil_p ET MCC > mcc_min (ainsi que p_brute).
    """
    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    ws = wb[sheet_name]
    enregistrements = []

    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            header = list(row)
            idx_ds = header.index("Information_DataSet")
            idx_q = header.index("Nom_Questionnaire_Brut")
            idx_cal = header.index("Nb_Blocs_Calibration")
            idx_mod = header.index("Modèle")
            idx_cfg = header.index("Config_Features")
            idx_mcc = header.index("MCC")
            idx_pf = header.index("MWU_p_value_FDR") if "MWU_p_value_FDR" in header else header.index("p_value_FDR")
            idx_pb = header.index("MWU_p_value_brute") if "MWU_p_value_brute" in header else header.index("p_value_brute")
            idx_opt_ml = header.index("Optimiser_ML") if "Optimiser_ML" in header else None
            idx_opt_dl = header.index("Optimiser_DL") if "Optimiser_DL" in header else None
            hist_idx = [j for j, h in enumerate(header) if h and str(h).startswith("Historique_SelectKBest_")]
            continue

        if row[idx_cfg] not in configs_selectives:
            continue
        if datasets_autorises is not None and row[idx_ds] not in datasets_autorises:
            continue
        if calibs_autorisees is not None and row[idx_cal] not in calibs_autorisees:
            continue

        parts = []
        for j in hist_idx:
            val = row[j]
            if val is not None and val != "":
                parts.append(str(val))
            elif parts:
                break
        if not parts:
            continue

        try:
            d = json.loads("".join(parts))
        except json.JSONDecodeError:
            raw = "".join(str(row[j]) for j in hist_idx if row[j] is not None and row[j] != "")
            d = json.loads(raw)

        n_u = len(d)
        if n_u == 0:
            continue

        par_unite = {}
        c_exact, c_base = Counter(), Counter()
        c_ch_local, c_ch_pair = Counter(), Counter()
        c_reg_all, c_reg_local = Counter(), Counter()
        c_chromo_loc, c_chromo_conn, c_chromo_all = Counter(), Counter(), Counter()
        c_rc_local = Counter()
        c_corr_pairs_reg = Counter()
        c_corr_type = Counter()        # Corrélation vs Cohérence
        c_corr_hemi = Counter()        # Intra-Droit / Intra-Gauche / Inter-Hémisphérique

        listes_sets = []
        for unit_key, feat_str in d.items():
            fset = {f.strip() for f in str(feat_str).split(",") if f.strip()}
            par_unite[unit_key] = fset
            listes_sets.append(fset)
            c_exact.update(fset)

            for f in fset:
                c_base[retirer_prefixe_temporel(f)] += 1
                if "fNIRS" not in f:
                    continue

                chromo = extraire_chromophore(f)
                c_chromo_all[chromo] += 1
                chs = re.findall(r"Rx\d+_Tx\d+", f)

                if len(chs) == 1 and chs[0] in CANAUX_BRITE_LITE:
                    ch_id = chs[0]
                    reg = CANAUX_BRITE_LITE[ch_id]["Region"]
                    c_ch_local[ch_id] += 1.0
                    c_reg_local[reg] += 1.0
                    c_reg_all[reg] += 1.0
                    c_chromo_loc[chromo] += 1.0
                    c_rc_local[(reg, chromo)] += 1.0

                elif len(chs) == 2 and chs[0] in CANAUX_BRITE_LITE and chs[1] in CANAUX_BRITE_LITE:
                    pair_ch = tuple(sorted(chs))
                    c_ch_pair[pair_ch] += 1.0
                    c_chromo_conn[chromo] += 1.0

                    r1 = CANAUX_BRITE_LITE[chs[0]]["Region"]
                    r2 = CANAUX_BRITE_LITE[chs[1]]["Region"]
                    pair_reg = tuple(sorted((r1, r2)))
                    c_corr_pairs_reg[pair_reg] += 1.0
                    c_reg_all[r1] += 0.5
                    c_reg_all[r2] += 0.5

                    if "_Corr_" in f:
                        c_corr_type["Corrélation"] += 1.0
                    elif "_Coh_" in f:
                        c_corr_type["Cohérence"] += 1.0

                    if chs[0] in CANAUX_DROIT and chs[1] in CANAUX_DROIT:
                        c_corr_hemi["Intra-Droit"] += 1.0
                    elif chs[0] in CANAUX_GAUCHE and chs[1] in CANAUX_GAUCHE:
                        c_corr_hemi["Intra-Gauche"] += 1.0
                    else:
                        c_corr_hemi["Inter-Hémisphérique"] += 1.0

        # Stabilité inter-participants / inter-plis (Jaccard échantillonné)
        jaccards = []
        step = max(1, len(listes_sets) // 25)
        ech = listes_sets[::step]
        for a in range(len(ech)):
            for b in range(a + 1, len(ech)):
                union = len(ech[a] | ech[b])
                if union > 0:
                    jaccards.append(len(ech[a] & ech[b]) / union)

        ds_info = parse_dataset_info(row[idx_ds])
        fam = parse_model_family(row[idx_mod])
        par = parse_paradigm(fam)
        opt_ml_v = row[idx_opt_ml] if idx_opt_ml is not None else False
        opt_dl_v = row[idx_opt_dl] if idx_opt_dl is not None else False
        est_opti = determiner_est_optimise(par, opt_ml_v, opt_dl_v)
        mcc = normaliser_mcc(row[idx_mcc])
        p_fdr = float(row[idx_pf]) if row[idx_pf] is not None else np.nan
        p_brute = float(row[idx_pb]) if row[idx_pb] is not None else np.nan

        enregistrements.append({
            "Onglet": sheet_name,
            "Dataset": row[idx_ds],
            "Base_DS": ds_info["Base_DS"],
            "Sous_Groupe": ds_info["Sous_Groupe"],
            "Groupe_Normalise": ds_info["Groupe_Normalise"],
            "Est_Optimise": est_opti,
            "Config_Courte": ds_info["Config_Courte"],
            "DS_Label": ds_info["DS_Label"],
            "Fenetre_sec": ds_info["Fenetre_Parsed_sec"],
            "Step_sec": ds_info["Step_sec"],
            "Mode_Participants": ds_info["Mode_Participants"],
            "Questionnaire": row[idx_q],
            "Sentiment": str(row[idx_q]).replace("Score_", ""),
            "Calibration": int(row[idx_cal]),
            "Famille": fam,
            "Config_Features": row[idx_cfg],
            "MCC": mcc,
            "p_FDR": p_fdr,
            "p_brute": p_brute,
            # Critère strict demandé : significatif ET MCC > 0.25
            "Sig_FDR_MCC": (p_fdr < seuil_p) and (mcc > mcc_min),
            "Sig_Brute_MCC": (p_brute < seuil_p) and (mcc > mcc_min),
            "N_unites": n_u,
            "Type_Unite": "Pli" if any(k.startswith("Pli") for k in par_unite) else "Sujet",
            "Jaccard_Stabilite": float(np.mean(jaccards)) if jaccards else np.nan,
            "Par_Unite": par_unite,
            "Feat_Freq": {k: v / n_u for k, v in c_exact.items()},
            "Base_Freq": {k: v / n_u for k, v in c_base.items()},
            "fNIRS_Ch_Local": {k: v / n_u for k, v in c_ch_local.items()},
            "fNIRS_Ch_Pairs": {k: v / n_u for k, v in c_ch_pair.items()},
            "fNIRS_Reg_All": {k: v / n_u for k, v in c_reg_all.items()},
            "fNIRS_Reg_Local": {k: v / n_u for k, v in c_reg_local.items()},
            "fNIRS_Chromo_Local": {k: v / n_u for k, v in c_chromo_loc.items()},
            "fNIRS_Chromo_Conn": {k: v / n_u for k, v in c_chromo_conn.items()},
            "fNIRS_Chromo_All": {k: v / n_u for k, v in c_chromo_all.items()},
            "fNIRS_RC_Local": {k: v / n_u for k, v in c_rc_local.items()},
            "fNIRS_Corr_Pairs_Reg": {k: v / n_u for k, v in c_corr_pairs_reg.items()},
            "fNIRS_Corr_Type": {k: v / n_u for k, v in c_corr_type.items()},
            "fNIRS_Corr_Hemi": {k: v / n_u for k, v in c_corr_hemi.items()},
        })

    wb.close()
    return enregistrements


# =============================================================================
# 6. UTILITAIRES STATISTIQUES PARTAGÉS
# =============================================================================
def correction_holm(p_values) -> np.ndarray:
    """Correction de Holm-Bonferroni en pur NumPy."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    ordre = np.argsort(p)
    p_tries = p[ordre]
    adj_tries = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p_tries))
    adj = np.empty(m, dtype=float)
    adj[ordre] = adj_tries
    return adj


def benjamini_hochberg(p_values) -> np.ndarray:
    """Correction FDR de Benjamini-Hochberg en pur NumPy."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    ordre = np.argsort(p)
    p_tries = p[ordre]
    adj_tries = np.minimum.accumulate((n / np.arange(1, n + 1) * p_tries)[::-1])[::-1]
    adj_tries = np.clip(adj_tries, 0.0, 1.0)
    adj = np.empty(n, dtype=float)
    adj[ordre] = adj_tries
    return adj


def sauvegarder_excel_atomique(temp_excel: Path, final_excel: Path):
    """Remplace le fichier Excel final uniquement une fois l'écriture terminée (anti-OneDrive)."""
    if final_excel.exists():
        final_excel.unlink()
    temp_excel.replace(final_excel)
