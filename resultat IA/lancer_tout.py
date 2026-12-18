"""
LANCEUR PRINCIPAL — ORCHESTRATEUR DES DEUX MOTEURS D'ANALYSE
============================================================
Permet de lancer facilement :
  - le Moteur 1 (Performances des modèles uniquement)
  - le Moteur 2 (Caractéristiques, Régions cérébrales & Corrélations fNIRS uniquement)
  - ou les deux à la suite.

Vous pouvez aussi exécuter directement chaque moteur séparément :
    python moteur_performances.py
    python moteur_caracteristiques.py
"""

from config_et_chargement import EXCEL_PATH, PASSES_DEFAUT, SEUIL_MCC_MIN_FEATURES, DATASET_ZIP_PATH, SEUIL_CORR_REDONDANCE
from moteur_caracteristiques import executer_moteur_caracteristiques
from moteur_performances import executer_moteur_performances
from moteur_correlations_features import executer_moteur_correlations_features
from moteur_variabilite_questionnaires import executer_moteur_variabilite_questionnaires


# =============================================================================
# OPTIONS DE LANCEMENT RAPIDE
# =============================================================================
LANCER_MOTEUR_PERFORMANCES = True
LANCER_MOTEUR_CARACTERISTIQUES = False
LANCER_MOTEUR_REDONDANCE = False
LANCER_MOTEUR_VARIABILITE = False

# Passes à exécuter :
#   PASSES_DEFAUT = [("toutes_calibs", None), ("calib3_uniquement", (3,))]
# Pour ne lancer QUE Calibration 3 :
#   PASSES = [("calib3_uniquement", (3,))]
PASSES = PASSES_DEFAUT


def main():
    print("=" * 75)
    print(f"Fichier Excel cible : {EXCEL_PATH.name}")
    print(f"Passes sélectionnées : {[p[0] for p in PASSES]}")
    print(f"Seuil MCC minimum (Moteur Caractéristiques) : > {SEUIL_MCC_MIN_FEATURES:.2f}")
    print("=" * 75)

    if LANCER_MOTEUR_PERFORMANCES:
        executer_moteur_performances(filepath=EXCEL_PATH, passes=PASSES)

    if LANCER_MOTEUR_CARACTERISTIQUES:
        executer_moteur_caracteristiques(filepath=EXCEL_PATH, passes=PASSES, mcc_min=SEUIL_MCC_MIN_FEATURES)
        
    if LANCER_MOTEUR_REDONDANCE:
        executer_moteur_correlations_features(
            zip_path=DATASET_ZIP_PATH,
            seuil=SEUIL_CORR_REDONDANCE,
        )

    if LANCER_MOTEUR_VARIABILITE:
        executer_moteur_variabilite_questionnaires(filepath=EXCEL_PATH, passes=PASSES)

    print("\nToutes les analyses demandées sont terminées.")


if __name__ == "__main__":
    main()
