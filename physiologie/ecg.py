# physiologie/ecg.py
import numpy as np
import pandas as pd
from scipy import signal as sp_signal
import pywt
import neurokit2 as nk
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from utils.viz_utils import COULEURS, _style_ax, _dessiner_fenetres_global

def calculer_baevsky_stress_index(rr_ms):
    """
    Calcule l'indice de stress de Baevsky (BSI) à partir des intervalles R-R (en ms).

    Regroupe les intervalles par tranches de 50 ms pour réduire le bruit, estime le mode
    (Mo), son amplitude (AMo) et l'écart variationnel (MxDMn), puis applique la formule
    `AMo / (2 * Mo * MxDMn)`.

    Args:
        rr_ms (array-like): Suite d'intervalles R-R en millisecondes.

    Returns:
        float: Indice de stress de Baevsky, ou `np.nan` si trop peu de battements ou division nulle.
    """
    if len(rr_ms) < 5:
        return np.nan
        
    # 1. Regrouper (arrondir) les intervalles RR par tranches de 50 ms pour réduire le bruit
    rr_arrondis_ms = np.round(rr_ms / 50.0) * 50.0

    # 2. Conversion en secondes pour la formule
    rr_sec = rr_arrondis_ms / 1000.0
    
    # 3. Calcul du Mode (Mo) et de l'Amplitude du Mode (AMo)
    valeurs_uniques, comptes = np.unique(rr_sec, return_counts=True)
    index_mode = np.argmax(comptes)
    
    Mo = valeurs_uniques[index_mode]
    AMo = (comptes[index_mode] / len(rr_sec)) * 100.0  # En pourcentage
    
    # 4. Calcul de l'écart variationnel (MxDMn)
    MxDMn = np.max(rr_sec) - np.min(rr_sec)
    
    # Sécurité anti-division par zéro
    if Mo == 0 or MxDMn == 0:
        return np.nan
        
    # 5. Formule finale
    bsi = AMo / (2 * Mo * MxDMn)
    return float(bsi)

class TraitementECG:
    """Gère le filtrage, le nettoyage par ondelettes et l'extraction des biomarqueurs ECG (HRV)."""
    def __init__(self, fs: float = 250.0): 
        """
        Initialise le processeur ECG avec sa fréquence d'échantillonnage.

        Args:
            fs (float): Fréquence d'échantillonnage du signal en Hz (défaut : 250.0).
        """
        self.fs = fs

    def _filtre_butterworth(self, signal_brut: np.ndarray, ordre: int = 4, lowcut: float = 0.5, highcut: float = 40.0) -> np.ndarray:
        """
        Applique un filtre passe-bande Butterworth sans déphasage (SOS + filtfilt) sur l'ECG.

        Args:
            signal_brut (np.ndarray): Signal ECG brut 1D.
            ordre (int): Ordre du filtre Butterworth (défaut : 4).
            lowcut (float): Fréquence de coupure basse en Hz (défaut : 0.5).
            highcut (float): Fréquence de coupure haute en Hz (défaut : 40.0).

        Returns:
            np.ndarray: Signal ECG filtré en fréquence.
        """
        nyq = self.fs / 2.0
        sos = sp_signal.butter(ordre, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
        return sp_signal.sosfiltfilt(sos, signal_brut)
    
    def _debruitage_ondelette(self, signal_filtre: np.ndarray, ondelette: str = "sym4", niveau: int = 4, seuil_ratio: float = 0.04) -> np.ndarray:
        """
        Réduit le bruit haute fréquence par seuillage doux dans le domaine des ondelettes.

        Args:
            signal_filtre (np.ndarray): Signal ECG préalablement filtré.
            ondelette (str): Famille d'ondelettes PyWavelets (défaut : "sym4").
            niveau (int): Profondeur de décomposition (défaut : 4).
            seuil_ratio (float): Ratio appliqué au maximum absolu de chaque bande de détail.

        Returns:
            np.ndarray: Signal reconstruit et débruité, tronqué à la longueur d'origine.
        """
        coeffs = pywt.wavedec(signal_filtre, ondelette, level=niveau)
        coeffs_seuilles = [coeffs[0]]
        for detail in coeffs[1:]:
            seuil = seuil_ratio * np.max(np.abs(detail))
            coeffs_seuilles.append(pywt.threshold(detail, seuil, mode="soft"))
        return pywt.waverec(coeffs_seuilles, ondelette)[:len(signal_filtre)]
    
    # 🟢 DYNAMISÉ : Paramètre Ondelette et Fréquence de coupure haute (highcut)
    def pretraiter(self, signal_brut: np.ndarray, ondelette: str = "sym4", highcut: float = 40.0) -> np.ndarray:
        """
        Exécute le prétraitement complet de l'ECG : filtrage passe-bande puis ondelettes.

        Args:
            signal_brut (np.ndarray): Signal ECG brut 1D.
            ondelette (str): Ondelette utilisée pour le débruitage (défaut : "sym4").
            highcut (float): Fréquence de coupure haute du filtre Butterworth en Hz.

        Returns:
            np.ndarray: Signal ECG nettoyé.
        """
        filtre = self._filtre_butterworth(signal_brut, highcut=highcut)
        return self._debruitage_ondelette(filtre, ondelette=ondelette)

    # 🟢 CORRECTION QC : Restauration visualisation ECG de la V6
    def visualiser(self, signal_brut: np.ndarray, t_array: np.ndarray = None, titre_sujet: str = "ECG", sauvegarder: str = None, fenetres: list = None, ondelette: str = "sym4", highcut: float = 40.0) -> None:
        """
        Génère et sauvegarde (optionnellement) une figure QC à 3 panneaux pour l'ECG.

        Affiche la comparaison brut/filtré, la détection des pics R et le tachogramme R-R,
        puis libère explicitement la mémoire Matplotlib.

        Args:
            signal_brut (np.ndarray): Signal ECG brut 1D.
            t_array (np.ndarray, optional): Vecteur temporel en secondes.
            titre_sujet (str): Identifiant ou titre affiché dans la figure.
            sauvegarder (str, optional): Chemin de sortie PNG ; si None, n'enregistre pas.
            fenetres (list, optional): Liste de tuples `(nom, debut, fin)` pour surligner les blocs.
            ondelette (str): Ondelette passée à `pretraiter`.
            highcut (float): Coupure haute passée à `pretraiter`.
        """
        signal_traite = self.pretraiter(signal_brut, ondelette=ondelette, highcut=highcut)
        t = t_array if t_array is not None else np.arange(len(signal_brut)) / self.fs
                
        # SÉCURITÉ ANTI-CRASH : On calcule UNIQUEMENT les pics R pour le graphique.
        # Cela évite le bug de nk.ecg_process() qui sature la mémoire sur des signaux d'une heure.
        _, info_nk = nk.ecg_peaks(signal_traite, sampling_rate=self.fs)
        
        idx_rpeaks = info_nk.get("ECG_R_Peaks", [])
        
        # On s'assure qu'il y a assez de battements pour tracer le graphique R-R
        if len(idx_rpeaks) > 1:
            rr_ms = np.diff(idx_rpeaks) / self.fs * 1000
            t_rr  = t[idx_rpeaks[1:]]
        else:
            rr_ms, t_rr = np.array([]), np.array([])

        fig = plt.figure(figsize=(14, 9), facecolor="white")
        # Modifier le titre pour inclure la configuration :
        fig.suptitle(f"ECG — {titre_sujet} (Coupure: {highcut}Hz, Ondelette: {ondelette})", fontsize=13, fontweight="bold", y=0.98)
        gs = gridspec.GridSpec(3, 1, hspace=0.55, figure=fig)

        ax1 = fig.add_subplot(gs[0])
        # On ne dessine qu'un point sur 10 avec [::10] pour sauver la RAM !
        ax1.plot(t[::10], signal_brut[::10], color=COULEURS["brut"], lw=0.8, alpha=0.6, label="Brut")
        ax1.plot(t[::10], signal_traite[::10], color=COULEURS["traite"], lw=1.0, label="Filtré")
        ax1.legend(fontsize=8, loc="upper right")
        _style_ax(ax1, "① Signal brut vs signal traité", ylabel="Amplitude (µV)")
        _dessiner_fenetres_global(ax1, t, fenetres)

        ax2 = fig.add_subplot(gs[1])
        ax2.plot(t[::10], signal_traite[::10], color=COULEURS["traite"], lw=1.0)
        ax2.scatter(t[idx_rpeaks], signal_traite[idx_rpeaks], color=COULEURS["peaks"], s=30, zorder=5, label=f"Pics R ({len(idx_rpeaks)} détectés)")
        ax2.legend(fontsize=8, loc="upper right")
        _style_ax(ax2, "② Complexes QRS — détection des pics R", ylabel="Amplitude (µV)")
        _dessiner_fenetres_global(ax2, t, fenetres)

        ax3 = fig.add_subplot(gs[2])
        ax3.plot(t_rr, rr_ms, color=COULEURS["traite"], lw=1.2, marker="o", markersize=2.5, label="Intervalle R-R")
        mean_rr = np.mean(rr_ms)
        ax3.axhline(mean_rr, color=COULEURS["peaks"], lw=1.0, linestyle="--", label=f"Moyenne = {mean_rr:.1f} ms  →  HR ≈ {60000/mean_rr:.0f} bpm")        
        ax3.legend(fontsize=8, loc="upper right")
        _style_ax(ax3, "③ Tachogramme R-R (base du calcul HRV)", ylabel="Intervalle R-R (ms)")
        _dessiner_fenetres_global(ax3, t, fenetres)

        plt.tight_layout()
        if sauvegarder: fig.savefig(sauvegarder, dpi=150, bbox_inches="tight")
        
        # --- NETTOYAGE AGRESSIF DE LA RAM ---
        fig.clf()                # 1. Vide le contenu de la figure
        plt.close('all')         # 2. Force la fermeture de TOUTES les figures cachées
        import gc; gc.collect()  # 3. Demande à Windows de libérer la RAM immédiatement

    
    def extraire_features(self, signal_propre: np.ndarray) -> tuple[dict, pd.DataFrame]:
        """
        Détecte les pics R (avec correction d'artefacts), évalue la qualité et extrait la HRV.

        Calcule le SQI (`averageQRS`), les métriques HRV temporelles, fréquentielles et non linéaires
        via NeuroKit2, ainsi que l'indice de Baevsky et la capacité de décélération (DC).

        Args:
            signal_propre (np.ndarray): Signal ECG déjà filtré et débruité.

        Returns:
            tuple[dict, pd.DataFrame]: Dictionnaire des caractéristiques ECG/HRV et DataFrame
                des signaux détectés (`ECG_R_Peaks`, `ECG_Rate`).
        """
        # 1. Détection des pics R AVEC correction Kubios des battements ectopiques / manqués
        signaux_ecg, info_ecg = nk.ecg_peaks(
            signal_propre, 
            sampling_rate=self.fs, 
            correct_artifacts=True
        )
        
        # Synchronisation : on récupère les indices des pics R réellement corrigés
        idx_rpeaks = np.where(signaux_ecg["ECG_R_Peaks"].values == 1)[0]
        info_ecg["ECG_R_Peaks"] = idx_rpeaks

        rate = nk.ecg_rate(info_ecg, sampling_rate=self.fs, desired_length=len(signal_propre))
        signaux_ecg["ECG_Rate"] = rate

        # 2. Évaluation de la qualité du signal (SQI) par corrélation de forme des QRS (0 à 1)
        features = {}
        try:
            if len(idx_rpeaks) > 3:
                qualite_continue = nk.ecg_quality(
                    signal_propre, 
                    rpeaks=idx_rpeaks, 
                    sampling_rate=self.fs, 
                    method="averageQRS"
                )
                features["Quality_SQI"] = float(np.nanmean(qualite_continue))
            else:
                features["Quality_SQI"] = 0.0
        except Exception:
            features["Quality_SQI"] = np.nan

        # 3. Calculs HRV (Time, Frequency, Nonlinear) sur les pics corrigés
        hrv_temp   = nk.hrv_time(signaux_ecg, sampling_rate=self.fs)
        hrv_freq   = nk.hrv_frequency(signaux_ecg, sampling_rate=self.fs)
        hrv_nonlin = nk.hrv_nonlinear(signaux_ecg, sampling_rate=self.fs)
        
        for col in ["HRV_MeanNN", "HRV_SDNN", "HRV_RMSSD", "HRV_pNN50", "HRV_HTI", "HRV_TINN"]:
            if col in hrv_temp.columns: features[col] = float(hrv_temp[col].iloc[0])
        for col in ["HRV_VLF", "HRV_LF", "HRV_HF", "HRV_LFHF", "HRV_VHF", "HRV_LFn", "HRV_HFn"]:
            if col in hrv_freq.columns: features[col] = float(hrv_freq[col].iloc[0])
        for col in ["HRV_SD1", "HRV_SD2", "HRV_SD1SD2", "HRV_DFA_alpha1", "HRV_DFA_alpha2", "HRV_SampEn"]:
            if col in hrv_nonlin.columns: features[col] = float(hrv_nonlin[col].iloc[0])
        if "ECG_Rate" in signaux_ecg.columns:
            features["HR_Mean"] = float(signaux_ecg["ECG_Rate"].mean())
            features["HR_Std"]  = float(signaux_ecg["ECG_Rate"].std())
            features["HR_CV"]   = float(features["HR_Std"] / (features["HR_Mean"] + 1e-8)) if features["HR_Mean"] else 0.0
            
        # 4. Capacité de Décélération (DC) et Baevsky SI (utilisent désormais idx_rpeaks corrigés)
        if len(idx_rpeaks) > 5:
            rr_ms = np.diff(idx_rpeaks) / self.fs * 1000.0
            features["HRV_Baevsky_SI"] = calculer_baevsky_stress_index(rr_ms)
            
            anchors = np.where(rr_ms[1:] > rr_ms[:-1])[0] + 1
            valid_anchors = anchors[(anchors >= 2) & (anchors < len(rr_ms) - 1)]
            if len(valid_anchors) > 0:
                term_i   = rr_ms[valid_anchors]
                term_i1  = rr_ms[valid_anchors + 1]
                term_im1 = rr_ms[valid_anchors - 1]
                term_im2 = rr_ms[valid_anchors - 2]
                features["HRV_DC"] = float(np.mean(term_i + term_i1 - term_im1 - term_im2) / 4.0)
            else:
                features["HRV_DC"] = np.nan
        else:
            features["HRV_DC"] = np.nan

        return features, signaux_ecg