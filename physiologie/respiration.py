# physiologie/respiration.py
import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
import neurokit2 as nk
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from utils.viz_utils import COULEURS, _style_ax, _dessiner_fenetres_global

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

class TraitementRespiratoire:
    def __init__(self, fs: float = 250.0): 
        """
        Initialise le module de traitement respiratoire.

        Args:
            fs (float): Fréquence d'échantillonnage en Hz (défaut : 250.0).
        """
        self.fs = fs

    def _filtre_passe_bande(self, signal_brut: np.ndarray, lowcut: float = 0.05, highcut: float = 0.70, ordre: int = 3) -> np.ndarray:
        """
        Filtre le signal respiratoire brut avec un passe-bande Butterworth sans déphasage.

        Args:
            signal_brut (np.ndarray): Signal respiratoire 1D.
            lowcut (float): Fréquence de coupure basse en Hz (défaut : 0.05).
            highcut (float): Fréquence de coupure haute en Hz (défaut : 0.70).
            ordre (int): Ordre du filtre (défaut : 3).

        Returns:
            np.ndarray: Signal respiratoire filtré.
        """
        nyq = self.fs / 2.0
        sos = sp_signal.butter(ordre, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
        return sp_signal.sosfiltfilt(sos, signal_brut)
    
    def pretraiter(self, signal_brut: np.ndarray, global_mu: float = None, global_sigma: float = None) -> np.ndarray:
        """
        Filtre et standardise (Z-score sécurisé) le signal respiratoire.

        Args:
            signal_brut (np.ndarray): Signal respiratoire brut 1D.
            global_mu (float, optional): Moyenne de référence ; sinon moyenne locale.
            global_sigma (float, optional): Écart-type de référence ; sinon écart-type local.

        Returns:
            np.ndarray: Signal respiratoire normalisé.
        """
        # 1. Filtrage passe-bande du signal brut
        signal_filtre = self._filtre_passe_bande(signal_brut)
        
        # 2. Lissage par moyenne mobile sur le signal filtré
        # lisse = self._moyenne_mobile(signal_filtre)
        
        lisse = signal_filtre  # On supprime le lissage car il est redondant avec le filtrage passe-bande
        
        mu = global_mu if global_mu is not None else np.mean(lisse)
        sigma = global_sigma if global_sigma is not None else np.std(lisse)
        
        # 🟢 NOUVEAU : On empêche le sigma de descendre sous 1e-3
        sigma_securise = max(sigma, 1e-3)
        return (lisse - mu) / sigma_securise

    def visualiser(self, signal_brut: np.ndarray, global_mu: float = None, global_sigma: float = None, t_array: np.ndarray = None, titre_sujet: str = "Respiratoire", sauvegarder: str = None, fenetres: list = None) -> None:
        """
        Trace et sauvegarde (optionnellement) la figure QC respiratoire à 3 panneaux.

        Montre brut vs traité, phases inspiration/expiration et fréquence respiratoire
        instantanée, puis libère la mémoire Matplotlib.

        Args:
            signal_brut (np.ndarray): Signal respiratoire brut 1D.
            global_mu (float, optional): Moyenne globale pour la normalisation QC.
            global_sigma (float, optional): Écart-type global pour la normalisation QC.
            t_array (np.ndarray, optional): Vecteur temporel en secondes.
            titre_sujet (str): Identifiant affiché dans le titre.
            sauvegarder (str, optional): Chemin du PNG à enregistrer.
            fenetres (list, optional): Fenêtres expérimentales à afficher.
        """
        # Prise en compte de la normalisation globale pour l'affichage QC
        signal_traite = self.pretraiter(signal_brut, global_mu=global_mu, global_sigma=global_sigma)
        t = t_array if t_array is not None else np.arange(len(signal_brut)) / self.fs
        signaux_nk, info_nk = nk.rsp_process(signal_traite, sampling_rate=self.fs)

        # Vers la ligne de création de la figure, modifier le titre :
        mode_zscore = "Global" if global_mu is not None else "Local"
        fig = plt.figure(figsize=(14, 9), facecolor="white")
        fig.suptitle(f"Signal Respiratoire — {titre_sujet} (Z-Score: {mode_zscore})", fontsize=13, fontweight="bold", y=0.98)
        gs = gridspec.GridSpec(3, 1, hspace=0.55, figure=fig)

        ax1 = fig.add_subplot(gs[0])
        ax1.plot(t[::10], signal_brut[::10], color=COULEURS["brut"], lw=0.8, alpha=0.6, label="Brut")
        ax1.plot(t[::10], signal_traite[::10], color=COULEURS["traite"], lw=1.1, label="Filtré")
        _style_ax(ax1, "① Signal brut vs signal traité", ylabel="Amplitude (u.a.)")
        _dessiner_fenetres_global(ax1, t, fenetres)

        ax2 = fig.add_subplot(gs[1])
        ax2.plot(t[::10], signal_traite[::10], color=COULEURS["traite"], lw=1.1)
        if "RSP_Phase" in signaux_nk.columns:
            phase = signaux_nk["RSP_Phase"].values
            ax2.fill_between(t[::10], signal_traite[::10].min(), signal_traite[::10].max(), where=(phase[::10] == 1), color=COULEURS["inspir"], alpha=0.18)
            ax2.fill_between(t[::10], signal_traite[::10].min(), signal_traite[::10].max(), where=(phase[::10] == 0), color=COULEURS["expir"], alpha=0.18)        
        _style_ax(ax2, "② Phases respiratoires détectées", ylabel="Amplitude (u.a.)")
        _dessiner_fenetres_global(ax2, t, fenetres)

        ax3 = fig.add_subplot(gs[2])
        if "RSP_Rate" in signaux_nk.columns:
            rsp_rate = signaux_nk["RSP_Rate"].values
            ax3.plot(t, signaux_nk["RSP_Rate"].values, color=COULEURS["traite"], lw=1.2, label="Fréq. respiratoire")
            mean_rate = np.nanmean(rsp_rate)
            ax3.axhline(mean_rate, color=COULEURS["peaks"], lw=1.0, linestyle="--", label=f"Moyenne = {mean_rate:.1f} cycles/min")
            ax3.legend(fontsize=8, loc="upper right")
        _style_ax(ax3, "③ Fréquence respiratoire instantanée", ylabel="Cycles / min")
        _dessiner_fenetres_global(ax3, t, fenetres)

        plt.tight_layout()
        if sauvegarder: fig.savefig(sauvegarder, dpi=150, bbox_inches="tight")
        
        # --- NETTOYAGE AGRESSIF DE LA RAM ---
        fig.clf()                # 1. Vide le contenu de la figure
        plt.close('all')         # 2. Force la fermeture de TOUTES les figures cachées
        import gc; gc.collect()  # 3. Demande à Windows de libérer la RAM immédiatement

    # 🟢 MODIFIÉ : Le signal reçu est DÉJÀ propre
    def extraire_features(self, signal_propre: np.ndarray, df_ecg: pd.DataFrame = None) -> dict:
        """
        Extrait les métriques respiratoires temporelles, de Poincaré, spectrales et de couplage.

        Corrige les pics/creux, calcule les bandes LF/HF (Welch), l'entropie spectrale et,
        si `df_ecg` est fourni et valide, le RSA et la cross-corrélation cardio-respiratoire.

        Args:
            signal_propre (np.ndarray): Signal respiratoire prétraité.
            df_ecg (pd.DataFrame, optional): DataFrame ECG contenant `ECG_Rate` pour le couplage.

        Returns:
            dict: Dictionnaire des caractéristiques respiratoires et cardio-respiratoires.
        """
        # 2. Détection des pics ET correction des anomalies de séquence (pics/creux)
        signaux_rsp, info_rsp = nk.rsp_peaks(signal_propre, sampling_rate=self.fs)
        info_rsp = nk.rsp_fixpeaks(info_rsp)
        
        # Reconstruction du DataFrame binaire signaux_rsp avec les pics/creux corrigés
        signaux_rsp = pd.DataFrame({
            "RSP_Peaks": np.zeros(len(signal_propre), dtype=int),
            "RSP_Troughs": np.zeros(len(signal_propre), dtype=int)
        })
        if len(info_rsp.get("RSP_Peaks", [])) > 0:
            signaux_rsp.loc[info_rsp["RSP_Peaks"], "RSP_Peaks"] = 1
        if len(info_rsp.get("RSP_Troughs", [])) > 0:
            signaux_rsp.loc[info_rsp["RSP_Troughs"], "RSP_Troughs"] = 1
        
        # 3. Calcul obligatoire de la phase (Inspiration / Expiration) sur les pics corrigés
        phase = nk.rsp_phase(signaux_rsp, desired_length=len(signal_propre))
        signaux_rsp = pd.concat([signaux_rsp, phase], axis=1)
        
        # 4. Calcul manuel de la Fréquence et de l'Amplitude
        rate = nk.rsp_rate(signal_propre, troughs=info_rsp, sampling_rate=self.fs)
        amp = nk.rsp_amplitude(signal_propre, info_rsp) 
        
        signaux_rsp["RSP_Rate"] = rate
        signaux_rsp["RSP_Amplitude"] = amp
        
        # 5. Extraction des métriques statistiques
        features_rsp = nk.rsp_analyze(signaux_rsp, sampling_rate=self.fs)
        features = {}
        
        for col in ["RSP_Rate_Mean", "RSP_Amplitude_Mean", "RSP_Phase_Duration_Inspiration", "RSP_Phase_Duration_Expiration", "RSP_Phase_Duration_Ratio"]:
            if col in features_rsp.columns: features[col] = float(features_rsp[col].iloc[0])
            
        # 1. Statistiques basiques sur le signal continu (toujours utiles pour la moyenne globale)
        if "RSP_Rate" in signaux_rsp.columns:
            rsp_rate_continu = signaux_rsp["RSP_Rate"].dropna().values
            features["RSP_Rate_Std"] = float(np.std(rsp_rate_continu))
            features["RSP_Rate_CV"] = float(np.std(rsp_rate_continu) / (np.mean(rsp_rate_continu) + 1e-8)) if np.mean(rsp_rate_continu) > 0 else 0.0
            
        # 2. Poincaré sur les durées Cycle par Cycle (Breath-to-Breath Intervals) nettoyées
        pics_respi = info_rsp.get("RSP_Peaks", [])
        if len(pics_respi) > 2:
            bbi_s = np.diff(pics_respi) / self.fs
            
            # Filtre physiologique (cycle entre 1.2s et 12s) + filtre IQR contre soupirs/apnées isolés
            bbi_valides = bbi_s[(bbi_s >= 1.2) & (bbi_s <= 12.0)]
            if len(bbi_valides) >= 4:
                q25, q75 = np.percentile(bbi_valides, [25, 75])
                iqr = q75 - q25
                bbi_propres = bbi_valides[(bbi_valides >= q25 - 1.5 * iqr) & (bbi_valides <= q75 + 1.5 * iqr)]
            else:
                bbi_propres = bbi_valides

            if len(bbi_propres) > 2:
                diff_bbi = np.diff(bbi_propres)
                sd1 = np.std(diff_bbi) / np.sqrt(2)
                var_bbi = np.var(bbi_propres)
                valeur_sous_racine = 2 * var_bbi - sd1**2
                sd2 = np.sqrt(valeur_sous_racine) if valeur_sous_racine > 0 else 0.0
                
                features["RSP_Poincare_SD1"] = float(sd1)
                features["RSP_Poincare_SD2"] = float(sd2)
                features["RSP_SD1SD2"] = float(sd2 / sd1) if sd1 > 0 else np.nan
            else:
                features["RSP_Poincare_SD1"] = np.nan
                features["RSP_Poincare_SD2"] = np.nan
                features["RSP_SD1SD2"] = np.nan
        else:
            features["RSP_Poincare_SD1"] = np.nan
            features["RSP_Poincare_SD2"] = np.nan
            features["RSP_SD1SD2"] = np.nan
                
        if "RSP_Amplitude" in signaux_rsp.columns:
            amp = signaux_rsp["RSP_Amplitude"].dropna().values
            features["RSP_Amplitude_Mean"] = float(np.mean(amp))
            features["RSP_Amplitude_Std"]  = float(np.std(amp))
            features["RSP_Volume_Proxy"]   = float(_trapezoid(np.abs(signal_propre)) / self.fs)
            
        # =====================================================================
        # 🟢 NOUVEAU : ANALYSE FRÉQUENTIELLE (SPECTRE RESPIRATOIRE)
        # =====================================================================
        try:
            # Calcul du spectre via la méthode de Welch
            # Fenêtre de 30s max pour avoir une bonne résolution fréquentielle
            nperseg = min(len(signal_propre), int(self.fs * 30.0))
            if nperseg > 0:
                freqs, psd = sp_signal.welch(signal_propre, fs=self.fs, nperseg=nperseg)
                
                # Définition des bandes respiratoires
                masque_lf = (freqs >= 0.05) & (freqs < 0.15)  # Respiration très lente (3 à 9 cycles/min)
                masque_hf = (freqs >= 0.15) & (freqs < 0.50)  # Respiration normale à rapide (9 à 30 cycles/min)
                masque_totale = (freqs >= 0.05) & (freqs < 0.50)
                
                # Puissance spectrale absolue (Aire sous la courbe)
                features["RSP_psd_LF"] = float(_trapezoid(psd[masque_lf], freqs[masque_lf])) if np.any(masque_lf) else 0.0
                features["RSP_psd_HF"] = float(_trapezoid(psd[masque_hf], freqs[masque_hf])) if np.any(masque_hf) else 0.0
                puissance_totale = float(_trapezoid(psd[masque_totale], freqs[masque_totale])) if np.any(masque_totale) else 0.0
                features["RSP_psd_TotalPower"] = puissance_totale
                
                # Puissance relative et Ratio (Balance lent/rapide)
                if puissance_totale > 0:
                    features["RSP_psd_LF_norm"] = float(features["RSP_psd_LF"] / puissance_totale)
                    features["RSP_psd_HF_norm"] = float(features["RSP_psd_HF"] / puissance_totale)
                    features["RSP_LFHF_ratio"]  = float(features["RSP_psd_LF"] / (features["RSP_psd_HF"] + 1e-8))
                else:
                    features["RSP_psd_LF_norm"] = 0.0
                    features["RSP_psd_HF_norm"] = 0.0
                    features["RSP_LFHF_ratio"]  = 0.0
                    
                # Fréquence dominante (Peak Frequency) : Le rythme "de fond" le plus fort
                if np.any(masque_totale):
                    idx_peak = np.argmax(psd[masque_totale])
                    features["RSP_Peak_Frequency"] = float(freqs[masque_totale][idx_peak])
                else:
                    features["RSP_Peak_Frequency"] = 0.0
                    
                # Entropie Spectrale : Évalue si la respiration est chaotique (entropie élevée) ou parfaitement métronomique (entropie faible)
                if np.any(masque_totale) and np.sum(psd[masque_totale]) > 0:
                    from scipy.stats import entropy
                    psd_norm = psd[masque_totale] / np.sum(psd[masque_totale])
                    features["RSP_Spectral_Entropy"] = float(entropy(psd_norm))
                else:
                    features["RSP_Spectral_Entropy"] = np.nan
        except Exception as e:
            print(f"      [Debug RSP Spectral] Échec du calcul : {e}")
            
        # --- NOUVEAU : VRAI CALCUL DU RSA (Sécurisé contre les zéros/NaN) ---
        if df_ecg is not None and not df_ecg.empty and "ECG_Rate" in df_ecg.columns:
            # On vérifie que le rythme cardiaque ne contient pas que des zéros ou des NaN aberrants
            taux_ecg = df_ecg["ECG_Rate"].values
            if np.nanstd(taux_ecg) > 0 and not np.all(taux_ecg == 0):
                try:
                    signaux_rsp["RSP_Clean"] = signal_propre
                    
                    # NeuroKit2 reçoit son DataFrame validé
                    rsa_result = nk.hrv_rsa(ecg_signals=df_ecg, rsp_signals=signaux_rsp, sampling_rate=self.fs)
                    
                    cibles_rsa = ["RSA_Gates_Mean", "RSA_P2T_Mean", "RSA_P2T_SD"]
                    
                    if isinstance(rsa_result, dict):
                        for cle in cibles_rsa:
                            if cle in rsa_result:
                                features[cle] = float(rsa_result[cle])
                    else: 
                        for cle in cibles_rsa:
                            if cle in rsa_result.columns:
                                features[cle] = float(rsa_result[cle].iloc[0])

                    rsp_rate_mean = features.get("RSP_Rate_Mean")
                    if rsp_rate_mean and rsp_rate_mean > 0:
                        for cle in ["RSA_Gates_Mean", "RSA_P2T_Mean"]:
                            if cle in features:
                                features[f"{cle}_Norm_RSPRate"] = float(features[cle] / rsp_rate_mean)
                                
                except Exception as e:
                    print(f"      [Debug RSA] Échec du calcul : {e}")

        # 🟢 NOUVEAU : Couplage cardio-respiratoire par cross-corrélation (Sécurisé)
        if df_ecg is not None and not df_ecg.empty and "ECG_Rate" in df_ecg.columns:
            taux_ecg = df_ecg["ECG_Rate"].values
            if np.nanstd(taux_ecg) > 0 and not np.all(taux_ecg == 0):
                try:
                    hr_instant = taux_ecg
                    n_commun = min(len(hr_instant), len(signal_propre))
                    hr_c = hr_instant[:n_commun] - np.mean(hr_instant[:n_commun])
                    rsp_c = signal_propre[:n_commun] - np.mean(signal_propre[:n_commun])

                    max_lag_ech = int(self.fs * 5.0)  # fenêtre de recherche : ±5 secondes
                    correlation = sp_signal.correlate(hr_c, rsp_c, mode="full")
                    lags = sp_signal.correlation_lags(len(hr_c), len(rsp_c), mode="full")
                    masque_lag = (lags >= -max_lag_ech) & (lags <= max_lag_ech)

                    if np.any(masque_lag):
                        idx_max = np.argmax(np.abs(correlation[masque_lag]))
                        denom = (np.std(hr_c) * np.std(rsp_c) * n_commun) + 1e-8
                        features["ECG_RSP_CrossCorr_Max"] = float(correlation[masque_lag][idx_max] / denom)
                        features["ECG_RSP_CrossCorr_LagS"] = float(lags[masque_lag][idx_max] / self.fs)
                except Exception as e:
                    print(f"      [Debug CrossCorr] Échec du calcul : {e}")

        features["RSP_Skewness"] = float(skew(signal_propre))
        features["RSP_Kurtosis"] = float(kurtosis(signal_propre))
        
        return features