# physiologie/fnirs.py
import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
import pywt
import neurokit2 as nk
import logging
import re
import matplotlib.pyplot as plt
from utils.viz_utils import COULEURS, _style_ax, _dessiner_fenetres_global

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

def extraire_paires_canaux_fnirs(colonnes) -> tuple[list[str], list[str], list[str]]:
    """
    Identifie et apparie strictement les colonnes HbO et HbR par leur identifiant de canal.

    Args:
        colonnes (Iterable[str]): Noms de colonnes disponibles dans le DataFrame.

    Returns:
        tuple[list[str], list[str], list[str]]: `(cols_hbo, cols_hbr, noms_courts)` alignés.
    """
    def _cle_canal(col_name: str, type_hb: str) -> str:
        s = re.sub(r'^(fnirs_|fNIRS_)', '', col_name)
        if type_hb == "hbo":
            s = re.sub(r'(_O2Hb|_HbO|O2Hb|HbO)', '', s, flags=re.IGNORECASE)
        else:
            s = re.sub(r'(_HHb|_HbR|HHb|HbR)', '', s, flags=re.IGNORECASE)
        return s.replace(")_", "").replace(")", "").strip(" _-")

    map_hbo, map_hbr = {}, {}
    for c in colonnes:
        if "fnirs" not in c.lower() or "event" in c.lower():
            continue
        if "O2Hb" in c or "HbO" in c:
            map_hbo[_cle_canal(c, "hbo")] = c
        elif "HHb" in c or "HbR" in c:
            map_hbr[_cle_canal(c, "hbr")] = c

    cles_communes = [k for k in map_hbo.keys() if k in map_hbr]
    if len(cles_communes) != len(map_hbo) or len(cles_communes) != len(map_hbr):
        logging.warning(f"Appariement fNIRS asymétrique : {len(map_hbo)} HbO vs {len(map_hbr)} HbR -> {len(cles_communes)} paires retenues.")

    cols_hbo = [map_hbo[k] for k in cles_communes]
    cols_hbr = [map_hbr[k] for k in cles_communes]
    
    return cols_hbo, cols_hbr, cles_communes

class TraitementfNIRS:
    """Gère le filtrage optique, la correction des artefacts de mouvement et la connectivité spatiale de la fNIRS."""
    def __init__(self, fs: float = 250.0, n_canaux: int = None):
        """
        Initialise le processeur fNIRS.

        Args:
            fs (float): Fréquence d'échantillonnage en Hz (défaut : 250.0).
            n_canaux (int, optional): Nombre de canaux attendu.
        """
        self.fs = fs
        self.n_canaux = n_canaux
        
    def _debruitage_ondelette_fnirs(self, data: np.ndarray, ondelette: str = 'db5') -> np.ndarray:
        """
        Atténue les sauts de ligne de base par mise à zéro des coefficients IQR aberrants.

        Args:
            data (np.ndarray): Matrice fNIRS de forme `(n_canaux, n_echantillons)`.
            ondelette (str): Ondelette PyWavelets utilisée (défaut : 'db5').

        Returns:
            np.ndarray: Matrice fNIRS corrigée des sauts mécaniques.
        """
        data_corrige = np.zeros_like(data)
        for ch in range(data.shape[0]):
            sig = data[ch]
            # Décomposition
            coeffs = pywt.wavedec(sig, ondelette)
            
            # Seuillage basé sur l'IQR pour effacer l'empreinte des sauts mécaniques
            coeffs_seuilles = [coeffs[0]] # On garde l'approximation globale
            for detail in coeffs[1:]:
                q75, q25 = np.percentile(detail, [75, 25])
                iqr = q75 - q25
                seuil = q75 + 1.5 * iqr
                seuil_bas = q25 - 1.5 * iqr
                
                # Mise à zéro des coefficients aberrants (les sauts)
                detail_propre = np.where((detail > seuil) | (detail < seuil_bas), 0.0, detail)
                coeffs_seuilles.append(detail_propre)
                
            # Reconstruction
            sig_reconstruit = pywt.waverec(coeffs_seuilles, ondelette)
            data_corrige[ch] = sig_reconstruit[:len(sig)]
            
        return data_corrige

    def _filtre_passe_bande(self, data: np.ndarray, lowcut: float = 0.01, highcut: float = 0.5) -> np.ndarray:
        """
        Applique un filtre passe-bande Butterworth (passe-haut + passe-bas) canal par canal.

        Args:
            data (np.ndarray): Matrice fNIRS de forme `(n_canaux, n_echantillons)`.
            lowcut (float): Coupure basse en Hz (défaut : 0.01).
            highcut (float): Coupure haute en Hz (défaut : 0.5).

        Returns:
            np.ndarray: Signaux fNIRS filtrés.
        """
        nyq = self.fs / 2.0
        sos_hp = sp_signal.butter(4, lowcut / nyq, btype="high", output="sos")
        sos_lp = sp_signal.butter(3, highcut / nyq, btype="low", output="sos")
        result = np.zeros_like(data)
        for i in range(data.shape[0]):
            sig_valide = np.nan_to_num(data[i], nan=np.nanmedian(data[i]))
            sig_hp = sp_signal.sosfiltfilt(sos_hp, sig_valide)
            result[i] = sp_signal.sosfiltfilt(sos_lp, sig_hp)
        return result
    
    def _filtre_passe_bas(self, data: np.ndarray, highcut: float = 0.5) -> np.ndarray:
        """
        Applique un filtre passe-bas Butterworth canal par canal après remplacement des NaN.

        Args:
            data (np.ndarray): Matrice fNIRS de forme `(n_canaux, n_echantillons)`.
            highcut (float): Fréquence de coupure haute en Hz (défaut : 0.5).

        Returns:
            np.ndarray: Signaux fNIRS filtrés passe-bas.
        """
        nyq = self.fs / 2.0
        sos_lp = sp_signal.butter(3, highcut / nyq, btype="low", output="sos")
        result = np.zeros_like(data)
        for i in range(data.shape[0]):
            sig_valide = np.nan_to_num(data[i], nan=np.nanmedian(data[i]))
            result[i] = sp_signal.sosfiltfilt(sos_lp, sig_valide)
        return result

    @staticmethod
    def _segments_contigus(masque: np.ndarray) -> list:
        """
        Convertit un masque booléen 1D en liste d'intervalles contigus `(debut, fin)`.

        Args:
            masque (np.ndarray): Masque booléen 1D.

        Returns:
            list[tuple[int, int]]: Bornes semi-ouvertes des segments `True`.
        """
        idx = np.where(masque)[0]
        if len(idx) == 0: return []
        ruptures = np.where(np.diff(idx) > 1)[0]
        debuts = np.insert(idx[ruptures + 1], 0, idx[0])
        fins = np.append(idx[ruptures], idx[-1]) + 1
        return list(zip(debuts, fins))

    def _corriger_artefacts(self, data: np.ndarray, seuil_std: float = 5.0, duree_max_artefact_sec: float = 2.0) -> tuple:
        """
        Détecte et corrige les artefacts de mouvement par variance glissante et sauts d'amplitude.

        Interpole par spline cubique les artefacts courts (<= `duree_max_artefact_sec`) et marque
        les segments plus longs pour rejet ultérieur.

        Args:
            data (np.ndarray): Matrice fNIRS de forme `(n_canaux, n_echantillons)`.
            seuil_std (float): Multiplicateur d'écart-type global définissant le seuil.
            duree_max_artefact_sec (float): Durée maximale interpolée avant rejet.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: `(data_corrige, masque_interpolation, masque_rejet)`.
        """
        from scipy.interpolate import CubicSpline

        duree_max_artefact_samples = int(duree_max_artefact_sec * self.fs)
        data_corrige = data.copy()
        
        masque_interpolation = np.zeros_like(data, dtype=bool)
        masque_rejet = np.zeros_like(data, dtype=bool) 
        
        # Fenêtre glissante pour le calcul de variance (1 seconde par défaut en fNIRS)
        window_size = int(self.fs * 1.0)

        for ch in range(data.shape[0]):
            sig = data[ch].copy()
            
            # 1. Évaluation de la Déviation Standard (High-Variance) sur fenêtre glissante
            sig_series = pd.Series(sig)
            rolling_std = sig_series.rolling(window=window_size, center=True).std().fillna(0).values
            
            # 2. Évaluation des changements abrupts d'Amplitude
            amplitude_change = np.zeros_like(sig)
            amplitude_change[1:] = np.abs(np.diff(sig))
            
            # 3. Seuils proportionnels ("exceeding predefined thresholds")
            # Le seuil de 5 unités est ici converti en 5 écarts-types globaux pour s'adapter à l'échelle du capteur
            std_global = np.std(sig)
            threshold = seuil_std * std_global
            
            # 4. Identification (Variance OU Amplitude excédant le seuil)
            masque_artefact = (rolling_std > threshold) | (amplitude_change > threshold)

            if not masque_artefact.any(): continue

            # Regroupement en segments continus
            segments = self._segments_contigus(masque_artefact)
            masque_a_corriger = np.zeros_like(masque_artefact)
            
            for debut, fin in segments:
                # Élargissement léger de la zone d'artefact pour assurer une bonne accroche de la spline (Recommandation Scholkmann)
                debut = max(0, debut - int(self.fs * 0.5))
                fin = min(len(sig), fin + int(self.fs * 0.5))
                
                if (fin - debut) <= duree_max_artefact_samples:
                    masque_a_corriger[debut:fin] = True
                else:
                    # MARQUAGE POUR REJET (si l'artefact excède la durée max tolérée)
                    masque_rejet[ch, debut:fin] = True 

            # Tout segment non sain (qu'il soit à corriger OU à rejeter) doit être interpolé 
            # dans data_corrige AVANT le filtre Butterworth pour éviter la contamination (ringing) 
            # des échantillons voisins sains. Les zones masque_rejet seront remises à NaN après filtrage.
            masque_tous_artefacts = masque_a_corriger | masque_rejet[ch]
            if not masque_tous_artefacts.any():
                continue

            masque_interpolation[ch] = masque_a_corriger
            idx_ok = np.where(~masque_tous_artefacts)[0]
            idx_a_remplacer = np.where(masque_tous_artefacts)[0]

            if len(idx_ok) > 3:
                # 1. Spline cubique sur les petits artefacts (<= 2s)
                if masque_a_corriger.any():
                    idx_court = np.where(masque_a_corriger)[0]
                    cs = CubicSpline(idx_ok, sig[idx_ok], extrapolate=False)
                    val_court = cs(idx_court)
                    hb = np.isnan(val_court)
                    if hb.any():
                        val_court[hb] = np.interp(idx_court[hb], idx_ok, sig[idx_ok])
                    data_corrige[ch, idx_court] = val_court
                # 2. Interpolation linéaire droite sur les zones rejetées (> 2s) pour stabiliser Butterworth
                if masque_rejet[ch].any():
                    idx_rej = np.where(masque_rejet[ch])[0]
                    data_corrige[ch, idx_rej] = np.interp(idx_rej, idx_ok, sig[idx_ok])
            elif len(idx_ok) > 0:
                data_corrige[ch, idx_a_remplacer] = np.interp(idx_a_remplacer, idx_ok, sig[idx_ok])
            else:
                logging.warning(f"_corriger_artefacts: canal {ch} sans point sain -> canal entièrement rejeté.")
                masque_rejet[ch, :] = True
                masque_interpolation[ch] = False
                data_corrige[ch, :] = 0.0

        return data_corrige, masque_interpolation, masque_rejet

    def visualiser(self, data_hbo: np.ndarray, data_hbr: np.ndarray, t_array: np.ndarray = None, noms_canaux: list = None, canaux_a_afficher: list = None, titre_sujet: str = "fNIRS", sauvegarder: str = None, fenetres: list = None, type_filtre: str = "passe_bande", seuil_std: float = 5.0) -> None:
        """
        Produit une figure QC comparant HbO/HbR bruts et prétraités pour une sélection de canaux.

        Args:
            data_hbo (np.ndarray): Matrice HbO brute `(n_canaux, n_echantillons)`.
            data_hbr (np.ndarray): Matrice HbR brute `(n_canaux, n_echantillons)`.
            t_array (np.ndarray, optional): Axe temporel en secondes.
            noms_canaux (list, optional): Noms courts des canaux.
            canaux_a_afficher (list, optional): Sous-ensemble de noms de canaux à tracer.
            titre_sujet (str): Identifiant du sujet pour le titre.
            sauvegarder (str, optional): Chemin de sauvegarde PNG.
            fenetres (list, optional): Fenêtres expérimentales à superposer.
            type_filtre (str): `"passe_bande"` ou `"passe_bas"`.
            seuil_std (float): Seuil de détection d'artefacts transmis à `_corriger_artefacts`.
        """
        n_ch = data_hbo.shape[0]
        if noms_canaux is None: noms_canaux = [f"CH{i+1:02d}" for i in range(n_ch)]
        if canaux_a_afficher is None: idx_affich = list(range(min(4, n_ch)))
        else: idx_affich = [noms_canaux.index(c) for c in canaux_a_afficher if c in noms_canaux]

        n_affich = len(idx_affich)
        if n_affich == 0: return

        # 1. ÉTAPE ONDELETTE
        hbo_wav = self._debruitage_ondelette_fnirs(data_hbo, ondelette='db5')
        hbr_wav = self._debruitage_ondelette_fnirs(data_hbr, ondelette='db5')

        # 2. ÉTAPE CORRECTION D'ARTEFACTS HAUTE-VARIANCE
        hbo_clean, _, reject_hbo = self._corriger_artefacts(hbo_wav, seuil_std=seuil_std)
        hbr_clean, _, reject_hbr = self._corriger_artefacts(hbr_wav, seuil_std=seuil_std)

        # 3. ÉTAPE FILTRAGE
        if type_filtre == "passe_bas":
            hbo_filt = self._filtre_passe_bas(hbo_clean)
            hbr_filt = self._filtre_passe_bas(hbr_clean)
        else:
            hbo_filt = self._filtre_passe_bande(hbo_clean)
            hbr_filt = self._filtre_passe_bande(hbr_clean)
            
        # 4. APPLICATION DU REJET POUR LA VISUALISATION
        hbo_filt[reject_hbo] = np.nan
        hbr_filt[reject_hbr] = np.nan
        
        n_pts = data_hbo.shape[1]
        t = t_array if t_array is not None else np.arange(n_pts) / self.fs

        fig, axes = plt.subplots(n_affich, 2, figsize=(15, 3.2 * n_affich), facecolor="white", squeeze=False)
        fig.suptitle(f"fNIRS — {titre_sujet} (Pipeline: db5 + Spline Haute-Variance + {type_filtre})", fontsize=13, fontweight="bold", y=1.01)
        
        for row, ch_idx in enumerate(idx_affich):
            nom = noms_canaux[ch_idx]
            ax_brut = axes[row, 0]
            ax_brut.plot(t[::5], data_hbo[ch_idx][::5], color=COULEURS["hbo"], lw=0.9, alpha=0.85, label="HbO brut")
            ax_brut.plot(t[::5], data_hbr[ch_idx][::5], color=COULEURS["hbr"], lw=0.9, alpha=0.85, label="HbR brut")
            _style_ax(ax_brut, f"{nom} — Brut", ylabel="Conc. (µmol/L)")
            _dessiner_fenetres_global(ax_brut, t, fenetres)

            ax_tr = axes[row, 1]
            ax_tr.plot(t[::5], hbo_filt[ch_idx][::5], color=COULEURS["hbo"], lw=1.1, label="HbO traité")
            ax_tr.plot(t[::5], hbr_filt[ch_idx][::5], color=COULEURS["hbr"], lw=1.1, label="HbR traité")
            
            # Optionnel : Afficher Hbt si les deux signaux ne sont pas NaN
            hbt = hbo_filt[ch_idx] + hbr_filt[ch_idx]
            ax_tr.plot(t[::5], hbt[::5], color=COULEURS["hbt"], lw=0.8, linestyle="--", alpha=0.7)
            
            _style_ax(ax_tr, f"{nom} — Traité (Trous = Rejets)", ylabel="Conc. (µmol/L)")
            _dessiner_fenetres_global(ax_tr, t, fenetres)

        plt.tight_layout()
        if sauvegarder: fig.savefig(sauvegarder, dpi=150, bbox_inches="tight")
        
        fig.clf()                
        plt.close('all')         
        import gc; gc.collect()
    
    def extraire_features_epoch(self, data_canal: np.ndarray) -> dict:
        """
        Extrait les descripteurs statistiques, temporels, spectraux et d'entropie d'un canal.

        Gère les valeurs `NaN` (rejets) pour les statistiques et la pente, et n'exige un signal
        continu suffisant que pour Welch, Hjorth, Sample Entropy et le comptage de pics.

        Args:
            data_canal (np.ndarray): Signal 1D d'un canal fNIRS (pouvant contenir des `NaN`).

        Returns:
            dict: Dictionnaire des caractéristiques `HbO_*` pour l'époque.
        """
        features = {}
        masque_valide = ~np.isnan(data_canal)
        data_valide = data_canal[masque_valide]
        n_total = len(data_canal)
        n_valide = len(data_valide)
        if n_valide < 10:
            return features

        # 1. Statistiques de distribution (insensibles à l'ordre temporel)
        features["HbO_mean"] = float(np.mean(data_valide))
        features["HbO_std"] = float(np.std(data_valide))
        features["HbO_CV"] = float(np.clip(features["HbO_std"] / (abs(features["HbO_mean"]) + 1e-8), -100.0, 100.0))
        features["HbO_skewness"] = float(skew(data_valide))
        features["HbO_kurtosis"] = float(kurtosis(data_valide))
        features["HbO_ptp"] = float(np.ptp(data_valide))
        features["HbO_polarity_ratio"] = float(np.clip(np.max(data_valide) / (abs(np.min(data_valide)) + 1e-8), -100.0, 100.0))

        # 2. Pente et AUC sur le VRAI axe temporel (sans compression des trous NaN)
        t_complet = np.arange(n_total) / self.fs
        t_valide = t_complet[masque_valide]
        if len(t_valide) >= 2 and (t_valide[-1] - t_valide[0]) > 1e-8:
            features["HbO_slope"] = float(np.polyfit(t_valide, data_valide, 1)[0])
            duree_s = float(t_valide[-1] - t_valide[0])
            features["HbO_AUC_Norm"] = float(_trapezoid(data_valide, t_valide) / duree_s)
        else:
            features["HbO_slope"] = 0.0
            features["HbO_AUC_Norm"] = float(features["HbO_mean"])

        # 3. Spectre (Welch), Hjorth, Sample Entropy et Pics :
        # Exigent au moins 50% de signal sain ET un échantillonnage régulier sans discontinuité.
        if n_valide > (n_total / 2):
            # Recherche du plus long segment contigu sans NaN
            segments_sains = self._segments_contigus(masque_valide)
            if segments_sains:
                deb_max, fin_max = max(segments_sains, key=lambda seg: seg[1] - seg[0])
                seg_contigu = data_canal[deb_max:fin_max]
            else:
                seg_contigu = np.array([])

            # Si le plus long segment contigu couvre au moins 50% de la fenêtre, on l'utilise pur ;
            # sinon on interpole linéairement les trous internes pour éviter tout saut de recollement.
            if len(seg_contigu) >= (n_total // 2):
                sig_continu = seg_contigu
            else:
                idx_all = np.arange(n_total)
                idx_ok = np.where(masque_valide)[0]
                # On restreint entre le 1er et le dernier point valide (pas de plateau plat aux bords)
                idx_interne = idx_all[idx_ok[0]:idx_ok[-1] + 1]
                sig_continu = np.interp(idx_interne, idx_ok, data_valide)

            n_cont = len(sig_continu)
            if n_cont >= 10:
                freqs, psd = sp_signal.welch(sig_continu, fs=self.fs, nperseg=n_cont)
                masque_lf = (freqs >= 0.01) & (freqs < 0.1)
                masque_hf = (freqs >= 0.1)  & (freqs < 0.5)
                features["HbO_psd_LF"] = float(_trapezoid(psd[masque_lf], freqs[masque_lf])) if np.any(masque_lf) else 0.0
                features["HbO_psd_HF"] = float(_trapezoid(psd[masque_hf], freqs[masque_hf])) if np.any(masque_hf) else 0.0

                if len(psd) > 0:
                    cum_power = np.cumsum(psd)
                    total_power = cum_power[-1]
                    if total_power > 0:
                        sef_90_idx = np.where(cum_power >= 0.90 * total_power)[0]
                        features["HbO_SEF_90"] = float(freqs[sef_90_idx[0]] if len(sef_90_idx) > 0 else 0.0)

                dy = np.diff(sig_continu)
                ddy = np.diff(dy)
                var_y = np.var(sig_continu)
                var_dy = np.var(dy)
                var_ddy = np.var(ddy)
                features["HbO_Hjorth_Activity"] = float(var_y)
                mobility = np.sqrt(var_dy / var_y) if var_y > 0 else 0.0
                features["HbO_Hjorth_Mobility"] = float(mobility)
                features["HbO_Hjorth_Complexity"] = float(np.sqrt(var_ddy / var_dy) / mobility) if (var_dy > 0 and mobility > 0) else 0.0

                facteur_downsample = max(1, int(self.fs / 10.0))
                data_canal_ds = sig_continu[::facteur_downsample]
                try:
                    sampen = nk.entropy_sample(data_canal_ds)
                    features["HbO_Sample_Entropy"] = float(sampen[0] if isinstance(sampen, tuple) else sampen)
                except Exception:
                    features["HbO_Sample_Entropy"] = np.nan

                peaks, _ = sp_signal.find_peaks(sig_continu, distance=int(self.fs))
                # Normalisation du nombre de pics au prorata de la durée si calculé sur un sous-segment
                facteur_duree = n_total / float(n_cont)
                features["HbO_Num_Peaks"] = float(len(peaks) * facteur_duree)

        return features

    def extraire_features(self, hbo_corr: np.ndarray, hbr_corr: np.ndarray, noms_canaux: list = None, 
                            mask_hbo: np.ndarray = None, mask_hbr: np.ndarray = None, 
                            reject_hbo: np.ndarray = None, reject_hbr: np.ndarray = None) -> dict:      
        """
        Calcule la connectivité spatiale (HbO/HbR), les features par canal et la qualité globale.

        Inclut corrélation de Pearson, cohérence spectrale (globale, paires et hémisphères si >= 8
        canaux), métriques d'époque sur HbO/HbR/HbT/HbDiff et ratios d'interpolation/rejet.

        Args:
            hbo_corr (np.ndarray): Matrice HbO prétraitée `(n_canaux, n_echantillons)`.
            hbr_corr (np.ndarray): Matrice HbR prétraitée `(n_canaux, n_echantillons)`.
            noms_canaux (list, optional): Noms des canaux.
            mask_hbo (np.ndarray, optional): Masque d'interpolation HbO.
            mask_hbr (np.ndarray, optional): Masque d'interpolation HbR.
            reject_hbo (np.ndarray, optional): Masque de rejet HbO.
            reject_hbr (np.ndarray, optional): Masque de rejet HbR.

        Returns:
            dict: Dictionnaire consolidé des caractéristiques fNIRS.
        """ 
        n_ch = hbo_corr.shape[0] 
        if noms_canaux is None:
            noms_canaux = [f"CH{i+1:02d}" for i in range(n_ch)] 
            
        hbt_corr = hbo_corr + hbr_corr
        hbdiff_corr = hbo_corr - hbr_corr 

        all_features = {}

        def _moyenne_sans_nan(arr: np.ndarray) -> float:
            """Calcule la moyenne en ignorant les NaN, ou renvoie np.nan si tout est NaN."""
            valides = arr[~np.isnan(arr)]
            return float(np.mean(valides)) if valides.size > 0 else np.nan

        def _corr_et_coh_paire(sig_i: np.ndarray, sig_j: np.ndarray, pas_ds: int, fs_ds: float) -> tuple[float, float]:
            """Calcule la corrélation de Pearson et la cohérence de Welch sur une paire de canaux avec gestion des NaN."""
            # 1. Corrélation de Pearson sur les points simultanément valides
            valides_ij = (~np.isnan(sig_i)) & (~np.isnan(sig_j))
            corr_val = np.nan
            if np.sum(valides_ij) >= 10:
                xi = sig_i[valides_ij]
                xj = sig_j[valides_ij]
                if np.std(xi) > 1e-12 and np.std(xj) > 1e-12:
                    corr_val = float(np.corrcoef(xi, xj)[0, 1])

            # 2. Cohérence spectrale sur les signaux sous-échantillonnés (~10 Hz)
            coh_val = np.nan
            xi_ds = sig_i[::pas_ds]
            xj_ds = sig_j[::pas_ds]
            valides_ds = (~np.isnan(xi_ds)) & (~np.isnan(xj_ds))
            n_total_ds = len(xi_ds)
            n_val_ds = int(np.sum(valides_ds))

            # Exige au moins 50% de points sains communs et au moins 10 points à 10 Hz
            if n_total_ds > 0 and (n_val_ds / n_total_ds) >= 0.5 and n_val_ds >= 10:
                idx_ok = np.where(valides_ds)[0]
                # Restriction entre le premier et le dernier point valide (évite les plateaux constants aux bords)
                idx_interne = np.arange(idx_ok[0], idx_ok[-1] + 1)
                if len(idx_interne) >= 10:
                    xi_cont = np.interp(idx_interne, idx_ok, xi_ds[idx_ok])
                    xj_cont = np.interp(idx_interne, idx_ok, xj_ds[idx_ok])
                    if np.std(xi_cont) > 1e-12 and np.std(xj_cont) > 1e-12:
                        nperseg_val = min(int(100 * fs_ds), len(xi_cont))
                        _, Cxy = sp_signal.coherence(xi_cont, xj_cont, fs=fs_ds, nperseg=nperseg_val)
                        coh_val = _moyenne_sans_nan(Cxy)

            return corr_val, coh_val
        
        # =====================================================================
        # 1. CONNECTIVITÉ SPATIALE (Corrélation Temporelle & Cohérence Spectrale)
        # =====================================================================
        if n_ch > 1:
            corr_hbo = np.full((n_ch, n_ch), np.nan, dtype=float)
            corr_hbr = np.full((n_ch, n_ch), np.nan, dtype=float)
            coh_hbo  = np.full((n_ch, n_ch), np.nan, dtype=float)
            coh_hbr  = np.full((n_ch, n_ch), np.nan, dtype=float)
            np.fill_diagonal(corr_hbo, 1.0)
            np.fill_diagonal(corr_hbr, 1.0)
            np.fill_diagonal(coh_hbo, 1.0)
            np.fill_diagonal(coh_hbr, 1.0)
            
            pas_ds = max(1, int(self.fs / 10.0))  # Sous-échantillonnage à ~10 Hz
            fs_ds = self.fs / pas_ds

            # Calcul robuste paire par paire (insensible aux NaN isolés d'un canal)
            for i in range(n_ch):
                for j in range(i + 1, n_ch):
                    c_hbo, k_hbo = _corr_et_coh_paire(hbo_corr[i], hbo_corr[j], pas_ds, fs_ds)
                    c_hbr, k_hbr = _corr_et_coh_paire(hbr_corr[i], hbr_corr[j], pas_ds, fs_ds)
                    
                    corr_hbo[i, j] = corr_hbo[j, i] = c_hbo
                    coh_hbo[i, j]  = coh_hbo[j, i]  = k_hbo
                    corr_hbr[i, j] = corr_hbr[j, i] = c_hbr
                    coh_hbr[i, j]  = coh_hbr[j, i]  = k_hbr

            # Extraction du triangle supérieur (sans la diagonale) pour les moyennes globales
            idx_triu = np.triu_indices_from(corr_hbo, k=1) 
            
            # --- CONNECTIVITÉ GLOBALE (avec nanmean) ---
            all_features["fNIRS_Global_HbO_Corr_Mean"] = _moyenne_sans_nan(corr_hbo[idx_triu])
            all_features["fNIRS_Global_HbR_Corr_Mean"] = _moyenne_sans_nan(corr_hbr[idx_triu])
            all_features["fNIRS_Global_HbO_Coh_Mean"]  = _moyenne_sans_nan(coh_hbo[idx_triu])
            all_features["fNIRS_Global_HbR_Coh_Mean"]  = _moyenne_sans_nan(coh_hbr[idx_triu])
            
            # --- CONNECTIVITÉ CANAL PAR CANAL (2 à 2) ---
            for i in range(n_ch):
                for j in range(i + 1, n_ch):
                    ch_i, ch_j = noms_canaux[i], noms_canaux[j]
                    all_features[f"fNIRS_HbO_Corr_{ch_i}_vs_{ch_j}"] = float(corr_hbo[i, j])
                    all_features[f"fNIRS_HbO_Coh_{ch_i}_vs_{ch_j}"]  = float(coh_hbo[i, j])
                    all_features[f"fNIRS_HbR_Corr_{ch_i}_vs_{ch_j}"] = float(corr_hbr[i, j])
                    all_features[f"fNIRS_HbR_Coh_{ch_i}_vs_{ch_j}"]  = float(coh_hbr[i, j])

            # --- CONNECTIVITÉ HÉMISPHÉRIQUE (avec nanmean) ---
            if n_ch >= 8:
                idx_droite = [0, 1, 2, 3]
                idx_gauche = [4, 5, 6, 7]
                
                # 1. Intra-Hémisphère Droit
                corr_droite_hbo = corr_hbo[np.ix_(idx_droite, idx_droite)]
                corr_droite_hbr = corr_hbr[np.ix_(idx_droite, idx_droite)]
                coh_droite_hbo  = coh_hbo[np.ix_(idx_droite, idx_droite)]
                coh_droite_hbr  = coh_hbr[np.ix_(idx_droite, idx_droite)]
                triu_d = np.triu_indices_from(corr_droite_hbo, k=1)
                
                all_features["fNIRS_Hemisphere_Droit_HbO_Corr_Mean"] = _moyenne_sans_nan(corr_droite_hbo[triu_d])
                all_features["fNIRS_Hemisphere_Droit_HbR_Corr_Mean"] = _moyenne_sans_nan(corr_droite_hbr[triu_d])
                all_features["fNIRS_Hemisphere_Droit_HbO_Coh_Mean"]  = _moyenne_sans_nan(coh_droite_hbo[triu_d])
                all_features["fNIRS_Hemisphere_Droit_HbR_Coh_Mean"]  = _moyenne_sans_nan(coh_droite_hbr[triu_d])
                
                # 2. Intra-Hémisphère Gauche
                corr_gauche_hbo = corr_hbo[np.ix_(idx_gauche, idx_gauche)]
                corr_gauche_hbr = corr_hbr[np.ix_(idx_gauche, idx_gauche)]
                coh_gauche_hbo  = coh_hbo[np.ix_(idx_gauche, idx_gauche)]
                coh_gauche_hbr  = coh_hbr[np.ix_(idx_gauche, idx_gauche)]
                triu_g = np.triu_indices_from(corr_gauche_hbo, k=1)
                
                all_features["fNIRS_Hemisphere_Gauche_HbO_Corr_Mean"] = _moyenne_sans_nan(corr_gauche_hbo[triu_g])
                all_features["fNIRS_Hemisphere_Gauche_HbR_Corr_Mean"] = _moyenne_sans_nan(corr_gauche_hbr[triu_g])
                all_features["fNIRS_Hemisphere_Gauche_HbO_Coh_Mean"]  = _moyenne_sans_nan(coh_gauche_hbo[triu_g])
                all_features["fNIRS_Hemisphere_Gauche_HbR_Coh_Mean"]  = _moyenne_sans_nan(coh_gauche_hbr[triu_g])
                
                # 3. Inter-Hémisphères (Droit vs Gauche)
                corr_inter_hbo = corr_hbo[np.ix_(idx_droite, idx_gauche)]
                corr_inter_hbr = corr_hbr[np.ix_(idx_droite, idx_gauche)]
                coh_inter_hbo  = coh_hbo[np.ix_(idx_droite, idx_gauche)]
                coh_inter_hbr  = coh_hbr[np.ix_(idx_droite, idx_gauche)]
                
                all_features["fNIRS_Inter_Hemispheres_HbO_Corr_Mean"] = _moyenne_sans_nan(corr_inter_hbo)
                all_features["fNIRS_Inter_Hemispheres_HbR_Corr_Mean"] = _moyenne_sans_nan(corr_inter_hbr)
                all_features["fNIRS_Inter_Hemispheres_HbO_Coh_Mean"]  = _moyenne_sans_nan(coh_inter_hbo)
                all_features["fNIRS_Inter_Hemispheres_HbR_Coh_Mean"]  = _moyenne_sans_nan(coh_inter_hbr)

        # =====================================================================
        # 2. EXTRACTION CLASSIQUE PAR CANAL (Entropie, Statistiques, Pente)
        # =====================================================================
        for ch_idx, nom in enumerate(noms_canaux): 
            signaux_robustes = [("HbO", hbo_corr), ("HbR", hbr_corr), ("HbT", hbt_corr), ("HbDiff", hbdiff_corr)]
            for sig_nom, sig_data in signaux_robustes:
                feats = self.extraire_features_epoch(sig_data[ch_idx]) 
                for k, v in feats.items(): 
                    all_features[f"fNIRS_{nom}_{k.replace('HbO_', f'{sig_nom}_')}"] = v 
            
            # Gestion des ratios d'artefacts
            if mask_hbo is not None:
                all_features[f"fNIRS_{nom}_HbO_Interpolation_Ratio"] = float(np.mean(mask_hbo[ch_idx]))
            if reject_hbo is not None:
                all_features[f"fNIRS_{nom}_HbO_Rejection_Ratio"] = float(np.mean(reject_hbo[ch_idx]))
            if mask_hbr is not None:
                all_features[f"fNIRS_{nom}_HbR_Interpolation_Ratio"] = float(np.mean(mask_hbr[ch_idx]))
            if reject_hbr is not None:
                all_features[f"fNIRS_{nom}_HbR_Rejection_Ratio"] = float(np.mean(reject_hbr[ch_idx]))

        # Score global de qualité fNIRS
        if mask_hbo is not None and mask_hbr is not None:
            rej_o = reject_hbo.astype(bool) if reject_hbo is not None else np.isnan(hbo_corr)
            rej_r = reject_hbr.astype(bool) if reject_hbr is not None else np.isnan(hbr_corr)
            bad_hbo = mask_hbo.astype(bool) | rej_o | np.isnan(hbo_corr)
            bad_hbr = mask_hbr.astype(bool) | rej_r | np.isnan(hbr_corr)
            all_features["fNIRS_Quality_Score_Global"] = float(1.0 - np.mean(np.concatenate([bad_hbo.ravel(), bad_hbr.ravel()])))
                    
        return all_features