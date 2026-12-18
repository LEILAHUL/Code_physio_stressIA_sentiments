"""
MOTEUR 3 — ANALYSE DES CARACTÉRISTIQUES FORTEMENT CORRÉLÉES (|r| > 0.85)
========================================================================
Inspecte l'ensemble des jeux de données contenus dans le fichier ZIP afin
d'identifier les caractéristiques redondantes répondant au critère de suppression
de `supprimer_features_fortement_correlees` (seuil = 0.85).

Exécution autonome :
    python moteur_correlations_features.py
"""

import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config_et_chargement import (
    DATASET_ZIP_PATH,
    OUTPUT_ROOT,
    SEUIL_CORR_REDONDANCE,
    categoriser_feature,
    configurer_style_graphiques,
    sauvegarder_excel_atomique,
)

# Colonnes non-features à exclure automatiquement lors de la lecture des datasets
PREFIXES_META_EXCLUS = (
    "score_", "target", "label", "classe", "y_", "participant", "sujet",
    "subject", "bloc", "block", "fenetre", "window", "timestamp", "time",
    "groupe", "group", "unnamed", "index", "id",
)


def supprimer_features_fortement_correlees(X_train: pd.DataFrame, features_triees: list[str], seuil: float = 0.85):
    """
    Votre fonction exacte : supprime les features redondantes (|r| > seuil)
    en conservant toujours la première dans l'ordre de `features_triees`.
    """
    X_train_reduit = X_train[features_triees]
    corr_matrix = X_train_reduit.corr().abs()
    corr_vals = corr_matrix.values
    cols_a_supprimer = set()

    for i in range(len(features_triees)):
        if features_triees[i] in cols_a_supprimer:
            continue
        for j in range(i + 1, len(features_triees)):
            if features_triees[j] in cols_a_supprimer:
                continue
            corr = corr_vals[i, j]
            if not np.isnan(corr) and corr > seuil:
                cols_a_supprimer.add(features_triees[j])

    return [c for c in features_triees if c not in cols_a_supprimer], cols_a_supprimer


def _est_colonne_feature(col: str) -> bool:
    cl = str(col).strip().lower()
    return not any(cl == p or cl.startswith(p) for p in PREFIXES_META_EXCLUS)


def _charger_dataframe_depuis_zip(zf: zipfile.ZipFile, member: str) -> pd.DataFrame | None:
    ext = Path(member).suffix.lower()
    with zf.open(member) as f:
        if ext == ".csv":
            return pd.read_csv(f)
        if ext == ".parquet":
            return pd.read_parquet(io.BytesIO(f.read()))
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(io.BytesIO(f.read()))
    return None

def _lister_csv_features(zf: zipfile.ZipFile) -> list[str]:
    """Ne retient que les fichiers .csv dont le nom commence par 'features'."""
    return sorted(
        m for m in zf.namelist()
        if not m.endswith("/")
        and Path(m).name.lower().startswith("features")
        and Path(m).suffix.lower() == ".csv"
    )

def _extraire_clusters_redondance(features: list[str], corr_vals: np.ndarray, seuil: float) -> list[list[str]]:
    """Regroupe les features en composantes connexes (chaque arête = |r| > seuil)."""
    n = len(features)
    adj = defaultdict(list)
    rows, cols = np.where(np.triu(corr_vals > seuil, k=1))
    for i, j in zip(rows, cols):
        adj[i].append(j)
        adj[j].append(i)

    visite = set()
    clusters = []
    for node in adj:
        if node in visite:
            continue
        pile, comp = [node], []
        visite.add(node)
        while pile:
            u = pile.pop()
            comp.append(features[u])
            for v in adj[u]:
                if v not in visite:
                    visite.add(v)
                    pile.append(v)
        if len(comp) >= 2:
            clusters.append(sorted(comp))
    return sorted(clusters, key=len, reverse=True)

def construire_map_voisins_redondants(
    zip_path: Path = DATASET_ZIP_PATH,
    seuil: float = SEUIL_CORR_REDONDANCE,
) -> dict[str, set[str]]:
    """
    Retourne un dictionnaire {feature: set(features corrélées à |r| > seuil)}
    agrégé sur l'ensemble des datasets du ZIP.
    """
    if not zip_path.exists():
        print(f"[!] ZIP introuvable pour l'extension redondante : {zip_path}")
        return {}

    voisins = defaultdict(set)
    with zipfile.ZipFile(zip_path, "r") as zf:
        membres = _lister_csv_features(zf)
        for m in sorted(membres):
            df = _charger_dataframe_depuis_zip(zf, m)
            if df is None or df.empty:
                continue
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feat_cols = [c for c in num_cols if _est_colonne_feature(c)]
            if len(feat_cols) < 2:
                continue
            X = df[feat_cols].replace([np.inf, -np.inf], np.nan)
            stds = X.std(numeric_only=True)
            feat_cols = [c for c in feat_cols if pd.notna(stds[c]) and stds[c] > 0]
            corr_vals = np.nan_to_num(X[feat_cols].corr().abs().values, nan=0.0)
            np.fill_diagonal(corr_vals, 0.0)

            rows_i, cols_j = np.where(np.triu(corr_vals > seuil, k=1))
            for i, j in zip(rows_i, cols_j):
                f1, f2 = feat_cols[i], feat_cols[j]
                voisins[f1].add(f2)
                voisins[f2].add(f1)

    return dict(voisins)

def executer_moteur_correlations_features(
    zip_path: Path = DATASET_ZIP_PATH,
    dossier_sortie: Path = OUTPUT_ROOT / "moteur_redondance_features",
    seuil: float = SEUIL_CORR_REDONDANCE,
):
    """
    Analyse les corrélations > seuil sur tous les datasets du fichier ZIP :
    - Taux de features redondantes et potentiellement supprimées par dataset (Physio vs fNIRS)
    - Top features les plus redondantes (nombre de voisins > seuil & fréquence inter-datasets)
    - Top paires de features corrélées > seuil
    - Clusters de redondance et répartition par sous-type de signal
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"Fichier ZIP introuvable : {zip_path}")

    configurer_style_graphiques()
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    print(f"\n{'#'*75}\n[MOTEUR 3 — REDONDANCE FEATURES] Seuil |r| > {seuil:.2f}\nZIP : {zip_path}\n{'#'*75}")

    bilan_datasets = []
    stats_features = defaultdict(lambda: {"nb_ds_present": 0, "nb_ds_redondant": 0, "nb_ds_supprime": 0, "voisins_list": [], "corr_max_list": []})
    stats_paires = defaultdict(lambda: {"nb_ds": 0, "corrs": []})
    clusters_tous = []
    derniere_matrice_corr = None
    dernier_ds_nom = ""

    with zipfile.ZipFile(zip_path, "r") as zf:
        membres = _lister_csv_features(zf)
        if not membres:
            print("[!] Aucun fichier de données (.csv/.parquet/.xlsx) trouvé dans le ZIP.")
            return

        for m in sorted(membres):
            ds_nom = Path(m).stem
            print(f"  -> Lecture : {ds_nom}...")
            df = _charger_dataframe_depuis_zip(zf, m)
            if df is None or df.empty:
                continue

            # Sélection des colonnes numériques qui sont des features
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feat_cols = [c for c in num_cols if _est_colonne_feature(c)]
            if len(feat_cols) < 2:
                continue

            X = df[feat_cols].replace([np.inf, -np.inf], np.nan)
            # Retirer les colonnes constantes (std == 0) pour éviter les NaN de corrélation
            stds = X.std(numeric_only=True)
            feat_cols = [c for c in feat_cols if pd.notna(stds[c]) and stds[c] > 0]
            X = X[feat_cols]

            # Tri par variance décroissante comme ordre de référence pour simuler la suppression
            feats_triees = X.var().fillna(0.0).sort_values(ascending=False).index.tolist()
            corr_df = X[feats_triees].corr().abs()
            corr_vals = np.nan_to_num(corr_df.values, nan=0.0)
            np.fill_diagonal(corr_vals, 0.0)

            # Simulation exacte de votre fonction de suppression
            _, cols_supprimees = supprimer_features_fortement_correlees(X, feats_triees, seuil=seuil)

            # Extraction des paires > seuil
            rows_i, cols_j = np.where(np.triu(corr_vals > seuil, k=1))
            voisins_par_feat = Counter()
            for i, j in zip(rows_i, cols_j):
                f1, f2 = feats_triees[i], feats_triees[j]
                r_val = float(corr_vals[i, j])
                voisins_par_feat[f1] += 1
                voisins_par_feat[f2] += 1
                paire = tuple(sorted((f1, f2)))
                stats_paires[paire]["nb_ds"] += 1
                stats_paires[paire]["corrs"].append(r_val)

            # Mise à jour des stats par feature
            max_par_feat = corr_vals.max(axis=1)
            for idx_f, f in enumerate(feats_triees):
                st = stats_features[f]
                st["nb_ds_present"] += 1
                nb_v = voisins_par_feat[f]
                if nb_v > 0:
                    st["nb_ds_redondant"] += 1
                if f in cols_supprimees:
                    st["nb_ds_supprime"] += 1
                st["voisins_list"].append(nb_v)
                st["corr_max_list"].append(float(max_par_feat[idx_f]))

            # Clusters de redondance
            clusters = _extraire_clusters_redondance(feats_triees, corr_vals, seuil)
            for c_idx, comp in enumerate(clusters, start=1):
                clusters_tous.append({
                    "Dataset": ds_nom,
                    "Cluster_ID": c_idx,
                    "Taille_Cluster": len(comp),
                    "Nb_Supprimables": len(comp) - 1,
                    "Modalite_Principale": "fNIRS" if sum("fNIRS" in x for x in comp) >= len(comp) / 2 else "Physio",
                    "Features": ", ".join(comp[:15]) + ("..." if len(comp) > 15 else ""),
                })

            # Bilan par dataset et modalité
            for mod in ["Global", "Physio", "fNIRS"]:
                if mod == "Global":
                    sub_f = feats_triees
                elif mod == "fNIRS":
                    sub_f = [f for f in feats_triees if "fNIRS" in f]
                else:
                    sub_f = [f for f in feats_triees if "fNIRS" not in f]
                if not sub_f:
                    continue
                n_red = sum(1 for f in sub_f if voisins_par_feat[f] > 0)
                n_sup = sum(1 for f in sub_f if f in cols_supprimees)
                bilan_datasets.append({
                    "Dataset": ds_nom,
                    "Modalite": mod,
                    "Nb_Features_Total": len(sub_f),
                    "Nb_Impliquees_Corr_085": n_red,
                    "Pct_Impliquees": round(100.0 * n_red / len(sub_f), 1),
                    "Nb_Potentiellement_Supprimees": n_sup,
                    "Pct_Supprimees": round(100.0 * n_sup / len(sub_f), 1),
                    "Nb_Paires_085": len(rows_i) if mod == "Global" else np.nan,
                    "Nb_Clusters": len(clusters) if mod == "Global" else np.nan,
                })

            derniere_matrice_corr = corr_df
            dernier_ds_nom = ds_nom

    if not bilan_datasets:
        print("[!] Aucun résultat exploitable généré.")
        return

    df_bilan = pd.DataFrame(bilan_datasets)
    df_clusters = pd.DataFrame(clusters_tous)

    # Synthèse par feature
    rows_feat = []
    for f, st in stats_features.items():
        cat = categoriser_feature(f)
        n_pres = st["nb_ds_present"]
        rows_feat.append({
            "Feature": f,
            "Modalite": cat["Modalite"],
            "Sous_Type": cat["Sous_Type"],
            "Nb_DS_Present": n_pres,
            "Pct_DS_Redondante": round(100.0 * st["nb_ds_redondant"] / n_pres, 1),
            "Pct_DS_Supprimee_Simu": round(100.0 * st["nb_ds_supprime"] / n_pres, 1),
            "Nb_Voisins_Moy_085": round(float(np.mean(st["voisins_list"])), 2),
            "Nb_Voisins_Max_085": int(np.max(st["voisins_list"])),
            "Corr_Max_Moy": round(float(np.mean(st["corr_max_list"])), 3),
        })
    df_feats = pd.DataFrame(rows_feat).sort_values(
        ["Nb_Voisins_Moy_085", "Pct_DS_Redondante", "Corr_Max_Moy"], ascending=False
    ).reset_index(drop=True)

    # Synthèse par paire
    rows_paires = []
    for (f1, f2), st in stats_paires.items():
        rows_paires.append({
            "Feature_A": f1,
            "Feature_B": f2,
            "Modalite_A": "fNIRS" if "fNIRS" in f1 else "Physio",
            "Modalite_B": "fNIRS" if "fNIRS" in f2 else "Physio",
            "Inter_Modalite": ("fNIRS" in f1) != ("fNIRS" in f2),
            "Nb_Datasets_085": st["nb_ds"],
            "Corr_Moyenne": round(float(np.mean(st["corrs"])), 4),
            "Corr_Max": round(float(np.max(st["corrs"])), 4),
        })
    df_paires = pd.DataFrame(rows_paires).sort_values(
        ["Nb_Datasets_085", "Corr_Moyenne"], ascending=False
    ).reset_index(drop=True)

    # Synthèse par sous-type de signal
    df_soustype = (
        df_feats.groupby(["Modalite", "Sous_Type"], as_index=False)
        .agg(
            Nb_Features=("Feature", "count"),
            Pct_Redondantes_Moy=("Pct_DS_Redondante", "mean"),
            Pct_Supprimees_Simu_Moy=("Pct_DS_Supprimee_Simu", "mean"),
            Voisins_Moy=("Nb_Voisins_Moy_085", "mean"),
        )
        .sort_values(["Modalite", "Pct_Supprimees_Simu_Moy"], ascending=[True, False])
        .round(2)
    )

    # Export Excel atomique
    final_excel = dossier_sortie / "synthese_redondance_features.xlsx"
    temp_excel = dossier_sortie / "tmp_synthese_redondance_features.xlsx"
    with pd.ExcelWriter(temp_excel, engine="openpyxl") as writer:
        df_bilan.to_excel(writer, sheet_name="Bilan_Par_Dataset", index=False)
        df_feats.to_excel(writer, sheet_name="Resume_Par_Feature", index=False)
        df_paires.head(500).to_excel(writer, sheet_name="Top_Paires_Corr_085", index=False)
        df_soustype.to_excel(writer, sheet_name="Bilan_Par_SousType", index=False)
        if not df_clusters.empty:
            df_clusters.to_excel(writer, sheet_name="Clusters_Redondance", index=False)
    sauvegarder_excel_atomique(temp_excel, final_excel)

    # =========================================================================
    # GRAPHIQUES
    # =========================================================================
    # C01 : % de features potentiellement supprimées par Dataset (Physio vs fNIRS)
    sub_b = df_bilan[df_bilan["Modalite"].isin(["Physio", "fNIRS"])]
    if not sub_b.empty:
        plt.figure(figsize=(max(10, 1.3 * sub_b["Dataset"].nunique() + 3.0), 5.6))
        ax = sns.barplot(data=sub_b, x="Dataset", y="Pct_Supprimees", hue="Modalite", palette=["#2563eb", "#ea580c"])
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8.8, fontweight="bold")
        plt.ylim(0, 105)
        plt.ylabel("Features potentiellement supprimées (%)")
        plt.xlabel("")
        plt.xticks(rotation=25, ha="right")
        plt.title(f"Taux de suppression par corrélation (|r| > {seuil:.2f}) par Dataset et Modalité", fontweight="bold")
        plt.legend(title="Modalité", loc="upper right")
        plt.tight_layout()
        plt.savefig(dossier_sortie / "C01_taux_suppression_par_dataset.png", dpi=200, bbox_inches="tight")
        plt.close()

    # C02 : Top 25 features les plus redondantes (Physio & fNIRS séparés)
    for mod, couleur in [("Physio", "#2563eb"), ("fNIRS", "#ea580c")]:
        top_f = df_feats[(df_feats["Modalite"] == mod) & (df_feats["Nb_Voisins_Moy_085"] > 0)].head(25)
        if top_f.empty:
            continue
        top_f = top_f.iloc[::-1]
        plt.figure(figsize=(11.5, 0.38 * len(top_f) + 2.4))
        bars = plt.barh(top_f["Feature"], top_f["Nb_Voisins_Moy_085"], color=couleur, alpha=0.88)
        for bar, (_, r) in zip(bars, top_f.iterrows()):
            plt.text(
                bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                f"{r['Nb_Voisins_Moy_085']:.1f} voisins | supp. {r['Pct_DS_Supprimee_Simu']:.0f}% DS",
                va="center", fontsize=8.5,
            )
        plt.xlim(0, top_f["Nb_Voisins_Moy_085"].max() * 1.42)
        plt.xlabel(f"Nombre moyen de caractéristiques corrélées à |r| > {seuil:.2f}")
        plt.title(f"[{mod}] Top 25 caractéristiques les plus redondantes (potentiellement supprimées)", fontweight="bold")
        plt.yticks(fontsize=8.8)
        plt.tight_layout()
        plt.savefig(dossier_sortie / f"C02_top_features_redondantes_{mod}.png", dpi=200, bbox_inches="tight")
        plt.close()

    # C03 : Taux de redondance par sous-type de signal (HbO, HbR, HRV, RSP, etc.)
    if not df_soustype.empty:
        plt.figure(figsize=(10.5, max(4.8, 0.45 * len(df_soustype) + 2.0)))
        ax = sns.barplot(
            data=df_soustype, y="Sous_Type", x="Pct_Supprimees_Simu_Moy",
            hue="Modalite", dodge=False, palette={"Physio": "#2563eb", "fNIRS": "#ea580c"},
        )
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=3, fontsize=9.0, fontweight="bold")
        plt.xlim(0, 108)
        plt.xlabel("Taux moyen de suppression simulée (%)")
        plt.ylabel("")
        plt.title(f"Redondance (|r| > {seuil:.2f}) par sous-type de signal", fontweight="bold")
        plt.tight_layout()
        plt.savefig(dossier_sortie / "C03_redondance_par_soustype.png", dpi=200, bbox_inches="tight")
        plt.close()

    # C04 : Top 25 paires de caractéristiques les plus fréquemment corrélées > 0.85
    if not df_paires.empty:
        top_p = df_paires.head(25).iloc[::-1].copy()
        top_p["Paire"] = top_p["Feature_A"] + "  ↔  " + top_p["Feature_B"]
        plt.figure(figsize=(13.5, 0.40 * len(top_p) + 2.4))
        bars = plt.barh(top_p["Paire"], top_p["Corr_Moyenne"], color="#dc2626", alpha=0.85)
        for bar, (_, r) in zip(bars, top_p.iterrows()):
            plt.text(
                bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                f"r={r['Corr_Moyenne']:.3f} ({int(r['Nb_Datasets_085'])} DS)",
                va="center", fontsize=8.4, fontweight="bold",
            )
        plt.xlim(seuil - 0.02, 1.09)
        plt.axvline(seuil, color="gray", linestyle="--", alpha=0.7, label=f"Seuil ({seuil:.2f})")
        plt.xlabel("Corrélation absolue moyenne |r|")
        plt.title(f"Top 25 paires de caractéristiques fortement corrélées (|r| > {seuil:.2f})", fontweight="bold")
        plt.yticks(fontsize=8.2)
        plt.tight_layout()
        plt.savefig(dossier_sortie / "C04_top_paires_correlees.png", dpi=200, bbox_inches="tight")
        plt.close()

    # C05 : Heatmap de corrélation des 30 features les plus redondantes (sur le dernier dataset lu)
    if derniere_matrice_corr is not None:
        top30 = [f for f in df_feats["Feature"].head(30) if f in derniere_matrice_corr.index]
        if len(top30) >= 4:
            sub_corr = derniere_matrice_corr.loc[top30, top30]
            plt.figure(figsize=(13, 11))
            sns.heatmap(
                sub_corr, cmap="YlOrRd", vmin=0.5, vmax=1.0, linewidths=0.4,
                cbar_kws={"label": "Corrélation absolue |r|"},
            )
            plt.title(f"Matrice de corrélation des Top {len(top30)} features les plus redondantes\n(Exemple : {dernier_ds_nom})", fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=8)
            plt.yticks(rotation=0, fontsize=8)
            plt.tight_layout()
            plt.savefig(dossier_sortie / "C05_heatmap_clusters_redondants.png", dpi=200, bbox_inches="tight")
            plt.close()

    print(f"[MOTEUR 3] Terminé -> {final_excel.name} ({final_excel.stat().st_size / 1024.0:.1f} Ko)")


if __name__ == "__main__":
    executer_moteur_correlations_features()