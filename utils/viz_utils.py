# utils/viz_utils.py
import matplotlib.pyplot as plt

COULEURS = {
    "brut": "#7f8c8d", "traite": "#2980b9", "peaks": "#e74c3c",
    "inspir": "#27ae60", "expir": "#e67e22", "hbo": "#c0392b",
    "hbr": "#2471a3", "hbt": "#8e44ad", "fond": "#f8f9fa", "grille": "#dfe6e9",
}

def _style_ax(ax, titre: str = "", xlabel: str = "Temps (s)", ylabel: str = ""):
    """Applique un style standardisé (fond, grille, bordures) à un axe Matplotlib."""
    ax.set_facecolor(COULEURS["fond"])
    ax.grid(True, color=COULEURS["grille"], linewidth=0.7, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    if titre: ax.set_title(titre, fontsize=10, fontweight="bold", pad=6)
    if xlabel: ax.set_xlabel(xlabel, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=8)

def _dessiner_fenetres_global(ax, t, fenetres):
    if not fenetres: return
    ymin, ymax = ax.get_ylim()
    for nom, idx_debut, idx_fin in fenetres:
        if nom == "Signal_Entier": continue
        t0 = t[idx_debut]; t1 = t[min(idx_fin, len(t)-1)]
        ax.axvspan(t0, t1, color="#f1c40f", alpha=0.15, zorder=0)
        ax.axvline(t0, color="#e67e22", ls="--", lw=1.2, zorder=1)
        ax.axvline(t1, color="#e67e22", ls=":", lw=1.2, zorder=1)
        ax.text(t0, ymax, f" {nom}", color="#d35400", fontsize=7.5, va="top", rotation=90, zorder=10)
    ax.set_ylim(ymin, ymax)