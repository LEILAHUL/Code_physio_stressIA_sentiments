"""Watchdog de supervision pour relancer automatiquement `main_ia.py` en cas de crash ou OOM."""
import subprocess
import sys
import time

SCRIPT = "main_ia.py"
MAX_CRASHS_RAPIDES = 3   # Sécurité anti-boucle infinie si vrai bug ou OOM permanent
SEUIL_RAPIDE_SEC = 60    # En dessous de 60s, on considère qu'aucun progrès n'a été fait
PAUSE_VRAM_SEC = 5       # Laisse le pilote GPU (WSL2) vider la VRAM entre deux runs

crashs_rapides = 0
tentative = 0

while True:
    tentative += 1
    print(f"\n🚀 [Watchdog] Lancement #{tentative} de {SCRIPT}...")
    t_debut = time.time()

    try:
        res = subprocess.run([sys.executable, SCRIPT])
    except KeyboardInterrupt:
        print("\n🛑 [Watchdog] Arrêt manuel (Ctrl+C).")
        sys.exit(0)

    duree = time.time() - t_debut

    if res.returncode == 0:
        print(f"\n✅ [Watchdog] {SCRIPT} terminé avec succès ({duree:.1f}s).")
        break

    print(f"\n⚠️ [Watchdog] Crash détecté (code {res.returncode}) après {duree:.1f}s.")

    if duree < SEUIL_RAPIDE_SEC:
        crashs_rapides += 1
        print(f"   Crash rapide ({crashs_rapides}/{MAX_CRASHS_RAPIDES}).")
        if crashs_rapides >= MAX_CRASHS_RAPIDES:
            print("🛑 [Watchdog] Trop de crashs rapides consécutifs -> arrêt définitif.")
            sys.exit(res.returncode)
    else:
        # Le script a tourné assez longtemps pour enregistrer du cache : on remet le compteur à 0
        crashs_rapides = 0

    print(f"🧹 [Watchdog] Pause de {PAUSE_VRAM_SEC}s pour libérer la VRAM...")
    time.sleep(PAUSE_VRAM_SEC)