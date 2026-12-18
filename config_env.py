"""
MODULE : config_env.py
Gère la configuration système, les variables d'environnement, l'allocation GPU
et la reproductibilité (graines aléatoires).
"""

import os
import sys
import multiprocessing
import warnings
import numpy as np
from sklearn.exceptions import UndefinedMetricWarning

def configurer_environnement():
    """
    Initialise l'environnement d'exécution pour éviter les fuites de VRAM,
    stabiliser WSL2 et fixer l'aléatoire. À appeler tout au début du main.py.
    """
    # =========================================================================
    # 1. ANTI-FUITE VRAM : Empêche les sous-processus Joblib de voler la RAM GPU
    # =========================================================================
    if multiprocessing.current_process().name != 'MainProcess':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

    # =========================================================================
    # 2. STABILISATION EXTRÊME WSL2 (Fix "Unexpected Event status: 1")
    # =========================================================================
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['TF_CUDNN_WORKSPACE_LIMIT_IN_MB'] = '256'
    os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    # =========================================================================
    # 3. FIX XLA WSL : Contournement du bug "Not a directory"
    # =========================================================================
    try:
        dossier_env = os.path.dirname(os.path.dirname(sys.executable))
        version_py = f"python{sys.version_info.major}.{sys.version_info.minor}"
        cuda_nvcc_path = os.path.join(dossier_env, "lib", version_py, "site-packages", "nvidia", "cuda_nvcc")
        lien_sans_espace = "/tmp/cuda_nvcc_xla"
        
        if os.path.islink(lien_sans_espace):
            os.unlink(lien_sans_espace)
            
        if os.path.exists(cuda_nvcc_path):
            os.symlink(cuda_nvcc_path, lien_sans_espace)
            os.environ['XLA_FLAGS'] = f"--xla_gpu_cuda_data_dir={lien_sans_espace}"
    except Exception:
        pass

    # 🟢 FIX CRITIQUE : Import de TensorFlow placé ICI, 
    # APRÈS l'assignation des variables d'environnement, pour forcer leur prise en compte.
    import tensorflow as tf

    # =========================================================================
    # 4. SÉCURITÉ GPU (ANTI-CRASH "Dst tensor is not initialized")
    # =========================================================================
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"Erreur d'initialisation GPU : {e}")

    # =========================================================================
    # 5. FIXER L'ALÉATOIRE POUR STABILISER LE DEEP LEARNING
    # =========================================================================
    np.random.seed(42)
    tf.random.set_seed(42)
    tf.config.optimizer.set_jit(False)

    # =========================================================================
    # 6. MASQUAGE DES AVERTISSEMENTS (SCIKIT-LEARN)
    # =========================================================================
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    warnings.filterwarnings("ignore", message=".*single label was found.*")
    warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.feature_selection")