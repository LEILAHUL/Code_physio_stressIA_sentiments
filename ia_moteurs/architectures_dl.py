"""
MODULE : architectures_dl.py
Contient la définition de toutes les architectures de réseaux de neurones (Deep Learning).
- CNN-LSTM pour les séries temporelles brutes
- Modèles Hybrides (Ondes + Features Tabulaires)
- Modèles Multi-Tâches (MTL)
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv1D, LayerNormalization, 
                                     GlobalAveragePooling1D, GlobalMaxPooling1D, 
                                     Dense, Dropout, concatenate, LSTM, Lambda, Flatten)
from tensorflow.keras.regularizers import l2


# =============================================================================
# SPÉCIFICATION DU FORMAT DU TENSEUR D'ENTRÉE 3D (signaux bruts temporels)
# =============================================================================
"""
STRUCTURE DES CANAUX DANS LE TENSEUR D'ENTRÉE : X_brut (shape: [N, seq_len, n_chan])

Le tenseur temporel attend une disposition stricte des canaux selon la formule :
    n_chan = 4 + 3 * N_fnirs

Cette relation est indispensable pour séparer automatiquement les signaux 
physiologiques continus (qui subissent la LayerNormalization spatiale) 
des masques de qualité binaires (qui doivent rester intacts en 0/1) :

1. PHYSIOLOGIE DE BASE (4 canaux) :
   - Index 0 : Signal ECG (continu, z-scoré)
   - Index 1 : Masque de qualité ECG (binaire : 0 = valide, 1 = artéfact/rejeté)
   - Index 2 : Signal Respiration / RSP (continu, z-scoré)
   - Index 3 : Masque de qualité RSP (binaire : 0 = valide, 1 = artéfact/rejeté)

2. SIGNAUX fNIRS CONTINUS (2 * N_fnirs canaux) :
   - Index 4 à (4 + 2*N_fnirs - 1) : Paires d'ondes [HbO_canal_i, HbR_canal_i]

3. MASQUES fNIRS BINAIRES (N_fnirs canaux) :
   - Index (4 + 2*N_fnirs) à (n_chan - 1) : Masque de qualité par canal fNIRS

RÉPARTITION VECTORIELLE :
   - idx_signaux = [0, 2] + [4, ..., 4 + 2*N_fnirs - 1]   -> Total : 2 + 2*N_fnirs signaux
   - idx_masques = [1, 3] + [4 + 2*N_fnirs, ..., n_chan-1] -> Total : 2 + N_fnirs masques

⚠️ ATTENTION ÉVOLUTION HARDWARE / NOUVEAUX SIGNAUX (EDA, PPG, EMG) :
   Si vous modifiez le nombre de capteurs (ex: ajout de l'EDA + son masque = +2 canaux)
   ou si vous supprimez un masque binaire, la condition `(n_chan - 4) % 3 == 0` lèvera
   immédiatement une AssertionError. 
   Toute modification de modalité exige une mise à jour coordonnée du découpage
   `idx_signaux` et `idx_masques` ci-dessous.
"""

def extraire_indices_canaux(n_chan: int):
    """Valide la structure 4 + 3*N des canaux et retourne les indices associés.

    Args:
        n_chan (int): Nombre total de canaux du tenseur d'entrée 3D.

    Returns:
        tuple[list[int], list[int]]: Couple ``(idx_signaux, idx_masques)``
            correspondant aux canaux continus et aux masques binaires.

    Raises:
        AssertionError: Si ``n_chan`` ne respecte pas la formule ``4 + 3*N_fnirs``.
    """
    assert n_chan >= 4 and (n_chan - 4) % 3 == 0, (
        f"Format de tenseur 3D invalide : n_chan={n_chan} ne respecte pas la "
        f"structure 4 + 3*N_fnirs (ECG/RSP + paires fNIRS + masques). "
        f"Vérifiez l'intégration de nouveaux capteurs ou la présence des masques de qualité."
    )
    n_fnirs = (n_chan - 4) // 3
    idx_signaux = [0, 2] + list(range(4, 4 + 2 * n_fnirs))
    idx_masques = [1, 3] + list(range(4 + 2 * n_fnirs, n_chan))
    return idx_signaux, idx_masques

# =============================================================================
# 1. MODÈLE CNN LSTM
# =============================================================================
def constr_cnn_lstm(seq_len, n_chan, mode, nb_classes=3, lr=0.0005, dropout_rate=0.5, filters=64, lstm_units=64, nb_lstm=1, dense_units=64, kernel_size=5):
    """Construit et compile un modèle CNN 1D + LSTM sur séries temporelles brutes.

    Applique une ``LayerNormalization`` spatiale uniquement sur les signaux
    continus (masques binaires conservés intacts), extrait les motifs via deux
    couches ``Conv1D`` et ``nb_lstm`` couches ``LSTM``, puis agrège par double
    pooling (moyenne + max) avant la tête de sortie.

    Args:
        seq_len (int): Longueur de la séquence temporelle.
        n_chan (int): Nombre de canaux d'entrée (format ``4 + 3*N_fnirs``).
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        nb_classes (int, optional): Nombre de classes en mode multiclasse.
            Par défaut ``3``.
        lr (float, optional): Taux d'apprentissage Adam. Par défaut ``0.0005``.
        dropout_rate (float, optional): Taux de dropout sur la première couche
            dense. Par défaut ``0.5``.
        filters (int, optional): Nombre de filtres de la seconde ``Conv1D``.
            Par défaut ``64``.
        lstm_units (int, optional): Nombre d'unités par couche ``LSTM``.
            Par défaut ``64``.
        nb_lstm (int, optional): Nombre de couches ``LSTM`` empilées.
            Par défaut ``1``.
        dense_units (int, optional): Nombre d'unités de la première couche
            dense. Par défaut ``64``.
        kernel_size (int, optional): Taille de noyau de la seconde ``Conv1D``.
            Par défaut ``5``.

    Returns:
        tf.keras.Model: Modèle compilé prêt pour l'entraînement.
    """
    inp_raw = Input(shape=(seq_len, n_chan))

    idx_signaux, idx_masques = extraire_indices_canaux(n_chan)    # Vérification de la structure tensorielle

    # 1. On applique votre LayerNormalization(axis=-1) UNIQUEMENT sur les signaux physiologiques
    signaux = Lambda(lambda t: tf.gather(t, idx_signaux, axis=-1))(inp_raw)
    masques = Lambda(lambda t: tf.gather(t, idx_masques, axis=-1))(inp_raw)

    # 🟢 FIX & JUSTIFICATION EMPIRIQUE (Restauration LayerNorm en entrée) :
    # Bien que X_brut soit déjà Z-scoré par canal sur la baseline en amont, l'application 
    # de LayerNormalization(axis=-1) à chaque pas de temps est cruciale (+5 à +6% d'Accuracy) :
    # 1. Filtrage spatial (Common Average Reference / GSR) : soustrait la moyenne instantanée 
    #    de tous les capteurs à l'instant t, éliminant le bruit systémique global.
    # 2. Stabilité du Few-Shot : contraint la variance à 1 avant la première Conv1D.
    signaux_norm = LayerNormalization(axis=-1)(signaux)

    # 2. On ré-assemble les signaux normalisés et les masques binaires intacts (0/1) pour la Conv1D
    x = concatenate([signaux_norm, masques], axis=-1)
    
    # =========================================================================
    # 📍 ZONE DE MODIFICATION : ARCHITECTURE NEURONALE (DYNAMIQUE)
    # =========================================================================
    x = Conv1D(max(16, filters // 2), kernel_size * 2, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    x = Conv1D(filters, kernel_size, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    for _ in range(nb_lstm):
        x = LSTM(lstm_units, return_sequences=True, kernel_regularizer=l2(1e-4))(x)
    
    # 🟢 Double Pooling pour capter le fond (Avg) et les pics (Max)
    out_avg = GlobalAveragePooling1D()(x)
    out_max = GlobalMaxPooling1D()(x)
    z = concatenate([out_avg, out_max])
    
    z = Dense(dense_units, activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(dropout_rate)(z)
    z = Dense(max(16, dense_units // 2), activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(max(0.1, dropout_rate - 0.2))(z)
    
    if mode == 'lineaire':
        out = Dense(1, activation='linear')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        optimiseur = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        mod.compile(optimizer=optimiseur, loss=tf.keras.losses.Huber())
    elif mode == 'binaire':
        out = Dense(1, activation='sigmoid')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy')
    else:
        out = Dense(nb_classes, activation='softmax')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='sparse_categorical_crossentropy')
    return mod

# =============================================================================
# 2. MODÈLE CNN 1D PUR
# =============================================================================
def constr_cnn_1d(seq_len, n_chan, mode, nb_classes=3, lr=0.0005, dropout_rate=0.5, filters=64, dense_units=64, kernel_size=5):
    """Construit et compile un modèle purement convolutif 1D (sans LSTM).

    Args:
        seq_len (int): Longueur de la séquence temporelle.
        n_chan (int): Nombre de canaux d'entrée (format ``4 + 3*N_fnirs``).
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        nb_classes (int, optional): Nombre de classes en mode multiclasse.
            Par défaut ``3``.
        lr (float, optional): Taux d'apprentissage Adam. Par défaut ``0.0005``.
        dropout_rate (float, optional): Taux de dropout sur la première couche
            dense. Par défaut ``0.5``.
        filters (int, optional): Nombre de filtres de la ``Conv1D`` médiane.
            Par défaut ``64``.
        dense_units (int, optional): Nombre d'unités de la première couche
            dense. Par défaut ``64``.
        kernel_size (int, optional): Taille de noyau de la ``Conv1D`` médiane.
            Par défaut ``5``.

    Returns:
        tf.keras.Model: Modèle CNN 1D compilé.
    """
    inp_raw = Input(shape=(seq_len, n_chan))

    idx_signaux, idx_masques = extraire_indices_canaux(n_chan)

    signaux = Lambda(lambda t: tf.gather(t, idx_signaux, axis=-1))(inp_raw)
    masques = Lambda(lambda t: tf.gather(t, idx_masques, axis=-1))(inp_raw)
    signaux_norm = LayerNormalization(axis=-1)(signaux)

    x = concatenate([signaux_norm, masques], axis=-1)
    
    # 3 couches de convolution successives (inspiré d'Ordóñez et al.)
    x = Conv1D(max(16, filters // 2), kernel_size * 2, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    x = Conv1D(filters, kernel_size, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)

    x = Conv1D(filters * 2, max(3, kernel_size - 2), activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    out_avg = GlobalAveragePooling1D()(x)
    out_max = GlobalMaxPooling1D()(x)
    z = concatenate([out_avg, out_max])
    
    z = Dense(dense_units, activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(dropout_rate)(z)
    z = Dense(max(16, dense_units // 2), activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(max(0.1, dropout_rate - 0.2))(z)
    
    if mode == 'lineaire':
        out = Dense(1, activation='linear')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        optimiseur = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        mod.compile(optimizer=optimiseur, loss=tf.keras.losses.Huber())
    elif mode == 'binaire':
        out = Dense(1, activation='sigmoid')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy')
    else:
        out = Dense(nb_classes, activation='softmax')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='sparse_categorical_crossentropy')
    return mod

# =============================================================================
# 3. MODÈLE NARX (DENSE SUR SÉRIE TEMPORELLE)
# =============================================================================
def constr_narx(seq_len, n_chan, mode, nb_classes=3, lr=0.0005, dense_units=128, nb_dense=2, lags=None, l2_reg=1e-4, dropout_rate=0.5):
    """Construit et compile une architecture NARX entièrement dense.

    Normalise les signaux continus, tronque optionnellement aux ``lags``
    derniers pas de temps, aplatit la séquence et applique ``nb_dense`` blocs
    denses dégressifs.

    Args:
        seq_len (int): Longueur de la séquence temporelle.
        n_chan (int): Nombre de canaux d'entrée (format ``4 + 3*N_fnirs``).
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        nb_classes (int, optional): Nombre de classes en mode multiclasse.
            Par défaut ``3``.
        lr (float, optional): Taux d'apprentissage Adam. Par défaut ``0.0005``.
        dense_units (int, optional): Nombre initial d'unités denses. Par défaut
            ``128``.
        nb_dense (int, optional): Nombre de couches denses. Par défaut ``2``.
        lags (int | None, optional): Nombre de pas de temps conservés en fin de
            séquence. Si ``None``, garde toute la séquence.
        l2_reg (float, optional): Coefficient de régularisation L2. Par défaut
            ``1e-4``.
        dropout_rate (float, optional): Taux de dropout après chaque bloc dense.
            Par défaut ``0.5``.

    Returns:
        tf.keras.Model: Modèle NARX compilé.
    """
    inp_raw = Input(shape=(seq_len, n_chan))

    idx_signaux, idx_masques = extraire_indices_canaux(n_chan)

    signaux = Lambda(lambda t: tf.gather(t, idx_signaux, axis=-1))(inp_raw)
    masques = Lambda(lambda t: tf.gather(t, idx_masques, axis=-1))(inp_raw)
    signaux_norm = LayerNormalization(axis=-1)(signaux)

    x = concatenate([signaux_norm, masques], axis=-1)
    
    # 🟢 GESTION DES LAGS (Tranchage de la séquence temporelle)
    if lags is not None:
        x = Lambda(lambda t: t[:, -lags:, :])(x)
        
    # Aplatissement (les pas de temps deviennent des features pour les couches Denses)
    x = Flatten()(x)
    
    # Réseau purement Dense (NARX)
    z = x
    for _ in range(nb_dense):
        z = Dense(dense_units, activation='mish', kernel_regularizer=l2(l2_reg))(z)
        z = LayerNormalization(axis=-1)(z)
        z = Dropout(dropout_rate)(z)
        dense_units = max(16, dense_units // 2)
    
    if mode == 'lineaire':
        out = Dense(1, activation='linear')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        optimiseur = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        mod.compile(optimizer=optimiseur, loss=tf.keras.losses.Huber())
    elif mode == 'binaire':
        out = Dense(1, activation='sigmoid')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy')
    else:
        out = Dense(nb_classes, activation='softmax')(z)
        mod = Model(inputs=inp_raw, outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='sparse_categorical_crossentropy')
    return mod

# =============================================================================
# 4. MODÈLE HYBRIDE (ONDES + TABULAIRE)
# =============================================================================
def constr_hybride(seq_len, n_chan, n_tab, mode, nb_classes=3, lr=0.0005, dropout_rate=0.5, filters=64, lstm_units=64, nb_lstm=1, dense_units=64, kernel_size=5):
    """Construit et compile un modèle hybride bimodal (ondes 3D + features 2D).

    Combine une branche CNN-LSTM sur les signaux bruts et une branche dense
    sur les variables tabulaires avant la tête de prédiction.

    Args:
        seq_len (int): Longueur de la séquence temporelle.
        n_chan (int): Nombre de canaux d'entrée ``X_brut``.
        n_tab (int): Nombre de variables tabulaires ``X_tab``.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        nb_classes (int, optional): Nombre de classes en mode multiclasse.
            Par défaut ``3``.
        lr (float, optional): Taux d'apprentissage Adam. Par défaut ``0.0005``.
        dropout_rate (float, optional): Taux de dropout après fusion. Par défaut
            ``0.5``.
        filters (int, optional): Nombre de filtres de la seconde ``Conv1D``.
            Par défaut ``64``.
        lstm_units (int, optional): Nombre d'unités par couche ``LSTM``.
            Par défaut ``64``.
        nb_lstm (int, optional): Nombre de couches ``LSTM``. Par défaut ``1``.
        dense_units (int, optional): Nombre d'unités après concaténation.
            Par défaut ``64``.
        kernel_size (int, optional): Taille de noyau de la seconde ``Conv1D``.
            Par défaut ``5``.

    Returns:
        tf.keras.Model: Modèle hybride compilé.
    """
    inp_raw = Input(shape=(seq_len, n_chan))
    
    idx_signaux, idx_masques = extraire_indices_canaux(n_chan)

    signaux = Lambda(lambda t: tf.gather(t, idx_signaux, axis=-1))(inp_raw)
    masques = Lambda(lambda t: tf.gather(t, idx_masques, axis=-1))(inp_raw)
    signaux_norm = LayerNormalization(axis=-1)(signaux)
    
    x = concatenate([signaux_norm, masques], axis=-1)
    
    x = Conv1D(max(16, filters // 2), kernel_size * 2, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    x = Conv1D(filters, kernel_size, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    for _ in range(nb_lstm):
        x = LSTM(lstm_units, return_sequences=True, kernel_regularizer=l2(1e-4))(x)

    out_avg = GlobalAveragePooling1D()(x)
    out_max = GlobalMaxPooling1D()(x)

    inp_tab = Input(shape=(n_tab,))
    y = Dense(32, activation='mish', kernel_regularizer=l2(1e-4))(inp_tab)
    y = LayerNormalization(axis=-1, name='ln_tab')(y); out_tab = Dropout(0.3)(y)

    # Concaténation à 3 têtes : Pics Bruts + Moyennes Brutes + Variables Tabulaires
    z = concatenate([out_avg, out_max, out_tab])
    z = Dense(dense_units, activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(dropout_rate)(z)
    z = Dense(max(16, dense_units // 2), activation='mish', kernel_regularizer=l2(1e-4))(z); z = Dropout(max(0.1, dropout_rate - 0.2))(z)

    if mode == 'lineaire':
        out = Dense(1, activation='linear')(z)
        mod = Model(inputs=[inp_raw, inp_tab], outputs=out)
        optimiseur = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        mod.compile(optimizer=optimiseur, loss=tf.keras.losses.Huber())
    elif mode == 'binaire':
        out = Dense(1, activation='sigmoid')(z)
        mod = Model(inputs=[inp_raw, inp_tab], outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy')
    else:
        out = Dense(nb_classes, activation='softmax')(z)
        mod = Model(inputs=[inp_raw, inp_tab], outputs=out)
        mod.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='sparse_categorical_crossentropy')
    return mod


# =============================================================================
# 5. MODÈLE HYBRIDE MULTI-TÂCHES (MTL)
# =============================================================================
class HomoscedasticMTLModel(Model):
    """Modèle Keras multi-tâches à pondération homoscédastique apprise.

    Équilibre automatiquement trois sorties (``out_conf``, ``out_soa``,
    ``out_tia``) via des variables ``log_var_*`` clippées et masquées pour
    ignorer les labels manquants (``NaN`` ou ``-1.0``).
    """
    def __init__(self, mode_tache, *args, **kwargs):
        """Initialise le modèle MTL et ses paramètres d'incertitude.

        Args:
            mode_tache (str): Mode de prédiction (``"lineaire"``, ``"binaire"``
                ou ``"multiclasse"``).
            *args: Arguments positionnels transmis à ``tf.keras.Model``.
            **kwargs: Arguments nommés transmis à ``tf.keras.Model``.
        """
        super().__init__(*args, **kwargs)
        self.mode_tache = mode_tache
        self.freeze_log_vars = False
        
        self.log_var_conf = tf.Variable(0.0, name="log_var_conf", trainable=True, dtype=tf.float32)
        self.log_var_soa  = tf.Variable(0.0, name="log_var_soa", trainable=True, dtype=tf.float32)
        self.log_var_tia  = tf.Variable(0.0, name="log_var_tia", trainable=True, dtype=tf.float32)

    def compile(self, optimizer, **kwargs):
        """Configure l'optimiseur et la perte élémentaire selon ``mode_tache``.

        Args:
            optimizer: Optimiseur Keras utilisé pour la mise à jour.
            **kwargs: Arguments supplémentaires (``loss`` et ``loss_weights``
                sont ignorés).
        """
        kwargs.pop('loss', None)
        kwargs.pop('loss_weights', None)
        super().compile(optimizer=optimizer, **kwargs)
        
        if self.mode_tache == 'lineaire':
            self.custom_loss_fn = tf.keras.losses.Huber(reduction=tf.keras.losses.Reduction.NONE)
        elif self.mode_tache == 'binaire':
            self.custom_loss_fn = tf.keras.losses.BinaryCrossentropy(reduction=tf.keras.losses.Reduction.NONE)
        else:
            self.custom_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)

    def _compute_loss(self, x, y, sample_weight=None, training=False):
        """Calcule la perte totale pondérée et les pertes par tâche.

        Args:
            x: Entrées du modèle (ondes et variables tabulaires).
            y: Cibles des 3 tâches (liste/tuple ou dict par clé de sortie).
            sample_weight (optional): Pondérations optionnelles par sortie.
            training (bool, optional): Indique si le calcul est en phase
                d'entraînement. Par défaut ``False``.

        Returns:
            tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]: ``(total_loss,
                l_conf, l_soa, l_tia)``.
        """
        y_pred = self(x, training=training)
        
        if isinstance(y, (list, tuple)):
            y_conf, y_soa, y_tia = y[0], y[1], y[2]
        else:
            y_conf, y_soa, y_tia = y['out_conf'], y['out_soa'], y['out_tia']
            
        def compute_masked_loss(y_true, y_pred_single, sw_single=None):
            y_true_f32 = tf.cast(y_true, tf.float32)
            mask = tf.logical_and(tf.not_equal(y_true_f32, -1.0), tf.logical_not(tf.math.is_nan(y_true_f32)))
            mask_f32 = tf.cast(mask, tf.float32)
            y_true_safe = tf.where(mask, y_true_f32, tf.zeros_like(y_true_f32))
            
            raw_loss = self.custom_loss_fn(y_true_safe, y_pred_single)
            
            # 🟢 Application du poids traduit par Keras
            if sw_single is not None:
                raw_loss = raw_loss * tf.cast(sw_single, tf.float32)
                
            masked_loss = raw_loss * mask_f32
            valid_count = tf.reduce_sum(mask_f32)
            return tf.math.divide_no_nan(tf.reduce_sum(masked_loss), valid_count)

        # 🟢 Extraction sécurisée des poids
        sw_conf, sw_soa, sw_tia = None, None, None
        if sample_weight is not None:
            if isinstance(sample_weight, dict):
                sw_conf, sw_soa, sw_tia = sample_weight.get('out_conf'), sample_weight.get('out_soa'), sample_weight.get('out_tia')
            elif isinstance(sample_weight, (list, tuple)) and len(sample_weight) == 3:
                sw_conf, sw_soa, sw_tia = sample_weight[0], sample_weight[1], sample_weight[2]

        l_conf = compute_masked_loss(y_conf, y_pred[0], sw_conf)
        l_soa  = compute_masked_loss(y_soa, y_pred[1], sw_soa)
        l_tia  = compute_masked_loss(y_tia, y_pred[2], sw_tia)
        
        lv_conf = tf.clip_by_value(self.log_var_conf, -5.0, 5.0)
        lv_soa  = tf.clip_by_value(self.log_var_soa,  -5.0, 5.0)
        lv_tia  = tf.clip_by_value(self.log_var_tia,  -5.0, 5.0)
        if self.freeze_log_vars:
            lv_conf, lv_soa, lv_tia = tf.stop_gradient(lv_conf), tf.stop_gradient(lv_soa), tf.stop_gradient(lv_tia)

        facteur = 0.5 if self.mode_tache == 'lineaire' else 1.0
        w_conf = facteur * l_conf * tf.exp(-lv_conf) + 0.5 * lv_conf
        w_soa  = facteur * l_soa  * tf.exp(-lv_soa)  + 0.5 * lv_soa
        w_tia  = facteur * l_tia  * tf.exp(-lv_tia)  + 0.5 * lv_tia
        
        total_loss = w_conf + w_soa + w_tia
        if self.losses:
            total_loss += tf.add_n(self.losses)
            
        return total_loss, l_conf, l_soa, l_tia

    def train_step(self, data):
        """Exécute une étape d'entraînement avec ``GradientTape``.

        Args:
            data: Tuple ``(x, y)`` ou ``(x, y, sample_weight)``.

        Returns:
            dict[str, tf.Tensor]: Dictionnaire des pertes (``loss``,
                ``loss_conf``, ``loss_soa``, ``loss_tia``).
        """
        # 🟢 Tolérance au sample_weight
        x, y = data[0], data[1]
        sw = data[2] if len(data) > 2 else None
        
        with tf.GradientTape() as tape:
            total_loss, l_conf, l_soa, l_tia = self._compute_loss(x, y, sample_weight=sw, training=True)
            
        gradients = tape.gradient(total_loss, self.trainable_variables)
        grads_and_vars = [(g, v) for g, v in zip(gradients, self.trainable_variables) if g is not None]
        self.optimizer.apply_gradients(grads_and_vars)
        
        return {"loss": total_loss, "loss_conf": l_conf, "loss_soa": l_soa, "loss_tia": l_tia}

    def test_step(self, data):
        """Exécute une étape d'évaluation sans mise à jour des poids.

        Args:
            data: Tuple ``(x, y)`` ou ``(x, y, sample_weight)``.

        Returns:
            dict[str, tf.Tensor]: Dictionnaire des pertes (``loss``,
                ``loss_conf``, ``loss_soa``, ``loss_tia``).
        """
        x, y = data[0], data[1]
        sw = data[2] if len(data) > 2 else None
        total_loss, l_conf, l_soa, l_tia = self._compute_loss(x, y, sample_weight=sw, training=False)
        return {"loss": total_loss, "loss_conf": l_conf, "loss_soa": l_soa, "loss_tia": l_tia}
    
def constr_hybride_multitask(seq_len, n_chan, n_tab, mode, lr=0.0005, dropout_rate=0.4, dense_units=64, filters=64, lstm_units=64, nb_lstm=1, kernel_size=5):
    """Construit et compile un modèle hybride multi-tâches (Confiance, SoA, TiA).

    Partage un encodeur bimodal (CNN-LSTM + tabulaire) puis branche trois
    tours denses distinctes encapsulées dans ``HomoscedasticMTLModel``.

    Args:
        seq_len (int): Longueur de la séquence temporelle.
        n_chan (int): Nombre de canaux d'entrée ``X_brut``.
        n_tab (int): Nombre de variables tabulaires ``X_tab``.
        mode (str): Type de tâche (``"lineaire"``, ``"binaire"`` ou
            ``"multiclasse"``).
        lr (float, optional): Taux d'apprentissage Adam. Par défaut ``0.0005``.
        dropout_rate (float, optional): Taux de dropout sur la représentation
            partagée. Par défaut ``0.4``.
        dense_units (int, optional): Dimension de la couche partagée. Par défaut
            ``64``.
        filters (int, optional): Nombre de filtres de la seconde ``Conv1D``.
            Par défaut ``64``.
        lstm_units (int, optional): Nombre d'unités par couche ``LSTM``.
            Par défaut ``64``.
        nb_lstm (int, optional): Nombre de couches ``LSTM``. Par défaut ``1``.
        kernel_size (int, optional): Taille de noyau de la seconde ``Conv1D``.
            Par défaut ``5``.

    Returns:
        HomoscedasticMTLModel: Modèle multi-tâches compilé.
    """
    inp_raw = Input(shape=(seq_len, n_chan))
        
    idx_signaux, idx_masques = extraire_indices_canaux(n_chan)  # Vérification de la structure tensorielle

    signaux = Lambda(lambda t: tf.gather(t, idx_signaux, axis=-1))(inp_raw)
    masques = Lambda(lambda t: tf.gather(t, idx_masques, axis=-1))(inp_raw)
    signaux_norm = LayerNormalization(axis=-1)(signaux)

    x = concatenate([signaux_norm, masques], axis=-1)
    
    x = Conv1D(max(16, filters // 2), kernel_size * 2, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    x = Conv1D(filters, kernel_size, activation='mish', kernel_regularizer=l2(1e-4))(x)
    x = LayerNormalization(axis=-1)(x)
    
    for _ in range(nb_lstm):
        x = LSTM(lstm_units, return_sequences=True, kernel_regularizer=l2(1e-4))(x)

    out_avg = GlobalAveragePooling1D()(x)
    out_max = GlobalMaxPooling1D()(x)

    inp_tab = Input(shape=(n_tab,))
    y = Dense(32, activation='mish', kernel_regularizer=l2(1e-4))(inp_tab)
    y = LayerNormalization(axis=-1, name='ln_tab')(y); out_tab = Dropout(0.3)(y)

    z = concatenate([out_avg, out_max, out_tab])
    z = Dense(dense_units, activation='mish', kernel_regularizer=l2(1e-4))(z)
    shared_repr = Dropout(dropout_rate)(z)

    # --- TOURS D'EXPERTISE (Towers) ---
    tower_conf = Dense(16, activation='mish', name='tower_conf')(shared_repr)
    tower_soa  = Dense(16, activation='mish', name='tower_soa')(shared_repr)
    tower_tia  = Dense(16, activation='mish', name='tower_tia')(shared_repr)

    optimiseur_global = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    
    if mode == 'lineaire':
        out_conf = Dense(1, activation='linear', name='out_conf')(tower_conf)
        out_soa  = Dense(1, activation='linear', name='out_soa')(tower_soa)
        out_tia  = Dense(1, activation='linear', name='out_tia')(tower_tia)
    elif mode == 'binaire':
        out_conf = Dense(1, activation='sigmoid', name='out_conf')(tower_conf)
        out_soa  = Dense(1, activation='sigmoid', name='out_soa')(tower_soa)
        out_tia  = Dense(1, activation='sigmoid', name='out_tia')(tower_tia)
    else: 
        out_conf = Dense(3, activation='softmax', name='out_conf')(tower_conf)
        out_soa  = Dense(3, activation='softmax', name='out_soa')(tower_soa)
        out_tia  = Dense(3, activation='softmax', name='out_tia')(tower_tia)

    mod = HomoscedasticMTLModel(mode_tache=mode, inputs=[inp_raw, inp_tab], outputs=[out_conf, out_soa, out_tia])
    mod.compile(optimizer=optimiseur_global)
    return mod