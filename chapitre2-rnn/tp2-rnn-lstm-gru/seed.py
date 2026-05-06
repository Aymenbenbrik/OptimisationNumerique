"""
TP2 — RNN, GRU, LSTM (canevas étudiant)
=======================================

Module : Optimisation numérique — Chapitre 2
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Compléter les blocs marqués TODO. Les exercices 3, 4, 5 nécessitent
TensorFlow ; vous pouvez les exécuter sur Google Colab si TF n'est pas
installé localement.
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)


# =====================================================================
# Exercice 1 — Comptage de paramètres (RNN, GRU, LSTM)
# =====================================================================

def count_rnn(n_x, n_h):
    """P_RNN = n_h * (n_x + n_h + 1)."""
    # TODO
    raise NotImplementedError


def count_gru(n_x, n_h):
    """P_GRU = 3 * n_h * (n_x + n_h + 1)."""
    # TODO
    raise NotImplementedError


def count_lstm(n_x, n_h):
    """P_LSTM = 4 * n_h * (n_x + n_h + 1)."""
    # TODO
    raise NotImplementedError


def exercice1():
    # TODO (Q1) : remplir le tableau pour (50,32), (100,64), (300,128).
    # TODO (Q2) : créer modèle Keras (SimpleRNN, GRU, LSTM) et appeler
    #             m.summary() pour vérifier.
    pass


# =====================================================================
# Exercice 2 — RNN scalaire : vanishing / exploding
# =====================================================================

def rnn_scalar(w, T, h0=1.0):
    """h_t = w * h_{t-1}. Renvoie le tableau (T+1,) des h_t."""
    # TODO
    raise NotImplementedError


def clip_grad(g, tau):
    """Clipping du gradient scalaire à norme tau."""
    # TODO
    raise NotImplementedError


def exercice2():
    # TODO (Q2) : tracer |h_t| en log pour w in {0.9, 1.0, 1.1}, T=200
    # TODO (Q3) : simuler avec et sans clipping (tau=1) pour w=1.1
    # TODO (Q4) : RNN avec tanh, observer saturation
    pass


# =====================================================================
# Exercice 3 — Prédiction série temporelle (Keras requis)
# =====================================================================

def make_timeseries(n_points=2000, period=50, noise=0.1):
    """Génère s_t = sin(2*pi*t/period) + noise*epsilon."""
    t = np.arange(n_points)
    return np.sin(2 * np.pi * t / period) + noise * np.random.randn(n_points)


def make_windows(s, window=20):
    """Crée X (N, window, 1) et Y (N,) à partir de la série."""
    # TODO
    raise NotImplementedError


def exercice3():
    """Comparer SimpleRNN, GRU, LSTM sur la prédiction. Nécessite TF."""
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Sequential
        from tensorflow.keras.optimizers import Adam
        tf.random.set_seed(42)
    except ImportError:
        print("[exercice3] TensorFlow non disponible. Voir Colab.")
        return

    # TODO (Q1) : générer les données et splitter
    # TODO (Q2) : construire SimpleRNN(32), GRU(32), LSTM(32) + Dense(1)
    # TODO (Q3) : entraîner 20 epochs, tracer val_loss en log
    # TODO (Q4) : tracer prédictions sur 200 derniers points
    pass


# =====================================================================
# Exercice 4 — Classification many-to-one : parité
# =====================================================================

def make_parity_dataset(N=5000, T=50):
    """X (N, T, 1) binaire, Y (N,) parité."""
    # TODO
    raise NotImplementedError


def exercice4():
    """Comparer GRU(16) et LSTM(16) sur la parité. Nécessite TF."""
    try:
        import tensorflow as tf
    except ImportError:
        print("[exercice4] TensorFlow non disponible.")
        return
    # TODO
    pass


# =====================================================================
# Exercice 5 — Bonus : effet de la taille cachée
# =====================================================================

def exercice5():
    """val_loss en fonction de n_h ∈ {8,16,32,64,128}. Nécessite TF."""
    try:
        import tensorflow as tf
    except ImportError:
        print("[exercice5] TensorFlow non disponible.")
        return
    # TODO
    pass


# =====================================================================
if __name__ == "__main__":
    exercice1()
    exercice2()
    exercice3()
    exercice4()
    exercice5()
