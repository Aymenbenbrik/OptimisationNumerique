"""
Projet final intégrateur — canevas étudiant
============================================

Module : Optimisation numérique
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Tâche : prévision multi-horizon d'une série temporelle synthétique,
en mobilisant les 3 chapitres :
  A) Optimiseur AdamW from scratch (Ch.1)
  B) Comparaison SimpleRNN / GRU / LSTM (Ch.2)
  C) LSTM + Attention / MHA (Ch.3)

Compléter les blocs marqués TODO. Reproductibilité : seed = 42.
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Sequential, Input
    from tensorflow.keras.layers import (
        SimpleRNN, GRU, LSTM, Dense, Attention, MultiHeadAttention,
    )
    tf.random.set_seed(42)
    HAS_TF = True
except ImportError:
    print("[seed] TensorFlow non disponible — exécuter sur Colab.")
    HAS_TF = False


# =====================================================================
# Données
# =====================================================================

def make_series(n=3000, period_long=50, period_short=7, noise=0.1):
    """Série synthétique multi-saisonnalité (cf. sujet)."""
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / period_long)
            + 0.5 * np.sin(2 * np.pi * t / period_short)
            + noise * np.random.randn(n))


def make_windows_multi_horizon(s, L=48, H=1):
    """X (N, L, 1), Y (N, H)."""
    N = len(s) - L - H + 1
    X = np.array([s[i:i + L] for i in range(N)])[..., None]
    Y = np.array([s[i + L:i + L + H] for i in range(N)])
    return X.astype(np.float32), Y.astype(np.float32)


def chrono_split(X, Y, train=0.7, val=0.15):
    n = len(X)
    n_tr = int(train * n)
    n_va = int((train + val) * n)
    return (X[:n_tr], Y[:n_tr]), (X[n_tr:n_va], Y[n_tr:n_va]), (X[n_va:], Y[n_va:])


# =====================================================================
# Partie A — AdamW from scratch
# =====================================================================

if HAS_TF:
    class AdamWFromScratch(tf.keras.optimizers.Optimizer):
        """AdamW (Loshchilov & Hutter, 2019) — implémentation pédagogique."""

        def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999,
                     epsilon=1e-8, weight_decay=0.01,
                     name="AdamWFromScratch", **kwargs):
            super().__init__(learning_rate=learning_rate, name=name, **kwargs)
            self.beta_1 = beta_1
            self.beta_2 = beta_2
            self.epsilon = epsilon
            self.weight_decay = weight_decay

        def build(self, var_list):
            super().build(var_list)
            # TODO : créer les accumulateurs m et v par variable.
            #        Utiliser self.add_variable_from_reference(...)
            raise NotImplementedError

        def update_step(self, gradient, variable, learning_rate):
            # TODO : implémenter la mise à jour AdamW :
            #   m_t = b1*m_{t-1} + (1-b1)*g
            #   v_t = b2*v_{t-1} + (1-b2)*g^2
            #   m_hat = m_t / (1 - b1^t)
            #   v_hat = v_t / (1 - b2^t)
            #   variable -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * variable)
            raise NotImplementedError


def partie_A():
    """Comparer Adam / Adam+L2 / AdamWFromScratch sur LSTM(32), h=1."""
    if not HAS_TF: return
    # TODO
    pass


# =====================================================================
# Partie B — RNN / GRU / LSTM, multi-horizon
# =====================================================================

def build_recurrent_model(layer_class, n_h, L, H):
    """Modèle simple : layer_class(n_h) -> Dense(H)."""
    if not HAS_TF: return None
    inp = Input(shape=(L, 1))
    x = layer_class(n_h)(inp)
    out = Dense(H)(x)
    return Model(inp, out)


def partie_B():
    """Comparer SimpleRNN/GRU/LSTM pour h ∈ {1, 5, 20}."""
    if not HAS_TF: return
    # TODO (B.1) : construire les 3 modèles (h=1), afficher summary, vérifier
    #              les paramètres avec les formules du Ch.2.
    # TODO (B.2) : entraîner et tracer val_loss.
    # TODO (B.3) : étendre à h ∈ {1, 5, 20}, tableau récap.
    pass


# =====================================================================
# Partie C — LSTM + attention
# =====================================================================

def build_lstm_attention(L, H, n_h=64):
    """LSTM(return_sequences) -> Attention([h,h]) -> Dense(H)."""
    if not HAS_TF: return None
    # TODO
    raise NotImplementedError


def build_lstm_mha(L, H, n_h=64, num_heads=4, key_dim=16):
    """LSTM(return_sequences) -> MHA(h,h) -> Dense(H)."""
    if not HAS_TF: return None
    # TODO
    raise NotImplementedError


def partie_C():
    """Comparer LSTM / LSTM+Attn / LSTM+MHA sur h=5, visualiser les poids."""
    if not HAS_TF: return
    # TODO (C.1, C.2) : construction et entraînement.
    # TODO (C.3) : extraire et visualiser les poids d'attention.
    pass


# =====================================================================
if __name__ == "__main__":
    if not HAS_TF:
        print("Installer TensorFlow (ou utiliser Google Colab) pour exécuter le projet.")
        sys.exit(0)
    partie_A()
    partie_B()
    partie_C()
