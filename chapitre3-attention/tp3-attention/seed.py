"""
TP3 — Attention et Transformers (canevas étudiant)
==================================================

Module : Optimisation numérique — Chapitre 3
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Compléter les blocs marqués TODO. Les exercices 1 à 5 sont en NumPy
pur. L'exercice 6 (bonus) nécessite TensorFlow.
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
# Exercice 1 — Self-attention from scratch + exemple chiffré 3x3
# =====================================================================

def softmax(x, axis=-1):
    # TODO : softmax stable numériquement
    raise NotImplementedError


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q : (n_q, d_k)
    K : (n_k, d_k)
    V : (n_k, d_v)
    mask : (n_q, n_k) avec 0/-1e9, ou None
    Retourne : Z (n_q, d_v), A (n_q, n_k)
    """
    # TODO
    raise NotImplementedError


def exercice1():
    # TODO (Q2) : reproduire l'exemple chiffré 3x3 du polycopié.
    # TODO (Q3) : vérifier que A.sum(axis=-1) ~ 1.
    pass


# =====================================================================
# Exercice 2 — Justification empirique du 1/sqrt(d_k)
# =====================================================================

def exercice2():
    # TODO (Q1) : pour chaque d_k, simuler N=10^4 paires (q, k) ~ N(0,1)
    # et estimer Var[q^T k] et Var[q^T k / sqrt(d_k)].

    # TODO (Q2) : tracer en log-log.

    # TODO (Q3) : pour d_k=256, montrer la saturation du softmax.
    pass


# =====================================================================
# Exercice 3 — Masque causal
# =====================================================================

def causal_mask(n):
    """Renvoie M (n, n) avec 0 sur le triangle inférieur (incl. diag)
    et -1e9 sur le triangle supérieur strict."""
    # TODO
    raise NotImplementedError


def exercice3():
    # TODO : générer Q, K, V (5, 4) aléatoires, appliquer attention
    # avec mask, vérifier que A est triangulaire inférieure.
    pass


# =====================================================================
# Exercice 4 — Multi-Head Attention from scratch
# =====================================================================

def split_heads(x, H):
    """(n, d) -> (H, n, d/H)."""
    # TODO
    raise NotImplementedError


def multi_head_attention(x, H, W_Q, W_K, W_V, W_O, mask=None):
    """
    x : (n, d)
    Renvoie : Z (n, d), A (H, n, n)
    """
    # TODO
    raise NotImplementedError


def exercice4():
    # TODO : tester avec n=4, d=8, H=2, vérifier les shapes et que
    # chaque ligne de A_h somme à 1.
    pass


# =====================================================================
# Exercice 5 — Bloc Transformer minimal
# =====================================================================

def layer_norm(x, gamma, beta, eps=1e-6):
    """LN sur le dernier axe."""
    # TODO
    raise NotImplementedError


def ffn(x, W1, b1, W2, b2):
    """ReLU(x W1 + b1) W2 + b2."""
    # TODO
    raise NotImplementedError


def transformer_block(x, params, H):
    """MHA -> Add&Norm -> FFN -> Add&Norm."""
    # TODO
    raise NotImplementedError


def exercice5():
    # TODO : test avec n=4, d=8, H=2, d_ff=32.
    pass


# =====================================================================
# Exercice 6 — Bonus : LSTM + self-attention (Keras)
# =====================================================================

def exercice6():
    """LSTM + Attention sur série temporelle. Nécessite TF."""
    try:
        import tensorflow as tf
    except ImportError:
        print("[exercice6] TensorFlow non disponible (voir Colab).")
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
    exercice6()
