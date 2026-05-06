"""
TP3 — Attention et Transformers (correction enseignant)
========================================================

Module : Optimisation numérique — Chapitre 3
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Solution complète. Les exercices 1 à 5 sont en NumPy pur (testés).
L'exercice 6 utilise TensorFlow et est skipped si TF absent.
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
    HAS_TF = True
except ImportError:
    HAS_TF = False


# =====================================================================
# Exercice 1 — Self-attention from scratch
# =====================================================================

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    A = softmax(scores, axis=-1)
    Z = A @ V
    return Z, A


def exercice1():
    print("=" * 60)
    print("Exercice 1 -- Self-attention 3x3")
    print("=" * 60)
    Q = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    K = Q.copy()
    V = np.array([[10, 0], [0, 10], [5, 5]], dtype=float)

    Z, A = scaled_dot_product_attention(Q, K, V)
    print("  A =")
    print(np.round(A, 4))
    print("  Z =")
    print(np.round(Z, 4))
    print(f"  A.sum(axis=-1) = {np.round(A.sum(axis=-1), 16)}  (attendu: 1, 1, 1)")
    # Vérifications
    assert np.allclose(A.sum(axis=-1), 1.0, atol=1e-12)
    assert np.allclose(A[0], [0.4011, 0.1978, 0.4011], atol=1e-3)
    assert np.allclose(Z[0], [6.017, 3.983], atol=1e-3)
    print("  -> vérifications OK.")


# =====================================================================
# Exercice 2 — Variance des scores
# =====================================================================

def exercice2():
    print("=" * 60)
    print("Exercice 2 -- Variance des scores (Monte-Carlo)")
    print("=" * 60)
    N = 10_000
    d_ks = [1, 4, 16, 64, 256, 1024]
    var_raw = []
    var_scaled = []
    for d_k in d_ks:
        q = np.random.randn(N, d_k)
        k = np.random.randn(N, d_k)
        s = (q * k).sum(axis=1)
        var_raw.append(s.var(ddof=1))
        var_scaled.append((s / np.sqrt(d_k)).var(ddof=1))
        print(f"  d_k = {d_k:>5d}  Var[q.k] = {var_raw[-1]:>9.2f}  "
              f"Var[q.k/sqrt(d)] = {var_scaled[-1]:>6.4f}")

    # Plot log-log
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(d_ks, var_raw, "o-", label=r"$\mathrm{Var}[q^T k]$")
    ax.loglog(d_ks, var_scaled, "s-", label=r"$\mathrm{Var}[q^T k / \sqrt{d_k}]$")
    ax.loglog(d_ks, d_ks, "k--", alpha=0.4, label="$y = d_k$")
    ax.set_xlabel("$d_k$"); ax.set_ylabel("variance empirique")
    ax.set_title("Variance des scores en fonction de $d_k$")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("tp3_ex2_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Q3 : saturation softmax
    d_k = 256
    q = np.random.randn(d_k)
    Ks = np.random.randn(5, d_k)
    s_raw = Ks @ q
    s_scaled = s_raw / np.sqrt(d_k)
    sm_raw = softmax(s_raw)
    sm_scaled = softmax(s_scaled)
    print(f"\n  d_k = {d_k}")
    print(f"  scores bruts            : {np.round(s_raw, 2)}")
    print(f"  scores / sqrt(d_k)      : {np.round(s_scaled, 3)}")
    print(f"  softmax(scores)         : {np.round(sm_raw, 4)}")
    print(f"  softmax(scores/sqrt(d)) : {np.round(sm_scaled, 4)}")
    print("  -> figure tp3_ex2_variance.png produite.")


# =====================================================================
# Exercice 3 — Masque causal
# =====================================================================

def causal_mask(n):
    return np.triu(np.ones((n, n)), k=1) * (-1e9)


def exercice3():
    print("=" * 60)
    print("Exercice 3 -- Masque causal")
    print("=" * 60)
    n, d = 5, 4
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    M = causal_mask(n)
    Z, A = scaled_dot_product_attention(Q, K, V, mask=M)
    print("  A (arrondi à 3 décimales) =")
    print(np.round(A, 3))

    # Vérification triangulaire inférieure
    upper_max = np.max(np.triu(A, k=1))
    print(f"  max(A_{{i,j}}, j>i) = {upper_max:.2e}  (attendu: ~0)")
    assert upper_max < 1e-9
    print("  -> A est triangulaire inférieure.")

    # Visualisation
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(A, cmap="Blues", vmin=0)
    ax.set_xlabel("clé j"); ax.set_ylabel("requête i")
    ax.set_title("Matrice d'attention causale")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig("tp3_ex3_causal_mask.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figure tp3_ex3_causal_mask.png produite.")


# =====================================================================
# Exercice 4 — Multi-Head Attention
# =====================================================================

def split_heads(x, H):
    n, d = x.shape
    return x.reshape(n, H, d // H).transpose(1, 0, 2)


def multi_head_attention(x, H, W_Q, W_K, W_V, W_O, mask=None):
    Q = x @ W_Q
    K = x @ W_K
    V = x @ W_V
    Qh = split_heads(Q, H)
    Kh = split_heads(K, H)
    Vh = split_heads(V, H)
    n = x.shape[0]
    d_k = Q.shape[1] // H
    Zh = np.zeros((H, n, d_k))
    Ah = np.zeros((H, n, n))
    for h in range(H):
        Zh[h], Ah[h] = scaled_dot_product_attention(Qh[h], Kh[h], Vh[h], mask)
    Z = Zh.transpose(1, 0, 2).reshape(n, H * d_k)  # concat
    return Z @ W_O, Ah


def exercice4():
    print("=" * 60)
    print("Exercice 4 -- Multi-Head Attention")
    print("=" * 60)
    n, d, H = 4, 8, 2
    x = np.random.randn(n, d)
    W_Q = np.random.randn(d, d) * 0.1
    W_K = np.random.randn(d, d) * 0.1
    W_V = np.random.randn(d, d) * 0.1
    W_O = np.random.randn(d, d) * 0.1

    Z, A = multi_head_attention(x, H, W_Q, W_K, W_V, W_O)
    print(f"  Z.shape = {Z.shape}  (attendu: ({n}, {d}))")
    print(f"  A.shape = {A.shape}  (attendu: ({H}, {n}, {n}))")
    sums = A.sum(axis=-1)
    print(f"  A.sum(axis=-1) ~ 1 ?  max écart = {np.max(np.abs(sums - 1)):.2e}")
    assert Z.shape == (n, d)
    assert A.shape == (H, n, n)
    assert np.allclose(sums, 1.0, atol=1e-12)

    # Avec mask causal
    Z_c, A_c = multi_head_attention(x, H, W_Q, W_K, W_V, W_O,
                                    mask=causal_mask(n))
    upper = np.max(np.triu(A_c, k=1))
    print(f"  Avec mask causal : max(A_h)_{{i,j>i}} = {upper:.2e}  (attendu: ~0)")
    print("  -> MHA OK.")


# =====================================================================
# Exercice 5 — Bloc Transformer
# =====================================================================

def layer_norm(x, gamma, beta, eps=1e-6):
    mu = x.mean(axis=-1, keepdims=True)
    sig2 = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(sig2 + eps) * gamma + beta


def ffn(x, W1, b1, W2, b2):
    return np.maximum(0.0, x @ W1 + b1) @ W2 + b2


def transformer_block(x, params, H):
    z, _ = multi_head_attention(x, H,
        params["WQ"], params["WK"], params["WV"], params["WO"])
    h = layer_norm(x + z, params["g1"], params["b1"])
    f = ffn(h, params["W1"], params["bf1"], params["W2"], params["bf2"])
    return layer_norm(h + f, params["g2"], params["b2"])


def exercice5():
    print("=" * 60)
    print("Exercice 5 -- Bloc Transformer")
    print("=" * 60)
    n, d, H, d_ff = 4, 8, 2, 32
    x = np.random.randn(n, d)
    params = {
        "WQ": np.random.randn(d, d) * 0.1,
        "WK": np.random.randn(d, d) * 0.1,
        "WV": np.random.randn(d, d) * 0.1,
        "WO": np.random.randn(d, d) * 0.1,
        "g1": np.ones(d), "b1": np.zeros(d),
        "g2": np.ones(d), "b2": np.zeros(d),
        "W1": np.random.randn(d, d_ff) * 0.1,
        "bf1": np.zeros(d_ff),
        "W2": np.random.randn(d_ff, d) * 0.1,
        "bf2": np.zeros(d),
    }
    Y = transformer_block(x, params, H)
    print(f"  Y.shape = {Y.shape}  (attendu: ({n}, {d}))")

    # Q4 : LayerNorm avec gamma=1, beta=0 -> moyenne 0, variance 1
    z = np.random.randn(3, 8)
    z_norm = layer_norm(z, np.ones(8), np.zeros(8))
    print(f"  LN moyenne sur dernier axe = {np.round(z_norm.mean(axis=-1), 4)}  (~0)")
    print(f"  LN variance sur dernier axe = {np.round(z_norm.var(axis=-1), 4)}  (~1)")
    assert np.allclose(z_norm.mean(axis=-1), 0, atol=1e-6)
    assert np.allclose(z_norm.var(axis=-1), 1, atol=1e-3)
    print("  -> bloc Transformer OK.")


# =====================================================================
# Exercice 6 — LSTM + Attention (Keras)
# =====================================================================

def exercice6():
    print("=" * 60)
    print("Exercice 6 -- LSTM + Attention (Keras)")
    print("=" * 60)
    if not HAS_TF:
        print("  [TF non installé : exercice 6 skipped, voir Colab]")
        return

    from tensorflow.keras import layers, Model
    from tensorflow.keras.layers import Input, LSTM, Dense, Attention, MultiHeadAttention
    from tensorflow.keras.optimizers import Adam
    tf.random.set_seed(42)

    # Données
    t = np.arange(0, 1500)
    s = np.sin(0.02 * t) + 0.3 * np.sin(0.1 * t) + 0.1 * np.random.randn(len(t))

    L = 32
    X = np.array([s[i:i+L] for i in range(len(s) - L)])[..., None]
    Y = s[L:]
    n_tr = int(0.8 * len(X))
    X_tr, X_te, Y_tr, Y_te = X[:n_tr], X[n_tr:], Y[:n_tr], Y[n_tr:]

    histories = {}
    for name, build in [
        ("LSTM",
         lambda: Model(inp := Input(shape=(L, 1)),
                       Dense(1)(LSTM(64)(inp)))),
        ("LSTM+Attn",
         lambda: (
             lambda inp: Model(inp,
                 Dense(1)(Attention()([LSTM(64, return_sequences=True)(inp),
                                       LSTM(64, return_sequences=True)(inp)])[:, -1, :])
             ))(Input(shape=(L, 1)))),
        ("LSTM+MHA",
         lambda: (
             lambda inp, h: Model(inp,
                 Dense(1)(MultiHeadAttention(num_heads=4, key_dim=16)(h, h)[:, -1, :])
             ))(Input(shape=(L, 1)),
                LSTM(64, return_sequences=True)(Input(shape=(L, 1)))))
    ]:
        m = build()
        m.compile(optimizer=Adam(1e-3), loss="mse")
        h = m.fit(X_tr, Y_tr, validation_data=(X_te, Y_te),
                  epochs=20, batch_size=32, verbose=0)
        histories[name] = h.history["val_loss"]
        print(f"  {name:10s} val_loss final = {h.history['val_loss'][-1]:.5f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, vl in histories.items():
        ax.semilogy(vl, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val_loss")
    ax.set_title("LSTM vs LSTM+Attn vs LSTM+MHA")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("tp3_ex6_val_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figure tp3_ex6_val_loss.png produite.")


# =====================================================================
if __name__ == "__main__":
    exercice1()
    exercice2()
    exercice3()
    exercice4()
    exercice5()
    exercice6()
