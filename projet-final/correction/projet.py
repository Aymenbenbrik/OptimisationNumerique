"""
Projet final intégrateur — solution de référence
=================================================

Module : Optimisation numérique
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Solution de référence des 3 parties du projet :
  A) AdamW from scratch (sous-classe tf.keras.optimizers.Optimizer)
  B) SimpleRNN / GRU / LSTM, horizons {1, 5, 20}
  C) LSTM seul / LSTM + Attention / LSTM + MHA + visualisation des poids

Reproductibilité : np.random.seed(42), tf.random.set_seed(42).
Exécution attendue : ~10 min CPU (un peu plus avec MHA).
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
    print("[correction] TensorFlow non disponible. Exécuter sur Colab.")
    HAS_TF = False


# =====================================================================
# Données
# =====================================================================

def make_series(n=3000, period_long=50, period_short=7, noise=0.1):
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / period_long)
            + 0.5 * np.sin(2 * np.pi * t / period_short)
            + noise * np.random.randn(n))


def make_windows_multi_horizon(s, L=48, H=1):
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
        """AdamW (Loshchilov & Hutter, 2019), implémentation pédagogique."""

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
            self._m = []
            self._v = []
            for var in var_list:
                self._m.append(self.add_variable_from_reference(var, "m"))
                self._v.append(self.add_variable_from_reference(var, "v"))

        def update_step(self, gradient, variable, learning_rate):
            idx = self._get_variable_index(variable)
            m = self._m[idx]
            v = self._v[idx]
            t = tf.cast(self.iterations + 1, variable.dtype)

            b1 = tf.cast(self.beta_1, variable.dtype)
            b2 = tf.cast(self.beta_2, variable.dtype)
            eps = tf.cast(self.epsilon, variable.dtype)
            wd = tf.cast(self.weight_decay, variable.dtype)
            lr = tf.cast(learning_rate, variable.dtype)

            m.assign(b1 * m + (1 - b1) * gradient)
            v.assign(b2 * v + (1 - b2) * tf.square(gradient))

            m_hat = m / (1 - tf.pow(b1, t))
            v_hat = v / (1 - tf.pow(b2, t))

            update = m_hat / (tf.sqrt(v_hat) + eps) + wd * variable
            variable.assign_sub(lr * update)


def fit_lstm32(X_tr, Y_tr, X_va, Y_va, optimizer, epochs=30):
    tf.random.set_seed(42)
    m = Sequential([Input(shape=X_tr.shape[1:]), LSTM(32), Dense(Y_tr.shape[1])])
    m.compile(optimizer=optimizer, loss="mse")
    h = m.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
              epochs=epochs, batch_size=64, verbose=0)
    return m, h


def partie_A():
    print("=" * 60)
    print("Partie A — Comparaison Adam / Adam+L2 / AdamWFromScratch")
    print("=" * 60)
    if not HAS_TF: return

    s = make_series()
    X, Y = make_windows_multi_horizon(s, L=48, H=1)
    (X_tr, Y_tr), (X_va, Y_va), _ = chrono_split(X, Y)

    histories = {}
    # Adam pur
    _, h = fit_lstm32(X_tr, Y_tr, X_va, Y_va,
                      optimizer=tf.keras.optimizers.Adam(1e-3))
    histories["Adam"] = h.history["val_loss"]

    # Adam + L2 manuel : on rajoute la regularisation aux kernels
    tf.random.set_seed(42)
    m = Sequential([
        Input(shape=X_tr.shape[1:]),
        LSTM(32, kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        Dense(1, kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    h = m.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
              epochs=30, batch_size=64, verbose=0)
    histories["Adam+L2"] = h.history["val_loss"]

    # AdamW from scratch
    _, h = fit_lstm32(X_tr, Y_tr, X_va, Y_va,
                      optimizer=AdamWFromScratch(1e-3, weight_decay=0.01))
    histories["AdamW (custom)"] = h.history["val_loss"]

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, vl in histories.items():
        ax.semilogy(vl, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val_loss (mse)")
    ax.set_title("Partie A : Adam / Adam+L2 / AdamW custom")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("projet_A_optimizers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    for name, vl in histories.items():
        print(f"  {name:20s} val_loss final = {vl[-1]:.5f}")


# =====================================================================
# Partie B — SimpleRNN / GRU / LSTM, multi-horizon
# =====================================================================

def build_recurrent_model(layer_class, n_h, L, H):
    inp = Input(shape=(L, 1))
    x = layer_class(n_h)(inp)
    out = Dense(H)(x)
    return Model(inp, out)


def partie_B():
    print("=" * 60)
    print("Partie B — SimpleRNN / GRU / LSTM, h ∈ {1, 5, 20}")
    print("=" * 60)
    if not HAS_TF: return

    s = make_series()
    L, n_h = 48, 64
    horizons = [1, 5, 20]
    layers_dict = {"SimpleRNN": SimpleRNN, "GRU": GRU, "LSTM": LSTM}

    table = {}
    for H in horizons:
        X, Y = make_windows_multi_horizon(s, L=L, H=H)
        (X_tr, Y_tr), (X_va, Y_va), _ = chrono_split(X, Y)
        for name, cls in layers_dict.items():
            tf.random.set_seed(42)
            m = build_recurrent_model(cls, n_h, L, H)
            m.compile(optimizer=AdamWFromScratch(1e-3, weight_decay=0.01),
                      loss="mse")
            h = m.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                      epochs=30, batch_size=64, verbose=0)
            vl = h.history["val_loss"][-1]
            table[(name, H)] = vl
            print(f"  {name:10s} h={H:>2d}  val_loss = {vl:.5f}  "
                  f"params = {m.count_params()}")

    # Tableau final
    print(f"\n  {'':10s}  " + "  ".join(f"h={H:<5d}" for H in horizons))
    for name in layers_dict:
        line = f"  {name:10s}  "
        for H in horizons:
            line += f"{table[(name, H)]:7.4f}  "
        print(line)


# =====================================================================
# Partie C — LSTM + attention / MHA
# =====================================================================

def build_lstm_attention(L, H, n_h=64):
    inp = Input(shape=(L, 1))
    h = LSTM(n_h, return_sequences=True)(inp)
    a = Attention()([h, h])
    ctx = a[:, -1, :]
    out = Dense(H)(ctx)
    return Model(inp, out)


def build_lstm_mha(L, H, n_h=64, num_heads=4, key_dim=16):
    inp = Input(shape=(L, 1))
    h = LSTM(n_h, return_sequences=True)(inp)
    mha_layer = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)
    a, attn_w = mha_layer(h, h, return_attention_scores=True)
    ctx = a[:, -1, :]
    out = Dense(H)(ctx)
    full = Model(inp, out)
    # Modèle auxiliaire pour extraire les poids d'attention
    weights_model = Model(inp, attn_w)
    return full, weights_model


def partie_C():
    print("=" * 60)
    print("Partie C — LSTM / LSTM+Attn / LSTM+MHA, h=5")
    print("=" * 60)
    if not HAS_TF: return

    s = make_series()
    L, H = 48, 5
    X, Y = make_windows_multi_horizon(s, L=L, H=H)
    (X_tr, Y_tr), (X_va, Y_va), (X_te, Y_te) = chrono_split(X, Y)

    histories = {}

    # 1. LSTM seul
    tf.random.set_seed(42)
    m_lstm = build_recurrent_model(LSTM, 64, L, H)
    m_lstm.compile(optimizer=AdamWFromScratch(1e-3, weight_decay=0.01), loss="mse")
    h = m_lstm.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                   epochs=30, batch_size=64, verbose=0)
    histories["LSTM"] = h.history["val_loss"]

    # 2. LSTM + Attention()
    tf.random.set_seed(42)
    m_attn = build_lstm_attention(L, H)
    m_attn.compile(optimizer=AdamWFromScratch(1e-3, weight_decay=0.01), loss="mse")
    h = m_attn.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                   epochs=30, batch_size=64, verbose=0)
    histories["LSTM+Attn"] = h.history["val_loss"]

    # 3. LSTM + MHA
    tf.random.set_seed(42)
    m_mha, m_weights = build_lstm_mha(L, H, num_heads=4, key_dim=16)
    m_mha.compile(optimizer=AdamWFromScratch(1e-3, weight_decay=0.01), loss="mse")
    h = m_mha.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
                  epochs=30, batch_size=64, verbose=0)
    histories["LSTM+MHA"] = h.history["val_loss"]

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, vl in histories.items():
        ax.semilogy(vl, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val_loss")
    ax.set_title("Partie C : LSTM / LSTM+Attn / LSTM+MHA (h=5)")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("projet_C_attention.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    for name, vl in histories.items():
        print(f"  {name:12s} val_loss final = {vl[-1]:.5f}")

    # C.3 : extraction des poids MHA sur 5 fenêtres du test set
    sample = X_te[:5]
    A = m_weights.predict(sample, verbose=0)
    # A shape : (5, num_heads, L, L)
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for h_idx in range(4):
        for w_idx in range(5):
            ax = axes[h_idx, w_idx]
            ax.imshow(A[w_idx, h_idx], cmap="viridis")
            if h_idx == 0:
                ax.set_title(f"fenêtre {w_idx}", fontsize=9)
            if w_idx == 0:
                ax.set_ylabel(f"tête {h_idx}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    fig.savefig("projet_C_attention_weights.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures projet_C_*.png produites.")


# =====================================================================
if __name__ == "__main__":
    if not HAS_TF:
        print("Installer TensorFlow (ou utiliser Google Colab) pour exécuter le projet.")
        sys.exit(0)
    partie_A()
    partie_B()
    partie_C()
