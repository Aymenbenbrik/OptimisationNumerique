"""
TP2 — RNN, GRU, LSTM (correction enseignant)
============================================

Module : Optimisation numérique — Chapitre 2
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Solution complète des 5 exercices. Les exercices 1 (calculs) et 2
(NumPy seul) sont exécutables sans TensorFlow. Les exercices 3, 4, 5
utilisent Keras et sont marqués HAS_TF=False sinon.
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
    from tensorflow.keras import layers, Sequential, Input
    from tensorflow.keras.optimizers import Adam
    tf.random.set_seed(42)
    HAS_TF = True
except ImportError:
    HAS_TF = False


# =====================================================================
# Exercice 1 — Comptage de paramètres
# =====================================================================

def count_rnn(n_x, n_h):
    return n_h * (n_x + n_h + 1)


def count_gru(n_x, n_h):
    return 3 * n_h * (n_x + n_h + 1)


def count_lstm(n_x, n_h):
    return 4 * n_h * (n_x + n_h + 1)


def exercice1():
    print("=" * 60)
    print("Exercice 1 -- Comptage de paramètres")
    print("=" * 60)
    configs = [(50, 32), (100, 64), (300, 128)]
    print(f"  {'n_x':>5} {'n_h':>5} {'RNN':>10} {'GRU':>10} {'LSTM':>10} {'ratio':>8}")
    for n_x, n_h in configs:
        r, g, l = count_rnn(n_x, n_h), count_gru(n_x, n_h), count_lstm(n_x, n_h)
        print(f"  {n_x:>5} {n_h:>5} {r:>10} {g:>10} {l:>10} {l/r:>8.2f}")

    if HAS_TF:
        print("\n  Vérification Keras (n_x=100, n_h=64) :")
        m_rnn = Sequential([Input(shape=(None, 100)), layers.SimpleRNN(64)])
        m_gru = Sequential([Input(shape=(None, 100)),
                            layers.GRU(64, reset_after=False)])
        m_lstm = Sequential([Input(shape=(None, 100)), layers.LSTM(64)])
        for name, m in [("SimpleRNN", m_rnn), ("GRU       ", m_gru),
                        ("LSTM      ", m_lstm)]:
            print(f"    {name} : {m.count_params()} params")
    else:
        print("  [TF non installé : Keras summary skipped]")


# =====================================================================
# Exercice 2 — RNN scalaire
# =====================================================================

def rnn_scalar(w, T, h0=1.0):
    h = np.zeros(T + 1)
    h[0] = h0
    for t in range(T):
        h[t + 1] = w * h[t]
    return h


def clip_grad(g, tau):
    norm = abs(g)
    if norm > tau:
        return g * tau / norm
    return g


def exercice2():
    print("=" * 60)
    print("Exercice 2 -- Vanishing / Exploding")
    print("=" * 60)

    # Q2 : tracer |h_t| en log pour 3 valeurs de w
    T = 200
    fig, ax = plt.subplots(figsize=(8, 4))
    for w, color in [(0.9, "tab:blue"), (1.0, "tab:green"), (1.1, "tab:red")]:
        h = rnn_scalar(w, T)
        ax.semilogy(np.abs(h) + 1e-30, color=color, label=f"w = {w}")
    ax.set_xlabel("t"); ax.set_ylabel("|h_t|")
    ax.set_title("RNN scalaire : vanishing / exploding")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("tp2_ex2_vanishing.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Vérification chiffrée
    h09 = rnn_scalar(0.9, 100)[100]
    h11 = rnn_scalar(1.1, 100)[100]
    print(f"  h_100(w=0.9) = {h09:.3e}  (attendu ~ 2.66e-5)")
    print(f"  h_100(w=1.1) = {h11:.3e}  (attendu ~ 1.38e+4)")

    # Q3 : effet du clipping
    T = 100
    w = 1.1
    h_no_clip = np.zeros(T + 1); h_no_clip[0] = 1.0
    h_clip = np.zeros(T + 1); h_clip[0] = 1.0
    for t in range(T):
        # mise à jour h_t = h_{t-1} - 0.1 * (w * h_{t-1})
        g_no = w * h_no_clip[t]
        g_yes = clip_grad(w * h_clip[t], tau=1.0)
        h_no_clip[t + 1] = h_no_clip[t] - 0.1 * g_no
        h_clip[t + 1] = h_clip[t] - 0.1 * g_yes
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(h_no_clip, color="tab:red", label="sans clipping")
    ax.plot(h_clip, color="tab:blue", label="avec clipping (tau=1)")
    ax.set_xlabel("t"); ax.set_ylabel("h_t")
    ax.set_title("Effet du gradient clipping (w=1.1)")
    ax.legend(); ax.grid(True, linestyle=":")
    fig.savefig("tp2_ex2_clipping.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Sans clipping : |h_100| = {abs(h_no_clip[-1]):.3e}")
    print(f"  Avec clipping : |h_100| = {abs(h_clip[-1]):.3e}")

    # Q4 : RNN avec tanh
    h = np.zeros(201); h[0] = 0.5
    w = 2.0
    for t in range(200):
        h[t + 1] = np.tanh(w * h[t])
    print(f"  Avec tanh, w=2.0 : |h_200| = {abs(h[-1]):.4f}  (borné par 1)")
    print("  -> figures tp2_ex2_*.png produites.")


# =====================================================================
# Exercice 3 — Prédiction série temporelle
# =====================================================================

def make_timeseries(n_points=2000, period=50, noise=0.1):
    t = np.arange(n_points)
    return np.sin(2 * np.pi * t / period) + noise * np.random.randn(n_points)


def make_windows(s, window=20):
    X = np.array([s[t:t + window] for t in range(len(s) - window)])
    Y = s[window:]
    return X[..., None], Y  # X shape (N, window, 1)


def exercice3():
    print("=" * 60)
    print("Exercice 3 -- Prédiction série temporelle")
    print("=" * 60)
    if not HAS_TF:
        print("  [TF non installé : exercice 3 skipped, voir Colab]")
        return

    s = make_timeseries()
    X, Y = make_windows(s, window=20)
    n_train = int(0.8 * len(X))
    X_tr, X_te = X[:n_train], X[n_train:]
    Y_tr, Y_te = Y[:n_train], Y[n_train:]

    histories = {}
    preds = {}
    for name, layer in [("SimpleRNN", layers.SimpleRNN),
                        ("GRU", layers.GRU),
                        ("LSTM", layers.LSTM)]:
        tf.random.set_seed(42)
        m = Sequential([Input(shape=(20, 1)), layer(32), layers.Dense(1)])
        m.compile(loss="mse", optimizer=Adam(1e-3))
        h = m.fit(X_tr, Y_tr, validation_data=(X_te, Y_te),
                  epochs=20, batch_size=32, verbose=0)
        histories[name] = h.history["val_loss"]
        preds[name] = m.predict(X_te[-200:], verbose=0).ravel()
        print(f"  {name:10s} val_loss final = {h.history['val_loss'][-1]:.5f}, "
              f"params = {m.count_params()}")

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, vl in histories.items():
        ax.semilogy(vl, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("val_loss (mse)")
    ax.set_title("Validation loss (sin + bruit)")
    ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("tp2_ex3_val_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(Y_te[-200:], color="black", linewidth=1, label="vérité")
    for name, p in preds.items():
        ax.plot(p, label=name, linewidth=0.8)
    ax.set_xlabel("t"); ax.set_ylabel("s_t")
    ax.set_title("Prédictions sur 200 derniers pas")
    ax.legend(); ax.grid(True, linestyle=":")
    fig.savefig("tp2_ex3_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures tp2_ex3_*.png produites.")


# =====================================================================
# Exercice 4 — Parité
# =====================================================================

def make_parity_dataset(N=5000, T=50):
    X = np.random.randint(0, 2, size=(N, T)).astype(np.float32)
    Y = (X.sum(axis=1) % 2).astype(np.float32)
    return X[..., None], Y


def exercice4():
    print("=" * 60)
    print("Exercice 4 -- Classification parité")
    print("=" * 60)
    if not HAS_TF:
        print("  [TF non installé : exercice 4 skipped]")
        return

    X, Y = make_parity_dataset(N=5000, T=50)
    n_tr = 4000
    X_tr, X_te = X[:n_tr], X[n_tr:]
    Y_tr, Y_te = Y[:n_tr], Y[n_tr:]

    for name, layer in [("GRU", layers.GRU), ("LSTM", layers.LSTM)]:
        tf.random.set_seed(42)
        m = Sequential([Input(shape=(50, 1)), layer(16),
                        layers.Dense(1, activation="sigmoid")])
        m.compile(loss="binary_crossentropy", optimizer=Adam(1e-3),
                  metrics=["accuracy"])
        h = m.fit(X_tr, Y_tr, validation_data=(X_te, Y_te),
                  epochs=30, batch_size=64, verbose=0)
        print(f"  {name:5s} val_acc final = {h.history['val_accuracy'][-1]:.3f}, "
              f"params = {m.count_params()}")


# =====================================================================
# Exercice 5 — Bonus : effet de n_h
# =====================================================================

def exercice5():
    print("=" * 60)
    print("Exercice 5 -- Effet de la taille cachée")
    print("=" * 60)
    if not HAS_TF:
        print("  [TF non installé : exercice 5 skipped]")
        return

    s = make_timeseries()
    X, Y = make_windows(s, window=20)
    n_tr = int(0.8 * len(X))
    X_tr, X_te = X[:n_tr], X[n_tr:]
    Y_tr, Y_te = Y[:n_tr], Y[n_tr:]

    results = {}
    for name, layer in [("SimpleRNN", layers.SimpleRNN),
                        ("GRU", layers.GRU),
                        ("LSTM", layers.LSTM)]:
        results[name] = []
        for n_h in [8, 16, 32, 64, 128]:
            tf.random.set_seed(42)
            m = Sequential([Input(shape=(20, 1)), layer(n_h), layers.Dense(1)])
            m.compile(loss="mse", optimizer=Adam(1e-3))
            h = m.fit(X_tr, Y_tr, validation_data=(X_te, Y_te),
                      epochs=20, batch_size=32, verbose=0)
            results[name].append(h.history["val_loss"][-1])
            print(f"  {name:10s} n_h={n_h:3d}  val_loss = "
                  f"{h.history['val_loss'][-1]:.5f}  params={m.count_params()}")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, vals in results.items():
        ax.semilogy([8, 16, 32, 64, 128], vals, "-o", label=name)
    ax.set_xlabel("n_h (taille cachée)"); ax.set_ylabel("val_loss finale")
    ax.set_title("Effet de la taille cachée (20 epochs)")
    ax.set_xscale("log", base=2); ax.legend(); ax.grid(True, which="both", linestyle=":")
    fig.savefig("tp2_ex5_hidden_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figure tp2_ex5_hidden_size.png produite.")


# =====================================================================
if __name__ == "__main__":
    exercice1()
    exercice2()
    exercice3()
    exercice4()
    exercice5()
