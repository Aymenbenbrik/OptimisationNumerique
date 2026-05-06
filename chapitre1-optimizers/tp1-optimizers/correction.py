"""
TP1 -- Optimiseurs (correction enseignant)
=========================================

Module : Optimisation numérique -- Chapitre 1
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Solution complète des 5 exercices du TP1. Reproductible
(np.random.seed(42)). Génère 4 figures PNG.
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
# Exercice 1 -- EWMA et bias correction
# =====================================================================

def ewma(x, beta, bias_correction=True):
    x = np.asarray(x, dtype=float)
    v = np.zeros_like(x)
    v_hat = np.zeros_like(x)
    v_prev = 0.0
    for t, xt in enumerate(x, start=1):
        v_t = beta * v_prev + (1 - beta) * xt
        v[t - 1] = v_t
        v_hat[t - 1] = v_t / (1 - beta ** t) if bias_correction else v_t
        v_prev = v_t
    return v, v_hat


def exercice1():
    print("=" * 60)
    print("Exercice 1 -- EWMA et bias correction")
    print("=" * 60)

    # Q2 -- Reproduction de l'exemple chiffré
    x_demo = np.array([10.0, 20.0, 30.0])
    v, v_hat = ewma(x_demo, beta=0.9)
    print(f"  x       = {x_demo}")
    print(f"  v       = {np.round(v, 4)}      (attendu : [1.0, 2.9, 5.61])")
    print(f"  v_hat   = {np.round(v_hat, 4)}  (attendu ~= [10.0, 15.263, 20.702])")

    # Q3 -- Signal bruité, comparaison de beta
    T = 200
    x = 5 + np.random.randn(T)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, color="lightgray", linewidth=0.8, label="signal $x_t$")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.8, label="$\\mu = 5$")
    for beta, color in zip([0.5, 0.9, 0.99], ["tab:blue", "tab:orange", "tab:red"]):
        v_brut, _ = ewma(x, beta, bias_correction=False)
        ax.plot(v_brut, color=color, label=f"$v_t$, $\\beta={beta}$")
    ax.set_xlabel("t"); ax.set_ylabel("valeur")
    ax.set_title("EWMA pour différents $\\beta$ (bias non corrigé)")
    ax.legend()
    fig.savefig("tp1_ex1_ewma_beta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Q4 -- Effet de la bias correction pour beta=0.99
    v, v_hat = ewma(x, beta=0.99)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, color="lightgray", linewidth=0.8, label="signal $x_t$")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.8, label="$\\mu = 5$")
    ax.plot(v, color="tab:blue", label="$v_t$ (brut)")
    ax.plot(v_hat, color="tab:red", label="$\\widehat{v}_t$ (corrigé)")
    ax.set_xlabel("t"); ax.set_ylabel("valeur")
    ax.set_title("Bias correction sur EWMA $\\beta=0.99$")
    ax.legend()
    fig.savefig("tp1_ex1_bias_correction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures tp1_ex1_*.png produites.")


# =====================================================================
# Exercice 2 -- Optimiseurs from scratch sur la quadratique 2D
# =====================================================================

def grad_quad(x):
    return np.array([x[0], 10.0 * x[1]])


def gd(grad, x0, lr=0.1, n_iter=100):
    x = np.array(x0, dtype=float)
    traj = [x.copy()]
    for _ in range(n_iter):
        x = x - lr * grad(x)
        traj.append(x.copy())
    return np.array(traj)


def momentum(grad, x0, lr=0.1, beta=0.9, n_iter=100):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    traj = [x.copy()]
    for _ in range(n_iter):
        g = grad(x)
        v = beta * v + (1 - beta) * g
        x = x - lr * v
        traj.append(x.copy())
    return np.array(traj)


def rmsprop(grad, x0, lr=0.1, beta=0.9, eps=1e-8, n_iter=100):
    x = np.array(x0, dtype=float)
    s = np.zeros_like(x)
    traj = [x.copy()]
    for _ in range(n_iter):
        g = grad(x)
        s = beta * s + (1 - beta) * g ** 2
        x = x - lr * g / (np.sqrt(s) + eps)
        traj.append(x.copy())
    return np.array(traj)


def adam(grad, x0, lr=0.1, b1=0.9, b2=0.999, eps=1e-8, n_iter=100):
    x = np.array(x0, dtype=float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    traj = [x.copy()]
    for t in range(1, n_iter + 1):
        g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        traj.append(x.copy())
    return np.array(traj)


def exercice2():
    print("=" * 60)
    print("Exercice 2 -- Optimiseurs from scratch")
    print("=" * 60)
    x0 = np.array([10.0, 1.0])
    for name, fn in [("GD       ", gd), ("Momentum ", momentum),
                     ("RMSProp  ", rmsprop), ("Adam     ", adam)]:
        traj = fn(grad_quad, x0, n_iter=5)
        print(f"  {name} : {np.round(traj[:5], 4).tolist()}")


# =====================================================================
# Exercice 3 -- Visualisation comparative
# =====================================================================

def exercice3():
    print("=" * 60)
    print("Exercice 3 -- Visualisation comparative")
    print("=" * 60)
    x0 = np.array([10.0, 1.0])
    n = 200
    trajs = [
        gd(grad_quad, x0, n_iter=n),
        momentum(grad_quad, x0, n_iter=n),
        rmsprop(grad_quad, x0, n_iter=n),
        adam(grad_quad, x0, n_iter=n),
    ]
    labels = ["GD", "Momentum", "RMSProp", "Adam"]

    # Trajectoires sur courbes de niveau
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.linspace(-1, 11, 200)
    ys = np.linspace(-1.5, 1.5, 200)
    X, Y = np.meshgrid(xs, ys)
    Z = 0.5 * (X ** 2 + 10 * Y ** 2)
    ax.contour(X, Y, Z, levels=np.logspace(-2, 2, 12), colors="lightgray")
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for traj, lbl, c in zip(trajs, labels, colors):
        ax.plot(traj[:, 0], traj[:, 1], "-o", color=c, label=lbl,
                markersize=3, linewidth=1.2)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("Trajectoires des 4 optimiseurs (200 itérations)")
    ax.legend()
    fig.savefig("tp1_ex3_trajectoires.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Loss en log
    fig, ax = plt.subplots(figsize=(8, 4))
    for traj, lbl, c in zip(trajs, labels, colors):
        loss = 0.5 * (traj[:, 0] ** 2 + 10 * traj[:, 1] ** 2)
        ax.plot(loss, color=c, label=lbl)
    ax.set_yscale("log"); ax.set_xlabel("itération"); ax.set_ylabel("$\\mathcal{L}$")
    ax.set_title("Évolution de la loss")
    ax.legend()
    fig.savefig("tp1_ex3_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # T tel que ||x_t|| < 1e-3
    print(f"  Itérations pour ||x|| < 1e-3 (sur n_iter={n}) :")
    for traj, lbl in zip(trajs, labels):
        norms = np.linalg.norm(traj, axis=1)
        idx = np.argmax(norms < 1e-3) if np.any(norms < 1e-3) else -1
        print(f"    {lbl:10s} : {idx if idx >= 0 else f'non atteint en {n} it.'}")


# =====================================================================
# Exercice 4 -- Régression linéaire bruitée en mini-batch
# =====================================================================

def make_dataset(n=1000):
    X = np.random.uniform(-1, 1, n)
    eps = 0.1 * np.random.randn(n)
    Y = 3 * X + eps
    return X, Y


def grad_lin(w, Xb, Yb):
    return np.mean((w * Xb - Yb) * Xb)


def train_minibatch(step_fn, X, Y, w0=0.0, lr=0.05,
                    batch_size=32, n_epochs=5):
    n = len(X)
    w = float(w0)
    state = {}  # accumulateurs (m, v, s) selon optimiseur
    losses_per_epoch = []
    losses_per_epoch.append(0.5 * np.mean((w * X - Y) ** 2))
    for epoch in range(n_epochs):
        idx = np.random.permutation(n)
        for k in range(0, n, batch_size):
            B = idx[k:k + batch_size]
            g = grad_lin(w, X[B], Y[B])
            w = step_fn(w, g, state, lr)
        losses_per_epoch.append(0.5 * np.mean((w * X - Y) ** 2))
    return w, losses_per_epoch


def step_gd(w, g, state, lr):
    return w - lr * g


def step_momentum(w, g, state, lr, beta=0.9):
    state["v"] = beta * state.get("v", 0.0) + (1 - beta) * g
    return w - lr * state["v"]


def step_rmsprop(w, g, state, lr, beta=0.9, eps=1e-8):
    state["s"] = beta * state.get("s", 0.0) + (1 - beta) * g ** 2
    return w - lr * g / (np.sqrt(state["s"]) + eps)


def step_adam(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    state.setdefault("t", 0); state["t"] += 1
    state["m"] = b1 * state.get("m", 0.0) + (1 - b1) * g
    state["v"] = b2 * state.get("v", 0.0) + (1 - b2) * g ** 2
    m_hat = state["m"] / (1 - b1 ** state["t"])
    v_hat = state["v"] / (1 - b2 ** state["t"])
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)


def exercice4():
    print("=" * 60)
    print("Exercice 4 -- Régression linéaire mini-batch")
    print("=" * 60)
    X, Y = make_dataset(n=1000)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, step, c in [("GD", step_gd, "tab:blue"),
                          ("Momentum", step_momentum, "tab:orange"),
                          ("RMSProp", step_rmsprop, "tab:green"),
                          ("Adam", step_adam, "tab:red")]:
        np.random.seed(42)  # pour avoir le même mélange
        w_final, losses = train_minibatch(step, X, Y, lr=0.05)
        ax.plot(losses, "-o", color=c, label=f"{name} (w_final={w_final:.3f})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss train")
    ax.set_title("Régression linéaire mini-batch (4 optimiseurs)")
    ax.legend()
    fig.savefig("tp1_ex4_loss_minibatch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figure tp1_ex4_loss_minibatch.png produite.")


# =====================================================================
# Exercice 5 -- Bonus AdamW
# =====================================================================

def adam_l2(grad_no_l2, x0, lr=0.001, b1=0.9, b2=0.999, eps=1e-8,
            weight_decay=0.1, n_iter=1000):
    """Adam + L2 (régularisation injectée dans le gradient, NON découplée)."""
    x = float(x0)
    m = 0.0; v = 0.0
    for t in range(1, n_iter + 1):
        g = grad_no_l2(x) + weight_decay * x  # L2 dans le gradient
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        m_hat = m / (1 - b1 ** t); v_hat = v / (1 - b2 ** t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
    return x


def adamw(grad_no_l2, x0, lr=0.001, b1=0.9, b2=0.999, eps=1e-8,
          weight_decay=0.1, n_iter=1000):
    """AdamW : weight decay découplé."""
    x = float(x0)
    m = 0.0; v = 0.0
    for t in range(1, n_iter + 1):
        g = grad_no_l2(x)  # PAS de régularisation dans le gradient
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        m_hat = m / (1 - b1 ** t); v_hat = v / (1 - b2 ** t)
        x = x - lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * x)
    return x


def exercice5():
    print("=" * 60)
    print("Exercice 5 -- Bonus AdamW")
    print("=" * 60)
    np.random.seed(42)
    X, Y = make_dataset(n=1000)
    n = len(X)
    grad_no_l2 = lambda w: np.mean((w * X - Y) * X)
    w_adam  = adam_l2(grad_no_l2, x0=0.0, lr=0.001, weight_decay=0.1, n_iter=2000)
    w_adamw = adamw(grad_no_l2,   x0=0.0, lr=0.001, weight_decay=0.1, n_iter=2000)
    print(f"  Adam + L2  : w_final = {w_adam:.4f}")
    print(f"  AdamW      : w_final = {w_adamw:.4f}")
    print("  (différence faible en 1D, mais notable sur réseaux profonds)")


# =====================================================================
if __name__ == "__main__":
    exercice1()
    exercice2()
    exercice3()
    exercice4()
    exercice5()
