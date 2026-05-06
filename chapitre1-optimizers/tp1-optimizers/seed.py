"""
TP1 — Optimiseurs (canevas étudiant)
====================================

Module : Optimisation numérique — Chapitre 1
Auteur : Aymen Ben Brik
Email  : aymen.benbrik@esprit.tn
Inst.  : Esprit School of Business

Ce script contient les SIGNATURES de fonctions à implémenter et le
code de visualisation déjà fourni. Compléter les blocs marqués TODO.

Dépendances : numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)


# =====================================================================
# Exercice 1 — EWMA et bias correction
# =====================================================================

def ewma(x, beta, bias_correction=True):
    """
    Calcule l'EWMA d'une suite x avec décroissance beta.

    Parameters
    ----------
    x : array-like, shape (T,)
    beta : float in (0, 1)
    bias_correction : bool

    Returns
    -------
    v : ndarray (T,)            EWMA brute
    v_hat : ndarray (T,)        EWMA corrigée du biais
    """
    # TODO (Q1) : implémenter la récurrence v_t = beta * v_{t-1} + (1-beta) * x_t
    # Indication : utiliser un float v_prev mis à jour dans une boucle for.
    raise NotImplementedError


def exercice1():
    # TODO (Q2) : reproduire l'exemple chiffré beta=0.9, x=(10,20,30).
    # Afficher v et v_hat. Vérifier v_3 = 5.61 et v_hat_3 ≈ 20.70.

    # TODO (Q3) : tracer x, mu=5 et v_t pour beta in {0.5, 0.9, 0.99}.

    # TODO (Q4) : tracer v_t et v_hat_t pour beta=0.99.

    pass


# =====================================================================
# Exercice 2 — Optimiseurs from scratch sur la quadratique 2D
# =====================================================================

def grad_quad(x):
    """Gradient de L(x) = 0.5*(x1^2 + 10*x2^2)."""
    # TODO (Q1) : retourner un ndarray de shape (2,)
    raise NotImplementedError


def gd(grad, x0, lr=0.1, n_iter=100):
    """Batch Gradient Descent. Retourne un tableau (n_iter+1, dim)."""
    # TODO
    raise NotImplementedError


def momentum(grad, x0, lr=0.1, beta=0.9, n_iter=100):
    """Momentum (heavy-ball, Polyak)."""
    # TODO
    raise NotImplementedError


def rmsprop(grad, x0, lr=0.1, beta=0.9, eps=1e-8, n_iter=100):
    """RMSProp (Hinton)."""
    # TODO
    raise NotImplementedError


def adam(grad, x0, lr=0.1, b1=0.9, b2=0.999, eps=1e-8, n_iter=100):
    """Adam (Kingma & Ba)."""
    # TODO
    raise NotImplementedError


def exercice2():
    x0 = np.array([10.0, 1.0])
    # TODO (Q3) : appeler les 4 optimiseurs et afficher les 5 premières
    # positions. Vérifier les valeurs du cours.
    pass


# =====================================================================
# Exercice 3 — Visualisation comparative
# =====================================================================

def plot_trajectories(trajs, labels, title, savepath=None):
    """Trace les courbes de niveau de la quadratique 2D + les
    trajectoires des optimiseurs (déjà fourni)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = np.linspace(-1, 11, 200)
    ys = np.linspace(-1.5, 1.5, 200)
    X, Y = np.meshgrid(xs, ys)
    Z = 0.5 * (X**2 + 10 * Y**2)
    levels = np.logspace(-2, 2, 12)
    ax.contour(X, Y, Z, levels=levels, colors="lightgray")
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for traj, label, c in zip(trajs, labels, colors):
        ax.plot(traj[:, 0], traj[:, 1], "-o", color=c, label=label,
                markersize=3, linewidth=1.2)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title(title); ax.legend()
    if savepath: fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.show()


def plot_loss(trajs, labels, title, savepath=None):
    """Trace L(x_t) en log pour chaque trajectoire (déjà fourni)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for traj, label, c in zip(trajs, labels, colors):
        loss = 0.5 * (traj[:, 0]**2 + 10 * traj[:, 1]**2)
        ax.plot(loss, color=c, label=label)
    ax.set_yscale("log"); ax.set_xlabel("itération"); ax.set_ylabel("$\\mathcal{L}$")
    ax.set_title(title); ax.legend()
    if savepath: fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.show()


def exercice3():
    # TODO : appeler gd/momentum/rmsprop/adam (n_iter=60), tracer.
    # TODO (Q4) : pour chaque optimiseur, calculer T tel que ||x_t|| < 1e-3
    pass


# =====================================================================
# Exercice 4 — Régression linéaire bruitée en mini-batch
# =====================================================================

def make_dataset(n=1000):
    X = np.random.uniform(-1, 1, n)
    eps = 0.1 * np.random.randn(n)
    Y = 3 * X + eps
    return X, Y


def grad_lin(w, X_batch, Y_batch):
    """Gradient de la MSE (1/2n) sum (w*x - y)^2 sur un mini-batch."""
    # TODO (Q1)
    raise NotImplementedError


def train_minibatch(optim_step, X, Y, w0=0.0, lr=0.05, batch_size=32, n_epochs=5):
    """
    optim_step : callable (w, g) -> w_new (encapsule l'état interne)
    Renvoie l'historique [loss_epoch_0, ..., loss_epoch_n_epochs].
    """
    # TODO (Q2-Q3) : boucle epochs/mini-batches, mélanger les indices.
    raise NotImplementedError


def exercice4():
    # TODO : entraîner les 4 optimiseurs et tracer la loss train par epoch.
    pass


# =====================================================================
# Exercice 5 — Bonus AdamW
# =====================================================================

def adamw(grad_no_l2, x0, lr=0.001, b1=0.9, b2=0.999, eps=1e-8,
          weight_decay=0.1, n_iter=1000):
    """AdamW : weight decay découplé.
    grad_no_l2 : gradient SANS la régularisation L2."""
    # TODO
    raise NotImplementedError


def exercice5():
    # TODO : régression ridge, comparer Adam (avec L2 dans le grad)
    # et AdamW (weight decay découplé).
    pass


# =====================================================================
if __name__ == "__main__":
    exercice1()
    exercice2()
    exercice3()
    exercice4()
    exercice5()
