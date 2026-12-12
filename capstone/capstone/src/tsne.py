"""Own implementation of t-SNE based on van der Maaten & Hinton (2008)."""

from __future__ import annotations

import numpy as np


def _pairwise_sq_dists(X: np.ndarray) -> np.ndarray:
    sum_sq = np.sum(X * X, axis=1)
    D = sum_sq[:, None] + sum_sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def _binary_search_perplexity(D: np.ndarray, perplexity: float, tol: float = 1e-5,
                              max_iter: int = 50) -> np.ndarray:
    """For each row, find the precision (beta = 1/(2 sigma^2)) that yields the target perplexity."""
    n = D.shape[0]
    log_target = np.log(perplexity)
    P = np.zeros_like(D)
    beta = np.ones(n)

    for i in range(n):
        beta_min, beta_max = -np.inf, np.inf
        Di = np.delete(D[i], i)
        b = 1.0
        for _ in range(max_iter):
            num = np.exp(-Di * b)
            sum_num = num.sum()
            if sum_num <= 0:
                sum_num = 1e-12
            H = np.log(sum_num) + b * (Di * num).sum() / sum_num
            diff = H - log_target
            if abs(diff) < tol:
                break
            if diff > 0:  # entropy too high => need higher beta
                beta_min = b
                b = b * 2.0 if beta_max == np.inf else (b + beta_max) / 2.0
            else:
                beta_max = b
                b = b / 2.0 if beta_min == -np.inf else (b + beta_min) / 2.0
        beta[i] = b
        Pi = np.zeros(n)
        Pi[np.arange(n) != i] = num / sum_num
        P[i] = Pi
    return P


class TSNE:
    """Custom t-SNE with momentum-based gradient descent.

    Parameters
    ----------
    n_components : int
    perplexity : float
    learning_rate : float
    n_iter : int
    early_exaggeration : float
        Factor applied to P during the first ``ee_iter`` iterations.
    ee_iter : int
    random_state : int or None
    """

    def __init__(self, n_components: int = 2, perplexity: float = 30.0,
                 learning_rate: float = 200.0, n_iter: int = 500,
                 early_exaggeration: float = 4.0, ee_iter: int = 100,
                 random_state: int | None = 42, verbose: bool = False):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.early_exaggeration = early_exaggeration
        self.ee_iter = ee_iter
        self.random_state = random_state
        self.verbose = verbose

    def fit_transform(self, X):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        # 1. Compute conditional probabilities and symmetrize -> P
        D = _pairwise_sq_dists(X)
        P_cond = _binary_search_perplexity(D, self.perplexity)
        P = (P_cond + P_cond.T) / (2.0 * n)
        P = np.maximum(P, 1e-12)

        # 2. Initialize Y from a small Gaussian
        Y = rng.normal(0.0, 1e-4, size=(n, self.n_components))
        dY = np.zeros_like(Y)

        # 3. Gradient descent with momentum and early exaggeration
        P_used = P * self.early_exaggeration
        momentum = 0.5
        gains = np.ones_like(Y)

        for it in range(self.n_iter):
            sumY = np.sum(Y * Y, axis=1)
            num = 1.0 / (1.0 + sumY[:, None] + sumY[None, :] - 2.0 * (Y @ Y.T))
            np.fill_diagonal(num, 0.0)
            Q = num / np.sum(num)
            Q = np.maximum(Q, 1e-12)

            PQ = P_used - Q
            grad = 4.0 * ((PQ * num) @ Y - np.diag((PQ * num).sum(axis=1)) @ Y)
            # Equivalent and faster:
            S = PQ * num
            grad = 4.0 * ((np.diag(S.sum(axis=1)) - S) @ Y)

            # Adaptive learning rates (gains)
            gains = (gains + 0.2) * ((grad > 0) != (dY > 0)) + (gains * 0.8) * ((grad > 0) == (dY > 0))
            gains = np.maximum(gains, 0.01)

            dY = momentum * dY - self.learning_rate * gains * grad
            Y = Y + dY
            Y = Y - Y.mean(axis=0)

            if it == self.ee_iter:
                P_used = P
                momentum = 0.8

            if self.verbose and (it % 50 == 0 or it == self.n_iter - 1):
                C = np.sum(P * np.log(P / Q))
                print(f"[t-SNE] iter {it:4d} | KL = {C:.4f}")

        self.embedding_ = Y
        return Y
