"""Own implementation of PCA via eigendecomposition of the covariance matrix."""

from __future__ import annotations

import numpy as np


class PCA:
    """Principal Component Analysis built from scratch with NumPy.

    Parameters
    ----------
    n_components : int or None
        Number of components to keep. If None, keeps all.
    """

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        n_samples = Xc.shape[0]
        # Sample covariance matrix
        cov = (Xc.T @ Xc) / (n_samples - 1)
        # Symmetric => use eigh
        eig_vals, eig_vecs = np.linalg.eigh(cov)
        # Sort by descending eigenvalue
        order = np.argsort(eig_vals)[::-1]
        eig_vals = eig_vals[order]
        eig_vecs = eig_vecs[:, order]

        total_var = eig_vals.sum()
        self.explained_variance_ = eig_vals
        self.explained_variance_ratio_ = eig_vals / total_var if total_var > 0 else eig_vals

        if self.n_components is None:
            self.n_components_ = eig_vals.shape[0]
        else:
            self.n_components_ = int(self.n_components)
        self.components_ = eig_vecs[:, : self.n_components_].T  # shape (k, n_features)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
