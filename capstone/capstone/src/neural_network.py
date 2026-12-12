"""From-scratch NeuralNetwork (forward/backward, multiple activations, L2, early stopping)
plus a small sklearn-compatible wrapper for hyperparameter search.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


# ----------------------------- activations ----------------------------- #

def _relu(z):
    return np.maximum(0.0, z)


def _relu_grad(z):
    return (z > 0).astype(z.dtype)


def _tanh(z):
    return np.tanh(z)


def _tanh_grad(z):
    return 1.0 - np.tanh(z) ** 2


def _sigmoid(z):
    # Numerically stable sigmoid
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _sigmoid_grad(z):
    s = _sigmoid(z)
    return s * (1.0 - s)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _linear(z):
    return z


def _linear_grad(z):
    return np.ones_like(z)


_ACTIVATIONS = {
    "relu": (_relu, _relu_grad),
    "tanh": (_tanh, _tanh_grad),
    "sigmoid": (_sigmoid, _sigmoid_grad),
    "linear": (_linear, _linear_grad),
}


# ----------------------------- network ----------------------------- #

class NeuralNetwork:
    """Feed-forward neural network with mini-batch SGD.

    Parameters
    ----------
    layer_sizes : list[int]
        Includes input dim and output dim, e.g. ``[n_features, 64, 32, n_classes]``.
    activations : list[str]
        One activation per non-input layer. Last entry must be one of
        ``'softmax'`` (multi-class), ``'sigmoid'`` (binary scalar), ``'linear'`` (regression).
    l2_lambda : float
        L2 regularization strength.
    random_state : int
    """

    def __init__(self, layer_sizes, activations, l2_lambda: float = 0.0,
                 random_state: int = 42):
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("len(activations) must equal len(layer_sizes) - 1")
        self.layer_sizes = list(layer_sizes)
        self.activations = list(activations)
        self.l2_lambda = float(l2_lambda)
        self.random_state = random_state
        self._init_params()

    # ---- params ----
    def _init_params(self):
        rng = np.random.default_rng(self.random_state)
        self.weights_ = []
        self.biases_ = []
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            act = self.activations[i]
            # He init for relu, Xavier for tanh/sigmoid/softmax/linear
            if act == "relu":
                std = np.sqrt(2.0 / fan_in)
            else:
                std = np.sqrt(1.0 / fan_in)
            W = rng.normal(0.0, std, size=(fan_in, fan_out))
            b = np.zeros(fan_out)
            self.weights_.append(W)
            self.biases_.append(b)

    # ---- forward ----
    def _forward(self, X):
        a = X
        cache = {"a": [a], "z": []}
        for i, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = a @ W + b
            act = self.activations[i]
            if act == "softmax":
                a = _softmax(z)
            else:
                a = _ACTIVATIONS[act][0](z)
            cache["z"].append(z)
            cache["a"].append(a)
        return a, cache

    # ---- loss ----
    def _loss(self, y_pred, y_true):
        last_act = self.activations[-1]
        eps = 1e-12
        if last_act == "softmax":
            loss = -np.mean(np.sum(y_true * np.log(y_pred + eps), axis=1))
        elif last_act == "sigmoid":
            loss = -np.mean(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))
        else:  # linear -> MSE
            loss = float(np.mean((y_pred - y_true) ** 2))
        if self.l2_lambda > 0:
            l2 = sum(np.sum(W * W) for W in self.weights_)
            loss = loss + 0.5 * self.l2_lambda * l2
        return loss

    # ---- backward ----
    def _backward(self, cache, y_true):
        L = len(self.weights_)
        grads_W = [None] * L
        grads_b = [None] * L
        a_list = cache["a"]
        z_list = cache["z"]
        n = y_true.shape[0]

        last_act = self.activations[-1]
        a_out = a_list[-1]
        # dL/dz at output
        if last_act == "softmax":  # cross-entropy + softmax
            dz = (a_out - y_true) / n
        elif last_act == "sigmoid":  # binary cross-entropy + sigmoid
            dz = (a_out - y_true) / n
        else:  # linear + MSE
            dz = (2.0 / n) * (a_out - y_true)

        for i in reversed(range(L)):
            a_prev = a_list[i]
            grads_W[i] = a_prev.T @ dz + self.l2_lambda * self.weights_[i]
            grads_b[i] = dz.sum(axis=0)
            if i > 0:
                act_prev = self.activations[i - 1]
                if act_prev == "softmax":
                    raise ValueError("Softmax allowed only at the last layer.")
                dz = (dz @ self.weights_[i].T) * _ACTIVATIONS[act_prev][1](z_list[i - 1])
        return grads_W, grads_b

    # ---- training ----
    def fit(self, X, y, lr: float = 0.01, n_epochs: int = 500, batch_size: int | None = None,
            X_val=None, y_val=None, early_stopping: bool = False, patience: int = 20,
            verbose: bool = False, log_every: int = 50):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)

        self.history_ = {"train_loss": [], "val_loss": []}
        best_val = np.inf
        best_state = None
        bad_epochs = 0

        n = X.shape[0]
        if batch_size is None or batch_size >= n:
            batches = [(np.arange(n),)]
        else:
            batches = None  # Will be re-sampled each epoch

        for epoch in range(n_epochs):
            if batch_size is None or batch_size >= n:
                idx_groups = [np.arange(n)]
            else:
                perm = rng.permutation(n)
                idx_groups = [perm[i:i + batch_size] for i in range(0, n, batch_size)]

            for idx in idx_groups:
                Xb = X[idx]
                yb = y[idx]
                _, cache = self._forward(Xb)
                gW, gb = self._backward(cache, yb)
                for i in range(len(self.weights_)):
                    self.weights_[i] -= lr * gW[i]
                    self.biases_[i] -= lr * gb[i]

            # Track losses on full sets
            y_pred_full, _ = self._forward(X)
            train_loss = self._loss(y_pred_full, y)
            self.history_["train_loss"].append(train_loss)

            if X_val is not None and y_val is not None:
                y_val_pred, _ = self._forward(np.asarray(X_val, dtype=float))
                val_loss = self._loss(y_val_pred, np.asarray(y_val, dtype=float))
                self.history_["val_loss"].append(val_loss)

                if early_stopping:
                    if val_loss < best_val - 1e-6:
                        best_val = val_loss
                        best_state = (
                            [W.copy() for W in self.weights_],
                            [b.copy() for b in self.biases_],
                        )
                        bad_epochs = 0
                    else:
                        bad_epochs += 1
                        if bad_epochs >= patience:
                            if verbose:
                                print(f"[NN] Early stop at epoch {epoch} (best val loss {best_val:.4f}).")
                            break
            if verbose and (epoch % log_every == 0):
                msg = f"epoch {epoch:4d} | train loss {train_loss:.4f}"
                if X_val is not None:
                    msg += f" | val loss {self.history_['val_loss'][-1]:.4f}"
                print(msg)

        if early_stopping and best_state is not None:
            self.weights_, self.biases_ = best_state

        return self

    # ---- inference ----
    def predict_proba(self, X):
        out, _ = self._forward(np.asarray(X, dtype=float))
        return out

    def predict(self, X):
        last_act = self.activations[-1]
        out = self.predict_proba(X)
        if last_act == "softmax":
            return out.argmax(axis=1)
        if last_act == "sigmoid":
            return (out >= 0.5).astype(int)
        return out  # regression

    def hidden_activations(self, X, layer_index: int = -2):
        """Return activations of an internal layer (default = last hidden)."""
        X = np.asarray(X, dtype=float)
        _, cache = self._forward(X)
        # cache['a'][0] is input; cache['a'][-1] is output.
        # last hidden -> index = len(layer_sizes) - 2 == len(cache['a']) - 2
        if layer_index < 0:
            layer_index = len(cache["a"]) + layer_index
        return cache["a"][layer_index]


# ----------------------- sklearn-compatible wrappers ----------------------- #

class NNClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible wrapper for ``NeuralNetwork`` (classification only)."""

    def __init__(self, layer_sizes=None, activations=None, lr: float = 0.01,
                 n_epochs: int = 500, batch_size: int | None = None,
                 l2_lambda: float = 0.0, random_state: int = 42):
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        # one-hot
        y_ohe = np.zeros((len(y), n_classes))
        for i, c in enumerate(self.classes_):
            y_ohe[y == c, i] = 1.0
        self.model_ = NeuralNetwork(
            layer_sizes=self.layer_sizes,
            activations=self.activations,
            l2_lambda=self.l2_lambda,
            random_state=self.random_state,
        )
        self.model_.fit(X, y_ohe, lr=self.lr, n_epochs=self.n_epochs,
                        batch_size=self.batch_size, verbose=False)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        idx = self.model_.predict_proba(X).argmax(axis=1)
        return self.classes_[idx]


class NNRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-compatible regressor wrapper."""

    def __init__(self, layer_sizes=None, activations=None, lr: float = 0.01,
                 n_epochs: int = 500, batch_size: int | None = None,
                 l2_lambda: float = 0.0, random_state: int = 42):
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.model_ = NeuralNetwork(
            layer_sizes=self.layer_sizes,
            activations=self.activations,
            l2_lambda=self.l2_lambda,
            random_state=self.random_state,
        )
        self.model_.fit(X, y, lr=self.lr, n_epochs=self.n_epochs,
                        batch_size=self.batch_size, verbose=False)
        return self

    def predict(self, X):
        return self.model_.predict_proba(X).ravel()
