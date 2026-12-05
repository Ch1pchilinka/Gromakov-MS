"""MLP-M and MLP-Cutoff from Tsang, Cheng and Liu's NID experiments.

The architecture, Adam settings and initialization follow the authors' PyTorch
example at https://github.com/mtsang/neural-interaction-detection
(commit ae974e16816da3e34e62a259376fef00d97f93e4), under Apache-2.0;
see ../detectors/NID_LICENSE for the full license text. As in the previous
project, validation MSE is averaged over objects and the best checkpoint is
restored even when training reaches its epoch limit. This is a training model;
interaction scoring is delegated to the existing detector, never duplicated.
"""

import itertools
from numbers import Integral, Real

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, validate_data
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..detectors.nid import nid_interactions

__all__ = ["PaperMLPMRegressor", "nid_scores"]

MAIN_LAYERS = (140, 100, 60, 20)
UNIVARIATE_LAYERS = (10, 10, 10)


def _mlp(sizes, *, output_bias=True):
    layers = []
    for n_in, n_out in itertools.pairwise(sizes[:-1]):
        layers.extend((nn.Linear(n_in, n_out), nn.ReLU()))
    layers.append(nn.Linear(sizes[-2], sizes[-1], bias=output_bias))
    return nn.Sequential(*layers)


class _PaperNetwork(nn.Module):
    def __init__(self, n_features, interactions, hidden_sizes, univariate_sizes):
        super().__init__()
        self.interactions = interactions
        # Keep the author's registration/initialization and summation order.
        if interactions is None:
            self.interaction_mlp = _mlp((n_features, *hidden_sizes, 1))
        else:
            self.interaction_mlps = nn.ModuleList(
                _mlp((len(group), *hidden_sizes, 1)) for group in interactions
            )
        self.univariate_mlps = nn.ModuleList(
            _mlp((1, *univariate_sizes, 1), output_bias=False)
            for _ in range(n_features)
        )

    def forward(self, X):
        main_effects = sum(net(X[:, [j]]) for j, net in enumerate(self.univariate_mlps))
        if self.interactions is None:
            return self.interaction_mlp(X) + main_effects
        return (
            sum(
                net(X[:, list(group)])
                for group, net in zip(self.interactions, self.interaction_mlps)
            )
            + main_effects
        )


class PaperMLPMRegressor(RegressorMixin, BaseEstimator):
    """Paper MLP-M with separate one-dimensional main-effect networks.

    ``interactions=None`` trains one full interaction network. Explicit groups
    such as ``((0, 1), (2, 3))`` train MLP-Cutoff: one network per group, plus
    all main-effect networks. ``interactions=()`` is an additive model.

    L1 penalizes only interaction-network weight matrices; Adam's L2 weight
    decay applies to all parameters. Features and the target are standardized
    using training rows only. Validation is mandatory and chooses the retained
    epoch. ``sample_weight`` is explicitly unsupported.

    ``weight_matrices_`` contains only the full interaction network in
    ``(out_features, in_features)`` order, as required by NID. Cutoff has no
    single full network and therefore exposes an empty tuple instead.

    ``device`` accepts ``'cpu'``, ``'cuda'`` or ``'auto'``. Explicit unavailable
    CUDA raises at fit; a CUDA-capable PyTorch build is required to use it.
    Prediction can fall back to CPU. Fitted networks and
    best checkpoints reside in RAM on CPU between calls. No files are saved.
    """

    def __init__(
        self,
        *,
        l1=5e-5,
        l2=0.0,
        max_epochs=100,
        patience=5,
        learning_rate=0.01,
        batch_size=100,
        random_state=42,
        interactions=None,
        hidden_layer_sizes=MAIN_LAYERS,
        univariate_layer_sizes=UNIVARIATE_LAYERS,
        device="cpu",
    ):
        self.l1 = l1
        self.l2 = l2
        self.max_epochs = max_epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        self.interactions = interactions
        self.hidden_layer_sizes = hidden_layer_sizes
        self.univariate_layer_sizes = univariate_layer_sizes
        self.device = device

    @staticmethod
    def _layers(value, name):
        if (
            not isinstance(value, (tuple, list))
            or not value
            or any(
                isinstance(n, bool) or not isinstance(n, Integral) or n < 1
                for n in value
            )
        ):
            raise ValueError(
                f"{name} must be a nonempty tuple/list of positive integers"
            )
        return tuple(map(int, value))

    def _validated_groups(self, n_features):
        self.hidden_layer_sizes_ = self._layers(
            self.hidden_layer_sizes, "hidden_layer_sizes"
        )
        self.univariate_layer_sizes_ = self._layers(
            self.univariate_layer_sizes, "univariate_layer_sizes"
        )
        for name in ("max_epochs", "batch_size", "patience"):
            value = getattr(self, name)
            minimum = 0 if name == "patience" else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("learning_rate", "l1", "l2"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
                or name == "learning_rate"
                and value == 0
            ):
                requirement = "positive" if name == "learning_rate" else "nonnegative"
                raise ValueError(f"{name} must be finite and {requirement}")
        if (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or not 0 <= self.random_state < 2**32
        ):
            raise ValueError("random_state must be an integer in [0, 2**32)")
        if self.interactions is None:
            return None
        groups = []
        for supplied in self.interactions:
            if any(
                isinstance(j, bool) or not isinstance(j, Integral) for j in supplied
            ):
                raise ValueError("Interaction indices must be integers")
            group = tuple(sorted(map(int, supplied)))
            if (
                len(group) < 2
                or len(set(group)) != len(group)
                or group[0] < 0
                or group[-1] >= n_features
            ):
                raise ValueError(
                    "Each interaction must contain distinct valid indices, size >= 2"
                )
            if group in groups:
                raise ValueError("Duplicate interaction")
            groups.append(group)
        return tuple(groups)

    def _resolve_device(self, *, for_fit):
        if not isinstance(self.device, str) or self.device not in (
            "cpu",
            "cuda",
            "auto",
        ):
            raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
        if self.device != "cpu" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if self.device == "cuda" and for_fit:
            raise RuntimeError(
                "device='cuda' requested, but CUDA is unavailable in PyTorch"
            )
        return torch.device("cpu")

    def fit(self, X, y, *, validation_data=None, sample_weight=None):
        """Fit with an explicit held-out validation set; restore its best epoch."""
        if sample_weight is not None:
            raise NotImplementedError("Paper MLP-M does not implement sample_weight")
        if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
            raise ValueError(
                "Provide validation_data=(X_val, y_val) for early stopping"
            )
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        if not np.isfinite(y).all():
            raise ValueError("Training y must be finite")
        groups = self._validated_groups(X.shape[1])
        device = self._resolve_device(for_fit=True)
        X_val = check_array(validation_data[0], dtype=np.float64)
        y_val = np.asarray(validation_data[1], dtype=np.float64)
        if (
            X_val.shape[1] != X.shape[1]
            or y_val.shape != (len(X_val),)
            or not np.isfinite(y_val).all()
        ):
            raise ValueError(
                "Validation data must be finite, aligned and match the training feature count"
            )

        self.x_scaler_ = StandardScaler().fit(X)
        self.y_scaler_ = StandardScaler().fit(y.reshape(-1, 1))
        features = self.x_scaler_.transform(X).astype(np.float32)
        targets = self.y_scaler_.transform(y.reshape(-1, 1)).astype(np.float32)
        validation_X = self.x_scaler_.transform(X_val).astype(np.float32)
        validation_y = self.y_scaler_.transform(y_val.reshape(-1, 1)).astype(np.float32)
        if not all(
            np.isfinite(a).all()
            for a in (features, targets, validation_X, validation_y)
        ):
            raise ValueError("Standardized values exceed float32 range")
        self.interactions_ = groups
        self.training_samples_, self.validation_samples_ = len(X), len(X_val)
        self.fit_device_ = self.device_ = str(device)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            cuda_devices = (
                list(range(torch.cuda.device_count())) if device.type == "cuda" else []
            )
            with torch.random.fork_rng(devices=cuda_devices):
                torch.random.default_generator.manual_seed(int(self.random_state))
                if cuda_devices:
                    torch.cuda.manual_seed_all(int(self.random_state))
                self.model_ = _PaperNetwork(
                    X.shape[1],
                    groups,
                    self.hidden_layer_sizes_,
                    self.univariate_layer_sizes_,
                ).to(device)
                train = DataLoader(
                    TensorDataset(
                        torch.from_numpy(features), torch.from_numpy(targets)
                    ),
                    batch_size=int(self.batch_size),
                    shuffle=True,
                )
                validation = DataLoader(
                    TensorDataset(
                        torch.from_numpy(validation_X), torch.from_numpy(validation_y)
                    ),
                    batch_size=int(self.batch_size),
                    shuffle=False,
                )
                optimizer = torch.optim.Adam(
                    self.model_.parameters(),
                    lr=float(self.learning_rate),
                    weight_decay=float(self.l2),
                )
                self.history_ = []
                best, checkpoint, stale, best_epoch = np.inf, None, 0, 0
                self.stopped_early_ = False
                for epoch in range(1, int(self.max_epochs) + 1):
                    self.model_.train()
                    train_sse = 0.0
                    for inputs, outputs in train:
                        inputs, outputs = inputs.to(device), outputs.to(device)
                        optimizer.zero_grad()
                        loss = torch.mean((self.model_(inputs) - outputs) ** 2)
                        penalty = sum(
                            parameter.abs().sum()
                            for name, parameter in self.model_.named_parameters()
                            if "interaction_mlp" in name and "weight" in name
                        )
                        (loss + float(self.l1) * penalty).backward()
                        optimizer.step()
                        train_sse += float(loss.detach()) * len(inputs)
                    self.model_.eval()
                    validation_sse = 0.0
                    with torch.no_grad():
                        for inputs, outputs in validation:
                            errors = (
                                self.model_(inputs.to(device)) - outputs.to(device)
                            ) ** 2
                            validation_sse += float(errors.sum())
                    train_mse, validation_mse = (
                        train_sse / len(X),
                        validation_sse / len(X_val),
                    )
                    if not np.isfinite(train_mse) or not np.isfinite(validation_mse):
                        raise ValueError("Nonfinite paper MLP-M loss")
                    improved = validation_mse < best
                    self.history_.append(
                        {
                            "epoch": epoch,
                            "train_mse": train_mse,
                            "validation_mse": validation_mse,
                            "improved": bool(improved),
                        }
                    )
                    if improved:
                        best, best_epoch, stale = validation_mse, epoch, 0
                        checkpoint = {
                            key: value.detach().cpu().clone()
                            for key, value in self.model_.state_dict().items()
                        }
                    else:
                        stale += 1
                        if stale > self.patience:  # Author's strict >, not >=.
                            self.stopped_early_ = True
                            break
                self.model_.load_state_dict(checkpoint)
                self.model_.cpu().eval()
                self.best_epoch_, self.n_iter_ = int(best_epoch), len(self.history_)
                self.best_validation_mse_ = float(best)
                self.loss_curve_ = [row["train_mse"] for row in self.history_]
                self.validation_loss_curve_ = [
                    row["validation_mse"] for row in self.history_
                ]
                self.weight_matrices_ = (
                    tuple(
                        layer.weight.detach().cpu().numpy().copy()
                        for layer in self.model_.interaction_mlp
                        if isinstance(layer, nn.Linear)
                    )
                    if groups is None
                    else ()
                )
        finally:
            try:
                if hasattr(self, "model_"):
                    self.model_.cpu()
            finally:
                torch.set_num_threads(previous_threads)
        return self

    def predict(self, X):
        """Return predictions in the original target scale."""
        check_is_fitted(self, ["model_", "x_scaler_", "best_epoch_"])
        X = validate_data(self, X, reset=False, dtype=np.float64)
        features = self.x_scaler_.transform(X).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Prediction values exceed float32 range")
        previous_threads = torch.get_num_threads()
        device = self._resolve_device(for_fit=False)
        self.prediction_device_ = str(device)
        self.prediction_device_fallback_ = (
            device.type == "cpu" and self.device == "cuda"
        )
        try:
            torch.set_num_threads(1)
            self.model_.to(device).eval()
            with torch.no_grad():
                predictions = np.concatenate(
                    [
                        self.model_(
                            torch.from_numpy(features[start : start + 4096]).to(device)
                        )
                        .cpu()
                        .numpy()
                        for start in range(0, len(features), 4096)
                    ]
                )
        finally:
            try:
                self.model_.cpu()
            finally:
                torch.set_num_threads(previous_threads)
        return self.y_scaler_.inverse_transform(predictions).reshape(-1)


def nid_scores(model, *, max_order=3, pairwise=False, prune=True):
    """Return descending original NID scores through the existing detector.

    For all pairs use ``max_order=2, pairwise=True``. Higher-order mode uses
    the author's greedy pruning by default. Scores are zero-based feature
    tuples; main-effect subnetworks are deliberately excluded.
    """
    if isinstance(model, PaperMLPMRegressor):
        check_is_fitted(model, ["weight_matrices_"])
        if model.interactions_ is not None:
            raise ValueError(
                "NID scores require full MLP-M; MLP-Cutoff has separate group networks"
            )
    return nid_interactions(model, max_order=max_order, pairwise=pairwise, prune=prune)
