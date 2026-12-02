"""Optional PyTorch Elman RNN for independent tabular feature sequences.

Each row is (number_of_features, 1), in the fitted column order. Hidden state
starts at zero for every row; CSV row order is never treated as traffic time.
PyTorch is imported only when fitting or predicting with this estimator.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

LOGGER = logging.getLogger(__name__)


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "RNN requires PyTorch. Run: python -m pip install -r requirements-rnn.txt"
        ) from exc
    return torch


def add_rnn_arguments(parser, *, include_device=True):
    group = parser.add_argument_group("optional RNN")
    group.add_argument("--rnn-hidden-size", type=int, default=32)
    group.add_argument("--rnn-num-layers", type=int, default=1)
    group.add_argument("--rnn-epochs", type=int, default=30)
    group.add_argument("--rnn-batch-size", type=int, default=512)
    group.add_argument("--rnn-learning-rate", type=float, default=0.001)
    group.add_argument("--rnn-patience", type=int, default=5)
    if include_device:
        group.add_argument("--rnn-device", choices=("cpu", "gpu"), default="cpu")


def rnn_parameters(args):
    return {name: getattr(args, "rnn_" + name, default) for name, default in (
        ("hidden_size", 32), ("num_layers", 1), ("epochs", 30),
        ("batch_size", 512), ("learning_rate", 0.001), ("patience", 5))}


def save_rnn_history(model, output_path):
    """Save optimization evidence alongside the existing model artifacts."""
    import pandas as pd
    from ddos_iot.utils import write_json

    pd.DataFrame(model.history_).to_csv(output_path / "training_history.csv", index=False)
    write_json(output_path / "rnn_training.json", {
        "architecture": "Elman RNN (tanh) + linear classifier + softmax",
        "sequence_axis": "features_within_one_row",
        "temporal_traffic_model": False,
        "feature_order": list(getattr(model, "feature_names_in_", [])),
        "best_epoch": model.best_epoch_, "epochs_run": model.n_iter_,
        "fit_rows": model.fit_rows_, "validation_rows": model.validation_rows_,
        "training_device": model.training_device_, "prediction_device": "cpu",
        "torch_version": require_torch().__version__,
        "parameters": model.get_params(),
    })


class RNNClassifier(ClassifierMixin, BaseEstimator):
    """Scaled feature-sequence classifier with weighted loss and early stopping.

    Validation may be provided explicitly (multiclass) or split from training
    (binary). Neither scaling nor optimization sees held-out validation rows.
    Serialized weights are CPU numpy arrays; inference always uses CPU.
    """

    def __init__(self, hidden_size=32, num_layers=1, epochs=30, batch_size=512,
                 learning_rate=0.001, patience=5, validation_fraction=0.2,
                 random_state=42, device="cpu", gpu_id=0):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.device = device
        self.gpu_id = gpu_id

    def _make_network(self, torch):
        return torch.nn.ModuleDict({
            "rnn": torch.nn.RNN(1, self.hidden_size, self.num_layers, batch_first=True),
            "head": torch.nn.Linear(self.hidden_size, len(self.classes_)),
        })

    @staticmethod
    def _logits(network, values):
        _, hidden = network["rnn"](values.unsqueeze(-1))
        return network["head"](hidden[-1])

    def _validate_parameters(self):
        for name in ("hidden_size", "num_layers", "epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"RNN {name} must be a positive integer.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("RNN learning_rate must be finite and positive.")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("RNN validation_fraction must be in [0, 1).")
        if self.device not in ("cpu", "gpu") or not isinstance(self.gpu_id, int) or self.gpu_id < 0:
            raise ValueError("RNN device must be cpu/gpu, with a nonnegative gpu_id.")

    def fit(self, X, y, sample_weight=None, validation=None, validation_weight=None):
        self._validate_parameters()
        torch = require_torch()
        if self.device == "gpu" and not torch.cuda.is_available():
            raise RuntimeError("RNN GPU requested but CUDA is unavailable. Use CPU or install CUDA PyTorch.")
        values, labels = validate_data(self, X, y, dtype=np.float32)
        self.encoder_ = LabelEncoder().fit(labels)
        self.classes_ = self.encoder_.classes_
        if len(self.classes_) < 2:
            raise ValueError("RNN requires at least two training classes.")
        labels = self.encoder_.transform(labels)
        weights = self._weights(sample_weight, len(labels))
        fit = np.arange(len(labels))
        valid_values = valid_labels = valid_weights = None
        if validation is not None:
            valid_values = validate_data(self, validation[0], reset=False, dtype=np.float32)
            valid_labels = self.encoder_.transform(np.asarray(validation[1]))
            if len(valid_values) != len(valid_labels):
                raise ValueError("Validation features and labels must have equal lengths.")
            valid_weights = self._weights(validation_weight, len(valid_labels))
        elif self.validation_fraction:
            fit, valid = train_test_split(fit, test_size=self.validation_fraction,
                                         stratify=labels, random_state=self.random_state)
            valid_values, valid_labels, valid_weights = values[valid], labels[valid], weights[valid]
        if len(np.unique(labels[fit])) != len(self.classes_):
            raise ValueError("The RNN fitting split must contain every class.")
        self.scaler_ = StandardScaler().fit(values[fit])
        train_values = self.scaler_.transform(values[fit]).astype(np.float32)
        train_labels, train_weights = labels[fit], self._weights(weights[fit], len(fit))
        if valid_values is not None:
            valid_values = self.scaler_.transform(valid_values).astype(np.float32)
        self.fit_rows_ = len(fit)
        self.validation_rows_ = 0 if valid_values is None else len(valid_values)
        device = f"cuda:{self.gpu_id}" if self.device == "gpu" else "cpu"
        rng = np.random.default_rng(self.random_state)
        self.history_ = []
        best_loss, stale, best_state = float("inf"), 0, None
        # Isolate initialization from other estimators' random number streams.
        cuda_devices = [self.gpu_id] if self.device == "gpu" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.random_state)
            network = self._make_network(torch).to(device)
            optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
            for epoch in range(1, self.epochs + 1):
                network.train()
                order = rng.permutation(len(fit))
                total_loss = total_weight = 0.0
                for start in range(0, len(order), self.batch_size):
                    indices = order[start:start + self.batch_size]
                    batch_weights = torch.as_tensor(train_weights[indices], device=device)
                    if batch_weights.sum().item() == 0:
                        continue
                    batch = torch.as_tensor(train_values[indices], device=device)
                    target = torch.as_tensor(train_labels[indices], device=device)
                    optimizer.zero_grad()
                    losses = torch.nn.functional.cross_entropy(self._logits(network, batch), target, reduction="none")
                    weighted_sum = (losses * batch_weights).sum()
                    loss = weighted_sum / batch_weights.sum()
                    if not torch.isfinite(loss):
                        raise RuntimeError("RNN loss is non-finite; check inputs or reduce learning rate.")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                    optimizer.step()
                    total_loss += weighted_sum.item()
                    total_weight += batch_weights.sum().item()
                row = {"epoch": epoch, "train_loss": total_loss / total_weight}
                if valid_values is not None:
                    row["validation_loss"] = self._loss(torch, network, valid_values, valid_labels, valid_weights, device)
                    if row["validation_loss"] < best_loss:
                        best_loss, stale = row["validation_loss"], 0
                        best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
                        self.best_epoch_ = epoch
                    else:
                        stale += 1
                else:
                    self.best_epoch_ = epoch
                self.history_.append(row)
                LOGGER.info("RNN epoch %s/%s: %s", epoch, self.epochs, row)
                if stale >= self.patience:
                    break
            if best_state is not None:
                network.load_state_dict(best_state)
            self.state_dict_ = {key: value.detach().cpu().numpy().copy() for key, value in network.state_dict().items()}
        self.n_iter_ = len(self.history_)
        self.training_device_ = device
        # Do not persist a GPU context or a pickled torch module.
        self.__dict__.pop("_network", None)
        return self

    @staticmethod
    def _weights(weights, length):
        values = np.ones(length, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        if values.shape != (length,) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise ValueError("RNN weights must match rows, be finite/nonnegative, and have a positive sum.")
        return values

    def _loss(self, torch, network, values, labels, weights, device):
        network.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size):
                batch = slice(start, start + self.batch_size)
                logits = self._logits(network, torch.as_tensor(values[batch], device=device))
                losses = torch.nn.functional.cross_entropy(logits, torch.as_tensor(labels[batch], device=device), reduction="none")
                total += (losses * torch.as_tensor(weights[batch], device=device)).sum().item()
        result = total / float(weights.sum())
        if not np.isfinite(result):
            raise RuntimeError("RNN validation loss is non-finite.")
        return result

    def predict_proba(self, X):
        check_is_fitted(self, "state_dict_")
        values = validate_data(self, X, reset=False, dtype=np.float32)
        torch = require_torch()
        if not hasattr(self, "_network"):
            with torch.random.fork_rng(devices=[]):
                self._network = self._make_network(torch)
            self._network.load_state_dict({key: torch.from_numpy(value) for key, value in self.state_dict_.items()})
            self._network.eval()
        output = []
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size):
                batch = self.scaler_.transform(values[start:start + self.batch_size]).astype(np.float32)
                output.append(torch.softmax(self._logits(self._network, torch.from_numpy(batch)), dim=1).numpy())
        return np.concatenate(output)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_network", None)
        return state
