"""Neural networks on (channels x samples) windows.

`cnn1d` and `cnn_lstm` port the original Keras architectures. `eegnet` (Lawhern et
al., 2018) is added because it was designed for small cross-subject EEG datasets: it
has a few thousand weights where the original CNN has about 395k for 1.6k windows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from drowsiness.data.dataset import N_CHANNELS, N_SAMPLES

# Fixed so that results do not depend on how many cores the machine has.
torch.set_num_threads(2)


def _conv_stack() -> list[nn.Module]:
    layers: list[nn.Module] = []
    for c_in, c_out in ((N_CHANNELS, 32), (32, 64)):
        layers += [nn.Conv1d(c_in, c_out, 3), nn.ReLU(), nn.BatchNorm1d(c_out)]
        layers += [nn.MaxPool1d(2), nn.Dropout(0.4)]
    return layers


class CNN1D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        steps = ((N_SAMPLES - 2) // 2 - 2) // 2
        self.net = nn.Sequential(
            *_conv_stack(),
            nn.Flatten(),
            nn.Linear(64 * steps, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(*_conv_stack())
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(self.conv(x).transpose(1, 2))
        return self.head(h[-1]).squeeze(-1)


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018), with its two linear filters applied in swapped order.

    The original runs f1 temporal filters over all 30 channels and then combines the
    channels spatially. Both steps are linear, so doing the spatial step first gives the
    same output with about 15x less convolution work, which matters without a GPU. The
    batch norm between them only rescales each filter and is dropped as redundant.
    """

    def __init__(self, f1: int = 8, depth: int = 2, kernel: int = 64, dropout: float = 0.5):
        super().__init__()
        f2 = f1 * depth
        self.depth = depth
        self.spatial = nn.Conv1d(N_CHANNELS, f2, 1, bias=False)
        self.temporal = nn.Conv1d(1, f1, kernel, bias=False)  # each shared by `depth` outputs
        self.pad = nn.ZeroPad1d(((kernel - 1) // 2, kernel // 2))
        self.net = nn.Sequential(
            nn.BatchNorm1d(f2),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Dropout(dropout),
            nn.ZeroPad1d((7, 8)),
            nn.Conv1d(f2, f2, 16, groups=f2, bias=False),
            nn.Conv1d(f2, f2, 1, bias=False),
            nn.BatchNorm1d(f2),
            nn.ELU(),
            nn.AvgPool1d(8),
            nn.Dropout(dropout),
            nn.Flatten(),
            nn.Linear(f2 * (N_SAMPLES // 32), 1),
        )

    def filtered(self, x: torch.Tensor) -> torch.Tensor:
        kernels = self.temporal.weight.repeat_interleave(self.depth, dim=0)
        return nn.functional.conv1d(self.pad(self.spatial(x)), kernels, groups=len(kernels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.filtered(x)).squeeze(-1)


ARCHITECTURES: dict[str, type[nn.Module]] = {
    "cnn1d": CNN1D,
    "cnn_lstm": CNNLSTM,
    "eegnet": EEGNet,
}


def count_parameters(name: str) -> int:
    return sum(p.numel() for p in ARCHITECTURES[name]().parameters())


class DeepClassifier:
    """Early-stopped training. The stopping set is carved out of the *training* data.

    The original notebook stopped on the test set, which lets test labels pick the epoch.
    """

    input_kind = "signals"

    def __init__(self, name: str, spec: dict[str, Any], seed: int):
        self.name, self.spec, self.seed = name, spec, seed

    def _scale(self, S: np.ndarray) -> torch.Tensor:
        # Clipping limits the influence of large artifacts (some exceed 1000 uV).
        Z = np.clip((S - self.center_) / self.scale_, -10, 10)
        return torch.from_numpy(Z.astype(np.float32))

    def fit(
        self, S: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray
    ) -> DeepClassifier:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        q1, med, q3 = np.percentile(S[train], [25, 50, 75], axis=(0, 2))
        self.center_, self.scale_ = med[:, None], ((q3 - q1) / 1.349)[:, None]

        X, t = self._scale(S), torch.from_numpy(y.astype(np.float32))
        Xv, tv = X[val], t[val]
        model = ARCHITECTURES[self.name]()
        optim = torch.optim.AdamW(
            model.parameters(), lr=self.spec["lr"], weight_decay=self.spec["weight_decay"]
        )
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, best_epoch = np.inf, None, 0
        history: list[tuple[float, float]] = []
        for epoch in range(1, self.spec["max_epochs"] + 1):
            model.train()
            total = 0.0
            order = rng.permutation(train)
            batches = np.array_split(order, max(1, round(len(order) / self.spec["batch_size"])))
            for idx in batches:
                optim.zero_grad()
                loss = loss_fn(model(X[idx]), t[idx])
                loss.backward()
                optim.step()
                total += loss.item() * len(idx)
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(Xv), tv).item()
            history.append((total / len(train), val_loss))
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= self.spec["patience"]:
                break
        if best_state is None:
            raise RuntimeError("Training diverged: validation loss was never finite")
        model.load_state_dict(best_state)
        self.model_ = model.eval()
        self.info_: dict[str, Any] = {
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "val_loss": best,
            "history": [[round(a, 4), round(b, 4)] for a, b in history],
        }
        return self

    def predict_proba(self, S: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            parts = [torch.sigmoid(self.model_(b)) for b in self._scale(S).split(256)]
        return torch.cat(parts).numpy().astype(np.float64)
