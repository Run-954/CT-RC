"""Deep learning baseline architectures (LSTM and TCN-LSTM) from Section 3.1."""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, TensorDataset

from .utils import pad_and_stack


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        padding: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = weight_norm(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0.0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TemporalConvNet(nn.Module):
    """Causal dilated Temporal Convolutional Network (Lea et al., 2017)."""

    def __init__(
        self,
        num_inputs: int,
        num_channels: Sequence[int],
        dilation_base: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers = []
        for level, out_channels in enumerate(num_channels):
            dilation = dilation_base**level
            in_channels = num_inputs if level == 0 else num_channels[level - 1]
            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation,
                    padding=(kernel_size - 1) * dilation,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class BatchFirstLSTMNet(nn.Module):
    """Two-layer stacked LSTM baseline (Sec. 3.1: hidden=128, 204,929 params for 12-ch)."""

    def __init__(self, input_size: int = 12, hidden_size: int = 128, num_layers: int = 2, output_size: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.lstm.flatten_parameters()
        features, _ = self.lstm(x)
        return self.fc(features)


class TCNLSTMNet(nn.Module):
    """Hybrid TCN-LSTM baseline (Sec. 3.1: 4x64 TCN + 2x256 LSTM, 1,005,377 params for 12-ch)."""

    def __init__(
        self,
        input_size: int = 12,
        tcn_channels: Sequence[int] = (64, 64, 64, 64),
        tcn_kernel_size: int = 5,
        tcn_dropout: float = 0.2,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.tcn = TemporalConvNet(
            num_inputs=input_size,
            num_channels=list(tcn_channels),
            dilation_base=2,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
        )
        self.lstm = nn.LSTM(
            input_size=tcn_channels[-1],
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(lstm_hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tcn(x.permute(0, 2, 1)).permute(0, 2, 1)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        return self.fc(x)


class _TorchSequenceWrapper:
    def __init__(self, model: nn.Module, params: Dict, device: str | None = None, clip_norm: float | None = None) -> None:
        self.params = dict(params)
        self.clip_norm = clip_norm
        resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved)
        self.model = model.to(self.device)
        self.train_time: float = 0.0
        self.infer_time: float = 0.0
        self.losses: List[float] = []

    def fit(
        self,
        x: List[np.ndarray],
        y: List[np.ndarray],
        x_val: List[np.ndarray] | None = None,
        y_val: List[np.ndarray] | None = None,
    ) -> "_TorchSequenceWrapper":
        max_len = max(item.shape[0] for item in x)
        x_tensor, y_tensor = pad_and_stack(x, y, max_len)

        if x_val and y_val:
            max_len_val = max(item.shape[0] for item in x_val)
            x_val_tensor, y_val_tensor = pad_and_stack(x_val, y_val, max_len_val)
        else:
            n_items = x_tensor.shape[0]
            n_val = max(1, int(n_items * self.params.get("val_ratio", 0.2)))
            perm = torch.randperm(n_items)
            train_idx, val_idx = perm[:-n_val], perm[-n_val:]
            x_val_tensor, y_val_tensor = x_tensor[val_idx], y_tensor[val_idx]
            x_tensor, y_tensor = x_tensor[train_idx], y_tensor[train_idx]

        loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=int(self.params["batch_size"]), shuffle=True)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=float(self.params["learning_rate"]))

        best_loss = float("inf")
        best_state = None
        patience = 0
        t0 = time.perf_counter()
        for _ in range(int(self.params["epochs"])):
            self.model.train()
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                if self.clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.model(x_val_tensor.to(self.device)), y_val_tensor.to(self.device)).item())
            self.losses.append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= int(self.params["patience"]):
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.train_time = time.perf_counter() - t0
        return self

    def predict(self, x: List[np.ndarray]) -> np.ndarray:
        max_len = max(item.shape[0] for item in x)
        dummy_y = [np.zeros((item.shape[0], 1), dtype=np.float32) for item in x]
        x_tensor, _ = pad_and_stack(x, dummy_y, max_len)
        self.model.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(x_tensor.to(self.device)).cpu().numpy()
        self.infer_time = time.perf_counter() - t0
        return np.concatenate([pred[idx, : item.shape[0], :] for idx, item in enumerate(x)], axis=0)

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))


class LSTMRegressor(_TorchSequenceWrapper):
    def __init__(self, params: Dict, device: str | None = None) -> None:
        net = BatchFirstLSTMNet(
            input_size=int(params["input_size"]),
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            output_size=int(params.get("output_size", 1)),
        )
        super().__init__(net, params, device=device, clip_norm=None)


class TCNLSTMRegressor(_TorchSequenceWrapper):
    def __init__(self, params: Dict, device: str | None = None) -> None:
        net = TCNLSTMNet(
            input_size=int(params["input_size"]),
            tcn_channels=list(params["tcn_channels"]),
            tcn_kernel_size=int(params["tcn_kernel_size"]),
            tcn_dropout=float(params["tcn_dropout"]),
            lstm_hidden_size=int(params["lstm_hidden_size"]),
            lstm_num_layers=int(params["lstm_num_layers"]),
            lstm_dropout=float(params["lstm_dropout"]),
            output_size=int(params.get("output_size", 1)),
        )
        super().__init__(net, params, device=device, clip_norm=1.0)
