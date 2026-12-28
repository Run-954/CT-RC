"""Shared runtime utilities: deterministic seeding, tensor padding, and CPU benchmarking."""
from __future__ import annotations

import json
import random
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, List, Tuple

import numpy as np
import torch


def set_global_seed(seed: int = 42, *, deterministic_torch: bool = False) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pad_and_stack(
    x_list: List[np.ndarray],
    y_list: List[np.ndarray],
    max_len: int | None = None,
) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
    """Zero-pad variable-length [T, C] trial lists into batch-first float32 tensors."""
    if not x_list:
        raise ValueError("x_list must not be empty")
    max_len = max_len or max(item.shape[0] for item in x_list)
    n_items = len(x_list)
    x_dim = x_list[0].shape[1]
    y_dim = y_list[0].shape[1] if y_list[0].ndim > 1 else 1

    x_pad = np.zeros((n_items, max_len, x_dim), dtype=np.float32)
    y_pad = np.zeros((n_items, max_len, y_dim), dtype=np.float32)
    for idx, (x_item, y_item) in enumerate(zip(x_list, y_list)):
        length = min(max_len, x_item.shape[0])
        x_pad[idx, :length, :] = np.asarray(x_item[:length], dtype=np.float32)
        y_arr = np.asarray(y_item[:length], dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        y_pad[idx, :length, :] = y_arr
    return torch.FloatTensor(x_pad), torch.FloatTensor(y_pad)


def benchmark_latency_ms(fn: Callable[[], Any], *, warmup: int = 3, repeats: int = 15) -> float:
    """Return median single-call latency in milliseconds."""
    for _ in range(warmup):
        fn()
    timings = []
    for _ in range(repeats):
        t0 = perf_counter()
        fn()
        timings.append((perf_counter() - t0) * 1000.0)
    return float(np.median(timings))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
