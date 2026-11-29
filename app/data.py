"""内置传感器回归数据集（合成数据，确定性生成）。

8 路传感器读数，回归 2 个目标（温度 / 振动），共 N 个样本行。
"""
from __future__ import annotations

import numpy as np

N_SAMPLES = 128
N_FEATURES = 8
N_TARGETS = 2
TARGET_NAMES = ("温度", "振动")
SEED = 20261128


def make_dataset(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 传感器基线与缓慢漂移 + 噪声
    t = np.linspace(0.0, 1.0, N_SAMPLES)
    base = rng.normal(0.0, 1.0, size=(1, N_FEATURES))
    drift = rng.normal(0.0, 0.5, size=(1, N_FEATURES)) * t[:, None]
    noise = rng.normal(0.0, 0.15, size=(N_SAMPLES, N_FEATURES))
    x = base + drift + noise

    # 目标由传感器的已知线性组合 + 非线性项 + 噪声产生
    w1 = rng.normal(0.0, 1.0, size=(N_FEATURES, N_TARGETS))
    y = x @ w1
    y += 0.4 * np.sin(x[:, :2]).sum(axis=1, keepdims=True)
    y += rng.normal(0.0, 0.1, size=(N_SAMPLES, N_TARGETS))
    return x.astype(np.float64), y.astype(np.float64)


X, Y = make_dataset()
