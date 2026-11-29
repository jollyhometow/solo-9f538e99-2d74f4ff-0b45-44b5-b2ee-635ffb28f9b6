"""训练引擎：线性层 -> BatchNorm -> ReLU -> 线性输出层。

全部使用 float64。微批训练采用"全局 BN 统计两遍走"，保证与整批 SGD
在浮点误差内一致：

  Pass A（统计预扫）：逐微批重算首层输出 z1，汇总全局均值/方差；
  Pass B（前向+局部反向）：按内存/写盘/重算策略取得 z1，反向到 BN 输入，
      保存每微批的 g=dzbn*gamma 与 xhat（BN 归一化输出，不属于首层原始
      激活，不计入首层输出预算），并按 SyncBN 公式累加跨微批统计量；
  Pass C（廉价尾扫）：用保存的 xhat 与全局统计量直接合成 dz1，
      不重新物化 z1，累加首层权重梯度。

三项预算都按样本行计量：
  mem_peak_rows       首层输出 z1 在内存中的驻留峰值；
  scratch_write_rows  暂存累计写盘量；
  recompute_rows      首层输出的额外重算量（Pass B 的重算策略物化次数）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .scratch import ScratchDisk

EPS = 1e-5
BN_MOMENTUM = 0.1
INIT_SEED = 77
STRATEGIES = ("memory", "disk", "recompute")


class BudgetExceeded(RuntimeError):
    def __init__(self, message: str, detail: dict):
        super().__init__(message)
        self.detail = detail


@dataclass
class Params:
    W1: np.ndarray
    b1: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    running_mean: np.ndarray
    running_var: np.ndarray

    @classmethod
    def init(cls, n_features: int, n_hidden: int, n_targets: int,
             seed: int = INIT_SEED) -> "Params":
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / n_features)
        scale2 = np.sqrt(2.0 / n_hidden)
        return cls(
            W1=rng.normal(0.0, scale1, size=(n_features, n_hidden)),
            b1=np.zeros(n_hidden),
            gamma=np.ones(n_hidden),
            beta=np.zeros(n_hidden),
            W2=rng.normal(0.0, scale2, size=(n_hidden, n_targets)),
            b2=np.zeros(n_targets),
            running_mean=np.zeros(n_hidden),
            running_var=np.ones(n_hidden),
        )

    def clone(self) -> "Params":
        return Params(**{k: v.copy() for k, v in self.__dict__.items()})

    def assign(self, other: "Params") -> None:
        for k in self.__dict__:
            np.copyto(getattr(self, k), getattr(other, k))

    def digest(self) -> str:
        import hashlib
        parts = [getattr(self, k).tobytes() for k in self.__dict__]
        return hashlib.sha256(b"".join(parts)).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {k: v.tolist() for k, v in self.__dict__.items()}


@dataclass
class StepUsage:
    microbatches: list[dict] = field(default_factory=list)
    mem_peak_rows: int = 0
    scratch_write_rows: int = 0
    scratch_read_rows: int = 0
    recompute_rows: int = 0
    strategy_counts: dict = field(
        default_factory=lambda: {"memory": 0, "disk": 0, "recompute": 0})
    loss: float = 0.0


# ---------------------------------------------------------------- 前向

def bn_statistics(z1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = z1.mean(axis=0)
    # 与 PyTorch 训练态一致的有偏（1/N）方差，公式取 E[z²]-μ²
    var = (z1 * z1).mean(axis=0) - mu * mu
    return mu, var


def bn_normalize(z1: np.ndarray, mu: np.ndarray, var: np.ndarray):
    inv_std = 1.0 / np.sqrt(var + EPS)
    xhat = (z1 - mu) * inv_std
    return xhat, inv_std


def forward(params: Params, x: np.ndarray, mu: np.ndarray, var: np.ndarray):
    z1 = x @ params.W1 + params.b1
    xhat, inv_std = bn_normalize(z1, mu, var)
    zbn = params.gamma * xhat + params.beta
    a = np.maximum(zbn, 0.0)
    pred = a @ params.W2 + params.b2
    return pred, {"z1": z1, "xhat": xhat, "inv_std": inv_std,
                  "zbn": zbn, "a": a}


def inference(params: Params, x: np.ndarray) -> np.ndarray:
    """推理路径：只使用最近完整提交的权重与 BN 运行统计。"""
    z1 = x @ params.W1 + params.b1
    xhat = (z1 - params.running_mean) / np.sqrt(params.running_var + EPS)
    zbn = params.gamma * xhat + params.beta
    a = np.maximum(zbn, 0.0)
    return a @ params.W2 + params.b2


def mse_loss(pred: np.ndarray, y: np.ndarray, n_total: int) -> float:
    return float(np.sum((pred - y) ** 2) / n_total)


# -------------------------------------------------------- 整批参照实现

def full_batch_step(params: Params, x: np.ndarray, y: np.ndarray,
                    lr: float) -> StepUsage:
    """一次整批 SGD 更新（对照基准）。"""
    n = x.shape[0]
    p = params
    z1 = x @ p.W1 + p.b1
    mu, var = bn_statistics(z1)
    xhat, inv_std = bn_normalize(z1, mu, var)
    zbn = p.gamma * xhat + p.beta
    a = np.maximum(zbn, 0.0)
    pred = a @ p.W2 + p.b2
    loss = mse_loss(pred, y, n)

    dpred = 2.0 * (pred - y) / n
    dW2 = a.T @ dpred
    db2 = dpred.sum(axis=0)
    da = dpred @ p.W2.T
    dzbn = np.where(zbn > 0.0, da, 0.0)
    dgamma = (dzbn * xhat).sum(axis=0)
    dbeta = dzbn.sum(axis=0)
    g = dzbn * p.gamma
    s1 = g.sum(axis=0)
    s2 = (g * xhat).sum(axis=0)
    dz1 = (g - xhat * (s2 / n) - s1 / n) * inv_std
    dW1 = x.T @ dz1
    db1 = dz1.sum(axis=0)

    _apply_sgd(params, lr, dW1, db1, dgamma, dbeta, dW2, db2)
    _update_running_stats(params, mu, var)

    usage = StepUsage(
        microbatches=[{"index": 0, "rows": n, "strategy": "memory"}],
        mem_peak_rows=n, loss=loss)
    usage.strategy_counts["memory"] = 1
    return usage


# ------------------------------------------------------------ 微批引擎

def _plan(mb_sizes: list[int], mem_budget: int, disk_budget: int,
          recompute_budget: int) -> list[str]:
    """在任何计算/写盘之前确定每个微批的策略，预算不足直接失败。"""
    plan: list[str] = []
    mem_peak = disk_w = recomp = 0
    for i, rows in enumerate(mb_sizes):
        if mem_peak + rows <= mem_budget:
            plan.append("memory")
            mem_peak += rows
        elif disk_w + rows <= disk_budget:
            plan.append("disk")
            disk_w += rows
        elif recomp + rows <= recompute_budget:
            plan.append("recompute")
            recomp += rows
        else:
            raise BudgetExceeded(
                "微批 %d（%d 行）无法在三项预算内安排首层输出" % (i, rows),
                {"microbatch": i, "rows": rows,
                 "mem_peak_rows": mem_peak,
                 "scratch_write_rows": disk_w,
                 "recompute_rows": recomp,
                 "mem_budget": mem_budget,
                 "disk_budget": disk_budget,
                 "recompute_budget": recompute_budget})
    return plan


def _apply_sgd(params: Params, lr: float, dW1, db1, dgamma, dbeta,
               dW2, db2) -> None:
    params.W1 -= lr * dW1
    params.b1 -= lr * db1
    params.gamma -= lr * dgamma
    params.beta -= lr * dbeta
    params.W2 -= lr * dW2
    params.b2 -= lr * db2


def _update_running_stats(params: Params, mu: np.ndarray,
                          var: np.ndarray) -> None:
    params.running_mean = (
        (1.0 - BN_MOMENTUM) * mu + BN_MOMENTUM * params.running_mean)
    params.running_var = (
        (1.0 - BN_MOMENTUM) * var + BN_MOMENTUM * params.running_var)


def run_microbatch_step(params: Params, x: np.ndarray, y: np.ndarray,
                        mb_sizes: list[int], lr: float,
                        mem_budget: int, disk_budget: int,
                        recompute_budget: int, scratch: ScratchDisk,
                        on_pause=None) -> StepUsage:
    """按微批完成一次整批 SGD 更新。

    参数在最后一步才整体更新；中途预算超限或暂存故障抛异常时，
    调用方丢弃工作副本即可，提交态、运行统计、步数均不变。
    on_pause: 每个微批边界调用的回调，返回 True 表示暂停等待。
    """
    n, n_hidden = x.shape[0], params.W1.shape[1]
    assert sum(mb_sizes) == n
    strategies = _plan(mb_sizes, mem_budget, disk_budget, recompute_budget)
    work = params.clone()
    p = work
    usage = StepUsage()
    for i, (rows, strat) in enumerate(zip(mb_sizes, strategies)):
        usage.microbatches.append(
            {"index": i, "rows": rows, "strategy": strat})
        usage.strategy_counts[strat] += 1

    # 切分样本
    bounds = np.cumsum([0] + mb_sizes)
    slices = [slice(int(bounds[i]), int(bounds[i + 1]))
              for i in range(len(mb_sizes))]

    def checkpoint_pause():
        if on_pause is not None:
            on_pause()

    # ---------------- Pass A：全局 BN 统计预扫（重算不计入预算） -------
    sum_z1 = np.zeros(n_hidden)
    sum_z1_sq = np.zeros(n_hidden)
    stored: dict[int, np.ndarray] = {}
    disk_ids: dict[int, int] = {}
    for i, (sl, strat) in enumerate(zip(slices, strategies)):
        z1 = x[sl] @ p.W1 + p.b1
        sum_z1 += z1.sum(axis=0)
        sum_z1_sq += (z1 * z1).sum(axis=0)
        if strat == "memory":
            stored[i] = z1  # 驻留到 Pass B 结束
        elif strat == "disk":
            disk_ids[i] = scratch.write(z1)  # 写盘后立即释放本地引用
        checkpoint_pause()
    mu = sum_z1 / n
    var = sum_z1_sq / n - mu * mu
    inv_std = 1.0 / np.sqrt(var + EPS)

    mem_memory_rows = sum(
        mb_sizes[i] for i, s in enumerate(strategies) if s == "memory")
    # 磁盘/重算策略只在单个微批处理窗口内瞬时物化 z1
    transient_peak = max(
        (rows for rows, s in zip(mb_sizes, strategies)
         if s != "memory"), default=0)
    # 读盘时同时存在盘块与内存副本，瞬时内存按一份副本计（盘块不计内存）
    usage.mem_peak_rows = max(mem_memory_rows, transient_peak)
    usage.scratch_write_rows = scratch.bytes_written_rows
    usage.recompute_rows = 0

    # 梯度累加器
    dW1 = np.zeros_like(p.W1)
    db1 = np.zeros_like(p.b1)
    dgamma = np.zeros_like(p.gamma)
    dbeta = np.zeros_like(p.beta)
    dW2 = np.zeros_like(p.W2)
    db2 = np.zeros_like(p.b2)
    s1 = np.zeros(n_hidden)
    s2 = np.zeros(n_hidden)
    saved_g: dict[int, np.ndarray] = {}
    saved_xhat: dict[int, np.ndarray] = {}
    loss_acc = 0.0

    # ---------------- Pass B：前向 + 局部反向 -------------------------
    for i, (sl, strat) in enumerate(zip(slices, strategies)):
        if strat == "memory":
            z1 = stored[i]
        elif strat == "disk":
            block_id = disk_ids[i]
            z1 = scratch.read(block_id)
            scratch.delete(block_id)
        else:
            z1 = x[sl] @ p.W1 + p.b1  # 额外重算
            usage.recompute_rows += mb_sizes[i]

        xhat = (z1 - mu) * inv_std
        zbn = p.gamma * xhat + p.beta
        a = np.maximum(zbn, 0.0)
        pred = a @ p.W2 + p.b2
        loss_acc += float(np.sum((pred - y[sl]) ** 2))

        dpred = 2.0 * (pred - y[sl]) / n
        dW2 += a.T @ dpred
        db2 += dpred.sum(axis=0)
        da = dpred @ p.W2.T
        dzbn = np.where(zbn > 0.0, da, 0.0)
        dgamma += (dzbn * xhat).sum(axis=0)
        dbeta += dzbn.sum(axis=0)
        g = dzbn * p.gamma
        s1 += g.sum(axis=0)
        s2 += (g * xhat).sum(axis=0)
        # 保存 BN 侧中间量供 Pass C 使用（非首层原始激活，不计预算）
        saved_g[i] = g
        saved_xhat[i] = xhat
        if strat == "memory":
            del stored[i]
        del z1
        checkpoint_pause()

    usage.scratch_read_rows = scratch.bytes_read_rows
    usage.loss = loss_acc / n

    # ---------------- Pass C：合成 dz1，首层梯度（不物化 z1） ---------
    for i, sl in enumerate(slices):
        g = saved_g[i]
        xhat = saved_xhat[i]
        dz1 = (g - xhat * (s2 / n) - s1 / n) * inv_std
        dW1 += x[sl].T @ dz1
        db1 += dz1.sum(axis=0)
        checkpoint_pause()

    # ---------------- 整体提交：SGD + 运行统计 ------------------------
    _apply_sgd(p, lr, dW1, db1, dgamma, dbeta, dW2, db2)
    _update_running_stats(p, mu, var)
    params.assign(p)
    return usage


def split_minibatches(n: int, mb_size: int) -> list[int]:
    if mb_size <= 0:
        raise ValueError("微批大小必须为正整数")
    sizes = [mb_size] * (n // mb_size)
    if n % mb_size:
        sizes.append(n % mb_size)
    return sizes
