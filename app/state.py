"""训练编排：后台线程、暂停/继续、提交态快照与推理锁。

关键不变量：
* 推理永远只读 committed 参数（最近一次完整提交的权重与 BN 运行统计）；
* 一次 SGD 更新在工作副本上进行，全部微批成功后才整体替换提交态；
* 预算超限 / 暂存读写失败 -> 丢弃工作副本，权重、运行统计、步数保持原样。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import engine
from .batches import BatchStore
from .data import TARGET_NAMES, X, Y
from .engine import Params
from .scratch import ScratchDisk, ScratchIOError


@dataclass
class RunConfig:
    mb_size: int
    lr: float
    steps: int
    mem_budget: int
    disk_budget: int
    recompute_budget: int
    fail_next_write: bool = False
    fail_next_read: bool = False
    prediction_targets: list[str] | None = None


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self.committed: Params = Params.init(X.shape[1], 16, Y.shape[1])
        self.step = 0
        self.thread: threading.Thread | None = None
        self.running = False          # 线程是否在执行（含暂停等待）
        self.paused = False           # 用户请求暂停
        self._stop_requested = False
        self._halt = False            # 换版被拒后中止整个训练线程
        self.phase = "idle"           # idle / pass_a / pass_b / pass_c
        self.progress = ""
        self.mb_index = -1
        self.mb_total = 0
        self.last_usage: dict | None = None
        self.history: list[dict] = []
        self.loss_log: list[dict] = []
        self.last_error: str | None = None
        self.last_failed_usage: dict | None = None
        self.active_scratch: ScratchDisk | None = None
        self._faults_pending: dict = {}
        self.started_at: float | None = None
        self.finished_at: float | None = None
        # 批次/版本状态：批次钉在开批时的模型版本上，与后续提交态隔离
        self.batches = BatchStore()

    # ------------------------------------------------------------ 推理
    def infer(self, x_rows: np.ndarray) -> np.ndarray:
        with self._lock:
            # 深拷贝提交态，推理期间即便训练提交也互不干扰
            snap = self.committed.clone()
            step = self.step
        pred = engine.inference(snap, np.asarray(x_rows, dtype=np.float64))
        return pred, step

    # -------------------------------------------------- 暂停 / 继续 / 停
    def request_pause(self) -> None:
        with self._lock:
            self.paused = True

    def resume(self) -> None:
        with self._lock:
            self.paused = False
            self._cv.notify_all()

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            self.paused = False
            self._cv.notify_all()

    def _wait_if_paused(self) -> None:
        with self._lock:
            while self.paused and self.running and not self._stop_requested:
                self._cv.wait(timeout=1.0)

    def _check_stop(self) -> bool:
        with self._lock:
            return self._stop_requested

    def _halted(self) -> bool:
        with self._lock:
            return self._halt

    # -------------------------------------------------------- 故障注入
    def arm_fault(self, fail_write: bool, fail_read: bool) -> None:
        with self._lock:
            self._faults_pending = {
                "fail_next_write": fail_write,
                "fail_next_read": fail_read}
            if self.active_scratch is not None:
                self.active_scratch.fail_next_write = fail_write
                self.active_scratch.fail_next_read = fail_read

    # ------------------------------------------------------------ 启动
    def start(self, cfg: RunConfig) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("训练正在进行中")
            # 校验切分
            engine.split_minibatches(X.shape[0], cfg.mb_size)
            self.running = True
            self.paused = False
            self._stop_requested = False
            self._halt = False
            self.last_error = None
            self.last_failed_usage = None
            self.started_at = time.time()
            self.finished_at = None
            self.thread = threading.Thread(
                target=self._run_loop, args=(cfg,), daemon=True)
            self.thread.start()

    def _run_loop(self, cfg: RunConfig) -> None:
        try:
            for _ in range(cfg.steps):
                if self._check_stop():
                    break
                self._run_one_step(cfg)
                if self._check_stop() or self._halted():
                    break
        finally:
            with self._lock:
                self.running = False
                self.paused = False
                self.phase = "idle"
                self.progress = ("换版被拒，训练中止" if self._halt
                                 else "已停止" if self._stop_requested
                                 else "完成")
                self.finished_at = time.time()
                self.active_scratch = None
                self._cv.notify_all()

    def _run_one_step(self, cfg: RunConfig) -> None:
        mb_sizes = engine.split_minibatches(X.shape[0], cfg.mb_size)
        scratch = ScratchDisk()
        with self._lock:
            self.active_scratch = scratch
            self.mb_total = len(mb_sizes)
            self.mb_index = -1
            if self._faults_pending:
                scratch.fail_next_write = self._faults_pending.get(
                    "fail_next_write", False)
                scratch.fail_next_read = self._faults_pending.get(
                    "fail_next_read", False)
                self._faults_pending = {}
            else:
                scratch.fail_next_write = cfg.fail_next_write
                scratch.fail_next_read = cfg.fail_next_read
            before_digest = self.committed.digest()
            before_step = self.step

        def on_pause():
            with self._lock:
                self.mb_index = on_pause.count
                on_pause.count += 1
            # 微批边界让出 GIL，保证暂停请求在真实使用中可命中
            time.sleep(0.002)
            self._wait_if_paused()

        on_pause.count = 0  # type: ignore[attr-defined]

        before = self.committed.clone()
        try:
            with self._lock:
                self.phase = "pass_a"
                self.progress = "Pass A 全局 BN 统计预扫"
            usage = engine.run_microbatch_step(
                before, X, Y, mb_sizes, cfg.lr,
                cfg.mem_budget, cfg.disk_budget, cfg.recompute_budget,
                scratch, on_pause=on_pause)
            if self._check_stop():
                # 引擎已写入 before，但尚未发布；直接丢弃
                raise RuntimeError("训练被停止，本步结果已丢弃")
        except (engine.BudgetExceeded, ScratchIOError, RuntimeError) as exc:
            with self._lock:
                self.last_error = str(exc)
                detail = getattr(exc, "detail", None)
                self.last_failed_usage = {
                    "error_type": type(exc).__name__,
                    "detail": detail,
                    "scratch_write_rows": scratch.bytes_written_rows,
                    "scratch_read_rows": scratch.bytes_read_rows,
                }
                self.phase = "failed"
                self.progress = "本步失败，提交态保持原样"
            scratch.clear()
            self._assert_unchanged(before_digest, before_step)
            return

        # 全部微批成功 -> 原子发布（先试换版，限额不足则不发布）
        with self._lock:
            change = self.batches.try_advance(self.committed, self.step + 1)
            if not change.ok:
                with self._lock:
                    self.last_error = change.message
                    self._halt = True
                    self.last_failed_usage = {
                        "error_type": "VersionChangeRejected",
                        "detail": change.detail,
                        "scratch_write_rows": scratch.bytes_written_rows,
                        "scratch_read_rows": scratch.bytes_read_rows,
                    }
                    self.phase = "failed"
                    self.progress = "换版限额不足，本步未提交"
                scratch.clear()
                self._assert_unchanged(before_digest, before_step)
                return
            self.committed = before
            self.step += 1
            record = {
                "step": self.step,
                "loss": usage.loss,
                "mem_peak_rows": usage.mem_peak_rows,
                "scratch_write_rows": usage.scratch_write_rows,
                "scratch_read_rows": usage.scratch_read_rows,
                "recompute_rows": usage.recompute_rows,
                "strategy_counts": dict(usage.strategy_counts),
                "microbatches": usage.microbatches,
                "version": self.batches.current_version,
                "prediction_bytes": self.batches.usage()["prediction_bytes"],
            }
            self.last_usage = record
            self.history.append(record)
            self.loss_log.append({"step": self.step, "loss": usage.loss})
            self.phase = "committed"
            self.progress = "第 %d 步已提交（批次换版 v%d）" % (
                self.step, self.batches.current_version)
        scratch.clear()

    def _assert_unchanged(self, digest_before: str, step_before: int) -> None:
        with self._lock:
            assert self.committed.digest() == digest_before, "提交态被污染！"
            assert self.step == step_before, "步数被污染！"

    # ------------------------------------------------------------ 状态
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "step": self.step,
                "running": self.running,
                "paused": self.paused,
                "phase": self.phase,
                "progress": self.progress,
                "mb_index": self.mb_index,
                "mb_total": self.mb_total,
                "last_usage": self.last_usage,
                "history": list(self.history),
                "loss_log": list(self.loss_log),
                "last_error": self.last_error,
                "last_failed_usage": self.last_failed_usage,
                "committed_digest": self.committed.digest(),
                "n_samples": X.shape[0],
                "n_features": X.shape[1],
                "n_targets": Y.shape[1],
                "target_names": list(TARGET_NAMES),
                "batch_state": self.batches.view(),
                "batch_options": self.batches.options(current_params=self.committed),
            }


manager = TrainingManager()
