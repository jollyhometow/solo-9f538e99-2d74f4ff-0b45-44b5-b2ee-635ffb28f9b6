"""批次预测留存。

巡检员把「8 路传感器读数」按批粘贴到训练页：

* 最多同时打开 4 个批次，每批 1～128 行；
* **开批只登记读数**：不计算任何预测，只记录读数与开批时已提交的模型版本；
* 凭批次号 + 行段 ``[start, end)`` 领取 / 重取温度与振动预测，现算时只把
  所请求的行送进 ``engine.inference``；结果以开批时的权重与 BN 运行统计为准。

常驻字节只统计三部分 float64 数组：

1. 仍留存的输入读数（``rows × 8 × 8`` 字节）；
2. 仍留存的预测（整批预测或已释放读数后的存量预测，``rows × 2 × 8`` 字节）；
3. 已成为历史、仍被批次引用的模型参数（每个版本只存一份，同版共享）。

训练提交 / 重置会触发换版。换版前，为仍在旧现行版上的批次逐批选择：

* ``model``：保留原模型与读数（模型版本转为历史版本，按 refcount 共享）；
* ``predictions``：提前推理整批预测并释放读数（提前推理行数计入换版预算）。

两种限额（开首批前设定）都满足才换版；否则拒绝换版，模型、步数、批次均
保持原样。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import engine
from .data import N_FEATURES, N_TARGETS
from .engine import Params

MAX_OPEN_BATCHES = 4
MAX_BATCH_ROWS = 128
BYTES_PER_FLOAT64 = 8


class BatchError(ValueError):
    """批次 / 限额相关的用户可见错误。"""


def params_nbytes(params: Params) -> int:
    """一个模型版本全部 float64 参数的字节数。"""
    return sum(int(array.nbytes) for array in params.__dict__.values())


@dataclass
class Batch:
    batch_id: int
    version: int
    opened_step: int
    rows: int
    # model 模式：保留读数 + 原模型；predictions 模式：只保留整批预测
    input: np.ndarray | None
    predictions: np.ndarray | None = None
    params: Params | None = None
    claims: int = 0
    ondemand_rows: int = 0

    @property
    def mode(self) -> str:
        return "predictions" if self.predictions is not None else "model"

    @property
    def input_bytes(self) -> int:
        return 0 if self.input is None else int(self.input.nbytes)

    @property
    def prediction_bytes(self) -> int:
        return 0 if self.predictions is None else int(self.predictions.nbytes)

    @property
    def resident_bytes(self) -> int:
        return self.input_bytes + self.prediction_bytes

    def view(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "version": self.version,
            "opened_step": self.opened_step,
            "rows": self.rows,
            "mode": self.mode,
            "input_bytes": self.input_bytes,
            "prediction_bytes": self.prediction_bytes,
            "resident_bytes": self.resident_bytes,
            "claims": self.claims,
            "ondemand_rows": self.ondemand_rows,
        }


@dataclass
class VersionRecord:
    """已转为历史、仍被批次引用的模型版本（同版共享一份 float64 数组）。"""

    version: int
    step: int
    params: Params
    refcount: int = 0

    @property
    def model_bytes(self) -> int:
        return params_nbytes(self.params)


@dataclass
class ChangeResult:
    ok: bool
    message: str
    detail: dict


class BatchStore:
    """线程安全；调用方通常已持有 TrainingManager 的 RLock。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.resident_limit: int | None = None
        self.preinfer_limit: int | None = None
        self.batches: dict[int, Batch] = {}
        self.versions: dict[int, VersionRecord] = {}
        self._next_id = 1
        # 当前提交态对应的模型版本序号；开批时批次钉在此版本
        self.current_version = 0
        self.current_step = 0
        self.last_change: dict | None = None
        self.last_preinfer_rows = 0
        self.total_claims = 0
        self.total_ondemand_rows = 0

    # ------------------------------------------------------------ 限额
    @property
    def configured(self) -> bool:
        return self.resident_limit is not None and self.preinfer_limit is not None

    def configure(self, resident_limit: int, preinfer_limit: int) -> dict:
        with self._lock:
            if self.batches:
                raise BatchError("已有打开的批次，两项限额只能在首批打开前设置")
            resident_limit = int(resident_limit)
            preinfer_limit = int(preinfer_limit)
            if resident_limit < 0 or preinfer_limit < 0:
                raise BatchError("两项限额都不能为负数")
            self.resident_limit = resident_limit
            self.preinfer_limit = preinfer_limit
            return self.view()

    # ------------------------------------------------------------ 用量
    def _usage_locked(self) -> dict:
        input_bytes = sum(b.input_bytes for b in self.batches.values())
        prediction_bytes = sum(
            b.prediction_bytes for b in self.batches.values())
        active_versions = [v for v in self.versions.values() if v.refcount > 0]
        model_bytes = sum(v.model_bytes for v in active_versions)
        return {
            "configured": self.configured,
            "resident_limit": self.resident_limit,
            "preinfer_limit": self.preinfer_limit,
            "resident_bytes": input_bytes + prediction_bytes + model_bytes,
            "input_bytes": input_bytes,
            "prediction_bytes": prediction_bytes,
            "model_bytes": model_bytes,
            "open_batches": len(self.batches),
            "max_open_batches": MAX_OPEN_BATCHES,
            "model_versions": len(active_versions),
            "current_version": self.current_version,
            "current_step": self.current_step,
            "last_preinfer_rows": self.last_preinfer_rows,
            "total_claims": self.total_claims,
            "total_ondemand_rows": self.total_ondemand_rows,
        }

    def usage(self) -> dict:
        with self._lock:
            return self._usage_locked()

    def view(self) -> dict:
        with self._lock:
            return {
                **self._usage_locked(),
                "batches": [b.view() for b in self.batches.values()],
                "versions": [{
                    "version": v.version,
                    "step": v.step,
                    "refcount": v.refcount,
                    "model_bytes": v.model_bytes,
                } for v in self.versions.values() if v.refcount > 0],
                "last_change": self.last_change,
            }

    def snapshot(self) -> dict:
        return self.view()

    # -------------------------------------------------------- 换版方案预览
    def options(self, current_params: Params) -> dict:
        """列出旧版每个批次的两种留存方案及其字节数（纯预览，不改状态）。"""
        with self._lock:
            if not self.configured:
                return {"configured": False, "per_batch": []}
            record = self.versions.get(self.current_version)
            if record is not None:
                params_bytes = record.model_bytes
            else:
                params_bytes = params_nbytes(current_params)
            candidates = [b for b in self.batches.values()
                          if b.version == self.current_version]
            per_batch = []
            for b in candidates:
                keep_model = b.input_bytes + params_bytes  # 模型同版共享
                keep_pred = b.rows * N_TARGETS * BYTES_PER_FLOAT64
                per_batch.append({
                    "batch_id": b.batch_id,
                    "rows": b.rows,
                    "keep_model_bytes": keep_model,
                    "store_predictions_bytes": keep_pred,
                    "row_blocking": b.input is not None,
                })
            return {
                "configured": True,
                "shared_model_bytes": params_bytes,
                "per_batch": per_batch,
            }

    # ------------------------------------------------------------ 开批
    def open_batch(self, readings, params: Params, step: int) -> dict:
        with self._lock:
            if not self.configured:
                raise BatchError(
                    "请先在首批打开前设置总常驻字节上限与提前推理行数上限")
            if len(self.batches) >= MAX_OPEN_BATCHES:
                raise BatchError(
                    "最多同时打开 %d 个批次，请先关闭一个" % MAX_OPEN_BATCHES)
            try:
                array = np.array(readings, dtype=np.float64, copy=True)
            except (TypeError, ValueError):
                raise BatchError("读数必须是数字矩阵")
            if array.ndim != 2 or array.shape[1] != N_FEATURES:
                raise BatchError(
                    "每行必须是 %d 路传感器读数" % N_FEATURES)
            rows = int(array.shape[0])
            if not 1 <= rows <= MAX_BATCH_ROWS:
                raise BatchError(
                    "每批行数必须在 1～%d 之间" % MAX_BATCH_ROWS)
            if not np.isfinite(array).all():
                raise BatchError("读数包含 NaN/Inf")
            need = int(array.nbytes)
            used = self._usage_locked()["resident_bytes"]
            if used + need > self.resident_limit:
                raise BatchError(
                    "常驻限额不足：当前 %d 字节 + 本批读数 %d 字节 = %d 字节，"
                    "上限 %d 字节" % (used, need, used + need,
                                      self.resident_limit))
            batch = Batch(
                batch_id=self._next_id,
                version=self.current_version,
                opened_step=step,
                rows=rows,
                input=array,
                params=params,   # 与同版批次共享同一个模型对象，不复制
            )
            self.batches[batch.batch_id] = batch
            self._next_id += 1
            return {**batch.view(), "usage": self._usage_locked()}

    # ------------------------------------------------------------ 关批
    def close_batch(self, batch_id: int) -> dict:
        with self._lock:
            batch = self.batches.pop(int(batch_id), None)
            if batch is None:
                raise BatchError("批次 %s 不存在或已关闭" % batch_id)
            if batch.mode == "model" and batch.version in self.versions:
                record = self.versions[batch.version]
                record.refcount -= 1
                if record.refcount <= 0:
                    del self.versions[batch.version]
            # 输入 / 预测随对象一起释放
            return {"closed": batch.view(), "usage": self._usage_locked()}

    # ------------------------------------------------------------ 取段
    def predict_segment(self, batch_id: int, start: int, end: int) -> dict:
        with self._lock:
            batch = self.batches.get(int(batch_id))
            if batch is None:
                raise BatchError("批次 %s 不存在或已关闭" % batch_id)
            start, end = int(start), int(end)
            if not 0 <= start < end <= batch.rows:
                raise BatchError(
                    "行段不合法：需满足 0 ≤ start < end ≤ %d" % batch.rows)
            if batch.predictions is not None:
                prediction = batch.predictions[start:end].copy()
                source = "stored"
                computed_rows = 0
            else:
                if batch.input is None or batch.params is None:
                    raise BatchError("批次 %d 已无可用的模型或读数" % batch.batch_id)
                # 现算只处理所求行
                prediction = engine.inference(batch.params,
                                              batch.input[start:end])
                source = "on_demand"
                computed_rows = end - start
                batch.ondemand_rows += computed_rows
                self.total_ondemand_rows += computed_rows
            batch.claims += 1
            self.total_claims += 1
            return {
                "batch_id": batch.batch_id,
                "version": batch.version,
                "opened_step": batch.opened_step,
                "mode": batch.mode,
                "start": start,
                "end": end,
                "rows": end - start,
                "source": source,
                "computed_rows": computed_rows,
                "targets": ["温度", "振动"],
                "prediction": prediction.tolist(),
                "usage": self._usage_locked(),
            }

    # -------------------------------------------------------- 换版预检
    def try_advance(self, old_params: Params, new_step: int) -> ChangeResult:
        """提交 / 重置前保住旧现行版上的全部批次。

        ``old_params`` 是即将被替换的当前提交态模型对象。成功时：
        * 选择 model 的批次继续引用它，并登记为历史版本（共享一份）；
        * 选择 predictions 的批次用旧模型整批提前推理，释放读数；
        * 当前版本号 +1，``new_step`` 生效。
        失败时不做任何修改。
        """
        with self._lock:
            candidates = [
                b for b in self.batches.values()
                if b.version == self.current_version
            ]
            params_bytes = params_nbytes(old_params)
            base = self._usage_locked()["resident_bytes"]
            n = len(candidates)
            if n == 0:
                # 没有批次钉在现行版上，换版不增加任何常驻量
                old_version = self.current_version
                self.current_version += 1
                self.current_step = new_step
                self.last_preinfer_rows = 0
                self.last_change = {
                    "ok": True,
                    "message": "换版成功（无批次）",
                    "detail": {
                        "old_version": old_version,
                        "new_version": self.current_version,
                        "new_step": new_step,
                        "choices": [],
                        "materialized_rows": 0,
                        "resident_bytes_after": base,
                        "model_bytes_kept": 0,
                    },
                }
                return ChangeResult(True, self.last_change["message"],
                                    self.last_change["detail"])
            best = None
            options: list[dict] = []
            for mask in range(1 << n):
                flags = [bool((mask >> i) & 1) for i in range(n)]
                preinfer = sum(b.rows for b, f in zip(candidates, flags) if f)
                resident = base
                for b, f in zip(candidates, flags):
                    if f:
                        # 释放读数，换存整批预测
                        resident -= b.input_bytes
                        resident += b.rows * N_TARGETS * BYTES_PER_FLOAT64
                any_model = any(not f for f in flags)
                if any_model:
                    resident += params_bytes
                option = {
                    "pred_batches": [b.batch_id for b, f
                                     in zip(candidates, flags) if f],
                    "model_batches": [b.batch_id for b, f
                                      in zip(candidates, flags) if not f],
                    "preinfer_rows": preinfer,
                    "resident_bytes": resident,
                    "within_preinfer": preinfer <= self.preinfer_limit,
                    "within_resident": resident <= self.resident_limit,
                }
                options.append(option)
                if not (option["within_preinfer"]
                        and option["within_resident"]):
                    continue
                # 优先压低换版后常驻量，其次少提前推理，最后少换模型
                key = (resident, preinfer, sum(flags))
                if best is None or key < best[0]:
                    best = (key, flags, resident, preinfer)

            detail = {
                "old_version": self.current_version,
                "new_version": self.current_version + 1,
                "new_step": new_step,
                "resident_limit": self.resident_limit,
                "preinfer_limit": self.preinfer_limit,
                "base_resident_bytes": base,
                "options": options,
            }

            if best is None:
                detail["reason"] = "no_feasible_assignment"
                detail["min_resident_option"] = min(
                    options, key=lambda o: (o["resident_bytes"],
                                            o["preinfer_rows"]))
                self.last_change = {
                    "ok": False,
                    "message": "限额不足",
                    "detail": detail,
                }
                return ChangeResult(
                    False,
                    "限额不足：无法在常驻 %s 字节 / 每次换版提前推理 %s 行内"
                    "保住旧版上的 %d 个批次；模型、步数与批次保持原样"
                    % (self.resident_limit, self.preinfer_limit, n),
                    detail)

            _, flags, resident, preinfer = best
            pred_candidates = [b for b, f in zip(candidates, flags) if f]
            model_candidates = [b for b, f in zip(candidates, flags) if not f]

            # 先算完全部整批预测，再改动任何状态
            materialized = {
                b.batch_id: engine.inference(old_params, b.input)
                for b in pred_candidates
            }
            if model_candidates:
                # 同版共享一份：只登记一次，refcount 为选择 model 的批次数
                self.versions[self.current_version] = VersionRecord(
                    version=self.current_version,
                    step=self.current_step,
                    params=old_params,
                    refcount=len(model_candidates),
                )
            for b in pred_candidates:
                b.predictions = materialized[b.batch_id]
                b.input = None
                b.params = None
                b.ondemand_rows = 0
            # 若没有批次选择 model，旧模型不再被引用（管理器的提交态也会
            # 换到新对象），其字节数随之归零。

            old_version = self.current_version
            self.current_version += 1
            self.current_step = new_step
            self.last_preinfer_rows = preinfer
            choices = []
            for b in candidates:
                choices.append({
                    "batch_id": b.batch_id,
                    "rows": b.rows,
                    "strategy": b.mode,
                    "version": b.version,
                })
            self.last_change = {
                "ok": True,
                "message": "换版成功",
                "detail": {
                    **detail,
                    "choices": choices,
                    "materialized_rows": preinfer,
                    "resident_bytes_after": resident,
                    "model_bytes_kept": (
                        params_bytes if model_candidates else 0),
                },
            }
            return ChangeResult(True, "换版成功", self.last_change["detail"])
