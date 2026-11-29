"""Flask 训练页：提交训练配置、暂停/继续、网页试推理、整批对照。"""
from __future__ import annotations

import copy

import numpy as np
from flask import Flask, jsonify, render_template, request

from . import engine
from .batches import BatchError
from .data import X, Y
from .state import RunConfig, manager

app = Flask(__name__)


def _int_field(name: str, default=None, minimum=None, maximum=None):
    raw = request.json.get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("%s 必须是整数" % name)
    if minimum is not None and value < minimum:
        raise ValueError("%s 不能小于 %s" % (name, minimum))
    if maximum is not None and value > maximum:
        raise ValueError("%s 不能大于 %s" % (name, maximum))
    return value


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    snap = manager.snapshot()
    snap["dataset_preview"] = {
        "x_head": X[:3].round(3).tolist(),
        "y_head": Y[:3].round(3).tolist(),
    }
    return jsonify(snap)


@app.post("/api/train/start")
def train_start():
    try:
        cfg = RunConfig(
            mb_size=_int_field("mb_size", minimum=1, maximum=X.shape[0]),
            lr=float(request.json.get("lr", 0.05)),
            steps=_int_field("steps", default=1, minimum=1, maximum=500),
            mem_budget=_int_field("mem_budget", minimum=0,
                                  maximum=X.shape[0]),
            disk_budget=_int_field("disk_budget", minimum=0,
                                   maximum=10 * X.shape[0]),
            recompute_budget=_int_field("recompute_budget", minimum=0,
                                        maximum=10 * X.shape[0]),
            fail_next_write=bool(request.json.get("fail_next_write", False)),
            fail_next_read=bool(request.json.get("fail_next_read", False)),
        )
        manager.start(cfg)
    except (ValueError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/pause")
def train_pause():
    manager.request_pause()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/resume")
def train_resume():
    manager.resume()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/stop")
def train_stop():
    manager.stop()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/fault")
def inject_fault():
    if not manager.running:
        return jsonify({"ok": False,
                        "error": "训练未运行，无法注入暂存故障"}), 400
    payload = request.json or {}
    manager.arm_fault(bool(payload.get("fail_next_write", False)),
                      bool(payload.get("fail_next_read", False)))
    return jsonify({"ok": True})


@app.post("/api/infer")
def infer():
    payload = request.json or {}
    if "features" in payload:
        try:
            rows = np.asarray(payload["features"], dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(exc)}), 400
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.shape[1] != X.shape[1]:
            return jsonify({"ok": False,
                            "error": "特征维度应为 %d" % X.shape[1]}), 400
    else:
        # 默认用数据集中的前 3 行
        rows = X[:3].copy()
    pred, step = manager.infer(rows)
    return jsonify({
        "ok": True,
        "step_used": step,
        "input": rows.round(4).tolist(),
        "prediction": pred.round(6).tolist(),
    })


@app.post("/api/reference/full_batch")
def full_batch_reference():
    """在当前提交态的独立副本上跑一次整批 SGD，作为对照基准（不改变提交态）。"""
    if manager.running:
        return jsonify({"ok": False,
                        "error": "训练进行中，请暂停或停止后再运行对照"}), 400
    lr = float((request.json or {}).get("lr", 0.05))
    ref = manager.committed.clone()
    before_digest = manager.committed.digest()
    usage = engine.full_batch_step(ref, X, Y, lr)
    return jsonify({
        "ok": True,
        "loss": usage.loss,
        "reference_digest": ref.digest(),
        "committed_digest": before_digest,
        "params": ref.as_dict(),
        "mem_peak_rows": usage.mem_peak_rows,
    })


@app.post("/api/reset")
def reset():
    if manager.running:
        return jsonify({"ok": False, "error": "训练进行中，无法重置"}), 400
    with manager._lock:
        change = manager.batches.try_advance(manager.committed, 0)
        if not change.ok:
            return jsonify({"ok": False, "error": change.message,
                            "detail": change.detail}), 409
        manager.committed = engine.Params.init(X.shape[1], 16, Y.shape[1])
        manager.step = 0
        manager.history.clear()
        manager.loss_log.clear()
        manager.last_usage = None
        manager.last_error = None
        manager.last_failed_usage = None
        manager.phase = "idle"
        manager.progress = "已重置为初始权重（批次换版 v%d）" % (
            manager.batches.current_version)
    return jsonify({"ok": True, "status": manager.snapshot(),
                    "version_change": change.detail})


# ---------------------------------------------------------------- 批次
def _batch_error(exc: BatchError, status: int = 400):
    return jsonify({"ok": False, "error": str(exc)}), status


@app.get("/api/batches")
def batches_view():
    return jsonify({"ok": True, "batch_state": manager.batches.view()})


@app.post("/api/batches/limits")
def batch_limits():
    payload = request.json or {}
    try:
        resident = int(payload.get("resident_limit"))
        preinfer = int(payload.get("preinfer_limit"))
        with manager._lock:
            state = manager.batches.configure(resident, preinfer)
    except (TypeError, ValueError):
        return _batch_error(BatchError("两项限额都必须是整数"))
    except BatchError as exc:
        return _batch_error(exc, 409)
    return jsonify({"ok": True, "batch_state": state})


@app.post("/api/batches/open")
def batch_open():
    payload = request.json or {}
    try:
        with manager._lock:
            result = manager.batches.open_batch(
                payload.get("readings"), manager.committed, manager.step)
    except BatchError as exc:
        return _batch_error(exc, 409)
    return jsonify({"ok": True, "batch": result,
                    "batch_state": manager.batches.view()})


@app.post("/api/batches/<int:batch_id>/close")
def batch_close(batch_id: int):
    try:
        with manager._lock:
            result = manager.batches.close_batch(batch_id)
    except BatchError as exc:
        return _batch_error(exc, 404)
    return jsonify({"ok": True, **result,
                    "batch_state": manager.batches.view()})


@app.post("/api/batches/<int:batch_id>/predict")
def batch_predict(batch_id: int):
    payload = request.json or {}
    try:
        start = int(payload.get("start", 0))
        end = int(payload.get("end", payload.get("start", 0)))
    except (TypeError, ValueError):
        return _batch_error(BatchError("行段 start/end 必须是整数"))
    try:
        with manager._lock:
            result = manager.batches.predict_segment(batch_id, start, end)
    except BatchError as exc:
        return _batch_error(exc, 404 if "不存在" in str(exc) else 400)
    return jsonify({"ok": True, **result,
                    "batch_state": manager.batches.view()})


def main() -> None:
    app.run(host="0.0.0.0", port=8000, threaded=True)


if __name__ == "__main__":
    main()
