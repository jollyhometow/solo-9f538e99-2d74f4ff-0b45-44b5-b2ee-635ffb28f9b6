"""端到端核对脚本（不依赖网络服务，直接调用引擎与 Flask test client）。

覆盖：
  1. 样例核对：数据集形状、确定性、单步前向可复现；
  2. 整批对照：多种微批切分/策略下，更新后权重与 BN 运行统计与整批
     SGD 在浮点误差内一致（逐张量 allclose + 最大相对/绝对误差）；
  3. 暂停期间推理：暂停在微批边界，推理始终使用最近完整提交的权重；
  4. 预算超限回滚：权重、运行统计、步数保持原样；
  5. 模拟暂存读/写失败回滚：同上；
  6. HTTP 层冒烟：Flask test client 跑通提交/暂停/继续/推理/对照。
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import engine  # noqa: E402
from app.data import X, Y  # noqa: E402
from app.scratch import ScratchDisk  # noqa: E402
from app.state import RunConfig, TrainingManager  # noqa: E402
from app.web import app  # noqa: E402

RTOL, ATOL = 1e-9, 1e-12
PASS, FAIL = "✅ PASS", "❌ FAIL"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))


def wait_idle(mgr, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline and mgr.running:
        time.sleep(0.02)


def compare_params(tag: str, a: engine.Params, b: engine.Params) -> bool:
    ok_all = True
    for key in ("W1", "b1", "gamma", "beta", "W2", "b2",
                "running_mean", "running_var"):
        va, vb = getattr(a, key), getattr(b, key)
        close = np.allclose(va, vb, rtol=RTOL, atol=ATOL)
        max_abs = float(np.max(np.abs(va - vb)))
        denom = np.maximum(np.abs(vb), 1e-30)
        max_rel = float(np.max(np.abs(va - vb) / denom))
        ok_all &= close
        print(f"    {tag}.{key:13s} allclose={close} "
              f"max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
    return ok_all


# ----------------------------------------------------------- 1. 样例核对
def test_dataset():
    print("\n== 1. 内置传感器回归数据样例核对 ==")
    check("数据集形状 X=(128,8), Y=(128,2)",
          X.shape == (128, 8) and Y.shape == (128, 2), str(X.shape + Y.shape))
    from app.data import make_dataset
    x2, y2 = make_dataset()
    check("数据集确定性生成（同种子完全一致）",
          np.array_equal(X, x2) and np.array_equal(Y, y2))
    check("数据无 NaN/Inf",
          np.isfinite(X).all() and np.isfinite(Y).all())
    p = engine.Params.init(8, 16, 2)
    mu, var = engine.bn_statistics(X @ p.W1 + p.b1)
    pred1, _ = engine.forward(p, X[:5], mu, var)
    pred2, _ = engine.forward(p, X[:5], mu, var)
    check("同参数前向可复现", np.array_equal(pred1, pred2))
    check("推理输出形状", engine.inference(p, X[:3]).shape == (3, 2))


# ---------------------------------------------------- 2. 微批 vs 整批对照
def run_engine_step(mb_sizes, mem_b, disk_b, recomp_b,
                    faults=(False, False)):
    p = engine.Params.init(8, 16, 2)
    scratch = ScratchDisk()
    scratch.fail_next_write, scratch.fail_next_read = faults
    usage = engine.run_microbatch_step(
        p, X, Y, mb_sizes, lr=0.05,
        mem_budget=mem_b, disk_budget=disk_b,
        recompute_budget=recomp_b, scratch=scratch)
    return p, usage


def test_equivalence():
    print("\n== 2. 整批对照：微批累积 vs 整批 SGD ==")
    ref = engine.Params.init(8, 16, 2)
    ref_usage = engine.full_batch_step(ref, X, Y, lr=0.05)
    cases = [
        ("全内存 (mb=16, mem=128)", [16] * 8, 128, 0, 0),
        ("全内存 (mb=32, mem=128)", [32] * 4, 128, 0, 0),
        ("全写盘 (mb=16, disk=128)", [16] * 8, 0, 128, 0),
        ("全重算 (mb=16, recomp=128)", [16] * 8, 0, 0, 128),
        ("混合 (16/16/... , mem=48 disk=48 recomp=32)",
         [16] * 8, 48, 48, 32),
        ("不等分微批 (40,40,48) 全内存", [40, 40, 48], 128, 0, 0),
        ("单微批=整批", [128], 128, 0, 0),
        ("小微批 mb=7（含尾批 2 行）", engine.split_minibatches(128, 7),
         128, 0, 0),
    ]
    for tag, sizes, mem_b, disk_b, recomp_b in cases:
        p, usage = run_engine_step(sizes, mem_b, disk_b, recomp_b)
        ok = compare_params(tag, p, ref)
        check(f"数值一致：{tag}", ok,
              f"loss 引擎={usage.loss:.10e} 整批={ref_usage.loss:.10e} "
              f"(差 {abs(usage.loss-ref_usage.loss):.2e})")

    # 连续多步：每步都与整批路径逐步对照
    print("\n  -- 连续 5 步更新对照（mb=16，混合策略）--")
    pe = engine.Params.init(8, 16, 2)
    pr = engine.Params.init(8, 16, 2)
    multi_ok = True
    for k in range(5):
        sc = ScratchDisk()
        ue = engine.run_microbatch_step(pe, X, Y, [16] * 8, 0.05,
                                        32, 48, 48, sc)
        ur = engine.full_batch_step(pr, X, Y, 0.05)
        step_ok = all(np.allclose(getattr(pe, k_), getattr(pr, k_),
                                  rtol=RTOL, atol=ATOL)
                      for k_ in ("W1", "b1", "gamma", "beta", "W2", "b2",
                                 "running_mean", "running_var"))
        multi_ok &= step_ok
        print(f"    step {k+1}: allclose={step_ok} "
              f"loss 引擎={ue.loss:.6e} 整批={ur.loss:.6e}")
    check("连续 5 步权重与运行统计始终一致", multi_ok)


def test_usage_metering():
    print("\n== 2b. 实际用量计量核对（按样本行）==")
    _, u = run_engine_step([16] * 8, 128, 0, 0)
    check("全内存：峰值128/写盘0/重算0",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.recompute_rows) == (128, 0, 0),
          f"({u.mem_peak_rows},{u.scratch_write_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 0, 128, 0)
    check("全写盘：峰值16/写盘128/读盘128/重算0",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.scratch_read_rows, u.recompute_rows) == (16, 128, 128, 0),
          f"({u.mem_peak_rows},{u.scratch_write_rows},"
          f"{u.scratch_read_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 0, 0, 128)
    check("全重算：峰值16/写盘0/重算128",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.recompute_rows) == (16, 0, 128),
          f"({u.mem_peak_rows},{u.scratch_write_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 48, 48, 32)
    counts = u.strategy_counts
    check("混合：策略计数 3/3/2 且写盘48、重算32",
          counts == {"memory": 3, "disk": 3, "recompute": 2}
          and u.scratch_write_rows == 48 and u.recompute_rows == 32
          and u.mem_peak_rows == 48, str(counts))


# ----------------------------------------------------- 3. 预算超限回滚
def test_budget_rollback():
    print("\n== 3. 预算超限 -> 权重/统计/步数保持原样 ==")
    mgr = TrainingManager()
    before = mgr.committed.clone()
    before_step = mgr.step
    cfg = RunConfig(mb_size=16, lr=0.05, steps=1,
                    mem_budget=40, disk_budget=40, recompute_budget=40)
    mgr.start(cfg)
    wait_idle(mgr)
    check("预算不足时线程结束且标记失败",
          mgr.last_error is not None and "预算" in mgr.last_error,
          mgr.last_error or "")
    unchanged = all(np.array_equal(getattr(mgr.committed, k),
                                   getattr(before, k))
                    for k in before.__dict__)
    check("提交态逐字节未变", unchanged)
    check("步数保持 %d" % before_step, mgr.step == before_step)

    # 预算恰好够用 -> 成功且实际用量不超过预算
    cfg2 = RunConfig(mb_size=16, lr=0.05, steps=1,
                     mem_budget=48, disk_budget=48, recompute_budget=32)
    mgr.start(cfg2)
    wait_idle(mgr)
    u = mgr.last_usage
    check("同配置放宽预算后成功提交，步数+1",
          mgr.step == 1 and u is not None and mgr.last_error is None)
    check("实际用量均在预算内",
          u["mem_peak_rows"] <= 48 and u["scratch_write_rows"] <= 48
          and u["recompute_rows"] <= 32, str(u))


# ------------------------------------------------ 4. 暂存故障注入回滚
def test_scratch_faults():
    print("\n== 4. 模拟暂存读/写失败 -> 回滚 ==")
    for kind, faults in (("写失败", (True, False)), ("读失败", (False, True))):
        mgr = TrainingManager()
        before = mgr.committed.clone()
        cfg = RunConfig(mb_size=16, lr=0.05, steps=1,
                        mem_budget=0, disk_budget=128, recompute_budget=0,
                        fail_next_write=faults[0],
                        fail_next_read=faults[1])
        mgr.start(cfg)
        wait_idle(mgr)
        unchanged = all(np.array_equal(getattr(mgr.committed, k),
                                       getattr(before, k))
                        for k in before.__dict__)
        check(f"{kind}：报错且提交态不变、步数为0",
              mgr.last_error is not None and unchanged and mgr.step == 0,
                  mgr.last_error or "")
        # 故障是一次性的：清除后同样配置可正常完成
        cfg2 = RunConfig(mb_size=16, lr=0.05, steps=1,
                         mem_budget=0, disk_budget=128, recompute_budget=0)
        mgr2 = TrainingManager()
        mgr2.start(cfg2)
        wait_idle(mgr2)
        check(f"{kind}后无新故障时训练正常提交",
              mgr2.step == 1 and mgr2.last_error is None)


# --------------------------------------------- 5. 暂停/继续 + 暂停期推理
def test_pause_inference():
    print("\n== 5. 暂停期间推理只使用最近完整提交的权重 ==")
    mgr = TrainingManager()
    # 小微批 -> 微批边界多；配合节流，暂停请求可稳定落在步执行期间
    cfg = RunConfig(mb_size=4, lr=0.05, steps=3,
                    mem_budget=128, disk_budget=0, recompute_budget=0)
    mgr.start(cfg)
    mgr.request_pause()
    deadline = time.time() + 5
    while time.time() < deadline and not mgr.paused:
        time.sleep(0.01)
    check("训练进入暂停态", mgr.running and mgr.paused)

    digest_before = mgr.committed.digest()
    step_before = mgr.step
    preds, step_used = mgr.infer(X[:4])
    check("暂停期推理可用且使用提交步数 0",
          step_used == 0 and preds.shape == (4, 2))
    # 用提交态直接算一遍，确认推理结果确实来自提交权重
    expect = engine.inference(mgr.committed, X[:4])
    check("推理结果与提交权重直接计算逐元素相等",
          np.array_equal(preds, expect))
    time.sleep(0.3)
    check("暂停期间步数与权重摘要不变",
          mgr.step == step_before
          and mgr.committed.digest() == digest_before)

    mgr.resume()
    deadline = time.time() + 10
    while time.time() < deadline and mgr.running:
        # 再次暂停在第 2 步执行期间（step 已为 1、新步尚未提交）
        if mgr.step == 1 and not mgr.paused and mgr.phase != "committed":
            mgr.request_pause()
            pause_deadline = time.time() + 3
            while time.time() < pause_deadline and not mgr.paused:
                time.sleep(0.005)
            if mgr.paused:
                break
        time.sleep(0.005)
    check("可在第 2 步边界再次暂停", mgr.paused and mgr.step == 1)
    check("可在第 2 步边界再次暂停", mgr.paused and mgr.step == 1)
    preds2, step_used2 = mgr.infer(X[:4])
    check("再次暂停时推理使用第 1 次提交的权重",
          step_used2 == 1
          and np.array_equal(preds2, engine.inference(mgr.committed, X[:4])))
    mgr.resume()
    wait_idle(mgr)
    check("继续后 3 步全部提交", mgr.step == 3 and not mgr.running)
    preds3, step_used3 = mgr.infer(X[:4])
    check("完成后推理使用第 3 次提交的权重", step_used3 == 3)


# ------------------------------------------------------------- 6. HTTP
def test_http():
    print("\n== 6. Flask HTTP 层冒烟（test client）==")
    mgr = TrainingManager()
    from app.web import manager as web_mgr
    # 直接复用同一单例做断言
    client = app.test_client()
    r = client.get("/api/status")
    check("GET /api/status 200", r.status_code == 200
          and r.get_json()["n_samples"] == 128)
    r = client.post("/api/train/start", json={
        "mb_size": 16, "lr": 0.05, "steps": 1,
        "mem_budget": 48, "disk_budget": 48, "recompute_budget": 32})
    check("POST 启动训练", r.status_code == 200 and r.get_json()["ok"])
    client.post("/api/train/pause")
    time.sleep(0.2)
    r = client.post("/api/infer", json={})
    body = r.get_json()
    check("暂停期 HTTP 推理返回 3 行预测且标注提交步数",
          r.status_code == 200 and body["ok"]
          and len(body["prediction"]) == 3 and "step_used" in body)
    client.post("/api/train/resume")
    wait_idle(web_mgr)
    check("HTTP 训练完成并提交 1 步", web_mgr.step == 1)
    r = client.post("/api/reference/full_batch", json={"lr": 0.05})
    ref_body = r.get_json()
    check("整批参照接口可用且不改提交态",
          ref_body["ok"]
          and ref_body["committed_digest"] == web_mgr.committed.digest())
    r = client.post("/api/train/start", json={
        "mb_size": 16, "mem_budget": 1, "disk_budget": 1,
        "recompute_budget": 1, "lr": 0.05, "steps": 1})
    check("超预算请求被接受但异步失败回滚", r.get_json()["ok"])
    wait_idle(web_mgr)
    check("HTTP 回滚后步数仍为 1",
          web_mgr.step == 1 and web_mgr.last_error is not None)
    r = client.post("/api/reset")
    check("重置接口恢复初始状态",
          r.get_json()["ok"] and web_mgr.step == 0)


# --------------------------------------------------- 7. 批次注册与取段
def test_batch_store():
    print("\n== 7. 批次：开批只登记、按行段现算、常驻字节计量 ==")
    from app import engine as eng
    from app.batches import (BYTES_PER_FLOAT64, MAX_OPEN_BATCHES,
                             BatchError, BatchStore, params_nbytes)

    store = BatchStore()
    try:
        store.open_batch(X[:4], engine.Params.init(8, 16, 2), 0)
        check("未设限额时拒绝开批", False)
    except BatchError:
        check("未设限额时拒绝开批", True)

    store.configure(1 << 20, 0)
    p0 = engine.Params.init(8, 16, 2)

    calls: list[tuple[int, str]] = []
    orig = eng.inference

    def spy(params, x):
        calls.append((int(x.shape[0]), "infer"))
        return orig(params, x)

    eng.inference = spy
    try:
        opened = store.open_batch(X[:64], p0, 0)
        check("开批只登记读数、不产生任何推理调用", calls == [])
        check("开批常驻 = 读数 64×8×8 字节",
              opened["resident_bytes"] == 64 * 8 * BYTES_PER_FLOAT64,
              str(opened["resident_bytes"]))
        check("开批记录当时版本与步数",
              opened["version"] == 0 and opened["opened_step"] == 0
              and opened["mode"] == "model")

        got = store.predict_segment(opened["batch_id"], 10, 23)
        check("取段现算只处理所请求的 13 行",
              got["computed_rows"] == 13 and calls == [(13, "infer")],
              str(calls))
        check("取段结果与开批时权重直接推理逐元素相等",
              np.array_equal(np.asarray(got["prediction"]),
                             orig(p0, X[10:23])))
        check("取段标注来源 on_demand 与版次",
              got["source"] == "on_demand" and got["version"] == 0)

        got2 = store.predict_segment(opened["batch_id"], 10, 23)
        check("同一行段重取仍按现算并再次计量",
              got2["source"] == "on_demand"
              and calls == [(13, "infer"), (13, "infer")],
              str(calls))

        # 上限只能在首批打开前设置
        try:
            store.configure(1 << 20, 0)
            check("已开批后重设限额被拒绝", False)
        except BatchError:
            check("已开批后重设限额被拒绝", True)
    finally:
        eng.inference = orig

    # 行数 / 通道 / 批次数量约束
    store2 = BatchStore()
    store2.configure(1 << 20, 0)
    p = engine.Params.init(8, 16, 2)
    bad_cases = [
        ("空批次（0 行）", np.zeros((0, 8))),
        ("超过 128 行", np.zeros((129, 8))),
        ("通道数不是 8", np.zeros((4, 7))),
        ("含 NaN", np.full((4, 8), np.nan)),
    ]
    for tag, rows in bad_cases:
        try:
            store2.open_batch(rows, p, 0)
            check(f"拒绝{tag}", False)
        except BatchError:
            check(f"拒绝{tag}", True)
    ids = [store2.open_batch(X[i:i + 1], p, 0)["batch_id"] for i in range(4)]
    check("最多同时打开 4 个批次", len(ids) == MAX_OPEN_BATCHES == 4)
    try:
        store2.open_batch(X[:1], p, 0)
        check("第 5 个批次被拒绝", False)
    except BatchError:
        check("第 5 个批次被拒绝", True)
    before = store2.usage()["resident_bytes"]
    closed = store2.close_batch(ids[0])
    release = before - store2.usage()["resident_bytes"]
    check("关闭批次释放其全部常驻字节",
          release == 1 * 8 * BYTES_PER_FLOAT64
          and closed["usage"]["open_batches"] == 3, str(release))

    # 常驻上限精确拦截
    store3 = BatchStore()
    store3.configure(64 * 8 * BYTES_PER_FLOAT64, 0)
    store3.open_batch(X[:64], p, 0)
    try:
        store3.open_batch(X[:1], p, 0)
        check("常驻上限不足时拒绝开批", False)
    except BatchError:
        check("常驻上限不足时拒绝开批", True)
    check("被拒绝的开批不占用任何字节",
          store3.usage()["resident_bytes"]
          == 64 * 8 * BYTES_PER_FLOAT64)


# --------------------------------------- 8. 换版：保留模型 / 整批预测
def _quiet_step(mgr, mb_size=16, steps=1):
    cfg = RunConfig(mb_size=mb_size, lr=0.05, steps=steps,
                    mem_budget=128, disk_budget=0, recompute_budget=0)
    mgr.start(cfg)
    wait_idle(mgr)


def test_version_change():
    print("\n== 8. 训练提交 / 重置换版：逐批选择、同版共享、限额拦截 ==")
    from app import engine as eng
    from app.batches import BYTES_PER_FLOAT64, BatchError, params_nbytes

    # --- 8a. 保留原模型：批次在换版后仍用开批时的权重 ---
    mgr = TrainingManager()
    p_old = mgr.committed
    old_bytes = params_nbytes(p_old)
    mgr.batches.configure(1 << 20, 0)
    b = mgr.batches.open_batch(X[:40], p_old, 0)
    b2 = mgr.batches.open_batch(X[40:80], p_old, 0)
    check("同版两个批次共享同一份模型（版本表为空）",
          mgr.batches.usage()["model_bytes"] == 0)
    _quiet_step(mgr)
    u = mgr.batches.usage()
    check("提交后换版成功且步数 +1",
          mgr.step == 1 and mgr.last_error is None
          and u["current_version"] == 1)
    check("两个批次保留模型时只计一份历史模型字节",
          u["model_bytes"] == old_bytes and u["model_versions"] == 1,
          str(u))
    check("换版后批次版次仍为 0、步数前进到 1",
          [x["version"] for x in mgr.batches.view()["batches"]] == [0, 0]
          and u["current_step"] == 1)
    got = mgr.batches.predict_segment(b["batch_id"], 0, 40)
    check("换版后取段仍与开批时旧模型推理一致",
          np.array_equal(np.asarray(got["prediction"]),
                         eng.inference(p_old, X[:40])))
    newb = mgr.batches.open_batch(X[80:84], mgr.committed, mgr.step)
    check("换版后新开批次钉在新版次",
          newb["version"] == 1 and newb["opened_step"] == 1)

    # 关闭旧版两个批次后历史模型随之释放
    mgr.batches.close_batch(b["batch_id"])
    mgr.batches.close_batch(b2["batch_id"])
    check("旧版批次全部关闭后历史模型字节归零",
          mgr.batches.usage()["model_bytes"] == 0)

    # --- 8b. 存整批预测：释放读数，取段不再现算 ---
    mgr2 = TrainingManager()
    old2 = mgr2.committed
    mgr2.batches.configure(3000, 40)
    batch = mgr2.batches.open_batch(X[:40], old2, 0)
    calls = []
    orig = eng.inference

    def spy(params, x):
        calls.append(int(x.shape[0]))
        return orig(params, x)

    eng.inference = spy
    try:
        _quiet_step(mgr2)
    finally:
        eng.inference = orig
    check("常驻紧、允许提前推理时提交成功",
          mgr2.step == 1 and mgr2.last_error is None, mgr2.last_error or "")
    view = mgr2.batches.usage()
    check("换版为整批预测：提前推理整批 40 行并释放读数",
          calls == [40] and view["last_preinfer_rows"] == 40
          and view["input_bytes"] == 0
          and view["prediction_bytes"]
          == 40 * 2 * BYTES_PER_FLOAT64, str((calls, view)))
    got = mgr2.batches.predict_segment(batch["batch_id"], 5, 9)
    check("整批预测批次取段直接命中存量、不再现算",
          got["source"] == "stored" and got["computed_rows"] == 0
          and np.array_equal(np.asarray(got["prediction"]),
                             orig(old2, X[5:9])))
    check("整批预测批次取段结果与旧模型现算一致",
          np.array_equal(np.asarray(got["prediction"]),
                         eng.inference(old2, X[5:9])))

    # --- 8c. 限额不足：拒绝换版，训练步 / 模型 / 批次照旧 ---
    mgr3 = TrainingManager()
    mgr3.batches.configure(34000, 8)   # 4×128 行保留模型需 34560 字节 > 上限
    ids = [mgr3.batches.open_batch(X[:128], mgr3.committed, 0)["batch_id"]
           for _ in range(4)]
    digest_before = mgr3.committed.digest()
    before_batches = mgr3.batches.view()["batches"]
    _quiet_step(mgr3)
    check("两项限额不足时训练步被拒绝且给出提示",
          mgr3.step == 0 and mgr3.last_error is not None
          and "限额不足" in mgr3.last_error, mgr3.last_error or "")
    check("拒绝换版后模型与步数原样",
          mgr3.committed.digest() == digest_before and mgr3.step == 0)
    check("拒绝换版后批次版次、模式、用量原样",
          mgr3.batches.view()["batches"] == before_batches
          and mgr3.batches.current_version == 0)
    rejected = mgr3.batches.view()["last_change"]
    check("拒绝记录包含不可行方案与最小常驻量",
          rejected["ok"] is False
          and "min_resident_option" in rejected["detail"])

    # --- 8d. 重置同样走换版流程 ---
    mgr4 = TrainingManager()
    mgr4.batches.configure(9000, 8)   # 保模型 10128 > 9000，转预测需 128 > 8
    mgr4.batches.open_batch(X[:128], mgr4.committed, 0)
    res = mgr4.batches.try_advance(mgr4.committed, 0)
    check("重置前的换版同样受限额约束", res.ok is False
          and mgr4.batches.current_version == 0)


    # 多个历史版本按引用计数各自保留、关闭最后一个引用后释放
    mgr5 = TrainingManager()
    mgr5.batches.configure(1 << 20, 0)
    v0b = mgr5.batches.open_batch(X[:8], mgr5.committed, 0)
    _quiet_step(mgr5)
    v1b = mgr5.batches.open_batch(X[:8], mgr5.committed, 1)
    _quiet_step(mgr5)
    view5 = mgr5.batches.view()
    check("跨两次换版的批次各自持有其开批版次",
          [x["version"] for x in view5["batches"]] == [0, 1]
          and [v["version"] for v in view5["versions"]] == [0, 1]
          and view5["model_bytes"] == 2 * old_bytes,
          str(view5["versions"]))
    mgr5.batches.close_batch(v0b["batch_id"])
    check("关闭引用 v0 的批次只释放 v0",
          mgr5.batches.view()["model_bytes"] == old_bytes)
    mgr5.batches.close_batch(v1b["batch_id"])
    check("全部批次关闭后无历史模型常驻",
          mgr5.batches.view()["model_bytes"] == 0
          and mgr5.batches.view()["versions"] == [])

    # --- 8e. 批次 HTTP 接口 ---


def test_batch_http():
    print("\n== 8f. 批次 HTTP 接口 ==")
    from app.state import manager as web_mgr
    from app.batches import BYTES_PER_FLOAT64
    client = app.test_client()
    # 清掉此前 HTTP 测试遗留的批次（若有）
    for b in list(web_mgr.batches.batches.values()):
        web_mgr.batches.close_batch(b.batch_id)
    r = client.post("/api/batches/open", json={"readings": X[:4].tolist()})
    check("未设限额时开批返回 409", r.status_code == 409
          and not r.get_json()["ok"])
    r = client.post("/api/batches/limits",
                    json={"resident_limit": 1 << 20, "preinfer_limit": 64})
    check("设置两项限额 200", r.status_code == 200 and r.get_json()["ok"])
    r = client.post("/api/batches/open", json={"readings": X[:32].tolist()})
    body = r.get_json()
    check("开批返回批次号、版次与常驻量",
          r.status_code == 200 and body["ok"]
          and body["batch"]["rows"] == 32
          and body["batch"]["resident_bytes"]
          == 32 * 8 * BYTES_PER_FLOAT64)
    bid = body["batch"]["batch_id"]
    r = client.post(f"/api/batches/{bid}/predict",
                    json={"start": 4, "end": 12})
    pbody = r.get_json()
    check("取行段返回温度/振动两列预测",
          r.status_code == 200 and pbody["ok"]
          and pbody["rows"] == 8 and len(pbody["prediction"][0]) == 2
          and pbody["targets"] == ["温度", "振动"]
          and pbody["computed_rows"] == 8)
    r = client.post(f"/api/batches/{bid}/predict",
                    json={"start": 0, "end": 999})
    check("非法行段返回 400", r.status_code == 400)
    r = client.post(f"/api/batches/{bid}/predict",
                    json={"start": 0, "end": 2})
    called = client.post("/api/reference/full_batch", json={"lr": 0.05})
    check("有打开批次时整批对照仍不影响提交态",
          called.get_json()["ok"]
          and called.get_json()["committed_digest"]
          == web_mgr.committed.digest())
    r = client.post(f"/api/batches/{bid}/close")
    check("关闭批次释放常驻字节",
          r.status_code == 200 and r.get_json()["ok"]
          and r.get_json()["batch_state"]["open_batches"] == 0
          and r.get_json()["batch_state"]["resident_bytes"] == 0)
    r = client.post(f"/api/batches/{bid}/predict", json={"start": 0, "end": 1})
    check("已关闭批次取段返回 404", r.status_code == 404)


def main() -> int:
    test_dataset()
    test_equivalence()
    test_usage_metering()
    test_budget_rollback()
    test_scratch_faults()
    test_pause_inference()
    test_http()
    test_batch_store()
    test_version_change()
    test_batch_http()
    print("\n" + "=" * 68)
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, detail in results:
        if not ok:
            print(f"{FAIL}  {name}  {detail}")
    print(f"合计 {passed}/{total} 项通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
