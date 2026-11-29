"""模拟暂存盘。

不真正写磁盘，用进程内字典表示驻留在暂存盘上的张量块，
但完整记录累计写盘量（按样本行计），并可注入一次性的读/写失败。
"""
from __future__ import annotations

import threading

import numpy as np


class ScratchIOError(RuntimeError):
    """模拟暂存读写失败。"""


class ScratchDisk:
    def __init__(self) -> None:
        self._blocks: dict[int, np.ndarray] = {}
        self._next_id = 0
        self._lock = threading.RLock()
        self.bytes_written_rows = 0  # 累计写盘量（样本行）
        self.bytes_read_rows = 0     # 累计读盘量（样本行，仅用于展示）
        # 一次性故障注入：触发后自动清除，保证只影响当前这一步
        self.fail_next_write = False
        self.fail_next_read = False

    def reset_counters(self) -> None:
        with self._lock:
            self.bytes_written_rows = 0
            self.bytes_read_rows = 0

    def write(self, block: np.ndarray) -> int:
        with self._lock:
            if self.fail_next_write:
                self.fail_next_write = False
                raise ScratchIOError("模拟暂存写失败（fail_next_write）")
            block_id = self._next_id
            self._next_id += 1
            # 复制一份，模拟"落盘后释放内存"的语义
            self._blocks[block_id] = block.copy()
            self.bytes_written_rows += int(block.shape[0])
            return block_id

    def read(self, block_id: int) -> np.ndarray:
        with self._lock:
            if self.fail_next_read:
                self.fail_next_read = False
                raise ScratchIOError("模拟暂存读失败（fail_next_read）")
            if block_id not in self._blocks:
                raise ScratchIOError(f"暂存块 {block_id} 不存在")
            block = self._blocks[block_id].copy()
            self.bytes_read_rows += int(block.shape[0])
            return block

    def delete(self, block_id: int) -> None:
        with self._lock:
            self._blocks.pop(block_id, None)

    def resident_blocks(self) -> int:
        with self._lock:
            return len(self._blocks)

    def clear(self) -> None:
        with self._lock:
            self._blocks.clear()
            self._next_id = 0
            self.fail_next_write = False
            self.fail_next_read = False
            self.reset_counters()
