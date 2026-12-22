"""在獨立的子行程跑 SymPy，超過時限就結束子行程（Demo 用）。

為什麼不用執行緒加逾時：像 ``9^{9^{9}}`` 這種式子，Python 的大整數運算是一整段 C 程式碼、
不會釋放 GIL，背景執行緒算的時候整個伺服器（包含網頁請求）都會卡住，逾時也沒用。
放在子行程就不會影響伺服器；逾時時把子行程結束掉，下次呼叫再重新啟動。

用法：``SympyWorker("模組:函式")``，函式收一個 LaTeX 字串、回傳可以 pickle 的結果；
函式拋例外時回傳 None。子行程用 ``spawn`` 啟動（Windows 只有這種），第一次呼叫會等它
import 完 SymPy，這段等待不算在計算時限內。
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import threading
from typing import Any

__all__ = ["SympyWorker"]


def _serve(conn: Any, target: str) -> None:  # 子行程
    module, name = target.split(":")
    fn = getattr(importlib.import_module(module), name)
    conn.send("ready")
    while True:
        try:
            latex = conn.recv()
        except EOFError:
            return
        try:
            result = fn(latex)
        except Exception:
            result = None
        conn.send(result)


class SympyWorker:
    """``evaluate(latex, timeout)``：回傳 ``target`` 函式的結果；逾時或出錯回傳 None。"""

    def __init__(self, target: str, startup_timeout: float = 60.0) -> None:
        self.target = target
        self.startup_timeout = startup_timeout
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._conn: Any = None
        self._lock = threading.Lock()

    def _start(self) -> bool:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_serve, args=(child, self.target), daemon=True, name="sympy-worker"
        )
        proc.start()
        child.close()
        try:
            ready = parent.poll(self.startup_timeout) and parent.recv() == "ready"
        except (OSError, EOFError):  # 子行程啟動失敗（例如 import 錯誤）
            ready = False
        if not ready:
            proc.kill()
            parent.close()
            return False
        self._proc, self._conn = proc, parent
        return True

    def _stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(timeout=5)
        if self._conn is not None:
            self._conn.close()
        self._proc = self._conn = None

    def evaluate(self, latex: str, timeout: float = 2.0) -> Any:
        with self._lock:
            try:
                if (self._proc is None or not self._proc.is_alive()) and not self._start():
                    return None
                self._conn.send(latex)
                if self._conn.poll(timeout):
                    return self._conn.recv()
            except (OSError, EOFError):
                pass
            self._stop()  # 逾時或子行程壞掉：結束它，下次重新啟動
            return None

    def close(self) -> None:
        with self._lock:
            self._stop()
