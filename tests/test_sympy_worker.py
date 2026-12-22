"""src/demo/sympy_worker.py：子行程計算、逾時結束、失敗時回傳 None。不需要 sympy。"""

from src.demo.sympy_worker import SympyWorker


def test_worker_runs_target_in_subprocess():
    worker = SympyWorker("src.data.normalize:normalize")
    try:
        assert worker.evaluate("x ^ 2", timeout=30) == "x^{2}"
        assert worker.evaluate("\\frac12", timeout=30) == "\\frac{1}{2}"
    finally:
        worker.close()


def test_worker_returns_none_on_exception_and_bad_target():
    worker = SympyWorker("src.data.normalize:tokenize")
    try:
        assert worker.evaluate(None, timeout=30) is None  # 函式拋例外 → None，子行程繼續用
        assert worker.evaluate("x", timeout=30) == ["x"]
    finally:
        worker.close()
    broken = SympyWorker("src.data.no_such_module:fn", startup_timeout=30)
    assert broken.evaluate("x", timeout=1) is None
    broken.close()
