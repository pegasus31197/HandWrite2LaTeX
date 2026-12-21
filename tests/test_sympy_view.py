"""Demo 的 SymPy 計算（src/demo/sympy_view.py）；沒有安裝 sympy 或 lark 時 skip。"""

import pytest

pytest.importorskip("sympy")
pytest.importorskip("lark")

from src.demo.sympy_view import evaluate  # noqa: E402


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        ("x^{2}-5x+6=0", {"kind": "solve", "latex": "x = 2,\\ 3"}),
        ("\\frac{1}{2}+\\frac{1}{3}", {"kind": "value", "latex": "= \\frac{5}{6}"}),
        ("\\sqrt{16}", {"kind": "value", "latex": "= 4"}),
        ("\\sqrt{2}", {"kind": "value", "latex": "\\approx 1.41421"}),
        ("\\int_{0}^{1}x^{2}dx", {"kind": "value", "latex": "= \\frac{1}{3}"}),
        ("(a-2x)(a+2x)", {"kind": "value", "latex": "= a^{2} - 4 x^{2}"}),
        (
            "\\sqrt{32}+\\sqrt{32}",
            {"kind": "value", "latex": "= 8 \\sqrt{2}\\quad \\approx 11.3137"},
        ),
        # 只重排成 \sqrt{2}+2，不算化簡，只列近似值
        ("\\frac{2}{\\sqrt{2+\\sqrt{2}}}", {"kind": "value", "latex": "\\approx 1.08239"}),
    ],
)
def test_evaluate(latex, expected):
    assert evaluate(latex, timeout=10) == expected


@pytest.mark.parametrize(
    "latex",
    [
        "",
        "x^{2}",  # 沒有新資訊
        "\\sin x",  # 只是換寫法
        "a\\leq b",  # 不等式不顯示
        "x+y=3",  # 兩個未知數不解
        "k=1000000000",  # 定義式
        "\\beta_{0}=1000",
        "1.379194171",  # 本身就是數字
        "\\frac{((}",  # 解析失敗
    ],
)
def test_evaluate_returns_none(latex):
    assert evaluate(latex, timeout=10) is None
