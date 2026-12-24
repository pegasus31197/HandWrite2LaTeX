"""Demo 的 attention 熱力圖：把 ``src/eval/attention_maps.py`` 的結果轉成前端要的 JSON。

前端（``heatmap.js``）收到的格式：``{"note": 說明文字, "items": [{"label", "title", "src"}]}``，
``src`` 是疊好熱力圖的 JPEG（data URL）。``{``、``}`` 沒有對應的筆跡，不列出。
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Sequence
from typing import Any

from PIL import Image

from src.demo.palette import LABELS
from src.eval.attention_maps import attention_maps, overlay

__all__ = ["NO_ATTENTION", "NO_SYMBOLS", "heatmap_error", "heatmap_note", "heatmap_value"]

NO_ATTENTION = "這個模型沒有 attention（模型 A 把整張圖壓成一個向量），所以沒有熱力圖。"
NO_SYMBOLS = "辨識結果沒有可以顯示的符號。"
HINT = "滑到或點選符號，看模型寫出它時注意影像的哪裡（橘色 = 注意力高；點選後可用 ← → 切換）。"


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def heatmap_note(note: str) -> str:
    """只有說明文字、沒有圖的內容。"""
    return json.dumps({"note": note, "items": []}, ensure_ascii=False)


def heatmap_error(exc: Exception) -> str:
    return heatmap_note(f"⚠️ 熱力圖產生失敗：{type(exc).__name__}: {exc}")


def heatmap_value(model: Any, img: Image.Image, tokens: Sequence[str]) -> str:
    """辨識結果 → 前端的 JSON 字串；熱力圖出錯時只寫出原因，不影響辨識結果。"""
    try:
        maps = attention_maps(model, img, tokens)
        if maps is None:
            return heatmap_note(NO_ATTENTION)
        items = [
            {
                "label": LABELS.get(token, token),
                "title": token,
                "src": _data_url(overlay(img, maps, i)),
            }
            for i, token in enumerate(tokens)
            if token not in ("{", "}")
        ]
    except Exception as exc:  # 熱力圖是附加資訊
        return heatmap_error(exc)
    if not items:
        return heatmap_note(NO_SYMBOLS)
    return json.dumps({"note": HINT, "items": items}, ensure_ascii=False)
