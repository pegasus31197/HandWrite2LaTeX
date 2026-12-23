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

__all__ = ["NO_ATTENTION", "heatmap_value"]

NO_ATTENTION = "這個模型沒有 attention（模型 A 把整張圖壓成一個向量），所以沒有熱力圖。"
HINT = "滑到或點選符號，看模型寫出它時注意影像的哪裡（橘色 = 注意力高；也可用 ← → 切換）。"


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def heatmap_value(model: Any, img: Image.Image, tokens: Sequence[str]) -> str:
    """辨識結果 → 前端的 JSON 字串；熱力圖出錯時只寫出原因，不影響辨識結果。"""
    items: list[dict[str, str]] = []
    try:
        maps = attention_maps(model, img, tokens)
        note = NO_ATTENTION if maps is None else HINT
        if maps is not None:
            for i, token in enumerate(tokens):
                if token not in ("{", "}"):
                    src = _data_url(overlay(img, maps, i))
                    items.append({"label": LABELS.get(token, token), "title": token, "src": src})
    except Exception as exc:  # 熱力圖是附加資訊
        items, note = [], f"⚠️ 熱力圖產生失敗：{type(exc).__name__}: {exc}"
    return json.dumps({"note": note, "items": items}, ensure_ascii=False)
