"""Demo 的輸入前處理：所有 Demo 輸入都經過這裡，與訓練一致（CLAUDE.md「Demo」）。

目前支援筆跡輸入（Zenbook Duo 書寫板，``src/demo/board.py``）：筆跡座標直接用訓練資料的
``render`` 渲染，所以內容高 100 px、padding 8 px、黑底白字、反鋸齒都與 ``data/processed``
的影像相同，不經過點陣影像的裁切與縮放。

點陣影像（Gradio Sketchpad、圖片上傳）的裁切 bounding box、轉黑底白字、縮放，
由 Demo 負責人補在這個模組。

torch 只在 ``to_batch`` 內 import，其餘部分只依賴 Pillow。
"""

import math
from typing import TYPE_CHECKING

from PIL import Image

from src.data.inkml import Ink
from src.data.render import render

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["MAX_POINTS", "MAX_STROKES", "ink_from_json", "ink_to_image", "to_batch"]

# 擋掉異常大的請求；CROHME 最長的樣本約 100 條筆畫、幾千個點
MAX_STROKES = 500
MAX_POINTS = 50_000


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def ink_from_json(strokes: object) -> Ink:
    """驗證並轉換 JSON 筆跡 ``[[[x, y], ...], ...]``（x 向右、y 向下，單位不拘）。

    每個點可以多帶欄位（時間、筆壓），只取前兩個；空的筆畫略過。
    不合法（型別錯、非有限數值、超過 ``MAX_STROKES`` / ``MAX_POINTS``）時拋 ``ValueError``。
    """
    if not isinstance(strokes, list):
        raise ValueError("筆跡必須是筆畫的 list")
    if len(strokes) > MAX_STROKES:
        raise ValueError(f"筆畫超過 {MAX_STROKES} 條")
    ink: Ink = []
    total = 0
    for i, stroke in enumerate(strokes):
        if not isinstance(stroke, list):
            raise ValueError(f"第 {i} 條筆畫不是 list")
        points = []
        for p in stroke:
            if not isinstance(p, list | tuple) or len(p) < 2 or not all(map(_number, p[:2])):
                raise ValueError(f"第 {i} 條筆畫有不合法的點：{p!r}")
            points.append((float(p[0]), float(p[1])))
        total += len(points)
        if total > MAX_POINTS:
            raise ValueError(f"點數超過 {MAX_POINTS}")
        if points:
            ink.append(points)
    return ink


def ink_to_image(ink: Ink) -> Image.Image:
    """筆跡 → 模型輸入影像：與訓練相同的 ``render``，不做資料增強。"""
    return render(ink)


def to_batch(image: Image.Image) -> tuple["Tensor", "Tensor"]:
    """單張影像 → ``img (1, 1, H, W)`` float32 [0, 1] 與 ``img_mask (1, H, W)``（全 False）。"""
    import torch

    from src.data.dataset import image_to_tensor

    img = image_to_tensor(image).unsqueeze(0)
    mask = torch.zeros(1, img.shape[2], img.shape[3], dtype=torch.bool)
    return img, mask
