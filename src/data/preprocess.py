"""Demo 輸入（畫布、照片）→ 與 ``data/processed`` 相同格式的影像（負責：楊昕）。

CLAUDE.md「資料」：所有 Demo 輸入都必須經過這裡，與訓練一致：
黑底白字灰階（0 = 背景）、筆跡內容高縮放到 ``TARGET_HEIGHT``（100 px），
內容寬 ≤ ``MAX_WIDTH - 2 * PADDING``、高 ≤ ``MAX_HEIGHT - 2 * PADDING``，四周 padding 8 px。

步驟：

1. 轉灰階（透明背景先疊在白底上）。
2. 判斷底色：背景亮（白紙、白畫布）就反相，讓筆畫是亮的。
3. 照片：除以大範圍模糊後的背景估計，消除光線不均；再用 Otsu 門檻分出筆跡，
   把背景壓成 0、筆畫拉到接近 255（保留邊緣的灰階，類似渲染的反鋸齒）。
4. 去掉零星雜點後，依筆跡的外框裁切，縮放到訓練用的大小。
5. 調整筆畫粗細：訓練影像的筆畫約 3 px（增強時 2–4 px），估計縮放後的粗細，
   太粗就侵蝕、太細就膨脹，讓畫布上用粗筆寫的字也接近訓練分布。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from src.data.render import MAX_HEIGHT, MAX_WIDTH, PADDING, TARGET_HEIGHT

__all__ = ["estimate_stroke_width", "otsu_threshold", "preprocess", "to_gray"]

# 筆畫粗細（px）超出這個範圍才調整；訓練時增強範圍是 2–4 px
STROKE_RANGE = (2.0, 4.5)


def to_gray(img: Image.Image | np.ndarray) -> Image.Image:
    """任何模式的影像 → ``"L"``；有透明度時先疊在白底上（畫布的空白處是透明的）。"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)
    return img.convert("L")


def otsu_threshold(values: np.ndarray) -> float:
    """``uint8`` 陣列的 Otsu 門檻（類間變異最大）。"""
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128.0
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mean_all = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean_all * w0 / total - m0) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0
    return float(np.argmax(between))


def estimate_stroke_width(ink: np.ndarray) -> float | None:
    """二值筆跡的平均筆畫寬 ≈ 2 × 面積 / 周長（細長筆畫的近似）。沒有筆跡時回傳 None。"""
    area = float(ink.sum())
    if area == 0:
        return None
    padded = np.pad(ink, 1)
    edges = (
        (padded[1:-1, 1:-1] & ~padded[:-2, 1:-1]).sum()
        + (padded[1:-1, 1:-1] & ~padded[2:, 1:-1]).sum()
        + (padded[1:-1, 1:-1] & ~padded[1:-1, :-2]).sum()
        + (padded[1:-1, 1:-1] & ~padded[1:-1, 2:]).sum()
    )
    return 2.0 * area / max(float(edges), 1.0)


def _normalize_ink(gray: np.ndarray, photo: bool) -> np.ndarray:
    """亮筆畫、暗背景的灰階 → 背景 0、筆畫 ~255 的 float 陣列。"""
    g = gray.astype(np.float64)
    if photo:
        # 背景估計：大半徑模糊（筆畫被抹掉），相減後消除陰影與光線不均
        radius = max(8, min(gray.shape) // 12)
        bg = np.asarray(
            Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float64
        )
        g = np.clip(g - bg, 0, None)
        if g.max() > 0:
            g = g * (255.0 / g.max())
    thr = otsu_threshold(np.clip(g, 0, 255).astype(np.uint8))
    ink = g[g > thr]
    if ink.size == 0:
        return np.zeros_like(g)
    lo = thr * 0.5
    hi = max(float(np.percentile(ink, 90)), lo + 1.0)
    return np.clip((g - lo) / (hi - lo), 0, 1) * 255.0


def _despeckle(mask: np.ndarray) -> np.ndarray:
    """去掉孤立的雜點（3×3 開運算），只用來決定裁切外框。"""
    img = Image.fromarray((mask * 255).astype(np.uint8))
    opened = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    out = np.asarray(opened) > 0
    return out if out.any() else mask


def preprocess(img: Image.Image | np.ndarray, *, photo: bool | None = None) -> Image.Image:
    """Demo 輸入 → ``"L"`` 模式、黑底白字、與訓練影像同尺寸規則的影像。

    Args:
        img: 畫布或照片（Pillow 影像或 ``(H, W[, C])`` 陣列）。
        photo: 是否為照片（做光線校正與去雜點）。None 時自動判斷：
            灰階值種類很多（不是乾淨的畫布）就當照片。

    沒有筆跡時回傳 ``(1 + 2 * PADDING)`` 見方的全黑影像。
    """
    gray = to_gray(img)
    arr = np.asarray(gray)
    if float(np.median(arr)) > 127:  # 亮背景 → 反相成黑底白字
        arr = 255 - arr
    if photo is None:
        photo = len(np.unique(arr)) > 64 and float(np.std(arr)) > 2.0
    norm = _normalize_ink(arr.astype(np.uint8), photo)
    mask = norm > 64
    if photo:
        mask = _despeckle(mask)
    empty = Image.new("L", (1 + 2 * PADDING, 1 + 2 * PADDING), 0)
    if not mask.any():
        return empty
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = norm[y0:y1, x0:x1]
    h, w = crop.shape

    # 與 render.fit_ink 相同的縮放規則
    max_w, max_h = MAX_WIDTH - 2 * PADDING, MAX_HEIGHT - 2 * PADDING
    scale = min(TARGET_HEIGHT / h, max_h / h, max_w / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    content = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)

    width = estimate_stroke_width(np.asarray(content) > 127)
    if width is not None:
        lo, hi = STROKE_RANGE
        if width > hi:  # 太粗：侵蝕（每次約少 2 px）
            for _ in range(min(4, round((width - 3.0) / 2))):
                content = content.filter(ImageFilter.MinFilter(3))
        elif width < lo:  # 太細：膨脹
            content = content.filter(ImageFilter.MaxFilter(3))

    out = Image.new("L", (new_w + 2 * PADDING, new_h + 2 * PADDING), 0)
    out.paste(content, (PADDING, PADDING))
    return ImageOps.autocontrast(out) if np.asarray(out).max() > 0 else out
