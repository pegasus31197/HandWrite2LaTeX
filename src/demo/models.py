"""Demo 的模型資料夾：掃描、載入、辨識（負責：joe20051119）。

把訓練輸出的 checkpoint（``*.pt``）放進模型資料夾（預設 ``demo_models/``，可用子資料夾），
Demo 的下拉選單就會列出；換掉資料夾裡的檔案（同名覆蓋也可以）後，下次辨識會自動重新載入。

- A–C：``src/train/registry.py`` 建模型，有 ``ema`` 時用 EMA 權重（與 score_checkpoint 相同）。
- D：``TrOCRRecognizer``（第一次載入會從 Hugging Face 下載 / 讀取預訓練設定與 tokenizer）。
- 只列出這個訓練框架存的檔；``last.pt`` 也可以用，但通常放 best 檔就好。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.dataset import collate, image_to_tensor
from src.train import checkpoint

__all__ = [
    "ModelEntry",
    "ModelStore",
    "describe",
    "load_model",
    "model_index",
    "recognize",
    "scan_models",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = {"a": "A：GRU", "b": "B：GRU + attention", "c": "C：Transformer", "d": "D：TrOCR"}
_BEST = re.compile(
    r"^(?P<model>[a-z])_(?P<data>[\w-]+?)_ep(?P<epoch>\d+)_exp(?P<exp>\d+(?:\.\d+)?)$"
)


@dataclass(frozen=True)
class ModelEntry:
    path: Path
    label: str  # 下拉選單顯示的文字


def describe(path: Path, root: Path) -> str:
    """``d_crohme_ep16_exp74.43.pt`` → ``D：TrOCR｜crohme｜ep16｜val 74.43%（子資料夾/檔名）``。"""
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    m = _BEST.match(path.stem)
    if not m:
        return rel
    name = MODEL_NAMES.get(m["model"], m["model"].upper())
    return f"{name}｜{m['data']}｜ep{m['epoch']}｜val {m['exp']}%（{rel}）"


def scan_models(folder: str | Path) -> list[ModelEntry]:
    """遞迴找 ``*.pt``，依模型代號、val ExpRate（高→低）排序。資料夾不存在時回傳空 list。"""
    root = Path(folder)
    if not root.is_dir():
        return []

    def key(p: Path) -> tuple[str, float, str]:
        m = _BEST.match(p.stem)
        return (m["model"], -float(m["exp"]), str(p)) if m else ("~", 0.0, str(p))

    base = root.resolve()
    paths = sorted(
        (
            p
            for p in root.rglob("*.pt")
            if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(base)
        ),
        key=key,
    )
    return [ModelEntry(p, describe(p, root)) for p in paths]


def model_index(root: Path, subfolder: str = ".") -> dict[str, ModelEntry]:
    """root 是啟動時已解析的絕對路徑。網頁輸入只用來篩選清單。"""
    group = Path(subfolder)
    if group.anchor or ".." in group.parts or root.resolve() != root:
        return {}
    index = {}
    for entry in scan_models(root):
        rel = entry.path.relative_to(root)
        if rel.parent.is_relative_to(group):
            index[rel.as_posix()] = entry
    return index


def load_model(path: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """依 checkpoint 裡 ``config.model.name`` 建出對應的 ``Recognizer`` 並載入權重。"""
    state = checkpoint.load(path)
    cfg: dict[str, Any] = state["config"]
    name = cfg["model"].get("name")
    if name == "d":
        from src.models.model_d import TrOCRRecognizer

        model = TrOCRRecognizer.from_config(cfg["model"])
        model.load_state_dict(state["model"])
    else:
        from src.data.vocab import Vocab
        from src.train.registry import build_model

        model = build_model(cfg["model"], Vocab.from_file(REPO_ROOT / "vocab.txt"))
        model.load_state_dict(state["ema"] if state.get("ema") is not None else state["model"])
    return model.to(device).eval()


def recognize(
    model: torch.nn.Module,
    img: Image.Image,
    *,
    beam_size: int = 1,
    max_len: int = 200,
    return_ids: bool = False,
) -> str | tuple[str, list[int] | None]:
    """``preprocess`` 過的影像（黑底白字）→ 以空白分隔 token 的 LaTeX。

    ``return_ids=True`` 時另外回傳模型 D 正規化前的 TrOCR id（不含起始與結尾；A–C 為 None）。
    """
    from src.models.model_d import TROCR_EOS_ID, TrOCRRecognizer, to_pixels

    param = next(model.parameters(), None)  # int8 模型的 Linear 權重不算 parameter，可能沒有
    device = param.device if param is not None else torch.device("cpu")
    ids = None
    with torch.no_grad():
        if isinstance(model, TrOCRRecognizer):
            x = to_pixels(img, model.image_mode, model.image_size).unsqueeze(0).to(device)
            out = model.generate_ids(x, beam_size=beam_size, max_len=max_len)
            (pred,) = model.decode(out)
            ids = out[0, 1:].tolist()
            ids = ids[: ids.index(TROCR_EOS_ID)] if TROCR_EOS_ID in ids else ids
        else:
            batch = collate([{"id": "demo", "latex": "", "img": image_to_tensor(img)}])
            (pred,) = model.generate(
                batch["img"].to(device),
                batch["img_mask"].to(device),
                beam_size=beam_size,
                max_len=max_len,
            )
    return (pred, ids) if return_ids else pred


class ModelStore:
    """載入過的模型快取：以（路徑、修改時間、大小、int8）為 key，檔案被換掉就重新載入。"""

    def __init__(self, device: str | torch.device = "cpu", capacity: int = 2) -> None:
        self.device = torch.device(device)
        self.capacity = capacity
        self._cache: dict[tuple[str, int, int, bool], torch.nn.Module] = {}
        self._lock = threading.Lock()

    @staticmethod
    def version(path: str | Path) -> tuple[int, int]:
        """（修改時間、大小）：和之前不同就代表檔案被換掉了。"""
        st = Path(path).stat()
        return st.st_mtime_ns, st.st_size

    def get(self, path: str | Path, *, int8: bool = False) -> torch.nn.Module:
        p = Path(path)
        key = (str(p.resolve()), *self.version(p), int8)
        with self._lock:
            if key not in self._cache:
                # 同一個檔案的舊版本（被覆蓋）一併丟掉，再依容量淘汰最舊的
                for k in [k for k in self._cache if k[0] == key[0]]:
                    del self._cache[k]
                while len(self._cache) >= self.capacity:
                    del self._cache[next(iter(self._cache))]
                model = load_model(p, self.device)
                if int8 and self.device.type == "cpu":  # 只有 D（TrOCR）有 int8 版本
                    from src.models.model_d import TrOCRRecognizer
                    from src.train.score_d import quantize_int8

                    if isinstance(model, TrOCRRecognizer):
                        model = quantize_int8(model)
                self._cache[key] = model
            return self._cache[key]
