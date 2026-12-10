"""用訓練好的 checkpoint 在某個 split 上跑 greedy，算凍結的評估指標（A–C 共用）。

    python -m src.train.score_checkpoint --checkpoint runs/c_crohme/c_crohme_ep171_exp76.47.pt

- 讀 best 檔（或 ``last.pt``）裡的 ``model`` 與 ``config``，用 ``src/train/registry.py`` 建模型。
- 預設 ``--split test``：test 一律不剔除，分母 986（CLAUDE.md「評估」）。
- 指標一律由 ``src/eval/metrics.py`` 計算；另依標註長度分組列出 ExpRate，方便寫報告。
- 輸出 ``id\\tref\\tpred`` 的 tsv（預設放在 checkpoint 旁邊），之後的評估腳本可以直接打分數。

這是 greedy 的快速版本；beam search、CPU 推論時間由之後的評估腳本負責。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import CrohmeDataset, collate, read_tsv
from src.data.normalize import normalize, tokenize
from src.data.vocab import Vocab
from src.eval.metrics import compute_metrics
from src.train import checkpoint
from src.train.registry import build_model

__all__ = ["LENGTH_BINS", "score_checkpoint"]

REPO_ROOT = Path(__file__).resolve().parents[2]

# 依標註 token 數分組（含上限）
LENGTH_BINS = ((1, 10), (11, 20), (21, 30), (31, 10**9))


def _bin_name(lo: int, hi: int) -> str:
    return f"{lo}–{hi}" if hi < 10**9 else f"≥{lo}"


def score_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = "test",
    data_root: str | Path | None = None,
    device: str | None = None,
    batch_size: int = 32,
    max_len: int = 200,
    out_tsv: str | Path | None = None,
    num_workers: int = 2,
) -> dict[str, Any]:
    """回傳 ``{"metrics", "by_length", "unseen", "n", "seconds", "tsv"}``。

    ``unseen``：只算標註沒有出現在 ``{data_root}/train.tsv`` 的樣本（split 為 train 時是 None）。
    """
    state = checkpoint.load(checkpoint_path)
    cfg = state["config"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = Vocab.from_file(REPO_ROOT / "vocab.txt")
    model = build_model(cfg["model"], vocab).to(dev)
    model.load_state_dict(state["model"])
    model.eval()

    root = Path(data_root or cfg["data"]["root"])
    ds = CrohmeDataset(root, split, vocab=None)
    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate, shuffle=False
    )
    amp = bool(cfg["train"].get("amp", True)) and dev.type == "cuda"
    ids: list[str] = []
    refs: list[str] = []
    preds: list[str] = []
    start = time.perf_counter()
    with (
        torch.no_grad(),
        torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp),
    ):
        for batch in loader:
            img = batch["img"].to(dev)
            mask = batch["img_mask"].to(dev)
            preds += model.generate(img, mask, beam_size=1, max_len=max_len)
            refs += batch["latex"]
            ids += batch["ids"]
    seconds = time.perf_counter() - start

    metrics = compute_metrics(preds, refs)
    unseen = None
    train_tsv = root / "train.tsv"
    if split != "train" and train_tsv.exists():
        seen = {latex for _, latex in read_tsv(train_tsv)}
        idx = [i for i, r in enumerate(refs) if r not in seen]
        unseen = {"n": len(idx)}
        if idx:
            unseen.update(compute_metrics([preds[i] for i in idx], [refs[i] for i in idx]))
    by_length = []
    lengths = [len(tokenize(normalize(r))) for r in refs]
    for lo, hi in LENGTH_BINS:
        idx = [i for i, n in enumerate(lengths) if lo <= n <= hi]
        if idx:
            m = compute_metrics([preds[i] for i in idx], [refs[i] for i in idx])
            by_length.append({"bin": _bin_name(lo, hi), "n": len(idx), **m})

    tsv = (
        Path(out_tsv)
        if out_tsv
        else Path(checkpoint_path).with_name(f"{Path(checkpoint_path).stem}_{split}_greedy.tsv")
    )
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        for row in zip(ids, refs, preds, strict=True):
            f.write("\t".join(row) + "\n")
    return {
        "metrics": metrics,
        "by_length": by_length,
        "unseen": unseen,
        "n": len(refs),
        "seconds": seconds,
        "tsv": str(tsv),
        "epoch": state.get("epoch"),
    }


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def main(argv: list[str] | None = None) -> int:
    # Windows 主控台或 Tee-Object 用 cp950 時，印不出的字改成 ? 而不是中斷程式
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="checkpoint 在某個 split 上的 greedy 指標")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", help="覆寫 checkpoint 設定裡的 data.root")
    parser.add_argument("--device", help="預設有 GPU 就用 GPU")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--out", help="預測 tsv 的路徑（預設放在 checkpoint 旁邊）")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    r = score_checkpoint(
        args.checkpoint,
        split=args.split,
        data_root=args.data,
        device=args.device,
        batch_size=args.batch_size,
        max_len=args.max_len,
        out_tsv=args.out,
        num_workers=args.num_workers,
    )
    m = r["metrics"]
    print(
        f"===== {Path(args.checkpoint).name}（epoch {r['epoch']}）在 {args.split} 上（greedy）====="
    )
    print(
        f"筆數 {r['n']}｜ExpRate {_pct(m['exp_rate'])}｜≤1 {_pct(m['within_1'])}"
        f"｜≤2 {_pct(m['within_2'])}｜SER {_pct(m['ser'])}｜{r['seconds']:.0f} s"
    )
    u = r["unseen"]
    if u and u["n"]:
        print(
            f"標註沒出現在 train 的 {u['n']} 筆：ExpRate {_pct(u['exp_rate'])}"
            f"｜≤2 {_pct(u['within_2'])}｜SER {_pct(u['ser'])}"
        )
    print("依標註長度（token 數）：")
    for b in r["by_length"]:
        print(
            f"  {b['bin']:>6}：{b['n']:4d} 筆｜ExpRate {_pct(b['exp_rate'])}"
            f"｜≤2 {_pct(b['within_2'])}｜SER {_pct(b['ser'])}"
        )
    print(f"預測已寫入 {r['tsv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
