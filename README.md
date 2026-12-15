# HandWrite2LaTeX

手寫數學式辨識（Handwritten Math → LaTeX）。NCUE 深度學習期末專題。規格見 [CLAUDE.md](CLAUDE.md)。

## 安裝

Python 3.11。torch 從 PyTorch 的 cu128 index 安裝（`requirements.txt` 第一行已設定）：

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

只跑測試的話，裝 `pytest` 與 `ruff` 即可；normalize、metrics、vocab 與腳本都不需要 torch，`tests/test_base.py` 在沒有 torch 時會 skip。

## 開發

commit 前：

```bash
ruff format . && ruff check . && pytest
```

import 一律寫 `from src.data.normalize import normalize, tokenize`；腳本用 `python -m` 從 repo 根目錄執行。

## 腳本

下載原始 CROHME 2014 InkML（從 Zenodo 只抓需要的約 30 MB，放到 `data/raw/crohme2014/`）：

```bash
python -m scripts.fetch_crohme
```

盤點原始 CROHME InkML 的標註（可一次給多個目錄，各自輸出一份報告；有 `vocab.txt` 之後可加 `--vocab vocab.txt` 列出 vocab 以外的 token）：

```bash
python -m scripts.inventory_labels path/to/crohme/train path/to/crohme/test
```

把原始 CROHME 2014 InkML 轉成 `data/processed/`（PNG、tsv、筆跡檔；會套用 `scripts/crohme2014/fixes.tsv` 修正標註；約 1–2 分鐘）：

```bash
python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
```

從 `data/processed/train.tsv` 產生 `vocab.txt`（已凍結，repo 內已有；已存在時要加 `--force`）：

```bash
python -m scripts.build_vocab --input data/processed/train.tsv --output vocab.txt
```

## Demo：Zenbook Duo 書寫板

> 這是 Demo 的附加功能。一般電腦（單螢幕、滑鼠或觸控筆）也能用：書寫板和結果頁開成兩個視窗或分頁，用滑鼠寫字即可；不需要 GPU。

在 C 面（ScreenPad Plus）手寫、按「揭曉」後在主螢幕顯示結果（KaTeX 渲染、LaTeX、SymPy 計算、模型看到的影像）。
兩頁在同一個瀏覽器內同步，建議用 Edge 或 Chrome；不需要網路（KaTeX 已放在 `src/demo/static/vendor/`）。

```bash
python -m src.demo.board --checkpoint path/to/model_c.pt
```

預設用 beam search（`--beam 5`，與主表相同）；要更快可以加 `--beam 1`（greedy）。

模型還沒訓練好時，可以用示範模式先測 UI（不跑模型，輪流回傳示範結果，結果頁會標示「結果是假的」）：

```bash
python -m src.demo.board --stub
```

1. 啟動後瀏覽器會開書寫板 `http://127.0.0.1:8000/board`：把視窗拖到 C 面，按「全螢幕」。
2. 在書寫板按「主螢幕」開結果頁（第一次會詢問「視窗管理」權限，允許後會直接開在主螢幕），按「全螢幕」。
3. 寫完按「揭曉」（或 Enter）。偵測到觸控筆後會忽略手指（防手掌誤觸）；筆的橡皮擦端或側鍵可以擦掉整條筆畫。
