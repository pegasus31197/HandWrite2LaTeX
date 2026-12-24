# 模型 D（TrOCR 微調）+ Demo 開發指南（給 joe20051119 與 AI 助手）

> 作者：pegasus31197（資料管線、encoder、訓練框架負責人）。最後更新：2026-12-10。
> 規格以 repo 根目錄的 `CLAUDE.md` 為準（檔名是給 Claude Code 讀的，內容就是全組規格），本檔只說明「要做什麼、怎麼接上現有程式」。
> 模型 D 是你確定負責的部分。第 6 節的 Gradio Demo 與第 7 節的自建測試集來自分工建議，**還沒經組內確認**。

## 0. 給 AI 助手的指示（請先讀完再動手）

1. 先讀 `CLAUDE.md`（全組規格）、本檔、`src/models/base.py`、`src/data/dataset.py`、`src/train/checkpoint.py`、`src/train/train.py`（D 的訓練流程要照它的慣例）。
2. 回覆使用繁體中文；程式碼、變數、技術名詞用英文。
3. **不可修改**（全組共用或已凍結）：`src/data/`（Demo 的 `src/data/preprocess.py` 例外，見第 6 節）、`src/eval/metrics.py`、`src/models/base.py`、`src/models/encoder.py`、`src/models/model_c.py`、`src/train/train.py`、`src/train/checkpoint.py`、`vocab.txt`、`scripts/`、`CLAUDE.md`。需要改這些檔案時，停下來請 joe20051119 聯絡 pegasus31197，不要自己改。
4. 不要自己假設規格裡標【TBD】的項目，遇到時先提醒。
5. 每次 commit 前執行 `ruff format . && ruff check .` 與 `pytest`，全部通過才 commit。
6. import 一律從 repo 根目錄寫（`from src.data.dataset import CrohmeDataset`），腳本用 `python -m ...` 執行；專案不打包成 package。
7. 一個 PR 只做一件事：模型 D、Demo 各開一條 branch、各一個 PR。

## 1. 現在有什麼可以直接用

| 東西 | 位置 | 狀態 |
|---|---|---|
| 資料管線（下載、渲染、Dataset、資料增強） | `src/data/`、`scripts/` | 完成；`CrohmeDataset` 可以傳入自己的 `transform` |
| 正規化與評估指標 | `src/data/normalize.py`、`src/eval/metrics.py` | 凍結；D 的輸出也走同一套流程打分數 |
| checkpoint 工具（原子寫入、`best_name`、RNG 存取） | `src/train/checkpoint.py` | 完成，D 的訓練程式可以直接用 |
| 共用訓練框架 | `src/train/train.py` | A–C 用；D 的 tokenizer 和影像格式不同，不直接套用（見第 4 節） |
| Zenbook Duo 書寫板 Demo（筆跡輸入、SymPy、KaTeX 離線） | `feat/duo-board` branch 的 `src/demo/` | 完成；Gradio Demo 可以共用其中的元件 |

## 2. 開始之前：取得程式碼、開 branch

模型 D 從 `feat/train` 開（它包含資料管線與 checkpoint 工具；還沒合併進 `main`）：

```bash
git fetch origin
git switch -c feat/<你的名字>-model-d origin/feat/train
```

- branch 命名照 `CLAUDE.md` 的 Git 規則：`{feat|fix|exp|docs}/{owner}-{簡述}`。
- commit 訊息用 Conventional Commits：`feat: TrOCR 微調訓練腳本`。
- 等 `feat/train` 合併進 `main` 之後，再開 PR 到 `main`。期間有更新就用 `git merge origin/feat/train`（禁止 rebase、force push）。

本機環境：

```bash
python -m venv .venv            # 或 conda create -n hw2latex python=3.11
pip install -r requirements.txt  # 已包含 transformers==5.26.0
python -m scripts.fetch_crohme
python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
pytest
```

prepare 完成時應該印出 train 8,392、val 442、test 986。

## 3. 模型 D 的規格

### 已經定好的（不可改）
- 預訓練模型：`microsoft/trocr-small-handwritten`（`VisionEncoderDecoderModel`）。
  - encoder：DeiT，輸入 384×384 RGB，12 層，hidden 384。
  - decoder：TrOCR，6 層，d_model 256。
  - tokenizer：`XLMRobertaTokenizer`（sentencepiece，64,044 個 token）。`pad=1`、`eos=2`、`decoder_start_token_id=2`。
- 資料：和 A–C 相同（CROHME train 8,392 / val 442 / test 986，同樣的資料增強），用 `CrohmeDataset(root, split, vocab=None, augment=..., transform=...)` 讀取。
- 介面：繼承 `Recognizer`。`img` 是 processor 產生的 `(B, 3, 384, 384)`，`img_mask` 可以忽略。
- `generate` 的輸出格式和 A–C 一樣：**token 用單一空白串接**。TrOCR 解碼出 LaTeX 字串 `s` 之後，回傳 `" ".join(tokenize(normalize(s)))`（`from src.data.normalize import normalize, tokenize`）。
- 評估和 A–C 完全相同（第 5 節）。

### 由你用實驗決定的（`CLAUDE.md` 已授權）
1. **輸出 vocab**：
   - (a) 沿用 TrOCR tokenizer：直接訓練 LaTeX 字串，保留預訓練 decoder 的知識。
   - (b) 改用 `vocab.txt`（112 個 token）：換掉 decoder 的 embedding 和輸出層，輸出和 A–C 一致，但這兩層要從頭學。
   - 建議先做 (a)，因為改動最少；有時間再比較 (b)。
2. **影像怎麼變成 384×384**（最可能影響分數的地方）：
   - 我們的影像是**黑底白字**，高 ≤128、寬 ≤1024，最寬可達 8:1。
   - TrOCR 是用**白底黑字**的手寫文字行預訓練的，所以一定要先**反相**（`ImageOps.invert`）再轉 RGB。
   - 直接 resize 到 384×384 會把寬式子壓扁、矮式子拉高。可以比較：(i) 直接 resize（processor 的預設）；(ii) 先用白色補成正方形再 resize。兩種的 val ExpRate 都記錄下來，寫進報告。
3. 學習率、epoch 數、batch size：微調常見的起點是 lr 5e-5、AdamW、warmup 約 500 步。D 的訓練預算待組內決定。

### 預期
MathWriting 論文報告的 TrOCR 微調 exact match 只有約 25%。D 是「大型預訓練模型 vs. 專門設計的小模型」的對照組，分數不必高，重點是實驗紀錄完整。

## 4. 訓練程式（`src/train/train_d.py`）

共用框架的 collate 和 loss 是照 `vocab.txt` 設計的，所以 D 要寫自己的訓練程式，但**慣例要和框架相同**，最後才能放進同一張表比較：

| 項目 | 要求 |
|---|---|
| seed | 42（`random`、`torch`；DataLoader 的 shuffle 用固定 seed 的 generator） |
| 設定 | YAML：`configs/model_d.yaml`，分成 `model`、`train`、`data` 三個區段 |
| AMP | CUDA 上 fp16 autocast + GradScaler（Colab T4 不支援 bf16） |
| 選 best | 每個 epoch 用 val 跑 greedy，以 `src/eval/metrics.py` 算 ExpRate 挑 best（同分看 SER） |
| 檔名 | 用 `src/train/checkpoint.py` 的 `best_name("d", "crohme", epoch, exp_rate)`，例如 `d_crohme_ep12_exp20.36.pt` |
| 續訓 | 每個 epoch 存 `last.pt`（model、optimizer、scheduler、scaler、epoch、RNG），`--resume` 接著跑；用 `checkpoint.save`／`load`、`capture_rng`／`restore_rng` |
| 紀錄 | TensorBoard + `metrics.jsonl`，欄位名稱比照 `train.py` |

TrOCR 的設定細節（漏掉的話訓練會靜悄悄地出錯）：
- `model.config.decoder_start_token_id = 2`、`model.config.pad_token_id = 1`、`model.config.eos_token_id = 2`。這個 checkpoint 的 decoder 設定是用 `2`（`</s>`）當起始 token。網路上的 TrOCR 教學常寫 `cls_token_id`（XLM-R 的 `<s>` = 0），照抄會和預訓練時不一致。
- `labels` 裡 padding 的位置要設成 **-100**，不能用 1，否則 loss 會去學 padding。
- `labels` 的長度上限 200 個 TrOCR token 以上；確認 train 裡最長的式子沒有被截斷（先統計一次 tokenize 後的最大長度）。

`src/models/model_d.py`：`class TrOCRRecognizer(Recognizer)`，包住 `VisionEncoderDecoderModel` 和 processor，提供 `forward`（回傳 logits）與 `generate`（`num_beams=beam_size`、`max_length=max_len`，輸出照第 3 節的格式）。

測試（`tests/test_model_d.py`）：下載模型需要網路，測試用 `pytest.importorskip("transformers")`；可以用 `VisionEncoderDecoderConfig` 建一個極小的隨機模型，不必下載。至少要測：

- `generate` 的輸出格式
- 影像有做反相
- `labels` 的 padding 是 -100
- 兩筆 overfit（overfit 前要把所有 dropout 設成 0）

## 5. 評估

- test 一律不剔除，分母 986；預測與標註都經過 `normalize` → `tokenize` 再比較。指標一律呼叫 `src/eval/metrics.py`，不可自己重算。
- 共用評估腳本（`src/eval/evaluate.py`，Loui-14 負責，建議中）會提供 `score` 指令，吃 `id\tref\tpred` 格式的 tsv。D 用自己的程式產生同格式的 tsv，例如 `results/d_test_beam5.tsv`，再用同一個指令打分數。
- **推論時間要及早量**：規格是 i5-10210U、batch=1、beam=5、4 threads、< 500 ms。TrOCR small 約 6 千萬參數，DeiT 要處理 576 個 patch，CPU 上很可能超過 500 ms。訓練完成前就先用預訓練權重量一次，超過的話把數字回報給組內，不要等到最後才發現。

## 6. Gradio Demo（建議分工，待確認；目標 12/31）

規格見 `CLAUDE.md`「Demo」：

- Sketchpad 畫布 + 圖片上傳；模型下拉選單；輸出 LaTeX 文字框與 KaTeX 渲染。
- **所有輸入都必須經過 `src/data/preprocess.py`**，與訓練一致。
- SymPy 能解析時才顯示計算或化簡結果；解析失敗就不顯示，也不報錯。

已經完成、可以直接用的（在 `feat/duo-board` branch，所以 Demo 從它開 branch：`git switch -c feat/<你的名字>-demo origin/feat/duo-board`）：

| 檔案 | 內容 |
|---|---|
| `src/data/preprocess.py` | 筆跡輸入：`ink_from_json`、`ink_to_image`（直接用訓練的 `render`）、`to_batch` |
| `src/demo/sympy_view.py` | `evaluate(latex) -> {"kind", "latex"} \| None`：求解或化簡，沒有新資訊就回傳 None，有逾時保護 |
| `src/demo/recognizers.py` | `load_recognizer(model, checkpoint, ...)`、`StubRecognizer`（沒有模型時也能測 UI）；目前只支援模型 C，要再加 A、B、D |
| `src/demo/static/vendor/katex/` | KaTeX 0.19.1（離線可用） |
| `src/demo/board.py` | 書寫板 Demo（FastAPI），可以參考它怎麼串接 |

**你要補的：點陣影像的前處理**（`src/data/preprocess.py`，這個檔案的這部分由 Demo 負責人寫）：

```python
def image_from_raster(image: Image.Image) -> Image.Image:
    """Sketchpad／上傳的圖片 → 與 data/processed 相同格式的灰階影像。"""
```

要做到和訓練影像一致（數字見 `CLAUDE.md`「資料」的「渲染」）：
1. 轉灰階；如果是白底黑字（例如拍照或上傳的圖），要反相成**黑底白字**（0 = 背景）。
2. 裁切到筆跡的 bounding box（先去掉雜訊，例如用閾值二值化）。
3. 等比例縮放：內容高 **100 px**；太寬時改成內容寬上限 **1008 px**。
4. 四周補 **8 px** 的 0。
5. 筆畫粗細：訓練影像約 3 px（增強時 2–4 px）。Sketchpad 的筆刷縮放後如果太粗或太細，要調整筆刷大小，或用形態學方法修正。

驗證方法：把 `data/processed/test` 裡的 PNG 反相成白底黑字、加上白邊，丟進 `image_from_raster`，結果應該和原圖幾乎相同。這可以寫成測試。

`src/demo/app.py`：`python -m src.demo.app --checkpoint-dir <資料夾>` 啟動 Gradio，模型下拉選單列出有 checkpoint 的模型。

## 7. 自建測試集（【TBD】）

Proposal 有提到 200 筆的自建測試集，但 `CLAUDE.md` 沒有規格：收集方式（紙本拍照或畫布）、標註方式、評估流程都還沒決定。**先不要做**，等組內決定後再寫進 `CLAUDE.md`。

## 8. 在 Google Colab 上訓練

**GitHub token（只需要做一次）：** GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens，Repository access 只選 `pegasus31197/HandWrite2LaTeX`，Contents 設 Read-only。在 Colab 左側的鑰匙圖示（Secrets）新增 `GH_TOKEN`，並打開 notebook access。

**每次開 Colab 依序執行：**

```python
from google.colab import drive, userdata
drive.mount("/content/drive")
token = userdata.get("GH_TOKEN")
!git clone -b feat/<你的名字>-model-d https://{token}@github.com/pegasus31197/HandWrite2LaTeX.git
%cd HandWrite2LaTeX
```

```python
!pip install -q -r requirements.txt
!python -m scripts.fetch_crohme
!python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
```

```python
!python -m src.train.train_d --config configs/model_d.yaml --out /content/drive/MyDrive/hw2latex/runs/d_crohme
```

斷線後重開 Colab，前兩格照樣跑，最後一格加上 `--resume`。

## 9. 要回報給 pegasus31197 的東西

| 時機 | 回報什麼 |
|---|---|
| 決定影像處理與 tokenizer 方案 | 各方案的 val ExpRate |
| 用預訓練權重量完推論時間 | CPU 上 beam=5 每張的毫秒數 |
| 訓練完成 | best 檔名（例如 `d_crohme_ep12_exp20.36.pt`），把檔案放到共享 Drive |
| Demo 的點陣前處理完成 | branch 和測試結果 |
| 遇到資料或共用程式的問題 | 錯誤訊息全文，不要自己改共用檔案 |
