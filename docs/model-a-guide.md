# 模型 A 開發指南（給 billy0621 與 Gemini / Antigravity）

> 作者：pegasus31197（資料管線、encoder、訓練框架負責人）。最後更新：2026-12-15。
> 12/15 更新：共用 beam search 已完成，`generate(beam_size > 1)` 直接呼叫它（第 3 節）；A–C 都要另外跑「MathWriting 預訓練 + CROHME 微調」，步驟見 `docs/pretrain-finetune-guide.md`。
> 規格以 repo 根目錄的 `CLAUDE.md` 為準（檔名是給 Claude Code 讀的，內容就是全組規格），本檔只說明「模型 A 要做什麼、怎麼接上現有程式」。

## 0. 給 Gemini 的指示（請先讀完再動手）

1. 先讀 `CLAUDE.md`（全組規格）、本檔、`src/models/base.py`、`src/models/model_c.py`、`tests/test_model_c.py`、`src/train/registry.py`。模型 A 的寫法請盡量比照模型 C。
2. 回覆使用繁體中文；程式碼、變數、技術名詞用英文。
3. **不可修改**（全組共用或已凍結）：`src/data/`、`src/eval/`、`src/models/base.py`、`src/models/encoder.py`、`src/train/train.py`、`src/train/checkpoint.py`、`vocab.txt`、`scripts/`、`CLAUDE.md`。需要改這些檔案時，停下來請 billy0621 聯絡 pegasus31197，不要自己改。
4. 只需要新增或修改這幾個檔案：`src/models/model_a.py`（新增）、`tests/test_model_a.py`（新增）、`configs/model_a.yaml`（新增）、`src/train/registry.py`（加一行）；預訓練 + 微調再加 `configs/model_a_pt.yaml`、`configs/model_a_ft.yaml`（新增）。
5. 不要自己假設規格裡標【TBD】的項目（例如用開發集挑 best），遇到時先提醒。
6. 每次 commit 前執行 `ruff format . && ruff check .` 與 `pytest`，全部通過才 commit。
7. import 一律從 repo 根目錄寫（`from src.models.encoder import DenseNetEncoder`），腳本用 `python -m ...` 執行；專案不打包成 package。

## 1. 現在有什麼可以直接用

| 東西 | 位置 | 狀態 |
|---|---|---|
| 資料管線（下載、渲染、Dataset、collate、資料增強） | `src/data/`、`scripts/` | 完成，已用真實 CROHME 驗證 |
| vocab（112 個 token，含 `<pad>=0 <sos>=1 <eos>=2 <unk>=3`） | `vocab.txt`、`src/data/vocab.py` | 12/7 凍結 |
| DenseNet-B encoder（A–C 共用） | `src/models/encoder.py` | 完成，A–C 開訓後凍結 |
| 共用訓練框架（AdamW、warmup + cosine、AMP、續訓、val 挑 best、TensorBoard） | `src/train/` | 完成，模型 C 已在 RTX 5070 上跑通 |
| 開訓前檢查（顯存、速度、推估時數） | `python -m src.train.preflight` | 完成 |
| 評估指標（ExpRate、≤1、≤2、SER） | `src/eval/metrics.py` | 凍結 |
| 模型 C（Transformer decoder），可當範例 | `src/models/model_c.py` | 完成 |
| 共用 beam search（A–C） | `src/models/beam_search.py` | 完成，模型 C 已接上 |
| 開發集（CROHME 2016 + 2019 test，2,346 筆，比較設定用） | `python -m scripts.fetch_crohme_dev` → `python -m scripts.prepare_crohme_dev` | 完成 |
| MathWriting 預訓練 + CROHME 微調 | `docs/pretrain-finetune-guide.md` | 模型 C 開發集 42.63% → 65.60% |
| 單一 checkpoint 評分、錯誤分析 | `python -m src.train.score_checkpoint`、`python -m scripts.analyze_errors` | 完成 |

**模型 A 只要寫 decoder 和 `generate`**。encoder、loss、optimizer、資料讀取、存檔、挑 best 都由框架處理。

## 2. 開始之前：取得程式碼、開 branch

這些程式目前在 `feat/train` branch 上，還沒合併進 `main`（PR 審核中），所以要從 `feat/train` 開新 branch：

```bash
git fetch origin
git switch -c feat/huang-model-a origin/feat/train
```

- branch 命名照 `CLAUDE.md` 的 Git 規則：`{feat|fix|exp|docs}/{owner}-{簡述}`。
- commit 訊息用 Conventional Commits：`feat: 模型 A GRU decoder`、`test: ...`。
- 開 PR 的時機：等 `feat/train` 合併進 `main` 之後，再開 `feat/huang-model-a` → `main`。那時 PR 只會顯示模型 A 的改動。
- 期間 `feat/train` 如果有更新，用 `git merge origin/feat/train` 合併進來（禁止 rebase、force push）。

本機環境（只寫程式、跑測試，CPU 就夠）：

```bash
python -m venv .venv            # 或 conda create -n hw2latex python=3.11
pip install -r requirements.txt  # 只跑測試也可以改裝 CPU 版 torch
python -m scripts.fetch_crohme
python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
pytest
```

prepare 完成時應該印出 train 8,392、val 442、test 986。`8834 / 8836` 的警告是預期中的，不用理會。

## 3. 模型 A 的規格

### 已經定好的（不可改）
- **encoder**：用共用的 `DenseNetEncoder()`，用預設參數、從頭訓練，不要改它的超參數，也不要用 ImageNet 權重。
- **decoder**：GRU，**不用 attention**。A 是全組的「無 attention 基準線」，用來和 B（GRU + attention）、C（Transformer）比較 attention 的效果，所以分數低是預期中的，不用為了拉高分數偷加 attention。
- **介面**：繼承 `src/models/base.py` 的 `Recognizer`，張量格式見該檔 docstring：
  - `img (B, 1, H, W)` float32 [0, 1]，0 = 背景
  - `img_mask (B, H, W)` bool，**True = padding**
  - `tgt_in (B, T)` int64，`<sos>` 開頭、`<pad>` 補齊
  - `forward(img, img_mask, tgt_in) -> (B, T, V)` logits，**不要做 softmax**（框架用 `F.cross_entropy`）
  - `generate(img, img_mask, beam_size=5, max_len=200) -> list[str]`：token 用單一空白串接，不含特殊 token
- **V** = `len(vocab)` = 112。

### 由你決定的（寫在 `configs/model_a.yaml`）
decoder 的超參數。建議先用下面這組基準設定，跑通後再調整：

| 超參數 | 建議起點 | 說明 |
|---|---|---|
| `embed_dim` | 256 | token embedding 維度 |
| `hidden_dim` | 256 | GRU hidden 大小（WAP 也用 256） |
| `num_layers` | 1 | GRU 層數，可以試 2 |
| `dropout` | 0.3 | embedding 與輸出層前的 dropout |

### 建議的架構（無 attention 的 seq2seq）
1. `feat, mask = encoder(img, img_mask)`：`feat (B, 684, h, w)`，`mask (B, h, w)` True = padding。
2. **masked mean pooling**：只對有效格子取平均，得到 context 向量 `c (B, 684)`。一定要排除 padding 的格子：同一張圖補了不同寬度的 padding，`c` 必須相同。
3. `h0 = tanh(Linear(c))`：用 context 初始化 GRU 的 hidden state（num_layers > 1 時每層各一個，或共用）。
4. 每一步的輸入是 `[embedding(y_{t-1}); c]`（把 context 接在 embedding 後面，每一步都餵）。只靠 `h0` 記住影像，長式子很快就會忘記。
5. 輸出：`Linear(dropout([h_t; c]))` → V 維 logits。

A 唯一能看到影像的管道就是固定的 `c`。這是「無 attention」的本質，也是報告要比較的重點。

### 給共用 beam search 的單步介面（和模型 C 相同）
A–C 共用的 beam search 已經寫好（`src/models/beam_search.py`），它只透過這兩個方法使用模型。模型 A 也要提供這兩個方法，格式和模型 C 完全一致：

```python
def encode(self, img, img_mask) -> tuple[Tensor, Tensor]:
    """回傳 memory (B, S, 684) 與 memory_mask (B, S)，S = h·w，True = padding。
    建議直接回傳攤平的 encoder 輸出，pooling 放在 decode 裡做，shape 才會和 C 一致。"""


def next_token_logprobs(self, prefix, memory, memory_mask) -> Tensor:
    """prefix (N, t)，以 <sos> 開頭 → (N, V) 的 log-prob（log_softmax）。
    <pad>、<sos>、<unk> 設為 -inf（比照 model_c.py 的 _NEVER_GENERATED）。
    每一步重新跑整段 prefix 即可（最長 200 個 token，GRU 很快），不需要快取 hidden state。"""
```

`generate` 自己實作 greedy（`beam_size=1`）；`beam_size > 1` 時呼叫共用的 `beam_search(self, img, img_mask, beam_size=beam_size, max_len=max_len)`，`beam_size < 1` 拋 `ValueError`。整段寫法直接照抄 `TransformerRecognizer.generate`（`docs/pretrain-finetune-guide.md` 第 3 節也有範例）。

### 檔案骨架

```python
# src/models/model_a.py
"""模型 A：DenseNet-B encoder + GRU decoder（無 attention）（負責：billy0621）。"""


class GRURecognizer(Recognizer):
    def __init__(self, vocab: Vocab, embed_dim=256, hidden_dim=256, num_layers=1, dropout=0.3): ...

    @classmethod
    def from_config(cls, config: dict, vocab: Vocab) -> "GRURecognizer":
        kwargs = {k: v for k, v in config.items() if k != "name"}
        return cls(vocab, **kwargs)

    def encode(self, img, img_mask): ...
    def decode(self, tgt_in, memory, memory_mask): ...  # teacher forcing → (B, T, V)
    def forward(self, img, img_mask, tgt_in):
        memory, memory_mask = self.encode(img, img_mask)
        return self.decode(tgt_in, memory, memory_mask)

    def next_token_logprobs(self, prefix, memory, memory_mask): ...
    @torch.no_grad()
    def generate(self, img, img_mask, beam_size=5, max_len=200): ...
```

```python
# src/train/registry.py 加上
def _build_a(config, vocab):
    from src.models.model_a import GRURecognizer

    return GRURecognizer.from_config(config, vocab)


MODEL_BUILDERS = {"a": _build_a, "c": _build_c}
```

```yaml
# configs/model_a.yaml
# 模型 A：DenseNet-B encoder（A–C 共用，不在這裡設定）+ GRU decoder（無 attention）
# 負責：billy0621
model:
  name: a
  embed_dim: 256
  hidden_dim: 256
  num_layers: 1
  dropout: 0.3

train:
  epochs: 200          # A–C 一律 200 個 epoch（CLAUDE.md「訓練」，12/13 決定）
  batch_size: 16       # 暫定，先和 C 相同
  lr: 3.0e-4
  weight_decay: 1.0e-4
  warmup_steps: 1000
  min_lr_ratio: 0.01

data:
  root: data/processed
  name: crohme
```

`train` 區段先維持和 `configs/model_c.yaml` 相同，方便公平比較；batch size 和 epoch 數待組內決定。沒寫的鍵會用 `src/train/train.py` 的預設值，打錯的鍵會直接報錯。

## 4. 測試（`tests/test_model_a.py`）

照 `tests/test_model_c.py` 的結構寫，開頭用 `torch = pytest.importorskip("torch")`。測試用小模型（例如 `embed_dim=32, hidden_dim=32, dropout=0.0`）保持速度。至少要有：

| 測試 | 檢查什麼 |
|---|---|
| `test_is_recognizer` | 是 `Recognizer` 的子類別 |
| `test_forward_shape` | `(B, T, V)`，V = 112 |
| `test_target_padding_does_not_change_real_positions` | 在 `tgt_in` 後面多補 `<pad>`，前面位置的 logits 不變 |
| `test_memory_padding_is_ignored` | 同一張圖右邊多補 padding（mask 標 True），logits 不變。用來驗證 masked pooling 寫對了 |
| `test_next_token_logprobs` | 與 `forward` 最後一步的 log_softmax 一致；`<pad> <sos> <unk>` 是 -inf |
| `test_generate_greedy_respects_max_len` | 輸出不超過 `max_len`，不含特殊 token |
| `test_beam1_matches_greedy` | `generate(beam_size=1)` 與 `beam_search(model, ..., beam_size=1)` 結果相同（寫法參考 `tests/test_beam_search.py`） |
| `test_overfits_two_samples` 加 beam | overfit 後 `generate(beam_size=5)` 也要全對 |
| `test_from_config` / `test_default_config_matches_yaml` | 從 `configs/model_a.yaml` 建得起來 |
| `test_overfits_two_samples` | 兩張隨機圖、兩個不同標註，訓練約 150 步後 `generate` 要完全答對（建議架構的原型實測 100 步全對）。**這是最重要的測試**：證明 encoder → decoder → loss → generate 整條管線是通的 |

`make_images` 這類 helper 和 overfit 測試可以直接從 `test_model_c.py` 複製過來改。

overfit 測試在訓練前，建議把**所有** `nn.Dropout` 的 `p` 設成 0（包含 encoder 裡面的）。只有 2 筆資料時，dropout 會讓 encoder 的 BatchNorm 統計值在 train 和 eval 模式下對不上，eval 時可能差一兩個 token（模型 B 的原型實測到這個現象）。

## 5. 驗證與訓練的順序

1. `pytest` 全部通過。
2. CPU 試跑框架（幾分鐘），確認 loss 有下降、會產生 `last.pt` 和 best 檔：
   ```bash
   python -m src.train.train --config configs/model_a.yaml --out runs/a_smoke --subset 64 --epochs 2
   ```
3. 在要訓練的機器（Colab GPU）跑開訓前檢查，把最後的「開訓前檢查摘要」整段傳給 pegasus31197：
   ```bash
   python -m src.train.preflight --config configs/model_a.yaml
   ```
4. 用全部資料試跑 2 個 epoch：`--out runs/a_smoke2 --epochs 2`。正常的話 loss 會從約 4 降到約 2，val ExpRate 還是 0% 是正常的。
5. 正式訓練：
   ```bash
   python -m src.train.train --config configs/model_a.yaml --out <輸出資料夾>
   ```
   中斷了就在同一行加 `--resume`，結果和一次跑完完全相同。
6. 照 `docs/pretrain-finetune-guide.md` 做 MathWriting 預訓練 + CROHME 微調（主表的第二組結果）。

## 6. 在 Google Colab 上訓練

Colab 每個 session 都是全新的機器，所以每次都要重新下載 repo 和資料，輸出要存到 Google Drive 才不會消失。

**GitHub token（只需要做一次）：** repo 是 private，Colab 要用 token 才能 clone。

1. 到 GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token。
2. Repository access 只選 `pegasus31197/HandWrite2LaTeX`，Permissions → Contents 設 Read-only。
3. 在 Colab 左側的鑰匙圖示（Secrets）新增 `GH_TOKEN`，貼上 token，並打開 notebook access。

**每次開 Colab 依序執行：**

```python
from google.colab import drive, userdata
drive.mount("/content/drive")
token = userdata.get("GH_TOKEN")
!git clone -b feat/huang-model-a https://{token}@github.com/pegasus31197/HandWrite2LaTeX.git
%cd HandWrite2LaTeX
```

```python
!pip install -q -r requirements.txt
!python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
預期輸出 `2.11.0+cu128 True Tesla T4`（或其他 GPU 名稱）。Colab 的 Python 版本可能不是 3.11，torch 版本一致即可。

```python
!python -m scripts.fetch_crohme
!python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
```

```python
!python -m src.train.train --config configs/model_a.yaml --out /content/drive/MyDrive/hw2latex/runs/a_crohme
```
斷線後重開 Colab，前三格照樣跑，最後一格加上 `--resume`，就會從 Drive 上的 `last.pt` 接著訓練。

## 7. 要回報給 pegasus31197 的東西

| 時機 | 回報什麼 |
|---|---|
| `pytest` 通過、smoke 試跑完成 | branch 名稱和 commit |
| Colab 上跑完 preflight | 「開訓前檢查摘要」整段 |
| 訓練中，每隔一段時間 | `metrics.jsonl` 最後幾行，或 TensorBoard 的 val ExpRate 曲線 |
| 訓練完成 | best 檔名（例如 `a_crohme_ep120_exp12.34.pt`），把檔案放到共享 Drive |
| 遇到框架、encoder 或資料的問題 | 錯誤訊息全文，不要自己改共用檔案 |

## 8. 常見問題

- **為什麼 loss 不是在模型裡算？** 框架統一用 float32 算 `cross_entropy(ignore_index=<pad>)`，A–C 的 loss 才會完全一致。
- **AMP 會不會影響 GRU？** CUDA 上框架用 fp16 autocast，`nn.GRU` 支援，不用特別處理。
- **`generate` 的 `max_len` 包含什麼？** 包含 `<eos>`：最多產生 `max_len` 個 token，遇到 `<eos>` 就停。
- **可以用 teacher forcing 以外的訓練方式嗎？** 先不要。A–C 都用 teacher forcing，比較才公平。
- **val ExpRate 很低正常嗎？** 無 attention 的模型在 CROHME 上本來就弱，重點是它和 B、C 的差距。真正要擔心的情況是：30 個 epoch 後 val SER 都沒有下降，這時把 log 傳給 pegasus31197。
