# 模型 B + 評估腳本 開發指南（給 Loui-14 與 AI 助手）

> 作者：pegasus31197（資料管線、encoder、訓練框架負責人）。最後更新：2026-12-15。
> 規格以 repo 根目錄的 `CLAUDE.md` 為準（檔名是給 Claude Code 讀的，內容就是全組規格），本檔只說明「要做什麼、怎麼接上現有程式」。
> 模型 B 是你確定負責的部分。12/15 更新：共用 beam search 已由 pegasus31197 完成（第 5 節，不用寫）；A–C 都要另外跑「MathWriting 預訓練 + CROHME 微調」，步驟見 `docs/pretrain-finetune-guide.md`。第 6 節的評估腳本來自分工建議，**還沒經組內確認**。

## 0. 給 AI 助手的指示（請先讀完再動手）

1. 先讀 `CLAUDE.md`（全組規格）、本檔、`src/models/base.py`、`src/models/model_c.py`、`tests/test_model_c.py`、`src/train/registry.py`。模型 B 的寫法請盡量比照模型 C。
2. 回覆使用繁體中文；程式碼、變數、技術名詞用英文。
3. **不可修改**（全組共用或已凍結）：`src/data/`、`src/eval/metrics.py`、`src/models/base.py`、`src/models/encoder.py`、`src/models/model_c.py`、`src/train/train.py`、`src/train/checkpoint.py`、`vocab.txt`、`scripts/`、`CLAUDE.md`。需要改這些檔案時，停下來請 Loui-14 聯絡 pegasus31197，不要自己改。
4. 不要自己假設規格裡標【TBD】的項目（例如用開發集挑 best），遇到時先提醒。
5. 每次 commit 前執行 `ruff format . && ruff check .` 與 `pytest`，全部通過才 commit。
6. import 一律從 repo 根目錄寫（`from src.models.encoder import DenseNetEncoder`），腳本用 `python -m ...` 執行；專案不打包成 package。
7. 一個 PR 只做一件事：模型 B、評估腳本各開一條 branch、各一個 PR。`src/models/beam_search.py` 是共用檔案，不要改。

## 1. 現在有什麼可以直接用

| 東西 | 位置 | 狀態 |
|---|---|---|
| 資料管線（下載、渲染、Dataset、collate、資料增強） | `src/data/`、`scripts/` | 完成，已用真實 CROHME 驗證 |
| vocab（112 個 token，含 `<pad>=0 <sos>=1 <eos>=2 <unk>=3`） | `vocab.txt`、`src/data/vocab.py` | 12/7 凍結 |
| DenseNet-B encoder（A–C 共用） | `src/models/encoder.py` | 完成，A–C 開訓後凍結 |
| 共用訓練框架（AdamW、warmup + cosine、AMP、續訓、val 挑 best、TensorBoard） | `src/train/` | 完成，模型 C 已在 RTX 5070 上跑通 |
| 開訓前檢查（顯存、速度、推估時數） | `python -m src.train.preflight` | 完成 |
| 評估指標（ExpRate、≤1、≤2、SER） | `src/eval/metrics.py` | 凍結 |
| 模型 C（Transformer decoder），可當範例 | `src/models/model_c.py` | 完成；`generate` 目前只有 greedy |

## 2. 開始之前：取得程式碼、開 branch

這些程式目前在 `feat/train` branch 上，還沒合併進 `main`（PR 審核中），所以要從 `feat/train` 開新 branch：

```bash
git fetch origin
git switch -c feat/<你的名字>-model-b origin/feat/train
```

- branch 命名照 `CLAUDE.md` 的 Git 規則：`{feat|fix|exp|docs}/{owner}-{簡述}`，例如 `feat/<你的名字>-beam-search`、`feat/<你的名字>-eval`。
- commit 訊息用 Conventional Commits：`feat: 模型 B coverage attention`、`test: ...`。
- 開 PR 的時機：等 `feat/train` 合併進 `main` 之後，再開 PR 到 `main`。那時 PR 只會顯示你的改動。
- 期間 `feat/train` 如果有更新，用 `git merge origin/feat/train` 合併進來（禁止 rebase、force push）。

本機環境（只寫程式、跑測試，CPU 就夠）：

```bash
python -m venv .venv            # 或 conda create -n hw2latex python=3.11
pip install -r requirements.txt
python -m scripts.fetch_crohme
python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
pytest
```

prepare 完成時應該印出 train 8,392、val 442、test 986。`8834 / 8836` 的警告是預期中的，不用理會。

## 3. 模型 B 的規格

### 已經定好的（不可改）
- **encoder**：用共用的 `DenseNetEncoder()`，用預設參數、從頭訓練，不要改它的超參數，也不要用 ImageNet 權重。
- **decoder**：GRU + attention，**必須能輸出 attention 熱力圖**（報告與 Demo 會用到）。
- **介面**：繼承 `src/models/base.py` 的 `Recognizer`，張量格式見該檔 docstring：
  - `img (B, 1, H, W)` float32 [0, 1]，0 = 背景
  - `img_mask (B, H, W)` bool，**True = padding**
  - `tgt_in (B, T)` int64，`<sos>` 開頭、`<pad>` 補齊
  - `forward(img, img_mask, tgt_in) -> (B, T, V)` logits，**不要做 softmax**（框架用 `F.cross_entropy`）
  - `generate(img, img_mask, beam_size=5, max_len=200) -> list[str]`：token 用單一空白串接，不含特殊 token
- **V** = `len(vocab)` = 112。

### 建議的架構（WAP 式 coverage attention）
1. `feat, mask = encoder(img, img_mask)`：`feat (B, 684, h, w)`，`mask (B, h, w)` True = padding。
2. 初始 hidden：對有效格子做 masked mean pooling，再接 `tanh(Linear)`。
3. 每一步 t：
   - `h_t = GRUCell([embedding(y_{t-1}); ctx_{t-1}], h_{t-1})`
   - attention 分數：`e = v · tanh(W_f·feat + W_h·h_t + W_c·coverage)`。`W_f` 用 1×1 conv，只算一次；`W_c` 是對累積 attention 做的小 conv。
   - **padding 的格子在 softmax 前填 `-inf`**（用 `mask`），得到 `alpha (B, h, w)`。
   - `coverage += alpha`，`ctx_t = Σ alpha · feat`
   - 輸出 `Linear(dropout([h_t; ctx_t; embedding]))` → V 維 logits
4. coverage（累積過去的 attention）能減少重複辨識或漏掉符號，是 WAP 在 CROHME 上的關鍵設計。

**建議起點**（寫在 `configs/model_b.yaml`，跑通後再調）：

| 超參數 | 建議起點 | 說明 |
|---|---|---|
| `embed_dim` | 256 | token embedding |
| `hidden_dim` | 256 | GRU hidden |
| `attn_dim` | 256 | attention 內部維度 |
| `coverage_kernel` | 5 | coverage conv 的 kernel 大小（奇數，padding = k // 2） |
| `dropout` | 0.3 | 輸出層前的 dropout |

> pegasus31197 已在 CPU 上用這個架構的原型確認過：兩筆資料、約 200 步後 eval 模式下 token 全對。

### 熱力圖
提供一個方法，回傳每個輸出 token 對應的 attention：

```python
@torch.no_grad()
def generate_with_attention(self, img, img_mask, max_len=200) -> tuple[list[str], list[Tensor]]:
    """greedy；回傳 B 個字串，以及每筆的 attention (T_i, h, w)（T_i = 該筆輸出的 token 數，含 <eos>）。"""
```

把 1/16 解析度的 `(h, w)` 用 `F.interpolate(..., scale_factor=16)` 放大，就能疊回原圖。另外寫一個小工具 `src/eval/attention_viz.py`，把每個 token 的熱力圖疊在原圖上存成 PNG，報告直接拿來用（用 Pillow 或 matplotlib 都可以）。

### 給共用 beam search 的單步介面（和模型 C 相同）

```python
def encode(self, img, img_mask) -> tuple[Tensor, Tensor]:
    """回傳 memory (B, S, 684) 與 memory_mask (B, S)，S = h·w，True = padding。"""


def next_token_logprobs(self, prefix, memory, memory_mask) -> Tensor:
    """prefix (N, t)，以 <sos> 開頭 → (N, V) 的 log-prob（log_softmax）。
    <pad>、<sos>、<unk> 設為 -inf（比照 model_c.py 的 _NEVER_GENERATED）。"""
```

B 的 attention 和 coverage 是逐步累積的，最簡單的寫法是在 `next_token_logprobs` 裡**從頭重跑整段 prefix**（和模型 C 一樣不做快取），最長 200 步，CPU 推論還可以接受。之後如果推論時間超過 500 ms 的目標，再考慮快取 hidden state 和 coverage。

`generate` 自己實作 greedy（`beam_size=1`）；`beam_size > 1` 時呼叫第 5 節的共用 `beam_search`。

### 接上訓練框架
1. `src/models/model_b.py`：`class AttentionGRURecognizer(Recognizer)`，加上 `from_config(cls, config, vocab)`（比照 `TransformerRecognizer.from_config`）。
2. `src/train/registry.py` 加一行 `"b": _build_b`（比照 `_build_c`）。
3. `configs/model_b.yaml`：

```yaml
# 模型 B：DenseNet-B encoder（A–C 共用，不在這裡設定）+ GRU + coverage attention
# 負責：Loui-14
model:
  name: b
  embed_dim: 256
  hidden_dim: 256
  attn_dim: 256
  coverage_kernel: 5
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

`train` 區段先維持和 `configs/model_c.yaml` 相同，方便公平比較。沒寫的鍵會用 `src/train/train.py` 的預設值，打錯的鍵會直接報錯。

**速度提醒：** B 的 decoder 要在 Python 迴圈裡逐步計算（teacher forcing 也一樣），會比 C 慢。開訓前一定要跑 preflight，確認一個 epoch 要多久。

## 4. 模型 B 的測試（`tests/test_model_b.py`）

照 `tests/test_model_c.py` 的結構寫，開頭用 `torch = pytest.importorskip("torch")`，測試用小模型保持速度。

| 測試 | 檢查什麼 |
|---|---|
| `test_is_recognizer`、`test_forward_shape` | 是 `Recognizer`；輸出 `(B, T, 112)` |
| `test_target_padding_does_not_change_real_positions` | `tgt_in` 後面多補 `<pad>`，前面位置的 logits 不變 |
| `test_memory_padding_is_ignored` | 同一張圖右邊多補 padding，logits 不變，padding 格子的 attention 為 0 |
| `test_attention_sums_to_one` | `generate_with_attention` 每一步的 attention 加總為 1、shape 正確 |
| `test_next_token_logprobs` | 與 `forward` 最後一步一致；`<pad> <sos> <unk>` 是 -inf |
| `test_generate_greedy_respects_max_len` | 同模型 C |
| `test_beam1_matches_greedy` | `generate(beam_size=1)` 與 `beam_search(model, ..., beam_size=1)` 相同（參考 `tests/test_beam_search.py`） |
| `test_from_config`、`test_default_config_matches_yaml` | 從 `configs/model_b.yaml` 建得起來 |
| `test_overfits_two_samples` | 兩張圖、兩個不同標註，訓練約 300 步後 `generate` 完全答對（greedy 與 `beam_size=5` 都要） |

**overfit 測試的注意事項：** 訓練前要把**所有** `nn.Dropout` 的 `p` 設成 0（包含 encoder 裡面的）：

```python
for m in model.modules():
    if isinstance(m, torch.nn.Dropout):
        m.p = 0.0
```

否則只有 2 筆資料時，encoder 的 BatchNorm 統計值在 train 和 eval 模式下會對不上。原型實測：train loss 已經接近 0，eval 卻只有 86% 正確；把 dropout 關掉後就是 100%。

## 5. 共用 beam search（12/15 已完成，不用寫）

pegasus31197 已經寫好 `src/models/beam_search.py`（測試在 `tests/test_beam_search.py`），模型 C 已接上。模型 B 只要：

- 提供第 3 節的 `encode`、`next_token_logprobs`。
- `generate(beam_size > 1)` 呼叫 `beam_search(self, img, img_mask, beam_size=beam_size, max_len=max_len)`；寫法照抄 `TransformerRecognizer.generate`，或看 `docs/pretrain-finetune-guide.md` 第 3 節。
- 規則（已寫在檔案 docstring）：每張圖各自保留 k 個候選；分數 = log-prob 總和 ÷ 長度（含 `<eos>`）；`<eos>` 只收當步前 k 名；停止條件同 HuggingFace `early_stopping=False`（已完成的候選湊滿 k 條，且其中最差的 ≥ 這一步最高的總和 ÷ 目前長度）。12/15 修正過一次停止條件，12/15 之前跑的 beam 數字要重跑。
- 熱力圖用的 `generate_with_attention` 仍是 greedy，不受影響。

## 6. 評估腳本（建議分工，待確認）

規格見 `CLAUDE.md`「評估」，該段【凍結】：test 不剔除任何樣本，分母固定 986；預測和標註都經過 `normalize` → `tokenize` 再比較。指標一律呼叫 `src/eval/metrics.py`，**不可自己重算**。

- 已經有的（pegasus31197 寫的，可以參考或重用）：
  - `python -m src.train.score_checkpoint --checkpoint <best.pt> --split test [--beam 5]`：A–C 的 predict + 打分數，輸出 `id\tref\tpred` 的 tsv，依長度分組。
  - `python -m src.train.time_inference --checkpoint <best.pt> --data data/processed`：推論時間（照規格：CPU、4 threads、batch 1、beam 5、warm-up 10）。
  - `python -m scripts.analyze_errors <tsv> [--compare <tsv>]`：錯誤分析與兩個模型的 McNemar 檢定。
- 還缺的主要是模型 D 能共用的 score 指令，以及把 A–D 的結果整理成主表。
- 位置：`src/eval/evaluate.py`（可以 import torch；`metrics.py` 本身是純 Python、凍結）。
- 分兩段，模型 D 才能共用：
  1. **predict**（A–C）：`python -m src.eval.evaluate predict --config configs/model_c.yaml --checkpoint <best.pt> --split test --beam 5 --out results/c_test_beam5.tsv`，輸出每筆 `id\tref\tpred`。模型由 `src/train/registry.py` 的 `build_model` 建立，checkpoint 用 `torch.load(weights_only=True)` 讀 `["model"]`。
  2. **score**（A–D 共用）：`python -m src.eval.evaluate score results/c_test_beam5.tsv`，印出 ExpRate、≤1、≤2、SER（百分比、兩位小數）和筆數（test 必須是 986）。模型 D 用自己的程式產生同格式的 tsv，再用這個指令打分數。
- 推論時間（`--time`）：照規格，CPU、`torch.set_num_threads(4)`、batch=1、beam=5；先 warm-up 10 筆，只計 `generate()` 的時間，取 test set 平均（ms）。正式數字在 i5-10210U 上量。
- 主表用 beam=5，另附 greedy（`--beam 1`）。
- 測試：用 `--subset` 或小型假資料，確認 predict → score 能跑完、tsv 格式正確、筆數不對時報錯。

## 7. 驗證與訓練的順序（模型 B）

1. `pytest` 全部通過。
2. CPU 試跑框架：
   ```bash
   python -m src.train.train --config configs/model_b.yaml --out runs/b_smoke --subset 64 --epochs 2
   ```
3. 在要訓練的機器跑 preflight，把最後的「開訓前檢查摘要」整段傳給 pegasus31197：
   ```bash
   python -m src.train.preflight --config configs/model_b.yaml
   ```
4. 用全部資料試跑 2 個 epoch（`--out runs/b_smoke2 --epochs 2`）：loss 應該從約 4 往下降，val ExpRate 0% 是正常的。
5. 正式訓練：`python -m src.train.train --config configs/model_b.yaml --out <輸出資料夾>`。中斷了就在同一行加 `--resume`。
6. 照 `docs/pretrain-finetune-guide.md` 做 MathWriting 預訓練 + CROHME 微調（主表的第二組結果）。

## 8. 在 Google Colab 上訓練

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
!git clone -b feat/<你的名字>-model-b https://{token}@github.com/pegasus31197/HandWrite2LaTeX.git
%cd HandWrite2LaTeX
```

```python
!pip install -q -r requirements.txt
!python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
!python -m scripts.fetch_crohme
!python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
```

```python
!python -m src.train.train --config configs/model_b.yaml --out /content/drive/MyDrive/hw2latex/runs/b_crohme
```

斷線後重開 Colab，前兩格照樣跑，最後一格加上 `--resume`，就會從 Drive 上的 `last.pt` 接著訓練。

## 9. 要回報給 pegasus31197 的東西

| 時機 | 回報什麼 |
|---|---|
| 模型 B 的 `pytest` 通過、smoke 試跑完成 | branch 名稱和 commit |
| 跑完 preflight | 「開訓前檢查摘要」整段 |
| 訓練中，每隔一段時間 | `metrics.jsonl` 最後幾行 |
| 訓練完成 | best 檔名（例如 `b_crohme_ep120_exp40.12.pt`），把檔案放到共享 Drive |
| 遇到框架、encoder 或資料的問題 | 錯誤訊息全文，不要自己改共用檔案 |
