# CLAUDE.md — 手寫數學式辨識（Handwritten Math → LaTeX）

NCUE 深度學習期末專題，4 人。
里程碑：12/10 資料管線凍結、12/24 模型訓練完成、12/31 報告 + Demo。
模型負責人：A 黃茂駿、B 張立璿、C 林玄晉、D 楊昕。

> 本檔是規格的唯一來源（single source of truth）。規格變更一律透過 PR 修改本檔，
> 合併後再同步到 claude.ai Project 的說明。

## 協作規則（給 Claude Code）
- 繁體中文回覆；程式碼、變數、技術名詞用英文。
- 標記為【凍結】的規格與檔案，修改前必須先列出影響範圍並停下來等確認，不可自行更動。
- 標記為【TBD】的項目，不要自行假設，先提醒待決定。
- 不要直接 commit 到 main；在 feature branch 上工作，透過 PR 合併（至少一人 review）。
- commit 前執行：`ruff format . && ruff check .` 與 `pytest`。

### 凍結檔案（未經確認不可修改）
- `src/data/normalize.py`、`tests/test_normalize.py`
- `src/eval/metrics.py`
- `vocab.txt`（12/7 凍結）
- `src/models/base.py` 的 `Recognizer` 介面

## 資料【凍結】
- 主資料集：CROHME 2014。train 8,836 筆 → 95% train / 5% val（seed=42）；test = CROHME 2014 test（986 筆）。
- 輔助資料：MathWriting 官方 InkML（CC BY-NC-SA 4.0），只用於預訓練實驗；只保留 token 全部在 vocab.txt 內的樣本；使用 normalizedLabel。
- 渲染：InkML → 灰階 PNG，黑底白字（0 = 背景），筆畫寬 3 px，等比例縮放至高 ≤128、寬 ≤1024，四周 padding 8 px。
- 儲存：`data/processed/{split}/{id}.png` + `data/processed/{split}.tsv`（`id\tlatex`）。`data/` 不進 git。
- 資料增強（A–C 共用，只用於 train）：rotation ±3°、scale 0.9–1.1、shear ±0.1、筆畫寬 2–4 px（在 ink 層做）。
- Dataset 回傳原始影像；各模型的 transform 自行處理尺寸（TrOCR 用自己的 processor，384×384）。

## LaTeX 正規化與 Tokenizer【凍結】
- 唯一實作：`src/data/normalize.py`（附 `tests/test_normalize.py`）。
- 規則：
  - `^` 與 `_` 的參數一律加 `{}`：`x^2` → `x^{2}`
  - 移除 `\left`、`\right`、`\limits`、`\displaystyle`、`\,` `\;` `\!` 與所有空白
  - 同義指令統一：`\dfrac`/`\tfrac` → `\frac`；`\le` → `\leq`；`\ge` → `\geq`；`\ne` → `\neq`；`\to` → `\rightarrow`；`\lt` → `<`；`\gt` → `>`
  - `\mathrm{sin}` 等函數名 → `\sin`
- Token 以 LaTeX 指令為單位：`\frac`、`{`、`}`、`^`、`x` 各為一個 token；數字逐位切開。
- 特殊 token：`<pad>=0`、`<sos>=1`、`<eos>=2`、`<unk>=3`。vocab.txt 於 12/7 凍結。
- `max_len = 200`（含 `<eos>`）。

## 模型
- A–C 共用 encoder：DenseNet-B（WAP 設定），輸出 1/16 解析度的 feature map 與 mask。
- A：GRU decoder（無 attention）；B：GRU + attention（需能輸出熱力圖）；C：Transformer decoder；D：`microsoft/trocr-small-handwritten` 微調。
- 統一介面（`src/models/base.py`）：

```python
class Recognizer(nn.Module):
    def forward(self, img, img_mask, tgt_in) -> Tensor  # teacher forcing，回傳 logits
    def generate(self, img, img_mask, beam_size=5, max_len=200) -> list[str]  # 回傳 LaTeX 字串
```

- decoder 的內部超參數由各負責人自行決定，寫在 `configs/model_{a,b,c,d}.yaml`。

## 訓練
- Python 3.11、PyTorch ≥2.7（CUDA 12.8）；套件版本鎖在 `requirements.txt`。
- seed=42、AMP、YAML config、TensorBoard 紀錄。
- 以 val ExpRate 選 best checkpoint；命名格式 `{model}_{data}_ep{N}_exp{val}.pt`，放在共享 Drive。
- 【TBD】公平比較的訓練預算：A–C 相同 epoch 數，或相同 GPU 時數。

## 評估【凍結】（唯一實作：`src/eval/metrics.py`）
- 流程：預測與標註都先 normalize，再 tokenize，再比較；模型 D 的輸出也走同一流程。
- ExpRate：整條完全相同的比例。
- ≤1 / ≤2：token edit distance ≤1 / ≤2 的比例。
- SER：Σ edit distance / Σ 標註 token 數（corpus-level）。
- 推論時間：i5-10210U、batch=1、beam=5、`torch.set_num_threads(4)`；先 warm-up 10 筆，只計 `generate()`，取 test set 平均。
- 主表用 beam=5；另附 greedy。
- 目標：ExpRate ≥35%、≤2 ≥55%、SER <15%、推論 <500 ms。

## Repo 結構
`src/{data,models,train,eval,demo}/`、`configs/`、`scripts/`、`tests/`
- main 受保護；每人開 feature branch → PR → 至少一人 review 後合併。
- 用 ruff 做 format 與 lint。

## Git 規則
- 禁止：git push --force、git reset --hard、直接 commit 到 main、rebase 已 push 的 branch。
- Branch 命名：{feat|fix|exp|docs}/{owner}-{簡述}，例：feat/kairos-normalize
- Commit 用 Conventional Commits：feat: / fix: / test: / docs: / refactor:
- 一個 PR 只做一件事，< 400 行；PR 描述含：目的、改動、如何測試、關聯 issue（Closes #N）。
- 開 PR 前跑：ruff format、ruff check、pytest。
- 每次執行 git 指令前，用一句話說明它做什麼。

## Demo
- Gradio：Sketchpad 畫布 + 圖片上傳；模型下拉選單；輸出 LaTeX 文字框與 KaTeX 渲染。
- 所有輸入都必須經過 `src/data/preprocess.py`（裁切 bounding box、轉成黑底白字、縮放），與訓練一致。
- SymPy 能解析時才顯示計算或化簡結果；解析失敗就不顯示，不報錯。
