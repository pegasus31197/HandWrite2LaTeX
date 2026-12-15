# 模型 C（DenseNet-B + Transformer decoder）結果整理

最後更新：2026-12-15。負責：林玄晉。分支：`feat/train`。
規格以 `CLAUDE.md` 為準；本檔只整理實驗、結果與決策，供審查。

## 1. 結論

> **12/15 變更**：A–C 統一用乾淨版 MathWriting（剔除與開發集／test 相同的式子，`data/mathwriting_clean`）預訓練 + 同一套微調（`docs/pretrain-finetune-guide.md`）。模型 C 用 `configs/model_c_pt.yaml` → `configs/model_c_ft.yaml` 重跑，重跑結果將取代下面的 mwft_reg ep38 成為最終版；本檔其餘數字是重跑前的實驗紀錄。

- **最終版 C：`c_crohme-mwpt-reg_ep38_exp82.13.pt`（mwft_reg ep38）+ beam 5。**
  開發集 ExpRate 65.60%（只用 CROHME 訓練的 baseline 是 42.63%，+23.0 pp）。
- 最大的改進來自 MathWriting 預訓練（+21.7 pp）；beam 5 再 +1.3 pp。
  正則化組合（label smoothing、weight decay、EMA）沒有可量測的效果（+0.55 pp，在誤差內）。
- 擴充預訓練資料（mwpt2，30 萬筆、21 萬種式子）總分持平（65.56%，McNemar p = 1），
  剔除與 mwpt 重疊的式子後仍持平（第 2 節）；但改變了錯誤的分布：長式子（≥31 token）+15.1 pp，短式子（≤10 token）−8.7 pp。
- CROHME 2014 test 的正式評分還沒跑（見第 7 節）；主表會列 baseline、最終版 C、mwft2。

## 2. 評估方式與注意事項

- 指標一律用凍結的 `src/eval/metrics.py`（normalize → tokenize → 比較）。
- **用來比較設定的是開發集**：CROHME 2016 test（1,147）+ 2019 test（1,199）= 2,346 筆，
  ExpRate 95% 信賴區間約 ±2 pp；標註出現在 CROHME train 的只有 21 筆（0.9%）。
  見 `CLAUDE.md`「資料」的開發集段落。
- **CROHME val（442 筆）只拿來挑 best epoch，不拿來比較設定**：約 45% 的標註在 train 出現過，
  baseline 的 val 76.47% 對上開發集 42.63%，高估 34 pp。表中另列 `unseen`（val 中標註沒出現在
  train 的 245 筆，±6 pp）。
- **test 的使用紀錄（如實揭露）**：12/10 曾對 C baseline 的 best 與 last.pt 跑過一次 test greedy
  （42.70% / 42.90%），用來確認 val 高估、決定改用開發集；之後所有設定都只看開發集，沒有再看 test。
- 開發集與 test 的分數接近：baseline 開發集 42.63% vs test 42.70%。
- **預訓練資料與評估資料的式子重疊（12/15 審查指出）**：第一版預訓練 mwpt 沒有剔除與開發集、test
  相同的式子；mwpt2 有剔除。實測（標註字串完全相同）：

  | 評估資料 | 標註出現在 mwpt（MathWriting 人寫 train） | 出現在 mwpt2 | 出現在 CROHME train |
  |---|---|---|---|
  | 開發集 2,346 筆 | 47 筆（2.0%，39 種式子） | 0 | 21 筆（0.9%） |
  | CROHME 2014 test 986 筆 | 40 筆（4.1%，38 種式子） | 0 | 28 筆（2.8%） |

  其中不在 CROHME train、由 mwpt 多帶進來的：開發集 42 筆（1.79%）、test 34 筆（3.45%）。
  影響（12/15 實測，開發集 beam 5）：剔除這 47 筆後，在其餘 2,299 筆上 mwft_reg 65.12%、
  mwft2 65.16%，差 −0.04 pp，McNemar p = 1，第 5.4 節「總分持平」的結論不變。
  這 47 筆上 mwft_reg 對 42 筆（89%）、沒看過這些式子的 mwft2 也對 40 筆（85%）
  （由兩組 ExpRate 回推），只差 2 筆（約 0.09 pp）：這些式子本來就較常見、較好認，
  高分主要不是因為背過。依此比例推估 test 高估約 0.2 pp（樣本只有 47 筆，數字不穩）。
  處理：最終版維持 mwft_reg；test 主表照規格維持 986 筆，另附剔除 40 筆後（946 筆）的數字。

## 3. 模型與訓練設定

| 項目 | 設定 |
|---|---|
| encoder | `src/models/encoder.py` 的 DenseNet-B（WAP），684 ch、1/16 解析度、2.98 M 參數，從頭訓練 |
| decoder | `src/models/model_c.py`：1×1 conv 684→256 + 2D sine 位置編碼 + LayerNorm；token embedding → LayerNorm + 1D sine；pre-LN `nn.TransformerDecoder` 3 層、d_model 256、8 heads、FFN 1024、dropout 0.3；全模型 6.37 M 參數 |
| 解碼 | greedy 或 `src/models/beam_search.py`（分數 = log-prob 總和 ÷ 長度；停止條件同 HF `early_stopping=False`） |
| 訓練框架 | `src/train/train.py`：AdamW、線性 warmup + cosine、fp16 autocast + GradScaler、grad clip 1.0、seed 42；每個 epoch 用 CROHME val greedy ExpRate 挑 best |
| 資料增強 | A–C 共用（rotation ±3°、scale 0.9–1.1、shear ±0.1、筆畫 2–4 px），線上即時渲染 |
| 硬體 | RTX 5070（12 GB），batch 16 |

| 設定檔 | 內容 | 資料 | epoch | lr |
|---|---|---|---|---|
| `model_c.yaml` | baseline | CROHME train 8,392 筆 | 200 | 3e-4 |
| `model_c_mwpt.yaml` | 預訓練 | MathWriting 人寫 train 102,349 筆（23,787 種式子） | 20 | 3e-4 |
| `model_c_mwft.yaml` | 微調（無正則化） | CROHME，`init_from` mwpt | 100 | 1e-4 |
| `model_c_mwft_reg.yaml` | 微調 + 正則化 | 同上，加 label smoothing 0.1、weight decay 0.05（norm/bias/embedding 不衰減）、EMA 0.999 | 100 | 1e-4 |
| `model_c_mwpt2.yaml` | 擴充預訓練 | MathWriting 全部 split + 救回的標註，303,072 筆（213,910 種式子） | 10 | 3e-4 |
| `model_c_mwft2.yaml` | 微調 | 除 `init_from`、`data.name` 外與 mwft_reg 相同 | 100 | 1e-4 |

## 4. 結果

### 4.1 開發集（2,346 筆）

| 模型 | 解碼 | ExpRate | ≤1 | ≤2 | SER |
|---|---|---|---|---|---|
| baseline ep171 | greedy | 42.63% | 58.48% | 66.28% | 19.12% |
| mwft ep59 | greedy | 63.77% | 76.68% | 84.10% | 8.46% |
| mwft_reg ep38 | greedy | 64.32% | 77.83% | 84.74% | 7.92% |
| mwft_reg ep100（last.pt，EMA） | greedy | 59.68% | — | — | 10.80% |
| **mwft_reg ep38（最終版）** | **beam 5** | **65.60%** | **78.69%** | **85.29%** | **7.59%** |
| mwft2 ep49 | greedy | 64.54% | 77.79% | 84.53% | 8.65% |
| mwft2 ep49 | beam 5 | 65.56% | 78.90% | 85.51% | 7.10% |

依標註長度（ExpRate）：

| 模型 | 解碼 | 1–10（862） | 11–20（734） | 21–30（432） | ≥31（318） |
|---|---|---|---|---|---|
| baseline | greedy | 63.0% | 43.6% | 26.6% | 6.9% |
| mwft ep59 | greedy | 79.7% | 65.1% | 53.9% | 30.8% |
| mwft_reg ep38 | greedy | 78.5% | 68.8% | 54.9% | 28.3% |
| mwft_reg ep38 | beam 5 | 79.4% | 69.8% | 57.4% | 29.9% |
| mwft2 ep49 | greedy | 70.1% | 69.4% | 61.1% | 43.1% |
| mwft2 ep49 | beam 5 | 70.7% | 70.2% | 62.7% | 45.0% |

### 4.2 CROHME val（挑 best 用，僅供參考）

| 模型 | best epoch | val ExpRate | val unseen（245） | ep 最後一個 |
|---|---|---|---|---|
| baseline | 171 | 76.47% | — | ep200 約同分 |
| mwft | 59 | 83.48% | — | — |
| mwft_reg | 38 | 82.13% | 74.29% | ep100 77.38%（unseen 65.31%） |
| mwft2 | 49 | 80.09% | 71.84% | ep100 60.63%（unseen 49.39%） |

mwpt2 只剔除開發集與 test 的式子，沒有剔除 CROHME val：val 有 89 筆（20.14%）的標註出現在
mwpt2（其中 39 筆不在 CROHME train；mwpt 是 30 筆、6 筆）。mwft2 的 val 分數與挑 best epoch
因此可能偏高，不能和其他模型的 val 直接比；開發集的比較不受影響。

### 4.3 CROHME 2014 test（986 筆）

| 模型 | 解碼 | ExpRate | ≤1 | ≤2 | SER |
|---|---|---|---|---|---|
| baseline ep171 | greedy | 42.70%（12/10） | 58.01% | 66.94% | 20.62% |
| baseline ep171 | beam 5 | 待跑 | | | |
| mwft_reg ep38（最終版） | greedy / beam 5 | 待跑 | | | |
| mwft2 ep49 | greedy / beam 5 | 待跑 | | | |

### 4.4 推論時間

| 條件 | 結果 |
|---|---|
| 規格（i5-10210U、batch 1、beam 5、4 threads、warm-up 10、只計 `generate()`） | **待跑**（`src/train/time_inference.py`） |
| 雲端 Xeon 4 threads、隨機權重、batch 1 | greedy 15/30 token：120/203 ms；beam 5：215/327 ms |
| RTX 5070、batch 32（評分時的速度，非規格） | mwft_reg beam 5：59.8 ms/筆；mwft2 beam 5：68.3 ms/筆 |

## 5. 分析

### 5.1 MathWriting 預訓練（+21.7 pp）

- baseline 的問題是兩層過擬合：train 97%、開發集 43%；CROHME train 8,392 筆只有 4,588 種式子。
- 預訓練後每個長度區間都進步，長式子最多（≥31：6.9% → 28.3%）。

### 5.2 正則化與微調長度

- mwft_reg（64.32%）vs mwft（63.77%）：+0.55 pp，在 ±2 pp 內，量不出效果。
- 微調後期會退步：mwft_reg ep100 開發集 59.68%，比 ep38 低 4.6 pp（超出誤差）。
  以 val 挑 best 有擋住這個問題（best 在 ep38）。

### 5.3 beam 5（+1.28 pp）

- 進步集中在中等長度（21–30：+2.5 pp）；≤10 token 幾乎不變。

### 5.4 mwpt2：總分持平，錯誤分布改變

- 逐筆比較（beam 5）：都對 1,321、只有 mwft_reg 對 218、只有 mwft2 對 217、都錯 590；McNemar p = 1。
- 長式子：≥31 token 29.9% → 45.0%（+15.1 pp）、21–30 +5.3 pp。
- 短式子：≤10 token 79.4% → 70.7%（−8.7 pp），SER 6.6% → 14.1%。
  常見錯誤是答案後面重複一段：`y>x` → `y>x>x`、`(t-x)(t+x)>0` → `… > 0 > 0`。
  `scripts/analyze_errors.py` 的「前面全對、結尾多寫」可以量化（數字待補）。
- 原因未確認。檢查過：synthetic 每個 token 的寬度中位數 31.5 px（CROHME 27.3、MathWriting 人寫 13.6），
  ≤10 token 的比例 37%（CROHME 43%），都看不出明顯原因。
- mwft2 微調後期退步更多（val ep100 60.63%，mwft_reg 是 77.38%）。

### 5.5 最終版的錯誤（mwft_reg ep38、beam 5、開發集）

- 錯 807 筆：edit distance 1 占 38%、2 占 19%、3–5 占 23%、≥6 占 19%。
- 「只有符號錯（結構對）」44%、「結構錯」56%。
- 最常見的替換是大小寫：`C → c` 49、`x → X` 35、`P → p` 21、`X → x` 18；
  另有 `\ldots → \cdots` 24、`z → 2` 18、`9 → g` 13。
- 最常漏掉的是括號與上下標：`}` 251、`{` 208、`_` 116、`^` 79。
- 依結構：下標 49.3%、上標 56.0% 最低；沒有上述結構的式子 73.2%。
- 錯誤率最高的 token：`\{` `\}`（19/22）、`P`（23/31）、`C`（54/74）、`\ldots`（39/68）。

## 6. 決策紀錄

| 日期 | 決策 | 依據 |
|---|---|---|
| 12/9 | batch 16 | 5070 上 batch ≥32 會用到 Windows 共用記憶體，每步 1.4–8.8 s |
| 12/10 | 用開發集比較設定 | val 高估 34 pp；開發集 ±2 pp、與 test 分數接近 |
| 12/10 | 使用 MathWriting 預訓練（不用 synthetic） | baseline 式子種類太少 |
| 12/13 | A–C 訓練預算一律 200 epoch | 經驗值：baseline best ep171、ep200 同分 |
| 12/13 | 最終版不重跑微調（維持 100 epoch 的 ep38） | 以 val 挑 best 已選到 ep38 |
| 12/14 | mwpt2 不擴充 vocab（∂、∇ 之後再議） | 開發集與 test 沒有 ∂、∇，不影響分數；擴 vocab 要組內同意 |
| 12/14 | **最終版 C = mwft_reg ep38 + beam 5**；test 另列 mwft2 | 總分與 mwft2 相同；短式子強 8.7 pp，Demo 多為短式子 |

## 7. 待辦

1. CROHME 2014 test（只跑這一次）：baseline、mwft_reg ep38、mwft2 ep49，各 greedy 與 beam 5。
   ```
   python -m src.train.score_checkpoint --checkpoint <pt> --split test
   python -m src.train.score_checkpoint --checkpoint <pt> --split test --beam 5
   ```
2. i5-10210U 推論時間（筆電）：
   `python -m src.train.time_inference --checkpoint <mwft_reg ep38> --data data/processed`
3. mwft2 的「結尾多寫」筆數（`analyze_errors --compare`）。
4. ~~剔除與 mwpt 重疊的 47 筆後重新比較~~（12/15 完成，見第 2 節）；test 評分時另附剔除 40 筆後的數字
   （`--exclude-refs data/mathwriting/train.tsv`）。
5. PR 合併：`feat/data-pipeline` → `feat/model-c` → `feat/train` → `feat/duo-board`。

## 8. 審查重點

| 範圍 | 檔案 | 要看的 |
|---|---|---|
| beam search | `src/models/beam_search.py`、`tests/test_beam_search.py` | 長度正規化與停止條件；`beam_size=1` 與 greedy 一致；`max_len` 含 `<eos>` |
| 評分 | `src/train/score_checkpoint.py` | 有 EMA 時用 EMA 權重；unseen 的參考 train.tsv；test 不剔除（986） |
| 推論時間 | `src/train/time_inference.py` | 是否照 `CLAUDE.md`「評估」的規格；只計 `generate()` |
| 錯誤分析 | `scripts/analyze_errors.py` | 對齊的操作數 = 凍結的 edit distance；McNemar 精確檢定 |
| mwpt2 資料 | `scripts/prepare_mathwriting.py`、`CLAUDE.md`「資料」 | `--recover-label` 的條件；`--exclude-tsv` 是否擋住開發集與 test 的式子（資料洩漏）；預設行為不變 |
| Dataset | `src/data/dataset.py` | 筆跡行改成 zlib 壓縮後行為不變 |
| 結論 | 本檔第 4、5 節 | 數字與第 2 節的評估方式是否支持第 1 節的結論；有沒有拿 test 調參 |

測試：`ruff format . && ruff check . && pytest`（397 passed，雲端 CPU 版 torch）。
