# PC 實驗紀錄（林玄晉，RTX 5070）

最後更新：2026-12-22。整理 12/7–12/16 在自己 PC 與筆電上跑的實測數字。
**模型 C 的結果、比較與分析以 `docs/model-c-results.md` 為準**（test、開發集、val、推論時間、McNemar、錯誤分析），
本檔只補那份文件沒寫的環境、速度與資料處理數字，不重複結果表。

## 1. 硬體與環境

| 機器 | 規格 | 用途 |
|---|---|---|
| PC | RTX 5070（Blackwell、sm_120、11.91 GB 可用）；Windows；conda env `hw2latex`；Python 3.11.18、torch 2.11.0+cu128 | 資料處理、全部訓練與評分 |
| 筆電 | i5-10210U；`.venv`、CPU 版 torch 2.11.0 | 推論時間（規格指定）、書寫板 Demo 實測 |
| Colab（組員） | T4、約 14.56 GB、約 2 個 CPU 核心 | A、B 的訓練 |

## 2. 訓練前檢查（preflight，12/9）

指令：`python -m src.train.preflight --config configs/model_c.yaml`（模型 C 預設大小，CROHME）。

| 項目 | RTX 5070 |
|---|---|
| DataLoader（4 workers，含線上增強） | 577 筆/秒 |
| batch 8 / 16 / 24：每步時間 | 124 / 111 / 134 ms |
| batch 8 / 16 / 24：峰值顯存 | 2.2 / 4.3 / 6.4 GB |
| batch ≥ 32 | 超出專用顯存、改用 Windows 共用系統記憶體，每步 1.4–8.8 s，**不能用** |
| val 一次（442 筆，greedy） | 約 0.1 min |
| 推估 200 epoch | batch 16 約 3.7 h、batch 24 約 3.1 h |

- 決定：batch 16（更新次數多、lr 照 16 設定、T4 也放得下）。
- Windows 每個 DataLoader worker 約 42 MB（CROHME）。
- 對照：黃茂駿的 T4 preflight（12/13）：Python 3.13、DataLoader 185 筆/秒（4 workers，警告只有 2 核 → 建議 `num_workers: 2`）、batch 16 每步 299 ms、每 epoch 2.6 min、200 epoch 約 9.4 h。同設定下 T4 每步約為 5070 的 2.7 倍時間。

## 3. 訓練速度與過程

| 實驗 | 實測 |
|---|---|
| 12/10 全資料試跑 2 epoch | loss 4.18 → 1.84、val SER 88.7% → 77.7%；每秒 194 筆、每 epoch 約 45 s |
| baseline（`model_c.yaml`，200 epoch） | 約 2.5–3 h；best ep171；train ExpRate 97.03%（過擬合） |
| 預訓練（MathWriting 約 10 萬筆，20 epoch） | 約 3 h |
| 微調（CROHME，100 epoch） | 約 1.3–1.4 h |
| 預訓練 + 微調合計 | 約 4.5 h |
| mwpt2（30 萬筆，10 epoch） | 約 4.4 h（預估） |

- MathWriting Dataset 約 500 MB；Windows 4 workers 共約 2.5 GB 記憶體；渲染約 3 ms/筆。
- mwpt2 的筆跡檔展開後 1.69 GB → `CrohmeDataset` 改成每行 zlib 壓縮：每份約 0.8 GB、讀取 44 s、取樣 4.6 ms/筆；Windows 4 workers 約 7 GB。
- 續訓重現性：中斷後 `--resume` 與一次跑完的權重逐位元相同（12/15 修正 `num_workers > 0` 時的問題）。

## 4. 評分速度

| 條件 | 實測 |
|---|---|
| 開發集 2,346 筆，greedy，5070 | 39 s |
| 開發集 beam 5，5070 | 每筆約 60 ms |
| test 986 筆 beam 5，5070，batch 32 | 64.8 ms/筆 |
| 開發集 2,346 筆，CPU（參考） | 約 8 min |
| 規格推論時間（i5-10210U、batch 1、beam 5、4 threads） | 平均 352.2 ms，見 `docs/model-c-results.md` 第 4.4 節 |
| 雲端 CPU 4 threads（參考，非規格） | beam 5：15 / 30 token 約 215 / 327 ms；greedy 120 / 203 ms |

## 5. 資料處理

| 步驟 | 實測 |
|---|---|
| `fetch_crohme` | 約 1 分鐘、30 MB |
| `prepare_crohme` | 約 1 分鐘；train 8,392、val 442、test 986 |
| 線上增強 + 渲染（CROHME） | 約 8.4 ms/筆 |
| `fetch_crohme_dev` / `prepare_crohme_dev` | 約 30 s / 20 s；2,346 筆、0 OOV |
| `fetch_mathwriting` | 2.9 GB（可續傳） |
| `prepare_mathwriting`（人寫 train） | 4 核約 4 分鐘；112,203 → 剔除 9,854 → 102,349 筆 |
| 乾淨版（`--exclude-tsv` 開發集與 test） | 約 3 分鐘；剔除 498 筆 → 101,851 筆、23,712 種式子 |
| mwpt2（四個 split + `--recover-label`） | 約 9 分鐘；649,196 → 303,072 筆、213,910 種式子 |

## 6. 已知問題（Windows / Demo）

- PowerShell `Tee-Object` 用 cp950 印不出 ⚠ 而中斷 → 改全形「！」，preflight 與 train 的 stdout 加 `errors=replace`。
- 書寫板實測（筆電、舊版 mwft_reg ep38）：∂、∇ 不在 vocab（CROHME 2014 沒有）；`y''` 會認成 `y^{11}`（CROHME train 沒有 double prime）。擴充 vocab 屬凍結規格，未改。
