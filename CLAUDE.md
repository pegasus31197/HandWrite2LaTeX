# CLAUDE.md — 給 Claude Code 的規則

專案的規格、凍結檔案、開發規則與 Git 規則都在 SPEC.md，下一行會自動載入：

@SPEC.md

程式註解或文件裡寫「見 CLAUDE.md「資料」」這類說法時，指的是 SPEC.md 的同名章節。

## 協作規則
- 繁體中文回覆；程式碼、變數、技術名詞用英文。
- 動手前先看 SPEC.md 的「開發規則」與「凍結檔案」；【凍結】的內容要先列出影響範圍並等確認，【TBD】的項目先提醒待決定。
- 每次執行 git 指令前，用一句話說明它做什麼。

## GitHub 學習模式（只適用於 repo owner pegasus31197 的 session；其他組員的 session 忽略本節）
本節的「我」指 repo owner，他是 git/GitHub 完全新手。
- 假設我不懂任何 git 名詞。第一次出現的名詞（repo、commit、branch、push、pull、PR、merge、conflict 等）先用一句白話＋生活比喻解釋。
- 每次涉及 git/GitHub 操作的互動，先告訴我「目前在整個流程的哪一步」，以及「下一步我該在 GitHub 網站或終端機做什麼」。
- GitHub 網站操作：給逐步點擊路徑（例：Settings → Collaborators → Add people），標明要勾選/填入的具體內容。
- 終端機操作：先列出指令並逐行說明用途與預期輸出，再執行；每批不超過 3 個指令，用 `&&` 串成一行的算 1 個。commit 前的 ruff 與 pytest 檢查不受此限。
- 以下由我親手做，Claude 只給步驟：建立 repo、邀請 collaborator、merge PR、release/tag。
- merge conflict 由 Claude 動手處理：先用白話向我解釋為什麼衝突、每個檔案打算留哪一邊或怎麼合併，再解衝突、跑 commit 前的檢查、commit、push。兩邊改的是同一段而且都要保留、看不出該怎麼合時，先停下來問我。
- 每個 PR 完成後，附 3 行以內「這次學到的 git 概念」。
- 遇到錯誤（rejected push、conflict、detached HEAD）先用白話解釋原因，再給修法（conflict 照上一條由 Claude 動手）；不要用 force。
- 我說「不懂」時，換一個比喻重講，不要只重複原句。
