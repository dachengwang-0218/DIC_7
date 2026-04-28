# 對話紀錄 · CRISP-DM Linear Regression Demo

> 專案路徑：`/Users/wangdacheng/大學/大三/AIOT/dic7/`
> 日期：2026-04-28

---

## 回合 1 — 建立 Streamlit App

### 使用者需求

Build a single-file Streamlit app (`app.py`) using scikit-learn that demonstrates linear regression under the CRISP-DM workflow. Include UI sections for all six phases.

**資料生成規格：**
- n ∈ [100, 1000]
- x ~ Uniform(−100, 100)
- a ~ Uniform(−10, 10)
- b ~ Uniform(−50, 50)
- noise ~ Normal(mean ∈ [−10, 10], var ∈ [0, 1000])
- y = ax + b + noise

**功能需求：**
- Sidebar sliders：n、variance、seed、test split ratio
- "Generate Data" 按鈕
- train_test_split、StandardScaler、LinearRegression
- 評估指標：MSE、RMSE、R²
- 散點圖 + 回歸線
- 真實 vs 學習參數對照
- 預測輸入介面
- joblib 模型儲存與下載
- 相容 streamlit.app 部署

### AI 回應與行動

**建立檔案：**

1. `app.py`（453 行）— 主應用程式，涵蓋 CRISP-DM 六個階段：
   - Phase 1：Business Understanding — 目標說明、成功指標
   - Phase 2：Data Understanding — 原始散點圖、描述統計
   - Phase 3：Data Preparation — Train/Test 比例圖、StandardScaler 參數
   - Phase 4：Modeling — 回歸線圖、真實 vs 學習參數表格
   - Phase 5：Evaluation — MSE/RMSE/R² 指標卡、殘差圖、預測對比圖
   - Phase 6：Deployment — 單點預測、joblib 下載 + 載入範例

2. `requirements.txt` — 部署依賴：
   ```
   streamlit>=1.32.0
   scikit-learn>=1.4.0
   numpy>=1.26.0
   pandas>=2.2.0
   matplotlib>=3.8.0
   joblib>=1.3.0
   ```

**技術細節：**
- 使用 `st.session_state` 快取資料與模型，避免不必要的重新運算
- 自訂深色漸層 CSS（glassmorphism 風格）
- 從 scaled 空間還原真實 a、b 參數供對照
- 模型以 BytesIO buffer 串流至瀏覽器下載（無需寫入磁碟）

---

## 回合 2 — 如何啟動網頁

### 使用者問題

> 我要怎麼啟動網頁？

### AI 回應

**啟動指令：**

```bash
cd /Users/wangdacheng/大學/大三/AIOT/dic7
streamlit run app.py
```

執行後開啟瀏覽器至 `http://localhost:8501`

**若 `streamlit: command not found`，先安裝依賴：**

```bash
pip install streamlit scikit-learn matplotlib joblib pandas numpy
```

**停止服務：** 終端機按 `Ctrl + C`

---

## 回合 3 — 寫入對話紀錄

### 使用者需求

> 幫我把對話寫成 log.md

### AI 回應

建立本檔案 `log.md`，記錄本次對話的完整內容。

---

## 回合 4 — 推上 GitHub

### 使用者需求

> 幫我推上 github：https://github.com/dachengwang-0218/DIC_7.git

### AI 回應與行動

1. 確認 `/dic7/` 尚未初始化 git repo → `git init`
2. 設定 remote：`git remote add origin https://github.com/dachengwang-0218/DIC_7.git`
3. `git add . && git commit -m "feat: add CRISP-DM linear regression Streamlit app"`
4. 首次 push 失敗（HTTPS 需身份驗證）
5. 確認使用者已有 SSH key（`ssh-ed25519 ... wangzi919@github`）
6. 改用 SSH remote：`git remote set-url origin git@github.com:dachengwang-0218/DIC_7.git`
7. `git push -u origin main` → **推送成功** ✅

**已上傳檔案：** `app.py`、`requirements.txt`、`log.md`

---

## 回合 5 — 加入截圖到 README.md

### 使用者需求

> 幫我把這張圖片放到 readme.md 上面（上傳 App 截圖）

### AI 回應與行動

1. 啟動 Streamlit app（port 8505）
2. 使用 browser_subagent 截取 App 畫面 → 儲存為 `screenshots/demo.png`（241 KB）
3. 建立 `README.md`，內容包含：
   - 截圖嵌入：`![screenshot](screenshots/demo.png)`
   - CRISP-DM 六階段說明表格
   - 本地啟動指令
   - Streamlit Cloud 部署步驟
   - 專案結構說明
   - Tech Stack 清單
4. `git add README.md screenshots/demo.png && git commit -m "docs: add README with screenshot" && git push` → **推送成功** ✅

---

## 回合 6 — 更新 log.md

### 使用者需求

> 要更新 log.md

### AI 回應

補充回合 4、5、6 紀錄，更新專案檔案結構。

---

## 專案檔案結構（最終）

```
dic7/
├── app.py              # Streamlit 主應用（CRISP-DM 六階段）
├── requirements.txt    # 部署依賴清單
├── README.md           # 專案說明 + 截圖
├── screenshots/
│   └── demo.png        # App 執行截圖
└── log.md              # 本對話紀錄
```

## GitHub Repository

🔗 https://github.com/dachengwang-0218/DIC_7

## 部署至 streamlit.app

1. 前往 [share.streamlit.io](https://share.streamlit.io)
2. 連結 GitHub repo `dachengwang-0218/DIC_7`，指定 `app.py` 為主程式
3. 點擊 Deploy — `requirements.txt` 會自動安裝所有依賴
