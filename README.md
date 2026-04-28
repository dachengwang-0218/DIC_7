# 📈 Linear Regression · CRISP-DM

> End-to-end demonstration of **Linear Regression** following the **CRISP-DM** workflow, built with **scikit-learn** and **Streamlit**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ghzmpkr4z99woehbappvzvw.streamlit.app/)

---

## 🌐 Live Demo

> 👉 **[https://ghzmpkr4z99woehbappvzvw.streamlit.app/](https://ghzmpkr4z99woehbappvzvw.streamlit.app/)**

直接點擊上方連結即可在瀏覽器體驗完整 CRISP-DM 線性回歸互動 Demo，無需安裝任何環境。

---

## 📸 Screenshot

![CRISP-DM Linear Regression App](screenshots/demo.png)

---

## 🧩 CRISP-DM Phases

| Phase | Description |
|-------|-------------|
| **1. Business Understanding** | Define the goal: learn y = ax + b + ε from synthetic data |
| **2. Data Understanding** | Scatter plot + descriptive statistics |
| **3. Data Preparation** | Train/test split + StandardScaler normalization |
| **4. Modeling** | LinearRegression fit; true vs learned parameters |
| **5. Evaluation** | MSE, RMSE, R² (train & test); residual plots |
| **6. Deployment** | Single-point prediction + joblib model export |

---

## ⚙️ Data Generation

| Parameter | Range |
|-----------|-------|
| Sample size n | 100 – 1000 |
| x | Uniform(−100, 100) |
| a (slope) | Uniform(−10, 10) |
| b (intercept) | Uniform(−50, 50) |
| noise mean | Uniform(−10, 10) |
| noise variance σ² | 0 – 1000 |

Formula: **y = ax + b + ε**,  ε ~ Normal(mean, σ²)

---

## 🚀 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📦 Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo and select `app.py`
4. Click **Deploy** — `requirements.txt` handles all dependencies automatically

---

## 🗂 Project Structure

```
dic7/
├── app.py              # Streamlit single-file app (CRISP-DM demo)
├── requirements.txt    # Python dependencies
├── screenshots/
│   └── demo.png        # App screenshot
└── log.md              # Conversation & development log
```

---

## 🛠 Tech Stack

- [Streamlit](https://streamlit.io/) — UI framework
- [scikit-learn](https://scikit-learn.org/) — ML pipeline
- [NumPy](https://numpy.org/) / [Pandas](https://pandas.pydata.org/) — data processing
- [Matplotlib](https://matplotlib.org/) — visualization
- [joblib](https://joblib.readthedocs.io/) — model serialization
