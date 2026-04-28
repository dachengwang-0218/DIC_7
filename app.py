"""
CRISP-DM Linear Regression Demo  ·  Streamlit single-file app
=============================================================
Phases covered:
  1. Business Understanding
  2. Data Understanding
  3. Data Preparation
  4. Modeling
  5. Evaluation
  6. Deployment
"""

import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CRISP-DM · Linear Regression",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* dark gradient background */
.main { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: #e0e0e0; }

/* phase header cards */
.phase-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 1.2rem 1.6rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(8px);
}
.phase-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: .04em;
    margin-bottom: .3rem;
}
.badge {
    display: inline-block;
    background: linear-gradient(90deg,#7f5af0,#2cb67d);
    color: #fff;
    border-radius: 30px;
    padding: 2px 12px;
    font-size: .75rem;
    font-weight: 600;
    margin-right: 8px;
}

/* metric cards */
.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin: .8rem 0; }
.metric-box {
    flex: 1; min-width: 130px;
    background: rgba(127,90,240,0.18);
    border: 1px solid rgba(127,90,240,0.4);
    border-radius: 12px;
    padding: .9rem 1.2rem;
    text-align: center;
}
.metric-box .val { font-size: 1.6rem; font-weight: 700; color: #7f5af0; }
.metric-box .lbl { font-size: .78rem; color: #aaa; margin-top: 2px; }

/* sidebar */
section[data-testid="stSidebar"] { background: rgba(15,12,41,0.9); }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar – data generation controls
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Data Controls")
    st.markdown("---")

    n = st.slider("Sample size  (n)", 100, 1000, 300, 50)
    variance = st.slider("Noise variance  (σ²)", 0, 1000, 100, 10)
    seed = st.slider("Random seed", 0, 99, 42)
    test_size = st.slider("Test split ratio", 0.10, 0.40, 0.20, 0.05)

    st.markdown("---")
    generate = st.button("🎲 Generate Data", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔮 Predict")
    x_input = st.number_input("Enter x value", value=0.0, step=1.0)
    predict_btn = st.button("Run Prediction", use_container_width=True)

    st.markdown("---")
    save_btn = st.button("💾 Save Model (joblib)", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Session state – generate / cache data & model
# ═══════════════════════════════════════════════════════════════════════════════
if "data" not in st.session_state:
    st.session_state.data = None
if "model_artifacts" not in st.session_state:
    st.session_state.model_artifacts = None

def generate_data(n, variance, seed):
    rng = np.random.default_rng(seed)
    a_true = rng.uniform(-10, 10)
    b_true = rng.uniform(-50, 50)
    noise_mean = rng.uniform(-10, 10)
    x = rng.uniform(-100, 100, n)
    noise = rng.normal(noise_mean, np.sqrt(variance), n)
    y = a_true * x + b_true + noise
    return x, y, a_true, b_true, noise_mean

def fit_model(x, y, test_size, seed):
    X = x.reshape(-1, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    model = LinearRegression()
    model.fit(X_tr_s, y_tr)

    y_pred_tr = model.predict(X_tr_s)
    y_pred_te = model.predict(X_te_s)

    mse_tr = mean_squared_error(y_tr, y_pred_tr)
    mse_te = mean_squared_error(y_te, y_pred_te)
    r2_tr  = r2_score(y_tr, y_pred_tr)
    r2_te  = r2_score(y_te, y_pred_te)

    return {
        "model": model, "scaler": scaler,
        "X_tr": X_tr, "X_te": X_te,
        "y_tr": y_tr, "y_te": y_te,
        "X_tr_s": X_tr_s, "X_te_s": X_te_s,
        "y_pred_tr": y_pred_tr, "y_pred_te": y_pred_te,
        "mse_tr": mse_tr, "mse_te": mse_te,
        "rmse_tr": np.sqrt(mse_tr), "rmse_te": np.sqrt(mse_te),
        "r2_tr": r2_tr,  "r2_te": r2_te,
    }

if generate or st.session_state.data is None:
    x, y, a_true, b_true, noise_mean = generate_data(n, variance, seed)
    arts = fit_model(x, y, test_size, seed)
    st.session_state.data = dict(
        x=x, y=y, a_true=a_true, b_true=b_true,
        noise_mean=noise_mean, n=n, variance=variance, seed=seed
    )
    st.session_state.model_artifacts = arts

data = st.session_state.data
arts = st.session_state.model_artifacts

# ═══════════════════════════════════════════════════════════════════════════════
# Title
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:1.4rem 0 .8rem;">
  <h1 style="font-size:2.4rem;font-weight:800;
             background:linear-gradient(90deg,#7f5af0,#2cb67d);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
    📈 Linear Regression · CRISP-DM
  </h1>
  <p style="color:#aaa;font-size:.95rem;">
    End-to-end demonstration with scikit-learn · Streamlit
  </p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1 – Business Understanding
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 1</span>Business Understanding</div>
  <p style="color:#ccc;margin:0;">
    <strong>Goal:</strong> Learn the relationship between a single feature <em>x</em>
    and a continuous target <em>y</em> using ordinary least-squares linear regression.<br>
    <strong>Success metric:</strong> Maximise R² on the held-out test set while keeping
    RMSE low relative to the signal amplitude.<br>
    <strong>Context:</strong> Synthetic data generated by <em>y = ax + b + ε</em> where
    parameters <em>a, b</em> are sampled from known uniform distributions and ε is
    Gaussian noise—ideal for studying how noise variance and sample size affect learning.
  </p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2 – Data Understanding
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 2</span>Data Understanding</div>
</div>
""", unsafe_allow_html=True)

df_raw = pd.DataFrame({"x": data["x"], "y": data["y"]})

col1, col2 = st.columns([1.4, 1])

with col1:
    st.markdown("**Raw scatter – x vs y**")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.scatter(data["x"], data["y"], alpha=0.4, s=14, color="#7f5af0", edgecolors="none")
    ax.set_xlabel("x", color="#ccc"); ax.set_ylabel("y", color="#ccc")
    ax.tick_params(colors="#aaa")
    for spine in ax.spines.values(): spine.set_edgecolor("#444")
    st.pyplot(fig, transparent=True)
    plt.close(fig)

with col2:
    st.markdown("**Descriptive statistics**")
    st.dataframe(df_raw.describe().round(3), use_container_width=True)
    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-box"><div class="val">{data['n']}</div><div class="lbl">Samples</div></div>
      <div class="metric-box"><div class="val">{data['variance']}</div><div class="lbl">Noise σ²</div></div>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3 – Data Preparation
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 3</span>Data Preparation</div>
</div>
""", unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    st.markdown("**Train / Test split**")
    n_tr = len(arts["X_tr"]); n_te = len(arts["X_te"])
    fig2, ax2 = plt.subplots(figsize=(4, 2.2))
    fig2.patch.set_alpha(0)
    ax2.set_facecolor("none")
    ax2.barh(["Train", "Test"], [n_tr, n_te],
             color=["#7f5af0", "#2cb67d"], height=.5)
    ax2.set_xlabel("Samples", color="#ccc")
    ax2.tick_params(colors="#aaa")
    for spine in ax2.spines.values(): spine.set_edgecolor("#444")
    for i, v in enumerate([n_tr, n_te]):
        ax2.text(v + 2, i, str(v), va="center", color="#ccc", fontsize=9)
    st.pyplot(fig2, transparent=True)
    plt.close(fig2)

with col4:
    st.markdown("**StandardScaler statistics (train)**")
    sc = arts["scaler"]
    st.markdown(f"""
    | Statistic | Value |
    |-----------|-------|
    | Mean (μ)  | `{sc.mean_[0]:.4f}` |
    | Std  (σ)  | `{sc.scale_[0]:.4f}` |
    """)
    st.caption("Features are scaled to zero-mean, unit-variance before fitting.")

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4 – Modeling
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 4</span>Modeling</div>
</div>
""", unsafe_allow_html=True)

model  = arts["model"]
scaler = arts["scaler"]

# Recover learned a, b in original space
a_learned = model.coef_[0] / scaler.scale_[0]
b_learned  = model.intercept_ - model.coef_[0] * scaler.mean_[0] / scaler.scale_[0]

col5, col6 = st.columns(2)
with col5:
    st.markdown("**True vs Learned parameters**")
    st.markdown(f"""
    | Parameter | True value | Learned value | Δ |
    |-----------|-----------|---------------|---|
    | **a** (slope)     | `{data['a_true']:.4f}` | `{a_learned:.4f}` | `{abs(data['a_true']-a_learned):.4f}` |
    | **b** (intercept) | `{data['b_true']:.4f}` | `{b_learned:.4f}` | `{abs(data['b_true']-b_learned):.4f}` |
    | noise μ           | `{data['noise_mean']:.4f}` | — | — |
    """)

with col6:
    st.markdown("**Regression line on full data**")
    x_line = np.linspace(data["x"].min(), data["x"].max(), 200)
    y_line_true    = data["a_true"]  * x_line + data["b_true"]
    y_line_learned = a_learned       * x_line + b_learned

    fig3, ax3 = plt.subplots(figsize=(5.5, 3.2))
    fig3.patch.set_alpha(0)
    ax3.set_facecolor("none")
    ax3.scatter(data["x"], data["y"], alpha=0.3, s=12,
                color="#7f5af0", label="Data")
    ax3.plot(x_line, y_line_true,    "--", color="#2cb67d",
             lw=1.8, label="True line")
    ax3.plot(x_line, y_line_learned, "-",  color="#ff8906",
             lw=2,   label="Learned line")
    ax3.legend(fontsize=8, facecolor="#1a1a2e", edgecolor="#444",
               labelcolor="white")
    ax3.tick_params(colors="#aaa")
    for spine in ax3.spines.values(): spine.set_edgecolor("#444")
    st.pyplot(fig3, transparent=True)
    plt.close(fig3)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5 – Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 5</span>Evaluation</div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="metric-row">
  <div class="metric-box">
    <div class="val">{arts['mse_tr']:.2f}</div><div class="lbl">MSE · Train</div>
  </div>
  <div class="metric-box">
    <div class="val">{arts['mse_te']:.2f}</div><div class="lbl">MSE · Test</div>
  </div>
  <div class="metric-box">
    <div class="val">{arts['rmse_tr']:.2f}</div><div class="lbl">RMSE · Train</div>
  </div>
  <div class="metric-box">
    <div class="val">{arts['rmse_te']:.2f}</div><div class="lbl">RMSE · Test</div>
  </div>
  <div class="metric-box">
    <div class="val">{arts['r2_tr']:.4f}</div><div class="lbl">R² · Train</div>
  </div>
  <div class="metric-box">
    <div class="val">{arts['r2_te']:.4f}</div><div class="lbl">R² · Test</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Residual plots
col7, col8 = st.columns(2)

def residual_plot(ax, y_true, y_pred, title):
    residuals = y_true - y_pred
    ax.scatter(y_pred, residuals, alpha=0.4, s=12, color="#7f5af0")
    ax.axhline(0, color="#2cb67d", lw=1.5, ls="--")
    ax.set_xlabel("Predicted", color="#ccc")
    ax.set_ylabel("Residual",  color="#ccc")
    ax.set_title(title, color="#ddd", fontsize=9)
    ax.tick_params(colors="#aaa")
    for sp in ax.spines.values(): sp.set_edgecolor("#444")

with col7:
    fig4, ax4 = plt.subplots(figsize=(5, 3))
    fig4.patch.set_alpha(0); ax4.set_facecolor("none")
    residual_plot(ax4, arts["y_tr"], arts["y_pred_tr"], "Residuals · Train")
    st.pyplot(fig4, transparent=True); plt.close(fig4)

with col8:
    fig5, ax5 = plt.subplots(figsize=(5, 3))
    fig5.patch.set_alpha(0); ax5.set_facecolor("none")
    residual_plot(ax5, arts["y_te"], arts["y_pred_te"], "Residuals · Test")
    st.pyplot(fig5, transparent=True); plt.close(fig5)

# Actual vs Predicted
fig6, ax6 = plt.subplots(figsize=(10, 3))
fig6.patch.set_alpha(0); ax6.set_facecolor("none")
idx = np.argsort(arts["X_te"].ravel())
ax6.plot(arts["y_te"][idx],       color="#7f5af0", lw=1.2, label="Actual")
ax6.plot(arts["y_pred_te"][idx],  color="#ff8906", lw=1.2, ls="--", label="Predicted")
ax6.set_xlabel("Sample index (sorted by x)", color="#ccc")
ax6.legend(fontsize=8, facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
ax6.tick_params(colors="#aaa")
for sp in ax6.spines.values(): sp.set_edgecolor("#444")
st.pyplot(fig6, transparent=True); plt.close(fig6)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6 – Deployment
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="phase-card">
  <div class="phase-title"><span class="badge">Phase 6</span>Deployment</div>
</div>
""", unsafe_allow_html=True)

col9, col10 = st.columns(2)

with col9:
    st.markdown("**🔮 Single-point prediction**")
    if predict_btn:
        x_scaled = scaler.transform([[x_input]])
        y_hat = model.predict(x_scaled)[0]
        st.success(f"x = **{x_input:.4f}**  →  ŷ = **{y_hat:.4f}**")
        st.caption(f"Using learned: ŷ = {a_learned:.4f}·x + {b_learned:.4f}")
    else:
        st.info("Enter an x value in the sidebar and click **Run Prediction**.")

with col10:
    st.markdown("**💾 Model export**")
    if save_btn:
        buf = io.BytesIO()
        joblib.dump({"model": model, "scaler": scaler,
                     "a_true": data["a_true"], "b_true": data["b_true"]}, buf)
        buf.seek(0)
        st.download_button(
            label="⬇️ Download model.joblib",
            data=buf,
            file_name="linear_regression_model.joblib",
            mime="application/octet-stream",
            use_container_width=True,
        )
    else:
        st.info("Click **Save Model** in the sidebar to export the trained model.")

    st.markdown("""
    **How to load the saved model:**
    ```python
    import joblib
    from sklearn.preprocessing import StandardScaler

    bundle = joblib.load("linear_regression_model.joblib")
    model, scaler = bundle["model"], bundle["scaler"]
    x_new = scaler.transform([[42.0]])
    print(model.predict(x_new))
    ```
    """)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border-color:#333;margin-top:2rem;">
<p style="text-align:center;color:#666;font-size:.8rem;">
  CRISP-DM Linear Regression Demo · scikit-learn · Streamlit
</p>
""", unsafe_allow_html=True)
