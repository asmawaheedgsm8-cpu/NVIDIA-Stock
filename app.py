import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st

# Page config
st.set_page_config(
    page_title="NVIDIA Stock Analysis", page_icon="📈", layout="wide"
)

# Custom CSS for NVIDIA Theme (Dark + Neon Green)
st.markdown(
    """
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3 {
        color: #76B900 !important;
    }
    div[data-testid="stMetric"] {
        background-color: #1a1f29;
        border-left: 5px solid #76B900;
        padding: 15px 20px;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetricLabel"] {
        color: #a3b18a !important;
        font-size: 14px;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1f29;
        border-radius: 6px;
        color: #c9d1d9;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #76B900 !important;
        color: #000000 !important;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Dark style for matplotlib plots
plt.style.use("dark_background")

st.title("NVIDIA Stock: Statistical Analysis")
st.markdown(
    "Descriptive Statistics, Probability Distributions, Correlation, and"
    " Hypothesis Testing using `NVDA.csv`."
)

# Sidebar - File Upload or Default Path
st.sidebar.header("Dataset Settings")
uploaded_file = st.sidebar.file_uploader("Upload NVDA.csv", type=["csv"])

if uploaded_file is not None:
  df = pd.read_csv(uploaded_file)
else:
  try:
    df = pd.read_csv("NVDA.csv")
    st.sidebar.success("Loaded local NVDA.csv")
  except FileNotFoundError:
    st.warning(
        "Please upload `NVDA.csv` from the sidebar or place it in the same"
        " folder as `app.py`."
    )
    st.stop()

# Data Preparation
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["Daily_Return"] = df["Adj Close"].pct_change() * 100
df = df.dropna(subset=["Daily_Return"]).copy()
returns = df["Daily_Return"]

# Tabs for clean navigation
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Dataset Overview",
    "2. Descriptive Statistics",
    "3. Probability & Normal Distribution",
    "4. Correlation & Insights",
])

# --- TAB 1: Dataset Overview ---
with tab1:
  st.subheader("Dataset Preview")
  st.dataframe(df.head(10), use_container_width=True)

  col1, col2, col3 = st.columns(3)
  col1.metric("Total Trading Days", f"{df.shape[0]:,}")
  col2.metric("Columns", df.shape[1])
  col3.metric("Missing Values", int(df.isnull().sum().sum()))

  st.subheader("Adjusted Close Price Over Time")
  st.line_chart(df.set_index("Date")["Adj Close"], color="#76B900")

# --- TAB 2: Descriptive Statistics ---
with tab2:
  st.subheader("Summary of Daily Returns (%)")

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Mean", f"{returns.mean():.4f}%")
  m2.metric("Median", f"{returns.median():.4f}%")
  m3.metric("Std Deviation", f"{returns.std():.4f}%")
  m4.metric("Variance", f"{returns.var():.4f}")

  m5, m6, m7 = st.columns(3)
  m5.metric(
      "Mode (rounded to 1 dec)", f"{returns.round(1).mode().tolist()[0]}%"
  )
  m6.metric("Minimum Return", f"{returns.min():.2f}%")
  m7.metric("Maximum Return", f"{returns.max():.2f}%")

  st.subheader("Histogram of Daily Returns")
  bins = st.slider("Select number of bins", min_value=10, max_value=100, value=30)

  fig, ax = plt.subplots(figsize=(8, 4))
  fig.patch.set_facecolor("#0e1117")
  ax.set_facecolor("#161b22")
  ax.hist(returns, bins=bins, edgecolor="#0e1117", color="#76B900", alpha=0.85)
  ax.set_title("Distribution of NVIDIA Daily Returns", color="#76B900")
  ax.set_xlabel("Daily return (%)")
  ax.set_ylabel("Number of trading days")
  ax.grid(alpha=0.15)
  st.pyplot(fig)

# --- TAB 3: Probability & Normal Distribution ---
with tab3:
  st.subheader("Actual Returns vs Normal Distribution Curve")
  mu, sigma = returns.mean(), returns.std()

  fig2, ax2 = plt.subplots(figsize=(8, 4))
  fig2.patch.set_facecolor("#0e1117")
  ax2.set_facecolor("#161b22")
  ax2.hist(
      returns,
      bins=50,
      density=True,
      edgecolor="#0e1117",
      color="#00b4d8",
      alpha=0.65,
      label="Actual Returns",
  )

  x = np.linspace(returns.min(), returns.max(), 200)
  p = stats.norm.pdf(x, mu, sigma)
  ax2.plot(x, p, color="#ff4d6d", linewidth=2.5, label="Normal Curve")
  ax2.set_title("Normal Distribution Fit", color="#76B900")
  ax2.set_xlabel("Daily Return (%)")
  ax2.set_ylabel("Density")
  ax2.legend()
  ax2.grid(alpha=0.15)
  st.pyplot(fig2)

  within_1std = ((returns >= mu - sigma) & (returns <= mu + sigma)).mean() * 100
  st.info(
      f"**Days within 1 standard deviation of the mean:** {within_1std:.2f}% "
      "(For a perfect Normal Distribution, this is ~68%)."
  )

# --- TAB 4: Correlation & Hypothesis Testing ---
with tab4:
  st.subheader("Correlation: Daily Return vs Trading Volume")
  corr = df["Daily_Return"].corr(df["Volume"])
  st.metric("Pearson Correlation Coefficient", f"{corr:.4f}")

  fig3, ax3 = plt.subplots(figsize=(8, 4))
  fig3.patch.set_facecolor("#0e1117")
  ax3.set_facecolor("#161b22")
  ax3.scatter(df["Volume"], df["Daily_Return"], color="#76B900", alpha=0.4, s=12)
  ax3.set_title("Trading Volume vs Daily Return", color="#76B900")
  ax3.set_xlabel("Volume")
  ax3.set_ylabel("Daily Return (%)")
  ax3.grid(alpha=0.15)
  st.pyplot(fig3)

  st.subheader("One-Sample t-Test (Is Mean Daily Return > 0?)")
  t_stat, p_val = stats.ttest_1samp(returns, 0)
  col_t, col_p = st.columns(2)
  col_t.metric("t-statistic", f"{t_stat:.4f}")
  col_p.metric("p-value", f"{p_val:.6f}")

  if p_val < 0.05:
    st.success(
        "Result: Reject the null hypothesis (p < 0.05). The average daily"
        " return is significantly different from 0."
    )
  else:
    st.warning(
        "Result: Fail to reject the null hypothesis (p >= 0.05). Not enough"
        " evidence that the mean return differs from 0."
    )