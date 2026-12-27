import numpy as np
import shap
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

st.set_page_config(page_title="Canary Ledger", page_icon="🐤", layout="wide")

THRESHOLD = 0.12


@st.cache_data
def load_data():
    data, meta = arff.loadarff("data/5year.arff")
    df = pd.DataFrame(data)
    df["class"] = df["class"].str.decode("utf-8").astype(int)
    feats = df.columns.drop("class")
    df["n_missing"] = df[feats].isnull().sum(axis=1)
    df["Attr37_missing"] = df["Attr37"].isnull().astype(int)
    X = df.drop(columns="class")
    y = df["class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


@st.cache_resource
def train_models():
    X_train, X_test, y_train, y_test = load_data()
    pipe_gb = make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(random_state=42),
    )
    pipe_cal = CalibratedClassifierCV(pipe_gb, method="isotonic", cv=5)
    pipe_cal.fit(X_train, y_train)
    pipe_gb.fit(X_train, y_train)
    return pipe_cal, pipe_gb


st.title("🐤 Canary Ledger")
st.write("Early warning for company bankruptcy, one year ahead. Built and explained step by step by Srinidhi G.")

X_train, X_test, y_train, y_test = load_data()
with st.spinner("Training the model (first load only, under a minute)..."):
    pipe_cal, pipe_gb = train_models()

test_prob = pipe_cal.predict_proba(X_test)[:, 1]
bankrupt_positions = np.where(y_test.values == 1)[0]

st.sidebar.header("Pick a company")
pos = st.sidebar.slider("Test company position", 0, len(X_test) - 1, int(bankrupt_positions[0]))
st.sidebar.caption(f"Companies that really went bankrupt include positions {bankrupt_positions[:5].tolist()}")
st.sidebar.caption(f"Warning line: {THRESHOLD:.0%} risk")

tab_check, tab_results, tab_how = st.tabs(["Check a company", "Model results", "How it works"])

with tab_check:
    risk = test_prob[pos]
    actual = y_test.iloc[pos]
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Bankruptcy risk (next year)", f"{risk:.1%}")
        if risk >= THRESHOLD:
            st.error("Flagged: at or above the warning line")
        else:
            st.success("Not flagged: below the warning line")
    with col2:
        st.metric("What really happened", "Went bankrupt" if actual == 1 else "Did not go bankrupt")
        st.caption(f"Company {pos} of {len(X_test)} in the held-out test set")

    st.subheader("Why this score?")
    X_test_filled = pd.DataFrame(pipe_gb[0].transform(X_test), columns=X_test.columns)
    explainer = shap.TreeExplainer(pipe_gb[-1])
    sv = explainer.shap_values(X_test_filled.iloc[[pos]])
    shap.plots.waterfall(shap.Explanation(
        values=sv[0],
        base_values=float(np.ravel(explainer.expected_value)[0]),
        data=X_test_filled.iloc[pos].values,
        feature_names=list(X_test_filled.columns),
    ), max_display=8, show=False)
    st.pyplot(plt.gcf())
    plt.close()
    st.caption("Red bars push the risk up; blue bars push it down. The reasons come from the gradient boosting model underneath; calibration only rescales its score into an honest percentage.")

with tab_results:
    st.subheader("How good is the model?")
    results = pd.DataFrame({
        "Method": [
            "Altman Z′-score (1968 formula, Z′ < 1.23)",
            "Decision tree (threshold 0.10)",
            "Gradient boosting (threshold 0.05)",
            "Calibrated gradient boosting (threshold 0.12) — this app",
        ],
        "PR-AUC": [0.209, 0.413, 0.790, 0.773],
        "Recall": ["42.7%", "52.4%", "72.0%", "81.7%"],
        "Precision": ["20.5%", "44.3%", "59.6%", "46.5%"],
    })
    st.dataframe(results, hide_index=True)
    st.caption("Measured in my notebook on a held-out test set of 1,182 companies (82 bankrupt), opened once. Random guessing gives a PR-AUC of 0.069.")
    st.markdown("""
- **Beats a classic finance formula:** PR-AUC 0.77 vs 0.21 for the Altman Z′-score.
- **Catches 67 of 82 bankrupt companies** in the test set (recall 81.7%).
- **Honest percentages:** the model is calibrated, so a 10% risk means about 1 in 10 such companies fail.
""")

with tab_how:
    st.subheader("How it works")
    st.markdown("""
**1. Data.** 5,910 Polish companies with 64 financial ratios each; only 6.9% went bankrupt within a year (UCI dataset). Missing values are filled with medians from the training data, and the number of missing values is kept as a warning sign in its own right.

**2. Honest testing.** 20% of companies were locked away as a test set and opened only once. Every choice (model, threshold) was made with 5-fold cross-validation on the training data.

**3. Model.** Gradient boosting, which beat a decision tree and a random forest. It is calibrated so its percentages mean what they say. The 12% warning line was chosen by the F2 score, which values catching bankruptcies over avoiding false alarms.

**4. Explanations.** SHAP shows which ratios pushed each company's risk up or down.

**Limitations.** Predicts one year ahead; trained on Polish companies from the 2000s; about half of its alarms are false alarms, the price of catching most real bankruptcies.
""")
