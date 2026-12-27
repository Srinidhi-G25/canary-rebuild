import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV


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


st.title("Canary Ledger")
st.write("Early warning for company bankruptcy, one year ahead.")

X_train, X_test, y_train, y_test = load_data()
with st.spinner("Training the model (first load only, under a minute)..."):
    pipe_cal, pipe_gb = train_models()

st.write("Training companies:", len(X_train), "| Test companies:", len(X_test))

THRESHOLD = 0.12
test_prob = pipe_cal.predict_proba(X_test)[:, 1]
bankrupt_positions = np.where(y_test.values == 1)[0]

st.header("Check a company")
st.caption(f"Tip: companies that really went bankrupt include positions {bankrupt_positions[:5].tolist()}")
pos = st.slider("Pick a test company", 0, len(X_test) - 1, 0)

risk = test_prob[pos]
st.metric("Bankruptcy risk (next year)", f"{risk:.1%}")

if risk >= THRESHOLD:
    st.error(f"Flagged: risk is at or above the {THRESHOLD:.0%} warning line.")
else:
    st.success(f"Not flagged: risk is below the {THRESHOLD:.0%} warning line.")

actual = y_test.iloc[pos]
st.caption("What really happened: " + ("went bankrupt" if actual == 1 else "did not go bankrupt"))

st.header("Why this score?")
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

st.header("How good is the model?")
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
