# 🐤 Canary Ledger

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://canary-rebuild-sri.streamlit.app/)

**Live app:** https://canary-rebuild-sri.streamlit.app/

Canary Ledger is an early-warning bankruptcy predictor. It looks at a company's financial ratios and estimates how likely it is to go bankrupt within the next year, then explains **why**.

It's built for anyone who needs to judge a company's financial health before it's too late: lenders, banks, investors, auditors, and companies checking themselves. Bankruptcy risk isn't something to fear; it's something to measure early, so the weak spots can be fixed before real damage is done.

## Why I built it

I rebuilt this project from an earlier version, from scratch, to understand every step. I personally believe that if you want to explain why a project matters to others, you have to know every part of it yourself.

My first version is still public for comparison: [canary-ledger](https://github.com/Srinidhi-G25/canary-ledger) (archived).

## Results

Tested once on a held-out set of 1,182 companies (82 of which went bankrupt):

| Method | PR-AUC | Recall | Precision |
| --- | --- | --- | --- |
| Altman Z′-score (1968 formula) | 0.21 | 42.7% | 20.5% |
| Decision tree | 0.41 | 52.4% | 44.3% |
| Gradient boosting | 0.79 | 72.0% | 59.6% |
| **Calibrated gradient boosting (this app)** | **0.77** | **81.7%** | **46.5%** |

- It **catches 67 of the 82** companies that really went bankrupt.
- It clearly beats the Altman Z′-score, a formula accountants have used since 1968.
- Its percentages are **calibrated**: a 10% risk means about 1 in 10 such companies really fail.
- It still works **up to five years ahead**, staying 11 to 20 times better than random guessing.

**Why not accuracy?** Only 6.9% of companies go bankrupt, so a model that says "nobody goes bankrupt" already scores 93% accuracy while catching no one. That's why I measured **recall**, **precision**, the **F2 score** (which values catching bankruptcies more) and **PR-AUC**.

## How it works

1. **Data:** 5,910 Polish companies with 64 financial ratios each ([UCI Polish Companies Bankruptcy dataset](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data)). Missing values are filled with medians from the training data, and the count of missing values is kept as a warning sign.
2. **Honest testing:** 20% of companies were locked away as a test set and opened only once. Every choice (model, threshold) was made with 5-fold cross-validation on the training data.
3. **Model:** I compared a decision tree, a random forest and gradient boosting. Gradient boosting won clearly, and I calibrated it so its percentages are trustworthy. The 12% warning line was chosen with the F2 score.
4. **Explanations:** SHAP shows which ratios pushed each company's risk up or down, so every warning comes with reasons.

## What surprised me

- **How much the model choice changed recall and precision.** Switching from a decision tree to gradient boosting raised both at the same time, while moving the threshold only traded one for the other.
- **Missing data tells a story.** Companies with missing numbers went bankrupt about 3 times more often, so I kept "how much is missing" as a feature, and SHAP confirmed the model uses it.
- **A model can rank well but still be wrong about percentages.** Before calibration, it said 0.9% risk for a group where 8.2% actually failed.

## What was hard

Pandas was a completely new topic for me, and on top of that came Streamlit's syntax and deployment rules. But once you know Streamlit, it's the cherry on top that turns everything into the ultimate tasty cupcake: you have all you need to build a project **and** put it live.

## Limitations

- Trained on Polish companies from the 2000s; other countries or years may behave differently.
- About half of its alarms are false alarms. That's the price of catching most real bankruptcies.

## Run it locally

```
git clone git@github.com:Srinidhi-G25/canary-rebuild.git
cd canary-rebuild
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
canary-rebuild/
├── app.py                 Streamlit app
├── requirements.txt       libraries and versions
├── data/5year.arff        dataset (1 year before bankruptcy)
└── notebooks/             step-by-step notebook (data, models, evaluation, SHAP)
```
