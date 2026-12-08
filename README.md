# 🏈 Fourth Down: NFL Win Probability, Model vs. Market

**BSAN 750 Final Project · Jarett Cabrera, Vince Caruso, Carter Caton · Fall 2026**

Fourth Down is a Streamlit ML toolbox that guides a non-technical user through the full predictive-modeling workflow on real NFL data: **data exploration → model choice → hyperparameter tuning → walk-forward validation → interpretation → decision**. It then compares the model's win probabilities with the betting market's.

## App pages

| Page | What it does |
|---|---|
| **Home** | Project overview, headline metrics, key findings |
| **1 · Data Explorer** | Browse ~5,300 games (2007–present), a data dictionary, home-field trends, feature-vs-outcome charts |
| **2 · Model Lab** | Pick logistic regression / random forest / XGBoost, set hyperparameters, choose features and training window, run **walk-forward CV**, run a **tuning sweep**, and evaluate once on the locked test set |
| **3 · Validation** | Training-window experiment, CV model selection, final test vs. the market, calibration, permutation importance, betting backtest |
| **4 · This Week** | Current slate: model vs. market probability, edge flags, and a per-game explanation of each prediction |
| **5 · AI Analyst** | OpenAI-powered chat that answers questions using the app's actual results |

## ML workflow (summary)

- **Data:** [nflverse](https://github.com/nflverse/nflverse-data) schedules, scores, closing moneylines and play-by-play (~1M plays, 2006–present).
- **Features (18, all pre-game):** Elo difference; exponentially weighted recent offensive/defensive EPA per play, success rate, turnover margin, and point differential (home minus away); QB change; rest; division; dome; weather; neutral site; playoffs. All rolling stats are shifted so a game never sees its own result.
- **Validation:** walk-forward by season (folds 2019–2023). 2024–2026 is a locked test set.
- **Training window:** chosen by experiment (2007 vs. 2010 vs. 2013 vs. 2016 start).
- **Models tuned:** logistic regression (C), random forest (depth, leaf size, max features), XGBoost (learning rate, depth, rounds, min child weight, subsampling). Selection metric: **log loss**.
- **Result:** regularized logistic regression won CV. On the test seasons it gets about **65% accuracy / 0.620 log loss**, beating the naive and Elo baselines, and is well calibrated. The **closing betting market is still sharper (about 68% / 0.602)**, and a backtest shows that betting the model's disagreements with the market loses money. So the app flags large gaps as "check the news" rather than as picks.

## Repo layout

```
Home.py                         # Streamlit entry point
pages/                          # one file per app page
utils.py                        # shared loaders, metrics, walk-forward CV, explanations
notebooks/Fourth_Down_ML_Workflow.ipynb   # full modeling workflow (Google Colab)
models/fourth_down_model.joblib # trained production model + explainer
data/                           # example data + results tables the app reads
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run Home.py
```

For the AI Analyst, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add the OpenAI key. **Never commit the real key.** It's git-ignored.

## Deploy (Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
2. Repository: this repo · Branch: `main` · Main file: `Home.py`.
3. **Advanced settings → Secrets:** paste `OPENAI_API_KEY = "sk-..."`.
4. Deploy and share the URL.

## Updating the data each week

1. Open `notebooks/Fourth_Down_ML_Workflow.ipynb` in Google Colab and choose **Runtime → Run all** (about 3 minutes; it downloads the latest nflverse data).
2. Download the generated `models/` and `data/` folders (see the last cell) and replace them in the repo.
3. Commit and push. Streamlit Cloud redeploys automatically.

> `scikit-learn` and `xgboost` are pinned in `requirements.txt` so the saved model loads exactly as trained. If Colab has a different version, run `!pip install scikit-learn==1.9.1 xgboost==3.4.1` at the top of the notebook first.

## Team workflow

Each member works on their own branch (`git checkout -b name-feature`), pushes it, and opens a pull request into `main`. Each page lives in its own file under `pages/`, so teammates rarely edit the same file.

---
*For education and analysis only, not betting advice. Data © nflverse contributors.*
