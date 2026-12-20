# 🏈 Fourth Down: NFL Win Probability, Model vs. Market

**BSAN 750 Final Project · Jarett Cabrera, Vince Caruso, Carter Caton · Fall 2026**

Fourth Down is a Streamlit ML toolbox that guides a non-technical user through the full predictive-modeling workflow on real NFL data: **data exploration → model choice → hyperparameter tuning → walk-forward validation → interpretation → decision**. It then compares the model's win probabilities with the betting market's.

**🔗 Live app:** https://fourth-down-nfl.streamlit.app
**📁 Repo:** https://github.com/cartercaton/Fourth-Down

## Sample dataset

- **`data/sample_games.csv`** is a small sample of 32 games (2025 season, weeks 1–2) with the same 36 columns the model uses: teams, scores, closing moneylines, market probability, the 22 pre-game features (including 4 injury features), and the outcome (`home_win`).
- **`data/nfl_games_features.csv`** is the full dataset the app runs on (about 5,300 games, 2007–present).
- Column definitions are in the data dictionary on the **Data Explorer** page.

The app loads its data automatically, so you don't need to upload anything.

## How to test the app (about 5 minutes)

1. **Open the live link.** If Streamlit shows "This app has gone to sleep," click **Yes, get this app back up** and wait about 30 seconds.
2. **Home:** check the headline metrics (games analyzed, model accuracy, market accuracy).
3. **1 · Data Explorer:** pick a stat from **Choose a stat** (for example, Elo difference) to see how it relates to winning.
4. **2 · Model Lab:**
   - **① Try it:** choose a model (try logistic regression, then XGBoost), leave the defaults, and click **▶ Try this model** to run walk-forward CV.
   - **② Tune a setting:** pick a setting and click **▶ Tune it** to see the tuning sweep.
   - **③ Test model:** click **▶ Test model** to score the model once on the locked 2024–2026 test set.
5. **3 · Validation:** review calibration, feature importance, and the betting backtest.
6. **4 · This Week:** sort by **Biggest gap**, tick **Only show games where the model and market disagree**, then pick a game under **Choose a game** to see why the model made its prediction.
7. **5 · Week by Week:** pick a season and week to see what the model predicted vs. what happened.
8. **6 · AI Analyst:** ask, for example, *"Why is the market better than our model?"*

## App pages

| Page | What it does |
|---|---|
| **Home** | Project overview, headline metrics, key findings |
| **1 · Data Explorer** | Browse ~4,800 games (2009–present), a data dictionary, home-field trends, feature-vs-outcome charts |
| **2 · Model Lab** | Pick logistic regression / random forest / XGBoost, set hyperparameters, choose features and training window, run **walk-forward CV**, run a **tuning sweep**, and evaluate once on the locked test set |
| **3 · Validation** | Training-window experiment, CV model selection, final test vs. the market, calibration, permutation importance, betting backtest |
| **4 · This Week** | Current slate: model vs. market probability, edge flags, a per-game explanation, **live injury updates from Sleeper**, and a scorecard for last week's published picks |
| **5 · Week by Week** | Pick any week from 2024 to now: the model's prediction vs. the betting odds vs. the final score, plus weekly accuracy |
| **6 · AI Analyst** | OpenAI-powered chat that answers questions using the app's actual results |

## ML workflow (summary)

- **Data:** [nflverse](https://github.com/nflverse/nflverse-data) schedules, scores, closing moneylines, play-by-play (~1M plays, 2006–present), official injury reports and depth charts (2009–present).
- **Features (22, all pre-game):** Elo difference; exponentially weighted recent offensive/defensive EPA per play, success rate, turnover margin, and point differential (home minus away); QB change; **injuries** (starting QB out for each team; offensive and defensive starters listed Out/Doubtful, home minus away); rest; division; dome; weather; neutral site; playoffs. All rolling stats are shifted so a game never sees its own result.
- **Live injuries (This Week page):** once a day the app pulls each player's current injury status from the free [Sleeper API](https://docs.sleeper.com/) (matched by NFL ID, ESPN ID, or name + team), rebuilds the injury features for this week's starters, and re-scores the games with the saved model. It uses the same rule the model was trained on: starters listed Out or Doubtful. If Sleeper can't be reached, the page falls back to the official Friday report. A sidebar switch turns it off. Sleeper asks that its player list be pulled at most once a day and that use be non-commercial, so the app caches it per day.
- **Validation:** walk-forward by season (folds 2019–2023). 2024–2026 is a locked test set.
- **Training window:** chosen by experiment (2009 vs. 2011 vs. 2013 vs. 2016 start); 2009 won.
- **Models tuned:** logistic regression (C), random forest (depth, leaf size, max features), XGBoost (learning rate, depth, rounds, min child weight, subsampling). Selection metric: **log loss**.
- **Result:** regularized logistic regression won CV. On the test seasons it gets **66.8% accuracy / 0.613 log loss**, beating the naive and Elo baselines, and is well calibrated. Adding injury reports raised test accuracy from 65.3% to 66.8% (CV log loss 0.6378 → 0.6372). The **closing betting market is still sharper (68.2% / 0.599)**, and a backtest shows that betting the model's disagreements with the market loses money. So the app flags large gaps as "check the news" rather than as picks.

## Repo layout

```
Home.py                         # Streamlit entry point
pages/                          # one file per app page
utils.py                        # shared loaders, metrics, walk-forward CV, explanations
live_injuries.py                # live injury statuses from the Sleeper API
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

0. **Grade last week first:** from the repo root, run `python scripts/grade_last_week.py`. It scores the slate the app published against the final results and fills the "How we did last week" section on the This Week page. Run it *before* replacing `data/week_predictions.csv`.
1. Open `notebooks/Fourth_Down_ML_Workflow.ipynb` in Google Colab and choose **Runtime → Run all** (about 3 minutes; it downloads the latest nflverse data).
2. Download the generated `models/` and `data/` folders (see the last cell) and replace them in the repo.
3. Commit and push. Streamlit Cloud redeploys automatically.

> `scikit-learn` and `xgboost` are pinned in `requirements.txt` so the saved model loads exactly as trained. If Colab has a different version, run `!pip install scikit-learn==1.9.1 xgboost==3.4.1` at the top of the notebook first.

## Team workflow

Each member works on their own branch (`git checkout -b name-feature`), pushes it, and opens a pull request into `main`. Each page lives in its own file under `pages/`, so teammates rarely edit the same file.

---
*For education and analysis only, not betting advice. Data © nflverse contributors.*
