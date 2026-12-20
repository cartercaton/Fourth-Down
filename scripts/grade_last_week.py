"""Grade the slate the app published last week against the actual results.

Run from the repo root BEFORE replacing data/week_predictions.csv with the new week:
    python scripts/grade_last_week.py
Writes data/last_week_results.csv (one row per game) and appends a summary row to data/results_history.csv.
"""
import os

import numpy as np
import pandas as pd

SCHEDULE = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"

slate = pd.read_csv("data/week_predictions.csv")
games = pd.read_csv(SCHEDULE)[["game_id", "away_score", "home_score", "result"]]
d = slate.merge(games, on="game_id")
d = d[d.result.notna() & (d.result != 0)].copy()  # finished, no ties
if d.empty:
    raise SystemExit("No finished games yet for the saved slate.")

d["winner"] = np.where(d.result > 0, d.home_team, d.away_team)
d["model_pick"] = np.where(d.model_prob >= 0.5, d.home_team, d.away_team)
d["odds_pick"] = np.where(d.market_prob >= 0.5, d.home_team, d.away_team)
d["model_pct"] = np.where(d.model_prob >= 0.5, d.model_prob, 1 - d.model_prob)
d["odds_pct"] = np.where(d.market_prob >= 0.5, d.market_prob, 1 - d.market_prob)
d["gap_pts"] = ((d.model_prob - d.market_prob).abs() * 100).round().astype(int)
d["verdict"] = np.select([d.gap_pts >= 10, d.gap_pts >= 5], ["Check the news", "Mild disagreement"], "Agree")
d["model_right"] = d.model_pick == d.winner
d["odds_right"] = d.odds_pick == d.winner

out = d[["season", "week", "gameday", "away_team", "home_team", "away_score", "home_score", "winner",
         "model_pick", "model_pct", "odds_pick", "odds_pct", "gap_pts", "verdict", "model_right", "odds_right"]]
out.to_csv("data/last_week_results.csv", index=False)

summary = pd.DataFrame([{"season": int(d.season.iloc[0]), "week": int(d.week.iloc[0]), "games": len(d),
                         "model_correct": int(d.model_right.sum()), "odds_correct": int(d.odds_right.sum())}])
hist_path = "data/results_history.csv"
if os.path.exists(hist_path):
    hist = pd.read_csv(hist_path)
    hist = hist[~((hist.season == summary.season[0]) & (hist.week == summary.week[0]))]
    summary = pd.concat([hist, summary], ignore_index=True)
summary.sort_values(["season", "week"]).to_csv(hist_path, index=False)
print(f"Week {int(d.week.iloc[0])}: model {d.model_right.sum()}-{(~d.model_right).sum()}, "
      f"odds {d.odds_right.sum()}-{(~d.odds_right).sum()} ({len(d)} games)")
