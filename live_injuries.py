"""Live injury statuses from the Sleeper API, applied to this week's games.

How it works
- The notebook saves each upcoming game's starters (first-string on the depth chart in the 3 weeks before the game)
  to data/week_starters.csv.
- Here we download Sleeper's NFL player list (free, no key) and look up each starter's current injury status,
  matching by NFL ID, then ESPN ID, then name + team.
- A starter counts as "out" if Sleeper lists him Out or Doubtful, the same rule the model was trained with
  (official reports, Out/Doubtful). A player moved to IR after this week's report ruled him out still counts.
  Questionable players, and players who were already on IR, are shown for context but not counted.
- Sleeper asks that this endpoint be called at most once per day, so the result is cached per calendar day.
"""
import json
import os
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
COUNTED = {"Out", "Doubtful"}
LONG_TERM = {"IR", "PUP", "Sus"}  # counted only if this week's official report already had the player Out/Doubtful
SHOWN = {"Out", "Doubtful", "Questionable", "IR", "PUP", "Sus"}
TEAM_MAP = {"LAR": "LA"}  # Sleeper code -> our code
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(SUFFIX.sub("", s).split())


def fetch_sleeper_players(timeout=30):
    fixture = os.environ.get("SLEEPER_FIXTURE")  # offline testing: path to a saved copy of the response
    if fixture:
        with open(fixture) as f:
            return json.load(f)
    r = requests.get(SLEEPER_URL, timeout=timeout)
    r.raise_for_status()
    return r.json()


def sleeper_table(players):
    rows = []
    for p in players.values():
        if not p.get("team") or not p.get("active", True):
            continue
        rows.append({
            "name_norm": norm_name(p.get("full_name") or f"{p.get('first_name', '')} {p.get('last_name', '')}"),
            "team": TEAM_MAP.get(p["team"], p["team"]),
            "gsis_id": str(p.get("gsis_id") or "").strip() or None,
            "espn_id": str(p.get("espn_id") or "").strip() or None,
            "status": p.get("injury_status"),
            "body_part": p.get("injury_body_part") or "",
        })
    return pd.DataFrame(rows)


def match_statuses(starters, sl):
    """Attach Sleeper status to each starter: by gsis_id, then espn_id, then name + team."""
    st = starters.copy()
    st["gsis_id"] = st.gsis_id.astype(str).str.strip()
    st["espn_id"] = st.espn_id.apply(lambda v: str(int(v)) if pd.notna(v) and str(v).replace(".0", "").isdigit() else None)
    st["name_norm"] = st.player_name.map(norm_name)
    st["status"], st["body_part"], st["matched_by"] = None, "", None
    for key, cols in [("gsis_id", ["gsis_id"]), ("espn_id", ["espn_id"]), ("name", ["name_norm", "team"])]:
        src = sl.dropna(subset=cols).drop_duplicates(cols)[cols + ["status", "body_part"]]
        todo = st.matched_by.isna() & st[cols].notna().all(axis=1)
        hit = st.loc[todo, cols].reset_index().merge(src, on=cols).set_index("index")
        st.loc[hit.index, ["status", "body_part"]] = hit[["status", "body_part"]].values
        st.loc[hit.index, "matched_by"] = key
    return st


def is_out(st):
    """Out/Doubtful now, or moved to IR/PUP/suspension after this week's report already ruled him out."""
    on_report = st.report_status.isin(COUNTED) if "report_status" in st else False
    return st.status.isin(COUNTED) | (st.status.isin(LONG_TERM) & on_report)


def features_from_statuses(st):
    """Rebuild the 4 injury features per game from matched statuses."""
    st = st.assign(out=is_out(st))
    rows = []
    for gid, g in st.groupby("game_id"):
        r = {"game_id": gid}
        for side in ("home", "away"):
            s = g[g.side == side]
            r[f"{side}_qb_out"] = int((s.out & s.is_qb).any())
            r[f"{side}_off_out"] = int((s.out & (s.unit == "Offense") & ~s.is_qb).sum())
            r[f"{side}_def_out"] = int((s.out & (s.unit == "Defense")).sum())
        r["diff_off_starters_out"] = r["home_off_out"] - r["away_off_out"]
        r["diff_def_starters_out"] = r["home_def_out"] - r["away_def_out"]
        rows.append(r)
    return pd.DataFrame(rows)


def apply_live(week, starters, players, model, features):
    """Return (updated week table, starters with statuses, summary dict)."""
    st = match_statuses(starters, sleeper_table(players))
    feats = features_from_statuses(st)
    live = week.drop(columns=[c for c in feats.columns if c != "game_id" and c in week.columns]).merge(feats, on="game_id", how="left")
    pub = week.set_index("game_id")
    for c in feats.columns:  # a game with no starters on file keeps its published injury values
        if c != "game_id":
            live[c] = live[c].fillna(live.game_id.map(pub[c]) if c in pub else 0)
    live["model_prob_published"] = live.game_id.map(pub.model_prob)
    live["model_prob"] = model.predict_proba(live[features].astype(float))[:, 1]
    live["edge"] = live.model_prob - live.market_prob
    live["pick"] = np.where(live.model_prob >= 0.5, live.home_team, live.away_team)
    summary = {
        "starters": len(st), "matched": int(st.matched_by.notna().sum()),
        "counted_out": int(is_out(st).sum()),
        "changed_games": int((live.model_prob - live.model_prob_published).abs().ge(0.005).sum()),
        "as_of": datetime.now(ZoneInfo("America/Chicago")).strftime("%a %b %d, %I:%M %p CT").replace(" 0", " "),
    }
    return live, st, summary
