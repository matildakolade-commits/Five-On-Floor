import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
from lineups import build_game

SEASON = "2026-27"

lg = leaguegamefinder.LeagueGameFinder(
    season_nullable=SEASON, season_type_nullable="Regular Season",
    league_id_nullable="00", timeout=60,
).get_data_frames()[0]
lg = lg[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE"]].drop_duplicates()
lg.to_parquet("data/league_games.parquet")
print(len(lg), "team-games across", lg.GAME_ID.nunique(), "games", flush=True)

results, failures = [], []
for i, row in enumerate(lg.itertuples(), 1):
    try:
        df, problems = build_game(row.GAME_ID, int(row.TEAM_ID))
        if problems:
            failures.append((row.GAME_ID, row.TEAM_ABBREVIATION, "; ".join(problems)))
        else:
            df["team_id"] = int(row.TEAM_ID)
            df["team"] = row.TEAM_ABBREVIATION
            df["date"] = row.GAME_DATE
            results.append(df)
    except Exception as e:
        failures.append((row.GAME_ID, row.TEAM_ABBREVIATION, repr(e)))

    if i % 25 == 0 or i == len(lg):
        print(f"{i}/{len(lg)} done, {len(results)} passed, {len(failures)} failed", flush=True)
        if results:
            pd.concat(results, ignore_index=True).to_parquet("data/stints_league.parquet")
        pd.DataFrame(failures, columns=["game_id", "team", "problem"]).to_csv(
            "data/failures.csv", index=False)