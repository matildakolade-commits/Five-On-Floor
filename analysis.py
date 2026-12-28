import glob, json
from pathlib import Path
import numpy as np
import pandas as pd

SUM_COLS = ["seconds", "pts_for", "pts_against", "f_fga", "a_fga",
            "f_fta", "a_fta", "f_oreb", "a_oreb", "f_tov", "a_tov"]
SD_PER_POSS = 1.2   # assumed spread of points on one possession
TAU = 5.0           # assumed real spread of lineup quality (an assumption, not measured)


def possessions(g):
    poss_for = g.f_fga + 0.44 * g.f_fta - g.f_oreb + g.f_tov
    poss_against = g.a_fga + 0.44 * g.a_fta - g.a_oreb + g.a_tov
    return (poss_for + poss_against) / 2


def net_rating(g):
    return 100 * (g.pts_for - g.pts_against) / possessions(g)


def lineup_table(stints, tau=TAU):
    g = (stints.groupby(["team", "ids"])
         .agg(lineup=("lineup", "first"), **{c: (c, "sum") for c in SUM_COLS})
         .reset_index())
    g["minutes"] = g.seconds / 60
    g["poss"] = possessions(g)
    g = g[g.poss > 0].copy()
    g["net"] = net_rating(g)
    g["se"] = 100 * SD_PER_POSS * np.sqrt(2 / g.poss)
    t = stints.groupby("team")[SUM_COLS].sum()
    g["team_net"] = g.team.map(net_rating(t))
    k = (100 * SD_PER_POSS) ** 2 * 2 / tau ** 2
    g["net_shrunk"] = g.team_net + (g.net - g.team_net) * g.poss / (g.poss + k)
    return g


def persistence_pairs(stints):
    """Split each team's games into odd and even, rate lineups in each half."""
    order = stints[["team", "game_id", "date"]].drop_duplicates().copy()
    order["date"] = pd.to_datetime(order["date"])
    order = order.sort_values(["team", "date"])
    order["half"] = np.where(order.groupby("team").cumcount() % 2 == 0, 1, 2)
    s = stints.merge(order[["team", "game_id", "half"]], on=["team", "game_id"])
    cols = ["team", "ids", "lineup", "poss", "net", "team_net"]
    a = lineup_table(s[s.half == 1])[cols]
    b = lineup_table(s[s.half == 2])[cols]
    both = a.merge(b, on=["team", "ids"], suffixes=("_h1", "_h2"))
    both["lineup"] = both["lineup_h1"]
    both["adj_h1"] = both.net_h1 - both.team_net_h1
    both["adj_h2"] = both.net_h2 - both.team_net_h2
    return both.drop(columns=["lineup_h1", "lineup_h2"])


def player_names():
    boxes = pd.concat([
        pd.read_parquet(f, columns=["personId", "firstName", "familyName"])
        for f in glob.glob("data/box_*.parquet")]).drop_duplicates("personId")
    return dict(zip(boxes.personId, boxes.firstName + " " + boxes.familyName))


def on_off_table(stints, names):
    rows = []
    for team, T in stints.groupby("team"):
        tot = T[SUM_COLS].sum()
        ids = T["ids"].str.split("-")
        for pid in set(i for lst in ids for i in lst):
            has = ids.apply(lambda lst: pid in lst)
            on = T[has][SUM_COLS].sum()
            off = tot - on
            p_on, p_off = possessions(on), possessions(off)
            if p_on < 100 or p_off < 100:
                continue
            rows.append({
                "team": team, "player": names.get(int(pid), pid),
                "min_on": on.seconds / 60, "poss_on": p_on, "poss_off": p_off,
                "net_on": net_rating(on), "net_off": net_rating(off),
                "on_off": net_rating(on) - net_rating(off),
                "se": 100 * SD_PER_POSS * np.sqrt(2 / p_on + 2 / p_off)})
    return pd.DataFrame(rows)


def build_app_data():
    S = pd.read_parquet("data/stints_league.parquet")
    out = Path("app_data")
    out.mkdir(exist_ok=True)
    lineup_table(S).round(2).to_parquet(out / "lineups.parquet")
    on_off_table(S, player_names()).round(2).to_parquet(out / "on_off.parquet")
    persistence_pairs(S).round(2).to_parquet(out / "persistence.parquet")
    failures = Path("data/failures.csv")
    meta = {"through": str(pd.to_datetime(S.date).max().date()),
            "team_games": int(S.groupby(["team", "game_id"]).ngroups),
            "excluded": int(len(pd.read_csv(failures))) if failures.exists() else None}
    json.dump(meta, open(out / "meta.json", "w"))
    print("saved:", meta)


if __name__ == "__main__":
    build_app_data()