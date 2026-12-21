import re, time
from itertools import combinations, product
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import playbyplayv3, boxscoretraditionalv3

SPURS_ID = 1610612759
LIVE = {"Made Shot", "Missed Shot", "Rebound", "Turnover", "Foul", "Jump Ball"}
DATA = Path("data")
DATA.mkdir(exist_ok=True)

def fetch(kind, endpoint, game_id):
    path = DATA / f"{kind}_{game_id}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = endpoint(game_id=game_id, timeout=60).get_data_frames()[0]
    df.to_parquet(path)
    time.sleep(1)
    return df

def seconds_left(clock):
    m, s = re.match(r"PT(\d+)M([\d.]+)S", clock).groups()
    return int(m) * 60 + float(s)

def replay(pbp, starters, player_in):
    stats = {}
    for period, rows in pbp.groupby("period"):
        on = set(starters[period])
        prev = 720 if period <= 4 else 300
        pending, pending_time = [], None
        foul_on, foul_time = None, None

        def swap():
            for out, inn in pending:
                on.discard(out)
                on.add(inn)
            pending.clear()

        for r in rows.itertuples():
            now = seconds_left(r.clock)
            if pending and (now != pending_time or r.actionType in LIVE):
                swap()
            if r.actionType == "Foul":
                foul_on, foul_time = frozenset(on), now
            if r.actionType == "Free Throw" and now == foul_time:
                key = foul_on
            else:
                key = frozenset(on)
            s = stats.setdefault(key, [0, 0, 0])
            s[0] += prev - now
            s[1] += r.pts_for
            s[2] += r.pts_against
            prev = now
            if r.actionType == "Substitution" and r.teamId == SPURS_ID:
                pending.append((r.personId, player_in(r.description)))
                pending_time = now
        swap()
    return stats

def mismatches(stats, spurs):
    bad = []
    for p in spurs.itertuples():
        if not p.minutes:
            continue
        m, sec = map(int, p.minutes.split(":"))
        mine = [v for k, v in stats.items() if p.personId in k]
        my_sec = sum(v[0] for v in mine)
        my_pm = sum(v[1] - v[2] for v in mine)
        if abs(my_sec - (m * 60 + sec)) > 2 or my_pm != p.plusMinusPoints:
            bad.append(f"{p.familyName} does not match box score")
    return bad

def build_game(game_id):
    pbp = fetch("pbp", playbyplayv3.PlayByPlayV3, game_id)
    box = fetch("box", boxscoretraditionalv3.BoxScoreTraditionalV3, game_id)
    spurs = box[box["teamId"] == SPURS_ID]
    names = dict(zip(spurs["familyName"], spurs["personId"]))
    roster = set(spurs["personId"])
    played = set(spurs.loc[spurs["minutes"] != "", "personId"])

    def player_in(desc):
        return names[desc.split("SUB: ")[1].split(" FOR ")[0]]

    made = pbp["actionType"] == "Made Shot"
    ft = (pbp["actionType"] == "Free Throw") & ~pbp["description"].str.startswith("MISS")
    points = pbp["shotValue"].where(made, 0) + ft.astype(int)
    ours = pbp["teamId"] == SPURS_ID
    pbp["pts_for"] = points.where(ours, 0)
    pbp["pts_against"] = points.where(~ours, 0)

    # possible starting fives for each period
    periods, options = [], []
    for period, rows in pbp.groupby("period"):
        on, came_in = set(), set()
        for r in rows.itertuples():
            if r.personId not in roster or "Technical" in str(r.subType):
                continue
            if r.personId not in came_in:
                on.add(r.personId)
            if r.actionType == "Substitution":
                came_in.add(player_in(r.description))
        missing = max(5 - len(on), 0)
        periods.append(period)
        options.append([on | set(c) for c in
                        combinations(sorted(played - on - came_in), missing)])

    # keep the combination that agrees with the box score
    best = None
    for choice in product(*options):
        stats = replay(pbp, dict(zip(periods, choice)), player_in)
        bad = mismatches(stats, spurs)
        if best is None or len(bad) < len(best[1]):
            best = (stats, bad)
        if not bad:
            break
    stats, problems = best
    if pbp["pts_for"].sum() != spurs["points"].sum():
        problems.append("Spurs total points do not match")
    if pbp["pts_against"].sum() != box.loc[box["teamId"] != SPURS_ID, "points"].sum():
        problems.append("Opponent total points do not match")

    last = dict(zip(spurs["personId"], spurs["familyName"]))
    out = pd.DataFrame([
        {"game_id": game_id,
         "lineup": ", ".join(sorted(last[p] for p in k)),
         "seconds": v[0], "pts_for": v[1], "pts_against": v[2]}
        for k, v in stats.items()
    ])
    return out, problems