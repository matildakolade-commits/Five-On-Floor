import re, time
import numpy as np
from itertools import combinations, product, islice
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import playbyplayv3, boxscoretraditionalv3
from nba_api.stats.static import teams as static_teams
import unicodedata

def norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip()

SPURS_ID = 1610612759
LIVE = {"Made Shot", "Missed Shot", "Rebound", "Turnover", "Foul", "Jump Ball"}
COLS = ["pts_for", "pts_against",
        "f_fga", "a_fga", "f_fta", "a_fta",
        "f_oreb", "a_oreb", "f_tov", "a_tov"]
DIFFS = {}
DATA = Path("data")
DATA.mkdir(exist_ok=True)

def fetch(kind, endpoint, game_id):
    path = DATA / f"{kind}_{game_id}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    for attempt in range(3):
        try:
            df = endpoint(game_id=game_id, timeout=60).get_data_frames()[0]
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    df.to_parquet(path)
    time.sleep(1)
    return df

def seconds_left(clock):
    m, s = re.match(r"PT(\d+)M([\d.]+)S", clock).groups()
    return int(m) * 60 + float(s)

def replay(pbp, starters, player_in, team_id):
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
            s = stats.setdefault(key, np.zeros(1 + len(COLS)))
            s[0] += prev - now
            s[1:] += [getattr(r, c) for c in COLS]
            prev = now
            if r.actionType == "Substitution" and r.teamId == team_id:
                pending.append((r.personId, player_in(r.description)))
                pending_time = now
        swap()
    return stats

def mismatches(stats, team_players):
    bad = []
    for p in team_players.itertuples():
        if not p.minutes:
            continue
        m, sec = map(int, p.minutes.split(":"))
        mine = [v for k, v in stats.items() if p.personId in k]
        my_sec = sum(v[0] for v in mine)
        my_pm = sum(v[1] - v[2] for v in mine)
        if abs(my_sec - (m * 60 + sec)) > 2 or my_pm != p.plusMinusPoints:
            bad.append(f"{p.familyName} does not match box score")
    return bad

def build_game(game_id, team_id=SPURS_ID):
    pbp = fetch("pbp", playbyplayv3.PlayByPlayV3, game_id)
    box = fetch("box", boxscoretraditionalv3.BoxScoreTraditionalV3, game_id)
    spurs = box[box["teamId"] == team_id]          # name kept for the "our team" rows
    nick = static_teams.find_team_name_by_id(team_id)["nickname"].lower()
    suffix = re.compile(r"\s+(Jr\.?|Sr\.?|II|III|IV|V)$")
    names, ambiguous, first_names = {}, set(), {}
    for p in spurs.itertuples():
        fam_full = norm(p.familyName)
        first = norm(p.firstName)
        fams = {fam_full, suffix.sub("", fam_full)}
        keys = set(fams)
        for fam in fams:
            for n in range(1, 5):
                keys.add(f"{first[:n]}. {fam}")
        for key in keys:
            if key in names and names[key] != p.personId:
                ambiguous.add(key)
            names[key] = p.personId
        first_names.setdefault(first, set()).add(p.personId)
    for key in ambiguous:
        del names[key]
    # first name only as a last resort, and never over a last-name match
    for first, ids in first_names.items():
        if len(ids) == 1 and first not in names and first not in ambiguous:
            names[first] = next(iter(ids))
    roster = set(spurs["personId"])
    played = set(spurs.loc[spurs["minutes"] != "", "personId"])
    def player_in(desc):
        return names[norm(desc.split("SUB: ")[1].split(" FOR ")[0])]

    # points from events (the running score column is unreliable)
    made = pbp["actionType"] == "Made Shot"
    ft = (pbp["actionType"] == "Free Throw") & ~pbp["description"].str.startswith("MISS")
    points = pbp["shotValue"].where(made, 0) + ft.astype(int)
    ours = pbp["teamId"] == team_id
    pbp["pts_for"] = points.where(ours, 0)
    pbp["pts_against"] = points.where(~ours, 0)

    # possession events
    desc = pbp["description"].fillna("")
    ours_ev = ours | ((pbp["teamId"] == 0) & desc.str.lower().str.startswith(nick))
    miss = (pbp["actionType"] == "Missed Shot") | (
        (pbp["actionType"] == "Free Throw") & ~ft)
    last_miss_ours = pd.Series(np.where(miss, ours, np.nan), index=pbp.index).ffill()
    reb = pbp["actionType"] == "Rebound"
    prev_desc = desc.shift().fillna("")
    dead_ball = prev_desc.str.startswith("MISS") & prev_desc.str.contains(
        r"Free Throw (?:1 of 2|1 of 3|2 of 3)")
    oreb = reb & ~dead_ball & (ours_ev.astype(float) == last_miss_ours)

    events = {
        "fga": (pbp["actionType"].isin(["Made Shot", "Missed Shot"]), ours),
        "fta": (pbp["actionType"] == "Free Throw", ours),
        "oreb": (oreb, ours_ev),
        "tov": (pbp["actionType"] == "Turnover", ours_ev),
    }
    for name, (mask, side) in events.items():
        pbp["f_" + name] = (mask & side).astype(int)
        pbp["a_" + name] = (mask & ~side).astype(int)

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
    for choice in islice(product(*options), 5000):
        stats = replay(pbp, dict(zip(periods, choice)), player_in, team_id)
        bad = mismatches(stats, spurs)
        if best is None or len(bad) < len(best[1]):
            best = (stats, bad)
        if not bad:
            break
    stats, problems = best

    mine = box[box["teamId"] == team_id]
    theirs = box[box["teamId"] != team_id]
    if pbp["pts_for"].sum() != mine["points"].sum():
        problems.append("team points do not match")
    if pbp["pts_against"].sum() != theirs["points"].sum():
        problems.append("opponent points do not match")

    diffs = {}
    for name, col in [("fga", "fieldGoalsAttempted"), ("fta", "freeThrowsAttempted"),
                      ("oreb", "reboundsOffensive"), ("tov", "turnovers")]:
        diffs["f_" + name] = int(pbp["f_" + name].sum() - mine[col].sum())
        diffs["a_" + name] = int(pbp["a_" + name].sum() - theirs[col].sum())
    DIFFS[f"{game_id}_{team_id}"] = diffs
    for k in ["f_fga", "a_fga", "f_fta", "a_fta"]:
        if diffs[k] != 0:
            problems.append(f"{k} off by {diffs[k]}")

    last = dict(zip(spurs["personId"], spurs["familyName"]))
    out = pd.DataFrame([
        {"game_id": game_id,
         "lineup": ", ".join(sorted(last[p] for p in k)),
         "ids": "-".join(str(p) for p in sorted(k)),
         "seconds": v[0], **dict(zip(COLS, v[1:]))}
        for k, v in stats.items()
    ])
    return out, problems