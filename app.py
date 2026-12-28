import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Five on the Floor", layout="wide")


@st.cache_data
def load():
    lu = pd.read_parquet("app_data/lineups.parquet")
    oo = pd.read_parquet("app_data/on_off.parquet")
    pe = pd.read_parquet("app_data/persistence.parquet")
    meta = json.load(open("app_data/meta.json"))
    return lu, oo, pe, meta


lu, oo, pe, meta = load()

st.title("Five on the Floor")
st.caption(
    "Which five-man groups outplay their opponents, and is it real or luck? "
    f"NBA 2026-27 regular season through {meta['through']}. "
    f"{meta['team_games']} team-games included (each checked against its box score); "
    f"{meta['excluded']} excluded."
)

teams = sorted(lu.team.unique())
team = st.sidebar.selectbox("Team", teams, index=teams.index("SAS") if "SAS" in teams else 0)

tab1, tab2, tab3 = st.tabs(["Lineups", "Player on/off", "Is it real?"])

with tab1:
    c1, c2 = st.columns(2)
    min_minutes = c1.slider("Minimum minutes together", 0, 150, 20)
    sort_label = c2.selectbox("Sort by", ["Shrunk net rating", "Net rating", "Minutes"])
    sort_col = {"Shrunk net rating": "net_shrunk", "Net rating": "net", "Minutes": "minutes"}[sort_label]
    t = lu[(lu.team == team) & (lu.minutes >= min_minutes)].sort_values(sort_col, ascending=False)
    st.write(f"{len(t)} lineups")
    st.dataframe(
        t[["lineup", "minutes", "poss", "net", "se", "net_shrunk"]],
        column_config={
            "lineup": "Lineup",
            "minutes": st.column_config.NumberColumn("Minutes", format="%.0f"),
            "poss": st.column_config.NumberColumn("Possessions", format="%.0f"),
            "net": st.column_config.NumberColumn("Net rating", format="%.1f"),
            "se": st.column_config.NumberColumn("± (1 SE)", format="%.1f"),
            "net_shrunk": st.column_config.NumberColumn(
                "Shrunk net", format="%.1f",
                help="Pulled toward the team average, more strongly for small samples. "
                     "Assumes true lineup differences are about 5 points per 100."),
        },
        hide_index=True,
    )
    st.caption("Net rating = points scored minus allowed per 100 possessions. "
               "Look at the minutes and the ± before the rating: small samples are mostly noise.")

with tab2:
    min_poss = st.slider("Minimum possessions on the floor", 100, 1500, 400, step=50)
    t = oo[(oo.team == team) & (oo.poss_on >= min_poss)].sort_values("on_off")
    if t.empty:
        st.info("No players meet that minimum. Lower it.")
    else:
        fig = px.bar(t, x="on_off", y="player", orientation="h", error_x="se",
                     hover_data=["min_on", "net_on", "net_off"],
                     labels={"on_off": "Team net rating, on minus off (per 100 possessions)",
                             "player": ""})
        fig.add_vline(x=0, line_dash="dot")
        fig.update_layout(height=max(300, 40 * len(t)))
        st.plotly_chart(fig)
    st.caption("Descriptive, not causal: a backup's 'off' minutes come with different teammates "
               "and opponents, and a backup center's bar largely reflects the starter resting. "
               "Whiskers show about one standard error.")

with tab3:
    st.write("Each team's games are split into odd and even. Do lineups that rated well "
             "in one half rate well in the other?")
    c1, c2, c3 = st.columns(3)
    scope = c1.radio("Compare", ["All teams", "Selected team only"], horizontal=True)
    m = c2.slider("Minimum possessions in each half", 10, 100, 40, step=5)
    adj = c3.checkbox("Remove each team's own level", value=False)
    base = pe if scope == "All teams" else pe[pe.team == team]
    d = base[(base.poss_h1 >= m) & (base.poss_h2 >= m)].copy()
    x, y = ("adj_h1", "adj_h2") if adj else ("net_h1", "net_h2")
    n = len(d)
    if n < 8:
        st.info(f"Only {n} lineups meet that minimum, too few to say anything. "
                "Lower the minimum or compare all teams.")
    else:
        r = float(np.clip(d[x].rank().corr(d[y].rank()), -0.999, 0.999))
        se = np.sqrt(1.06 / (n - 3))
        lo, hi = np.tanh(np.arctanh(r) - 1.96 * se), np.tanh(np.arctanh(r) + 1.96 * se)
        k1, k2, k3 = st.columns(3)
        k1.metric("Lineups compared", n)
        k2.metric("Rank correlation", f"{r:.2f}")
        k3.metric("95% range", f"{lo:.2f} to {hi:.2f}")
        d["size"] = d[["poss_h1", "poss_h2"]].min(axis=1)
        fig = px.scatter(d, x=x, y=y, size="size", hover_name="lineup", hover_data=["team"],
                         labels={x: "Net rating, first half", y: "Net rating, second half"})
        fig.add_hline(y=0, line_dash="dot")
        fig.add_vline(x=0, line_dash="dot")
        st.plotly_chart(fig)
        rows = []
        for mm in [20, 30, 40, 60]:
            s = base[(base.poss_h1 >= mm) & (base.poss_h2 >= mm)]
            if len(s) >= 8:
                rows.append({"Min possessions": mm, "Lineups": len(s),
                         "Rank correlation": round(s[x].rank().corr(s[y].rank()), 2)})
        st.write("The same test at every threshold:")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("A correlation near 0 means early ratings did not predict later ones (luck dominates). "
               "Above 0 means some lineups really do outperform. Try raising the minimum: "
               "the signal appears only among the most-used lineups.")

with st.expander("Method and limits"):
    st.markdown(
        "- Lineups are rebuilt from play-by-play and checked against each box score "
        "(minutes, plus-minus, points, shot and free-throw attempts). Games that fail are excluded.\n"
        "- Possessions = FGA + 0.44 × FTA − offensive rebounds + turnovers, averaged over both teams.\n"
        "- Error margins and 'shrunk' ratings use assumed values (points per possession spread of 1.2, "
        "real lineup spread of 5). They are estimates, not measurements.\n"
        "- On/off numbers describe what happened; they do not isolate a player's causal effect."
    )