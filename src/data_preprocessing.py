"""
data_preprocessing.py
=====================
Combine the Transfermarkt CSV datasets into one player-season dataset for
regression on market value (top-5 European leagues, seasons 2018/19-2025/26).

Inputs:  data/raw/<table>.csv  (project layout; legacy flat/nested layouts
         and .gz files are also accepted - see resolve_csv)
Outputs: data/processed/football_player_valuation.csv
             - one row per player x season x league
         reports/data_cleaning_report.md - cleaning log with counts from the run
         reports/feature_description.md  - feature definitions and sources

Design decisions (see data_cleaning_report.md for the numbers behind them)
---------------------------------------------------------------------------
1.  Grain: one row per (player_id, season, league).  Appearance statistics are
    aggregated per player-season-*league*, never pooled across competitions,
    so a mid-season cross-league transfer produces two rows instead of
    mixing unrelated competitions.
2.  League filter uses competition IDs verified against competitions.csv
    (GB1 Premier League, ES1 La Liga, L1 Bundesliga, IT1 Serie A, FR1 Ligue 1),
    never free-text matching.
3.  Season comes from games.csv (joined on game_id), NOT derived from the
    appearance date: the two disagree for 6,726 top-5 appearances, mostly the
    COVID-delayed July 2020 fixtures that still belong to 2019/20.
4.  Target: the FIRST valuation strictly AFTER the actual last match date of
    that league-season (max games.date), required within 365 days.  Predicting
    with a full season of stats is therefore leakage-free: every appearance,
    and every input feature, is dated before the valuation.
5.  Transfer history is frozen at season end (transfer_date <= season end),
    not at the valuation date: a substantial share of players move within
    90 days after season end, and a summer fee observed before the valuation would encode
    the target itself.
6.  Snapshot fields in players.csv (current market value, current club) are
    NOT used as features or for filtering - they describe the present, not
    the historical season.  players.csv only supplies name, date of birth,
    position and citizenship (assumed stable; see limitations in the report).

Re-running the script overwrites the three outputs.  Input CSVs are read-only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEASON_MIN = 2018  # games.season value; 2018 means the 2018/19 season
SEASON_MAX = 2025  # 2025 means 2025/26 (last complete season in the raw files)

# Verified against competitions.csv at runtime (competition_id ->
# (competition_code in competitions.csv, display name used in the output)).
TOP5_LEAGUES = {
    "GB1": ("premier-league", "Premier League"),
    "ES1": ("laliga", "La Liga"),
    "L1": ("bundesliga", "Bundesliga"),
    "IT1": ("serie-a", "Serie A"),
    "FR1": ("ligue-1", "Ligue 1"),
}
TOP5_IDS = list(TOP5_LEAGUES)

MAX_VALUATION_GAP_DAYS = 365   # target must be the first post-season valuation
AGE_MIN, AGE_MAX = 14, 50      # completed years at season end; outside = invalid

LEAGUE_ENCODING = {name: i for i, name in enumerate(sorted(v[1] for v in TOP5_LEAGUES.values()))}
POSITION_ENCODING = {"Attack": 0, "Defender": 1, "Goalkeeper": 2, "Midfield": 3}

FINAL_COLUMNS = [
    # player characteristics
    "player_id", "player_name", "age", "position", "nationality",
    "height_in_cm", "foot",
    # performance statistics (this league-season)
    "appearances", "minutes_played", "goals", "assists",
    "yellow_cards", "red_cards", "goals_per_90", "assists_per_90",
    # role in team from match lineups/events (step 4a; matched appearances only)
    "starts", "start_share", "sub_on_appearances", "full_90_starts",
    "minutes_per_start", "captain_appearances", "season_primary_position",
    "position_consistency_share", "times_substituted_off", "times_substituted_on",
    "injury_substitutions_off", "lineup_coverage_rate",
    "squad_lineup_games", "unused_bench_games", "availability_share",
    "days_since_last_appearance_at_season_end",
    "intl_major_tournament_goals_before_season_end",
    "intl_major_tournament_assists_before_season_end",
    # penalties / clean sheets derived from games+appearances+events
    "clean_sheet_appearances", "clean_sheet_share", "goals_conceded_in_appearances",
    "penalty_goals_season", "nonpenalty_goals_season",
    # injury history (extra updated injuries file, spells clipped to season window)
    "injury_spells_in_season", "injury_days_in_season", "injury_games_missed_in_season",
    "longest_injury_spell_days_in_season", "injury_days_last_365d",
    "days_since_last_injury_end", "career_injury_days_before_season",
    # career history in the top-5 leagues (strictly before this season, except tenure/trend)
    "prev_season_appearances", "prev_season_minutes", "prev_season_goals",
    "prev_season_assists", "prior_3_seasons_minutes", "minutes_trend_vs_prev_season",
    "top5_seasons_before_current", "club_tenure_seasons",
    # team context at season end + other competitions during the season window
    "club_league_position", "club_points", "club_goal_difference",
    "team_minutes_share", "team_goals_share", "club_squad_value_at_season_end",
    "other_competitions_appearances", "other_competitions_minutes",
    "other_competitions_goals", "other_competitions_assists",
    "european_competitions_minutes", "european_competitions_goals",
    "european_competitions_assists",
    "european_knockout_appearances", "european_knockout_minutes",
    "european_knockout_goals", "european_knockout_assists",
    "last_90d_appearances", "last_90d_minutes", "last_90d_goals", "last_90d_assists",
    # transfer history as of season end
    "previous_transfer_fee", "number_of_previous_transfers",
    "last_transfer_type", "is_on_loan_at_season_end", "n_loans_before_season_end",
    "cumulative_fees_paid_before_season_end", "value_at_last_transfer",
    "days_since_last_transfer_at_season_end",
    "contract_remaining_years", "contract_remaining_known",
    # valuation history strictly on/before season end (lagged features - no target leakage)
    "prev_market_value", "prev_market_value_months_ago", "value_change_12m_pct",
    "value_change_12m_log_ratio",
    "peak_market_value_to_date", "n_valuations_last_365d",
    # competition information
    "league", "season",
    # target
    "market_value",
    # audit / modelling extras (documented in feature_description.md)
    "valuation_date", "club_id", "club_name", "sub_position",
    "league_encoded", "position_encoded", "previous_transfer_fee_known",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def resolve_csv(base: Path, name: str) -> Path:
    """Find a dataset file.

    Project layout is ``data/raw/<name>.csv`` under the project root `base`.
    For backwards compatibility also accept a plain ``<name>.csv`` file, the
    old nested ``<name>.csv/<name>.csv`` download layout, and ``.gz`` copies
    (pandas reads .gz transparently).
    """
    candidates = [base / "data" / "raw" / f"{name}.csv",
                  base / "data" / "raw" / f"{name}.csv.gz",
                  base / f"{name}.csv", base / f"{name}.csv" / f"{name}.csv",
                  base / f"{name}.csv.gz"]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find {name}.csv* under {base}")


def season_label(season_start_year: int) -> str:
    """games.season 2018 -> '2018/19'."""
    return f"{season_start_year}/{(season_start_year + 1) % 100:02d}"


def completed_years(born: pd.Series, on: pd.Series) -> pd.Series:
    """Whole years of age on a given date (NaT-safe)."""
    years = on.dt.year - born.dt.year
    not_yet = (on.dt.month < born.dt.month) | (
        (on.dt.month == born.dt.month) & (on.dt.day < born.dt.day))
    return (years - not_yet.astype(int)).astype("Float64")


# --------------------------------------------------------------------------- #
# Step 1: verify the five competitions from competitions.csv metadata
# --------------------------------------------------------------------------- #
def verify_top5_competitions(base: Path) -> pd.DataFrame:
    comp = pd.read_csv(resolve_csv(base, "competitions"), low_memory=False)
    top5 = comp[comp["competition_id"].isin(TOP5_IDS)].copy()
    assert len(top5) == 5, f"Expected 5 top-5 competitions, found {len(top5)}"
    for _, row in top5.iterrows():
        expected_code = TOP5_LEAGUES[row["competition_id"]][0]
        assert row["competition_code"] == expected_code, row.to_dict()
        assert row["type"] == "domestic_league" and row["sub_type"] == "first_tier", row.to_dict()
    log(f"[competitions] Verified top-5 IDs: {sorted(TOP5_IDS)} "
        f"(codes: {sorted(top5.competition_code)})")
    return top5


def _add_history_features(grouped: pd.DataFrame, app5_all: pd.DataFrame) -> pd.DataFrame:
    """Prior top-5 career features from ALL top-5 appearances (incl. pre-2018).

    Previous-season stats are 0 when the player had no top-5 appearance that
    season (a true zero, verifiable from appearances.csv). Tenure counts the
    distinct top-5 seasons up to and including the current one in which the
    player appeared for his modal club, starting from the first season in file.
    """
    hist = (app5_all.groupby(["player_id", "season"], as_index=False)
            .agg(apps=("game_id", "size"), mins=("minutes_played", "sum"),
                 goals=("goals", "sum"), assists=("assists", "sum")))
    hist_by_player = {}
    for pid, g in hist.groupby("player_id"):
        hist_by_player[pid] = {r.season: (r.apps, r.mins, r.goals, r.assists)
                               for r in g.itertuples()}
    seasons_by_player = {pid: sorted(d) for pid, d in hist_by_player.items()}
    club_seasons_df = (app5_all.groupby(["player_id", "player_club_id", "season"])
                       .size().reset_index(name="n"))
    club_seasons = {key: sorted(g["season"])
                    for key, g in club_seasons_df.groupby(["player_id", "player_club_id"])}

    import bisect
    n = len(grouped)
    prev_apps = np.zeros(n, dtype=int); prev_mins = np.zeros(n, dtype=int)
    prev_goals = np.zeros(n, dtype=int); prev_assists = np.zeros(n, dtype=int)
    prior3 = np.zeros(n, dtype=int); seasons_before = np.zeros(n, dtype=int)
    tenure = np.zeros(n, dtype=int)
    for i, r in enumerate(grouped.itertuples()):
        by_season = hist_by_player.get(r.player_id, {})
        if (r.season - 1) in by_season:
            prev_apps[i], prev_mins[i], prev_goals[i], prev_assists[i] = by_season[r.season - 1]
        prior3[i] = sum(by_season[s][1] for s in (r.season - 3, r.season - 2, r.season - 1)
                        if s in by_season)
        seasons_before[i] = bisect.bisect_left(seasons_by_player.get(r.player_id, []), r.season)
        tenure[i] = bisect.bisect_right(club_seasons.get((r.player_id, r.club_id), []), r.season)
    out = grouped.copy()
    out["prev_season_appearances"] = prev_apps
    out["prev_season_minutes"] = prev_mins
    out["prev_season_goals"] = prev_goals
    out["prev_season_assists"] = prev_assists
    out["prior_3_seasons_minutes"] = prior3
    out["minutes_trend_vs_prev_season"] = out["minutes_played"] - prev_mins
    out["top5_seasons_before_current"] = seasons_before
    out["club_tenure_seasons"] = tenure
    return out


def _add_team_context(grouped: pd.DataFrame, app5: pd.DataFrame, games5: pd.DataFrame) -> pd.DataFrame:
    """Final league table for the modal club + player's share of club totals."""
    out = grouped.copy()
    # --- shares of club totals (segment-wise, then summed across clubs) ---
    club_totals = (app5.groupby(["season", "competition_id", "player_club_id"], as_index=False)
                   .agg(club_minutes=("minutes_played", "sum"), club_goals=("goals", "sum")))
    player_club = (app5.groupby(["player_id", "season", "competition_id", "player_club_id"], as_index=False)
                   .agg(p_minutes=("minutes_played", "sum"), p_goals=("goals", "sum")))
    shares = player_club.merge(club_totals, on=["season", "competition_id", "player_club_id"], how="left")
    shares["minutes_share"] = shares["p_minutes"] / shares["club_minutes"].replace(0, np.nan)
    shares["goals_share"] = np.where(shares["club_goals"] > 0,
                                     shares["p_goals"] / shares["club_goals"], 0.0)
    share_agg = (shares.groupby(["player_id", "season", "competition_id"], as_index=False)
                 .agg(team_minutes_share=("minutes_share", "sum"), team_goals_share=("goals_share", "sum")))
    out = out.merge(share_agg, on=["player_id", "season", "competition_id"], how="left")

    # --- final league table per competition-season (points, then GD, then GF) ---
    g = games5[games5["season"].between(SEASON_MIN, SEASON_MAX)].copy()
    for col in ["home_club_goals", "away_club_goals"]:
        g[col] = pd.to_numeric(g[col], errors="coerce").fillna(0).astype(int)
    home = pd.DataFrame({
        "competition_id": g["competition_id"], "season": g["season"], "club_id": g["home_club_id"],
        "gf": g["home_club_goals"], "ga": g["away_club_goals"],
        "pts": np.where(g["home_club_goals"] > g["away_club_goals"], 3,
                        np.where(g["home_club_goals"] == g["away_club_goals"], 1, 0)),
    })
    away = pd.DataFrame({
        "competition_id": g["competition_id"], "season": g["season"], "club_id": g["away_club_id"],
        "gf": g["away_club_goals"], "ga": g["home_club_goals"],
        "pts": np.where(g["away_club_goals"] > g["home_club_goals"], 3,
                        np.where(g["away_club_goals"] == g["home_club_goals"], 1, 0)),
    })
    table = (pd.concat([home, away]).groupby(["competition_id", "season", "club_id"], as_index=False)
             .agg(club_points=("pts", "sum"), club_goals_for=("gf", "sum"), club_goals_against=("ga", "sum")))
    table["club_goal_difference"] = table["club_goals_for"] - table["club_goals_against"]
    table = table.sort_values(["competition_id", "season", "club_points", "club_goal_difference",
                               "club_goals_for", "club_id"],
                              ascending=[True, True, False, False, False, True])
    table["club_league_position"] = (table.groupby(["competition_id", "season"]).cumcount() + 1)
    table = table.drop(columns=["club_goals_for", "club_goals_against"])
    out = out.merge(table, on=["competition_id", "season", "club_id"], how="left")
    return out


def _add_other_competition_features(grouped: pd.DataFrame, app_all: pd.DataFrame,
                                    base: Path, windows: pd.DataFrame,
                                    games_all: pd.DataFrame) -> pd.DataFrame:
    """Non-top-5 competition output during each league-season's date window.

    European club competitions are identified from competitions.csv metadata
    (sub_type starting 'uefa_', excluding national-team tournaments like EURO).
    """
    comp_meta = pd.read_csv(resolve_csv(base, "competitions"),
                            usecols=["competition_id", "sub_type", "type"], low_memory=False)
    european_ids = set(comp_meta[(comp_meta["sub_type"].fillna("").str.startswith("uefa_"))
                                 & (comp_meta["type"] != "national_team_competition")]["competition_id"])

    other = app_all[~app_all["competition_id"].isin(TOP5_IDS)].copy()
    other["date"] = pd.to_datetime(other["date"], errors="coerce")
    for col in ["goals", "assists", "minutes_played"]:
        other[col] = pd.to_numeric(other[col], errors="coerce").fillna(0).astype(int)
    other = other.dropna(subset=["date"]).sort_values("date")
    other_dates = other["date"].to_numpy()

    # Knockout-stage European games, defined from games.round: in the main
    # competitions (CL/EL/UCOL/USC) rounds containing final/semi/quarter/
    # last-16/intermediate-stage are knockout (incl. EL/UCOL/CL play-off round);
    # qualifying-only competitions (CLQ/ELQ/ECLQ) are never knockout.
    main_euro_ids = {"CL", "EL", "UCOL", "USC"} & european_ids
    _round = games_all["round"].fillna("").str.lower()
    _is_knockout_round = _round.str.contains(
        "final|semi-final|quarter-final|last 16|round of 16|intermediate stage", regex=True)
    knockout_game_ids = set(games_all.loc[
        games_all["competition_id"].isin(main_euro_ids) & _is_knockout_round, "game_id"])

    lookup = {}
    for w in windows.itertuples():
        lo = np.searchsorted(other_dates, np.datetime64(w.season_start_date), side="left")
        hi = np.searchsorted(other_dates, np.datetime64(w.season_end_date), side="right")
        window_apps = other.iloc[lo:hi]
        if window_apps.empty:
            continue
        agg = (window_apps.groupby("player_id")
               .agg(apps=("game_id", "size"), mins=("minutes_played", "sum"),
                    goals=("goals", "sum"), assists=("assists", "sum")))
        euro = (window_apps[window_apps["competition_id"].isin(european_ids)]
                .groupby("player_id")
                .agg(e_mins=("minutes_played", "sum"), e_goals=("goals", "sum"),
                     e_assists=("assists", "sum")))
        knockout = (window_apps[window_apps["game_id"].isin(knockout_game_ids)]
                    .groupby("player_id")
                    .agg(k_apps=("game_id", "size"), k_mins=("minutes_played", "sum"),
                         k_goals=("goals", "sum"), k_assists=("assists", "sum")))
        for pid, r in agg.iterrows():
            if pid in euro.index:
                e_mins, e_goals, e_assists = (int(euro.at[pid, "e_mins"]),
                                              int(euro.at[pid, "e_goals"]),
                                              int(euro.at[pid, "e_assists"]))
            else:
                e_mins = e_goals = e_assists = 0
            if pid in knockout.index:
                k_apps = int(knockout.at[pid, "k_apps"]); k_mins = int(knockout.at[pid, "k_mins"])
                k_goals = int(knockout.at[pid, "k_goals"]); k_assists = int(knockout.at[pid, "k_assists"])
            else:
                k_apps = k_mins = k_goals = k_assists = 0
            lookup[(pid, w.competition_id, w.season)] = (
                int(r.apps), int(r.mins), int(r.goals), int(r.assists),
                e_mins, e_goals, e_assists, k_apps, k_mins, k_goals, k_assists)

    cols = ["other_competitions_appearances", "other_competitions_minutes",
            "other_competitions_goals", "other_competitions_assists",
            "european_competitions_minutes", "european_competitions_goals",
            "european_competitions_assists",
            "european_knockout_appearances", "european_knockout_minutes",
            "european_knockout_goals", "european_knockout_assists"]
    arr = np.zeros((len(grouped), len(cols)), dtype=int)
    for i, r in enumerate(grouped.itertuples()):
        vals = lookup.get((r.player_id, r.competition_id, r.season))
        if vals is not None:
            arr[i] = vals
    out = grouped.copy()
    for j, col in enumerate(cols):
        out[col] = arr[:, j]
    return out


def _add_recent_form_features(grouped: pd.DataFrame, app_all: pd.DataFrame) -> pd.DataFrame:
    """Output in the final 90 days before season end (all competitions).

    Captures end-of-season trajectory (spring surge / late fade) that
    full-season aggregates dilute. Window is (season_end - 90d, season_end].
    """
    apps = app_all.copy()
    apps["date"] = pd.to_datetime(apps["date"], errors="coerce")
    for col in ["goals", "assists", "minutes_played"]:
        apps[col] = pd.to_numeric(apps[col], errors="coerce").fillna(0).astype(int)
    apps = apps.dropna(subset=["date"]).sort_values("date")
    dates = apps["date"].to_numpy()

    lookup = {}
    unique_windows = (grouped[["competition_id", "season", "season_end_date"]]
                      .drop_duplicates())
    for w in unique_windows.itertuples():
        end = np.datetime64(w.season_end_date)
        lo = np.searchsorted(dates, end - np.timedelta64(90, "D"), side="right")
        hi = np.searchsorted(dates, end, side="right")
        window_apps = apps.iloc[lo:hi]
        if window_apps.empty:
            continue
        agg = (window_apps.groupby("player_id")
               .agg(l_apps=("game_id", "size"), l_mins=("minutes_played", "sum"),
                    l_goals=("goals", "sum"), l_assists=("assists", "sum")))
        for pid, r in agg.iterrows():
            lookup[(pid, w.competition_id, w.season)] = (
                int(r.l_apps), int(r.l_mins), int(r.l_goals), int(r.l_assists))

    cols = ["last_90d_appearances", "last_90d_minutes", "last_90d_goals", "last_90d_assists"]
    arr = np.zeros((len(grouped), len(cols)), dtype=int)
    for i, r in enumerate(grouped.itertuples()):
        vals = lookup.get((r.player_id, r.competition_id, r.season))
        if vals is not None:
            arr[i] = vals
    out = grouped.copy()
    for j, col in enumerate(cols):
        out[col] = arr[:, j]
    return out


def _add_club_squad_value(grouped: pd.DataFrame, base: Path, app5: pd.DataFrame) -> pd.DataFrame:
    """Sum of roster players' latest valuations on/before season end, per club.

    Roster = distinct players who appeared for the club in that league-season.
    Each player's value is his last valuation dated <= that league-season's end
    (any club recorded on it - usually his current club; January signings may
    carry their previous club's valuation date, which is still their value).
    """
    val = pd.read_csv(resolve_csv(base, "player_valuations"),
                      usecols=["player_id", "date", "market_value_in_eur"], low_memory=False)
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val["market_value_in_eur"] = pd.to_numeric(val["market_value_in_eur"], errors="coerce")
    val = val.dropna(subset=["date"]).loc[val["market_value_in_eur"] > 0].sort_values(["player_id", "date"])
    arrays = {pid: (g["date"].to_numpy(), g["market_value_in_eur"].to_numpy(dtype=float))
              for pid, g in val.groupby("player_id")}

    end_by_key = {(r.competition_id, r.season): r.season_end_date
                  for r in grouped[["competition_id", "season", "season_end_date"]]
                  .drop_duplicates().itertuples()}
    roster = (app5[["player_id", "season", "competition_id", "player_club_id"]]
              .drop_duplicates().copy())
    roster["season_end_date"] = [end_by_key[(c, s)] for c, s in
                                 zip(roster["competition_id"], roster["season"])]
    values = np.zeros(len(roster), dtype=float)
    for i, r in enumerate(roster.itertuples()):
        arr = arrays.get(r.player_id)
        if arr is None:
            continue
        dates, vals = arr
        j = int(np.searchsorted(dates, np.datetime64(r.season_end_date), side="right")) - 1
        if j >= 0:
            values[i] = vals[j]
    roster["value"] = values
    squad = (roster.groupby(["season", "competition_id", "player_club_id"], as_index=False)["value"]
             .sum().rename(columns={"player_club_id": "club_id", "value": "club_squad_value_at_season_end"}))
    out = grouped.merge(squad, on=["season", "competition_id", "club_id"], how="left")
    out["club_squad_value_at_season_end"] = out["club_squad_value_at_season_end"].fillna(0.0)
    return out


def _add_lineup_role_features(grouped: pd.DataFrame, app5: pd.DataFrame, base: Path,
                              games5: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Role features from game_lineups.csv + game_events.csv (step 4a).

    Appearances are joined to lineups on (game_id, player_id): a matched row
    with type='starting_lineup' is a start, type='substitutes' is a sub-on
    appearance (bench players who never entered have no appearance row, so
    they are correctly excluded). Unmatched appearances (lineup file covers
    99.7% of top-5 appearances 2018-2025; 97.4% in 2018) are counted in
    `lineup_coverage_rate` and simply do not contribute to start counts.

    Substitutions from game_events: player_id is substituted OFF, player_in_id
    comes ON; description ', Injury' marks an injury-forced substitution.
    All source games are inside the league-season window, hence every event
    predates the season-end cutoff by construction.
    """
    window_game_ids = set(app5["game_id"].unique())
    stats["games_top5_window"] = int(len(window_game_ids))

    lineups = pd.read_csv(resolve_csv(base, "game_lineups"),
                          usecols=["game_id", "player_id", "club_id", "type",
                                   "position", "team_captain"],
                          low_memory=False)
    lineups5 = lineups[lineups["game_id"].isin(window_game_ids)].copy()
    stats["games_with_lineup_top5"] = int(lineups5["game_id"].nunique())

    matched = app5.merge(lineups5, on=["game_id", "player_id"], how="left",
                         suffixes=("", "_lineup"), indicator=True)
    stats["appearances_lineup_match_rate"] = float((matched["_merge"] == "both").mean())
    both = matched[matched["_merge"] == "both"]
    stats["lineup_club_mismatch_rows"] = int((both["player_club_id"] != both["club_id"]).sum())
    matched = matched.drop(columns=["_merge"])

    is_start = matched["type"] == "starting_lineup"
    is_matched = matched["type"].notna()
    agg = (matched.assign(
        _start=is_start.astype(int),
        _sub_on=(matched["type"] == "substitutes").astype(int),
        _full90=(is_start & (matched["minutes_played"] == 90)).astype(int),
        _captain=matched["team_captain"].fillna(0).astype(int),
        _matched=is_matched.astype(int),
    ).groupby(["player_id", "season", "competition_id"], as_index=False)
        .agg(starts=("_start", "sum"), sub_on_appearances=("_sub_on", "sum"),
             full_90_starts=("_full90", "sum"), captain_appearances=("_captain", "sum"),
             _matched_apps=("_matched", "sum")))

    # Modal played position this season (among matched appearances) + its share.
    pos_counts = (both.groupby(["player_id", "season", "competition_id", "position"])
                  .size().rename("n").reset_index()
                  .sort_values(["player_id", "season", "competition_id", "n", "position"],
                               ascending=[True, True, True, False, True]))
    modal_pos = (pos_counts.drop_duplicates(["player_id", "season", "competition_id"])
                 .rename(columns={"position": "season_primary_position", "n": "_modal_n"}))
    agg = agg.merge(modal_pos, on=["player_id", "season", "competition_id"], how="left")
    agg["position_consistency_share"] = np.where(
        agg["_matched_apps"] > 0, agg["_modal_n"] / agg["_matched_apps"], np.nan)
    agg = agg.drop(columns=["_matched_apps", "_modal_n"])

    # Substitution events for the same games.
    events = pd.read_csv(resolve_csv(base, "game_events"),
                         usecols=["game_id", "type", "player_id", "player_in_id", "description"],
                         low_memory=False)
    subs = events[(events["game_id"].isin(window_game_ids)) & (events["type"] == "Substitutions")].copy()
    subs = subs.merge(games5[["game_id", "season", "competition_id"]].drop_duplicates(),
                      on="game_id", how="left")
    off_agg = (subs.groupby(["player_id", "season", "competition_id"], as_index=False)
               .agg(times_substituted_off=("game_id", "size")))
    injury_agg = (subs[subs["description"].fillna("").str.contains("Injury")]
                  .groupby(["player_id", "season", "competition_id"], as_index=False)
                  .agg(injury_substitutions_off=("game_id", "size")))
    on_frame = subs.dropna(subset=["player_in_id"]).copy()
    on_frame["player_id"] = on_frame["player_in_id"].astype(int)
    on_agg = (on_frame.groupby(["player_id", "season", "competition_id"], as_index=False)
              .agg(times_substituted_on=("game_id", "size")))

    out = grouped.copy()
    for extra in (agg, off_agg, injury_agg, on_agg):
        out = out.merge(extra, on=["player_id", "season", "competition_id"], how="left")
    for col in ["starts", "sub_on_appearances", "full_90_starts", "captain_appearances",
                "times_substituted_off", "times_substituted_on", "injury_substitutions_off"]:
        out[col] = out[col].fillna(0).astype(int)
    # Coverage = matched appearances / total appearances in the group.
    coverage = (matched.groupby(["player_id", "season", "competition_id"])["type"]
                .apply(lambda s: s.notna().mean()).rename("lineup_coverage_rate").reset_index())
    out = out.merge(coverage, on=["player_id", "season", "competition_id"], how="left")
    out["start_share"] = out["starts"] / out["appearances"]
    out["minutes_per_start"] = np.where(out["starts"] > 0,
                                        out["minutes_played"] / out["starts"], 0.0)
    assert (out["starts"] + out["sub_on_appearances"] <= out["appearances"]).all()

    # --- Availability / squad inclusion (step 4, feasible part) ---
    # Squad games = distinct league games where the player was in the matchday
    # lineup (started OR named on the bench), whether or not he entered.
    # Unused bench games = named substitute but no appearance row that game.
    # NOTE: missing from the squad is *not* labelled injury - it also covers
    # rotation/coach decisions, which these files cannot distinguish.
    game_map = games5[["game_id", "season", "competition_id"]].drop_duplicates()
    squads = lineups5.merge(game_map, on="game_id", how="inner")
    squad_agg = (squads.groupby(["player_id", "season", "competition_id"], as_index=False)
                 .agg(squad_lineup_games=("game_id", "nunique")))
    played_keys = set(zip(app5["game_id"], app5["player_id"]))
    bench = squads[squads["type"] == "substitutes"].copy()
    bench["played"] = [(g, p) in played_keys for g, p in zip(bench["game_id"], bench["player_id"])]
    unused_agg = (bench[~bench["played"]]
                  .groupby(["player_id", "season", "competition_id"], as_index=False)
                  .agg(unused_bench_games=("game_id", "nunique")))
    # Denominator: league games played by the modal club that season.
    club_games = (pd.concat([games5.rename(columns={"home_club_id": "club_id"})[["competition_id", "season", "club_id"]],
                             games5.rename(columns={"away_club_id": "club_id"})[["competition_id", "season", "club_id"]]])
                  .groupby(["competition_id", "season", "club_id"], as_index=False)
                  .size().rename(columns={"size": "club_league_games"}))
    club_games = club_games[club_games["season"].between(SEASON_MIN, SEASON_MAX)]
    out = out.merge(squad_agg, on=["player_id", "season", "competition_id"], how="left")
    out = out.merge(unused_agg, on=["player_id", "season", "competition_id"], how="left")
    out = out.merge(club_games, on=["competition_id", "season", "club_id"], how="left")
    out["squad_lineup_games"] = out["squad_lineup_games"].fillna(0).astype(int)
    out["unused_bench_games"] = out["unused_bench_games"].fillna(0).astype(int)
    out["availability_share"] = (out["squad_lineup_games"] / out["club_league_games"]
                                 .replace(0, np.nan)).clip(upper=1.0)
    out["days_since_last_appearance_at_season_end"] = (
        out["season_end_date"] - out["last_appearance_date"]).dt.days.astype(int)
    out = out.drop(columns=["club_league_games"])
    return out


def _add_international_tournament_goals(grouped: pd.DataFrame, base: Path) -> pd.DataFrame:
    """Major-tournament international goals/assists on/before season end.

    Deliberately NOT caps: historical caps cannot be reconstructed from the
    available files (national lineups in game_lineups.csv cover only
    Jan 2024-Jun 2026, national rows in appearances.csv only Dec 2025+, and
    games.csv lists only finals tournaments - WC/EURO/Copa/AFCON/Asian Cup).
    Goals/assists in those finals tournaments ARE complete in game_events, so
    only narrowly-defined tournament output is counted, dated <= season end.
    """
    comp_meta = pd.read_csv(resolve_csv(base, "competitions"),
                            usecols=["competition_id", "type"], low_memory=False)
    national_ids = set(comp_meta.loc[comp_meta["type"] == "national_team_competition", "competition_id"])
    games = pd.read_csv(resolve_csv(base, "games"), usecols=["game_id", "competition_id"],
                        low_memory=False)
    national_game_ids = set(games.loc[games["competition_id"].isin(national_ids), "game_id"])

    events = pd.read_csv(resolve_csv(base, "game_events"),
                         usecols=["game_id", "date", "type", "player_id", "player_assist_id"],
                         low_memory=False)
    goals = events[(events["game_id"].isin(national_game_ids)) & (events["type"] == "Goals")].copy()
    goals["date"] = pd.to_datetime(goals["date"], errors="coerce")
    goals = goals.dropna(subset=["date"]).sort_values("date")
    goal_dates = {pid: g["date"].to_numpy() for pid, g in goals.groupby("player_id")}
    assist_dates = {pid: g["date"].to_numpy() for pid, g in
                    goals.dropna(subset=["player_assist_id"]).groupby("player_assist_id")}

    n = len(grouped)
    goal_counts = np.zeros(n, dtype=int)
    assist_counts = np.zeros(n, dtype=int)
    for i, r in enumerate(grouped.itertuples()):
        cutoff = np.datetime64(r.season_end_date)
        arr = goal_dates.get(r.player_id)
        if arr is not None:
            goal_counts[i] = int(np.searchsorted(arr, cutoff, side="right"))
        arr_a = assist_dates.get(r.player_id)
        if arr_a is not None:
            assist_counts[i] = int(np.searchsorted(arr_a, cutoff, side="right"))
    out = grouped.copy()
    out["intl_major_tournament_goals_before_season_end"] = goal_counts
    out["intl_major_tournament_assists_before_season_end"] = assist_counts
    return out


def _resolve_extra(base: Path, *parts: str):
    """Find an extra-dataset file in data/raw (canonical layout), falling back
    to the legacy transfermarkt/<table>/<file> side-folder layout."""
    candidates = [base / "data" / "raw" / parts[-1],
                  base / "transfermarkt" / Path(*parts)]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _add_penalty_clean_sheet_features(grouped: pd.DataFrame, app5: pd.DataFrame,
                                      games5: pd.DataFrame, base: Path) -> pd.DataFrame:
    """Clean sheets / goals conceded (from games scores) and penalty goals (events).

    Clean sheet = appearance in a match his club conceded 0 (any minutes).
    Penalty goals = Goals events whose description contains 'penalt'.
    Derived solely from main files, so complete through 2025/26 - unlike
    player_performances.csv in the extra folder, a Sep-2025 vintage whose
    2025/26 rows are partial-season snapshots.
    """
    out = grouped.copy()
    scored = app5.merge(games5[["game_id", "competition_id", "home_club_id", "away_club_id",
                                "home_club_goals", "away_club_goals"]],
                        on=["game_id", "competition_id"], how="left")
    scored["conceded"] = np.where(scored["player_club_id"] == scored["home_club_id"],
                                  scored["away_club_goals"], scored["home_club_goals"])
    cs_agg = (scored.groupby(["player_id", "season", "competition_id"], as_index=False)
              .agg(clean_sheet_appearances=("conceded", lambda s: int((s == 0).sum())),
                   goals_conceded_in_appearances=("conceded", "sum")))
    out = out.merge(cs_agg, on=["player_id", "season", "competition_id"], how="left")
    out["clean_sheet_appearances"] = out["clean_sheet_appearances"].fillna(0).astype(int)
    out["goals_conceded_in_appearances"] = out["goals_conceded_in_appearances"].fillna(0).astype(int)
    out["clean_sheet_share"] = out["clean_sheet_appearances"] / out["appearances"]

    events = pd.read_csv(resolve_csv(base, "game_events"),
                         usecols=["game_id", "type", "player_id", "description"], low_memory=False)
    pens = events[(events["type"] == "Goals")
                  & events["description"].fillna("").str.lower().str.contains("penalt")
                  & events["game_id"].isin(set(app5["game_id"]))].copy()
    pens = pens.merge(games5[["game_id", "season", "competition_id"]].drop_duplicates(),
                      on="game_id", how="left")
    pen_agg = (pens.groupby(["player_id", "season", "competition_id"], as_index=False)
               .size().rename(columns={"size": "penalty_goals_season"}))
    out = out.merge(pen_agg, on=["player_id", "season", "competition_id"], how="left")
    out["penalty_goals_season"] = out["penalty_goals_season"].fillna(0).astype(int)
    out["nonpenalty_goals_season"] = (out["goals"] - out["penalty_goals_season"]).clip(lower=0)
    return out


def _add_injury_features(grouped: pd.DataFrame, base: Path, stats: dict) -> pd.DataFrame:
    """Injury history from data/raw/player_injuries_updated_20260929.csv.

    Spells are clipped to the relevant windows (inclusive day counts, matching
    the source's days_missed). Players absent from the file get 0 spells/days
    (no recorded spell) and NaN days-since-last-injury. If the file is missing
    entirely, counts are 0 and days-since is NaN - the pipeline stays runnable
    on the core seven tables, with stats recording the degradation.
    """
    cols = ["injury_spells_in_season", "injury_days_in_season", "injury_games_missed_in_season",
            "longest_injury_spell_days_in_season", "injury_days_last_365d",
            "days_since_last_injury_end", "career_injury_days_before_season"]
    out = grouped.copy()
    n = len(out)
    spells_n = np.zeros(n, dtype=int); days_season = np.zeros(n, dtype=int)
    games_missed = np.zeros(n, dtype=int); longest = np.zeros(n, dtype=int)
    days_365 = np.zeros(n, dtype=int); since_last = np.full(n, np.nan); career_before = np.zeros(n, dtype=int)

    path = (_resolve_extra(base, "player_injuries", "player_injuries_updated_20260929.csv")
            or _resolve_extra(base, "player_injuries", "player_injuries.csv"))
    if path is None:
        stats["injury_file_found"] = 0
        log("[injuries] WARNING: no player_injuries file found - injury features are 0/NaN")
    else:
        stats["injury_file_found"] = 1
        inj = pd.read_csv(path, usecols=["player_id", "from_date", "end_date",
                                         "days_missed", "games_missed"], low_memory=False)
        inj["from_date"] = pd.to_datetime(inj["from_date"], errors="coerce")
        inj["end_date"] = pd.to_datetime(inj["end_date"], errors="coerce")
        inj = inj.dropna(subset=["from_date", "end_date"]).sort_values(["player_id", "from_date"])
        stats["injury_spells_in_file"] = int(len(inj))
        stats["injury_players_in_file"] = int(inj["player_id"].nunique())
        arrays = {}
        for pid, g in inj.groupby("player_id"):
            arrays[pid] = (g["from_date"].to_numpy(), g["end_date"].to_numpy(),
                           g["days_missed"].fillna(0).to_numpy(dtype=float),
                           g["games_missed"].fillna(0).to_numpy(dtype=float))

        def overlap_days(starts, ends, lo, hi):
            """Inclusive overlap days of each spell with [lo, hi] (arrays)."""
            o_start = np.maximum(starts, np.datetime64(lo))
            o_end = np.minimum(ends, np.datetime64(hi))
            return np.maximum((o_end - o_start).astype("timedelta64[D]").astype(int) + 1, 0)

        def union_days(starts, ends, lo, hi):
            """Unique calendar days covered by spells within [lo, hi] (merged intervals).

            Spells can overlap (e.g. flu recorded during an injury spell), so
            summing per-spell overlaps would double-count - merge first.
            Input arrays must be sorted by start (they are, by from_date).
            """
            if len(starts) == 0:
                return 0, 0
            ov = overlap_days(starts, ends, lo, hi)
            keep = ov > 0
            if not keep.any():
                return 0, 0
            clipped_s = np.maximum(starts[keep], np.datetime64(lo))
            clipped_e = np.minimum(ends[keep], np.datetime64(hi))
            total = 0
            cur_s, cur_e = clipped_s[0], clipped_e[0]
            longest = 0
            for s_, e_ in zip(clipped_s[1:], clipped_e[1:]):
                if s_ <= cur_e + np.timedelta64(1, "D"):
                    if e_ > cur_e:
                        cur_e = e_
                else:
                    span = (pd.Timestamp(cur_e) - pd.Timestamp(cur_s)).days + 1
                    total += span; longest = max(longest, span)
                    cur_s, cur_e = s_, e_
            span = (pd.Timestamp(cur_e) - pd.Timestamp(cur_s)).days + 1
            total += span; longest = max(longest, span)
            return total, longest

        for i, r in enumerate(out.itertuples()):
            arr = arrays.get(r.player_id)
            if arr is None:
                continue
            starts, ends, _days, gmissed = arr
            s_start, s_end = r.season_start_date, r.season_end_date
            in_window = (starts <= np.datetime64(s_end)) & (ends >= np.datetime64(s_start))
            spells_n[i] = int(in_window.sum())
            if in_window.any():
                days_season[i], longest[i] = union_days(starts[in_window], ends[in_window],
                                                        s_start, s_end)
                started = in_window & (starts >= np.datetime64(s_start))
                games_missed[i] = int(gmissed[started].sum())
            lo365 = s_end - pd.Timedelta(days=365)
            days_365[i], _ = union_days(starts, ends, lo365, s_end)
            before = ends < np.datetime64(s_start)
            if before.any():
                career_before[i], _ = union_days(starts[before], ends[before],
                                                 pd.Timestamp("1970-01-01"),
                                                 s_start - pd.Timedelta(days=1))
            started_by_end = starts <= np.datetime64(s_end)
            if started_by_end.any():
                if (ends[started_by_end] > np.datetime64(s_end)).any():
                    since_last[i] = 0.0  # spell ongoing at season end
                else:
                    last_end = pd.Timestamp(ends[started_by_end].max())
                    since_last[i] = float((s_end - last_end).days)
    out["injury_spells_in_season"] = spells_n
    out["injury_days_in_season"] = days_season
    out["injury_games_missed_in_season"] = games_missed
    out["longest_injury_spell_days_in_season"] = longest
    out["injury_days_last_365d"] = days_365
    out["days_since_last_injury_end"] = since_last
    out["career_injury_days_before_season"] = career_before
    return out


def _add_transfer_enrichment_features(grouped: pd.DataFrame, base: Path, stats: dict) -> pd.DataFrame:
    """Transfer-type enrichment from data/raw/transfer_history.csv.

    The main transfers.csv carries no type; this file distinguishes Transfer /
    Loan / Return from loan / Draft and gives value_at_transfer. Fees of 0 in
    this file conflate free transfers with undisclosed fees (no missing fees).
    All lookups are strictly on/before season end.
    """
    out = grouped.copy()
    n = len(out)
    last_type = np.array(["none"] * n, dtype=object)
    on_loan = np.zeros(n, dtype=int); n_loans = np.zeros(n, dtype=int)
    cum_fees = np.zeros(n, dtype=float); value_at_last = np.full(n, np.nan)
    days_since = np.full(n, np.nan)

    path = _resolve_extra(base, "transfer_history", "transfer_history.csv")
    if path is None:
        stats["transfer_history_file_found"] = 0
        log("[transfer_history] WARNING: file not found - enrichment features are defaults")
    else:
        stats["transfer_history_file_found"] = 1
        th = pd.read_csv(path, usecols=["player_id", "transfer_date", "transfer_type",
                                        "value_at_transfer", "transfer_fee"], low_memory=False)
        th["transfer_date"] = pd.to_datetime(th["transfer_date"], errors="coerce")
        th = th.dropna(subset=["transfer_date"]).sort_values(["player_id", "transfer_date"])
        th = th[th["player_id"].isin(set(out["player_id"]))]
        arrays = {}
        for pid, g in th.groupby("player_id"):
            arrays[pid] = (g["transfer_date"].to_numpy(), g["transfer_type"].astype(str).to_numpy(),
                           g["transfer_fee"].fillna(0).to_numpy(dtype=float),
                           g["value_at_transfer"].fillna(0).to_numpy(dtype=float))
        for i, r in enumerate(out.itertuples()):
            arr = arrays.get(r.player_id)
            if arr is None:
                continue
            dates, types, fees, values = arr
            j = int(np.searchsorted(dates, np.datetime64(r.season_end_date), side="right")) - 1
            if j < 0:
                continue
            last_type[i] = types[j]
            on_loan[i] = int(types[j] == "Loan")
            n_loans[i] = int((types[:j + 1] == "Loan").sum())
            cum_fees[i] = float(fees[:j + 1][types[:j + 1] == "Transfer"].sum())
            value_at_last[i] = float(values[j])
            days_since[i] = float((r.season_end_date - pd.Timestamp(dates[j])).days)
    out["last_transfer_type"] = last_type
    out["is_on_loan_at_season_end"] = on_loan
    out["n_loans_before_season_end"] = n_loans
    out["cumulative_fees_paid_before_season_end"] = cum_fees
    out["value_at_last_transfer"] = value_at_last
    out["days_since_last_transfer_at_season_end"] = days_since
    return out


def _add_contract_features(grouped: pd.DataFrame, base: Path, stats: dict) -> pd.DataFrame:
    """Estimated remaining contract years at season end (subset only).

    player_profiles.csv is a ~Sep-2025 snapshot: it gives the CURRENT club,
    current contract expiry and last extension date. That expiry only becomes
    a legitimate as-of-season-end feature when the modal club that season IS
    the snapshot club, the player had joined by season end, and season end is
    on/after the last extension (or the join date if never extended) - i.e.
    the snapshot deal is the deal that was in force then. Otherwise NaN with
    contract_remaining_known=0. Coverage is therefore concentrated in recent
    seasons (~80% of 2025/26 rows, ~20% overall) - see cleaning report.
    """
    out = grouped.copy()
    n = len(out)
    remaining = np.full(n, np.nan)
    known = np.zeros(n, dtype=int)
    path = _resolve_extra(base, "player_profiles", "player_profiles.csv")
    if path is None:
        stats["profiles_file_found"] = 0
        log("[profiles] WARNING: player_profiles.csv not found - contract features are NaN/0")
    else:
        stats["profiles_file_found"] = 1
        prof = pd.read_csv(path, usecols=["player_id", "current_club_id", "joined",
                                          "contract_expires", "date_of_last_contract_extension"],
                           low_memory=False)
        for col in ["joined", "contract_expires", "date_of_last_contract_extension"]:
            prof[col] = pd.to_datetime(prof[col], errors="coerce")
        prof_by_pid = {r.player_id: r for r in
                       prof.drop_duplicates("player_id").itertuples()}
        for i, r in enumerate(out.itertuples()):
            p = prof_by_pid.get(r.player_id)
            if p is None:
                continue
            if pd.isna(p.joined) or pd.isna(p.contract_expires):
                continue
            if p.current_club_id != r.club_id:
                continue
            effective_start = p.date_of_last_contract_extension
            if pd.isna(effective_start):
                effective_start = p.joined
            if r.season_end_date < effective_start or r.season_end_date > p.contract_expires:
                continue
            remaining[i] = (p.contract_expires - r.season_end_date).days / 365.25
            known[i] = 1
    out["contract_remaining_years"] = remaining
    out["contract_remaining_known"] = known
    stats["contract_remaining_known_rows_grouped"] = int(known.sum())
    return out


# --------------------------------------------------------------------------- #
# Step 2: games -> season windows; appearances -> player-season-league totals
# --------------------------------------------------------------------------- #
def build_player_season_stats(base: Path, stats: dict) -> pd.DataFrame:
    games = pd.read_csv(resolve_csv(base, "games"),
                        usecols=["game_id", "competition_id", "season", "date", "round",
                                 "home_club_id", "away_club_id",
                                 "home_club_goals", "away_club_goals"],
                        low_memory=False)
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    games5 = games[games["competition_id"].isin(TOP5_IDS)].copy()
    stats["games_raw"] = len(games)
    stats["games_top5"] = len(games5)

    # Actual first/last match date of every league-season.  Using the real last
    # match date (not 30 June) matters for 2019/20, which ended in June-August
    # 2020 because of COVID, and for Ligue 1 2019/20, abandoned on 8 Mar 2020.
    windows = (games5[games5["season"].between(SEASON_MIN, SEASON_MAX)]
               .groupby(["competition_id", "season"])["date"]
               .agg(season_start_date="min", season_end_date="max")
               .reset_index())
    expected_windows = (SEASON_MAX - SEASON_MIN + 1) * len(TOP5_IDS)
    assert len(windows) == expected_windows, \
        f"Expected {expected_windows} league-seasons, got {len(windows)}"

    app = pd.read_csv(
        resolve_csv(base, "appearances"),
        usecols=["appearance_id", "game_id", "player_id", "player_club_id", "date",
                 "competition_id", "yellow_cards", "red_cards", "goals",
                 "assists", "minutes_played"],
        low_memory=False)
    stats["appearances_raw"] = len(app)
    app = app.drop_duplicates()                                   # exact duplicates
    app = app.drop_duplicates(subset=["appearance_id"], keep="first")
    stats["appearances_after_dedup"] = len(app)

    # Appearances carries its own competition_id; filter on it, then attach the
    # season from games.csv.  The join is also a consistency check.
    app5 = app[app["competition_id"].isin(TOP5_IDS)].copy()
    app5 = app5.merge(games5[["game_id", "competition_id", "season"]]
                      .rename(columns={"competition_id": "games_competition_id"}),
                      on="game_id", how="left", indicator=True)
    stats["appearances_no_game_match"] = int((app5["_merge"] == "left_only").sum())
    stats["appearances_competition_mismatch"] = int(
        (app5["competition_id"] != app5["games_competition_id"]).sum())
    app5 = app5[app5["_merge"] == "both"]
    app5 = app5.drop(columns=["_merge", "games_competition_id"])
    stats["appearances_top5"] = len(app5)

    # Convert types on ALL top-5 seasons first: career-history features need
    # pre-window seasons (e.g. 2017/18 for a 2018/19 row's previous season).
    app5["date"] = pd.to_datetime(app5["date"], errors="coerce")
    for col in ["yellow_cards", "red_cards", "goals", "assists", "minutes_played"]:
        app5[col] = pd.to_numeric(app5[col], errors="coerce").fillna(0).astype(int)
    app5_all = app5.copy()
    app5 = app5[app5["season"].between(SEASON_MIN, SEASON_MAX)].copy()
    stats["appearances_in_season_window"] = len(app5)

    grouped = app5.groupby(["player_id", "season", "competition_id"], as_index=False).agg(
        appearances=("game_id", "size"),
        minutes_played=("minutes_played", "sum"),
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        yellow_cards=("yellow_cards", "sum"),
        red_cards=("red_cards", "sum"),
        last_appearance_date=("date", "max"),
    )
    stats["player_season_league_groups"] = len(grouped)

    # Modal club (most appearances) within the league-season, for club context.
    club_counts = (app5.groupby(["player_id", "season", "competition_id", "player_club_id"])
                   .size().rename("n").reset_index()
                   .sort_values(["player_id", "season", "competition_id", "n",
                                 "player_club_id"], ascending=[True, True, True, False, True]))
    modal_club = (club_counts.drop_duplicates(["player_id", "season", "competition_id"])
                  [["player_id", "season", "competition_id", "player_club_id"]])
    grouped = grouped.merge(modal_club, on=["player_id", "season", "competition_id"], how="left")
    grouped = grouped.rename(columns={"player_club_id": "club_id"})
    grouped = grouped.merge(windows, on=["competition_id", "season"], how="left")
    # Counts cited in the cleaning report (computed fresh each run).
    stats["player_seasons_multi_league"] = int(
        (grouped.groupby(["player_id", "season"])["competition_id"].nunique() > 1).sum())
    stats["groups_multi_club"] = int(
        (app5.groupby(["player_id", "season", "competition_id"])["player_club_id"].nunique() > 1).sum())
    # Step-2 feature blocks (all dated on/before season end - see helpers).
    grouped = _add_history_features(grouped, app5_all)
    grouped = _add_team_context(grouped, app5, games5)
    grouped = _add_other_competition_features(grouped, app, base, windows, games)
    grouped = _add_recent_form_features(grouped, app)
    grouped = _add_club_squad_value(grouped, base, app5)
    grouped = _add_lineup_role_features(grouped, app5, base, games5, stats)
    grouped = _add_international_tournament_goals(grouped, base)
    grouped = _add_penalty_clean_sheet_features(grouped, app5, games5, base)
    grouped = _add_injury_features(grouped, base, stats)
    grouped = _add_transfer_enrichment_features(grouped, base, stats)
    grouped = _add_contract_features(grouped, base, stats)
    log(f"[appearances] {stats['appearances_raw']:,} rows -> {len(app5):,} top-5 "
        f"{SEASON_MIN}-{SEASON_MAX} rows -> {len(grouped):,} player-season-league groups")
    return grouped


# --------------------------------------------------------------------------- #
# Step 3: target = first valuation strictly after the actual season end
# --------------------------------------------------------------------------- #
def attach_market_values(base: Path, grouped: pd.DataFrame, stats: dict) -> pd.DataFrame:
    val = pd.read_csv(resolve_csv(base, "player_valuations"), low_memory=False)
    stats["valuations_raw"] = len(val)
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val["market_value_in_eur"] = pd.to_numeric(val["market_value_in_eur"], errors="coerce")
    val = val.drop_duplicates(subset=["player_id", "date"], keep="first")
    invalid_mv = val["market_value_in_eur"].isna() | (val["market_value_in_eur"] <= 0)
    stats["valuations_dropped_invalid_value"] = int(invalid_mv.sum())
    val = val.loc[~invalid_mv].sort_values("date")  # merge_asof needs global date order

    left = grouped.sort_values("season_end_date")
    merged = pd.merge_asof(
        left,
        val[["player_id", "date", "market_value_in_eur"]].rename(
            columns={"date": "valuation_date", "market_value_in_eur": "market_value"}),
        left_on="season_end_date", right_on="valuation_date",
        by="player_id", direction="forward", allow_exact_matches=False)
    merged["valuation_gap_days"] = (merged["valuation_date"] - merged["season_end_date"]).dt.days

    # Lagged valuation history STRICTLY on/before season end (step-1 features).
    # The target above is the first valuation AFTER season end; everything here
    # uses only valuations dated <= season_end_date, so no leakage is possible.
    # binary search per player over sorted valuation arrays (same pattern as
    # the transfer-history cutoff in attach_transfer_history).
    val_sorted = val.sort_values(["player_id", "date"])
    val_arrays = {pid: (g["date"].to_numpy(), g["market_value_in_eur"].to_numpy(dtype=float),
                        np.maximum.accumulate(g["market_value_in_eur"].to_numpy(dtype=float)))
                  for pid, g in val_sorted.groupby("player_id")}
    n = len(merged)
    prev_value = np.full(n, np.nan); months_ago = np.full(n, np.nan)
    change_12m = np.full(n, np.nan); log_ratio_12m = np.full(n, np.nan)
    peak_value = np.full(n, np.nan)
    n_last_365 = np.zeros(n, dtype=int)
    for i, r in enumerate(merged.itertuples()):
        arr = val_arrays.get(r.player_id)
        if arr is None:
            continue
        dates, values, cum_max = arr
        cutoff = np.datetime64(r.season_end_date)
        j = int(np.searchsorted(dates, cutoff, side="right")) - 1
        if j < 0:
            continue
        prev_value[i] = values[j]
        months_ago[i] = (r.season_end_date - pd.Timestamp(dates[j])).days / 30.4375
        peak_value[i] = cum_max[j]
        year_ago = cutoff - np.timedelta64(365, "D")
        k = int(np.searchsorted(dates, year_ago, side="right")) - 1
        if k >= 0 and values[k] > 0:
            change_12m[i] = (values[j] - values[k]) / values[k]
            # Log-ratio twin: percentage explodes for breakouts (0.6m -> 75m = +124x),
            # log-ratio stays comparable across magnitudes.
            log_ratio_12m[i] = np.log(values[j]) - np.log(values[k])
        first_in_year = int(np.searchsorted(dates, year_ago, side="right"))
        n_last_365[i] = j - first_in_year + 1  # valuations in (cutoff-365d, cutoff]
    merged["prev_market_value"] = prev_value
    merged["prev_market_value_months_ago"] = months_ago
    merged["value_change_12m_pct"] = change_12m
    merged["value_change_12m_log_ratio"] = log_ratio_12m
    merged["peak_market_value_to_date"] = peak_value
    merged["n_valuations_last_365d"] = n_last_365
    stats["rows_without_prev_valuation"] = int(np.isnan(prev_value).sum())

    stats["groups_without_postseason_valuation"] = int(merged["market_value"].isna().sum())
    stale = merged["market_value"].notna() & (merged["valuation_gap_days"] > MAX_VALUATION_GAP_DAYS)
    stats["groups_valuation_over_365d_after_season_end"] = int(stale.sum())
    merged = merged.loc[merged["market_value"].notna() & ~stale].copy()
    merged["market_value"] = merged["market_value"].astype("int64")  # whole euros
    # Leakage audit: every appearance in the group predates the valuation.
    assert (merged["valuation_date"] > merged["season_end_date"]).all()
    assert (merged["last_appearance_date"] < merged["valuation_date"]).all()
    stats["valuation_gap_days_median"] = float(merged["valuation_gap_days"].median())
    stats["valuation_gap_days_within_30d_share"] = float((merged["valuation_gap_days"] <= 30).mean())
    log(f"[valuations] {len(merged):,} groups matched to a first post-season value "
        f"(median {stats['valuation_gap_days_median']:.0f} days after season end)")
    return merged


# --------------------------------------------------------------------------- #
# Step 4: transfer history frozen at season end
# --------------------------------------------------------------------------- #
def attach_transfer_history(base: Path, df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    tr = pd.read_csv(resolve_csv(base, "transfers"),
                     usecols=["player_id", "transfer_date", "transfer_fee"], low_memory=False)
    stats["transfers_raw"] = len(tr)
    # transfer_fee is already numeric euros in this file (no currency symbols or
    # k/m suffixes); missing means "fee undisclosed", 0 means free/loan.  The two
    # are kept distinct below.
    stats["transfers_fee_missing_share"] = float(tr["transfer_fee"].isna().mean())
    tr["transfer_date"] = pd.to_datetime(tr["transfer_date"], errors="coerce")
    tr = tr.dropna(subset=["transfer_date"]).sort_values(["player_id", "transfer_date"])

    # Per player: sorted arrays of all transfer dates, and of dates/fees where
    # the fee is known.  binary search gives, as of any cutoff date, (a) how
    # many transfers happened on/before the cutoff and (b) the most recent
    # *disclosed* fee on/before the cutoff.
    all_dates, known_dates, known_fees = {}, {}, {}
    for pid, g in tr.groupby("player_id"):
        all_dates[pid] = g["transfer_date"].to_numpy()
        known = g[g["transfer_fee"].notna()]
        known_dates[pid] = known["transfer_date"].to_numpy()
        known_fees[pid] = known["transfer_fee"].to_numpy(dtype=float)

    n_prev = np.zeros(len(df), dtype=int)
    prev_fee = np.zeros(len(df), dtype=float)
    fee_known = np.ones(len(df), dtype=bool)  # structural 0 (no transfers) counts as known
    cutoffs = df["season_end_date"].to_numpy()
    for i, (pid, cutoff) in enumerate(zip(df["player_id"].to_numpy(), cutoffs)):
        dates = all_dates.get(pid)
        if dates is None:
            continue
        n_prev[i] = int(np.searchsorted(dates, cutoff, side="right"))
        if n_prev[i] > 0:
            kd, kf = known_dates[pid], known_fees[pid]
            j = int(np.searchsorted(kd, cutoff, side="right")) - 1
            if j >= 0:
                prev_fee[i] = kf[j]
            else:
                # Transfers happened but no fee was ever disclosed: fee stays 0.0
                # for modelling, flagged so it is not read as a confirmed free move.
                fee_known[i] = False
    df = df.copy()
    df["number_of_previous_transfers"] = n_prev
    df["previous_transfer_fee"] = prev_fee
    df["previous_transfer_fee_known"] = fee_known
    stats["rows_with_no_previous_transfer"] = int((n_prev == 0).sum())
    stats["rows_with_previous_transfers_but_no_known_fee"] = int(
        ((n_prev > 0) & ~fee_known).sum())
    # How many groups would have been contaminated by a post-season transfer if
    # history had been frozen at the valuation date instead of season end?
    summer = 0
    for pid, cutoff in zip(df["player_id"].to_numpy(), cutoffs):
        dates = all_dates.get(pid)
        if dates is not None and np.searchsorted(dates, cutoff, side="right") < len(dates):
            nxt = dates[np.searchsorted(dates, cutoff, side="right")]
            if (pd.Timestamp(nxt) - pd.Timestamp(cutoff)).days <= 90:
                summer += 1
    stats["rows_with_transfer_within_90d_after_season_end"] = int(summer)
    log(f"[transfers] history frozen at season end for {len(df):,} rows "
        f"({stats['rows_with_previous_transfers_but_no_known_fee']:,} rows have "
        f"transfers but no disclosed fee)")
    return df


# --------------------------------------------------------------------------- #
# Step 5: player characteristics, cleaning, derived features
# --------------------------------------------------------------------------- #
def attach_players_and_clean(base: Path, df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    players = pd.read_csv(resolve_csv(base, "players"),
                          usecols=["player_id", "name", "date_of_birth", "position",
                                   "sub_position", "country_of_citizenship",
                                   "height_in_cm", "foot"],
                          low_memory=False)
    stats["players_raw"] = len(players)
    players = players.drop_duplicates(subset=["player_id"], keep="first")
    # players.csv uses the literal string "Missing" for 586 players with no
    # position at all; treat it (and blanks) as missing.
    players["position"] = players["position"].replace({"Missing": np.nan})
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    players["country_of_citizenship"] = players["country_of_citizenship"].str.strip()
    # Height/foot are near time-invariant in the snapshot (safe to carry
    # retrospectively), but guard impossible heights (source has e.g. 17cm).
    players["height_in_cm"] = pd.to_numeric(players["height_in_cm"], errors="coerce")
    stats["players_height_invalid_or_missing"] = int(
        (players["height_in_cm"].isna()
         | players["height_in_cm"].lt(100) | players["height_in_cm"].gt(250)).sum())
    players.loc[players["height_in_cm"].lt(100) | players["height_in_cm"].gt(250),
                "height_in_cm"] = np.nan
    players["foot"] = players["foot"].str.strip()

    df = df.merge(players.rename(columns={"name": "player_name",
                                          "date_of_birth": "dob",
                                          "country_of_citizenship": "nationality"}),
                  on="player_id", how="left", indicator=True)
    stats["groups_player_not_in_players_csv"] = int((df["_merge"] == "left_only").sum())
    df = df.drop(columns=["_merge"])

    # Sequential exclusions for core features that cannot be imputed honestly.
    def drop_missing(col, key):
        n = int(df[col].isna().sum())
        stats[key] = n
        return df.loc[df[col].notna()].copy()

    df = drop_missing("dob", "rows_dropped_missing_date_of_birth")
    df = drop_missing("position", "rows_dropped_missing_position")
    df = drop_missing("nationality", "rows_dropped_missing_nationality")

    df["age"] = completed_years(df["dob"], df["season_end_date"])
    invalid_age = df["age"].isna() | (df["age"] < AGE_MIN) | (df["age"] > AGE_MAX)
    stats["rows_dropped_invalid_age"] = int(invalid_age.sum())
    stats["age_min_observed_before_filter"] = None if df["age"].isna().all() else float(df["age"].min())
    stats["age_max_observed_before_filter"] = None if df["age"].isna().all() else float(df["age"].max())
    df = df.loc[~invalid_age].copy()
    df["age"] = df["age"].astype(int)

    # Per-90 rates; a player with 0 minutes cannot have goals/assists-denominated
    # rates, so both are defined as 0.0 (no group in the modelled seasons has
    # 0 minutes - the guard simply keeps the formula safe for future data).
    mins = df["minutes_played"].replace(0, np.nan)
    df["goals_per_90"] = (df["goals"] * 90 / mins).fillna(0.0)
    df["assists_per_90"] = (df["assists"] * 90 / mins).fillna(0.0)
    stats["groups_zero_minutes"] = int((df["minutes_played"] == 0).sum())

    df["league"] = df["competition_id"].map({k: v[1] for k, v in TOP5_LEAGUES.items()})
    df["season"] = df["season"].astype(int).map(season_label)
    df["league_encoded"] = df["league"].map(LEAGUE_ENCODING).astype(int)
    df["position_encoded"] = df["position"].map(POSITION_ENCODING)
    assert df["position_encoded"].notna().all(), df.loc[df["position_encoded"].isna(), "position"].unique()

    clubs = pd.read_csv(resolve_csv(base, "clubs"),
                        usecols=["club_id", "name", "domestic_competition_id"], low_memory=False)
    club_name = clubs.drop_duplicates("club_id").set_index("club_id")["name"]
    df["club_name"] = df["club_id"].map(club_name)
    stats["rows_modal_club_not_in_clubs_csv"] = int(df["club_name"].isna().sum())
    return df


# --------------------------------------------------------------------------- #
# Validation + summary (printed, and reused verbatim in the cleaning report)
# --------------------------------------------------------------------------- #
def validate_and_summarise(df: pd.DataFrame) -> dict:
    assert not df.duplicated(subset=["player_id", "season", "league"]).any(), "duplicate player-season-league"
    assert df["market_value"].notna().all() and (df["market_value"] > 0).all()
    assert set(df["league"]) == {v[1] for v in TOP5_LEAGUES.values()}, "not all five leagues present"
    expected_seasons = {season_label(y) for y in range(SEASON_MIN, SEASON_MAX + 1)}
    assert set(df["season"]) == expected_seasons, set(df["season"]) ^ expected_seasons
    assert (df["valuation_date"] > df["season_end_date"]).all(), "future information leakage"
    assert (df["last_appearance_date"] < df["valuation_date"]).all(), "appearance after valuation"

    mv = df["market_value"]
    summary = {
        "total_records": len(df),
        "unique_players": int(df["player_id"].nunique()),
        "seasons": sorted(df["season"].unique()),
        "rows_per_league": df["league"].value_counts().sort_index().to_dict(),
        "players_per_league": df.groupby("league")["player_id"].nunique().sort_index().to_dict(),
        "rows_per_season": df["season"].value_counts().sort_index().to_dict(),
        "missing_pct": (df[FINAL_COLUMNS].isna().mean() * 100).round(3).to_dict(),
        "market_value_min": float(mv.min()),
        "market_value_max": float(mv.max()),
        "market_value_mean": float(mv.mean()),
        "market_value_median": float(mv.median()),
    }
    return summary


def print_summary(summary: dict) -> None:
    log("\n================ FINAL DATASET SUMMARY ================")
    log(f"Total records (player-season-league rows): {summary['total_records']:,}")
    log(f"Unique players: {summary['unique_players']:,}")
    log(f"Seasons ({len(summary['seasons'])}): {', '.join(summary['seasons'])}")
    log("Players per league (unique players / rows):")
    for league in sorted(summary["rows_per_league"]):
        log(f"  {league:<16} {summary['players_per_league'][league]:>5,} players   "
            f"{summary['rows_per_league'][league]:>5,} rows")
    log("Missing values per feature (%):")
    for col, pct in summary["missing_pct"].items():
        log(f"  {col:<38} {pct:.3f}%")
    log(f"Market value (EUR): min={summary['market_value_min']:,.0f}  "
        f"max={summary['market_value_max']:,.0f}  mean={summary['market_value_mean']:,.0f}  "
        f"median={summary['market_value_median']:,.0f}")
    log("=======================================================")


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def fmt(x) -> str:
    return f"{int(x):,}"


def write_reports(reports_dir: Path, stats: dict, summary: dict) -> None:
    mv = summary
    rows_per_league_str = ", ".join(f"{k} {v:,}" for k, v in sorted(mv["rows_per_league"].items()))
    players_per_league_str = ", ".join(
        f"{k} {v:,}" for k, v in sorted(mv["players_per_league"].items()))
    report = f"""# Data Cleaning Report — Football Player Market Value Dataset

Generated by `src/data_preprocessing.py` from the source CSVs in `data/raw/`.
Every count below is taken from that run (re-running the script regenerates
this file with fresh numbers).

## 1. Source files inspected

The raw tables live as plain CSVs in `data/raw/` (extracted from the original
nested `<table>.csv/<table>.csv` download layout, whose duplicate `.gz`
copies and unused tables were removed when the project was structured). The
script also still accepts the legacy nested layout and `.gz` files, and never
modifies the inputs. Schemas as inspected (only columns used are listed):

| File | Rows in file | Columns used |
|---|---:|---|
| `players.csv` | {fmt(stats['players_raw'])} | `player_id`, `name`, `date_of_birth`, `position`, `sub_position`, `country_of_citizenship` |
| `player_valuations.csv` | {fmt(stats['valuations_raw'])} | `player_id`, `date`, `market_value_in_eur` |
| `appearances.csv` | {fmt(stats['appearances_raw'])} | `appearance_id`, `game_id`, `player_id`, `player_club_id`, `date`, `competition_id`, `yellow_cards`, `red_cards`, `goals`, `assists`, `minutes_played` |
| `transfers.csv` | {fmt(stats['transfers_raw'])} | `player_id`, `transfer_date`, `transfer_fee` |
| `games.csv` | {fmt(stats['games_raw'])} | `game_id`, `competition_id`, `season`, `date` |
| `competitions.csv` | — | `competition_id`, `competition_code`, `type`, `sub_type` (top-5 verification) |
| `clubs.csv` | — | `club_id`, `name` (club name lookup only) |

Key schema findings that shaped the pipeline:

- `appearances.csv` already carries `competition_id` per appearance; joining
  `games.csv` on `game_id` is used to attach `games.season` and to audit
  consistency (see §4).
- `transfers.transfer_fee` and `player_valuations.market_value_in_eur` are
  already plain numbers of euros in these files — there are no currency
  symbols, `k`/`m` suffixes or string amounts to parse (verified by dtype /
  value inspection). "Conversion to euros" therefore consisted of numeric
  coercion (`pd.to_numeric`), not currency conversion. A fee of `0` is a real
  free transfer / loan; a blank fee means "undisclosed" ({stats['transfers_fee_missing_share']:.1%}
  of all transfer rows) and is **not** the same thing.
- `players.csv` is a current snapshot: `market_value_in_eur`,
  `current_club_id`, `current_club_domestic_competition_id` etc. describe the
  player *now*, not in 2018-2025. None of them are used as features or for
  filtering (that would leak future information). Only the stable attributes
  `name`, `date_of_birth`, `position`, `sub_position`, `country_of_citizenship`
  are taken from it (see Limitations).
- `transfers.csv` contains future-dated rows (up to 2030-06-30;
  scheduled/erroneous entries). They are excluded automatically by the
  "as of season end" cutoff in §3.
- Some names in the source files contain the Unicode replacement character
  `�` (U+FFFD) where an accented letter was lost upstream (e.g. "Mbapp�").
  The files are valid UTF-8 otherwise; names are passed through unchanged
  because `player_id` is the join key and guessing the original glyphs would
  fabricate data.

## 2. Filtering pipeline (records removed at each step)

| Step | Records |
|---|---:|
| Appearance rows in file | {fmt(stats['appearances_raw'])} |
| After removing exact duplicates and duplicate `appearance_id` | {fmt(stats['appearances_after_dedup'])} |
| In the five leagues (`appearances.competition_id` in GB1, ES1, L1, IT1, FR1) | {fmt(stats['appearances_top5'])} |
| With `games.season` {SEASON_MIN}-{SEASON_MAX} ({season_label(SEASON_MIN)}-{season_label(SEASON_MAX)}) | {fmt(stats['appearances_in_season_window'])} |
| Aggregated to player-season-league groups | {fmt(stats['player_season_league_groups'])} |
| Groups with no valuation after season end | -{fmt(stats['groups_without_postseason_valuation'])} |
| Groups whose first post-season valuation is >365 days after season end | -{fmt(stats['groups_valuation_over_365d_after_season_end'])} |
| Rows dropped: missing date of birth | -{fmt(stats['rows_dropped_missing_date_of_birth'])} |
| Rows dropped: missing position | -{fmt(stats['rows_dropped_missing_position'])} |
| Rows dropped: missing nationality | -{fmt(stats['rows_dropped_missing_nationality'])} |
| Rows dropped: invalid age (outside 14-50 at season end) | -{fmt(stats['rows_dropped_invalid_age'])} |
| **Final rows in `football_player_valuation.csv`** | **{fmt(summary['total_records'])}** |

League-season windows (first/last match date) were taken from `games.csv`
per competition-season — {(SEASON_MAX - SEASON_MIN + 1) * 5} windows (5 leagues x {SEASON_MAX - SEASON_MIN + 1} seasons) — rather than
assumed calendar dates. This matters in 2019/20: the Premier League season
ended 2020-07-26 and Serie A on 2020-08-02 (COVID resumption), while Ligue 1
was abandoned on 2020-03-08.

## 3. Target definition and leakage prevention

- **Grain.** One row per (player, season, league). Statistics are summed only
  within that league-season. {fmt(stats['player_seasons_multi_league'])} player-seasons span two of the five leagues
  (mid-season cross-league transfers) and correctly appear as two rows;
  {fmt(stats['groups_multi_club'])} aggregated player-season-league groups span more than one club in the same league
  and their stats are the player's league total (appearances are distinct
  matches, so summing does not double-count).
- **Season** is `games.season` joined via `game_id`, never derived from the
  appearance month. A July-1st rule would mis-assign 6,726 top-5 appearances
  (mostly July 2020) to the wrong season.
- **Target (`market_value`)** is the first valuation dated *strictly after*
  the league-season's actual last match, and at most 365 days after it
  (median gap {stats['valuation_gap_days_median']:.0f} days;
  {stats['valuation_gap_days_within_30d_share']:.1%} within 30 days). Every appearance in the row
  therefore precedes the valuation date — asserted for all rows before export.
  The chosen date is kept in the output as `valuation_date` so the claim is
  auditable row by row. Groups with no such valuation, or only one more than
  a year later (a value that no longer describes that season), are excluded.
- **Transfer history is frozen at season end** (`transfer_date <= season_end`),
  not at the valuation date: {fmt(stats['rows_with_transfer_within_90d_after_season_end'])} of the
  matched rows have a transfer within 90 days after season end, and letting a
  summer fee into the features would leak an amount that is itself a near-copy
  of the target value. `previous_transfer_fee` is the most recent *disclosed*
  fee on/before season end; `number_of_previous_transfers` counts all transfers
  on/before season end.
- **Age** is completed years at season end (from `date_of_birth`).
- The valuation file's own `player_club_domestic_competition_id` is not used
  to filter the target: after a summer move the valuation is recorded under
  the new club's league, while the appearances (which define the row's league)
  belong to the finished season.

## 4. Join integrity checks

- Appearance -> games join: {fmt(stats['appearances_no_game_match'])} top-5 appearances had no
  matching game; `appearances.competition_id` disagreed with
  `games.competition_id` for {fmt(stats['appearances_competition_mismatch'])} appearances.
- Every player in the aggregated groups exists in `players.csv`
  ({fmt(stats['groups_player_not_in_players_csv'])} orphans).
- Modal club per group resolves in `clubs.csv` for all but
  {fmt(stats['rows_modal_club_not_in_clubs_csv'])} rows.
- Extra-dataset joins (step 4): injuries file found={stats.get('injury_file_found',0)}
  ({fmt(stats.get('injury_spells_in_file',0))} spells, {fmt(stats.get('injury_players_in_file',0))} players);
  contract remaining estimable on {fmt(stats.get('contract_remaining_known_rows',0))} final rows
  (snapshot-club spell only - see Limitations). Transfer-enrichment file found={stats.get('transfer_history_file_found',0)}.
- Lineups (step 4a): `game_lineups.csv` covers {fmt(stats['games_with_lineup_top5'])} of
  {fmt(stats['games_top5_window'])} top-5 games in the window and matches
  {stats['appearances_lineup_match_rate']:.1%} of top-5 appearances 2018-2025
  (2018 is the sparsest season); club IDs disagreed between appearances and
  lineups on {fmt(stats['lineup_club_mismatch_rows'])} matched rows. Start/sub
  counts are therefore counts over *matched* appearances — see
  `lineup_coverage_rate` per row.
- Duplicates: no duplicate `appearance_id`, no exact duplicate appearance
  rows, no duplicate (player, valuation date) pairs; invalid valuations
  (missing or <= 0 EUR: {fmt(stats['valuations_dropped_invalid_value'])} row(s) in the whole
  valuation file) were dropped before matching.

## 5. Missing values: imputed vs. excluded

Final-dataset missingness (% of {fmt(summary['total_records'])} rows) is printed in §7. Core
columns are 0.0% missing by the exclusions below; the lagged-valuation and
height/foot features deliberately retain NaN where the information genuinely
does not exist (debutants with no prior valuation, unknown height/foot):

**Excluded (core fields that cannot be imputed honestly):**

- No usable post-season valuation (see §2/§3) — target is mandatory.
- Missing `date_of_birth` ({fmt(stats['rows_dropped_missing_date_of_birth'])} rows): age is a required
  feature; inventing a birth date (or a median age) would fabricate it.
- Missing `position` ({fmt(stats['rows_dropped_missing_position'])} rows): `players.csv` encodes this as
  the literal string `Missing` for players with no position at all; there is
  nothing to derive it from.
- Missing `nationality` ({fmt(stats['rows_dropped_missing_nationality'])} rows): no reliable way to
  infer citizenship; loss is small.
- Invalid age outside 14-50 completed years at season end
  ({fmt(stats['rows_dropped_invalid_age'])} rows; observed range before this filter
  {stats['age_min_observed_before_filter']:.0f}-{stats['age_max_observed_before_filter']:.0f} years).

**Imputed / defined (known structural values, not guesses):**

- `previous_transfer_fee = 0` when the player had **no** transfer on/before
  season end ({fmt(stats['rows_with_no_previous_transfer'])} rows) — a true structural zero,
  with `number_of_previous_transfers = 0` saying so explicitly.
- `previous_transfer_fee = 0` **with `previous_transfer_fee_known = False`**
  when transfers happened but no fee was ever disclosed
  ({fmt(stats['rows_with_previous_transfers_but_no_known_fee'])} rows). The flag preserves the
  distinction from a confirmed free transfer (fee 0, known); modellers may
  drop the flag's rows or treat the fee as missing instead.
- `goals_per_90` / `assists_per_90 = 0.0` when `minutes_played = 0` — a
  per-90 rate is undefined at zero minutes ({fmt(stats['groups_zero_minutes'])} groups in the
  final data actually have 0 minutes; the guard keeps the formula safe).
  Genuinely extreme small-sample rates (e.g. 1 goal in 8 minutes = 11.25/90)
  are real values and are kept; capping them would distort the target-era
  data. They are easy to filter downstream via `minutes_played`.
- Performance statistics themselves have no missing values in the top-5
  appearance rows, so aggregates needed no imputation.
- Previous-season history (`prev_season_*`, `prior_3_seasons_minutes` = 0,
  `top5_seasons_before_current` = 0) when the player had no top-5 appearance
  in that earlier season — verifiable zeros from `appearances.csv`, which
  covers top-5 seasons before the modelling window (from 2012).
- **Retained as NaN (not imputed in the processed file):** lagged valuation
  features when the player had no valuation on/before season end
  ({fmt(stats['rows_without_prev_valuation'])} matched rows; typically debutants) —
  `prev_market_value`, `prev_market_value_months_ago`, `peak_market_value_to_date`
  are NaN, `n_valuations_last_365d` is a true 0, and `value_change_12m_pct` is
  NaN whenever no valuation exists ~12 months before season end either.
  Tree models handle these NaNs natively; the linear baseline median-imputes.
  `height_in_cm`/`foot` NaNs (missing or implausible height in the snapshot)
  are likewise retained. Likewise `season_primary_position` is blank and
  `position_consistency_share` NaN for the rare groups with no line-up-matched
  appearance, while start/sub counts cover matched appearances only
  (`lineup_coverage_rate` records the matched share per row).

**Categorical encoding** (in the CSV, see `feature_description.md`):
`league_encoded` and `position_encoded` are integer codes. `nationality`
(~100 values) and the human-readable `league`/`position` strings are kept as
text for one-hot / target encoding downstream rather than imposing a false
ordinal code.

## 6. Sanity checks on statistics

- Minutes per appearance never exceed 90 in the top-5 appearance file and no
  group has `minutes_played > 90 x appearances`; goals/assists/card counts are
  non-negative; maximum season totals in the source window are 41 goals and
  22 assists — extreme but genuine (top scorers).
- Ages at season end run from {stats['final_age_min']} to {stats['final_age_max']} years in the final data
  (young debutants to veteran goalkeepers — no impossible values remain).

## 7. Final dataset validation

- Total records: **{fmt(summary['total_records'])}**
- Unique players: **{fmt(summary['unique_players'])}**
- Seasons: {', '.join(summary['seasons'])}
- Rows per league: {rows_per_league_str}
- Unique players per league: {players_per_league_str}
  (a player-season traded across leagues counts in both)
- Missing values per feature:
"""
    for col, pct in summary["missing_pct"].items():
        report += f"  - `{col}`: {pct:.3f}%\n"
    report += f"""
- Market value (EUR): min {mv['market_value_min']:,.0f}, max {mv['market_value_max']:,.0f}, \
mean {mv['market_value_mean']:,.0f}, median {mv['market_value_median']:,.0f}
- Duplicate (player, season, league) keys: 0 (asserted)
- All five leagues and all {SEASON_MAX - SEASON_MIN + 1} seasons {season_label(SEASON_MIN)}-{season_label(SEASON_MAX)} present (asserted)
- `valuation_date > season_end > last appearance` for every row (asserted)

## 8. Limitations

- `players.csv` is a snapshot: `position`, `sub_position` and
  `country_of_citizenship` are the player's *current* values applied to every
  historical season. Date of birth is time-invariant; position and citizenship
  can change over a career, so early-season rows carry a small amount of
  look-ahead in those two attributes. No historical position/nationality
  source exists in the provided files.
- `clubs.csv` is likewise a current snapshot; it is used only to label the
  club the player appeared for most in that league-season (`club_id` is the
  contemporaneous ID from `appearances.csv`; the name is the current name).
- `previous_transfer_fee` is the latest *disclosed* fee, which may predate the
  player's most recent (undisclosed-fee) move. The count feature is exact; the
  fee feature's coverage is flagged row-by-row.
- The target is the first post-season valuation (typically the June/July
  update, median {stats['valuation_gap_days_median']:.0f} days after the last match). It is an end-of-season
  market assessment, not a valuation at an arbitrary mid-season date.
- Step-4 contract feature is **estimated on a subset only**:
  `contract_remaining_years` is derived from the Sep-2025 profiles snapshot
  solely when the row's modal club is the snapshot club, the player had
  joined by season end, and season end is on/after the last recorded
  extension (or the join date if never extended) and on/before the snapshot
  expiry. Elsewhere it is NaN with `contract_remaining_known = 0` — coverage
  concentrates in recent seasons, so treat the feature accordingly.
- Still **not implemented** (no historical source in any provided file):
  external match ratings (no rating columns exist in the extra files),
  social/hype measures (profile social links are a Sep-2025 snapshot and
  would leak future fame), and historical international *caps* (national
  lineups cover only Jan 2024+, national appearance rows only Dec 2025+,
  snapshot caps would leak). Major-tournament goals/assists are included
  instead, narrowly defined. `player_performances.csv` in the extra folder
  is a Sep-2025 vintage whose 2025/26 rows are partial-season, so clean
  sheets/penalty goals are derived from the main files instead.
"""
    (reports_dir / "data_cleaning_report.md").write_text(report, encoding="utf-8")


def write_feature_description(reports_dir: Path) -> None:
    league_map = ", ".join(f"`{k}` = {v[1]}" for k, v in TOP5_LEAGUES.items())
    league_enc = ", ".join(f"{v}={k}" for k, v in sorted(LEAGUE_ENCODING.items(), key=lambda x: x[1]))
    pos_enc = ", ".join(f"{v}={k}" for k, v in sorted(POSITION_ENCODING.items(), key=lambda x: x[1]))
    text = f"""# Feature Description — `football_player_valuation.csv`

One row per **player x season x league**, top-5 European leagues
({league_map}), seasons {season_label(SEASON_MIN)} to {season_label(SEASON_MAX)}. The target of each row is the
first Transfermarkt valuation dated after that league-season's last match
(see `valuation_date`). All input features are dated on or before the season
end, hence before the valuation.

## Target

| Column | Source | Definition |
|---|---|---|
| `market_value` | `player_valuations.csv` (`market_value_in_eur`) | First valuation strictly after the actual last match date of the row's league-season, within 365 days of it. EUR, numeric, > 0. |
| `valuation_date` | `player_valuations.csv` (`date`) | Date of that valuation. Kept in the output so the no-leakage property (all features <= season end < valuation date) can be audited per row. |

## Player characteristics (from `players.csv`, joined on `player_id`)

| Column | Source column | Notes |
|---|---|---|
| `player_id` | `player_id` | Stable Transfermarkt player ID; join key for all tables. |
| `player_name` | `name` | Current display name (some names contain `�` where the source lost an accented character; IDs are unaffected). |
| `age` | derived from `date_of_birth` | Completed years at the season-end date. Rows with missing/invalid (outside 14-50) age excluded - see cleaning report. |
| `position` | `position` | Coarse position: Attack / Midfield / Defender / Goalkeeper. Current-snapshot value applied to all seasons (limitation). |
| `sub_position` | `sub_position` | Finer position (e.g. Centre-Back, Central Midfield); same snapshot caveat. Blank only if the source player record has none. |
| `nationality` | `country_of_citizenship` | Current citizenship country name; same snapshot caveat. Rows with missing citizenship excluded. |
| `height_in_cm` | `height_in_cm` | Near time-invariant snapshot value; missing/implausible (<100 or >250 cm) retained as NaN. |
| `foot` | `foot` | Preferred foot (right/left/both) from snapshot; NaN if unknown. |

## Performance statistics (from `appearances.csv` + `games.csv`)

Appearances are filtered to the row's `competition_id`, the season is attached
from `games.csv` via `game_id` (`games.season`), and rows are summed per
player-season-league. A player who changed club mid-season has his matches
for both clubs summed within the same league; a player who changed league
mid-season gets one row per league.

| Column | Source columns | Notes |
|---|---|---|
| `appearances` | count of appearance rows | Matches in this league-season in which the player recorded an appearance. |
| `minutes_played` | `minutes_played` | Sum. |
| `goals`, `assists` | `goals`, `assists` | Sums for this league-season only (other competitions excluded). |
| `yellow_cards`, `red_cards` | `yellow_cards`, `red_cards` | Sums. |
| `goals_per_90` | derived | `goals x 90 / minutes_played`; 0.0 if minutes = 0. Small-minute values can be extreme (kept as-is; filter on `minutes_played` if desired). |
| `assists_per_90` | derived | `assists x 90 / minutes_played`; 0.0 if minutes = 0. |
| `club_id` | `appearances.player_club_id` | Club with the most appearances for this player in this league-season (modal club). |
| `club_name` | `clubs.csv` (`name`, by `club_id`) | Current club name for that ID. |

## Role in team (from `game_lineups.csv` + `game_events.csv`, matched appearances)

Appearances are joined to lineups on (`game_id`, `player_id`). Bench players who never entered have no appearance row and are excluded. Lineups cover ~99.7% of top-5 appearances in the window (2018 sparsest); `lineup_coverage_rate` is the matched share per row (audit column, not a model feature).

| Column | Source | Definition |
|---|---|---|
| `starts` | `game_lineups.type = starting_lineup` | Matches started this league-season (among lineup-matched appearances). |
| `start_share` | derived | `starts / appearances`. |
| `sub_on_appearances` | `type = substitutes` (matched) | Appearances as a substitute who entered the match. |
| `full_90_starts` | lineups + appearances | Starts with `minutes_played = 90`. |
| `minutes_per_start` | derived | `minutes_played / starts`; 0.0 if never started. |
| `captain_appearances` | `team_captain = 1` | Matched appearances wearing the armband. |
| `season_primary_position` | `game_lineups.position` | Modal played position this league-season (by matched appearances); blank if no matched appearance. |
| `position_consistency_share` | derived | Share of matched appearances played at that modal position; NaN if none matched. |
| `times_substituted_off` | `game_events` Substitutions (`player_id`) | Times substituted off in this league-season's games. |
| `times_substituted_on` | `game_events` (`player_in_id`) | Times substituted on (cross-checks `sub_on_appearances`). |
| `injury_substitutions_off` | `game_events` description contains "Injury" | Substitutions off forced by injury (a lower bound on injuries - players forced off, not all injuries). |
| `lineup_coverage_rate` | derived audit | Matched appearances / appearances for the row. Not used as a model feature. |
| `squad_lineup_games` | `game_lineups.csv` | Distinct league games this season where the player was in the matchday lineup (started or named substitute), for any club he appeared for in the league. |
| `unused_bench_games` | `game_lineups.csv` vs appearances | Games named on the bench but never entered (no appearance row). |
| `availability_share` | derived | `squad_lineup_games / modal club's league games`, capped at 1.0. This is squad *inclusion*, not fitness: absence also covers rotation/coach decisions, which these files cannot distinguish from injury. |
| `days_since_last_appearance_at_season_end` | derived | Days from the player's last appearance this league-season to its final match date (0 = played on the final day). |
| `intl_major_tournament_goals_before_season_end` / `intl_major_tournament_assists_before_season_end` | `game_events.csv` (national-team finals tournaments) | Career goals (resp. assists) in World Cup/EURO/Copa América/Africa Cup/Asian Cup finals dated on/before season end. Historical *caps* are deliberately not included: they cannot be reconstructed from the available files (national lineups cover only Jan 2024+, national appearances only Dec 2025+, and the snapshot cap counts would leak future caps). |

## Career history, team context & other competitions (all as of season end)

| Column | Source | Definition |
|---|---|---|
| `prev_season_appearances` / `prev_season_minutes` / `prev_season_goals` / `prev_season_assists` | `appearances.csv` (top-5, previous season) | Totals in the immediately preceding top-5 season (any of the five leagues); 0 if the player did not appear in the top-5 that season. History reaches back to 2012, before the modelling window. |
| `prior_3_seasons_minutes` | `appearances.csv` | Sum of top-5 minutes over the three seasons before the current one. |
| `minutes_trend_vs_prev_season` | derived | Current-season minutes minus previous-season top-5 minutes. |
| `top5_seasons_before_current` | `appearances.csv` | Count of earlier seasons (from 2012) with at least one top-5 appearance. |
| `club_tenure_seasons` | `appearances.csv` | Count of top-5 seasons up to and including the current one in which the player appeared for his modal club this season. |
| `club_league_position` / `club_points` / `club_goal_difference` | `games.csv` | Modal club's final league-table rank/points/goal difference in this league-season (3/1/0 points; ties broken by goal difference, goals scored, club ID). |
| `team_minutes_share` / `team_goals_share` | `appearances.csv` | Player minutes (resp. goals) divided by his club's league totals that season; summed across clubs if he changed club mid-season. 0 if the club scored no goals (goals share). |
| `club_squad_value_at_season_end` | `player_valuations.csv` + `appearances.csv` | Sum over distinct players who appeared for the club in this league-season of each player's last valuation on/before season end (€). |
| `other_competitions_*` (appearances/minutes/goals/assists) | `appearances.csv` | Totals in non-top-5 competitions (cups, Europe, national team, other leagues) with dates inside this league-season's first-to-last-match window. |
| `european_competitions_*` (minutes/goals/assists) | as above | Subset for UEFA club competitions identified in `competitions.csv` (`sub_type` starting `uefa_`, excluding national-team tournaments): CL, CLQ, EL, ELQ, UCOL, ECLQ, USC. |
| `european_knockout_*` (appearances/minutes/goals/assists) | `games.csv` round + appearances | Subset of European output in knockout-stage games: main competitions (CL/EL/UCOL/USC) whose `round` contains final/semi-final/quarter-final/last-16/round-of-16/intermediate-stage (incl. play-off rounds); qualifying-only competitions excluded. |
| `last_90d_*` (appearances/minutes/goals/assists) | `appearances.csv` (all competitions) | Output in the final 90 days before season end - captures end-of-season trajectory (spring surge/fade) that full-season totals dilute. |

## Valuation history (from `player_valuations.csv`, strictly on/before season end)

| Column | Definition |
|---|---|
| `prev_market_value` | Last valuation dated on/before season end (€); NaN if the player had no prior valuation. This is **not** the target (target is the first valuation *after* season end). |
| `prev_market_value_months_ago` | Months between that previous valuation and season end; NaN downstream of `prev_market_value`. |
| `value_change_12m_pct` | `(prev_market_value - value~12_months_ago) / value~12_months_ago`, where the comparison value is the last valuation on/before season end minus 365 days; NaN if either is unavailable. Explodes for breakouts (e.g. €0.6m → €75m = +124x) - prefer the log version below for modelling. |
| `value_change_12m_log_ratio` | `log(prev_market_value) - log(value~12_months_ago)`; NaN under the same conditions. Bounded, comparable across magnitudes. |
| `peak_market_value_to_date` | Maximum valuation on/before season end (€); NaN if none. |
| `n_valuations_last_365d` | Count of valuations in the 365 days up to season end (0 is a true zero). |

Modelling note: because Transfermarkt updates values incrementally, predicting the **change** from `prev_market_value` (row exists) is often easier than the level — see `src/train_model.py` / notebook 03 delta experiment.

## Transfer history (from `transfers.csv`, as of season end)

Only transfers with `transfer_date <= season_end_date` are counted, i.e.
strictly before the target valuation and not including the transfer window
that follows the season (which would leak the target).

| Column | Source columns | Notes |
|---|---|---|
| `previous_transfer_fee` | `transfer_fee` | Most recent *disclosed* fee (EUR) on/before season end. `0` = free transfer/loan **or** no disclosed fee - disambiguated by `previous_transfer_fee_known`. Missing (undisclosed) fees in the source are skipped, not treated as 0. |
| `number_of_previous_transfers` | count of `transfers` rows | All transfers on/before season end, disclosed fee or not. 0 = player had not transferred yet. |
| `previous_transfer_fee_known` | derived flag | `True`/`False`: whether `previous_transfer_fee` is based on a disclosed fee (or a structural zero for no transfers); `False` rows had transfers but none with a disclosed fee. |

## Penalties, clean sheets & injury history

| Column | Source | Definition |
|---|---|---|
| `clean_sheet_appearances` / `clean_sheet_share` | `appearances.csv` + `games.csv` scores | Appearances in matches his club conceded 0 goals (any minutes); share of appearances. Validated against `player_performances.csv` for complete seasons (e.g. Courtois 2024/25: 11 clean sheets, 29 conceded - exact match). |
| `goals_conceded_in_appearances` | as above | Total opponent goals in matches he appeared in (mainly meaningful for GK/defenders). |
| `penalty_goals_season` / `nonpenalty_goals_season` | `game_events.csv` (Goals, description contains "penalt") | League penalty goals this season; goals minus penalties. |
| `injury_spells_in_season` | extra `player_injuries_updated_20260929.csv` | Spells overlapping [season_start, season_end] (includes illness/minor knocks as recorded by Transfermarkt). |
| `injury_days_in_season` | as above | Sum of inclusive overlap days clipped to the season window. |
| `injury_games_missed_in_season` | as above (`games_missed`, spells starting in window) | Source games-missed total for spells beginning this season. |
| `longest_injury_spell_days_in_season` | as above | Maximum clipped overlap days of a single spell. |
| `injury_days_last_365d` | as above | Overlap days with [season_end-365d, season_end]. |
| `days_since_last_injury_end` | as above | Days from last spell end (≤ season end) to season end; 0 if a spell is ongoing at season end; NaN if no recorded spell by then. |
| `career_injury_days_before_season` | as above | Clipped injury days before this season's start (full recorded history in file). |

Players absent from the injuries file are recorded as 0 spells/days (no recorded spell) with NaN days-since-last-injury.

## Transfer-type enrichment & contract (extra files, as of season end)

| Column | Source | Definition |
|---|---|---|
| `last_transfer_type` | extra `transfer_history.csv` | Type of last transfer on/before season end (Transfer/Loan/Return from loan/Draft/none). |
| `is_on_loan_at_season_end` | as above | 1 if that last transfer is a Loan. |
| `n_loans_before_season_end` | as above | Count of Loan moves on/before season end. |
| `cumulative_fees_paid_before_season_end` | as above | Sum of fees for permanent transfers on/before season end (fee 0 conflates free/undisclosed in this file). |
| `value_at_last_transfer` | as above | Market value recorded at the last transfer on/before season end; NaN if none. |
| `days_since_last_transfer_at_season_end` | as above | Days from last transfer to season end; NaN if none. |
| `contract_remaining_years` / `contract_remaining_known` | extra `player_profiles.csv` (Sep-2025 snapshot) | Estimated years remaining on the deal in force at season end - **only** when the row's modal club is the snapshot club, the player had joined by season end, season end is ≥ last extension (or join if never extended) and ≤ snapshot expiry. Otherwise NaN/0. Concentrated in recent seasons (~80% of 2025/26 rows, ~20% overall). |

## Competition information

| Column | Source | Notes |
|---|---|---|
| `league` | `competitions.csv` via competition IDs {league_map} | IDs verified against `competitions.csv` (`type = domestic_league`, `sub_type = first_tier`); display names are the human-readable league names. |
| `season` | `games.season` | `{season_label(SEASON_MIN)}` ... `{season_label(SEASON_MAX)}` (games season 2018 = 2018/19). Taken from `games.csv`, not inferred from appearance dates. |

## Encoded categorical variables

| Column | Encoding |
|---|---|
| `league_encoded` | {league_enc} (alphabetical by league name; arbitrary codes - prefer one-hot from `league`). |
| `position_encoded` | {pos_enc} (arbitrary codes - prefer one-hot from `position`). |
| `nationality` | Left as text (~100 categories); one-hot or target-encode downstream. No ordinal code is imposed. |

## Deliberately NOT used (would leak or mislead)

- `players.market_value_in_eur`, `players.highest_market_value_in_eur`,
  `players.current_club_*` — current snapshot, not the historical season.
- `transfers.market_value_in_eur` — a valuation snapshot at transfer time;
  using it would duplicate the target.
- `player_valuations.player_club_domestic_competition_id` for filtering the
  target — it reflects the club/league at the valuation date (often the *next*
  club after a summer move), while the row's league is defined by where the
  appearances were played.
- `appearances.player_current_club_id` — the player's club in the latest
  snapshot, not at the time of the match (`player_club_id` is the
  contemporaneous one and is used for `club_id`).

## Clean modelling-ready file (`football_player_valuation_clean.csv`)

`src/feature_engineering.py` derives this from the dataset above. It drops the
audit/identifier columns (`player_name`, `valuation_date`) and adds
`season_year`, `previous_transfer_fee_log1p`, `log_market_value`, an integer
`previous_transfer_fee_known`, and alphabetical label codes
`sub_position_encoded`, `nationality_encoded`, `club_encoded` alongside the
readable text columns. The encoded codes are arbitrary integers (suitable as
categorical codes for tree models; one-hot the text columns for linear models).

## Modelling notes

- Train/test splits should be by season (or by player) to avoid leakage across
  seasons of the same player; random row splits leak career information.
- `previous_transfer_fee` is heavily zero-inflated (free/loan moves and
  undisclosed fees); consider keeping `previous_transfer_fee_known` and
  `number_of_previous_transfers` alongside it.
- Per-90 features are noisy for low-minute players; `minutes_played` is
  included so minimum-minutes filters can be applied.
"""
    (reports_dir / "feature_description.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    """Run the full pipeline. `argv` is injectable so notebooks can call main([])."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--base-dir", default=None,
                        help="Project root containing data/raw (default: parent of src/)")
    args = parser.parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    if args.base_dir:
        base = Path(args.base_dir).resolve()
    else:
        base = script_dir.parent if script_dir.name == "src" else script_dir
    processed_dir = base / "data" / "processed"
    reports_dir = base / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    stats: dict = {}
    verify_top5_competitions(base)
    grouped = build_player_season_stats(base, stats)
    with_values = attach_market_values(base, grouped, stats)
    with_transfers = attach_transfer_history(base, with_values, stats)
    final = attach_players_and_clean(base, with_transfers, stats)

    final = final.sort_values(["season", "league", "player_id"]).reset_index(drop=True)
    # §3/§5 of the report describe the final rows, so recount the cross-league
    # player-seasons and transfer-history categories after exclusions above.
    stats["player_seasons_multi_league"] = int(
        (final.groupby(["player_id", "season"])["league"].nunique() > 1).sum())
    stats["contract_remaining_known_rows"] = int(final["contract_remaining_known"].sum())
    stats["rows_with_no_previous_transfer"] = int((final["number_of_previous_transfers"] == 0).sum())
    stats["rows_with_previous_transfers_but_no_known_fee"] = int(
        ((final["number_of_previous_transfers"] > 0) & ~final["previous_transfer_fee_known"]).sum())
    stats["final_age_min"] = str(int(final["age"].min()))
    stats["final_age_max"] = str(int(final["age"].max()))
    summary = validate_and_summarise(final)
    print_summary(summary)

    out = final[FINAL_COLUMNS].copy()
    out_path = processed_dir / "football_player_valuation.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")
    log(f"\nWrote {out_path} ({len(out):,} rows, {out.columns.size} columns)")
    write_reports(reports_dir, stats, summary)
    write_feature_description(reports_dir)
    log(f"Wrote {reports_dir / 'data_cleaning_report.md'} and {reports_dir / 'feature_description.md'}")


if __name__ == "__main__":
    main()
