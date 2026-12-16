"""
feature_engineering.py
======================
Feature preparation shared by the training notebook and train_model.py.

Inputs:  data/processed/football_player_valuation.csv  (from data_preprocessing)
Outputs: data/processed/football_player_valuation_clean.csv  (when run as a script)

Definitions
-----------
* X (91 columns): 76 numeric features (characteristics, current-season
  performance, lineup role, availability, penalties/clean sheets, injury
  history, career history, team context, other competitions incl. European
  knockout splits, last-90-days form, transfer-type enrichment, estimated
  contract remaining, lagged valuation history, major-tournament intl
  goals/assists) + 7 derived numerics (fee/prev-value/peak/squad/cumulative-fee/
  value-at-transfer logs and the known-fee flag)
  + 8 categoricals (position, sub_position, league, nationality, club_name,
  foot, season_primary_position, last_transfer_type).
  `lineup_coverage_rate` is an audit column, deliberately not a feature.
* y: market_value in euros; models train on log(y) - see build_X_y().
* Excluded from X: market_value (the target), valuation_date (audit column,
  unknown at prediction time), player_id/player_name (identifiers),
  league_encoded/position_encoded (duplicates of league/position),
  season (used for the temporal split), previous_transfer_fee raw
  (replaced by its log1p version), club_id (club_name carries the same info).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "age", "height_in_cm", "appearances", "minutes_played", "goals", "assists",
    "yellow_cards", "red_cards", "goals_per_90", "assists_per_90",
    "number_of_previous_transfers",
    # role in team from lineups/events (step 4a)
    "starts", "start_share", "sub_on_appearances", "full_90_starts",
    "minutes_per_start", "captain_appearances", "position_consistency_share",
    "times_substituted_off", "times_substituted_on", "injury_substitutions_off",
    "squad_lineup_games", "unused_bench_games", "availability_share",
    "days_since_last_appearance_at_season_end",
    "intl_major_tournament_goals_before_season_end",
    "intl_major_tournament_assists_before_season_end",
    "clean_sheet_appearances", "clean_sheet_share", "goals_conceded_in_appearances",
    "penalty_goals_season", "nonpenalty_goals_season",
    "injury_spells_in_season", "injury_days_in_season", "injury_games_missed_in_season",
    "longest_injury_spell_days_in_season", "injury_days_last_365d",
    "days_since_last_injury_end", "career_injury_days_before_season",
    "is_on_loan_at_season_end", "n_loans_before_season_end",
    "days_since_last_transfer_at_season_end",
    "contract_remaining_years", "contract_remaining_known",
    # career history
    "prev_season_appearances", "prev_season_minutes", "prev_season_goals",
    "prev_season_assists", "prior_3_seasons_minutes", "minutes_trend_vs_prev_season",
    "top5_seasons_before_current", "club_tenure_seasons",
    # team context / other competitions
    "club_league_position", "club_points", "club_goal_difference",
    "team_minutes_share", "team_goals_share",
    "other_competitions_appearances", "other_competitions_minutes",
    "other_competitions_goals", "other_competitions_assists",
    "european_competitions_minutes", "european_competitions_goals",
    "european_competitions_assists",
    "european_knockout_appearances", "european_knockout_minutes",
    "european_knockout_goals", "european_knockout_assists",
    "last_90d_appearances", "last_90d_minutes", "last_90d_goals", "last_90d_assists",
    # lagged valuation history (raw prev/peak/squad enter via log derived below)
    "prev_market_value_months_ago", "value_change_12m_pct", "value_change_12m_log_ratio",
    "n_valuations_last_365d",
]
CATEGORICAL_FEATURES = ["position", "sub_position", "league", "nationality", "club_name", "foot",
                        "season_primary_position", "last_transfer_type"]
DERIVED_NUMERIC = ["previous_transfer_fee_log1p", "previous_transfer_fee_known_int",
                   "prev_market_value_log1p", "peak_market_value_log1p",
                   "club_squad_value_log1p", "cumulative_fees_paid_log1p",
                   "value_at_last_transfer_log1p"]
ALL_NUMERIC = NUMERIC_FEATURES + DERIVED_NUMERIC
FEATURES = ALL_NUMERIC + CATEGORICAL_FEATURES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns used for modelling/splitting. Returns a copy."""
    out = df.copy()
    out["season_year"] = out["season"].str[:4].astype(int)  # "2018/19" -> 2018
    # Fee is zero-inflated (free/loan/undisclosed) and long-tailed -> log1p.
    out["previous_transfer_fee_log1p"] = np.log1p(out["previous_transfer_fee"].astype(float))
    out["previous_transfer_fee_known_int"] = out["previous_transfer_fee_known"].astype(int)
    # Skewed euro amounts enter the model in log space (NaN stays NaN).
    out["prev_market_value_log1p"] = np.log1p(out["prev_market_value"].astype(float))
    out["peak_market_value_log1p"] = np.log1p(out["peak_market_value_to_date"].astype(float))
    out["club_squad_value_log1p"] = np.log1p(out["club_squad_value_at_season_end"].astype(float))
    out["cumulative_fees_paid_log1p"] = np.log1p(
        out["cumulative_fees_paid_before_season_end"].astype(float))
    out["value_at_last_transfer_log1p"] = np.log1p(out["value_at_last_transfer"].astype(float))
    return out


def build_X_y(df: pd.DataFrame):
    """Return (X_lgb, y_log, y_eur, engineered_df).

    X_lgb has categorical columns converted to pandas 'category' dtype over the
    full frame (consistent codes across splits) for LightGBM's native handling.
    y_log is log(market_value) - the training target; y_eur is the original
    euro target for evaluation on the original scale.
    """
    engineered = add_features(df)
    X_lgb = engineered[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X_lgb[col] = X_lgb[col].astype("category")
    y_eur = engineered["market_value"].astype(float).reset_index(drop=True)
    y_log = np.log(y_eur)
    X_lgb = X_lgb.reset_index(drop=True)
    return X_lgb, y_log, y_eur, engineered


def _label_encode(series: pd.Series) -> pd.Series:
    """Deterministic alphabetical integer codes (arbitrary - for tree models)."""
    codes = {value: i for i, value in enumerate(sorted(series.dropna().unique()))}
    return series.map(codes).astype(int)


CLEAN_COLUMNS = [
    "player_id", "season", "season_year", "league", "league_encoded",
    "age", "height_in_cm", "position", "position_encoded", "foot", "foot_encoded",
    "sub_position", "sub_position_encoded",
    "nationality", "nationality_encoded", "club_id", "club_name", "club_encoded",
    "appearances", "minutes_played", "goals", "assists", "yellow_cards", "red_cards",
    "goals_per_90", "assists_per_90",
    "starts", "start_share", "sub_on_appearances", "full_90_starts", "minutes_per_start",
    "captain_appearances", "season_primary_position", "season_primary_position_encoded",
    "position_consistency_share", "times_substituted_off", "times_substituted_on",
    "injury_substitutions_off", "lineup_coverage_rate",
    "squad_lineup_games", "unused_bench_games", "availability_share",
    "days_since_last_appearance_at_season_end",
    "intl_major_tournament_goals_before_season_end",
    "intl_major_tournament_assists_before_season_end",
    "clean_sheet_appearances", "clean_sheet_share", "goals_conceded_in_appearances",
    "penalty_goals_season", "nonpenalty_goals_season",
    "injury_spells_in_season", "injury_days_in_season", "injury_games_missed_in_season",
    "longest_injury_spell_days_in_season", "injury_days_last_365d",
    "days_since_last_injury_end", "career_injury_days_before_season",
    "last_transfer_type", "is_on_loan_at_season_end", "n_loans_before_season_end",
    "cumulative_fees_paid_before_season_end", "cumulative_fees_paid_log1p",
    "value_at_last_transfer", "value_at_last_transfer_log1p",
    "days_since_last_transfer_at_season_end",
    "contract_remaining_years", "contract_remaining_known",
    "prev_season_appearances", "prev_season_minutes", "prev_season_goals",
    "prev_season_assists", "prior_3_seasons_minutes", "minutes_trend_vs_prev_season",
    "top5_seasons_before_current", "club_tenure_seasons",
    "club_league_position", "club_points", "club_goal_difference",
    "team_minutes_share", "team_goals_share", "club_squad_value_at_season_end",
    "club_squad_value_log1p",
    "other_competitions_appearances", "other_competitions_minutes",
    "other_competitions_goals", "other_competitions_assists",
    "european_competitions_minutes", "european_competitions_goals",
    "european_competitions_assists",
    "european_knockout_appearances", "european_knockout_minutes",
    "european_knockout_goals", "european_knockout_assists",
    "last_90d_appearances", "last_90d_minutes", "last_90d_goals", "last_90d_assists",
    "previous_transfer_fee", "previous_transfer_fee_log1p",
    "previous_transfer_fee_known", "number_of_previous_transfers",
    "prev_market_value", "prev_market_value_log1p", "prev_market_value_months_ago",
    "value_change_12m_pct", "value_change_12m_log_ratio",
    "peak_market_value_to_date", "peak_market_value_log1p",
    "n_valuations_last_365d",
    "market_value", "log_market_value",
]


def make_clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Modelling-ready version of the processed dataset (see module docstring)."""
    out = add_features(df)
    out["previous_transfer_fee_known"] = out["previous_transfer_fee_known_int"]
    out["log_market_value"] = np.log(out["market_value"].astype(float))
    out["foot_encoded"] = _label_encode(out["foot"].fillna("unknown"))
    out["season_primary_position_encoded"] = _label_encode(
        out["season_primary_position"].fillna("unknown"))
    out["sub_position_encoded"] = _label_encode(out["sub_position"])
    out["nationality_encoded"] = _label_encode(out["nationality"])
    out["club_encoded"] = _label_encode(out["club_name"])
    return out[CLEAN_COLUMNS].copy()


def project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent if script_dir.name == "src" else script_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build football_player_valuation_clean.csv")
    root = project_root()
    parser.add_argument("--base-dir", default=None, help="Project root (default: parent of src/)")
    parser.add_argument("--input", default=None, help="Processed CSV (default: data/processed/football_player_valuation.csv)")
    parser.add_argument("--output", default=None, help="Clean CSV (default: data/processed/football_player_valuation_clean.csv)")
    args = parser.parse_args(argv)
    base = Path(args.base_dir).resolve() if args.base_dir else root
    in_path = Path(args.input) if args.input else base / "data" / "processed" / "football_player_valuation.csv"
    out_path = Path(args.output) if args.output else base / "data" / "processed" / "football_player_valuation_clean.csv"

    df = pd.read_csv(in_path, low_memory=False)
    clean = make_clean_dataset(df)
    clean.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {out_path} ({len(clean):,} rows, {len(clean.columns)} columns)")
    print(f"Missing values: {int(clean.isna().sum().sum())} cells")


if __name__ == "__main__":
    main()
