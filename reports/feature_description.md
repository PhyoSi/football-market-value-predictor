# Feature Description — `football_player_valuation.csv`

One row per **player x season x league**, top-5 European leagues
(`GB1` = Premier League, `ES1` = La Liga, `L1` = Bundesliga, `IT1` = Serie A, `FR1` = Ligue 1), seasons 2018/19 to 2025/26. The target of each row is the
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
| `league` | `competitions.csv` via competition IDs `GB1` = Premier League, `ES1` = La Liga, `L1` = Bundesliga, `IT1` = Serie A, `FR1` = Ligue 1 | IDs verified against `competitions.csv` (`type = domestic_league`, `sub_type = first_tier`); display names are the human-readable league names. |
| `season` | `games.season` | `2018/19` ... `2025/26` (games season 2018 = 2018/19). Taken from `games.csv`, not inferred from appearance dates. |

## Encoded categorical variables

| Column | Encoding |
|---|---|
| `league_encoded` | 0=Bundesliga, 1=La Liga, 2=Ligue 1, 3=Premier League, 4=Serie A (alphabetical by league name; arbitrary codes - prefer one-hot from `league`). |
| `position_encoded` | 0=Attack, 1=Defender, 2=Goalkeeper, 3=Midfield (arbitrary codes - prefer one-hot from `position`). |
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
