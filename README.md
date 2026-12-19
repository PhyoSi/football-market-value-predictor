# Football Player Market Value Prediction

Predict football players' end-of-season Transfermarkt market values in the **top five European leagues** (Premier League, La Liga, Bundesliga, Serie A, Ligue 1) for seasons **2018/19-2025/26**, from historical performance, player characteristics, and transfer history.

## Project structure

```
football-market-value/
├── data/
│   ├── raw/                                    # source Transfermarkt CSVs (read-only)
│   │   ├── players.csv
│   │   ├── player_valuations.csv
│   │   ├── appearances.csv
│   │   ├── transfers.csv
│   │   ├── clubs.csv
│   │   ├── competitions.csv
│   │   ├── games.csv
│   │   ├── game_lineups.csv                        # restored for step-4 role features
│   │   ├── game_events.csv                         # restored for step-4 role features
│   │   ├── player_injuries.csv
│   │   ├── player_injuries_updated_20260929.csv    # dated injury spells (used)
│   │   ├── player_performances.csv                 # Sep-2025 vintage (not used directly)
│   │   ├── player_national_performances.csv
│   │   ├── player_profiles.csv                     # contract snapshot (subset derivation)
│   │   ├── player_market_value.csv                 # duplicate valuation history (unused)
│   │   ├── player_latest_market_value.csv          # snapshot (unused)
│   │   ├── player_teammates_played_with.csv        # career aggregates (unused)
│   │   ├── team_children.csv / team_details.csv    # snapshots (unused)
│   │   ├── team_competitions_seasons.csv           # team-season ranks (unused)
│   │   └── transfer_history.csv                    # transfer types/fees (used)
│   └── processed/                              # generated - never edit by hand
│       ├── football_player_valuation.csv       # one row per player x season x league
│       ├── football_player_valuation_clean.csv # modelling-ready encoded version
│       └── test_predictions.csv                # 2025/26 test: ensemble vs level predictions
├── notebooks/
│   ├── 01_data_exploration.ipynb               # EDA of the raw tables
│   ├── 02_data_preprocessing.ipynb             # runs the pipeline + validation
│   └── 03_model_training.ipynb                 # Ridge/LightGBM/delta/ensemble, temporal split
├── src/
│   ├── data_preprocessing.py                   # raw -> processed dataset + reports
│   ├── feature_engineering.py                  # shared X/y preparation + clean CSV
│   ├── tune_model.py                           # Optuna tuning (rolling-origin CV)
│   └── train_model.py                          # script version of notebook 03
├── backend/                                    # FastAPI app (player estimator API)
│   ├── main.py                                 # /health, /api/players, /api/leaderboard, /api/predict
│   ├── requirements.txt
│   └── artifacts/                              # generated model files (gitignored)
├── frontend/                                   # React + Vite app
│   ├── package.json / vite.config.js           # dev proxy /api -> :8000
│   └── src/App.jsx                             # search, profile chart, estimator, leaderboard
├── reports/
│   ├── data_cleaning_report.md                 # cleaning log (regenerated each run)
│   ├── feature_description.md                  # features, sources, encodings
│   └── tuned_lightgbm_params.json              # best Optuna params (from tune_model.py)
└── README.md
```

## Quick start

Requirements: `pip install pandas numpy scikit-learn lightgbm matplotlib optuna xgboost catboost`

```bash
# 1. Build the processed dataset + clean file + reports (from the project root)
python src/data_preprocessing.py
python src/feature_engineering.py

# 2. (Optional) Tune LightGBM with Optuna rolling-origin CV -> reports/tuned_lightgbm_params.json
python src/tune_model.py

# 3. Train and evaluate (prints metrics; notebook 03 does the same thing interactively)
python src/train_model.py

# — or step through notebooks/01 → 02 → 03 in Jupyter/VS Code —

# 4. Web app (FastAPI + React player value estimator)
python src/train_model.py --save-artifacts backend/artifacts   # export ensemble models + metadata
pip install -r backend/requirements.txt
npm --prefix frontend install                                  # once, creates frontend/node_modules

# Run in two terminals from the project root (Windows PowerShell).
# NOTE: `python`/`uvicorn` are not on PATH on this machine, so call the real
# interpreter by full path with `-m uvicorn`:
#   Terminal 1 (API, http://localhost:8000/docs):
#   & "$env:LOCALAPPDATA\Python\bin\python.exe" -m uvicorn main:app --port 8000 --app-dir backend
#   Terminal 2 (UI, http://localhost:5173):
#   npm --prefix frontend run dev
```

## Dataset

`football_player_valuation.csv` — **20,924 rows** (one per player × season × league) · **6,784 players** · 8 seasons · 100 columns. Core columns have 0 missing values; lagged-valuation/height/foot/contract features retain NaN only where genuinely unknown (debutants/unknowns/subset-only contract — see cleaning report).

| Feature group | Columns |
|---|---|
| Player | `player_id`, `player_name`, `age`, `position`, `sub_position`, `nationality`, `height_in_cm`, `foot` |
| Performance (this league-season) | `appearances`, `minutes_played`, `goals`, `assists`, `yellow_cards`, `red_cards`, `goals_per_90`, `assists_per_90` |
| Role in team (lineups/events) | `starts`, `start_share`, `sub_on_appearances`, `full_90_starts`, `minutes_per_start`, `captain_appearances`, `season_primary_position`, `position_consistency_share`, `times_substituted_off/on`, `injury_substitutions_off`, `european_knockout_*`, `last_90d_*` (form in final 90 days) |
| Availability & internationals | `squad_lineup_games`, `unused_bench_games`, `availability_share`, `days_since_last_appearance_at_season_end`, `intl_major_tournament_goals/assists_before_season_end` |
| Penalties, clean sheets & injuries | `clean_sheet_appearances/share`, `goals_conceded_in_appearances`, `penalty_goals_season`, `nonpenalty_goals_season`, `injury_*` (7 features from dated spells in `data/raw/player_injuries_updated_20260929.csv`, clipped to season windows) |
| Transfer enrichment & contract | `last_transfer_type`, `is_on_loan_at_season_end`, `n_loans_before_season_end`, `cumulative_fees_paid_before_season_end`, `value_at_last_transfer`, `days_since_last_transfer_at_season_end`, `contract_remaining_years` (estimated subset, ~20% of rows) |
| Career history (before this season) | `prev_season_appearances/minutes/goals/assists`, `prior_3_seasons_minutes`, `minutes_trend_vs_prev_season`, `top5_seasons_before_current`, `club_tenure_seasons` |
| Team context & other competitions | `club_league_position`, `club_points`, `club_goal_difference`, `team_minutes_share`, `team_goals_share`, `club_squad_value_at_season_end`, `other_competitions_*`, `european_competitions_*` |
| Transfer history (as of season end) | `previous_transfer_fee`, `number_of_previous_transfers`, `previous_transfer_fee_known` |
| Valuation history (≤ season end) | `prev_market_value`, `prev_market_value_months_ago`, `value_change_12m_pct`, `value_change_12m_log_ratio`, `peak_market_value_to_date`, `n_valuations_last_365d` |
| Competition | `league`, `season` |
| Target | `market_value` (€) |
| Audit/extras | `valuation_date`, `club_id`, `club_name`, `league_encoded`, `position_encoded` |

`football_player_valuation_clean.csv` is the modelling-ready derivative (encoded categoricals, `log1p` fee, `log_market_value`, no audit/identifier columns). Full definitions: [`reports/feature_description.md`](reports/feature_description.md); every cleaning decision and removed-record count: [`reports/data_cleaning_report.md`](reports/data_cleaning_report.md).

## Leakage-prevention design

- **Target** = first valuation strictly *after* the league-season's actual last match (median 15 days later, ≤365 days). All features predate it — asserted row-by-row via `valuation_date`.
- **Season** comes from `games.season` (joined on `game_id`), not appearance dates (which mis-assign 6,726 COVID-era appearances).
- **Transfer and valuation history frozen at season end** — a summer fee (or the target valuation itself) observed before the valuation would encode the target. Lagged-valuation features use only valuations dated ≤ season end.
- Snapshot fields in `players.csv` (current value/club) are **not** used as historical features.
- Models are validated with a **temporal split** (train ≤2023/24, validation 2024/25, test 2025/26), never a random row split; train on `log(market_value)`.

## Results (2025/26 test season, LightGBM on log target)

| Model | MAE (€) | RMSE (€) | R² | MdAPE |
|---|---:|---:|---:|---:|
| Dummy median | 10,972,345 | 20,888,802 | −0.231 | 75.0% |
| Ridge | 2,019,640 | 4,284,961 | 0.948 | 13.3% |
| LightGBM (level, tuned) | 1,414,030 | 3,292,506 | 0.969 | 8.8% |
| XGBoost | 1,361,202 | 3,194,291 | 0.971 | 8.7% |
| CatBoost | 1,373,434 | 3,310,882 | 0.969 | 8.7% |
| **Ensemble (LGB seeds+XGB+CatBoost)** | **1,338,635** | **3,218,855** | **0.971** | **8.5%** |

With lagged-valuation features added, LightGBM test MAE fell from €4.88m to €1.53m (R² 0.741 → 0.966). A **delta-target variant** (predict log change from the previous valuation; test subset with known previous value, n=2,521) now beats the level model on the same subset: MAE €1,375,520 · RMSE €3,039,283 · R² 0.974 · MdAPE 8.5% vs level €1,415,367. Step-4 features (lineups/availability/international, European-knockout splits, last-90-days form, log-ratio value change, then extra-dataset injuries/transfer-types/contract-estimate/penalties-clean-sheets — each with retuning) improved rolling-CV log-RMSE 0.24234 → 0.23299 → **0.23172** and ensemble test MAE €1,448,254 → €1,342,903 → **€1,338,635** (`last_90d_minutes` is a top feature by gain; the extra-dataset block is roughly neutral overall).

Step-3 experiments that did **not** help on the test season (kept in `train_model.py`/notebook 03 for the record): validation-fitted calibration (isotonic MAE €1,472,341 vs level €1,468,441; per-league/per-position bias corrections both worsened MAE/RMSE — validation bias doesn't carry over) and separate goalkeeper/outfield models (combined ≈ global overall, but the GK-only model is worse than the global model on GKs — data-starved). Optuna tuning itself is near-saturated (rolling-CV log-RMSE 0.2406). Error analysis: relative error is worst for sub-€1m players and €75m+ stars are underpredicted (median).

Top drivers (gain): `prev_market_value` (log), `peak_market_value` (log), `age`, `value_change_12m_pct`, `club_name` — i.e. the model now largely anchors on Transfermarkt's own previous valuation and learns the update.

## Limitations

- `players.csv`/`clubs.csv` are current snapshots: position, sub-position, nationality and club *names* applied to historical seasons are approximations (IDs/DOB are stable).
- `previous_transfer_fee` is the latest **disclosed** fee; undisclosed-fee transfers are counted but flagged (`previous_transfer_fee_known = False`).
- Accuracy now leans heavily on `prev_market_value`: Transfermarkt values are sticky, so the model mostly predicts the *update* to the previous valuation. For debutants with no previous valuation (~1% of rows) it must rely on the performance/history features alone.
- Lineup role counts cover line-up-matched appearances only (99.7% overall, 97.4% in 2018); `lineup_coverage_rate` records the matched share per row.
- Historical contract expiry is **estimated on a subset only** (~20% of rows, 80% of 2025/26): the Sep-2025 profiles snapshot expiry is used only when the row's modal club is the snapshot club and season end falls within the snapshot deal's validity window (≥ join/last extension) — otherwise NaN with `contract_remaining_known = 0`. External match ratings, social/hype measures (snapshot-only, would leak), and historical international *caps* (national lineups cover only Jan 2024+; snapshot caps would leak) remain unavailable; major-tournament goals/assists are included instead, narrowly defined.
- The target is an end-of-season assessment (typically the June/July update), not a mid-season value.
- The valuations file ends 2026-06-12, so 2025/26 target matching is 91.3% (vs ~99% for earlier seasons with longer follow-up); the unmatched ~9% are mostly players whose post-season update falls after the scrape or who left the top leagues.
- Some source names contain `�` where accents were lost upstream; `player_id` is unaffected.
- Not yet tried: an alternative **per-valuation grain** (one row per valuation event with cumulative-to-date features) — a bigger redesign that changes the player-season dataset definition, left as a separate experiment.

## Cleanup performed during structuring

Removed as unnecessary: duplicate `.csv.gz` copies of every table, the nested `<table>.csv/` wrapper folders, and unused source tables (`club_games`, `countries`, `national_teams`). Nine tables are now used — `game_lineups.csv` and `game_events.csv` were restored for the step-4a role features; the still-unused tables can be re-downloaded from the Transfermarkt datasets source if ever needed. Remaining step-4 candidates not yet implemented: historical contract expiry, historical injury/availability, and match ratings (see limitations / earlier roadmap).

