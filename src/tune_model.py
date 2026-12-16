"""
tune_model.py
=============
Optuna tuning for the LightGBM market-value model (step 3, part 1).

Validation scheme: rolling-origin temporal folds - each fold trains on all
seasons up to year T and validates on season T+1:
    (train <=2020/21, valid 2021/22), (<=2021/22, 2022/23),
    (<=2022/23, 2023/24), (<=2023/24, 2024/25)
The 2025/26 test season is never used for tuning. Objective: mean log-space
RMSE across folds (early stopping per fold on that fold's validation season).

Usage:
    python src/tune_model.py [--trials 24] [--data PATH] [--output PATH]
Writes reports/tuned_lightgbm_params.json (consumed by train_model.py and
notebooks/03_model_training.ipynb when present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from feature_engineering import CATEGORICAL_FEATURES, build_X_y

FOLDS = [(2020, 2021), (2021, 2022), (2022, 2023), (2023, 2024)]  # (last train year, valid year)
BASE_PARAMS = {"objective": "regression", "metric": "rmse", "seed": 42, "verbose": -1}


def objective(trial, X, y_log, season_year):
    params = dict(BASE_PARAMS)
    params.update({
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 5, 6, 7, 8, 10, 12]),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 100),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": 1,
    })
    fold_rmses = []
    for train_max, valid_year in FOLDS:
        tr = season_year <= train_max
        va = season_year == valid_year
        train_data = lgb.Dataset(X[tr], label=y_log[tr], categorical_feature=CATEGORICAL_FEATURES)
        valid_data = lgb.Dataset(X[va], label=y_log[va], reference=train_data,
                                 categorical_feature=CATEGORICAL_FEATURES)
        model = lgb.train(params, train_data, num_boost_round=2000, valid_sets=[valid_data],
                          callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)])
        pred = model.predict(X[va], num_iteration=model.best_iteration)
        fold_rmses.append(float(np.sqrt(np.mean((y_log[va].to_numpy() - pred) ** 2))))
    return float(np.mean(fold_rmses))


def main(argv=None) -> None:
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent if script_dir.name == "src" else script_dir
    parser = argparse.ArgumentParser(description="Optuna-tune LightGBM (rolling-origin CV)")
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--data", default=str(root / "data" / "processed" / "football_player_valuation.csv"))
    parser.add_argument("--output", default=str(root / "reports" / "tuned_lightgbm_params.json"))
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data, low_memory=False)
    X, y_log, _y_eur, engineered = build_X_y(df)
    season_year = engineered["season_year"]
    print(f"Data: {len(df):,} rows | rolling folds: {FOLDS} | trials: {args.trials}")

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective(t, X, y_log, season_year), n_trials=args.trials,
                   show_progress_bar=False)

    print(f"\nBest rolling-CV log-RMSE: {study.best_value:.5f}")
    print("Best params:", json.dumps(study.best_params, indent=2))
    out = {
        "best_value_rolling_cv_log_rmse": study.best_value,
        "best_params": study.best_params,
        "n_trials": len(study.trials),
        "folds_train_max_year_valid_year": FOLDS,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
