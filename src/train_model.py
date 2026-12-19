"""
train_model.py
==============
Script version of notebooks/03_model_training.ipynb.

Trains a Ridge baseline and a LightGBM regressor on log(market_value) with a
temporal split (train <=2023/24, validation 2024/25, test 2025/26) and prints
euro-scale metrics. LightGBM hyperparameters are loaded from
reports/tuned_lightgbm_params.json when present (see src/tune_model.py).

Step-3 additions: test-set error analysis (league / position / minutes band /
value tier), validation-fitted calibration (isotonic + per-league/per-position
log-bias), separate goalkeeper/outfield models, and an ensemble of seeded
LightGBM + XGBoost + CatBoost (log-space average; --skip-ensemble to omit).

Requires: lightgbm, scikit-learn, xgboost, catboost.
Usage:
    python src/train_model.py [--data PATH] [--params PATH] [--save-model PATH]
                              [--predictions PATH] [--skip-ensemble]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from feature_engineering import ALL_NUMERIC, CATEGORICAL_FEATURES, FEATURES, build_X_y

RANDOM_STATE = 42


def evaluate(y_true_eur, y_pred_log, label) -> dict:
    y_pred_eur = np.exp(y_pred_log)
    mae = mean_absolute_error(y_true_eur, y_pred_eur)
    rmse = root_mean_squared_error(y_true_eur, y_pred_eur)
    r2 = r2_score(y_true_eur, y_pred_eur)
    mdape = np.median(np.abs(y_true_eur - y_pred_eur) / y_true_eur) * 100
    print(f"{label:<28} MAE EUR {mae:>12,.0f} | RMSE EUR {rmse:>12,.0f} | R2 {r2:6.3f} | MdAPE {mdape:5.1f}%")
    return {"split": label, "MAE_eur": mae, "RMSE_eur": rmse, "R2": r2, "MdAPE_pct": mdape}


def load_params(params_path) -> dict:
    """Default LightGBM params, overridden by tuned params JSON when present."""
    params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 20, "lambda_l2": 1.0,
        "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 1,
        "seed": RANDOM_STATE, "verbose": -1,
    }
    path = Path(params_path)
    if path.is_file():
        tuned = json.loads(path.read_text(encoding="utf-8")).get("best_params", {})
        params.update(tuned)
        print(f"Loaded tuned LightGBM params from {path}")
    else:
        print(f"No tuned params at {path}; using defaults (run src/tune_model.py to tune)")
    return params


def train_lgb(params, X_train, y_train, X_valid, y_valid, seed=None):
    """Train LightGBM with early stopping on the validation season."""
    p = dict(params)
    if seed is not None:
        p.update(seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_FEATURES)
    valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data,
                             categorical_feature=CATEGORICAL_FEATURES)
    return lgb.train(p, train_data, num_boost_round=3000, valid_sets=[valid_data],
                     callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)])


def error_analysis(meta: pd.DataFrame, y_true_eur, y_pred_log) -> None:
    """Print test error by league, position, minutes band and value tier."""
    frame = meta[["league", "position", "minutes_played"]].copy().reset_index(drop=True)
    frame["actual"] = np.asarray(y_true_eur, dtype=float)
    frame["predicted"] = np.exp(np.asarray(y_pred_log, dtype=float))
    frame["minutes_band"] = pd.cut(frame["minutes_played"], bins=[-1, 500, 1500, 2500, np.inf],
                                   labels=["<500", "500-1500", "1500-2500", "2500+"])
    frame["value_tier"] = pd.cut(frame["actual"], bins=[0, 1e6, 5e6, 20e6, 75e6, np.inf],
                                 labels=["<1m", "1-5m", "5-20m", "20-75m", "75m+"])
    for dim in ["league", "position", "minutes_band", "value_tier"]:
        rows = []
        for key, g in frame.groupby(dim, observed=True):
            rows.append({
                dim: key, "n": len(g),
                "MAE": mean_absolute_error(g["actual"], g["predicted"]),
                "MdAPE%": np.median(np.abs(g["actual"] - g["predicted"]) / g["actual"]) * 100,
                "bias%": np.median((g["predicted"] - g["actual"]) / g["actual"]) * 100,
            })
        print(f"\n-- error by {dim} --")
        print(pd.DataFrame(rows).to_string(index=False))


def main(argv=None) -> None:
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent if script_dir.name == "src" else script_dir
    parser = argparse.ArgumentParser(description="Train market-value models (Ridge vs LightGBM)")
    parser.add_argument("--data", default=str(root / "data" / "processed" / "football_player_valuation.csv"))
    parser.add_argument("--params", default=str(root / "reports" / "tuned_lightgbm_params.json"),
                        help="Tuned LightGBM params JSON (default: reports/tuned_lightgbm_params.json)")
    parser.add_argument("--save-model", default=None, help="Optional path to save the LightGBM model")
    parser.add_argument("--predictions", default=None, help="Optional path to save test predictions CSV")
    parser.add_argument("--skip-ensemble", action="store_true", help="Skip XGBoost/CatBoost ensemble")
    parser.add_argument("--save-artifacts", default=None,
                        help="Directory to save inference artifacts (LightGBM seeds, XGBoost, CatBoost, metadata.json) for the web app")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data, low_memory=False)
    X_lgb, y_log, y_eur, engineered = build_X_y(df)
    X_raw = engineered[FEATURES].reset_index(drop=True)

    train_mask = engineered["season_year"] <= 2023
    valid_mask = engineered["season_year"] == 2024
    test_mask = engineered["season_year"] == 2025
    for name, mask in [("Train (<=2023/24)", train_mask), ("Validation (2024/25)", valid_mask), ("Test (2025/26)", test_mask)]:
        print(f"{name:<22} {int(mask.sum()):>6,} rows")

    y_train, y_valid, y_test = y_log[train_mask], y_log[valid_mask], y_log[test_mask]
    y_train_eur, y_valid_eur, y_test_eur = y_eur[train_mask], y_eur[valid_mask], y_eur[test_mask]

    results = []
    median_log = float(np.median(y_train))
    results.append(evaluate(y_valid_eur, np.full(len(y_valid), median_log), "Dummy median - valid"))
    results.append(evaluate(y_test_eur, np.full(len(y_test), median_log), "Dummy median - test"))

    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ALL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL_FEATURES),
    ])
    ridge = Pipeline([("preprocess", preprocess), ("model", Ridge(alpha=10.0))])
    ridge.fit(X_raw[train_mask], y_train)
    results.append(evaluate(y_valid_eur, ridge.predict(X_raw[valid_mask]), "Ridge - valid"))
    results.append(evaluate(y_test_eur, ridge.predict(X_raw[test_mask]), "Ridge - test"))

    params = load_params(args.params)
    model = train_lgb(params, X_lgb[train_mask], y_train, X_lgb[valid_mask], y_valid)
    print(f"LightGBM best iteration: {model.best_iteration}")
    valid_pred_log = model.predict(X_lgb[valid_mask], num_iteration=model.best_iteration)
    test_pred_log = model.predict(X_lgb[test_mask], num_iteration=model.best_iteration)
    results.append(evaluate(y_valid_eur, valid_pred_log, "LightGBM - valid"))
    results.append(evaluate(y_test_eur, test_pred_log, "LightGBM - test"))

    # --- Delta-target variant: predict log(target) - log(prev_market_value) ---
    # Comparable only on rows with a known previous valuation, so the level
    # model is re-scored on exactly the same subset for a fair comparison.
    print("\n--- Delta-target variant (rows with known prev_market_value) ---")
    known = engineered["prev_market_value"].notna() & (engineered["prev_market_value"] > 0)
    log_prev = np.log(engineered["prev_market_value"].astype(float))
    d_train, d_valid, d_test = train_mask & known, valid_mask & known, test_mask & known
    print(f"Delta subsets: train {int(d_train.sum()):,} | valid {int(d_valid.sum()):,} | test {int(d_test.sum()):,}")
    delta_train = y_log[d_train] - log_prev[d_train]
    delta_valid = y_log[d_valid] - log_prev[d_valid]
    delta_model = train_lgb(params, X_lgb[d_train], delta_train, X_lgb[d_valid], delta_valid)
    print(f"Delta model best iteration: {delta_model.best_iteration}")
    results.append(evaluate(y_eur[d_valid], log_prev[d_valid].to_numpy()
                             + delta_model.predict(X_lgb[d_valid], num_iteration=delta_model.best_iteration),
                             "LightGBM delta - valid (subset)"))
    results.append(evaluate(y_eur[d_test], log_prev[d_test].to_numpy()
                             + delta_model.predict(X_lgb[d_test], num_iteration=delta_model.best_iteration),
                             "LightGBM delta - test (subset)"))
    results.append(evaluate(y_eur[d_valid], model.predict(X_lgb[d_valid], num_iteration=model.best_iteration),
                             "LightGBM level - valid (subset)"))
    results.append(evaluate(y_eur[d_test], model.predict(X_lgb[d_test], num_iteration=model.best_iteration),
                             "LightGBM level - test (subset)"))

    # --- Error analysis on the test season (where does the level model fail?) ---
    print("\n--- Error analysis (LightGBM level, test season) ---")
    error_analysis(engineered[test_mask], y_test_eur, test_pred_log)

    # --- Calibration fitted on VALIDATION only, scored on test ---
    print("\n--- Calibration (fitted on validation, scored on test) ---")
    isotonic = IsotonicRegression(out_of_bounds="clip", increasing=True)
    isotonic.fit(valid_pred_log, y_valid.to_numpy())
    results.append(evaluate(y_test_eur, isotonic.predict(test_pred_log), "LightGBM isotonic-cal - test"))
    for dim in ["league", "position"]:
        resid = y_valid.to_numpy() - valid_pred_log
        bias = pd.Series(resid).groupby(engineered.loc[valid_mask, dim].to_numpy()).mean()
        test_bias = engineered.loc[test_mask, dim].map(bias).fillna(0.0).to_numpy()
        results.append(evaluate(y_test_eur, test_pred_log + test_bias, f"LightGBM {dim}-bias-cal - test"))

    # --- Separate goalkeeper / outfield models vs one global model ---
    print("\n--- Position-group models (GK vs outfield) ---")
    global_valid_full = np.full(len(df), np.nan); global_valid_full[valid_mask.to_numpy()] = valid_pred_log
    global_test_full = np.full(len(df), np.nan); global_test_full[test_mask.to_numpy()] = test_pred_log
    pos_valid_full = np.full(len(df), np.nan); pos_test_full = np.full(len(df), np.nan)
    groups = [("Goalkeeper", engineered["position"] == "Goalkeeper"),
              ("Outfield", engineered["position"] != "Goalkeeper")]
    for gname, gmask in groups:
        g_train, g_valid, g_test = train_mask & gmask, valid_mask & gmask, test_mask & gmask
        g_model = train_lgb(params, X_lgb[g_train], y_log[g_train], X_lgb[g_valid], y_log[g_valid])
        print(f"{gname}: train {int(g_train.sum()):,} rows, best iteration {g_model.best_iteration}")
        pos_valid_full[g_valid.to_numpy()] = g_model.predict(X_lgb[g_valid], num_iteration=g_model.best_iteration)
        pos_test_full[g_test.to_numpy()] = g_model.predict(X_lgb[g_test], num_iteration=g_model.best_iteration)
        results.append(evaluate(y_eur[g_valid], pos_valid_full[g_valid.to_numpy()], f"PosModels {gname} - valid"))
        results.append(evaluate(y_eur[g_test], pos_test_full[g_test.to_numpy()], f"PosModels {gname} - test"))
        results.append(evaluate(y_eur[g_test], global_test_full[g_test.to_numpy()], f"Global {gname} - test (ref)"))
    results.append(evaluate(y_valid_eur, pos_valid_full[valid_mask.to_numpy()], "PosModels combined - valid"))
    results.append(evaluate(y_test_eur, pos_test_full[test_mask.to_numpy()], "PosModels combined - test"))

    # --- Ensemble: seeded LightGBM + XGBoost + CatBoost (log-space average) ---
    ensemble_test_log = None
    seed_models = [(RANDOM_STATE, model)]  # main level model is seed 42
    xgb = None
    cat = None
    if not args.skip_ensemble:
        print("\n--- Ensemble (LightGBM seeds + XGBoost + CatBoost) ---")
        seed_valid_logs = [valid_pred_log]
        seed_test_logs = [test_pred_log]
        for seed in (1, 7):
            seed_model = train_lgb(params, X_lgb[train_mask], y_train, X_lgb[valid_mask], y_valid, seed=seed)
            seed_models.append((seed, seed_model))
            seed_valid_logs.append(seed_model.predict(X_lgb[valid_mask], num_iteration=seed_model.best_iteration))
            seed_test_logs.append(seed_model.predict(X_lgb[test_mask], num_iteration=seed_model.best_iteration))
            print(f"LightGBM seed {seed}: best iteration {seed_model.best_iteration}")
        lgb_valid_log = np.mean(seed_valid_logs, axis=0)
        lgb_test_log = np.mean(seed_test_logs, axis=0)
        results.append(evaluate(y_test_eur, lgb_test_log, "LightGBM seed-avg - test"))

        X_xgb = X_lgb.copy()
        for col in CATEGORICAL_FEATURES:
            X_xgb[col] = X_lgb[col].cat.codes.astype(float)
        xgb = XGBRegressor(tree_method="hist", learning_rate=0.05, max_depth=6,
                           subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                           n_estimators=3000, early_stopping_rounds=100, random_state=RANDOM_STATE)
        xgb.fit(X_xgb[train_mask], y_train, eval_set=[(X_xgb[valid_mask], y_valid)], verbose=False)
        xgb_valid_log, xgb_test_log = xgb.predict(X_xgb[valid_mask]), xgb.predict(X_xgb[test_mask])
        results.append(evaluate(y_test_eur, xgb_test_log, "XGBoost - test"))

        X_cat = X_lgb.copy()
        for col in CATEGORICAL_FEATURES:
            X_cat[col] = X_lgb[col].astype("string").fillna("Missing").astype(str)
        cat = CatBoostRegressor(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=3,
                                loss_function="RMSE", random_seed=RANDOM_STATE, verbose=0,
                                od_type="Iter", od_wait=100)
        cat.fit(X_cat[train_mask], y_train, cat_features=CATEGORICAL_FEATURES,
                eval_set=(X_cat[valid_mask], y_valid), use_best_model=True, verbose=0)
        cat_valid_log, cat_test_log = cat.predict(X_cat[valid_mask]), cat.predict(X_cat[test_mask])
        results.append(evaluate(y_test_eur, cat_test_log, "CatBoost - test"))

        ens_valid_log = np.mean([lgb_valid_log, xgb_valid_log, cat_valid_log], axis=0)
        ens_test_log = np.mean([lgb_test_log, xgb_test_log, cat_test_log], axis=0)
        ensemble_test_log = ens_test_log
        results.append(evaluate(y_valid_eur, ens_valid_log, "Ensemble - valid"))
        results.append(evaluate(y_test_eur, ens_test_log, "Ensemble - test"))
        print(pd.DataFrame(results).to_string(index=False))

    importance = pd.DataFrame({
        "feature": model.feature_name(),
        "importance_gain": model.feature_importance(importance_type="gain"),
    }).sort_values("importance_gain", ascending=False)
    print("\nTop 10 features by gain:")
    print(importance.head(10).to_string(index=False))

    if args.save_artifacts:
        outdir = Path(args.save_artifacts)
        outdir.mkdir(parents=True, exist_ok=True)
        members = []
        for seed, seed_model in seed_models:
            seed_model.save_model(str(outdir / f"lightgbm_seed{seed}.txt"))
            members.append(f"lightgbm_seed{seed}")
        if xgb is not None:
            xgb.save_model(str(outdir / "xgboost.json"))
            members.append("xgboost")
        if cat is not None:
            cat.save_model(str(outdir / "catboost.cbm"))
            members.append("catboost")
        metadata = {
            "features": FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "categories": {col: [str(x) for x in X_lgb[col].cat.categories.tolist()]
                           for col in CATEGORICAL_FEATURES},
            "lgb_seeds": [seed for seed, _ in seed_models],
            "ensemble_members": members,
            "target": "log(market_value)",
            "notes": "Ensemble prediction = mean log-prediction of (LightGBM seed-average, XGBoost, CatBoost) for members present. Generated by train_model.py --save-artifacts.",
        }
        (outdir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"\nSaved inference artifacts ({', '.join(members)}) to {outdir}")

    if args.save_model:
        model.save_model(args.save_model)
        print(f"\nSaved model to {args.save_model}")
    if args.predictions:
        # Final saved predictions are the ensemble when it was trained (as in
        # notebook 03); the level LightGBM predictions are kept alongside.
        predictions = engineered.loc[test_mask, ["player_id", "player_name", "league", "season", "club_name"]].copy()
        predictions["actual_market_value"] = y_test_eur.to_numpy()
        if ensemble_test_log is not None:
            predictions["predicted_market_value"] = np.round(np.exp(ensemble_test_log)).astype(int)
            predictions["prediction_model"] = "ensemble_lgb_xgb_catboost"
        else:
            predictions["predicted_market_value"] = np.round(np.exp(test_pred_log)).astype(int)
            predictions["prediction_model"] = "lightgbm_level"
        predictions["predicted_level_market_value"] = np.round(np.exp(test_pred_log)).astype(int)
        predictions["valuation_date"] = engineered.loc[test_mask, "valuation_date"].to_numpy()
        predictions = predictions.sort_values("actual_market_value", ascending=False).reset_index(drop=True)
        predictions.to_csv(args.predictions, index=False)
        print(f"Saved test predictions ({predictions['prediction_model'].iloc[0]}) to {args.predictions}")


if __name__ == "__main__":
    main()
