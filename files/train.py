"""Clean data, compare models, tune the best one, evaluate on unseen data and save it."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import (KFold, ParameterGrid, RandomizedSearchCV,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from common import (DATA, EDUCATION, ENGINEERED, MODEL, NOMINAL, NUMERIC, RAW,
                    REPORTS, TARGET, add_features)

MODELS = {
    "Baseline (mean)": (DummyRegressor(), {}),
    "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (
        RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1),
        {"max_depth": [None, 10, 16], "min_samples_leaf": [1, 3, 5, 10], "max_features": [.5, .8, 1.0]}),
    "Gradient Boosting": (
        HistGradientBoostingRegressor(learning_rate=.05, max_leaf_nodes=15, random_state=42),
        {"learning_rate": [.02, .05, .1], "max_iter": [100, 200, 400],
         "max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [10, 20, 40]}),
}


def build(model):
    """Preprocessing + model in one pipeline, so there is no data leakage."""
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC + ENGINEERED),
        ("edu", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OrdinalEncoder(categories=[EDUCATION],
                                                    handle_unknown="use_encoded_value",
                                                    unknown_value=-1))]), ["education"]),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), NOMINAL),
    ])
    pipe = Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])
    # Salary is skewed and effects are multiplicative, so learn log(salary)
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def main():
    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    df = pd.read_csv(DATA).drop_duplicates().dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    train, test = train_test_split(df, test_size=0.2, random_state=42)

    # Remove likely data-entry errors; thresholds come from TRAINING data only
    medians = train.groupby("job_level")[TARGET].median()

    def clean(part):
        limit = 2.5 * part["job_level"].map(medians).fillna(medians.max())
        return part[part[TARGET] <= limit]

    n_before = len(train), len(test)
    train, test = clean(train), clean(test)
    print(f"Outliers removed: train {n_before[0] - len(train)}, test {n_before[1] - len(test)}")
    X_train, y_train, X_test, y_test = train[RAW], train[TARGET], test[RAW], test[TARGET]

    cv = KFold(5, shuffle=True, random_state=42)
    rows = []
    for name, (model, _) in MODELS.items():
        s = cross_validate(build(model), X_train, y_train, cv=cv,
                           scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
        rows.append({"model": name, "cv_mae": -s["test_mae"].mean(), "cv_r2": s["test_r2"].mean()})
    table = pd.DataFrame(rows).sort_values("cv_mae")
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    print("\n5-fold cross-validation:\n", table.round(3).to_string(index=False))

    best_name = table.iloc[0]["model"]
    model, grid = MODELS[best_name]
    search = RandomizedSearchCV(
        build(model), {f"regressor__model__{k}": v for k, v in grid.items()},
        n_iter=min(12, len(ParameterGrid(grid))), cv=cv,
        scoring="neg_mean_absolute_error", random_state=42)
    search.fit(X_train, y_train)
    best = search.best_estimator_

    pred = best.predict(X_test)
    # 80% prediction range from out-of-fold relative errors
    oof = cross_val_predict(best, X_train, y_train, cv=cv)
    low, high = np.quantile(y_train / oof, [0.10, 0.90])
    metrics = {
        "best_model": best_name,
        "best_params": search.best_params_,
        "test_mae_lpa": round(float(mean_absolute_error(y_test, pred)), 3),
        "test_rmse_lpa": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "test_r2": round(float(r2_score(y_test, pred)), 3),
        "test_mape_pct": round(float(mean_absolute_percentage_error(y_test, pred) * 100), 2),
        "range_coverage_pct": round(float(np.mean((y_test >= pred * low) & (y_test <= pred * high)) * 100), 1),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nTest results:\n", json.dumps(metrics, indent=2))

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, s=8, alpha=.4, color="#2f6f8f")
    top = max(y_test.max(), pred.max())
    plt.plot([0, top], [0, top], "k--", lw=1)
    plt.xlabel("Actual (LPA)"); plt.ylabel("Predicted (LPA)"); plt.title("Actual vs predicted")
    plt.tight_layout(); plt.savefig(REPORTS / "actual_vs_predicted.png", dpi=110); plt.close()

    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42,
                                 scoring="neg_mean_absolute_error")
    pd.Series(imp.importances_mean, index=RAW).sort_values().plot.barh(figsize=(8, 5), color="#2f6f8f")
    plt.title("Feature importance (rise in error when shuffled)")
    plt.tight_layout(); plt.savefig(REPORTS / "feature_importance.png", dpi=110); plt.close()

    joblib.dump({"model": best, "low": float(low), "high": float(high)}, MODEL)
    print("Model saved to", MODEL)


if __name__ == "__main__":
    main()
