import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from privacy_engine.config import load_policy
from privacy_engine.preprocess import preprocess_applications, print_eda_summary


def fit_eval_catboost(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_features: list[str],
    target_col: str,
    suppressed_col: str | None = None,
    random_state: int = 42,
    verbose: int = 0,
) -> tuple[float, dict[str, float]]:
    """Обучает CatBoost на стратифицированном сплите 64/16/20 (early_stopping по val, метрика на test)."""
    X = df[feature_cols].copy()
    y = df[target_col].astype(int)
    suppressed = (
        df[suppressed_col].to_numpy(dtype=bool)
        if suppressed_col is not None
        else np.zeros(len(df), dtype=bool)
    )

    for col in cat_features:
        X[col] = X[col].astype(str)

    X_train_val, X_test, y_train_val, y_test, sup_train_val, _ = train_test_split(
        X, y, suppressed, test_size=0.2, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val, sup_train, sup_val = train_test_split(
        X_train_val,
        y_train_val,
        sup_train_val,
        test_size=0.2,
        stratify=y_train_val,
        random_state=random_state,
    )

    # Подавленные записи исключаем только из train/val, в test оставляем для честного учёта цены подавления
    X_train_active = X_train[~sup_train]
    y_train_active = y_train[~sup_train]
    X_val_active = X_val[~sup_val]
    y_val_active = y_val[~sup_val]

    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        eval_metric="AUC",
        random_seed=random_state,
        thread_count=-1,
        verbose=verbose,
    )
    model.fit(
        X_train_active,
        y_train_active,
        cat_features=cat_features,
        eval_set=(X_val_active, y_val_active),
        early_stopping_rounds=50,
    )

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, y_pred_proba))
    raw_importances = {
        col: float(imp) for col, imp in zip(feature_cols, model.get_feature_importance())
    }
    return test_auc, raw_importances


def train_baseline_catboost(
    df: pd.DataFrame,
    numeric_qi: list[str],
    categorical_qi: list[str],
    sensitive_col: str,
    target_col: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """Обучает базовый CatBoost на сырых QI + SA и возвращает ROC-AUC и нормированные веса QI."""
    feature_cols = numeric_qi + categorical_qi + [sensitive_col]
    cat_features = categorical_qi + [sensitive_col]

    baseline_auc, raw_importances = fit_eval_catboost(
        df=df,
        feature_cols=feature_cols,
        cat_features=cat_features,
        target_col=target_col,
        suppressed_col=None,
        random_state=random_state,
        verbose=100,
    )

    qi_cols = numeric_qi + categorical_qi
    qi_total = sum(raw_importances[col] for col in qi_cols)
    qi_weights = {
        col: round(float(raw_importances[col] / qi_total), 4)
        if qi_total > 0
        else round(1.0 / len(qi_cols), 4)
        for col in qi_cols
    }

    return {
        "baseline_roc_auc": round(baseline_auc, 5),
        "raw_feature_importance": {k: round(float(v), 4) for k, v in raw_importances.items()},
        "normalized_qi_weights": qi_weights,
    }


def main() -> None:
    policy = load_policy("config/policy.yaml")
    raw_path = policy.dataset.raw_applications_path

    if not raw_path.exists():
        raise FileNotFoundError(f"Файл не найден: {raw_path.resolve()}")

    print(f"Загрузка данных из {raw_path}...")
    raw_df = pd.read_csv(raw_path)

    clean_df, eda_stats = preprocess_applications(raw_df, n_income_bins=8)
    print_eda_summary(eda_stats)

    processed_path = Path("data/processed/applications_clean.parquet")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(processed_path, index=False)
    print(f"Очищенная витрина сохранена в {processed_path}")

    ml_results = train_baseline_catboost(
        df=clean_df,
        numeric_qi=policy.quasi_identifiers.numeric,
        categorical_qi=policy.quasi_identifiers.categorical,
        sensitive_col=policy.sensitive_attribute.column,
        target_col=policy.dataset.target_col,
    )

    report_path = Path("reports/baseline_metrics.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"eda": eda_stats, "baseline_ml": ml_results}, f, ensure_ascii=False, indent=2)

    print("\n=== Baseline CatBoost Results ===")
    print(f"Baseline ROC-AUC: {ml_results['baseline_roc_auc']}")
    print("Нормированные веса QI для Mondrian:")
    for col, weight in sorted(
        ml_results["normalized_qi_weights"].items(), key=lambda x: x[1], reverse=True
    ):
        print(f"  - {col}: {weight:.4f}")
    print(f"\nОтчёт сохранён в {report_path}")


if __name__ == "__main__":
    main()
