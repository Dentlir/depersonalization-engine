from typing import Any

import numpy as np
import pandas as pd


def preprocess_applications(
    df: pd.DataFrame,
    n_income_bins: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Чистит витрину заявок, убирает аномалию стажа и бьёт доход на квантильные корзины."""
    data = df.copy()
    eda_stats: dict[str, Any] = {
        "raw_rows": len(data),
        "unique_clients": int(data["SK_ID_CURR"].nunique()),
        "target_default_rate": round(float(data["TARGET"].mean()), 4),
    }

    data["AGE_YEARS"] = (-data["DAYS_BIRTH"] / 365.25).round(2)

    # 365243 — заглушка для пенсионеров/безработных; без очистки размах стажа ~1000 лет
    anomaly_mask = data["DAYS_EMPLOYED"] == 365243
    eda_stats["employed_anomaly_count"] = int(anomaly_mask.sum())
    eda_stats["employed_anomaly_pct"] = round(float(anomaly_mask.mean() * 100), 2)

    data["IS_EMPLOYED_ANOMALY"] = anomaly_mask.astype(int)
    employed_days = data["DAYS_EMPLOYED"].replace(365243, np.nan)
    data["EMPLOYED_YEARS"] = (-employed_days / 365.25).clip(lower=0).round(2)

    # Mondrian не допускает NaN в числовых осях — закрываем медианой
    for col in ("EMPLOYED_YEARS", "CNT_FAM_MEMBERS", "REGION_POPULATION_RELATIVE"):
        if col in data.columns and data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    if "CODE_GENDER" in data.columns:
        data["CODE_GENDER"] = data["CODE_GENDER"].replace("XNA", "Unknown").fillna("Unknown")

    if "NAME_EDUCATION_TYPE" in data.columns:
        data["NAME_EDUCATION_TYPE"] = data["NAME_EDUCATION_TYPE"].fillna("Unknown")

    # labels=False нужен, чтобы duplicates="drop" не падал с ValueError при совпадении квантилей
    bin_codes, bin_edges = pd.qcut(
        data["AMT_INCOME_TOTAL"],
        q=n_income_bins,
        labels=False,
        retbins=True,
        duplicates="drop",
    )
    data["AMT_INCOME_BIN"] = bin_codes.map(lambda code: f"Income_Bin_{int(code) + 1}")

    eda_stats["income_bin_edges"] = [round(float(x), 2) for x in bin_edges]
    eda_stats["income_bin_counts"] = data["AMT_INCOME_BIN"].value_counts().to_dict()

    return data, eda_stats


def print_eda_summary(stats: dict[str, Any]) -> None:
    print("\n=== EDA Summary (Home Credit: application_train) ===")
    print(f"Всего строк:             {stats['raw_rows']:,}")
    print(f"Уникальных клиентов:     {stats['unique_clients']:,}")
    print(f"Доля дефолтов (TARGET):  {stats['target_default_rate'] * 100:.2f}%")
    print(
        f"Аномалия 365243 (стаж):  {stats['employed_anomaly_count']:,} "
        f"({stats['employed_anomaly_pct']}%)"
    )
    print(f"Границы корзин дохода:   {stats['income_bin_edges']}")
    print("====================================================\n")
