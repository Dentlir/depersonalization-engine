from typing import Any

import numpy as np
import pandas as pd


def preprocess_applications(
    df: pd.DataFrame,
    n_income_bins: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    очищаем датасет и готовим признаки для Мондарина и обучения моделей
    возвращаем очищенный DataFrame и словарь со статистикой первичной разведки
    """
    data = df.copy()
    eda_stats: dict[str, Any] = {
        "raw_rows": len(data),
        "unique_clients": int(data["SK_ID_CURR"].nunique()),
        "target_default_rate": round(float(data["TARGET"].mean()), 4),
    }

    # 1. Возраст в годах (из отрицательных дней)
    data["AGE_YEARS"] = (-data["DAYS_BIRTH"] / 365.25).round(2)

    # 2. Обработка аномалии 365243 в стаже работы (плесень или безработные)
    anomaly_mask = data["DAYS_EMPLOYED"] == 365243
    eda_stats["employed_anomaly_count"] = int(anomaly_mask.sum())
    eda_stats["employed_anomaly_pct"] = round(float(anomaly_mask.mean() * 100), 2)

    data["IS_EMPLOYED_ANOMALY"] = anomaly_mask.astype(int)
    employed_days = data["DAYS_EMPLOYED"].replace(365243, np.nan)
    data["EMPLOYED_YEARS"] = (-employed_days / 365.25).clip(lower=0).round(2)

    # 3. Заполнение пропусков в числовых и категориальных QI
    # Для мондарина числовые QI не должны содержать NaN, это прям важно или плохо будет
    numeric_fill_cols = ["EMPLOYED_YEARS", "CNT_FAM_MEMBERS", "REGION_POPULATION_RELATIVE"]
    for col in numeric_fill_cols:
        if col in data.columns and data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    # Убираем редкий маркер XNA в поле CODE_GENDER где-то 4 строки на 307к строчек
    if "CODE_GENDER" in data.columns:
        data["CODE_GENDER"] = data["CODE_GENDER"].replace("XNA", "Unknown").fillna("Unknown")

    if "NAME_EDUCATION_TYPE" in data.columns:
        data["NAME_EDUCATION_TYPE"] = data["NAME_EDUCATION_TYPE"].fillna("Unknown")

    # 4. Дискретизация чувствительного атрибута (AMT_INCOME_TOTAL -> до n_income_bins корзин)
    # Используем квантили (qcut) с labels=False, чтобы duplicates="drop" не падал при совпадении границ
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
    """Отчёт первичной разведки"""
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