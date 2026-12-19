import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from privacy_engine.config import PolicyConfig, load_policy
from privacy_engine.metrics import evaluate_privacy_gates
from privacy_engine.mondrian import UserLevelMondrian
from privacy_engine.preprocess import preprocess_applications


def _make_synthetic_users(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(1, n + 1),
        "TARGET": rng.integers(0, 2, size=n),
        "AGE_YEARS": rng.uniform(20, 65, size=n).round(2),
        "EMPLOYED_YEARS": rng.uniform(0, 25, size=n).round(2),
        "CODE_GENDER": rng.choice(["F", "M"], size=n),
        "AMT_INCOME_BIN": [f"Income_Bin_{(i % 4) + 1}" for i in range(n)],
    })


@pytest.mark.parametrize("mode", ["classic", "feature_weighted"])
def test_mondrian_k_l_invariants_and_nan_guard(mode: str) -> None:
    df = _make_synthetic_users(120)
    mondrian = UserLevelMondrian(
        user_id_col="SK_ID_CURR",
        numeric_qi=["AGE_YEARS", "EMPLOYED_YEARS"],
        categorical_qi=["CODE_GENDER"],
        sensitive_col="AMT_INCOME_BIN",
        k=5,
        l=3,
        l_diversity_type="entropy",
        mode=mode,  # type: ignore[arg-type]
        feature_weights={"AGE_YEARS": 0.6, "EMPLOYED_YEARS": 0.3, "CODE_GENDER": 0.1},
        max_suppression_rate=0.05,
    )
    result = mondrian.fit_transform(df)
    privacy = evaluate_privacy_gates(
        anon_df=result.anonymized_users,
        user_id_col="SK_ID_CURR",
        sensitive_col="AMT_INCOME_BIN",
        target_k=5,
        target_l=3,
        l_diversity_type="entropy",
        max_suppression_rate=0.05,
    )

    assert privacy["gates"]["overall_passed"] is True
    assert privacy["metrics"]["k_min"] >= 5
    assert privacy["metrics"]["entropy_min"] >= np.log2(3) - 1e-4

    # Проверка защиты от NaN в числовых QI
    df_with_nan = df.copy()
    df_with_nan.loc[0, "AGE_YEARS"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mondrian.fit_transform(df_with_nan)


def test_mondrian_max_suppress_zero_no_crash() -> None:
    df = _make_synthetic_users(20)
    # Явный экстремальный выброс при max_suppress = int(20 * 0.03) == 0
    df.loc[0, "AGE_YEARS"] = 999.0

    mondrian = UserLevelMondrian(
        user_id_col="SK_ID_CURR",
        numeric_qi=["AGE_YEARS", "EMPLOYED_YEARS"],
        categorical_qi=["CODE_GENDER"],
        sensitive_col="AMT_INCOME_BIN",
        k=5,
        l=2,
        l_diversity_type="entropy",
        mode="classic",
        max_suppression_rate=0.03,
    )
    result = mondrian.fit_transform(df)

    assert result.suppressed_count == 0
    assert result.suppression_rate == 0.0
    assert result.n_equivalence_classes >= 1


def test_project_to_transactions() -> None:
    df = _make_synthetic_users(60)
    # Заведомо создаём выброс, который попадёт под подавление (max_suppress = 6)
    df.loc[0, "AGE_YEARS"] = 5000.0

    mondrian = UserLevelMondrian(
        user_id_col="SK_ID_CURR",
        numeric_qi=["AGE_YEARS", "EMPLOYED_YEARS"],
        categorical_qi=["CODE_GENDER"],
        sensitive_col="AMT_INCOME_BIN",
        k=5,
        l=2,
        max_suppression_rate=0.10,
    )
    result = mondrian.fit_transform(df)
    assert result.suppressed_count >= 1

    suppressed_id = int(
        result.user_mapping.loc[result.user_mapping["is_suppressed"], "SK_ID_CURR"].iloc[0]
    )
    active_id = int(
        result.user_mapping.loc[~result.user_mapping["is_suppressed"], "SK_ID_CURR"].iloc[0]
    )

    tx = pd.DataFrame({
        "SK_ID_CURR": [suppressed_id, active_id, active_id],
        "AMT_PAYMENT": [100.0, 250.0, 300.0],
    })
    projected = UserLevelMondrian.project_to_transactions(tx, result.user_mapping, drop_suppressed=True)

    assert "SK_ID_CURR" not in projected.columns
    assert len(projected) == 2
    assert not projected["is_suppressed"].any()
    assert {"ec_id", "AGE_YEARS", "EMPLOYED_YEARS", "CODE_GENDER", "AMT_PAYMENT"}.issubset(
        projected.columns
    )


def test_policy_config_validation() -> None:
    policy = load_policy("config/policy.yaml")
    assert policy.privacy.k >= policy.privacy.l
    assert policy.quasi_identifiers.all_columns == (
        policy.quasi_identifiers.numeric + policy.quasi_identifiers.categorical
    )

    raw = policy.model_dump()

    # l > k должно отклоняться
    bad_lk = {**raw, "privacy": {**raw["privacy"], "k": 3, "l": 5}}
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate(bad_lk)

    # Пустой список QI должен отклоняться
    bad_qi = {**raw, "quasi_identifiers": {"numeric": [], "categorical": []}}
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate(bad_qi)


def test_preprocess_qcut_duplicate_edges() -> None:
    raw_df = pd.DataFrame({
        "SK_ID_CURR": range(1, 21),
        "TARGET": [0, 1] * 10,
        "DAYS_BIRTH": [-10000 - i * 100 for i in range(20)],
        "DAYS_EMPLOYED": [365243 if i < 4 else -1000 - i * 50 for i in range(20)],
        "CNT_FAM_MEMBERS": [2.0] * 19 + [np.nan],
        "REGION_POPULATION_RELATIVE": [0.02] * 20,
        "CODE_GENDER": ["XNA"] + ["F", "M"] * 9 + ["F"],
        "NAME_EDUCATION_TYPE": [None] + ["Higher education"] * 19,
        # Почти все доходы одинаковы -> qcut(q=8, duplicates="drop") сократит число корзин
        "AMT_INCOME_TOTAL": [100_000.0] * 18 + [200_000.0, 300_000.0],
    })

    clean_df, stats = preprocess_applications(raw_df, n_income_bins=8)

    assert clean_df["AMT_INCOME_BIN"].str.startswith("Income_Bin_").all()
    assert stats["employed_anomaly_count"] == 4
    assert not clean_df["EMPLOYED_YEARS"].isna().any()
    assert not clean_df["CNT_FAM_MEMBERS"].isna().any()
    assert "XNA" not in set(clean_df["CODE_GENDER"])
