import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd


def calculate_ncp(
    raw_df: pd.DataFrame,
    anon_df: pd.DataFrame,
    numeric_qi: list[str],
    categorical_qi: list[str],
    feature_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Вычисляет классический (невзвешенный) и ML-взвешенный NCP / GCP.
    Подавленным строкам (is_suppressed == True) жёстко присваивается штраф NCP = 1.0.
    """
    suppressed_mask = anon_df["is_suppressed"].to_numpy(dtype=bool)
    n_total = len(anon_df)
    qi_cols = numeric_qi + categorical_qi

    per_column_ncp: dict[str, float] = {}

    # 1. Числовые QI: (max - min) / global_span
    for col in numeric_qi:
        global_span = float(raw_df[col].max() - raw_df[col].min())
        col_ncp = np.ones(n_total, dtype=np.float64)  # По умолчанию 1.0 (для подавленных)

        if global_span > 0:
            active_width = anon_df.loc[~suppressed_mask, f"{col}_width"].to_numpy(dtype=np.float64)
            col_ncp[~suppressed_mask] = np.clip(active_width / global_span, 0.0, 1.0)
        else:
            col_ncp[~suppressed_mask] = 0.0

        per_column_ncp[col] = round(float(col_ncp.mean()), 5)

    # 2. Категориальные QI: |leaves(u)| / |leaves(T)| (векторизованно по уникальным строкам)
    for col in categorical_qi:
        total_leaves = max(int(raw_df[col].astype(str).nunique()), 1)
        col_ncp = np.ones(n_total, dtype=np.float64)

        active_series = anon_df.loc[~suppressed_mask, col].astype(str)
        unique_vals = active_series.unique()

        val_to_ncp: dict[str, float] = {}
        for val in unique_vals:
            if val == "*":
                val_to_ncp[val] = 1.0
            else:
                n_leaves = len(val.split(" | "))
                val_to_ncp[val] = 0.0 if n_leaves <= 1 else min(n_leaves / total_leaves, 1.0)

        col_ncp[~suppressed_mask] = active_series.map(val_to_ncp).to_numpy(dtype=np.float64)
        per_column_ncp[col] = round(float(col_ncp.mean()), 5)

    # 3. Свёртка до GCP (Global Certainty Penalty)
    unweighted_gcp = float(np.mean(list(per_column_ncp.values()))) if qi_cols else 0.0

    if feature_weights:
        weight_sum = sum(float(feature_weights.get(c, 0.0)) for c in qi_cols)
        if weight_sum > 0:
            weighted_gcp = sum(
                per_column_ncp[c] * (float(feature_weights.get(c, 0.0)) / weight_sum)
                for c in qi_cols
            )
        else:
            weighted_gcp = unweighted_gcp
    else:
        weighted_gcp = unweighted_gcp

    return {
        "unweighted_gcp": round(unweighted_gcp, 5),
        "weighted_gcp": round(weighted_gcp, 5),
        "per_column_ncp": per_column_ncp,
    }


def evaluate_privacy_gates(
    anon_df: pd.DataFrame,
    user_id_col: str,
    sensitive_col: str,
    target_k: int,
    target_l: int,
    l_diversity_type: Literal["distinct", "entropy"] = "entropy",
    max_suppression_rate: float = 0.03,
) -> dict[str, Any]:
    """
    Проверяет фактические метрики приватности (User-level k, l, энтропия, риски)
    и выносит вердикт Pass/Fail по каждому критерию.
    """
    n_total = len(anon_df)
    suppressed_count = int(anon_df["is_suppressed"].sum())
    suppression_rate = suppressed_count / n_total if n_total > 0 else 0.0

    active_df = anon_df[~anon_df["is_suppressed"]]
    n_active = len(active_df)

    if n_active == 0:
        raise ValueError("Все записи подавлены — невозможно рассчитать метрики приватности.")

    # Размеры классов эквивалентности по уникальным клиентам (User-level)
    ec_user_counts = active_df.groupby("ec_id")[user_id_col].nunique()
    k_min = int(ec_user_counts.min())
    n_classes = len(ec_user_counts)

    # Векторизованный расчёт Distinct l и Entropy l по каждому классу эквивалентности
    sa_counts = (
        active_df.groupby(["ec_id", sensitive_col], observed=True)
        .size()
        .rename("cnt")
        .reset_index()
    )
    ec_totals = sa_counts.groupby("ec_id")["cnt"].transform("sum")
    sa_counts["p"] = sa_counts["cnt"] / ec_totals
    sa_counts["h_term"] = -sa_counts["p"] * np.log2(sa_counts["p"])

    l_distinct_per_ec = sa_counts.groupby("ec_id")[sensitive_col].nunique()
    entropy_per_ec = sa_counts.groupby("ec_id")["h_term"].sum()

    l_min_distinct = int(l_distinct_per_ec.min())
    h_min = float(entropy_per_ec.min())
    h_threshold = float(np.log2(target_l))

    # Модели рисков
    prosecutor_risk = 1.0 / k_min
    marketer_risk = n_classes / n_active

    # Ворота допуска (Pass / Fail)
    k_passed = k_min >= target_k
    l_passed = (
        (h_min >= h_threshold - 1e-9)
        if l_diversity_type == "entropy"
        else (l_min_distinct >= target_l)
    )
    suppression_passed = suppression_rate <= max_suppression_rate + 1e-9

    return {
        "gates": {
            "k_anonymity_passed": k_passed,
            "l_diversity_passed": l_passed,
            "suppression_passed": suppression_passed,
            "overall_passed": bool(k_passed and l_passed and suppression_passed),
        },
        "metrics": {
            "k_min": k_min,
            "l_min_distinct": l_min_distinct,
            "entropy_min": round(h_min, 4),
            "entropy_threshold": round(h_threshold, 4),
            "prosecutor_risk": round(prosecutor_risk, 5),
            "marketer_risk": round(marketer_risk, 5),
            "suppressed_count": suppressed_count,
            "suppression_rate": round(suppression_rate, 5),
        },
        "ec_size_stats": {
            "n_classes": n_classes,
            "min": int(ec_user_counts.min()),
            "median": float(ec_user_counts.median()),
            "max": int(ec_user_counts.max()),
        },
    }


def generate_audit_report(
    raw_df: pd.DataFrame,
    anon_df: pd.DataFrame,
    user_id_col: str,
    numeric_qi: list[str],
    categorical_qi: list[str],
    sensitive_col: str,
    target_k: int,
    target_l: int,
    l_diversity_type: Literal["distinct", "entropy"] = "entropy",
    mode: str = "feature_weighted",
    feature_weights: dict[str, float] | None = None,
    max_suppression_rate: float = 0.03,
    ml_metrics: dict[str, float] | None = None,
    output_dir: str | Path = "reports",
) -> dict[str, Any]:
    """
    Собирает полный отчёт аудита витрины и сохраняет его в JSON и Markdown.
    """
    privacy = evaluate_privacy_gates(
        anon_df=anon_df,
        user_id_col=user_id_col,
        sensitive_col=sensitive_col,
        target_k=target_k,
        target_l=target_l,
        l_diversity_type=l_diversity_type,
        max_suppression_rate=max_suppression_rate,
    )
    utility = calculate_ncp(
        raw_df=raw_df,
        anon_df=anon_df,
        numeric_qi=numeric_qi,
        categorical_qi=categorical_qi,
        feature_weights=feature_weights,
    )

    report: dict[str, Any] = {
        "config": {
            "mode": mode,
            "target_k": target_k,
            "target_l": target_l,
            "l_diversity_type": l_diversity_type,
            "max_suppression_rate": max_suppression_rate,
        },
        "privacy": privacy,
        "utility": utility,
        "ml_validation": ml_metrics or {},
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"audit_{mode}_k{target_k}_l{target_l}"

    # 1. Сохранение JSON
    json_path = out_path / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 2. Сохранение Markdown-отчёта
    md_path = out_path / f"{stem}.md"
    gates = privacy["gates"]
    pm = privacy["metrics"]
    ec = privacy["ec_size_stats"]
    status = "PASS" if gates["overall_passed"] else "FAIL"

    md_lines = [
        f"# Отчёт аудита обезличивания витрины ({status})",
        "",
        f"- **Алгоритм:** `{mode}`",
        f"- **Политика:** `k={target_k}`, `l={target_l}` (`{l_diversity_type}`), `max_suppression={max_suppression_rate:.1%}`",
        "",
        "## 1. Ворота приватности (User-level)",
        "| Метрика | Значение | Статус |",
        "|---|---|---|",
        f"| Минимальный размер класса ($k_{{min}}$) | {pm['k_min']} | {'PASS' if gates['k_anonymity_passed'] else 'FAIL'} |",
        f"| Минимальное $l$ (Distinct) | {pm['l_min_distinct']} | - |",
        f"| Минимальная энтропия ($H_{{min}}$ / порог) | {pm['entropy_min']} / {pm['entropy_threshold']} | {'PASS' if gates['l_diversity_passed'] else 'FAIL'} |",
        f"| Доля подавления (Suppression) | {pm['suppression_rate']:.2%} ({pm['suppressed_count']:,} кл.) | {'PASS' if gates['suppression_passed'] else 'FAIL'} |",
        f"| Риск Прокурора ($1/k_{{min}}$) | {pm['prosecutor_risk']:.2%} | - |",
        f"| Риск Маркетолога (средний) | {pm['marketer_risk']:.4%} | - |",
        "",
        "## 2. Потеря информации (NCP / GCP)",
        f"- **Классический GCP (Unweighted):** `{utility['unweighted_gcp']:.5f}`",
        f"- **Взвешенный GCP (ML-Weighted):** `{utility['weighted_gcp']:.5f}`",
        f"- **Классов эквивалентности:** `{ec['n_classes']:,}` (размер: min={ec['min']}, median={ec['median']}, max={ec['max']})",
        "",
        "| Квази-идентификатор (QI) | NCP колонки |",
        "|---|---|",
    ]

    for col, val in sorted(utility["per_column_ncp"].items(), key=lambda x: x[1], reverse=True):
        md_lines.append(f"| `{col}` | {val:.5f} |")

    if ml_metrics:
        md_lines.extend([
            "",
            "## 3. Валидация на ML (CatBoost)",
            f"- **Baseline ROC-AUC:** `{ml_metrics.get('baseline_roc_auc')}`",
            f"- **Anonymized ROC-AUC:** `{ml_metrics.get('anonymized_roc_auc')}`",
            f"- **Деградация ($\\Delta$ ROC-AUC):** `{ml_metrics.get('delta_roc_auc')}`",
        ])

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report