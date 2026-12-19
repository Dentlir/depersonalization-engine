import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from privacy_engine.config import load_policy
from privacy_engine.metrics import generate_audit_report
from privacy_engine.ml_eval import fit_eval_catboost
from privacy_engine.mondrian import UserLevelMondrian


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Форматирует DataFrame в Markdown-таблицу без внешней зависимости tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def evaluate_anonymized_catboost(
    anon_df: pd.DataFrame,
    numeric_qi: list[str],
    categorical_qi: list[str],
    sensitive_col: str,
    target_col: str,
    random_state: int = 42,
) -> float:
    """
    Переобучает CatBoost на обезличенной витрине (кодирование интервалов через _mean и _width)
    на том же разбиении train / val / test (64% / 16% / 20%), что и в Baseline.
    """
    num_features = [f"{col}_mean" for col in numeric_qi] + [f"{col}_width" for col in numeric_qi]
    cat_features = categorical_qi + [sensitive_col]
    feature_cols = num_features + cat_features

    test_auc, _ = fit_eval_catboost(
        df=anon_df,
        feature_cols=feature_cols,
        cat_features=cat_features,
        target_col=target_col,
        suppressed_col="is_suppressed",
        random_state=random_state,
        verbose=0,
    )
    return round(test_auc, 5)


def plot_experiment_results(
    summary_df: pd.DataFrame,
    per_col_comparison: dict[str, dict[str, float]],
    baseline_auc: float,
    qi_weights: dict[str, float],
    target_l_for_plots: int = 3,
    figures_dir: str | Path = "reports/figures",
) -> None:
    """Строит и сохраняет графики (300 DPI) для Главы 3 курсовой работы."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)

    df_l = summary_df[summary_df["l"] == target_l_for_plots].copy()
    mode_labels = {
        "classic": "Classic Mondrian",
        "feature_weighted": "Feature-Weighted Mondrian",
    }
    df_l["Алгоритм"] = df_l["mode"].map(mode_labels)

    # --- График 1: Качество ML (ROC-AUC) в зависимости от k ---
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=df_l,
        x="k",
        y="roc_auc",
        hue="Алгоритм",
        style="Алгоритм",
        markers=True,
        dashes=False,
        linewidth=2.5,
        markersize=8,
    )
    plt.axhline(
        baseline_auc,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline (сырые данные): {baseline_auc:.4f}",
    )
    plt.title(f"Деградация качества CatBoost (ROC-AUC) при l={target_l_for_plots} (Entropy)")
    plt.xlabel("Параметр k-анонимности (k)")
    plt.ylabel("ROC-AUC на тестовой выборке")
    plt.xticks(sorted(df_l["k"].unique()))
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_roc_auc_vs_k.png", dpi=300)
    plt.close()

    # --- График 2: Unweighted GCP vs ML-Weighted GCP ---
    _, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    sns.lineplot(
        data=df_l,
        x="k",
        y="unweighted_gcp",
        hue="Алгоритм",
        markers=True,
        style="Алгоритм",
        dashes=False,
        linewidth=2.2,
        ax=axes[0],
    )
    axes[0].set_title(f"Классический GCP (Unweighted), l={target_l_for_plots}")
    axes[0].set_xlabel("Параметр k")
    axes[0].set_ylabel("Потеря информации (GCP)")
    axes[0].set_xticks(sorted(df_l["k"].unique()))

    sns.lineplot(
        data=df_l,
        x="k",
        y="weighted_gcp",
        hue="Алгоритм",
        markers=True,
        style="Алгоритм",
        dashes=False,
        linewidth=2.2,
        ax=axes[1],
    )
    axes[1].set_title(f"ML-взвешенный GCP (Weighted), l={target_l_for_plots}")
    axes[1].set_xlabel("Параметр k")
    axes[1].set_xticks(sorted(df_l["k"].unique()))

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_gcp_vs_k.png", dpi=300)
    plt.close()

    # --- График 3: Потеря точности (NCP) по каждой колонке (при k=10, l=3) ---
    if "classic" in per_col_comparison and "feature_weighted" in per_col_comparison:
        rows = []
        # Сортируем колонки по убыванию важности для ML
        sorted_cols = sorted(qi_weights.keys(), key=lambda c: qi_weights[c], reverse=True)
        for col in sorted_cols:
            w_pct = qi_weights[col] * 100
            col_label = f"{col}\n(FI: {w_pct:.1f}%)"
            rows.append({
                "Признак": col_label,
                "Алгоритм": "Classic Mondrian",
                "NCP": per_col_comparison["classic"][col],
            })
            rows.append({
                "Признак": col_label,
                "Алгоритм": "Feature-Weighted Mondrian",
                "NCP": per_col_comparison["feature_weighted"][col],
            })

        col_df = pd.DataFrame(rows)
        plt.figure(figsize=(11, 5.5))
        sns.barplot(data=col_df, x="Признак", y="NCP", hue="Алгоритм")
        plt.title("Сравнение потери точности (NCP) по признакам (k=10, l=3)")
        plt.ylabel("NCP колонки (меньше = лучше)")
        plt.xlabel("Квази-идентификатор и его важность для CatBoost")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "fig3_per_column_ncp.png", dpi=300)
        plt.close()


def run_experiments() -> None:
    policy = load_policy("config/policy.yaml")

    with open("reports/baseline_metrics.json", "r", encoding="utf-8") as f:
        baseline_data = json.load(f)

    baseline_auc: float = baseline_data["baseline_ml"]["baseline_roc_auc"]
    qi_weights: dict[str, float] = baseline_data["baseline_ml"]["normalized_qi_weights"]

    raw_df = pd.read_parquet("data/processed/applications_clean.parquet")

    user_id_col = policy.dataset.user_id_col
    target_col = policy.dataset.target_col
    numeric_qi = policy.quasi_identifiers.numeric
    categorical_qi = policy.quasi_identifiers.categorical
    sensitive_col = policy.sensitive_attribute.column
    l_type = policy.privacy.l_diversity_type
    max_sup = policy.privacy.max_suppression_rate

    # Сетка экспериментов (для быстрого тестового прогона можно оставить l_values = [3])
    k_values = [5, 10, 20, 50]
    l_values = [2, 3, 4]
    modes: list[str] = ["classic", "feature_weighted"]

    results: list[dict[str, Any]] = []
    per_col_k10_l3: dict[str, dict[str, float]] = {}

    total_runs = len(k_values) * len(l_values) * len(modes)
    run_idx = 0

    for l_val in l_values:
        for k_val in k_values:
            for mode in modes:
                run_idx += 1
                t0 = time.perf_counter()
                print(f"[{run_idx}/{total_runs}] Запуск: mode={mode}, k={k_val}, l={l_val}...", flush=True)

                mondrian = UserLevelMondrian(
                    user_id_col=user_id_col,
                    numeric_qi=numeric_qi,
                    categorical_qi=categorical_qi,
                    sensitive_col=sensitive_col,
                    k=k_val,
                    l=l_val,
                    l_diversity_type=l_type,
                    mode=mode,  # type: ignore[arg-type]
                    feature_weights=qi_weights if mode == "feature_weighted" else None,
                    max_suppression_rate=max_sup,
                )
                m_res = mondrian.fit_transform(raw_df)
                anon_time = time.perf_counter() - t0

                # Переобучение CatBoost на обезличенных данных
                t_ml = time.perf_counter()
                anon_auc = evaluate_anonymized_catboost(
                    anon_df=m_res.anonymized_users,
                    numeric_qi=numeric_qi,
                    categorical_qi=categorical_qi,
                    sensitive_col=sensitive_col,
                    target_col=target_col,
                )
                ml_time = time.perf_counter() - t_ml
                delta_auc = round(anon_auc - baseline_auc, 5)
                print(
                    f"    -> готово: anon={anon_time:.1f}s, catboost={ml_time:.1f}s, "
                    f"classes={m_res.n_equivalence_classes:,}, ROC-AUC={anon_auc:.5f}",
                    flush=True,
                )

                # Аудит приватности и NCP
                report = generate_audit_report(
                    raw_df=raw_df,
                    anon_df=m_res.anonymized_users,
                    user_id_col=user_id_col,
                    numeric_qi=numeric_qi,
                    categorical_qi=categorical_qi,
                    sensitive_col=sensitive_col,
                    target_k=k_val,
                    target_l=l_val,
                    l_diversity_type=l_type,
                    mode=mode,
                    feature_weights=qi_weights,
                    max_suppression_rate=max_sup,
                    ml_metrics={
                        "baseline_roc_auc": baseline_auc,
                        "anonymized_roc_auc": anon_auc,
                        "delta_roc_auc": delta_auc,
                    },
                    output_dir="reports/runs",
                )

                if k_val == 10 and l_val == 3:
                    per_col_k10_l3[mode] = report["utility"]["per_column_ncp"]

                results.append({
                    "mode": mode,
                    "k": k_val,
                    "l": l_val,
                    "passed": report["privacy"]["gates"]["overall_passed"],
                    "k_min": report["privacy"]["metrics"]["k_min"],
                    "entropy_min": report["privacy"]["metrics"]["entropy_min"],
                    "prosecutor_risk": report["privacy"]["metrics"]["prosecutor_risk"],
                    "suppression_rate": report["privacy"]["metrics"]["suppression_rate"],
                    "n_classes": report["privacy"]["ec_size_stats"]["n_classes"],
                    "unweighted_gcp": report["utility"]["unweighted_gcp"],
                    "weighted_gcp": report["utility"]["weighted_gcp"],
                    "roc_auc": anon_auc,
                    "delta_roc_auc": delta_auc,
                    "anon_time_sec": round(anon_time, 2),
                })

    summary_df = pd.DataFrame(results)
    summary_csv = Path("reports/experiments_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    # Сохраняем готовую Markdown-таблицу для вставки в Главу 3
    summary_md = Path("reports/experiments_summary.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(_df_to_markdown(summary_df))

    plot_experiment_results(
        summary_df=summary_df,
        per_col_comparison=per_col_k10_l3,
        baseline_auc=baseline_auc,
        qi_weights=qi_weights,
        target_l_for_plots=3,
    )

    print(f"\nГотово! Сводная таблица: {summary_csv}")
    print("Графики сохранены в: reports/figures/")


if __name__ == "__main__":
    run_experiments()