import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from privacy_engine.config import load_policy
from privacy_engine.mondrian import UserLevelMondrian

TX_REQUIRED_COLS = [
    "SK_ID_CURR",
    "NUM_INSTALMENT_NUMBER",
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
]


@dataclass
class _RunningAgg:
    """Потоковый аккумулятор бизнес-агрегатов без загрузки всей таблицы в RAM."""

    rows: int = 0
    amt_payment_sum: float = 0.0
    amt_payment_count: int = 0
    amt_instalment_sum: float = 0.0
    amt_instalment_count: int = 0
    late_count: int = 0
    late_denom: int = 0

    def update(self, df: pd.DataFrame) -> None:
        self.rows += len(df)

        pay = df["AMT_PAYMENT"]
        self.amt_payment_sum += float(pay.sum(skipna=True))
        self.amt_payment_count += int(pay.notna().sum())

        inst = df["AMT_INSTALMENT"]
        self.amt_instalment_sum += float(inst.sum(skipna=True))
        self.amt_instalment_count += int(inst.notna().sum())

        valid_dates = df["DAYS_ENTRY_PAYMENT"].notna() & df["DAYS_INSTALMENT"].notna()
        chunk_valid = int(valid_dates.sum())
        if chunk_valid > 0:
            self.late_denom += chunk_valid
            late_mask = (
                df.loc[valid_dates, "DAYS_ENTRY_PAYMENT"]
                > df.loc[valid_dates, "DAYS_INSTALMENT"]
            )
            self.late_count += int(late_mask.sum())

    def to_metrics(self) -> dict[str, float]:
        mean_payment = (
            self.amt_payment_sum / self.amt_payment_count if self.amt_payment_count else 0.0
        )
        mean_instalment = (
            self.amt_instalment_sum / self.amt_instalment_count
            if self.amt_instalment_count
            else 0.0
        )
        late_rate = self.late_count / self.late_denom if self.late_denom else 0.0
        return {
            "mean_amt_payment": round(mean_payment, 4),
            "mean_amt_instalment": round(mean_instalment, 4),
            "late_payment_rate": round(late_rate, 6),
        }


def compute_mape_pct(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return round(abs(after - before) / abs(before) * 100.0, 4)


def run_transactions_projection(
    policy_path: str | Path = "config/policy.yaml",
    clean_applications_path: str | Path = "data/processed/applications_clean.parquet",
    baseline_metrics_path: str | Path = "reports/baseline_metrics.json",
    output_dir: str | Path = "reports",
    k: int | None = None,
    l_val: int | None = None,
    mode: str | None = None,
    chunksize: int = 500_000,
) -> dict[str, Any]:
    """Проецирует User-level Mondrian на полный installments_payments.csv чанками и считает MAPE."""
    t_total_start = time.perf_counter()

    policy = load_policy(policy_path)
    run_k = policy.privacy.k if k is None else k
    run_l = policy.privacy.l if l_val is None else l_val
    run_mode = policy.privacy.mondrian_mode if mode is None else mode

    user_id_col = policy.dataset.user_id_col
    installments_path = policy.dataset.raw_installments_path
    if not installments_path.exists():
        raise FileNotFoundError(f"Файл транзакций не найден: {installments_path.resolve()}")

    with open(baseline_metrics_path, encoding="utf-8") as f:
        qi_weights: dict[str, float] = json.load(f)["baseline_ml"]["normalized_qi_weights"]

    clean_df = pd.read_parquet(clean_applications_path)

    t_anon_start = time.perf_counter()
    mondrian = UserLevelMondrian(
        user_id_col=user_id_col,
        numeric_qi=policy.quasi_identifiers.numeric,
        categorical_qi=policy.quasi_identifiers.categorical,
        sensitive_col=policy.sensitive_attribute.column,
        k=run_k,
        l=run_l,
        l_diversity_type=policy.privacy.l_diversity_type,
        mode=run_mode,  # type: ignore[arg-type]
        feature_weights=qi_weights if run_mode == "feature_weighted" else None,
        max_suppression_rate=policy.privacy.max_suppression_rate,
    )
    m_res = mondrian.fit_transform(clean_df)
    anon_time_sec = time.perf_counter() - t_anon_start

    user_mapping = m_res.user_mapping
    known_user_ids = set(user_mapping[user_id_col].to_numpy())

    t_proj_start = time.perf_counter()
    total_raw_rows = 0
    chunks_processed = 0
    before_agg = _RunningAgg()
    after_agg = _RunningAgg()
    ec_ids_seen: set[int] = set()

    reader = pd.read_csv(
        installments_path,
        usecols=TX_REQUIRED_COLS,
        chunksize=chunksize,
    )

    for chunk in reader:
        chunks_processed += 1
        total_raw_rows += len(chunk)

        matched_chunk = chunk[chunk[user_id_col].isin(known_user_ids)]
        before_agg.update(matched_chunk)

        projected_chunk = UserLevelMondrian.project_to_transactions(
            transactions_df=matched_chunk,
            user_mapping=user_mapping,
            user_id_col=user_id_col,
            drop_suppressed=True,
        )
        if user_id_col in projected_chunk.columns:
            raise AssertionError(
                f"Нарушение приватности: колонка {user_id_col} осталась после проекции."
            )

        after_agg.update(projected_chunk)
        ec_ids_seen.update(int(v) for v in projected_chunk["ec_id"].unique())

    projection_time_sec = time.perf_counter() - t_proj_start
    total_time_sec = time.perf_counter() - t_total_start

    matched_rows = before_agg.rows
    projected_rows = after_agg.rows
    dropped_rows = matched_rows - projected_rows
    dropped_pct = round(dropped_rows / matched_rows * 100.0, 4) if matched_rows else 0.0

    before_metrics = before_agg.to_metrics()
    after_metrics = after_agg.to_metrics()

    business_comparison = {
        "mean_amt_payment": {
            "before": before_metrics["mean_amt_payment"],
            "after": after_metrics["mean_amt_payment"],
            "mape_pct": compute_mape_pct(
                before_metrics["mean_amt_payment"], after_metrics["mean_amt_payment"]
            ),
        },
        "mean_amt_instalment": {
            "before": before_metrics["mean_amt_instalment"],
            "after": after_metrics["mean_amt_instalment"],
            "mape_pct": compute_mape_pct(
                before_metrics["mean_amt_instalment"], after_metrics["mean_amt_instalment"]
            ),
        },
        "late_payment_rate": {
            "before": before_metrics["late_payment_rate"],
            "after": after_metrics["late_payment_rate"],
            "mape_pct": compute_mape_pct(
                before_metrics["late_payment_rate"], after_metrics["late_payment_rate"]
            ),
        },
    }

    report: dict[str, Any] = {
        "config": {
            "mode": run_mode,
            "k": run_k,
            "l": run_l,
            "l_diversity_type": policy.privacy.l_diversity_type,
            "max_suppression_rate": policy.privacy.max_suppression_rate,
            "chunksize": chunksize,
        },
        "user_level_summary": {
            "total_clients": len(clean_df),
            "suppressed_clients": m_res.suppressed_count,
            "client_suppression_rate_pct": round(m_res.suppression_rate * 100.0, 2),
            "n_equivalence_classes": m_res.n_equivalence_classes,
            "ec_classes_present_in_transactions": len(ec_ids_seen),
        },
        "transactions_summary": {
            "total_raw_rows": total_raw_rows,
            "matched_train_rows_before_suppression": matched_rows,
            "projected_rows_after_suppression": projected_rows,
            "dropped_suppressed_rows": dropped_rows,
            "dropped_suppressed_pct": dropped_pct,
            "user_id_removed": True,
            "chunks_processed": chunks_processed,
        },
        "timing_sec": {
            "mondrian_fit_transform_sec": round(anon_time_sec, 2),
            "projection_stream_sec": round(projection_time_sec, 2),
            "total_sec": round(total_time_sec, 2),
        },
        "business_aggregates": business_comparison,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "transactions_projection.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_path = out_dir / "transactions_projection.md"
    pay_cmp = business_comparison["mean_amt_payment"]
    inst_cmp = business_comparison["mean_amt_instalment"]
    late_cmp = business_comparison["late_payment_rate"]

    md_lines = [
        "# Отчёт User-level проекции на полную таблицу платежей (`installments_payments.csv`)",
        "",
        "## 1. Конфигурация промышленного прогона",
        f"- **Алгоритм:** `{run_mode}` (User-level Mondrian)",
        (
            f"- **Политика приватности:** `k={run_k}`, `l={run_l}` "
            f"(`{policy.privacy.l_diversity_type}`), "
            f"`max_suppression_rate={policy.privacy.max_suppression_rate:.1%}`"
        ),
        f"- **Размер чанка потоковой обработки:** `{chunksize:,}` строк",
        f"- **Удаление прямого идентификатора (`{user_id_col}`):** подтверждено для всех чанков",
        "",
        "## 2. Объёмы данных и производительность",
        "| Показатель | Значение |",
        "| :--- | ---: |",
        f"| Всего строк в `installments_payments.csv` | {total_raw_rows:,} |",
        f"| Строк клиентов из `application_train.csv` (до подавления) | {matched_rows:,} |",
        f"| Строк после User-level проекции (после подавления) | {projected_rows:,} |",
        f"| Отсеяно транзакций подавленных клиентов | {dropped_rows:,} ({dropped_pct:.2f}%) |",
        (
            f"| Классов эквивалентности всего / в транзакциях | "
            f"{m_res.n_equivalence_classes:,} / {len(ec_ids_seen):,} |"
        ),
        f"| Время User-level Mondrian (307 511 клиентов) | {anon_time_sec:.2f} сек |",
        (
            f"| Время потоковой проекции транзакций ({chunks_processed} чанков) | "
            f"{projection_time_sec:.2f} сек |"
        ),
        f"| Суммарное время выполнения | {total_time_sec:.2f} сек |",
        "",
        "## 3. Сравнение бизнес-агрегатов «До / После» (MAPE)",
        "| Бизнес-метрика | До подавления | После проекции | MAPE (%) |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| Средний платёж (`AMT_PAYMENT`) | {pay_cmp['before']:,.2f} | "
            f"{pay_cmp['after']:,.2f} | {pay_cmp['mape_pct']:.4f}% |"
        ),
        (
            f"| Средняя плановая сумма (`AMT_INSTALMENT`) | {inst_cmp['before']:,.2f} | "
            f"{inst_cmp['after']:,.2f} | {inst_cmp['mape_pct']:.4f}% |"
        ),
        (
            f"| Доля просроченных платежей (`DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT`) | "
            f"{late_cmp['before'] * 100:.4f}% | {late_cmp['after'] * 100:.4f}% | "
            f"{late_cmp['mape_pct']:.4f}% |"
        ),
        "",
        (
            "> Примечание: доля просроченных платежей рассчитана по записям с заполненными "
            "полями `DAYS_ENTRY_PAYMENT` и `DAYS_INSTALMENT`."
        ),
    ]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n=== User-level Transactions Projection Summary ===")
    print(f"Всего строк в installments_payments.csv: {total_raw_rows:,}")
    print(f"Сматчено с application_train.csv:        {matched_rows:,}")
    print(f"После проекции (drop_suppressed=True):   {projected_rows:,}")
    print(f"Отсеяно транзакций:                      {dropped_rows:,} ({dropped_pct:.2f}%)")
    print(
        f"Время обработки (всего / проекция):      "
        f"{total_time_sec:.2f}s / {projection_time_sec:.2f}s"
    )
    print(f"MAPE (AMT_PAYMENT):                      {pay_cmp['mape_pct']:.4f}%")
    print(f"MAPE (AMT_INSTALMENT):                   {inst_cmp['mape_pct']:.4f}%")
    print(f"MAPE (Late payment rate):                {late_cmp['mape_pct']:.4f}%")
    print(f"Отчёты сохранены: {json_path} и {md_path}\n")

    return report


def main() -> None:
    run_transactions_projection()


if __name__ == "__main__":
    main()
