from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MondrianResult:
    """Результат работы User-level Mondrian."""

    anonymized_users: pd.DataFrame  # Обобщённая таблица уникальных клиентов
    user_mapping: pd.DataFrame      # Маппинг user_id -> ec_id + обобщённые QI (для проекции на транзакции)
    suppressed_count: int           # Количество подавленных клиентов
    suppression_rate: float         # Фактическая доля подавления
    n_equivalence_classes: int      # Число сформированных классов эквивалентности


class UserLevelMondrian:
    """
    Реализация классического и Feature-Weighted User-level алгоритма Mondrian
    с проверкой Distinct / Entropy l-diversity и подавлением экстремальных выбросов.
    """

    def __init__(
        self,
        user_id_col: str,
        numeric_qi: list[str],
        categorical_qi: list[str],
        sensitive_col: str,
        k: int = 10,
        l: int = 3,
        l_diversity_type: Literal["distinct", "entropy"] = "entropy",
        mode: Literal["classic", "feature_weighted"] = "feature_weighted",
        feature_weights: dict[str, float] | None = None,
        max_suppression_rate: float = 0.03,
    ) -> None:
        self.user_id_col = user_id_col
        self.numeric_qi = numeric_qi
        self.categorical_qi = categorical_qi
        self.qi_cols = numeric_qi + categorical_qi
        self.sensitive_col = sensitive_col
        self.k = k
        self.l = l
        self.l_diversity_type = l_diversity_type
        self.mode = mode
        self.max_suppression_rate = max_suppression_rate

        # Веса для выбора оси разбиения
        if mode == "feature_weighted" and feature_weights:
            self.weights = {col: float(feature_weights.get(col, 1.0)) for col in self.qi_cols}
        else:
            self.weights = {col: 1.0 for col in self.qi_cols}

    def _check_l_diversity(self, sa_codes: np.ndarray) -> bool:
        """Проверяет условие l-разнообразия для среза закодированных значений SA."""
        counts = np.bincount(sa_codes)
        counts = counts[counts > 0]

        if len(counts) < self.l:
            return False

        if self.l_diversity_type == "distinct":
            return True

        # Entropy l-diversity: -sum(p * log2(p)) >= log2(l)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs))
        return bool(entropy >= np.log2(self.l) - 1e-12)

    def _get_outlier_mask(self, df: pd.DataFrame) -> np.ndarray:
        """
        Выявляет экстремальные выбросы по числовым QI (в пределах max_suppression_rate),
        чтобы единичные аномалии не растягивали границы классов эквивалентности.
        """
        n_rows = len(df)
        if self.max_suppression_rate <= 0 or not self.numeric_qi:
            return np.zeros(n_rows, dtype=bool)

        # Нормированное отклонение от медианы по каждому числовому QI (устойчивый z-score)
        max_scores = np.zeros(n_rows, dtype=np.float64)
        for col in self.numeric_qi:
            vals = df[col].to_numpy(dtype=np.float64)
            med = np.median(vals)
            iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
            scale = iqr if iqr > 0 else (np.std(vals) or 1.0)
            score = np.abs(vals - med) / scale
            max_scores = np.maximum(max_scores, score)

        # Подавляем только явные выбросы (score > 3.5), но не больше лимита max_suppression_rate
        candidate_mask = max_scores > 3.5
        max_suppress = int(n_rows * self.max_suppression_rate)
        if max_suppress <= 0:
            return np.zeros(n_rows, dtype=bool)

        if candidate_mask.sum() <= max_suppress:
            return candidate_mask

        # Если кандидатов больше лимита — подавляем самые экстремальные
        threshold = np.partition(max_scores, n_rows - max_suppress)[n_rows - max_suppress]
        mask = max_scores >= threshold
        # Гарантируем точное соблюдение лимита при равных значениях на границе
        if mask.sum() > max_suppress:
            top_indices = np.argsort(max_scores)[-max_suppress:]
            mask = np.zeros(n_rows, dtype=bool)
            mask[top_indices] = True
        return mask

    def fit_transform(self, df: pd.DataFrame) -> MondrianResult:
        """
        Выполняет User-level анонимизацию таблицы уникальных клиентов.
        """
        if df[self.user_id_col].duplicated().any():
            raise ValueError(
                f"Таблица должна быть агрегирована до уникальных {self.user_id_col} (User-level)."
            )

        work_df = df.reset_index(drop=True)
        nan_cols = [col for col in self.numeric_qi if work_df[col].isna().any()]
        if nan_cols:
            raise ValueError(f"Числовые QI не должны содержать NaN: {nan_cols}")

        n_total = len(work_df)

        # 1. Подавление экстремальных выбросов (Suppression)
        suppressed_mask = self._get_outlier_mask(work_df)
        active_indices = np.where(~suppressed_mask)[0]

        # 2. Подготовка NumPy-массивов для быстрого разбиения
        num_arrays: dict[str, np.ndarray] = {}
        num_global_spans: dict[str, float] = {}
        for col in self.numeric_qi:
            arr = work_df[col].to_numpy(dtype=np.float64)
            num_arrays[col] = arr
            span = float(arr[active_indices].max() - arr[active_indices].min())
            num_global_spans[col] = span if span > 0 else 1.0

        cat_arrays: dict[str, np.ndarray] = {}
        cat_global_uniques: dict[str, int] = {}
        cat_vocab: dict[str, np.ndarray] = {}
        for col in self.categorical_qi:
            codes, uniques = pd.factorize(work_df[col].astype(str), sort=True)
            cat_arrays[col] = codes
            cat_vocab[col] = uniques.to_numpy()
            n_uniq = len(np.unique(codes[active_indices]))
            cat_global_uniques[col] = max(n_uniq, 1)

        sa_codes, _ = pd.factorize(work_df[self.sensitive_col].astype(str))

        if len(active_indices) < self.k or not self._check_l_diversity(sa_codes[active_indices]):
            raise ValueError(
                f"Исходная выборка не удовлетворяет базовым условиям k={self.k}, l={self.l}."
            )

        # 3. Итеративное разбиение Mondrian
        partitions: list[np.ndarray] = []
        stack: list[np.ndarray] = [active_indices]

        while stack:
            idx = stack.pop()
            if len(idx) < 2 * self.k:
                partitions.append(idx)
                continue

            # Оцениваем приоритет всех осей QI (с учётом весов Feature Importance)
            axis_scores: list[tuple[float, str, bool]] = []
            for col in self.numeric_qi:
                vals = num_arrays[col][idx]
                span = float(vals.max() - vals.min())
                if span > 0:
                    norm_span = span / num_global_spans[col]
                    axis_scores.append((norm_span * self.weights[col], col, True))

            for col in self.categorical_qi:
                n_uniq = len(np.unique(cat_arrays[col][idx]))
                if n_uniq > 1:
                    norm_span = (n_uniq - 1) / max(cat_global_uniques[col] - 1, 1)
                    axis_scores.append((norm_span * self.weights[col], col, False))

            # Сортируем оси от самого высокого приоритета к низкому
            axis_scores.sort(key=lambda x: x[0], reverse=True)

            split_done = False
            for _, col, is_numeric in axis_scores:
                if is_numeric:
                    vals = num_arrays[col][idx]
                    median = float(np.median(vals))
                    left_mask = vals <= median
                    # Если медиана совпадает с максимумом, пробуем строгое неравенство
                    if left_mask.all():
                        left_mask = vals < median
                    left_idx = idx[left_mask]
                    right_idx = idx[~left_mask]
                else:
                    codes = cat_arrays[col][idx]
                    uniq_codes, counts = np.unique(codes, return_counts=True)
                    # Делим категории по частоте примерно пополам
                    order = np.argsort(counts)[::-1]
                    left_cats: set[int] = set()
                    left_count = 0
                    half = len(idx) / 2
                    for c_idx in order:
                        if left_count < half:
                            left_cats.add(int(uniq_codes[c_idx]))
                            left_count += int(counts[c_idx])
                    left_mask = np.isin(codes, list(left_cats))
                    left_idx = idx[left_mask]
                    right_idx = idx[~left_mask]

                # Проверка «светофора»: обе половины должны пройти k-анонимность и l-разнообразие
                if (
                    len(left_idx) >= self.k
                    and len(right_idx) >= self.k
                    and self._check_l_diversity(sa_codes[left_idx])
                    and self._check_l_diversity(sa_codes[right_idx])
                ):
                    stack.append(right_idx)
                    stack.append(left_idx)
                    split_done = True
                    break

            if not split_done:
                partitions.append(idx)

        # 4. Сборка обобщённой витрины (через NumPy-массивы без медленного .loc в цикле)
        ec_id_arr = np.full(n_total, -1, dtype=np.int64)

        num_min_arrs = {col: np.full(n_total, np.nan, dtype=np.float64) for col in self.numeric_qi}
        num_max_arrs = {col: np.full(n_total, np.nan, dtype=np.float64) for col in self.numeric_qi}
        num_mean_arrs = {col: np.full(n_total, np.nan, dtype=np.float64) for col in self.numeric_qi}
        num_width_arrs = {col: np.full(n_total, np.nan, dtype=np.float64) for col in self.numeric_qi}
        num_str_arrs = {col: np.full(n_total, "*", dtype=object) for col in self.numeric_qi}

        cat_str_arrs = {col: np.full(n_total, "*", dtype=object) for col in self.categorical_qi}
        cat_vocab_str = {
            col: [str(v) for v in cat_vocab[col]] for col in self.categorical_qi
        }

        for ec_id, idx in enumerate(partitions):
            ec_id_arr[idx] = ec_id

            for col in self.numeric_qi:
                vals = num_arrays[col][idx]
                v_min = round(float(vals.min()), 4)
                v_max = round(float(vals.max()), 4)
                v_mean = round((v_min + v_max) / 2.0, 4)
                v_width = round(v_max - v_min, 4)

                num_min_arrs[col][idx] = v_min
                num_max_arrs[col][idx] = v_max
                num_mean_arrs[col][idx] = v_mean
                num_width_arrs[col][idx] = v_width
                num_str_arrs[col][idx] = f"[{v_min}..{v_max}]"

            for col in self.categorical_qi:
                uniq_codes = np.unique(cat_arrays[col][idx])
                if len(uniq_codes) == cat_global_uniques[col]:
                    gen_val = "*"
                else:
                    vocab = cat_vocab_str[col]
                    gen_val = " | ".join(vocab[c] for c in uniq_codes)
                cat_str_arrs[col][idx] = gen_val

        anon_df = work_df.copy()
        anon_df["ec_id"] = ec_id_arr
        anon_df["is_suppressed"] = suppressed_mask

        for col in self.numeric_qi:
            anon_df[f"{col}_min"] = num_min_arrs[col]
            anon_df[f"{col}_max"] = num_max_arrs[col]
            anon_df[f"{col}_mean"] = num_mean_arrs[col]
            anon_df[f"{col}_width"] = num_width_arrs[col]
            anon_df[col] = num_str_arrs[col]

        for col in self.categorical_qi:
            anon_df[col] = cat_str_arrs[col]

        # Маппинг для проекции на транзакции (installments_payments.csv)
        mapping_cols = [self.user_id_col, "ec_id", "is_suppressed"] + self.qi_cols
        user_mapping = anon_df[mapping_cols].copy()

        suppressed_count = int(suppressed_mask.sum())
        return MondrianResult(
            anonymized_users=anon_df,
            user_mapping=user_mapping,
            suppressed_count=suppressed_count,
            suppression_rate=round(suppressed_count / n_total, 5),
            n_equivalence_classes=len(partitions),
        )

    @staticmethod
    def project_to_transactions(
        transactions_df: pd.DataFrame,
        user_mapping: pd.DataFrame,
        user_id_col: str = "SK_ID_CURR",
        drop_suppressed: bool = True,
    ) -> pd.DataFrame:
        """
        Этап 2 User-level анонимизации: проецирует границы QI уникальных клиентов
        на таблицу транзакций/платежей и удаляет явный client_id перед публикацией.
        """
        merged = transactions_df.merge(user_mapping, on=user_id_col, how="inner")
        if drop_suppressed:
            merged = merged[~merged["is_suppressed"]].copy()
        return merged.drop(columns=[user_id_col])