# depersonalization-engine

**Программный комплекс обезличивания и автоматизированного аудита приватности финансовых витрин данных** (Python-пакет `fintech-privacy-engine`, модуль `privacy_engine`).

Реализует двухэтапный **User-level Mondrian** (в классическом и признаково-взвешенном режимах **Feature-Weighted Mondrian**) с совместным контролем $k$-анонимности, Distinct / Entropy $l$-разнообразия и ограниченного подавления экстремальных выбросов, потоковую проекцию классов эквивалентности на многомиллионные таблицы транзакций, а также количественную оценку компромисса «приватность — аналитическая полезность» на задаче кредитного скоринга (**CatBoost**).

> **Стек:** Python `>=3.11,<3.14` · `uv` · Pandas · NumPy · PyArrow (Parquet) · CatBoost · scikit-learn · Pydantic v2 · Matplotlib / Seaborn · Jupyter · Pytest · Ruff · Лицензия: [MIT](LICENSE)

---

## Содержание

1. [Постановка задачи и правовая рамка](#1-постановка-задачи-и-правовая-рамка)
2. [Научная методология и алгоритмы](#2-научная-методология-и-алгоритмы)
3. [Архитектура и структура репозитория](#3-архитектура-и-структура-репозитория)
4. [Декларативная политика приватности (`config/policy.yaml`)](#4-декларативная-политика-приватности-configpolicyyaml)
5. [Установка и воспроизведение](#5-установка-и-воспроизведение)
6. [Экспериментальные результаты](#6-экспериментальные-результаты)
   - [6.1. Базовая модель и нормированные веса QI](#61-базовая-модель-и-нормированные-веса-qi)
   - [6.2. Сетка из 24 экспериментов: Classic vs Feature-Weighted](#62-сетка-из-24-экспериментов-classic-vs-feature-weighted)
   - [6.3. Полная User-level проекция на 13,6 млн платежей и MAPE](#63-полная-user-level-проекция-на-136-млн-платежей-и-mape)
7. [Инженерный аудит и оптимизация производительности](#7-инженерный-аудит-и-оптимизация-производительности)
8. [Авторы, цитирование и лицензия](#8-авторы-цитирование-и-лицензия)

---

## 1. Постановка задачи и правовая рамка

При публикации финансовых витрин для внутреннего обмена в экосистеме, партнёрского скоринга и открытых исследовательских наборов данных необходимо защитить субъектов от атак переидентификации (*record linkage*) и раскрытия чувствительных атрибутов (*attribute disclosure*), сохраняя предсказательную силу признаков для моделей машинного обучения.

В Российской Федерации оборот таких витрин регулируется:
- **Федеральным законом от 27.07.2006 № 152-ФЗ «О персональных данных»** (в ред. ФЗ № 233-ФЗ от 08.08.2024, правила формирования обезличенных составов для ЕИП НСУД);
- **Приказом Роскомнадзора от 19.06.2025 № 140** (вступил в силу 1 сентября 2025 года — обязательные требования и методы обезличивания, раздельное хранение исходных данных, таблиц соответствия и обезличенных витрин);
- **Статьёй 26 Федерального закона от 02.12.1990 № 395-1 «О банках и банковской деятельности»** (банковская тайна, запрещающая передачу и продажу исходных клиентских баз третьим лицам).

В многотабличных банковских базах одному клиенту (`SK_ID_CURR`) соответствуют десятки строк в журналах платежей (`installments_payments.csv`). Классическая построчная (*row-level*) анонимизация нарушает формальные гарантии приватности из-за повторения одного субъекта в одном классе эквивалентности, а равновесное обобщение признаков приводит к ощутимой деградации качества скоринга при строгих значениях $k$.

---

## 2. Научная методология и алгоритмы

1. **Предобработка и очистка аномалий (`preprocess.py`):**
   - перевод отрицательных смещений `DAYS_BIRTH` и `DAYS_EMPLOYED` в годы (`AGE_YEARS`, `EMPLOYED_YEARS`);
   - выявление и нейтрализация системной заглушки `DAYS_EMPLOYED = 365243` (**55 374 записи, 18,01% выборки** — пенсионеры/безработные) с сохранением бинарного флага `IS_EMPLOYED_ANOMALY`; без этой очистки размах стажа растягивается до ~1000 лет и искажает разбиения и метрику NCP;
   - медианная импутация пропусков в числовых квази-идентификаторах и замена редкого маркера `XNA` в `CODE_GENDER` на `Unknown`;
   - квантильная дискретизация непрерывного чувствительного атрибута `AMT_INCOME_TOTAL` на 8 доходных корзин (`AMT_INCOME_BIN`) через `pd.qcut(..., labels=False, duplicates="drop")` для корректного расчёта энтропии.

2. **Двухэтапный User-level Mondrian (`mondrian.py`):**
   - **Этап 1 (уровень уникального клиента):** подавление экстремальных числовых выбросов по устойчивому z-score относительно медианы и межквартильного размаха ($\text{score} > 3.5$) в пределах квоты `max_suppression_rate` ($\le 3\%$), затем итеративное стековое разбиение пространства квази-идентификаторов с проверкой $k$-анонимности и $l$-разнообразия в обеих дочерних ветвях.
   - **Этап 2 (потоковая проекция на транзакции):** `UserLevelMondrian.project_to_transactions()` переносит `ec_id` и обобщённые границы QI на многострочный журнал платежей, отсеивает транзакции подавленных клиентов и удаляет прямой идентификатор `SK_ID_CURR`.

3. **Feature-Weighted Mondrian (научная новизна):**
   - в классическом режиме (`classic`) все оси QI имеют вес $w_c = 1.0$;
   - в признаково-взвешенном режиме (`feature_weighted`) приоритет выбора оси разбиения вычисляется как $\text{span}_{\text{norm}}(c) \cdot w_c$, где $w_c$ — нормированный Feature Importance базового классификатора CatBoost ($\sum_{c \in QI} w_c = 1$). Наиболее информативные для скоринга признаки дробятся точнее за счёт более крупного обобщения второстепенных признаков.

4. **Независимый аудит приватности и потерь информации (`metrics.py`):**
   - **Ворота допуска (Privacy Gates, `PASS` / `FAIL`):**
     - $k$-анонимность: $k_{\min} = \min_{ec} |U(ec)| \ge k$;
     - Entropy $l$-разнообразие: $H_{\min} = \min_{ec} \left(-\sum_s p_s \log_2 p_s\right) \ge \log_2(l)$ (либо Distinct $l$: $|S(ec)| \ge l$);
     - квота подавления: $r_{\text{sup}} \le r_{\max}$.
   - **Риски переидентификации:** риск Прокурора ($R_{\text{pros}} = 1 / k_{\min}$) и средний риск Маркетолога ($R_{\text{mark}} = |EC| / N_{\text{active}}$).
   - **Потеря информации:** поколоночный NCP (подавленным записям назначается максимальный штраф `1.0`), классический `unweighted_gcp` и ML-взвешенный `weighted_gcp`.

5. **Чистая ML-валидация без утечки данных (`ml_eval.py`, `experiments.py`):**
   - единая функция `fit_eval_catboost()` со стратифицированным разбиением **64% `train` / 16% `val` / 20% `test`** (`random_state=42`);
   - `early_stopping_rounds=50` работает строго по `val`, подавленные записи исключаются только из `train` и `val`, числовые интервалы кодируются парами `<col>_mean` и `<col>_width`, а финальный `ROC-AUC` вычисляется однократно на изолированной `test`.

---

## 3. Архитектура и структура репозитория

```text
depersonalization-engine/
├── config/
│   └── policy.yaml                    # Декларативная политика приватности (k, l, QI, SA, suppression)
├── data/                              # Локальные CSV Home Credit и Parquet (исключены из Git через .gitignore)
│   ├── raw/
│   │   ├── application_train.csv      # 307 511 уникальных клиентов (Home Credit Default Risk)
│   │   └── installments_payments.csv  # 13 605 401 строка истории платежей (~700 МБ)
│   └── processed/
│       └── applications_clean.parquet # Очищенная клиентская витрина
├── notebooks/
│   └── privacy_engine_showcase.ipynb  # Презентационный ноутбук (EDA, Baseline, Mondrian, 2D-heatmap, MAPE)
├── reports/
│   ├── baseline_metrics.json          # Статистика EDA, Baseline ROC-AUC и нормированные веса QI
│   ├── experiments_summary.csv        # Сводная таблица всех 24 экспериментов
│   ├── experiments_summary.md         # Markdown-сводка сетки экспериментов
│   ├── transactions_projection.json   # Результаты полной потоковой проекции (13,6 млн строк, JSON)
│   ├── transactions_projection.md     # Отчёт проекции платежей и MAPE бизнес-агрегатов (Markdown)
│   ├── figures/                       # Графики 300 DPI (fig1–fig3)
│   └── runs/                          # 48 файлов пошагового аудита audit_<mode>_k<k>_l<l>.{json,md}
├── src/
│   └── privacy_engine/
│       ├── __init__.py                # Версия пакета (__version__)
│       ├── config.py                  # Pydantic v2 схемы политики и load_policy()
│       ├── preprocess.py              # Очистка аномалии 365243, импутация NaN, qcut дохода
│       ├── mondrian.py                # UserLevelMondrian (classic / feature_weighted) и проекция
│       ├── metrics.py                 # NCP/GCP, Privacy Gates, риски Прокурора/Маркетолога, отчёты
│       ├── ml_eval.py                 # fit_eval_catboost(), train_baseline_catboost(), CLI baseline
│       ├── experiments.py             # Сетка 24 экспериментов, таблицы и графики 300 DPI
│       └── project_transactions.py    # Потоковая проекция 13,6 млн платежей чанками по 500k и MAPE
├── tests/
│   └── test_privacy_engine.py         # 6 автотестов инвариантов приватности, валидации и предобработки
├── AUTHORS.md                         # Сведения об авторах проекта
├── CITATION.cff                       # Метаданные цитирования для GitHub
├── LICENSE                            # Лицензия MIT
├── pyproject.toml                     # Описание пакета fintech-privacy-engine, зависимостей, ruff и pytest
├── uv.lock                            # Зафиксированные версии зависимостей
└── README.md
```

### Справочник программных модулей

| Модуль | Основные классы и функции | Назначение |
| :--- | :--- | :--- |
| `privacy_engine.config` | `PolicyConfig`, `DatasetConfig`, `PrivacyParams`, `QuasiIdentifiersConfig`, `SensitiveAttributeConfig`, `load_policy()` | Загрузка и строгая Pydantic-валидация `config/policy.yaml` ($k \ge 2$, $l \le k$, непустой список QI) |
| `privacy_engine.preprocess` | `preprocess_applications()`, `print_eda_summary()` | Преобразование дат, очистка аномалии `365243`, импутация пропусков, квантильная дискретизация дохода |
| `privacy_engine.mondrian` | `UserLevelMondrian`, `MondrianResult` | Классический и Feature-Weighted User-level Mondrian, подавление выбросов, проекция на транзакции |
| `privacy_engine.metrics` | `calculate_ncp()`, `evaluate_privacy_gates()`, `generate_audit_report()` | Расчёт поколоночного NCP, Unweighted/Weighted GCP, проверка Privacy Gates, экспорт JSON и Markdown |
| `privacy_engine.ml_eval` | `fit_eval_catboost()`, `train_baseline_catboost()`, `main()` | Предобработка витрины, обучение Baseline CatBoost (64/16/20) и расчёт нормированных весов QI |
| `privacy_engine.experiments` | `evaluate_anonymized_catboost()`, `plot_experiment_results()`, `run_experiments()` | Прогон сетки 24 конфигураций `(mode, k, l)`, аудит, сохранение сводных таблиц и графиков 300 DPI |
| `privacy_engine.project_transactions` | `_RunningAgg`, `compute_mape_pct()`, `run_transactions_projection()`, `main()` | Потоковая User-level проекция на полный `installments_payments.csv` (чанки по 500k) и расчёт MAPE |

---

## 4. Декларативная политика приватности (`config/policy.yaml`)

Параметры обезличивания вынесены в [config/policy.yaml](config/policy.yaml) и проверяются моделью `PolicyConfig` до старта вычислений:
- `dataset`: `user_id_col` (`SK_ID_CURR`), `target_col` (`TARGET`) и пути к исходным CSV.
- `privacy`: `k` ($\ge 2$), `l` ($\ge 1$, инвариант $l \le k$), `l_diversity_type` (`entropy` / `distinct`), `max_suppression_rate` (`0.03`), `mondrian_mode` (`feature_weighted` / `classic`).
- `quasi_identifiers`: числовые (`AGE_YEARS`, `EMPLOYED_YEARS`, `REGION_POPULATION_RELATIVE`, `CNT_FAM_MEMBERS`) и категориальные (`CODE_GENDER`, `NAME_EDUCATION_TYPE`).
- `sensitive_attribute`: `AMT_INCOME_BIN` (8 доходных корзин).

---

## 5. Установка и воспроизведение

### 5.1. Подготовка окружения

1. Клонировать репозиторий и установить зафиксированные зависимости через `uv`:
   ```bash
   git clone https://github.com/Dentlir/depersonalization-engine.git
   cd depersonalization-engine
   uv sync
   ```
2. Скачать открытый датасет [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk) и поместить два файла в `data/raw/`:
   - `data/raw/application_train.csv`
   - `data/raw/installments_payments.csv`

*(Все итоговые отчёты и графики уже сохранены в `reports/`, поэтому запускать тесты и просматривать результаты можно сразу после `uv sync`.)*

### 5.2. Запуск конвейера

```bash
# 1. Предобработка витрины и обучение базовой модели CatBoost (Baseline)
uv run python -m privacy_engine.ml_eval

# 2. Полная сетка из 24 экспериментов (k ∈ {5, 10, 20, 50}, l ∈ {2, 3, 4}, classic vs feature_weighted)
uv run python -m privacy_engine.experiments

# 3. Потоковая User-level проекция на полный installments_payments.csv (13,6 млн строк) и расчёт MAPE
uv run python -m privacy_engine.project_transactions

# 4. Модульные тесты (6/6) и статический анализ кода
uv run pytest
uv run ruff check src tests

# 5. Интерактивная демонстрация в Jupyter-ноутбуке
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/privacy_engine_showcase.ipynb
```

---

## 6. Экспериментальные результаты

Набор данных: **Home Credit Default Risk** (`application_train.csv` — `307 511` уникальных клиентов, доля дефолтов `TARGET = 1` равна **8,07%**; `installments_payments.csv` — `13 605 401` строка платежей).

### 6.1. Базовая модель и нормированные веса QI

- **Baseline CatBoost ROC-AUC (отложенная выборка `test` 20%):** `0.64866` (модель обучена строго на 6 QI + `AMT_INCOME_BIN`).

| Квази-идентификатор (QI) | Тип | Raw CatBoost FI | Нормированный вес ($w_c$) |
| :--- | :--- | ---: | ---: |
| `REGION_POPULATION_RELATIVE` | Числовой | 22.8562 | 0.2436 |
| `AGE_YEARS` | Числовой | 20.2451 | 0.2157 |
| `NAME_EDUCATION_TYPE` | Категориальный | 17.7073 | 0.1887 |
| `EMPLOYED_YEARS` | Числовой | 17.3509 | 0.1849 |
| `CODE_GENDER` | Категориальный | 9.9435 | 0.1060 |
| `CNT_FAM_MEMBERS` | Числовой | 5.7360 | 0.0611 |

### 6.2. Сетка из 24 экспериментов: Classic vs Feature-Weighted

Все **24 из 24** конфигураций (`k ∈ {5, 10, 20, 50}`, `l ∈ {2, 3, 4}`, `classic` / `feature_weighted`) прошли независимый аудит Privacy Gates со статусом **`PASS`** при фактической доле подавления `3.00%` (`9 225` клиентов). Полная таблица приведена в [reports/experiments_summary.md](reports/experiments_summary.md).

**Срез по центральному уровню разнообразия $l = 3$ (Entropy, порог $\log_2 3 \approx 1.5850$):**

| Режим | $k$ | Риск Прокурора | Классов EC | Unweighted GCP | ML-Weighted GCP | CatBoost ROC-AUC | $\Delta$ ROC-AUC | Время, с |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic` | 5 | 0.20 | 37 474 | 0.04670 | 0.05154 | 0.62764 | -0.02102 | 12.94 |
| `feature_weighted` | 5 | 0.20 | 37 329 | 0.04801 | 0.04929 | 0.62729 | -0.02137 | 13.34 |
| `classic` | 10 | 0.10 | 21 431 | 0.05193 | 0.05818 | 0.62683 | -0.02183 | 7.61 |
| `feature_weighted` | 10 | 0.10 | 21 295 | 0.05394 | 0.05506 | 0.62478 | -0.02388 | 7.79 |
| `classic` | 20 | 0.05 | 10 814 | 0.06017 | 0.06837 | 0.62434 | -0.02432 | 4.94 |
| `feature_weighted` | 20 | 0.05 | 10 746 | 0.06299 | 0.06364 | 0.63099 | -0.01767 | 2.92 |
| `classic` | 50 | 0.02 | 4 260 | 0.07443 | 0.08543 | 0.62416 | -0.02450 | 1.97 |
| `feature_weighted` | 50 | 0.02 | 4 322 | 0.07980 | 0.07919 | 0.63338 | -0.01528 | 1.96 |

**Ключевые выводы:**
- По метрике `ML-Weighted GCP` режим `feature_weighted` опережает `classic` во всех **12 из 12** пар $(k, l)$, сокращая поколоночный NCP главных предикторов при $k=50, l=3$: `REGION_POPULATION_RELATIVE` на **−27,3%**, `NAME_EDUCATION_TYPE` на **−17,2%**, `AGE_YEARS` на **−15,0%**.
- При строгих промышленных ограничениях приватности ($k = 20$ и $k = 50$, риск Прокурора 5% и 2%) `feature_weighted` уверенно побеждает по `ROC-AUC`: **+0.00665** при $k = 20, l = 3$ и **+0.00922** при $k = 50, l = 3$ (компенсируя **37,6%** деградации скоринга).
- Умеренный рост `ROC-AUC` у `feature_weighted` на участке $k = 10 \to 50$ (`0.62478` → `0.63338`) отражает эффект регуляризации через огрубление (*binning*) второстепенных признаков при сохранении точности ведущих предикторов.

![Зависимость ROC-AUC от параметра k](reports/figures/fig1_roc_auc_vs_k.png)

![Сравнение Unweighted и ML-Weighted GCP](reports/figures/fig2_gcp_vs_k.png)

![Поколоночный штраф NCP по квази-идентификаторам](reports/figures/fig3_per_column_ncp.png)

### 6.3. Полная User-level проекция на 13,6 млн платежей и MAPE

Промышленный прогон (`feature_weighted`, $k = 50$, $l = 3$, чанки по `500 000` строк, полный отчёт — в [reports/transactions_projection.md](reports/transactions_projection.md)):

| Показатель объёма / производительности | Значение |
| :--- | ---: |
| Всего строк в `installments_payments.csv` | 13 605 401 |
| Строк клиентов из `application_train.csv` (до подавления) | 11 591 592 |
| Строк после User-level проекции (после подавления) | 11 195 448 |
| Отсеяно транзакций подавленных клиентов | 396 144 (3.42%) |
| Классов эквивалентности всего / в транзакциях | 4 322 / 4 322 |
| Удаление прямого идентификатора `SK_ID_CURR` | Подтверждено во всех 28 чанках |
| Время User-level Mondrian / потоковой проекции / всего | 1.06 с / 6.37 с / **7.57 с** |

| Бизнес-агрегат | До подавления | После проекции | MAPE (%) |
| :--- | ---: | ---: | ---: |
| Средний фактический платёж (`AMT_PAYMENT`) | 17 076.93 | 17 071.81 | **0.0300%** |
| Средняя плановая сумма взноса (`AMT_INSTALMENT`) | 16 917.90 | 16 918.59 | **0.0041%** |
| Доля просроченных платежей (`DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT`) | 8.5739% | 8.5941% | **0.2356%** |

---

## 7. Инженерный аудит и оптимизация производительности

1. **Ускорение сборки витрины в ~190 раз (`mondrian.py`):** замена рекурсии на явный стек, векторизация энтропии через `np.bincount` и переход от циклического `DataFrame.loc[idx, ...]` (>1 млн вызовов при $k=5$, **20–22 мин**) на предвыделенные NumPy-массивы сократили время расчёта на 307 511 клиентах до **1.96–13.34 с** при побитовом совпадении метрик.
2. **Устранение утечки тестовой выборки (`ml_eval.py`, `experiments.py`):** переход от `eval_set=(X_test, y_test)` к единой функции `fit_eval_catboost()` со сплитом 64% / 16% / 20% и ранней остановкой строго по `val`.
3. **Потоковая обработка журнала ~700 МБ (`project_transactions.py`):** чтение чанками по 500 000 строк с `usecols` (6 полей) и инкрементальным аккумулятором `_RunningAgg` — полный журнал обрабатывается за `6.37 с` без нагрузки на ОЗУ.
4. **Покрытие краевых дефектов тестами (`tests/test_privacy_engine.py`, `6/6 passed`):** защита от `max_suppress == 0` (срез `[-0:]`), проверка отсутствия `NaN` в числовых QI, безопасный `pd.qcut(..., labels=False, duplicates="drop")` и единая Pydantic-валидация `load_policy()`.

---

## 8. Авторы, цитирование и лицензия

- **Карасева Анастасия Аркадьевна** — [@AnasKar228](https://github.com/AnasKar228) (`anastarkar@gmail.com`)
- **Бандуркин Пётр Дмитриевич** — [@Dentlir](https://github.com/Dentlir) (`pbandurkin@gmail.com`)

Подробная информация об авторах приведена в [AUTHORS.md](AUTHORS.md). Для цитирования репозитория в академических работах используйте кнопку **Cite this repository** в правой панели GitHub (метаданные в [CITATION.cff](CITATION.cff)). Проект распространяется под лицензией [MIT](LICENSE).
