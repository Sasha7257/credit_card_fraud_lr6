# Лабораторная работа № 6 — Вариант 3
## Выявление мошенничества с кредитными картами

**Дисциплина:** Ансамблевые методы машинного обучения
**Вариант:** 3
**Датасет:** `credit_card_fraud_2026.csv` (прилагается к лабораторной работе; не распространяется публично)
**Задача:** бинарная классификация — определить, является ли транзакция мошеннической (`is_fraud`: 0 — легитимно, 1 — мошенничество).
**Методы (по варианту):** Decision Tree (базовая модель), Random Forest, Gradient Boosting, Stacking (RF + GB + LogisticRegression → LogisticRegression).

---

## Датасет

- **Размер:** 20 000 транзакций × 26 колонок.
- **Целевая переменная:** `is_fraud` (0/1).
- **Признаки:** 13 числовых, 5 категориальных (`object`), 6 булевых.
- **Пропуски:** отсутствуют (0%).
- **Дисбаланс классов:** 19 661 (98.3%) легитимных vs 339 (1.7%) мошеннических; соотношение majority:minority ≈ **58:1**.
- **Источник:** файл прилагается к лабораторной работе (не выкладывается в открытый доступ по лицензионным требованиям).

---

## Предобработка

- `train_test_split(test_size=0.2, stratify=y, random_state=42)` — split **до** предобработки (без утечки).
- Числовые (13): `SimpleImputer(median)` → `StandardScaler`.
- Категориальные (5): `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')`.
- Булевы (6): `passthrough` (0/1 как есть).
- Дисбаланс: `class_weight='balanced'` (DT/RF/LR), `compute_sample_weight('balanced', y_train)` (GB), SMOTE (`k_neighbors=5`) в `imblearn.Pipeline`.
- Всё обёрнуто в `Pipeline` / `ColumnTransformer` — без утечек при CV и финальном тесте.
- После препроцессинга: **54 признака**.

---

## Результаты (test, 4000 объектов, 68 мошенничеств)

| Модель | OOB ROC-AUC | CV ROC-AUC | Test ROC-AUC | Test F1 (minority) | Test Recall (minority) | G-mean |
|---|---:|---:|---:|---:|---:|---:|
| DT shallow (depth=3, gini) | — | 0.7876 | 0.8221 | 0.1393 | 0.5294 | 0.6883 |
| Random Forest | 0.8768 | 0.8983 | 0.9040 | 0.0000 | 0.0000 | 0.0000 |
| Gradient Boosting | — | 0.9314 | 0.9271 | 0.2385 | 0.7647 | 0.8386 |
| Stacking (RF+GB+LR) | — | 0.9371 | **0.9348** | 0.1836 | **0.8088** | **0.8432** |

> **Лучшая ансамблевая модель по Test ROC-AUC:** **Stacking (RF+GB+LR)** — 0.9348.
>
> **Примечание по Random Forest:** высокий Test ROC-AUC (0.9040) при F1/Recall = 0 — при пороге 0.5 модель предсказала все объекты как «легитимно» (TN=3932, FP=0, FN=68, TP=0). Это следствие дисбаланса 58:1: вероятности ранжируются правильно, но порог не откалиброван. Требуется настройка порога (например, 0.1–0.3) или SMOTE.

---

## Важность признаков (Random Forest, Этап 5)

**Топ-5 по feature importance:**
1. `merchant_risk_score` — 0.1157
2. `cvv_retry_count` — 0.1007
3. `velocity_score` — 0.0820
4. `ip_country_mismatch` — 0.0550
5. `hours_since_last_txn` — 0.0499

**SHAP summary plot** подтверждает: высокие `merchant_risk_score`, повторные попытки CVV, высокая `velocity_score`, малый `hours_since_last_txn`, `ip_country_mismatch=True`, крупная `amount_usd`, `auth_method_No Authentication`, `billing_shipping_mismatch=True` повышают вероятность мошенничества; `PIN`/`Biometric` — снижают. Согласуется с EDA.

---

## Структура репозитория

```
.
├── README.md
├── data/
│   └── README.md                # описание датасета (без самого CSV)
├── notebooks/
│   ├── 00_load_and_overview.py  # Этап 0
│   ├── 01_eda.py                # Этап 1
│   ├── 02_preprocessing.py      # Этап 2
│   ├── 03_decision_tree.py      # Этап 3
│   ├── 04_ensembles.py          # Этап 4
│   └── 05_feature_importance.py # Этап 5
└── requirements.txt
```

> **Важно:** сам файл `credit_card_fraud_2026.csv` в репозиторий не добавляется (только описание в `data/README.md`).

---

## Как запустить

```bash
pip install pandas numpy scikit-learn imbalanced-learn shap matplotlib seaborn
python notebooks/00_load_and_overview.py
# ... и т.д.
```

---

## Команда

- **Lead** — постановка задачи, координация, презентация.
- **ML Engineer** — модели, CV, гиперпараметры.
- **Data Analyst** — EDA, важность признаков, SHAP.
- **Data Engineer** — загрузка, предобработка, Pipeline.