
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)

# ============================================================================
# 0. Данные, split, препроцессор
# ============================================================================
df = pd.read_csv('credit_card_fraud_2026.csv')
X = df.drop(columns=['is_fraud', 'transaction_id'])
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric_cols = [
    'amount_usd', 'hours_since_last_txn', 'txn_count_last_24h',
    'distance_from_home_km', 'card_age_months', 'customer_age',
    'account_balance_usd', 'cvv_retry_count', 'velocity_score',
    'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes'
]
categorical_cols = [
    'merchant_category', 'card_type', 'auth_method', 'channel', 'device_type'
]
bool_cols = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch',
    'is_ai_generated_scam_attempt'
]

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), categorical_cols),
    ('bool', 'passthrough', bool_cols)
], remainder='drop')

# Веса для финального обучения GB (не для CV)
sw_train = compute_sample_weight(class_weight='balanced', y=y_train)

# ============================================================================
# 1. Функция оценки на тесте (включая G-mean и Recall minority)
# ============================================================================
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    rec_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    g_mean = float(np.sqrt(rec_pos * rec_neg))

    metrics = {
        'model': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_proba),
        'recall_minority': float(rec_pos),
        'g_mean': g_mean
    }

    print('\n' + '=' * 65)
    print(f'Модель: {name}')
    print('=' * 65)
    print(classification_report(y_test, y_pred,
                                target_names=['Легитимно (0)', 'Мошенничество (1)'],
                                digits=4))
    print('Метрики:', {k: round(float(v), 4) for k, v in metrics.items() if k != 'model'})
    return metrics, cm

# ============================================================================
# 2. Базовая модель — дерево решений (Этап 3)
# ============================================================================
dt_shallow = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', DecisionTreeClassifier(max_depth=3, criterion='gini',
                                   class_weight='balanced', random_state=42))
])
dt_shallow.fit(X_train, y_train)
m_dt, cm_dt = evaluate_model(dt_shallow, X_test, y_test, 'DT shallow (depth=3, gini)')

# ============================================================================
# 3. Ансамбли по варианту 3: Random Forest + Gradient Boosting + Stacking
# ============================================================================
rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

gb = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

# Stacking: облегчённые базовые модели + cv=3 + n_jobs=1 — чтобы не было
# TerminatedWorkerError по памяти
stacking = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=50, class_weight='balanced',
                                          random_state=42, n_jobs=1)),
            ('gb', GradientBoostingClassifier(n_estimators=50, learning_rate=0.05,
                                              max_depth=3, random_state=42)),
            ('lr', LogisticRegression(class_weight='balanced', max_iter=1000,
                                      random_state=42))
        ],
        final_estimator=LogisticRegression(class_weight='balanced',
                                           max_iter=1000, random_state=42),
        cv=3,
        n_jobs=1
    ))
])

# ============================================================================
# 4. Кросс-валидация (cv=5, scoring=['roc_auc','f1','recall'])
#    n_jobs=1 — последовательно, без пиков памяти
# ============================================================================
scoring = ['roc_auc', 'f1', 'recall']
cv_results = {}

models_for_cv = [
    ('DT shallow', dt_shallow),
    ('Random Forest', rf),
    ('Gradient Boosting', gb),
    ('Stacking', stacking),
]

print('\n' + '=' * 65)
print('CROSS-VALIDATION (cv=5)')
print('=' * 65)

for name, model in models_for_cv:
    cv_res = cross_validate(
        model, X_train, y_train,
        cv=5, scoring=scoring,
        n_jobs=1
    )

    cv_results[name] = {
        'cv_roc_auc_mean': float(cv_res['test_roc_auc'].mean()),
        'cv_roc_auc_std': float(cv_res['test_roc_auc'].std()),
        'cv_f1_mean': float(cv_res['test_f1'].mean()),
        'cv_f1_std': float(cv_res['test_f1'].std()),
        'cv_recall_mean': float(cv_res['test_recall'].mean()),
        'cv_recall_std': float(cv_res['test_recall'].std()),
    }
    print(f'\n{name}:')
    print(f"  CV ROC-AUC: {cv_res['test_roc_auc'].mean():.4f} "
          f"± {cv_res['test_roc_auc'].std():.4f}")
    print(f"  CV F1:      {cv_res['test_f1'].mean():.4f} "
          f"± {cv_res['test_f1'].std():.4f}")
    print(f"  CV Recall:  {cv_res['test_recall'].mean():.4f} "
          f"± {cv_res['test_recall'].std():.4f}")

# ============================================================================
# 5. Обучение на полном train и оценка на test (один раз!)
# ============================================================================
rf.fit(X_train, y_train)
gb.fit(X_train, y_train, clf__sample_weight=sw_train)
stacking.fit(X_train, y_train)

m_rf, cm_rf = evaluate_model(rf, X_test, y_test, 'Random Forest')
m_gb, cm_gb = evaluate_model(gb, X_test, y_test, 'Gradient Boosting')
m_stk, cm_stk = evaluate_model(stacking, X_test, y_test, 'Stacking (RF+GB+LR)')

# OOB ROC-AUC для Random Forest (безопасно: проверяем None/NaN)
rf_clf = rf.named_steps['clf']
oob_roc_auc = np.nan
if getattr(rf_clf, 'oob_decision_function_', None) is not None:
    oob_proba = rf_clf.oob_decision_function_[:, 1]
    mask = ~np.isnan(oob_proba)
    if mask.sum() > 0:
        oob_roc_auc = float(roc_auc_score(y_train.values[mask], oob_proba[mask]))
print(f'\nRandom Forest OOB ROC-AUC: {oob_roc_auc:.4f}')

# ============================================================================
# 6. Сводная таблица результатов
# ============================================================================
rows = []
for name, m in [('DT shallow', m_dt),
                ('Random Forest', m_rf),
                ('Gradient Boosting', m_gb),
                ('Stacking', m_stk)]:
    row = {
        'model': name,
        'OOB ROC-AUC': oob_roc_auc if name == 'Random Forest' else np.nan,
        'CV ROC-AUC': cv_results[name]['cv_roc_auc_mean'],
        'Test ROC-AUC': m['roc_auc'],
        'Test F1': m['f1'],
        'Test Recall (minority)': m['recall_minority'],
        'G-mean': m['g_mean']
    }
    rows.append(row)

results_df = pd.DataFrame(rows)
print('\n' + '=' * 90)
print('СВОДНАЯ ТАБЛИЦА (CV vs Test)')
print('=' * 90)
print(results_df.round(4).to_string(index=False))

# ============================================================================
# 7. Матрица ошибок для лучшей ансамблевой модели (по Test ROC-AUC)
# ============================================================================
ensemble_models = [
    ('Random Forest', rf, cm_rf),
    ('Gradient Boosting', gb, cm_gb),
    ('Stacking', stacking, cm_stk),
]
best_name, best_model, best_cm = max(
    ensemble_models,
    key=lambda x: roc_auc_score(y_test, x[1].predict_proba(X_test)[:, 1])
)
print(f'\nЛучшая ансамблевая модель по Test ROC-AUC: {best_name}')

ConfusionMatrixDisplay(confusion_matrix=best_cm,
                       display_labels=['Легитимно', 'Мошенничество']).plot(cmap='Blues')
plt.title(f'Матрица ошибок — {best_name}')
plt.tight_layout()
plt.show()

# Матрицы ошибок всех ансамблей (для отчёта)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, model, cm) in zip(axes, ensemble_models):
    ConfusionMatrixDisplay(confusion_matrix=cm,
                           display_labels=['Легитимно', 'Мошенничество']).plot(
        ax=ax, cmap='Blues', colorbar=False
    )
    ax.set_title(f'Матрица ошибок — {name}')
plt.tight_layout()
plt.show()
