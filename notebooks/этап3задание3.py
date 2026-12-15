import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)

# ============================================================================
# 0. Данные, split, препроцессор (как в Этапе 2)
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

# ============================================================================
# 1. Функция оценки модели на тесте
# ============================================================================
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'model': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }

    print('\n' + '=' * 60)
    print(f'Модель: {name}')
    print('=' * 60)
    print(classification_report(y_test, y_pred,
                                target_names=['Легитимно (0)', 'Мошенничество (1)'],
                                digits=4))
    print('Метрики:', {k: round(v, 4) for k, v in metrics.items() if k != 'model'})
    return metrics

# ============================================================================
# 2. Мелкое дерево (max_depth=3, gini) + визуализация
# ============================================================================
dt_shallow = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', DecisionTreeClassifier(
        max_depth=3,
        criterion='gini',
        class_weight='balanced',
        random_state=42
    ))
])
dt_shallow.fit(X_train, y_train)

m_shallow = evaluate_model(dt_shallow, X_test, y_test, 'DT shallow (depth=3, gini)')

# Визуализация дерева
feature_names = dt_shallow.named_steps['preprocessor'].get_feature_names_out()
tree_clf = dt_shallow.named_steps['clf']

plt.figure(figsize=(22, 10))
plot_tree(tree_clf,
          feature_names=feature_names,
          class_names=['Легитимно', 'Мошенничество'],
          filled=True,
          rounded=True,
          fontsize=9,
          proportion=True)
plt.title('Дерево решений (max_depth=3, gini, class_weight="balanced")', fontsize=14)
plt.tight_layout()
plt.show()

# Матрица ошибок для мелкого дерева
ConfusionMatrixDisplay.from_estimator(
    dt_shallow, X_test, y_test,
    display_labels=['Легитимно', 'Мошенничество'],
    cmap='Blues'
)
plt.title('Матрица ошибок — DT shallow (depth=3, gini)')
plt.tight_layout()
plt.show()

# ============================================================================
# 3. Глубокое дерево (min_samples_leaf=10) — переобучение
# ============================================================================
dt_deep = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', DecisionTreeClassifier(
        min_samples_leaf=10,
        criterion='gini',
        class_weight='balanced',
        random_state=42
    ))
])
dt_deep.fit(X_train, y_train)

# Метрики на train и test (чтобы увидеть переобучение)
train_pred_deep = dt_deep.predict(X_train)
test_pred_deep = dt_deep.predict(X_test)

m_deep_train = {
    'accuracy_train': accuracy_score(y_train, train_pred_deep),
    'f1_train': f1_score(y_train, train_pred_deep),
    'recall_train': recall_score(y_train, train_pred_deep),
}
print('\n--- DT deep (min_samples_leaf=10) на TRAIN ---')
print({k: round(v, 4) for k, v in m_deep_train.items()})

m_deep = evaluate_model(dt_deep, X_test, y_test, 'DT deep (min_samples_leaf=10, gini)')

ConfusionMatrixDisplay.from_estimator(
    dt_deep, X_test, y_test,
    display_labels=['Легитимно', 'Мошенничество'],
    cmap='Blues'
)
plt.title('Матрица ошибок — DT deep (min_samples_leaf=10)')
plt.tight_layout()
plt.show()

# ============================================================================
# 4. Дерево с criterion='entropy' (max_depth=3)
# ============================================================================
dt_entropy = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', DecisionTreeClassifier(
        max_depth=3,
        criterion='entropy',
        class_weight='balanced',
        random_state=42
    ))
])
dt_entropy.fit(X_train, y_train)

m_entropy = evaluate_model(dt_entropy, X_test, y_test, 'DT shallow (depth=3, entropy)')

# ============================================================================
# 5. Сводная таблица сравнения
# ============================================================================
results = pd.DataFrame([m_shallow, m_deep, m_entropy])
results = results[['model', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
print('\n' + '=' * 80)
print('СВОДНАЯ ТАБЛИЦА (test)')
print('=' * 80)
print(results.round(4).to_string(index=False))

# Дополнительно: сравнение train vs test для переобучения
print('\n--- Переобучение: train vs test для DT deep ---')
print(f"Train F1: {f1_score(y_train, train_pred_deep):.4f} | "
      f"Test F1: {m_deep['f1']:.4f} | "
      f"Разница: {f1_score(y_train, train_pred_deep) - m_deep['f1']:.4f}")

# ============================================================================
# 6. Интерпретация правил мелкого дерева (текстом)
# ============================================================================
from sklearn.tree import export_text

print('\n' + '=' * 80)
print('ПРАВИЛА МЕЛКОГО ДЕРЕВА (max_depth=3, gini)')
print('=' * 80)
rules = export_text(tree_clf, feature_names=list(feature_names), max_depth=3)
print(rules)
