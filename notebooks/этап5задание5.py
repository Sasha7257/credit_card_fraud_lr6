import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import shap

# 0. Данные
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

# 1. RF
rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                   oob_score=True, random_state=42, n_jobs=-1))
])
rf.fit(X_train, y_train)

rf_clf = rf.named_steps['clf']
prep = rf.named_steps['preprocessor']
feature_names = prep.get_feature_names_out()

# 2. SHAP

try:
    import shap

    # Подвыборка 300 объектов — быстрее и нагляднее
    X_test_sample = X_test.sample(300, random_state=42)
    X_test_transformed = prep.transform(X_test_sample)
    X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names)

    explainer = shap.TreeExplainer(rf_clf)
    shap_values = explainer.shap_values(X_test_df)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif np.ndim(shap_values) == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_test_df, feature_names=feature_names, show=False)
    plt.title('SHAP summary plot — Random Forest (класс «Мошенничество»)')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_test_df, feature_names=feature_names,
                      plot_type='bar', show=False)
    plt.title('Средний |SHAP| по признакам — Random Forest')
    plt.tight_layout()
    plt.show()

    print('SHAP summary plot построен (подвыборка 300 объектов).')

except ImportError:
    print('SHAP не установлен. Установите: pip install shap')
