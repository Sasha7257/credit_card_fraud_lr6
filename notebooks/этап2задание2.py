import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# 1. Данные и split
df = pd.read_csv('credit_card_fraud_2026.csv')
X = df.drop(columns=['is_fraud', 'transaction_id'])
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Группы колонок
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

# 3. Препроцессор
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

# 4. SMOTE + RandomForest
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

    pipe_smote = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42, k_neighbors=5)),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    pipe_smote.fit(X_train, y_train)
    print('ImbPipeline с SMOTE создан и обучен.')
except ImportError:
    print('imblearn не установлен: pip install imbalanced-learn')
