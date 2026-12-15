import pandas as pd
import numpy as np

df = pd.read_csv('credit_card_fraud_2026.csv')

print('Shape:', df.shape)
print('\nDtypes:\n', df.dtypes)
print('\nHead:\n', df.head())

# Целевая переменная
TARGET = 'is_fraud'
y = df[TARGET]

# Признаки
X = df.drop(columns=[TARGET, 'transaction_id'])  # transaction_id — идентификатор, не признак

# Разделение на числовые и категориальные
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'bool']).columns.tolist()

print(f'\nЧисловые признаки ({len(numeric_cols)}): {numeric_cols}')
print(f'\nКатегориальные признаки ({len(categorical_cols)}): {categorical_cols}')
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Количество': missing, 'Доля, %': missing_pct})
missing_df = missing_df[missing_df['Количество'] > 0].sort_values('Количество', ascending=False)

print('Колонки с пропусками:')
print(missing_df if len(missing_df) > 0 else 'Пропусков не обнаружено')
class_counts = y.value_counts()
class_pct = (y.value_counts(normalize=True) * 100).round(2)

print('Распределение классов:')
print(pd.DataFrame({'Количество': class_counts, 'Доля, %': class_pct}))

minority = class_counts.min()
majority = class_counts.max()
imbalance_ratio = minority / majority
print(f'\nКоэффициент дисбаланса (меньшинство/большинство): {imbalance_ratio:.4f}')
print(f'Соотношение majority:minority = {majority/minority:.2f}:1')
