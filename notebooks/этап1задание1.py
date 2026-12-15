import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df = pd.read_csv('credit_card_fraud_2026.csv')

# Временная перекодировка для читаемости
df['is_fraud_label'] = df['is_fraud'].map({0: 'Легитимно', 1: 'Мошенничество'})

# ============================================================================
# 1.1. Распределение целевой переменной
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Countplot (исправлено: hue + legend=False, чтобы убрать FutureWarning)
sns.countplot(data=df, x='is_fraud_label', hue='is_fraud_label',
              ax=axes[0], palette=['steelblue', 'crimson'], legend=False)
axes[0].set_title('Распределение целевой переменной (count)')
axes[0].set_xlabel('Класс')
axes[0].set_ylabel('Количество транзакций')

# Проценты
pct = df['is_fraud_label'].value_counts(normalize=True) * 100
axes[1].bar(pct.index, pct.values, color=['steelblue', 'crimson'])
axes[1].set_title('Распределение целевой переменной (%)')
axes[1].set_ylabel('Доля, %')
axes[1].set_ylim(0, 105)
for i, v in enumerate(pct.values):
    axes[1].text(i, v + 1.5, f'{v:.2f}%', ha='center', fontsize=11)

plt.tight_layout()
plt.show()

print(pd.DataFrame({
    'Количество': df['is_fraud'].value_counts(),
    'Доля, %': (df['is_fraud'].value_counts(normalize=True) * 100).round(2)
}))

# ============================================================================
# 1.2. Числовые признаки: гистограммы и boxplot
# ============================================================================
numeric_cols = [
    'amount_usd', 'hours_since_last_txn', 'txn_count_last_24h',
    'distance_from_home_km', 'card_age_months', 'customer_age',
    'account_balance_usd', 'cvv_retry_count', 'velocity_score',
    'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes'
]

# Гистограммы всех 13 числовых признаков
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.histplot(df[col], bins=30, kde=True, ax=ax, color='steelblue')
    ax.set_title(f'Распределение {col}', fontsize=10)
    ax.set_xlabel('')
for ax in axes.ravel()[len(numeric_cols):]:
    ax.axis('off')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

# Boxplot ключевых числовых признаков (выбросы)
key_numeric = ['amount_usd', 'velocity_score', 'merchant_risk_score',
               'distance_from_home_km', 'cvv_retry_count', 'prior_disputes']

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, col in zip(axes.ravel(), key_numeric):
    sns.boxplot(y=df[col], ax=ax, color='lightsteelblue')
    ax.set_title(f'Boxplot {col}')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# ============================================================================
# 1.3. Категориальные признаки: частоты
# ============================================================================
categorical_cols = [
    'merchant_category', 'card_type', 'auth_method', 'channel', 'device_type',
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch',
    'is_ai_generated_scam_attempt'
]

fig, axes = plt.subplots(4, 3, figsize=(18, 18))
for ax, col in zip(axes.ravel(), categorical_cols):
    order = df[col].value_counts().index
    sns.countplot(data=df, y=col, order=order, ax=ax, color='steelblue')
    ax.set_title(f'Частоты {col}', fontsize=10)
    ax.set_xlabel('Количество')
axes.ravel()[-1].axis('off')

# Исправлено: увеличено hspace, чтобы заголовки не наезжали на подписи осей
plt.subplots_adjust(hspace=0.55, wspace=0.35, top=0.96)
plt.show()

# ============================================================================
# 1.4. Связь признаков с целевой переменной
# ============================================================================

# 1) Числовые vs целевая — boxplot (исправлено: hue + legend=False; set_xticks)
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, col in zip(axes.ravel(), key_numeric):
    sns.boxplot(data=df, x='is_fraud', y=col, hue='is_fraud',
                ax=ax, palette=['steelblue', 'crimson'], legend=False)
    ax.set_title(f'{col} vs is_fraud')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Легитимно (0)', 'Мошенничество (1)'])
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 2) Категориальные vs целевая — stacked bar (доли внутри класса)
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

for ax, col in zip(axes.ravel(),
                   ['merchant_category', 'auth_method', 'channel', 'device_type']):
    ct = pd.crosstab(df[col], df['is_fraud'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax, color=['steelblue', 'crimson'])
    ax.set_title(f'Доля мошенничества по {col}, %')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='is_fraud', loc='lower right')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Дополнительно: числовая таблица долей мошенничества (читаемо при дисбалансе)
for col in ['merchant_category', 'auth_method', 'channel', 'device_type']:
    ct = pd.crosstab(df[col], df['is_fraud'], normalize='index') * 100
    ct = ct.sort_values(1, ascending=False).round(2)
    print(f'\n=== Доля мошенничества по {col}, % ===')
    print(ct)

# 3) Булевы флаги vs целевая — stacked bar + таблица
bool_cols = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch',
    'is_ai_generated_scam_attempt'
]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, col in zip(axes.ravel(), bool_cols):
    ct = pd.crosstab(df[col], df['is_fraud'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax, color=['steelblue', 'crimson'])
    ax.set_title(f'Доля мошенничества при {col}, %')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['False', 'True'], rotation=0)
    ax.set_ylabel('%')
    ax.legend(title='is_fraud', loc='lower right')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Наглядная таблица: доля мошенничества при True vs False
fraud_rate = {col: df.groupby(col)['is_fraud'].mean() * 100 for col in bool_cols}
fr = pd.DataFrame(fraud_rate).T
fr.columns = ['False, %', 'True, %']
fr['Разница (True-False), п.п.'] = fr['True, %'] - fr['False, %']
print('\n=== Доля мошенничества по булевым флагам ===')
print(fr.round(2).sort_values('True, %', ascending=False))

# ============================================================================
# 1.5. Сводная таблица медиан по классам
# ============================================================================
summary = df.groupby('is_fraud')[key_numeric].median().T
summary.columns = ['Легитимно (0)', 'Мошенничество (1)']
summary['Разница (1-0)'] = summary['Мошенничество (1)'] - summary['Легитимно (0)']
print('\n=== Медианы ключевых числовых признаков по классам ===')
print(summary.round(2).to_string())
