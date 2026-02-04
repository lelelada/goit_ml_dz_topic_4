import pandas as pd
import numpy as np
import plotly.express as px
#px.renderers.default = "browser"

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from scipy import stats
from prophet import Prophet 

# 1. Завантаження даних
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target
print(df.head())

print(f"Початкова кількість записів: {df.shape[0]}")

# 2. Очистка від викидів за допомогою zscore
cols_to_clean = ['AveRooms', 'AveBedrms', 'AveOccup', 'Population']

# Визначаємо Z-score для кожної колонки
z_scores = df[cols_to_clean].apply(stats.zscore)

# Правило: видаляємо рядки, де хоча б одне значення є аномальним (|z| > 3)
# Метод any(axis=1) повертає True для рядка, якщо хоча б одна колонка має True
is_outlier = (z_scores.abs() > 3).any(axis=1)
df_clean = df[~is_outlier].copy()

print(f"Кількість записів після очистки: {df_clean.shape[0]}")

# 3. Аналіз кореляції та видалення ознаки
corr_matrix = df_clean.corr()

# Візуалізація матриці кореляції за допомогою Plotly
fig = px.imshow(
    corr_matrix, 
    text_auto='.2f', 
    aspect="auto", 
    title="Матриця кореляції після очистки від викидів",
    color_continuous_scale='RdBu_r'
)
#fig.show(renderer="browser")

# Збереження у файл та автоматичне відкриття
fig.write_html('temp_plot.html')
#webbrowser.open('file://' + os.path.realpath('temp_plot.html'))

# Аналіз: AveRooms та AveBedrms мають надвисоку кореляцію (зазвичай > 0.8).
# Видаляємо AveBedrms для уникнення мультиколінеарності.
df_final = df_clean.drop(columns=['AveBedrms'])

# 4. Розподіл на навчальну та тестову вибірки
X = df_final.drop('MedHouseVal', axis=1)
y = df_final['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Нормалізація ознак за допомогою StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Побудова моделі LinearRegression
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Передбачення
y_pred = model.predict(X_test_scaled)

# 7. Оцінка показників
r_sq = model.score(X_train_scaled, y_train) # R2 на навчальній вибірці
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print("\n" + "="*30)
print(f"РЕЗУЛЬТАТИ МОДЕЛІ:")
print(f"R2 (Train): {r_sq:.2f}")
print(f"MAE:         {mae:.2f}")
print(f"MAPE:        {mape:.2f}")
print("="*30)

# 8. Порівняння з базовими метриками
# Базові: R2: 0.61 | MAE: 0.52 | MAPE: 0.31

baseline_metrics = {'R2': 0.61, 'MAE': 0.52, 'MAPE': 0.31}
current_metrics = {'R2': r_sq, 'MAE': mae, 'MAPE': mape}

comparison_df = pd.DataFrame([baseline_metrics, current_metrics], 
                             index=['Базова модель (In [13])', 'Нова модель (після очистки)'])

print("\nПОРІВНЯЛЬНА ТАБЛИЦЯ МЕТРИК:")
print(comparison_df.round(3))

# Візуалізація результатів порівняння
fig_comp = px.bar(comparison_df.melt(ignore_index=False).reset_index(), 
                  x='index', y='value', color='index', facet_col='variable',
                  title="Порівняння метрик: Базова vs Нова модель",
                  labels={'value': 'Значення', 'index': 'Модель', 'variable': 'Метрика'})
fig_comp.update_yaxes(matches=None)
fig_comp.show()