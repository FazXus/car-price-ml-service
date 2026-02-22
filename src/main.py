import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error








# ===================== ЗАГРУЗКА И ПЕРВИЧНАЯ ОЧИСТКА ДАННЫХ =====================

# Загрузка исходного датасета
df = pd.read_csv("cars.csv")
print("Исходный размер датасета:", df.shape)

# Удаление записей с некорректной ценой
df = df[df["MSRP"] > 0].copy()

# Заполнение пропусков в количестве дверей медианным значением
df["Number of Doors"] = df["Number of Doors"].fillna(
    df["Number of Doors"].median()
).astype(int)

# ===================== ВЫБОР ПРИЗНАКОВ =====================

# Признаки, используемые для обучения модели
FEATURES = [
    "Make",
    "Vehicle Size",
    "Engine Fuel Type",
    "Engine HP",
    "city mpg",
    "highway MPG",
    "Number of Doors"
]

TARGET = "MSRP"

# Отбор необходимых столбцов
df = df[FEATURES + [TARGET]].copy()

# Логарифмическая трансформация целевой переменной
# Применяется для уменьшения асимметрии распределения и стабилизации дисперсии
df["MSRP_log"] = np.log1p(df["MSRP"])

X = df[FEATURES]
y = df["MSRP_log"]

# ===================== РАЗДЕЛЕНИЕ НА TRAIN И TEST =====================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===================== ПРЕДОБРАБОТКА ДАННЫХ  =====================

# Категориальные признаки
categorical_features = [
    "Make",
    "Vehicle Size",
    "Engine Fuel Type"
]

# Числовые признаки
numeric_features = [
    "Engine HP",
    "city mpg",
    "highway MPG",
    "Number of Doors"
]

# Обработка категориальных признаков:
# - заполнение пропусков
# - кодирование One-Hot Encoding
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10))
])

# Обработка числовых признаков:
# - заполнение пропусков медианой
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Объединение всех преобразований
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", categorical_transformer, categorical_features),
        ("num", numeric_transformer, numeric_features)
    ]
)

# ===================== БАЗОВАЯ МОДЕЛЬ =====================

# В качестве базовой модели используется линейная регрессия
baseline_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

baseline_model.fit(X_train, y_train)

baseline_pred = np.expm1(baseline_model.predict(X_test))
y_test_real = np.expm1(y_test)

print("\n===== Базовая  (Linear Regression) =====")
print("MAE:", mean_absolute_error(y_test_real, baseline_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test_real, baseline_pred)))

# ===================== ОСНОВНАЯ МОДЕЛЬ (Random Forest)  =====================

# Ансамблевая модель для учёта нелинейных зависимостей
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=400,
        max_depth=18,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = np.expm1(rf_model.predict(X_test))

print("\n===== ОСНОВНАЯ МОДЕЛЬ (Random Forest) =====")
print("MAE:", mean_absolute_error(y_test_real, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test_real, rf_pred)))

# ===================== ПРОВЕРКА ПЕРЕОБУЧЕНИЯ =====================

train_pred = np.expm1(rf_model.predict(X_train))
y_train_real = np.expm1(y_train)

print("\n===== ПРОВЕРКА ПЕРЕОБУЧЕНИЯ =====")
print("Train MAE:", mean_absolute_error(y_train_real, train_pred))
print("Test MAE:", mean_absolute_error(y_test_real, rf_pred))

# ===================== КРОСС-ВАЛИДАЦИЯ =====================

# Используется 5-fold кросс-валидация для оценки устойчивости модели
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for train_index, val_index in kf.split(X):
    X_tr, X_val = X.iloc[train_index], X.iloc[val_index]
    y_tr, y_val = y.iloc[train_index], y.iloc[val_index]

    rf_model.fit(X_tr, y_tr)
    preds = np.expm1(rf_model.predict(X_val))
    y_val_real = np.expm1(y_val)

    cv_scores.append(mean_absolute_error(y_val_real, preds))

print("\n===== КРОСС-ВАЛИДАЦИЯ =====")
print("Mean MAE:", np.mean(cv_scores))

# ===================== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ  =====================

# Заполнение пропусков перед сохранением CSV
for col in numeric_features:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_features:
    df[col] = df[col].fillna(df[col].mode()[0])

# Предсказание цены для всего датасета
df["predicted_price"] = np.expm1(rf_model.predict(X))

# Сохранение подготовленного датасета и обученной модели

df.to_csv("cars_clean.csv", index=False)
joblib.dump(rf_model, "car_price_model.pkl")

print("\nМодель и данные успешно сохранены.")

