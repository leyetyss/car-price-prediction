import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Предсказание стоимости автомобиля")
st.write(
    "Приложение использует обученную модель Ridge для оценки "
    "рыночной стоимости автомобиля."
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_car_price_model.pickle"
TRAIN_PATH = BASE_DIR / "cars_train.csv"

NUMERIC_FEATURES = [
    "year", "km_driven", "mileage", "engine", "max_power", "seats"
]
CATEGORICAL_FEATURES = [
    "fuel", "seller_type", "transmission", "owner"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "selling_price"


@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_train_data():
    if TRAIN_PATH.exists():
        return pd.read_csv(TRAIN_PATH)
    return None


def clean_raw_data(data):
    """Повторяет преобразование исходных признаков из ноутбука."""
    data = data.copy()

    if "torque" in data.columns:
        data = data.drop(columns=["torque"])

    for col in ["mileage", "engine", "max_power"]:
        if col in data.columns:
            data[col] = (
                data[col]
                .astype("string")
                .str.extract(r"([-+]?(?:\d+\.?\d*|\.\d+))", expand=False)
                .astype(float)
            )

    return data


def prepare_features(raw_data, bundle, reference_data):
    """Подготавливает новые объекты в формате, ожидаемом моделью."""
    data = clean_raw_data(raw_data)

    missing = [col for col in FEATURES if col not in data.columns]
    if missing:
        raise ValueError(
            "В данных отсутствуют обязательные столбцы: " + ", ".join(missing)
        )

    X = data[FEATURES].copy()

    # Числовые пропуски заполняем медианами обучающей выборки.
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        median = pd.to_numeric(reference_data[col], errors="coerce").median()
        X[col] = X[col].fillna(median)

    # Категориальные пропуски заполняем модой обучающей выборки.
    for col in CATEGORICAL_FEATURES:
        mode = reference_data[col].mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        X[col] = X[col].fillna(fill_value).astype(str)

    # Точно так же, как при обучении: One-Hot Encoding с drop_first=True.
    X_encoded = pd.get_dummies(
        X,
        columns=CATEGORICAL_FEATURES,
        drop_first=True
    )

    # Согласуем набор и порядок столбцов с обучающей матрицей.
    feature_columns = bundle["feature_columns"]
    X_encoded = X_encoded.reindex(columns=feature_columns, fill_value=0)

    return X_encoded


def predict_prices(raw_data, bundle, reference_data):
    X_encoded = prepare_features(raw_data, bundle, reference_data)
    X_scaled = bundle["scaler"].transform(X_encoded)
    return bundle["model"].predict(X_scaled)


def show_eda(data):
    st.subheader("Анализ данных (EDA)")

    if data is None:
        st.info(
            "Файл cars_train.csv не найден в репозитории. "
            "Загрузите его в корневую папку GitHub-репозитория, "
            "чтобы отображались графики EDA."
        )
        return

    df = clean_raw_data(data)
    c1, c2, c3 = st.columns(3)
    c1.metric("Количество автомобилей", f"{len(df):,}".replace(",", " "))
    c2.metric("Количество признаков", len(df.columns))
    c3.metric(
        "Пропущенных значений",
        f"{int(df.isna().sum().sum()):,}".replace(",", " ")
    )

    if TARGET in df.columns:
        st.markdown("**Распределение стоимости автомобилей**")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(df[TARGET].dropna(), bins=40)
        ax.set_xlabel("Стоимость, руб.")
        ax.set_ylabel("Количество автомобилей")
        ax.set_title("Распределение целевой переменной")
        st.pyplot(fig)
        plt.close(fig)

    col1, col2 = st.columns(2)

    with col1:
        if "year" in df.columns:
            st.markdown("**Распределение по году выпуска**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df["year"].dropna(), bins=25)
            ax.set_xlabel("Год выпуска")
            ax.set_ylabel("Количество")
            st.pyplot(fig)
            plt.close(fig)

    with col2:
        if "km_driven" in df.columns:
            st.markdown("**Распределение пробега**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df["km_driven"].dropna(), bins=30)
            ax.set_xlabel("Пробег, км")
            ax.set_ylabel("Количество")
            st.pyplot(fig)
            plt.close(fig)

    if TARGET in df.columns and "max_power" in df.columns:
        st.markdown("**Связь мощности двигателя и стоимости**")
        plot_data = df[["max_power", TARGET]].dropna()
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.scatter(plot_data["max_power"], plot_data[TARGET], alpha=0.35)
        ax.set_xlabel("Максимальная мощность")
        ax.set_ylabel("Стоимость, руб.")
        ax.set_title("Стоимость в зависимости от мощности")
        st.pyplot(fig)
        plt.close(fig)


def show_coefficients(bundle):
    st.subheader("Коэффициенты модели")

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    if not hasattr(model, "coef_"):
        st.warning("У выбранной модели нет доступных линейных коэффициентов.")
        return

    coefficients = pd.Series(
        np.asarray(model.coef_).ravel(),
        index=feature_columns
    )
    coefficients = coefficients.reindex(
        coefficients.abs().sort_values(ascending=False).index
    )

    top_n = min(20, len(coefficients))
    shown = coefficients.head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.32)))
    ax.barh(shown.index, shown.values)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("Коэффициент")
    ax.set_title(f"Топ-{top_n} коэффициентов по абсолютной величине")
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Коэффициенты относятся к стандартизованным признакам. "
        "Положительный коэффициент увеличивает прогноз при росте признака, "
        "отрицательный — уменьшает его при прочих равных."
    )


try:
    bundle = load_bundle()
except Exception as error:
    st.error(
        "Не удалось загрузить модель. Проверьте, что "
        "best_car_price_model.pickle находится в корневой папке репозитория."
    )
    st.exception(error)
    st.stop()

train_data = load_train_data()
if train_data is None:
    st.error("Не найден cars_train.csv — без него невозможно корректно заполнить пропуски.")
    st.stop()

st.success(f"Модель загружена: {bundle.get('model_name', 'Ridge')}")

tab_eda, tab_predict, tab_coefficients = st.tabs(
    ["📊 Анализ данных", "💰 Предсказание цены", "📈 Коэффициенты модели"]
)

with tab_eda:
    show_eda(train_data)

with tab_predict:
    st.subheader("Получить предсказание")

    prediction_mode = st.radio(
        "Выберите способ загрузки данных:",
        ["Загрузить CSV-файл", "Ввести параметры автомобиля"],
        horizontal=True
    )

    if prediction_mode == "Загрузить CSV-файл":
        uploaded_file = st.file_uploader(
            "Загрузите CSV с признаками автомобилей",
            type=["csv"]
        )

        st.caption(
            "CSV должен содержать столбцы: year, km_driven, mileage, engine, "
            "max_power, seats, fuel, seller_type, transmission, owner. "
            "Столбцы name, torque и selling_price для прогноза не обязательны."
        )

        if uploaded_file is not None:
            try:
                input_df = pd.read_csv(uploaded_file)
                st.write("Первые строки загруженных данных:")
                st.dataframe(input_df.head())

                if st.button("Предсказать стоимость", type="primary"):
                    predictions = predict_prices(input_df, bundle, train_data)
                    results = input_df.copy()
                    results["predicted_selling_price"] = np.maximum(predictions, 0).round(2)
                    st.subheader("Результаты")
                    st.dataframe(results)
                    st.download_button(
                        "Скачать результаты CSV",
                        data=results.to_csv(index=False).encode("utf-8-sig"),
                        file_name="car_price_predictions.csv",
                        mime="text/csv"
                    )
            except Exception as error:
                st.error(f"Не удалось обработать файл: {error}")

    else:
        with st.form("car_features_form"):
            col1, col2 = st.columns(2)

            with col1:
                year = st.number_input("Год выпуска", min_value=1980, max_value=2026, value=2018)
                km_driven = st.number_input("Пробег, км", min_value=0, value=50000)
                mileage = st.number_input("Расход топлива", min_value=0.1, value=18.0)
                engine = st.number_input("Объём двигателя, см³", min_value=1, value=1200)
                max_power = st.number_input("Максимальная мощность", min_value=0.1, value=80.0)
                seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8, 9, 10], index=2)

            with col2:
                fuel_options = sorted(train_data["fuel"].dropna().astype(str).unique())
                seller_options = sorted(train_data["seller_type"].dropna().astype(str).unique())
                transmission_options = sorted(train_data["transmission"].dropna().astype(str).unique())
                owner_options = sorted(train_data["owner"].dropna().astype(str).unique())

                fuel = st.selectbox("Тип топлива", fuel_options)
                seller_type = st.selectbox("Тип продавца", seller_options)
                transmission = st.selectbox("Коробка передач", transmission_options)
                owner = st.selectbox("Владелец", owner_options)

            submitted = st.form_submit_button("Рассчитать стоимость", type="primary")

        if submitted:
            one_car = pd.DataFrame([{
                "year": year,
                "km_driven": km_driven,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner
            }])

            try:
                prediction = predict_prices(one_car, bundle, train_data)[0]
                prediction = max(float(prediction), 0)
                st.metric("Предсказанная стоимость", f"{prediction:,.0f} ₹".replace(",", " "))
                st.caption("В исходном датасете стоимость указана в индийских рупиях (₹).")
            except Exception as error:
                st.error(f"Не удалось получить прогноз: {error}")

with tab_coefficients:
    show_coefficients(bundle)

st.divider()
st.caption(
    "Учебный проект по машинному обучению. Прогноз является оценкой модели "
    "и не гарантирует фактическую рыночную стоимость автомобиля."
)
