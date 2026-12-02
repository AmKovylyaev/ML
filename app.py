import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats", "max_torque_rpm"]


def parse_numbers(cars):
    cars = cars.copy()
    for column, units in {"mileage": r"kmpl|km/kg", "engine": "CC", "max_power": "bhp"}.items():
        values = cars[column].astype("string").str.replace(units, "", regex=True)
        if column == "max_power":
            values = values.replace(" ", "0")
        cars[column] = pd.to_numeric(values).astype(float)

    torque = cars["torque"].astype("string")
    cars[["torque", "max_torque_rpm"]] = (
        torque.str.replace(",", "", regex=False)
        .str.extract(r"(\d+\.?\d*).*\D(\d+\.?\d*)").astype(float)
    )
    cars.loc[torque.str.contains("kg", case=False, na=False), "torque"] *= 10
    for column in ("year", "km_driven", "seats"):
        cars[column] = pd.to_numeric(cars[column])
    return cars


def make_features(cars, medians):
    cars = parse_numbers(cars)
    was_missing = cars[NUMERIC].isna().any(axis=1)
    cars = cars.fillna(medians).astype({"engine": int, "seats": int})
    features = cars.drop(columns="name")
    features["was_missing"] = was_missing.astype(int)
    for left, right in combinations([col for col in NUMERIC if col != "seats"], 2):
        features[f"{left}_x_{right}"] = features[left] * features[right]
    features["year_squared"] = (features["year"] - 2000) ** 2
    features["log_km"] = np.log1p(features["km_driven"])
    features["power_per_liter"] = (
        1000 * features["max_power"] / features["engine"].where(features["engine"] > 0)
    ).fillna(0)
    features["brand"] = cars["name"].astype("string").str.split().str[0].fillna("Unknown")
    return features


@st.cache_data
def load_training_data():
    train = pd.read_csv(TRAIN_URL)
    columns = train.columns.drop("selling_price").tolist()
    train = train.drop_duplicates(subset=columns)
    medians = parse_numbers(train[columns])[NUMERIC].median()
    return train, columns, medians


@st.cache_resource
def load_model():
    with Path(__file__).with_name("best_model.pickle").open("rb") as file:
        return pickle.load(file)


def predict_prices(cars, model, medians):
    features = make_features(cars, medians)
    return model.predict(features[model.feature_names_in_]).round(2)


def main():
    st.set_page_config(page_title="Цена автомобиля")
    st.title("Цена подержанного автомобиля")
    try:
        train, columns, medians = load_training_data()
    except OSError:
        st.error("Не удалось загрузить обучающие данные с GitHub. Попробуйте позже.")
        return
    model = load_model()
    forecast, data, weights = st.tabs(["Прогноз", "Данные", "Веса модели"])

    with forecast:
        with st.expander("Ввести данные одного автомобиля"):
            example = train[columns].dropna().iloc[0]
            with st.form("one_car"):
                left, right = st.columns(2)
                values = {
                    column: (left if index % 2 == 0 else right).text_input(
                        column, value=str(example[column])
                    )
                    for index, column in enumerate(columns)
                }
                submitted = st.form_submit_button("Рассчитать цену")
            if submitted:
                car = pd.DataFrame([values]).replace(r"^\s*$", np.nan, regex=True)
                try:
                    price = predict_prices(car, model, medians)[0]
                except (ValueError, TypeError) as error:
                    st.error(f"Проверьте введённые данные: {error}")
                else:
                    st.metric("Прогноз цены", f"{price:,.2f}".replace(",", " "))

        uploaded = st.file_uploader("Загрузите CSV с характеристиками автомобилей", type="csv")
        with st.expander("Формат CSV"):
            st.code(", ".join(columns), language=None)
            st.download_button("Скачать пример CSV", train[columns].head(5).to_csv(index=False),
                               "cars_example.csv", "text/csv")
        if uploaded is not None:
            try:
                cars = pd.read_csv(uploaded)
                missing = [column for column in columns if column not in cars]
                if missing:
                    raise ValueError(f"Не хватает столбцов: {', '.join(missing)}")
                if cars.empty:
                    raise ValueError("В CSV нет строк с автомобилями.")
                cars["predicted_price"] = predict_prices(cars[columns], model, medians)
            except (ValueError, TypeError) as error:
                st.error(f"Не удалось обработать CSV: {error}")
            else:
                st.dataframe(cars, hide_index=True)
                st.download_button("Скачать прогнозы", cars.to_csv(index=False),
                                   "predictions.csv", "text/csv")

    with data:
        counts, edges = np.histogram(train["selling_price"], bins=25)
        st.bar_chart(pd.Series(counts, index=edges[:-1], name="Автомобили"),
                     x_label="Нижняя граница интервала цены", y_label="Количество")
        st.line_chart(train.groupby("year")["selling_price"].median(),
                      x_label="Год выпуска", y_label="Медианная цена")

    with weights:
        names = model.named_steps["columntransformer"].get_feature_names_out()
        names = [name.split("__", 1)[-1] for name in names]
        coef = pd.Series(model.named_steps["ridge"].coef_, index=names, name="Коэффициент")
        top = coef.abs().nlargest(12).index
        st.bar_chart(coef.loc[top], horizontal=True, sort=False)
        st.caption("12 крупнейших весов по модулю. Числовые признаки масштабированы.")


if __name__ == "__main__":
    main()
