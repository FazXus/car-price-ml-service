import os
import re
import pandas as pd
import joblib
import requests
from aiogram import Bot, Dispatcher, executor, types
from dotenv import load_dotenv

# ===================== ЗАГРУЗКА ПЕРЕМЕННЫХ ОКРУЖЕНИЯ =====================

load_dotenv()

TOKEN = os.getenv("TELEGRAM_TOKEN")

if not TOKEN:
    raise ValueError("TELEGRAM_TOKEN not found in .env file")

# Инициализация Telegram-бота и диспетчера сообщений

bot = Bot(token=TOKEN)
dp = Dispatcher(bot)

# Хранилище пользовательских данных в рамках текущей сессии
user_data = {}

# ===================== НАСТРОЙКИ РАСЧЁТОВ  =====================

DEFAULT_MONTHLY_KM = 2000
FUEL_PRICE_SUM = 13000
ELECTRICITY_PRICE_SUM = 2500
EV_KWH_PER_100KM = 15

USD_RATE_CACHE = {"rate": None}


# ===================== ПОЛУЧЕНИЕ КУРСА ВАЛЮТ  =====================

def get_usd_to_uzs_rate():
    if USD_RATE_CACHE["rate"] is not None:
        return USD_RATE_CACHE["rate"]

    try:
        response = requests.get(
            "https://api.exchangerate.host/latest",
            params={"base": "USD", "symbols": "UZS"},
            timeout=5
        )
        rate = float(response.json()["rates"]["UZS"])
        USD_RATE_CACHE["rate"] = rate
        return rate
    except Exception:
        return 12000.0


# ===================== ЗАГРУЗКА ДАННЫХ И МОДЕЛИ =====================

# Загрузка подготовленного датасета
df = pd.read_csv("cars_clean.csv")

# Загрузка обученной модели
price_model = joblib.load("car_price_model.pkl")


# ===================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ  =====================

def restart_keyboard():
    kb = types.ReplyKeyboardMarkup(resize_keyboard=True)
    kb.add(types.KeyboardButton("🔄 Начать заново"))
    return kb


def safe_int(value):
    if pd.notna(value):
        return int(value)
    return "Нет данных"


def fuel_cost_per_year(monthly_km, city_mpg):
    if pd.isna(city_mpg) or city_mpg <= 0:
        return None

    usd_rate = get_usd_to_uzs_rate()
    liters_per_100km = 235.2 / city_mpg
    liters_year = (monthly_km * 12 / 100) * liters_per_100km
    cost_sum = liters_year * FUEL_PRICE_SUM

    return round(cost_sum / usd_rate, 2)


def ev_cost_per_year(monthly_km):
    usd_rate = get_usd_to_uzs_rate()
    kwh_year = (monthly_km * 12 / 100) * EV_KWH_PER_100KM
    cost_sum = kwh_year * ELECTRICITY_PRICE_SUM

    return round(cost_sum / usd_rate, 2)


# ===================== РЕКОМЕНДАТЕЛЬНАЯ ЛОГИКА =====================

def recommend_cars(budget, family_size, top_n=3):
    filtered = df[df["predicted_price"] <= budget].copy()
    if filtered.empty:
        return None

    # ===== Фильтрация по размеру автомобиля =====
    if family_size <= 2:
        size_filtered = filtered[filtered["Vehicle Size"].str.lower().str.contains("compact")]
    elif family_size <= 4:
        size_filtered = filtered[filtered["Vehicle Size"].str.lower().str.contains("midsize")]
    else:
        size_filtered = filtered[filtered["Vehicle Size"].str.lower().str.contains("large")]


    if len(size_filtered) >= top_n:
        filtered = size_filtered

    # Ранжирование по близости к бюджету и мощности

    filtered["price_diff"] = abs(filtered["predicted_price"] - budget)
    base_car = filtered.sort_values("price_diff").iloc[0]

    base_hp = base_car["Engine HP"]

    if pd.isna(base_hp):
        return filtered.head(top_n)

    filtered["hp_diff"] = abs(filtered["Engine HP"] - base_hp)

    max_price_diff = filtered["price_diff"].max() or 1
    max_hp_diff = filtered["hp_diff"].max() or 1

    filtered["score"] = (
            (filtered["price_diff"] / max_price_diff) * 0.5 +
            (filtered["hp_diff"] / max_hp_diff) * 0.5
    )

    filtered = filtered.sort_values("score")

    result = []
    used_brands = set()

    for _, row in filtered.iterrows():
        brand = row["Make"]
        if brand not in used_brands:
            result.append(row)
            used_brands.add(brand)

        if len(result) == top_n:
            break

    if not result:
        return None

    return pd.DataFrame(result)


# ===================== ОБРАБОТЧИКИ СООБЩЕНИЙ =====================

@dp.message_handler(commands=["start"])
async def start_handler(message: types.Message):
    user_data[message.from_user.id] = {}
    await message.answer("Введите бюджет (USD) или марку авто:")


@dp.message_handler(lambda m: m.text == "🔄 Начать заново")
async def restart_handler(message: types.Message):
    user_data[message.from_user.id] = {}
    await message.answer("Введите бюджет (USD) или марку авто:")


@dp.message_handler(lambda m: m.from_user.id in user_data)
async def input_handler(message: types.Message):
    uid = message.from_user.id
    text = message.text.strip()

    # Если бюджет ещё не введён
    if "budget" not in user_data[uid]:

        # Если во вводе присутствуют буквы — предполагаем ввод марки

        if re.search(r"[a-zA-Zа-яА-Я]", text):
            brand = text.split()[0].lower()
            matches = df[df["Make"].str.lower() == brand]

            if not matches.empty:
                car = matches.sort_values("predicted_price", ascending=False).iloc[0]
                await send_car_info(message, car)
            else:
                await message.answer("Марка не найдена.", reply_markup=restart_keyboard())

            user_data.pop(uid)
            return

        # Иначе извлекаем число
        clean_text = re.sub(r"[^\d]", "", text)

        if clean_text.isdigit():
            budget = int(clean_text)

            if budget <= 1000:
                await message.answer("Введите бюджет больше 1000 USD.")
                return

            user_data[uid]["budget"] = budget
            await message.answer("Сколько человек в семье?")
            return

        await message.answer("Введите корректный бюджет или марку.")
        return

    # Если бюджет уже введён — ожидается ввод количества членов семьи
    try:
        family = int(text)
    except ValueError:
        await message.answer("Введите число.")
        return

    budget = user_data[uid]["budget"]
    recs = recommend_cars(budget, family)

    if recs is None:
        await message.answer("Не удалось подобрать автомобиль.", reply_markup=restart_keyboard())
        user_data.pop(uid)
        return

    await message.answer("🔎 Топ-3 подходящих автомобиля:\n")

    for _, car in recs.iterrows():
        await send_car_info(message, car)

    user_data.pop(uid)


async def send_car_info(message, car):
    price = safe_int(car.get("predicted_price"))
    hp = safe_int(car.get("Engine HP"))

    make = str(car.get("Make", "")).lower()
    fuel_type = str(car.get("Engine Fuel Type", "")).lower()

    # Определение типа силовой установки
    is_electric = (
            "electric" in fuel_type
            or "battery" in fuel_type
            or make == "tesla"
    )

    fuel = fuel_cost_per_year(DEFAULT_MONTHLY_KM, car.get("city mpg"))
    ev_year = ev_cost_per_year(DEFAULT_MONTHLY_KM)
    ev_month = round(ev_year / 12, 2)

    if is_electric:
        text_msg = (
            f"{car.get('Make', '')} | {car.get('Vehicle Size', '')}\n"
            f"🔧 Мощность: {hp}\n"
            f"💰 Цена: ${price}\n\n"
            f"🛣️ При пробеге 2000 км в месяц:\n"
            f"⚡️ EV в месяц: ${ev_month:.2f}\n"
            f"⚡️ EV в год: ${ev_year:.2f}"
        )
    else:
        if fuel is not None:
            fuel_month = round(fuel / 12, 2)
            saving = round(fuel - ev_year, 2)
            fuel_text = f"${fuel:.2f}"
            fuel_month_text = f"${fuel_month:.2f}"
            saving_text = f"${saving:.2f}"
        else:
            fuel_text = fuel_month_text = saving_text = "Нет данных"

        text_msg = (
            f"{car.get('Make', '')} | {car.get('Vehicle Size', '')}\n"
            f"🔧 Мощность: {hp}\n"
            f"💰 Цена: ${price}\n\n"
            f"🛣️ При пробеге 2000 км в месяц:\n"
            f"⛽️ Бензин в месяц: {fuel_month_text}\n"
            f"⛽️ Бензин в год: {fuel_text}\n"
            f"⚡️ EV в месяц: ${ev_month:.2f}\n"
            f"⚡️ EV в год: ${ev_year:.2f}\n"
            f"💸 Экономия EV: {saving_text}"
        )

    await message.answer(text_msg, reply_markup=restart_keyboard())


if __name__ == "__main__":
    executor.start_polling(dp, skip_updates=True)
