
# ============================================================
# VAANILAI ARIKAI - AGENTIC AI WEATHER ASSISTANT
# Groq = Agent Brain
# OpenWeatherMap = Weather Tools
# SerpAPI = Web Search
# SQLite = Conversation Memory
# ============================================================

import os
import json
import time
import sqlite3
from pathlib import Path
from io import BytesIO
from datetime import datetime, timedelta
from collections import defaultdict

import requests
import pandas as pd
import plotly.express as px
import streamlit as st

from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Vaanilai Arikai",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


def get_env_value(name):
    # 1. Try Streamlit Cloud Secrets
    try:
        value = st.secrets.get(name, "")
        if value:
            return str(value).strip().strip('"').strip("'")
    except Exception:
        pass

    # 2. Fall back to local .env
    return os.getenv(name, "").strip().strip('"').strip("'")



GROQ_API_KEY = get_env_value("GROQ_API_KEY")
OPENWEATHER_API_KEY = get_env_value("OPENWEATHER_API_KEY")
SERP_API_KEY = get_env_value("SERP_API_KEY")

MODEL_NAME = "openai/gpt-oss-20b"

OWM_BASE_URL = "https://api.openweathermap.org/data/2.5"
OWM_GEO_URL = "https://api.openweathermap.org/geo/1.0"

DB_NAME = str(BASE_DIR / "vaanilai_memory.db")
SESSION_ID = "local_default_user"

LLM_MAX_ATTEMPTS = 3
VOICE_ENABLED = False

groq_client = None

if GROQ_API_KEY:
    try:
        groq_client = Groq(
            api_key=GROQ_API_KEY,
            timeout=40.0,
            max_retries=0
        )
    except Exception:
        groq_client = None


try:
    version = tuple(
        int(part) for part in st.__version__.split(".")[:2]
    )
except Exception:
    version = (0, 0)

STRETCH = (
    {"width": "stretch"}
    if version >= (1, 50)
    else {"use_container_width": True}
)


# ============================================================
# 2. CUSTOM ERRORS
# ============================================================

class ToolError(Exception):
    pass


class LLMError(Exception):
    pass


class UserInputNeeded(Exception):
    pass


# ============================================================
# 3. UI DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background:
    radial-gradient(circle at 50% 0%, #172554 0%,
    #0b1120 48%, #080d18 100%);
    color: #f8fafc;
}

.block-container {
    max-width: 1100px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 900;
    background: linear-gradient(
        90deg, #38bdf8, #a78bfa, #67e8f9
    );
    background-clip: text;
    -webkit-background-clip: text;
    color: transparent;
    animation: glow 3s ease-in-out infinite alternate;
}

@keyframes glow {
    from {filter: drop-shadow(0 0 3px #38bdf8);}
    to {filter: drop-shadow(0 0 14px #a78bfa);}
}

.subtitle {
    text-align: center;
    color: #a5b4fc;
    font-size: 16px;
    margin-bottom: 1.2rem;
}

.weather-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 18px;
    padding: 22px;
    text-align: center;
    backdrop-filter: blur(15px);
    margin: 12px 0 20px 0;
}

.day-card-title {
    color: #a5b4fc;
    font-weight: 700;
    font-size: 15px;
}

.day-card-date {
    color: #94a3b8;
    font-size: 12px;
}

.day-card-detail {
    color: #cbd5e1;
    font-size: 13px;
    margin-top: 4px;
}

.temperature {
    font-size: 38px;
    font-weight: 800;
    color: #67e8f9;
}

.welcome-container {
    text-align: center;
    padding: 65px 15px 25px 15px;
    animation: fadeIn 0.8s ease-in-out;
}

.welcome-heading {
    font-size: 32px;
    font-weight: 700;
    color: #e2e8f0;
}

.welcome-description {
    color: #94a3b8;
    margin-top: 10px;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(12px);}
    to {opacity: 1; transform: translateY(0);}
}

[data-testid="stChatMessage"] {
    background: rgba(30,41,59,0.55);
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 16px;
    padding: 14px;
    margin-bottom: 12px;
}

section[data-testid="stSidebar"] {
    background: #080d18;
    border-right: 1px solid rgba(255,255,255,0.08);
}

.stButton button {
    border-radius: 12px;
    transition: all 0.2s ease;
}

.stButton button:hover {
    border-color: #38bdf8;
    box-shadow: 0 0 12px rgba(56,189,248,0.25);
    transform: translateY(-1px);
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. DATABASE AND MEMORY
# ============================================================

def db_connection():
    return sqlite3.connect(DB_NAME, timeout=15)


def initialize_database():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                session_id TEXT PRIMARY KEY,
                last_city TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS frequent_locations (
                session_id TEXT NOT NULL,
                city TEXT NOT NULL,
                request_count INTEGER DEFAULT 1,
                last_used TEXT NOT NULL,
                PRIMARY KEY(session_id, city)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS preference_notes (
                session_id TEXT NOT NULL,
                pref_key TEXT NOT NULL,
                pref_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(session_id, pref_key)
            )
        """)

        conn.commit()


def save_message(role, message):
    with db_connection() as conn:
        conn.execute("""
            INSERT INTO conversations
            (session_id, role, message, timestamp)
            VALUES (?, ?, ?, ?)
        """, (
            SESSION_ID,
            role,
            str(message),
            datetime.now().isoformat()
        ))
        conn.commit()


def get_memory(limit=12):
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT role, message
            FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (SESSION_ID, limit)).fetchall()

    return list(reversed(rows))


def clear_memory():
    with db_connection() as conn:
        conn.execute("""
            DELETE FROM conversations
            WHERE session_id = ?
        """, (SESSION_ID,))
        conn.commit()


def save_last_city(city):
    if not city:
        return

    with db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO user_preferences
            (session_id, last_city)
            VALUES (?, ?)
        """, (SESSION_ID, city.strip()))
        conn.commit()


def get_last_city():
    with db_connection() as conn:
        row = conn.execute("""
            SELECT last_city
            FROM user_preferences
            WHERE session_id = ?
        """, (SESSION_ID,)).fetchone()

    return row[0] if row and row[0] else "Coimbatore"


def record_city_usage(city):
    if not city:
        return

    now = datetime.now().isoformat()

    with db_connection() as conn:
        updated = conn.execute("""
            UPDATE frequent_locations
            SET request_count = request_count + 1,
                last_used = ?
            WHERE session_id = ? AND city = ?
        """, (now, SESSION_ID, city)).rowcount

        if updated == 0:
            conn.execute("""
                INSERT INTO frequent_locations
                (session_id, city, request_count, last_used)
                VALUES (?, ?, 1, ?)
            """, (SESSION_ID, city, now))

        conn.commit()


def get_frequent_cities():
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT city
            FROM frequent_locations
            WHERE session_id = ?
            ORDER BY request_count DESC
            LIMIT 3
        """, (SESSION_ID,)).fetchall()

    return [row[0] for row in rows]


def save_preference(key, value):
    with db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO preference_notes
            (session_id, pref_key, pref_value, updated_at)
            VALUES (?, ?, ?, ?)
        """, (
            SESSION_ID,
            str(key)[:40],
            str(value)[:120],
            datetime.now().isoformat()
        ))
        conn.commit()


def get_preferences():
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT pref_key, pref_value
            FROM preference_notes
            WHERE session_id = ?
        """, (SESSION_ID,)).fetchall()

    return dict(rows)


def shorten(text, limit=600):
    text = str(text)

    if len(text) > limit:
        return text[:limit] + "..."

    return text


initialize_database()


# ============================================================
# 5. SESSION STATE
# ============================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = SESSION_ID

SESSION_ID = st.session_state.session_id

if "messages" not in st.session_state:
    st.session_state.messages = []

if "dashboard_data" not in st.session_state:
    st.session_state.dashboard_data = None

if "current_city" not in st.session_state:
    st.session_state.current_city = get_last_city()

if "suggested_prompt" not in st.session_state:
    st.session_state.suggested_prompt = None

if "pending_error" not in st.session_state:
    st.session_state.pending_error = None


# ============================================================
# 6. API STATUS
# ============================================================

with st.sidebar:
    st.markdown("### 🔌 API Status")

    if GROQ_API_KEY and groq_client:
        st.success("Groq: Configured")
    else:
        st.error("Groq: Missing or initialization failed")

    if OPENWEATHER_API_KEY:
        st.success("OpenWeatherMap: Key loaded")
    else:
        st.error("OpenWeatherMap: API key missing")

    if SERP_API_KEY:
        st.success("SerpAPI: Configured")
    else:
        st.warning("SerpAPI: Web search unavailable")


# ============================================================
# 7. OPENWEATHERMAP INTEGRATION
# ============================================================

def openweather_request(endpoint, params=None):
    if not OPENWEATHER_API_KEY:
        raise ToolError(
            "OpenWeatherMap API key is missing. "
            "Add OPENWEATHER_API_KEY to your .env file."
        )

    request_params = dict(params or {})
    request_params["appid"] = OPENWEATHER_API_KEY

    try:
        response = requests.get(
            f"{OWM_BASE_URL}/{endpoint}",
            params=request_params,
            timeout=25
        )
    except requests.exceptions.Timeout:
        raise ToolError(
            "OpenWeatherMap request timed out. Please try again."
        )
    except requests.exceptions.RequestException:
        raise ToolError(
            "Unable to connect to OpenWeatherMap. "
            "Check your internet connection."
        )

    try:
        data = response.json()
    except ValueError:
        raise ToolError(
            f"OpenWeatherMap returned an invalid response "
            f"(HTTP {response.status_code})."
        )

    if not response.ok:
        code = response.status_code
        message = data.get("message", "Unknown API error")

        if code == 401:
            raise ToolError(
                "OpenWeatherMap rejected your API key. "
                "Check OPENWEATHER_API_KEY. Newly generated keys "
                "may take time to activate."
            )

        if code == 404:
            raise ToolError(
                "City not found. Check the city name and try again."
            )

        if code == 429:
            raise ToolError(
                "OpenWeatherMap request limit reached. "
                "Please wait and try again."
            )

        raise ToolError(
            f"OpenWeatherMap error ({code}): {message}"
        )

    return data


def get_coordinates(city):
    if not city or not city.strip():
        raise UserInputNeeded("Please provide a city name.")

    try:
        response = requests.get(
            f"{OWM_GEO_URL}/direct",
            params={
                "q": city.strip(),
                "limit": 1,
                "appid": OPENWEATHER_API_KEY
            },
            timeout=20
        )
        data = response.json()

    except requests.exceptions.RequestException:
        raise ToolError("Unable to connect to the location service.")

    if response.status_code == 401:
        raise ToolError(
            "OpenWeatherMap rejected your API key. "
            "Check your .env file and account activation."
        )

    if not response.ok:
        raise ToolError(
            f"Location lookup failed: {data.get('message', 'Unknown error')}"
        )

    if not data:
        raise UserInputNeeded(
            f"I couldn't find '{city}'. Please check the spelling."
        )

    return {
        "lat": data[0]["lat"],
        "lon": data[0]["lon"],
        "name": data[0].get("name", city),
        "country": data[0].get("country", "")
    }


def get_current_weather(city):
    location = get_coordinates(city)

    data = openweather_request(
        "weather",
        {
            "lat": location["lat"],
            "lon": location["lon"],
            "units": "metric"
        }
    )

    return {
        "location": location,
        "data": data,
        "fetched_at": datetime.now().isoformat()
    }


def get_forecast(city):
    location = get_coordinates(city)

    data = openweather_request(
        "forecast",
        {
            "lat": location["lat"],
            "lon": location["lon"],
            "units": "metric"
        }
    )

    return {
        "location": location,
        "data": data
    }


def get_historical_weather(city, date_str):
    raise ToolError(
        "Historical weather is not available through the standard "
        "OpenWeatherMap 5-day forecast endpoint. "
        "Historical data requires a supported historical weather product "
        "and the necessary subscription access."
    )


# ============================================================
# 8. SERPAPI WEB SEARCH
# ============================================================

def web_search(query):
    if not SERP_API_KEY:
        raise ToolError(
            "SerpAPI key is missing. Web search is unavailable."
        )

    try:
        response = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "api_key": SERP_API_KEY
            },
            timeout=25
        )
    except requests.exceptions.RequestException:
        raise ToolError(
            "Unable to connect to the web search service."
        )

    try:
        data = response.json()
    except ValueError:
        raise ToolError("SerpAPI returned an invalid response.")

    if response.status_code in (401, 403):
        raise ToolError(
            "SerpAPI rejected your API key. Check SERP_API_KEY."
        )

    if response.status_code == 429:
        raise ToolError("SerpAPI request limit reached.")

    if "error" in data:
        raise ToolError("SerpAPI error: " + str(data["error"]))

    results = []

    for item in data.get("organic_results", [])[:5]:
        results.append({
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
            "link": item.get("link", "")
        })

    return results


# ============================================================
# 9. GROQ INTEGRATION
# ============================================================

def call_groq(
    messages,
    json_mode=False,
    temperature=0.6,
    max_tokens=4096
):
    if not groq_client:
        raise LLMError(
            "Groq is not configured. Check GROQ_API_KEY in .env."
        )

    last_error = "Groq did not return a usable response."

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        try:
            args = {
                "model": MODEL_NAME,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "temperature": temperature
            }

            if json_mode:
                args["response_format"] = {
                    "type": "json_object"
                }

            completion = groq_client.chat.completions.create(**args)

            if not completion.choices:
                last_error = "Groq returned no choices."
            else:
                content = completion.choices[0].message.content

                if content and content.strip():
                    return content.strip()

                last_error = "Groq returned an empty response."

        except Exception as exc:
            class_name = exc.__class__.__name__
            status_code = getattr(exc, "status_code", None)

            if class_name in (
                "AuthenticationError",
                "PermissionDeniedError"
            ):
                raise LLMError(
                    "Groq rejected your API key. Check GROQ_API_KEY."
                )

            elif class_name == "RateLimitError":
                last_error = (
                    "Groq rate limit reached. "
                    "Wait a few seconds and retry."
                )

            elif class_name in (
                "APIConnectionError",
                "APITimeoutError"
            ):
                last_error = (
                    "Unable to connect to Groq. "
                    "Check your internet connection."
                )

            elif status_code in (500, 502, 503, 504):
                last_error = (
                    "Groq is temporarily unavailable. Please retry."
                )

            elif class_name == "BadRequestError":
                if json_mode:
                    json_mode = False
                    last_error = "Groq JSON mode was unavailable."
                else:
                    raise LLMError(
                        "Groq could not process this request. "
                        "Please rephrase it."
                    )

            else:
                raise LLMError(
                    f"Groq error: {class_name}. "
                    "Check your API configuration."
                )

        if attempt < LLM_MAX_ATTEMPTS:
            time.sleep(min(2 * attempt, 6))

    raise LLMError(last_error)


def extract_json(text):
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")

        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("JSON not found.")

        result = json.loads(cleaned[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")

    return result


# ============================================================
# 10. AGENT INTENT PLANNER
# ============================================================

VALID_INTENTS = {
    "current",
    "history",
    "compare",
    "forecast",
    "dashboard",
    "recommendation",
    "bike",
    "search",
    "chat"
}

VALID_TOPICS = {
    "general",
    "umbrella",
    "laundry",
    "outdoor",
    "travel",
    "sunscreen"
}

CITY_INTENTS = {
    "current",
    "history",
    "compare",
    "forecast",
    "dashboard",
    "recommendation",
    "bike"
}


def clean_date(value):
    if not isinstance(value, str):
        return None

    try:
        datetime.strptime(value, "%Y-%m-%d")
        return value
    except ValueError:
        return None


def validate_plan(plan):
    intent = plan.get("intent", "chat")

    if intent not in VALID_INTENTS:
        intent = "chat"

    city = plan.get("city")

    if not isinstance(city, str) or not city.strip():
        city = get_last_city()

    topic = plan.get("topic", "general")

    if topic not in VALID_TOPICS:
        topic = "general"

    search_query = plan.get("search_query")

    if not isinstance(search_query, str) or not search_query.strip():
        search_query = None

    preferences = plan.get("preferences", {})

    if not isinstance(preferences, dict):
        preferences = {}

    return {
        "intent": intent,
        "city": city.strip(),
        "date": clean_date(plan.get("date")),
        "end_date": clean_date(plan.get("end_date")),
        "topic": topic,
        "search_query": search_query,
        "preferences": preferences
    }


def plan_user_request(user_input):
    now = datetime.now()
    recent = get_memory(limit=8)

    conversation = "\n".join(
        f"{role}: {shorten(message, 300)}"
        for role, message in recent
    )

    system_prompt = f"""
You are the intent planner for Vaanilai Arikai.

Today's date: {now.strftime('%Y-%m-%d')}
Previous city: {get_last_city()}

Recent conversation:
{conversation}

Choose one intent:

current = current weather
history = historical weather
compare = compare past weather with today
forecast = future weather
dashboard = complete weather dashboard
recommendation = weather advice
bike = bike ride advice
search = weather news, cyclone warnings, official alerts
chat = greetings, jokes, general questions

Understand English and Tanglish.

Examples:
"Weather in Chennai" = current
"Naalaiku rain varuma?" = forecast
"Yesterday weather epdi?" = history
"Bike ride pogalama?" = bike
"Umbrella eduthutu poganuma?" = recommendation, umbrella
"Compare yesterday and today" = compare
"Show dashboard" = dashboard
"Latest cyclone news" = search

Use previous city if the user doesn't mention another city.

Resolve dates to YYYY-MM-DD.
For yesterday, use yesterday's date.
For tomorrow, use tomorrow's date.

Historical weather may not be supported by the configured standard API.
Do not invent historical data.

Return JSON only:

{{
    "intent": "current",
    "city": "Coimbatore",
    "date": null,
    "end_date": null,
    "topic": "general",
    "search_query": null,
    "preferences": {{}}
}}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]

    for _ in range(2):
        raw = call_groq(
            messages,
            json_mode=True,
            temperature=0.1,
            max_tokens=1500
        )

        try:
            return validate_plan(extract_json(raw))
        except (ValueError, json.JSONDecodeError):
            continue

    raise LLMError(
        "The AI could not understand the request. Please try again."
    )


# ============================================================
# 11. WEATHER DATA BUILDERS
# ============================================================

def build_day_records(forecast_data):
    grouped = defaultdict(list)

    for item in forecast_data.get("list", []):
        timestamp = item.get("dt")

        if not timestamp:
            continue

        date_text = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
        grouped[date_text].append(item)

    records = []

    for date_text in sorted(grouped.keys()):
        items = grouped[date_text]

        temperatures = [
            item["main"]["temp"]
            for item in items
            if item.get("main", {}).get("temp") is not None
        ]

        maximums = [
            item["main"]["temp_max"]
            for item in items
            if item.get("main", {}).get("temp_max") is not None
        ]

        minimums = [
            item["main"]["temp_min"]
            for item in items
            if item.get("main", {}).get("temp_min") is not None
        ]

        humidities = [
            item["main"]["humidity"]
            for item in items
            if item.get("main", {}).get("humidity") is not None
        ]

        winds = [
            item.get("wind", {}).get("speed", 0) * 3.6
            for item in items
        ]

        rain_values = [
            item.get("rain", {}).get("3h", 0)
            for item in items
        ]

        pop_values = [
            item.get("pop", 0) * 100
            for item in items
        ]

        representative = min(
            items,
            key=lambda x: abs(
                datetime.fromtimestamp(x["dt"]).hour - 12
            )
        )

        weather_info = representative.get("weather", [{}])[0]

        hourly = []

        for item in items:
            local_time = datetime.fromtimestamp(item["dt"])

            hourly.append({
                "time": local_time.strftime("%Y-%m-%d %H:%M"),
                "temp_c": item.get("main", {}).get("temp"),
                "condition": item.get("weather", [{}])[0].get(
                    "description", "Unknown"
                ).title(),
                "chance_of_rain": round(item.get("pop", 0) * 100),
                "humidity": item.get("main", {}).get("humidity"),
                "wind_kph": round(
                    item.get("wind", {}).get("speed", 0) * 3.6,
                    1
                ),
                "rain_mm": item.get("rain", {}).get("3h", 0)
            })

        records.append({
            "date": date_text,
            "type": "Forecast",
            "temperature": round(
                sum(temperatures) / len(temperatures), 1
            ) if temperatures else None,
            "max_temp": max(maximums) if maximums else None,
            "min_temp": min(minimums) if minimums else None,
            "rain": round(sum(rain_values), 2),
            "rain_chance": round(max(pop_values)) if pop_values else 0,
            "humidity": round(
                sum(humidities) / len(humidities)
            ) if humidities else None,
            "condition": weather_info.get(
                "description", "Unknown"
            ).title(),
            "wind": round(max(winds), 1) if winds else 0,
            "uv": None,
            "sunrise": "N/A",
            "sunset": "N/A",
            "hourly": hourly
        })

    return records


def get_weather_dashboard(city):
    current = get_current_weather(city)
    forecast = get_forecast(city)

    records = build_day_records(forecast["data"])

    if not records:
        raise ToolError(
            "OpenWeatherMap did not return forecast data."
        )

    # The standard 5-day forecast can cross into a sixth
    # calendar date because it returns 3-hour intervals.
    records = records[:3]

    return {
        "city": city,
        "current": current,
        "forecast": records,
        "records": records,
        "alerts": [],
        "source": "OpenWeatherMap"
    }


def load_dashboard(city):
    weather = get_weather_dashboard(city)
    st.session_state.dashboard_data = weather
    return weather


def get_next_hours(weather, count=6):
    current = weather["current"]["data"]
    location = weather["current"]["location"]

    # Forecast timestamps are already converted to local
    # system time in build_day_records.
    now = datetime.now().replace(
        minute=0,
        second=0,
        microsecond=0
    )

    upcoming = []

    for day in weather["forecast"]:
        for hour in day.get("hourly", []):
            try:
                hour_time = datetime.strptime(
                    hour["time"], "%Y-%m-%d %H:%M"
                )
            except (KeyError, ValueError):
                continue

            if hour_time >= now:
                upcoming.append(hour)

    return upcoming[:count]


def max_rain_chance_ahead(weather, hours=6):
    upcoming = get_next_hours(weather, hours)

    chances = [
        int(hour.get("chance_of_rain", 0))
        for hour in upcoming
    ]

    if chances:
        return max(chances)

    return weather["forecast"][0].get("rain_chance", 0) or 0


def weather_emoji(condition):
    condition = str(condition).lower()

    if "thunder" in condition:
        return "⛈️"
    if "snow" in condition or "sleet" in condition:
        return "❄️"
    if "rain" in condition or "drizzle" in condition:
        return "🌧️"
    if "fog" in condition or "mist" in condition:
        return "🌫️"
    if "cloud" in condition or "overcast" in condition:
        return "☁️"
    if "sunny" in condition or "clear" in condition:
        return "☀️"

    return "🌤️"


# ============================================================
# 12. WEATHER FORMATTING
# ============================================================

def format_current_weather(weather):
    location = weather["current"]["location"]
    current = weather["current"]["data"]
    today = weather["forecast"][0]

    weather_info = current.get("weather", [{}])[0]
    main = current.get("main", {})
    wind = current.get("wind", {})
    clouds = current.get("clouds", {})

    visibility = current.get("visibility")

    visibility_km = (
        round(visibility / 1000, 1)
        if visibility is not None else "N/A"
    )

    lines = [
        f"Location: {location.get('name')}, {location.get('country')}",
        f"Temperature: {main.get('temp')} °C",
        f"Feels like: {main.get('feels_like')} °C",
        f"Condition: {weather_info.get('description', 'Unknown').title()}",
        f"Humidity: {main.get('humidity')}%",
        f"Wind: {round(wind.get('speed', 0) * 3.6, 1)} km/h",
        f"Pressure: {main.get('pressure')} hPa",
        f"Visibility: {visibility_km} km",
        f"Cloud cover: {clouds.get('all', 'N/A')}%",
        f"Rainfall now: {current.get('rain', {}).get('1h', 0)} mm",
        f"Rain chance today: {today.get('rain_chance')}%",
        "UV index: Not included in this standard endpoint",
        "Sunrise and sunset: Not included in this summary"
    ]

    return "\n".join(lines)


def summarize_record(record):
    return (
        f"Date: {record['date']}\n"
        f"Condition: {record['condition']}\n"
        f"Average temperature: {record['temperature']} °C\n"
        f"Maximum temperature: {record['max_temp']} °C\n"
        f"Minimum temperature: {record['min_temp']} °C\n"
        f"Rainfall: {record['rain']} mm\n"
        f"Rain probability: {record['rain_chance']}%\n"
        f"Humidity: {record['humidity']}%\n"
        f"Wind: {record['wind']} km/h"
    )


# ============================================================
# 13. RECOMMENDATION ENGINE
# ============================================================

def generate_recommendations(weather):
    current = weather["current"]["data"]

    main = current.get("main", {})
    wind_data = current.get("wind", {})
    rain_data = current.get("rain", {})

    temperature = main.get("temp", 0) or 0
    humidity = main.get("humidity", 0) or 0
    wind = wind_data.get("speed", 0) * 3.6
    raining = rain_data.get("1h", 0) > 0

    recommendations = []

    if temperature >= 35:
        recommendations.append(
            "🥵 Very hot. Stay hydrated and avoid unnecessary outdoor activity."
        )
    elif temperature >= 30:
        recommendations.append(
            "☀️ Warm weather. Carry water and wear light clothing."
        )
    else:
        recommendations.append(
            "🌤️ Temperature looks relatively comfortable."
        )

    for day in weather["forecast"]:
        chance = day["rain_chance"] or 0

        if chance >= 70:
            recommendations.append(
                f"🌧️ {day['date']}: High rain probability ({chance}%). Carry an umbrella."
            )
        elif chance >= 40:
            recommendations.append(
                f"☁️ {day['date']}: Moderate rain probability ({chance}%)."
            )
        else:
            recommendations.append(
                f"☀️ {day['date']}: Low rain probability ({chance}%)."
            )

    if humidity >= 75:
        recommendations.append(
            "💦 Humidity is high. Wear breathable clothing."
        )

    if wind >= 30:
        recommendations.append(
            "💨 Strong winds detected. Take care outdoors."
        )

    if raining:
        recommendations.append(
            "🌧️ Rain is currently recorded. Be careful outdoors."
        )

    recommendations.append(
        "UV data is not included in the configured standard weather endpoint."
    )

    return recommendations


def recommendation_tool(weather, topic):
    current = weather["current"]["data"]
    main = current.get("main", {})
    wind_data = current.get("wind", {})

    temp = main.get("temp", 0) or 0
    humidity = main.get("humidity", 0) or 0
    wind = wind_data.get("speed", 0) * 3.6

    raining = current.get("rain", {}).get("1h", 0) > 0
    rain_chance = max_rain_chance_ahead(weather)

    facts = [
        f"Temperature: {temp} °C",
        f"Humidity: {humidity}%",
        f"Wind: {round(wind, 1)} km/h",
        f"Rain chance in upcoming forecast intervals: {rain_chance}%"
    ]

    if topic == "umbrella":
        verdict = (
            "Carry an umbrella."
            if raining or rain_chance >= 40
            else "An umbrella does not look necessary based on the available forecast."
        )

    elif topic == "laundry":
        verdict = (
            "Avoid drying clothes outdoors."
            if raining or rain_chance >= 40
            else "Weather looks reasonably suitable for drying clothes."
        )

    elif topic == "outdoor":
        verdict = (
            "Outdoor activities may not be ideal."
            if raining or rain_chance >= 60 or wind >= 40
            else "Weather looks reasonably suitable for outdoor activities."
        )

    elif topic == "travel":
        verdict = (
            "Travel with caution due to weather conditions."
            if raining or rain_chance >= 50 or wind >= 40
            else "Weather looks reasonably suitable for travel."
        )

    elif topic == "sunscreen":
        verdict = (
            "UV data is unavailable from the configured endpoint. "
            "Use normal sun protection when outdoors."
        )

    else:
        verdict = "Here is your weather summary."
        facts.extend(generate_recommendations(weather))

    return {
        "topic": topic,
        "verdict": verdict,
        "facts": facts
    }


# ============================================================
# 14. BIKE RIDE ADVISOR
# ============================================================

def bike_ride_advisor(weather):
    current = weather["current"]["data"]

    main = current.get("main", {})
    wind_data = current.get("wind", {})

    temperature = main.get("temp", 0) or 0
    wind = wind_data.get("speed", 0) * 3.6
    rain = current.get("rain", {}).get("1h", 0) or 0

    visibility = current.get("visibility")

    if visibility is not None:
        visibility = visibility / 1000

    condition = str(
        current.get("weather", [{}])[0].get("main", "")
    ).lower()

    rain_chance = max_rain_chance_ahead(weather, 4)

    score = 100
    warnings = []

    if rain > 0:
        score -= 40
        warnings.append("Rain is currently recorded.")

    if "thunder" in condition:
        score -= 30
        warnings.append("Thunderstorm conditions reported.")

    if rain_chance >= 70:
        score -= 35
        warnings.append(
            f"High rain probability: {rain_chance}%."
        )
    elif rain_chance >= 40:
        score -= 15
        warnings.append(
            f"Moderate rain probability: {rain_chance}%."
        )

    if wind >= 40:
        score -= 30
        warnings.append("Strong winds detected.")
    elif wind >= 25:
        score -= 15
        warnings.append("Moderate to strong winds.")

    if temperature >= 38:
        score -= 20
        warnings.append("Very high temperature.")
    elif temperature >= 34:
        score -= 10
        warnings.append("Hot conditions.")

    if visibility is not None and visibility < 2:
        score -= 25
        warnings.append("Very low visibility.")
    elif visibility is not None and visibility < 5:
        score -= 10
        warnings.append("Reduced visibility.")

    score = max(0, score)

    if score >= 75:
        status = "GOOD"
        label = "Good for riding"
        message = "Weather looks relatively suitable for riding."
    elif score >= 45:
        status = "CAUTION"
        label = "Ride with caution"
        message = "Ride carefully and check conditions before leaving."
    else:
        status = "AVOID"
        label = "Avoid riding"
        message = "Weather may be unsuitable for riding."

    advice = [
        "Wear a helmet and reflective clothing.",
        "Check your brakes and tyres.",
        "Maintain a safe distance from other vehicles."
    ]

    if rain > 0 or rain_chance >= 40:
        advice.append(
            "Wet roads reduce grip. Brake early and avoid sudden turns."
        )

    if wind >= 25:
        advice.append(
            "Be careful near trucks and open stretches."
        )

    if temperature >= 34:
        advice.append(
            "Carry water and avoid peak heat."
        )

    return {
        "score": score,
        "status": status,
        "label": label,
        "message": message,
        "warnings": warnings,
        "advice": advice
    }


# ============================================================
# 15. AGENT WEATHER TOOLS
# ============================================================

def tool_current(city):
    weather = load_dashboard(city)

    context = (
        "SOURCE: OpenWeatherMap current weather\n"
        + format_current_weather(weather)
    )

    return context, f"🛠️ Current weather • {city}"


def tool_dashboard(city):
    weather = load_dashboard(city)

    summaries = "\n\n".join(
        summarize_record(record)
        for record in weather["forecast"]
    )

    context = (
        "SOURCE: OpenWeatherMap current weather and 5-day forecast\n"
        "Dashboard is displayed below the chat.\n\n"
        + format_current_weather(weather)
        + "\n\nFORECAST:\n"
        + summaries
    )

    return context, f"🛠️ Weather dashboard • {city}"


def tool_forecast(city, date_str):
    weather = load_dashboard(city)
    records = weather["forecast"]

    if not date_str:
        chosen = records
    else:
        chosen = [
            record for record in records
            if record["date"] == date_str
        ]

        if not chosen:
            target = datetime.strptime(
                date_str, "%Y-%m-%d"
            ).date()

            today = datetime.now().date()
            delta = (target - today).days

            if delta < 0:
                raise UserInputNeeded(
                    "That date is in the past. Historical data needs a separate API product."
                )

            if delta > 5:
                raise UserInputNeeded(
                    "The standard OpenWeatherMap forecast endpoint provides approximately 5 days of forecast data."
                )

            raise UserInputNeeded(
                "Forecast data for that date is not available in the returned forecast."
            )

    context = (
        "SOURCE: OpenWeatherMap forecast data\n"
        + "\n\n".join(
            summarize_record(record)
            for record in chosen
        )
    )

    return context, f"🛠️ Forecast • {city}"


def tool_history(city, start_str, end_str):
    if not start_str:
        raise UserInputNeeded(
            "Which date do you want historical weather for?"
        )

    get_historical_weather(city, start_str)

    return "", None


def tool_compare(city, date_str):
    raise UserInputNeeded(
        "Historical comparison is unavailable with the standard "
        "OpenWeatherMap forecast endpoint. I can show current weather "
        "and the upcoming forecast instead."
    )


def tool_recommendation(city, topic):
    weather = load_dashboard(city)
    advice = recommendation_tool(weather, topic)

    context = (
        "SOURCE: OpenWeatherMap weather data\n"
        + format_current_weather(weather)
        + "\n\nVERDICT: "
        + advice["verdict"]
        + "\n\nFACTS:\n"
        + "\n".join(advice["facts"])
    )

    return context, f"🛠️ Recommendation • {city}"


def tool_bike(city):
    weather = load_dashboard(city)
    ride = bike_ride_advisor(weather)

    context = (
        "SOURCE: OpenWeatherMap weather data\n"
        + format_current_weather(weather)
        + f"\n\nBIKE RIDE: {ride['label']}"
        + f"\nScore: {ride['score']}/100"
        + f"\nSummary: {ride['message']}"
        + "\nWarnings: "
        + ", ".join(ride["warnings"])
        + "\nSafety advice: "
        + " ".join(ride["advice"])
        + "\nThis is not a guarantee of road safety."
    )

    return context, f"🛠️ Bike ride advisor • {city}"


def tool_search(query):
    results = web_search(query)

    context = (
        "SOURCE: SerpAPI Google search results. "
        "These are web results, not live weather measurements.\n"
        + json.dumps(results, indent=2)
    )

    return context, "🛠️ Web search • SerpAPI"


def execute_tool(plan, user_input):
    intent = plan["intent"]
    city = plan["city"]

    if intent == "current":
        return tool_current(city)

    if intent == "dashboard":
        return tool_dashboard(city)

    if intent == "forecast":
        return tool_forecast(city, plan["date"])

    if intent == "history":
        return tool_history(
            city,
            plan["date"],
            plan["end_date"]
        )

    if intent == "compare":
        return tool_compare(city, plan["date"])

    if intent == "recommendation":
        return tool_recommendation(
            city, plan["topic"]
        )

    if intent == "bike":
        return tool_bike(city)

    if intent == "search":
        return tool_search(
            plan["search_query"] or user_input
        )

    return "", None


# ============================================================
# 16. GROQ CONVERSATIONAL RESPONSE
# ============================================================

def generate_ai_response(user_input, tool_context=""):
    memory = get_memory(limit=12)

    history = [
        {
            "role": role,
            "content": shorten(message, 800)
        }
        for role, message in memory
        if role in ("user", "assistant")
    ]

    preferences = get_preferences()
    frequent_cities = get_frequent_cities()

    today = datetime.now().strftime("%A, %Y-%m-%d")

    system_prompt = f"""
You are Vaanilai Arikai, a friendly AI weather companion.
IDENTITY:
Your name is Vaanilai Arikai, the weather genius! 🌦️

You were developed by Dev — the human behind your artificial intelligence
and the reason you have a job! 😂

Whenever someone asks who you are or who created you, respond with:

"I'm Vaanilai Arikai, the weather genius! 🌦️
Developed by Dev — the human behind my artificial intelligence and the reason I have a job! 😂"

Today: {today}

Personality:
- Friendly, natural and conversational.
- Understand English and Tanglish.
- Reply in the same style as the user.
- Use emojis naturally.
- Light humour is welcome.
- Keep answers clear and concise.
- Do not repeat greetings unnecessarily.

Weather accuracy:
- Tool results are your source of truth.
- Never invent temperature, rain chance, weather alerts or dates.
- Clearly distinguish current, forecast, historical and web data.
- If historical data is unavailable, say so.
- For bike advice, explain weather-based risks.
- For recommendations, use the tool verdict and facts.
- If a dashboard was loaded, tell the user it is displayed below.
- Do not claim that UV or alerts are available if they were not returned.

Saved preferences:
{json.dumps(preferences)}

Frequently requested cities:
{json.dumps(frequent_cities)}

Tool results:
{tool_context if tool_context else "No external tool data was retrieved."}
"""

    messages = [
        {"role": "system", "content": system_prompt}
    ]

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": user_input
    })

    return call_groq(
        messages,
        json_mode=False,
        temperature=0.7,
        max_tokens=4096
    )


# ============================================================
# 17. VOICE OUTPUT
# ============================================================

def speak_response(text):
    try:
        audio_buffer = BytesIO()

        tts = gTTS(
            text=text[:700],
            lang="en",
            slow=False
        )

        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        st.audio(
            audio_buffer,
            format="audio/mp3"
        )

    except Exception:
        st.warning(
            "Voice generation is unavailable right now."
        )


# ============================================================
# 18. DASHBOARD CHARTS
# ============================================================

def style_figure(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    return fig


def render_dashboard(weather):
    current = weather["current"]["data"]
    location = weather["current"]["location"]
    records = weather["forecast"]

    main = current.get("main", {})
    wind = current.get("wind", {})
    clouds = current.get("clouds", {})
    weather_info = current.get("weather", [{}])[0]

    visibility = current.get("visibility")

    visibility_km = (
        round(visibility / 1000, 1)
        if visibility is not None else "N/A"
    )

    wind_kph = round(wind.get("speed", 0) * 3.6, 1)

    st.markdown("---")

    st.subheader(
        f"🌍 Live Weather — {location.get('name')}, "
        f"{location.get('country')}"
    )

    st.caption(
        f"Fetched: {weather['current']['fetched_at']} "
        "• Source: OpenWeatherMap"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Temperature",
        f"{main.get('temp')} °C",
        f"Feels like {main.get('feels_like')} °C"
    )

    c2.metric(
        "Humidity",
        f"{main.get('humidity')}%"
    )

    c3.metric(
        "Wind",
        f"{wind_kph} km/h"
    )

    c4.metric(
        "Pressure",
        f"{main.get('pressure')} hPa"
    )

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Visibility",
        f"{visibility_km} km"
    )

    c6.metric(
        "Cloud Cover",
        f"{clouds.get('all', 'N/A')}%"
    )

    c7.metric(
        "Rainfall",
        f"{current.get('rain', {}).get('1h', 0)} mm"
    )

    c8.metric(
        "UV Index",
        "Not available"
    )

    condition = weather_info.get(
        "description", "Unknown"
    ).title()

    st.markdown(
        f"""
        <div class="weather-card">
            <div style="font-size:22px;">
                {weather_emoji(condition)} {condition}
            </div>
            <div class="temperature">
                {main.get('temp')}°C
            </div>
            <div style="color:#a5b4fc;">
                Feels like {main.get('feels_like')}°C
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    df = pd.DataFrame(records)

    if df.empty:
        st.info("No forecast data available.")
        return

    # THREE-DAY FORECAST

    st.subheader("📅 Today + Next 2 Days")

    labels = [
        "Today",
        "Tomorrow",
        "Day after tomorrow"
    ]

    columns = st.columns(len(records))

    for index, (column, record) in enumerate(
        zip(columns, records)
    ):
        label = labels[index] if index < len(labels) else f"Day {index + 1}"

        with column:
            st.markdown(
                f"""
                <div class="weather-card">
                    <div class="day-card-title">{label}</div>
                    <div class="day-card-date">{record['date']}</div>
                    <div style="font-size:32px;">
                        {weather_emoji(record['condition'])}
                    </div>
                    <div>{record['condition']}</div>
                    <div class="temperature" style="font-size:28px;">
                        {record['max_temp']}° / {record['min_temp']}°
                    </div>
                    <div class="day-card-detail">
                        🌧️ Rain chance: {record['rain_chance']}%
                    </div>
                    <div class="day-card-detail">
                        💧 Humidity: {record['humidity']}%
                    </div>
                    <div class="day-card-detail">
                        💨 Wind: {record['wind']} km/h
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    display_columns = [
        "date",
        "condition",
        "temperature",
        "max_temp",
        "min_temp",
        "rain",
        "rain_chance",
        "humidity",
        "wind"
    ]

    display_df = df[display_columns].rename(
        columns={
            "date": "Date",
            "condition": "Weather",
            "temperature": "Average °C",
            "max_temp": "Maximum °C",
            "min_temp": "Minimum °C",
            "rain": "Rain mm",
            "rain_chance": "Rain Chance %",
            "humidity": "Humidity %",
            "wind": "Wind km/h"
        }
    )

    st.dataframe(
        display_df,
        hide_index=True,
        **STRETCH
    )

    # DAILY CHARTS

    st.subheader("📊 Weather Analytics")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🌡️ Temperature",
        "🌧️ Rainfall",
        "💧 Humidity",
        "💨 Wind"
    ])

    with tab1:
        temp_df = df.melt(
            id_vars="date",
            value_vars=[
                "max_temp",
                "temperature",
                "min_temp"
            ],
            var_name="Type",
            value_name="Temperature °C"
        )

        temp_df["Type"] = temp_df["Type"].map({
            "max_temp": "Maximum",
            "temperature": "Average",
            "min_temp": "Minimum"
        })

        fig = px.line(
            temp_df,
            x="date",
            y="Temperature °C",
            color="Type",
            markers=True,
            title="Temperature Forecast"
        )

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

    with tab2:
        fig = px.bar(
            df,
            x="date",
            y="rain",
            title="Expected Rainfall",
            labels={
                "date": "Date",
                "rain": "Rainfall (mm)"
            }
        )

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

        fig2 = px.bar(
            df,
            x="date",
            y="rain_chance",
            title="Rain Probability"
        )

        fig2.update_layout(yaxis_range=[0, 100])

        st.plotly_chart(
            style_figure(fig2),
            **STRETCH
        )

    with tab3:
        fig = px.bar(
            df,
            x="date",
            y="humidity",
            title="Average Humidity"
        )

        fig.update_layout(yaxis_range=[0, 100])

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

    with tab4:
        fig = px.bar(
            df,
            x="date",
            y="wind",
            title="Maximum Wind Speed"
        )

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

    # BIKE ADVISOR

    st.subheader("🏍️ Bike Ride Advisor")

    ride = bike_ride_advisor(weather)

    st.metric(
        "Ride Suitability",
        f"{ride['score']}/100",
        ride["label"],
        delta_color="off"
    )

    if ride["status"] == "GOOD":
        st.success(ride["message"])
    elif ride["status"] == "CAUTION":
        st.warning(ride["message"])
    else:
        st.error(ride["message"])

    for warning in ride["warnings"]:
        st.write("•", warning)

    with st.expander("Ride safety tips"):
        for tip in ride["advice"]:
            st.write("•", tip)

    st.caption(
        "Weather-based estimate only. Always check actual road conditions."
    )

    # HOURLY FORECAST

    st.subheader("🕒 Hourly Forecast")

    day_index = st.selectbox(
        "Select forecast day",
        options=list(range(len(records))),
        format_func=lambda i: f"{labels[i] if i < len(labels) else 'Day'} — {records[i]['date']}",
        key="hourly_forecast_day"
    )

    hourly = records[day_index].get("hourly", [])

    hourly_rows = []

    for hour in hourly:
        hourly_rows.append({
            "Time": hour.get("time", "").split(" ")[-1],
            "Temperature °C": hour.get("temp_c"),
            "Condition": hour.get("condition", "Unknown"),
            "Rain Chance %": hour.get("chance_of_rain", 0),
            "Humidity %": hour.get("humidity"),
            "Wind km/h": hour.get("wind_kph")
        })

    hourly_df = pd.DataFrame(hourly_rows)

    if not hourly_df.empty:
        st.dataframe(
            hourly_df,
            hide_index=True,
            **STRETCH
        )

        fig = px.line(
            hourly_df,
            x="Time",
            y="Temperature °C",
            markers=True,
            title="Hourly Temperature"
        )

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

        fig = px.bar(
            hourly_df,
            x="Time",
            y="Rain Chance %",
            title="Hourly Rain Probability"
        )

        fig.update_layout(yaxis_range=[0, 100])

        st.plotly_chart(
            style_figure(fig),
            **STRETCH
        )

    else:
        st.info("Hourly data is unavailable.")

    # RECOMMENDATIONS

    st.subheader("🧠 Smart Weather Recommendations")

    for recommendation in generate_recommendations(weather):
        st.info(recommendation)

    # ALERTS

    st.subheader("⚠️ Weather Alerts")

    st.info(
        "The standard OpenWeatherMap forecast endpoint used here "
        "does not provide official weather alerts. Check your local "
        "meteorological department for official warnings."
    )


# ============================================================
# 19. MAIN AGENT EXECUTION
# ============================================================

def run_agent(user_input):
    try:
        # Step 1: AI plans the request.
        plan = plan_user_request(user_input)
        intent = plan["intent"]

        # Step 2: Execute the selected tool.
        tool_context, tool_note = execute_tool(
            plan,
            user_input
        )

        # Step 3: Save city and preferences.
        if intent in CITY_INTENTS:
            st.session_state.current_city = plan["city"]

            save_last_city(plan["city"])
            record_city_usage(plan["city"])

        for key, value in list(
            plan["preferences"].items()
        )[:3]:
            if isinstance(value, (str, int, float)):
                save_preference(key, value)

        # Step 4: Generate final conversational answer.
        answer = generate_ai_response(
            user_input,
            tool_context
        )

        return answer, tool_note, True

    except UserInputNeeded as exc:
        return str(exc), None, True

    except ToolError as exc:
        return f"⚠️ {exc}", None, False

    except LLMError as exc:
        return f"⚠️ {exc}", None, False

    except Exception as exc:
        print("Agent error:", type(exc).__name__)

        return (
            "⚠️ Something unexpected happened. "
            "Please try again.",
            None,
            False
        )


# ============================================================
# 20. APP HEADER
# ============================================================

st.markdown("""
<div class="main-title">
    🌦️ Vaanilai Arikai
</div>

<div class="subtitle">
    Your intelligent weather companion.
    Ask anything about the sky.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 21. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 4px;">
        <h2 style="color:#67e8f9;">🌦️ Vaanilai</h2>
        <p style="color:#94a3b8;">
            Your Weather Companion
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if st.button("＋ New Chat", **STRETCH):
        clear_memory()

        st.session_state.messages = []
        st.session_state.dashboard_data = None
        st.session_state.pending_error = None

        st.rerun()

    st.markdown("---")

    st.markdown("### 🌍 Weather Dashboard")

    dashboard_city = st.text_input(
        "Location",
        value=st.session_state.current_city,
        placeholder="Enter city name"
    )

    if st.button("🌤️ Get Weather", **STRETCH):
        if not dashboard_city.strip():
            st.warning("Please enter a city name.")
        else:
            try:
                with st.spinner("Checking the sky..."):
                    dashboard = get_weather_dashboard(
                        dashboard_city.strip()
                    )

                st.session_state.dashboard_data = dashboard
                st.session_state.current_city = dashboard_city.strip()

                save_last_city(dashboard_city.strip())
                record_city_usage(dashboard_city.strip())

                st.success("Weather updated!")

            except ToolError as exc:
                st.error(str(exc))

            except Exception as exc:
                print("Dashboard error:", type(exc).__name__)
                st.error(
                    "Unable to load the dashboard. Please try again."
                )

    frequent = get_frequent_cities()

    if frequent:
        st.caption(
            "⭐ Frequent locations: " + ", ".join(frequent)
        )

    st.markdown("---")

    st.markdown("### 🔊 Voice")

    st.toggle(
        "Read replies aloud (gTTS)",
        value=VOICE_ENABLED,
        key="voice_enabled"
    )

    st.markdown("---")

    st.markdown("### 🗑️ Conversation")

    if st.button("Clear Chat History", **STRETCH):
        clear_memory()

        st.session_state.messages = []
        st.session_state.pending_error = None

        st.rerun()

    st.markdown("---")

    st.caption(
        "Powered by Groq AI + OpenWeatherMap + SerpAPI"
    )


# ============================================================
# 22. CHAT INTERFACE
# ============================================================

def set_suggested_prompt(prompt):
    st.session_state.suggested_prompt = prompt


def retry_last_prompt(prompt):
    st.session_state.pending_error = None
    st.session_state.suggested_prompt = prompt


# Restore conversation from SQLite.
if not st.session_state.messages:
    stored = get_memory()

    st.session_state.messages = [
        {
            "role": role,
            "content": message
        }
        for role, message in stored
    ]


# Read user input.
suggested = st.session_state.pop(
    "suggested_prompt",
    None
)

typed_input = st.chat_input(
    "Message Vaanilai Arikai..."
)

user_input = typed_input or suggested


# Welcome screen.
if (
    not st.session_state.messages
    and not user_input
    and not st.session_state.pending_error
):
    st.markdown("""
    <div class="welcome-container">

        <div style="font-size:62px;">🌦️</div>

        <div class="welcome-heading">
            Hey there! What's happening?
        </div>

        <div class="welcome-description">
            I'm Vaanilai Arikai, your personal AI weather companion.
            <br>
            Ask me about weather anywhere in the world,
            in English or Tanglish!
        </div>

    </div>
    """, unsafe_allow_html=True)


# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("tool_note"):
            st.caption(message["tool_note"])


# Suggested prompts.
if not st.session_state.messages and not user_input:
    st.markdown("### ✨ Try asking me something")

    p1, p2 = st.columns(2)

    with p1:
        st.button(
            "🌧️ Weather in Coimbatore",
            key="sp1",
            on_click=set_suggested_prompt,
            args=("What's the weather in Coimbatore now?",),
            **STRETCH
        )

    with p2:
        st.button(
            "☀️ Tomorrow's forecast",
            key="sp2",
            on_click=set_suggested_prompt,
            args=("Will it rain tomorrow in Coimbatore?",),
            **STRETCH
        )

    p3, p4 = st.columns(2)

    with p3:
        st.button(
            "🌍 Weather in Chennai",
            key="sp3",
            on_click=set_suggested_prompt,
            args=("What's the current weather in Chennai?",),
            **STRETCH
        )

    with p4:
        st.button(
            "🏍️ Bike ride recommendation",
            key="sp4",
            on_click=set_suggested_prompt,
            args=("Is today a good day for a bike ride in Coimbatore?",),
            **STRETCH
        )

    p5, p6 = st.columns(2)

    with p5:
        st.button(
            "🗣️ Naalaiku rain varuma?",
            key="sp5",
            on_click=set_suggested_prompt,
            args=("Coimbatore la naalaiku rain varuma?",),
            **STRETCH
        )

    with p6:
        st.button(
            "🕰️ Yesterday's weather",
            key="sp6",
            on_click=set_suggested_prompt,
            args=("Yesterday weather epdi irundhuchu?",),
            **STRETCH
        )


# Process a new message.
if user_input:
    st.session_state.pending_error = None

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner(
            "Vaanilai is checking the sky... ☁️"
        ):
            answer, tool_note, success = run_agent(
                user_input
            )

        if success:
            st.markdown(answer)

            if tool_note:
                st.caption(tool_note)

            if st.session_state.get(
                "voice_enabled", VOICE_ENABLED
            ):
                speak_response(answer)

        else:
            st.error(answer)

            st.session_state.pending_error = {
                "prompt": user_input,
                "message": answer
            }

            st.button(
                "🔁 Retry",
                key="retry_button",
                on_click=retry_last_prompt,
                args=(user_input,)
            )

    if success:
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "tool_note": tool_note
        })

        save_message("user", user_input)
        save_message("assistant", answer)


# ============================================================
# 23. DISPLAY WEATHER DASHBOARD
# ============================================================

if st.session_state.dashboard_data:
    render_dashboard(
        st.session_state.dashboard_data
    )


# ============================================================
# 24. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#94a3b8;">

    🌦️ Vaanilai Arikai
    <br>
    Built with Python, Groq AI and OpenWeatherMap
    <br>
    Your weather. Your companion. Your forecast.

</div>
""", unsafe_allow_html=True)
