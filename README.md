# 🌦️ Vaanilai Arikai – Your AI-Powered Weather Companion

> More than just a weather forecast — a little AI companion that helps you understand the weather and plan your day!

**Vaanilai Arikai** is an AI-powered weather assistant built using Python and Streamlit. It combines large language models, real-time weather data, web search, and conversational memory to make checking the weather more interactive and useful.

It is proudly developed by **Dev** — the human behind the AI and the reason it has a job! 😂

## ✨ Features

- 🌤️ **Current Weather:** Get current weather conditions for your chosen city.
- 📅 **Weather Forecast:** Explore upcoming weather forecasts.
- 📊 **Interactive Dashboard:** Visualize weather information using charts and data.
- 🤖 **AI-Powered Conversations:** Ask weather-related questions in natural language.
- 🔎 **Web Search:** Retrieve additional information using web search.
- 🧠 **Conversation Memory:** Retain chat history using SQLite.
- ☔ **Smart Recommendations:** Get practical suggestions based on weather conditions.
- 🏍️ **Bike Ride Advisor:** Get weather-based suggestions before heading out.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Groq API | AI model and conversational intelligence |
| OpenWeatherMap API | Weather data |
| SerpAPI | Web search integration |
| SQLite | Conversation memory |
| Pandas | Data processing |
| Plotly | Interactive visualizations |

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/N-Devanand/vaanilai-arikai.git
```

### 2. Navigate to the project folder

```bash
cd vaanilai-arikai
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root directory.

Add your own API keys:

```env
GROQ_API_KEY=your_groq_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
SERP_API_KEY=your_serpapi_key
```

**Important:** Never upload your `.env` file or expose your API keys publicly.

### 5. Run the application

```bash
python -m streamlit run main.py
```

Your application should open in your browser.

## 📁 Project Structure

```text
vaanilai-arikai/
│
├── main.py
├── requirements.txt
├── test_weather.py
├── README.md
├── .gitignore
│
└── .env                 # Private – not uploaded
```

The SQLite database is generated locally when the application runs.

## 🔑 API Services

You'll need API access from:

- [Groq](https://console.groq.com/) – AI model access
- [OpenWeatherMap](https://openweathermap.org/api) – Weather information
- [SerpAPI](https://serpapi.com/) – Web search

Check each provider's current plan and API limits before use.

## 🎯 Project Goal

The goal of Vaanilai Arikai is to make weather information easier to access through natural conversations, useful recommendations, and interactive visualizations.

Instead of simply displaying numbers and forecasts, it aims to make weather information more understandable and practical for everyday decisions.

## 👨‍💻 Developer

**Developed by Dev**

Built with Python, AI, curiosity, and probably too much debugging! 😂

If you find this project interesting, feel free to explore the repository and share your feedback.

---

⭐ If you like this project, consider giving it a star!
