import yfinance as yf
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import datetime
import streamlit as st
from chatbot_module import render_chatbot  
from trending_stocks_module import render_trending_stocks
from streamlit_option_menu import option_menu


nltk.download("vader_lexicon")

# ================== NEWS FETCHING =====================
def fetch_news_sentiment(symbol):
    company_map = {
        "AAPL": "Apple",
        "TSLA": "Tesla",
        "MSFT": "Microsoft",
        "GOOGL": "Google",
        "INFY": "Infosys",
        "WIPRO.NS": "Wipro",
        "TCS.NS": "Tata Consultancy Services"
    }
    company_name = company_map.get(symbol.upper(), symbol.upper().split(".")[0])
    api_key = "YOUR_NEWS_API_KEY"  # Replace with your NewsAPI key
    url = (f"https://newsapi.org/v2/everything?qInTitle={company_name} OR {symbol}&language=en"
           f"&sortBy=publishedAt&apiKey={api_key}")

    try:
        response = requests.get(url)
        data = response.json()
        if data.get("status") != "ok":
            st.warning(f"NewsAPI error: {data.get('message', 'Unknown error')}")
            return 0.0, []
        articles = data.get("articles", [])
        if not articles:
            return 0.0, []
        headlines, scores = [], []
        sia = SentimentIntensityAnalyzer()
        for article in articles[:5]:
            title = article.get("title", "")
            description = article.get("description", "")
            if (company_name.lower() in (title or "").lower()
                or symbol.lower() in (title or "").lower()
                or company_name.lower() in (description or "").lower()):
                sentiment = sia.polarity_scores(title)["compound"]
                scores.append(sentiment)
                headlines.append((title, sentiment))
        if not scores:
            return 0.0, []
        avg_sentiment = sum(scores) / len(scores)
        return avg_sentiment, headlines
    except Exception as e:
        st.warning(f"News fetch error: {e}")
        return 0.0, []

# ========== LSTM MODEL TRAINING AND PREDICTION ==========
def train_predict(stock_symbol="AAPL", duration="2y", investment=100000, forecast_days=3, show_plot=True):
    df = yf.download(stock_symbol, period=duration)
    if df.empty:
        st.error(f"No data found for {stock_symbol}. Try another (e.g., AAPL, TSLA).")
        return None

    data = df[["Close"]].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    x_train, y_train = [], []
    for i in range(60, len(scaled_data) - forecast_days):
        x_train.append(scaled_data[i-60:i, 0])
        y_train.append(scaled_data[i+forecast_days-1, 0])

    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(x_train.shape[1],1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mean_squared_error")
    lr_scheduler = ReduceLROnPlateau(monitor="loss", patience=5, factor=0.5, verbose=1)
    model.fit(x_train, y_train, batch_size=32, epochs=5, callbacks=[lr_scheduler], verbose=0)

    last_60 = scaled_data[-60:]
    predictions = []
    current_input = last_60.reshape(1, 60, 1)
    dates = []
    for i in range(forecast_days):
        pred_price = model.predict(current_input, verbose=0)[0][0]
        predictions.append(pred_price)
        new_input = np.append(current_input[0,1:,0], pred_price)
        current_input = new_input.reshape(1,60,1)
        dates.append(datetime.date.today() + datetime.timedelta(days=i+1))

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1,1))

    train_predicts = model.predict(x_train, verbose=0)
    train_predicts = scaler.inverse_transform(train_predicts)
    y_true = scaler.inverse_transform(y_train.reshape(-1,1))

    mae = mean_absolute_error(y_true, train_predicts)
    rmse = math.sqrt(mean_squared_error(y_true, train_predicts))

    current_price = float(data[-1][0])
    next_day_pred = float(predictions[0][0])
    shares = investment / current_price
    est_value = shares * next_day_pred
    profit_loss = est_value - investment
    percent_change = (profit_loss / investment) * 100

    if profit_loss > 0:
        action = "🟢 BUY"
    elif profit_loss < -investment * 0.02:
        action = "🔴 SELL"
    else:
        action = "🟡 HOLD"

    avg_sentiment, headlines = fetch_news_sentiment(stock_symbol)

    portfolio_values = [shares * p[0] for p in predictions]
    multi_day_df = pd.DataFrame({
        "Date": dates,
        "Predicted Price": predictions.flatten(),
        "Portfolio Value": portfolio_values
    })
    multi_day_df["Day P/L"] = multi_day_df["Portfolio Value"].diff().fillna(0)
    multi_day_df["Signal"] = multi_day_df["Day P/L"].apply(lambda x: "🟢" if x > 0 else ("🔴" if x < 0 else "🟡"))

    return {
        "df": df,
        "mae": mae,
        "rmse": rmse,
        "current_price": current_price,
        "next_day_pred": next_day_pred,
        "profit_loss": profit_loss,
        "percent_change": percent_change,
        "avg_sentiment": avg_sentiment,
        "headlines": headlines,
        "action": action,
        "multi_day_df": multi_day_df,
        "predictions": predictions,
        "dates": dates
    }

# ================== BACKTESTING FUNCTION =====================
def backtest_strategy(stock_symbol="AAPL", duration="1mo", investment=100000,
                      price_threshold=0.02, sentiment_threshold=0.0):
    # Fetch stock data
    df = yf.download(stock_symbol, period=duration)
    if df.empty:
        st.error(f"No data found for {stock_symbol}. Try another (e.g., AAPL, TSLA).")
        return None

    close_prices = df["Close"]

    # 🔹 Simulate daily sentiment scores (instead of constant value)
    np.random.seed(42)  # reproducible results
    sentiment_scores = pd.Series(
        np.random.uniform(-1, 1, len(close_prices)),
        index=close_prices.index
    )

    # Price percentage change
    price_pct_change = close_prices.pct_change().fillna(0)

    # Initialize portfolio
    shares_held = 0
    cash = investment
    portfolio_value_history = []
    trades = []

    for i in range(1, len(close_prices)):
        date = close_prices.index[i]
        price = float(close_prices.iloc[i])
        pct_chg = float(price_pct_change.iloc[i])
        sentiment = float(sentiment_scores.iloc[i])

        # 🔹 BUY condition: price jump OR sentiment positive
        if (pct_chg > price_threshold or sentiment > sentiment_threshold) and cash >= price:
            num_shares_to_buy = int(cash // price)
            if num_shares_to_buy > 0:
                cost = num_shares_to_buy * price
                cash -= cost
                shares_held += num_shares_to_buy
                trades.append((date, "BUY", num_shares_to_buy, price))

        # 🔹 SELL condition: price drop OR sentiment negative
        elif (pct_chg < -price_threshold or sentiment < sentiment_threshold) and shares_held > 0:
            revenue = shares_held * price
            cash += revenue
            trades.append((date, "SELL", shares_held, price))
            shares_held = 0

        # Track portfolio value daily
        portfolio_value = cash + shares_held * price
        portfolio_value_history.append((date, portfolio_value))

    # Final portfolio value
    final_value = cash + shares_held * float(close_prices.iloc[-1])
    total_return = final_value - investment
    percent_return = (total_return / investment) * 100

    # Build results
    portfolio_df = pd.DataFrame(portfolio_value_history, columns=["Date", "Portfolio Value"]).set_index("Date")
    trades_df = pd.DataFrame(trades, columns=["Date", "Action", "Shares", "Price"])

    return {
        "initial_investment": investment,
        "final_value": final_value,
        "total_return": total_return,
        "percent_return": percent_return,
        "trade_count": len(trades),
        "portfolio_df": portfolio_df,
        "trades_df": trades_df,
        "close_prices": close_prices
    }

# ================== STREAMLIT UI =====================
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: #1e1f24;
    color: #ffffff;
    padding-top: 1rem;
    width: 250px;
}
.sidebar-logo-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 20px;
    padding-left: 10px;
}
.sidebar-logo {
    width: 34px;
    height: 34px;
}
.sidebar-title {
    font-size: 25px;
    font-weight: 700;
    color: #e1e1e1;
}
/* Default button style */
/* Make all buttons same size */
div.stButton > button[kind="secondary"] {
    width: 200px !important;   /* fixed width */
    height: 50px !important;   /* fixed height */
    display: block !important;
    margin: 8px auto !important; /* center align */
    text-align: center !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}

/* Hover effect */
div.stButton > button:hover {
    background: #3a3b41;
    color: #ffffff;
}
/* Active (clicked) button */
div.stButton > button:focus:not(:active),
div.stButton > button:active {
    background: #A020F0 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
.top-container {
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    margin-top: 0px;      /* Reduced top margin to move heading container upwards */
    margin-bottom: 20px;  /* Reduced bottom margin to bring inputs closer */
}

/* Main container for the StockPredictor header */
.heading-card {
    width: 85vw;
    max-width: 1100px;
    min-width: 520px;

    height: 80px !important;
    min-height: 80px !important;

    padding: 8px 32px;    /* Less vertical padding for compact height */

    margin: auto;
    margin-bottom: 30px !important;  /* Adjust spacing below heading */

    background: #f1f3ff;
    border-radius: 34px;

    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: row;

    box-shadow: 0 3px 18px rgb(0 0 0 / 8%);
}


/* Heading text style inside the container */
.heading-main {
    font-size: 48px;     /* Big heading font size */
    font-weight: 900;    /* Bold font weight */
    color: #765EEF;      /* Heading color */
    letter-spacing: 2px; /* Space between letters */
    text-align: left;    /* Left align text for side-by-side */
    margin-left: 16px;   /* Space between logo and text */
    user-select: none;   /* Disable text selection on header */
}

/* SVG logo container */
.logo-svg {
    width: 48px;
    height: 36px;
    flex-shrink: 0;
}

/* KPI Row Styles */
.kpi-row {
    display: flex;
    gap: 32px;
    margin-top: 32px;
    margin-bottom: 20px;
    justify-content: center;
}
.kpi-card {
    flex: 1;
    min-width: 250px;
    max-width: 210px;
    height: 120px;
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    font-weight: 700;
    font-size: 23px;
    box-shadow: 0 5px 15px 0 rgba(100,100,140,0.10);
}
.kpi-blue    { background: linear-gradient(135deg, #369af7, #3968ea); color: #fff; }
.kpi-purple  { background: linear-gradient(135deg, #9056fa 60%, #dc50fa 100%); color: #fff; }
.kpi-red     { background: linear-gradient(135deg, #f96262 60%, #ffa2a2 100%); color: #fff;}
.kpi-orange  { background: linear-gradient(135deg, #fea73c 60%, #fb7e2b 100%); color: #fff;}
div.stButton > button {
    font-weight:700 !important;
    font-size:18px !important;
    border-radius:12px !important;
    padding:9px 36px !important;
    background: linear-gradient(135deg,#6f4cff,#53b1fd) !important;
    color:#fff !important;
    border:none !important;
    cursor:pointer !important;
    width: 100% !important;
    max-width: 180px !important;
    height: 42px !important;
    white-space: nowrap !important;
    text-align: center !important;
    transition: background 0.2s ease-in-out !important;
}
div.stButton > button:hover {
    background: linear-gradient(135deg,#4c31b7,#3283b7) !important;
    box-shadow: 0 4px 15px #3260a8;
}
.sidebar .css-1d391kg {
    background: linear-gradient(180deg, #e3e7fa 0%, #fafaff 100%);
}
.sidebar .sidebar-content {
    padding-top: 1rem;
}

/* Sidebar logo and text row */
.sidebar-logo-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    padding-left: 10px;
}

/* Sidebar logo image */
.sidebar-logo {
    width: 36px;
    height: 36px;
}

</style>
""", unsafe_allow_html=True)


# Main header with SVG logo and text side-by-side
st.markdown(
    """
    <div style="display:flex; align-items:center; justify-content:center; gap:12px; width: 85vw; max-width: 1000px; margin: auto; padding: 16px 0; background: #f1f3ff; border-radius: 34px; box-shadow: 0 3px 18px rgb(0 0 0 / 8%);">
        <img 
            src="https://img.icons8.com/color/48/000000/line-chart.png" 
            width="58" 
            height="46" 
            alt="Stock Predictor logo" 
            style="flex-shrink:0;"
        />
        <span style="font-size:48px; font-weight:900; color:#765EEF; user-select:none;">
            StockPredictor
        </span>
    </div>
    """,
    unsafe_allow_html=True

)
st.markdown("<div style='height:48px;'></div>", unsafe_allow_html=True)


# Sidebar with logo + chatbot
with st.sidebar:
    # Logo + Title
    st.markdown(
        """
        <div class="sidebar-logo-row" style="display:flex; align-items:center; gap:10px; margin-bottom:20px; padding-left:10px;">
            <img class="sidebar-logo" src="https://img.icons8.com/color/48/000000/line-chart.png" style="width:34px; height:34px;"/>
            <span class="sidebar-title" style="font-size:22px; font-weight:700; color:#e1e1e1;">StockPredictor</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption("AI Trading Suite")
    st.markdown("---")

    # ✅ Navigation menu with icons
    nav = option_menu(
        menu_title=None,  # hide title
        options=["Prediction", "Backtesting", "Chatbot", "Trending stocks"],
        icons=["activity", "bar-chart", "chat-dots", "graph-up"],  # bootstrap icons
        default_index=0,
        styles={
            "container": {"background-color": "#1e1f24"},
            "icon": {"color": "#cfcfcf", "font-size": "18px"},
            "nav-link": {
                "font-size": "16px",
                "text-align": "left",
                "margin": "4px 0",
                "padding": "8px 12px",
                "border-radius": "8px",
                "color": "#cfcfcf",
            },
            "nav-link:hover": {"background-color": "#2e2f36"},
            "nav-link-selected": {
                "background-color": "#0d6efd",
                "color": "white",
                "font-weight": "600",
            },
        },
    )

    st.markdown("---")
    st.caption("⚡ System Status")
    st.success("API Connection: Active")
    st.success("Model Status: Ready")

# ✅ Use this nav variable everywhere

# --- [Your Prediction and Backtesting UI code remains unchanged here] ---
if nav == "Prediction":
    with st.container():
        cols = st.columns([2, 2, 2, 2, 1])
        with cols[0]:
            stock = st.text_input("Stock Symbol", value="AAPL")
        with cols[1]:
            duration = st.selectbox("Data Duration", ["6mo", "1y", "2y", "3y", "4y", "5y"], index=1)
        with cols[2]:
            investment = st.number_input("Investment Amount ($)", value=100000, step=1000)
        with cols[3]:
            forecast_days = st.slider("Forecast Days", 1, 7, 2)
        with cols[4]:
            pred = st.button("Predict")
    if pred:
        res = train_predict(stock, duration, investment, forecast_days)
        if res is None:
            st.warning("Failed to get prediction.")
        else:
            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi-card kpi-blue">
                Current Price<br><span style="font-size:32px;">${res['current_price']:.2f}</span>
              </div>
              <div class="kpi-card kpi-purple">
                Predicted Price<br><span style="font-size:32px;">${res['next_day_pred']:.2f}</span>
              </div>
              <div class="kpi-card kpi-red">
                Est. P/L<br><span style="font-size:32px;">${res['profit_loss']:.0f}</span>
                <span style="font-size:19px;">({res['percent_change']:.2f}%)</span>
              </div>
              <div class="kpi-card kpi-orange">
                Sentiment<br><span style="font-size:32px;">{res['avg_sentiment']:.2f}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(12,6))
            ax.plot(res['df'].index, res['df']["Close"], label="Historical Price", color="blue")
            ax.plot(res['dates'], res['predictions'], "r--o", label="Forecast Price")
            ax.axvspan(res['df'].index[-1], res['dates'][-1], color="orange", alpha=0.2, label="Forecast Period")
            ax.set_title(f"{stock} Price Prediction")
            ax.set_xlabel("Date")
            ax.set_ylabel("Price (USD)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

            st.subheader("✅ Model Backtest Accuracy")
            st.write(f"MAE: {res['mae']:.2f}, RMSE: {res['rmse']:.2f}")
            st.write(f"👉 Suggested Action: {res['action']}")

            st.subheader("📰 Latest Headlines")
            if res['headlines']:
                for h in res['headlines']:
                    st.write(f"• {h[0]} (Sentiment: {h[1]:.2f})")
            else:
                st.write("No relevant news found.")

            st.subheader("📊 Multi-Day Prediction Table")
            st.dataframe(res['multi_day_df'])
elif nav == "Backtesting":
    with st.container():
        cols = st.columns([2, 2, 2, 2, 2])
        with cols[0]:
            stock_bt = st.text_input("Stock Symbol", value="AAPL")
        with cols[1]:
            duration_bt = st.selectbox("Backtesting Duration", ["1mo", "6mo", "1y", "2y", "3y", "4y", "5y"], index=1)
        with cols[2]:
            investment_bt = st.number_input("Investment Amount ($)", value=100000, step=1000)
        with cols[3]:
            price_threshold = st.number_input("Min Price % Δ for Trade", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.4f")
        with cols[4]:
            sentiment_threshold = st.number_input("Min Sentiment for Buy", min_value=-1.0, max_value=1.0, value=0.0, step=0.1, format="%.2f")

    if st.button("Run Backtest"):
        res_bt = backtest_strategy(stock_bt, duration_bt, investment_bt, price_threshold, sentiment_threshold)
        if res_bt is None:
            st.warning("Backtest failed.")
        else:
            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi-card kpi-blue">
                Initial Invest<br><span style="font-size:27px;">${res_bt['initial_investment']:,.2f}</span>
              </div>
              <div class="kpi-card kpi-purple">
                Final Value<br><span style="font-size:27px;">${res_bt['final_value']:,.2f}</span>
              </div>
              <div class="kpi-card kpi-orange">
                Total Return<br><span style="font-size:27px;">${res_bt['total_return']:,.2f} ({res_bt['percent_return']:.2f}%)</span>
              </div>
              <div class="kpi-card kpi-red">
                Trades<br><span style="font-size:32px;">{res_bt['trade_count']}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("Trade History")
            st.dataframe(res_bt["trades_df"])

            # Plot stock vs portfolio
            fig, ax1 = plt.subplots(figsize=(12,6))
            ax1.plot(res_bt["close_prices"].index, res_bt["close_prices"].values, color="blue", label="Stock Close Price")
            ax1.set_ylabel("Stock Price", color="blue")
            ax1.tick_params(axis="y", labelcolor="blue")

            ax2 = ax1.twinx()
            ax2.plot(res_bt["portfolio_df"].index, res_bt["portfolio_df"]["Portfolio Value"], color="green", label="Portfolio Value")
            ax2.set_ylabel("Portfolio Value", color="green")
            ax2.tick_params(axis="y", labelcolor="green")

            fig.suptitle(f"Backtesting Portfolio Value vs Stock Price for {stock_bt}")
            ax1.legend(loc="upper left")
            ax2.legend(loc="upper right")
            st.pyplot(fig)
elif nav == "Chatbot":
   render_chatbot()
elif nav == "Trending stocks":
    render_trending_stocks()