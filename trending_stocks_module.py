import yfinance as yf
import requests
from bs4 import BeautifulSoup
import pandas as pd
import streamlit as st

# ----------------- Helpers -----------------
def fetch_today_trending_symbols():
    """Fetch today's top trending stock symbols from Yahoo Finance"""
    url = "https://finance.yahoo.com/markets/stocks/trending/"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.text, "html.parser")

    symbols = []
    table = soup.find("table")
    if table:
        rows = table.find_all("tr")
        for row in rows[1:]:  # skip header
            symbol_cell = row.find("td")
            if symbol_cell:
                symbol = symbol_cell.text.strip()
                if symbol:
                    symbols.append(symbol)
    return symbols[:8]  # limit to first 8


def get_trending_data(symbols):
    """Fetch live market data for the given symbols using yfinance"""
    if not symbols:
        return pd.DataFrame()
    ticker_str = " ".join(symbols)
    tickers = yf.Tickers(ticker_str)
    data = []
    for symbol in symbols:
        try:
            info = tickers.tickers[symbol].info
            data.append({
                "Symbol": symbol,
                "Name": info.get("shortName", "N/A"),
                "Price": info.get("currentPrice", None),  # keep None instead of "N/A"
                "Change (%)": (info.get("regularMarketChangePercent", None)),
                "Volume": info.get("volume", None),
            })
        except Exception:
            continue
    return pd.DataFrame(data)


def color_percent(val):
    try:
        val = float(val)
        if val > 0:
            return "color: green"
        elif val < 0:
            return "color: red"
        else:
            return "color: gray"
    except:
        return "color: black"


# ----------------- UI -----------------
def render_trending_stocks():
    st.header("🔥 Today’s Trending Stocks ")
    with st.spinner("Fetching trending stocks..."):
        trending_symbols = fetch_today_trending_symbols()
        trending_df = get_trending_data(trending_symbols)

    if trending_df.empty:
        st.error("Could not fetch trending stocks. Please try again.")
    else:
        # Ensure numeric columns are really numbers (bad values -> NaN)
        numeric_cols = ["Price", "Change (%)", "Volume"]
        for col in numeric_cols:
            trending_df[col] = pd.to_numeric(trending_df[col], errors="coerce")

        # Replace NaN with "N/A" for display
        styled_trending = (
            trending_df.fillna("N/A")
            .style
            .applymap(color_percent, subset=["Change (%)"])
            .format({
                "Price": lambda x: f"${x:,.2f}" if isinstance(x, (int, float)) else x,
                "Change (%)": lambda x: f"{x:.2f}%" if isinstance(x, (int, float)) else x,
                "Volume": lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x,
            })
        )

        st.dataframe(styled_trending, use_container_width=True)
