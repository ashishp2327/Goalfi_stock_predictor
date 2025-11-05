import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import matplotlib.pyplot as plt

# --- Title ---
st.set_page_config(page_title="NIFTY Stock Price Predictor", page_icon="📈", layout="wide")
st.title("📈 NIFTY Stock Price Predictor")
st.write("Welcome to the Stock Predictor App!")

# --- User Input ---
ticker = st.text_input("Enter stock ticker symbol (e.g., ^NSEI for NIFTY):", "RELIANCE.NS")
st.success(f"You entered: {ticker}")

# --- Load Data ---
@st.cache_data
def load_data(symbol):
    data = yf.download(symbol, period="2y", interval="1d")
    data.dropna(inplace=True)
    return data

if ticker:
    df = load_data(ticker)

    if df.empty:
        st.error("No data found for this ticker symbol. Try another one.")
    else:
        st.subheader(f"Stock Data for {ticker}")
        st.dataframe(df.tail())

        # --- Feature Engineering ---
        df['RSI'] = ta.momentum.RSIIndicator(df['Close'].squeeze(), window=14).rsi()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['MACD'] = ta.trend.MACD(df['Close'].squeeze()).macd()

        # --- Charts ---
        st.subheader("📊 Closing Price and Moving Averages")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df.index, df['Close'], label='Close Price')
        ax.plot(df.index, df['SMA_20'], label='SMA 20', linestyle='--')
        ax.plot(df.index, df['EMA_20'], label='EMA 20', linestyle='--')
        ax.legend()
        st.pyplot(fig)

        st.subheader("📉 RSI Indicator")
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(df.index, df['RSI'], label='RSI', color='orange')
        ax.axhline(70, color='red', linestyle='--')
        ax.axhline(30, color='green', linestyle='--')
        ax.legend()
        st.pyplot(fig)

        st.subheader("📈 MACD Indicator")
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(df.index, df['MACD'], label='MACD', color='purple')
        ax.legend()
        st.pyplot(fig)

        st.success("✅ Data loaded and indicators calculated successfully!")
