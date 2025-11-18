import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import talib as ta
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import backtrader as bt
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="StockAnalyzer", layout="wide")
st.title("🛡️ StockAnalyzer – Trading App mit KI-Vorhersage")

if 'portfolio' not in st.session_state:
    st.session_state.portfolio = pd.DataFrame(columns=['Ticker', 'Shares', 'Buy_Price', 'Buy_Date'])

st.sidebar.header("Eingaben")
ticker = st.sidebar.text_input("Ticker (z.B. AAPL, TSLA, BTC-USD)", value="AAPL")
period = st.sidebar.selectbox("Zeitraum", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"])

if st.sidebar.button("Portfolio hinzufügen"):
    shares = st.sidebar.number_input("Anzahl Aktien", min_value=1)
    buy_price = st.sidebar.number_input("Kaufpreis", min_value=0.01)
    st.session_state.portfolio = pd.concat([st.session_state.portfolio, pd.DataFrame({
        'Ticker': [ticker], 'Shares': [shares], 'Buy_Price': [buy_price], 'Buy_Date': [datetime.now()]
    })], ignore_index=True)

@st.cache_data(ttl=300)
def load_data(ticker, period):
    try:
        data = yf.download(ticker, period=period, progress=False)
        if data.empty:
            raise ValueError("Keine Daten")
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        info = yf.Ticker(ticker).info
        data['PE_Ratio'] = info.get('trailingPE', np.nan)
        data['EPS'] = info.get('trailingEps', np.nan)
        data['Dividend'] = info.get('dividendRate', 0)
        return data
    except Exception as e:
        st.error(f"Fehler: {e}")
        return pd.DataFrame()

data = load_data(ticker, period)

if not data.empty:
    close_prices = np.array(data['Close'], dtype=np.float64)

    try:
        data['SMA_20'] = ta.SMA(close_prices, timeperiod=20)
        data['RSI'] = ta.RSI(close_prices, timeperiod=14)
        data['MACD'], data['MACD_Signal'], _ = ta.MACD(close_prices)
        upper, middle, lower = ta.BBANDS(close_prices, timeperiod=20)
        data['BB_Upper'] = upper
        data['BB_Lower'] = lower
    except:
        st.warning("TA-Lib nicht verfügbar – Fallback zu Pandas")
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['RSI'] = 50
        data['MACD'] = 0
        data['MACD_Signal'] = 0
        data['BB_Upper'] = data['Close']
        data['BB_Lower'] = data['Close']

    pct_changes = data['Close'].pct_change().dropna()
    data['Sharpe_Ratio'] = (pct_changes.mean() / pct_changes.std()) * np.sqrt(252) if len(pct_changes) > 1 else np.nan
    data['Volatility'] = pct_changes.std() * np.sqrt(252) if len(pct_changes) > 0 else np.nan

    @st.cache_data
    def predict_lstm(data, days=7):
        try:
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(close_prices.reshape(-1, 1))
            X, y = [], []
            for i in range(60, len(scaled)):
                X.append(scaled[i-60:i, 0])
                y.append(scaled[i, 0])
            X, y = np.array(X), np.array(y)
            X = X.reshape((X.shape[0], X.shape[1], 1))
            model = Sequential([LSTM(50, return_sequences=True, input_shape=(60, 1)), LSTM(50), Dense(1)])
            model.compile(optimizer='adam', loss='mse')
            model.fit(X, y, epochs=10, batch_size=32, verbose=0)
            last_60 = scaled[-60:].reshape(1, 60, 1)
            pred = model.predict(last_60, verbose=0)
            pred_price = scaler.inverse_transform(pred)[0][0]
            return [data['Close'].iloc[-1]] + [pred_price] * days
        except:
            prices = data['Close'].dropna()
            model = LinearRegression()
            model.fit(np.arange(len(prices)).reshape(-1,1), prices)
            future = model.predict(np.arange(len(prices), len(prices)+days).reshape(-1,1))
            return [prices.iloc[-1]] + list(future)

    future_prices = predict_lstm(data)

    def generate_signals(data):
        signals = ['Hold'] * len(data)
        for i in range(1, len(data)):
            rsi = data['RSI'].iloc[i]
            macd = data['MACD'].iloc[i]
            macd_sig = data['MACD_Signal'].iloc[i]
            price = data['Close'].iloc[i]
            sma = data['SMA_20'].iloc[i]
            signal = "Hold"
            if rsi < 30 and macd > macd_sig and price > sma:
                signal = "Buy"
            elif rsi > 70 or macd < macd_sig:
                signal = "Sell"
            if future_prices[-1] > price * 1.02:
                signal = "Strong Buy"
            signals[i] = signal
        data['Signal'] = signals
        return data

    data = generate_signals(data)

    current_price = data['Close'].iloc[-1]
    stop_loss = current_price * 0.98
    take_profit = current_price * 1.05
    var = np.percentile(pct_changes, 5) * current_price if len(pct_changes) > 0 else 0

    class SignalStrategy(bt.Strategy):
        def next(self):
            if not hasattr(self.data, 'rsi'): return
            if self.data.rsi[0] < 30:
                self.buy()
            elif self.data.rsi[0] > 70:
                self.sell()

    @st.cache_data
    def backtest(ticker, data):
        cerebro = bt.Cerebro()
        ohlcv = data[['Open','High','Low','Close','Volume']].copy()
        cerebro.adddata(bt.feeds.PandasData(dataname=ohlcv))
        cerebro.addstrategy(SignalStrategy)
        cerebro.broker.setcash(10000)
        cerebro.run()
        return cerebro.broker.getvalue()

    bt_value = backtest(ticker, data)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Charts", "🔮 Signal & Vorhersage", "⚡ Backtest", "💼 Portfolio"])

    with tab1:
        fig = make_subplots(rows=2, cols=2, subplot_titles=('Preis & SMA', 'RSI', 'MACD', 'Bollinger'))
        fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close'), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data['SMA_20'], name='SMA20'), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data['RSI'], name='RSI'), row=2, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data['MACD'], name='MACD'), row=2, col=2)
        fig.add_trace(go.Scatter(x=data.index, y=data['MACD_Signal'], name='Signal'), row=2, col=2)
        fig.add_trace(go.Scatter(x=data.index, y=data['BB_Upper'], name='Upper'), row=1, col=2)
        fig.add_trace(go.Scatter(x=data.index, y=data['BB_Lower'], name='Lower'), row=1, col=2)
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("P/E", f"{data['PE_Ratio'].iloc[-1]:.1f}" if not np.isnan(data['PE_Ratio'].iloc[-1]) else "N/A")
        col2.metric("EPS", f"{data['EPS'].iloc[-1]:.2f}" if not np.isnan(data['EPS'].iloc[-1]) else "N/A")
        col3.metric("Sharpe", f"{data['Sharpe_Ratio'].iloc[-1]:.2f}" if not np.isnan(data['Sharpe_Ratio'].iloc[-1]) else "N/A")

    with tab2:
        st.write(f"**{data['Signal'].iloc[-1]}** bei {current_price:.2f} USD")
        st.info(f"Stop-Loss: {stop_loss:.2f} | Take-Profit: {take_profit:.2f}")
        pred_fig = go.Figure(go.Scatter(y=future_prices, mode='lines+markers', name='7-Tage-Prognose'))
        st.plotly_chart(pred_fig)

    with tab3:
        st.metric("Backtest-Endwert (10k Start)", f"{bt_value:.0f} USD")
        st.metric("Rendite", f"{((bt_value-10000)/10000*100):.1f}%")

    with tab4:
        if not st.session_state.portfolio.empty:
            st.dataframe(st.session_state.portfolio)
        else:
            st.info("Portfolio leer – oben hinzufügen")

    if data['Signal'].iloc[-1] in ['Buy', 'Strong Buy']:
        st.sidebar.success(f"🔔 {ticker} – {data['Signal'].iloc[-1]}!")
    elif data['Signal'].iloc[-1] == 'Sell':
        st.sidebar.warning(f"🔔 {ticker} – Sell!")

else:
    st.warning("Keine Daten – anderen Ticker probieren")

st.caption("By Grok – kostenlos & open source")
