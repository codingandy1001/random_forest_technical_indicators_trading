import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from preprocessor import preprocessor
from technical_indicators import TechnicalIndicatorExtractor
from random_forest import RandomForest
from barrier_backtest import simulate_barrier_positions

# get the top 50 tickers in the S&P 500 index by market capitalization
tickers = [
    'AAPL', 'MSFT', 'AMZN', 'FB', 'GOOGL', 'GOOG', 'TSLA', 'NVDA', 'JPM', 'JNJ',
    'V', 'WMT', 'PG', 'DIS', 'HD', 'PYPL', 'ADBE', 'NFLX', 'CMCSA', 'PEP',
    'XOM', 'KO', 'PFE', 'MRK', 'ABT', 'TMO', 'CSCO', 'QCOM', 'NEE', 'DOW',
    'HON', 'RTN', 'BA', 'LMT', 'GD', 'MDT', 'UNH', 'CVS', 'COST',
    'SBUX', 'LOW', 'NKE'
]

# load historical data for the tickers
def load_data(symbol):

    direc = 'data/'
    os.makedirs(direc, exist_ok=True)

    file_name = os.path.join(direc, symbol + '.csv')

    if not os.path.exists(file_name):

        ticker = yf.Ticker(symbol)
        df = ticker.history(start='2005-01-01', end='2026-06-30')

        df.to_csv(file_name)

    df = pd.read_csv(file_name)
    df["Date"] = df["Date"].astype("string")
    df["Date"] = df["Date"].str[:10]
    df['Date'] = pd.to_datetime(df["Date"])
    df['return'] = df['Close'].pct_change()
    df.set_index(df["Date"], inplace=True, drop=True)

    df['symbol'] = symbol
    if len(df) == 0:
        os.remove(file_name)
        return None

    return df

holder = []
ticker_with_data = []
for symbol in tickers:
    df = load_data(symbol)
    if df is not None:
        holder.append(df)
        ticker_with_data.append(symbol)

            
tickers = ticker_with_data[:]

# Signals use a next-session open entry and persistent 5% take-profit/stop-loss barriers.
minimum_train_rows = 3 * 252
test_window = 63  # roughly one quarter of trading sessions
tuning_interval = 252  # retune at most once per year for each stock
preprocessor = preprocessor(alpha=0.2, ma_window=5, rsi_window=5)

preprocessed_data = []
for df in holder:
    preprocessed_df = preprocessor.transform(df)
    preprocessed_data.append(preprocessed_df)

# preparing technical indicators for the model
extractor = TechnicalIndicatorExtractor(rsi_window=14, stoch_window=14, macd_fast=12, macd_slow=26, macd_signal=9, proc_window=10)

extracted_indicators = []
for df, symbol in zip(preprocessed_data, tickers):
    extracted_df = extractor.transform(df)
    extracted_df['symbol'] = symbol
    extracted_indicators.append(extracted_df)

prediction_results = []

# Expanding-window walk-forward: train on prior outcomes and test every session.
for symbol, stock_data in zip(tickers, extracted_indicators):
    tuned_params = {
        'n_estimators': 200,
        'max_depth': 6,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'max_features': 'sqrt',
        'bootstrap': True,
    }
    last_tune_at = None

    for test_start in range(minimum_train_rows, len(stock_data), test_window):
        test_df = stock_data.iloc[test_start:test_start + test_window]
        if test_df.empty:
            continue
        validation_start = test_df['Date'].iloc[0]
        train_candidates = stock_data.iloc[:test_start]
        train_df = train_candidates[
            train_candidates['label_end_date'] < validation_start
        ]
        if train_df.empty:
            continue

        model = RandomForest(
            name=f"RF_{symbol}",
            train_data=train_df,
            test_data=test_df,
            k=5,
            num_top_features=10,
            cv_gap=0,
            should_cross_val=False,
        )
        model.initialize(
            **tuned_params,
            n_jobs=-1,
            verbose=0,
            should_cross_val=False,
        )

        if last_tune_at is None or test_start - last_tune_at >= tuning_interval:
            tuned_params = model.tune(should_random_search=True, n_iter=8)
            last_tune_at = test_start

        result = model.fit()
        result['symbol'] = symbol
        prediction_results.append(result)

if not prediction_results:
    raise ValueError(
        f"No walk-forward results: each stock needs more than {minimum_train_rows} "
        "usable observations after preprocessing."
    )

predictions = pd.concat(prediction_results, axis=0)
simulated_results = []
for symbol, symbol_predictions in predictions.groupby('symbol'):
    simulated = simulate_barrier_positions(symbol_predictions)
    simulated['symbol'] = symbol
    simulated_results.append(simulated)

backtesting_results = pd.concat(simulated_results, axis=0)

def sharpe_ratio(returns, risk_free_rate=0):
    """
    Calculate the Sharpe ratio of a series of returns.

    Parameters:
        returns (pd.Series): A series of returns.
        risk_free_rate (float): The risk-free rate of return. Default is 0.

    Returns:
        float: The Sharpe ratio.
    """
    excess_returns = returns - risk_free_rate
    return excess_returns.mean() / excess_returns.std() * np.sqrt(252)  # Annualized Sharpe ratio



# save the backtesting results to a CSV file
backtesting_results.to_csv('backtesting_results.csv', index=True) 

# calculate the returns for the backtesting results
returns = backtesting_results['strategy_return']

# Equal-weight active stock positions instead of summing full notional returns.
returns = returns.groupby(returns.index).mean()

# plot the cumulative returns for the backtesting results
cumulative_returns = (1 + returns).cumprod() - 1 
plt.figure(figsize=(12, 6))
plt.plot(cumulative_returns.index, cumulative_returns)
plt.title('Backtesting Results')
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.show()
plt.savefig('backtesting_results.png')

# calculate the Sharpe ratio for the backtesting results
sharpe = sharpe_ratio(returns)
print(f"Sharpe Ratio: {sharpe}")
