import pandas as pd
import numpy as np

class preprocessor:
    """
    A class to preprocess stock data for machine learning models.
    Steps included:
    1. Exponential smoothing of the Close price.
    2. Calculation of moving average and RSI from smoothed Close price.
    3. Creation of long and short outcomes with take-profit and stop-loss barriers.
    4. Output: A dataframe containing features, forward outcomes, and target.
    """
        
    def __init__(self, alpha=0.2, ma_window=5, rsi_window=5,
                 take_profit_pct=0.05, stop_loss_pct=0.05):
        """
        Initializes the preprocessor with smoothing and feature parameters.

        Parameters:
            alpha (float): Smoothing factor for exponential smoothing (0 < alpha < 1).
            ma_window (int): Window size for moving average.
            rsi_window (int): Window size for RSI calculation.
            take_profit_pct (float): Take-profit distance from entry price.
            stop_loss_pct (float): Stop-loss distance from entry price.
        """
        self.alpha = alpha
        self.ma_window = ma_window
        self.rsi_window = rsi_window
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct

    def exponential_smoothing(self, series):
        """
        Applies exponential smoothing to a pandas Series.

        Parameters:
            series (pd.Series): Input time series (e.g., Close prices).

        Returns:
            pd.Series: Exponentially smoothed values.
        """
        result = [series.iloc[0]]  # Start with the first value
        for value in series.iloc[1:]:
            # S_t = alpha * Y_t + (1 - alpha) * S_{t-1}
            result.append(self.alpha * value + (1 - self.alpha) * result[-1])
        return pd.Series(result, index=series.index)

    def moving_average(self, series):
        """
        Calculates the moving average for a pandas Series.

        Parameters:
            series (pd.Series): Input time series.

        Returns:
            pd.Series: Moving average values.
        """
        return series.rolling(window=self.ma_window).mean()

    def rsi(self, series):
        """
        Calculates the Relative Strength Index (RSI) for a pandas Series.

        Parameters:
            series (pd.Series): Input time series.

        Returns:
            pd.Series: RSI values.
        """
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def barrier_outcomes(self, data):
        long_returns = np.full(len(data), np.nan)
        short_returns = np.full(len(data), np.nan)
        label_end_dates = np.full(len(data), np.datetime64('NaT'), dtype='datetime64[ns]')

        opens = data['Open'].to_numpy(dtype=float)
        highs = data['High'].to_numpy(dtype=float)
        lows = data['Low'].to_numpy(dtype=float)
        closes = data['Close'].to_numpy(dtype=float)
        dates = pd.to_datetime(data['Date']).to_numpy()

        for signal_index in range(len(data) - 1):
            entry_index = signal_index + 1
            entry_price = opens[entry_index]
            long_stop = entry_price * (1 - self.stop_loss_pct)
            long_target = entry_price * (1 + self.take_profit_pct)
            short_stop = entry_price * (1 + self.stop_loss_pct)
            short_target = entry_price * (1 - self.take_profit_pct)

            outcomes = []
            for side in (1, -1):
                exit_return = None
                exit_index = None

                for day in range(entry_index, len(data)):
                    if side == 1:
                        if opens[day] <= long_stop:
                            exit_return = opens[day] / entry_price - 1
                        elif opens[day] >= long_target:
                            exit_return = opens[day] / entry_price - 1
                        else:
                            stop_hit = lows[day] <= long_stop
                            target_hit = highs[day] >= long_target
                            if stop_hit:
                                exit_return = -self.stop_loss_pct
                            elif target_hit:
                                exit_return = self.take_profit_pct
                    else:
                        if opens[day] >= short_stop:
                            exit_return = 1 - opens[day] / entry_price
                        elif opens[day] <= short_target:
                            exit_return = 1 - opens[day] / entry_price
                        else:
                            stop_hit = highs[day] >= short_stop
                            target_hit = lows[day] <= short_target
                            if stop_hit:
                                exit_return = entry_price / short_stop - 1
                            elif target_hit:
                                exit_return = self.take_profit_pct

                    if exit_return is not None:
                        exit_index = day
                        break

                if exit_index is None:
                    exit_index = len(data) - 1
                    if side == 1:
                        exit_return = closes[exit_index] / entry_price - 1
                    else:
                        exit_return = 1 - closes[exit_index] / entry_price
                outcomes.append((exit_return, dates[exit_index]))

            long_returns[signal_index] = outcomes[0][0]
            short_returns[signal_index] = outcomes[1][0]
            label_end_dates[signal_index] = max(outcomes[0][1], outcomes[1][1])

        return long_returns, short_returns, label_end_dates

    def transform(self, df):
        """
        Full preprocessing pipeline:
        - Exponential smoothing
        - Moving average and RSI calculation
        - Next-session execution prices for take-profit/stop-loss backtesting
        - Drop rows with missing features or unavailable forward outcomes

        Parameters:
            df (pd.DataFrame): Stock dataframe with Date, Open, High, Low, and Close.

        Returns:
            pd.DataFrame: Preprocessed dataframe with features and target.
        """
        data = df.copy()

        data['return'] = data['Close'].pct_change()
        long_returns, short_returns, label_end_dates = self.barrier_outcomes(data)
        data['long_return'] = long_returns
        data['short_return'] = short_returns
        data['label_end_date'] = label_end_dates
        data['execution_date'] = data['Date'].shift(-1)
        data['execution_open'] = data['Open'].shift(-1)
        data['execution_high'] = data['High'].shift(-1)
        data['execution_low'] = data['Low'].shift(-1)
        data['execution_close'] = data['Close'].shift(-1)

        # 1. Exponential Smoothing on 'Close'
        data['Close_Smooth'] = self.exponential_smoothing(data['Close'])

        # 2. Technical Indicators
        data['MA_Smooth'] = self.moving_average(data['Close_Smooth'])
        data['RSI_Smooth'] = self.rsi(data['Close_Smooth'])

        # Label the direction with the better realized barrier-adjusted return.
        data['Target'] = np.where(data['long_return'] > data['short_return'], 1, -1)

        # 4. Drop rows with NaN values (from rolling windows)
        data = data.dropna().reset_index(drop=True)

        # 5. Return only relevant columns
        feature_cols = ['return', 'Close_Smooth', 'MA_Smooth', 'RSI_Smooth']
        outcome_cols = [
            'long_return',
            'short_return',
            'Target',
            'label_end_date',
            'execution_date',
            'execution_open',
            'execution_high',
            'execution_low',
            'execution_close',
        ]
        return data[['Date'] + feature_cols + outcome_cols]