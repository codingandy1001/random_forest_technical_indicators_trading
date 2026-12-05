import numpy as np
import pandas as pd


def simulate_barrier_positions(
    predictions,
    take_profit_pct=0.05,
    stop_loss_pct=0.05,
):
    required_columns = {
        'execution_date',
        'execution_open',
        'execution_high',
        'execution_low',
        'execution_close',
        'signal',
    }
    missing_columns = required_columns.difference(predictions.columns)
    if missing_columns:
        raise ValueError(f"Missing backtest columns: {sorted(missing_columns)}")

    ordered = predictions.sort_values('execution_date')
    position = 0
    entry_price = None
    previous_close = None
    daily_results = []

    for row_number, row in enumerate(ordered.itertuples(index=False)):
        open_price = row.execution_open
        high_price = row.execution_high
        low_price = row.execution_low
        close_price = row.execution_close
        signal = int(row.signal)
        interval_factor = 1.0
        barrier_hit_at_open = False
        previous_position = position

        if position != 0 and previous_close is not None:
            if position == 1:
                interval_factor *= open_price / previous_close
                stop_at_open = open_price <= entry_price * (1 - stop_loss_pct)
                target_at_open = open_price >= entry_price * (1 + take_profit_pct)
            else:
                interval_factor *= previous_close / open_price
                stop_at_open = open_price >= entry_price * (1 + stop_loss_pct)
                target_at_open = open_price <= entry_price * (1 - take_profit_pct)

            barrier_hit_at_open = stop_at_open or target_at_open
            if barrier_hit_at_open:
                position = 0
                entry_price = None

        reversed_at_open = previous_position != 0 and signal != previous_position
        if position != 0 and reversed_at_open:
            position = 0
            entry_price = None

        may_enter = previous_position == 0 or reversed_at_open
        if position == 0 and signal != 0 and may_enter:
            if not barrier_hit_at_open or reversed_at_open:
                position = signal
                entry_price = open_price

        if position != 0:
            if position == 1:
                stop_price = entry_price * (1 - stop_loss_pct)
                target_price = entry_price * (1 + take_profit_pct)
                stop_hit = low_price <= stop_price
                target_hit = high_price >= target_price
            else:
                stop_price = entry_price * (1 + stop_loss_pct)
                target_price = entry_price * (1 - take_profit_pct)
                stop_hit = high_price >= stop_price
                target_hit = low_price <= target_price

            if stop_hit or target_hit:
                # With daily OHLC data the order of intraday barrier hits is unknown.
                exit_price = stop_price if stop_hit else target_price
                if position == 1:
                    interval_factor *= exit_price / open_price
                else:
                    interval_factor *= open_price / exit_price
                position = 0
                entry_price = None
            elif position == 1:
                interval_factor *= close_price / open_price
            else:
                interval_factor *= open_price / close_price

        if row_number == len(ordered) - 1:
            position = 0
            entry_price = None

        daily_results.append({
            'Date': row.execution_date,
            'strategy_return': interval_factor - 1,
            'position': position,
        })
        previous_close = close_price

    result = pd.DataFrame(daily_results).set_index('Date')
    result.index.name = 'Date'
    return result
