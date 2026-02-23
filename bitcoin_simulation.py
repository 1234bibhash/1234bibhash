import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def simulate_bitcoin_prices(days=60, initial_price=50000, volatility=0.03, drift=0.0005):
    """
    Simulates Bitcoin price data using a Geometric Brownian Motion model.

    Args:
        days (int): Number of days to simulate.
        initial_price (float): Starting price of Bitcoin.
        volatility (float): Daily volatility (standard deviation of returns).
        drift (float): Daily drift (average return).

    Returns:
        pd.DataFrame: DataFrame with 'Date' and 'Close' columns.
    """
    np.random.seed(42)  # For reproducible results
    dates = [datetime.now() - timedelta(days=days-i) for i in range(days)]

    # Generate daily returns
    returns = np.random.normal(loc=drift, scale=volatility, size=days)

    # Calculate prices
    prices = [initial_price]
    for r in returns:
        prices.append(prices[-1] * (1 + r))

    # We have days+1 prices, drop the first one or adjust dates.
    # Let's align prices[1:] with dates.
    prices = prices[1:]

    df = pd.DataFrame({
        'Date': dates,
        'Close': prices
    })
    df['Date'] = pd.to_datetime(df['Date']).dt.date
    return df

def calculate_moving_averages(df, short_window=7, long_window=30):
    """
    Calculates moving averages.

    Args:
        df (pd.DataFrame): DataFrame with 'Close' prices.
        short_window (int): Window for short-term MA.
        long_window (int): Window for long-term MA.

    Returns:
        pd.DataFrame: DataFrame with added 'SMA_Short' and 'SMA_Long' columns.
    """
    df['SMA_Short'] = df['Close'].rolling(window=short_window).mean()
    df['SMA_Long'] = df['Close'].rolling(window=long_window).mean()
    return df

def run_trading_strategy(df, initial_balance=100000):
    """
    Executes the Golden Cross trading strategy.

    Args:
        df (pd.DataFrame): DataFrame with prices and MAs.
        initial_balance (float): Starting cash balance.

    Returns:
        tuple: (final_balance, ledger_df)
    """
    balance = initial_balance
    holdings = 0
    ledger = []

    previous_short = None
    previous_long = None

    for index, row in df.iterrows():
        current_short = row['SMA_Short']
        current_long = row['SMA_Long']
        price = row['Close']
        date = row['Date']

        action = "HOLD"

        # Check if we have valid MAs (not NaN)
        if pd.notna(current_short) and pd.notna(current_long):
            if previous_short is not None and previous_long is not None:
                # Buy Signal: Short crosses above Long
                if previous_short <= previous_long and current_short > current_long:
                    if balance > 0:
                        holdings = balance / price
                        balance = 0
                        action = "BUY"

                # Sell Signal: Short crosses below Long
                elif previous_short >= previous_long and current_short < current_long:
                    if holdings > 0:
                        balance = holdings * price
                        holdings = 0
                        action = "SELL"

            previous_short = current_short
            previous_long = current_long

        current_value = balance + (holdings * price)
        ledger.append({
            'Date': date,
            'Price': round(price, 2),
            'SMA_7': round(current_short, 2) if pd.notna(current_short) else None,
            'SMA_30': round(current_long, 2) if pd.notna(current_long) else None,
            'Action': action,
            'Holdings': holdings,
            'Cash': round(balance, 2),
            'Total_Value': round(current_value, 2)
        })

    return balance, pd.DataFrame(ledger)

if __name__ == "__main__":
    print("Simulating Bitcoin Price Data...")
    # Simulate slightly more data to have valid MAs for the last 60 days if needed,
    # but the prompt says "simulates 60 days".
    # If we simulate 60 days, the first 30 days won't have the 30-day MA.
    # I'll simulate 90 days but only trade on the last 60?
    # Or just simulate 60 days and accept that MAs start later.
    # The prompt says "simulates 60 days of Bitcoin price data". I'll stick to 60.

    df = simulate_bitcoin_prices(days=60)
    df = calculate_moving_averages(df)

    print("\nRunning Golden Cross Strategy...")
    final_balance, ledger = run_trading_strategy(df)

    print("\nDaily Ledger of Trades:")
    # Set display options to show all columns
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(ledger)

    initial_balance = 100000
    if ledger['Holdings'].iloc[-1] > 0:
        final_value = ledger['Holdings'].iloc[-1] * ledger['Price'].iloc[-1]
    else:
        final_value = final_balance

    print(f"\nInitial Balance: ${initial_balance:,.2f}")
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    profit_loss = final_value - initial_balance
    print(f"Profit/Loss: ${profit_loss:,.2f} ({profit_loss/initial_balance*100:.2f}%)")

    print("\nNote: This is a simulation based on generated data. Past performance is not indicative of future results.")
