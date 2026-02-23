import unittest
import pandas as pd
import numpy as np
from bitcoin_simulation import calculate_moving_averages, run_trading_strategy

class TestBitcoinSimulation(unittest.TestCase):
    def setUp(self):
        # Create a simple DataFrame for testing
        dates = pd.date_range(start='2023-01-01', periods=10)
        prices = [100, 102, 104, 106, 108, 110, 112, 114, 116, 118]
        self.df = pd.DataFrame({'Date': dates, 'Close': prices})

    def test_calculate_moving_averages(self):
        # Use short_window=2 and long_window=5 for this small dataset
        df = calculate_moving_averages(self.df.copy(), short_window=2, long_window=5)

        self.assertIn('SMA_Short', df.columns)
        self.assertIn('SMA_Long', df.columns)

        # Check first value (should be NaN due to window)
        self.assertTrue(pd.isna(df['SMA_Short'].iloc[0]))

        # Check specific value
        # SMA_Short at index 1: (100+102)/2 = 101
        self.assertEqual(df['SMA_Short'].iloc[1], 101.0)

        # SMA_Long at index 4: (100+102+104+106+108)/5 = 104
        self.assertEqual(df['SMA_Long'].iloc[4], 104.0)

    def test_run_trading_strategy_buy(self):
        # Create a scenario where Short crosses above Long
        # Date: 0, 1, 2, 3
        # Short: 10, 12, 14, 16
        # Long: 11, 13, 13, 13
        # Cross happens at index 2 (14 > 13) after index 1 (12 < 13)

        dates = pd.date_range(start='2023-01-01', periods=4)
        data = {
            'Date': dates,
            'Close': [100, 100, 100, 100], # Price doesn't matter for signal, only for execution
            'SMA_Short': [10, 12, 14, 16],
            'SMA_Long': [11, 13, 13, 13]
        }
        df = pd.DataFrame(data)

        balance, ledger_df = run_trading_strategy(df, initial_balance=1000)

        # At index 2, we should buy
        buy_trade = ledger_df[ledger_df['Action'] == 'BUY']
        self.assertEqual(len(buy_trade), 1)
        self.assertEqual(buy_trade.index[0], 2)

        # Holdings should be positive after buy
        self.assertGreater(ledger_df['Holdings'].iloc[2], 0)
        self.assertEqual(ledger_df['Cash'].iloc[2], 0)

    def test_run_trading_strategy_sell(self):
        # Create a scenario where Short crosses below Long
        # Short: 15, 14, 12, 10
        # Long: 13, 13, 13, 13
        # Cross happens at index 2 (12 < 13) after index 1 (14 > 13)

        dates = pd.date_range(start='2023-01-01', periods=4)
        data = {
            'Date': dates,
            'Close': [100, 110, 120, 130],
            'SMA_Short': [15, 14, 12, 10],
            'SMA_Long': [13, 13, 13, 13]
        }
        df = pd.DataFrame(data)

        # Start with holdings (simulate having bought earlier)
        # But wait, the function assumes initial_balance in cash.
        # So we need to trigger a BUY first, then a SELL.

        # Let's trigger a BUY at index 1, then a SELL at index 3.
        # Index 0: Short < Long (10 < 12)
        # Index 1: Short > Long (13 > 12) -> BUY
        # Index 2: Short > Long (14 > 12) -> HOLD
        # Index 3: Short < Long (11 > 12) -> SELL

        data = {
            'Date': dates,
            'Close': [100, 100, 120, 120],
            'SMA_Short': [10, 13, 14, 11],
            'SMA_Long': [12, 12, 12, 12]
        }
        df = pd.DataFrame(data)

        balance, ledger_df = run_trading_strategy(df, initial_balance=1000)

        # Should have 1 BUY and 1 SELL
        actions = ledger_df['Action'].tolist()
        self.assertIn('BUY', actions)
        self.assertIn('SELL', actions)

        buy_idx = actions.index('BUY')
        sell_idx = actions.index('SELL')

        self.assertEqual(buy_idx, 1)
        self.assertEqual(sell_idx, 3)

        # Check profit
        # Bought at 100 (10 shares)
        # Sold at 120 (10 shares -> 1200)
        final_cash = ledger_df['Cash'].iloc[-1]
        self.assertEqual(final_cash, 1200.0)

if __name__ == '__main__':
    unittest.main()
