#!/usr/bin/env python3
"""
Tests for the trade_display module.
"""

import unittest
from unittest.mock import MagicMock, patch, mock_open
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from trade_modules.trade_display import (
    DisplayFormatter,
    MarketDataDisplay,
    create_display_formatter,
    create_market_display,
)


class TestDisplayFormatter(unittest.TestCase):
    def setUp(self):
        self.formatter = DisplayFormatter(use_colors=True)
        self.formatter_no_color = DisplayFormatter(use_colors=False)
        self.test_data = {
            "buy_opportunities": pd.DataFrame({
                'ticker': ['AAPL', 'GOOG'],
                'price': [150.0, 2800.0],
                'market_cap': [2.5e12, 1.8e12],
                'pe_ratio': [30.0, 35.0],
                'dividend_yield': [0.005, 0.0],
                'price_target': [180.0, 3200.0],
                'expected_return': [0.2, 0.14],
                'exret': [0.18, 0.12],
                'action': ['BUY', 'BUY'],
                'confidence_score': [0.8, 0.9]
            }),
            "sell_opportunities": pd.DataFrame({
                'ticker': ['TSLA'],
                'price': [700.0],
                'market_cap': [7e11],
                'expected_return': [-0.1],
                'exret': [-0.12],
                'confidence_score': [0.6],
                'action': ['SELL']
            }),
            "hold_opportunities": pd.DataFrame({})
        }

    def test_initialization(self):
        self.assertTrue(self.formatter.use_colors)
        self.assertFalse(self.formatter_no_color.use_colors)

    def test_format_trading_opportunities_table(self):
        output = self.formatter.format_trading_opportunities(self.test_data, output_format="table")
        self.assertIn("Buy Opportunities", output)
        self.assertIn("Sell Opportunities", output)
        self.assertNotIn("Hold Opportunities", output)
        self.assertIn("AAPL", output)
        self.assertIn("TSLA", output)

    def test_format_trading_opportunities_json(self):
        output = self.formatter.format_trading_opportunities(self.test_data, output_format="json")
        self.assertIn('"ticker":{"0":"AAPL","1":"GOOG"}', output.replace(" ", "").replace("\\n", "").replace("\n", ""))
        self.assertIn('"price":{"0":150.0,"1":2800.0}', output.replace(" ", "").replace("\\n", "").replace("\n", ""))

    def test_format_section_title(self):
        title = "Buy Opportunities"
        formatted_title_color = self.formatter._format_section_title(title)
        formatted_title_no_color = self.formatter_no_color._format_section_title(title)

        self.assertIn("\033[92m", formatted_title_color)  # Green for buy
        self.assertIn("===", formatted_title_no_color)
        self.assertNotIn("\033[92m", formatted_title_no_color)

    def test_prepare_display_dataframe(self):
        df = self.test_data["buy_opportunities"]
        prepared_df = self.formatter._prepare_display_dataframe(df, "buy_opportunities")
        self.assertIn("price", prepared_df.columns)
        self.assertIn("market_cap", prepared_df.columns)
        self.assertNotIn("action", prepared_df.columns)

    def test_apply_color_coding(self):
        df = self.test_data["buy_opportunities"].copy()
        colored_df = self.formatter._apply_color_coding(df, "buy_opportunities")
        self.assertIn("\033[92m", colored_df["action"].iloc[0])

    def test_format_summary_statistics(self):
        summary = self.formatter.format_summary_statistics(self.test_data)
        self.assertIn("Total Opportunities: 3", summary)
        self.assertIn("Buy Opportunities: 2", summary)
        self.assertIn("Sell Opportunities: 1", summary)
        self.assertIn("Hold Opportunities: 0", summary)

    def test_remove_color_codes(self):
        text_with_color = "\033[92mHello\033[0m"
        text_without_color = self.formatter._remove_color_codes(text_with_color)
        self.assertEqual(text_without_color, "Hello")

    @patch("builtins.open", new_callable=mock_open)
    def test_save_to_file(self, mock_file):
        content = "Test content"
        file_path = "test.txt"
        self.formatter.save_to_file(content, file_path)
        mock_file.assert_called_with(Path(file_path), "w", encoding="utf-8")
        mock_file().write.assert_called_once_with(content)


class TestMarketDataDisplay(unittest.TestCase):
    def setUp(self):
        self.mock_formatter = MagicMock()
        self.display = MarketDataDisplay(formatter=self.mock_formatter)
        self.test_data = {"buy_opportunities": pd.DataFrame({'ticker': ['AAPL']})}

    def test_initialization(self):
        self.assertIsNotNone(self.display.formatter)

    @patch('builtins.print')
    def test_display_market_analysis(self, mock_print):
        self.mock_formatter.format_summary_statistics.return_value = "Summary"
        self.mock_formatter.format_trading_opportunities.return_value = "Opportunities"
        self.mock_formatter._format_section_title.return_value = "Header"

        self.display.display_market_analysis(self.test_data, show_summary=True)

        self.mock_formatter.format_summary_statistics.assert_called_once_with(self.test_data)
        self.mock_formatter.format_trading_opportunities.assert_called_once_with(self.test_data)
        mock_print.assert_called()


class TestFactoryFunctions(unittest.TestCase):
    def test_create_display_formatter(self):
        formatter = create_display_formatter(use_colors=True)
        self.assertIsInstance(formatter, DisplayFormatter)
        self.assertTrue(formatter.use_colors)

    def test_create_market_display(self):
        market_display = create_market_display(use_colors=True)
        self.assertIsInstance(market_display, MarketDataDisplay)
        self.assertTrue(market_display.formatter.use_colors)


if __name__ == "__main__":
    unittest.main()
