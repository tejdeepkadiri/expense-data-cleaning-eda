"""Automated normal and boundary tests for expense_analysis.py."""
import unittest
import pandas as pd
import numpy as np
from expense_analysis import clean_expenses

class ExpenseCleaningTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame([
            ["2026-02-01", "food", "Lunch", 100, "upi"],
            ["2026-02-01", "food", "Lunch", 100, "upi"],  # duplicate
            ["2026-02-02", None, "Snack", 50, "cash"],
            ["2026-02-03", "Travel", "Bus", np.nan, "cash"],
            ["bad-date", "Food", "Invalid date", 20, "cash"],
            ["2026-02-04", "Food", "Refund/invalid", -10, "cash"],
        ], columns=["date", "category", "description", "amount", "payment_method"])

    def test_normal_cleaning_and_duplicate_removal(self):
        cleaned = clean_expenses(self.sample())
        self.assertEqual(len(cleaned), 4)
        self.assertEqual(cleaned["category"].iloc[1], "Uncategorized")
        self.assertFalse(cleaned.duplicated().any())

    def test_missing_amount_uses_median(self):
        cleaned = clean_expenses(self.sample())
        # Valid amounts are 100 and 50; median is 75. The negative is treated as missing too.
        self.assertIn(75.0, cleaned["amount"].tolist())

    def test_zero_amount_is_valid(self):
        df = pd.DataFrame([["2026-02-01","Food","Water",0,"Cash"]],
            columns=["date","category","description","amount","payment_method"])
        cleaned = clean_expenses(df)
        self.assertEqual(cleaned.iloc[0]["amount"], 0.0)

    def test_all_amounts_missing_falls_back_to_zero(self):
        df = pd.DataFrame([["2026-02-01","Food","Meal",np.nan,"Cash"]],
            columns=["date","category","description","amount","payment_method"])
        cleaned = clean_expenses(df)
        self.assertEqual(cleaned.iloc[0]["amount"], 0.0)

    def test_empty_input_with_required_columns(self):
        df = pd.DataFrame(columns=["date","category","description","amount","payment_method"])
        cleaned = clean_expenses(df)
        self.assertTrue(cleaned.empty)

    def test_missing_required_column_raises_error(self):
        df = pd.DataFrame([["2026-02-01","Food",10]],
            columns=["date","category","amount"])
        with self.assertRaises(ValueError):
            clean_expenses(df)

if __name__ == "__main__":
    unittest.main(verbosity=2)
