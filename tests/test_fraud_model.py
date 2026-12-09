import unittest

import numpy as np
import pandas as pd

from fraud_model import (
    CATEGORICAL_FEATURES,
    FEATURES,
    IQRClipper,
    NUMERIC_FEATURES,
    count_iqr_outliers,
    prepare_features,
)


def sample_transaction() -> dict[str, object]:
    return {
        "Transaction_ID": "TEST-1",
        "City": " BAGHDAD ",
        "Payment_Method": "zain cash",
        "Merchant_Category": "Online Shopping",
        "Device_Type": "android",
        "Hour_of_Day": 13,
        "Amount_IQD": 12000,
        "Distance_From_Home_km": 4.5,
        "Tx_Count_Last_1H": 2,
        "Account_Age_Days": 120,
        "Is_Foreign_IP": 0,
    }


class PrepareFeaturesTests(unittest.TestCase):
    def test_normalizes_category_variants_and_returns_only_features(self) -> None:
        prepared = prepare_features(pd.DataFrame([sample_transaction()]))

        self.assertEqual(tuple(prepared.columns), FEATURES)
        self.assertEqual(prepared.loc[0, "City"], "Baghdad")
        self.assertEqual(prepared.loc[0, "Payment_Method"], "ZainCash")
        self.assertEqual(prepared.loc[0, "Device_Type"], "Android")
        self.assertEqual(set(CATEGORICAL_FEATURES + NUMERIC_FEATURES), set(FEATURES))

    def test_replaces_out_of_domain_numeric_values_with_missing_values(self) -> None:
        row = sample_transaction()
        row["Hour_of_Day"] = 24
        row["Amount_IQD"] = -10
        row["Is_Foreign_IP"] = 2

        prepared = prepare_features(pd.DataFrame([row]))

        self.assertTrue(pd.isna(prepared.loc[0, "Hour_of_Day"]))
        self.assertTrue(pd.isna(prepared.loc[0, "Amount_IQD"]))
        self.assertTrue(pd.isna(prepared.loc[0, "Is_Foreign_IP"]))
        self.assertEqual(prepared.loc[0, "Distance_From_Home_km"], 4.5)

    def test_reports_missing_feature_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required feature columns"):
            prepare_features(pd.DataFrame({"City": ["Baghdad"]}))

    def test_iqr_clips_extreme_values_and_reports_them(self) -> None:
        values = np.array([[0.0], [1.0], [2.0], [3.0], [100.0]])
        clipped = IQRClipper().fit_transform(values)

        self.assertEqual(clipped[-1, 0], 6.0)
        self.assertEqual(count_iqr_outliers(pd.DataFrame([sample_transaction()] * 4 + [
            {**sample_transaction(), "Amount_IQD": 1000000000}
        ])), 1)


if __name__ == "__main__":
    unittest.main()
