import unittest

import pandas as pd

from elderly_depression.features.comorbidity_onset import (
    append_comorbidity_onset_features,
)


class ComorbidityOnsetTests(unittest.TestCase):
    def test_onset_summary_uses_active_diseases_only(self):
        frame = pd.DataFrame(
            [
                {
                    "chronic_arthre": 1,
                    "chronic_arthre_onset_age": 45,
                    "chronic_arthre_onset_year": 1990,
                    "chronic_hibpe": 1,
                    "chronic_hibpe_onset_age": 60,
                    "chronic_hibpe_onset_year": 2005,
                    "chronic_stroke": 1,
                    "chronic_stroke_onset_age": 70,
                    "chronic_stroke_onset_year": 2020,
                    "chronic_diabe": 0,
                    "chronic_diabe_onset_age": 30,
                    "chronic_diabe_onset_year": 1980,
                }
            ]
        )

        result = append_comorbidity_onset_features(frame).iloc[0]

        self.assertEqual(result["comorbidity_onset_known_count"], 3)
        self.assertEqual(result["comorbidity_onset_known_rate"], 1.0)
        self.assertEqual(result["comorbidity_onset_earliest_age"], 45)
        self.assertEqual(result["comorbidity_onset_latest_age"], 70)
        self.assertEqual(result["comorbidity_onset_age_span"], 25)
        self.assertEqual(result["comorbidity_onset_distinct_years"], 3)
        self.assertEqual(result["comorbidity_onset_before_50_count"], 1)
        self.assertEqual(result["comorbidity_onset_before_60_count"], 1)
        self.assertEqual(result["comorbidity_onset_before_40_count"], 0)
        self.assertEqual(
            result["comorbidity_onset_central_terminal_sequence"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
