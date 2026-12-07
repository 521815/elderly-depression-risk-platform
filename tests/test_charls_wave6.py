import tempfile
import unittest
from pathlib import Path

import pandas as pd

from elderly_depression.data.charls import build_wave6_standardized


class CharlsWave6Tests(unittest.TestCase):
    def test_wave6_pipeline_maps_cesd_and_core_risk_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "raw" / "2021"
            root.mkdir(parents=True)
            demographics = pd.DataFrame(
                {
                    "ID": ["person-a", "person-b", "too-young"],
                    "xrage": [66, 72, 55],
                    "xrgender": [2, 1, 2],
                    "xredu": [4, 6, 3],
                    "xrmaritalstatus": [1, 5, 1],
                }
            )
            demographics.to_stata(root / "Demographics.dta", write_index=False)

            health = pd.DataFrame(
                {
                    "ID": ["person-a", "person-b", "too-young"],
                    "da001": [3, 4, 2],
                    "da078": [7.5, 5.5, 8.0],
                    "da082_1_": [2, 1, 2],
                    "da082_2_": [2, 1, 1],
                    "da082_3_": [1, 1, 1],
                    "da099": [2, 1, 2],
                    "da101": [3, 1, 3],
                    "da108": [3, 1, 3],
                    "db001": [1, 3, 1],
                    "db003": [1, 2, 1],
                    "db005": [1, 1, 1],
                    "db007": [1, 1, 1],
                    "db009": [1, 1, 1],
                    "db011": [1, 1, 1],
                    "db012": [1, 2, 1],
                    "db014": [1, 1, 1],
                    "db016": [1, 1, 1],
                    "db018": [1, 1, 1],
                    "db020": [1, 1, 1],
                    "db022": [1, 1, 1],
                    "db052": [1, 3, 1],
                    "da011_1_": [1, float("nan"), 2],
                    "da012_1_": [99, 3, 99],
                    "da016_1_": [1, 1, 1],
                    "da016_1_1_": [2010, 2015, 2021],
                    "da016_2_1_": [-1, -1, -1],
                    "da011_2_": [2, 2, 2],
                    "da011_3_": [2, 2, 2],
                    "da011_4_": [2, 2, 2],
                    "da011_5_": [2, 2, 2],
                    "da011_6_": [2, 2, 2],
                    "da011_7_": [2, 1, 2],
                    "da011_8_": [2, 2, 2],
                    "da011_9_": [2, 2, 2],
                    "da011_10_": [2, 2, 2],
                    "da011_11_": [2, 2, 2],
                    "da011_12_": [2, 2, 2],
                    "da011_13_": [2, 2, 2],
                    "da011_14_": [2, 2, 2],
                    "da011_15_": [1, 2, 2],
                    "da011_16_": [2, 2, 2],
                }
            )
            health.to_stata(root / "Health_Status_and_Functioning.dta", write_index=False)

            cognition = pd.DataFrame(
                {
                    "ID": ["person-a", "person-b", "too-young"],
                    "dc011": [3, 5, 3],
                    "dc051": [1, 4, 1],
                    "dc052": [1, 4, 1],
                    "dc053": [1, 4, 1],
                    "dc054": [1, 4, 1],
                    "dc055": [4, 1, 4],
                    "dc056": [1, 4, 1],
                    "dc057": [1, 4, 1],
                    "dc058": [4, 1, 4],
                    "dc059": [1, 4, 1],
                    "dc060": [1, 4, 1],
                    "dc039_s1": [1, 11, 1],
                    "dc039_s2": [0, 12, 0],
                    "dc039_s3": [3, 0, 3],
                    "dc039_s4": [0, 4, 0],
                    "dc039_s5": [0, 0, 0],
                    "dc039_s6": [0, 6, 0],
                    "dc039_s7": [0, 7, 0],
                    "dc039_s8": [0, 8, 0],
                    "dc039_s9": [0, 9, 0],
                    "dc039_s10": [0, 10, 0],
                    "dc061_s1": [1, 0, 1],
                    "dc061_s2": [0, 2, 0],
                    "dc061_s3": [3, 0, 3],
                    "dc061_s4": [0, 4, 0],
                    "dc061_s5": [0, 0, 0],
                    "dc061_s6": [0, 6, 0],
                    "dc061_s7": [0, 7, 0],
                    "dc061_s8": [0, 8, 0],
                    "dc061_s9": [0, 9, 0],
                    "dc061_s10": [0, 10, 0],
                    "dc017_1": [93, 92, 93],
                    "dc018_1": [86, 85, 86],
                    "dc019_1": [79, 78, 79],
                    "dc020_1": [72, 71, 72],
                    "dc021_1": [65, 64, 65],
                }
            )
            cognition.to_stata(root / "Cognition_Depression.dta", write_index=False)

            output = Path(temp_dir) / "wave6.csv"
            frame = build_wave6_standardized(
                Path(temp_dir) / "raw",
                output,
            )

            self.assertEqual(len(frame), 2)
            self.assertTrue(output.exists())
            self.assertEqual(set(frame["wave"]), {6})
            self.assertEqual(set(frame["source_year"]), {2021})
            self.assertEqual(frame.loc[frame["id"] == "person-a", "cesd_score"].iloc[0], 0)
            self.assertEqual(frame.loc[frame["id"] == "person-b", "cesd_score"].iloc[0], 30)
            self.assertEqual(frame.loc[frame["id"] == "person-b", "depression"].iloc[0], 1)
            person_a = frame[frame["id"] == "person-a"].iloc[0]
            self.assertEqual(person_a["comorbidity_count"], 2)
            self.assertEqual(person_a["chronic_hibpe_onset_year"], 2010)
            self.assertEqual(person_a["chronic_hibpe_onset_age"], 55)
            person_b = frame[frame["id"] == "person-b"].iloc[0]
            self.assertEqual(person_b["chronic_hibpe"], 1)
            self.assertEqual(person_b["chronic_hibpe_onset_year"], 2015)
            self.assertEqual(person_b["chronic_hibpe_onset_age"], 66)
            self.assertEqual(person_b["comorbidity_count"], 2)
            self.assertEqual(person_a["adl_score"], 0)
            self.assertEqual(person_a["iadl_score"], 0)
            self.assertTrue(pd.isna(person_a["mobility_score"]))
            self.assertEqual(person_a["indoor_walking_difficulty"], 0)
            self.assertEqual(person_b["indoor_walking_difficulty"], 2)
            self.assertEqual(person_a["immediate_recall"], 2)
            self.assertEqual(person_a["serial7"], 5)


if __name__ == "__main__":
    unittest.main()
