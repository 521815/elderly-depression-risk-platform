import tempfile
import unittest
from pathlib import Path

import pandas as pd

from elderly_depression.data.charls import build_wave5_standardized


class CharlsWave5Tests(unittest.TestCase):
    def test_wave5_pipeline_maps_cesd_and_core_risk_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "raw"
            root.mkdir(parents=True)
            demographics = pd.DataFrame(
                {
                    "id": ["person-a", "person-b", "too-young"],
                    "xrage": [66, 72, 55],
                    "xrgender": [2, 1, 2],
                    "zredu": [4, 6, 3],
                }
            )
            demographics.to_stata(
                root / "clean_Demographic_Background.dta",
                write_index=False,
            )

            health_data = {
                "id": ["person-a", "person-b", "too-young"],
                "da001": [3, 4, 2],
                "da030": [7.5, 5.5, 8.0],
                "da032_1_": [2, 1, 2],
                "da032_2_": [2, 1, 1],
                "da032_3_": [1, 1, 1],
                "da046": [2, 1, 2],
                "da047": [3, 1, 3],
                "da051": [3, 1, 3],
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
                "dc006": [3, 5, 3],
                "dc016": [1, 4, 1],
                "dc017": [1, 4, 1],
                "dc018": [1, 4, 1],
                "dc019": [1, 4, 1],
                "dc020": [4, 1, 4],
                "dc021": [1, 4, 1],
                "dc022": [1, 4, 1],
                "dc023": [4, 1, 4],
                "dc024": [1, 4, 1],
                "dc025": [1, 4, 1],
                "dc007_1_1": [93, 92, 93],
                "dc007_2_1": [86, 85, 86],
                "dc007_3_1": [79, 78, 79],
                "dc007_4_1": [72, 71, 72],
                "dc007_5_1": [65, 64, 65],
            }
            for index in range(1, 6):
                health_data[f"da003_{index}_"] = [
                    1 if index == 1 else 2,
                    1 if index == 7 else 2,
                    2,
                ]
            for index in range(6, 16):
                health_data[f"da003_{index}_"] = [
                    1 if index == 14 else 2,
                    2,
                    2,
                ]
            for index in range(1, 11):
                health_data[f"dc012_s{index}"] = [1 if index == 1 else 0, 0, 1]
                health_data[f"dc028_s{index}"] = [1 if index == 1 else 0, 0, 1]
            pd.DataFrame(health_data).to_stata(
                root / "clean_Health_Status_and_Functioning.dta",
                write_index=False,
            )

            output = Path(temp_dir) / "wave5.csv"
            frame = build_wave5_standardized(root, output)

            self.assertEqual(len(frame), 2)
            self.assertTrue(output.exists())
            self.assertEqual(set(frame["wave"]), {5})
            self.assertEqual(frame.loc[frame["id"] == "person-a", "cesd_score"].iloc[0], 0)
            self.assertEqual(frame.loc[frame["id"] == "person-b", "cesd_score"].iloc[0], 30)
            self.assertEqual(frame.loc[frame["id"] == "person-b", "depression"].iloc[0], 1)
            person_a = frame[frame["id"] == "person-a"].iloc[0]
            self.assertEqual(person_a["comorbidity_count"], 2)
            self.assertEqual(person_a["adl_score"], 0)
            self.assertEqual(person_a["iadl_score"], 0)
            self.assertEqual(person_a["immediate_recall"], 1)
            self.assertEqual(person_a["serial7"], 5)


if __name__ == "__main__":
    unittest.main()
