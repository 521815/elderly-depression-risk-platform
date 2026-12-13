import importlib.util
import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = (
    PROJECT_ROOT / "tests" / "fixtures" / "elderly_dialogue_benchmark.json"
)
SCRIPT_PATH = (
    PROJECT_ROOT / "scripts" / "79_eval_elderly_dialogue_benchmark.py"
)


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location(
        "elderly_dialogue_benchmark_script",
        SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载老年对话基准脚本")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ElderlyDialogueBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        cls.module = _load_benchmark_module()

    def test_benchmark_structure_is_valid(self):
        cases = self.data["cases"]
        ids = [case["id"] for case in cases]
        categories = {case["category"] for case in cases}

        self.assertGreaterEqual(len(cases), 120)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(categories), 10)
        self.assertTrue(all(case.get("steps") for case in cases))

    def test_all_elderly_dialogue_benchmark_cases_pass(self):
        results = [
            self.module._run_case(case, enable_local_rewrite=False)
            for case in self.data["cases"]
        ]
        summary = self.module._summarise(results)

        failures = [
            {
                "id": result["id"],
                "failures": [
                    failure
                    for step in result["steps"]
                    for failure in step["failures"]
                ],
            }
            for result in results
            if not result["passed"]
        ]
        self.assertEqual(
            summary["passed_cases"],
            summary["total_cases"],
            failures,
        )


if __name__ == "__main__":
    unittest.main()
