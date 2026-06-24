import json
import tempfile
import unittest
from pathlib import Path

from longhorizon_agent_eval.cli import load_results


class CliArtifactLoadingTest(unittest.TestCase):
    def test_load_results_from_export_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            (base / "results.jsonl").write_text(
                json.dumps(
                    {
                        "sample_id": "airline-001",
                        "split": "covered",
                        "trajectory_tokens": 2048,
                        "completions": [
                            {"attempt_id": "a1", "success": True, "output_tokens": 120}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (base / "manifest.json").write_text(
                json.dumps({"covered_ids": ["airline-001"], "unseen_ids": []}),
                encoding="utf-8",
            )

            results = load_results(base)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].split, "covered")
