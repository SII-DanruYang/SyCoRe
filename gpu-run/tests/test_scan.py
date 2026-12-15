"""Exercise the standalone scanner against independent pruning paths."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCAN = Path(__file__).resolve().parents[2] / "benchmarks/wgd_scan/benchmark_wgd_scan.py"


class ScanParity(unittest.TestCase):
    def test_all_candidates_and_resamples(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "scan.json"
            subprocess.run([
                sys.executable, str(SCAN), "--taxa", "8", "--families", "64",
                "--states", "16", "--path", "--compress", "--bootstrap-replicates",
                "5", "--bootstrap-checks", "0", "--out", str(output)
            ], check=True, capture_output=True, timeout=90)
            result = json.loads(output.read_text())
        self.assertEqual(result["scored_candidates"], 18)
        self.assertEqual(result["full_pruning_checked_candidates"], 18)
        bootstrap = result["bootstrap"]
        self.assertEqual(bootstrap["cached_path_resamples_checked"], 5)
        for error in (result["max_abs_log_likelihood_gain_difference"],
                      result["cached_path_max_abs_error"],
                      bootstrap["max_abs_difference_from_cached_path_resample"]):
            self.assertTrue(0 <= error < 1e-8, error)
