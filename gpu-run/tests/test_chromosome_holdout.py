from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chromosome_holdout import holdout, observed_pillars
from runner import verify_holdout


class ChromosomeHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = json.loads((ROOT / "expected-chromosome-holdout.json").read_text())
        cls.rows = list(observed_pillars(ROOT / "data/41467_2026_76979_MOESM4_ESM.xlsx"))

    def test_source_workbook_replays_frozen_chromosome_blocks(self):
        self.assertEqual(len(self.rows), 4843)
        for key, anchor, target in [
            ("spicata_heldout_rice", 0, 3),
            ("pharus_heldout_rice", 0, 1),
            ("spicata_heldout_pharus", 1, 3),
        ]:
            verify_holdout(holdout(self.rows, anchor, target), self.expected[key])

    def test_fold_order_and_score_drift_fail(self):
        altered = deepcopy(self.expected)
        key = "spicata_heldout_rice"
        blocks = altered[key]["chromosomes"]
        blocks[0], blocks[1] = blocks[1], blocks[0]
        with self.assertRaises(ValueError):
            verify_holdout(altered, self.expected)
        altered = deepcopy(self.expected)
        altered[key]["brier"] += 1e-9
        with self.assertRaises(ValueError):
            verify_holdout(altered, self.expected)

    def test_cpu_docker_arguments_do_not_include_the_gpu_option(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            docker = directory / "docker"
            docker.write_text(
                "#!/bin/sh\ncase \"$1\" in info) exit 0 ;; build) echo test-image ;; "
                "run) printf '%s\\n' \"$@\" ;; esac\n"
            )
            docker.chmod(0o755)
            env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}",
                   "CUDA_VISIBLE_DEVICES": "-1", "GPU_RUN_PYTHON": "", "PIP_NO_INDEX": "0"}
            result = subprocess.run(
                ["bash", str(ROOT / "run.sh"), "--full", "--out", str(directory / "out")],
                check=True, env=env, text=True, capture_output=True,
            ).stdout.splitlines()
            self.assertNotIn("--gpus", result)
            self.assertEqual(result[-4:], ["test-image", "full", "/inputs", "/outputs"])


if __name__ == "__main__":
    unittest.main()
