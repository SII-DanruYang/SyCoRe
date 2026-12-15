"""Regression checks for fixed input and single-card environment selection."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from env import experiment_env
from runner import checked_inputs


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", str(ROOT / "restore.sh")], check=True)

    def test_scheduler_environment_keeps_gpu_assignment_only(self):
        with TemporaryDirectory() as base, patch.dict(
                os.environ, {"WORLD_SIZE": "16", "RANK": "4", "LOCAL_RANK": "0",
                             "CUDA_VISIBLE_DEVICES": "GPU-test"}):
            locked = dict(line.split("==") for line in (ROOT / "requirements.txt").read_text().splitlines())
            with patch("env.version", side_effect=locked.__getitem__):
                result = experiment_env(ROOT, Path(base), cuda=False)
        self.assertTrue({"WORLD_SIZE", "RANK", "LOCAL_RANK"}.isdisjoint(result))
        self.assertEqual(result["CUDA_VISIBLE_DEVICES"], "GPU-test")

    def test_alternate_directory_cannot_replace_frozen_manifest(self):
        with TemporaryDirectory() as base:
            data = Path(base)
            name = "biogpu-r13-repro.zip"
            target = data / name
            shutil.copyfile(ROOT / "data" / name, target)
            self.assertEqual(len(checked_inputs("quick", data)), 64)
            # The same-size corruption must fail even when the override has
            # a sibling manifest edited to claim another input.
            (data / "MANIFEST.tsv").write_text("untrusted alternate manifest\n")
            with target.open("r+b") as stream:
                stream.write(b"\x01")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                checked_inputs("quick", data)


if __name__ == "__main__":
    unittest.main()
