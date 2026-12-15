import json
import math
from pathlib import Path


def compare(mode, payload):
    spec = json.loads(Path(__file__).with_name("expected.json").read_text())
    metrics = payload["metrics"]
    device = payload["compute_device"]
    if device not in {"cuda", "cpu"}:
        raise ValueError(f"Invalid device {device!r}")
    checks = []
    for item in spec[mode]:
        key = item["metric"]
        expected = item["expected"]
        actual = metrics.get(key)
        absolute = item.get("atol", 0.0)
        relative = item.get("rtol", 0.0)
        if type(expected) in {float, int} and type(actual) in {float, int}:
            passed = math.isclose(actual, expected, abs_tol=absolute, rel_tol=relative)
            if not math.isfinite(actual):
                actual = str(actual)
        else:
            passed = type(actual) is type(expected) and actual == expected
        checks.append({
            "metric": key, "status": "PASS" if passed else "FAIL",
            "actual": actual, "expected": expected, "atol": absolute, "rtol": relative,
        })
        print(f"{checks[-1]['status']:4}  {key}  {actual!r}  (expected {expected!r})")
    if not checks:
        raise ValueError(f"No comparison targets for {mode}")
    return {
        "source_commit": spec["source_commit"],
        "compute_device": device,
        "status": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL",
        "checks": checks,
    }
