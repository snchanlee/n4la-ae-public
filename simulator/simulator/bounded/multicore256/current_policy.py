"""One timing-policy source for the current main and sweep datasets."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "config/current_timing_policy.json").read_text())
INPUT_HASHES = {
    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (
        ROOT / "bounded/run.py",
        ROOT / "bounded/multicore64/run.py",
        ROOT / "inputs/hybrid_state_specs.json",
        ROOT / "config/base_config.json",
        ROOT / "inputs/rtl_timing_calibration.json",
        ROOT / "bounded/tile_contract.py",
        ROOT / "bounded/tiled_roofline.py",
        ROOT / "bounded/common_engine_contract.py",
    )
}
FINGERPRINT = hashlib.sha256(
    json.dumps({"policy": POLICY, "inputs": INPUT_HASHES}, sort_keys=True).encode()
).hexdigest()


def tag(row):
    row.update(
        {
            "timing_policy_id": POLICY["policy_id"],
            "timing_policy_sha256": FINGERPRINT,
            "linear_unhidden_fraction": POLICY["linear_unhidden_fraction"],
        }
    )
    return row
