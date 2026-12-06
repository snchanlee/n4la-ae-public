"""Final analytical energy profiles from invariant timing/activity traces.

300 K HP CACTI has identical area, dynamic energy, access/cycle times to
360 K HP in the executed outputs. Only additive leakage changes. Therefore
reprojection is exact within this model, not a new latency simulation.
"""

import run as experiment  # noqa: F401 -- retained module-level compatibility export
from current_policy import FINGERPRINT as FINGERPRINT
from current_policy import POLICY as POLICY
from current_policy import ROOT as ROOT

KEY = (
    "model",
    "design",
    "mode",
    "phase",
    "batch",
    "in_len",
    "out_len",
    "hbm_gbs",
    "timing_mode",
)
CRITICAL = (
    "critical_compute_ms",
    "critical_l2_ms",
    "critical_linear_hbm_ms",
    "critical_attention_ms",
    "critical_kv_ms",
    "critical_other_ms",
    "critical_overhead_ms",
)
ENERGY = (
    "compute_mj",
    "local_sram_mj",
    "l2_dynamic_mj",
    "dram_mj",
    "attention_mj",
    "leakage_mj",
)


def key(r):
    return tuple(str(float(r[k])) if k == "hbm_gbs" else str(r[k]) for k in KEY)
