"""Optional reasoning suites excluded from this focused public executor."""
REASONING_PRESETS = {}
def evaluate_reasoning(*args, **kwargs):
    raise RuntimeError("Reasoning suites are outside this public accuracy artifact")
