"""Bounded synthetic cache I/O benchmark; no model or GPU required."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n4la_ae.cache_io import load_quant_cache, sha256_file, tensor_payload_digest

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
p.add_argument("--mib", type=int, default=64)
p.add_argument("--child", choices=["eager", "mmap"])
a = p.parse_args()


def rss_kib():
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("VmRSS:")
        )
    )


if a.child:
    import torch

    before = rss_kib()
    t = time.perf_counter()
    cache = load_quant_cache(a.output / "synthetic.pt", mmap=a.child == "mmap")
    elapsed = time.perf_counter() - t
    after = rss_kib()
    print(
        json.dumps(
            dict(
                mode=a.child,
                load_seconds=elapsed,
                rss_increment_after_load_kib=max(0, after - before),
                payload_sha256=tensor_payload_digest(cache),
            )
        )
    )
    raise SystemExit
if not 1 <= a.mib <= 256:
    raise SystemExit("--mib must be 1..256")
a.output.mkdir(parents=True, exist_ok=False)
import torch

torch.save(
    {
        "weight": torch.arange(a.mib * 2**18, dtype=torch.float32),
        "config": {"synthetic": True},
    },
    a.output / "synthetic.pt",
)
rows = []
for mode in ["eager", "mmap"]:
    raw = subprocess.check_output(
        [sys.executable, __file__, "--output", str(a.output), "--child", mode],
        text=True,
    )
    rows.append(json.loads(raw))
assert rows[0]["payload_sha256"] == rows[1]["payload_sha256"]
timings = []
hashes = []
for _ in range(2):
    t = time.perf_counter()
    hashes.append(sha256_file(a.output / "synthetic.pt", memo_dir=a.output / "memo"))
    timings.append(time.perf_counter() - t)
assert hashes[0] == hashes[1]
report = dict(
    status="PASS",
    scope="Synthetic CPU deserialization only; warm filesystem cache, no end-to-end quantization speed claim",
    size_mib=a.mib,
    cache_load=rows,
    hash_first_seconds=timings[0],
    hash_second_call_seconds=timings[1],
    hash_timing_scope="Second call attempts metadata memo reuse; fresh files may rehash until the stability barrier. Cache hits are not inferred from elapsed time.",
)
(a.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
(a.output / "synthetic.pt").unlink()
