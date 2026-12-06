"""Capacity-checked output-stationary tile contract for roofline accounting.

Global loop order is N/M/K. A global C tile remains in L2 through K;
each core computes one 8x8 C subtile through a local K chunk. Shared
reads in the same wave may merge at L2, but local writes still replicate.
This module does not assert a fabricated physical interconnect bandwidth.
"""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    pm: int
    pn: int
    wb: float = 4.5
    ab: float = 8.5
    l2_bytes: int = 16 * 1024 * 1024
    ibuf_bytes: int = 31552
    wbuf_bytes: int = 18432
    obuf_bytes: int = 2048
    slots: int = 2

    def footprints(self):
        # C persists while A/B alternate. Accumulator uses 32 bits.
        return dict(
            l2=self.slots
            * (self.m * self.k * self.ab / 8 + self.n * self.k * self.wb / 8)
            + self.m * self.n * 4,
            ibuf=self.slots * min(8, self.m) * self.k * self.ab / 8,
            wbuf=self.slots * min(8, self.n) * self.k * self.wb / 8,
            obuf=min(8, self.m) * min(8, self.n) * 4,
        )

    def check(self):
        assert min(self.m, self.n, self.k, self.pm, self.pn, self.slots) > 0
        assert self.m % (8 * self.pm) == 0 and self.n % (8 * self.pn) == 0
        f = self.footprints()
        for label, capacity in [
            ("l2", self.l2_bytes),
            ("ibuf", self.ibuf_bytes),
            ("wbuf", self.wbuf_bytes),
            ("obuf", self.obuf_bytes),
        ]:
            assert f[label] <= capacity, (label, f[label], capacity)
        return f


def accounting(m, n, k, t: Tile, merge=True, stationary="none"):
    """Closed form for padded-grid-aligned macrotiles, real tail byte sizes.

    DRAM A/B rereads across global N/M tiles are explicitly counted.
    No assumption that activations initially reside in L2. Final C uses
    activation output format, while inter-K partial C uses 32-bit storage.
    """
    t.check()
    assert min(m, n, k) > 0
    gm, gn, gk = ceil(m / t.m), ceil(n / t.n), ceil(k / t.k)
    a = m * k * t.ab / 8
    w = n * k * t.wb / 8
    out = m * n * t.ab / 8
    # Broadcast only merges identical requests in the same wave; it does
    # not remove rereads in later waves or local SRAM receiver writes.
    lrw = w * ceil(m / (8 * t.pm)) if merge else w * ceil(m / 8)
    lra = a * ceil(n / (8 * t.pn)) if merge else a * ceil(n / 8)
    local_w_write = w * ceil(m / 8)
    local_a_write = a * ceil(n / 8)
    assert stationary in ("none", "weight", "activation")
    if stationary == "weight":
        receivers = (m // t.m) * t.pm + min(t.pm, ceil((m % t.m) / 8))
        local_w_write = w * receivers
        lrw = w * gm if merge else local_w_write
    if stationary == "activation":
        receivers = (n // t.n) * t.pn + min(t.pn, ceil((n % t.n) / 8))
        local_a_write = a * receivers
        lra = a * gn if merge else local_a_write
    partial = m * n * 4 * (gk - 1)
    return dict(
        hbm_weight_read=w * gm,
        hbm_activation_read=a * gn,
        hbm_output_write=out,
        l2_weight_read=lrw,
        l2_activation_read=lra,
        l2_partial_read=partial,
        l2_partial_write=partial,
        l2_fill_write=w * gm + a * gn,
        l2_output_write=out,
        l2_output_read=out,
        local_weight_read=w * ceil(m / 8),
        local_activation_read=a * ceil(n / 8),
        local_weight_write=local_w_write,
        local_activation_write=local_a_write,
        local_partial_read=partial,
        local_partial_write=partial,
        macs=m * n * k,
        core_wave_k_chunks=ceil(m / (8 * t.pm)) * ceil(n / (8 * t.pn)) * gk,
        global_tiles=gm * gn * gk,
    )


def enumerate_accounting(m, n, k, t: Tile, merge=True, stationary="none"):
    """Independent loop enumeration; no accounting() formula reuse."""
    from collections import defaultdict

    r = defaultdict(float)
    t.check()
    for ns in range(0, n, t.n):
        nn = min(t.n, n - ns)
        for ms in range(0, m, t.m):
            mm = min(t.m, m - ms)
            for ks in range(0, k, t.k):
                kk = min(t.k, k - ks)
                w = nn * kk * t.wb / 8
                a = mm * kk * t.ab / 8
                r["hbm_weight_read"] += w
                r["hbm_activation_read"] += a
                r["l2_fill_write"] += w + a
                r["global_tiles"] += 1
                for mi in range(0, mm, 8 * t.pm):
                    im = min(8 * t.pm, mm - mi)
                    for ni in range(0, nn, 8 * t.pn):
                        jn = min(8 * t.pn, nn - ni)
                        ww = jn * kk * t.wb / 8
                        aa = im * kk * t.ab / 8
                        # WS executes N-wave outer / M-wave inner; AS executes
                        # M-wave outer / N-wave inner. These counters are a
                        # permutation-invariant sum, not a cycle event trace.
                        wload = stationary != "weight" or mi == 0
                        aload = stationary != "activation" or ni == 0
                        r["l2_weight_read"] += (
                            ww * (1 if merge else ceil(im / 8)) * wload
                        )
                        r["l2_activation_read"] += (
                            aa * (1 if merge else ceil(jn / 8)) * aload
                        )
                        r["local_weight_write"] += ww * ceil(im / 8) * wload
                        r["local_activation_write"] += aa * ceil(jn / 8) * aload
                        r["local_weight_read"] += ww * ceil(im / 8)
                        r["local_activation_read"] += aa * ceil(jn / 8)
                        r["macs"] += im * jn * kk
                        r["core_wave_k_chunks"] += 1
                        if ks > 0:
                            for key in ("l2_partial_read", "local_partial_read"):
                                r[key] += im * jn * 4
                        if ks + kk < k:
                            for key in ("l2_partial_write", "local_partial_write"):
                                r[key] += im * jn * 4
                        else:
                            for key in (
                                "hbm_output_write",
                                "l2_output_read",
                                "l2_output_write",
                            ):
                                r[key] += im * jn * t.ab / 8
    # Include zero-valued fields without using the analytical function.
    for key in (
        "l2_partial_read",
        "local_partial_read",
        "l2_partial_write",
        "local_partial_write",
    ):
        r[key] += 0
    return dict(r)
