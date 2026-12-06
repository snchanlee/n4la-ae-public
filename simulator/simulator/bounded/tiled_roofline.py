"""Hierarchical roofline mapper; traffic follows the verified tile contract.

The old mapper is preserved. Call matrix(..., study=shared_module) explicitly
until integration and regression gates pass. Broadcast merges only L2 reads.
"""

import json
from collections import defaultdict
from functools import lru_cache
from math import ceil

from tile_contract import Tile, accounting


def partitions(limit, cores):
    top = min(limit, cores)
    values = {1, top}
    v = 1
    while v <= top:
        values.add(v)
        v *= 2
    return sorted(values)


def choose(
    m, n, k, design, cores, multiplicity, hbm_gbs, l2, policy, study, timing_mode
):
    return _choose(
        m,
        n,
        k,
        design,
        cores,
        multiplicity,
        hbm_gbs,
        json.dumps(l2, sort_keys=True),
        json.dumps(policy, sort_keys=True),
        study,
        timing_mode,
    )


@lru_cache(maxsize=65536)
def _choose(
    m,
    n,
    k,
    design,
    cores,
    multiplicity,
    hbm_gbs,
    l2_json,
    policy_json,
    study,
    timing_mode,
):
    l2 = json.loads(l2_json)
    policy = json.loads(policy_json)
    base = study.base
    wb, ab = base.DESIGNS[design][3:5]
    slots = int(policy.get("buffer_slots", 2))
    # Source capacities are common across designs, as required by iso-TP.
    ib = int(base.CACTI["ibuf"]["modeled_capacity_bytes"])
    wt = int(base.CACTI["wbuf"]["modeled_capacity_bytes"])
    ob = int(base.CACTI["obuf"]["modeled_capacity_bytes"])
    max_k = min(
        base.CONFIG["fixed_k_tile"],
        ib * 8 // (slots * 8 * ab),
        wt * 8 // (slots * 8 * wb),
    )
    max_k = max(16, int(max_k) // 16 * 16)
    best = None
    for pm in partitions(ceil(m / 8), cores):
        for pn in partitions(ceil(n / 8), cores // pm):
            groups = max(1, cores // (pm * pn))
            active_groups = min(groups, ceil(multiplicity))
            active = pm * pn * active_groups
            lbw = study.l2_port_bandwidth_gbs(active, l2, policy)
            capacity = int(study.L2_BYTES / active_groups)
            for kk in sorted(
                {min(max_k, 16 * ceil(k / 16)), max(16, (max_k // 32) * 16)}
            ):
                for fm in (1, 2, 4, 8, 16, 32, 64, 128):
                    mm = pm * 8 * fm
                    if fm > 1 and mm // 2 >= m:
                        continue
                    for fn in (1, 2, 4, 8, 16, 32, 64, 128):
                        nn = pn * 8 * fn
                        if fn > 1 and nn // 2 >= n:
                            continue
                        t = Tile(
                            mm, nn, kk, pm, pn, wb, ab, capacity, ib, wt, ob, slots
                        )
                        if t.footprints()["l2"] > capacity:
                            continue
                        alternatives = [
                            accounting(
                                m, n, k, t, policy.get("merge_l2_reads", True), s
                            )
                            for s in ("none", "weight", "activation")
                        ]
                        # All three schedules have identical compute/HBM
                        # service; minimize L2 bytes, then local receiver writes.
                        score = (
                            lambda x: (  # noqa: E731 -- preserve scheduling callback
                                sum(
                                    x[z]
                                    for z in ("l2_weight_read", "l2_activation_read")
                                ),
                                x["local_weight_write"] + x["local_activation_write"],
                            )
                        )
                        selected = min(range(3), key=lambda i: score(alternatives[i]))
                        stationary = ("none", "weight", "activation")[selected]
                        traffic = alternatives[selected]
                        waves = ceil(m / (pm * 8)) * ceil(n / (pn * 8))
                        compute = (
                            waves
                            * (ceil(k / 16) + ceil(k / kk) * base.drain_cycles(design))
                            * max(1.0, multiplicity / groups)
                            / base.FREQ
                            * 1e3
                        )
                        read = sum(
                            traffic[x]
                            for x in (
                                "l2_weight_read",
                                "l2_activation_read",
                                "l2_partial_read",
                                "l2_output_read",
                            )
                        )
                        write = sum(
                            traffic[x]
                            for x in (
                                "l2_fill_write",
                                "l2_partial_write",
                                "l2_output_write",
                            )
                        )
                        hread = (
                            traffic["hbm_weight_read"] + traffic["hbm_activation_read"]
                        )
                        hwrite = traffic["hbm_output_write"]
                        lm = (read + write) * multiplicity / lbw / 1e6
                        hm = (hread + hwrite) * multiplicity / hbm_gbs / 1e6
                        schedule_waves = (
                            waves * ceil(k / kk) * max(1.0, multiplicity / groups)
                        )
                        pipe = study.pipeline_time(
                            compute,
                            lm,
                            hm,
                            schedule_waves,
                            timing_mode,
                            slots,
                            policy.get("linear_unhidden_fraction", 0),
                        )
                        candidate = (pipe["ms"], read + write, mm * nn * kk)
                        if best is None or candidate < best[0]:
                            best = (
                                candidate,
                                dict(
                                    tile=t,
                                    traffic=traffic,
                                    stationary=stationary,
                                    compute_ms=compute,
                                    l2_read=read * multiplicity,
                                    l2_write=write * multiplicity,
                                    dram_read=hread * multiplicity,
                                    dram_write=hwrite * multiplicity,
                                    l2_ms=lm,
                                    hbm_ms=hm,
                                    l2_gbs=lbw,
                                    active=active,
                                    waves=schedule_waves,
                                    pipe=pipe,
                                ),
                            )
    if best is None:
        raise ValueError(
            ("No capacity-feasible tile", m, n, k, design, cores, multiplicity)
        )
    return best[1]


def matrix(
    m, n, k, multiplicity, steps, design, hbm_gbs, l2, cores, timing_mode, policy, study
):
    if m <= 0 or multiplicity <= 0:
        return defaultdict(float)
    base = study.base
    chosen = choose(
        m, n, k, design, cores, multiplicity, hbm_gbs, l2, policy, study, timing_mode
    )
    t, x = chosen["tile"], chosen["traffic"]
    part = base.matrix(m, n, k, multiplicity * steps, design, 8, 8, hbm_gbs)
    rd, wr = chosen["dram_read"] * steps, chosen["dram_write"] * steps
    lr, lw = chosen["l2_read"] * steps, chosen["l2_write"] * steps
    dm = (
        rd * base.CONFIG["dram_read_pj_bit"] + wr * base.CONFIG["dram_write_pj_bit"]
    ) * 8e-9
    dw = (
        x["hbm_weight_read"]
        * multiplicity
        * steps
        * base.CONFIG["dram_read_pj_bit"]
        * 8e-9
    )
    scale = multiplicity * steps
    sr = base.e_sram(
        x["local_weight_read"] * scale, x["local_weight_write"] * scale, "wbuf"
    )
    sr += base.e_sram(
        x["local_activation_read"] * scale, x["local_activation_write"] * scale, "ibuf"
    )
    sr += base.e_sram(
        (x["local_partial_read"] + x["hbm_output_write"]) * scale,
        (x["local_partial_write"] + x["hbm_output_write"]) * scale,
        "obuf",
    )
    lm = (
        ceil(lr / study.LINE_BYTES) * l2["read_energy_nj"]
        + ceil(lw / study.LINE_BYTES) * l2["write_energy_nj"]
    ) * 1e-6
    part.update(
        compute_ms=chosen["compute_ms"] * steps,
        memory_ms=chosen["hbm_ms"] * steps,
        sram_mj=sr,
        dram_mj=dm,
        dram_weight_mj=dw,
        dram_spill_mj=dm - dw,
        dram_bytes=rd + wr,
        l2_ms=chosen["l2_ms"] * steps,
        l2_mj=lm,
        l2_read_bytes=lr,
        l2_write_bytes=lw,
        l2_contention_ms=(lr + lw)
        / 1e6
        * (1 / chosen["l2_gbs"] - 1 / l2["ideal_port_gbs"]),
        l2_port_limited_ops=float(chosen["l2_gbs"] < l2["ideal_port_gbs"]),
        scheduled_macs=chosen["compute_ms"] * steps / 1e3 * base.FREQ * cores * 1024,
        mapping_p_m=t.pm,
        mapping_p_n=t.pn,
        mapping_active_cores=chosen["active"],
        mapping_waves=chosen["waves"] * steps,
        mapping_l2_gbs=chosen["l2_gbs"],
        mapping_global_m=t.m,
        mapping_global_n=t.n,
        mapping_global_k=t.k,
        mapping_l2_footprint=t.footprints()["l2"],
    )
    part.update({key: value * steps for key, value in chosen["pipe"].items()})
    setup = (
        steps
        * (
            l2["access_time_ns"]
            + policy.get("dma_setup_cycles", 0) * 1e9 / base.FREQ
            + policy.get("hbm_first_byte_ns", 0)
        )
        / 1e6
    )
    part["ms"] += setup
    part["critical_overhead_ms"] += setup
    part["linear_startup_ms"] = setup
    return part
