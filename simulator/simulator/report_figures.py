"""Optional figure rendering, separate from analytical validation.

Plotting dependencies are loaded only when render_figures is called.
"""


def render_figures(rows, means, *, output, study, read_table):
    ROOT = output
    run = study
    read = read_table
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    (ROOT / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = {1: "#555555", 4: "#7570b3", 16: "#1b9e77", 64: "#e6ab02", 256: "#d95f02"}
    for phase, ax in zip(("prefill", "decode"), axes[0]):
        for b in run.CFG["batches"]:
            e = [
                r
                for r in means
                if r["mode"] == "iso_tp" and r["phase"] == phase and r["batch"] == b
            ]
            e.sort(key=lambda r: r["hbm_gbs"])
            ax.plot(
                [r["hbm_gbs"] / 1000 for r in e],
                [r["energy_saving_pct_vs_dense_sa"] for r in e],
                marker=".",
                label=f"B={b}",
                color=colors[b],
            )
        ax.set_title(f"{phase}: iso-throughput energy reduction vs Dense-SA")
        ax.set_ylabel("Energy/token reduction (%)")
    for phase, ax in zip(("prefill", "decode"), axes[1]):
        for b in run.CFG["batches"]:
            e = [
                r
                for r in means
                if r["mode"] == "iso_area" and r["phase"] == phase and r["batch"] == b
            ]
            e.sort(key=lambda r: r["hbm_gbs"])
            ax.plot(
                [r["hbm_gbs"] / 1000 for r in e],
                [r["tps_gain_pct_vs_dense_mul"] for r in e],
                marker=".",
                label=f"B={b}",
                color=colors[b],
            )
        ax.set_title(f"{phase}: iso-core-area throughput gain vs Dense-Mul")
        ax.set_ylabel("TPS gain (%)")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlabel("Aggregate DRAM bandwidth (TB/s)")
        ax.axvline(run.HEADLINE_BW / 1000, color="black", ls=":", lw=1)
        ax.axvline(0.6144, color="gray", ls="--", lw=0.7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "figures/bw_sensitivity.png", dpi=180)
    fig.savefig(ROOT / "figures/bw_sensitivity.pdf")
    plt.close(fig)
    # Representative breakdown uses the same BF16-KV headline as all tables.
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained")
    labs = list(run.ENERGY_FIELDS)
    cmap = plt.get_cmap("tab10")
    for phase, ax in zip(("prefill", "decode"), axes):
        selected = [
            r
            for b in (1, 16, 256)
            for d in ("Dense-Mul", "Dense-SA", "N4LA-1:4")
            for r in rows
            if r["model"] == "Nemotron-Nano-9B"
            and r["mode"] == "iso_tp"
            and r["phase"] == phase
            and r["batch"] == b
            and r["design"] == d
            and r["hbm_gbs"] == run.HEADLINE_BW
        ]
        bottom = np.zeros(len(selected))
        for i, k in enumerate(labs):
            vals = np.array([r["e_" + k + "_mj_per_token"] for r in selected])
            ax.bar(range(len(selected)), vals, bottom=bottom, label=k, color=cmap(i))
            bottom += vals
        ax.set_xticks(
            range(len(selected)),
            [f"B={r['batch']}\n{r['design']}" for r in selected],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        ax.set_title(f"Nemotron-Nano-9B: {phase}")
        ax.set_ylabel("Energy (mJ/token)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.savefig(ROOT / "figures/energy_breakdown.png", dpi=180)
    fig.savefig(ROOT / "figures/energy_breakdown.pdf")
    plt.close(fig)
    comp = read("data/summary/comparisons.csv")
    for mode, field, ylab, name in [
        (
            "iso_tp",
            "energy_saving_pct_vs_dense_sa",
            "Energy/token reduction vs Dense-SA (%)",
            "bw_energy_per_model",
        ),
        (
            "iso_area",
            "tps_gain_pct_vs_dense_mul",
            "TPS gain vs Dense-Mul (%)",
            "bw_tps_per_model",
        ),
    ]:
        fig, axes = plt.subplots(6, 2, figsize=(11, 17), layout="constrained")
        for i, model in enumerate(run.CFG["models"]):
            for j, phase in enumerate(("prefill", "decode")):
                ax = axes[i, j]
                for b in run.CFG["batches"]:
                    vals = sorted(
                        [
                            r
                            for r in comp
                            if r["design"] == "N4LA-1:4"
                            and r["model"] == model
                            and r["mode"] == mode
                            and r["phase"] == phase
                            and r["batch"] == b
                        ],
                        key=lambda r: r["hbm_gbs"],
                    )
                    ax.plot(
                        [r["hbm_gbs"] / 1000 for r in vals],
                        [r[field] for r in vals],
                        label=f"B={b}",
                        color=colors[b],
                    )
                ax.set_title(f"{model} / {phase}", fontsize=10)
                ax.set_xscale("log")
                ax.grid(alpha=0.25)
                ax.set_ylabel(ylab, fontsize=8)
                ax.axvline(run.HEADLINE_BW / 1000, color="black", ls=":", lw=0.7)
                ax.legend(fontsize=7, ncol=3)
                if i == 5:
                    ax.set_xlabel("Aggregate DRAM bandwidth (TB/s)")
        fig.savefig(ROOT / f"figures/{name}.png", dpi=160)
        fig.savefig(ROOT / f"figures/{name}.pdf")
        plt.close(fig)
