#!/usr/bin/env python
"""Tidal dissipation binned by depth (after Pringle et al. 2018, Ocean Modelling
129, Fig. 11): TPXO9 benchmark (tools/tpxo_dissipation.py) against the model
energy budgets (tools/energy_budget.py), in equal 100 m bins.

    python tools/make_dissipation_depth.py    # img/analysis/dissipation_depth*.png, tools/dissipation_depth.json

Model budgets are picked up when present, so the RRS line appears once its
energy_budget_<label>.json exists.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, "tools")
IMG = os.path.join(REPO, "img", "analysis")

# label, json, colour (as on resolution.html)
MODELS = [
    ("Icos30 (R1)", "energy_budget_R1_Icos30.json", "#8c564b"),
    ("RRS 6–18 km (R2)", "energy_budget_R2_RRS.json", "#ff7f0e"),
]
CONS = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
XMAX = 6000.0


def load():
    tp = json.load(open(os.path.join(TOOLS, "tpxo_dissipation.json")))
    runs = []
    for lab, f, col in MODELS:
        p = os.path.join(TOOLS, f)
        if os.path.exists(p):
            runs.append((lab, json.load(open(p)), col))
    return tp, runs


def series(edges, vals):
    e = np.asarray(edges)
    v = np.asarray(vals)
    mid = 0.5 * (e[:-1] + e[1:])[: v.size]
    keep = mid < XMAX
    v = np.where(v[keep] > 0, v[keep], np.nan)   # log axis: leave non-positive bins as gaps
    return mid[keep], v


def main():
    tp, runs = load()
    out = {"TPXO9": {}, "runs": {}}

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=110, sharey=False)
    for ax, (cset, title) in zip(axs, ((["M2"], "M2"), (["K1", "O1"], "K1 + O1"))):
        tot = np.sum([tp["constituents"][c]["D_GW_per_bin"] for c in cset], axis=0)
        x, y = series(tp["edges_m"], tot)
        ax.step(x, y, where="mid", color="k", lw=1.6, label=f"TPXO9 ({tot.sum() / 1e3:.2f} TW)")
        out["TPXO9"][title] = {"total_TW": float(tot.sum() / 1e3)}
        for lab, b, col in runs:
            db = b["depth_bins"]
            if not all(f"D_{c}_GW" in db for c in cset):
                continue
            tot = np.sum([db[f"D_{c}_GW"] for c in cset], axis=0)
            x, y = series(db["edges_m"], tot)
            ax.step(x, y, where="mid", color=col, lw=1.4, label=f"{lab} ({tot.sum() / 1e3:.2f} TW)")
            out["runs"].setdefault(lab, {})[title] = {"total_TW": float(tot.sum() / 1e3)}
        ax.set_yscale("log")
        ax.set_ylim(0.3, 3000)
        ax.set_xlim(0, XMAX)
        ax.set_xlabel("depth [m] (equal 100 m bins)")
        ax.set_ylabel("dissipation per 100 m bin [GW] (log; bins ≤ 0 not drawn)")
        ax.set_title(f"{title} dissipation D = W − ∇·P", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "dissipation_depth.png"))
    plt.close(fig)

    # model breakdown: all-constituent D vs drag losses (all frequencies) and conversion
    if runs:
        fig, axs = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.6), dpi=110, squeeze=False)
        for ax, (lab, b, col) in zip(axs[0], runs):
            db = b["depth_bins"]
            cs = [c for c in CONS if f"D_{c}_GW" in db]
            parts = [
                ("D, sum of constituents", np.sum([db[f"D_{c}_GW"] for c in cs], axis=0), "k", "-", 1.6),
                ("bottom drag (all freq.)", db.get("bottomDragEnergyLossMean_GW"), "#1f77b4", "--", 1.2),
                ("JSL wave drag (all freq.)", db.get("topoWaveDragEnergyLossMean_GW"), "#e377c2", "--", 1.2),
                ("ice-shelf top drag", db.get("topDragEnergyLossMean_GW"), "#17becf", "--", 1.0),
                ("resolved conversion C", np.sum([db[f"C_{c}_GW"] for c in cs], axis=0), "#2ca02c", ":", 1.4),
            ]
            for name, v, c_, ls, lw in parts:
                if v is None:
                    continue
                x, y = series(db["edges_m"], v)
                ax.step(x, y, where="mid", color=c_, ls=ls, lw=lw, label=f"{name} ({np.sum(v) / 1e3:.2f} TW)")
            ax.set_yscale("log")
            ax.set_ylim(0.3, 3000)
            ax.set_xlim(0, XMAX)
            ax.set_xlabel("depth [m] (equal 100 m bins)")
            ax.set_ylabel("per 100 m bin [GW] (log; bins ≤ 0 not drawn)")
            ax.set_title(f"{lab}: where the energy goes ({len(cs)} constituents)", fontsize=10)
            ax.grid(alpha=0.3, which="both")
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, "dissipation_depth_components.png"))
        plt.close(fig)

    with open(os.path.join(TOOLS, "dissipation_depth.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
