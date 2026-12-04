#!/usr/bin/env python
"""Tidal dissipation binned by depth (after Pringle et al. 2018, Ocean Modelling
129, Fig. 11): TPXO9 benchmark (tools/tpxo_dissipation.py) against the model
energy budgets (tools/energy_budget.py), in equal 100 m bins of each cell's total
water depth (the model's bottomDepth), depth on the vertical axis.

    python tools/make_dissipation_depth.py    # img/analysis/dissipation_depth*.png, tools/dissipation_depth.json

Model budgets are picked up when present, so a run appears once its
energy_budget_<label>.json exists.

The model meshes cap the depth at their deepest vertical level (Icos30 5500 m,
RRS 5550 m): everything deeper, trenches and the deepest basin floors, is
assigned to that last level, so its bin collects the dissipation of all the
deeper ocean. The cap is drawn as a dashed line.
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

# label, json, colour (as on resolution.html), depth cap [m]
MODELS = [
    ("Icos30 (R1)", "energy_budget_R1_Icos30.json", "#8c564b", 5500.0),
    ("RRS 6–18 km (R2)", "energy_budget_R2_RRS.json", "#ff7f0e", 5550.0),
]
CONS = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
YMAX = 6500.0
XLIM = (0.3, 3000.0)


# variable-width bins [m]: 100 to 1000, 200 to 2000, 500 to 5500, then one bin for the cap level (>= 5499.9 m)
_V = np.r_[np.arange(0, 1000, 100), np.arange(1000, 2000, 200), np.arange(2000, 5500, 500),
               [5499.9, 1e9]].astype(float)


def rebin(edges, vals, last_start=5500.0):
    """Sum equal 100 m bins into VEDGES. Returns (plot edges, GW per 100 m, total of last bin).
    The last (> 5000 m) bin is drawn as a single marker, not a density."""
    VEDGES = np.r_[_V[:-2], last_start, 1e9]
    e = np.asarray(edges, float)[:-1]
    v = np.asarray(vals, float)[: e.size]
    k = np.clip(np.digitize(e + 50.0, VEDGES) - 1, 0, VEDGES.size - 2)   # 100 m bin by its centre
    tot = np.bincount(k, v, VEDGES.size - 1)
    w = np.diff(VEDGES) / 100.0
    dens = tot[:-1] / w[:-1]
    return VEDGES[:-1], dens, tot[-1]


def capbins(cb, vals):
    """Model budgets binned with an exact cap bin (energy_budget.py `cap_bins`): same plotting
    form as rebin(): (edges, GW per 100 m for all but the last bin, total of the cap bin)."""
    e = np.array(cb["edges_m"][:-1], float)
    v = np.asarray(vals, float)
    w = np.diff(e) / 100.0
    return e[:-1], v[:-1] / w, v[-1]


def load():
    tp = json.load(open(os.path.join(TOOLS, "tpxo_dissipation.json")))
    runs = []
    for lab, f, col, cap in MODELS:
        p = os.path.join(TOOLS, f)
        if os.path.exists(p):
            runs.append((lab, json.load(open(p)), col, cap))
    return tp, runs


def stairs(ax, edges, vals, label=None, **kw):
    """Vertical histogram: depth on y (increasing downward), dissipation on x (log).
    Each run of consecutive bins above the axis floor is drawn on its own, so bins
    with net D <= 0 (or below the floor) are gaps instead of lines running off the axis."""
    e = np.asarray(edges)
    v = np.asarray(vals, dtype=float)
    n = min(v.size, e.size - 1)
    e, v = e[: n + 1], v[:n]
    ok = (v > XLIM[0]) & (e[:-1] < YMAX)
    i, first = 0, True
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        ax.stairs(v[i:j], e[i : j + 1], orientation="horizontal", baseline=None,
                  label=label if first else None, **kw)
        first = False
        i = j


def style(ax, title, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(YMAX, 0)
    ax.set_ylabel("water depth [m]")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")


def main():
    tp, runs = load()
    out = {"TPXO9": {}, "runs": {}}

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 6.2), dpi=110)
    for ax, (cset, title) in zip(axs, ((["M2"], "M2"), (["K1", "O1"], "K1 + O1"))):
        tot = np.sum([tp["constituents"][c]["D_GW_per_bin"] for c in cset], axis=0)
        ed, dn, last = rebin(tp["edges_m"], tot)
        stairs(ax, ed, dn, label=f"TPXO9 ({tot.sum() / 1e3:.2f} TW)", color="k", lw=1.6)
        ax.plot([XLIM[1] * 0.0 + max(last, XLIM[0] * 1.01)], [5700], "D", color="k", ms=6)
        ax.annotate(f"{last:.0f}", (max(last, XLIM[0] * 1.01), 5700), xytext=(5, -3), textcoords="offset points", fontsize=7, color="k")
        out["TPXO9"][title] = {"total_TW": float(tot.sum() / 1e3)}
        for lab, b, col, cap in runs:
            db = b["depth_bins"]
            if not all(f"D_{c}_GW" in db for c in cset):
                continue
            tot = np.sum([db[f"D_{c}_GW"] for c in cset], axis=0)
            cb = b["cap_bins"]
            ed, dn, last = capbins(cb, np.sum([cb[f"D_{c}_GW"] for c in cset], axis=0))
            stairs(ax, ed, dn, label=f"{lab} ({tot.sum() / 1e3:.2f} TW)", color=col, lw=1.4)
            ax.plot([max(last, XLIM[0] * 1.01)], [5700], "D", color=col, ms=6)
            ax.annotate(f"{last:.0f}", (max(last, XLIM[0] * 1.01), 5700), xytext=(5, 6), textcoords="offset points", fontsize=7, color=col)
            out["runs"].setdefault(lab, {})[title] = {"total_TW": float(tot.sum() / 1e3)}
        style(ax, f"{title} dissipation D = W − ∇·P", "dissipation [GW per 100 m of depth] (log)")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.5, 0.005, "bins 100 m (<1000), 200 m (<2000), 500 m (<5500); diamonds: total GW of the cap level (cells at each mesh's deepest level: 5500 / 5550 m); TPXO9: all ocean below 5500 m",
             ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(IMG, "dissipation_depth.png"))
    plt.close(fig)

    # model breakdown: all-constituent D vs drag losses (all frequencies) and conversion
    if runs:
        fig, axs = plt.subplots(1, len(runs), figsize=(5.8 * len(runs), 6.2), dpi=110, squeeze=False)
        for ax, (lab, b, col, cap) in zip(axs[0], runs):
            db, cb = b["depth_bins"], b["cap_bins"]
            cs = [c for c in CONS if f"D_{c}_GW" in cb]
            parts = [
                ("D, sum of constituents", np.sum([cb[f"D_{c}_GW"] for c in cs], axis=0), "k", "-", 1.6),
                ("bottom drag (all freq.)", cb.get("bottomDragEnergyLossMean_GW"), "#1f77b4", "--", 1.2),
                ("JSL wave drag (all freq.)", cb.get("topoWaveDragEnergyLossMean_GW"), "#e377c2", "--", 1.2),
                ("ice-shelf top drag", cb.get("topDragEnergyLossMean_GW"), "#17becf", "--", 1.0),
                ("resolved conversion C", np.sum([cb[f"C_{c}_GW"] for c in cs], axis=0), "#2ca02c", ":", 1.4),
            ]
            for name, v, c_, ls, lw in parts:
                if v is None:
                    continue
                ed, dn, last = capbins(cb, v)
                stairs(ax, ed, dn, label=f"{name} ({np.sum(v) / 1e3:.2f} TW)", color=c_, ls=ls, lw=lw)
                ax.plot([max(last, XLIM[0] * 1.01)], [5700], "D", color=c_, ms=5)
            style(ax, f"{lab}: where the energy goes ({len(cs)} constituents)", "[GW per 100 m of depth] (log)")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(IMG, "dissipation_depth_components.png"))
        plt.close(fig)

    with open(os.path.join(TOOLS, "dissipation_depth.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
