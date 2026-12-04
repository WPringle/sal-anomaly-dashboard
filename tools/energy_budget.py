#!/usr/bin/env python
"""Per-constituent barotropic tidal energy budget from the harmonicAnalysis AM.

Needs a run with config_AM_harmonicAnalysis_energy_budget = .true., whose
harmonicAnalysis output holds, per constituent, the amplitude and Greenwich
phase lag of SSH (cells), barotropic velocity (edges), the tidal forcing height
eta_F = tidalPotentialEta + SAL (cells) and the baroclinic bottom-pressure head
(cells), plus time-mean bottom-, top- and topographic-wave-drag energy losses
(edges, all frequencies).

With X = A cos(wt - phi) written as the complex amplitude Z = A exp(i phi),
<X Y> = 1/2 Re(Z_X conj(Z_Y)). Per constituent, in W m^-2:

    P   = rho g H <u eta>                  energy flux, on edges (W m^-1)
    W   = rho g H <u d(eta_F)/dn>          work by the tidal force
    D   = W - div P                        barotropic energy loss
    C   = <p'_b w_b>,  w_b = -u dH/dn      conversion to internal tides
          with p'_b = rho g * (baroclinic bottom-pressure head)

The acceleration in MPAS is +g grad(eta_F) (ocn_vel_tidal_potential_tend), so
W > 0 is energy input. Edge products of normal components (W, C, the drag
losses) carry half of the full dot product, so they are integrated with
dcEdge*dvEdge per edge (twice the kite area), half to each neighbour. The drag losses are
time means over all frequencies and the mean flow, so they bound the tidal
drag dissipation rather than split it by constituent.

    python tools/energy_budget.py RUN_HARMONIC.nc MESH.nc [--label NAME]
         [--ssh-mean RESTART.nc] [--out tools/energy_budget_<label>.json]

MESH.nc needs cellsOnEdge, dcEdge, dvEdge, areaCell, bottomDepth, latCell,
lonCell; --ssh-mean gives a file whose ssh (or, in a restart, summed
layerThickness) is used for the water-column thickness. Given a restart, the
transport through each edge uses MPAS's own edge thickness (levels wet in both
cells, see edge_thickness), which matters wherever the depth steps; without it
H = bottomDepth and the edge value is the two-cell mean.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

RHO, G = 1026.0, 9.80616   # MPAS rho_sw (config_density0) and gravity
CONS_ALL = ["M2", "S2", "N2", "K2", "K1", "O1", "Q1", "P1"]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cplx(amp, pha):
    return amp * np.exp(1j * np.radians(pha))


def mean_prod(za, zb):
    return 0.5 * np.real(za * np.conj(zb))


def load(harm_path, mesh_path, ssh_path=None):
    m = xr.open_dataset(mesh_path, decode_times=False)
    h = xr.open_dataset(harm_path, decode_times=False)
    sq = lambda v: np.squeeze(v.values)
    mesh = {
        "coe": m.cellsOnEdge.values - 1,
        "dc": m.dcEdge.values, "dv": m.dvEdge.values,
        "area": m.areaCell.values, "depth": sq(m.bottomDepth),
        "lat": np.degrees(m.latCell.values), "lon": np.degrees(m.lonCell.values) % 360,
    }
    H = mesh["depth"].copy()
    nc = mesh["area"].size
    c1, c2 = mesh["coe"][:, 0], mesh["coe"][:, 1]
    mesh["interior"] = (c1 >= 0) & (c2 >= 0) & (c1 < nc) & (c2 < nc)
    if ssh_path:
        with xr.open_dataset(ssh_path, decode_times=False) as s:
            if "ssh" in s:
                H = H + sq(s.ssh)
            else:  # restarts carry layerThickness, not ssh
                lt = sq(s.layerThickness)
                H = lt.sum(axis=-1)
                if "minLevelCell" in s and "maxLevelCell" in s:
                    mesh["He"] = edge_thickness(lt, sq(s.minLevelCell), sq(s.maxLevelCell), c1, c2, mesh["interior"])
    mesh["H"] = np.maximum(H, 0.0)
    return mesh, h


def edge_thickness(lt, kmin, kmax, c1, c2, ok):
    """Water-column thickness through each edge as MPAS transports it: the sum of
    the two-cell mean layer thickness over the levels where both cells are wet,
    minLevelEdgeBot = max(minLevelCell) to maxLevelEdgeTop = min(maxLevelCell)
    (as in the split-explicit barotropic thickness flux). The mean of the two
    cells' column thicknesses instead overstates the transport wherever the
    depth steps, e.g. 1600 m instead of ~200 m between a 3000 m and a 200 m cell,
    which inflates the energy flux across slopes and shelf breaks."""
    ne = c1.size
    a, b = np.where(ok, c1, 0), np.where(ok, c2, 0)
    lo = np.maximum(kmin[a], kmin[b]) - 1          # 0-based, inclusive
    hi = np.minimum(kmax[a], kmax[b]) - 1
    k = np.arange(lt.shape[1])[None, :]
    wet = (k >= lo[:, None]) & (k <= hi[:, None])
    He = np.zeros(ne)
    for s0 in range(0, ne, 500000):                 # chunks keep memory modest on large meshes
        sl = slice(s0, min(s0 + 500000, ne))
        He[sl] = np.sum(np.where(wet[sl], 0.5 * (lt[a[sl]] + lt[b[sl]]), 0.0), axis=1)
    return np.where(ok, He, 0.0)


def edges_to_cells(e_val, mesh):
    """Map an edge density built from normal components (per m^2) onto cells.

    On the C-grid an edge carries only the normal velocity, so a product such
    as u_n * d(eta_F)/dn or Cd |u| u_n^2 holds half of the full dot product
    u . grad(eta_F) or Cd |u| |u|^2. Its area integral is therefore
    sum_e (dcEdge * dvEdge) * value, twice the kite area dcEdge*dvEdge/2 --
    the same weighting MPAS uses for kinetic energy, KE = sum (dc dv/4) u^2 / A,
    i.e. 1/2 |u|^2. Half of dcEdge*dvEdge goes to each neighbouring cell.
    """
    nc = mesh["area"].size
    ok = mesh["interior"]
    w = e_val[ok] * mesh["dc"][ok] * mesh["dv"][ok] / 2.0
    c1, c2 = mesh["coe"][ok, 0], mesh["coe"][ok, 1]
    return (np.bincount(c1, w, nc) + np.bincount(c2, w, nc)) / mesh["area"]


def divergence(flux_e, mesh):
    """div of an edge-normal flux (positive cell1 -> cell2), per cell."""
    nc = mesh["area"].size
    ok = mesh["interior"]
    f = flux_e[ok] * mesh["dv"][ok]
    c1, c2 = mesh["coe"][ok, 0], mesh["coe"][ok, 1]
    return (np.bincount(c1, f, nc) - np.bincount(c2, f, nc)) / mesh["area"]


def con_index(h):
    """Constituent order in the AM's decomposed arrays: the enabled ones, in
    the AM's fixed order, identified by which named amplitudes are non-zero."""
    present = [c for c in CONS_ALL if f"{c}Amplitude" in h and float(np.nanmax(np.abs(h[f"{c}Amplitude"].values))) > 0]
    return {c: i for i, c in enumerate(present)}


def budget(mesh, h, c, k):
    ok = mesh["interior"]
    c1, c2 = np.where(ok, mesh["coe"][:, 0], 0), np.where(ok, mesh["coe"][:, 1], 0)
    sq = lambda v: np.squeeze(v.values)
    eta = cplx(sq(h[f"{c}Amplitude"]), sq(h[f"{c}Phase"]))
    # Fortran (maxTidalConstituents, nX) is written as netCDF (Time, nX, maxTidalConstituents)
    pick = lambda name: sq(h[name])[:, k]
    u = cplx(pick("barotropicVelocityAmplitude"), pick("barotropicVelocityPhase"))
    etaF = cplx(pick("tidalForcingAmplitude"), pick("tidalForcingPhase"))
    pbc = cplx(pick("baroclinicBottomPressureAmplitude"), pick("baroclinicBottomPressurePhase"))

    He = mesh["He"] if "He" in mesh else 0.5 * (mesh["H"][c1] + mesh["H"][c2])
    eta_e = 0.5 * (eta[c1] + eta[c2])
    U = He * u
    P = np.where(ok, RHO * G * mean_prod(U, eta_e), 0.0)                       # W/m
    dF = (etaF[c2] - etaF[c1]) / mesh["dc"]
    W_e = np.where(ok, RHO * G * mean_prod(U, dF), 0.0)                         # W/m2
    dH = (mesh["depth"][c2] - mesh["depth"][c1]) / mesh["dc"]
    pb_e = RHO * G * 0.5 * (pbc[c1] + pbc[c2])
    C_e = np.where(ok, mean_prod(pb_e, -u * dH), 0.0)                           # W/m2

    W = edges_to_cells(W_e, mesh)
    divP = divergence(P, mesh)
    return {"W": W, "divP": divP, "D": W - divP, "C": edges_to_cells(C_e, mesh), "P": P}


def drag_cells(mesh, h):
    sq = lambda v: np.squeeze(v.values)
    out = {}
    for name in ("bottomDragEnergyLossMean", "topDragEnergyLossMean", "topoWaveDragEnergyLossMean"):
        out[name] = edges_to_cells(np.nan_to_num(sq(h[name])), mesh) if name in h else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("harmonic")
    ap.add_argument("mesh")
    ap.add_argument("--label", default="run")
    ap.add_argument("--ssh-mean", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cells-out", default=None, help="write per-cell fields (npz, float32) for any later binning")
    ap.add_argument("--bin", type=float, default=100.0, help="depth bin width [m]")
    a = ap.parse_args()

    mesh, h = load(a.harmonic, a.mesh, a.ssh_mean)
    idx = con_index(h)
    A = mesh["area"]
    wet = mesh["depth"] > 0
    shelf = wet & (mesh["depth"] < 1000)
    deep = wet & (mesh["depth"] >= 1000)
    tw = lambda f, m: float(np.sum(f[m] * A[m]) / 1e12)

    res = {"label": a.label, "harmonic": os.path.abspath(a.harmonic), "constituents": {}, "drag_TW": {}}
    edges = np.arange(0, np.nanmax(mesh["depth"]) + a.bin, a.bin)
    depth_bins = {"edges_m": edges.tolist()}
    which = np.digitize(mesh["depth"], edges) - 1

    def binned(f):
        return (np.bincount(np.clip(which[wet], 0, edges.size - 2), f[wet] * A[wet], edges.size - 1) / 1e9).tolist()

    # variable-width bins with an exact cap bin: 100 m to 1000, 200 m to 2000, 500 m to 5500,
    # then the cells at the deepest vertical level (bottomDepth >= max - 0.01 m) on their own
    dmax = float(np.nanmax(mesh["depth"]))
    ve = np.r_[np.arange(0, 1000, 100), np.arange(1000, 2000, 200), np.arange(2000, 5501, 500)].astype(float)
    ve = np.r_[ve[ve < dmax - 0.01], dmax - 0.01, np.inf]
    cap_bins = {"edges_m": ve[:-1].tolist() + [None]}
    vwhich = np.digitize(mesh["depth"], ve) - 1

    def binned_cap(f):
        return (np.bincount(np.clip(vwhich[wet], 0, ve.size - 2), f[wet] * A[wet], ve.size - 1) / 1e9).tolist()

    cells = {"depth": mesh["depth"].astype(np.float32), "area": A.astype(np.float32),
             "lon": mesh["lon"].astype(np.float32), "lat": mesh["lat"].astype(np.float32)}
    for c, k in idx.items():
        b = budget(mesh, h, c, k)
        for q in ("W", "D", "C", "divP"):
            cells[f"{q}_{c}"] = b[q].astype(np.float32)      # W/m^2 per cell
        r = {q: {"global": tw(b[q], wet), "shelf_lt1000m": tw(b[q], shelf), "deep_ge1000m": tw(b[q], deep)}
             for q in ("W", "divP", "D", "C")}
        res["constituents"][c] = r
        depth_bins[f"D_{c}_GW"] = binned(b["D"])
        depth_bins[f"C_{c}_GW"] = binned(b["C"])
        cap_bins[f"D_{c}_GW"] = binned_cap(b["D"])
        cap_bins[f"C_{c}_GW"] = binned_cap(b["C"])
        print(f"{c}: W {r['W']['global']:.3f} TW   int div P {r['divP']['global']:+.4f} TW (should be ~0)   "
              f"D shelf {r['D']['shelf_lt1000m']:.3f} / deep {r['D']['deep_ge1000m']:.3f} TW   "
              f"C {r['C']['global']:.3f} TW")
    for name, f in drag_cells(mesh, h).items():
        if f is not None:
            res["drag_TW"][name] = {"global": tw(f, wet), "shelf_lt1000m": tw(f, shelf), "deep_ge1000m": tw(f, deep)}
            depth_bins[f"{name}_GW"] = binned(f)
            cells[name] = np.asarray(f).astype(np.float32)
            cap_bins[f"{name}_GW"] = binned_cap(f)
            print(f"{name}: {res['drag_TW'][name]['global']:.3f} TW (all frequencies)")
    if a.cells_out:
        np.savez_compressed(a.cells_out, **cells)
        print("wrote", a.cells_out)
    res["depth_bins"] = depth_bins
    res["cap_bins"] = cap_bins
    cap_bins["n_cells"] = np.bincount(np.clip(vwhich[wet], 0, ve.size - 2), minlength=ve.size - 1).tolist()

    out = a.out or os.path.join(REPO, "tools", f"energy_budget_{a.label}.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)

    # dissipation vs depth (after Pringle et al. 2018, Fig. 11)
    mid = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=110)
    for c, col in (("M2", "k"), ("K1", "#d62728")):
        if f"D_{c}_GW" in depth_bins:
            ax.plot(mid, depth_bins[f"D_{c}_GW"], color=col, lw=1.5, label=f"D {c} (W − ∇·P)")
            ax.plot(mid, depth_bins[f"C_{c}_GW"], color=col, lw=1, ls=":", label=f"conversion {c}")
    for name, col, lab in (("bottomDragEnergyLossMean", "#1f77b4", "bottom drag (all freq.)"),
                           ("topoWaveDragEnergyLossMean", "#e377c2", "JSL drag (all freq.)")):
        if f"{name}_GW" in depth_bins:
            ax.plot(mid, depth_bins[f"{name}_GW"], color=col, lw=1, ls="--", label=lab)
    ax.set_xlabel("model depth [m] (100 m bins)")
    ax.set_ylabel("dissipation per bin [GW]")
    ax.set_title(f"Tidal dissipation vs depth — {a.label}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out.replace(".json", "_depth.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
