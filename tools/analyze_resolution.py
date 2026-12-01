#!/usr/bin/env python
"""Phase-1 resolution analysis: IcoswISC30E3r5 (LR) vs RRSwISC6to18E3r5 (HR).

Works from the SSH harmonics alone (the only tidal output the existing runs
have), so it cannot map local dissipation. It does four things:

1. Global work done by the tidal force, which equals global dissipation in a
   periodic steady state and needs only the elevation:

       W = rho g (1+k-h) int <eta_eq dEta/dt> dA
         = 1/2 rho g omega (1+k-h) int E A sin(G - G_eq) dA

   with eta = A cos(wt + V - G) the model tide (Greenwich phase lag G) and
   E cos(wt + V - G_eq) the equilibrium tide. Self-attraction and loading are
   left out: under the scalar approximation they do no net global work, and the
   full SAL term is a few percent (Egbert & Ray 2001). The equilibrium-tide
   phase convention G_eq = -n*lon (n = species) is the one that gives TPXO9
   its published values for all five constituents at once; TPXO9 is the
   benchmark (M2 ~2.4 TW).

2. Complex RMSE vs TPXO9 in depth bins and distance-to-coast bins, on the
   common IcoswISC30E3r5 cells (RRS resampled by nearest neighbour).

3. Barotropic / internal-tide split: the complex SSH field Z = A exp(-iG) is
   bin-averaged onto a 1/8 degree grid and low-passed with a spherical Gaussian
   (sigma 56 km, half-power wavelength 300 km). Mode-1 internal tides
   (wavelength 100-200 km) are removed, the barotropic tide (>1000 km) kept.
   RMSE of the low-pass against equally filtered TPXO9 measures the large-scale
   tide; the RMS of the high-pass residual measures the internal-tide surface
   signature.

4. Maps of RRS minus Icos30 (amplitude difference and complex difference
   magnitude) per constituent, and maps of the high-pass residual.

Writes tools/resolution_metrics.json and img/analysis/*.png.

    source /global/common/software/e3sm/anaconda_envs/load_e3sm_unified_1.13.0_pm-cpu.sh
    python tools/analyze_resolution.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tpxo_plots as T  # noqa: E402

LR, HR = "JSL-rerun-66d", "RRS6to18-JSL-66d"
OUT_IMG = os.path.join(T.REPO, "img", "analysis")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resolution_metrics.json")

RHO, G = 1025.0, 9.81
R_EARTH = 6371.0e3

# Equilibrium-tide amplitude coefficients (m), Cartwright & Tayler; the latitude
# factor is cos^2(lat) for semidiurnal and sin(2 lat) for diurnal.
EQ = {
    "M2": (0.242334, 2, 1.405189e-4),
    "S2": (0.112743, 2, 1.454441e-4),
    "N2": (0.046397, 2, 1.378797e-4),
    "K1": (0.141565, 1, 7.292117e-5),
    "O1": (0.100661, 1, 6.759774e-5),
}
LOVE = {"M2": 0.693, "S2": 0.693, "N2": 0.693, "K1": 0.736, "O1": 0.695}  # 1+k-h

DEPTH_BINS = [20, 200, 1000, 3000, 12000]
DIST_BINS = [0, 25, 100, 300, 1e5]  # km
GRID = 0.125  # degrees, for the spatial filter
SIGMA_KM = 56.0


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------- helpers


def xyz(lon_deg, lat_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def load_full_mesh(path):
    m = T.load_mesh(path)
    with xr.open_dataset(path, decode_timedelta=False) as d:
        coc = d.cellsOnCell.values
        noc = d.nEdgesOnCell.values
    n = m["lon"].size
    k = np.arange(coc.shape[1])[None, :]
    nb = np.where(k < noc[:, None], coc, 1)
    m["boundary"] = ((nb < 1) | (nb > n)).any(axis=1)
    return m


def distance_to_coast_km(mesh):
    tree = cKDTree(xyz(mesh["lon"][mesh["boundary"]], mesh["lat"][mesh["boundary"]]))
    chord, _ = tree.query(xyz(mesh["lon"], mesh["lat"]), k=1)
    return 2.0 * np.arcsin(np.clip(chord / 2.0, 0, 1)) * R_EARTH / 1e3


def read_harmonics(run, c):
    with xr.open_dataset(T.RUNS[run][0], decode_timedelta=False) as h:
        a = h[f"{c}Amplitude"].values[0].astype(np.float64)
        p = h[f"{c}Phase"].values[0].astype(np.float64)
    return a, p


def complex_rmse(am, pm, at, pt):
    return np.sqrt(np.maximum(0.5 * (am**2 + at**2) - am * at * np.cos(np.radians(pm - pt)), 0.0))


def wrms(v, w):
    return float(np.sqrt(np.average(v**2, weights=w)))


# ---------------------------------------------------------------- 1. work


def eq_phase_candidates(degree, lon):
    if degree == 2:
        return {"-2lon": -2 * lon, "+2lon": 2 * lon}
    return {f"-lon{s:+d}": -lon + s for s in (0, 90, 180, -90)} | {
        f"+lon{s:+d}": lon + s for s in (0, 90, 180, -90)
    }


def tidal_work_tw(c, amp, pha, mesh, valid, geq):
    coef, deg, om = EQ[c]
    la = np.radians(mesh["lat"])
    E = coef * (np.cos(la) ** 2 if deg == 2 else np.sin(2 * la))
    dens = 0.5 * RHO * G * om * LOVE[c] * E * amp * np.sin(np.radians(pha - geq))
    return float(np.sum(dens[valid] * mesh["area"][valid]) / 1e12), dens


# ---------------------------------------------------------------- 3. filter


def to_latlon(mesh, z, valid, grid=GRID):
    """Bin-average complex values onto a regular lat-lon grid (cell-area weighted)."""
    nlon, nlat = int(round(360 / grid)), int(round(180 / grid))
    i = np.clip(((mesh["lon"] % 360) / grid).astype(int), 0, nlon - 1)
    j = np.clip(((mesh["lat"] + 90) / grid).astype(int), 0, nlat - 1)
    w = mesh["area"] * valid
    zs = np.zeros(nlat * nlon, complex)
    ws = np.zeros(nlat * nlon)
    np.add.at(zs, j * nlon + i, np.where(valid, z, 0) * w)
    np.add.at(ws, j * nlon + i, w)
    return zs.reshape(nlat, nlon), ws.reshape(nlat, nlon)


def gaussian_lowpass(zw, w, grid=GRID, sigma_km=SIGMA_KM):
    """Normalised convolution of (sum z*w, sum w) with a spherical Gaussian,
    separable: meridional fixed width, zonal width growing as 1/cos(lat)."""
    nlat = zw.shape[0]
    lat = -90 + grid * (np.arange(nlat) + 0.5)
    s_lat = sigma_km / (111.2 * grid)
    out = []
    for f in (zw.real, zw.imag, w):
        g = gaussian_filter1d(f, s_lat, axis=0, mode="constant", truncate=3.0)
        for r in range(nlat):
            c = max(np.cos(np.radians(lat[r])), 0.05)
            s_lon = min(s_lat / c, f.shape[1] / 6)
            g[r] = gaussian_filter1d(g[r], s_lon, mode="wrap", truncate=3.0)
        out.append(g)
    num = out[0] + 1j * out[1]
    den = out[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan + 0j)


def grid_weights(shape, grid=GRID):
    lat = -90 + grid * (np.arange(shape[0]) + 0.5)
    return np.repeat(np.cos(np.radians(lat))[:, None], shape[1], axis=1)


# ---------------------------------------------------------------- plotting


def map_plot(glon, glat, field, title, out, vmax, cmap, signed):
    import cartopy.crs as ccrs

    levels = np.linspace(-vmax if signed else 0, vmax, 17 if signed else 11)
    fig, ax = T.base_figure(title)
    cf = ax.contourf(glon, glat, field, levels=levels, cmap=cmap,
                     extend="both" if signed else "max", transform=ccrs.PlateCarree())
    cb = fig.colorbar(cf, cax=fig.add_axes(T.CBAR_AXES), ticks=levels[::2], format="%.1f")
    cb.ax.tick_params(labelsize=9)
    T.finish(fig, ax, out)


def bar_plot(groups, series, ylabel, title, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    x = np.arange(len(groups))
    wdt = 0.8 / len(series)
    colours = {"IcoswISC30E3r5": "#8c564b", "RRSwISC6to18E3r5": "#ff7f0e", "TPXO9": "#555555"}
    for k, (name, vals) in enumerate(series.items()):
        ax.bar(x + (k - (len(series) - 1) / 2) * wdt, vals, wdt, label=name,
               color=colours.get(name, None))
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    os.makedirs(OUT_IMG, exist_ok=True)
    log("loading meshes")
    ico = load_full_mesh(T.MESH)
    rrs = load_full_mesh(T.RUN_MESH[HR][0])
    log(f"  Icos30 {ico['lon'].size} cells, RRS {rrs['lon'].size} cells")
    ico["dist"] = distance_to_coast_km(ico)
    rrs["dist"] = distance_to_coast_km(rrs)
    _, nn = cKDTree(xyz(rrs["lon"], rrs["lat"])).query(xyz(ico["lon"], ico["lat"]), k=1)
    glon, glat, gi_ico = T.build_regridder(ico)
    _, _, gi_rrs = T.build_regridder(rrs)

    res = {"work_TW": {}, "depth_bins": {}, "dist_bins": {}, "filter": {}, "meta": {
        "depth_bins_m": DEPTH_BINS, "dist_bins_km": DIST_BINS, "sigma_km": SIGMA_KM,
        "grid_deg": GRID, "lr": LR, "hr": HR}}

    for c in T.CONSTITUENTS:
        log(f"\n=== {c}")
        at_i, pt_i, oc_i = T.tpxo_at_cells(c, ico)
        at_r, pt_r, oc_r = T.tpxo_at_cells(c, rrs)
        ai, pi = read_harmonics(LR, c)
        ar, pr = read_harmonics(HR, c)
        vi = oc_i & np.isfinite(ai) & np.isfinite(pi) & (ico["depth"] > 0)
        vr = oc_r & np.isfinite(ar) & np.isfinite(pr) & (rrs["depth"] > 0)

        # ---- 1. global tidal work; phase convention chosen on TPXO9
        deg = EQ[c][1]
        cands = eq_phase_candidates(deg, ico["lon"])
        tpxo_w = {k: tidal_work_tw(c, at_i, pt_i, ico, oc_i, g)[0] for k, g in cands.items()}
        # One convention for all constituents, G_eq = -n*lon (n = 2 semidiurnal,
        # 1 diurnal). It is the only one giving TPXO9 its published values for all
        # five at once (Egbert & Ray 2003: M2 2.4, S2 0.38, K1 0.33, O1 0.17 TW);
        # picking the maximum per constituent would mix conventions.
        best = "-2lon" if deg == 2 else "-lon+0"
        log(f"  TPXO9 work by convention: " + ", ".join(f"{k} {v:.3f}" for k, v in tpxo_w.items()))
        geq_i = eq_phase_candidates(deg, ico["lon"])[best]
        geq_r = eq_phase_candidates(deg, rrs["lon"])[best]
        w_t = tpxo_w[best]
        w_i, dens_i = tidal_work_tw(c, ai, pi, ico, vi, geq_i)
        w_r, dens_r = tidal_work_tw(c, ar, pr, rrs, vr, geq_r)
        # TPXO on the RRS cells too, to show the mesh does not change the integral
        w_tr = tidal_work_tw(c, at_r, pt_r, rrs, oc_r, geq_r)[0]
        # split by depth (work input, not dissipation)
        split = {}
        for name, mesh, dens, v in (("IcoswISC30E3r5", ico, dens_i, vi), ("RRSwISC6to18E3r5", rrs, dens_r, vr)):
            sh = v & (mesh["depth"] < 1000)
            split[name] = {"shelf_slope_lt1000m": float(np.sum(dens[sh] * mesh["area"][sh]) / 1e12),
                           "deep_ge1000m": float(np.sum(dens[v & ~sh] * mesh["area"][v & ~sh]) / 1e12)}
        res["work_TW"][c] = {"TPXO9": w_t, "TPXO9_on_RRS": w_tr, "IcoswISC30E3r5": w_i,
                             "RRSwISC6to18E3r5": w_r, "convention": best, "by_depth": split}
        log(f"  work TW: TPXO9 {w_t:.3f} (on RRS cells {w_tr:.3f})  Icos30 {w_i:.3f}  RRS {w_r:.3f}")

        # ---- 2. error bins on common Icos cells
        ar_n, pr_n = ar[nn], pr[nn]
        ei = complex_rmse(ai, pi, at_i, pt_i)
        er = complex_rmse(ar_n, pr_n, at_i, pt_i)
        base = oc_i & (ico["depth"] > 20) & np.isfinite(ei) & np.isfinite(er)
        db, xb = {}, {}
        for lo, hi in zip(DEPTH_BINS[:-1], DEPTH_BINS[1:]):
            m = base & (ico["depth"] >= lo) & (ico["depth"] < hi)
            w = ico["area"][m]
            db[f"{lo}-{hi}"] = {"IcoswISC30E3r5": 100 * wrms(ei[m], w), "RRSwISC6to18E3r5": 100 * wrms(er[m], w),
                                "area_frac": float(w.sum() / ico["area"][base].sum())}
        for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
            m = base & (ico["dist"] >= lo) & (ico["dist"] < hi)
            w = ico["area"][m]
            xb[f"{lo:g}-{hi:g}"] = {"IcoswISC30E3r5": 100 * wrms(ei[m], w), "RRSwISC6to18E3r5": 100 * wrms(er[m], w),
                                    "area_frac": float(w.sum() / ico["area"][base].sum())}
        res["depth_bins"][c] = db
        res["dist_bins"][c] = xb
        log("  depth bins Ec cm (LR/HR): " + ", ".join(f"{k} {v['IcoswISC30E3r5']:.2f}/{v['RRSwISC6to18E3r5']:.2f}" for k, v in db.items()))
        log("  dist bins  Ec cm (LR/HR): " + ", ".join(f"{k} {v['IcoswISC30E3r5']:.2f}/{v['RRSwISC6to18E3r5']:.2f}" for k, v in xb.items()))

        # ---- 3. barotropic / internal-tide split on a 1/8 degree grid
        z_t = at_r * np.exp(-1j * np.radians(pt_r))
        z_i = ai * np.exp(-1j * np.radians(pi))
        z_r = ar * np.exp(-1j * np.radians(pr))
        deep_r = vr & (rrs["depth"] >= 1000) & (np.abs(rrs["lat"]) < 66)
        deep_i = vi & (ico["depth"] >= 1000) & (np.abs(ico["lat"]) < 66)
        fields = {}
        for name, mesh, z, v in (("TPXO9", rrs, z_t, deep_r), ("IcoswISC30E3r5", ico, z_i, deep_i),
                                 ("RRSwISC6to18E3r5", rrs, z_r, deep_r)):
            zw, w = to_latlon(mesh, z, v)
            with np.errstate(invalid="ignore", divide="ignore"):
                raw = np.where(w > 0, zw / w, np.nan + 0j)
            fields[name] = (raw, gaussian_lowpass(zw, w), w > 0)
        mask = fields["TPXO9"][2] & fields["IcoswISC30E3r5"][2] & fields["RRSwISC6to18E3r5"][2]
        # Icos cells (30 km) leave gaps at 1/8 deg; evaluate where all three have data
        gw = grid_weights(mask.shape)[mask]
        lp_t = fields["TPXO9"][1][mask]
        f3 = {}
        for name in ("IcoswISC30E3r5", "RRSwISC6to18E3r5", "TPXO9"):
            raw, lp, _ = fields[name]
            hp = (raw - lp)[mask]
            f3[name] = {
                "lowpass_rmse_vs_tpxo_cm": None if name == "TPXO9" else 100 * float(np.sqrt(np.average(np.abs(lp[mask] - lp_t) ** 2, weights=gw) / 2)),
                "highpass_rms_cm": 100 * float(np.sqrt(np.average(np.abs(hp) ** 2, weights=gw) / 2)),
                "highpass_rms_of_rrs_hp_projected_onto_tpxo_hp_cm": None,
            }
        # how much of the RRS small-scale signal agrees with TPXO9's small scales
        hp_t = (fields["TPXO9"][0] - fields["TPXO9"][1])[mask]
        hp_r = (fields["RRSwISC6to18E3r5"][0] - fields["RRSwISC6to18E3r5"][1])[mask]
        corr = np.real(np.sum(gw * hp_r * np.conj(hp_t))) / np.sqrt(np.sum(gw * np.abs(hp_r) ** 2) * np.sum(gw * np.abs(hp_t) ** 2))
        f3["RRSwISC6to18E3r5"]["highpass_corr_with_tpxo"] = float(corr)
        res["filter"][c] = f3
        log("  deep low-pass RMSE vs TPXO (cm): Icos30 {:.2f}  RRS {:.2f};  high-pass RMS (cm): TPXO {:.2f} Icos30 {:.2f} RRS {:.2f}; RRS-TPXO hp corr {:.2f}".format(
            f3["IcoswISC30E3r5"]["lowpass_rmse_vs_tpxo_cm"], f3["RRSwISC6to18E3r5"]["lowpass_rmse_vs_tpxo_cm"],
            f3["TPXO9"]["highpass_rms_cm"], f3["IcoswISC30E3r5"]["highpass_rms_cm"], f3["RRSwISC6to18E3r5"]["highpass_rms_cm"], corr))

        # ---- 4. maps
        amax = T.AMAX[c]
        both = T.to_grid(np.ones_like(ai), vi, gi_ico).mask | T.to_grid(np.ones_like(ar), vr, gi_rrs).mask
        gi_a = T.to_grid(ai, vi, gi_ico).filled(np.nan)
        gr_a = T.to_grid(ar, vr, gi_rrs).filled(np.nan)
        gi_z = T.to_grid(z_i, vi, gi_ico).filled(np.nan)
        gr_z = T.to_grid(z_r, vr, gi_rrs).filled(np.nan)
        damp = np.ma.masked_array(100 * (gr_a - gi_a), mask=both | ~np.isfinite(gr_a - gi_a))
        dz = np.ma.masked_array(100 * np.abs(gr_z - gi_z) / np.sqrt(2), mask=both | ~np.isfinite(np.abs(gr_z - gi_z)))
        map_plot(glon, glat, damp, f"{c} amplitude difference, RRS6to18 − Icos30 [cm]", os.path.join(OUT_IMG, f"{c}_amp_diff.png"),
                 100 * amax / 10, "RdBu_r", True)
        map_plot(glon, glat, dz, f"{c} complex difference |Z_RRS − Z_Icos30|/√2 [cm]", os.path.join(OUT_IMG, f"{c}_cplx_diff.png"),
                 100 * amax / 5, "Reds", False)
        # high-pass residual on the 1/8 deg grid. The 30 km Icos30 cells leave empty
        # 1/8 deg bins, so its map is averaged over 2x2 blocks (1/4 deg) to fill them.
        hp_vmax = {"M2": 3.0, "S2": 1.0, "N2": 0.6, "K1": 1.0, "O1": 0.6}[c]
        for name, tag, label, block in (("RRSwISC6to18E3r5", "rrs", "RRS6to18", 1),
                                        ("IcoswISC30E3r5", "icos", "Icos30", 2)):
            hp_c = fields[name][0] - fields[name][1]
            if block > 1:
                ny, nx = hp_c.shape
                b = hp_c[: ny // block * block, : nx // block * block].reshape(ny // block, block, nx // block, block)
                with np.errstate(invalid="ignore"):
                    hp_c = np.nanmean(np.nanmean(b, axis=3), axis=1)
            hp_full = np.abs(hp_c) / np.sqrt(2) * 100
            lon8 = GRID * block * (np.arange(hp_full.shape[1]) + 0.5)
            lat8 = -90 + GRID * block * (np.arange(hp_full.shape[0]) + 0.5)
            lon8 = np.where(lon8 > 180, lon8 - 360, lon8)
            order = np.argsort(lon8)
            hp_plot = np.ma.masked_invalid(hp_full[:, order])
            map_plot(lon8[order], lat8, hp_plot, f"{c} small-scale SSH (high-pass, λ < 300 km), {label}, deep ocean [cm]",
                     os.path.join(OUT_IMG, f"{c}_highpass_{tag}.png"), hp_vmax, "magma_r", False)

    # ---- summary bar charts
    cs = T.CONSTITUENTS
    bar_plot(cs, {k: [res["work_TW"][c][k] for c in cs] for k in ("TPXO9", "IcoswISC30E3r5", "RRSwISC6to18E3r5")},
             "global tidal work [TW]", "Global work by the tidal force (= dissipation in steady state)", os.path.join(OUT_IMG, "work_TW.png"))
    for key, title, fname in (("depth_bins", "M2 complex RMSE vs TPXO9 by depth", "M2_rmse_by_depth.png"),
                              ("dist_bins", "M2 complex RMSE vs TPXO9 by distance to coast [km]", "M2_rmse_by_dist.png")):
        bins = list(res[key]["M2"])
        bar_plot(bins, {k: [res[key]["M2"][b][k] for b in bins] for k in ("IcoswISC30E3r5", "RRSwISC6to18E3r5")},
                 "complex RMSE [cm]", title + " (common Icos30 cells)", os.path.join(OUT_IMG, fname))

    with open(OUT_JSON, "w") as fh:
        json.dump(res, fh, indent=2)
    log(f"\nwrote {os.path.relpath(OUT_JSON, T.REPO)} and {os.path.relpath(OUT_IMG, T.REPO)}/")


if __name__ == "__main__":
    main()
