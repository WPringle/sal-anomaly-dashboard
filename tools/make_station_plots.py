#!/usr/bin/env python
"""Sea level at tide gauges from the 205-day RRS (R2) and Icos30 (R1) runs against the
TPXO9-predicted tide, for stations.html.

Both runs are single 205-day cold starts with the same forcing and start date, all 8
constituents forced (M2 S2 N2 K2 K1 O1 P1 Q1), and wrote station sea level at the 550
SurgeMIP/GESLA gauges (pointwiseStats `ssh`): R2 every 6 min, R1 every 30 min.

Tide      8 constituents plus a mean, least-squares fitted to each gauge record over days
          20-203 (183 d, the runs' harmonic window, where K2/S2 and P1/K1 separate), using the
          model's own frequencies, nodal factors and phase convention (parsed from ocn.log).
Reference TPXO9-atlas v5 at the nearest TPXO ocean point to the RRS cell, predicted with the
          same 8 constituents, frequencies, nodal factors and phase convention, so the curves
          are in phase exactly when the model's Greenwich phases match TPXO9:
              eta(t) = sum_c f_c A_c cos(w_c t + u_c - G_c),  t = s since model start.
RMS       of (fitted tide - TPXO9 prediction) over days 20-203 on the common 30-min grid.
Non-tidal model sea level minus its own fitted tide (JRA-forced surge and drift).

    python tools/make_station_plots.py      # writes img/stations/*.png, tools/station_metrics.json
"""

import csv
import glob
import gzip
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from make_tpxo_plots import TPXO_DIR, MESH as ICOS_MESH

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(REPO, "img", "stations")
CASE = "/pscratch/sd/w/wpringle/E3SM_cases/3D_Tides/RRSwISC6to18E3r5_JSL"
E3SM = "/pscratch/sd/w/wpringle/e3sm_scratch/pm-cpu"
RRS_RUN = f"{E3SM}/RRSwISC6to18E3r5_JSL_R2/run"
ICOS_RUN = f"{E3SM}/IcoswISC30E3r5_JSL_R1/run"
RRS_MESH = "/global/cfs/cdirs/e3sm/inputdata/ocn/mpas-o/RRSwISC6to18E3r5/mpaso.RRSwISC6to18E3r5.20250205.nc"
STNLIST = f"{CASE}/inputdata/SurgeMIP_GESLA_stnlist.csv"
CONS8 = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
WIN = (20.0, 203.0)         # days: the runs' harmonic window
ZOOM = (100.0, 105.0)       # days shown in the middle panel

# Gauges spanning the tidal regimes: large semidiurnal (Anchorage, Eastport, Saint-Malo,
# Darwin), mixed (San Francisco, Hong Kong), diurnal (Galveston), small open-ocean (Honolulu),
# shelf-amplified (Brest), high latitude (Reykjavik), southern hemisphere (Sydney, Puerto Montt,
# Mombasa).
STATIONS = ["San_Francisco_CA", "Honolulu_Hawaii", "Anchorage", "Eastport_ME",
            "Galveston_Pier_21", "Brest", "Saint_Malo", "Reykjavik", "Hong_Kong",
            "Darwin", "Sydney_Port_Jackson", "Puerto_Montt", "Mombasa"]

LR, HR, REF = "#8c564b", "#ff7f0e", "#222222"   # Icos30, RRS, TPXO9 (as on resolution.html)


def parse_log(path):
    txt = gzip.open(path, "rt").read() if path.endswith(".gz") else open(path).read()
    out = {}
    for m in re.finditer(r"Constituent (\w+)\s+Frequency\s+(\S+).*?NodalAmplitude\s+(\S+).*?NodalPhase\s+(\S+)", txt, re.S):
        out.setdefault(m.group(1), (float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return out


def xtime_to_seconds(xt):
    """'0001-MM-DD_hh:mm:ss' (noleap) -> seconds since 0001-01-01_00:00:00."""
    cum = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    out = []
    for s in xt:
        s = (s.decode() if isinstance(s, bytes) else str(s)).strip()
        y, mo, rest = s.split("-", 2)
        d, hms = rest.split("_")
        h, mi, se = (int(x) for x in hms.split(":"))
        out.append(((cum[int(mo) - 1] + int(d) - 1) * 24 + h) * 3600 + mi * 60 + se)
    return np.array(out, dtype=np.float64)


def load_ssh(run, prefix):
    """Station sea level from the pointwiseStats `ssh` field, all monthly files of a run."""
    files = sorted(glob.glob(f"{run}/{prefix}.mpaso.hist.am.pointwiseStats.0001-0[1-7]-01.nc"))
    t, eta, gid = [], [], None
    for f in files:
        with xr.open_dataset(f, decode_times=False) as d:
            t.append(xtime_to_seconds(d.xtime.values.astype("S64")))
            eta.append(d.sshPointStats.values.astype(np.float64))
            gid = d.pointCellGlobalID.values - 1
    t, eta = np.concatenate(t), np.concatenate(eta)
    t, idx = np.unique(t, return_index=True)
    return t, eta[idx], gid


def tpxo_at(lon, lat):
    """TPXO9 amplitude/phase (GMT convention) of each constituent at the nearest ocean point."""
    out, tree = {}, None
    xyz = lambda lo, la: np.c_[np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))]
    for c in CONS8:
        with xr.open_dataset(f"{TPXO_DIR}/h_{c.lower()}_tpxo9_atlas_30_v5.nc") as t:
            if tree is None:
                lon_z, lat_z = t.lon_z.values, t.lat_z.values
            re_, im_ = t.hRe.values, t.hIm.values
        if tree is None:
            ix, iy = np.nonzero(~((re_ == 0) & (im_ == 0)))
            tree = cKDTree(xyz(lon_z[ix], lat_z[iy]))
            dist, k = tree.query(xyz(lon, lat))
            sel, dist_km = (ix[k], iy[k]), dist * 6371.0
        z = (re_[sel] + 1j * im_[sel]) / 1000.0
        out[c] = (np.abs(z), np.degrees(np.arctan2(-z.imag, z.real)) % 360.0)
    return out, dist_km


def predict(t, harm, nodal, i):
    eta = np.zeros_like(t)
    for c in CONS8:
        w, f, u = nodal[c]
        eta += f * harm[c][0][i] * np.cos(w * t + u - np.radians(harm[c][1][i]))
    return eta


def fit_all(t, Y, nodal):
    """Least-squares fit of the 8 constituents plus a mean to every column of Y(t, station).
    Returns coef (1 + 16, nstation)."""
    cols = [np.ones_like(t)]
    for c in CONS8:
        w = nodal[c][0]
        cols += [np.cos(w * t), np.sin(w * t)]
    coef, *_ = np.linalg.lstsq(np.array(cols).T, Y, rcond=None)
    return coef


def tide_curve(coef_i, t, nodal):
    """Sum of the fitted constituents (no mean) at times t for one station's coefficients."""
    eta = np.zeros_like(t)
    for j, c in enumerate(CONS8):
        w = nodal[c][0]
        eta += coef_i[1 + 2 * j] * np.cos(w * t) + coef_i[2 + 2 * j] * np.sin(w * t)
    return eta


def amp_phase(coef_i, c, nodal):
    j = CONS8.index(c)
    a, b = coef_i[1 + 2 * j], coef_i[2 + 2 * j]
    w, f, u = nodal[c]
    return np.hypot(a, b) / f, (np.degrees(np.arctan2(b, a) + u)) % 360.0


def main():
    os.makedirs(IMG, exist_ok=True)
    nodal = parse_log(sorted(glob.glob(f"{RRS_RUN}/ocn.log.*"))[-1])
    assert all(c in nodal for c in CONS8)
    rows = list(csv.DictReader(open(STNLIST)))
    names = [r["SITE NAME"] for r in rows]
    t_r, eta_r, gid = load_ssh(RRS_RUN, "RRSwISC6to18E3r5_JSL_R2")      # RRS, 6 min
    t_i, eta_i, igid = load_ssh(ICOS_RUN, "IcoswISC30E3r5_JSL_R1")      # Icos30, 30 min
    d_r, d_i = t_r / 86400.0, t_i / 86400.0
    with xr.open_dataset(RRS_MESH, decode_times=False) as m:
        mlon, mlat = np.degrees(m.lonCell.values[gid]) % 360, np.degrees(m.latCell.values[gid])
    with xr.open_dataset(ICOS_MESH, decode_times=False) as m:
        ilon, ilat = np.degrees(m.lonCell.values[igid]) % 360, np.degrees(m.latCell.values[igid])
    slon = np.array([float(r["LONGITUDE"]) for r in rows]) % 360
    slat = np.array([float(r["LATITUDE"]) for r in rows])
    xyz = lambda lo, la: np.c_[np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))]
    ic_km = 6371.0 * np.linalg.norm(xyz(ilon, ilat) - xyz(slon, slat), axis=1)
    rr_km = 6371.0 * np.linalg.norm(xyz(mlon, mlat) - xyz(slon, slat), axis=1)
    tp, tp_km = tpxo_at(mlon, mlat)

    # fits over the harmonic window, each run on its own samples
    wr = (d_r >= WIN[0]) & (d_r <= WIN[1])
    wi = (d_i >= WIN[0]) & (d_i <= WIN[1])
    coef_r = fit_all(t_r[wr], eta_r[wr], nodal)
    coef_i = fit_all(t_i[wi], eta_i[wi], nodal)

    # common 30-min grid: every Icos30 time that the 6-min RRS record also has
    pos = np.searchsorted(t_r, t_i)
    ok = (pos < t_r.size) & (t_r[np.clip(pos, 0, t_r.size - 1)] == t_i)
    tc, dc = t_i[ok], d_i[ok]
    eta_rc = eta_r[pos[ok]]
    eta_ic = eta_i[ok]
    wc = (dc >= WIN[0]) & (dc <= WIN[1])
    print(f"{eta_r.shape[1]} stations; RRS {t_r.size} samples (6 min), Icos30 {t_i.size} (30 min), "
          f"common grid {tc.size}, window days {WIN[0]:.0f}-{WIN[1]:.0f} ({wc.sum()} common samples)")

    allstats = []
    curves = {}
    for i in range(len(rows)):
        y = eta_rc[:, i] - eta_rc[wc, i].mean()
        yi = eta_ic[:, i] - eta_ic[wc, i].mean()
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(yi))):
            continue
        tide_r = tide_curve(coef_r[:, i], tc, nodal)
        tide_i = tide_curve(coef_i[:, i], tc, nodal)
        ref = predict(tc, tp, nodal, i)
        ref = ref - ref[wc].mean()
        rms = lambda a, b: float(100 * np.sqrt(np.mean((a[wc] - b[wc]) ** 2)))
        allstats.append({
            "name": names[i], "lat": float(slat[i]), "lon": float(slon[i]),
            "tpxo_dist_km": float(tp_km[i]), "rrs_dist_km": float(rr_km[i]), "icos_dist_km": float(ic_km[i]),
            "rms_tide_rrs_vs_tpxo_cm": rms(tide_r, ref),
            "rms_tide_icos_vs_tpxo_cm": rms(tide_i, ref),
            "rms_nontidal_cm": rms(y, tide_r),
            "rms_nontidal_icos_cm": rms(yi, tide_i),
            "tpxo_range_cm": float(100 * (ref[wc].max() - ref[wc].min())),
            **{f"{c}_{k}": float(v) for c in CONS8 for k, v in
               (("amp_rrs", amp_phase(coef_r[:, i], c, nodal)[0]), ("pha_rrs", amp_phase(coef_r[:, i], c, nodal)[1]),
                ("amp_tpxo", tp[c][0][i]), ("pha_tpxo", tp[c][1][i]),
                ("amp_icos", amp_phase(coef_i[:, i], c, nodal)[0]), ("pha_icos", amp_phase(coef_i[:, i], c, nodal)[1]))},
        })
        curves[names[i]] = (y, yi, tide_r, tide_i, ref)
    by = {s["name"]: s for s in allstats}

    # per-station figures
    selected = []
    zc = (dc >= ZOOM[0]) & (dc < ZOOM[1])
    zr = (d_r >= ZOOM[0]) & (d_r < ZOOM[1])
    shown = dc >= WIN[0]
    for name in STATIONS:
        i = names.index(name)
        s = by[name]
        y, yi, tide_r, tide_i, ref = curves[name]
        yz = eta_r[zr, i] - eta_rc[wc, i].mean()
        refz = predict(t_r[zr], tp, nodal, i)
        refz = refz - predict(tc, tp, nodal, i)[wc].mean()
        fig, ax = plt.subplots(3, 1, figsize=(10, 7.2), dpi=100, gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
        ax[0].plot(dc[shown], ref[shown], color=REF, lw=0.7, label="TPXO9 prediction")
        ax[0].plot(dc[shown], yi[shown], color=LR, lw=0.6, alpha=0.8, label="Icos30 30 km (R1)")
        ax[0].plot(dc[shown], y[shown], color=HR, lw=0.6, alpha=0.9, label="RRS 6–18 km (R2)")
        ax[0].set_xlim(WIN[0], dc[-1])
        ax[0].set_title(f"{name.replace('_', ' ')}  ({slat[i]:.2f}°, {slon[i] - 360 * (slon[i] > 180):.2f}°)   "
                        f"tide vs TPXO9 RMS: RRS {s['rms_tide_rrs_vs_tpxo_cm']:.1f} cm, "
                        f"Icos30 {s['rms_tide_icos_vs_tpxo_cm']:.1f} cm", fontsize=10)
        ax[0].legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
        ax[0].axvspan(*ZOOM, color="0.9", zorder=0)
        ax[1].plot(d_r[zr], refz, color=REF, lw=1.6, label="TPXO9")
        ax[1].plot(d_r[zr], yz, color=HR, lw=1.2, label="RRS 6–18 km (6 min)")
        ax[1].plot(dc[zc], yi[zc], color=LR, lw=1.1, ls="--", label="Icos30 30 km (30 min)")
        ax[1].set_xlim(*ZOOM)
        ax[1].legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
        ax[2].plot(dc[shown], (y - ref)[shown], color="#1f77b4", lw=0.6, label="RRS − TPXO9")
        ax[2].plot(dc[shown], (y - tide_r)[shown], color="#2ca02c", lw=0.8, label="RRS non-tidal (minus own 8-constituent fit)")
        ax[2].axhline(0, color="0.6", lw=0.5)
        ax[2].set_xlim(WIN[0], dc[-1])
        ax[2].legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
        for a in ax:
            a.set_ylabel("m")
            a.grid(alpha=0.3)
        ax[2].set_xlabel("model day")
        fig.tight_layout()
        fname = f"{name}.png"
        fig.savefig(os.path.join(IMG, fname))
        plt.close(fig)
        selected.append({**s, "png": f"img/stations/{fname}"})
        print(f"  {name:22s} RRS {s['rms_tide_rrs_vs_tpxo_cm']:5.1f} cm  Icos30 {s['rms_tide_icos_vs_tpxo_cm']:5.1f} cm  "
              f"non-tidal {s['rms_nontidal_cm']:4.1f} cm  TPXO pt {s['tpxo_dist_km']:.0f} km")

    # map of all stations coloured by RRS improvement
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    fig = plt.figure(figsize=(10, 5), dpi=100)
    ax = fig.add_axes([0.01, 0.06, 0.86, 0.88], projection=ccrs.Robinson(central_longitude=200))
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#E9E9DD", zorder=0)
    ax.coastlines(lw=0.3)
    lon = np.array([s["lon"] for s in allstats]); lat = np.array([s["lat"] for s in allstats])
    d = np.array([s["rms_tide_rrs_vs_tpxo_cm"] - s["rms_tide_icos_vs_tpxo_cm"] for s in allstats])
    sc = ax.scatter(lon, lat, c=np.clip(d, -15, 15), cmap="RdBu_r", vmin=-15, vmax=15, s=14,
                    edgecolor="k", linewidth=0.2, transform=ccrs.PlateCarree(), zorder=3)
    for name in STATIONS:
        s = by[name]
        ax.plot(s["lon"], s["lat"], marker="o", ms=8, mfc="none", mec="k", mew=1.2, transform=ccrs.PlateCarree(), zorder=4)
    cax = fig.add_axes([0.89, 0.12, 0.02, 0.76])
    fig.colorbar(sc, cax=cax).set_label("RMS vs TPXO9: RRS − Icos30 [cm]")
    ax.set_title("Tidal RMS difference from TPXO9 at 550 gauges (blue: RRS closer); circles: plotted gauges", fontsize=10)
    fig.savefig(os.path.join(IMG, "station_map.png"))
    plt.close(fig)

    rr = np.array([s["rms_tide_rrs_vs_tpxo_cm"] for s in allstats])
    ii = np.array([s["rms_tide_icos_vs_tpxo_cm"] for s in allstats])
    summary = {"n": len(allstats), "median_rms_rrs_cm": float(np.median(rr)), "median_rms_icos_cm": float(np.median(ii)),
               "frac_rrs_better": float(np.mean(rr < ii)), "window_days": list(WIN),
               "days": [float(dc[0]), float(dc[-1])], "n_samples_rrs": int(t_r.size), "n_samples_icos": int(t_i.size)}
    print("summary", summary)
    with open(os.path.join(REPO, "tools", "station_metrics.json"), "w") as fh:
        json.dump({"summary": summary, "selected": selected, "all": allstats}, fh, indent=1)


if __name__ == "__main__":
    main()
