#!/usr/bin/env python
"""Hourly sea level at tide gauges from the RRSwISC6to18E3r5 JSL run (pointwiseStats)
against the TPXO9-predicted tide, for stations.html.

The run (66 days, harmonics over days 20-65) wrote hourly layer thicknesses at the
550 SurgeMIP/GESLA stations. Only days 30-66 survive: the January file was
overwritten when the run was restarted from day 30 after the PIO hang.

Model sea level  eta = sum_k h_k - bottomDepth  at the station's cell.
Reference        TPXO9-atlas v5 at the nearest TPXO ocean point to the model cell,
                 predicted with the model's own constituent frequencies, nodal factors
                 and phase convention (parsed from ocn.log), so the curves are in phase
                 exactly when the model's Greenwich phases match TPXO9:
                     eta(t) = sum_c f_c A_c cos(w_c t + u_c - G_c),  t = s since model start.
Icos30           the 30 km R1 run (205-day cold start, same forcing and start date) wrote the
                 same hourly station output; it is processed identically and compared over the
                 same days as the RRS record.

Only the five forced constituents (M2 S2 N2 K1 O1) are predicted. The model curve also
holds the non-tidal signal from the JRA forcing and the model's own drift, so "model -
TPXO9" is tidal error plus that residual; the non-tidal part is shown separately as
model minus its own five-constituent fit.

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
RUN = "/pscratch/sd/w/wpringle/e3sm_scratch/pm-cpu/RRSwISC6to18E3r5_JSL/run"
RRS_MESH = "/global/cfs/cdirs/e3sm/inputdata/ocn/mpas-o/RRSwISC6to18E3r5/mpaso.RRSwISC6to18E3r5.20250205.nc"
OCN_LOG = f"{RUN}/ocn.log.62051766.261126-134608.gz"
STNLIST = f"{CASE}/inputdata/SurgeMIP_GESLA_stnlist.csv"
ICOS_RUN = "/pscratch/sd/w/wpringle/e3sm_scratch/pm-cpu/IcoswISC30E3r5_JSL_R1/run"
ICOS_LOG = sorted(glob.glob(f"{ICOS_RUN}/ocn.log.*"))[-1]
CONS8 = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]

CONS = ["M2", "S2", "N2", "K1", "O1"]

# Gauges spanning the tidal regimes: large semidiurnal (Anchorage, Eastport, Saint-Malo,
# Darwin), mixed (San Francisco, Hong Kong, Reykjavik?), diurnal (Galveston), small
# open-ocean (Honolulu), shelf-amplified (Brest), southern hemisphere (Sydney, Puerto Montt,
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
        s = s.decode() if isinstance(s, bytes) else str(s)
        s = s.strip()
        y, mo, rest = s.split("-", 2)
        d, hms = rest.split("_")
        h, mi, se = (int(x) for x in hms.split(":"))
        out.append(((cum[int(mo) - 1] + int(d) - 1) * 24 + h) * 3600 + mi * 60 + se)
    return np.array(out, dtype=np.float64)


def load_stations(files, mesh_path):
    """Hourly sea level eta = sum_k h_k - bottomDepth at each station cell."""
    t, eta = [], []
    with xr.open_dataset(mesh_path, decode_times=False) as m:
        bdep = np.squeeze(m.bottomDepth.values)
    gid = None
    for f in files:
        with xr.open_dataset(f, decode_times=False) as d:
            xt = d.xtime.values.astype("S64")
            h = d.layerThicknessPointStats.values.astype(np.float64)   # (Time, nPoints, nVertLevels)
            kmax = d.maxLevelCellPointStats.values
            gid = d.pointCellGlobalID.values - 1
            lev = np.arange(h.shape[2])[None, :] < kmax[:, None]
            eta.append((h * lev[None]).sum(axis=2) - bdep[gid][None, :])
            t.append(xtime_to_seconds(xt))
    t = np.concatenate(t)
    eta = np.concatenate(eta)
    t, idx = np.unique(t, return_index=True)
    return t, eta[idx], gid


def load_model():
    files = sorted(glob.glob(f"{RUN}/RRSwISC6to18E3r5_JSL.mpaso.hist.am.pointwiseStats.0001-0[123]-01.nc"))
    return load_stations(files, RRS_MESH)


def load_ssh_stations(files):
    """Station sea level straight from the pointwiseStats `ssh` field (slim station stream)."""
    t, eta = [], []
    gid = None
    for f in files:
        with xr.open_dataset(f, decode_times=False) as d:
            t.append(xtime_to_seconds(d.xtime.values.astype("S64")))
            eta.append(d.sshPointStats.values.astype(np.float64))
            gid = d.pointCellGlobalID.values - 1
    t = np.concatenate(t)
    eta = np.concatenate(eta)
    t, idx = np.unique(t, return_index=True)
    return t, eta[idx], gid


def load_icos():
    """R1's full record (205 days, same start date and forcing as the RRS run), every 30 min."""
    files = sorted(glob.glob(f"{ICOS_RUN}/IcoswISC30E3r5_JSL_R1.mpaso.hist.am.pointwiseStats.0001-0[1-7]-01.nc"))
    return load_ssh_stations(files)


def tpxo_at(lon, lat):
    """TPXO9 amplitude/phase for each constituent at the nearest TPXO ocean point."""
    out = {}
    tree = None
    for c in CONS:
        with xr.open_dataset(f"{TPXO_DIR}/h_{c.lower()}_tpxo9_atlas_30_v5.nc") as t:
            if tree is None:
                lon_z, lat_z = t.lon_z.values, t.lat_z.values
            re_, im_ = t.hRe.values, t.hIm.values
        if tree is None:
            ocean = ~((re_ == 0) & (im_ == 0))
            ix, iy = np.nonzero(ocean)
            xyz = lambda lo, la: np.c_[np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                                       np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))]
            tree = cKDTree(xyz(lon_z[ix], lat_z[iy]))
            dist, k = tree.query(xyz(lon, lat))
            sel = (ix[k], iy[k])
            dist_km = dist * 6371.0
        z = (re_[sel] + 1j * im_[sel]) / 1000.0
        out[c] = (np.abs(z), np.degrees(np.arctan2(-z.imag, z.real)) % 360.0)
    return out, dist_km


def predict(t, harm, nodal, i):
    eta = np.zeros_like(t)
    for c in CONS:
        w, f, u = nodal[c]
        A, G = harm[c][0][i], harm[c][1][i]
        eta += f * A * np.cos(w * t + u - np.radians(G))
    return eta - eta.mean()


def fit(t, y, nodal, cons=None, t_eval=None, eval_cons=None):
    """Least-squares fit of `cons` (default the five) plus a mean; returns amp, phase and the
    fitted curve. With t_eval/eval_cons the curve is the sum of only `eval_cons` (no mean)
    evaluated at t_eval, so a long record fitted with more constituents can be reduced to the
    tide of the constituents another run contains."""
    cons = cons or CONS
    cols = [np.ones_like(t)]
    for c in cons:
        w = nodal[c][0]
        cols += [np.cos(w * t), np.sin(w * t)]
    B = np.array(cols).T
    coef, *_ = np.linalg.lstsq(B, y, rcond=None)
    out = {}
    for j, c in enumerate(cons):
        a, b = coef[1 + 2 * j], coef[2 + 2 * j]
        w, f, u = nodal[c]
        out[c] = (np.hypot(a, b) / f, (np.degrees(np.arctan2(b, a) + u)) % 360.0)
    if t_eval is None:
        return out, B @ coef
    curve = np.zeros_like(t_eval)
    for j, c in enumerate(cons):
        if c in (eval_cons or cons):
            w = nodal[c][0]
            curve += coef[1 + 2 * j] * np.cos(w * t_eval) + coef[2 + 2 * j] * np.sin(w * t_eval)
    return out, curve


def cdiff(a1, g1, a2, g2):
    return abs(a1 * np.exp(1j * np.radians(g1)) - a2 * np.exp(1j * np.radians(g2)))


def main():
    os.makedirs(IMG, exist_ok=True)
    nodal = parse_log(OCN_LOG)
    rows = list(csv.DictReader(open(STNLIST)))
    names = [r["SITE NAME"] for r in rows]
    t, eta, gid = load_model()
    with xr.open_dataset(RRS_MESH, decode_times=False) as m:
        mlon = np.degrees(m.lonCell.values[gid]) % 360
        mlat = np.degrees(m.latCell.values[gid])
    slon = np.array([float(r["LONGITUDE"]) for r in rows]) % 360
    slat = np.array([float(r["LATITUDE"]) for r in rows])
    tp, tp_km = tpxo_at(mlon, mlat)
    t_ic, eta_full, igid = load_icos()
    nodal_ic = parse_log(ICOS_LOG)
    pos = np.searchsorted(t_ic, t)
    assert np.all(t_ic[np.clip(pos, 0, t_ic.size - 1)] == t), "Icos30 record does not cover the RRS hours"
    eta_ic = eta_full[pos]
    win = (t_ic / 86400.0 >= 20.0) & (t_ic / 86400.0 <= 203.0)   # R1 harmonic window, 183 d
    with xr.open_dataset(ICOS_MESH, decode_times=False) as m:
        ilon, ilat = np.degrees(m.lonCell.values[igid]) % 360, np.degrees(m.latCell.values[igid])
    xyz = lambda lo, la: np.c_[np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))]
    ic_km = 6371.0 * np.linalg.norm(xyz(ilon, ilat) - xyz(slon, slat), axis=1)
    days = t / 86400.0
    print(f"{eta.shape[1]} stations, {t.size} hourly samples, days {days[0]:.2f}-{days[-1]:.2f}")

    # statistics for all stations
    allstats = []
    for i in range(len(rows)):
        y = eta[:, i] - eta[:, i].mean()
        if not np.all(np.isfinite(y)):
            continue
        mh, mfit = fit(t, y, nodal)
        yi = eta_ic[:, i] - eta_ic[:, i].mean()
        # R1 forces 8 constituents, the RRS run 5. Fit all 8 over R1's 183-day window (where K2/S2 and
        # P1/K1 separate) and keep the five shared constituents, evaluated over the RRS days.
        ih, itide = fit(t_ic[win], eta_full[win, i] - eta_full[win, i].mean(), nodal_ic,
                        cons=CONS8, t_eval=t, eval_cons=CONS)
        ifit = itide + (yi - itide).mean()   # tide + mean of the rest, so y - ifit is the non-tidal part
        ref = predict(t, tp, nodal, i)
        tide = mfit - mfit.mean()
        allstats.append({
            "name": names[i], "lat": float(slat[i]), "lon": float(slon[i]),
            "tpxo_dist_km": float(tp_km[i]), "icos_dist_km": float(ic_km[i]),
            "rms_tide_rrs_vs_tpxo_cm": float(100 * np.sqrt(np.mean((tide - ref) ** 2))),
            "rms_tide_icos_vs_tpxo_cm": float(100 * np.sqrt(np.mean((itide - ref) ** 2))),
            "rms_nontidal_cm": float(100 * np.sqrt(np.mean((y - mfit) ** 2))),
            "rms_nontidal_icos_cm": float(100 * np.sqrt(np.mean((yi - itide - (yi - itide).mean()) ** 2))),
            "tpxo_range_cm": float(100 * (ref.max() - ref.min())),
            **{f"{c}_{k}": float(v) for c in CONS for k, v in
               (("amp_rrs", mh[c][0]), ("pha_rrs", mh[c][1]), ("amp_tpxo", tp[c][0][i]),
                ("pha_tpxo", tp[c][1][i]), ("amp_icos", ih[c][0]), ("pha_icos", ih[c][1]))},
        })
    by = {s["name"]: s for s in allstats}

    # per-station figures
    zoom = (days >= 45) & (days < 50)
    selected = []
    for name in STATIONS:
        i = names.index(name)
        s = by[name]
        y = eta[:, i] - eta[:, i].mean()
        _, mfit = fit(t, y, nodal)
        ref = predict(t, tp, nodal, i)
        ico = eta_ic[:, i] - eta_ic[:, i].mean()
        fig, ax = plt.subplots(3, 1, figsize=(10, 7.2), dpi=100,
                               gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
        ax[0].plot(days, ref, color=REF, lw=0.8, label="TPXO9 prediction")
        ax[0].plot(days, ico, color=LR, lw=0.7, alpha=0.8, label="Icos30 30 km (R1 output)")
        ax[0].plot(days, y, color=HR, lw=0.8, alpha=0.9, label="RRS 6–18 km (model output)")
        ax[0].set_xlim(days[0], days[-1])
        ax[0].set_title(f"{name.replace('_', ' ')}  ({slat[i]:.2f}°, {slon[i] - 360 * (slon[i] > 180):.2f}°)   "
                        f"RRS tide vs TPXO9 RMS {s['rms_tide_rrs_vs_tpxo_cm']:.1f} cm, "
                        f"Icos30 {s['rms_tide_icos_vs_tpxo_cm']:.1f} cm", fontsize=10)
        ax[0].legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
        ax[0].axvspan(45, 50, color="0.9", zorder=0)
        ax[1].plot(days[zoom], ref[zoom], color=REF, lw=1.6, label="TPXO9")
        ax[1].plot(days[zoom], y[zoom], color=HR, lw=1.3, label="RRS 6–18 km")
        ax[1].plot(days[zoom], ico[zoom], color=LR, lw=1.1, ls="--", label="Icos30 30 km")
        ax[1].set_xlim(45, 50)
        ax[1].legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
        ax[2].plot(days, y - ref, color="#1f77b4", lw=0.7, label="RRS − TPXO9")
        ax[2].plot(days, y - mfit, color="#2ca02c", lw=0.9, label="RRS non-tidal (minus own 5-constituent fit)")
        ax[2].axhline(0, color="0.6", lw=0.5)
        ax[2].set_xlim(days[0], days[-1])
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
               "frac_rrs_better": float(np.mean(rr < ii)), "days": [float(days[0]), float(days[-1])], "n_hours": int(t.size)}
    print("summary", summary)
    with open(os.path.join(REPO, "tools", "station_metrics.json"), "w") as fh:
        json.dump({"summary": summary, "selected": selected, "all": allstats}, fh, indent=1)


if __name__ == "__main__":
    main()
