#!/usr/bin/env python
"""TPXO9-atlas tidal energy budget and dissipation by depth (benchmark for the
model energy budgets from tools/energy_budget.py).

Following Egbert & Ray (2001), per constituent on TPXO9's native 1/30 degree
Arakawa C grid (z at cell centres, U on west faces, V on south faces):

    P   = rho g <U eta>                              energy flux [W/m]
    W   = rho g <U . grad(eta_F)>                    work by the tidal force
    D   = W - div P                                  dissipation

with U the volume transport (TPXO9 u/v files) and <XY> = 1/2 Re(X conj Y) for
complex amplitudes in TPXO's convention (h = A exp(-iG)). The forcing is the
equilibrium tide with the body-tide factor plus self-attraction and loading in
the scalar approximation, eta_F = (1+k-h) eta_eq + beta eta. By continuity
(div U = -d eta/dt, and <eta d eta/dt> = 0) the SAL part of the work is exactly
beta div P, so

    D = W_eq - (1 - beta) div P.

beta only redistributes energy (div P integrates to zero), so global totals do
not depend on it. The equilibrium tide is E cos^2(lat) (semidiurnal) or
E sin(2 lat) (diurnal) with Greenwich phase G_eq = -n lon, the convention that
reproduces TPXO9's published work in tools/analyze_resolution.py.

Checks printed per constituent: global int div P ~ 0, and global W from the
transports against the SSH-only estimate 1/2 rho g w (1+k-h) int E A sin(G - G_eq).

Depth for the bins is -bathymetry from BedMachineAntarctica-v2 + GEBCO 2022 at
0.05 degree (nearest point), i.e. seafloor depth, as bottomDepth in the models.

    python tools/tpxo_dissipation.py      # writes tools/tpxo_dissipation.json
"""

import json
import os

import numpy as np
import xarray as xr

TPXO = "/pscratch/sd/w/wpringle/tpxo9-atlas"
BATHY = ("/global/cfs/cdirs/e3sm/mpas_standalonedata/mpas-ocean/bathymetry_database/"
         "BedMachineAntarctica_v2_and_GEBCO_2022_0.05_degree_20220729.nc")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "tools", "tpxo_dissipation.json")

RHO, G, R = 1025.0, 9.81, 6371.0e3
BETA = 0.09        # scalar SAL, as config_self_attraction_and_loading_beta
BIN = 100.0        # m, equal-width depth bins (Pringle et al. 2018, Fig. 11)

# Cartwright-Tayler equilibrium amplitude [m], species, frequency [rad/s], 1+k-h
EQ = {
    "M2": (0.242334, 2, 1.405189e-4, 0.693),
    "S2": (0.112743, 2, 1.454441e-4, 0.693),
    "N2": (0.046397, 2, 1.378797e-4, 0.693),
    "K2": (0.030684, 2, 1.458423e-4, 0.693),
    "K1": (0.141565, 1, 7.292117e-5, 0.736),
    "O1": (0.100661, 1, 6.759774e-5, 0.695),
    "P1": (0.046848, 1, 7.252295e-5, 0.706),
    "Q1": (0.019273, 1, 6.495854e-5, 0.695),
}


def read(kind, c, re, im, scale):
    with xr.open_dataset(f"{TPXO}/{kind}_{c.lower()}_tpxo9_atlas_30_v5.nc") as d:
        z = (d[re].values.astype(np.float32) + 1j * d[im].values.astype(np.float32)) * np.float32(scale)
        coords = {k: d[k].values for k in d.coords} | {k: d[k].values for k in d.data_vars if k.startswith(("lon", "lat"))}
    return z.astype(np.complex64), coords   # (nx, ny)


def mean_prod(a, b):
    return 0.5 * np.real(a * np.conj(b))


def main():
    # grid: z(i,j) at (lon_z[i], lat_z[j]); U(i,j) on the west face, V(i,j) on the south face
    with xr.open_dataset(f"{TPXO}/h_m2_tpxo9_atlas_30_v5.nc") as d:
        lon = d.lon_z.values
        lat = d.lat_z.values
    with xr.open_dataset(f"{TPXO}/u_m2_tpxo9_atlas_30_v5.nc") as d:
        lat_v = d.lat_v.values
    dlam = np.radians(lon[1] - lon[0])
    dphi = np.radians(lat[1] - lat[0])
    cz = np.cos(np.radians(lat))[None, :].astype(np.float64)
    cv = np.cos(np.radians(lat_v))[None, :].astype(np.float64)
    area = (R ** 2 * cz * dlam * dphi) * np.ones((lon.size, 1))
    LON, LAT = np.radians(lon)[:, None], np.radians(lat)[None, :]

    with xr.open_dataset(BATHY) as b:
        blat, blon = b.lat.values, b.lon.values
        iy = np.clip(np.round((lat - blat[0]) / (blat[1] - blat[0])).astype(int), 0, blat.size - 1)
        lon180 = np.where(lon > 180, lon - 360, lon)
        ix = np.clip(np.round((lon180 - blon[0]) / (blon[1] - blon[0])).astype(int), 0, blon.size - 1)
        depth = -b.bathymetry.values[np.ix_(iy, ix)].T          # (nx, ny)

    res = {"source": "TPXO9-atlas v5, 1/30 deg", "beta": BETA, "bin_m": BIN, "constituents": {}}
    edges = None
    for c, (E0, n, om, love) in EQ.items():
        h, _ = read("h", c, "hRe", "hIm", 1e-3)                # m
        uu, _ = read("u", c, "uRe", "uIm", 1e-4)               # m^2/s
        vv, _ = read("u", c, "vRe", "vIm", 1e-4)
        ocean = h != 0

        # equilibrium forcing height, complex amplitude in TPXO's convention (G_eq = -n lon)
        Elat = E0 * (np.cos(LAT) ** 2 if n == 2 else np.sin(2 * LAT))
        hF = (love * Elat * np.exp(1j * n * LON)).astype(np.complex64)

        # values on faces
        h_u = 0.5 * (h + np.roll(h, 1, axis=0))
        h_v = 0.5 * (h + np.roll(h, 1, axis=1)); h_v[:, 0] = h[:, 0]
        dFx = (hF - np.roll(hF, 1, axis=0)) / (R * cz * dlam)
        dFy = (hF - np.roll(hF, 1, axis=1)) / (R * dphi); dFy[:, 0] = 0
        Pu = RHO * G * mean_prod(uu, h_u)                       # W/m, on west faces
        Pv = RHO * G * mean_prod(vv, h_v)                       # on south faces
        Wu = RHO * G * mean_prod(uu, dFx)                       # W/m^2, on faces
        Wv = RHO * G * mean_prod(vv, dFy)
        del h_u, h_v, dFx, dFy

        divP = ((np.roll(Pu, -1, axis=0) - Pu) / (R * cz * dlam)
                + (np.roll(Pv * cv, -1, axis=1) - Pv * cv) / (R * cz * dphi))
        divP[:, -1] = 0
        W = 0.5 * (Wu + np.roll(Wu, -1, axis=0)) + 0.5 * (Wv + np.roll(Wv, -1, axis=1))
        D = W - (1.0 - BETA) * divP
        del Pu, Pv, Wu, Wv

        # SSH-only global work for comparison
        A, Gp = np.abs(h), np.angle(h)            # h = A exp(-iG)  ->  -G = angle
        Geq = -n * LON
        W_ssh = 0.5 * RHO * G * om * love * Elat * A * np.sin(-Gp - Geq)

        tw = lambda f, m: float(np.sum((f * area)[m]) / 1e12)
        wet = ocean & np.isfinite(depth)
        shelf, deep = wet & (depth < 1000), wet & (depth >= 1000)
        if edges is None:
            edges = np.arange(0, np.nanmax(depth[wet]) + BIN, BIN)
            res["edges_m"] = edges.tolist()
        which = np.clip(np.digitize(np.where(wet, depth, 0), edges) - 1, 0, edges.size - 2)
        binned = lambda f: (np.bincount(which[wet], (f * area)[wet], edges.size - 1) / 1e9).tolist()
        r = {
            "W_TW": tw(W, ocean), "W_ssh_TW": tw(W_ssh, ocean), "divP_TW": tw(divP, ocean),
            "D_TW": tw(D, ocean), "D_shelf_lt1000m_TW": tw(D, shelf), "D_deep_ge1000m_TW": tw(D, deep),
            "D_GW_per_bin": binned(D),
        }
        res["constituents"][c] = r
        print(f"{c}: W {r['W_TW']:.3f} TW (from SSH {r['W_ssh_TW']:.3f})  int divP {r['divP_TW']:+.4f}  "
              f"D shelf {r['D_shelf_lt1000m_TW']:.3f} / deep {r['D_deep_ge1000m_TW']:.3f} TW", flush=True)
        del h, uu, vv, hF, divP, W, D, W_ssh

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
