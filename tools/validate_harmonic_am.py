#!/usr/bin/env python
"""Check the harmonicAnalysis AM (incl. energy-budget fields) against an
offline least-squares fit of hourly snapshots over the same window.

    python tools/validate_harmonic_am.py RUNDIR CASENAME [--start 10 --dur 30]

Reads RUNDIR/CASENAME.mpaso.hist.tideValidation.*.nc (hourly ssh,
normalBarotropicVelocity, tidalPotentialEta, pgf_sal), the AM output
CASENAME.mpaso.hist.am.harmonicAnalysis.*.nc, and the constituent frequencies
and nodal factors the AM printed to ocn.log. The offline fit uses the same
basis (cos/sin of w*t, t = daysSinceStartOfSim*86400, no mean term) and the
same nodal corrections, so differences come only from sampling (30 min in the
AM, hourly here). Reports area/length-weighted relative complex differences.
"""

import argparse
import glob
import re
import sys

import numpy as np
import xarray as xr

CONS = ["M2", "S2", "N2", "K2", "K1", "O1", "Q1", "P1"]


def parse_log(rundir):
    log = sorted(glob.glob(f"{rundir}/ocn.log.*"))[-1]
    if log.endswith(".gz"):
        import gzip
        txt = gzip.open(log, "rt").read()
    else:
        txt = open(log).read()
    out = {}
    for m in re.finditer(r"Constituent (\w+)\s+Frequency\s+(\S+).*?NodalAmplitude\s+(\S+).*?NodalPhase\s+(\S+)", txt, re.S):
        c = m.group(1)
        if c not in out:
            out[c] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def fit(t, Y, freqs):
    """Least squares Y(t, n) ~ sum_k a_k cos(w_k t) + b_k sin(w_k t)."""
    B = np.concatenate([[np.cos(w * t), np.sin(w * t)] for w in freqs]).T  # (nt, 2K)
    coef, *_ = np.linalg.lstsq(B, Y, rcond=None)
    return coef  # (2K, n)


def to_amp_phase(coef, k, namp, npha):
    a, b = coef[2 * k], coef[2 * k + 1]
    amp = np.hypot(a, b) / namp
    pha = (np.degrees(np.arctan2(b, a) + npha)) % 360
    return amp, pha


def rel_cdiff(a1, p1, a2, p2, w):
    z1 = a1 * np.exp(1j * np.radians(p1))
    z2 = a2 * np.exp(1j * np.radians(p2))
    return float(np.sqrt(np.sum(w * np.abs(z1 - z2) ** 2) / np.sum(w * np.abs(z2) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("case")
    ap.add_argument("--start", type=float, default=10.0)
    ap.add_argument("--dur", type=float, default=30.0)
    a = ap.parse_args()

    nodal = parse_log(a.rundir)
    files = sorted(glob.glob(f"{a.rundir}/{a.case}.mpaso.hist.tideValidation.*.nc"))
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="Time", decode_times=False)
    days = ds.daysSinceStartOfSim.values
    sel = (days >= a.start) & (days <= a.start + a.dur)
    t = days[sel] * 86400.0
    print(f"{sel.sum()} hourly samples, days {days[sel][0]:.2f}-{days[sel][-1]:.2f}")

    am = xr.open_dataset(sorted(glob.glob(f"{a.rundir}/{a.case}.mpaso.hist.am.harmonicAnalysis.*.nc"))[-1], decode_times=False)
    cons = [c for c in CONS if c in nodal and float(np.abs(am[f"{c}Amplitude"]).max()) > 0]
    freqs = [nodal[c][0] for c in cons]
    mesh = xr.open_dataset(sorted(glob.glob(f"{a.rundir}/{a.case}.mpaso.rst.*.nc"))[0], decode_times=False)
    area = mesh.areaCell.values
    elen = (mesh.dcEdge * mesh.dvEdge).values

    fields = [
        ("ssh", ds.ssh, None, area),
        ("barotropic velocity", ds.normalBarotropicVelocity, "barotropicVelocity", elen),
        ("forcing height", ds.tidalPotentialEta + ds.pgf_sal, "tidalForcing", area),
    ]
    ok = True
    for name, var, amname, w in fields:
        Y = var.values[sel].astype(np.float64)
        if name == "ssh":
            Y = Y - var.values[0]  # the AM subtracts the initial SSH
        elif name == "forcing height":
            Y = Y - Y[0]           # the AM subtracts the first in-window sample
        coef = fit(t, Y, freqs)
        for k, c in enumerate(cons):
            ao, po = to_amp_phase(coef, k, nodal[c][1], nodal[c][2])
            if amname is None:
                aa, pa = am[f"{c}Amplitude"].values[0], am[f"{c}Phase"].values[0]
            else:
                aa = np.squeeze(am[f"{amname}Amplitude"].values)[:, k]
                pa = np.squeeze(am[f"{amname}Phase"].values)[:, k]
            m = np.isfinite(ao) & np.isfinite(aa) & (aa > 0)
            r = rel_cdiff(aa[m], pa[m], ao[m], po[m], w[m])
            flag = "ok" if r < 0.02 else "CHECK"
            ok &= r < 0.02
            print(f"  {name:20s} {c}: relative complex difference AM vs offline {100*r:6.3f}%  [{flag}]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
