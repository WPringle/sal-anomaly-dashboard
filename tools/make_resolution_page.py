#!/usr/bin/env python
"""Write the tables of resolution.html from tools/resolution_metrics.json.

Rewrites everything between the RESOLUTION-TABLES:BEGIN/END markers, so the
page stays consistent with tools/analyze_resolution.py instead of being
hand-edited.

    python tools/make_resolution_page.py

Plain python3; no special environment.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HTML = os.path.join(REPO, "resolution.html")
METRICS = os.path.join(HERE, "resolution_metrics.json")

BEGIN = "<!-- RESOLUTION-TABLES:BEGIN"
END = "<!-- RESOLUTION-TABLES:END -->"

CONS = ["M2", "S2", "N2", "K1", "O1"]
LR, HR = "IcoswISC30E3r5", "RRSwISC6to18E3r5"


def pct(new, old):
    return 100.0 * (new - old) / old


def delta_cell(new, old, lower_is_better=True, grp=False):
    d = pct(new, old)
    good = d < 0 if lower_is_better else d > 0
    cls = "better" if (abs(d) >= 5 and good) else "worse" if (abs(d) >= 5 and not good) else ""
    classes = " ".join(c for c in (cls, "grp" if grp else "") if c)
    attr = f' class="{classes}"' if classes else ""
    return f"<td{attr}>{d:+.0f}%</td>"


def bin_label(b, unit):
    lo, hi = b.split("-")
    if float(hi) >= 10000:
        return f"&ge; {lo} {unit}"
    return f"{lo}&ndash;{hi} {unit}"


def card(title, table, caption, figs=()):
    out = [
        '  <div class="card">',
        f"    <h2>{title}</h2>",
        '    <div class="table-wrap">',
        table,
        "    </div>",
        f'    <p class="caption">{caption}</p>',
    ]
    if figs:
        out.append('    <div class="fig-row" style="margin-top:1rem;">')
        for src, alt in figs:
            out.append(f'      <figure><img src="{src}" alt="{alt}"></figure>')
        out.append("    </div>")
    out.append("  </div>")
    return "\n".join(out)


def work_table(m):
    rows = []
    for c in CONS:
        w = m["work_TW"][c]
        t, lr, hr = w["TPXO9"], w[LR], w[HR]
        # closeness to TPXO9: better if |HR - T| < |LR - T|
        closer = abs(hr - t) < abs(lr - t)
        cls = "better" if closer and abs(abs(hr - t) - abs(lr - t)) / t > 0.02 else (
            "worse" if not closer and abs(abs(hr - t) - abs(lr - t)) / t > 0.02 else "")
        rows.append(
            f"          <tr><td>{c}</td><td>{t:.3f}</td>"
            f'<td class="grp">{lr:.3f}</td><td>{pct(lr, t):+.0f}%</td>'
            f'<td class="grp{" " + cls if cls else ""}">{hr:.3f}</td><td>{pct(hr, t):+.0f}%</td></tr>'
        )
    return "\n".join([
        '      <table class="res-table">',
        "        <thead><tr><th>Con</th><th>TPXO9 [TW]</th>",
        '          <th class="grp lr">Icos30 [TW]</th><th>vs TPXO9</th>',
        '          <th class="grp hr">RRS 6&ndash;18 [TW]</th><th>vs TPXO9</th></tr></thead>',
        "        <tbody>",
        *rows,
        "        </tbody>",
        "      </table>",
    ])


def bins_table(m, key, unit):
    bins = list(m[key]["M2"])
    head = ['        <thead><tr><th rowspan="2">Con</th>']
    for b in bins:
        frac = 100 * m[key]["M2"][b]["area_frac"]
        head.append(f'<th class="grp" colspan="3">{bin_label(b, unit)}<br><span class="sub">{frac:.0f}% of area</span></th>')
    head.append("</tr><tr>")
    for _ in bins:
        head.append('<th class="grp lr">LR</th><th class="hr">HR</th><th>&Delta;</th>')
    head.append("</tr></thead>")
    rows = []
    for c in CONS:
        cells = [f"          <tr><td>{c}</td>"]
        for b in bins:
            v = m[key][c][b]
            cells.append(f'<td class="grp">{v[LR]:.2f}</td><td>{v[HR]:.2f}</td>')
            cells.append(delta_cell(v[HR], v[LR]))
        cells.append("</tr>")
        rows.append("".join(cells))
    return "\n".join(['      <table class="res-table">', "".join(head), "        <tbody>", *rows,
                      "        </tbody>", "      </table>"])


def filter_table(m):
    rows = []
    for c in CONS:
        f = m["filter"][c]
        lr_lp = f[LR]["lowpass_rmse_vs_tpxo_cm"]
        hr_lp = f[HR]["lowpass_rmse_vs_tpxo_cm"]
        rows.append(
            f"          <tr><td>{c}</td>"
            f'<td class="grp">{lr_lp:.2f}</td><td>{hr_lp:.2f}</td>{delta_cell(hr_lp, lr_lp)}'
            f'<td class="grp">{f["TPXO9"]["highpass_rms_cm"]:.2f}</td><td>{f[LR]["highpass_rms_cm"]:.2f}</td>'
            f'<td>{f[HR]["highpass_rms_cm"]:.2f}</td><td class="grp">{f[HR]["highpass_corr_with_tpxo"]:.2f}</td></tr>'
        )
    return "\n".join([
        '      <table class="res-table">',
        '        <thead><tr><th rowspan="2">Con</th>'
        '<th class="grp" colspan="3">Large scale (&lambda; &gt; 300 km): RMSE vs TPXO9 [cm]</th>'
        '<th class="grp" colspan="3">Small scale (&lambda; &lt; 300 km): RMS [cm]</th>'
        '<th class="grp">RRS small scale</th></tr>',
        '        <tr><th class="grp lr">LR</th><th class="hr">HR</th><th>&Delta;</th>'
        '<th class="grp">TPXO9</th><th class="lr">LR</th><th class="hr">HR</th>'
        '<th class="grp">corr. w/ TPXO9</th></tr></thead>',
        "        <tbody>",
        *rows,
        "        </tbody>",
        "      </table>",
    ])


def main():
    with open(METRICS) as fh:
        m = json.load(fh)

    blocks = [
        card(
            "Global tidal dissipation",
            work_table(m),
            "Work done by the tidal force, W = &frac12;&rho;g&omega;(1+k&minus;h) &int; E A sin(G &minus; G<sub>eq</sub>) dA, "
            "which in a periodic steady state equals the global dissipation and needs only the elevation harmonics "
            "(A, G) and the equilibrium tide (E, G<sub>eq</sub> = &minus;n&lambda;). Self-attraction and loading are left out "
            "(no net work under the scalar approximation; a few percent in full). TPXO9 is sampled onto the "
            "Icos30 cells; sampled onto the RRS cells it gives the same totals to 0.001 TW, so the differences are the "
            "models, not the meshes. Green/red: the 6&ndash;18 km run is closer to/further from TPXO9 than the 30 km run "
            "by more than 2%. This is where energy enters, not where it is dissipated &mdash; nearly all of it enters "
            "over deep water on both meshes. Where it is dissipated needs the transport harmonics of the new runs: "
            "see the dissipation-vs-depth card below.",
            [("img/analysis/work_TW.png", "global tidal work")],
        ),
        card(
            "Error vs depth",
            bins_table(m, "depth_bins", "m"),
            "Area-weighted complex RMSE vs TPXO9 in cm, by model depth, on the common IcoswISC30E3r5 cells "
            "(the RRS run resampled by nearest neighbour), depth &gt; 20 m. LR = Icos30, HR = RRS 6&ndash;18 km; "
            "&Delta; is the change from LR to HR, coloured when larger than 5%.",
            [("img/analysis/M2_rmse_by_depth.png", "M2 RMSE by depth")],
        ),
        card(
            "Error vs distance to coast",
            bins_table(m, "dist_bins", "km"),
            "As above, binned by great-circle distance from the nearest mesh boundary (coastline or ice-shelf front) "
            "of the Icos30 mesh.",
            [("img/analysis/M2_rmse_by_dist.png", "M2 RMSE by distance to coast")],
        ),
        card(
            "Large-scale vs small-scale tide (deep ocean)",
            filter_table(m),
            "Deep ocean only (depth &ge; 1000 m, |lat| &lt; 66&deg;). The complex SSH of each field is bin-averaged onto a "
            "1/8&deg; grid and split with a spherical-Gaussian low-pass (&sigma; = 56 km, half-power wavelength 300 km). "
            "The large-scale part is compared with TPXO9 filtered the same way; the small-scale part is the "
            "residual, and holds the mode-1 internal tide. TPXO9 contains little internal tide, so its small scales "
            "are not a target; the correlation shows how much of the RRS small-scale signal is shared with it. The "
            "Icos30 small-scale signal also shows internal-tide beams from the main generation sites (see the maps), "
            "but weaker and shorter-reaching than on the 6&ndash;18 km mesh, which at ~30 km (5 cells per mode-1 M2 "
            "wavelength) it only marginally resolves. "
            "Evaluated only where all three fields have data on the 1/8&deg; grid.",
        ),
    ]

    with open(HTML, encoding="utf-8") as fh:
        html = fh.read()
    start = html.index("-->", html.index(BEGIN)) + len("-->")
    end = html.index(END)
    html = html[:start] + "\n" + "\n\n".join(blocks) + "\n  " + html[end:]
    with open(HTML, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {len(blocks)} table cards into resolution.html")


if __name__ == "__main__":
    main()
