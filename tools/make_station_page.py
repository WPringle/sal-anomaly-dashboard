#!/usr/bin/env python
"""Write stations.html from tools/station_metrics.json (made by make_station_plots.py)."""

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(os.path.join(REPO, "tools", "station_metrics.json")))
S, SEL = M["summary"], M["selected"]
A = {x["name"]: x for x in M["all"]}


def PD(name, run):
    return (A[name][f"M2_pha_{run}"] - A[name]["M2_pha_tpxo"] + 180.0) % 360.0 - 180.0


def pdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def cls(rrs, icos):
    if rrs < icos * 0.9:
        return ' class="better"'
    if rrs > icos * 1.1:
        return ' class="worse"'
    return ""


rows = []
for s in SEL:
    rows.append(
        f'<tr><td>{s["name"].replace("_", " ")}</td>'
        f'<td>{s["tpxo_range_cm"] / 100:.1f}</td>'
        f'<td class="grp"{cls(s["rms_tide_rrs_vs_tpxo_cm"], s["rms_tide_icos_vs_tpxo_cm"])}>{s["rms_tide_rrs_vs_tpxo_cm"]:.1f}</td>'
        f'<td>{s["rms_tide_icos_vs_tpxo_cm"]:.1f}</td>'
        f'<td class="grp">{100 * s["M2_amp_tpxo"]:.0f}</td>'
        f'<td>{100 * s["M2_amp_rrs"]:.0f}</td><td>{100 * s["M2_amp_icos"]:.0f}</td>'
        f'<td class="grp">{pdiff(s["M2_pha_rrs"], s["M2_pha_tpxo"]):+.0f}</td>'
        f'<td>{pdiff(s["M2_pha_icos"], s["M2_pha_tpxo"]):+.0f}</td>'
        f'<td class="grp">{s["rms_nontidal_cm"]:.1f}</td></tr>'
    )

buttons = "\n".join(
    f'      <button class="btn{" active" if k == 0 else ""}" data-png="{s["png"]}">{s["name"].replace("_", " ")}</button>'
    for k, s in enumerate(SEL)
)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MPAS-Ocean Tides &mdash; Tide Gauge Time Series</title>
<link rel="stylesheet" href="css/style.css">
<style>
  .table-wrap {{ overflow-x: auto; }}
  .res-table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  .res-table th, .res-table td {{
    padding: 0.38rem 0.6rem; text-align: right;
    border-bottom: 1px solid var(--border); white-space: nowrap;
  }}
  .res-table th {{ color: var(--text-muted); font-weight: 500; }}
  .res-table th:first-child, .res-table td:first-child {{ text-align: left; font-weight: 600; }}
  .res-table tr:last-child td {{ border-bottom: none; }}
  .res-table .grp {{ border-left: 2px solid var(--border); }}
  .better {{ color: #198754; font-weight: 600; }}
  .worse  {{ color: #dc3545; font-weight: 600; }}
  .lr {{ color: #8c564b; }} .hr {{ color: #ff7f0e; }}
  .caption {{ font-size: 0.82rem; color: var(--text-muted); margin-top: 0.75rem; line-height: 1.5; }}
  .findings {{ margin: 0.5rem 0 0 1.2rem; font-size: 0.92rem; line-height: 1.6; }}
  .findings li {{ margin-bottom: 0.35rem; }}
  figure {{ margin: 0; }}
  figure img, .plot-display img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  .nav-row {{ display: flex; gap: 0.4rem; flex-wrap: wrap; margin-bottom: 1rem; }}
  .btn {{
    padding: 0.28rem 0.75rem; font-size: 0.84rem; cursor: pointer;
    border: 1px solid var(--border); border-radius: 4px;
    background: var(--bg); color: var(--text-muted);
  }}
  .btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .plot-display {{
    background: var(--card-bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 1rem; text-align: center; min-height: 400px;
    display: flex; align-items: center; justify-content: center;
  }}
</style>
</head>
<body>

<header>
  <h1>MPAS-Ocean <span>3D Baroclinic Tidal Validation</span></h1>
  <nav>
    <a href="index.html">About</a>
    <a href="tpxo.html">TPXO9 Validation</a>
    <a href="resolution.html">Resolution Analysis</a>
    <a href="stations.html" class="active">Tide Gauges</a>
  </nav>
</header>

<div class="container">

  <div class="card">
    <h2>Sea level at tide gauges</h2>
    <p>
      The 205-day cold-start runs of the resolution study, <span class="hr"><b>R2, RRSwISC6to18E3r5</b></span> (6&ndash;18 km) and
      <span class="lr"><b>R1, IcoswISC30E3r5</b></span> (30 km), write sea level at the {S["n"]} SurgeMIP/GESLA gauge locations,
      every 6 minutes (R2) and every 30 minutes (R1), at the cell nearest each gauge. Both have the same forcing and start date and force all
      eight constituents (M2, S2, N2, K2, K1, O1, P1, Q1). The tide at each gauge is a least-squares fit of those eight over model days
      {S["window_days"][0]:.0f}&ndash;{S["window_days"][1]:.0f} (183 days, long enough to separate K2 from S2 and P1 from K1), using the model&rsquo;s own
      frequencies, nodal factors and phase convention. It is compared with the <b>TPXO9-atlas prediction</b> of the same eight at the nearest
      TPXO9 ocean point, so the curves line up exactly when the model&rsquo;s tides do. RMS values compare the fitted tide with that
      prediction over the same days; the model&rsquo;s own output also contains the non-tidal signal.
    </p>
    <ul class="findings">
      <li><b>The 6&ndash;18 km mesh is closer to TPXO9 at {100 * S["frac_rrs_better"]:.0f}% of the gauges</b>: median
        tidal RMS difference {S["median_rms_rrs_cm"]:.1f} cm against {S["median_rms_icos_cm"]:.1f} cm for the 30 km mesh.</li>
      <li><b>The biggest gains are where the coast shapes the tide.</b> At Anchorage (Cook Inlet) the 30 km mesh has an M2 amplitude of
        {100 * A["Anchorage"]["M2_amp_icos"]:.0f} cm and is about 160&deg; out of phase; the 6&ndash;18 km mesh gets {100 * A["Anchorage"]["M2_amp_rrs"]:.0f} cm against TPXO9&rsquo;s
        {100 * A["Anchorage"]["M2_amp_tpxo"]:.0f} cm (RMS {A["Anchorage"]["rms_tide_rrs_vs_tpxo_cm"]:.0f} vs {A["Anchorage"]["rms_tide_icos_vs_tpxo_cm"]:.0f} cm). Brest, Hong Kong, Mombasa and the
        Gulf of St Lawrence and Alaska gauges improve similarly.</li>
      <li><b>The macrotidal basins are not fixed, and some get worse</b>, all resonant basins that neither mesh fully resolves. At Saint-Malo the
        6&ndash;18 km run overshoots M2 ({A["Saint_Malo"]["M2_amp_rrs"]:.2f} m against TPXO9&rsquo;s {A["Saint_Malo"]["M2_amp_tpxo"]:.2f} m; the 30 km run has {A["Saint_Malo"]["M2_amp_icos"]:.2f} m); at Darwin it is low and
        {PD("Darwin", "rrs"):.0f}&deg; late (30 km: {PD("Darwin", "icos"):.0f}&deg;). At Puerto Montt (Gulf of Ancud) both meshes roughly double the M2 amplitude
        ({A["Puerto_Montt"]["M2_amp_rrs"]:.1f} and {A["Puerto_Montt"]["M2_amp_icos"]:.1f} m against {A["Puerto_Montt"]["M2_amp_tpxo"]:.1f} m).</li>
      <li>The model curve also carries the <b>non-tidal signal</b> from the JRA atmospheric forcing (surges, e.g. Brest around days 41 and 86)
        and the model&rsquo;s own drift, shown in green in each figure.</li>
    </ul>
  </div>

  <div class="card">
    <h2>All gauges</h2>
    <figure><img src="img/stations/station_map.png" alt="map of RMS difference RRS minus Icos30"></figure>
    <p class="caption">Difference between the two meshes&rsquo; tidal RMS error against TPXO9 at each gauge
      (fitted eight-constituent tides, days {S["window_days"][0]:.0f}&ndash;{S["window_days"][1]:.0f}). Blue: the 6&ndash;18 km mesh is closer.
      Circled: the gauges plotted below.</p>
  </div>

  <div class="card">
    <h2>Selected gauges</h2>
    <div class="nav-row" id="stn-nav">
{buttons}
    </div>
    <div class="plot-display"><img id="stn-img" src="{SEL[0]["png"]}" alt="gauge time series"></div>
    <p class="caption">Top: model sea level (RRS orange, Icos30 brown) and the TPXO9 prediction (black) over days 20&ndash;205; the grey band
      is enlarged in the middle panel (RRS every 6 minutes, Icos30 every 30). Bottom: RRS minus TPXO9 (blue) and the
      model&rsquo;s non-tidal residual, i.e. its output minus its own eight-constituent fit (green). RMS values in the title compare fitted tides
      with TPXO9 over days {S["window_days"][0]:.0f}&ndash;{S["window_days"][1]:.0f}.</p>
  </div>

  <div class="card">
    <h2>Gauge statistics</h2>
    <div class="table-wrap">
      <table class="res-table">
        <thead><tr><th>Gauge</th><th>TPXO9 range [m]</th>
          <th class="grp hr">RMS RRS [cm]</th><th class="lr">RMS Icos30 [cm]</th>
          <th class="grp">M2 amp TPXO9 [cm]</th><th class="hr">RRS</th><th class="lr">Icos30</th>
          <th class="grp hr">M2 &Delta;G RRS [&deg;]</th><th class="lr">Icos30</th>
          <th class="grp">non-tidal RMS [cm]</th></tr></thead>
        <tbody>
          {chr(10).join("          " + r for r in rows).strip()}
        </tbody>
      </table>
    </div>
    <p class="caption">RMS: fitted eight-constituent tide minus the TPXO9 prediction over days {S["window_days"][0]:.0f}&ndash;{S["window_days"][1]:.0f}. M2 amplitude
      and phase-lag difference from TPXO9 (positive = model late), from the same fits for both runs. Green/red: RRS more than 10% better/worse than
      Icos30. Generated by <code>tools/make_station_plots.py</code> and <code>tools/make_station_page.py</code>
      (all {S["n"]} gauges in <code>tools/station_metrics.json</code>).</p>
  </div>

</div>

<script>
  document.querySelectorAll('#stn-nav .btn').forEach(function (b) {{
    b.addEventListener('click', function () {{
      document.querySelectorAll('#stn-nav .btn').forEach(function (x) {{ x.classList.remove('active'); }});
      b.classList.add('active');
      document.getElementById('stn-img').src = b.getAttribute('data-png');
    }});
  }});
</script>

</body>
</html>
"""
open(os.path.join(REPO, "stations.html"), "w").write(html)
print("wrote stations.html")
