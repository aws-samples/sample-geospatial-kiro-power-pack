# Denver Vegetation Monitor — capstone starter

A minimal, dependency-free web dashboard (Leaflet) that visualizes the H3 NDVI
heatmap and vegetation-loss alerts produced by the ETL lab (Lab 14). Use it as
the starting point for the capstone (Labs 13-15) and extend it with Kiro.

## Run it

Serve the `09-capstone-app/` folder (the parent of this one) with any static
server, so the page can reach the data in `../sample_data/`. For example, from
the repository root:

```sh
cd workshop/exercises/09-capstone-app
python -m http.server --bind 127.0.0.1 8080
```

`--bind 127.0.0.1` keeps the folder off the network: only this machine can
reach the server.

Then browse to `http://localhost:8080/app_template/`. The map centers on Denver
and loads the two GeoJSON layers. Any free port works in place of 8080.

## Data

By default the app reads the sample data in `../sample_data/`:

- `ndvi_heatmap.geojson` — H3 cells colored by mean NDVI (green = healthy,
  red = sparse/urban, purple = alert)
- `alerts.geojson` — cells flagged for vegetation loss

When you run the ETL lab, replace these with the files you export so the
dashboard shows your own results. The data paths are set at the top of the
`<script>` block in `index.html` (the `DATA` object).

## Extend it (Lab 15)

Ideas to try with Kiro:

- Add a month slider driven by `../sample_data/time_series.json`
- Add a layer toggle for heatmap vs. alerts
- Color alerts by magnitude
- Add a legend entry for the alert count per month

Ask Kiro in natural language (for example: "Add a time slider to index.html that
filters the heatmap features by the `month` property"), and it will edit the file
for you.
