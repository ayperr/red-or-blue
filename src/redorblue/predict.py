"""Demo: forecast a new midterm Senate election county by county and build the
election desk's 50-county watchlist.

    python -m redorblue.predict --input data/processed/features_2026.csv --states TX GA NC
    python -m redorblue.predict --input my_counties.csv --method model --top 25

Input: one row per county with the columns listed in REQUIRED (see README,
"Demo input schema"). If the file also has the actual result (`share`), the
forecast is scored against it.

Method (default "b2"): the evidence-backed system after the 2026 test is the
uniform midterm-swing rule; "model" runs the frozen LightGBM for comparison.

--state-estimates FILE anchors each state's forecasts to the desk's statewide estimate
(a CSV with columns state_po, dem_share: the statewide Democratic two-party share, e.g. a
polling average). This is the recommended configuration: uniform swing anchored to a
statewide estimate. Counties are weighted by their last presidential vote.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .models import predict_share

REQUIRED = ["county_fips", "county_name", "state_po", "year", "sign", "pres_prev"]


def load_bundle():
    with open(C.MODELS / "final_model.pkl", "rb") as f:
        return pickle.load(f)


def forecast(df: pd.DataFrame, method: str, b: dict, state_est: dict | None = None) -> pd.DataFrame:
    if method == "model":
        yhat = predict_share(b["model"], df)
        resid, q = b["resid"], b["q80"]
    else:
        yhat = np.clip(df.pres_prev + df.sign * b["b2_mean_outparty_swing"], 0.001, 0.999).to_numpy()
        resid, q = b["b2_resid"], b["b2_q80"]
    if state_est:
        yhat = M.anchor_to_states(df, yhat, state_est)
        # once the state level is set by the estimate, only within-state error remains
        resid, q = ((b["model_resid_within"], b["model_q80_within"]) if method == "model"
                    else (b["b2_resid_within"], b["b2_q80_within"]))
    p_ev = M.event_probability(df, yhat, resid, b["tau"])
    feats = b["features"]
    lo, hi = pd.Series(b["feature_p01"]), pd.Series(b["feature_p99"])
    # the feature-range caution only matters for the model; B2 uses pres_prev alone
    ood = (((df[feats] < lo[feats]) | (df[feats] > hi[feats])).any(axis=1) if method == "model"
           else pd.Series(False, index=df.index))
    out = pd.DataFrame({
        "county_fips": df.county_fips, "county": df.county_name, "state": df.state_po,
        "last_pres_dem_share": df.pres_prev.round(4),
        "forecast_dem_share": np.round(yhat, 4),
        "forecast_margin_pts": np.round(200 * yhat - 100, 1),
        "interval80_low": np.round(np.clip(yhat - q, 0, 1), 4),
        "interval80_high": np.round(np.clip(yhat + q, 0, 1), 4),
        "p_flip_or_large_swing": np.round(p_ev, 3),
        "use_caution": np.where(df.log_pres_votes < np.log(2000), "small county (<2,000 votes); ", "")
        + np.where(ood, "features outside training range; ", ""),
    })
    out["rank"] = out.p_flip_or_large_swing.rank(ascending=False, method="first").astype(int)
    return out.sort_values("rank")


def make_map(out: pd.DataFrame, path: Path, title: str, top: int):
    import plotly.graph_objects as go
    geo = json.loads((C.RAW / "geo" / "geojson-counties-fips.json").read_text())
    keep = set(out.county_fips)
    geo = {"type": "FeatureCollection", "features": [f for f in geo["features"] if f["id"] in keep]}
    hover = (out.county + ", " + out.state + "<br>Forecast D margin: " + out.forecast_margin_pts.map("{:+.1f}".format)
             + "<br>80% interval (D share): " + out.interval80_low.map("{:.0%}".format) + "–"
             + out.interval80_high.map("{:.0%}".format)
             + "<br>P(flip or large swing): " + out.p_flip_or_large_swing.map("{:.0%}".format)
             + "<br>Watchlist rank: " + out["rank"].astype(str)
             + np.where(out.use_caution != "", "<br><b>Caution:</b> " + out.use_caution, ""))
    fig = go.Figure(go.Choropleth(
        geojson=geo, locations=out.county_fips, z=out.forecast_margin_pts.clip(-60, 60),
        zmid=0, colorscale=[[0, "#ec4647"], [0.5, "#f2f2f2"], [1, "#257de0"]],
        marker_line_width=0.2, marker_line_color="white", text=hover, hoverinfo="text",
        colorbar=dict(title="Forecast<br>D margin (pts)")))
    w = out[out["rank"] <= top]
    fig.add_trace(go.Choropleth(
        geojson=geo, locations=w.county_fips, z=[1] * len(w), showscale=False,
        colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], marker_line_width=1.6,
        marker_line_color="#191919", text=hover[out["rank"] <= top], hoverinfo="text", name="watchlist"))
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(title=title + f" (black outline = top {top} watchlist)", margin=dict(l=0, r=0, t=50, b=0))
    fig.write_html(path, include_plotlyjs="cdn", div_id="redorblue-map")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(C.PROCESSED / "features_2026.csv"))
    ap.add_argument("--states", nargs="*", help="postal codes to keep, e.g. TX GA")
    ap.add_argument("--method", choices=["b2", "model"], default="b2")
    ap.add_argument("--top", type=int, default=C.WATCHLIST_SIZE)
    ap.add_argument("--out", default=str(C.OUT / "demo"))
    ap.add_argument("--state-estimates", help="CSV with state_po, dem_share (statewide two-party estimate)")
    a = ap.parse_args(argv)

    b = load_bundle()
    df = pd.read_csv(a.input, dtype={"county_fips": str})
    missing = [c for c in REQUIRED + b["features"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Input is missing columns: {missing}")
    df["county_fips"] = df.county_fips.str.zfill(5)
    # large-swing cut of the whole test year, so scoring a few states uses the same event as the report
    swing_cut = (float((df.share - df.pres_prev).abs().quantile(C.LARGE_SWING_QUANTILE))
                 if "share" in df.columns else None)
    if a.states:
        df = df[df.state_po.isin([s.upper() for s in a.states])]
    if df.empty:
        raise SystemExit("No counties left after the state filter.")
    df = df.reset_index(drop=True)

    est = None
    if a.state_estimates:
        e = pd.read_csv(a.state_estimates)
        est = dict(zip(e.state_po.str.upper(), e.dem_share.astype(float)))
    out = forecast(df, a.method, b, est)
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    tag = (f"{int(df.year.iloc[0])}_{a.method}" + ("_anchored" if est else "")
           + ("_" + "-".join(sorted(df.state_po.unique())) if a.states else ""))
    out.to_csv(od / f"forecast_{tag}.csv", index=False)
    out.head(a.top).to_csv(od / f"watchlist_{tag}.csv", index=False)
    make_map(out, od / f"map_{tag}.html", f"{int(df.year.iloc[0])} Senate forecast, method={a.method}"
             + (", anchored to statewide estimates" if est else ""), a.top)

    print(f"\n{len(out)} counties, method={a.method}. Top 10 of the {a.top}-county watchlist:")
    print(out.head(10)[["rank", "county", "state", "forecast_margin_pts", "p_flip_or_large_swing",
                        "use_caution"]].to_string(index=False))
    n_c = int((out.use_caution != "").sum())
    print(f"\nUse caution on {n_c} counties (small, or outside the training range for --method model). "
          "Internal coverage planning only: not for publication as a forecast, never for individual voters "
          "or targeting groups; see MODEL_CARD.md.")
    if "share" in df.columns:
        sc = df.merge(out[["county_fips", "forecast_dem_share", "p_flip_or_large_swing"]], on="county_fips")
        ev = M.event(sc, threshold=swing_cut)
        prec, _ = M.precision_at_k(sc.p_flip_or_large_swing.to_numpy(), ev, min(a.top, len(sc)))
        print(f"Scored against actual results: margin MAE {M.margin_mae(sc.share, sc.forecast_dem_share):.1f} pts, "
              f"precision@{min(a.top, len(sc))} {prec:.2f} "
              f"({int(ev.sum())} of {len(sc)} counties met the watch event, so a random list would score {ev.mean():.2f})")
    print(f"Files written to {od}/ (forecast CSV, watchlist CSV, interactive map HTML)")


if __name__ == "__main__":
    main()
