"""Evaluation: pitch-level metrics, pitcher-level Stuff+, and predictive validity.

The real test of a stuff model is not per-pitch R^2 (single pitch outcomes are mostly noise)
but whether a pitcher's aggregated stuff grade in season N predicts his run prevention in
season N+1 better than his own season-N results do.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from . import config


def pitch_metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    mse = float(np.mean((y - pred) ** 2))
    return {"rmse": mse ** 0.5, "mae": float(np.mean(np.abs(y - pred))),
            "r2": 1 - mse / float(np.var(y)), "spearman": float(spearmanr(y, pred).statistic)}


def stuff_plus(preds: pd.DataFrame, min_pitches: int = 500) -> pd.DataFrame:
    """Pitcher-season Stuff+: 100 = league average, 10 points = 1 SD, higher = better for pitcher.
    delta_run_exp is from the batting team's view, so lower predicted RV is better stuff."""
    g = preds.groupby(["pitcher", "player_name", "game_year"]).agg(
        n=("pred", "size"), pred_rv=("pred", "mean"), actual_rv=(config.TARGET, "mean")).reset_index()
    g = g[g["n"] >= min_pitches].copy()
    z = (g["pred_rv"] - g["pred_rv"].mean()) / g["pred_rv"].std()
    g["stuff_plus"] = 100 - 10 * z
    g["actual_rv100"] = 100 * g["actual_rv"]
    return g


def predictive_validity(val_preds: pd.DataFrame, test_preds: pd.DataFrame,
                        fangraphs_csv: str | None = None) -> pd.DataFrame:
    """Correlate season-N predictors with season N+1 actual run value per 100 pitches."""
    a, b = stuff_plus(val_preds), stuff_plus(test_preds)
    m = a.merge(b[["pitcher", "actual_rv100"]], on="pitcher", suffixes=("", "_next"))
    target = -m["actual_rv100_next"]  # higher = better pitcher next year
    rows = [("Model Stuff+ (season N)", m["stuff_plus"]),
            ("Actual RV/100 (season N)", -m["actual_rv100"])]
    if fangraphs_csv:
        fg = pd.read_csv(fangraphs_csv)  # expects columns: MLBAMID, Season, Stuff+
        fg = fg.rename(columns={"MLBAMID": "pitcher", "Season": "game_year", "Stuff+": "fg_stuff"})
        m = m.merge(fg[["pitcher", "game_year", "fg_stuff"]], on=["pitcher", "game_year"], how="inner")
        target = -m["actual_rv100_next"]
        rows = [("Model Stuff+ (season N)", m["stuff_plus"]),
                ("Actual RV/100 (season N)", -m["actual_rv100"]),
                ("FanGraphs Stuff+ (season N)", m["fg_stuff"])]
    out = pd.DataFrame([{"predictor": name, "n_pitchers": len(m),
                         "pearson_r": pearsonr(x, target).statistic,
                         "spearman_r": spearmanr(x, target).statistic} for name, x in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mlp")
    ap.add_argument("--fangraphs", default=None, help="optional CSV of FanGraphs Stuff+ leaderboard")
    args = ap.parse_args()
    r = config.RESULTS_DIR
    va = pd.read_parquet(r / f"val_preds_{args.tag}.parquet")
    te = pd.read_parquet(r / f"test_preds_{args.tag}.parquet")
    pv = predictive_validity(va, te, args.fangraphs)
    print(pv.to_string(index=False))
    pv.to_csv(r / f"predictive_validity_{args.tag}.csv", index=False)
    lb = stuff_plus(te).sort_values("stuff_plus", ascending=False)
    lb.to_csv(r / f"stuff_plus_leaderboard_{args.tag}.csv", index=False)
    print("\nTop 10 by model Stuff+ (test season):")
    print(lb.head(10)[["player_name", "n", "stuff_plus", "actual_rv100"]].to_string(index=False))


if __name__ == "__main__":
    main()
