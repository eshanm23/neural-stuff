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
    out.attrs["bootstrap"] = bootstrap_diff(rows[0][1].to_numpy(), rows[1][1].to_numpy(),
                                            target.to_numpy())
    out.attrs["incremental"] = incremental_validity(rows[0][1].to_numpy(), rows[1][1].to_numpy(),
                                                    target.to_numpy())
    return out


def _ols(X, y):
    """OLS with intercept; returns coefficients, standard errors, p-values, R^2, RSS."""
    from scipy.stats import t as tdist
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    rss = float(resid @ resid)
    sigma2 = rss / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    tstat = beta / se
    p = 2 * tdist.sf(np.abs(tstat), n - k)
    r2 = 1 - rss / float(((y - y.mean()) ** 2).sum())
    return beta, se, p, r2, rss


def incremental_validity(stuff, results, y) -> dict:
    """Does Stuff+ add information beyond season-N results? Regress season N+1 on both
    (standardized), and F-test the R^2 gain over a results-only model. This is how projection
    systems use stuff metrics: as a complement to outcomes, not a replacement."""
    from scipy.stats import f as fdist
    z = lambda v: (v - v.mean()) / v.std()
    zs, zr, zy = z(stuff), z(results), z(y)
    n = len(zy)
    _, _, _, r2_r, rss_r = _ols(zr[:, None], zy)
    _, _, _, r2_s, _ = _ols(zs[:, None], zy)
    b, se, p, r2_b, rss_b = _ols(np.column_stack([zs, zr]), zy)
    F = (rss_r - rss_b) / (rss_b / (n - 3))
    return {"n": n, "r2_results_only": r2_r, "r2_stuff_only": r2_s, "r2_both": r2_b,
            "delta_r2_from_adding_stuff": r2_b - r2_r,
            "F_add_stuff": float(F), "p_add_stuff": float(fdist.sf(F, 1, n - 3)),
            "beta_stuff": float(b[1]), "se_stuff": float(se[1]), "p_stuff": float(p[1]),
            "beta_results": float(b[2]), "se_results": float(se[2]), "p_results": float(p[2]),
            "corr_stuff_results": float(np.corrcoef(zs, zr)[0, 1])}


def bootstrap_diff(a, b, y, n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap over pitchers: CI for r(a, y) - r(b, y).
    Both predictors are evaluated on the same resampled pitchers, so their correlation is respected."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = np.corrcoef(a[idx], y[idx])[0, 1] - np.corrcoef(b[idx], y[idx])[0, 1]
    obs = np.corrcoef(a, y)[0, 1] - np.corrcoef(b, y)[0, 1]
    return {"diff_pearson": float(obs), "ci95_low": float(np.percentile(diffs, 2.5)),
            "ci95_high": float(np.percentile(diffs, 97.5)),
            "p_model_not_better": float(np.mean(diffs <= 0))}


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
    bs = pv.attrs["bootstrap"]
    print(f"\nModel Stuff+ minus actual RV/100 (Pearson): {bs['diff_pearson']:+.3f}  "
          f"95% CI [{bs['ci95_low']:+.3f}, {bs['ci95_high']:+.3f}]  "
          f"bootstrap P(model not better) = {bs['p_model_not_better']:.3f}")
    (r / f"predictive_validity_bootstrap_{args.tag}.json").write_text(json.dumps(bs, indent=2))
    iv = pv.attrs["incremental"]
    print(f"\nIncremental validity (standardized OLS, season N+1 RV/100 ~ Stuff+ + results, n={iv['n']}):")
    print(f"  R^2 results only {iv['r2_results_only']:.3f} | Stuff+ only {iv['r2_stuff_only']:.3f} | "
          f"both {iv['r2_both']:.3f}  (delta R^2 from adding Stuff+ = {iv['delta_r2_from_adding_stuff']:+.3f}, "
          f"F = {iv['F_add_stuff']:.2f}, p = {iv['p_add_stuff']:.4f})")
    print(f"  beta Stuff+  = {iv['beta_stuff']:+.3f} (SE {iv['se_stuff']:.3f}, p = {iv['p_stuff']:.4f})")
    print(f"  beta results = {iv['beta_results']:+.3f} (SE {iv['se_results']:.3f}, p = {iv['p_results']:.4f})")
    print(f"  corr(Stuff+, results) = {iv['corr_stuff_results']:.3f}")
    (r / f"incremental_validity_{args.tag}.json").write_text(json.dumps(iv, indent=2))
    lb = stuff_plus(te).sort_values("stuff_plus", ascending=False)
    lb.to_csv(r / f"stuff_plus_leaderboard_{args.tag}.csv", index=False)
    print("\nTop 10 by model Stuff+ (test season):")
    print(lb.head(10)[["player_name", "n", "stuff_plus", "actual_rv100"]].to_string(index=False))


if __name__ == "__main__":
    main()
