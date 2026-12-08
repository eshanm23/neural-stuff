"""Error analysis and interpretability.

    python -m src.analysis --tag mlp
Writes figures to docs/figures and tables to docs/results.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .evaluate import pitch_metrics, stuff_plus
from .features import add_features, feature_list, split


def error_by_group(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pt, g in preds.groupby("pitch_type"):
        m = pitch_metrics(g[config.TARGET], g["pred"])
        rows.append({"pitch_type": pt, "n": len(g), **m})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def divergence(preds: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """Pitchers whose results most disagree with their stuff: candidates for luck,
    command/location effects, or things a physics-only model cannot see (deception, sequencing)."""
    sp = stuff_plus(preds)
    z_act = -(sp["actual_rv100"] - sp["actual_rv100"].mean()) / sp["actual_rv100"].std()
    sp["results_plus"] = 100 + 10 * z_act
    sp["gap"] = sp["results_plus"] - sp["stuff_plus"]
    return pd.concat([sp.nlargest(k, "gap").assign(kind="outperformed stuff"),
                      sp.nsmallest(k, "gap").assign(kind="underperformed stuff")])


def shap_lgbm(tag: str = "lgbm", n: int = 5000):
    import lightgbm as lgb
    import shap
    booster = lgb.Booster(model_file=str(config.MODEL_DIR / f"{tag}.txt"))
    df = pd.read_parquet(config.PROC_DIR / "pitches_clean.parquet")
    _, _, te = split(add_features(df))
    feats = feature_list()
    X = te[feats].assign(pitch_type=te["pitch_type"].astype(
        pd.CategoricalDtype(config.KEEP_PITCH_TYPES))).sample(min(n, len(te)), random_state=0)
    sv = shap.TreeExplainer(booster).shap_values(X)
    shap.summary_plot(sv, X, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "shap_summary_lgbm.png", dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mlp")
    ap.add_argument("--skip-shap", action="store_true")
    args = ap.parse_args()
    preds = pd.read_parquet(config.RESULTS_DIR / f"test_preds_{args.tag}.parquet")

    eg = error_by_group(preds)
    eg.to_csv(config.RESULTS_DIR / f"error_by_pitch_type_{args.tag}.csv", index=False)
    print(eg.to_string(index=False))

    dv = divergence(preds)
    dv.to_csv(config.RESULTS_DIR / f"divergence_{args.tag}.csv", index=False)

    # Calibration: binned predicted vs actual run value.
    preds["bin"] = pd.qcut(preds["pred"], 20, duplicates="drop")
    cal = preds.groupby("bin", observed=True).agg(pred=("pred", "mean"), actual=(config.TARGET, "mean"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(cal["pred"], cal["actual"], "o-")
    lo, hi = cal.values.min(), cal.values.max()
    ax[0].plot([lo, hi], [lo, hi], "--", color="gray")
    ax[0].set_xlabel("predicted run value"); ax[0].set_ylabel("actual run value")
    ax[0].set_title("Calibration (test season, 20 bins)")
    sp = stuff_plus(preds)
    ax[1].scatter(sp["stuff_plus"], sp["actual_rv100"], s=8, alpha=0.5)
    ax[1].set_xlabel("model Stuff+"); ax[1].set_ylabel("actual RV/100 (lower = better)")
    ax[1].set_title("Pitcher-level: stuff vs results")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"calibration_{args.tag}.png", dpi=130)
    plt.close(fig)

    if not args.skip_shap:
        shap_lgbm()
    print("figures ->", config.FIG_DIR)


if __name__ == "__main__":
    main()
