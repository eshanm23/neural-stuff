"""Ensemble the MLP and LightGBM: blend weight chosen on validation, reported on test.

    python -m src.ensemble --a mlp --b lgbm
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config
from .evaluate import pitch_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="mlp")
    ap.add_argument("--b", default="lgbm")
    args = ap.parse_args()
    r = config.RESULTS_DIR
    load = lambda split, tag: pd.read_parquet(r / f"{split}_preds_{tag}.parquet")
    va_a, va_b = load("val", args.a), load("val", args.b)
    te_a, te_b = load("test", args.a), load("test", args.b)
    y_va = va_a[config.TARGET].to_numpy()

    grid = np.linspace(0, 1, 21)
    mses = [np.mean((w * va_a["pred"] + (1 - w) * va_b["pred"] - y_va) ** 2) for w in grid]
    w = float(grid[int(np.argmin(mses))])
    tag = f"ensemble_{args.a}_{args.b}"

    for split, a, b in [("val", va_a, va_b), ("test", te_a, te_b)]:
        out = a.copy()
        out["pred"] = w * a["pred"] + (1 - w) * b["pred"]
        out.to_parquet(r / f"{split}_preds_{tag}.parquet", index=False)

    res = {"tag": tag, "model": "ensemble", "weight_on_a": w, "train_seconds": 0,
           "val": pitch_metrics(y_va, w * va_a["pred"] + (1 - w) * va_b["pred"]),
           "test": pitch_metrics(te_a[config.TARGET], w * te_a["pred"] + (1 - w) * te_b["pred"]),
           "blend_curve": dict(zip(grid.round(2).tolist(), map(float, mses)))}
    (r / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(f"best weight on {args.a}: {w:.2f}")
    print(json.dumps({k: res[k] for k in ["val", "test"]}, indent=2))


if __name__ == "__main__":
    main()
