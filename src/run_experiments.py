"""Run the full experiment grid and build summary tables for the README.

Covers: baselines, model comparison, hyperparameter search, optimizer comparison, ablations.
    python -m src.run_experiments            # everything
    python -m src.run_experiments --quick    # few epochs, for smoke tests
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

from . import config

EXPERIMENTS = {
    # model comparison
    "baseline": ["--model", "baseline"],
    "lgbm": ["--model", "lgbm"],
    "mlp": ["--model", "mlp"],
    # hyperparameter search (validation set)
    "hp_small": ["--model", "mlp", "--hidden", "64", "--blocks", "2"],
    "hp_large": ["--model", "mlp", "--hidden", "256", "--blocks", "4", "--dropout", "0.2"],
    "hp_lr_low": ["--model", "mlp", "--lr", "5e-4"],
    # optimizer comparison
    "opt_adam": ["--model", "mlp", "--optimizer", "adam", "--weight-decay", "0"],
    "opt_sgd": ["--model", "mlp", "--optimizer", "sgd", "--lr", "1e-2"],
    # ablations (design choices, not hyperparameters)
    "abl_no_fb_diffs": ["--model", "mlp", "--no-fb-diffs"],
    "abl_no_hand_norm": ["--model", "mlp", "--no-hand-norm"],
    "abl_no_embedding": ["--model", "mlp", "--no-embedding"],
    "abl_huber": ["--model", "mlp", "--loss", "huber"],
    "abl_no_release_velo": ["--model", "mlp", "--no-release-velocity"],
}

GROUPS = {
    "model_comparison": ["baseline", "lgbm", "mlp"],
    "hyperparameters": ["mlp", "hp_small", "hp_large", "hp_lr_low"],
    "optimizers": ["mlp", "opt_adam", "opt_sgd"],
    "ablations": ["mlp", "abl_no_fb_diffs", "abl_no_hand_norm", "abl_no_embedding", "abl_huber", "abl_no_release_velo"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    names = args.only or list(EXPERIMENTS)
    for name in names:
        cmd = [sys.executable, "-m", "src.train", "--tag", name, *EXPERIMENTS[name]]
        if args.quick and "mlp" in EXPERIMENTS[name]:
            cmd += ["--epochs", "3"]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True)

    rows = []
    for f in config.RESULTS_DIR.glob("*.json"):
        r = json.loads(f.read_text())
        if "tag" not in r:  # skip non-model outputs (bootstrap / regression results)
            continue
        rows.append({"tag": r["tag"], "val_rmse": r["val"]["rmse"], "val_r2": r["val"]["r2"],
                     "test_rmse": r["test"]["rmse"], "test_r2": r["test"]["r2"],
                     "test_spearman": r["test"]["spearman"], "train_s": r["train_seconds"]})
    tbl = pd.DataFrame(rows).set_index("tag")
    md = []
    for g, tags in GROUPS.items():
        sub = tbl.loc[[t for t in tags if t in tbl.index]]
        md.append(f"### {g}\n\n" + sub.round(5).to_markdown() + "\n")
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
