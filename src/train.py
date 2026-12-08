"""Train one model configuration and write metrics, curves and predictions.

Examples:
    python -m src.train --model baseline
    python -m src.train --model lgbm
    python -m src.train --model mlp --optimizer adamw --lr 1e-3 --loss huber
    python -m src.train --model mlp --no-fb-diffs --tag ablate_fb
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluate import pitch_metrics
from .features import add_features, feature_list, split
from .baselines import PitchTypeMeanBaseline, make_lgbm

# torch is imported only inside the MLP path: on macOS, torch and LightGBM in one
# process can segfault (two OpenMP runtimes), so each run loads just one of them.


def set_seed(seed: int):
    np.random.seed(seed)


def load(normalize_hand: bool):
    df = pd.read_parquet(config.PROC_DIR / "pitches_clean.parquet")
    return split(add_features(df, normalize_hand=normalize_hand))


def train_mlp(args, tr, va, te, feats):
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from .models import PitchDataset, StuffNet

    torch.manual_seed(args.seed)
    device = os.environ.get("STUFF_DEVICE") or (
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print("device:", device)
    scaler = StandardScaler().fit(tr[feats])
    ptypes = {p: i for i, p in enumerate(config.KEEP_PITCH_TYPES)}

    def ds(d):
        return PitchDataset(scaler.transform(d[feats]), d["pitch_type"].map(ptypes).to_numpy(),
                            d[config.TARGET].to_numpy())

    dl_tr = DataLoader(ds(tr), batch_size=args.batch_size, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds(va), batch_size=8192)
    dl_te = DataLoader(ds(te), batch_size=8192)

    model = StuffNet(len(feats), len(ptypes), hidden=args.hidden, n_blocks=args.blocks,
                     dropout=args.dropout, use_embedding=not args.no_embedding).to(device)
    opt = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam,
           "sgd": lambda p, lr, weight_decay: torch.optim.SGD(p, lr=lr, momentum=0.9,
                                                              weight_decay=weight_decay)}[args.optimizer](
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl_tr),
                                                pct_start=0.1)  # warm-up then cosine decay
    loss_fn = nn.HuberLoss(delta=0.3) if args.loss == "huber" else nn.MSELoss()

    @torch.no_grad()
    def predict(dl):
        model.eval()
        return np.concatenate([model(x.to(device), p.to(device)).cpu().numpy() for x, p, _ in dl])

    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, p, y in dl_tr:
            x, p, y = x.to(device), p.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, p), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        va_pred = predict(dl_va)
        va_mse = float(np.mean((va_pred - va[config.TARGET].to_numpy()) ** 2))
        hist.append({"epoch": ep + 1, "train_loss": tot / len(dl_tr.dataset), "val_mse": va_mse,
                     "lr": sched.get_last_lr()[0]})
        print(f"epoch {ep+1:3d}  train {hist[-1]['train_loss']:.5f}  val_mse {va_mse:.5f}")
        if va_mse < best - 1e-6:
            best, bad = va_mse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:  # early stopping
                print("early stop")
                break
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "feats": feats, "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_, "args": vars(args)},
               config.MODEL_DIR / f"{args.tag}.pt")
    return predict(dl_va), predict(dl_te), hist


def plot_curves(hist, tag):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h["epoch"], h["train_loss"], label="train loss")
    ax[0].plot(h["epoch"], h["val_mse"], label="val MSE")
    ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_title(f"{tag}: loss")
    ax[1].plot(h["epoch"], h["lr"]); ax[1].set_xlabel("epoch"); ax[1].set_title("learning rate")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"curves_{tag}.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "lgbm", "mlp"], default="mlp")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--loss", choices=["mse", "huber"], default="mse")
    ap.add_argument("--no-fb-diffs", action="store_true", help="ablation: drop fastball-relative features")
    ap.add_argument("--no-hand-norm", action="store_true", help="ablation: skip LHP mirroring")
    ap.add_argument("--no-release-velocity", action="store_true", help="ablation: drop vx0/vz0 (release direction ~ location)")
    ap.add_argument("--no-embedding", action="store_true", help="ablation: drop pitch-type embedding")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    args.tag = args.tag or args.model
    set_seed(args.seed)
    for d in [config.MODEL_DIR, config.FIG_DIR, config.RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    tr, va, te = load(normalize_hand=not args.no_hand_norm)
    feats = feature_list(use_fb_diffs=not args.no_fb_diffs)
    if args.no_release_velocity:
        feats = [f for f in feats if f not in ("vx0", "vz0")]
    y_tr = tr[config.TARGET].to_numpy()
    t0 = time.time()
    hist = []

    if args.model == "baseline":
        m = PitchTypeMeanBaseline().fit(tr, y_tr)
        va_pred, te_pred = m.predict(va), m.predict(te)
    elif args.model == "lgbm":
        import lightgbm as lgb
        X = lambda d: d[feats].assign(pitch_type=d["pitch_type"].astype(
            pd.CategoricalDtype(config.KEEP_PITCH_TYPES)))
        m = make_lgbm(random_state=args.seed)
        m.fit(X(tr), y_tr, eval_set=[(X(va), va[config.TARGET])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        va_pred, te_pred = m.predict(X(va)), m.predict(X(te))
        m.booster_.save_model(str(config.MODEL_DIR / f"{args.tag}.txt"))
    else:
        va_pred, te_pred, hist = train_mlp(args, tr, va, te, feats)
        plot_curves(hist, args.tag)

    train_secs = time.time() - t0
    res = {"tag": args.tag, "model": args.model, "train_seconds": round(train_secs, 1),
           "val": pitch_metrics(va[config.TARGET].to_numpy(), va_pred),
           "test": pitch_metrics(te[config.TARGET].to_numpy(), te_pred),
           "config": vars(args)}
    (config.RESULTS_DIR / f"{args.tag}.json").write_text(json.dumps(res, indent=2))
    out = te[["pitcher", "player_name", "game_year", "pitch_type", config.TARGET]].copy()
    out["pred"] = te_pred
    out.to_parquet(config.RESULTS_DIR / f"test_preds_{args.tag}.parquet", index=False)
    vout = va[["pitcher", "player_name", "game_year", "pitch_type", config.TARGET]].copy()
    vout["pred"] = va_pred
    vout.to_parquet(config.RESULTS_DIR / f"val_preds_{args.tag}.parquet", index=False)
    print(json.dumps({k: res[k] for k in ["tag", "val", "test"]}, indent=2))


if __name__ == "__main__":
    main()
