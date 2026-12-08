"""Non-neural models. Kept free of torch imports: on macOS, loading torch and LightGBM
in the same process can crash (two OpenMP runtimes)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class PitchTypeMeanBaseline:
    """Predicts the training-set mean run value of each pitch type."""

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.means = pd.Series(y).groupby(df["pitch_type"].values).mean()
        self.global_mean = float(np.mean(y))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["pitch_type"].map(self.means).fillna(self.global_mean).to_numpy()


def make_lgbm(**kw):
    import lightgbm as lgb
    params = dict(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1)
    params.update(kw)
    return lgb.LGBMRegressor(**params)
