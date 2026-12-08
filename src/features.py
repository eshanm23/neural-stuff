"""Feature engineering for the stuff model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def handedness_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror horizontal quantities for left-handed pitchers so arm-side is always positive.
    Without this, a LHP sinker and a RHP sweeper look alike to the model."""
    df = df.copy()
    lefty = df["p_throws"] == "L"
    for c in ["pfx_x", "release_pos_x", "vx0", "ax"]:
        df.loc[lefty, c] = -df.loc[lefty, c]
    df.loc[lefty, "spin_axis"] = 360 - df.loc[lefty, "spin_axis"]
    return df


def add_features(df: pd.DataFrame, normalize_hand: bool = True) -> pd.DataFrame:
    if normalize_hand:
        df = handedness_normalize(df)
    df = df.copy()
    rad = np.deg2rad(df["spin_axis"])
    df["spin_axis_sin"], df["spin_axis_cos"] = np.sin(rad), np.cos(rad)
    # Arm slot proxy: angle of the release point relative to the mound (degrees).
    df["arm_slot"] = np.degrees(np.arctan2(df["release_pos_z"] - 5.0, df["release_pos_x"].abs()))
    df["same_side"] = (df["p_throws"] == df["stand"]).astype(float)
    df = add_fastball_diffs(df)
    return df


def add_fastball_diffs(df: pd.DataFrame) -> pd.DataFrame:
    """Each pitch relative to the pitcher's primary fastball that season.
    Secondary pitches are judged by contrast with the fastball (velo gap, movement separation)."""
    fb = df[df["pitch_type"].isin(config.FASTBALLS)]
    primary = (fb.groupby(["pitcher", "game_year", "pitch_type"]).size()
                 .reset_index(name="n").sort_values("n")
                 .drop_duplicates(["pitcher", "game_year"], keep="last"))
    ref = (fb.merge(primary[["pitcher", "game_year", "pitch_type"]])
             .groupby(["pitcher", "game_year"])
             [["release_speed", "pfx_x", "pfx_z", "release_spin_rate"]].mean()
             .add_prefix("fb_").reset_index())
    df = df.merge(ref, on=["pitcher", "game_year"], how="left")
    # Pitchers with no FF/SI: fall back to their hardest pitch type.
    for c in ["release_speed", "pfx_x", "pfx_z", "release_spin_rate"]:
        df[f"fb_{c}"] = df[f"fb_{c}"].fillna(df.groupby(["pitcher", "game_year"])[c].transform("max"))
    df["fb_diff_speed"] = df["release_speed"] - df["fb_release_speed"]
    df["fb_diff_pfx_x"] = df["pfx_x"] - df["fb_pfx_x"]
    df["fb_diff_pfx_z"] = df["pfx_z"] - df["fb_pfx_z"]
    df["fb_diff_spin"] = df["release_spin_rate"] - df["fb_release_spin_rate"]
    return df


def feature_list(use_fb_diffs: bool = True) -> list[str]:
    feats = list(config.PHYSICS_FEATURES) + list(config.CONTEXT_FEATURES)
    if use_fb_diffs:
        feats += config.FASTBALL_DIFF_FEATURES
    return feats


def split(df: pd.DataFrame):
    tr = df[df["game_year"].isin(config.TRAIN_SEASONS)]
    va = df[df["game_year"].isin(config.VAL_SEASONS)]
    te = df[df["game_year"].isin(config.TEST_SEASONS)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
