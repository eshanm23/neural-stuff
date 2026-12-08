# Detailed Results and Analysis

All numbers are from the run in `docs/results/`. Split: train 2022–23, validate 2024, test 2025.

## 1. Data and preprocessing

| Step | Rows | Removed | What it removes |
|---|---|---|---|
| Raw Statcast pull | 2,900,958 | — | |
| Keep standard pitch types | 2,862,356 | 38,602 | knuckleballs, eephus, pitchouts, unclassified |
| Drop missing tracking values | 2,850,448 | 11,908 | pitches with missing spin/extension/movement |
| Remove implausible readings | 2,849,909 | 539 | velocity outside 60–106 mph, spin outside 500–3800 rpm, extension outside 4–8.5 ft |
| Min. 100 pitches per pitcher-season | 2,823,598 | 26,311 | position players pitching, tiny samples |

Data acquisition (`src/data.py`) pulls each regular season week by week from Baseball Savant via `pybaseball`, with retries, a day-by-day fallback when a week times out, and weekly checkpoints, because Baseball Savant query timeouts occurred repeatedly during collection.

Feature engineering (`src/features.py`):
- **Fastball differentials:** velocity, horizontal/vertical movement, and spin relative to the pitcher's primary fastball (FF or SI) that season. A changeup is good *relative to* the fastball it follows.
- **Spin axis as sin/cos:** so 359° and 1° are neighbors.
- **Arm-slot proxy:** angle of the release point.
- **Handedness mirroring:** horizontal quantities flipped for left-handers so arm-side is always positive (see §5 for why this turned out to be a mistake).

## 2. Model comparison (pitch level)

| Model | Val RMSE | Val R² | Test RMSE | Test R² | Test Spearman | Train time |
|---|---|---|---|---|---|---|
| Pitch-type mean | 0.21916 | 0.0000 | 0.22206 | 0.0000 | 0.006 | 0.1 s |
| LightGBM | 0.21753 | 0.0148 | 0.22044 | 0.0145 | 0.392 | 26 s |
| StuffNet (MLP) | 0.21673 | 0.0220 | 0.21972 | 0.0209 | 0.417 | 214 s |
| Ensemble | 0.21673 | 0.0220 | 0.21972 | 0.0210 | 0.419 | — |

Note: the leakage check in §7 shows that most of the per-pitch R² below comes from release-direction features (`vx0`, `vz0`) that correlate with location. The pitcher-level results do not depend on them.

The pitch-type baseline scores R² ≈ 0 because run value is close to mean-zero within every pitch type: knowing a pitch is a slider says nothing about whether it is a *good* slider. MAE is about half of RMSE, meaning the target is heavy-tailed (rare home runs and extra-base hits carry large run values). That is central to the loss-function ablation in §4.

The ensemble's validation-tuned blend weight was 0.95 on the MLP, and test R² rose only from 0.02090 to 0.02096. LightGBM adds essentially no information beyond the network.

## 3. Hyperparameters and optimizers

| Config | Val R² | Test R² | Test Spearman |
|---|---|---|---|
| Default (128 hidden, 3 blocks, lr 2e-3) | 0.0220 | 0.0209 | 0.417 |
| Small (64 hidden, 2 blocks) | 0.0228 | 0.0217 | 0.411 |
| Large (256 hidden, 4 blocks, dropout 0.2) | 0.0225 | 0.0212 | 0.403 |
| Low learning rate (5e-4) | 0.0172 | 0.0170 | 0.410 |

Capacity barely matters at this signal level (all within 0.0008 val R²). Learning rate does. The default was kept as the reference for the ablations because the small model's validation advantage is within noise.

| Optimizer | Test R² | Test Spearman |
|---|---|---|
| AdamW (weight decay 1e-4) | 0.0209 | 0.417 |
| Adam (no weight decay) | 0.0209 | 0.417 |
| SGD + momentum (lr 1e-2) | 0.0075 | 0.286 |

AdamW and Adam were indistinguishable: decoupled weight decay at 1e-4 had no measurable effect. SGD was far worse within the same epoch budget, consistent with adaptive optimizers coping better with features whose gradients differ widely in scale.

## 4. Ablations

Each ablation changes one design choice from the default model. The last row is a leakage check added after the interpretability analysis (see §7).

| Variant | Test R² | Test Spearman | Next-season r | ΔR² beyond results | p |
|---|---|---|---|---|---|
| Full model | 0.0209 | 0.417 | 0.255 | +0.040 | 0.0003 |
| − fastball differentials | 0.0213 | 0.399 | 0.232 | +0.030 | 0.002 |
| − pitch-type embedding | 0.0205 | 0.396 | 0.243 | +0.034 | 0.001 |
| − handedness mirroring | 0.0204 | 0.422 | 0.321 | +0.071 | <0.0001 |
| Huber loss (δ = 0.3) | 0.0031 | 0.391 | 0.004 | +0.000 | 0.92 |
| − release velocity direction (`vx0`, `vz0`) | −0.0003 | 0.031 | 0.251 | +0.044 | 0.0001 |

Findings:
- **Per-pitch metrics barely separate the variants; the pitcher-level objective does.** Three of the four ablations move test R² by under 0.0005, but year-ahead validity moves considerably. Evaluating on the stated objective rather than a proxy metric changed the conclusions.
- **Fastball differentials and the pitch-type embedding both help**, mainly in ranking (Spearman) and year-ahead validity.
- **Huber loss destroys the signal.** It down-weights large residuals, which are exactly the rare high-run-value outcomes. Its predictions shrink toward typical pitches, so pitcher averages carry no information (r = 0.004). MSE is the right loss for a run-value model.
- Caveat: each variant was trained once (single seed). Apart from Huber and the handedness variant, differences fall within bootstrap noise.

## 5. The handedness finding

Removing handedness mirroring produced the best year-ahead validity of any variant: r = 0.321, with a head-to-head advantage over results that is significant (bootstrap 95% CI for Δr [+0.010, +0.242]), and incremental ΔR² of +0.071.

**Hypothesis.** Mirroring was intended to align geometry so a lefty's slider and a righty's slider look alike. But `p_throws` is not a model input, so after mirroring the network cannot tell lefties from righties at all. Handedness carries real signal: left-handers are scarcer, hitters see them less often, and platoon dynamics differ. Without mirroring, the sign of release-side position implicitly encodes handedness, and the network can learn both the shared geometry and the handedness effect.

**Why it was not adopted.** These comparisons use 2025 outcomes, which is the test set. Choosing the best variant after seeing them would bias the headline result upward. The full model was the pre-specified primary model and all headline numbers use it. The natural v2, to be validated on 2026 data, keeps mirroring for geometric alignment *and* adds handedness as an explicit feature.

## 6. Error analysis

**By pitch type (test season, full model):**

| Pitch | n | R² | Spearman |
|---|---|---|---|
| Four-seam (FF) | 229,261 | 0.024 | 0.468 |
| Cutter (FC) | 53,759 | 0.019 | 0.421 |
| Sinker (SI) | 111,884 | 0.027 | 0.415 |
| Changeup (CH) | 74,245 | 0.019 | 0.393 |
| Sweeper (ST) | 55,624 | 0.015 | 0.392 |
| Slurve (SV) | 3,617 | 0.018 | 0.391 |
| Curveball (CU) | 47,309 | 0.015 | 0.389 |
| Splitter (FS) | 23,482 | 0.019 | 0.356 |
| Slider (SL) | 103,411 | 0.015 | 0.351 |
| Knuckle-curve (KC) | 13,526 | 0.017 | 0.308 |

**The model grades fastballs best and breaking and offspeed pitches worst.** A fastball's effectiveness is largely physical: velocity, induced vertical break, extension. Breaking and offspeed pitches depend more on what a physics-only model deliberately cannot see: location (a slider buried below the zone versus hung over the plate), tunneling off the fastball, sequencing, and count. That is the expected failure mode of a stuff model, and it marks where a location-aware "Pitching+" extension would add the most.

**Edge case: Tyler Rogers (#2, Stuff+ 132).** Rogers is a submariner throwing about 83 mph, the opposite of conventional stuff. His release height and movement profile sit far outside the training distribution. The model rates him elite, and his results agree (−2.37 runs per 100 pitches in 2025, among the best on the leaderboard), but a grade this extreme for so atypical a pitcher is also partly extrapolation, so out-of-distribution pitchers should be read with caution.

**Pitchers whose results diverged most from their stuff** (`docs/results/divergence_mlp.csv`). The 15 pitchers who most outperformed their Stuff+ are dominated by left-handers, many of them soft-tossers (e.g. Jalen Beeks, DL Hall, Ian Seymour, Trevor Rogers, Ryan Yarbrough): 9 of 15, against a league-wide left-handed share of 25.4% among pitchers in the data (one-sided binomial p = 0.005). The 15 who most underperformed are almost all right-handers, many of them hard throwers (e.g. Jacob Misiorowski, Ryan Helsley, Trevor Megill, Chase Burns): 14 of 15. The difference between the two groups is significant (Fisher's exact test, odds ratio 21, p = 0.005).

This is the pattern predicted by the handedness hypothesis in §5. With mirroring and no `p_throws` input, the model cannot tell that a pitch is left-handed, so it systematically underrates left-handers, whose stuff plays up because hitters see them less often. The ablation (§4) and the error analysis reach the same conclusion independently. The underperformers also reflect what a stuff model cannot see (command and location: high-velocity arms who leave pitches in hittable spots) and single-season noise, since several are young pitchers or relievers with small samples. Because this table is from the test season, it supports the v2 change (adding handedness as an explicit feature) rather than adopting a variant now.

**Calibration** (`docs/figures/calibration_mlp.png`). Binned predictions (20 quantile bins) track actual run value closely across the full range, from about −0.05 to +0.075 runs per pitch, with only slight overestimation at the most pitcher-favorable extreme. The model's per-pitch run values are well calibrated, not just correctly ranked. At the pitcher level, higher Stuff+ corresponds to lower (better) actual RV/100, with wide scatter consistent with the noise in single-season results.

## 7. Interpretability

SHAP values for the LightGBM model (`docs/figures/shap_summary_lgbm.png`), computed on a 5,000-pitch sample of the test season. Positive SHAP values mean a higher predicted run value, i.e. worse for the pitcher. SHAP is computed on LightGBM rather than the MLP; both use the same features, so it serves as a proxy for which inputs carry signal.

**Physically sensible effects:**
- **Velocity:** higher `release_speed` (and less-negative `vy0`) lowers predicted run value. Harder is better.
- **Induced vertical break (`az`):** more "ride" is better for the pitcher.
- **Spin rate:** higher spin is better for the pitcher.
- **Fastball separation (`fb_diff_speed`):** a large velocity gap below the pitcher's fastball is better for the pitcher, directly supporting the fastball-relative features.
- **Release height (`release_pos_z`):** higher releases are generally better.

**A possible location leak.** The two most important features are `vx0` and `vz0`, the ball's initial horizontal and vertical velocity at release. Together with release point and movement, these largely determine where the pitch crosses the plate. Both show long positive (pitcher-unfavorable) tails at extreme values in *both* directions, the signature of pitches that miss the zone and become balls. The model may therefore be partly learning location and command, which the project intends to exclude, and that could inflate year-ahead validity because command is also stable across seasons.

**Leakage check.** An additional ablation retrains the full model without `vx0` and `vz0` (`abl_no_release_velo`):

**Result: the headline survives a strict stuff-only test.**

| | Full model | Without `vx0`, `vz0` |
|---|---|---|
| Per-pitch test R² | 0.0209 | −0.0003 |
| Per-pitch test Spearman | 0.417 | 0.031 |
| Next-season r (pitcher level) | 0.255 | 0.251 |
| ΔR² from adding Stuff+ to results | +0.040 (p = 0.0003) | +0.044 (p = 0.0001) |
| Correlation of Stuff+ with season-N results | 0.357 | 0.254 |

Without release direction, per-pitch predictive power essentially vanishes. Nearly all of the full model's per-pitch R² came from information correlated with location, which makes sense because single-pitch run value is dominated by ball versus strike. But the pitcher-level signal is unchanged: small, consistent differences driven by velocity, vertical break, and spin, averaged over 500+ pitches, rank pitchers just as well. Stuff+ is a z-score, so only the ranking of pitcher averages matters, not the spread of per-pitch predictions. The stuff-only grade also overlaps less with past results (0.254 vs 0.357), as expected once command-related information is removed, yet it adds just as much predictive value.

The stuff-only leaderboard reads as purer "stuff": Jacob Misiorowski, Randy Rodríguez, Graham Ashcraft, Phil Maton, Grant Taylor, Mason Miller, Tanner Scott, Matt Brash, Calvin Faucher, and Bryan Abreu. Tyler Rogers, #2 in the full model, drops out of the top ten, suggesting his extreme grade came largely from his unusual release direction.

The full model remains the pre-specified primary model; this run is reported as a robustness check, not a replacement. It also means the per-pitch model comparison in §2 (MLP vs LightGBM) partly reflects how well each model extracts location-related information from release direction.

## 8. Limitations

- Only one out-of-sample season pair (2024 → 2025) is available for the year-ahead test, because 2022–23 are training data.
- Next-season run value is noisy: even the best regression explains under 10% of its variance. The finding is about relative improvement, not accurate forecasting.
- Single training seed per configuration.
- Physics-only by design: no location, sequencing, or deception. However, release-direction features (`vx0`, `vz0`) carry indirect location information. The leakage check (§7) shows the pitcher-level result holds without them, but the primary model's per-pitch metrics partly reflect location.
- The handedness mirroring discards handedness itself (§5); a v2 should add it as an explicit feature.
