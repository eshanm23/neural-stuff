# Neural Stuff+

My project is called Neural Stuff+, building a neural network that grades every MLB pitch using only its physics (velocity, spin, movement in multiple directions, and release point). It aggregates per-pitch grades into a pitcher-level Stuff+ rating. My overall research question is whether this physics-only stuff grade predicts a pitcher's future run prevention beyond what his past results already tell us.

## What it Does

My data is 2.82M cleaned pitches from Statcast covering the 2022–25 regular seasons, obtained publicly from Baseball Savant. The model used was a residual neural network in PyTorch, specifically including a learned pitch-type embedding. The target is each pitch's change in run expectancy in an inning (encoded as `delta_run_exp`). On purpose, any information about location, count, outcome, etc. is excluded: the model only measures "stuff," not command, game situation, or luck. The per-pitch predictions are then averaged into a 100-centered Stuff+ score per pitcher-season where 10 points = 1 SD. I compared this model to both a pitch-type baseline and LightGBM (the model family behind most public Stuff+ metrics). I tested 4 ablations, 3 hyperparameter configurations, and 3 optimizers. The main test I ran was whether 2024 Stuff+ improves forecasts of 2025 run prevention beyond just 2024 results. The headline result was validation: adding Stuff+ to a results-only model roughly doubles explained variance (ΔR² = +0.040, p = 0.0003).

## Quick Start

To start off, this is the series of commands I ran in my terminal:

```bash
pip install -r requirements.txt     # on a Mac, also: brew install libomp (for LightGBM)
python -m src.data                  # downloads and cleans the data (~20 min, cached)
python -m src.run_experiments       # trains every model and runs every experiment (~45 min)
python -m src.ensemble              # blends the MLP and LightGBM
python -m src.evaluate --tag mlp    # Stuff+ leaderboard, year-ahead test, bootstrap and regression
python -m src.analysis --tag mlp    # error analysis, calibration and SHAP
```

The full details are in [SETUP.md](SETUP.md).

## Video Links

The demo is linked [here](videos/demo.mp4) and the technical walkthrough is linked [here](videos/technical_walkthrough.mp4).

## Background

As some background to guide my research I looked into what existed in this section of baseball analytics. FanGraphs' Stuff+ (by Eno Sarris and Max Bay) is a decision-tree model with the scale I adopted of 100 being average and 1 SD being 10 points. A primer is linked [here](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer). Baseball Prospectus' StuffPro / PitchPro models look at run value per pitch from physics, batter handedness, and count. BP reports that StuffPro improves its [projections](https://www.baseballprospectus.com/?p=96300) (sort of what we are looking to do here). An intro is linked [here](https://www.baseballprospectus.com/?p=89245). Lastly, [aStuff+](https://medium.com/@adamsalorio/introducing-my-stuff-model-2840f196cf01) by Adam Salorio popularized fastball-relative features (comparing secondary pitches to the fastball), which I also used in this model. This project fills a couple of gaps in this area of research: 1) almost every prior model uses gradient-boosted trees, so I am testing whether a neural net does better, and 2) stuff metrics are usually validated against same-season results, so I am testing out-of-sample, year-ahead incremental validity, specifically noting significance tests as well.

## Evaluation

The data is split by season, so no pitcher's same-season pitches leak across splits: train 2022–23, validate 2024, test 2025. The results are below (test season 2025, 742k pitches).

| Model | RMSE | R² | Spearman |
|---|---|---|---|
| Baseline | 0.2221 | 0.0000 | 0.006 |
| LightGBM | 0.2204 | 0.0145 | 0.392 |
| MLP | 0.2197 | 0.0209 | 0.417 |
| Ensemble (0.95 MLP / 0.05 LGBM) | 0.2197 | 0.0210 | 0.419 |

There are a few things to note here. Firstly, the R² values are so small because single-pitch results are inherently mostly noise; this per-pitch R² is normal for these types of models. Comparing the MLP and LightGBM, the MLP explains about 44% more variance. The baseline (knowing just the pitch type with no physical information) has an R² of 0, meaning it tells you nothing about pitch quality. The ensemble being a negative result shows that LightGBM adds nothing to the network that hasn't already been captured.

Now looking at the year-ahead test. This looks at 2024 predictors and 2025 RV (run value) per 100 pitches, for the 316 pitchers with ≥ 500 pitches in both years.

| Predictor (2024) | Pearson r | Spearman r |
|---|---|---|
| Stuff+ | 0.255 | 0.257 |
| Actual results | 0.192 | 0.225 |

Looking at regression R², results only is at 0.037, and Stuff+ only is at 0.065; combining both gives 0.077. Adding Stuff+ boosts the R² by 0.040 (F = 13.6, p = 0.0003). If we build a model with both results and Stuff+ as predictors, Stuff+ β = 0.214 vs. results β = 0.116, so about a 2x difference. If we compare the two head-to-head, Stuff+ correlates more strongly, but the difference alone is not significant (bootstrap 95% CI for Δr: [−0.050, +0.173], which includes 0).

Looking at ablations, judged on the year-ahead objective:

| Variant | Next-season r | ΔR² beyond results |
|---|---|---|
| Full model | 0.255 | +0.040 |
| − fastball differentials | 0.232 | +0.030 |
| − pitch-type embedding | 0.243 | +0.034 |
| − handedness mirroring | 0.321 | +0.071 |
| Huber loss | 0.004 | +0.000 |
| LightGBM | 0.225 | +0.026 |
| − release direction (`vx0`, `vz0`) | 0.251 | +0.044 |

This result supports our design choices: fastball differentials and pitch-type embeddings both help. Huber kills the signal (it down-weights rare big outcomes), which justifies MSE. Per-pitch metrics barely separate the variants, but the pitcher-level objective does. I was also surprised that removing handedness mirroring was the best variant. However, this was found on test data, so I reported it but am not adopting it. The full explanation is in [docs/RESULTS.md](docs/RESULTS.md).

One concern I found was in my SHAP analysis: the two most important features were `vx0` and `vz0` (the components of the ball's initial horizontal and vertical velocity at release). These inherently partly encode where the pitch actually goes, i.e. location, which the model is supposed to exclude. Therefore, I ran a test to retrain the model without these two features. What I found was that on a per-pitch basis, the R² dropped from 0.021 to about 0, meaning that the per-pitch signal mostly reflected location (it makes sense that for a single pitch, run value is mostly determined by ball vs. strike). However, at the pitcher level, the year-ahead result still held true. Next-season r was still 0.251 (vs. 0.255), and adding Stuff+ to previous results still raised the R² by 0.044 (p = 0.0001). This tells us that the pitcher-level stuff signal is real and comes from velocity, ride, and spin, not just from location leaking through. The main results above come from the full model; the model without release direction confirms the pitcher-level finding. As a sanity check, the clean model's top ten included Jacob Misiorowski, Mason Miller, Matt Brash, and Bryan Abreu, pitchers who are notable for having better "pure stuff" even irrespective of their command.

Qualitatively, the top ten 2025 Stuff+ pitchers include Trevor Megill, Jacob Misiorowski, Aroldis Chapman, Chase Burns, and Jacob deGrom, all pitchers known to be elite-stuff arms, which is a good sanity check. There is somewhat of an error pattern where fastballs are graded the best, with breaking and offspeed pitches being worse. Their effectiveness depends on location and tunneling, which the model excludes, so this makes sense.

![Training curves](docs/figures/curves_mlp.png)
![Calibration and pitcher-level stuff vs results](docs/figures/calibration_mlp.png)
![SHAP feature importance (LightGBM)](docs/figures/shap_summary_lgbm.png)

## Individual Contributions

This is a solo project; all work was completed by me.
