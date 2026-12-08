# Plan to finish (delete this file before submitting)

Late window closes **Tue Dec 8, 11:59 pm**. Post privately on ED first.

## Timeline
| When | Task |
|---|---|
| Mon night | Push repo to GitHub. Start `python -m src.data` (it runs in the background for 1–2 hrs). If it's slow, drop 2022 and train on 2023 only. |
| Tue morning | `run_experiments`, `ensemble`, `evaluate`, `analysis`. Fill README tables. |
| Tue afternoon | Record demo (3–5 min, no code) and walkthrough (5–10 min). Upload to `videos/` (use Git LFS or link from YouTube/Drive if >100 MB). |
| Tue evening | ATTRIBUTION.md, self-assessment .docx, clean repo, submit link on Gradescope. |

## Rubric claims (pick 15; aim well above 73 for buffer)
| Item | Pts | Evidence |
|---|---|---|
| Collected/constructed original dataset (API) | 10 | `src/data.py`, cleaning log |
| Defined custom NN architecture | 5 | `src/models.py::StuffNet` |
| Preprocessing pipeline, ≥2 data-quality issues, documented impact | 7 | `src/data.py::clean`, `cleaning_log.csv`, handedness ablation |
| Feature engineering | 5 | `src/features.py` (fastball diffs, spin axis, arm slot) |
| Systematic hyperparameter tuning (≥3 configs) | 5 | `hp_*` runs, `summary.md` |
| Regularization (dropout, weight decay, early stopping) | 5 | `src/train.py` |
| Compared optimizers | 5 | `opt_*` runs |
| Baseline model | 3 | `PitchTypeMeanBaseline` |
| Compared architectures, controlled setup | 7 | baseline vs LGBM vs MLP |
| Ablation, ≥2 design choices | 7 | `abl_*` runs |
| Error analysis with visualization | 7 | `src/analysis.py`, divergence table |
| Interpretability analysis | 7 | SHAP summary |
| Simulation-based / real-world validation | 7 | year-ahead predictive validity (or claim "superior vs real-world baseline", 10, if you beat FanGraphs Stuff+) |
| Ensemble MLP + LGBM with evidence | 7 | `src/ensemble.py` (blend weight tuned on val) |
| ML in specialized domain (sports) | 7 | whole project |
Plus: solo credit (10), LR scheduling (3), batch/layer norm (3), grad clipping (3), DataLoader (3), 3+ metrics (3) as backups.

Raw total of the 15 above ≈ 94, so ~20 pts of buffer against the 73 cap.
