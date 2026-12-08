# Attribution

## Data
- **MLB Statcast** pitch-level data via [Baseball Savant](https://baseballsavant.mlb.com/), accessed with `pybaseball`.
- **FanGraphs Stuff+** leaderboards (optional comparison), [fangraphs.com](https://www.fangraphs.com/).

## Libraries
PyTorch, LightGBM, scikit-learn, pandas, NumPy, SciPy, SHAP, matplotlib, pybaseball, pyarrow.

## Prior work that informed the design
- Eno Sarris & Max Bay, Stuff+ / Pitching+ methodology (FanGraphs).
- Public "stuff model" writeups using fastball-relative features (velocity and movement differentials).

## AI development tools
<!-- Fill this in honestly: the rubric awards 3 pts for a substantive account. -->
- **Claude (Anthropic)** generated the initial repository scaffold: module layout, the Statcast download/cleaning script, feature engineering, the `StuffNet` architecture, training loop, experiment runner, evaluation and analysis scripts, and templates for these markdown files. It was smoke-tested on synthetic data only.
- **What I modified:** _e.g. feature set changes after inspecting real data, cleaning thresholds, hyperparameter grid, ensemble…_
- **What I had to debug/rework:** _e.g. pybaseball chunk failures, column differences across seasons, memory issues, …_
- All analysis, interpretation of results, and video content are my own.
