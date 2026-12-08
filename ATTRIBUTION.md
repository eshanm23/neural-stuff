# Attribution

## Data

I used MLB Statcast pitch-level data, covering the 2022–2025 regular seasons, obtained from Baseball Savant ([baseballsavant.mlb.com](https://baseballsavant.mlb.com)) and accessed with `pybaseball`.

## Libraries

I used PyTorch, LightGBM, scikit-learn, pandas, NumPy, SciPy, SHAP, matplotlib, pybaseball, pyarrow, tabulate, and Jupyter.

## Prior work that informed the research design

I touched on this briefly in the README, but I looked at:

1. [FanGraphs Stuff+](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer) (Eno Sarris and Max Bay): the 100-centered, 10-points-per-SD scale
2. [Baseball Prospectus StuffPro / PitchPro](https://www.baseballprospectus.com/?p=89245): run value per pitch as the target
3. [aStuff+](https://medium.com/@adamsalorio/introducing-my-stuff-model-2840f196cf01) (Adam Salorio): fastball-relative features

## AI tools: what was generated, and what I worked on

I used Claude (Anthropic) throughout. It generated the code for the initial scaffolding and tested the pipeline on synthetic data before the real pulls from Baseball Savant through `pybaseball`. I proposed and hypothesized most of the modeling and evaluation design, and Claude was able to implement my requests through code. This began with the direction for the project: I have long been fascinated with assessing pitches in baseball and building my own version of Stuff+ models, and I felt this project was the perfect opportunity to do so. I honed in on the specific research question of how much of the variance in future results past stuff predicts in addition to past results. The design choices I made (which Claude then implemented) include, but are not limited to: the choice of the target variable, the train-validation-test split, the feature list, the framework of three model types and the comparisons between them, the StuffNet architecture, the learned pitch-type embedding, the evaluation metrics, the final form of the metric (centered at 100, 10 points per SD), and the year-ahead test (2024 Stuff+ and 2024 results as predictors of 2025 results). I also adopted specific charts and evaluation methods, including SHAP, error by pitch type, and an "overperformance/underperformance of stuff" divergence table, all of which can be seen in the results. Furthermore, I conceptualized the framework of running a bootstrap test to assess the statistical significance of the raw correlation gap between Stuff+ and results in the year-ahead test, and to re-evaluate the ablations on the year-ahead objective, which revealed the finding about handedness. Also, after the initial SHAP plot showed vx0/vz0 on top, I made the choice to retrain without them. Claude implemented all of the above ideas in code. In the context of this second analysis, I made the decision not to adopt the best-performing variant, because it was selected on test data.

I drafted and wrote README.md myself, with Claude formatting it. Claude drafted SETUP.md and docs/RESULTS.md (with my direction on the specific items to include). I then reviewed and edited these.

For my two videos, I drafted a script with detailed bullet points of what I wanted to cover for the entirety of both videos. I had Claude refine the script and split it up into sections, and then generate a slideshow that matches the sections that it created, for each video. I myself recorded all the videos, obviously. 


I ran the full pipeline on my own machine (the environment setup, the download of 2.9M pitches, and all twelve experiments) and worked through the failures that only appeared on real data, with Claude diagnosing and me applying and verifying each fix: LightGBM's missing OpenMP runtime on macOS, segfaults from loading PyTorch and LightGBM in the same process, Baseball Savant query timeouts during the download, and a crash in the experiment summary step. Claude did not run anything on its own, all code was run on my machine. 
