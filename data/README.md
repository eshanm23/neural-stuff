# Data

Raw Statcast data is not committed (about 2.9M pitches; too large for GitHub). It is reproducible with:

    python -m src.data            # downloads 2022–2025 to data/raw/, cleans to data/processed/

The download and cleaning code is in `src/data.py`; methodology and the cleaning log are in `docs/RESULTS.md` §1.
For a quick test without downloading: `python -m src.data --synthetic`.
