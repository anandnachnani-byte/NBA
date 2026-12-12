# Overreaction on the Court?

A behavioral model of how Polymarket bettors price in-game NBA momentum.
I compare how much the Polymarket moneyline price moves after an NBA
scoring run (8-0 or better within 3 game-minutes) with how much a
win-probability model says it should move.

* **Final report: [final_report.pdf](final_report.pdf)** (source in
  [report/final.md](report/final.md))
* EDA report: [eda.pdf](eda.pdf) (source in [report/eda.md](report/eda.md))
* Research proposal: [docs/baseline_research_paper.md](docs/baseline_research_paper.md)

## Setup

Python 3.10 or newer. Install the libraries:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists pandas, numpy, scipy, pyarrow, requests,
nba_api, matplotlib, seaborn, statsmodels, tabulate and flake8. Building
the PDF reports also needs [pandoc](https://pandoc.org) and a LaTeX
install with `xelatex` (for example MacTeX or TeX Live). No API keys or
accounts are needed.

## Reproducing the results

Run every command from the repository root.

1. **Download the data** (about 1 hour; skip it to use the sample, see
   below):

   ```bash
   python fetch_data.py
   ```

   This caches everything as Parquet in `data/raw/`. It is safe to stop
   and re-run: cached files are skipped. The NBA's CDN may block fast
   clients with HTTP 403; the script waits 1.5 s between games and stops
   after five straight failures, so just re-run it later to resume. My
   report uses the 607 games with play-by-play that downloaded before the
   block (October 21, 2025 to January 16, 2026).

2. **Run the EDA** (tables to `results/`, figures 1-6 to `figures/`):

   ```bash
   python eda.py
   ```

3. **Run the analysis for Questions 1-4** (about 15 seconds; writes
   `results/analysis_numbers.json`, `results/table_q*.md`,
   `figures/fig7_context.png` and `figures/fig8_fade.png`):

   ```bash
   python analysis.py
   ```

4. **Run the tests and style check:**

   ```bash
   python test_eda.py
   python test_analysis.py
   flake8 .
   ```

5. **Build the PDFs** (re-runs steps 2 and 3, then pandoc; pass
   `--no-run` to only rebuild the PDFs):

   ```bash
   ./build_report.sh
   ```

**Without downloading anything:** `data/sample/` holds 10 real games in
the same layout as `data/raw/`, so these run on the committed sample:

```bash
python eda.py --data data/sample
python analysis.py --data data/sample
```

The numbers will differ from the report, which uses all 607 games, and
running these overwrites the figures and tables in `figures/` and
`results/`. Re-run without `--data` to restore them.

## Files

| File | What it does |
| --- | --- |
| `fetch_data.py` | Pages the Polymarket Gamma catalog, pulls minute prices from the CLOB price history (with a trades fallback), pulls NBA games and play-by-play with `nba_api`, joins markets to games, and caches everything as Parquet in `data/raw/`. `--limit N` fetches only N games; `--sample N` copies N games to `data/sample/`. |
| `data_processing.py` | Pure helper functions: nested-JSON and slug parsing, market-to-game matching, clock parsing, play-by-play cleaning, run detection, and aligning prices and game state minute by minute. |
| `eda.py` | Builds the analysis tables, missingness and seven-number summaries, the win-probability benchmark (with its held-out Brier score), run reactions, placebo drifts, and figures 1-6. |
| `analysis.py` | Answers Questions 1-4: clustered OLS, trimmed OLS and IV estimates of the reaction coefficient; game bootstrap of drift against placebo; interaction model and per-group slopes; net returns from fading runs at 0, 1 and 2 cent spreads. Writes figures 7-8 and the report tables. |
| `test_eda.py` | Assert-based tests of `data_processing.py` and `eda.py` on hand-built fixtures in `tests/data/` and on the 10-game sample. |
| `test_analysis.py` | Assert-based tests of `analysis.py` on fake data with known answers and hand-computed examples. |
| `edge_search.py` | Exploratory only, not needed for the report: a broad search of bettor-behavior patterns, kept separate so it could not shape the main tests. Its output is in `results/edge_report.md`. |
| `build_report.sh` | Runs `eda.py` and `analysis.py`, fills the `{{table_*}}` placeholders in the report sources and renders both PDFs with pandoc. |
| `report/`, `figures/`, `results/` | Report sources, generated figures, and generated tables and numbers. |
| `tests/data/` | Small fixtures used by `test_eda.py`. |

## Data sources

* Polymarket Gamma API: <https://gamma-api.polymarket.com/events>
* Polymarket CLOB price history: <https://clob.polymarket.com/prices-history>
* Polymarket trades: <https://data-api.polymarket.com/trades>
* NBA games and play-by-play via [nba_api](https://github.com/swar/nba_api)
