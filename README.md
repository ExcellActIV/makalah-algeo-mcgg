# Magic Chess: Go Go — 3-Star Markov Chain & Matrix Diagonalization

## How to Run

```powershell
# 1. Run TDD unit test suite (9 mathematical & Monte Carlo tests)
python -m unittest discover -s tests -v

# 2. Reproduce all paper experiments, tables (results.json), and 300-DPI figures
python src/run_experiments.py

# 3. Open the interactive web calculator in your browser
start web/index.html
```

## Repository Contents
- `src/mcgg_markov.py` — Exact 5-slot without-replacement transition matrix, analytical upper-triangular diagonalization, fundamental matrix solver, and Monte Carlo simulator.
- `tests/test_mcgg_markov.py` — Automated unit test suite (9 tests).
- `src/run_experiments.py` & `results.json` — Tests.
- `web/index.html` — Interactive Web Calculator.
- `figures/` — UI visualizations.
