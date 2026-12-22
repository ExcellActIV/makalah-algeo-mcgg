# Magic Chess: Go Go — 3-Star Markov Chain & Matrix Diagonalization

Source code, interactive web calculator, live-match verification data, and IEEE paper for **IF2123 Linear Algebra and Geometry (Semester I 2026/2027)**, Informatics Study Program, STEI Institut Teknologi Bandung.

**Author:** Excell Timothy Josua Tarigan (13525024, Class K3)

## Overview

In *Magic Chess: Go Go*, upgrading a hero to 3-Star requires collecting 9 copies from a finite shared lobby pool via 5-slot shop refreshes (2 Gold per refresh). Because each acquired copy reduces the remaining pool of that hero, the 10-state absorbing Markov transition matrix $\mathbf{P} \in \mathbb{R}^{10 \times 10}$ is strictly upper triangular with 10 distinct real eigenvalues $0 < \lambda_0 < \lambda_1 < \dots < \lambda_8 < \lambda_9 = 1$.

This repository implements:
1. **Exact 5-Slot Without-Replacement Transition Matrix** (`src/mcgg_markov.py`) parameterized by empirically verified MCGG shop odds (Commander Levels 3–10) and shared pool counts (52 unique heroes, 896 total copies).
2. **Closed-Form Analytical Upper-Triangular Diagonalization** ($\mathbf{P} = \mathbf{V}\mathbf{D}\mathbf{V}^{-1}$, $\det(\mathbf{V}) = 1$) for $O(1)$ spectral evaluation of $n$-refresh cumulative distributions $\mathbf{P}^n = \mathbf{V}\mathbf{D}^n\mathbf{V}^{-1}$.
3. **Fundamental Matrix Linear System Solver** ($\mathbf{N} = (\mathbf{I}_9 - \mathbf{Q})^{-1}$) computing exact expected refreshes, expected total Gold (refresh + purchase cost), and standard deviation.
4. **Vectorized Monte Carlo Simulator** (100,000 trials per scenario) validating the analytical model.
5. **Interactive Tactical Web Workbench** (`web/index.html`) — open directly in any modern browser to explore live pool contestation, eigenvalues, transition heatmaps, and Gold budgets.

## Quick Start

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
- `src/run_experiments.py` & `results.json` — Reproducible experiment runner and verified results.
- `web/index.html` — Interactive MCGG 3-Star Markov Diagonalization Web Calculator.
- `figures/` — Generated plots, code cards, and UI visualizations.
