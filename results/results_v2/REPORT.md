# Run report

Quick mode: False. scikit-learn 1.6.1. Seed 42.

## Scorecard vs manuscript (25/31 reproduced)

| Claim | Quantity | Manuscript | This run | Tolerance | Reproduced |
|---|---|---|---|---|---|
| C1 | LAR-24K rule mismatches | 0 | 0 | 0 | YES |
| C1 | Depth-4 tree acc with LTI | 0.9998 | 0.9999 | 0.001 | YES |
| C1 | Depth-4 tree acc without LTI | 0.958 | 0.960 | 0.005 | YES |
| C1 | DHL-614 leak inflation (pp) | 15.5 | 11.7 | 2.5 | NO |
| C1 | GC-1000 leak inflation (pp) | 15.1 | 13.8 | 2.5 | YES |
| C1 | LAR-24K leak inflation (pp) | 0.3 | 0.2 | 0.5 | YES |
| C1 | DHL-614 duplicated test rows % | 45.6 | 38.4 | 3 | NO |
| C1 | GC-1000 duplicated test rows % | 46.3 | 41.0 | 3 | NO |
| C1 | DHL-614 best 1-rule accuracy | 0.8094 | 0.8094 | 0.002 | YES |
| C1 | GC-1000 best 1-rule accuracy | 0.710 | 0.717 | 0.002 | NO |
| C1 | Transfer AUC (position-aligned) | 0.497 | 0.492 | 0.05 | YES |
| C2 | D5 flag rate at pi=0.50 | 1.00 | 1.00 | 0.02 | YES |
| C2 | D5 false-positive rate at pi=0.70 | 0.000 | 0.000 | 0.01 | YES |
| C3 | DHL-614 best ROC-AUC | 0.773 | 0.771 | 0.015 | YES |
| C3 | GC-1000 best ROC-AUC | 0.791 | 0.791 | 0.015 | YES |
| C3 | LAR-24K best ROC-AUC | 0.9999 | 0.9998 | 0.001 | YES |
| C3 | Nemenyi CD (k=13, N=15) | 4.71 | 4.71 | 0.02 | YES |
| C4 | Resampling: significant wins | 0 | 0 | 0 | YES |
| C4 | Resampling: significant losses | 29 | 28 | 8 | YES |
| C4 | Resampling pooled dAUC (pp) | -0.67 | -1.30 | 0.35 | NO |
| C4 | NearMiss mean dAUC (pp) | -2.82 | -5.66 | 1.0 | NO |
| C4 | Platt Brier change %, LAR-24K HistGB | -27.5 | -21.3 | 8 | YES |
| C4 | Platt Brier change %, GC-1000 HistGB | -7.6 | -6.2 | 3 | YES |
| C4 | Platt Brier change %, DHL-614 HistGB | -10.6 | -11.0 | 3 | YES |
| C4 | Cost per applicant, default t=0.5 | 1.031 | 1.031 | 0.08 | YES |
| C4 | Cost per applicant, nested t* | 0.561 | 0.565 | 0.04 | YES |
| C4 | Nested cost reduction % | 45.6 | 45.2 | 4 | YES |
| C4 | Mean nested threshold | 0.81 | 0.82 | 0.04 | YES |
| C3 | DHL-614: best vs runner-up NOT significant (NB) | True | True |  | YES |
| C3 | GC-1000: best vs runner-up NOT significant (NB) | True | True |  | YES |
| C3 | LAR-24K: best vs runner-up NOT significant (NB) | True | True |  | YES |

All tables are in `tables/`, all figures in `figures/`, every headline number in `results_summary.json`.
