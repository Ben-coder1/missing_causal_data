# paper_replication_r1000_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario I, correct

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | -1.76 | 2.96 |  |  | 0 | -1.77 | 2.84 | 85.5 |
| MI | 1000 | 0.12 | 2.54 |  |  | 0 | -0.04 | 2.36 | 95.5 |
| ICE-A | 1000 | 0.18 | 2.14 |  |  | 0 | 0.09 | 2.14 | 95.1 |
| IPW-A | 1000 | 0.14 | 2.67 |  |  | 0 | 0.11 | 2.56 | 94.4 |
| TMLE-A | 1000 | 0.14 | 2.67 | 2.63 | 94.6 | 1000 | 0.12 | 2.55 | 94.5 |

## Scenario I, misspecified outcome

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | -1.76 | 2.96 |  |  | 0 | -1.78 | 2.83 | 86.0 |
| MI | 1000 | 0.12 | 2.54 |  |  | 0 | 0.00 | 2.36 | 95.4 |
| ICE-A | 1000 | -2.67 | 1.81 |  |  | 0 | -2.71 | 1.89 | 68.1 |
| IPW-A | 1000 | 0.14 | 2.67 |  |  | 0 | 0.11 | 2.56 | 94.4 |
| TMLE-A | 1000 | 0.14 | 2.67 | 2.65 | 94.8 | 1000 | 0.11 | 2.56 | 94.5 |

## Scenario I, misspecified exposure

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | -1.76 | 2.60 |  |  | 0 | -1.77 | 2.85 | 85.7 |
| MI | 1000 | 0.06 | 2.30 |  |  | 0 | -0.04 | 2.37 | 95.4 |
| ICE-A | 1000 | 0.18 | 2.14 |  |  | 0 | 0.09 | 2.14 | 95.1 |
| IPW-A | 1000 | -5.03 | 2.19 |  |  | 0 | -4.99 | 2.13 | 34.6 |
| TMLE-A | 1000 | 0.13 | 2.43 | 1.98 | 88.3 | 1000 | 0.11 | 2.38 | 94.4 |

## Scenario II, correct

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 1.86 | 1.73 |  |  | 0 | 1.85 | 1.79 | 81.8 |
| MI | 1000 | -1.00 | 1.43 |  |  | 0 | -1.12 | 1.50 | 86.5 |
| ICE-A | 1000 | 0.05 | 1.73 |  |  | 0 | 0.04 | 1.78 | 93.7 |
| IPW-A | 1000 | 0.04 | 1.84 |  |  | 0 | 0.01 | 1.88 | 94.4 |
| TMLE-A | 1000 | 0.04 | 1.84 | 1.81 | 94.0 | 1000 | 0.06 | 1.87 | 94.2 |

## Scenario II, misspecified outcome

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 1.86 | 1.73 |  |  | 0 | 1.76 | 1.81 | 83.0 |
| MI | 1000 | -1.00 | 1.43 |  |  | 0 | -1.11 | 1.52 | 87.7 |
| ICE-A | 1000 | -1.99 | 1.61 |  |  | 0 | -1.96 | 1.69 | 75.7 |
| IPW-A | 1000 | 0.04 | 1.84 |  |  | 0 | 0.01 | 1.88 | 94.4 |
| TMLE-A | 1000 | 0.04 | 1.84 | 1.83 | 94.3 | 1000 | 0.04 | 1.87 | 94.7 |

## Scenario II, misspecified exposure

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 1.86 | 1.72 |  |  | 0 | 1.85 | 1.79 | 81.8 |
| MI | 1000 | -1.00 | 1.43 |  |  | 0 | -1.12 | 1.50 | 86.6 |
| ICE-A | 1000 | 0.05 | 1.73 |  |  | 0 | 0.04 | 1.78 | 93.7 |
| IPW-A | 1000 | -2.60 | 1.79 |  |  | 0 | -2.60 | 1.80 | 65.3 |
| TMLE-A | 1000 | 0.04 | 1.82 | 1.64 | 92.1 | 1000 | 0.06 | 1.84 | 94.2 |

## Scenario III, correct

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 3.85 | 1.88 |  |  | 0 | 3.87 | 2.00 | 50.1 |
| MI | 1000 | -1.63 | 1.39 |  |  | 0 | -1.59 | 1.47 | 78.5 |
| ICE-B | 1000 | -0.01 | 1.87 |  |  | 0 | 0.00 | 1.98 | 93.4 |
| IPW-B | 1000 | 0.00 | 2.01 |  |  | 0 | -0.03 | 2.11 | 94.1 |
| TMLE-B | 1000 | 0.00 | 2.01 | 2.02 | 95.1 | 1000 | 0.03 | 2.09 | 93.7 |

## Scenario III, misspecified outcome

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 3.85 | 1.88 |  |  | 0 | 3.87 | 2.00 | 50.1 |
| MI | 1000 | -1.63 | 1.39 |  |  | 0 | -1.59 | 1.47 | 79.3 |
| ICE-B | 1000 | -1.66 | 1.82 |  |  | 0 | -1.63 | 1.91 | 83.3 |
| IPW-B | 1000 | 0.00 | 2.01 |  |  | 0 | -0.03 | 2.11 | 94.1 |
| TMLE-B | 1000 | 0.00 | 2.01 | 2.05 | 95.6 | 1000 | 0.01 | 2.10 | 93.7 |

## Scenario III, misspecified exposure

Truth 0.2876.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs | Paper bias | Paper SE | Paper CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CC | 1000 | 3.85 | 1.88 |  |  | 0 | 3.88 | 2.00 | 50.0 |
| MI | 1000 | -1.62 | 1.39 |  |  | 0 | -1.59 | 1.47 | 78.5 |
| ICE-B | 1000 | -0.01 | 1.87 |  |  | 0 | 0.00 | 1.98 | 93.4 |
| IPW-B | 1000 | -1.42 | 2.04 |  |  | 0 | -1.40 | 2.11 | 88.1 |
| TMLE-B | 1000 | 0.00 | 2.02 | 1.97 | 94.8 | 1000 | 0.03 | 2.10 | 93.9 |
