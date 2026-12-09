# many_covariates_large_n_r250_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario K10-interactions, main effects, n = 5,000

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 7.14 | 1.21 | 1.23 | 0.0 | 250 |
| TMLE-A (mlp) | 250 | 3.44 | 1.33 | 1.25 | 22.4 | 250 |
| TMLE-A (spline) | 250 | 5.97 | 1.24 | 1.25 | 0.0 | 250 |
| TMLE-A (spline_int2) | 250 | 2.11 | 1.34 | 1.35 | 68.4 | 250 |
| TMLE-A (spline_int3) | 250 | 1.66 | 1.40 | 1.36 | 76.8 | 250 |
| CVTMLE-A (logistic_main) | 250 | 7.17 | 1.20 | 1.25 | 0.0 | 250 |
| CVTMLE-A (mlp) | 250 | 3.73 | 1.29 | 1.29 | 15.2 | 250 |
| CVTMLE-A (spline) | 250 | 5.99 | 1.24 | 1.27 | 0.0 | 250 |
| CVTMLE-A (spline_int2) | 250 | 1.87 | 1.39 | 1.51 | 78.8 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.33 | 1.71 | 1.99 | 95.6 | 250 |

## Scenario K10-interactions, true outcome, n = 5,000

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | -0.06 | 1.24 | 1.19 | 92.8 | 250 |
| TMLE-A (mlp) | 250 | -0.08 | 1.25 | 1.21 | 94.0 | 250 |
| TMLE-A (spline) | 250 | -0.05 | 1.26 | 1.22 | 94.8 | 250 |
| TMLE-A (spline_int2) | 250 | -0.08 | 1.30 | 1.29 | 94.0 | 250 |
| TMLE-A (spline_int3) | 250 | -0.08 | 1.33 | 1.29 | 92.8 | 250 |
| CVTMLE-A (logistic_main) | 250 | -0.05 | 1.23 | 1.20 | 94.0 | 250 |
| CVTMLE-A (mlp) | 250 | -0.06 | 1.25 | 1.25 | 96.0 | 250 |
| CVTMLE-A (spline) | 250 | -0.04 | 1.25 | 1.24 | 95.2 | 250 |
| CVTMLE-A (spline_int2) | 250 | -0.09 | 1.33 | 1.42 | 95.6 | 250 |
| CVTMLE-A (spline_int3) | 250 | -0.14 | 1.54 | 1.77 | 97.6 | 250 |

## Scenario K10-interactions, main effects, n = 10,000

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 7.25 | 0.88 | 0.87 | 0.0 | 250 |
| TMLE-A (mlp) | 250 | 2.59 | 1.04 | 0.92 | 23.6 | 250 |
| TMLE-A (spline) | 250 | 6.08 | 0.90 | 0.89 | 0.0 | 250 |
| TMLE-A (spline_int2) | 250 | 1.74 | 1.00 | 0.99 | 60.4 | 250 |
| TMLE-A (spline_int3) | 250 | 1.32 | 0.99 | 1.01 | 74.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 7.26 | 0.88 | 0.87 | 0.0 | 250 |
| CVTMLE-A (mlp) | 250 | 2.72 | 0.96 | 0.94 | 19.6 | 250 |
| CVTMLE-A (spline) | 250 | 6.09 | 0.90 | 0.89 | 0.0 | 250 |
| CVTMLE-A (spline_int2) | 250 | 1.60 | 1.02 | 1.05 | 68.0 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.44 | 1.12 | 1.27 | 95.2 | 250 |

## Scenario K10-interactions, true outcome, n = 10,000

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 0.07 | 0.92 | 0.84 | 92.8 | 250 |
| TMLE-A (mlp) | 250 | 0.05 | 0.95 | 0.89 | 94.4 | 250 |
| TMLE-A (spline) | 250 | 0.06 | 0.92 | 0.86 | 94.0 | 250 |
| TMLE-A (spline_int2) | 250 | 0.08 | 0.99 | 0.94 | 94.8 | 250 |
| TMLE-A (spline_int3) | 250 | 0.11 | 0.98 | 0.95 | 94.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 0.08 | 0.92 | 0.85 | 93.2 | 250 |
| CVTMLE-A (mlp) | 250 | 0.05 | 0.94 | 0.91 | 95.6 | 250 |
| CVTMLE-A (spline) | 250 | 0.07 | 0.92 | 0.87 | 94.4 | 250 |
| CVTMLE-A (spline_int2) | 250 | 0.08 | 1.00 | 0.99 | 96.0 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.13 | 1.05 | 1.14 | 98.0 | 250 |

## Scenario K10-smooth, main effects, n = 5,000

Truth 0.5860.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 8.82 | 1.14 | 1.32 | 0.0 | 250 |
| TMLE-A (mlp) | 250 | 6.48 | 1.23 | 1.24 | 0.0 | 250 |
| TMLE-A (spline) | 250 | 6.74 | 1.14 | 1.30 | 0.0 | 250 |
| TMLE-A (spline_int2) | 250 | 2.65 | 1.26 | 1.42 | 51.6 | 250 |
| TMLE-A (spline_int3) | 250 | 2.03 | 1.32 | 1.42 | 75.2 | 250 |
| CVTMLE-A (logistic_main) | 250 | 8.87 | 1.14 | 1.34 | 0.0 | 250 |
| CVTMLE-A (mlp) | 250 | 6.76 | 1.16 | 1.28 | 0.0 | 250 |
| CVTMLE-A (spline) | 250 | 6.80 | 1.14 | 1.33 | 0.0 | 250 |
| CVTMLE-A (spline_int2) | 250 | 2.40 | 1.32 | 1.62 | 73.6 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.40 | 1.78 | 2.24 | 98.0 | 250 |

## Scenario K10-smooth, true outcome, n = 5,000

Truth 0.5860.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 0.19 | 1.21 | 1.23 | 92.4 | 250 |
| TMLE-A (mlp) | 250 | 0.19 | 1.22 | 1.19 | 93.2 | 250 |
| TMLE-A (spline) | 250 | 0.18 | 1.19 | 1.25 | 94.0 | 250 |
| TMLE-A (spline_int2) | 250 | 0.16 | 1.25 | 1.34 | 94.4 | 250 |
| TMLE-A (spline_int3) | 250 | 0.12 | 1.31 | 1.33 | 94.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 0.20 | 1.22 | 1.24 | 92.4 | 250 |
| CVTMLE-A (mlp) | 250 | 0.20 | 1.21 | 1.22 | 92.8 | 250 |
| CVTMLE-A (spline) | 250 | 0.19 | 1.19 | 1.27 | 94.8 | 250 |
| CVTMLE-A (spline_int2) | 250 | 0.17 | 1.29 | 1.51 | 96.0 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.12 | 1.67 | 2.02 | 96.8 | 250 |

## Scenario K10-smooth, main effects, n = 10,000

Truth 0.5860.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 8.70 | 0.92 | 0.94 | 0.0 | 250 |
| TMLE-A (mlp) | 250 | 4.80 | 1.18 | 0.90 | 0.4 | 250 |
| TMLE-A (spline) | 250 | 6.56 | 0.93 | 0.93 | 0.0 | 250 |
| TMLE-A (spline_int2) | 250 | 2.01 | 1.01 | 1.03 | 49.2 | 250 |
| TMLE-A (spline_int3) | 250 | 1.35 | 1.04 | 1.04 | 74.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 8.73 | 0.92 | 0.94 | 0.0 | 250 |
| CVTMLE-A (mlp) | 250 | 5.34 | 1.02 | 0.92 | 0.0 | 250 |
| CVTMLE-A (spline) | 250 | 6.60 | 0.94 | 0.93 | 0.0 | 250 |
| CVTMLE-A (spline_int2) | 250 | 1.83 | 1.04 | 1.12 | 60.8 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.20 | 1.25 | 1.41 | 97.2 | 250 |

## Scenario K10-smooth, true outcome, n = 10,000

Truth 0.5860.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 0.01 | 0.94 | 0.87 | 94.4 | 250 |
| TMLE-A (mlp) | 250 | -0.00 | 0.99 | 0.87 | 92.8 | 250 |
| TMLE-A (spline) | 250 | 0.02 | 0.93 | 0.89 | 94.8 | 250 |
| TMLE-A (spline_int2) | 250 | 0.00 | 1.00 | 0.97 | 95.6 | 250 |
| TMLE-A (spline_int3) | 250 | -0.01 | 1.03 | 0.98 | 94.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 0.02 | 0.94 | 0.87 | 95.2 | 250 |
| CVTMLE-A (mlp) | 250 | 0.02 | 0.97 | 0.88 | 95.2 | 250 |
| CVTMLE-A (spline) | 250 | 0.02 | 0.93 | 0.90 | 95.2 | 250 |
| CVTMLE-A (spline_int2) | 250 | 0.02 | 1.03 | 1.04 | 96.0 | 250 |
| CVTMLE-A (spline_int3) | 250 | 0.03 | 1.33 | 1.29 | 96.8 | 250 |

## Scenario K10-riskscore, main effects, n = 5,000

Truth 0.6262.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 4.17 | 1.61 | 1.51 | 22.4 | 250 |
| TMLE-A (mlp) | 250 | 2.81 | 1.40 | 1.24 | 38.0 | 250 |
| TMLE-A (spline) | 250 | 3.82 | 1.51 | 1.45 | 27.2 | 250 |
| TMLE-A (spline_int2) | 250 | 3.28 | 1.61 | 1.61 | 47.2 | 250 |
| TMLE-A (spline_int3) | 250 | 1.83 | 1.53 | 1.38 | 72.4 | 250 |
| CVTMLE-A (logistic_main) | 250 | 4.25 | 1.63 | 1.55 | 22.4 | 250 |
| CVTMLE-A (mlp) | 250 | 2.83 | 1.40 | 1.26 | 36.8 | 250 |
| CVTMLE-A (spline) | 250 | 3.89 | 1.54 | 1.49 | 27.6 | 250 |
| CVTMLE-A (spline_int2) | 250 | 4.06 | 1.83 | 2.03 | 47.6 | 250 |
| CVTMLE-A (spline_int3) | 250 | 2.96 | 2.37 | 2.64 | 85.6 | 250 |

## Scenario K10-riskscore, true outcome, n = 5,000

Truth 0.6262.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | -0.14 | 1.45 | 1.32 | 92.4 | 250 |
| TMLE-A (mlp) | 250 | -0.12 | 1.37 | 1.19 | 90.8 | 250 |
| TMLE-A (spline) | 250 | -0.14 | 1.43 | 1.30 | 92.4 | 250 |
| TMLE-A (spline_int2) | 250 | -0.12 | 1.55 | 1.44 | 94.0 | 250 |
| TMLE-A (spline_int3) | 250 | -0.13 | 1.53 | 1.33 | 91.2 | 250 |
| CVTMLE-A (logistic_main) | 250 | -0.14 | 1.46 | 1.34 | 92.8 | 250 |
| CVTMLE-A (mlp) | 250 | -0.12 | 1.37 | 1.21 | 92.8 | 250 |
| CVTMLE-A (spline) | 250 | -0.14 | 1.45 | 1.33 | 93.2 | 250 |
| CVTMLE-A (spline_int2) | 250 | -0.17 | 1.69 | 1.73 | 96.4 | 250 |
| CVTMLE-A (spline_int3) | 250 | -0.23 | 2.07 | 2.29 | 96.8 | 250 |

## Scenario K10-riskscore, main effects, n = 10,000

Truth 0.6262.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | 4.29 | 1.04 | 1.07 | 0.8 | 250 |
| TMLE-A (mlp) | 250 | 2.67 | 0.94 | 0.91 | 17.6 | 250 |
| TMLE-A (spline) | 250 | 4.05 | 1.01 | 1.05 | 2.0 | 250 |
| TMLE-A (spline_int2) | 250 | 3.37 | 1.12 | 1.19 | 16.8 | 250 |
| TMLE-A (spline_int3) | 250 | 1.58 | 0.97 | 1.00 | 64.0 | 250 |
| CVTMLE-A (logistic_main) | 250 | 4.33 | 1.05 | 1.08 | 0.8 | 250 |
| CVTMLE-A (mlp) | 250 | 2.77 | 0.90 | 0.92 | 15.2 | 250 |
| CVTMLE-A (spline) | 250 | 4.10 | 1.02 | 1.07 | 1.6 | 250 |
| CVTMLE-A (spline_int2) | 250 | 3.90 | 1.25 | 1.37 | 13.2 | 250 |
| CVTMLE-A (spline_int3) | 250 | 2.15 | 1.60 | 1.50 | 68.4 | 250 |

## Scenario K10-riskscore, true outcome, n = 10,000

Truth 0.6262.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 250 | -0.02 | 0.94 | 0.93 | 95.2 | 250 |
| TMLE-A (mlp) | 250 | -0.03 | 0.88 | 0.87 | 96.8 | 250 |
| TMLE-A (spline) | 250 | -0.02 | 0.95 | 0.93 | 94.0 | 250 |
| TMLE-A (spline_int2) | 250 | -0.07 | 1.07 | 1.06 | 95.2 | 250 |
| TMLE-A (spline_int3) | 250 | -0.04 | 0.96 | 0.96 | 96.0 | 250 |
| CVTMLE-A (logistic_main) | 250 | -0.02 | 0.94 | 0.93 | 95.2 | 250 |
| CVTMLE-A (mlp) | 250 | -0.03 | 0.89 | 0.88 | 97.2 | 250 |
| CVTMLE-A (spline) | 250 | -0.02 | 0.95 | 0.94 | 94.8 | 250 |
| CVTMLE-A (spline_int2) | 250 | -0.07 | 1.15 | 1.17 | 96.4 | 250 |
| CVTMLE-A (spline_int3) | 250 | -0.07 | 1.18 | 1.30 | 97.2 | 250 |
