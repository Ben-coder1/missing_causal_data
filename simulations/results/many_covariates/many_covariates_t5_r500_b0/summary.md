# many_covariates_t5_r500_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario K10t-linear, main effects, n = 100

Truth 0.6425.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.68 | 10.03 | 8.77 | 89.0 | 500 |
| TMLE-A (spline) | 500 | -0.43 | 8.77 | 7.05 | 88.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.46 | 8.71 | 5.92 | 81.2 | 500 |
| TMLE-A (spline_int3) | 500 | -0.45 | 8.59 | 5.20 | 75.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | -2.42 | 20.86 | 13729861900391.49 | 95.4 | 500 |
| CVTMLE-A (spline) | 500 | 0.26 | 9.43 | 9.88 | 95.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.17 | 12.08 | 15.17 | 95.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.15 | 15.29 | 22.23 | 96.0 | 500 |

## Scenario K10t-linear, true outcome, n = 100

Truth 0.6425.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.53 | 10.03 | 8.70 | 89.0 | 500 |
| TMLE-A (spline) | 500 | 0.02 | 8.79 | 7.00 | 88.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.02 | 8.72 | 5.89 | 81.0 | 500 |
| TMLE-A (spline_int3) | 500 | 0.06 | 8.59 | 5.17 | 76.0 | 500 |
| CVTMLE-A (logistic_main) | 500 | -2.63 | 20.99 | 13729866170807.16 | 95.2 | 500 |
| CVTMLE-A (spline) | 500 | 0.57 | 9.44 | 9.88 | 94.2 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.38 | 12.14 | 15.23 | 95.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.05 | 15.37 | 22.32 | 96.0 | 500 |

## Scenario K10t-linear, main effects, n = 500

Truth 0.6425.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.19 | 4.28 | 4.19 | 94.2 | 500 |
| TMLE-A (spline) | 500 | -0.14 | 4.01 | 3.68 | 93.6 | 500 |
| TMLE-A (spline_int2) | 500 | -0.24 | 4.15 | 3.57 | 90.0 | 500 |
| TMLE-A (spline_int3) | 500 | -0.35 | 4.16 | 3.24 | 86.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.37 | 4.79 | 4.97 | 96.4 | 500 |
| CVTMLE-A (spline) | 500 | -0.06 | 4.13 | 4.08 | 95.2 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.02 | 4.93 | 5.55 | 97.8 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.13 | 7.57 | 9.86 | 98.8 | 500 |

## Scenario K10t-linear, true outcome, n = 500

Truth 0.6425.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.24 | 4.22 | 4.14 | 93.6 | 500 |
| TMLE-A (spline) | 500 | 0.20 | 4.03 | 3.66 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.09 | 4.16 | 3.55 | 89.2 | 500 |
| TMLE-A (spline_int3) | 500 | 0.08 | 4.17 | 3.22 | 86.0 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.23 | 4.69 | 4.93 | 95.4 | 500 |
| CVTMLE-A (spline) | 500 | 0.20 | 4.16 | 4.06 | 95.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.01 | 4.94 | 5.52 | 97.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.32 | 7.59 | 9.79 | 99.0 | 500 |

## Scenario K10t-additive, main effects, n = 100

Truth 0.5651.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 8.65 | 11.23 | 9.86 | 78.0 | 500 |
| TMLE-A (spline) | 500 | 6.38 | 9.52 | 7.45 | 76.0 | 500 |
| TMLE-A (spline_int2) | 500 | 6.47 | 9.40 | 5.90 | 67.2 | 500 |
| TMLE-A (spline_int3) | 500 | 6.91 | 9.24 | 5.00 | 58.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | 11.39 | 21.68 | 71.49 | 92.6 | 500 |
| CVTMLE-A (spline) | 500 | 6.89 | 10.88 | 11.48 | 89.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 5.28 | 14.70 | 18.74 | 93.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 4.72 | 17.92 | 28.87 | 94.0 | 500 |

## Scenario K10t-additive, true outcome, n = 100

Truth 0.5651.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 2.53 | 11.20 | 9.25 | 85.6 | 500 |
| TMLE-A (spline) | 500 | 2.07 | 9.75 | 7.25 | 82.8 | 500 |
| TMLE-A (spline_int2) | 500 | 2.04 | 9.61 | 5.86 | 75.0 | 500 |
| TMLE-A (spline_int3) | 500 | 2.16 | 9.45 | 5.08 | 69.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | 4.98 | 20.79 | 67.45 | 95.0 | 500 |
| CVTMLE-A (spline) | 500 | 3.26 | 10.80 | 11.00 | 91.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 2.84 | 13.93 | 17.55 | 93.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 2.74 | 16.84 | 27.01 | 95.2 | 500 |

## Scenario K10t-additive, main effects, n = 500

Truth 0.5651.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 9.08 | 4.28 | 4.42 | 45.0 | 500 |
| TMLE-A (spline) | 500 | 5.62 | 4.26 | 4.07 | 70.6 | 500 |
| TMLE-A (spline_int2) | 500 | 5.06 | 4.36 | 3.89 | 71.0 | 500 |
| TMLE-A (spline_int3) | 500 | 5.62 | 4.23 | 3.37 | 58.0 | 500 |
| CVTMLE-A (logistic_main) | 500 | 10.01 | 5.94 | 5.63 | 55.0 | 500 |
| CVTMLE-A (spline) | 500 | 5.28 | 4.58 | 4.69 | 78.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 2.88 | 6.46 | 7.52 | 94.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.71 | 10.93 | 15.76 | 98.0 | 500 |

## Scenario K10t-additive, true outcome, n = 500

Truth 0.5651.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.85 | 4.34 | 4.07 | 92.2 | 500 |
| TMLE-A (spline) | 500 | 0.65 | 4.43 | 3.89 | 91.2 | 500 |
| TMLE-A (spline_int2) | 500 | 0.66 | 4.48 | 3.74 | 89.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.70 | 4.40 | 3.30 | 85.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | 1.05 | 5.16 | 4.85 | 93.6 | 500 |
| CVTMLE-A (spline) | 500 | 0.68 | 4.68 | 4.43 | 92.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.36 | 6.13 | 6.79 | 96.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.09 | 9.68 | 13.87 | 99.4 | 500 |

## Scenario K10t-interactions, main effects, n = 100

Truth 0.6112.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 6.12 | 9.95 | 9.06 | 83.0 | 500 |
| TMLE-A (spline) | 500 | 5.45 | 8.50 | 7.16 | 80.8 | 500 |
| TMLE-A (spline_int2) | 500 | 5.08 | 8.39 | 5.89 | 74.4 | 500 |
| TMLE-A (spline_int3) | 500 | 5.29 | 8.22 | 5.06 | 67.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | 8.48 | 19.90 | 50.09 | 94.0 | 500 |
| CVTMLE-A (spline) | 500 | 6.52 | 9.66 | 10.38 | 88.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 5.49 | 12.97 | 16.83 | 91.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 4.58 | 16.32 | 26.08 | 93.2 | 500 |

## Scenario K10t-interactions, true outcome, n = 100

Truth 0.6112.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 1.36 | 9.53 | 8.39 | 87.4 | 500 |
| TMLE-A (spline) | 500 | 1.30 | 8.52 | 6.92 | 85.4 | 500 |
| TMLE-A (spline_int2) | 500 | 1.19 | 8.46 | 5.86 | 81.2 | 500 |
| TMLE-A (spline_int3) | 500 | 1.33 | 8.31 | 5.18 | 76.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | 3.58 | 19.12 | 44.10 | 96.2 | 500 |
| CVTMLE-A (spline) | 500 | 2.69 | 9.76 | 10.15 | 91.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | 2.12 | 12.91 | 16.05 | 93.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 1.60 | 15.95 | 24.36 | 93.6 | 500 |

## Scenario K10t-interactions, main effects, n = 500

Truth 0.6112.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 6.61 | 4.14 | 4.02 | 60.8 | 500 |
| TMLE-A (spline) | 500 | 5.45 | 3.99 | 3.71 | 67.0 | 500 |
| TMLE-A (spline_int2) | 500 | 4.16 | 4.11 | 3.56 | 75.0 | 500 |
| TMLE-A (spline_int3) | 500 | 3.85 | 4.13 | 3.26 | 71.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | 7.27 | 4.92 | 4.79 | 66.2 | 500 |
| CVTMLE-A (spline) | 500 | 5.67 | 4.14 | 4.14 | 71.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 4.07 | 4.95 | 5.46 | 89.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 2.59 | 7.15 | 9.12 | 96.2 | 500 |

## Scenario K10t-interactions, true outcome, n = 500

Truth 0.6112.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.28 | 4.17 | 3.81 | 91.4 | 500 |
| TMLE-A (spline) | 500 | 0.24 | 4.14 | 3.63 | 90.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.19 | 4.26 | 3.50 | 88.6 | 500 |
| TMLE-A (spline_int3) | 500 | 0.15 | 4.27 | 3.23 | 85.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.50 | 4.86 | 4.47 | 93.4 | 500 |
| CVTMLE-A (spline) | 500 | 0.37 | 4.28 | 4.05 | 92.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.17 | 5.06 | 5.27 | 95.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.06 | 6.94 | 8.58 | 98.0 | 500 |
