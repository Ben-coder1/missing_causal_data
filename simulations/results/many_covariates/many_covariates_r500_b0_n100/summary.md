# many_covariates_r500_b0_n100

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario K10-linear, main effects

Truth 0.6421.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.63 | 10.39 | 8.91 | 87.8 | 500 |
| TMLE-A (spline) | 500 | -0.30 | 8.93 | 7.01 | 86.4 | 500 |
| TMLE-A (spline_int2) | 500 | -0.41 | 8.89 | 5.75 | 78.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.42 | 8.68 | 5.06 | 72.4 | 500 |
| CVTMLE-A (logistic_main) | 499 (1 failed) | -2.09 | 21.04 | 403550199739566374948054706946048.00 | 96.2 | 499 |
| CVTMLE-A (spline) | 500 | 0.48 | 9.92 | 10.05 | 93.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.31 | 13.25 | 15.71 | 93.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.18 | 16.32 | 22.91 | 95.4 | 500 |

## Scenario K10-linear, true outcome

Truth 0.6421.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.48 | 10.34 | 8.80 | 88.2 | 500 |
| TMLE-A (spline) | 500 | 0.12 | 8.94 | 6.95 | 85.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.04 | 8.90 | 5.72 | 79.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.09 | 8.68 | 5.04 | 72.4 | 500 |
| CVTMLE-A (logistic_main) | 499 (1 failed) | -2.43 | 21.18 | 403550147043103716237725428350976.00 | 96.0 | 499 |
| CVTMLE-A (spline) | 500 | 0.77 | 10.00 | 10.05 | 93.4 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.47 | 13.29 | 15.68 | 93.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.32 | 16.31 | 22.81 | 94.8 | 500 |

## Scenario K10-additive, main effects

Truth 0.5570.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 8.10 | 11.75 | 9.87 | 76.2 | 500 |
| TMLE-A (spline) | 500 | 5.74 | 10.09 | 7.36 | 74.4 | 500 |
| TMLE-A (spline_int2) | 500 | 6.14 | 10.01 | 5.67 | 62.6 | 500 |
| TMLE-A (spline_int3) | 500 | 6.66 | 9.75 | 4.85 | 54.6 | 500 |
| CVTMLE-A (logistic_main) | 498 (2 failed) | 8.16 | 22.16 | 101.19 | 90.6 | 498 |
| CVTMLE-A (spline) | 500 | 5.58 | 11.87 | 11.65 | 85.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | 3.73 | 16.42 | 19.27 | 90.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 3.33 | 19.93 | 28.64 | 91.8 | 500 |

## Scenario K10-additive, true outcome

Truth 0.5570.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 1.94 | 11.35 | 9.29 | 83.6 | 500 |
| TMLE-A (spline) | 500 | 1.64 | 10.14 | 7.14 | 80.8 | 500 |
| TMLE-A (spline_int2) | 500 | 1.84 | 10.10 | 5.65 | 72.0 | 500 |
| TMLE-A (spline_int3) | 500 | 2.05 | 9.83 | 4.95 | 66.2 | 500 |
| CVTMLE-A (logistic_main) | 498 (2 failed) | 1.65 | 21.63 | 94.86 | 93.8 | 498 |
| CVTMLE-A (spline) | 500 | 2.15 | 11.64 | 11.10 | 90.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 1.48 | 15.70 | 18.05 | 92.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 1.40 | 18.85 | 26.57 | 94.2 | 500 |

## Scenario K10-interactions, main effects

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 7.37 | 10.40 | 8.67 | 78.0 | 500 |
| TMLE-A (spline) | 500 | 6.53 | 9.04 | 7.00 | 75.8 | 500 |
| TMLE-A (spline_int2) | 500 | 6.26 | 8.96 | 5.64 | 68.0 | 500 |
| TMLE-A (spline_int3) | 500 | 6.41 | 8.78 | 4.87 | 61.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | 8.79 | 19.63 | 981061664674290841093942547566180644237862188720535108206652050572190941184.00 | 89.0 | 500 |
| CVTMLE-A (spline) | 500 | 7.74 | 9.98 | 10.34 | 84.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 6.92 | 12.84 | 16.58 | 90.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 6.06 | 15.68 | 24.90 | 92.6 | 500 |

## Scenario K10-interactions, true outcome

Truth 0.6093.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 2.16 | 10.23 | 8.16 | 85.4 | 500 |
| TMLE-A (spline) | 500 | 1.92 | 9.16 | 6.81 | 83.2 | 500 |
| TMLE-A (spline_int2) | 500 | 1.87 | 9.11 | 5.69 | 77.6 | 500 |
| TMLE-A (spline_int3) | 500 | 1.91 | 8.92 | 5.06 | 73.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | 3.09 | 19.66 | 981061664701142574946254742696702388055621473163355804957388296000972521472.00 | 91.2 | 500 |
| CVTMLE-A (spline) | 500 | 3.45 | 10.43 | 10.23 | 88.2 | 500 |
| CVTMLE-A (spline_int2) | 500 | 3.20 | 13.19 | 16.15 | 91.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 2.85 | 15.76 | 24.07 | 93.8 | 500 |
