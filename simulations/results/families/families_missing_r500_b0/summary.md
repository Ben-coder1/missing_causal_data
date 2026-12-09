# families_missing_r500_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario D2-I-miss15, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.93 | 2.07 | 1.95 | 89.8 | 500 |
| TMLE-A (spline) | 500 | -0.09 | 1.96 | 1.81 | 93.4 | 500 |
| TMLE-A (spline_int2) | 500 | 0.15 | 2.15 | 2.07 | 95.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.18 | 2.13 | 2.06 | 95.4 | 500 |

## Scenario D2-I-miss15, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.12 | 1.99 | 1.95 | 95.0 | 500 |
| TMLE-A (spline) | 500 | 0.11 | 1.94 | 1.81 | 94.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.16 | 2.15 | 2.07 | 94.8 | 500 |
| TMLE-A (spline_int3) | 500 | 0.16 | 2.13 | 2.05 | 95.0 | 500 |

## Scenario D2-I, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -1.00 | 2.22 | 2.11 | 92.8 | 500 |
| TMLE-A (spline) | 500 | -0.22 | 2.12 | 1.97 | 93.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.03 | 2.25 | 2.22 | 95.2 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.21 | 95.0 | 500 |

## Scenario D2-I, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.03 | 2.15 | 2.11 | 94.0 | 500 |
| TMLE-A (spline) | 500 | 0.01 | 2.09 | 1.97 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.01 | 2.24 | 2.20 | 95.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.20 | 95.4 | 500 |

## Scenario D2-I-miss50, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.86 | 2.71 | 2.47 | 90.0 | 500 |
| TMLE-A (spline) | 500 | -0.25 | 2.62 | 2.36 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.06 | 2.78 | 2.58 | 94.8 | 500 |
| TMLE-A (spline_int3) | 500 | -0.04 | 2.77 | 2.58 | 95.4 | 500 |

## Scenario D2-I-miss50, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.13 | 2.64 | 2.47 | 92.8 | 500 |
| TMLE-A (spline) | 500 | 0.04 | 2.58 | 2.35 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.03 | 2.75 | 2.56 | 94.6 | 500 |
| TMLE-A (spline_int3) | 500 | 0.03 | 2.75 | 2.56 | 94.8 | 500 |
