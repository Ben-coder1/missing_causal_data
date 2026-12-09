# families_tmle_and_cv_r500_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario D1-I, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.14 | 2.11 | 2.17 | 95.0 | 500 |
| TMLE-A (spline) | 500 | -0.10 | 2.07 | 2.11 | 95.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.05 | 2.08 | 2.12 | 94.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.05 | 2.08 | 2.12 | 94.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.14 | 2.13 | 2.20 | 95.4 | 500 |
| CVTMLE-A (spline) | 500 | -0.10 | 2.08 | 2.13 | 95.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.04 | 2.11 | 2.17 | 95.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.03 | 2.11 | 2.17 | 95.2 | 500 |

## Scenario D1-I, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.13 | 2.11 | 2.16 | 94.8 | 500 |
| TMLE-A (spline) | 500 | -0.13 | 2.08 | 2.10 | 94.6 | 500 |
| TMLE-A (spline_int2) | 500 | -0.12 | 2.09 | 2.11 | 94.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.12 | 2.09 | 2.11 | 94.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.13 | 2.13 | 2.19 | 95.2 | 500 |
| CVTMLE-A (spline) | 500 | -0.14 | 2.09 | 2.12 | 95.2 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.13 | 2.11 | 2.16 | 95.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.13 | 2.12 | 2.16 | 95.0 | 500 |

## Scenario D1-IA, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.01 | 1.82 | 1.75 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.02 | 1.81 | 1.74 | 94.2 | 500 |
| TMLE-A (spline_int2) | 500 | 0.05 | 1.80 | 1.74 | 94.0 | 500 |
| TMLE-A (spline_int3) | 500 | 0.05 | 1.81 | 1.74 | 93.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.02 | 1.82 | 1.76 | 93.8 | 500 |
| CVTMLE-A (spline) | 500 | 0.02 | 1.82 | 1.75 | 93.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.05 | 1.82 | 1.76 | 94.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.05 | 1.82 | 1.76 | 94.2 | 500 |

## Scenario D1-IA, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.01 | 1.81 | 1.74 | 93.8 | 500 |
| TMLE-A (spline) | 500 | 0.01 | 1.81 | 1.73 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.01 | 1.81 | 1.73 | 93.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.01 | 1.81 | 1.73 | 93.4 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.01 | 1.82 | 1.75 | 94.0 | 500 |
| CVTMLE-A (spline) | 500 | 0.01 | 1.82 | 1.75 | 93.4 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.01 | 1.82 | 1.75 | 94.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.01 | 1.82 | 1.75 | 94.0 | 500 |

## Scenario D1-IB, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.08 | 1.91 | 1.96 | 95.0 | 500 |
| TMLE-B (spline) | 500 | -0.05 | 1.90 | 1.94 | 95.2 | 500 |
| TMLE-B (spline_int2) | 500 | -0.01 | 1.90 | 1.94 | 95.4 | 500 |
| TMLE-B (spline_int3) | 500 | -0.02 | 1.90 | 1.94 | 95.4 | 500 |
| CVTMLE-B (logistic_main) | 500 | -0.08 | 1.90 | 1.98 | 95.6 | 500 |
| CVTMLE-B (spline) | 500 | -0.05 | 1.89 | 1.97 | 95.2 | 500 |
| CVTMLE-B (spline_int2) | 500 | -0.01 | 1.90 | 1.98 | 95.6 | 500 |
| CVTMLE-B (spline_int3) | 500 | -0.02 | 1.90 | 1.98 | 95.6 | 500 |

## Scenario D1-IB, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.06 | 1.91 | 1.95 | 94.4 | 500 |
| TMLE-B (spline) | 500 | -0.07 | 1.91 | 1.93 | 94.8 | 500 |
| TMLE-B (spline_int2) | 500 | -0.07 | 1.91 | 1.93 | 95.4 | 500 |
| TMLE-B (spline_int3) | 500 | -0.07 | 1.91 | 1.93 | 95.2 | 500 |
| CVTMLE-B (logistic_main) | 500 | -0.06 | 1.91 | 1.97 | 94.4 | 500 |
| CVTMLE-B (spline) | 500 | -0.07 | 1.90 | 1.96 | 95.0 | 500 |
| CVTMLE-B (spline_int2) | 500 | -0.06 | 1.91 | 1.97 | 95.2 | 500 |
| CVTMLE-B (spline_int3) | 500 | -0.07 | 1.91 | 1.97 | 95.4 | 500 |

## Scenario D2-I, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -1.00 | 2.22 | 2.11 | 92.8 | 500 |
| TMLE-A (spline) | 500 | -0.22 | 2.12 | 1.97 | 93.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.03 | 2.25 | 2.22 | 95.2 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.21 | 95.0 | 500 |
| CVTMLE-A (logistic_main) | 500 | -1.01 | 2.26 | 2.16 | 93.4 | 500 |
| CVTMLE-A (spline) | 500 | -0.22 | 2.13 | 1.99 | 93.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.00 | 2.29 | 2.27 | 95.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.05 | 2.28 | 2.28 | 95.8 | 500 |

## Scenario D2-I, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.03 | 2.15 | 2.11 | 94.0 | 500 |
| TMLE-A (spline) | 500 | 0.01 | 2.09 | 1.97 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.01 | 2.24 | 2.20 | 95.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.01 | 2.24 | 2.20 | 95.4 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.04 | 2.18 | 2.16 | 94.0 | 500 |
| CVTMLE-A (spline) | 500 | 0.01 | 2.10 | 1.98 | 93.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.02 | 2.27 | 2.25 | 95.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.02 | 2.27 | 2.25 | 95.2 | 500 |

## Scenario D2-IA, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.07 | 1.83 | 1.74 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.05 | 1.81 | 1.74 | 93.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.10 | 1.81 | 1.77 | 93.2 | 500 |
| TMLE-A (spline_int3) | 500 | 0.11 | 1.81 | 1.77 | 93.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.08 | 1.84 | 1.75 | 93.6 | 500 |
| CVTMLE-A (spline) | 500 | 0.05 | 1.81 | 1.75 | 93.4 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.11 | 1.82 | 1.80 | 93.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.12 | 1.81 | 1.80 | 94.2 | 500 |

## Scenario D2-IA, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.07 | 1.81 | 1.73 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.08 | 1.80 | 1.73 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.07 | 1.81 | 1.76 | 92.8 | 500 |
| TMLE-A (spline_int3) | 500 | 0.08 | 1.81 | 1.76 | 93.4 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.07 | 1.81 | 1.75 | 94.0 | 500 |
| CVTMLE-A (spline) | 500 | 0.08 | 1.80 | 1.74 | 93.4 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.08 | 1.81 | 1.79 | 94.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.09 | 1.81 | 1.79 | 94.0 | 500 |

## Scenario D2-IB, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.09 | 2.12 | 1.97 | 93.0 | 500 |
| TMLE-B (spline) | 500 | -0.01 | 2.09 | 1.97 | 93.6 | 500 |
| TMLE-B (spline_int2) | 500 | 0.08 | 2.08 | 2.01 | 94.6 | 500 |
| TMLE-B (spline_int3) | 500 | 0.09 | 2.08 | 2.01 | 94.6 | 500 |
| CVTMLE-B (logistic_main) | 500 | -0.11 | 2.14 | 2.00 | 93.0 | 500 |
| CVTMLE-B (spline) | 500 | -0.03 | 2.11 | 1.99 | 93.2 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.06 | 2.11 | 2.06 | 94.6 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.08 | 2.11 | 2.05 | 94.4 | 500 |

## Scenario D2-IB, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.03 | 2.08 | 1.96 | 93.4 | 500 |
| TMLE-B (spline) | 500 | 0.02 | 2.07 | 1.95 | 93.4 | 500 |
| TMLE-B (spline_int2) | 500 | 0.02 | 2.08 | 2.00 | 94.2 | 500 |
| TMLE-B (spline_int3) | 500 | 0.02 | 2.08 | 1.99 | 94.2 | 500 |
| CVTMLE-B (logistic_main) | 500 | 0.03 | 2.10 | 1.99 | 93.8 | 500 |
| CVTMLE-B (spline) | 500 | 0.02 | 2.09 | 1.98 | 93.6 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.02 | 2.12 | 2.04 | 94.2 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.02 | 2.11 | 2.04 | 94.2 | 500 |

## Scenario D3-I, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.01 | 2.10 | 2.11 | 96.6 | 500 |
| TMLE-A (spline) | 500 | 0.13 | 2.10 | 2.08 | 96.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.02 | 2.07 | 2.08 | 96.0 | 500 |
| TMLE-A (spline_int3) | 500 | 0.01 | 2.07 | 2.08 | 95.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.01 | 2.11 | 2.14 | 96.4 | 500 |
| CVTMLE-A (spline) | 500 | 0.16 | 2.11 | 2.10 | 96.2 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.08 | 2.07 | 2.12 | 96.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.07 | 2.07 | 2.13 | 96.4 | 500 |

## Scenario D3-I, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.03 | 2.06 | 2.07 | 96.0 | 500 |
| TMLE-A (spline) | 500 | -0.03 | 2.05 | 2.04 | 95.6 | 500 |
| TMLE-A (spline_int2) | 500 | -0.03 | 2.04 | 2.04 | 96.0 | 500 |
| TMLE-A (spline_int3) | 500 | -0.03 | 2.04 | 2.04 | 95.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.03 | 2.07 | 2.10 | 96.4 | 500 |
| CVTMLE-A (spline) | 500 | -0.04 | 2.07 | 2.07 | 95.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.04 | 2.05 | 2.09 | 96.2 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.04 | 2.05 | 2.10 | 96.0 | 500 |

## Scenario D3-IA, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.07 | 1.72 | 1.73 | 95.4 | 500 |
| TMLE-A (spline) | 500 | 0.12 | 1.69 | 1.73 | 95.4 | 500 |
| TMLE-A (spline_int2) | 500 | 0.04 | 1.68 | 1.72 | 96.0 | 500 |
| TMLE-A (spline_int3) | 500 | 0.03 | 1.68 | 1.72 | 95.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.08 | 1.73 | 1.74 | 95.2 | 500 |
| CVTMLE-A (spline) | 500 | 0.15 | 1.70 | 1.74 | 96.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.11 | 1.68 | 1.75 | 96.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.11 | 1.68 | 1.75 | 96.0 | 500 |

## Scenario D3-IA, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.02 | 1.67 | 1.68 | 95.6 | 500 |
| TMLE-A (spline) | 500 | 0.03 | 1.67 | 1.68 | 95.6 | 500 |
| TMLE-A (spline_int2) | 500 | 0.02 | 1.67 | 1.68 | 95.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.02 | 1.67 | 1.68 | 95.4 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.01 | 1.67 | 1.70 | 95.6 | 500 |
| CVTMLE-A (spline) | 500 | 0.02 | 1.67 | 1.70 | 95.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.01 | 1.68 | 1.70 | 95.8 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.01 | 1.68 | 1.71 | 95.8 | 500 |

## Scenario D3-IB, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.07 | 1.86 | 1.93 | 95.8 | 500 |
| TMLE-B (spline) | 500 | 0.08 | 1.83 | 1.93 | 96.2 | 500 |
| TMLE-B (spline_int2) | 500 | 0.01 | 1.82 | 1.92 | 95.8 | 500 |
| TMLE-B (spline_int3) | 500 | 0.00 | 1.82 | 1.92 | 95.8 | 500 |
| CVTMLE-B (logistic_main) | 500 | 0.09 | 1.87 | 1.95 | 95.6 | 500 |
| CVTMLE-B (spline) | 500 | 0.13 | 1.84 | 1.95 | 96.2 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.11 | 1.82 | 1.96 | 96.2 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.11 | 1.82 | 1.96 | 96.4 | 500 |

## Scenario D3-IB, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.01 | 1.80 | 1.88 | 96.0 | 500 |
| TMLE-B (spline) | 500 | 0.00 | 1.79 | 1.88 | 96.4 | 500 |
| TMLE-B (spline_int2) | 500 | 0.01 | 1.80 | 1.87 | 96.0 | 500 |
| TMLE-B (spline_int3) | 500 | 0.01 | 1.80 | 1.87 | 96.0 | 500 |
| CVTMLE-B (logistic_main) | 500 | 0.00 | 1.81 | 1.90 | 96.0 | 500 |
| CVTMLE-B (spline) | 500 | -0.00 | 1.80 | 1.90 | 96.4 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.00 | 1.81 | 1.91 | 96.2 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.01 | 1.81 | 1.91 | 96.2 | 500 |

## Scenario D4-I, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.19 | 1.88 | 1.80 | 94.4 | 500 |
| TMLE-A (spline) | 500 | -0.65 | 2.05 | 1.94 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.06 | 2.24 | 2.23 | 95.8 | 500 |
| TMLE-A (spline_int3) | 500 | -0.06 | 2.24 | 2.23 | 95.4 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.23 | 1.89 | 1.83 | 94.6 | 500 |
| CVTMLE-A (spline) | 500 | -0.63 | 2.06 | 1.96 | 92.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.00 | 2.29 | 2.29 | 96.0 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.03 | 2.29 | 2.30 | 96.0 | 500 |

## Scenario D4-I, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.02 | 2.01 | 1.75 | 92.0 | 500 |
| TMLE-A (spline) | 500 | 0.02 | 2.11 | 1.91 | 93.6 | 500 |
| TMLE-A (spline_int2) | 500 | 0.02 | 2.29 | 2.19 | 94.6 | 500 |
| TMLE-A (spline_int3) | 500 | 0.02 | 2.28 | 2.18 | 94.8 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.04 | 2.03 | 1.77 | 92.0 | 500 |
| CVTMLE-A (spline) | 500 | 0.03 | 2.13 | 1.93 | 93.6 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.03 | 2.34 | 2.25 | 94.4 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.03 | 2.34 | 2.26 | 94.8 | 500 |

## Scenario D4-IA, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.66 | 1.69 | 1.68 | 95.0 | 500 |
| TMLE-A (spline) | 500 | -0.35 | 1.74 | 1.72 | 95.4 | 500 |
| TMLE-A (spline_int2) | 500 | -0.07 | 1.77 | 1.77 | 95.4 | 500 |
| TMLE-A (spline_int3) | 500 | -0.08 | 1.76 | 1.77 | 95.6 | 500 |
| CVTMLE-A (logistic_main) | 500 | -0.62 | 1.69 | 1.70 | 94.6 | 500 |
| CVTMLE-A (spline) | 500 | -0.29 | 1.73 | 1.74 | 96.0 | 500 |
| CVTMLE-A (spline_int2) | 500 | 0.05 | 1.76 | 1.80 | 95.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | 0.05 | 1.76 | 1.80 | 95.6 | 500 |

## Scenario D4-IA, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.00 | 1.72 | 1.63 | 93.4 | 500 |
| TMLE-A (spline) | 500 | -0.01 | 1.74 | 1.68 | 93.2 | 500 |
| TMLE-A (spline_int2) | 500 | -0.01 | 1.76 | 1.71 | 93.8 | 500 |
| TMLE-A (spline_int3) | 500 | -0.02 | 1.76 | 1.71 | 94.2 | 500 |
| CVTMLE-A (logistic_main) | 500 | 0.01 | 1.72 | 1.64 | 93.4 | 500 |
| CVTMLE-A (spline) | 500 | 0.00 | 1.74 | 1.69 | 93.8 | 500 |
| CVTMLE-A (spline_int2) | 500 | -0.00 | 1.76 | 1.74 | 94.6 | 500 |
| CVTMLE-A (spline_int3) | 500 | -0.00 | 1.76 | 1.74 | 94.6 | 500 |

## Scenario D4-IB, main effects

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.69 | 1.80 | 1.90 | 94.2 | 500 |
| TMLE-B (spline) | 500 | -0.32 | 1.84 | 1.94 | 95.0 | 500 |
| TMLE-B (spline_int2) | 500 | -0.05 | 1.87 | 2.00 | 96.6 | 500 |
| TMLE-B (spline_int3) | 500 | -0.06 | 1.86 | 1.99 | 96.6 | 500 |
| CVTMLE-B (logistic_main) | 500 | -0.62 | 1.81 | 1.93 | 95.0 | 500 |
| CVTMLE-B (spline) | 500 | -0.25 | 1.84 | 1.97 | 95.8 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.11 | 1.88 | 2.05 | 97.0 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.12 | 1.87 | 2.05 | 97.0 | 500 |

## Scenario D4-IB, true outcome

Truth 0.4370.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.09 | 1.86 | 1.83 | 93.8 | 500 |
| TMLE-B (spline) | 500 | 0.08 | 1.87 | 1.88 | 95.0 | 500 |
| TMLE-B (spline_int2) | 500 | 0.09 | 1.90 | 1.93 | 95.6 | 500 |
| TMLE-B (spline_int3) | 500 | 0.09 | 1.89 | 1.93 | 95.6 | 500 |
| CVTMLE-B (logistic_main) | 500 | 0.10 | 1.87 | 1.86 | 95.2 | 500 |
| CVTMLE-B (spline) | 500 | 0.09 | 1.88 | 1.91 | 95.8 | 500 |
| CVTMLE-B (spline_int2) | 500 | 0.10 | 1.92 | 1.98 | 96.0 | 500 |
| CVTMLE-B (spline_int3) | 500 | 0.10 | 1.91 | 1.98 | 96.2 | 500 |
