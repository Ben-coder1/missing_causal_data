# families_missing_shape_r500_b0

Truth E(Y^a=1) is shown per scenario. Bias and SE are x 100; CP is % of 95% intervals covering the truth. Emp SE is the SD of the estimates across datasets.

## Scenario D1-IA, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.01 | 1.82 | 1.75 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.02 | 1.81 | 1.74 | 94.2 | 500 |
| TMLE-A (spline_int2) | 500 | 0.05 | 1.80 | 1.74 | 94.0 | 500 |
| TMLE-A (spline_int3) | 500 | 0.05 | 1.81 | 1.74 | 93.8 | 500 |

## Scenario D1-IA, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.01 | 1.81 | 1.74 | 93.8 | 500 |
| TMLE-A (spline) | 500 | 0.01 | 1.81 | 1.73 | 93.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.01 | 1.81 | 1.73 | 93.4 | 500 |
| TMLE-A (spline_int3) | 500 | 0.01 | 1.81 | 1.73 | 93.4 | 500 |

## Scenario D1-IA-nlmiss, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.00 | 1.76 | 1.76 | 95.0 | 500 |
| TMLE-A (spline) | 500 | -0.03 | 1.77 | 1.74 | 95.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.02 | 1.77 | 1.74 | 95.0 | 500 |
| TMLE-A (spline_int3) | 500 | -0.02 | 1.77 | 1.74 | 94.6 | 500 |

## Scenario D1-IA-nlmiss, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.06 | 1.77 | 1.75 | 95.0 | 500 |
| TMLE-A (spline) | 500 | -0.07 | 1.78 | 1.73 | 95.0 | 500 |
| TMLE-A (spline_int2) | 500 | -0.07 | 1.77 | 1.73 | 94.6 | 500 |
| TMLE-A (spline_int3) | 500 | -0.07 | 1.78 | 1.73 | 94.4 | 500 |

## Scenario D2-IA-linmiss, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.21 | 1.83 | 1.70 | 92.2 | 500 |
| TMLE-A (spline) | 500 | -0.02 | 1.82 | 1.73 | 91.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.03 | 1.84 | 1.76 | 92.2 | 500 |
| TMLE-A (spline_int3) | 500 | 0.03 | 1.83 | 1.76 | 92.2 | 500 |

## Scenario D2-IA-linmiss, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.00 | 1.78 | 1.70 | 92.4 | 500 |
| TMLE-A (spline) | 500 | -0.00 | 1.80 | 1.72 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | -0.00 | 1.83 | 1.75 | 92.8 | 500 |
| TMLE-A (spline_int3) | 500 | -0.00 | 1.82 | 1.75 | 92.8 | 500 |

## Scenario D2-IA, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | -0.07 | 1.83 | 1.74 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.05 | 1.81 | 1.74 | 93.0 | 500 |
| TMLE-A (spline_int2) | 500 | 0.10 | 1.81 | 1.77 | 93.2 | 500 |
| TMLE-A (spline_int3) | 500 | 0.11 | 1.81 | 1.77 | 93.2 | 500 |

## Scenario D2-IA, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-A (logistic_main) | 500 | 0.07 | 1.81 | 1.73 | 93.4 | 500 |
| TMLE-A (spline) | 500 | 0.08 | 1.80 | 1.73 | 92.8 | 500 |
| TMLE-A (spline_int2) | 500 | 0.07 | 1.81 | 1.76 | 92.8 | 500 |
| TMLE-A (spline_int3) | 500 | 0.08 | 1.81 | 1.76 | 93.4 | 500 |

## Scenario D1-IB, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.08 | 1.91 | 1.96 | 95.0 | 500 |
| TMLE-B (spline) | 500 | -0.05 | 1.90 | 1.94 | 95.2 | 500 |
| TMLE-B (spline_int2) | 500 | -0.01 | 1.90 | 1.94 | 95.4 | 500 |
| TMLE-B (spline_int3) | 500 | -0.02 | 1.90 | 1.94 | 95.4 | 500 |

## Scenario D1-IB, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.06 | 1.91 | 1.95 | 94.4 | 500 |
| TMLE-B (spline) | 500 | -0.07 | 1.91 | 1.93 | 94.8 | 500 |
| TMLE-B (spline_int2) | 500 | -0.07 | 1.91 | 1.93 | 95.4 | 500 |
| TMLE-B (spline_int3) | 500 | -0.07 | 1.91 | 1.93 | 95.2 | 500 |

## Scenario D1-IB-nlmiss, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.09 | 1.83 | 2.01 | 96.6 | 500 |
| TMLE-B (spline) | 500 | 0.04 | 1.83 | 1.98 | 96.8 | 500 |
| TMLE-B (spline_int2) | 500 | 0.13 | 1.82 | 1.97 | 96.4 | 500 |
| TMLE-B (spline_int3) | 500 | 0.13 | 1.82 | 1.98 | 96.4 | 500 |

## Scenario D1-IB-nlmiss, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.06 | 1.83 | 2.00 | 96.6 | 500 |
| TMLE-B (spline) | 500 | 0.06 | 1.83 | 1.97 | 96.8 | 500 |
| TMLE-B (spline_int2) | 500 | 0.06 | 1.83 | 1.96 | 96.4 | 500 |
| TMLE-B (spline_int3) | 500 | 0.06 | 1.83 | 1.96 | 96.0 | 500 |

## Scenario D2-IB-linmiss, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.21 | 1.96 | 1.92 | 93.2 | 500 |
| TMLE-B (spline) | 500 | -0.03 | 1.93 | 1.94 | 95.6 | 500 |
| TMLE-B (spline_int2) | 500 | 0.04 | 1.96 | 1.99 | 95.2 | 500 |
| TMLE-B (spline_int3) | 500 | 0.05 | 1.96 | 1.99 | 95.4 | 500 |

## Scenario D2-IB-linmiss, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.00 | 1.92 | 1.91 | 94.8 | 500 |
| TMLE-B (spline) | 500 | -0.01 | 1.91 | 1.93 | 94.6 | 500 |
| TMLE-B (spline_int2) | 500 | -0.01 | 1.95 | 1.97 | 95.4 | 500 |
| TMLE-B (spline_int3) | 500 | -0.01 | 1.95 | 1.97 | 95.4 | 500 |

## Scenario D2-IB, main effects

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | -0.09 | 2.12 | 1.97 | 93.0 | 500 |
| TMLE-B (spline) | 500 | -0.01 | 2.09 | 1.97 | 93.6 | 500 |
| TMLE-B (spline_int2) | 500 | 0.08 | 2.08 | 2.01 | 94.6 | 500 |
| TMLE-B (spline_int3) | 500 | 0.09 | 2.08 | 2.01 | 94.6 | 500 |

## Scenario D2-IB, true outcome

Truth 0.4257.

| Method | Reps | Bias | Emp SE | EIF SE | CP EIF | EIF CIs |
|---|---:|---:|---:|---:|---:|---:|
| TMLE-B (logistic_main) | 500 | 0.03 | 2.08 | 1.96 | 93.4 | 500 |
| TMLE-B (spline) | 500 | 0.02 | 2.07 | 1.95 | 93.4 | 500 |
| TMLE-B (spline_int2) | 500 | 0.02 | 2.08 | 2.00 | 94.2 | 500 |
| TMLE-B (spline_int3) | 500 | 0.02 | 2.08 | 1.99 | 94.2 | 500 |
